# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen NVFP4 expert snapshots for the two-way FlashInfer TRTLLM split."""

import math
import threading

import torch

from .finalized import ExpertTransfer, capture_parameters, check_storage, validate_group

_SHUFFLE_LOCK = threading.Lock()


def _layout(tp):
    return f"nvfp4-trtllm-sglang-0.5.22-tp{tp}-v2"


def _shapes(experts, hidden, width):
    if min(experts, hidden, width) <= 0 or hidden % 128 or width % 128:
        raise ValueError("unaligned NVFP4 expert tiles")
    return {
        "w13_weight": (experts, 2 * width, hidden // 2),
        "w13_weight_scale": (experts, 2 * width, hidden // 16),
        "w2_weight": (experts, hidden, width // 2),
        "w2_weight_scale": (experts, hidden, width // 16),
    }


def _layers(model, tp):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )
    from sglang.version import __version__

    if __version__.split("+")[0] != "0.5.22" or getattr(
        model, "num_fused_shared_experts", 0
    ):
        raise ValueError("unqualified SGLang expert layout")
    locations = get_global_expert_location_metadata()
    layers = dict(
        sorted((n, m) for n, m in model.named_modules() if n.endswith(".experts"))
    )
    if not layers:
        raise ValueError("no routed experts")
    first = next(iter(layers.values()))
    experts, rows, packed = first.w13_weight.shape
    hidden, width = packed * 2, rows // 2
    for prefix, layer in layers.items():
        method = layer.quant_method
        if (
            type(method) is not ModelOptNvFp4FusedMoEMethod
            or not method.enable_flashinfer_trtllm_moe
            or not method.use_flashinfer_trtllm_weight_layout
            or method.load_up_proj_weight_first
            or not layer.moe_runner_config.is_gated
            or layer.moe_tp_size != tp
            or layer.moe_tp_rank != torch.distributed.get_rank()
            or layer.moe_ep_size != 1
            or layer.use_presharded_weights
            or layer.num_local_experts != experts
            or layer.intermediate_size_per_partition != width
            or method.quant_config.group_size != 16
            or layer._expert_storage_rank != 0
            or layer._num_local_routed != experts
            or getattr(layer, "inference_moe_w13_interleaved", False)
            or (
                locations is not None
                and any(
                    locations.logical_to_all_physical(layer.layer_id, i) != [i]
                    for i in range(experts)
                )
            )
        ):
            raise ValueError(f"unqualified finalized expert layout for {prefix}")
    return layers, experts, hidden, width


def _parameters(layers, shapes):
    def dtype(key):
        return torch.float8_e4m3fn if key.endswith("scale") else torch.uint8

    return capture_parameters(layers, shapes, dtype)


def capture(model, tp):
    layers, experts, hidden, width = _layers(model, tp)
    if width % 256:
        raise ValueError("NVFP4 donor cannot split into two aligned tiles")
    params = _parameters(layers, _shapes(experts, hidden, width))
    # The TRTLLM post-load hook replaces the two swizzled placeholders
    # with the original scale Parameters on the frozen donor.
    aliases = {
        f"{prefix}.{proj}_blockscale_swizzled": f"{prefix}.{proj}_weight_scale"
        for prefix in layers
        for proj in ("w13", "w2")
    }
    check_storage(model, params, aliases=aliases)
    return _layout(tp), params


def _validate_group(parts, tp, layers, shapes):
    sizes = {
        f"{prefix}.{key}": math.prod(shape)
        for prefix in layers
        for key, shape in shapes.items()
    }
    return validate_group(parts, tp, _layout(tp), sizes)


def _unused_prediction_inputs(model, names):
    """Match only the declared NextN suffix beyond the base model's layers."""
    from .expert_rows import cache_input

    config = getattr(model, "config", None)
    base = getattr(config, "num_hidden_layers", None)
    extra = getattr(config, "num_nextn_predict_layers", None)
    trunk = getattr(model, "model", None)
    if (
        type(base) is not int
        or base <= 0
        or type(extra) is not int
        or extra <= 0
        or getattr(trunk, "start_layer", None) != 0
        or getattr(trunk, "end_layer", None) != base
        or len(getattr(trunk, "layers", ())) != base
    ):
        return set()
    unused = set()
    for name in names:
        if not name.startswith("model.layers.") or cache_input(name):
            continue
        index, sep, tail = name[len("model.layers.") :].partition(".")
        if sep and tail and index.isdecimal() and base <= int(index) < base + extra:
            unused.add(name)
    return unused


class FinalizedExperts(ExpertTransfer):
    def __init__(self, model, placement, parts, rank, tp, *, packed_down=False):
        if tp != 2 * len(parts):
            raise ValueError("finalized experts require doubled TP")
        self.layers, experts, hidden, width = _layers(model, tp)
        self.shapes = _shapes(experts, hidden, 2 * width)
        self.agents = _validate_group(parts, tp // 2, self.layers, self.shapes)
        self.device, self.half = divmod(rank, 2)
        self.part = parts[self.device]
        self.params = _parameters(self.layers, _shapes(experts, hidden, width))
        check_storage(model, self.params)

        if packed_down:
            from .expert_down import PackedDown, down_layout

            self.down = PackedDown(
                parts,
                rank,
                self.params,
                layout=down_layout(self.layers, self.shapes),
                tp=tp // 2,
            )
        if placement is None:
            # The dense snapshot validates the remaining parameter inventory.
            self.replaced = set()
            return
        self.replaced = set(placement.direct)
        self.replaced.update(
            name
            for name, (_, key, _, _) in placement.staged.items()
            if key in self.params
        )
        expected_parents = {k for k in self.params if ".w13_" in k}
        if (
            len(self.replaced) != len(self.layers) * experts * 6
            or placement.parents.keys() != expected_parents
        ):
            raise ValueError("incomplete NVFP4 expert coverage")

    def expert_layout(self):
        return self.layers, self.shapes

    def exclude_inputs(self, stream, placement):
        stream.shapes = {
            k: v for k, v in stream.shapes.items() if k not in self.replaced
        }
        placement.parents.clear()
        placement.direct.clear()
        placement.windows.clear()
        for key in self.replaced:
            placement.staged.pop(key, None)

    def postprocess(self, adapter, result):
        from sglang.srt.layers.quantization import utils

        # Keep SGLang's own scale, alias and padding logic. Intercept only the
        # four-tensor transform for the precise destinations already installed.
        destinations = {
            self.params[f"{p}.w13_weight"].data_ptr(): p for p in self.layers
        }
        pending = set(destinations)

        def prepared(w13, w2, s13, s2, *args, **kwargs):
            prefix = destinations.get(w13.data_ptr())
            if prefix is None:
                return native(w13, w2, s13, s2, *args, **kwargs)
            if w13.data_ptr() not in pending:
                raise RuntimeError("duplicate finalized expert postprocessing")
            pending.remove(w13.data_ptr())
            if any(
                x.data_ptr() != self.params[f"{prefix}.{k}"].data_ptr()
                for x, k in zip((w13, s13, w2, s2), self.shapes)
            ):
                raise RuntimeError("rebound finalized weights before postprocessing")
            return w13, s13, w2, s2

        with _SHUFFLE_LOCK:
            native = utils.prepare_static_weights_for_trtllm_fp4_moe
            utils.prepare_static_weights_for_trtllm_fp4_moe = prepared
            try:
                result = adapter.after_weight_iter_load(result)
            finally:
                utils.prepare_static_weights_for_trtllm_fp4_moe = native
        if pending:
            raise RuntimeError("incomplete finalized expert postprocessing")
        return result


def install_snapshot(adapter, model, stream):
    """Vote on both inventories and the NIXL peer before writing any weights."""
    from modelexpress.cross_topology.transfer import _rank_phase

    from .dense_snapshot import DenseWeights

    with _rank_phase(adapter, "finalized parameter planning"):
        rank = adapter.get_global_rank()
        tp = torch.distributed.get_world_size()
        experts = FinalizedExperts(
            model, None, stream.gpu_parts, rank, tp, packed_down=stream.packed_down
        )
        dense = DenseWeights(model, stream.gpu_parts, rank, tp)
        peer = experts.bind_peer(stream.manager)
        dense.prepare(stream, peer)
    # The receive session retains both plans and their allocations if a
    # posted read fails before we can prove completion.
    stream.finalized = experts
    experts.dense = dense
    stream.gpu_read_in_flight = True
    experts.transfer(stream.manager, stream.device, peer=peer)
    dense.install(stream)
    stream.gpu_read_in_flight = False
    stream.complete = True
