# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen GLM-5.3 NVFP4 expert snapshots for SGLang 0.5.22, TP4 to TP8."""

import logging
import math
import threading

import torch

from .finalized import ExpertTransfer, capture_parameters, check_storage, validate_group

logger = logging.getLogger(__name__)
_SHUFFLE_LOCK = threading.Lock()
_LAYOUT = "glm53-nvfp4-trtllm-sglang-0.5.22-tp4-v1"
_REVISION = "6e389189d564d9d3e4ea7fa284fe91f136d8ae2a"
_SHAPES = {
    "w13_weight": (256, 1024, 3072),
    "w13_weight_scale": (256, 1024, 384),
    "w2_weight": (256, 6144, 256),
    "w2_weight_scale": (256, 6144, 32),
}
_PREFIXES = tuple(f"model.layers.{i}.mlp.experts" for i in range(3, 78))


def _parameters(model, *, target):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )
    from sglang.version import __version__

    if (
        __version__.split("+")[0] != "0.5.22"
        or model.num_fused_shared_experts
        or type(model).__module__ != "sglang.srt.models.glm4_moe"
        or type(model).__name__ != "GlmMoeDsaForCausalLM"
    ):
        raise ValueError("unqualified SGLang expert layout")
    locations = get_global_expert_location_metadata()
    modules = dict(model.named_modules())
    layers = {name: modules[name] for name in _PREFIXES}
    for prefix, layer in layers.items():
        method = layer.quant_method
        if (
            type(method) is not ModelOptNvFp4FusedMoEMethod
            or not method.enable_flashinfer_trtllm_moe
            or not method.use_flashinfer_trtllm_weight_layout
            or method.load_up_proj_weight_first
            or not layer.moe_runner_config.is_gated
            or layer.moe_tp_size != (8 if target else 4)
            or layer.moe_tp_rank != torch.distributed.get_rank()
            or layer.moe_ep_size != 1
            or layer.use_presharded_weights
            or layer.num_local_experts != 256
            or layer._expert_storage_rank != 0
            or layer._num_local_routed != 256
            or getattr(layer, "inference_moe_w13_interleaved", False)
            or (
                locations is not None
                and any(
                    locations.logical_to_all_physical(layer.layer_id, i) != [i]
                    for i in range(256)
                )
            )
        ):
            raise ValueError(f"unqualified finalized expert layout for {prefix}")
    shapes = {key: list(shape) for key, shape in _SHAPES.items()}
    if target:
        for key, shape in shapes.items():
            shape[1 if key.startswith("w13") else 2] //= 2

    def dtype(key):
        return torch.float8_e4m3fn if key.endswith("scale") else torch.uint8

    return capture_parameters(layers, shapes, dtype)


def capture(model, identity, tp, *, gpu_only):
    if (
        tp != 4
        or identity["checkpoint_revision"] != _REVISION
        or identity["quantization"] != "modelopt_fp4"
    ):
        raise ValueError("frozen experts require GLM-5.3 NVFP4 TP4 on one node")
    return _LAYOUT, _parameters(model, target=False)


def _validate_group(parts):
    sizes = {
        f"{prefix}.{key}": math.prod(shape)
        for prefix in _PREFIXES
        for key, shape in _SHAPES.items()
    }
    return validate_group(parts, 4, _LAYOUT, sizes)


def install_gpu_only(adapter, model, stream, quantization):
    from .glm_gpu_only import DenseWeights

    rank = adapter.get_global_rank()
    error = None
    try:
        if (
            torch.distributed.get_world_size() != 8
            or quantization != "modelopt_fp4"
            or stream.verify_checksums
            or stream.receive_mode != "batched"
        ):
            raise ValueError("gpu_only requires unverified batched GLM NVFP4 TP8")
        stream.finalized = FinalizedExperts(
            model,
            None,
            stream.gpu_parts,
            rank,
            stream.revision,
            packed_down=stream.packed_down,
        )
        stream.dense = DenseWeights(model, stream.gpu_parts, rank)
        peer = stream.finalized.bind_peer(stream.manager)
        stream.dense.prepare(stream, peer)
    except Exception as exc:  # noqa: BLE001 - All ranks must vote before GPU writes.
        error = f"{type(exc).__name__}: {exc}"
    for failure in adapter.all_gather_state(error):
        if failure is not None:
            raise RuntimeError(f"GPU-only planning failed: {failure}")
    stream.finalized.transfer(stream.manager, stream.device, peer=peer)
    stream.dense.install(stream)
    stream.complete = True


class FinalizedExperts(ExpertTransfer):
    def __init__(self, model, placement, parts, rank, revision, *, packed_down=False):
        if revision != _REVISION:
            raise ValueError("unqualified GLM checkpoint")
        self.agents = _validate_group(parts)
        self.device, self.half = divmod(rank, 2)
        self.part = parts[self.device]
        self.params = _parameters(model, target=True)
        check_storage(model, self.params)

        if packed_down:
            from .expert_down import PackedDown, down_layout

            self.down = PackedDown(
                parts, rank, self.params, layout=down_layout(_PREFIXES, _SHAPES), tp=4
            )
        if placement is None:
            return
        self.replaced = set(placement.direct)
        self.replaced.update(
            name
            for name, (_, key, _, _) in placement.staged.items()
            if key in self.params
        )
        expected_parents = {k for k in self.params if ".w13_" in k}
        if (
            len(self.replaced) != len(_PREFIXES) * 256 * 6
            or placement.parents.keys() != expected_parents
        ):
            raise ValueError("incomplete GLM expert coverage")

    def expert_layout(self):
        return _PREFIXES, _SHAPES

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
        destinations = {self.params[f"{p}.w13_weight"].data_ptr(): p for p in _PREFIXES}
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
                for x, k in zip((w13, s13, w2, s2), _SHAPES)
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
