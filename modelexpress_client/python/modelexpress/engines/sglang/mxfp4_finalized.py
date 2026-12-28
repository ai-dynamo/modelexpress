# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer MXFP4 expert placement for doubled TP with EP1."""

from importlib.metadata import version

import torch

from modelexpress_rl.refit.reshard.types import UnsupportedReshard

from .expert_down import PackedDown, down_layout
from .finalized import ExpertTransfer, capture_parameters, check_storage, validate_group

_VERSION = "0.0.0.dev1+ge79de62d2.d20261104"
_FLASHINFER = "0.7.2"
_REPLICAS = ("w2_weight_bias", "gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")


def _layout(tp):
    return f"mxfp4-trtllm-sm100-{_FLASHINFER}-{_VERSION}-tp{tp}-v1"


def _shapes(experts, hidden, width):
    if min(experts, hidden, width) <= 0 or hidden % 128 or width % 128:
        raise UnsupportedReshard("padded MXFP4 experts")
    return {
        "w13_weight": (experts, 2 * width, hidden // 2),
        "w13_weight_scale": (experts, 2 * width, hidden // 32),
        "w2_weight": (experts, hidden, width // 2),
        "w2_weight_scale": (experts, hidden, width // 32),
        "w13_weight_bias": (experts, 2 * width),
        "w2_weight_bias": (experts, hidden),
        "gemm1_alpha": (experts,),
        "gemm1_beta": (experts,),
        "gemm1_clamp_limit": (experts,),
    }


def _dtype(name):
    if name.endswith("_scale"):
        return torch.float8_e4m3fn
    return torch.uint8 if name.endswith("_weight") else torch.float32


def _layers(model, tp):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from sglang.version import __version__

    if (
        __version__ != _VERSION
        or version("flashinfer-python") != _FLASHINFER
        or getattr(model, "num_fused_shared_experts", 0)
    ):
        raise UnsupportedReshard("unqualified MXFP4 runtime")
    layers = {n: m for n, m in model.named_modules() if n.endswith(".experts")}
    if not layers:
        raise UnsupportedReshard("no routed experts")
    first = next(iter(layers.values()))
    experts = first.num_local_experts
    hidden = first.quant_method.hidden_size
    width = first.quant_method.intermediate_size_per_partition
    locations = get_global_expert_location_metadata()
    for name, layer in layers.items():
        method = layer.quant_method
        if (
            type(method) is not Mxfp4MoEMethod
            or not method.use_flashinfer
            or method._fi_kernel != "trtllm_sm100"
            or method.use_mega_moe
            or method.use_deep_gemm
            or method.moe_runner_config.gate_up_interleaved
            or method.hidden_size != hidden
            or method.intermediate_size_per_partition != width
            or layer.moe_ep_size != 1
            or layer.moe_tp_size != tp
            or layer.moe_tp_rank != torch.distributed.get_rank()
            or layer.num_local_experts != experts
            or layer._num_local_routed != experts
            or layer._expert_storage_rank != 0
            or layer.use_presharded_weights
            or (
                locations is not None
                and any(
                    locations.logical_to_all_physical(layer.layer_id, i) != [i]
                    for i in range(experts)
                )
            )
        ):
            raise UnsupportedReshard(f"unqualified expert layout for {name}")
    return dict(sorted(layers.items())), experts, hidden, width


def _parameters(layers, shapes, *, target):
    def bind(layer, key):
        dtype = _dtype(key)
        if target and dtype == torch.float32:
            # Native bias slots are BF16. Activation constants do not exist yet.
            return torch.empty(shapes[key], dtype=dtype, device=layer.w13_weight.device)
        tensor = getattr(layer, key)
        if target and key.endswith("_scale") and tensor.dtype == torch.uint8:
            return tensor.view(dtype)
        return tensor

    return capture_parameters(layers, shapes, _dtype, bind=bind)


def capture(model, tp):
    layers, experts, hidden, width = _layers(model, tp)
    if width % 256:
        raise ValueError("MXFP4 donor cannot split into two aligned tiles")
    params = _parameters(layers, _shapes(experts, hidden, width), target=False)
    check_storage(model, params)
    return _layout(tp), params


def _inputs(stream, prefixes, experts, hidden, width):
    expected = set()
    for prefix in prefixes:
        roots = {prefix, prefix.replace(".mlp.experts", ".block_sparse_moe.experts")}
        mappings = [
            (root, projections)
            for root in roots
            for projections in (
                ("w1", "w2", "w3"),
                ("gate_proj", "down_proj", "up_proj"),
            )
            if f"{root}.0.{projections[0]}.weight_packed" in stream.shapes
        ]
        if len(mappings) != 1:
            raise UnsupportedReshard("ambiguous MXFP4 checkpoint mapping")
        root, projections = mappings[0]
        for i in range(experts):
            for proj in projections:
                rows, cols = (
                    (hidden, width) if proj == projections[1] else (width, hidden)
                )
                for key, pack in (("weight_packed", 2), ("weight_scale", 32)):
                    n = f"{root}.{i}.{proj}.{key}"
                    if (
                        tuple(stream.shapes.get(n, ())) != (rows, cols // pack)
                        or stream.dtypes.get(n) != torch.uint8
                    ):
                        raise UnsupportedReshard(f"missing or incompatible input {n}")
                    expected.add(n)
    if expected != {n for n in stream.shapes if ".experts." in n}:
        raise UnsupportedReshard("unexpected expert inputs")
    return expected


class Mxfp4Experts(ExpertTransfer):
    replicated = _REPLICAS

    def __init__(self, model, stream, rank, tp):
        parts = stream.gpu_parts
        if len(parts) * 2 != tp:
            raise UnsupportedReshard("finalized experts require doubled TP")
        self.layers, experts, hidden, width = _layers(model, tp)
        self.shapes = _shapes(experts, hidden, 2 * width)
        self.replaced = _inputs(stream, self.layers, experts, hidden, width * tp)
        sizes = {
            f"{prefix}.{key}": torch.Size(shape).numel() * _dtype(key).itemsize
            for prefix in self.layers
            for key, shape in self.shapes.items()
        }
        self.agents = validate_group(parts, tp // 2, _layout(tp // 2), sizes)
        self.device, self.half = divmod(rank, 2)
        self.part = parts[self.device]
        self.params = _parameters(
            self.layers, _shapes(experts, hidden, width), target=True
        )
        check_storage(model, self.params)
        if stream.packed_down:
            layout = down_layout(self.layers, self.shapes)
            self.down = PackedDown(parts, rank, self.params, layout=layout, tp=tp // 2)

    def expert_layout(self):
        return self.layers, self.shapes

    def exclude_inputs(self, stream, placement):
        stream.shapes = {
            n: s for n, s in stream.shapes.items() if n not in self.replaced
        }

    def postprocess(self, adapter, result):
        for prefix, layer in self.layers.items():
            for key in self.shapes:
                tensor = self.params[f"{prefix}.{key}"]
                if (
                    _dtype(key) != torch.float32
                    and getattr(layer, key).data_ptr() != tensor.data_ptr()
                ):
                    raise RuntimeError(f"rebound finalized parameter {prefix}.{key}")
                setattr(layer, key, torch.nn.Parameter(tensor, requires_grad=False))
            # The skipped FlashInfer post-load hook initializes this lazy cache.
            layer._situ_routing_bias_bf16 = None
        return adapter.after_weight_iter_load(result, finalized_modules=self.layers)
