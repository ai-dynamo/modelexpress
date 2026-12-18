# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 FlashInfer MXFP4 expert placement for doubled TP with EP1."""

from importlib.metadata import version

import torch
from modelexpress_rl.refit.reshard.types import UnsupportedReshard

from .expert_down import PackedDown, down_layout
from .finalized import ExpertTransfer, capture_parameters, check_storage, validate_group

_VERSION = "0.0.0.dev1+ge79de62d2.d20261104"
_FLASHINFER = "0.7.2"
_REPLICAS = ("w2_weight_bias", "gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")


def _layout(tp):
    return f"kimi-k31-mxfp4-trtllm-sm100-{_FLASHINFER}-{_VERSION}-tp{tp}-v1"


def _shapes(experts, hidden, width):
    if min(experts, hidden, width) <= 0 or hidden % 128 or width % 128:
        raise UnsupportedReshard("padded Kimi MXFP4 experts")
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
        or type(model).__module__ != "sglang.srt.models.kimi_k3"
        or type(model).__name__ != "KimiK31ForConditionalGeneration"
    ):
        raise UnsupportedReshard("unqualified Kimi runtime")
    layers = {n: m for n, m in model.named_modules() if n.endswith(".mlp.experts")}
    if not layers:
        raise UnsupportedReshard("no Kimi routed experts")
    config = model.config.text_config
    experts = config.num_experts
    hidden = config.routed_expert_hidden_size
    width, rem = divmod(config.moe_intermediate_size, tp)
    locations = get_global_expert_location_metadata()
    for name, layer in layers.items():
        method = layer.quant_method
        if (
            rem
            or type(method) is not Mxfp4MoEMethod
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
            raise UnsupportedReshard(f"unqualified Kimi expert layout for {name}")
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


def capture(model, identity, tp, *, gpu_only):
    if gpu_only or tp not in (1, 2, 4):
        raise ValueError("Kimi requires hybrid TP1, TP2 or TP4 source")
    layers, experts, hidden, width = _layers(model, tp)
    params = _parameters(layers, _shapes(experts, hidden, width), target=False)
    check_storage(model, params)
    return _layout(tp), params


def _inputs(stream, prefixes, experts, hidden, width):
    expected = set()
    for prefix in prefixes:
        root = prefix.replace(".mlp.experts", ".block_sparse_moe.experts")
        for i in range(experts):
            for proj in ("w1", "w2", "w3"):
                rows, cols = (hidden, width) if proj == "w2" else (width, hidden)
                for key, pack in (("weight_packed", 2), ("weight_scale", 32)):
                    n = f"{root}.{i}.{proj}.{key}"
                    if (
                        tuple(stream.shapes.get(n, ())) != (rows, cols // pack)
                        or stream.dtypes.get(n) != torch.uint8
                    ):
                        raise UnsupportedReshard(
                            f"missing or incompatible Kimi input {n}"
                        )
                    expected.add(n)
    if expected != {n for n in stream.shapes if ".block_sparse_moe.experts." in n}:
        raise UnsupportedReshard("unexpected Kimi expert inputs")
    return expected


class KimiExperts(ExpertTransfer):
    replicated = _REPLICAS

    def __init__(self, model, stream, rank, tp):
        parts = stream.gpu_parts
        if tp not in (2, 4, 8) or len(parts) * 2 != tp:
            raise UnsupportedReshard("Kimi finalized experts require doubled TP")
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
                    raise RuntimeError(
                        f"rebound finalized Kimi parameter {prefix}.{key}"
                    )
                setattr(layer, key, torch.nn.Parameter(tensor, requires_grad=False))
            layer._situ_routing_bias_bf16 = None
        return adapter.after_weight_iter_load(result, finalized_modules=self.layers)
