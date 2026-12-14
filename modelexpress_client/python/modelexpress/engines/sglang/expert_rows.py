# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch contiguous TP rows while retaining the native packed MoE loader."""

import re
from dataclasses import dataclass

import torch
from modelexpress_rl.refit.reshard.types import UnsupportedReshard

_PATTERNS = {
    ("sglang.srt.models.glm4_moe", "GlmMoeDsaForCausalLM", "modelopt_fp4"): re.compile(
        r"(model\.layers\.\d+\.mlp\.experts)\.\d+\.(gate_proj|up_proj)\.weight"
    ),
    (
        "sglang.srt.models.kimi_k3",
        "KimiK31ForConditionalGeneration",
        "compressed-tensors",
    ): re.compile(
        r"(language_model\.model\.layers\.\d+\.block_sparse_moe\.experts)\.\d+\.w[13]\.weight_packed"
    ),
}


@dataclass(frozen=True)
class RowWindow:
    shape: tuple[int, int]
    start: int
    count: int


def plan_expert_rows(model, stream, quantization, rank, tp):
    """Only select rows for instantiated, unsharded-on-disk, EP1 experts."""
    pattern = _PATTERNS.get(
        (type(model).__module__, type(model).__name__, quantization)
    )
    if pattern is None or stream.receive_mode != "batched" or tp <= 1:
        raise UnsupportedReshard("unsupported MoE loader or topology")
    modules = dict(model.named_modules())
    windows = {}
    for name, shape in stream.shapes.items():
        match = pattern.fullmatch(name)
        if not match:
            continue
        module = modules.get(match[1].replace(".block_sparse_moe.", ".mlp."))
        if module is None:
            # Extra checkpoint layers (e.g. MTP) are still passed through.
            continue
        if (
            getattr(module, "moe_tp_size", None) != tp
            or getattr(module, "moe_tp_rank", None) != rank
            or getattr(module, "moe_ep_size", None) != 1
            or getattr(module, "use_presharded_weights", True)
            or getattr(module, "use_triton_kernels", True)
            or getattr(getattr(module, "w13_weight", None), "is_transposed", False)
            or len(shape) != 2
            or shape[0] % tp
            or stream.dtypes[name] != torch.uint8
        ):
            raise UnsupportedReshard(f"unsupported expert layout for {name}")
        count = shape[0] // tp
        windows[name] = RowWindow(shape, rank * count, count)
    if not windows:
        raise UnsupportedReshard("no supported expert matrices")
    return windows


class ExpertRows(torch.Tensor):
    """Expose the HF shape, but only allow the exact native TP narrow.

    No full-size storage exists. If the loader changes its slicing contract,
    fail the load instead of giving it uninitialized data or retrying mid-load.
    """

    @staticmethod
    def __new__(cls, local, window):
        value = torch.Tensor._make_wrapper_subclass(
            cls, window.shape, dtype=local.dtype, device=local.device
        )
        value.local = local
        value.window = window
        value.consumed = False
        return value

    def narrow(self, dim, start, length):
        if (dim, start, length) != (0, self.window.start, self.window.count):
            raise RuntimeError("unexpected packed expert narrow")
        self.consumed = True
        return self.local

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise RuntimeError(f"unexpected packed expert access: {func}")
