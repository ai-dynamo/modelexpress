# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch contiguous TP rows while retaining the native MoE loader."""

import re
from dataclasses import dataclass

import torch

from modelexpress_rl.refit.reshard.types import UnsupportedReshard

_PROJECTION = re.compile(
    r"(?P<path>(?:.+\.)?experts)\.(?P<index>\d+)\."
    r"(?P<projection>gate_proj|up_proj|w1|w3)\.(?:weight|weight_packed)"
)


_EXPERT_MATRIX = re.compile(
    r"(?:.+\.)?experts\.\d+\.(?:gate_proj|up_proj|down_proj|w[123])\."
    r"(?:weight|weight_packed|weight_scale)"
)


def cache_input(name):
    """Skip likely finalized matrices. The receiver proves actual GPU coverage."""
    return _EXPERT_MATRIX.fullmatch(name) is None


def has_expert_inputs(shapes):
    return any(_PROJECTION.fullmatch(name) for name in shapes)


@dataclass(frozen=True)
class RowWindow:
    shape: tuple[int, int]
    start: int
    count: int


def _probe(module, path, shard, window, dtype):
    """Exercise the real callback on one scratch expert before reading any bytes."""
    param = getattr(module, "w13_weight", None)
    loader = getattr(param, "weight_loader", None)
    if (
        not callable(loader)
        or getattr(loader, "__self__", None) is not module
        or not isinstance(param, torch.Tensor)
        or param.ndim != 3
        or not param.size(0)
        or param.shape[1] != 2 * window.count
        or param.shape[2] != window.shape[1]
        or getattr(param, "is_transposed", False)
    ):
        raise UnsupportedReshard(f"unsupported fused expert storage for {path}")
    local = torch.zeros(
        (window.count, window.shape[1]), dtype=dtype, device=param.device
    )
    sample = ExpertRows(local, window)
    scratch = torch.zeros_like(param[:1])
    try:
        loader(scratch, sample, f"{path}.w13_weight", expert_id=0, shard_id=shard)
    except (
        UnsupportedReshard,
        AssertionError,
        AttributeError,
        TypeError,
        ValueError,
        IndexError,
    ) as exc:
        raise UnsupportedReshard(
            f"incompatible expert loader for {path}: {exc}"
        ) from exc
    if not sample.consumed:
        raise UnsupportedReshard(f"loader skipped expert input for {path}")


def plan_expert_rows(model, stream, quantization, rank, tp):
    """Select rows only for instantiated, unsharded-on-disk, EP1 experts."""
    if tp <= 1 or quantization not in (None, "modelopt_fp4", "compressed-tensors"):
        raise UnsupportedReshard("unsupported MoE loader or topology")
    modules = dict(model.named_modules())
    windows = {}
    checked = set()
    for name, shape in stream.shapes.items():
        match = _PROJECTION.fullmatch(name)
        if not match:
            continue
        path = match["path"]
        if path not in modules:
            path = path.replace(".block_sparse_moe.", ".mlp.")
        module = modules.get(path)
        if module is None:
            # Extra checkpoint layers (e.g. MTP) are still passed through.
            continue
        dtype = stream.dtypes[name]
        if (
            getattr(module, "moe_tp_size", None) != tp
            or getattr(module, "moe_tp_rank", None) != rank
            or getattr(module, "moe_ep_size", None) != 1
            or getattr(module, "use_presharded_weights", True)
            or getattr(module, "use_triton_kernels", True)
            or not 0 <= int(match["index"]) < getattr(module, "num_local_experts", 0)
            or len(shape) != 2
            or min(shape) <= 0
            or shape[0] % tp
            or (quantization is not None and dtype != torch.uint8)
            or (
                quantization is None
                and dtype not in (torch.float16, torch.bfloat16, torch.float32)
            )
        ):
            raise UnsupportedReshard(f"unsupported expert layout for {name}")
        count = shape[0] // tp
        window = RowWindow(tuple(shape), rank * count, count)
        shard = "w1" if match["projection"] in ("gate_proj", "w1") else "w3"
        layout = (path, shard, window, dtype)
        if layout not in checked:
            _probe(module, path, shard, window, dtype)
            checked.add(layout)
        windows[name] = window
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
            raise UnsupportedReshard("unexpected packed expert narrow")
        self.consumed = True
        return self.local

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise UnsupportedReshard(f"unexpected packed expert access: {func}")
