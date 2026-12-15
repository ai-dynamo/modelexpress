# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM NVFP4 placement into SGLang's pre-shuffle expert parameters."""

from dataclasses import dataclass, field

import torch
from modelexpress_rl.refit.reshard.types import UnsupportedReshard

from .expert_rows import RowWindow


@dataclass
class ExpertPlacement:
    parents: dict = field(default_factory=dict)
    direct: dict = field(default_factory=dict)
    staged: dict = field(default_factory=dict)
    windows: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)

    def load_staged(self, name, tensor):
        param, key, expert, shard = self.staged[name]
        param.weight_loader(param, tensor, key, expert_id=expert, shard_id=shard)


def _check_layout(param, key, rank, tp):
    """Verify both projection offsets against the installed runtime on scratch."""
    _, rows, width = param.shape
    half = rows // 2
    scratch = torch.zeros_like(param[:1])
    # Use distinguishable byte patterns without arithmetic on float8 scales.
    raw = torch.arange(half * tp * width, device=param.device, dtype=torch.int32)
    raw = ((raw ^ (raw >> 8) ^ (raw >> 16)) % 251).byte().view(-1, width)
    expected = raw.narrow(0, half * rank, half)
    for shard, start in (("w3", 0), ("w1", half)):
        scratch.zero_()
        param.weight_loader(
            scratch, raw.view(param.dtype), key, expert_id=0, shard_id=shard
        )
        actual = scratch[0].view(torch.uint8)
        if not torch.equal(
            actual.narrow(0, start, half), expected
        ) or torch.count_nonzero(actual.narrow(0, half - start, half)):
            raise UnsupportedReshard("native expert layout differs from TRTLLM W31")


def plan_glm_placement(model, stream, windows, rank, tp):
    from sglang.version import __version__

    if __version__.split("+")[0] != "0.5.22":
        raise UnsupportedReshard("unqualified SGLang expert loader version")

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )

    # Logical expert indices are only physical slots for unremapped EP1.
    locations = get_global_expert_location_metadata()
    if model.num_fused_shared_experts:
        raise UnsupportedReshard("shared expert mapping")
    count = model.config.n_routed_experts
    mapping = FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=count,
    )
    modules = dict(model.named_modules())
    layers = sorted({name.rsplit(".experts.", 1)[0] for name in windows})
    for path in layers:
        layer = modules[path + ".experts"]
        if locations is not None and any(
            locations.logical_to_all_physical(layer.layer_id, i) != [i]
            for i in range(count)
        ):
            raise UnsupportedReshard("remapped experts")
        method = layer.quant_method
        if (
            type(method) is not ModelOptNvFp4FusedMoEMethod
            or not method.enable_flashinfer_trtllm_moe
            or not method.use_flashinfer_trtllm_weight_layout
            or method.load_up_proj_weight_first
            or not layer.moe_runner_config.is_gated
            or layer.num_local_experts != count
            or layer._expert_storage_rank != 0
            or layer._num_local_routed != count
            or layer.weight_loader.__func__ is not FusedMoE.weight_loader
        ):
            raise UnsupportedReshard("unsupported GLM expert backend")
    plan = _plan(modules, layers, mapping, stream, windows, rank, tp, count)
    destinations = {p.untyped_storage().data_ptr() for p in plan.parents.values()}
    if len(destinations) != len(plan.parents) or any(
        name not in plan.parents and p.untyped_storage().data_ptr() in destinations
        for name, p in model.named_parameters(remove_duplicate=False)
    ):
        raise UnsupportedReshard("aliased expert destination")
    return plan


def _plan(modules, layers, mapping, stream, windows, rank, tp, count):
    plan = ExpertPlacement()
    checked = set()
    for path in layers:
        layer = modules[path + ".experts"]
        for dst, src, expert, shard in mapping:
            for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                name = f"{path}.{src}{suffix}"
                key = f"{path}.{dst}{suffix}"
                param = getattr(layer, key.rsplit(".", 1)[1], None)
                if (
                    name not in stream.shapes
                    or getattr(param, "weight_loader", None) != layer.weight_loader
                ):
                    raise UnsupportedReshard(f"unsupported expert input {name}")
                if shard == "w2" or suffix in ("weight_scale_2", "input_scale"):
                    # Down projections would need a READ per row. Scalar input
                    # scales can overwrite the same slot in checkpoint order.
                    plan.staged[name] = (param, key, expert, shard)
                    continue
                shape = stream.shapes[name]
                if (
                    len(shape) != 2
                    or shape[0] % tp
                    or shape[0] // tp * shape[1] <= 8
                    or param.shape != (count, 2 * (shape[0] // tp), shape[1])
                    or stream.dtypes[name] != param.dtype
                    or param.dtype
                    != (torch.uint8 if suffix == "weight" else torch.float8_e4m3fn)
                    or not param.is_contiguous()
                    or getattr(param, "is_transposed", False)
                ):
                    raise UnsupportedReshard(f"unsupported packed destination {key}")
                layout = (param.dtype, param.shape)
                if layout not in checked:
                    _check_layout(param, key, rank, tp)
                    checked.add(layout)
                rows = shape[0] // tp
                plan.parents[key] = param
                plan.windows[name] = RowWindow(shape, rank * rows, rows)
                offset = 0 if shard == "w3" else rows
                plan.direct[name] = param.detach()[expert].narrow(0, offset, rows)
    if (
        not windows.keys() <= plan.direct.keys()
        or len(plan.direct) != len(layers) * count * 4
    ):
        raise UnsupportedReshard("incomplete expert mapping")
    return plan
