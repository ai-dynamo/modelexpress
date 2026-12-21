# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 placement into SGLang's pre-shuffle expert parameters."""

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
    scales: set = field(default_factory=set)
    scale_batches: dict = field(default_factory=dict)

    def install_scales(self, arena, tiny_views):
        """Gather scalar slots only if the entire group has stable tiny views."""
        if not self.scales:
            return 0
        if arena is None or not self.scales.issubset(tiny_views):
            self.scales.clear()
            return 0

        # The byte arena may end with an unrelated one-byte input.
        values = arena[: arena.numel() // 4 * 4].view(torch.float32)
        base = arena.data_ptr()
        for param, names in self.scale_batches.values():
            offsets = [(tiny_views[name].data_ptr() - base) // 4 for name in names]
            indices = torch.tensor(offsets, device=values.device, dtype=torch.long)
            torch.index_select(values, 0, indices, out=param.detach().view(-1))
        return len(self.scales)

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


def _scale_slots(key, expert, shard):
    if shard == "w2":
        return (expert,)
    if key.endswith("input_scale"):
        # Both projections broadcast to the same pair. Last checkpoint entry wins.
        return (2 * expert, 2 * expert + 1)
    return (2 * expert + int(shard == "w1"),)


def _check_scale_layout(param, key, shard, shape):
    scratch = torch.zeros_like(param)
    scratch._sglang_require_global_experts = getattr(
        param, "_sglang_require_global_experts", False
    )
    expert = len(param) - 1
    value = torch.full(shape, 3.0, dtype=param.dtype, device=param.device)
    param.weight_loader(scratch, value, key, expert_id=expert, shard_id=shard)
    expected = torch.zeros_like(param)
    for slot in _scale_slots(key, expert, shard):
        expected.view(-1)[slot] = 3.0
    if not torch.equal(scratch, expected):
        raise UnsupportedReshard("native expert scalar layout differs")


def _plan_scales(plan, stream, count):
    checked = set()
    for name, shape in stream.shapes.items():
        if name not in plan.staged or not name.endswith(
            (".weight_scale_2", ".input_scale")
        ):
            continue
        param, key, expert, shard = plan.staged[name]
        expected = (count,) if shard == "w2" else (count, 2)
        if (
            shape not in ((), (1,))
            or stream.dtypes[name] != torch.float32
            or param.dtype != torch.float32
            or param.shape != expected
            or not param.is_contiguous()
            or not 0 <= expert < count
        ):
            raise UnsupportedReshard(f"unsupported scalar layout for {name}")
        layout = (key.rsplit(".", 1)[-1], shard, shape)
        if layout not in checked:
            _check_scale_layout(param, key, shard, shape)
            checked.add(layout)
        if key not in plan.scale_batches:
            plan.scale_batches[key] = (param, [None] * param.numel())
        _, names = plan.scale_batches[key]
        for slot in _scale_slots(key, expert, shard):
            names[slot] = name
        plan.scales.add(name)
    if any(None in names for _, names in plan.scale_batches.values()):
        raise UnsupportedReshard("incomplete scalar mapping")


def plan_nvfp4_placement(model, stream, windows, rank, tp, *, batch_scales=False):
    from sglang.version import __version__

    if __version__.split("+")[0] != "0.5.22":
        raise UnsupportedReshard("unqualified SGLang expert placement")

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )

    # Logical expert indices are only physical slots for unremapped EP1.
    locations = get_global_expert_location_metadata()
    if getattr(model, "num_fused_shared_experts", 0):
        raise UnsupportedReshard("shared expert mapping")
    modules = dict(model.named_modules())
    layers = sorted({name.rsplit(".experts.", 1)[0] for name in windows})
    if not layers or any(path + ".experts" not in modules for path in layers):
        raise UnsupportedReshard("unmatched expert paths")
    count = modules[layers[0] + ".experts"].num_local_experts
    mapping = FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=count,
    )
    for path in layers:
        layer = modules[path + ".experts"]
        if locations is not None and any(
            locations.logical_to_all_physical(layer.layer_id, i) != [i]
            for i in range(count)
        ):
            raise UnsupportedReshard("remapped experts")
        if batch_scales and (
            layer.scheme is not None
            or layer.quant_config.get_name() != "modelopt_fp4"
            or (
                locations is not None
                and any(
                    locations.logical_to_all_physical(layer.layer_id, i, True) != [i]
                    for i in range(count)
                )
            )
        ):
            raise UnsupportedReshard("unsupported global expert scales")
        method = layer.quant_method
        if (
            type(method) is not ModelOptNvFp4FusedMoEMethod
            or not method.enable_flashinfer_trtllm_moe
            or not method.use_flashinfer_trtllm_weight_layout
            or method.load_up_proj_weight_first
            or not layer.moe_runner_config.is_gated
            or layer.moe_tp_size != tp
            or layer.moe_tp_rank != rank
            or layer.moe_ep_size != 1
            or layer.use_presharded_weights
            or layer.num_local_experts != count
            or layer._expert_storage_rank != 0
            or layer._num_local_routed != count
            or layer.weight_loader.__func__ is not FusedMoE.weight_loader
        ):
            raise UnsupportedReshard("unsupported NVFP4 expert backend")
    plan = _plan(modules, layers, mapping, stream, windows, rank, tp, count)
    if batch_scales:
        _plan_scales(plan, stream, count)
    targets = {**plan.parents, **{k: p for k, (p, _) in plan.scale_batches.items()}}
    destinations = {p.untyped_storage().data_ptr() for p in targets.values()}
    if len(destinations) != len(targets) or any(
        name not in targets and p.untyped_storage().data_ptr() in destinations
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
