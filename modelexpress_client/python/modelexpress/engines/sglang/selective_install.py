# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace dense loader slices on metadata-only parameters before direct reads."""

from copy import deepcopy
from types import SimpleNamespace

import torch

from modelexpress_rl.refit.reshard.geometry import build_lazy_weights, capture_weights
from modelexpress_rl.refit.reshard.slice_plan import plan_pull, pull_metrics
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.types import UnsupportedReshard


def _shadow(module, memo):
    """Isolate loader state, preserving tied weights and rebinding callbacks."""
    for param in module.parameters():
        if type(param) is not torch.nn.Parameter or not param.is_contiguous():
            raise UnsupportedReshard("specialized or noncontiguous parameter")
        memo[id(param)] = torch.nn.Parameter(
            torch.empty_like(param, device="meta"), requires_grad=False
        )
    for buf in module.buffers():
        memo[id(buf)] = buf.to("meta")
    for child in module.modules():
        for attr in vars(child).values():
            if isinstance(attr, torch.Tensor) and id(attr) not in memo:
                memo[id(attr)] = attr.to("meta")
            elif isinstance(
                attr, (torch.distributed.ProcessGroup, torch.Stream, torch.cuda.Stream)
            ):
                memo[id(attr)] = object()
            elif (
                type(attr).__module__ == "sglang.srt.distributed.parallel_state"
                and type(attr).__name__ == "GroupCoordinator"
            ):
                # SGLang's linear layers need the partition, never live
                # collectives or non-copyable process groups during a trace.
                for handle in vars(attr).values():
                    if isinstance(handle, torch.distributed.ProcessGroup):
                        memo[id(handle)] = object()
                memo[id(attr)] = SimpleNamespace(
                    rank_in_group=attr.rank_in_group,
                    world_size=attr.world_size,
                    is_first_rank=attr.is_first_rank,
                    is_last_rank=attr.is_last_rank,
                )

    # A shallow module copy leaves loader caches and bound methods pointing
    # at the live model. Substitute all weight storage before copying metadata.
    twin = deepcopy(module, memo)
    for param in module.parameters():
        vars(memo[id(param)]).update(deepcopy(vars(param), memo))
    return twin


def _structure(model):
    """Direct placement cannot reproduce loader-created state."""

    seen = set()

    def identity(value):
        # Follow nested caches without recursing through cycles or tensors.
        key = id(value)
        if not isinstance(value, (dict, tuple, list, set, frozenset)) or key in seen:
            return key
        seen.add(key)
        if isinstance(value, dict):
            return key, tuple((id(k), identity(v)) for k, v in value.items())
        if isinstance(value, (set, frozenset)):
            return key, frozenset(map(id, value))
        return key, tuple(map(identity, value))

    return [
        (id(module), {k: identity(v) for k, v in vars(module).items()})
        for module in model.modules()
    ]


def plan_install(model, stream, default_loader):
    params = dict(model.named_parameters())
    if not params or not callable(getattr(model, "load_weights", None)):
        raise UnsupportedReshard("no dense weight loader")
    device = next(iter(params.values())).device
    target = torch.device(getattr(stream, "device", device))
    if target.type != device.type or (target.index is not None and target != device):
        raise UnsupportedReshard("offloaded destination storage")
    if any(
        p.device != device
        or not p.numel()
        or p.storage_offset()
        or not p.is_floating_point()
        for p in params.values()
    ):
        raise UnsupportedReshard("unsupported destination storage")
    owners = [p.untyped_storage().data_ptr() for p in params.values()]
    buffers = {b.untyped_storage().data_ptr() for b in model.buffers() if not b.is_meta}
    if len(set(owners)) != len(owners) or buffers.intersection(owners):
        raise UnsupportedReshard("aliased destination storage")
    padding = {}

    def zero_tail(name, owner, view):
        # A padded embedding writes its real rows, then explicitly zeroes
        # the remaining whole rows. Never infer padding from a coverage hole.
        if (
            name not in params
            or name in padding
            or owner.ndim != 2
            or view.ndim != 2
            or view.dtype != owner.dtype
            or not view.is_contiguous()
            or view.shape[1] != owner.shape[1]
            or view.shape[0] >= owner.shape[0]
            or view.storage_offset() + view.numel() != owner.numel()
        ):
            raise UnsupportedReshard("unsupported loader zero fill")
        padding[name] = view.shape[0]

    manifest = [(n, stream.dtypes[n], shape) for n, shape in stream.shapes.items()]
    try:
        twin = _shadow(model, {})
        before = _structure(twin)
        trace = capture_weights(
            twin,
            build_lazy_weights(manifest),
            default_loader,
            strict_order=True,
            on_zero_fill=zero_tail,
        )
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AssertionError,
    ) as exc:
        raise UnsupportedReshard(f"loader cannot trace on meta tensors: {exc}") from exc
    except RuntimeError as exc:
        # Meta kernels cannot materialize data. Propagate unrelated runtime
        # failures (including device errors) through the rank vote.
        if "meta tensor" not in str(exc).lower():
            raise
        raise UnsupportedReshard("loader requires concrete weights") from exc
    if _structure(twin) != before:
        raise UnsupportedReshard("loader modifies model state")
    used = {c.src_name for c in trace.copies}
    unused = set(stream.shapes) - used
    if unused:
        # Some loaders skip checkpoint aliases of an already loaded weight.
        # Require the actual same Parameter and matching checkpoint geometry.
        aliases = dict(model.named_parameters(remove_duplicate=False))
        loaded = {
            (id(aliases[n]), tuple(stream.shapes[n]), stream.dtypes[n])
            for n in used
            if n in aliases
        }
        unused = {
            n
            for n in unused
            if n not in aliases
            or (id(aliases[n]), tuple(stream.shapes[n]), stream.dtypes[n]) not in loaded
        }
    if trace.unsupported or trace.unattributed or unused:
        raise UnsupportedReshard("incomplete source trace")

    ranges = {name: [] for name in params}
    reads = []
    for c in trace.copies:
        if c.param_name not in params:
            raise UnsupportedReshard("loader writes auxiliary buffers")
        param = params[c.param_name]
        shards = stream.domains[c.src_name]
        if any(
            op in {"zero_", "to", "float", "half", "bfloat16", "double"}
            for op, _, _ in c.op_chain
        ):
            raise UnsupportedReshard("loader transforms checkpoint values")
        if c.epilogue or c.dest_dtype != param.dtype:
            raise UnsupportedReshard("destination requires conversion")
        # A transpose can expand to one descriptor per element.
        count, size = pull_metrics(
            c,
            stream.shapes[c.src_name],
            stream.dtypes[c.src_name],
            param.element_size(),
            shards,
        )
        if count > len(shards) and size == count * param.element_size():
            raise UnsupportedReshard("elementwise transfer")
        for run in plan_pull(
            c,
            stream.shapes[c.src_name],
            stream.dtypes[c.src_name],
            param.element_size(),
            shards,
            buffer_indices=tuple(range(len(shards))),
        ):
            shard = shards[run.source_buffer]
            ranges[c.param_name].append((run.dst_byte, run.nbytes))
            reads.append(
                ReadDescriptor(
                    shard.session,
                    shard.addr + run.src_byte,
                    param.data_ptr() + run.dst_byte,
                    run.nbytes,
                )
            )

    for name, rows in padding.items():
        param = params[name]
        size = rows * param.shape[1] * param.element_size()
        ranges[name].append((param.nbytes - size, size))

    # Every byte must come from one read or one observed zero fill.
    for name, param in params.items():
        cursor = 0
        for offset, size in sorted(ranges[name]):
            if offset != cursor or size <= 0:
                raise UnsupportedReshard("non-exclusive destination coverage")
            cursor += size
        if cursor != param.numel() * param.element_size():
            raise UnsupportedReshard("incomplete destination coverage")
    return params, reads, padding


@torch.no_grad()
def install(stream, params, reads, padding):
    # Keep the destinations reachable through the session on uncertain completion.
    stream.pending = params
    torch.cuda.synchronize()
    stream.manager.register_additional_tensors(params)
    for name, rows in padding.items():
        params[name][-rows:].zero_()
    for i in range(0, len(reads), stream.max_batch_descriptors):
        stream._read_batch(reads[i : i + stream.max_batch_descriptors])
    torch.cuda.synchronize()
    stream.manager.deregister_tensors(list(params))
    stream.pending = None
    stream.complete = True
