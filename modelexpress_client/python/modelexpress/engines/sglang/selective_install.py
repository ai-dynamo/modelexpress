# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace dense loader slices on metadata-only parameters before direct reads."""

from copy import copy

import torch
from modelexpress_rl.refit.reshard.geometry import capture_geometry
from modelexpress_rl.refit.reshard.slice_plan import plan_pull
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.types import UnsupportedReshard


def _shadow(module, memo):
    """Copy only the module tree and weight metadata used by the dense loader."""
    # A tied LM head and embedding must remain the same module in the trace.
    if module in memo:
        return memo[module]
    twin = copy(module)
    memo[module] = twin
    twin._modules = {
        name: _shadow(child, memo) if child is not None else None
        for name, child in module._modules.items()
    }
    twin._buffers = {
        name: buf.to("meta") if buf is not None else None
        for name, buf in module._buffers.items()
    }
    twin._parameters = {}
    for name, param in module._parameters.items():
        if param is None:
            twin._parameters[name] = None
            continue
        if type(param) is not torch.nn.Parameter or not param.is_contiguous():
            raise UnsupportedReshard("specialized or noncontiguous parameter")
        shadow = torch.nn.Parameter(
            torch.empty_like(param, device="meta"), requires_grad=False
        )
        shadow.__dict__.update(vars(param))
        loader = getattr(param, "weight_loader", None)
        if getattr(loader, "__self__", None) is module:
            shadow.weight_loader = loader.__func__.__get__(twin)
        twin._parameters[name] = shadow
    return twin


def plan_install(model, stream, default_loader):
    params = dict(model.named_parameters())
    owners = [p.untyped_storage().data_ptr() for p in params.values()]
    if len(set(owners)) != len(owners):
        raise UnsupportedReshard("aliased destination storage")
    manifest = [(n, stream.dtypes[n], shape) for n, shape in stream.shapes.items()]
    trace = capture_geometry(_shadow(model, {}), manifest, default_loader)
    unused = set(stream.shapes) - {c.src_name for c in trace.copies}
    # The checkpoint can contain both names even when SGLang only loads
    # the embedding. Require an actual tied module, not just a config hint.
    if (
        unused == {"lm_head.weight"}
        and "model.embed_tokens.weight" in params
        and model.lm_head is model.model.embed_tokens
    ):
        unused.clear()
    if trace.unsupported or trace.unattributed or unused:
        raise UnsupportedReshard("incomplete source trace")

    ranges = {name: [] for name in params}
    reads = []
    for c in trace.copies:
        param = params[c.param_name]
        shards = stream.domains[c.src_name]
        if c.epilogue or c.dest_dtype != param.dtype:
            raise UnsupportedReshard("destination requires conversion")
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

    # Reject padding, holes and multiple writes before registering live parameters.
    for name, param in params.items():
        cursor = 0
        for offset, size in sorted(ranges[name]):
            if offset != cursor or size <= 0:
                raise UnsupportedReshard("non-exclusive destination coverage")
            cursor += size
        if cursor != param.numel() * param.element_size():
            raise UnsupportedReshard("incomplete destination coverage")
    return params, reads


def install(stream, params, reads):
    # Keep the destinations reachable through the session on uncertain completion.
    stream.pending = params
    torch.cuda.synchronize()
    stream.manager.register_additional_tensors(params)
    for i in range(0, len(reads), stream.max_batch_descriptors):
        stream.transport.read(reads[i : i + stream.max_batch_descriptors])
    torch.cuda.synchronize()
    stream.manager.deregister_tensors(list(params))
    stream.pending = None
    stream.complete = True
