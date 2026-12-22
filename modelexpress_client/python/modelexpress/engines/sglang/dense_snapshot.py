# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack non-expert weights and input scales for frozen, doubled-TP NVFP4 loads."""

import hashlib
import json
import logging
import time

import torch

from modelexpress_rl.refit.reshard.types import UnsupportedReshard

from .finalized import check_storage

logger = logging.getLogger(__name__)
_LAYOUT = "nvfp4-dense-doubled-tp-v1"
# SGLang regenerates derived scales when it finalizes the target MoE layers.
_DERIVED = {
    "g1_alphas",
    "g1_alphas_up",
    "g2_alphas",
    "g1_scale_c",
    "w13_input_scale_quant",
    "w2_input_scale_quant",
}
_EXPERT_MATRICES = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
_EXPERT_INPUTS = {
    "w13_input_scale",
    "w13_weight_scale_2",
    "w2_input_scale",
    "w2_weight_scale_2",
}


def _kinds():
    from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
    from sglang.srt.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    return {
        ColumnParallelLinear: "rows",
        MergedColumnParallelLinear: "merged",
        RowParallelLinear: "columns",
        ReplicatedLinear: "replica",
        ParallelLMHead: "vocab",
        VocabParallelEmbedding: "vocab",
        RadixAttention: "attention",
        RMSNorm: "norm",
        LayerNorm: "norm",
        torch.nn.LayerNorm: "norm",
    }


def _route(name, tensor, modules, kinds, tp):
    prefix, _, key = name.rpartition(".")
    owner = modules[prefix]
    kind = kinds.get(type(owner))
    if prefix.endswith(".experts"):
        # The caller has already qualified these modules with nvfp4_finalized.
        if key in _EXPERT_MATRICES or key in _DERIVED:
            return None
        if key in _EXPERT_INPUTS:
            count = owner.w2_weight.size(0)
            shape = (count, 2) if key.startswith("w13_") else (count,)
            if tensor.shape == shape and tensor.dtype == torch.float32:
                return "replica"
    if kind == "norm" and key in ("weight", "bias") and tensor.ndim == 1:
        return "replica"
    if kind == "attention" and key in ("k_scale", "v_scale") and tensor.numel() == 1:
        return "replica"
    # The EP1 router scores every local expert. Never infer replication
    # for an unrecognized matrix just because its size looks plausible.
    if prefix.endswith(".gate") and key in ("weight", "e_score_correction_bias"):
        experts = modules.get(prefix[:-5] + ".experts")
        if experts is not None:
            count, hidden, _ = experts.w2_weight.shape
            if tensor.shape == ((count, hidden) if key == "weight" else (count,)):
                return "replica"
    if key == "weight" and tensor.ndim == 2:
        if kind in ("vocab", "rows", "merged", "columns"):
            group = owner.tp_group
            actual = (
                (0, 1) if group is None else (group.rank_in_group, group.world_size)
            )
            if actual != (torch.distributed.get_rank(), tp) or getattr(
                owner, "use_presharded_weights", False
            ):
                raise UnsupportedReshard(f"unqualified parallel group for {name}")
        rows, cols = tensor.shape
        if (
            kind == "vocab"
            and owner.tp_size == tp
            and owner.org_vocab_size == owner.num_embeddings
            and owner.num_embeddings_padded == rows * tp
        ):
            return "rows"
        if kind in ("rows", "merged", "columns", "replica"):
            expected = (
                rows * (tp if kind in ("rows", "merged") else 1),
                cols * (tp if kind == "columns" else 1),
            )
            if (owner.output_size, owner.input_size) == expected:
                if kind != "merged":
                    return kind
                if list(owner.output_sizes) == [rows * tp // 2] * 2 and rows % 2 == 0:
                    return kind
    raise UnsupportedReshard(
        f"unsupported dense layout {name} ({type(owner).__name__}, {tuple(tensor.shape)})"
    )


def _layout(model, tp, *, source):
    modules = dict(model.named_modules())
    kinds = _kinds()
    entries = {}
    catalog = []
    offset = 0
    for name, tensor in sorted(model.named_parameters()):
        mode = _route(name, tensor, modules, kinds, tp)
        if mode is None:
            continue
        if not tensor.numel() or tensor.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            raise UnsupportedReshard(f"unsupported dense storage for {name}")
        shape = list(tensor.shape)
        copies = 1 if mode == "replica" else 2
        if source and copies == 2:
            axis = int(mode == "columns")
            if shape[axis] % (4 if mode == "merged" else 2):
                raise UnsupportedReshard(f"unaligned partition for {name}")
            shape[axis] //= 2
        size = tensor.nbytes // (copies if source else 1)
        offset = (offset + 15) & ~15
        entries[name] = (tensor.detach(), mode, offset, size)
        catalog.append((name, mode, offset, size, shape, str(tensor.dtype)))
        offset += size * copies
    if not entries:
        raise UnsupportedReshard("no dense inputs")
    check_storage(model, {name: v[0] for name, v in entries.items()})
    digest = hashlib.sha256(json.dumps(catalog).encode()).hexdigest()
    return entries, {
        "layout": _LAYOUT,
        "tp": tp if source else tp // 2,
        "bytes": offset,
        "count": len(entries),
        "digest": digest,
    }


def _slices(tensor, mode):
    if mode == "replica":
        return (tensor,)
    if mode == "merged":
        return tensor.view(2, -1, tensor.shape[1]).chunk(2, dim=1)
    return tensor.chunk(2, dim=int(mode == "columns"))


def _check_device(entries):
    device = torch.device("cuda", torch.cuda.current_device())
    for name, (tensor, *_) in entries.items():
        if tensor.device != device or not tensor.is_contiguous():
            raise UnsupportedReshard(f"unsupported dense device or strides for {name}")
    return device


@torch.no_grad()
def pack_source(model, tp):
    started = time.perf_counter()
    entries, header = _layout(model, tp, source=True)
    device = _check_device(entries)
    packed = torch.empty(header["bytes"], device=device, dtype=torch.uint8)
    for tensor, mode, base, size in entries.values():
        for half, view in enumerate(_slices(tensor, mode)):
            slot = packed.narrow(0, base + half * size, size)
            slot.view(tensor.dtype).view(view.shape).copy_(view)
    torch.cuda.synchronize()
    logger.info(
        "CROSS_TOPOLOGY dense GPU source tensors=%d bytes=%d seconds=%.6f",
        len(entries),
        packed.numel(),
        time.perf_counter() - started,
    )
    return packed, {**header, "addr": packed.data_ptr()}


def _batches(entries, half, capacity, max_descriptors):
    batch = []
    used = 0
    for tensor, mode, base, size in entries.values():
        offset = (used + 15) & ~15
        if size > capacity:
            raise ValueError("dense destination exceeds the staging budget")
        if batch and (offset + size > capacity or len(batch) == max_descriptors):
            yield batch
            batch = []
            offset = 0
        remote = base + (half * size if mode != "replica" else 0)
        batch.append((tensor, remote, offset, size))
        used = offset + size
    if batch:
        yield batch


def _validate(parts, expected):
    if set(parts) != set(range(expected["tp"])):
        raise ValueError("incomplete dense GPU group")
    for rank, part in parts.items():
        header = part.get("dense")
        if not isinstance(header, dict):
            raise TypeError("missing dense snapshot")
        addr = header.get("addr")
        if type(addr) is not int or addr <= 0 or addr + expected["bytes"] > 2**64:
            raise ValueError(f"bad dense GPU registration on rank {rank}")
        if header != {**expected, "addr": addr}:
            raise ValueError(f"dense inventory mismatch on rank {rank}")
        regions = list(part["regions"].values())
        if "packed_down" in part:
            down = part["packed_down"]
            regions.append((down["addr"], down["bytes"]))
        if any(
            start < addr + expected["bytes"] and addr < start + size
            for start, size in regions
        ):
            raise ValueError("overlapping dense and expert regions")


class DenseWeights:
    """Reconstruct the donor inventory independently before writing any parameter."""

    def __init__(self, model, parts, rank, tp):
        if not 0 <= rank < tp or tp != 2 * len(parts):
            raise ValueError("dense snapshot requires doubled TP")
        self.device, self.half = divmod(rank, 2)
        self.entries, expected = _layout(model, tp, source=False)
        _check_device(self.entries)
        _validate(parts, expected)
        self.addr = parts[self.device]["dense"]["addr"]
        self.agent = parts[self.device]["agents"][self.device]

    def prepare(self, stream, peer):
        """Validate the dense path before any rank starts writing expert weights."""
        if peer not in (self.agent, self.agent.encode()):
            raise ValueError("stale dense GPU peer")
        largest = max(item[3] for item in self.entries.values())
        cap = min(
            1 << 30, stream.max_staging_bytes, max(largest, stream.max_batch_bytes)
        )
        if largest > cap:
            raise ValueError("dense parameter exceeds staging budget")
        self.capacity = cap
        self.peer = peer

    @torch.no_grad()
    def install(self, stream):
        from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
        from modelexpress_rl.refit.reshard.transport.nixl import NixlReshardTransport

        started = time.perf_counter()
        manager = stream.manager
        transport = NixlReshardTransport(
            manager,
            {self.agent: self.peer},
            {self.agent: self.device},
            mem_type="VRAM",
            local_mem_type="VRAM",
            timeout_seconds=60,
        )
        cap = self.capacity
        self.scratch = torch.empty(cap, device=stream.device, dtype=torch.uint8)
        torch.cuda.synchronize()
        manager.register_additional_tensors({"mx-dense-window": self.scratch})
        batches = 0
        for batch in _batches(
            self.entries, self.half, cap, stream.max_batch_descriptors
        ):
            reads = [
                ReadDescriptor(
                    self.agent,
                    self.addr + remote,
                    self.scratch.data_ptr() + offset,
                    size,
                )
                for _, remote, offset, size in batch
            ]
            expected = transport.bytes_moved + sum(x.nbytes for x in reads)
            expected_reads = transport.reads_issued + len(reads)
            transport.read(reads)
            if (
                transport.bytes_moved != expected
                or transport.reads_issued != expected_reads
            ):
                raise RuntimeError("incomplete dense GPU read")
            for tensor, _, offset, size in batch:
                view = self.scratch.narrow(0, offset, size).view(tensor.dtype)
                tensor.copy_(view.view_as(tensor))
            torch.cuda.synchronize()
            batches += 1
        manager.deregister_tensors(["mx-dense-window"])
        self.scratch = None
        logger.info(
            "CROSS_TOPOLOGY dense GPU tensors=%d bytes=%d batches=%d seconds=%.6f",
            len(self.entries),
            transport.bytes_moved,
            batches,
            time.perf_counter() - started,
        )
        return transport.bytes_moved
