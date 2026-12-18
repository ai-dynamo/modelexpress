# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP4 → TP8 non-expert GPU snapshot for the qualified GLM-5.3 layout."""

import hashlib
import json
import logging
import time

import torch

logger = logging.getLogger(__name__)
_LAYOUT = "glm53-dense-tp4-to-tp8-v1"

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


def _route(name):
    if ".mlp.experts." in name:
        field = name.rsplit(".", 1)[1]
        if field in _DERIVED or field in _EXPERT_MATRICES:
            return None
        if field in _EXPERT_INPUTS:
            return "replica"
    elif name in ("lm_head.weight", "model.embed_tokens.weight") or name.endswith(
        (".self_attn.kv_b_proj.weight", ".self_attn.q_b_proj.weight")
    ):
        return "rows"
    elif name.endswith((".down_proj.weight", ".self_attn.o_proj.weight")):
        return "columns"
    elif name.endswith(".gate_up_proj.weight"):
        return "gate_up"
    elif name == "model.norm.weight" or name.endswith(
        (
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            ".mlp.gate.e_score_correction_bias",
            ".mlp.gate.weight",
            ".self_attn.attn_mha.k_scale",
            ".self_attn.attn_mha.v_scale",
            ".self_attn.attn_mqa.k_scale",
            ".self_attn.attn_mqa.v_scale",
            ".self_attn.fused_qkv_a_proj_with_mqa.weight",
            ".self_attn.indexer.k_norm.bias",
            ".self_attn.indexer.k_norm.weight",
            ".self_attn.indexer.wk_weights_proj.weight",
            ".self_attn.indexer.wq_b.weight",
            ".self_attn.kv_a_layernorm.weight",
            ".self_attn.q_a_layernorm.weight",
        )
    ):
        return "replica"
    raise ValueError(f"unqualified GLM parameter {name}")


def _layout(model, *, source):
    entries = {}
    catalog = []
    offset = 0
    for name, tensor in sorted(model.named_parameters()):
        mode = _route(name)
        if not mode:
            continue
        shape = list(tensor.shape)
        if not tensor.numel():
            raise ValueError(f"empty GLM parameter {name}")
        copies = 1 if mode == "replica" else 2
        if copies == 2:
            axis = int(mode == "columns")
            if len(shape) != 2 or (source and shape[axis] % 2):
                raise ValueError(f"invalid GLM partition for {name}")
            if source:
                shape[axis] //= 2
            if mode == "gate_up" and shape[0] % 2:
                raise ValueError("invalid fused gate/up rows")
        size = tensor.nbytes // (copies if source else 1)
        offset = (offset + 15) & ~15
        entries[name] = (tensor.detach(), mode, offset, size)
        catalog.append((name, mode, offset, size, shape, str(tensor.dtype)))
        offset += size * copies
    digest = hashlib.sha256(json.dumps(catalog).encode()).hexdigest()
    return entries, {
        "layout": _LAYOUT,
        "bytes": offset,
        "count": len(entries),
        "digest": digest,
    }


def _slices(tensor, mode):
    if mode == "replica":
        return (tensor,)
    if mode == "gate_up":
        return tensor.view(2, -1, tensor.shape[1]).chunk(2, dim=1)
    return tensor.chunk(2, dim=int(mode == "columns"))


@torch.no_grad()
def pack_source(model):
    """Pack each TP4 slot into contiguous TP8 chunks, replicated inputs once."""
    start = time.perf_counter()
    entries, header = _layout(model, source=True)
    packed = torch.empty(header["bytes"], device="cuda", dtype=torch.uint8)
    for tensor, mode, base, size in entries.values():
        for half, view in enumerate(_slices(tensor, mode)):
            slot = packed.narrow(0, base + half * size, size)
            slot.view(tensor.dtype).view(view.shape).copy_(view)
    torch.cuda.synchronize()
    logger.info(
        "CROSS_TOPOLOGY dense GPU source tensors=%d bytes=%d seconds=%.6f",
        len(entries),
        packed.numel(),
        time.perf_counter() - start,
    )
    return packed, {**header, "addr": packed.data_ptr()}


def _batches(entries, half, capacity, max_descriptors):
    batch = []
    used = 0
    for tensor, mode, base, size in entries.values():
        offset = (used + 15) & ~15
        if size > capacity:
            raise ValueError("GLM destination exceeds the staging budget")
        if batch and (offset + size > capacity or len(batch) == max_descriptors):
            yield batch
            batch = []
            offset = 0
        remote = base + (half * size if mode != "replica" else 0)
        batch.append((tensor, remote, offset, size))
        used = offset + size
    if batch:
        yield batch


def _validate(headers, expected):
    if set(headers) != set(range(4)):
        raise ValueError("incomplete dense GPU group")
    for rank, header in headers.items():
        addr = header.get("addr")
        if type(addr) is not int or addr <= 0 or addr + expected["bytes"] > 2**64:
            raise ValueError(f"bad dense GPU registration on rank {rank}")
        if header != {**expected, "addr": addr}:
            raise ValueError(f"dense GLM inventory mismatch on rank {rank}")


class DenseWeights:
    """Read the non-expert parameters and expert scalar inputs from VRAM.

    The source packs TP8 slices ahead of publication. The target builds the
    same catalog independently from its own model, then reads one bounded
    window at a time. The native post-load pass regenerates MLA buffers.
    """

    def __init__(self, model, parts, rank):
        if not 0 <= rank < 8:
            raise ValueError("expected a TP8 target")
        self.device, self.half = divmod(rank, 2)
        self.entries, expected = _layout(model, source=False)
        # 1,237 replicas (including expert scales) and 392 sharded tensors.
        if len(self.entries) != 1629:
            raise ValueError("incomplete GLM-5.3 parameter inventory")
        storages = set()
        for name, (tensor, _, _, _) in self.entries.items():
            ptr = tensor.untyped_storage().data_ptr()
            if (
                not tensor.is_cuda
                or tensor.device.index != torch.cuda.current_device()
                or not tensor.is_contiguous()
                or ptr in storages
            ):
                raise ValueError(f"unsupported dense destination {name}")
            storages.add(ptr)
        if any(
            name not in self.entries and tensor.untyped_storage().data_ptr() in storages
            for name, tensor in model.named_parameters(remove_duplicate=False)
        ):
            raise ValueError("aliased dense destination")
        headers = {i: part["dense"] for i, part in parts.items()}
        _validate(headers, expected)
        self.addr = headers[self.device]["addr"]
        self.agent = parts[self.device]["agents"][self.device]

    def prepare(self, stream, peer):
        """Validate the dense path before any rank starts writing expert weights."""
        if peer not in (self.agent, self.agent.encode()):
            raise ValueError("stale dense GPU peer")
        largest = max(item[3] for item in self.entries.values())
        cap = min(stream.max_staging_bytes, max(largest, stream.max_batch_bytes))
        if largest > cap:
            raise ValueError("dense GLM parameter exceeds staging budget")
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
