# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental BF16 Qwen3 TP-to-TP loading with explicit source endpoints.

HTTP carries only immutable metadata. Weight bytes use the existing MX domain
planner and NIXL transport. No discovery, election, refit or disk fallback.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import torch
from modelexpress_rl.refit.reshard.slice_plan import Shard, plan_pull
from modelexpress_rl.refit.reshard.transport.base import ReadDescriptor
from modelexpress_rl.refit.reshard.transport.nixl import NixlReshardTransport
from modelexpress_rl.refit.reshard.types import RecordedCopy

from modelexpress.load_strategy.context import LoadResult
from modelexpress.nixl_transfer import NixlTransferManager

from .adapter import SglangAdapter

logger = logging.getLogger(__name__)
# Also retain buffers on failed transfers: completion may be unknown.
_sessions: list[object] = []
_SCHEMA = "mx.sglang.qwen3.canonical.v1"


def tensor_digest(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def qwen_shapes(config) -> dict[str, tuple[int, ...]]:
    h, intermediate = config.hidden_size, config.intermediate_size
    head = config.head_dim
    shapes = {
        "model.embed_tokens.weight": (config.vocab_size, h),
        "model.norm.weight": (h,),
    }
    if not config.tie_word_embeddings:
        shapes["lm_head.weight"] = (config.vocab_size, h)
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        for name, shape in {
            "self_attn.q_proj.weight": (config.num_attention_heads * head, h),
            "self_attn.k_proj.weight": (config.num_key_value_heads * head, h),
            "self_attn.v_proj.weight": (config.num_key_value_heads * head, h),
            "self_attn.o_proj.weight": (h, config.num_attention_heads * head),
            "self_attn.q_norm.weight": (head,),
            "self_attn.k_norm.weight": (head,),
            "mlp.gate_proj.weight": (intermediate, h),
            "mlp.up_proj.weight": (intermediate, h),
            "mlp.down_proj.weight": (h, intermediate),
            "input_layernorm.weight": (h,),
            "post_attention_layernorm.weight": (h,),
        }.items():
            shapes[prefix + name] = shape
    return shapes


def canonical_shards(model, config, rank: int, tp: int):
    """Unfuse Qwen3's native QKV/gate-up and pack row-parallel shards."""
    if not 0 <= rank < tp:
        raise ValueError("invalid source TP rank")
    if config.num_key_value_heads % tp or config.vocab_size % tp:
        raise ValueError("POC requires evenly sharded KV heads and vocabulary")
    params = dict(model.named_parameters())
    shards = {}
    for name, shape in qwen_shapes(config).items():
        offset = [0] * len(shape)
        if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
            fused_name = name.rsplit(".", 2)[0] + ".qkv_proj.weight"
            sizes = [config.num_attention_heads * config.head_dim // tp] + [
                config.num_key_value_heads * config.head_dim // tp
            ] * 2
            index = {"q_proj": 0, "k_proj": 1, "v_proj": 2}[name.split(".")[-2]]
            tensor = params[fused_name].split(sizes, dim=0)[index]
            offset[0] = rank * sizes[index]
        elif name.endswith(("gate_proj.weight", "up_proj.weight")):
            fused_name = name.rsplit(".", 2)[0] + ".gate_up_proj.weight"
            index = int(name.endswith("up_proj.weight"))
            tensor = params[fused_name].chunk(2, dim=0)[index]
            offset[0] = rank * (shape[0] // tp)
        elif name.endswith(("o_proj.weight", "down_proj.weight")):
            tensor = params[name]
            offset[1] = rank * (shape[1] // tp)
        elif name in ("model.embed_tokens.weight", "lm_head.weight"):
            tensor = params[name]
            # This POC rejects padded vocabularies rather than guessing domains.
            offset[0] = rank * (shape[0] // tp)
        else:
            if rank != 0:
                continue
            tensor = params[name]
        expected = list(shape)
        if len(shape) == 2:
            dim = 1 if name.endswith(("o_proj.weight", "down_proj.weight")) else 0
            expected[dim] //= tp
        if tuple(tensor.shape) != tuple(expected) or tensor.dtype != torch.bfloat16:
            raise ValueError(
                f"unsupported Qwen3 runtime tensor {name}: {tensor.shape}, {tensor.dtype}"
            )
        shards[name] = (tensor.detach().contiguous().clone(), tuple(offset), shape)
    return shards


def validate_domains(shape, shards):
    """Disjoint, in-bounds boxes with exact total volume cover the full tensor."""
    volume = 0
    boxes = []
    for shard in shards:
        if len(shard.shape) != len(shape) or len(shard.shard_offset) != len(shape):
            raise ValueError("source domain rank mismatch")
        box = tuple(
            zip(
                shard.shard_offset,
                (o + n for o, n in zip(shard.shard_offset, shard.shape)),
            )
        )
        if any(
            n <= 0 or lo < 0 or hi > full
            for n, (lo, hi), full in zip(shard.shape, box, shape)
        ):
            raise ValueError("source domain out of bounds")
        if any(
            all(max(a, c) < min(b, d) for (a, b), (c, d) in zip(box, old))
            for old in boxes
        ):
            raise ValueError("overlapping source domains")
        if shard.elsize != 2 or shard.addr <= 0:
            raise ValueError("invalid BF16 source registration")
        boxes.append(box)
        volume += math.prod(shard.shape)
    if volume != math.prod(shape):
        raise ValueError("incomplete source domains")


def plan_tensor(name, tensor, shards):
    validate_domains(tuple(tensor.shape), shards)
    copy = RecordedCopy(
        name, (), name, 0, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype
    )
    runs = plan_pull(
        copy,
        tensor.shape,
        tensor.dtype,
        tensor.element_size(),
        shards,
        buffer_indices=tuple(range(len(shards))),
    )
    return [
        ReadDescriptor(
            shards[r.source_buffer].session,
            shards[r.source_buffer].addr + r.src_byte,
            tensor.data_ptr() + r.dst_byte,
            r.nbytes,
        )
        for r in runs
    ]


def _publish(model, config, adapter, options, identity):
    rank = adapter.get_worker_rank()
    tp = adapter.build_identity().tensor_parallel_size
    shards = canonical_shards(model, config, rank, tp)
    tensors = {name: item[0] for name, item in shards.items()}
    torch.cuda.synchronize()
    manager = NixlTransferManager(
        f"cross-source-{uuid.uuid4().hex}", adapter.get_device_id()
    )
    _sessions.append((manager, tensors))
    manager.initialize()
    metadata = manager.register_tensors(tensors)
    manifest = dict(
        identity,
        rank=rank,
        tp=tp,
        agent=manager.agent_name,
        device=adapter.get_device_id(),
        metadata=base64.b64encode(metadata).decode(),
        tensors={
            name: {
                "shape": list(full),
                "offset": list(offset),
                "local_shape": list(t.shape),
                "addr": t.data_ptr(),
                "digest": tensor_digest(t),
            }
            for name, (t, offset, full) in shards.items()
        },
    )
    payload = json.dumps(manifest).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/manifest":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(
        (options.get("bind_host", "0.0.0.0"), int(options.get("port", 19000)) + rank),
        Handler,
    )
    _sessions.append(server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info(
        "CROSS_TOPOLOGY_SOURCE rank=%d tp=%d tensors=%d bytes=%d",
        rank,
        tp,
        len(tensors),
        sum(t.numel() * t.element_size() for t in tensors.values()),
    )


def _receive(config, adapter, options, identity):
    urls = options.get("source_urls", [])
    if not urls:
        raise ValueError("target requires explicit source_urls")
    manifests = []
    for url in urls:
        with urlopen(url, timeout=15) as response:
            payload = response.read(8 * 1024 * 1024 + 1)
        if len(payload) > 8 * 1024 * 1024:
            raise ValueError("source manifest too large")
        manifest = json.loads(payload)
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("source checkpoint, config or group mismatch")
        manifests.append(manifest)
    if {m["rank"] for m in manifests} != set(range(len(manifests))) or any(
        m["tp"] != len(manifests) for m in manifests
    ):
        raise ValueError("source group must contain each TP rank exactly once")
    shapes = qwen_shapes(config)
    if set().union(*(m["tensors"] for m in manifests)) != set(shapes):
        raise ValueError("source tensor catalog mismatch")
    budget = int(options.get("max_staging_bytes", 2 * 1024**3))
    if sum(math.prod(s) * 2 for s in shapes.values()) > budget:
        raise ValueError("full HF loader inputs exceed staging budget")
    domains = {}
    for name, shape in shapes.items():
        entries = [(m, m["tensors"][name]) for m in manifests if name in m["tensors"]]
        if any(tuple(t["shape"]) != shape for _, t in entries):
            raise ValueError(f"source shape mismatch: {name}")
        domains[name] = [
            Shard(
                tuple(t["offset"]),
                tuple(t["local_shape"]),
                m["agent"],
                int(t["addr"]),
                2,
                t["digest"],
            )
            for m, t in entries
        ]
        validate_domains(shape, domains[name])
    buffers = {
        name: torch.empty(shape, dtype=torch.bfloat16, device=adapter.target_device)
        for name, shape in shapes.items()
    }
    manager = NixlTransferManager(
        f"cross-target-{uuid.uuid4().hex}", adapter.get_device_id()
    )
    session = (manager, buffers)
    _sessions.append(session)
    manager.initialize()
    manager.register_tensors(buffers)
    agents = {
        m["agent"]: manager.add_remote_agent(
            base64.b64decode(m["metadata"], validate=True)
        )
        for m in manifests
    }
    transport = NixlReshardTransport(
        manager,
        agents,
        {m["agent"]: m["device"] for m in manifests},
        timeout_seconds=60,
    )
    start = time.perf_counter()
    for name, tensor in buffers.items():
        transport.read(plan_tensor(name, tensor, domains[name]))
        for shard in domains[name]:
            view = tensor[
                tuple(slice(o, o + n) for o, n in zip(shard.shard_offset, shard.shape))
            ]
            if tensor_digest(view) != shard.digest:
                raise ValueError(f"received shard checksum mismatch: {name}")
    logger.info(
        "CROSS_TOPOLOGY_RECEIVED rank=%d tensors=%d bytes=%d seconds=%.6f verified=true",
        adapter.get_worker_rank(),
        len(buffers),
        transport.bytes_moved,
        time.perf_counter() - start,
    )
    return buffers, session


def load_cross_topology(model, load_config, model_config, device_config, raw_options):
    options = json.loads(raw_options)
    config = model_config.hf_config
    adapter = SglangAdapter(load_config, model_config, device_config)
    native_identity = adapter.build_identity()
    if (
        config.model_type != "qwen3"
        or getattr(model_config, "quantization", None)
        or getattr(config, "quantization_config", None)
        or getattr(config, "attention_bias", False)
        or native_identity.pipeline_parallel_size != 1
        or torch.distributed.get_world_size() != native_identity.tensor_parallel_size
        or model_config.dtype != torch.bfloat16
    ):
        raise ValueError(
            "cross-topology POC supports only dense BF16 Qwen3 with TP, PP=DP=1"
        )
    if (
        options.get("role") not in ("source", "target")
        or not options.get("checkpoint_revision")
        or not options.get("group_id")
    ):
        raise ValueError("role, checkpoint_revision and unique group_id are required")
    config_dict = config.to_dict()
    for key in ("_name_or_path", "_commit_hash", "transformers_version"):
        config_dict.pop(key, None)
    config_digest = hashlib.sha256(
        json.dumps(config_dict, sort_keys=True).encode()
    ).hexdigest()
    identity = {
        "schema": _SCHEMA,
        "config_digest": config_digest,
        "checkpoint_revision": options["checkpoint_revision"],
        "group_id": options["group_id"],
        "shapes": {k: list(v) for k, v in qwen_shapes(config).items()},
    }
    result = LoadResult(value=model, model=model)
    if options["role"] == "source":
        result = adapter.load_via_native(result)
        _publish(result.model, config, adapter, options, identity)
    else:
        buffers, session = _receive(config, adapter, options, identity)
        result = adapter.apply_weight_iter(result, iter(buffers.items()))
        torch.cuda.synchronize()
        session[0].shutdown()
        _sessions.remove(session)
        buffers.clear()
        result = adapter.after_weight_iter_load(result)
        torch.cuda.synchronize()
        states = adapter.all_gather_state("installed")
        if any(state != "installed" for state in states):
            raise RuntimeError("incomplete target installation")
        logger.info(
            "CROSS_TOPOLOGY_INSTALLED rank=%d tp=%d",
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
        )
    return result.model.eval()
