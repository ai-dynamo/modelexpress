# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from modelexpress.engines.sglang.cross_topology import (
    canonical_shards,
    plan_tensor,
    qwen_shapes,
    validate_domains,
)
from modelexpress_rl.refit.reshard.slice_plan import Shard
from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport


def fixture_model(rank, tp, config, weights):
    params = {}
    for name, weight in weights.items():
        if weight.ndim == 1:
            params[name] = weight.clone()
        elif name.endswith(("o_proj.weight", "down_proj.weight")):
            params[name] = weight.chunk(tp, dim=1)[rank].clone()
        else:
            params[name] = weight.chunk(tp, dim=0)[rank].clone()
    for prefix, names, fused in [
        ("model.layers.0.self_attn.", ["q_proj", "k_proj", "v_proj"], "qkv_proj"),
        ("model.layers.0.mlp.", ["gate_proj", "up_proj"], "gate_up_proj"),
    ]:
        params[prefix + fused + ".weight"] = torch.cat(
            [params.pop(prefix + n + ".weight") for n in names]
        )
    return SimpleNamespace(named_parameters=lambda: params.items())


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("tied", [False, True])
def test_runtime_shards_reconstruct_checkpoint(tp, tied):
    config = SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        head_dim=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=1,
        vocab_size=32,
        tie_word_embeddings=tied,
    )
    weights = {
        name: torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32)
        .reshape(shape)
        .to(torch.bfloat16)
        for name, shape in qwen_shapes(config).items()
    }
    sources = [
        canonical_shards(fixture_model(r, tp, config, weights), config, r, tp)
        for r in range(tp)
    ]
    transport = InMemoryReferenceTransport()
    for name, expected in weights.items():
        domains = [
            Shard(offset, tuple(t.shape), str(rank), t.data_ptr(), t.element_size())
            for rank, source in enumerate(sources)
            if name in source
            for t, offset, _ in [source[name]]
        ]
        target = torch.full_like(expected, float("nan"))
        transport.read(plan_tensor(name, target, domains))
        torch.testing.assert_close(target, expected, rtol=0, atol=0)
    assert transport.bytes_moved == sum(
        t.numel() * t.element_size() for t in weights.values()
    )


@pytest.mark.parametrize(
    "domains,error",
    [
        ([Shard((0, 0), (2, 4), "a", 1, 2)], "incomplete"),
        (
            [Shard((0, 0), (3, 4), "a", 1, 2), Shard((2, 0), (2, 4), "b", 2, 2)],
            "overlapping",
        ),
        ([Shard((0, 0), (5, 4), "a", 1, 2)], "out of bounds"),
        ([Shard((0,), (4,), "a", 1, 2)], "rank mismatch"),
        ([Shard((0, 0), (4, 4), "a", 1, 4)], "invalid BF16"),
    ],
)
def test_invalid_coverage_rejected(domains, error):
    with pytest.raises(ValueError, match=error):
        validate_domains((4, 4), domains)


def test_receive_verifies_checksum_and_rejects_corruption(monkeypatch):
    import base64
    import io
    import json

    from modelexpress.engines.sglang import cross_topology as cross

    source = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    shards = [source[:2].clone(), source[2:].clone()]
    manifests = []
    for rank, shard in enumerate(shards):
        manifests.append(
            {
                "schema": "test",
                "rank": rank,
                "tp": 2,
                "agent": str(rank),
                "device": rank,
                "metadata": base64.b64encode(b"metadata").decode(),
                "tensors": {
                    "weight": {
                        "shape": [4, 4],
                        "offset": [rank * 2, 0],
                        "local_shape": [2, 4],
                        "addr": shard.data_ptr(),
                        "digest": cross.tensor_digest(shard),
                    }
                },
            }
        )
    monkeypatch.setattr(cross, "qwen_shapes", lambda config: {"weight": (4, 4)})
    monkeypatch.setattr(
        cross,
        "urlopen",
        lambda url, timeout: io.BytesIO(json.dumps(manifests[int(url)]).encode()),
    )

    class Manager:
        def __init__(self, *args):
            pass

        def initialize(self):
            pass

        def register_tensors(self, buffers):
            pass

        def add_remote_agent(self, metadata):
            return "remote"

    monkeypatch.setattr(cross, "NixlTransferManager", Manager)
    monkeypatch.setattr(
        cross,
        "NixlReshardTransport",
        lambda *args, **kwargs: InMemoryReferenceTransport(),
    )
    adapter = SimpleNamespace(
        target_device="cpu", get_device_id=lambda: 0, get_worker_rank=lambda: 0
    )
    options = {"source_urls": ["0", "1"]}
    original_sessions = len(cross._sessions)
    try:
        buffers, _ = cross._receive(None, adapter, options, {"schema": "test"})
        torch.testing.assert_close(buffers["weight"], source, rtol=0, atol=0)
        shards[1].zero_()
        with pytest.raises(ValueError, match="checksum mismatch"):
            cross._receive(None, adapter, options, {"schema": "test"})
        with pytest.raises(ValueError, match="staging budget"):
            cross._receive(
                None, adapter, dict(options, max_staging_bytes=1), {"schema": "test"}
            )
        with pytest.raises(ValueError, match="checkpoint, config or group mismatch"):
            cross._receive(None, adapter, options, {"schema": "wrong"})
        manifests[1]["rank"] = 0
        with pytest.raises(ValueError, match="each TP rank exactly once"):
            cross._receive(None, adapter, options, {"schema": "test"})
    finally:
        del cross._sessions[original_sessions:]
