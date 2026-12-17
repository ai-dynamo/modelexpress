# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for compact SGLang checkpoint publications."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from modelexpress.engines.sglang import cross_topology as ct
from modelexpress.engines.sglang import optimized_metadata as meta

IDENTITY = {"group_id": "unit", "checkpoint_revision": "abc", "config_digest": "config"}
URLS = ["0/manifest", "1/manifest"]


def _publish(monkeypatch, mutate=None):
    inputs = [
        ("w", torch.arange(20, dtype=torch.float16).reshape(5, 4)),
        ("bias", torch.ones(1)),
        ("s", torch.tensor(3)),
    ]
    parts = {}
    group = [None, None]
    barrier = Barrier(2, timeout=5)

    def rank_task(rank):
        capture = ct.CheckpointCapture(rank, 2, "cpu", 1024)
        list(capture(reversed(inputs) if rank else inputs))
        manifest = dict(
            IDENTITY,
            rank=rank,
            tp=2,
            catalog=list(capture.catalog.items()),
            agent=f"mx-{rank}",
            device=0,
            memory_type="DRAM",
            metadata="cpu",
            regions=sorted([a.data_ptr(), a.nbytes] for a in capture.arenas),
            finalized={"metadata": "gpu", "rank": rank},
            tensors={
                name: {
                    "shape": shape,
                    "offset": offset,
                    "local_shape": t.shape,
                    "addr": t.data_ptr(),
                    "digest": ct.tensor_digest(t),
                }
                for name, (t, offset, shape) in capture.shards.items()
            },
        )
        if mutate:
            mutate(manifest)

        def gather(state):
            group[rank] = state
            barrier.wait()
            return group

        adapter = SimpleNamespace(all_gather_state=gather)
        before = json.dumps(manifest)
        responses = meta.publish(manifest, adapter)
        assert json.dumps(manifest) == before
        parts.update({f"{rank}{path}": body for path, body in responses.items()})
        return capture

    with ThreadPoolExecutor(2) as pool:
        captures = list(pool.map(rank_task, range(2)))

    def get(url, timeout):
        assert 0 < timeout <= 15
        barrier.wait()
        return io.BytesIO(parts[url])

    monkeypatch.setattr(meta, "urlopen", get)
    return parts, captures


def test_fetch_preserves_source_order_and_verifiable_domains(monkeypatch):
    parts, captures = _publish(monkeypatch)
    assert "catalog" not in json.loads(parts["1/manifest/compact"])
    manifests, specs, shapes, dtypes, domains = meta.fetch(URLS[::-1], 8192, IDENTITY)
    assert list(specs) == ["w", "bias", "s"]
    assert shapes == {"w": (5, 4), "bias": (1,), "s": ()}
    assert dtypes["w"] == torch.float16
    assert [s.shape for s in domains["w"]] == [(2, 4), (3, 4)]
    assert [s.session for s in domains["bias"]] == ["mx-1"]
    assert [s.session for s in domains["s"]] == ["mx-0"]
    for name, shards in domains.items():
        for shard in shards:
            rank = int(shard.session[-1])
            tensor, offset, _ = captures[rank].shards[name]
            assert shard.addr == tensor.data_ptr()
            assert shard.shard_offset == offset
            assert shard.digest == ct.tensor_digest(tensor)
    assert manifests[0]["generation"] == manifests[1]["generation"]
    assert all(m["metadata"] == "cpu" for m in manifests)


def test_gpu_only_skips_cpu_catalog(monkeypatch):
    parts, _ = _publish(monkeypatch)
    manifests, *decoded = meta.fetch(URLS, 8192, IDENTITY, gpu_only=True)
    assert not any(decoded)
    assert all(m["finalized"]["metadata"] == "gpu" for m in manifests)
    for rank in range(2):
        header = json.loads(parts[f"{rank}/manifest/gpu"])
        assert not header.keys() & {"tensors", "catalog", "bindings", "metadata"}


@pytest.mark.parametrize(
    "case", ["mixed", "stale", "duplicate", "identity", "limit", "budget"]
)
def test_rejects_bad_publication(monkeypatch, case):
    parts, _ = _publish(monkeypatch)
    key = "1/manifest/compact"
    bad = json.loads(parts[key])
    if case == "mixed":
        bad["generation"][0] = "old"
    if case == "stale":
        bad["agent"] = "restarted"
    if case == "duplicate":
        bad = json.loads(parts["0/manifest/compact"])
    parts[key] = json.dumps(bad).encode()
    identity = IDENTITY if case != "identity" else dict(IDENTITY, group_id="other")
    with pytest.raises(ValueError):
        meta.fetch(
            URLS,
            16 if case == "limit" else 8192,
            identity,
            max_staging_bytes=39 if case == "budget" else 40,
        )


@pytest.mark.parametrize("case", ["bounds", "catalog"])
def test_rejects_inconsistent_source_state(monkeypatch, case):
    def mutate(manifest):
        if manifest["rank"] == 1:
            if case == "bounds":
                manifest["tensors"]["w"]["addr"] += 1024
            else:
                manifest["catalog"][0][1]["dtype"] = "float32"

    _publish(monkeypatch, mutate)
    with pytest.raises(ValueError, match="arena|publication"):
        meta.fetch(URLS, 8192, IDENTITY)


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"optimized_install": False},
        {"optimized_install": True, "verify_checksums": True},
    ],
)
def test_receive_preserves_native_metadata_policy(monkeypatch, flags):
    class Legacy(Exception):
        pass

    def legacy(*args, **kwargs):
        raise Legacy

    monkeypatch.setattr(ct, "urlopen", legacy)
    monkeypatch.setattr(
        meta, "urlopen", lambda *a, **kw: pytest.fail("unexpected compact fetch")
    )
    opts = dict(flags, source_urls=URLS, optimized_metadata=True)
    adapter = SimpleNamespace(all_gather_state=lambda state: (state,))
    with pytest.raises(ValueError, match="Legacy"):
        ct._receive(adapter, opts, IDENTITY)


def test_receive_validates_generation_before_binding(monkeypatch):
    _publish(monkeypatch)
    adapter = SimpleNamespace(all_gather_state=lambda vote: (vote, (None, "other")))
    opts = {"source_urls": URLS, "optimized_install": True, "optimized_metadata": True}
    with pytest.raises(ValueError, match="different source publications"):
        ct._receive(adapter, opts, IDENTITY)
