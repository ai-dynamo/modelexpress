# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for compact SGLang checkpoint publications."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from modelexpress.cross_topology import optimized_metadata as meta
from modelexpress.cross_topology import transfer as ct

IDENTITY = {"group_id": "unit", "checkpoint_revision": "abc", "config_digest": "config"}
ENDPOINTS = ["0", "1"]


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
            result = group.copy()
            barrier.wait()
            return result

        adapter = SimpleNamespace(all_gather_state=gather)
        before = json.dumps(manifest)
        responses = meta.publish(manifest, adapter)
        assert json.dumps(manifest) == before
        parts.update({f"{rank}{path}": body for path, body in responses.items()})
        return capture

    with ThreadPoolExecutor(2) as pool:
        captures = list(pool.map(rank_task, range(2)))

    def get(self, endpoint, group, limit, representation, timeout):
        assert 0 < timeout <= 15
        barrier.wait()
        return parts[endpoint + representation]

    monkeypatch.setattr(ct.CheckpointReads, "read", get)
    return parts, captures


def test_fetch_preserves_source_order_and_verifiable_domains(monkeypatch):
    parts, captures = _publish(monkeypatch)
    assert "catalog" not in json.loads(parts["1compact-v2"])
    manifests, specs, shapes, dtypes, domains = meta.fetch(
        ENDPOINTS[::-1], 8192, IDENTITY, reads=ct.CheckpointReads()
    )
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


def test_frozen_publication_retains_checked_input_catalog(monkeypatch):
    _publish(monkeypatch)
    manifests, *_, domains = meta.fetch(
        ENDPOINTS, 8192, IDENTITY, reads=ct.CheckpointReads()
    )
    assert domains
    assert all(m["finalized"]["metadata"] == "gpu" for m in manifests)


@pytest.mark.parametrize(
    "case", ["mixed", "stale", "duplicate", "identity", "limit", "budget"]
)
def test_rejects_bad_publication(monkeypatch, case):
    parts, _ = _publish(monkeypatch)
    key = "1compact-v2"
    bad = json.loads(parts[key])
    if case == "mixed":
        bad["generation"][0] = "old"
    if case == "stale":
        bad["agent"] = "restarted"
    if case == "duplicate":
        bad = json.loads(parts["0compact-v2"])
    parts[key] = json.dumps(bad).encode()
    identity = IDENTITY if case != "identity" else dict(IDENTITY, group_id="other")
    with pytest.raises(ValueError):
        meta.fetch(
            ENDPOINTS,
            16 if case == "limit" else 8192,
            identity,
            reads=ct.CheckpointReads(),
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
        meta.fetch(ENDPOINTS, 8192, IDENTITY, reads=ct.CheckpointReads())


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

    monkeypatch.setattr(ct, "_read_manifest", legacy)
    monkeypatch.setattr(
        meta, "fetch", lambda *a, **kw: pytest.fail("unexpected compact fetch")
    )
    opts = dict(flags, source_endpoints=ENDPOINTS, optimized_metadata=True)
    adapter = SimpleNamespace(all_gather_state=lambda state: (state,))
    with pytest.raises(ValueError, match="Legacy"):
        ct._receive(adapter, opts, IDENTITY)


def test_receive_validates_generation_before_binding(monkeypatch):
    _publish(monkeypatch)
    adapter = SimpleNamespace(all_gather_state=lambda vote: (vote, (None, "other")))
    opts = {
        "source_endpoints": ENDPOINTS,
        "optimized_install": True,
        "optimized_metadata": True,
    }
    with pytest.raises(ValueError, match="different source publications"):
        ct._receive(adapter, opts, IDENTITY)


def test_cache_budget_keeps_host_arenas():
    arenas = [torch.arange(n, dtype=torch.uint8) for n in (16, 32, 8)]
    registrations = {str(i): a for i, a in enumerate(arenas)}
    regions = ct._cache_arenas(arenas, registrations, 24, "cpu")
    assert len(regions) == 2
    assert "cache-1" not in registrations
    for (host, mirror, size), i in zip(regions, (0, 2)):
        assert host == registrations[str(i)].data_ptr()
        cached = registrations[f"cache-{i}"]
        assert mirror == cached.data_ptr() != host
        assert size == cached.nbytes and torch.equal(cached, arenas[i])


@pytest.mark.parametrize("value", [-1, 1.2, True, "64"])
def test_cache_policy(value):
    with pytest.raises(TypeError, match="gpu_cache_bytes"):
        ct._features({"optimized_install": True, "gpu_cache_bytes": value})


def test_cache_requires_compact_opt_in():
    options = {"gpu_cache_bytes": 1024}
    assert ct._features(options)["gpu_cache_bytes"] == 0
    options["optimized_install"] = True
    with pytest.raises(ValueError, match="compact"):
        ct._features(options)
    options["optimized_metadata"] = True
    assert ct._features(options)["gpu_cache_bytes"] == 1024
    with pytest.raises(ValueError, match="finalized"):
        ct._features(dict(options, finalized_experts=True))


@pytest.mark.parametrize(
    "case", ["device", "unregistered", "size", "duplicate", "address"]
)
def test_cache_rejects_bad_ranges(monkeypatch, case):
    def mutate(part):
        host, size = part["regions"][0]
        region = [host, 8192, size]
        cache = part["gpu_cache"] = {"device": 0, "regions": [region]}
        if case == "device":
            cache["device"] = -1
        elif case == "unregistered":
            region[0] += 1
        elif case == "size":
            region[2] -= 1
        elif case == "duplicate":
            cache["regions"].append(region)
        else:
            region[1] = 0

    _publish(monkeypatch, mutate)
    with pytest.raises(ValueError, match="cache|arena"):
        meta.fetch(ENDPOINTS, 8192, IDENTITY, reads=ct.CheckpointReads())


def test_cached_and_host_shards_share_one_transport(monkeypatch):
    monkeypatch.delenv("MX_RESHARD_SERIAL_READS", raising=False)
    import ctypes
    from unittest.mock import Mock

    # Stand in for a device allocation with a distinct, readable CPU buffer.
    mirror = torch.empty(1024, dtype=torch.uint8)

    def mutate(part):
        part["metadata"] = "YWJj"
        if part["rank"] == 0:
            host, size = part["regions"][0]
            ctypes.memmove(mirror.data_ptr(), host, size)
            part["gpu_cache"] = {
                "device": 3,
                "regions": [[host, mirror.data_ptr(), size]],
            }

    _, captures = _publish(monkeypatch, mutate)
    manager = Mock()
    manager.add_remote_agent.side_effect = ["mx-0", "mx-1"]
    manager.await_read_batches.return_value = (40, 2, 0)
    monkeypatch.setattr(ct, "NixlTransferManager", lambda *args: manager)
    adapter = SimpleNamespace(
        all_gather_state=lambda state: (state,),
        get_device_id=lambda: 0,
        get_target_device=lambda: "cpu",
    )
    opts = {
        "source_endpoints": ENDPOINTS,
        "optimized_install": True,
        "optimized_metadata": True,
    }
    stream = ct._receive(adapter, opts, IDENTITY)
    dest = torch.empty((5, 4), dtype=torch.float16)
    stream._read_views([("w", dest)])
    calls = [c.kwargs for c in manager.post_read_batch.call_args_list]
    assert [
        (c["remote_agent_name"], c["mem_type"], c["ranges"][0][-1]) for c in calls
    ] == [("mx-0", "VRAM", 3), ("mx-1", "DRAM", 0)]
    for c in calls:
        assert c["local_mem_type"] == "VRAM"
        for src, dst, nbytes, _ in c["ranges"]:
            ctypes.memmove(dst, src, nbytes)
    assert torch.equal(dest, torch.arange(20, dtype=torch.float16).reshape(5, 4))
    scalar = stream.domains["s"][0]
    assert (
        scalar.addr
        == mirror.data_ptr()
        + captures[0].shards["s"][0].data_ptr()
        - captures[0].arenas[0].data_ptr()
    )


def test_compact_fetch_keeps_worker_leases_until_transfer_finishes(monkeypatch):
    from contextlib import ExitStack

    from modelexpress.metadata.worker_server import WorkerGrpcServer

    with monkeypatch.context() as patch:
        parts, captures = _publish(patch)
    with ExitStack() as cleanup:
        workers = []
        endpoints = []
        for rank in range(len(captures)):
            worker = WorkerGrpcServer(
                [],
                IDENTITY["group_id"],
                bind_host="127.0.0.1",
                checkpoint_manifests={"compact-v2": parts[f"{rank}compact-v2"]},
            )
            cleanup.callback(worker.stop)
            endpoints.append(f"127.0.0.1:{worker.start()}")
            workers.append(worker)
        reads = ct.CheckpointReads()
        cleanup.callback(reads.close)
        manifests, *_ = meta.fetch(endpoints, 8192, IDENTITY, reads=reads)
        assert [m["rank"] for m in manifests] == [0, 1]
        for worker in workers:
            with pytest.raises(TimeoutError):
                worker.drain_tensor_reads(0)
        reads.close()
        for worker in workers:
            worker.drain_tensor_reads(0)


@pytest.mark.parametrize(
    "proj", ["w1", "w2", "w3", "gate_proj", "down_proj", "up_proj"]
)
def test_cache_omits_only_finalized_matrices(monkeypatch, proj):
    from modelexpress.cross_topology import capture
    from modelexpress.engines.sglang.expert_rows import cache_input

    monkeypatch.setattr(capture, "_CAPTURE_CHUNK_BYTES", 1024)
    prefix = f"net.7.ffn.experts.0.{proj}"
    inputs = [
        (f"{prefix}.{name}", torch.ones(2))
        for name in (
            "weight",
            "input_scale",
            "weight_scale",
            "weight_scale_2",
            "weight_packed",
        )
    ]
    buf = ct.CheckpointCapture(0, 1, "cpu", 2048, cache_filter=cache_input)
    list(buf(inputs))
    assert len(buf.arenas) == 2 and len(buf.cache_arenas) == 1
    mirror = buf.cache_arenas[0]
    for name, expected in inputs:
        shard = buf.shards[name][0]
        assert torch.equal(shard, expected)
        in_cache = (
            mirror.data_ptr() <= shard.data_ptr() < mirror.data_ptr() + mirror.nbytes
        )
        assert in_cache == name.endswith(("input_scale", "weight_scale_2"))


@pytest.mark.parametrize("missing", [False, True])
def test_gpu_only_rejects_partial_coverage_before_direct_writes(monkeypatch, missing):
    import sys
    from unittest.mock import Mock

    from modelexpress.engines.sglang import cross_topology as cross
    from modelexpress.engines.sglang import selective_install

    def mutate(part):
        part["metadata"] = "YWJj"
        if not missing or not part["rank"]:
            host, size = part["regions"][0]
            part["gpu_cache"] = {"device": 0, "regions": [[host, 4096, size]]}

    _publish(monkeypatch, mutate)
    manager = Mock()
    manager.add_remote_agent.side_effect = ["mx-0", "mx-1"]
    monkeypatch.setattr(ct, "NixlTransferManager", lambda *args: manager)
    adapter = SimpleNamespace(
        all_gather_state=lambda state: (state,),
        get_device_id=lambda: 0,
        get_target_device=lambda: "cpu",
    )
    opts = {
        "source_endpoints": ENDPOINTS,
        "optimized_install": True,
        "optimized_metadata": True,
        "gpu_only": True,
    }
    stream = ct._receive(adapter, opts, IDENTITY)
    stream.dtypes = dict.fromkeys(stream.shapes, torch.float32)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_loader.weight_utils",
        SimpleNamespace(default_weight_loader=Mock()),
    )
    monkeypatch.setattr(selective_install, "plan_install", lambda *_: ({}, [], {}))
    write = Mock()
    monkeypatch.setattr(selective_install, "install", write)
    if missing:
        with pytest.raises(RuntimeError, match="GPU coverage"):
            cross._try_selective_install(adapter, None, stream, None)
        write.assert_not_called()
    else:
        assert cross._try_selective_install(adapter, None, stream, None)
        write.assert_called_once()


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_tiled_cache_preserves_cpu_and_slices(tp):
    from unittest.mock import Mock

    from modelexpress.engines.sglang import selective_install
    from modelexpress_rl.refit.reshard.transport.base import InMemoryReferenceTransport

    w = torch.arange(13 * 16, dtype=torch.float32).view(13, 16)
    refs = []
    parts = []
    for rank in range(2):
        buf = ct.CheckpointCapture(rank, 2, "cpu", 4096)
        list(buf([("matrix", w)]))
        regs = {}
        regions = ct._cache_arenas(buf.cache_arenas, regs, 4096, "cpu")
        tiles = ct._tile_cached_columns(buf, regs, {"matrix": (13, 8)}, 4)
        assert tiles == {"matrix": 4}
        local, offset, _ = buf.shards["matrix"]
        assert torch.equal(local, w.narrow(0, offset[0], local.shape[0]))
        refs.append((buf, regs))
        parts.append(
            {
                "rank": rank,
                "agent": f"agent{rank}",
                "catalog": list(buf.catalog.items()),
                "catalog_hash": meta._digest(list(buf.catalog.items())),
                "regions": [[a.data_ptr(), a.nbytes] for a in buf.arenas],
                "bindings": [[0, local.data_ptr(), None]],
                "gpu_cache": {
                    "device": rank,
                    "regions": regions,
                    "column_tiles": tiles,
                },
            }
        )
    _, shapes, dtypes, domains = meta._decode(parts, 4096)
    for rank in range(tp):

        class RowParallel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.matrix = torch.nn.Parameter(
                    torch.zeros(13, 16 // tp), requires_grad=False
                )

            def load_weights(self, weights, rank=rank):
                for name, x in weights:
                    self.matrix.weight_loader(
                        self.matrix, x.narrow(1, rank * (16 // tp), 16 // tp)
                    )

        def load(param, x):
            param.data.copy_(x)

        model = RowParallel()
        stream = ct.ReceivedWeights(Mock(), shapes, dtypes, domains)
        stream.transport = InMemoryReferenceTransport()
        _, reads, padding = selective_install.plan_install(model, stream, load)
        if tp == 4:
            assert len(reads) == 2
        assert not padding
        stream.transport.read(reads)
        assert stream.transport.bytes_moved == w.nbytes // tp
        assert torch.equal(model.matrix, w.chunk(tp, dim=1)[rank])


@pytest.mark.parametrize(
    "bad", [None, {"w": True}, {"w": 3}, {"s": 2}, {"w": 0}, {"unknown": 2}]
)
def test_invalid_tiling(monkeypatch, bad):
    def mutate(part):
        host, size = part["regions"][0]
        part["gpu_cache"] = {
            "device": 0,
            "regions": [[host, 8192, size]],
            "column_tiles": bad,
        }

    _publish(monkeypatch, mutate)
    with pytest.raises((ValueError, TypeError), match="column"):
        meta.fetch(ENDPOINTS, 8192, IDENTITY, reads=ct.CheckpointReads())


@pytest.mark.parametrize("value", [1, True, 65, -1, 2.5, "4"])
def test_column_tiling_is_opt_in_for_source_gpu_cache(value):
    opts = {
        "role": "source",
        "optimized_install": True,
        "optimized_metadata": True,
        "gpu_cache_bytes": 4096,
        "gpu_cache_target_tp": value,
    }
    with pytest.raises(ValueError, match="gpu_cache_target_tp"):
        ct._features(opts)
    opts.update(gpu_cache_target_tp=4)
    assert ct._features(opts)["gpu_cache_target_tp"] == 4
    with pytest.raises(ValueError, match="gpu_cache_target_tp"):
        ct._features(dict(opts, role="target"))
    with pytest.raises(ValueError, match="gpu_cache_target_tp"):
        ct._features(dict(opts, gpu_cache_bytes=0))
    assert ct._features(dict(opts, optimized_install=False))["gpu_cache_target_tp"] == 0


def test_finalized_inventory_omits_raw_catalog_and_binds_generation(monkeypatch):
    def finalize(manifest):
        manifest["finalized"]["dense"] = {"digest": "destination-layout"}
        manifest["publication_id"] = "run-1"

    parts, _ = _publish(monkeypatch, finalize)
    manifests = meta.fetch_snapshot(
        ENDPOINTS[::-1], 8192, IDENTITY, ct.CheckpointReads()
    )
    assert [m["rank"] for m in manifests] == [0, 1]
    for part in manifests:
        assert part["finalized"]["dense"]["digest"] == "destination-layout"
        assert not set(part) & {
            "regions",
            "bindings",
            "catalog",
            "metadata",
            "gpu_cache",
        }
    assert json.loads(parts["0compact-v2"])["catalog"]
    key = "0" + meta._SNAPSHOT
    corrupted = json.loads(parts[key])
    corrupted["finalized"]["dense"]["digest"] = "changed"
    parts[key] = json.dumps(corrupted).encode()
    with pytest.raises(ValueError, match="publication digest"):
        meta.fetch_snapshot(ENDPOINTS, 8192, IDENTITY, ct.CheckpointReads())


def test_finalized_inventory_requires_explicit_opt_in():
    opts = {
        "optimized_install": True,
        "optimized_metadata": True,
        "gpu_only": True,
        "finalized_experts": True,
        "finalized_parameters": True,
    }
    assert ct._features(opts)["finalized_parameters"]
    for key in ("optimized_install", "finalized_parameters"):
        assert not ct._features(dict(opts, **{key: False}))["finalized_parameters"]
    for key in ("gpu_only", "optimized_metadata", "finalized_experts"):
        with pytest.raises(ValueError):
            ct._features(dict(opts, **{key: False}))
    with pytest.raises(ValueError):
        ct._features(dict(opts, verify_checksums=True))
    with pytest.raises(TypeError):
        ct._features(dict(opts, finalized_parameters="true"))


@pytest.mark.parametrize("failure", ["geometry", "encoding", "snapshot"])
def test_publish_votes_before_each_collective(monkeypatch, failure):
    def mutate(manifest):
        if manifest["rank"] == 1:
            if failure == "geometry":
                manifest["tensors"]["w"]["offset"] = (99, 0)
            elif failure == "snapshot":
                manifest["finalized"]["dense"] = {"digest": "partial"}

    encode = meta._encode

    def fail_on_response(value):
        if (
            failure == "encoding"
            and isinstance(value, dict)
            and value.get("rank") == 1
            and "generation" in value
        ):
            raise ValueError("cannot encode response")
        return encode(value)

    monkeypatch.setattr(meta, "_encode", fail_on_response)

    with pytest.raises(ValueError, match="compact source (planning|encoding) failed"):
        _publish(monkeypatch, mutate)


def test_snapshot_donor_can_skip_raw_mirror():
    opts = {
        "role": "source",
        "optimized_install": True,
        "optimized_metadata": True,
        "finalized_experts": True,
        "finalized_parameters": True,
    }
    policy = ct._features(opts)
    assert not policy["gpu_only"] and not policy["gpu_cache_bytes"]
    with pytest.raises(ValueError, match="gpu_only"):
        ct._features(dict(opts, role="target"))
    with pytest.raises(ValueError, match="optimized_metadata"):
        ct._features(dict(opts, optimized_metadata=False))
