# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from modelexpress import checkpoint_seed as cs


def _checkpoint(tmp_path: Path) -> dict[str, torch.Tensor]:
    """Three files with mixed dtypes, one tensor bigger than the others, and an index."""
    g = torch.Generator().manual_seed(0)
    tensors = {
        "embed.weight": torch.randn(64, 16, generator=g).to(torch.bfloat16),
        "layers.0.q.weight": torch.randn(16, 16, generator=g).to(torch.float8_e4m3fn),
        "layers.0.q.weight_scale": torch.rand(16, generator=g),
        "layers.0.experts.w": torch.randint(0, 255, (4, 32, 8), generator=g, dtype=torch.uint8),
        "layers.1.norm.weight": torch.randn(16, generator=g).half(),
        "layers.1.mask": torch.tensor([True, False, True]),
        "lm_head.weight": torch.randn(64, 16, generator=g).to(torch.bfloat16),
    }
    split = {
        "model-00001-of-00003.safetensors": ["embed.weight", "layers.0.q.weight", "layers.0.q.weight_scale"],
        "model-00002-of-00003.safetensors": ["layers.0.experts.w", "layers.1.norm.weight", "layers.1.mask"],
        "model-00003-of-00003.safetensors": ["lm_head.weight"],
    }
    for name, keys in split.items():
        save_file({k: tensors[k] for k in keys}, str(tmp_path / name))
    weight_map = {k: f for f, keys in split.items() for k in keys}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tensors


def _serve_in_memory(seed: cs.CheckpointSeed) -> list[cs.SeedFile]:
    """The files a seed holds, addressed by host-buffer pointers, as a manifest would."""
    manifest = {
        "schema": cs.MANIFEST_SCHEMA,
        "kind": cs.RAW_COMPLETE,
        "fingerprint": "fp",
        "revision": None,
        "checkpoint_files": [e.name for e in seed.entries],
        "agent": "seed0",
        "metadata": "",
        "files": [
            {
                "name": e.name,
                "addr": seed.buffers[e.name].data_ptr(),
                "data_bytes": e.data_bytes,
                "tensors": [[t.name, t.dtype, list(t.shape), t.start, t.end] for t in e.tensors],
            }
            for e in seed.entries
        ],
    }
    return cs.merge_manifests([json.loads(json.dumps(manifest))])


def _stream(seed: cs.CheckpointSeed, files, chunk_bytes, selected=None):
    """iterate_chunks with a host-memory copy standing in for the RDMA read."""
    chunks = cs.plan_chunks(files, chunk_bytes, selected)
    size = max(off + t.nbytes for c in chunks for t, off in c.tensors)
    staging = [torch.empty(size, dtype=torch.uint8) for _ in range(2)]
    by_addr = {seed.buffers[e.name].data_ptr(): seed.buffers[e.name] for e in seed.entries}

    def post_read(chunk, buffer):
        for lo, hi, off in chunk.runs:
            buffer[off : off + hi - lo].copy_(by_addr[chunk.file.addr][lo:hi])
        return chunk

    return list(cs.iterate_chunks(chunks, staging, post_read, lambda _: None, copy_out=lambda v: v.clone())), chunks


def _disk(files) -> dict[str, torch.Tensor]:
    expected = {}
    for f in files:
        expected.update(load_file(str(f)))
    return expected


def test_header_matches_safetensors(tmp_path):
    tensors = _checkpoint(tmp_path)
    entry = cs.read_safetensors_header(tmp_path / "model-00002-of-00003.safetensors")
    assert [t.name for t in entry.tensors] == sorted(
        ["layers.0.experts.w", "layers.1.norm.weight", "layers.1.mask"],
        key=lambda n: [t.name for t in entry.tensors].index(n),
    )
    for t in entry.tensors:
        assert t.shape == tuple(tensors[t.name].shape)
        assert t.nbytes == tensors[t.name].numel() * tensors[t.name].element_size()


@pytest.mark.parametrize("chunk_bytes", [1, 300, 2048, 1 << 20])
def test_streamed_tensors_equal_disk_load(tmp_path, chunk_bytes):
    _checkpoint(tmp_path)
    files = cs.checkpoint_files(tmp_path)
    seed = cs.CheckpointSeed(tmp_path, files, read_threads=2)
    seed.load()
    streamed, chunks = _stream(seed, _serve_in_memory(seed), chunk_bytes)

    expected = _disk(files)
    assert [n for n, _ in streamed] == [t.name for c in chunks for t, _ in c.tensors]
    assert {n for n, _ in streamed} == set(expected)
    for name, tensor in streamed:
        assert tensor.dtype == expected[name].dtype
        assert tensor.shape == expected[name].shape
        assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8)), name


def test_yielded_tensors_survive_staging_reuse(tmp_path):
    _checkpoint(tmp_path)
    files = cs.checkpoint_files(tmp_path)
    seed = cs.CheckpointSeed(tmp_path, files, read_threads=2)
    seed.load()
    kept, _ = _stream(seed, _serve_in_memory(seed), chunk_bytes=1)
    expected = _disk(files)
    for name, tensor in kept:
        assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8)), name


def test_plan_chunks_bounds_and_oversized_tensor(tmp_path):
    _checkpoint(tmp_path)
    seed = cs.CheckpointSeed(tmp_path, cs.checkpoint_files(tmp_path))
    seed.entries = [cs.read_safetensors_header(p) for p in seed.paths]
    files = [cs.SeedFile("a", 0, e) for e in seed.entries]
    largest = max(t.nbytes for f in files for t in f.entry.tensors)
    chunks = cs.plan_chunks(files, 600)
    covered = [t.name for c in chunks for t, _ in c.tensors]
    assert covered == [t.name for f in files for t in f.entry.tensors]
    for c in chunks:
        assert max(off + t.nbytes for t, off in c.tensors) <= 600 or len(c.tensors) == 1
        for t, off in c.tensors:
            lo, hi, run_off = next(r for r in c.runs if r[0] <= t.start and t.end <= r[1])
            assert off == run_off + t.start - lo
            assert off % cs.STAGING_ALIGN == t.start % cs.STAGING_ALIGN
    assert any(c.nbytes == largest for c in chunks)


@pytest.mark.parametrize("chunk_bytes", [1, 300, 1 << 20])
def test_unselected_tensors_are_never_read(tmp_path, chunk_bytes):
    _checkpoint(tmp_path)
    files = cs.checkpoint_files(tmp_path)
    seed = cs.CheckpointSeed(tmp_path, files, read_threads=2)
    seed.load()
    wanted = {"embed.weight", "layers.0.q.weight_scale", "layers.1.mask", "lm_head.weight"}
    streamed, chunks = _stream(seed, _serve_in_memory(seed), chunk_bytes, wanted.__contains__)
    expected = _disk(files)
    assert {n for n, _ in streamed} == wanted
    assert sum(c.nbytes for c in chunks) == sum(t.nbytes for c in chunks for t, _ in c.tensors)
    for name, tensor in streamed:
        assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8)), name


def test_shards_partition_files_and_fingerprint_is_stable(tmp_path):
    _checkpoint(tmp_path)
    files = cs.checkpoint_files(tmp_path)
    parts = [cs.shard_files(files, i, 2) for i in range(2)]
    assert sorted(parts[0] + parts[1]) == sorted(files)
    assert not set(parts[0]) & set(parts[1])
    fingerprint = cs.checkpoint_fingerprint(files)
    assert fingerprint == cs.checkpoint_fingerprint(reversed(files))
    save_file({"lm_head.weight": torch.zeros(64, 8, dtype=torch.bfloat16)}, str(files[-1]))
    assert cs.checkpoint_fingerprint(files) != fingerprint
    with pytest.raises(ValueError):
        cs.shard_files(files, 2, 2)


def _manifest(agent="s0", fingerprint="fp", revision=None, files=None, **extra):
    files = files if files is not None else [{"name": "a.safetensors", "addr": 1, "data_bytes": 4, "tensors": [["x", "F32", [1], 0, 4]]}]
    return {"schema": cs.MANIFEST_SCHEMA, "kind": cs.RAW_COMPLETE, "fingerprint": fingerprint, "revision": revision,
            "checkpoint_files": [f["name"] for f in files], "agent": agent, "metadata": "", "files": files, **extra}


def test_revision_tells_apart_checkpoints_with_identical_headers(tmp_path, monkeypatch):
    monkeypatch.delenv("MX_MODEL_REVISION", raising=False)
    snapshots = tmp_path / "models--org--model" / "snapshots"
    paths = [snapshots / ("a" * 40), snapshots / ("b" * 40), tmp_path / "plain"]
    for path in paths:
        path.mkdir(parents=True)
        _checkpoint(path)
    assert [cs.checkpoint_revision(p) for p in paths] == ["a" * 40, "b" * 40, None]
    assert len({cs.checkpoint_fingerprint(cs.checkpoint_files(p)) for p in paths}) == 1
    with pytest.raises(ValueError, match="serve revision"):
        cs.merge_manifests([_manifest(revision="a" * 40)], expected_revision="b" * 40)
    monkeypatch.setenv("MX_MODEL_REVISION", "v2")
    assert {cs.checkpoint_revision(p) for p in paths} == {"v2"}


def test_merge_checks_the_revision_before_any_read():
    assert cs.merge_manifests([_manifest(revision="v1")], expected_revision="v1")
    # A worker that does not know its revision trusts the seed's; a seed without one only fits such a worker.
    assert cs.merge_manifests([_manifest(revision="v1")])
    assert cs.merge_manifests([_manifest()])
    with pytest.raises(ValueError, match="serve revision None"):
        cs.merge_manifests([_manifest()], expected_revision="v1")
    b = {"name": "b.safetensors", "addr": 1, "data_bytes": 4, "tensors": [["y", "F32", [1], 0, 4]]}
    with pytest.raises(ValueError, match="different revisions"):
        cs.merge_manifests([_manifest(revision="v1"), _manifest("s1", revision="v2", files=[b])])


def test_merge_accepts_only_a_complete_raw_checkpoint():
    hybrid = dict(_manifest(), kind="hybrid")
    with pytest.raises(ValueError, match="not a complete raw checkpoint"):
        cs.merge_manifests([hybrid])
    no_kind = _manifest()
    del no_kind["kind"]
    with pytest.raises(ValueError, match="not a complete raw checkpoint"):
        cs.merge_manifests([no_kind])
    unlisted = _manifest()
    del unlisted["checkpoint_files"]
    with pytest.raises(ValueError, match="does not list"):
        cs.merge_manifests([unlisted])
    del hybrid["checkpoint_files"]
    assert cs.merge_manifests([hybrid], complete=False)


@pytest.mark.parametrize(
    "tensors, error",
    [
        ([["x", "F32", [1], 0, 4], ["x", "F32", [1], 0, 4]], "is in both"),
        ([["x", "F32", [2], 0, 4]], "invalid byte range"),
        ([["x", "F32", [1], 4, 8]], "invalid byte range"),
        ([["x", "F32", [1], 3, 7]], "invalid byte range"),
        ([["x", "F32", [-1], 0, 4]], "negative dimension"),
    ],
)
def test_merge_rejects_invalid_tensor_entries(tensors, error):
    with pytest.raises(ValueError, match=error):
        cs.merge_manifests([_manifest(files=[{"name": "a.safetensors", "addr": 1, "data_bytes": 6, "tensors": tensors}])])


def test_merge_rejects_a_tensor_served_in_two_files():
    a = {"name": "a.safetensors", "addr": 1, "data_bytes": 4, "tensors": [["x", "F32", [1], 0, 4]]}
    b = dict(a, name="b.safetensors")
    with pytest.raises(ValueError, match="is in both"):
        cs.merge_manifests([_manifest(files=[a, b])])


def test_read_deadline_counts_from_posting(monkeypatch):
    monkeypatch.setattr(cs.time, "perf_counter", lambda: 1000.0)
    assert cs.read_timeout(posted_at=900.0) == pytest.approx(cs.READ_TIMEOUT_SECONDS - 100)
    assert cs.read_timeout(posted_at=0.0) == pytest.approx(0.01)


def test_staging_holds_the_largest_tensor_this_worker_reads():
    big, small = cs.TensorEntry("big", "U8", (1000,), 0, 1000), cs.TensorEntry("small", "U8", (10,), 1000, 1010)
    files = [cs.SeedFile("s0", 0, cs.FileEntry("a.safetensors", 0, 1010, (big, small)))]
    assert cs.staging_chunk_bytes(files, 64) == 1000 + cs.STAGING_ALIGN
    assert cs.staging_chunk_bytes(files, 64, {"small"}.__contains__) == 10 + cs.STAGING_ALIGN
    assert cs.staging_chunk_bytes(files, 4096, {"small"}.__contains__) == 2048


def test_merge_rejects_mixed_or_duplicate_seeds():
    file = {"name": "a.safetensors", "addr": 1, "data_bytes": 4, "tensors": [["x", "F32", [1], 0, 4]]}
    base = _manifest(files=[file])
    with pytest.raises(ValueError, match="different checkpoints"):
        cs.merge_manifests([dict(base, fingerprint="a"), dict(base, fingerprint="b", agent="s1")])
    with pytest.raises(ValueError, match="more than one seed"):
        cs.merge_manifests([dict(base, fingerprint="a"), dict(base, fingerprint="a", agent="s1")])
    with pytest.raises(ValueError, match="does not serve this model"):
        cs.merge_manifests([dict(base, fingerprint="a")], expected_fingerprint="b")
    bad = dict(file, tensors=[["x", "F4_E2M1", [1], 0, 4]])
    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        cs.merge_manifests([dict(base, fingerprint="a", files=[bad])])


def test_merge_rejects_an_incomplete_set_of_seeds():
    def seed(agent, names, listed=("a.safetensors", "b.safetensors")):
        files = [{"name": n, "addr": 1, "data_bytes": 4, "tensors": [[n + ".x", "F32", [1], 0, 4]]} for n in names]
        return dict(_manifest(agent, files=files), checkpoint_files=list(listed))

    both = cs.merge_manifests([seed("s0", ["a.safetensors"]), seed("s1", ["b.safetensors"])])
    assert [f.entry.name for f in both] == ["a.safetensors", "b.safetensors"]
    with pytest.raises(ValueError, match="no seed serves 1 checkpoint file"):
        cs.merge_manifests([seed("s0", ["a.safetensors"])])
    with pytest.raises(ValueError, match="different checkpoint files"):
        cs.merge_manifests([seed("s0", ["a.safetensors"]), seed("s1", ["b.safetensors"], listed=["b.safetensors"])])


@pytest.mark.parametrize("stop", ["close", "raise"])
def test_stream_waits_for_the_read_in_flight_when_stopped_early(stop):
    entry = cs.FileEntry("a.safetensors", 0, 8, (cs.TensorEntry("x", "F32", (1,), 0, 4), cs.TensorEntry("y", "F32", (1,), 4, 8)))
    chunks = cs.plan_chunks([cs.SeedFile("s0", 0, entry)], 4)
    assert len(chunks) == 2
    staging = [torch.zeros(4 + cs.STAGING_ALIGN, dtype=torch.uint8) for _ in range(2)]
    posted, waited = [], []

    def post_read(chunk, buffer):
        posted.append(chunk)
        return len(posted)

    stream = cs.iterate_chunks(chunks, staging, post_read, waited.append, lambda v: v.clone())
    assert next(stream)[0] == "x"
    assert posted == chunks and waited == [1]
    if stop == "close":
        stream.close()
    else:
        with pytest.raises(RuntimeError):
            stream.throw(RuntimeError("loader failed"))
    assert waited == [1, 2]


def test_a_failed_wait_does_not_wait_again_on_its_handle():
    entry = cs.FileEntry("a.safetensors", 0, 8, (cs.TensorEntry("x", "F32", (1,), 0, 4), cs.TensorEntry("y", "F32", (1,), 4, 8)))
    chunks = cs.plan_chunks([cs.SeedFile("s0", 0, entry)], 4)
    staging = [torch.zeros(4 + cs.STAGING_ALIGN, dtype=torch.uint8) for _ in range(2)]
    waited = []

    def wait(handle):
        waited.append(handle)
        raise RuntimeError("read failed")

    stream = cs.iterate_chunks(chunks, staging, lambda chunk, buffer: chunks.index(chunk) + 1, wait, lambda v: v.clone())
    with pytest.raises(RuntimeError, match="read failed"):
        next(stream)
    assert waited == [1]


def test_local_fingerprint_is_none_without_local_weight_files(tmp_path):
    from types import SimpleNamespace

    from modelexpress.load_strategy.checkpoint_seed_strategy import _local_fingerprint

    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "a.safetensors"}}))
    assert _local_fingerprint(SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path)))) is None
    _checkpoint(tmp_path)
    expected = cs.checkpoint_fingerprint(cs.checkpoint_files(tmp_path))
    assert _local_fingerprint(SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path)))) == expected


def test_local_revision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from modelexpress.load_strategy.checkpoint_seed_strategy import _local_revision

    monkeypatch.delenv("MX_MODEL_REVISION", raising=False)
    snapshot = tmp_path / "snapshots" / ("c" * 40)
    snapshot.mkdir(parents=True)

    def ctx(**config):
        return SimpleNamespace(model_config=SimpleNamespace(**config))

    assert _local_revision(ctx(model=str(snapshot), revision="main")) == "c" * 40
    assert _local_revision(ctx(model="org/model", revision="d" * 40)) == "d" * 40
    assert _local_revision(ctx(model="org/model", revision="main")) is None
    assert _local_revision(ctx(model="org/model")) is None
    monkeypatch.setenv("MX_MODEL_REVISION", "v3")
    assert _local_revision(ctx(model=str(snapshot))) == "v3"


def test_strategy_is_off_without_seed_urls(monkeypatch):
    from types import SimpleNamespace

    from modelexpress.load_strategy.checkpoint_seed_strategy import CheckpointSeedStrategy

    from modelexpress.adapter import EngineAdapter

    class Adapter(EngineAdapter):
        def apply_weight_iter(self, result, weights_iter):
            return result

        def is_cuda_alike(self):
            return True

    adapter = Adapter.__new__(Adapter)
    ctx = SimpleNamespace(adapter=adapter, global_rank=0, p2p_role="main")
    strategy = CheckpointSeedStrategy()
    monkeypatch.delenv("MX_CHECKPOINT_SEED_URLS", raising=False)
    assert not strategy.is_available(ctx)
    monkeypatch.setenv("MX_CHECKPOINT_SEED_URLS", "http://seed:19500, http://seed2:19500")
    from modelexpress import envs

    assert envs.MX_CHECKPOINT_SEED_URLS == ["http://seed:19500", "http://seed2:19500"]
    assert strategy.is_available(ctx)
    assert not strategy.is_available(SimpleNamespace(adapter=adapter, global_rank=0, p2p_role="draft"))


def test_strategy_streams_only_the_adapter_selection(monkeypatch):
    from types import SimpleNamespace

    from modelexpress import checkpoint_seed
    from modelexpress.adapter import EngineAdapter
    from modelexpress.load_strategy.checkpoint_seed_strategy import CheckpointSeedStrategy
    from modelexpress.load_strategy.context import LoadResult

    checkpoint = {"dense.weight": torch.ones(2), "experts.0.w": torch.zeros(2), "experts.1.w": torch.zeros(2)}

    def fake_stream(urls, device, device_id, staging_bytes, expected_fingerprint, stats, select, expected_revision):
        keep = select(list(checkpoint)) or set(checkpoint)
        yield from ((n, t) for n, t in checkpoint.items() if n in keep)

    class Adapter(EngineAdapter):
        def select_checkpoint_tensors(self, result, names):
            return {n for n in names if n != "experts.1.w"}

        def apply_weight_iter(self, result, weights_iter):
            result.loaded = [n for n, _ in weights_iter]
            return result

    monkeypatch.setattr(checkpoint_seed, "stream_from_seeds", fake_stream)
    monkeypatch.setenv("MX_CHECKPOINT_SEED_URLS", "http://seed:19500")
    result = LoadResult(value=None, model=None)
    ctx = SimpleNamespace(
        adapter=Adapter.__new__(Adapter),
        global_rank=0,
        model_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        device_id=0,
    )
    out = CheckpointSeedStrategy().load(result, ctx)
    assert out.loaded == ["dense.weight", "experts.0.w"]


def _host_case():
    """One file: a small tensor, one above a 50-byte host limit, another small one."""
    src = torch.arange(120, dtype=torch.uint8)
    tensors = (
        cs.TensorEntry("a", "U8", (10,), 0, 10),
        cs.TensorEntry("big", "U8", (100,), 10, 110),
        cs.TensorEntry("b", "U8", (10,), 110, 120),
    )
    files = [cs.SeedFile("s0", 0, cs.FileEntry("a.safetensors", 0, 120, tensors))]
    return src, files


def test_a_tensor_above_the_host_limit_is_a_host_chunk_of_its_own():
    _, files = _host_case()
    chunks = cs.plan_chunks(files, 1000, host_bytes=50)
    assert [([t.name for t, _ in c.tensors], c.host) for c in chunks] == [(["a"], False), (["big"], True), (["b"], False)]
    assert cs.staging_chunk_bytes(files, 64, host_bytes=50) == 10 + cs.STAGING_ALIGN
    assert [c.host for c in cs.plan_chunks(files, 1000, {"a", "b"}.__contains__, host_bytes=50)] == [False]


def test_a_host_chunk_reads_after_the_chunk_before_it_is_consumed_and_is_yielded_without_a_copy():
    src, files = _host_case()
    chunks = cs.plan_chunks(files, 1000, host_bytes=50)
    staging = [torch.zeros(10 + cs.STAGING_ALIGN, dtype=torch.uint8) for _ in range(2)]
    events, released = [], []

    def post_read(chunk, buffer):
        events.append(("post", chunk.tensors[0][0].name, buffer.device.type))
        for lo, hi, off in chunk.runs:
            buffer[off : off + hi - lo].copy_(src[lo:hi])
        return chunk

    def release(chunk, buffer):
        released.append((chunk.tensors[0][0].name, buffer.data_ptr()))

    got = {}
    for name, tensor in cs.iterate_chunks(chunks, staging, post_read, lambda _: None, lambda v: v.clone(), release=release):
        events.append(("yield", name))
        got[name] = tensor
    assert events == [
        ("post", "a", "cpu"),
        ("yield", "a"),
        ("post", "big", "cpu"),
        ("post", "b", "cpu"),
        ("yield", "big"),
        ("yield", "b"),
    ]
    assert all(torch.equal(got[t.name], src[t.start : t.end]) for c in chunks for t, _ in c.tensors)
    assert released == [("big", got["big"].data_ptr())]


def test_a_host_chunk_is_released_when_the_stream_stops_early():
    src, files = _host_case()
    chunks = cs.plan_chunks(files, 1000, host_bytes=50)[1:]
    staging = [torch.zeros(10 + cs.STAGING_ALIGN, dtype=torch.uint8) for _ in range(2)]
    released = []
    stream = cs.iterate_chunks(
        chunks, staging, lambda chunk, buffer: chunk, lambda _: None, lambda v: v.clone(),
        release=lambda chunk, buffer: released.append(chunk.tensors[0][0].name),
    )
    assert next(stream)[0] == "big"
    stream.close()
    assert released == ["big"]


class _HostManager:
    """NIXL stand-in for the seed reader: reads are memmoves, registrations are recorded."""

    def __init__(self, name, device_id):
        self.accelerator_backend = type("Backend", (), {"nixl_mem_type": "VRAM"})()
        self.reads, self.dram, self.deregistered = [], [], []
        _HostManager.last = self

    def initialize(self):
        pass

    def register_tensors(self, tensors):
        pass

    def add_remote_agent(self, metadata):
        return "s0"

    def register_dram_buffer(self, buffer):
        assert buffer.device.type == "cpu" and buffer.dtype == torch.uint8
        self.dram.append(buffer.numel())
        return ("dram", len(self.dram))

    def deregister_memory(self, registered):
        if registered is not None:
            self.deregistered.append(registered)

    def post_read_batch(self, agent, ranges, mem_type=None, local_mem_type=None):
        import ctypes

        for remote, local, n, _ in ranges:
            ctypes.memmove(local, remote, n)
        self.reads.append((sum(r[2] for r in ranges), local_mem_type))
        return type("Posted", (), {"posted_at": 0.0})()

    def await_read_batches(self, posted, timeout_seconds=None):
        pass

    def shutdown(self):
        pass


def test_the_seed_reader_reads_a_host_chunk_into_registered_host_memory_and_releases_it(monkeypatch):
    from modelexpress import nixl_transfer

    src, files = _host_case()
    files = [cs.SeedFile("s0", src.data_ptr(), files[0].entry)]
    monkeypatch.setattr(cs, "HOST_TENSOR_BYTES", 50)
    monkeypatch.setattr(cs, "fetch_manifests", lambda urls: [{"agent": "s0", "metadata": ""}])
    monkeypatch.setattr(cs, "merge_manifests", lambda manifests, fingerprint, revision: files)
    monkeypatch.setattr(nixl_transfer, "NixlTransferManager", _HostManager)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    stats, got, seen = {}, {}, []
    for name, tensor in cs.stream_from_seeds(["u"], torch.device("cpu"), 0, staging_bytes=0, stats=stats):
        seen.append((name, list(_HostManager.last.deregistered)))
        got[name] = tensor.clone()
        del tensor
    manager = _HostManager.last
    assert all(torch.equal(got[t.name], src[t.start : t.end]) for t in files[0].entry.tensors)
    assert manager.reads == [(10, "VRAM"), (100, "DRAM"), (10, "VRAM")]
    assert manager.dram == [100] and manager.deregistered == [("dram", 1)]
    # The host buffer is released once the engine has taken its tensor, before the next one is yielded.
    assert seen == [("a", []), ("big", []), ("b", [("dram", 1)])]
    assert stats["bytes"] == 120 and stats["host_bytes"] == 100 and stats["chunks"] == 3
