# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import ctypes
import json
import logging
import socket
import threading
import time
import urllib.request
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from modelexpress import checkpoint_seed as cs
from modelexpress.engines.vllm import cross_topology as xt


class FakeExperts(torch.nn.Module):
    """Routed parameters laid out like vLLM's DeepGemmMegaMoEExperts, scales MN-major."""

    def __init__(self, num_experts, count, start, hidden=8, inter=4, redundant=0):
        super().__init__()
        self.num_experts = num_experts + redundant
        self.num_logical_experts = num_experts
        self.num_local_experts = count
        self.experts_start_idx = start

        def param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        self.w13_weight = param(torch.zeros(count, 2 * inter, hidden // 2, dtype=torch.uint8))
        self.w13_weight_scale = param(torch.zeros(count, 1, 2 * inter, dtype=torch.int32).transpose(-1, -2))
        self.w2_weight = param(torch.zeros(count, hidden, inter // 2, dtype=torch.uint8))
        self.w2_weight_scale = param(torch.zeros(count, 1, hidden, dtype=torch.int32).transpose(-1, -2))
        self.shared_l1_weight = param(torch.zeros(3, dtype=torch.uint8))

    def get_expert_weights(self):
        views = []
        for name, t in self.named_parameters(recurse=False):
            if name.startswith("shared_"):
                continue
            views.append(t.view(t.shape[0], -1) if t.is_contiguous() else t.transpose(1, 2).view(t.shape[0], -1))
        return views


class Block(torch.nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = experts
        self.norm = torch.nn.LayerNorm(4)


def _model(num_experts, rank, world, layers=2, **kw):
    count = num_experts // world
    return torch.nn.ModuleDict(
        {"layers": torch.nn.ModuleList(Block(FakeExperts(num_experts, count, rank * count, **kw)) for _ in range(layers))}
    )


def _fill(model):
    """Each byte depends on (layer, global expert, parameter, offset), so a misplaced row shows."""
    for layer_idx, layer in enumerate(xt.expert_layers(model)):
        for p_idx, p in enumerate(layer.params):
            rows = p.view.view(torch.uint8).view(layer.count, -1)
            for k in range(layer.count):
                g = torch.Generator().manual_seed(1_000_000 * layer_idx + 1000 * (layer.start + k) + p_idx)
                rows[k] = torch.randint(0, 256, (rows.shape[1],), generator=g, dtype=torch.uint8)


def _manifest(model, rank, world, fingerprint="fp", fmt=None):
    return json.loads(
        json.dumps(
            {
                "schema": cs.MANIFEST_SCHEMA,
                "kind": xt.HYBRID,
                "generation": f"gen{rank}",
                "fingerprint": fingerprint,
                "agent": f"src{rank}",
                "metadata": "",
                "files": [],
                "cross_topology": {
                    "schema": xt.SCHEMA,
                    "rank": rank,
                    "world": world,
                    "device_id": 0,
                    "format": xt.expert_format() if fmt is None else fmt,
                    "experts": xt.describe_expert_layers(xt.expert_layers(model)),
                },
            }
        )
    )


class FakeManager:
    """NIXL stand-in: reads are memmoves between host addresses in this process."""

    def __init__(self, name="target"):
        self.agent_name = name
        self.registered: dict[str, torch.Tensor] = {}
        self.reads: list[tuple[str, str | None, int]] = []
        self.closed = False

    def register_tensors(self, tensors, force_per_tensor=False):
        self.registered = dict(tensors)
        return b""

    def register_additional_tensors(self, tensors):
        self.registered.update(tensors)
        return b""

    def deregister_tensors(self, names):
        for n in names:
            self.registered.pop(n, None)

    def refresh_agent_metadata(self):
        return self.agent_name.encode()

    def add_remote_agent(self, metadata):
        return metadata.decode()

    def post_read_batch(self, agent, ranges, mem_type=None, local_mem_type=None):
        for remote, local, n, _ in ranges:
            ctypes.memmove(local, remote, n)
        self.reads.append((agent, mem_type, len(ranges)))
        return sum(r[2] for r in ranges), len(ranges)

    def await_read_batches(self, posted, timeout_seconds=None):
        posted = [p for p in posted if p]
        return sum(p[0] for p in posted), sum(p[1] for p in posted), 0.0

    def shutdown(self):
        self.closed = True


def _copy(reads):
    for r in reads:
        ctypes.memmove(r.local_addr, r.remote_addr, r.nbytes)


@pytest.mark.parametrize(
    "num_experts,src_world,dst_world",
    [(8, 2, 4), (8, 4, 2), (12, 3, 4), (12, 4, 3), (8, 1, 8), (8, 8, 1)],
)
def test_every_target_expert_row_comes_from_its_source(num_experts, src_world, dst_world):
    full = _model(num_experts, 0, 1)
    _fill(full)
    sources = [_model(num_experts, r, src_world) for r in range(src_world)]
    for s in sources:
        _fill(s)
    manifests = [_manifest(s, r, src_world) for r, s in enumerate(sources)]
    assert xt.check_sources(manifests) == src_world
    for rank in range(dst_world):
        target = _model(num_experts, rank, dst_world)
        reads = xt.plan_expert_reads(xt.expert_layers(target), manifests)
        _copy(reads)
        held = num_experts // dst_world
        for want, got in zip(xt.expert_layers(full), xt.expert_layers(target)):
            for pw, pg in zip(want.params, got.params):
                assert torch.equal(pw.view[got.start : got.start + held], pg.view)
        per_source = num_experts // src_world
        overlapping = {e // per_source for e in range(rank * held, (rank + 1) * held)}
        assert len(reads) == 2 * 4 * len(overlapping)


def test_one_read_per_parameter_when_a_source_rank_holds_all_target_experts():
    sources = [_model(8, r, 2) for r in range(2)]
    manifests = [_manifest(s, r, 2) for r, s in enumerate(sources)]
    reads = xt.plan_expert_reads(xt.expert_layers(_model(8, 3, 4)), manifests)
    assert len(reads) == 2 * 4
    assert {r.agent for r in reads} == {"src1"}


def test_pull_experts_reads_through_the_given_agent():
    sources = [_model(8, r, 2) for r in range(2)]
    for s in sources:
        _fill(s)
    manifests = [_manifest(s, r, 2) for r, s in enumerate(sources)]
    for m, s in zip(manifests, sources):
        m["agent"] = f"src{m['cross_topology']['rank']}"
    full = _model(8, 0, 1)
    _fill(full)
    target = _model(8, 1, 4)
    manager = FakeManager()
    stats = xt.pull_experts(target, manifests, manager, {"src0": "agent-a", "src1": "agent-b"})
    assert stats["sources"] == 1 and stats["layers"] == 2
    assert {a for a, _, _ in manager.reads} == {"agent-a"}
    assert all(mem == xt.VRAM for _, mem, _ in manager.reads)
    assert len(manager.registered) == 2 * 4
    for got, want in zip(xt.expert_layers(target), xt.expert_layers(full)):
        for pg, pw in zip(got.params, want.params):
            assert torch.equal(pg.view.view(torch.uint8), pw.view.view(torch.uint8)[2:4])


def test_a_target_with_expert_layers_takes_every_expert_as_bytes_from_a_source_without_them():
    manifests = [_manifest(torch.nn.Linear(4, 4), r, 2) for r in range(2)]
    target = _model(8, 0, 4)
    assert xt.gpu_expert_layers(target, manifests) == []
    assert xt.plan_expert_reads(xt.gpu_expert_layers(target, manifests), manifests) == []
    manager = FakeManager()
    assert xt.pull_experts(target, manifests, manager, {}) == {"layers": 0}
    assert manager.reads == [] and manager.registered == {}
    with_experts = [_manifest(_model(8, r, 2), r, 2) for r in range(2)]
    assert len(xt.gpu_expert_layers(target, with_experts)) == 2


def test_expert_layers_skip_shared_and_reject_redundant_experts():
    layer = xt.expert_layers(_model(8, 0, 2))[0]
    assert [p.name for p in layer.params] == ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"]
    assert layer.params[1].row_shape == (8, 1)
    with pytest.raises(ValueError, match="redundant"):
        xt.expert_layers(_model(8, 0, 2, redundant=2))


def test_plan_rejects_layout_mismatch_and_incomplete_sources():
    manifests = [_manifest(_model(8, r, 2), r, 2) for r in range(2)]
    target = xt.expert_layers(_model(8, 0, 4))
    with pytest.raises(ValueError, match="gap or overlap"):
        xt.plan_expert_reads(target, manifests[1:])
    with pytest.raises(ValueError, match="hold experts"):
        xt.plan_expert_reads(target, manifests[:1])
    with pytest.raises(ValueError, match="layout differs"):
        xt.plan_expert_reads(xt.expert_layers(_model(8, 0, 4, hidden=16)), manifests)
    with pytest.raises(ValueError, match="no source serves"):
        xt.plan_expert_reads(xt.expert_layers(_model(8, 0, 4, layers=3)), manifests)
    with pytest.raises(ValueError, match="no expert-parallel layer"):
        xt.plan_expert_reads(xt.expert_layers(_model(8, 0, 4, layers=1)), manifests)
    with pytest.raises(ValueError, match="no expert-parallel layer"):
        xt.plan_expert_reads([], manifests)


class OtherKernelExperts(FakeExperts):
    """Same parameter names, shapes and dtypes as FakeExperts, but another kernel's byte layout."""


def test_plan_rejects_another_expert_kernel():
    manifests = [_manifest(_model(8, r, 2), r, 2) for r in range(2)]
    target = _model(8, 0, 4)
    for block in target["layers"]:
        block.experts.__class__ = OtherKernelExperts
    with pytest.raises(ValueError, match="expert kernel"):
        xt.plan_expert_reads(xt.expert_layers(target), manifests)


def test_check_expert_format_needs_the_same_kernel_packages():
    local = {"vllm": "0.24.0", "deep_gemm": "2.3.0"}
    xt.check_expert_format([_manifest(_model(8, r, 2), r, 2, fmt=local) for r in range(2)], local)
    newer = {"vllm": "0.24.0", "deep_gemm": "2.4.0"}
    with pytest.raises(ValueError, match="differ from this engine"):
        xt.check_expert_format([_manifest(_model(8, r, 2), r, 2, fmt=newer) for r in range(2)], local)
    old = [_manifest(_model(8, r, 2), r, 2) for r in range(2)]
    for m in old:
        del m["cross_topology"]["format"]
    with pytest.raises(ValueError, match="differ from this engine"):
        xt.check_expert_format(old, local)
    # Sources without expert layers serve checkpoint bytes, which the target's own loader reformats.
    dense = [_manifest(torch.nn.Linear(2, 2), r, 2, fmt=newer) for r in range(2)]
    xt.check_expert_format(dense, local)


def test_check_sources_needs_each_rank_once_and_one_checkpoint():
    manifests = [_manifest(_model(8, r, 2), r, 2) for r in range(2)]
    with pytest.raises(ValueError, match="each once"):
        xt.check_sources([manifests[0], manifests[0]])
    with pytest.raises(ValueError, match="different checkpoints"):
        xt.check_sources([manifests[0], _manifest(_model(8, 1, 2), 1, 2, fingerprint="other")])
    with pytest.raises(ValueError, match="not a cross-topology"):
        xt.check_sources([{"fingerprint": "fp"}])


@pytest.mark.parametrize(
    "installed, warns",
    [({"nixl": "1.5.2", "nixl-cu13": "1.5.2"}, True), ({"nixl-cu13": "1.6.0"}, False), ({}, False)],
)
def test_warns_when_nixl_is_older_than_1_6(monkeypatch, caplog, installed, warns):
    def version(dist):
        if dist not in installed:
            raise xt.PackageNotFoundError(dist)
        return installed[dist]

    monkeypatch.setattr(xt, "version", version)
    with caplog.at_level(logging.WARNING, logger="modelexpress.engines.vllm.cross_topology"):
        xt.warn_if_old_nixl()
    assert ("NIXL 1.6.0 or later" in caplog.text) == warns


def test_routed_expert_names():
    assert xt.is_routed_expert("language_model.model.layers.3.block_sparse_moe.experts.17.w1.weight_packed")
    assert xt.is_routed_expert("model.layers.0.mlp.experts.0.down_proj.weight")
    assert not xt.is_routed_expert("model.layers.3.block_sparse_moe.shared_experts.down_proj.weight")
    assert not xt.is_routed_expert("model.layers.3.block_sparse_moe.gate.weight")


def _start_source(model, path, monkeypatch, **kw):
    """The manifest a source rank 0 of 1 would serve, with NIXL and pinned memory stubbed out."""
    from modelexpress import nixl_transfer

    class Manager:
        agent_name = "src0"

        def __init__(self, name, device_id):
            pass

        def initialize(self):
            pass

        def register_dram_buffer(self, buffer):
            pass

        def register_tensors(self, tensors, force_per_tensor=False):
            pass

        def refresh_agent_metadata(self):
            return b""

    served = []
    empty = torch.empty
    monkeypatch.setattr(nixl_transfer, "NixlTransferManager", Manager)
    monkeypatch.setattr(xt, "serve_manifest", lambda body, port, host: served.append(json.loads(body)))
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw))
    xt.CrossTopologySource(model, path, 0, 1, 0, **kw).start(0)
    return served[0]


def test_source_manifest_is_a_new_hybrid_publication_of_its_revision(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    first = _start_source(_model(2, 0, 1), tmp_path, monkeypatch, revision="c" * 40)
    second = _start_source(_model(2, 0, 1), tmp_path, monkeypatch, revision="c" * 40)
    assert first["kind"] == second["kind"] == xt.HYBRID and first["revision"] == "c" * 40
    assert first["generation"] != second["generation"]


def test_a_source_that_may_move_its_weights_serves_experts_from_host_memory(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    manifest = _start_source(_model(2, 0, 1), tmp_path, monkeypatch, gpu_experts=False)
    assert manifest["cross_topology"]["experts"] == []
    assert any(xt.is_routed_expert(t[0]) for t in manifest["files"][0]["tensors"])
    config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False),
        parallel_config=SimpleNamespace(enable_eplb=False),
        offload_config=SimpleNamespace(uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)),
    )
    assert xt.unsafe_to_share(config) == []
    config.model_config.enable_sleep_mode = True
    config.offload_config.uva.cpu_offload_gb = 4
    assert xt.unsafe_to_share(config) == ["sleep mode", "weight offloading"]


@pytest.mark.parametrize("model, routed", [(_model(2, 0, 1), False), (torch.nn.Linear(2, 2), True)])
def test_source_serves_routed_experts_as_checkpoint_bytes_only_without_expert_layers(tmp_path, monkeypatch, model, routed):
    _checkpoint(tmp_path)
    manifest = _start_source(model, tmp_path, monkeypatch)
    names = [t[0] for t in manifest["files"][0]["tensors"]]
    assert any(xt.is_routed_expert(n) for n in names) == routed
    assert len(manifest["cross_topology"]["experts"]) == (0 if routed else 2)


def test_source_serves_fused_expert_names_as_checkpoint_bytes(tmp_path, monkeypatch):
    fused = {"model.layers.0.mlp.experts.w13_weight": torch.zeros(2, 8, 4, dtype=torch.uint8),
             "model.norm.weight": torch.ones(16)}
    save_file(fused, str(tmp_path / "model.safetensors"))
    manifest = _start_source(_model(2, 0, 1), tmp_path, monkeypatch)
    assert manifest["cross_topology"]["experts"] == []
    assert {t[0] for t in manifest["files"][0]["tensors"]} == set(fused)


class PlainExperts(torch.nn.Module):
    """An expert implementation without get_expert_weights()."""

    def __init__(self):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(torch.zeros(2, 8, 4, dtype=torch.uint8), requires_grad=False)


@pytest.mark.parametrize(
    "other", [lambda: PlainExperts(), lambda: torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))]
)
def test_a_model_with_experts_outside_expert_layers_serves_every_expert_as_bytes(tmp_path, monkeypatch, other):
    model = _model(2, 0, 1)
    model["layers"][1].experts = other()
    assert xt.expert_layers(model) == []
    _checkpoint(tmp_path)
    manifest = _start_source(model, tmp_path, monkeypatch)
    assert manifest["cross_topology"]["experts"] == []
    assert any(xt.is_routed_expert(t[0]) for t in manifest["files"][0]["tensors"])


def test_the_seed_client_refuses_a_hybrid_source(monkeypatch):
    manifests = [_manifest(_model(4, r, 2), r, 2) for r in range(2)]
    monkeypatch.setattr(cs, "fetch_manifests", lambda urls: manifests)
    with pytest.raises(ValueError, match="not a complete raw checkpoint"):
        next(cs.stream_from_seeds(["http://a", "http://b"], torch.device("cpu"), 0))


def test_check_sources_needs_hybrid_manifests_of_one_publication():
    manifests = [_manifest(_model(4, r, 2), r, 2) for r in range(2)]
    assert xt.publication(manifests) == ((0, "gen0"), (1, "gen1"))
    for field in ("kind", "generation"):
        broken = json.loads(json.dumps(manifests))
        del broken[1][field]
        with pytest.raises(ValueError):
            xt.check_sources(broken)


def test_gpu_reads_are_capped_and_waited_for_per_round(monkeypatch):
    monkeypatch.setattr(xt, "GPU_READ_LIMIT", 100)
    events = []

    class Manager:
        def post_read_batch(self, agent, ranges, **kwargs):
            events.append(("post", agent, sum(r[2] for r in ranges)))
            return agent, ranges

        def await_read_batches(self, posted, timeout_seconds=None):
            events.append(("wait", [p[0] for p in posted]))
            return sum(r[2] for p in posted for r in p[1]), sum(len(p[1]) for p in posted), 0.0

    by_agent = {"a": [(0, 0, 250, 0), (5, 5, 0, 0)], "b": [(0, 0, 80, 0), (1000, 1000, 30, 0)]}
    assert xt.read_capped(Manager(), by_agent, {}, 10) == (360, 6)
    assert events == [
        ("post", "a", 100), ("post", "b", 100), ("wait", ["a", "b"]),
        ("post", "a", 100), ("post", "b", 10), ("wait", ["a", "b"]),
        ("post", "a", 50), ("wait", ["a"]),
    ]


def test_expert_kernel_tells_apart_weight_preparation_and_scale_format():
    class Prepared:
        def prepare_fp8_weights(self):
            pass

    class Unprepared:
        pass

    class Quant:
        def __init__(self, experts_cls, block):
            self.experts_cls, self.weight_block_size = experts_cls, block

    def kernel(experts_cls, block=(128, 128)):
        module = FakeExperts(4, 2, 0)
        module.quant_method = Quant(experts_cls, block)
        return xt.expert_kernel(module)

    assert kernel(Prepared) == kernel(Prepared)
    assert kernel(Prepared)["weight_prep"] == [f"prepare_fp8_weights={Prepared.prepare_fp8_weights.__qualname__}"]
    assert kernel(Prepared)["weight_block_size"] == [128, 128]
    assert kernel(Prepared) != kernel(Unprepared)
    assert kernel(Prepared) != kernel(Prepared, block=(1, 32))
    mxfp4, nvfp4 = FakeExperts(4, 2, 0), FakeExperts(4, 2, 0)
    mxfp4.weight_format, nvfp4.weight_format = SimpleNamespace(name="mxfp4"), SimpleNamespace(name="nvfp4")
    assert xt.expert_kernel(mxfp4)["weight_format"] == "mxfp4"
    assert xt.expert_kernel(mxfp4) != xt.expert_kernel(nvfp4)
    json.dumps(kernel(Prepared))
    # Post-processing builds the kernel object; a source describes its layers after it, a target before.
    module = FakeExperts(4, 2, 0)
    module.quant_method = Quant(Prepared, (128, 128))
    before = xt.expert_kernel(module)
    module.quant_method.moe_kernel = SimpleNamespace(fused_experts=Unprepared())
    assert xt.expert_kernel(module) == before


def test_a_failed_post_waits_for_the_batches_already_in_flight():
    class Manager:
        def __init__(self):
            self.waited = []

        def post_read_batch(self, agent, ranges, **kwargs):
            if agent == "bad":
                raise RuntimeError("post failed")
            return agent

        def await_read_batches(self, posted, timeout_seconds=None):
            self.waited.append(list(posted))

    manager = Manager()
    assert xt.post_all(manager, [("a", [], {}), ("b", [], {})], 1) == ["a", "b"]
    with pytest.raises(RuntimeError, match="post failed"):
        xt.post_all(manager, [("a", [], {}), ("b", [], {}), ("bad", [], {}), ("c", [], {})], 1)
    assert manager.waited == [["a", "b"]]


@pytest.mark.parametrize(
    "split",
    [
        lambda e, n: setattr(e, "moe_config", SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_size=n))),
        lambda e, n: setattr(e, "moe_parallel_config", SimpleNamespace(tp_size=n)),
        lambda e, n: setattr(e, "tp_size", n),
    ],
)
def test_experts_split_across_tensor_parallel_ranks_go_as_checkpoint_bytes(tmp_path, monkeypatch, split):
    model = _model(2, 0, 1)
    split(model["layers"][1].experts, 4)
    assert xt.expert_layers(model) == []
    tensors = _checkpoint(tmp_path)
    manifest = _start_source(model, tmp_path, monkeypatch)
    assert manifest["cross_topology"]["experts"] == []
    assert {t[0] for t in manifest["files"][0]["tensors"]} == set(tensors)
    # A tensor-parallel target loads every expert as bytes from such a source, and cannot take GPU rows.
    assert xt.pull_experts(model, [manifest], manager=None, agents={}) == {"layers": 0}
    sources = [_manifest(_model(4, r, 2), r, 2) for r in range(2)]
    with pytest.raises(ValueError, match="no expert-parallel layer"):
        xt.pull_experts(model, sources, manager=None, agents={})
    split(model["layers"][1].experts, 1)
    assert len(xt.expert_layers(model)) == 2


def test_the_moe_parallel_tp_size_wins_over_the_layer_tp_size():
    model = _model(2, 0, 1)
    experts = model["layers"][1].experts
    experts.tp_size = 4
    experts.moe_parallel_config = SimpleNamespace(tp_size=1)
    assert len(xt.expert_layers(model)) == 2


def test_expert_layers_refuse_a_layer_under_eplb():
    model = _model(8, 0, 2)
    assert len(xt.expert_layers(model)) == 2
    model["layers"][1].experts.eplb_state = SimpleNamespace(logical_to_physical_map=torch.zeros(8, 1))
    with pytest.raises(ValueError, match="EPLB is not supported"):
        xt.expert_layers(model)


def _checkpoint(tmp_path):
    g = torch.Generator().manual_seed(0)
    tensors = {
        "model.embed_tokens.weight": torch.randn(64, 16, generator=g).to(torch.bfloat16),
        "model.layers.0.attn.q.weight": torch.randn(16, 16, generator=g).to(torch.float8_e4m3fn),
        "model.layers.0.mlp.experts.0.w1.weight_packed": torch.randint(0, 255, (8, 4), generator=g, dtype=torch.uint8),
        "model.layers.0.mlp.experts.1.w1.weight_packed": torch.randint(0, 255, (8, 4), generator=g, dtype=torch.uint8),
        "model.layers.0.mlp.shared_experts.w1.weight": torch.randn(8, 16, generator=g).half(),
        "model.layers.0.mlp.gate.weight": torch.rand(2, 16, generator=g),
        "model.norm.weight": torch.randn(16, generator=g),
        "lm_head.weight": torch.randn(64, 16, generator=g).to(torch.bfloat16),
    }
    names = list(tensors)
    split = {"model-00001-of-00002.safetensors": names[:4], "model-00002-of-00002.safetensors": names[4:]}
    for name, keys in split.items():
        save_file({k: tensors[k] for k in keys}, str(tmp_path / name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: f for f, keys in split.items() for k in keys}})
    )
    return tensors


def _dense_sources(tmp_path, world):
    """Source manifests serving the checkpoint's non-expert tensors from host buffers."""
    tensors = _checkpoint(tmp_path)
    files = cs.checkpoint_files(tmp_path)
    manifests, buffers = [], []
    for rank, share in enumerate(xt.partition(xt.dense_tensors(files), world)):
        placed, used = xt.pack(share)
        buffer = torch.empty(max(used, 1), dtype=torch.uint8)
        xt.read_dense(placed, buffer, threads=2)
        buffers.append(buffer)
        manifests.append(
            {
                "schema": cs.MANIFEST_SCHEMA,
                "kind": xt.HYBRID,
                "generation": f"gen{rank}",
                "fingerprint": cs.checkpoint_fingerprint(files),
                "agent": f"src{rank}",
                "metadata": "",
                "files": [xt.dense_file(rank, placed, buffer.data_ptr(), used)] if placed else [],
            }
        )
    want = {n: t for n, t in tensors.items() if not xt.is_routed_expert(n)}
    return json.loads(json.dumps(manifests)), buffers, want


def _free_ports(n):
    for _ in range(100):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            base = s.getsockname()[1]
        socks = [socket.socket() for _ in range(n)]
        try:
            for i, s in enumerate(socks):
                s.bind(("127.0.0.1", base + i))
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("no free port range")


def _assert_same(got, want):
    assert set(got) == set(want)
    for name, t in want.items():
        assert got[name].dtype == t.dtype and torch.equal(got[name].view(torch.uint8), t.view(torch.uint8))


def _regions(sizes, fill=0xAB):
    """Flat uint8 regions aligned like GPU allocations, holding garbage like unloaded parameters."""
    out = []
    for n in sizes:
        buf = torch.full((n + cs.STAGING_ALIGN,), fill, dtype=torch.uint8)
        off = -buf.data_ptr() % cs.STAGING_ALIGN
        out.append(buf[off : off + n])
    return out


def _run_node(manifests, node_size, port, staging=0, select=None, regions=(4096, 4096), timeout=30):
    """Run one DenseStream per node rank in threads; return their outputs, streams and errors."""
    agents = {m["agent"]: m["agent"] for m in manifests}
    out, streams, errors = [None] * node_size, [None] * node_size, [None] * node_size

    def rank(i):
        stream = None
        try:
            stream = xt.DenseStream(
                manifests,
                FakeManager(f"node{i}"),
                agents,
                torch.device("cpu"),
                0,
                staging if isinstance(staging, int) else staging[i],
                select=select(i) if select else None,
                node=(i, node_size),
                peer_port=port,
                regions=_regions(regions(i) if callable(regions) else regions),
                timeout=timeout,
            )
            streams[i] = stream
            out[i] = dict(stream)
        except Exception as e:
            errors[i] = e
        finally:
            if stream is not None:
                stream.release()

    threads = [threading.Thread(target=rank, args=(i,)) for i in range(node_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 10)
    assert not any(t.is_alive() for t in threads)
    return out, streams, errors


@pytest.mark.parametrize("regions", [(4096, 4096), (1536, 768, 1024)])
@pytest.mark.parametrize("sources,node_size", [(3, 2), (3, 4), (1, 3), (8, 5)])
def test_node_ranks_pull_each_share_once_and_read_the_rest_from_peers(tmp_path, sources, node_size, regions):
    manifests, _buffers, want = _dense_sources(tmp_path, sources)
    out, streams, errors = _run_node(manifests, node_size, _free_ports(node_size), regions=regions)
    assert errors == [None] * node_size
    for got in out:
        _assert_same(got, want)
    plan = streams[0].plan
    direct = sum(c.nbytes for c, o in zip(plan.chunks, plan.owners) if o is None)
    big = {n for n, t in want.items() if t.numel() * t.element_size() + cs.STAGING_ALIGN > max(regions)}
    assert {t.name for c, o in zip(plan.chunks, plan.owners) if o is None for t, _ in c.tensors} == big
    for s in streams:
        st = s.stats
        assert st["source_bytes"] == direct and st["bytes"] == direct + st["peer_bytes"] + st["local_bytes"]
        assert st["share_bytes"] == sum(
            c.nbytes for c, o in zip(plan.chunks, plan.owners) if o == s.index
        )
        assert s.server is None and len(s.staging) == 2


def test_node_ranks_with_different_selections_share_one_plan(tmp_path):
    manifests, _buffers, want = _dense_sources(tmp_path, 3)
    names = sorted(want)
    picks = [None, set(names[::2]), set(names[1:2])]
    out, streams, errors = _run_node(manifests, 3, _free_ports(3), select=lambda i: (lambda _: picks[i]))
    assert errors == [None] * 3
    for got, pick in zip(out, picks):
        _assert_same(got, want if pick is None else {n: want[n] for n in pick})
    assert len({s.plan.digest for s in streams}) == 1


def test_node_ranks_reject_peers_with_another_plan(tmp_path):
    manifests, _buffers, _ = _dense_sources(tmp_path, 3)
    _, _, errors = _run_node(manifests, 2, _free_ports(2), regions=lambda i: (4096, 4096 + 256 * i))
    assert all(isinstance(e, ValueError) and "different dense plan" in str(e) for e in errors)


def _peer_state(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{cs.MANIFEST_PATH}", timeout=5) as response:
        return json.loads(response.read())


def test_state_server_serves_its_state_from_the_first_request():
    port = _free_ports(1)
    server = xt._StateServer(port, "127.0.0.1", {"schema": xt.PEER_SCHEMA, "index": 0})
    try:
        assert _peer_state(port) == {"schema": xt.PEER_SCHEMA, "index": 0}
    finally:
        server.close()


def test_a_failed_node_peer_stops_the_others_without_a_timeout(tmp_path, monkeypatch):
    manifests, _buffers, _ = _dense_sources(tmp_path, 2)
    port = _free_ports(2)
    monkeypatch.setattr(xt, "node_place", lambda: (1, 2))
    failed = xt.announce_failure(port)
    assert _peer_state(port + 1) == {"schema": xt.PEER_SCHEMA, "index": 1, "failed": True, "done": True}
    stream = xt.DenseStream(
        manifests, FakeManager("node0"), {m["agent"]: m["agent"] for m in manifests}, torch.device("cpu"), 0, 0,
        node=(0, 2), peer_port=port, regions=_regions([4096, 4096]), timeout=60,
    )
    t0 = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="node peer 1 failed"):
            dict(stream)
        assert time.monotonic() - t0 < 10
        stream.fail()
        assert _peer_state(port)["failed"] is True
        stream.abort()
        assert stream.server is None
    finally:
        failed.close()


def test_a_rank_that_fails_before_sharing_still_tells_its_peers(tmp_path):
    manifests, _buffers, _ = _dense_sources(tmp_path, 1)
    port = _free_ports(2)
    stream = xt.DenseStream(
        manifests, FakeManager("node1"), {}, torch.device("cpu"), 0, 0,
        node=(1, 2), peer_port=port, regions=_regions([4096]),
    )
    stream.fail()
    try:
        assert _peer_state(port + 1)["failed"] is True
    finally:
        stream.abort()


def test_node_share_regions_must_be_aligned_bytes(tmp_path):
    manifests, _buffers, _ = _dense_sources(tmp_path, 1)
    region = _regions([4096])[0]
    for bad in (region[1:], region.view(torch.int32)):
        with pytest.raises(ValueError, match="flat uint8 views"):
            xt.DenseStream(manifests, FakeManager(), {}, torch.device("cpu"), 0, 0, node=(0, 2), peer_port=1, regions=[bad])


def test_without_peers_every_chunk_comes_from_the_sources(tmp_path):
    manifests, _buffers, want = _dense_sources(tmp_path, 3)
    names = sorted(want)
    stream = xt.DenseStream(
        manifests, FakeManager(), {f"src{r}": f"src{r}" for r in range(3)}, torch.device("cpu"), 0, 0,
        select=lambda _: set(names[:3]),
    )
    got = dict(stream)
    stream.release()
    _assert_same(got, {n: want[n] for n in names[:3]})
    selected = sum(want[n].numel() * want[n].element_size() for n in names[:3])
    assert stream.stats["source_bytes"] == stream.stats["bytes"] >= selected
    assert stream.stats["peer_bytes"] == stream.stats["local_bytes"] == 0 and stream.server is None


def test_plan_dense_places_chunks_in_aligned_disjoint_region_spans(tmp_path):
    manifests, _buffers, _ = _dense_sources(tmp_path, 3)
    files = cs.merge_manifests(manifests, complete=False)
    direct = xt.plan_dense(files, 4096, 1, region_sizes=[1000])
    assert set(direct.owners) == {None} and set(direct.places) == {None}
    assert xt.plan_dense(files, 4096, 3).owners == (None,) * len(xt.plan_dense(files, 4096, 3).chunks)
    regions = [1536, 300, 768, 1024]
    for size in (2, 3, 7):
        plan = xt.plan_dense(files, 4096, size, region_sizes=regions)
        assert plan.digest == xt.plan_dense(files, 4096, size, region_sizes=regions).digest != direct.digest
        assert plan.digest != xt.plan_dense(files, 4096, size, region_sizes=regions[:-1]).digest
        assert all(xt.chunk_extent(c) <= max(regions) for c in plan.chunks if c.nbytes <= max(regions) - cs.STAGING_ALIGN)
        shared = [o for o in plan.owners if o is not None]
        assert shared == sorted(shared) and len(plan.share_bytes) == size
        for k in range(size):
            for r, cap in enumerate(regions):
                spans = sorted(
                    (p[1], p[1] + xt.chunk_extent(c))
                    for c, o, p in zip(plan.chunks, plan.owners, plan.places)
                    if o == k and p[0] == r
                )
                assert all(lo % cs.STAGING_ALIGN == 0 for lo, _ in spans)
                assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
                assert all(hi <= cap for _, hi in spans)
        for c, o, p in zip(plan.chunks, plan.owners, plan.places):
            assert (o is None) == (p is None)
            if o is None:
                assert xt.chunk_extent(c) > max(regions) - cs.STAGING_ALIGN
    assert xt.plan_dense(files, 4096, 3, lambda n: False, regions).chunks == xt.plan_dense(files, 4096, 3, None, regions).chunks
    assert xt.plan_dense(files, 4096, 1, lambda n: False, regions).chunks == ()


def test_peers_read_no_shared_chunk_larger_than_the_gpu_read_limit(tmp_path, monkeypatch):
    manifests, _buffers, _ = _dense_sources(tmp_path, 3)
    files = cs.merge_manifests(manifests, complete=False)
    monkeypatch.setattr(xt, "GPU_READ_LIMIT", 512)
    plan = xt.plan_dense(files, 4096, 3, region_sizes=[1536, 1024])
    assert any(o is not None for o in plan.owners)
    assert all(xt.chunk_extent(c) <= 512 for c, o in zip(plan.chunks, plan.owners) if o is not None)


def test_dense_stream_refuses_sources_of_another_revision(tmp_path):
    manifests, _buffers, _ = _dense_sources(tmp_path, 2)
    for m in manifests:
        m["revision"] = "a" * 40
    with pytest.raises(ValueError, match="serve revision"):
        xt.DenseStream(manifests, FakeManager(), {}, torch.device("cpu"), 0, 1 << 20, expected_revision="b" * 40)
    xt.DenseStream(manifests, FakeManager(), {}, torch.device("cpu"), 0, 1 << 20, expected_revision="a" * 40)


@pytest.mark.parametrize("world", [1, 3, 8])
def test_dense_shares_stream_through_the_seed_client(tmp_path, world):
    tensors = _checkpoint(tmp_path)
    files = cs.checkpoint_files(tmp_path)
    dense = xt.dense_tensors(files)
    assert [t.entry.name for t in dense] == [n for n in sorted_by_file(files) if not xt.is_routed_expert(n)]
    shares = xt.partition(dense, world)
    assert [t for share in shares for t in share] == dense
    manifests, buffers = [], {}
    for rank, share in enumerate(shares):
        placed, used = xt.pack(share)
        assert all(off % cs.STAGING_ALIGN == 0 for _, off in placed)
        buffer = torch.empty(max(used, 1), dtype=torch.uint8)
        xt.read_dense(placed, buffer, threads=2)
        buffers[buffer.data_ptr()] = buffer
        manifests.append(
            {
                "schema": cs.MANIFEST_SCHEMA,
                "kind": xt.HYBRID,
                "generation": f"gen{rank}",
                "fingerprint": cs.checkpoint_fingerprint(files),
                "agent": f"src{rank}",
                "metadata": "",
                "files": [xt.dense_file(rank, placed, buffer.data_ptr(), used)] if placed else [],
            }
        )
    merged = cs.merge_manifests(json.loads(json.dumps(manifests)), cs.checkpoint_fingerprint(files), complete=False)
    chunks = cs.plan_chunks(merged, 512)
    staging = [torch.empty(2048, dtype=torch.uint8) for _ in range(2)]

    def post_read(chunk, buffer):
        for lo, hi, off in chunk.runs:
            buffer[off : off + hi - lo].copy_(buffers[chunk.file.addr][lo:hi])

    got = dict(cs.iterate_chunks(chunks, staging, post_read, lambda _: None, lambda v: v.clone()))
    want = {n: t for n, t in tensors.items() if not xt.is_routed_expert(n)}
    assert set(got) == set(want)
    for name, t in want.items():
        assert got[name].dtype == t.dtype and torch.equal(got[name].view(torch.uint8), t.view(torch.uint8))


def sorted_by_file(files):
    names = []
    for f in files:
        header = cs.read_safetensors_header(f)
        names += [t.name for t in header.tensors]
    assert set(names) == {n for f in files for n in load_file(str(f))}
    return names


def test_partition_is_balanced_by_bytes():
    def tensor(i, n):
        return xt.DenseTensor(None, 0, cs.TensorEntry(f"t{i}", "U8", (n,), 0, n))

    sizes = [100, 3, 50, 50, 7, 200, 1, 90, 60, 40]
    shares = xt.partition([tensor(i, n) for i, n in enumerate(sizes)], 3)
    totals = [sum(t.entry.nbytes for t in s) for s in shares]
    assert sum(totals) == sum(sizes)
    assert max(totals) <= sum(sizes) / 3 + max(sizes)


def test_strategy_shares_one_agent_and_pulls_experts_after_post_processing(monkeypatch):
    from modelexpress import checkpoint_seed
    from modelexpress.engines.vllm import cross_topology
    from modelexpress.adapter import EngineAdapter, StrategyFailed
    from modelexpress.load_strategy import cross_topology_strategy as module
    from modelexpress.load_strategy.context import LoadResult

    order = []

    class Adapter(EngineAdapter):
        def is_cuda_alike(self):
            return True

        def select_checkpoint_tensors(self, result, names):
            return None

        def apply_weight_iter(self, result, weights_iter):
            order.append(("load", [n for n, _ in weights_iter]))
            return result

        def after_weight_iter_load(self, result):
            order.append(("post_process", None))
            return result

    adapter = Adapter.__new__(Adapter)
    ctx = SimpleNamespace(
        adapter=adapter,
        global_rank=0,
        p2p_role="main",
        is_reload=False,
        model_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        device_id=0,
    )
    strategy = module.CrossTopologyStrategy()
    monkeypatch.delenv("MX_CROSS_TOPOLOGY_URLS", raising=False)
    assert not strategy.is_available(ctx)
    monkeypatch.setenv("MX_CROSS_TOPOLOGY_URLS", "http://a:20000, http://b:20001")
    assert strategy.is_available(ctx)
    assert not strategy.is_available(SimpleNamespace(**{**vars(ctx), "p2p_role": "draft"}))
    shared = Adapter.__new__(Adapter)
    shared.uses_main_checkpoint = lambda: True
    assert strategy.is_available(SimpleNamespace(**{**vars(ctx), "p2p_role": "draft", "adapter": shared}))

    sources = [_model(8, r, 2) for r in range(2)]
    manifests = [_manifest(s, r, 2) for r, s in enumerate(sources)]
    for m in manifests:
        m["metadata"] = base64.b64encode(m["agent"].encode()).decode()
    monkeypatch.setattr(checkpoint_seed, "fetch_manifests", lambda urls: manifests)
    managers = []
    monkeypatch.setattr(module, "_new_manager", lambda device_id: managers.append(FakeManager()) or managers[-1])

    class Dense:
        def __init__(self, manifests, manager, agents, device, device_id, **kw):
            assert manager is managers[-1] and agents == {"src0": "src0", "src1": "src1"}
            self.plan = SimpleNamespace(chunks=(), owners=())
            self.stats = {"bytes": 2}
            self.released = False

        def __iter__(self):
            yield "model.norm.weight", torch.ones(2)

        def release(self):
            if not self.released:
                order.append(("release", None))
            self.released = True

        def close(self):
            assert managers[-1].closed
            order.append(("close", None))

    monkeypatch.setattr(cross_topology, "DenseStream", Dense)

    def pull(model, m, manager, agents):
        assert manager is managers[-1] and not manager.closed
        order.append(("experts", len(m)))
        return {"bytes": 1, "seconds": 0.0, "reads": 1, "sources": 1, "layers": 2}

    monkeypatch.setattr(cross_topology, "pull_experts", pull)
    target = _model(8, 0, 4)
    result = strategy.load(LoadResult(value=target, model=target), ctx)
    strategy.post_process(result, ctx)
    assert order == [
        ("load", ["model.norm.weight"]),
        ("release", None),
        ("post_process", None),
        ("experts", 2),
        ("close", None),
    ]
    assert len(managers) == 1 and managers[0].closed

    monkeypatch.setattr(checkpoint_seed, "fetch_manifests", lambda urls: manifests[:1])
    bad = _model(8, 0, 4)
    with pytest.raises(StrategyFailed) as failed:
        module.CrossTopologyStrategy().load(LoadResult(value=bad, model=bad), ctx)
    assert not failed.value.mutated

    other = [_manifest(s, r, 2, fmt={"vllm": "0.0.0-other"}) for r, s in enumerate(sources)]
    monkeypatch.setattr(checkpoint_seed, "fetch_manifests", lambda urls: other)
    with pytest.raises(StrategyFailed, match="kernel packages") as failed:
        module.CrossTopologyStrategy().load(LoadResult(value=bad, model=bad), ctx)
    assert not failed.value.mutated


def test_a_failed_dense_load_tells_peers_and_cleans_up_in_rollback(monkeypatch):
    from modelexpress import checkpoint_seed
    from modelexpress.engines.vllm import cross_topology
    from modelexpress.adapter import EngineAdapter, StrategyFailed
    from modelexpress.load_strategy import cross_topology_strategy as module
    from modelexpress.load_strategy.context import LoadResult

    class Adapter(EngineAdapter):
        def is_cuda_alike(self):
            return True

        def select_checkpoint_tensors(self, result, names):
            return None

        def apply_weight_iter(self, result, weights_iter):
            next(weights_iter)
            raise RuntimeError("weight loader failed")

    calls = []

    class Dense:
        def __init__(self, *a, **kw):
            self.plan = SimpleNamespace(chunks=(), owners=())

        def __iter__(self):
            yield "model.norm.weight", torch.ones(2)

        def release(self):
            calls.append("release")

        def fail(self):
            calls.append("fail")

        def abort(self):
            calls.append("abort")

    sources = [_model(8, r, 2) for r in range(2)]
    manifests = [_manifest(s, r, 2) for r, s in enumerate(sources)]
    for m in manifests:
        m["metadata"] = base64.b64encode(m["agent"].encode()).decode()
    managers = []
    monkeypatch.setenv("MX_CROSS_TOPOLOGY_URLS", "http://a:20000,http://b:20001")
    monkeypatch.setattr(checkpoint_seed, "fetch_manifests", lambda urls: manifests)
    monkeypatch.setattr(module, "_new_manager", lambda device_id: managers.append(FakeManager()) or managers[-1])
    monkeypatch.setattr(cross_topology, "DenseStream", Dense)
    ctx = SimpleNamespace(
        adapter=Adapter.__new__(Adapter), global_rank=0, model_config=SimpleNamespace(),
        target_device=torch.device("cpu"), device_id=0,
    )
    strategy = module.CrossTopologyStrategy()
    target = _model(8, 0, 4)
    with pytest.raises(StrategyFailed) as failed:
        strategy.load(LoadResult(value=target, model=target), ctx)
    assert failed.value.mutated
    assert calls == ["fail"] and not managers[0].closed
    strategy.rollback(ctx)
    assert calls == ["fail", "abort"] and managers[0].closed
    strategy.rollback(ctx)
    assert calls == ["fail", "abort"]


@pytest.mark.parametrize(
    "others, error",
    [
        ([("rank failed", None)], "rank 1: rank failed"),
        ([(None, ((0, "gen0"), (1, "restarted")))], "different source publications"),
    ],
)
def test_all_ranks_refuse_sources_together_before_any_write(monkeypatch, others, error):
    from modelexpress import checkpoint_seed
    from modelexpress.engines.vllm import cross_topology
    from modelexpress.adapter import EngineAdapter, StrategyFailed
    from modelexpress.load_strategy import cross_topology_strategy as module
    from modelexpress.load_strategy.context import LoadResult

    class Adapter(EngineAdapter):
        def is_cuda_alike(self):
            return True

        def select_checkpoint_tensors(self, result, names):
            return None

        def all_gather_state(self, state):
            return (state, *others)

        def apply_weight_iter(self, result, weights_iter):
            raise AssertionError("no weight may be written")

    class Dense:
        def __init__(self, *a, **kw):
            self.plan = SimpleNamespace(chunks=(), owners=())

        def abort(self):
            pass

    sources = [_model(8, r, 2) for r in range(2)]
    manifests = [_manifest(s, r, 2) for r, s in enumerate(sources)]
    for m in manifests:
        m["metadata"] = base64.b64encode(m["agent"].encode()).decode()
    managers = []
    monkeypatch.setenv("MX_CROSS_TOPOLOGY_URLS", "http://a:20000,http://b:20001")
    monkeypatch.delenv("MX_CROSS_TOPOLOGY_PEER_PORT", raising=False)
    monkeypatch.setattr(checkpoint_seed, "fetch_manifests", lambda urls: manifests)
    monkeypatch.setattr(module, "_new_manager", lambda device_id: managers.append(FakeManager()) or managers[-1])
    monkeypatch.setattr(cross_topology, "DenseStream", Dense)
    ctx = SimpleNamespace(
        adapter=Adapter.__new__(Adapter), global_rank=0, model_config=SimpleNamespace(),
        target_device=torch.device("cpu"), device_id=0,
    )
    target = _model(8, 0, 4)
    with pytest.raises(StrategyFailed, match=error) as failed:
        module.CrossTopologyStrategy().load(LoadResult(value=target, model=target), ctx)
    assert not failed.value.mutated
    assert managers and all(m.closed for m in managers)


@pytest.mark.parametrize(
    "gpu_experts, fingerprint, selection, loaded",
    [
        (True, "fp", {"mtp.w"}, None),  # GPU expert rows do not include the draft's experts
        (False, None, {"mtp.w"}, None),  # no local headers to tie the draft to the sources' checkpoint
        (False, "fp", None, None),  # no draft selection: it would stream the whole checkpoint
        (False, "fp", set(), None),  # an empty selection would leave the draft unloaded
        (False, "fp", {"mtp.w"}, ["mtp.w"]),
    ],
)
def test_a_draft_sharing_the_checkpoint_takes_only_its_tensors_as_bytes(
    monkeypatch, gpu_experts, fingerprint, selection, loaded
):
    from modelexpress import checkpoint_seed
    from modelexpress.engines.vllm import cross_topology
    from modelexpress.adapter import EngineAdapter, StrategyFailed
    from modelexpress.load_strategy import cross_topology_strategy as module
    from modelexpress.load_strategy.context import LoadResult

    class Adapter(EngineAdapter):
        def is_cuda_alike(self):
            return True

        def uses_main_checkpoint(self):
            return True

        def select_checkpoint_tensors(self, result, names):
            return selection

        def apply_weight_iter(self, result, weights_iter):
            result.loaded = [n for n, _ in weights_iter]
            return result

    seen = {}

    class Dense:
        def __init__(self, manifests, manager, agents, device, device_id, **kw):
            seen["peer_port"] = kw["peer_port"]
            keep = kw["select"](["model.norm.weight", "mtp.w"])
            self.names = [n for n in ("model.norm.weight", "mtp.w") if keep is None or n in keep]
            self.plan = SimpleNamespace(chunks=(), owners=())

        def __iter__(self):
            yield from ((n, torch.ones(2)) for n in self.names)

        def abort(self):
            pass

    sources = [_model(8, r, 2) for r in range(2)]
    manifests = [_manifest(s, r, 2) for r, s in enumerate(sources)]
    for m in manifests:
        m["metadata"] = base64.b64encode(m["agent"].encode()).decode()
        if not gpu_experts:
            m["cross_topology"]["experts"] = []
    managers = []
    monkeypatch.setenv("MX_CROSS_TOPOLOGY_URLS", "http://a:20000,http://b:20001")
    monkeypatch.setenv("MX_CROSS_TOPOLOGY_PEER_PORT", "21000")
    monkeypatch.setattr(checkpoint_seed, "fetch_manifests", lambda urls: manifests)
    monkeypatch.setattr(module, "_new_manager", lambda device_id: managers.append(FakeManager()) or managers[-1])
    monkeypatch.setattr(module, "_local_fingerprint", lambda ctx: fingerprint)
    monkeypatch.setattr(module, "_local_revision", lambda ctx: None)
    monkeypatch.setattr(cross_topology, "DenseStream", Dense)
    ctx = SimpleNamespace(
        adapter=Adapter.__new__(Adapter), global_rank=0, p2p_role="draft", model_config=SimpleNamespace(),
        target_device=torch.device("cpu"), device_id=0,
    )
    draft = torch.nn.Linear(2, 2)
    if loaded is None:
        with pytest.raises(StrategyFailed) as failed:
            module.CrossTopologyStrategy().load(LoadResult(value=draft, model=draft), ctx)
        assert not failed.value.mutated
    else:
        result = module.CrossTopologyStrategy().load(LoadResult(value=draft, model=draft), ctx)
        assert result.loaded == loaded and seen["peer_port"] == 0
