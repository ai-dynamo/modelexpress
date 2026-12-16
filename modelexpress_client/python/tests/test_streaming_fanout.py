# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for progressive layer/chunk streaming tree fan-out
and post-cold-start sleep/reload lifecycle unlock."""

from __future__ import annotations

import ctypes
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from modelexpress import cold_start, p2p_pb2
from modelexpress.client import MxClient
from modelexpress.metadata.worker_server import WorkerGrpcServer
from modelexpress.streaming_fanout import (
    TensorByteSlice,
    TensorStreamClient,
    TensorStreamHub,
    _verify_full_tensor_coverage,
    pull_and_relay_stream_chunks,
    slice_tensors_into_chunks,
)


class _FakeAccelBackend:
    name = "cuda"
    nixl_mem_type = "VRAM"

    def tensor_mem_type(self, tensor: torch.Tensor) -> int:
        if getattr(tensor, "_fake_dram", False):
            return p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        return p2p_pb2.TENSOR_MEMORY_TYPE_VRAM

    def synchronize(self, device_id: int | None = None) -> None:
        return None


def test_slice_tensors_packs_small_and_subslices_oversized_dram():
    accel = _FakeAccelBackend()
    small_a = torch.arange(16, dtype=torch.float32)  # 64 B
    small_b = torch.arange(16, dtype=torch.float32)  # 64 B
    zero_t = torch.empty(0, dtype=torch.float16)  # 0 B
    huge_engram = torch.arange(250, dtype=torch.uint8)  # 250 B > 100 B chunk
    huge_engram._fake_dram = True  # type: ignore[attr-defined]

    chunks = slice_tensors_into_chunks(
        {
            "embed": small_a,
            "zero": zero_t,
            "norm": small_b,
            "layers.1.engram.weight": huge_engram,
        },
        device_id=3,
        accelerator_backend=accel,
        chunk_bytes=100,
    )
    # (64B + 0B) -> chunk 0; (64B) -> chunk 1; 250B -> chunks 2,3,4 (100,100,50)
    assert len(chunks) == 5
    assert [s.name for s in chunks[0]] == ["embed", "zero"]
    assert chunks[0][0].device_id == 3
    assert [s.name for s in chunks[1]] == ["norm"]
    engram_slices = [chunks[2][0], chunks[3][0], chunks[4][0]]
    assert [s.byte_offset for s in engram_slices] == [0, 100, 200]
    assert [s.length for s in engram_slices] == [100, 100, 50]
    assert all(s.full_tensor_size == 250 for s in engram_slices)
    assert all(s.device_id == 0 for s in engram_slices)
    assert [s.addr - huge_engram.data_ptr() for s in engram_slices] == [0, 100, 200]


def test_stream_hub_grpc_two_tier_gateway_wakeup_and_drain():
    hub = TensorStreamHub(
        worker_id="donor-0",
        local_host="10.0.0.1",
        agent_name="mx-donor-0",
        metadata_endpoint="10.0.0.1:5555",
        max_children=2,
    )
    server = WorkerGrpcServer(
        tensor_protos=[],
        mx_source_id="src123",
        port=0,
        metadata_endpoint="10.0.0.1:5555",
        agent_name="mx-donor-0",
        worker_rank=0,
        accelerator="cuda",
        worker_id="donor-0",
        stream_hub=hub,
    )
    port = server.start()
    server.set_mx_source_id("src123")
    endpoint = f"127.0.0.1:{port}"
    try:
        with TensorStreamClient(endpoint) as c1, TensorStreamClient(endpoint) as c2:
            # Cycle detection rejects donor itself.
            cyc = c1.acquire_slot(
                mx_source_id="src123",
                worker_id="donor-0",
                follower_worker_id="donor-0",
                follower_host="10.0.0.1",
            )
            assert not cyc["accepted"]
            assert cyc["reason"] == "cycle_detected"

            # First remote child on 10.0.0.2 becomes the remote node gateway.
            r1 = c1.acquire_slot(
                mx_source_id="src123",
                worker_id="donor-0",
                follower_worker_id="f-remote-1",
                follower_host="10.0.0.2",
            )
            assert r1["accepted"] is True

            # Second remote child on the SAME remote host 10.0.0.2 is steered
            # away so it attaches intra-node to f-remote-1 instead.
            r2_dup = c2.acquire_slot(
                mx_source_id="src123",
                worker_id="donor-0",
                follower_worker_id="f-remote-2",
                follower_host="10.0.0.2",
            )
            assert r2_dup["accepted"] is False
            assert r2_dup["reason"] == "remote_host_already_has_gateway"

            # Same-host child on 10.0.0.1 takes the second fanout slot.
            r_local = c2.acquire_slot(
                mx_source_id="src123",
                worker_id="donor-0",
                follower_worker_id="f-local-1",
                follower_host="10.0.0.1",
            )
            assert r_local["accepted"] is True

            # Third child is rejected because fanout=2 is full.
            r3 = c2.acquire_slot(
                mx_source_id="src123",
                worker_id="donor-0",
                follower_worker_id="f-local-2",
                follower_host="10.0.0.1",
            )
            assert r3["accepted"] is False
            assert r3["reason"] == "fanout_full"

            # Blocking WaitChunk wakes immediately when publish_chunk fires.
            received: list[tuple[dict, bytes]] = []

            def _waiter():
                received.append(
                    c1.wait_chunk(
                        mx_source_id="src123",
                        worker_id="donor-0",
                        chunk_index=0,
                        slot_lease_id=r1["slot_lease_id"],
                        wait_timeout_ms=5000,
                    )
                )

            t = threading.Thread(target=_waiter)
            t.start()
            time.sleep(0.05)
            hub.publish_chunk(
                [
                    TensorByteSlice(
                        name="w",
                        addr=1234,
                        byte_offset=0,
                        length=16,
                        full_tensor_size=16,
                        device_id=0,
                        dtype="torch.float32",
                        mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_VRAM,
                    )
                ],
                b"nixl-meta-v1",
                is_final=True,
            )
            t.join(timeout=3.0)
            assert len(received) == 1
            meta, blob = received[0]
            assert meta["ready"] is True
            assert meta["is_final"] is True
            assert blob == b"nixl-meta-v1"

            c1.release_slot(r1["slot_lease_id"])
            c2.release_slot(r_local["slot_lease_id"])
            server.drain_tensor_reads(timeout=2.0)
    finally:
        server.stop(grace=0.5)


def test_multihop_tree_relay_and_midstream_reparenting():
    """Verify multi-hop byte copy + seamless mid-stream re-parenting when an
    upstream parent aborts after chunk 0."""
    accel = _FakeAccelBackend()
    src_w0 = torch.arange(32, dtype=torch.int32)  # 128 B -> 2 chunks of 64 B
    src_w1 = torch.arange(100, 116, dtype=torch.int32)  # 64 B -> 1 chunk

    # Parent A publishes chunk 0 then aborts; Parent B has all 3 chunks.
    hub_a = TensorStreamHub(
        worker_id="parent-a",
        local_host="10.0.0.1",
        agent_name="agent-a",
        metadata_endpoint="10.0.0.1:5555",
        max_children=2,
    )
    hub_b = TensorStreamHub(
        worker_id="parent-b",
        local_host="10.0.0.1",
        agent_name="agent-b",
        metadata_endpoint="10.0.0.1:5556",
        max_children=2,
    )
    all_chunks = slice_tensors_into_chunks(
        {"w0": src_w0, "w1": src_w1},
        device_id=0,
        accelerator_backend=accel,
        chunk_bytes=64,
    )
    assert len(all_chunks) == 3

    hub_a.publish_chunk(all_chunks[0], b"meta-a-0", is_final=False)
    hub_a.abort("simulated parent-a crash after chunk 0")

    for idx, ch in enumerate(all_chunks):
        hub_b.publish_chunk(ch, f"meta-b-{idx}".encode(), is_final=(idx == 2))

    srv_a = WorkerGrpcServer([], "sid", port=0, agent_name="agent-a", worker_id="parent-a", stream_hub=hub_a)
    srv_b = WorkerGrpcServer([], "sid", port=0, agent_name="agent-b", worker_id="parent-b", stream_hub=hub_b)
    port_a = srv_a.start()
    port_b = srv_b.start()
    srv_a.set_mx_source_id("sid")
    srv_b.set_mx_source_id("sid")

    try:
        mx_client = MagicMock()
        mx_client.list_sources.return_value = SimpleNamespace(
            instances=[
                p2p_pb2.SourceInstanceRef(
                    mx_source_id="sid",
                    worker_id="parent-a",
                    worker_rank=0,
                    accelerator="cuda",
                ),
                p2p_pb2.SourceInstanceRef(
                    mx_source_id="sid",
                    worker_id="parent-b",
                    worker_rank=0,
                    accelerator="cuda",
                ),
            ]
        )

        def _get_meta(mx_source_id: str, worker_id: str):
            ep = f"127.0.0.1:{port_a if worker_id == 'parent-a' else port_b}"
            return SimpleNamespace(
                found=True,
                worker=p2p_pb2.WorkerMetadata(
                    worker_rank=0,
                    status=p2p_pb2.SOURCE_STATUS_INITIALIZING,
                    worker_grpc_endpoint=ep,
                    agent_name="agent-a" if worker_id == "parent-a" else "agent-b",
                    accelerator="cuda",
                ),
            )

        mx_client.get_metadata.side_effect = _get_meta

        class _MemcpyNixl:
            nixl_metadata = b"relay-meta"

            def add_remote_agent(self, blob: bytes) -> str:
                return blob.decode()

            def remove_remote_agent(self, name: str) -> bool:
                return True

            def execute_read_batch(
                self, remote_agent_name, ranges, mem_type=None, local_mem_type=None, timeout_seconds=None
            ):
                moved = 0
                for r_addr, l_addr, nbytes, _dev in ranges:
                    ctypes.memmove(l_addr, r_addr, nbytes)
                    moved += nbytes
                return moved, len(ranges), 0.001

        dst_w0 = torch.zeros_like(src_w0)
        dst_w1 = torch.zeros_like(src_w1)
        relay_hub = TensorStreamHub(
            worker_id="follower-1",
            local_host="127.0.0.1",
            agent_name="agent-f1",
            metadata_endpoint="127.0.0.1:5557",
            max_children=2,
        )
        ctx = SimpleNamespace(
            global_rank=0,
            worker_rank=0,
            device_id=0,
            worker_id="follower-1",
            identity=p2p_pb2.SourceIdentity(),
            p2p_source_identity=None,
            accelerator_backend=accel,
            mx_client=mx_client,
        )

        total_bytes, num_tensors, _dur = pull_and_relay_stream_chunks(
            ctx,  # type: ignore[arg-type]
            nixl_manager=_MemcpyNixl(),  # type: ignore[arg-type]
            local_tensors={"w0": dst_w0, "w1": dst_w1},
            relay_hub=relay_hub,
            local_host="127.0.0.1",
            timeout_s=10.0,
        )
        assert total_bytes == 192
        assert num_tensors == 2
        assert torch.equal(dst_w0, src_w0)
        assert torch.equal(dst_w1, src_w1)
        assert relay_hub.chunks_published == 3
        assert relay_hub.is_complete is True
    finally:
        srv_a.stop(grace=0.5)
        srv_b.stop(grace=0.5)


def test_verify_full_tensor_coverage_detects_gaps():
    t = torch.zeros(16, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="unwritten gap"):
        _verify_full_tensor_coverage({"t": t}, {"t": [(0, 4), (8, 16)]})
    with pytest.raises(RuntimeError, match="incomplete"):
        _verify_full_tensor_coverage({"t": t}, {"t": [(0, 12)]})
    _verify_full_tensor_coverage({"t": t}, {"t": [(0, 8), (8, 16)]})


def test_cold_start_coordinate_wakes_streaming_follower_immediately(monkeypatch):
    monkeypatch.setenv("MX_P2P_STREAM_COLD_START", "1")
    hub = TensorStreamHub(
        worker_id="donor-0",
        local_host="127.0.0.1",
        agent_name="mx-donor-0",
        metadata_endpoint="127.0.0.1:5555",
        max_children=2,
        is_root=True,
    )
    srv = WorkerGrpcServer(
        [],
        "sid-stream",
        port=0,
        agent_name="mx-donor-0",
        worker_id="donor-0",
        stream_hub=hub,
    )
    port = srv.start()
    srv.set_mx_source_id("sid-stream")
    try:
        client = MagicMock(spec=MxClient)
        adapter = MagicMock()
        adapter.all_gather_state.side_effect = lambda value: ((value[0], 0, 0),)
        adapter.broadcast_state.side_effect = lambda value: value

        def _list_sources(identity=None, status_filter=None, strict=False, timeout=30):
            # READY check sees nothing yet; unfiltered check sees one STALE peer
            # and one live INITIALIZING streaming donor!
            if status_filter == p2p_pb2.SOURCE_STATUS_READY:
                return SimpleNamespace(instances=[])
            return SimpleNamespace(
                instances=[
                    p2p_pb2.SourceInstanceRef(
                        mx_source_id="sid-stream",
                        worker_id="stale-0",
                        worker_rank=0,
                        accelerator="cuda",
                    ),
                    p2p_pb2.SourceInstanceRef(
                        mx_source_id="sid-stream",
                        worker_id="donor-0",
                        worker_rank=0,
                        accelerator="cuda",
                    ),
                ]
            )

        def _get_meta(mx_source_id, worker_id, timeout=30):
            if worker_id == "stale-0":
                return SimpleNamespace(
                    found=True,
                    worker=p2p_pb2.WorkerMetadata(
                        worker_rank=0,
                        status=p2p_pb2.SOURCE_STATUS_STALE,
                        worker_grpc_endpoint=f"127.0.0.1:{port}",
                        accelerator="cuda",
                    ),
                )
            return SimpleNamespace(
                found=True,
                worker=p2p_pb2.WorkerMetadata(
                    worker_rank=0,
                    status=p2p_pb2.SOURCE_STATUS_INITIALIZING,
                    worker_grpc_endpoint=f"127.0.0.1:{port}",
                    accelerator="cuda",
                ),
            )

        client.list_sources.side_effect = _list_sources
        client.get_metadata.side_effect = _get_meta
        client.donor_lease.return_value = False
        ctx = SimpleNamespace(
            mx_client=client,
            adapter=adapter,
            p2p_enabled=True,
            is_reload=False,
            p2p_role="main",
            global_rank=0,
            worker_rank=0,
            worker_id="follower-1",
            donor_lease=None,
            identity=p2p_pb2.SourceIdentity(),
            accelerator_backend=SimpleNamespace(name="cuda"),
        )
        # Verify STALE-only does NOT satisfy _streaming_available:
        stale_only_client = MagicMock(spec=MxClient)
        stale_only_client.list_sources.return_value = SimpleNamespace(
            instances=[
                p2p_pb2.SourceInstanceRef(
                    mx_source_id="sid-stream",
                    worker_id="stale-0",
                    worker_rank=0,
                    accelerator="cuda",
                )
            ]
        )
        stale_only_client.get_metadata.side_effect = _get_meta
        stale_ctx = SimpleNamespace(**{**ctx.__dict__, "mx_client": stale_only_client})
        assert cold_start._streaming_available(stale_ctx, 1) is False

        with patch.object(cold_start, "accelerators_compatible", return_value=True):
            cold_start.coordinate(ctx, 1)
        assert ctx.skip_rdma is False
        assert ctx.cold_start_streaming is True
    finally:
        srv.stop(grace=0.5)


def test_post_cold_start_sleep_and_reload_unlocked(monkeypatch):
    """Once initial MX_P2P_COLD_START load finishes, on_sleep and reload_model
    are allowed, draining readers and releasing any held donor lease."""
    pytest.importorskip("vllm")
    from modelexpress.engines.vllm.loader import MxModelLoader

    monkeypatch.setenv("MX_P2P_COLD_START", "1")
    load_cfg = SimpleNamespace(load_format="modelexpress", model_loader_extra_config={})
    loader = MxModelLoader(load_cfg)  # type: ignore[arg-type]

    # While initial cold start is in progress, sleep & reload are still blocked.
    loader._cold_start_in_progress = True
    with pytest.raises(RuntimeError, match="in progress"):
        loader.on_sleep(2)
    with pytest.raises(RuntimeError, match="in progress"):
        loader.reload_model(MagicMock(), MagicMock(), torch.nn.Linear(2, 2))

    # Once initial cold start completes, on_sleep releases donor_lease + NIXL
    # and reload_model is permitted without raising RuntimeError.
    loader._cold_start_in_progress = False
    fake_lease = MagicMock()
    fake_nixl = MagicMock()
    loader._ctx = SimpleNamespace(
        global_rank=0,
        worker_rank=0,
        device_id=0,
        publication_namespace="",
        donor_lease=fake_lease,
        nixl_manager=fake_nixl,
    )  # type: ignore[assignment]
    with patch("modelexpress.engines.vllm.loader.drain_tensor_readers") as drain_mock:
        drain_mock.side_effect = TimeoutError("active reader")
        with pytest.raises(TimeoutError, match="active reader"):
            loader.on_sleep(2)
    assert loader._last_sleep_level is None

    with (
        patch("modelexpress.engines.vllm.loader.drain_tensor_readers"),
        patch("modelexpress.engines.vllm.loader.unpublish_metadata") as unpub,
    ):
        loader.on_sleep(2)
    unpub.assert_called_once()
    fake_lease.stop.assert_called_once()
    fake_nixl.shutdown.assert_called_once()
    assert loader._ctx.donor_lease is None
    assert loader._last_sleep_level == 2

    # Centralized publication mode (_heartbeat_threads without _worker_servers)
    # must also allow on_sleep/reload_model to unpublish cleanly without raising
    # the active-refit RuntimeError.
    from modelexpress.metadata import publish as publication

    monkeypatch.setitem(publication._heartbeat_threads, 0, MagicMock())
    monkeypatch.delitem(publication._worker_servers, 0, raising=False)
    with patch("modelexpress.engines.vllm.loader.unpublish_metadata") as unpub_central:
        loader.on_sleep(1)
    unpub_central.assert_called_once()
    assert loader._last_sleep_level == 1


def test_stubbed_stage_meta_parameters_ignored_and_failed_donor_releases_lease(
    monkeypatch,
):
    """Direct meta parameters on StageMissingLayer-stubbed modules (e.g. VLM
    delimiters under --language-model-only) are ignored during registration,
    while genuine registration failures immediately release donor_lease."""
    from modelexpress.load_strategy import base
    from modelexpress.load_strategy.context import LoadContext, LoadResult

    class StageMissingLayer(torch.nn.Module):
        pass

    root = torch.nn.Module()
    root.vision = StageMissingLayer()
    root.image_start = torch.nn.Parameter(torch.empty(8, device="meta"))
    root.active_weight = torch.nn.Parameter(torch.ones(8))

    monkeypatch.setattr(base, "is_nixl_available", lambda: True)
    monkeypatch.setattr(base, "_metadata_publication_configured", lambda _ctx: True)
    accel = SimpleNamespace(
        name="cuda",
        is_accel_tensor=lambda t: t.device.type == "cpu",
        tensor_mem_type=lambda _t: p2p_pb2.TENSOR_MEMORY_TYPE_VRAM,
    )
    adapter = MagicMock()
    adapter.discovers_host_parameters.return_value = False
    adapter.ignored_undiscovered_parameters.return_value = frozenset({"image_start"})
    adapter.discover_tensors.return_value = {"active_weight": root.active_weight}
    fake_mgr = MagicMock()
    fake_mgr.tensor_descriptors = []

    ctx = LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        identity=p2p_pb2.SourceIdentity(model_name="test/vlm"),
        worker_id="w0",
        local_rank=0,
        p2p_enabled=True,
        p2p_role="main",
        publication_namespace="",
        port_offset=0,
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={},
        nixl_manager=None,
        vmm_arena=None,
        adapter=adapter,
        accelerator_backend=accel,  # type: ignore[arg-type]
        mx_client=MagicMock(),
    )
    with patch.object(base, "_init_nixl_manager", return_value=fake_mgr):
        base.register_tensors(LoadResult(value=root, model=root), ctx)
    assert ctx.nixl_manager is fake_mgr

    # Now test a real registration failure on a donor holding donor_lease:
    bad_root = torch.nn.Module()
    bad_root.unmaterialized = torch.nn.Parameter(torch.empty(4, device="meta"))
    ctx_fail = LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        identity=p2p_pb2.SourceIdentity(model_name="test/vlm"),
        worker_id="w0",
        local_rank=0,
        p2p_enabled=True,
        p2p_role="main",
        publication_namespace="",
        port_offset=0,
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={},
        nixl_manager=None,
        vmm_arena=None,
        adapter=MagicMock(
            discovers_host_parameters=MagicMock(return_value=False),
            ignored_undiscovered_parameters=MagicMock(return_value=frozenset()),
        ),
        accelerator_backend=accel,  # type: ignore[arg-type]
        mx_client=MagicMock(),
        donor_lease=MagicMock(),
    )
    base.register_tensors(LoadResult(value=bad_root, model=bad_root), ctx_fail)
    assert ctx_fail.nixl_manager is None
    ctx_fail.donor_lease.stop.assert_called_once()


def test_unattached_relays_reject_cycles_and_wait_chunk_requires_live_lease():
    relay_a = TensorStreamHub(
        worker_id="relay-a",
        local_host="10.0.0.1",
        agent_name="agent-a",
        metadata_endpoint="10.0.0.1:6001",
        max_children=2,
        is_root=False,
    )
    relay_b = TensorStreamHub(
        worker_id="relay-b",
        local_host="10.0.0.1",
        agent_name="agent-b",
        metadata_endpoint="10.0.0.1:6002",
        max_children=2,
        is_root=False,
    )
    # Unattached relays cannot attach to each other before attaching to root.
    r_ab = relay_b.acquire_slot(
        mx_source_id="sid",
        worker_id="relay-b",
        follower_worker_id="relay-a",
        follower_host="10.0.0.1",
    )
    r_ba = relay_a.acquire_slot(
        mx_source_id="sid",
        worker_id="relay-a",
        follower_worker_id="relay-b",
        follower_host="10.0.0.1",
    )
    assert r_ab["accepted"] is False
    assert r_ab["reason"] == "relay_not_attached_to_upstream"
    assert r_ba["accepted"] is False

    # Once relay-a attaches to donor-0, relay-b can attach to relay-a, and
    # relay-a cannot later attach to relay-b (cycle_detected).
    relay_a.set_upstream_chain(("donor-0",))
    ok_ba = relay_a.acquire_slot(
        mx_source_id="",
        worker_id="relay-a",
        follower_worker_id="relay-b",
        follower_host="10.0.0.1",
    )
    assert ok_ba["accepted"] is True
    relay_b.set_upstream_chain(tuple(ok_ba["upstream_chain"]))
    cyc_ab = relay_b.acquire_slot(
        mx_source_id="",
        worker_id="relay-b",
        follower_worker_id="relay-a",
        follower_host="10.0.0.1",
    )
    assert cyc_ab["accepted"] is False
    assert cyc_ab["reason"] == "cycle_detected"

    # wait_chunk without a live slot lease returns aborted.
    meta_missing, _ = relay_a.wait_chunk(
        mx_source_id="",
        worker_id="relay-a",
        chunk_index=0,
        wait_timeout_s=0.1,
        slot_lease_id="",
    )
    assert meta_missing["aborted"] is True
    relay_a.release_slot(ok_ba["slot_lease_id"])
    meta_released, _ = relay_a.wait_chunk(
        mx_source_id="",
        worker_id="relay-a",
        chunk_index=0,
        wait_timeout_s=0.1,
        slot_lease_id=ok_ba["slot_lease_id"],
    )
    assert meta_released["aborted"] is True


def test_reparent_on_read_batch_failure_and_negative_slice_bounds():
    accel = _FakeAccelBackend()
    src_w = torch.arange(16, dtype=torch.int32)
    chunks = slice_tensors_into_chunks(
        {"w": src_w}, device_id=0, accelerator_backend=accel, chunk_bytes=32
    )
    hub_bad = TensorStreamHub(
        worker_id="p-bad",
        local_host="127.0.0.1",
        agent_name="ag-bad",
        metadata_endpoint="127.0.0.1:7001",
    )
    hub_good = TensorStreamHub(
        worker_id="p-good",
        local_host="127.0.0.1",
        agent_name="ag-good",
        metadata_endpoint="127.0.0.1:7002",
    )
    for idx, ch in enumerate(chunks):
        hub_bad.publish_chunk(ch, b"ag-bad", is_final=(idx == len(chunks) - 1))
        hub_good.publish_chunk(ch, b"ag-good", is_final=(idx == len(chunks) - 1))

    srv_bad = WorkerGrpcServer([], "sid", port=0, agent_name="ag-bad", worker_id="p-bad", stream_hub=hub_bad)
    srv_good = WorkerGrpcServer([], "sid", port=0, agent_name="ag-good", worker_id="p-good", stream_hub=hub_good)
    p1, p2 = srv_bad.start(), srv_good.start()
    srv_bad.set_mx_source_id("sid")
    srv_good.set_mx_source_id("sid")
    try:
        mx_client = MagicMock()
        mx_client.list_sources.return_value = SimpleNamespace(
            instances=[
                p2p_pb2.SourceInstanceRef(mx_source_id="sid", worker_id="p-bad", worker_rank=0, accelerator="cuda"),
                p2p_pb2.SourceInstanceRef(mx_source_id="sid", worker_id="p-good", worker_rank=0, accelerator="cuda"),
            ]
        )
        mx_client.get_metadata.side_effect = lambda mx_source_id, worker_id, timeout=30: SimpleNamespace(
            found=True,
            worker=p2p_pb2.WorkerMetadata(
                worker_rank=0,
                status=p2p_pb2.SOURCE_STATUS_INITIALIZING,
                worker_grpc_endpoint=f"127.0.0.1:{p1 if worker_id == 'p-bad' else p2}",
                agent_name="ag-bad" if worker_id == "p-bad" else "ag-good",
                accelerator="cuda",
            ),
        )

        class _FlakyNixl:
            nixl_metadata = b"local"

            def add_remote_agent(self, blob: bytes) -> str:
                return blob.decode()

            def remove_remote_agent(self, name: str) -> bool:
                return True

            def execute_read_batch(self, remote_agent_name, ranges, **kwargs):
                if remote_agent_name == "ag-bad":
                    raise RuntimeError("simulated UCX RDMA read failure")
                moved = 0
                for r_addr, l_addr, nbytes, _dev in ranges:
                    ctypes.memmove(l_addr, r_addr, nbytes)
                    moved += nbytes
                return moved, len(ranges), 0.001

        dst = torch.zeros_like(src_w)
        ctx = SimpleNamespace(
            global_rank=0,
            worker_rank=0,
            device_id=0,
            worker_id="f-0",
            identity=p2p_pb2.SourceIdentity(),
            p2p_source_identity=None,
            accelerator_backend=accel,
            mx_client=mx_client,
        )
        moved, count, _ = pull_and_relay_stream_chunks(
            ctx,  # type: ignore[arg-type]
            nixl_manager=_FlakyNixl(),  # type: ignore[arg-type]
            local_tensors={"w": dst},
            relay_hub=None,
            local_host="127.0.0.1",
            timeout_s=5.0,
        )
        assert moved == 64
        assert count == 1
        assert torch.equal(dst, src_w)
    finally:
        srv_bad.stop(grace=0.5)
        srv_good.stop(grace=0.5)


def test_publisher_holds_initializing_until_promoted_and_ready_fn_passes():
    from modelexpress.metadata.publisher import PublisherThread

    mx_client = MagicMock()
    statuses: list[int] = []

    def _upd(mx_source_id, worker_id, worker_rank, status, source_load=None):
        statuses.append(status)
        return True

    mx_client.update_status.side_effect = _upd
    gate = {"ready": False}
    pub = PublisherThread(
        mx_client=mx_client,
        mx_source_id="sid-1",
        worker_id="w-0",
        worker_rank=0,
        interval_secs=1,
        hold_initializing_until_ready=True,
    )
    try:
        pub._tick()
        assert statuses[-1] == p2p_pb2.SOURCE_STATUS_INITIALIZING
        pub.promote_to_ready(ready_fn=lambda: gate["ready"])
        pub._tick()
        assert statuses[-1] == p2p_pb2.SOURCE_STATUS_INITIALIZING
        gate["ready"] = True
        pub._tick()
        assert statuses[-1] == p2p_pb2.SOURCE_STATUS_READY
    finally:
        pub._stop_event.set()


def test_rdma_streaming_follower_imports_undiscovered_and_wraps_recovery_error():
    from modelexpress.adapter import StrategyRecoveryError
    from modelexpress.load_strategy.context import LoadContext, LoadResult
    from modelexpress.load_strategy.rdma_strategy import RdmaStrategy

    strat = RdmaStrategy()
    model = torch.nn.Linear(4, 4)
    adapter = MagicMock()
    adapter.prepare_rdma_target.side_effect = lambda r: r
    adapter.before_rdma_receive.side_effect = lambda r: r
    adapter.discovers_host_parameters.return_value = True
    adapter.ignored_undiscovered_parameters.return_value = frozenset()
    adapter.discover_tensors.return_value = dict(model.named_parameters())
    adapter.reinit_for_retry.side_effect = RuntimeError("reinit boom")

    ctx = LoadContext(
        model_config=SimpleNamespace(),
        load_config=SimpleNamespace(),
        target_device=torch.device("cpu"),
        identity=p2p_pb2.SourceIdentity(model_name="m"),
        worker_id="f0",
        local_rank=0,
        p2p_enabled=True,
        p2p_role="main",
        publication_namespace="",
        port_offset=0,
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=0,
        tensors={},
        nixl_manager=MagicMock(),
        vmm_arena=None,
        adapter=adapter,
        accelerator_backend=SimpleNamespace(
            name="cpu",
            is_accel_tensor=lambda t: True,
            tensor_mem_type=lambda _t: p2p_pb2.TENSOR_MEMORY_TYPE_DRAM,
        ),  # type: ignore[arg-type]
        mx_client=MagicMock(),
        serve_p2p_source=False,
    )
    with (
        patch(
            "modelexpress.metadata.publish._is_p2p_metadata_enabled",
            return_value=True,
        ),
        patch(
            "modelexpress.streaming_fanout.pull_and_relay_stream_chunks",
            side_effect=NotImplementedError("legacy peer"),
        ),
    ):
        with pytest.raises(StrategyRecoveryError, match="reinit boom"):
            strat._try_load_streaming_follower(LoadResult(value=model, model=model), ctx)
