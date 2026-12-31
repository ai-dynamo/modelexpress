# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Mooncake TransferEngine backend."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any

import pytest
import torch
from modelexpress import envs
from modelexpress.mooncake_transfer import (
    MooncakeTransferManager,
    is_mooncake_available,
)
from modelexpress.transfer_factory import create_transfer_manager
from modelexpress_rl.refit.reshard.transport import (
    NixlReshardTransport,
    ReadDescriptor,
)


class _FakeEngine:
    def __init__(
        self,
        *,
        rpc_port: int = 19001,
        fail_attempts: int = 0,
        fail_register_call: int = 0,
        block_event: threading.Event | None = None,
    ) -> None:
        self.rpc_port = rpc_port
        self.fail_attempts = fail_attempts
        self.fail_register_call = fail_register_call
        self.block_event = block_event
        self.attempts = 0
        self.register_calls = 0
        self.init_args: tuple[str, str, str, str] | None = None
        self.init_env: dict[str, str | None] = {}
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []

    def initialize(
        self, host: str, metadata_server: str, protocol: str, device_name: str
    ) -> int:
        self.init_args = (host, metadata_server, protocol, device_name)
        self.init_env = {
            "MC_TEST": os.environ.get("MC_TEST"),
            "MC_FORCE_TCP": os.environ.get("MC_FORCE_TCP"),
        }
        return 0

    def get_rpc_port(self) -> int:
        return self.rpc_port

    def register_memory(self, addr: int, nbytes: int) -> int:
        self.register_calls += 1
        if self.fail_register_call and self.register_calls == self.fail_register_call:
            return -1
        self.registered[addr] = nbytes
        return 0

    def unregister_memory(self, addr: int) -> int:
        self.registered.pop(addr, None)
        self.unregistered.append(addr)
        return 0

    def _copy(
        self, local_addrs: list[int], remote_addrs: list[int], lengths: list[int]
    ) -> int:
        if self.block_event is not None:
            self.block_event.wait(timeout=5.0)
        self.attempts += 1
        if self.attempts <= self.fail_attempts:
            return -1
        for la, ra, nb in zip(local_addrs, remote_addrs, lengths, strict=True):
            ctypes.memmove(la, ra, nb)
        return 0

    def batch_transfer_sync_read(
        self,
        _session: str,
        local_addrs: list[int],
        remote_addrs: list[int],
        lengths: list[int],
    ) -> int:
        return self._copy(local_addrs, remote_addrs, lengths)

    def transfer_sync_read(self, _session: str, la: int, ra: int, nb: int) -> int:
        return self._copy([la], [ra], [nb])


class _SingleReadEngine(_FakeEngine):
    def __getattribute__(self, name: str) -> Any:
        if name == "batch_transfer_sync_read":
            raise AttributeError(name)
        return super().__getattribute__(name)


def test_transfer_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MX_TRANSFER_BACKEND", raising=False)
    assert envs.MX_TRANSFER_BACKEND == "nixl"
    assert (
        create_transfer_manager(agent_name="a", device_id=0).__class__.__name__
        == "NixlTransferManager"
    )
    monkeypatch.setenv("MX_TRANSFER_BACKEND", "mooncake")
    assert isinstance(
        create_transfer_manager(agent_name="b", device_id=0), MooncakeTransferManager
    )
    monkeypatch.setenv("MX_TRANSFER_BACKEND", "unknown")
    with pytest.raises(ValueError, match="Unsupported MX_TRANSFER_BACKEND"):
        create_transfer_manager(agent_name="c", device_id=0)


def test_lifecycle_covering_views_and_conflicting_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeEngine(rpc_port=23456)
    monkeypatch.setenv("MX_MC_TEST", "1")
    monkeypatch.delenv("MC_TEST", raising=False)
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)

    mgr = MooncakeTransferManager(
        "t-0", 0, host="10.0.0.1", protocol="tcp", engine_factory=lambda: fake
    )
    mgr.initialize()
    try:
        assert mgr.listen_port == 23456
        assert mgr.session_id == "10.0.0.1:23456"
        assert fake.init_env == {"MC_TEST": "1", "MC_FORCE_TCP": "1"}
        assert "MC_TEST" not in os.environ and "MC_FORCE_TCP" not in os.environ

        buf = torch.arange(128, dtype=torch.uint8)
        handle = mgr.register_dram_buffer(buf)
        # Shorter view sharing the same base address reuses the covering 128B MR.
        mgr.register_tensors({"view": buf[:64]})
        mgr.deregister_memory(handle)
        assert buf.data_ptr() in fake.registered
        mgr.deregister_tensors(["view"])
        assert buf.data_ptr() not in fake.registered

        # Shorter registration followed by larger registration at same start addr fails.
        mgr.register_tensors({"small": buf[:64]})
        with pytest.raises(ValueError, match="Conflicting Mooncake registration"):
            mgr.register_dram_buffer(buf)
        assert buf.data_ptr() in fake.registered
    finally:
        mgr.shutdown()
    assert not fake.registered and buf.data_ptr() in fake.unregistered


def test_register_tensors_atomic_rollback() -> None:
    # 1) Non-contiguous second tensor leaves no leaked registration for the first.
    fake = _FakeEngine(rpc_port=23457)
    mgr = MooncakeTransferManager(
        "t-rb", 0, host="10.0.0.1", protocol="tcp", engine_factory=lambda: fake
    )
    mgr.initialize()
    try:
        existing = torch.arange(32, dtype=torch.uint8)
        mgr.register_tensors({"existing": existing})
        first = torch.arange(64, dtype=torch.uint8)
        bad = torch.arange(16, dtype=torch.uint8).view(4, 4).t()
        with pytest.raises(ValueError, match="must be contiguous"):
            mgr.register_additional_tensors({"first": first, "bad": bad})
        assert first.data_ptr() not in fake.registered
        assert existing.data_ptr() in fake.registered
    finally:
        mgr.shutdown()

    # 2) Engine register_memory failure on second tensor rolls back first only.
    fake2 = _FakeEngine(rpc_port=23458, fail_register_call=3)
    mgr2 = MooncakeTransferManager(
        "t-rb2", 0, host="10.0.0.1", protocol="tcp", engine_factory=lambda: fake2
    )
    mgr2.initialize()
    try:
        existing = torch.arange(32, dtype=torch.uint8)
        mgr2.register_tensors({"existing": existing})
        t1 = torch.arange(64, dtype=torch.uint8)
        t2 = torch.arange(64, dtype=torch.uint8)
        with pytest.raises(RuntimeError, match="register_memory"):
            mgr2.register_additional_tensors({"t1": t1, "t2": t2})
        assert t1.data_ptr() not in fake2.registered
        assert existing.data_ptr() in fake2.registered
    finally:
        mgr2.shutdown()


def test_buffered_additional_tensors_rebind() -> None:
    fake = _FakeEngine(rpc_port=23459)
    mgr = MooncakeTransferManager(
        "t-buf", 0, host="10.0.0.1", protocol="tcp", engine_factory=lambda: fake
    )
    mgr.initialize()
    try:
        slot_a = torch.arange(64, dtype=torch.uint8)
        slot_b = torch.arange(64, dtype=torch.uint8)
        mgr.register_additional_tensors({"slot_0": slot_a})
        assert slot_a.data_ptr() in fake.registered
        mgr.deregister_tensors(["slot_0"])
        assert slot_a.data_ptr() not in fake.registered
        mgr.register_additional_tensors({"slot_0": slot_b})
        assert slot_b.data_ptr() in fake.registered
    finally:
        mgr.shutdown()


def test_reshard_transport_end_to_end_copy() -> None:
    src_mgr = MooncakeTransferManager(
        "amd-0", 0, host="10.0.0.1", protocol="tcp",
        engine_factory=lambda: _FakeEngine(rpc_port=21001),
    )
    dst_mgr = MooncakeTransferManager(
        "nv-0", 0, host="10.0.0.2", protocol="tcp",
        engine_factory=lambda: _FakeEngine(rpc_port=21002),
    )
    src_mgr.initialize()
    dst_mgr.initialize()
    try:
        s1, s2 = torch.arange(256, dtype=torch.float32), torch.linspace(-1.0, 1.0, 128)
        d1, d2 = torch.zeros_like(s1), torch.zeros_like(s2)
        meta = src_mgr.register_tensors({"t1": s1, "t2": s2})
        dst_mgr.register_tensors({"t1": d1, "t2": d2})
        agent = dst_mgr.add_remote_agent(meta)

        transport = NixlReshardTransport(
            dst_mgr, {"s0": agent}, {"s0": 0}, timeout_seconds=10.0
        )
        transport.read([
            ReadDescriptor("s0", s1.data_ptr(), d1.data_ptr(), s1.nbytes),
            ReadDescriptor("s0", s2.data_ptr(), d2.data_ptr(), s2.nbytes),
        ])
        assert torch.equal(d1, s1) and torch.equal(d2, s2)
        assert transport.bytes_moved == s1.nbytes + s2.nbytes
    finally:
        dst_mgr.shutdown()
        src_mgr.shutdown()


def test_chunked_retry_timeout_fence_and_exhausted_failure() -> None:
    mgr = MooncakeTransferManager(
        "nv-chunk", 0, host="10.0.0.2", protocol="tcp", chunk_bytes=64, max_retries=3,
        engine_factory=lambda: _SingleReadEngine(rpc_port=22001, fail_attempts=1),
    )
    mgr.initialize()
    try:
        src, dst = torch.arange(200, dtype=torch.uint8), torch.zeros(200, dtype=torch.uint8)
        agent = mgr.add_remote_agent(
            b'{"agent_name":"amd-0","backend":"mooncake","protocol":"tcp","session_id":"10.0.0.1:22000","version":1}'
        )
        moved, count, _ = mgr.execute_read_batch(
            agent, [(src.data_ptr(), dst.data_ptr(), 200, 0)]
        )
        assert moved == 200 and count == 4 and torch.equal(dst, src)
    finally:
        mgr.shutdown()

    # Timeout fences subsequent post_read_batch until the in-flight read completes.
    release = threading.Event()
    hung = _FakeEngine(rpc_port=22003, block_event=release)
    t_mgr = MooncakeTransferManager(
        "nv-to", 0, host="10.0.0.2", protocol="tcp", max_retries=1,
        engine_factory=lambda: hung,
    )
    t_mgr.initialize()
    try:
        src, dst = torch.arange(32, dtype=torch.uint8), torch.zeros(32, dtype=torch.uint8)
        agent = t_mgr.add_remote_agent(
            b'{"agent_name":"amd-0","backend":"mooncake","protocol":"tcp","session_id":"10.0.0.1:22000","version":1}'
        )
        with pytest.raises(TimeoutError, match="completion is unknown"):
            t_mgr.execute_read_batch(
                agent, [(src.data_ptr(), dst.data_ptr(), 32, 0)], timeout_seconds=0.05
            )
        with pytest.raises(RuntimeError, match="timed-out read is still in flight"):
            t_mgr.post_read_batch(agent, [(src.data_ptr(), dst.data_ptr(), 32, 0)])
        release.set()
    finally:
        t_mgr.shutdown()

    fail_mgr = MooncakeTransferManager(
        "nv-fail", 0, host="10.0.0.2", protocol="tcp", max_retries=2,
        engine_factory=lambda: _FakeEngine(rpc_port=22002, fail_attempts=5),
    )
    fail_mgr.initialize()
    try:
        src, dst = torch.arange(32, dtype=torch.uint8), torch.zeros(32, dtype=torch.uint8)
        agent = fail_mgr.add_remote_agent(
            b'{"agent_name":"amd-0","backend":"mooncake","protocol":"tcp","session_id":"10.0.0.1:22000","version":1}'
        )
        with pytest.raises(RuntimeError, match="Mooncake read failed after 2 attempt"):
            fail_mgr.execute_read_batch(
                agent, [(src.data_ptr(), dst.data_ptr(), 32, 0)]
            )
    finally:
        fail_mgr.shutdown()


def test_real_mooncake_tcp_loopback() -> None:
    if not is_mooncake_available():
        pytest.skip("mooncake-transfer-engine is not installed")
    src_mgr = MooncakeTransferManager("real-src", 0, host="127.0.0.1", protocol="tcp")
    dst_mgr = MooncakeTransferManager("real-dst", 0, host="127.0.0.1", protocol="tcp")
    src_mgr.initialize()
    dst_mgr.initialize()
    try:
        src = torch.arange(4096, dtype=torch.float32)
        dst = torch.zeros(4096, dtype=torch.float32)
        meta = src_mgr.register_tensors({"w": src})
        dst_mgr.register_tensors({"w": dst})
        agent = dst_mgr.add_remote_agent(meta)
        transport = NixlReshardTransport(
            dst_mgr, {"s0": agent}, {"s0": 0}, timeout_seconds=15.0
        )
        transport.read([ReadDescriptor("s0", src.data_ptr(), dst.data_ptr(), src.nbytes)])
        assert torch.equal(dst, src)
    finally:
        dst_mgr.shutdown()
        src_mgr.shutdown()
