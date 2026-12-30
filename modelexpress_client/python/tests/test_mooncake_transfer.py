# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Mooncake TransferEngine backend."""

from __future__ import annotations

import ctypes
import os
from typing import Any

import pytest
import torch
from modelexpress import envs
from modelexpress.mooncake_transfer import (
    MooncakeTransferManager,
    is_mooncake_available,
)
from modelexpress.transfer_factory import create_transfer_manager
from modelexpress_rl.refit.reshard.transport import NixlReshardTransport, ReadDescriptor


class _FakeEngine:
    def __init__(self, *, rpc_port: int = 19001, fail_attempts: int = 0) -> None:
        self.rpc_port = rpc_port
        self.fail_attempts = fail_attempts
        self.attempts = 0
        self.init_args: tuple[str, str, str, str] | None = None
        self.init_env: dict[str, str | None] = {}
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []

    def initialize(self, host: str, metadata_server: str, protocol: str, device_name: str) -> int:
        self.init_args = (host, metadata_server, protocol, device_name)
        self.init_env = {
            "MC_TEST": os.environ.get("MC_TEST"),
            "MC_FORCE_TCP": os.environ.get("MC_FORCE_TCP"),
        }
        return 0

    def get_rpc_port(self) -> int:
        return self.rpc_port

    def register_memory(self, addr: int, nbytes: int) -> int:
        self.registered[addr] = nbytes
        return 0

    def unregister_memory(self, addr: int) -> int:
        self.registered.pop(addr, None)
        self.unregistered.append(addr)
        return 0

    def _copy(self, local_addrs: list[int], remote_addrs: list[int], lengths: list[int]) -> int:
        self.attempts += 1
        if self.attempts <= self.fail_attempts:
            return -1
        for la, ra, nb in zip(local_addrs, remote_addrs, lengths, strict=True):
            ctypes.memmove(la, ra, nb)
        return 0

    def batch_transfer_sync_read(
        self, _session: str, local_addrs: list[int], remote_addrs: list[int], lengths: list[int]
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
    assert create_transfer_manager(agent_name="a", device_id=0).__class__.__name__ == "NixlTransferManager"
    monkeypatch.setenv("MX_TRANSFER_BACKEND", "mooncake")
    assert isinstance(create_transfer_manager(agent_name="b", device_id=0), MooncakeTransferManager)
    monkeypatch.setenv("MX_TRANSFER_BACKEND", "unknown")
    with pytest.raises(ValueError, match="Unsupported MX_TRANSFER_BACKEND"):
        create_transfer_manager(agent_name="c", device_id=0)


def test_lifecycle_env_promotion_and_force_tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeEngine(rpc_port=23456)
    monkeypatch.setenv("MX_MC_TEST", "1")
    monkeypatch.delenv("MC_TEST", raising=False)
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)

    mgr = MooncakeTransferManager("t-0", 0, host="10.0.0.1", protocol="tcp", engine_factory=lambda: fake)
    mgr.initialize()
    try:
        assert mgr.listen_port == 23456
        assert mgr.session_id == "10.0.0.1:23456"
        assert fake.init_env == {"MC_TEST": "1", "MC_FORCE_TCP": "1"}
        assert "MC_TEST" not in os.environ and "MC_FORCE_TCP" not in os.environ

        buf = torch.arange(128, dtype=torch.uint8)
        handle = mgr.register_dram_buffer(buf)
        mgr.register_tensors({"w": buf})
        mgr.deregister_memory(handle)
        assert buf.data_ptr() in fake.registered
    finally:
        mgr.shutdown()
    assert not fake.registered and buf.data_ptr() in fake.unregistered


def test_reshard_transport_end_to_end_copy() -> None:
    src_mgr = MooncakeTransferManager("amd-0", 0, host="10.0.0.1", protocol="tcp", engine_factory=lambda: _FakeEngine(rpc_port=21001))
    dst_mgr = MooncakeTransferManager("nv-0", 0, host="10.0.0.2", protocol="tcp", engine_factory=lambda: _FakeEngine(rpc_port=21002))
    src_mgr.initialize()
    dst_mgr.initialize()
    try:
        s1, s2 = torch.arange(256, dtype=torch.float32), torch.linspace(-1.0, 1.0, 128)
        d1, d2 = torch.zeros_like(s1), torch.zeros_like(s2)
        meta = src_mgr.register_tensors({"t1": s1, "t2": s2})
        dst_mgr.register_tensors({"t1": d1, "t2": d2})
        agent = dst_mgr.add_remote_agent(meta)

        transport = NixlReshardTransport(dst_mgr, {"s0": agent}, {"s0": 0}, timeout_seconds=10.0)
        transport.read([
            ReadDescriptor("s0", s1.data_ptr(), d1.data_ptr(), s1.nbytes),
            ReadDescriptor("s0", s2.data_ptr(), d2.data_ptr(), s2.nbytes),
        ])
        assert torch.equal(d1, s1) and torch.equal(d2, s2)
        assert transport.bytes_moved == s1.nbytes + s2.nbytes
    finally:
        dst_mgr.shutdown()
        src_mgr.shutdown()


def test_chunked_retry_and_exhausted_failure() -> None:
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
        moved, count, _ = mgr.execute_read_batch(agent, [(src.data_ptr(), dst.data_ptr(), 200, 0)])
        assert moved == 200 and count == 4 and torch.equal(dst, src)
    finally:
        mgr.shutdown()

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
            fail_mgr.execute_read_batch(agent, [(src.data_ptr(), dst.data_ptr(), 32, 0)])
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
        src, dst = torch.arange(4096, dtype=torch.float32), torch.zeros(4096, dtype=torch.float32)
        meta = src_mgr.register_tensors({"w": src})
        dst_mgr.register_tensors({"w": dst})
        agent = dst_mgr.add_remote_agent(meta)
        transport = NixlReshardTransport(dst_mgr, {"s0": agent}, {"s0": 0}, timeout_seconds=15.0)
        transport.read([ReadDescriptor("s0", src.data_ptr(), dst.data_ptr(), src.nbytes)])
        assert torch.equal(dst, src)
    finally:
        dst_mgr.shutdown()
        src_mgr.shutdown()
