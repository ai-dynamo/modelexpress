# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reader must release the source as part of the load, not at process exit.

Regression cover for nvbug 6519532, which reproduced on 0.5.0-rc.3 *after* the
peer-disconnect machinery had shipped: it was reachable only from an ``atexit``
hook, and the NIXL agent lives in a process that dies without running one. The
disconnect existed and never ran, leaving the source with a half-open QP that
stalled every later reader.

These drive ``_receive_from_peer`` rather than calling teardown directly, so
that reachability is asserted rather than assumed.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from modelexpress import p2p_pb2
from modelexpress.hixl_transfer import HixlTransferManager
from modelexpress.load_strategy.base import SourceTransferError
from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
from modelexpress.types import ManifestMismatchError

P2P_AGENT = "mx-auto-worker0-0d6a01a9"
BLOB_AGENT = "agent-from-blob"


def _descriptor(name="w0", mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_VRAM):
    return p2p_pb2.TensorDescriptor(
        name=name, addr=4096, size=128, device_id=0, dtype="torch.bfloat16", mem_type=mem_type
    )


def _manager():
    mgr = MagicMock()
    mgr.retains_source_read.return_value = False
    mgr.receive_from_source.return_value = (128, 1, 0.01)
    mgr.add_remote_agent.return_value = BLOB_AGENT
    mgr.remove_remote_agent.return_value = True
    return mgr


def _ctx(manager):
    # Matching accelerators and an adapter that does not demand an exact catalog
    # keep require_exact_match off, so these tests exercise peer lifecycle rather
    # than manifest strictness. Pinned rather than left to MagicMock, whose auto
    # attributes are truthy and would quietly turn strictness on.
    adapter = MagicMock()
    adapter.requires_exact_tensor_catalog.return_value = False
    return SimpleNamespace(
        global_rank=0,
        worker_rank=0,
        worker_id="target-0",
        is_reload=False,
        require_exact_tensor_catalog=False,
        nixl_manager=manager,
        accelerator_backend=SimpleNamespace(name="cuda", synchronize=MagicMock()),
        adapter=adapter,
        identity=SimpleNamespace(model_name="m"),
        mx_client=SimpleNamespace(
            worker_rpc_retry_policy=lambda: (0, 0.0),
        ),
    )


def _source_worker(p2p: bool):
    """A source the strategy will read from, in P2P or centralized mode."""
    return SimpleNamespace(
        agent_name=P2P_AGENT,
        # Presence of this endpoint is what selects the P2P branch.
        worker_grpc_endpoint="10.0.18.37:5556" if p2p else "",
        metadata_endpoint="10.0.18.37:5555",
        nixl_metadata=b"blob",
        accelerator="cuda",
    )


def _receive(manager, p2p=True, ctx=None, leased=True, register=None):
    strategy = RdmaStrategy()
    strategy.requires_tensor_read_lease = leased

    class _Lease:
        manifest = SimpleNamespace(
            tensors=[_descriptor()],
            metadata_endpoint="10.0.18.37:5555",
            agent_name=P2P_AGENT,
        )

        def __enter__(self):
            return self

        def close(self):
            callback = getattr(manager, "_tensor_lease_release", None)
            if callback is not None:
                callback()

        def __exit__(self, *_args):
            self.close()
            return None

    with (
        patch("modelexpress.load_strategy.rdma_strategy.register_tensors", side_effect=register),
        patch(
            "modelexpress.metadata.worker_server.prepare_tensor_read",
            return_value=(_Lease(), 0),
        ) as prepare_read,
        patch(
            "modelexpress.load_strategy.rdma_strategy.worker_tensor_descriptors",
            return_value=[_descriptor()],
        ),
    ):
        strategy._receive_from_peer(
            MagicMock(),
            ctx or _ctx(manager),
            _source_worker(p2p),
            "src-1",
            "source-worker-1",
        )
    return prepare_read


@pytest.mark.parametrize("p2p", [True, False])
def test_hixl_receive_uses_engine_endpoint_without_nixl(monkeypatch, p2p):
    monkeypatch.setitem(globals(), "P2P_AGENT", "hixl-peer")
    manager = MagicMock(spec=HixlTransferManager)
    manager.retains_source_read.return_value = False
    manager.receive_from_peer.return_value = (128, 1, 0.01)
    ctx = _ctx(manager)
    ctx.accelerator_backend.name = "npu"
    ctx.identity.extra_parameters = {"npu_transfer_backend": "hixl"}
    _receive(manager, p2p=p2p, ctx=ctx)
    endpoint, tensors, timeout = manager.receive_from_peer.call_args.args
    assert endpoint == "10.0.18.37:5555"
    assert [tensor.name for tensor in tensors] == ["w0"]
    assert timeout > 0


def test_hixl_rejects_nixl_agent_and_releases_read():
    manager = MagicMock(spec=HixlTransferManager)
    manager.retains_source_read.return_value = False
    manager._tensor_lease_release = MagicMock()
    with pytest.raises(SourceTransferError, match="HIXL source"):
        _receive(manager)
    manager.receive_from_peer.assert_not_called()
    manager._tensor_lease_release.assert_called_once()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 120.0), ("5", 5.0), ("0.5", 0.5), ("bad", 120.0), ("0", 120.0), ("nan", 120.0)],
)
def test_p2p_metadata_timeout(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MX_NIXL_METADATA_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("MX_NIXL_METADATA_TIMEOUT", value)
    monkeypatch.setenv("MX_TRANSFER_TIMEOUT", "37")
    mgr = _manager()

    _receive(mgr)

    mgr.fetch_remote_and_wait.assert_called_once_with(
        remote_agent_name=P2P_AGENT,
        ip="10.0.18.37",
        port=5555,
        timeout_seconds=expected,
    )
    assert mgr.receive_from_source.call_args.kwargs["timeout_seconds"] == 37.0


class TestReleaseOnTheLoadPath:
    def test_standard_p2p_does_not_prepare_a_tensor_read_lease(self):
        mgr = _manager()

        assert RdmaStrategy.requires_tensor_read_lease is False
        prepare_read = _receive(mgr, p2p=True, leased=False)

        prepare_read.assert_not_called()

    def test_p2p_uses_metadata_backend_retry_policy(self):
        mgr = _manager()
        ctx = _ctx(mgr)
        ctx.mx_client = SimpleNamespace(
            worker_rpc_retry_policy=lambda: (4, 0.25),
        )

        prepare_read = _receive(mgr, p2p=True, ctx=ctx)

        assert prepare_read.call_args.kwargs["max_retries"] == 4
        assert prepare_read.call_args.kwargs["retry_backoff_seconds"] == 0.25

    def test_p2p_source_is_released_after_a_successful_load(self):
        """The case rc.3 disproved: cleanup must not wait for interpreter exit."""
        mgr = _manager()
        _receive(mgr, p2p=True)
        mgr.remove_remote_agent.assert_called_once_with(P2P_AGENT)

    def test_the_released_peer_is_the_one_that_was_fetched(self):
        """Releasing a different name would leave the real QP half-open."""
        mgr = _manager()
        _receive(mgr, p2p=True)
        fetched = mgr.fetch_remote_and_wait.call_args.kwargs["remote_agent_name"]
        assert mgr.remove_remote_agent.call_args.args[0] == fetched

    def test_the_peer_outlives_the_transfer_and_the_device_sync(self):
        """Release has to be last. Disconnecting before the READ completes would
        tear down the QP under it, and doing so before the device sync would rely
        on receive_from_source's internal sync staying where it is - a silent
        corruption if that ever moves, rather than a loud failure."""
        mgr = _manager()
        order = []
        mgr.receive_from_source.side_effect = lambda **_: (
            order.append("transfer") or (128, 1, 0.01)
        )
        mgr.remove_remote_agent.side_effect = lambda *_: order.append("release") or True
        ctx = _ctx(mgr)
        ctx.accelerator_backend.synchronize.side_effect = lambda: order.append("sync")
        mgr._tensor_lease_release = lambda: order.append("lease_release")

        _receive(mgr, p2p=True, ctx=ctx)

        assert order == ["transfer", "sync", "release", "lease_release"]


class TestReleaseOnFailure:
    @pytest.mark.parametrize("p2p", [False, True])
    def test_pending_read_keeps_source_connection_and_lease(self, p2p):
        mgr = _manager()
        mgr.receive_cleanup_pending = True
        mgr.retains_source_read.return_value = True
        mgr.receive_from_source.side_effect = TimeoutError("Transfer timed out")
        mgr._tensor_lease_release = MagicMock()

        with pytest.raises(SourceTransferError):
            _receive(mgr, p2p=p2p)

        mgr.remove_remote_agent.assert_not_called()
        mgr._tensor_lease_release.assert_not_called()
        if p2p:
            release = mgr.receive_from_source.call_args.kwargs["release_source"]
            release()
            mgr._tensor_lease_release.assert_called_once()

    def test_older_pending_read_does_not_retain_new_source_lease(self):
        from modelexpress.nixl_transfer import NixlTransferManager, _PendingWeightRead

        mgr = _manager()
        old_release = MagicMock()
        pending = NixlTransferManager("target", 0, accelerator_backend=MagicMock())
        pending._agent = MagicMock()
        pending._pending_weight_read = _PendingWeightRead({}, release_source=old_release)
        mgr.receive_cleanup_pending = True
        mgr.receive_from_source.side_effect = pending.receive_from_source
        mgr.retains_source_read.side_effect = pending.retains_source_read
        mgr._tensor_lease_release = MagicMock()

        with pytest.raises(SourceTransferError, match="Previous model READ"):
            _receive(mgr)

        mgr._tensor_lease_release.assert_called_once()
        old_release.assert_not_called()
        assert pending.retains_source_read(old_release)

    def test_a_failed_transfer_still_releases_the_source(self):
        """The wedged-source case. A reader that times out and moves to the next
        candidate must not leave connection state behind on the way out."""
        mgr = _manager()
        mgr.receive_from_source.side_effect = TimeoutError("Transfer timed out")

        with pytest.raises(SourceTransferError):
            _receive(mgr, p2p=True)

        mgr.remove_remote_agent.assert_called_once_with(P2P_AGENT)

    def test_the_transfer_error_reaches_the_caller(self):
        """Retry and fallback both depend on the original failure propagating.

        The release cannot get in the way: remove_remote_agent logs and swallows
        its own failures by contract, so it has nothing to mask this with.
        """
        mgr = _manager()
        mgr.receive_from_source.side_effect = TimeoutError("Transfer timed out")

        with pytest.raises(SourceTransferError) as raised:
            _receive(mgr, p2p=True)

        assert isinstance(raised.value.__cause__, TimeoutError)

    def test_a_failure_before_the_transfer_still_releases_the_peer(self):
        """The peer is acquired before the transfer starts, so anything raising in
        between would leak it - and atexit is exactly what cannot be relied on to
        collect it."""
        mgr = _manager()

        class ExplodingBackend:
            @property
            def name(self):
                raise RuntimeError("accelerator backend gone")

        ctx = _ctx(mgr)
        ctx.accelerator_backend = ExplodingBackend()

        with pytest.raises(RuntimeError, match="accelerator backend gone"):
            _receive(mgr, p2p=True, ctx=ctx)

        mgr.remove_remote_agent.assert_called_once_with(P2P_AGENT)

    def test_a_half_finished_p2p_fetch_is_released(self):
        """fetch_remote_and_wait dials the source and only then waits, so a
        timeout can leave metadata that arrives afterwards. Claiming the name
        before the dial is what gives that late arrival something to release it."""
        mgr = _manager()
        mgr.fetch_remote_and_wait.side_effect = TimeoutError(
            "Timed out waiting for remote metadata"
        )

        with pytest.raises(TimeoutError):
            _receive(mgr, p2p=True)

        mgr.remove_remote_agent.assert_called_once_with(P2P_AGENT)

    def test_a_failed_blob_load_releases_nothing(self):
        """The centralized name only exists once add_remote_agent returns, so
        there is no peer to release if it raises. Releasing a name we never got
        would mean calling the manager with None."""
        mgr = _manager()
        mgr.add_remote_agent.side_effect = RuntimeError("bad metadata blob")

        with pytest.raises(RuntimeError, match="bad metadata blob"):
            _receive(mgr, p2p=False)

        mgr.remove_remote_agent.assert_not_called()


class TestCentralizedMode:
    def test_centralized_load_releases_the_peer_it_loaded(self):
        """Centralized readers load the source from a blob, so they own the same
        teardown duty - the asymmetry that wedges the source is identical."""
        mgr = _manager()
        _receive(mgr, p2p=False)
        mgr.add_remote_agent.assert_called_once_with(b"blob")
        mgr.remove_remote_agent.assert_called_once_with(BLOB_AGENT)

    def test_centralized_load_does_not_double_load_the_peer(self):
        """The strategy loads the peer so it holds the name; passing it through
        keeps receive_from_source from loading a second, untracked copy."""
        mgr = _manager()
        _receive(mgr, p2p=False)
        assert mgr.receive_from_source.call_args.kwargs["remote_agent_name"] == BLOB_AGENT


@pytest.mark.parametrize("p2p", [False, True])
def test_donor_preparation_precedes_registration(p2p):
    manager = _manager()
    ctx = _ctx(manager)
    events = []
    ctx.adapter.prepare_rdma_target_from_manifest.side_effect = (
        lambda result, tensors: events.append(("prepare", [t.name for t in tensors]))
    )
    _receive(manager, p2p=p2p, ctx=ctx,
             register=lambda *args: events.append(("register", None)))
    assert events == [("prepare", ["w0"]), ("register", None)]


@pytest.mark.parametrize("p2p", [False, True])
def test_source_memory_type_reaches_receive(p2p):
    manager = _manager()
    desc = _descriptor(mem_type=p2p_pb2.TENSOR_MEMORY_TYPE_DRAM)
    with patch(__name__ + "._descriptor", return_value=desc):
        _receive(manager, p2p=p2p)
    source_tensors = manager.receive_from_source.call_args.kwargs["source_tensors"]
    assert source_tensors[0].mem_type == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM


@pytest.mark.parametrize("p2p", [False, True])
def test_npu_layout_reaches_receive_in_both_metadata_modes(p2p):
    manager = _manager()
    ctx = _ctx(manager)
    ctx.accelerator_backend.name = "npu"
    source = _source_worker(p2p)
    source.accelerator = "npu"
    desc = _descriptor()
    desc.storage_layout = "test-layout"
    with patch(__name__ + "._descriptor", return_value=desc), patch(
        __name__ + "._source_worker", return_value=source
    ):
        _receive(manager, p2p=p2p, ctx=ctx)
    received = manager.receive_from_source.call_args.kwargs["source_tensors"]
    assert received[0].storage_layout == desc.storage_layout
    if p2p:
        manager.fetch_remote_and_wait.assert_called_once()
    else:
        manager.fetch_remote_and_wait.assert_not_called()
        manager.add_remote_agent.assert_called_once_with(b"blob")


def test_draft_preparation_uses_model_names_before_namespaced_registration():
    manager = _manager()
    ctx = _ctx(manager)
    ctx.p2p_role = "draft"
    ctx.draft_tensor_namespace = "__draft__/test/"
    ctx.tensors = {}
    name = ctx.draft_tensor_namespace + "w0"
    desc = _descriptor(name)
    with patch(__name__ + "._descriptor", return_value=desc):
        _receive(manager, ctx=ctx,
                 register=lambda *args: ctx.tensors.update({name: object()}))
    args = ctx.adapter.prepare_rdma_target_from_manifest.call_args.args
    assert [t.name for t in args[1]] == ["w0"]
    assert manager.receive_from_source.call_args.kwargs["source_tensors"][0].name == name


def test_prepare_failure_releases_lease_without_handshake():
    manager = _manager()
    released = []
    manager._tensor_lease_release = lambda: released.append(True)
    ctx = _ctx(manager)
    ctx.adapter.prepare_rdma_target_from_manifest.side_effect = RuntimeError("bad layout")
    with pytest.raises(RuntimeError, match="bad layout"):
        _receive(manager, ctx=ctx)
    assert released == [True]
    manager.fetch_remote_and_wait.assert_not_called()
    manager.receive_from_source.assert_not_called()


def test_reload_does_not_change_registered_runtime_layout():
    manager = _manager()
    ctx = _ctx(manager)
    ctx.is_reload = True
    _receive(manager, ctx=ctx)
    ctx.adapter.prepare_rdma_target_from_manifest.assert_not_called()


def test_exact_catalog_rejection_falls_back():
    """A reload that asks for an exact catalog passes that on, and a peer that
    does not name every target tensor fails the attempt before any write."""
    mgr = _manager()
    mgr.receive_from_source.side_effect = ManifestMismatchError("Tensor name mismatch")
    ctx = _ctx(mgr)
    ctx.require_exact_tensor_catalog = True

    with pytest.raises(SourceTransferError, match="Tensor name mismatch"):
        _receive(mgr, ctx=ctx)

    assert mgr.receive_from_source.call_args.kwargs["require_exact_match"] is True
    mgr.remove_remote_agent.assert_called_once_with(P2P_AGENT)
