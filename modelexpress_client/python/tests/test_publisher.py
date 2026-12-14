# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for source publication and heartbeat signaling."""

import threading
import time
from unittest.mock import MagicMock, call, patch

import pytest

from modelexpress.metadata.publisher import PublisherThread


@pytest.fixture
def mx_client():
    client = MagicMock()
    client.update_status.return_value = True
    return client


@pytest.fixture
def nixl_manager():
    manager = MagicMock()
    manager.is_healthy.return_value = True
    return manager


@pytest.fixture
def heartbeat(mx_client, nixl_manager):
    with patch.dict("os.environ", {"MX_HEARTBEAT_INTERVAL_SECS": "1"}):
        hb = PublisherThread(
            mx_client=mx_client,
            mx_source_id="abc123",
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
        )
    yield hb
    hb.stop()


class TestHeartbeatSendsReady:
    def test_sends_ready_when_healthy(self, heartbeat, mx_client, nixl_manager):
        heartbeat.start()
        time.sleep(1.5)
        heartbeat.stop()

        calls = mx_client.update_status.call_args_list
        assert len(calls) >= 1
        assert calls[0] == call(
            mx_source_id="abc123",
            worker_id="w1",
            worker_rank=0,
            status=2,  # SOURCE_STATUS_READY
            source_load=None,
        )

    def test_skips_when_unhealthy(self, heartbeat, mx_client, nixl_manager):
        nixl_manager.is_healthy.return_value = False
        heartbeat.start()
        time.sleep(1.5)
        heartbeat.stop()

        # Only the _mark_stale call from stop(), no READY calls
        ready_calls = [
            c for c in mx_client.update_status.call_args_list
            if c == call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=2,
                source_load=None,
            )
        ]
        assert len(ready_calls) == 0

    def test_multiple_ticks_refresh_updated_at(self, heartbeat, mx_client):
        heartbeat.start()
        time.sleep(2.5)
        heartbeat.stop()

        # At 1s interval, 2.5s sleep should give at least 2 READY calls
        ready_calls = [
            c for c in mx_client.update_status.call_args_list
            if c == call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=2,
                source_load=None,
            )
        ]
        assert len(ready_calls) >= 2


class TestPublisherPublishAndReady:
    def test_first_tick_publishes_then_sends_ready(self, mx_client, nixl_manager):
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=lambda: "abc123",
            interval_secs=1,
        )

        publisher._tick()

        assert publisher.mx_source_id == "abc123"
        assert mx_client.update_status.call_args_list == [
            call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=2,
                source_load=None,
            )
        ]

    def test_tick_publishes_provider_source_load(self, mx_client, nixl_manager):
        # A non-zero source_load_provider value is forwarded on update_status.
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=lambda: "abc123",
            interval_secs=1,
            source_load_provider=lambda: 0.73,
        )

        publisher._tick()

        assert mx_client.update_status.call_args_list == [
            call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=2,
                source_load=0.73,
            )
        ]

    def test_tick_provider_error_falls_back_to_none(self, mx_client, nixl_manager):
        # A provider that raises must not break the heartbeat; it leaves the
        # load unset (None), never a fake 0.0 that would read as idle.
        def boom() -> float:
            raise RuntimeError("sampler exploded")

        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=lambda: "abc123",
            interval_secs=1,
            source_load_provider=boom,
        )

        publisher._tick()

        assert mx_client.update_status.call_args_list == [
            call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=2,
                source_load=None,
            )
        ]

    def test_ready_gate_blocks_publish(self, mx_client, nixl_manager):
        publish = MagicMock(return_value="abc123")
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=publish,
            ready_fn=lambda: False,
            interval_secs=1,
        )

        publisher._tick()

        publish.assert_not_called()
        mx_client.update_status.assert_not_called()

    def test_ready_gate_is_polled_before_heartbeat_interval(self, mx_client, nixl_manager):
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=MagicMock(return_value="abc123"),
            ready_fn=lambda: False,
            interval_secs=30,
        )
        waits = []

        def stop_after_wait(timeout):
            waits.append(timeout)
            publisher._stop_event.set()

        with patch.object(publisher._stop_event, "wait", side_effect=stop_after_wait):
            publisher._run()

        assert waits == [5]

    def test_can_stop_after_publish_without_heartbeat(self, mx_client, nixl_manager):
        ready = MagicMock(return_value=True)
        publish = MagicMock(return_value="abc123")
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=publish,
            ready_fn=ready,
            heartbeat_after_publish=False,
            interval_secs=1,
        )

        publisher._tick()
        publisher._tick()

        assert publisher.mx_source_id == "abc123"
        mx_client.update_status.assert_not_called()
        assert publisher._stop_event.is_set()
        ready.assert_called_once_with()
        publish.assert_called_once_with()

    def test_publish_failure_can_stop_without_retrying(
        self, mx_client, nixl_manager, caplog
    ):
        publish = MagicMock(side_effect=RuntimeError("put chunk failed"))
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=publish,
            interval_secs=1,
            heartbeat_after_publish=False,
            retry_publish_on_failure=False,
        )

        with caplog.at_level("ERROR", logger="modelexpress.metadata.publisher"):
            assert publisher._tick() is None
            publisher._tick()

        publish.assert_called_once_with()
        assert publisher._stop_event.is_set()
        assert "Source publish failed; not retrying" in caplog.text


class TestHeartbeatStop:
    def test_stop_marks_stale(self, heartbeat, mx_client):
        heartbeat.start()
        time.sleep(1.5)  # Let at least one READY go through
        heartbeat.stop()

        stale_calls = [
            c for c in mx_client.update_status.call_args_list
            if c == call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=3,  # SOURCE_STATUS_STALE
                source_load=None,
            )
        ]
        assert len(stale_calls) == 1

    def test_stop_without_ready_skips_stale(self, heartbeat, mx_client, nixl_manager):
        nixl_manager.is_healthy.return_value = False
        heartbeat.start()
        time.sleep(1.5)
        heartbeat.stop()

        # Never became READY, so _mark_stale should not send STALE
        stale_calls = [
            c for c in mx_client.update_status.call_args_list
            if c == call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=3,
                source_load=None,
            )
        ]
        assert len(stale_calls) == 0

    def test_stop_is_idempotent(self, heartbeat, mx_client):
        heartbeat.start()
        time.sleep(1.5)
        heartbeat.stop()
        heartbeat.stop()  # Second stop should not send another STALE

        stale_calls = [
            c for c in mx_client.update_status.call_args_list
            if c == call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=3,
                source_load=None,
            )
        ]
        assert len(stale_calls) == 1


class TestHeartbeatOnExit:
    def test_on_exit_marks_stale(self, heartbeat, mx_client):
        heartbeat.start()
        time.sleep(1.5)
        heartbeat._on_exit()

        stale_calls = [
            c for c in mx_client.update_status.call_args_list
            if c == call(
                mx_source_id="abc123",
                worker_id="w1",
                worker_rank=0,
                status=3,
                source_load=None,
            )
        ]
        assert len(stale_calls) == 1

    def test_on_exit_swallows_errors(self, heartbeat, mx_client):
        heartbeat.start()
        time.sleep(1.5)
        mx_client.update_status.side_effect = RuntimeError("connection lost")
        heartbeat._on_exit()  # Should not raise

    def test_on_exit_orders_stale_after_inflight_ready(self, heartbeat, mx_client):
        ready_started = threading.Event()
        release_ready = threading.Event()

        def update_status(**kwargs):
            if kwargs["status"] == 2:
                ready_started.set()
                release_ready.wait(timeout=5)
            return True

        mx_client.update_status.side_effect = update_status
        heartbeat.start()
        assert ready_started.wait(timeout=5)

        exit_thread = threading.Thread(target=heartbeat._on_exit)
        exit_thread.start()
        assert heartbeat._stop_event.wait(timeout=5)
        release_ready.set()
        exit_thread.join(timeout=5)

        assert not exit_thread.is_alive()
        statuses = [call.kwargs["status"] for call in mx_client.update_status.call_args_list]
        assert statuses == [2, 3]


class TestHeartbeatReRegistration:
    """Recovery when the server rejects heartbeats (e.g. its store was reset)."""

    def _publisher(self, mx_client, nixl_manager, publish):
        return PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=publish,
            interval_secs=1,
        )

    def test_consecutive_rejections_trigger_republish(self, mx_client, nixl_manager):
        publish = MagicMock(side_effect=["id1", "id2"])
        publisher = self._publisher(mx_client, nixl_manager, publish)
        # Publish succeeds, then the server loses the registration: two
        # rejected heartbeats, then the re-published source heartbeats fine.
        mx_client.update_status.side_effect = [True, False, False, True]

        publisher._tick()  # publish id1 + READY accepted
        publisher._tick()  # rejected (1/2)
        assert publisher.mx_source_id == "id1"
        publisher._tick()  # rejected (2/2) -> re-registration scheduled
        assert publisher.mx_source_id is None
        publisher._tick()  # re-publish id2 + READY accepted

        assert publish.call_count == 2
        assert publisher.mx_source_id == "id2"
        ready_ids = [
            c.kwargs["mx_source_id"]
            for c in mx_client.update_status.call_args_list
            if c.kwargs["status"] == 2
        ]
        assert ready_ids == ["id1", "id1", "id1", "id2"]

    def test_single_rejection_does_not_republish(self, mx_client, nixl_manager):
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(mx_client, nixl_manager, publish)
        # Rejections never happen twice in a row.
        mx_client.update_status.side_effect = [True, False, True, False, True]

        for _ in range(5):
            publisher._tick()

        publish.assert_called_once_with()
        assert publisher.mx_source_id == "id1"

    def test_accepted_heartbeat_resets_rejection_count(self, mx_client, nixl_manager):
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(mx_client, nixl_manager, publish)
        mx_client.update_status.side_effect = [True, False, True, False, False]

        for _ in range(4):
            publisher._tick()
        assert publisher.mx_source_id == "id1"  # count was reset by tick 3
        publisher._tick()  # second consecutive rejection -> re-register

        assert publisher.mx_source_id is None

    def test_republish_resets_publish_timeout_window(self, mx_client, nixl_manager):
        publish = MagicMock(side_effect=["id1", "id2"])
        publisher = self._publisher(mx_client, nixl_manager, publish)
        mx_client.update_status.side_effect = [True, False, False, True]
        # Pretend the initial publish already used up its timeout.
        publisher._tick()
        publisher._publish_started_at = time.monotonic() - 10_000
        publisher._publish_given_up = True

        publisher._tick()
        publisher._tick()  # triggers re-registration
        assert publisher._publish_started_at is None
        assert publisher._publish_given_up is False
        publisher._tick()

        assert publisher.mx_source_id == "id2"
        assert not publisher._stop_event.is_set()

    def test_rejections_without_publish_fn_warn_once_and_keep_heartbeating(
        self, mx_client, nixl_manager, caplog
    ):
        publisher = PublisherThread(
            mx_client=mx_client,
            mx_source_id="abc123",
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            interval_secs=1,
        )
        mx_client.update_status.return_value = False

        with caplog.at_level("WARNING", logger="modelexpress.metadata.publisher"):
            for _ in range(6):
                publisher._tick()

        # Cannot recover, but keeps trying and stays on the cached id.
        assert publisher.mx_source_id == "abc123"
        assert mx_client.update_status.call_count == 6
        warnings = [
            r for r in caplog.records if "no publish_fn" in r.getMessage()
        ]
        assert len(warnings) == 1

    def test_transport_error_does_not_trigger_republish(self, mx_client, nixl_manager):
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(mx_client, nixl_manager, publish)
        mx_client.update_status.side_effect = [
            True,
            RuntimeError("unreachable"),
            RuntimeError("unreachable"),
            True,
        ]

        publisher._tick()
        for _ in range(2):
            with pytest.raises(RuntimeError):
                publisher._tick()
        publisher._tick()

        # Server was unreachable, not rejecting: keep the cached id.
        publish.assert_called_once_with()
        assert publisher.mx_source_id == "id1"

    def test_stop_while_reregistration_pending_does_not_raise(
        self, mx_client, nixl_manager
    ):
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(mx_client, nixl_manager, publish)
        mx_client.update_status.side_effect = [True, False, False]

        for _ in range(3):
            publisher._tick()
        assert publisher.mx_source_id is None

        mx_client.update_status.side_effect = None
        mx_client.update_status.reset_mock()
        publisher.stop()

        # No mx_source_id left, so no STALE update is sent.
        stale_calls = [
            c for c in mx_client.update_status.call_args_list
            if c.kwargs.get("status") == 3
        ]
        assert stale_calls == []


class TestPublishTimeout:
    """Publication timeout behavior for bounded and resident sources."""

    def _publisher(self, mx_client, nixl_manager, publish, **overrides):
        """Build a publishing thread with a short 10s publish timeout."""
        kwargs = dict(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=publish,
            interval_secs=1,
            publish_timeout_secs=10,
        )
        kwargs.update(overrides)
        return PublisherThread(**kwargs)

    def _overdue(self, publisher):
        """Pretend the publish window is long gone."""
        publisher._publish_started_at = time.monotonic() - 10_000
        return publisher

    def test_zero_timeout_keeps_trying(self, mx_client, nixl_manager):
        """A zero timeout retries indefinitely."""
        publish = MagicMock(side_effect=RuntimeError("server down"))
        with patch.dict("os.environ", {"MX_PUBLISH_TIMEOUT_SECS": "0"}):
            publisher = self._overdue(
                self._publisher(
                    mx_client, nixl_manager, publish, publish_timeout_secs=None
                )
            )

        publisher._tick()

        assert not publisher._stop_event.is_set()
        assert publish.call_count == 1

    def test_zero_timeout_recovers_when_server_returns(
        self, mx_client, nixl_manager
    ):
        """An unlimited publisher recovers once the server returns."""
        publish = MagicMock(side_effect=[RuntimeError("server down"), "id1"])
        with patch.dict("os.environ", {"MX_PUBLISH_TIMEOUT_SECS": "0"}):
            publisher = self._overdue(
                self._publisher(
                    mx_client, nixl_manager, publish, publish_timeout_secs=None
                )
            )

        publisher._tick()  # overdue but keeps going
        publisher._tick()  # server back: publishes

        assert publisher.mx_source_id == "id1"
        assert not publisher._stop_event.is_set()
        ready_calls = [
            c
            for c in mx_client.update_status.call_args_list
            if c.kwargs.get("status") == 2
        ]
        assert len(ready_calls) == 1

    def test_positive_timeout_still_gives_up(self, mx_client, nixl_manager):
        """A positive timeout stops the thread after its deadline."""
        publish = MagicMock(side_effect=RuntimeError("server down"))
        publisher = self._overdue(
            self._publisher(mx_client, nixl_manager, publish)
        )

        publisher._tick()

        assert publisher._stop_event.is_set()
        assert publish.call_count == 0



class TestTimeoutStartsWhenReady:
    """The publish timeout can exclude a slow readiness wait."""

    def _publisher(self, mx_client, nixl_manager, publish, ready, **overrides):
        kwargs = {
            "mx_client": mx_client,
            "worker_id": "w1",
            "worker_rank": 0,
            "nixl_manager": nixl_manager,
            "publish_fn": publish,
            "ready_fn": ready,
            "interval_secs": 1,
            "publish_timeout_secs": 10,
            "timeout_starts_when_ready": True,
        }
        kwargs.update(overrides)
        return PublisherThread(**kwargs)

    def test_slow_warmup_does_not_use_up_the_timeout(
        self, mx_client, nixl_manager
    ):
        """Waiting on readiness past the timeout does not stop the publisher."""
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(
            mx_client, nixl_manager, publish, lambda: False
        )
        publisher._ready_wait_started_at = time.monotonic() - 10_000

        publisher._tick()

        assert not publisher._stop_event.is_set()
        assert publisher._publish_started_at is None
        publish.assert_not_called()

    def test_publishes_once_ready_after_long_warmup(
        self, mx_client, nixl_manager
    ):
        """A source that becomes ready after the timeout still publishes."""
        ready = MagicMock(side_effect=[False, True])
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(mx_client, nixl_manager, publish, ready)

        publisher._tick()
        # Pretend the warm-up took far longer than the publish timeout.
        publisher._ready_wait_started_at = time.monotonic() - 10_000
        if publisher._publish_started_at is not None:
            publisher._publish_started_at = time.monotonic() - 10_000
        publisher._tick()

        assert publisher.mx_source_id == "id1"
        assert not publisher._stop_event.is_set()

    def test_timeout_starts_at_first_ready(self, mx_client, nixl_manager):
        """Once ready, failed publishes still give up after the timeout."""
        publish = MagicMock(side_effect=RuntimeError("server down"))
        publisher = self._publisher(
            mx_client, nixl_manager, publish, lambda: True
        )

        publisher._tick()
        assert publisher._ready_seen
        assert publisher._publish_started_at is not None
        assert not publisher._stop_event.is_set()

        publisher._publish_started_at = time.monotonic() - 10_000
        publisher._tick()

        assert publisher._stop_event.is_set()
        assert publish.call_count == 1

    def test_default_timeout_still_covers_readiness(
        self, mx_client, nixl_manager
    ):
        """Without the flag (artifact publishers), readiness counts against the timeout."""
        publish = MagicMock(return_value="id1")
        publisher = self._publisher(
            mx_client,
            nixl_manager,
            publish,
            lambda: False,
            timeout_starts_when_ready=False,
        )
        publisher._publish_started_at = time.monotonic() - 10_000

        publisher._tick()

        assert publisher._stop_event.is_set()
        publish.assert_not_called()

    def test_logs_progress_while_waiting(self, mx_client, nixl_manager, caplog):
        """A long readiness wait is logged instead of being silent."""
        publisher = self._publisher(
            mx_client, nixl_manager, MagicMock(return_value="id1"), lambda: False
        )
        publisher._ready_wait_started_at = time.monotonic() - 600
        publisher._next_ready_wait_log_at = time.monotonic() - 1

        with caplog.at_level("INFO", logger="modelexpress.metadata.publisher"):
            publisher._tick()

        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "Still waiting for the source to be ready" in m
            and "starts once ready" in m
            for m in messages
        )

    def test_progress_log_is_throttled(self, mx_client, nixl_manager, caplog):
        """The first wait arms the log timer instead of logging immediately."""
        publisher = self._publisher(
            mx_client, nixl_manager, MagicMock(return_value="id1"), lambda: False
        )

        with caplog.at_level("INFO", logger="modelexpress.metadata.publisher"):
            publisher._tick()
            publisher._tick()

        assert not any(
            "Still waiting" in r.getMessage() for r in caplog.records
        )

class TestHeartbeatDaemon:
    def test_thread_is_daemon(self, heartbeat):
        heartbeat.start()
        assert heartbeat._thread.daemon is True

    def test_update_status_error_does_not_crash_thread(self, heartbeat, mx_client):
        mx_client.update_status.side_effect = [
            RuntimeError("transient"),  # First tick fails
            True,                        # Second tick succeeds
            True,
        ]
        heartbeat.start()
        time.sleep(2.5)

        assert heartbeat._thread.is_alive()


class TestSourceLoadPresence:
    """The publisher forwards exactly what the provider knows: a reading, or None."""

    def test_provider_reading_is_forwarded(self, mx_client, nixl_manager):
        publisher = PublisherThread(
            mx_client=mx_client,
            mx_source_id="abc123",
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            source_load_provider=lambda: 0.3,
        )
        publisher._update_status(2)
        kwargs = mx_client.update_status.call_args.kwargs
        assert kwargs["source_load"] == 0.3

    def test_provider_none_is_forwarded_as_none(self, mx_client, nixl_manager):
        publisher = PublisherThread(
            mx_client=mx_client,
            mx_source_id="abc123",
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            source_load_provider=lambda: None,
        )
        publisher._update_status(2)
        assert mx_client.update_status.call_args.kwargs["source_load"] is None


class TestPublisherRepublish:
    def test_republish_runs_publish_fn_again(self, mx_client, nixl_manager):
        published = iter(["first", "second"])
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            publish_fn=lambda: next(published),
            interval_secs=1,
        )
        publisher._tick()
        assert publisher.mx_source_id == "first"

        publisher.republish()
        assert publisher.mx_source_id is None
        publisher._tick()
        assert publisher.mx_source_id == "second"

    def test_republish_without_publish_fn_is_noop(self, mx_client, nixl_manager):
        publisher = PublisherThread(
            mx_client=mx_client,
            worker_id="w1",
            worker_rank=0,
            nixl_manager=nixl_manager,
            mx_source_id="fixed",
            interval_secs=1,
        )
        publisher.republish()
        assert publisher.mx_source_id == "fixed"
