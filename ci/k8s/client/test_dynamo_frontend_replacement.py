# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests: the source capture of `test_frontend_inference` when the frontend pod changes."""

import errno
import io
import itertools
import json
import subprocess
import urllib.error
from contextlib import contextmanager
from unittest.mock import call, patch

import pytest

# A plain module import, so that pytest does not collect the GPU test functions here.
import test_dynamo_p2p as dynamo_p2p


def _pods(*pods: tuple[str, bool, bool]) -> subprocess.CompletedProcess:
    """`kubectl get pods -o json` output for (uid, ready, deleting) tuples."""
    items = []
    for uid, ready, deleting in pods:
        metadata = {"uid": uid}
        if deleting:
            metadata["deletionTimestamp"] = "2026-12-08T15:27:46Z"
        status = {"conditions": [{"type": "Ready", "status": "True" if ready else "False"}]}
        items.append({"metadata": metadata, "status": status})
    return subprocess.CompletedProcess(["kubectl"], 0, json.dumps({"items": items}), "")


def _listings(*listings: subprocess.CompletedProcess):
    """Return each listing once, then repeat the last one."""
    remaining = list(listings)

    def kubectl(*args, namespace):
        assert args[:2] == ("get", "pods"), args
        assert "nvidia.com/dynamo-component-type=frontend" in args[3], args
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    return kubectl


@contextmanager
def _forwarded(*args, **kwargs):
    yield 18000


def _capture_source(tmp_path, kubectl, profile_results, route_results=(7, 7, 7), forward=_forwarded):
    """Run the source capture with scripted frontend pods, AIPerf runs and route probes.

    Each clock read advances 100 s, so every wait loop ends in a few iterations.
    """
    profiled = []
    clock = itertools.count(0, 100)

    def profile(url, model, directory, *, worker_id=None):
        profiled.append(directory.name)
        directory.mkdir(parents=True, exist_ok=False)
        result = profile_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    with patch.object(dynamo_p2p, "artifact_dir", return_value=tmp_path), \
            patch.object(dynamo_p2p, "port_forward", forward), \
            patch.object(dynamo_p2p, "_wait_for_worker_route", side_effect=list(route_results)) as route, \
            patch.object(dynamo_p2p, "_discovered_worker_ids", return_value={7}), \
            patch.object(dynamo_p2p, "profile", side_effect=profile), \
            patch.object(dynamo_p2p, "kubectl", side_effect=kubectl), \
            patch.object(dynamo_p2p.time, "sleep"), \
            patch.object(dynamo_p2p.time, "monotonic", side_effect=lambda: next(clock)):
        dynamo_p2p.test_frontend_inference("ns", "model", "dgd", True)
    return profiled, route.call_args_list


def test_replaced_frontend_runs_aiperf_once_more(tmp_path):
    # Same sequence as the Dec 8 nightly: the old pod is deleted, and a new pod starts later.
    kubectl = _listings(
        _pods(("old", True, False)),
        _pods(("old", True, False)),
        _pods(("old", True, True), ("new", False, False)),
        _pods(("new", False, False)),
        _pods(("new", True, False)),
    )
    refused = urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused"))
    with pytest.warns(UserWarning, match="frontend pod was replaced"):
        profiled, routes = _capture_source(
            tmp_path, kubectl, [AssertionError("AIPerf failed"), {"case": "row"}], route_results=(7, refused, 7, 7),
        )
    assert profiled == ["source", "source"]
    # The new frontend must serve the model first, then route to the source worker.
    assert routes == [call(18000, "model"), call(18000, "model"), call(18000, "model"), call(18000, "model", 7)]
    assert (tmp_path / "source-frontend-replaced").is_dir()
    assert json.loads((tmp_path / "source-worker.json").read_text()) == 7


def test_replacement_that_started_before_aiperf_is_used(tmp_path):
    # The old pod is already being deleted, and the new pod exists, when AIPerf starts.
    kubectl = _listings(
        _pods(("old", True, False)),
        _pods(("old", True, True), ("new", False, False)),
        _pods(("old", True, True), ("new", False, False)),
        _pods(("new", True, False)),
    )
    with pytest.warns(UserWarning, match="frontend pod was replaced"):
        profiled, _ = _capture_source(tmp_path, kubectl, [AssertionError("AIPerf failed"), {"case": "row"}])
    assert profiled == ["source", "source"]


def test_frontend_that_restarts_in_place_still_fails(tmp_path):
    kubectl = _listings(_pods(("old", True, False)), _pods(("old", True, False)), _pods(("old", False, False)))
    with pytest.raises(AssertionError, match="AIPerf failed"):
        _capture_source(tmp_path, kubectl, [AssertionError("AIPerf failed")])
    assert not (tmp_path / "source-frontend-replaced").exists()


def test_failure_after_the_replacement_is_not_retried(tmp_path):
    kubectl = _listings(_pods(("old", True, False)), _pods(("old", True, False)), _pods(("new", True, False)))
    with pytest.warns(UserWarning), pytest.raises(AssertionError, match="second run"):
        _capture_source(tmp_path, kubectl, [AssertionError("first run"), AssertionError("second run")])


def test_replacement_that_never_becomes_ready_fails(tmp_path):
    kubectl = _listings(
        _pods(("old", True, False)), _pods(("old", True, False)), _pods(("old", True, True), ("new", False, False)),
    )
    with pytest.warns(UserWarning), pytest.raises(AssertionError, match="No frontend pod became Ready"):
        _capture_source(tmp_path, kubectl, [AssertionError("AIPerf failed")])


def test_http_error_from_the_new_frontend_is_not_retried(tmp_path):
    kubectl = _listings(_pods(("old", True, False)), _pods(("old", True, False)), _pods(("new", True, False)))
    server_error = urllib.error.HTTPError("http://localhost:18000", 500, "error", {}, io.BytesIO(b"boom"))
    with pytest.warns(UserWarning), pytest.raises(urllib.error.HTTPError):
        _capture_source(tmp_path, kubectl, [AssertionError("AIPerf failed")], route_results=(7, server_error))


def test_frontend_replaced_before_the_test_is_waited_for(tmp_path):
    # Same sequence as the Dec 15 nightly: the node was removed before the test, and the new pod pulled its image for 112 s.
    listings = [_pods(("new", False, False)), _pods(("new", False, False)), _pods(("new", True, False))]
    kubectl = _listings(*listings)
    returned = []

    def recording_kubectl(*args, namespace):
        result = kubectl(*args, namespace=namespace)
        returned.append(result)
        return result

    @contextmanager
    def forwarded_once_ready(*args, **kwargs):
        assert returned and returned[-1] is listings[-1], "port-forward opened before the frontend pod was Ready"
        yield 18000

    profiled, _ = _capture_source(
        tmp_path, recording_kubectl, [{"case": "row"}], route_results=(7,), forward=forwarded_once_ready,
    )
    assert profiled == ["source"]
    assert len(returned) == 4  # three waits before the port-forward, one listing before AIPerf


def test_frontend_that_never_becomes_ready_fails_before_the_port_forward(tmp_path):
    kubectl = _listings(_pods(("new", False, False)))
    with pytest.raises(AssertionError, match="No frontend pod became Ready"):
        _capture_source(tmp_path, kubectl, [])
