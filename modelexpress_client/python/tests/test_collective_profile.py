# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host diagnostics must not change refit order, fences, or failure handling."""

import json
import logging
import multiprocessing
from contextlib import contextmanager
from io import StringIO
from types import SimpleNamespace

import pytest

from modelexpress_rl.collective import RefitClientGenerator, envs, profile
from tests.test_collective_client import (
    FakeEngine,
    FakeRendezvous,
    FlakyReportRendezvous,
    _ReportRpcError,
    fake_nccl as fake_nccl,
    trainer,
)


@pytest.fixture(autouse=True)
def no_profile_directory(monkeypatch):
    monkeypatch.delenv("MX_NCCL_REFIT_PROFILE_DIR", raising=False)


def records(capsys):
    return [
        json.loads(line.split("M2N_PROFILE_JSON ", 1)[1])
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("M2N_PROFILE_JSON ")
    ]


def check_spans(record):
    spans = record["spans"]
    assert [s["span_id"] for s in spans] == list(range(len(spans)))
    for item in spans:
        assert item["duration_s"] == item["end_s"] - item["start_s"] >= 0
        if item["parent_span_id"] is not None:
            parent = spans[item["parent_span_id"]]
            assert (
                parent["start_s"] <= item["start_s"] <= item["end_s"] <= parent["end_s"]
            )
    for total in record["aggregated_host_spans"]:
        assert total["count"] > 0
        assert total["duration_s"] >= 0
        assert "start_s" not in total and "end_s" not in total
        assert total["parent_span_id"] is not None


@pytest.mark.parametrize("framework_info", [False, True])
def test_profile_sink_is_independent_of_framework_logging(
    framework_info, monkeypatch, capsys
):
    root = logging.getLogger()
    parent = logging.getLogger("modelexpress_rl")
    named = logging.getLogger(profile.__name__)
    ancestor_output, root_output = StringIO(), StringIO()
    handlers = [
        logging.StreamHandler(ancestor_output),
        logging.StreamHandler(root_output),
    ]
    monkeypatch.setattr(root, "handlers", [handlers[1]])
    monkeypatch.setattr(root, "level", logging.WARNING)
    monkeypatch.setattr(parent, "handlers", [handlers[0]])
    monkeypatch.setattr(parent, "level", logging.NOTSET)
    monkeypatch.setattr(parent, "propagate", True)
    monkeypatch.setattr(named, "handlers", [])
    monkeypatch.setattr(
        named, "level", logging.INFO if framework_info else logging.NOTSET
    )
    monkeypatch.setattr(named, "propagate", True)
    monkeypatch.setattr(named, "disabled", False)
    monkeypatch.setattr(named, "_cache", {})
    named.info("framework sentinel")
    expected = "framework sentinel\n" if framework_info else ""
    assert ancestor_output.getvalue() == root_output.getvalue() == expected
    state = [
        (log.level, list(log.handlers), log.propagate) for log in (root, parent, named)
    ]
    registry = dict(logging.Logger.manager.loggerDict)
    try:
        recorder = profile.RefitProfile(version="v1")
        recorder.emit("completed")
        recorder.emit("failed")
        [record] = records(capsys)
        assert record["status"] == "completed"
        assert ancestor_output.getvalue() == root_output.getvalue() == expected
        assert state == [
            (log.level, list(log.handlers), log.propagate)
            for log in (root, parent, named)
        ]
        assert logging.Logger.manager.loggerDict == registry
    finally:
        for handler in handlers:
            handler.close()


def test_file_sink_appends_records_and_uses_current_process_identity(
    monkeypatch, tmp_path, capsys
):
    directory = tmp_path / "profile"
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(directory))
    assert not directory.exists()
    recorder = profile.RefitProfile(version="v1", payload="x" * 262144)
    monkeypatch.setattr(profile.socket, "gethostname", lambda: "worker-a")
    monkeypatch.setattr(profile.os, "getpid", lambda: 101)
    recorder.emit("completed")
    recorder.emit("failed")
    profile.RefitProfile(version="v2").emit("completed")
    monkeypatch.setattr(profile.socket, "gethostname", lambda: "worker-b")
    monkeypatch.setattr(profile.os, "getpid", lambda: 202)
    profile.RefitProfile(version="v3").emit("completed")
    assert capsys.readouterr() == ("", "")
    first, second = sorted(directory.iterdir())
    assert first.name == "worker-a.101.mx_collective.log"
    assert second.name == "worker-b.202.mx_collective.log"
    lines = first.read_text().splitlines()
    assert len(lines) == 2 and len(lines[0]) > 262144
    saved = [json.loads(line.removeprefix("M2N_PROFILE_JSON ")) for line in lines]
    assert [item["version"] for item in saved] == ["v1", "v2"]
    assert saved[0]["payload"] == "x" * 262144
    [line] = second.read_text().splitlines()
    assert json.loads(line.removeprefix("M2N_PROFILE_JSON "))["version"] == "v3"


def test_file_sink_failure_preserves_refit_outcome(monkeypatch, tmp_path, capsys):
    path = tmp_path / "not-a-directory"
    path.write_text("existing content")
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(path))
    profile.RefitProfile(version="v1").emit("completed")
    assert path.read_text() == "existing content"
    assert capsys.readouterr() == ("", "")


def _emit_process_record(rank):
    profile.RefitProfile(version="v1", rank=rank, payload="x" * 524288).emit(
        "completed"
    )


def test_large_records_use_separate_process_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(tmp_path))
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(target=_emit_process_record, args=(rank,)) for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=15)
            assert process.exitcode == 0
        paths = list(tmp_path.glob("*.log"))
        assert {path.name for path in paths} == {
            f"{profile.socket.gethostname()}.{process.pid}.mx_collective.log"
            for process in processes
        }
        ranks = set()
        for path in paths:
            [line] = path.read_text().splitlines()
            item = json.loads(line.removeprefix("M2N_PROFILE_JSON "))
            assert item["payload"] == "x" * 524288
            ranks.add(item["rank"])
        assert ranks == {0, 1}
        assert capsys.readouterr() == ("", "")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(timeout=5)


def test_nested_spans_and_disconnected_aggregates(monkeypatch, capsys):
    ticks = iter([0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 9.0, 10.0])
    monkeypatch.setattr(profile.time, "monotonic", lambda: next(ticks))
    recorder = profile.RefitProfile(version="v1")
    with recorder.span("group", group_id=3):
        with recorder.span("issue"):
            pass
        with recorder.span("pre", aggregate=True):
            pass
        with recorder.span("pre", aggregate=True):
            pass
    recorder.emit("completed")
    recorder.emit("failed")
    [record] = records(capsys)
    check_spans(record)
    assert record["aggregated_host_spans"] == [
        {
            "name": "pre",
            "parent_span_id": 0,
            "group_id": 3,
            "duration_s": 5.0,
            "count": 2,
            "error_count": 0,
        }
    ]
    assert record["spans"][1]["group_id"] == 3


@pytest.mark.parametrize("suppress", [False, True])
def test_context_exception_behavior_is_preserved(suppress):
    error = RuntimeError("original")

    @contextmanager
    def context():
        try:
            yield "entered"
        except RuntimeError as caught:
            assert caught is error
            if not suppress:
                raise

    recorder = profile.RefitProfile(version="v1")
    with recorder.span("root"):
        if suppress:
            with profile.timed_context(recorder, "context", context()) as value:
                assert value == "entered"
                raise error
        else:
            with pytest.raises(RuntimeError) as raised:
                with profile.timed_context(recorder, "context", context()):
                    raise error
            assert raised.value is error
    assert not recorder._stack


def test_disabled_recorder_does_not_run(monkeypatch, fake_nccl, capsys, tmp_path):
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "0")
    directory = tmp_path / "disabled-profile"
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(directory))

    def forbidden(*args, **kwargs):
        pytest.fail("disabled profiling allocated a recorder")

    monkeypatch.setattr(profile, "RefitProfile", forbidden)
    client = trainer(FakeRendezvous(), FakeEngine())
    client.compute_plan()
    client.start_weight_update("v1", "op1")
    client.publish_weights("v1")
    client.finish_weight_update("v1")
    assert client._profile is None and not records(capsys)
    assert not directory.exists()


@pytest.mark.parametrize("role", ["trainer", "generator"])
@pytest.mark.parametrize("grouped", ["0", "1"])
def test_profile_matches_unprofiled_operations(
    role, grouped, monkeypatch, fake_nccl, capsys
):
    monkeypatch.setenv("MX_NCCL_REFIT_GROUPED_SUBMISSION", grouped)
    outcomes = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", enabled)
        fake_nccl.clear()
        engine = FakeEngine()
        rz = FakeRendezvous()
        rz.create_transfer = lambda *args, **kwargs: SimpleNamespace(operation_id="op1")
        if role == "trainer":
            client = trainer(rz, engine)
        else:
            client = RefitClientGenerator(
                rendezvous=rz,
                model_name="m",
                trainer_slots=["t0", "t1"],
                generator_slots=["g0", "g1"],
                source_partition_count=1,
                slot_id="g0",
                worker_id="w0",
                index_in_role=0,
            )
            client.initialize(engine)
        client.compute_plan()
        operation = client.create_operation("v1", key_prefix="test")
        client.start_weight_update("v1", operation)
        if role == "trainer":
            client.publish_weights("v1")
        else:
            client.update_weights("v1")
        assert not records(capsys)
        client.finish_weight_update("v1")
        outcomes.append((list(fake_nccl), list(engine.calls), list(rz.reports)))
        assert client._profile is None and client._half._profile is None
    assert outcomes[0] == outcomes[1]
    [record] = records(capsys)
    check_spans(record)
    assert (record["status"], record["role"], record["rank"], record["version"]) == (
        "completed",
        role,
        0,
        "v1",
    )
    names = {s["name"] for s in record["spans"]}
    assert {
        "create_operation",
        "bind_operation",
        "report",
        "watcher.enter",
        "watcher.exit",
    } <= names
    if role == "generator":
        assert {
            "issue_weights",
            "wait_weights",
            "loader.install",
            "loader.finish",
        } <= names
    totals = {s["name"]: s for s in record["aggregated_host_spans"]}
    for name in (
        "entry_lane_lookup",
        "pre_hook",
        "storage_check",
        "reshard_metadata",
        "native_reshard_host",
        "post_hook",
    ):
        assert totals[name]["count"] == 1 and totals[name]["group_id"] == 0


def test_failure_record_preserves_original_exception_and_abort(
    monkeypatch, fake_nccl, capsys
):
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "1")
    engine, rz = FakeEngine(), FakeRendezvous()
    client = trainer(rz, engine)
    client.compute_plan()
    error = RuntimeError("engine preparation failed")

    def fail(version):
        raise error

    engine.start_new_round = fail
    with pytest.raises(RuntimeError) as raised:
        client.start_weight_update("v1", "op1")
    assert raised.value is error
    assert rz.reports[-1]["succeeded"] is False
    assert "abort" in fake_nccl
    [record] = records(capsys)
    assert record["status"] == "failed"
    check_spans(record)


def test_pending_report_keeps_one_record_until_retry(monkeypatch, fake_nccl, capsys):
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "1")
    monkeypatch.setattr(profile.time, "sleep", lambda _: None)
    rz = FlakyReportRendezvous(failures=3)
    client = trainer(rz, FakeEngine())
    client.compute_plan()
    client.start_weight_update("v1", "op1")
    client.publish_weights("v1")
    with pytest.raises(_ReportRpcError):
        client.finish_weight_update("v1")
    assert not records(capsys) and client._profile is not None
    client.retry_report()
    [record] = records(capsys)
    check_spans(record)
    assert record["status"] == "completed"
    assert len([s for s in record["spans"] if s["name"] == "report"]) == 4


def test_profile_flag_is_opt_in_and_validated(monkeypatch):
    monkeypatch.delenv("MX_NCCL_REFIT_PROFILE", raising=False)
    assert envs.MX_NCCL_REFIT_PROFILE is False
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "1")
    assert envs.MX_NCCL_REFIT_PROFILE is True
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "invalid")
    with pytest.raises(ValueError, match="MX_NCCL_REFIT_PROFILE"):
        _ = envs.MX_NCCL_REFIT_PROFILE


def test_profile_directory_defaults_to_stderr(monkeypatch):
    assert envs.MX_NCCL_REFIT_PROFILE_DIR is None
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", "")
    assert envs.MX_NCCL_REFIT_PROFILE_DIR is None
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", "/tmp/refit-profile")
    assert envs.MX_NCCL_REFIT_PROFILE_DIR == "/tmp/refit-profile"


def test_logging_failure_cannot_replace_application_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("log sink closed")

    monkeypatch.setattr(logging.StreamHandler, "emit", fail)
    recorder = profile.RefitProfile(version="v1")
    original = RuntimeError("original")
    with pytest.raises(RuntimeError) as raised:
        try:
            with recorder.span("operation"):
                raise original
        finally:
            recorder.emit("failed")
    assert raised.value is original
