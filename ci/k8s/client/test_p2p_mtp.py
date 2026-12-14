# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

import test_p2p_k8s


def _phase(rank, role, *, p2p=True):
    return [
        f"[Worker {rank}] MxModelLoader starting "
        f"(model=test, p2p_enabled={p2p}, p2p_role={role})",
        f"[Worker {rank}] [TIMING] P2P transfer complete (channel=auto): 21 tensors",
        f"[Worker {rank}] MxModelLoader.load_model() COMPLETE in 1.0s",
    ]


def _check(monkeypatch, lines, tp_size=1, p2p_marker="P2P transfer complete"):
    monkeypatch.setattr(
        test_p2p_k8s, "_all_pod_logs", lambda *args: "\n".join(lines)
    )
    test_p2p_k8s.test_mtp_load_phases("test", True, tp_size, p2p_marker)


@pytest.mark.parametrize("channel", ["auto", "tcp"])
def test_p2p_marker_accepts_current_transfer_logs(monkeypatch, p2p_marker, channel):
    log = f"[Worker 0] [TIMING] P2P transfer complete (channel={channel}): 21 tensors"
    monkeypatch.setattr(test_p2p_k8s, "_all_pod_logs", lambda *args: log)
    test_p2p_k8s.test_rdma_transfer_logged("test", p2p_marker)


@pytest.mark.parametrize("marker", [
    "RDMA transfer complete", "SGLang MxModelLoader transfer_engine COMPLETE",
])
def test_p2p_checks_accept_custom_transfer_marker(monkeypatch, marker):
    lines = [
        f"[Worker 0] {marker}" if "P2P transfer complete" in line else line
        for line in _phase(0, "main") + _phase(0, "draft")
    ]
    _check(monkeypatch, lines, p2p_marker=marker)
    test_p2p_k8s.test_rdma_transfer_logged("test", marker)


def _format_log(message, *, style="vllm", second=48, pid=626):
    prefix = f"(EngineCore_DP0 pid={pid})"
    if style == "vllm":
        return f"{prefix} INFO 10-12 23:35:{second} [loader.py:159] {message}"
    return f"{prefix} [2026-10-12 23:35:{second}] INFO loader.py:159: {message}"


def _dual_handler_logs(lines, *, reverse=False):
    styles = ("mx", "vllm") if reverse else ("vllm", "mx")
    return [_format_log(line, style=style) for line in lines for style in styles]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_mtp_accepts_dual_handler_logs(monkeypatch, reverse, tp_size):
    ranks = [_phase(rank, "main") + _phase(rank, "draft") for rank in range(tp_size)]
    lines = [line for events in zip(*ranks) for line in events]
    _check(monkeypatch, _dual_handler_logs(lines, reverse=reverse), tp_size)


@pytest.mark.parametrize("reverse", [False, True])
def test_mtp_accepts_delayed_main_completion_log(monkeypatch, reverse):
    main = _phase(0, "main")
    draft = _phase(0, "draft")
    first, second = ("mx", "vllm") if reverse else ("vllm", "mx")
    lines = _dual_handler_logs(main[:2], reverse=reverse)
    lines += [
        _format_log(main[2], style=first),
        _format_log(draft[0], style=first),
        _format_log(main[2], style=second),
        _format_log(draft[0], style=second),
    ]
    lines += _dual_handler_logs(draft[1:], reverse=reverse)
    _check(monkeypatch, lines)


@pytest.mark.parametrize("duplicate", ["same_handler", "later_time", "other_process"])
def test_mtp_rejects_distinct_repeated_start(monkeypatch, duplicate):
    main = [_format_log(line) for line in _phase(0, "main")]
    main.insert(1, _format_log(
        _phase(0, "main")[0],
        style="vllm" if duplicate == "same_handler" else "mx",
        second=49 if duplicate == "later_time" else 48,
        pid=627 if duplicate == "other_process" else 626,
    ))
    with pytest.raises(AssertionError, match="before main completed"):
        _check(monkeypatch, main + _phase(0, "draft"))


def test_mtp_rejects_repeated_start_with_both_handlers(monkeypatch):
    main = _phase(0, "main")
    main.insert(1, main[0])
    with pytest.raises(AssertionError, match="before main completed"):
        _check(monkeypatch, _dual_handler_logs(main + _phase(0, "draft")))


def test_mtp_accepts_interleaved_rank_logs(monkeypatch):
    rank0 = _phase(0, "main") + _phase(0, "draft")
    rank1 = _phase(1, "main") + _phase(1, "draft")
    lines = [line for pair in zip(rank0, rank1) for line in pair]
    _check(monkeypatch, lines, tp_size=2)


@pytest.mark.parametrize("dual_handlers", [False, True])
@pytest.mark.parametrize("role", ["main", "draft"])
def test_mtp_rejects_missing_role_transfer(monkeypatch, role, dual_handlers):
    main = _phase(0, "main")
    draft = _phase(0, "draft")
    (main if role == "main" else draft).pop(1)
    with pytest.raises(AssertionError, match=f"no {role} P2P transfer"):
        lines = main + draft
        _check(monkeypatch, _dual_handler_logs(lines) if dual_handlers else lines)


def test_mtp_rejects_local_draft(monkeypatch):
    with pytest.raises(AssertionError, match="expected P2P-enabled draft"):
        _check(monkeypatch, _phase(0, "main") + _phase(0, "draft", p2p=False))


@pytest.mark.parametrize("dual_handlers", [False, True])
def test_mtp_rejects_storage_fallback_after_transfer(monkeypatch, dual_handlers):
    draft = _phase(0, "draft")
    draft.insert(2, "[Worker 0] Streaming weights from s3://checkpoint")
    with pytest.raises(AssertionError, match="fell back to ModelStreamer"):
        lines = _phase(0, "main") + draft
        _check(monkeypatch, _dual_handler_logs(lines) if dual_handlers else lines)


def test_mtp_does_not_borrow_transfer_from_another_rank(monkeypatch):
    rank0 = _phase(0, "main") + _phase(0, "draft")
    rank1 = _phase(1, "main") + _phase(1, "draft")
    rank1.pop(4)
    with pytest.raises(AssertionError, match="Rank 1: no draft P2P transfer"):
        _check(monkeypatch, rank0 + rank1, tp_size=2)


def test_mtp_rejects_incomplete_main(monkeypatch):
    with pytest.raises(AssertionError, match="before main completed"):
        _check(monkeypatch, _phase(0, "main")[:-1] + _phase(0, "draft"))


def test_mtp_skips_when_not_requested():
    with pytest.raises(pytest.skip.Exception):
        test_p2p_k8s.test_mtp_load_phases("test", False, 1, "P2P transfer complete")


def test_mtp_accepts_sglang_main_and_draft_logs(monkeypatch):
    lines = _phase(0, "main") + _phase(0, "draft")
    _check(monkeypatch, [line.replace("MxModelLoader", "SGLang MxModelLoader") for line in lines])
