# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-topology SGLang startup policy and offline tuning snapshots."""

import json
from pathlib import Path

import pytest

from modelexpress.engines.sglang.startup import prepare_launch, seal_tuning_snapshot


def launch(monkeypatch, args=None, **options):
    config = {"role": "target", "optimized_install": True, **options}
    monkeypatch.setenv("MX_P2P_CROSS_TOPOLOGY", json.dumps(config))
    return prepare_launch(["--tp", "8"] if args is None else args)


@pytest.fixture
def tuning(tmp_path, monkeypatch):
    root = tmp_path / "source"
    path = root / "0.7.1" / "sm100" / "test-key"
    path.mkdir(parents=True)
    for i in range(8):
        (path / f"rank_tp{i}_pp0_dp0.json").write_text(
            json.dumps({"_metadata": {"gpu": "GB200"}, "op": ["runner", 1]})
        )
    monkeypatch.setenv("MX_ARTIFACT_COMPILE_CONFIG_DIGEST", "tp8-recipe")
    monkeypatch.setenv("SGLANG_CACHE_DIR", str(tmp_path / "target"))
    return root


@pytest.fixture
def snapshot(tuning, tmp_path):
    return seal_tuning_snapshot(tuning, tmp_path / "bundle", tp_size=8)


@pytest.mark.parametrize(
    "options",
    [
        {"role": "source"},
        {"optimized_install": False},
        {"optimized_install": "true"},
        {"verify_checksums": True},
    ],
)
def test_no_startup_override(monkeypatch, tmp_path, snapshot, options):
    assert launch(
        monkeypatch, reduced_prefill_graphs=True, tuning_snapshot=snapshot, **options
    ) == ["--tp", "8"]
    assert not (tmp_path / "target").exists()


def test_default_passthrough(monkeypatch):
    for value in ("", "{}", '{"role":"target","reduced_prefill_graphs":true}'):
        monkeypatch.setenv("MX_P2P_CROSS_TOPOLOGY", value)
        assert prepare_launch(["--tp", "8"]) == ["--tp", "8"]
    assert launch(monkeypatch) == ["--tp", "8"]
    with pytest.raises(TypeError, match="boolean"):
        launch(monkeypatch, reduced_prefill_graphs=1)


@pytest.mark.parametrize(
    "override",
    [
        "--cuda-graph-config={}",
        "--disable-prefill-cuda-graph",
        "--cuda-graph-bs-prefill=64",
        "--cuda-graph-max-bs-prefill=1024",
        "--disable-cuda-graph",
        "--cuda-graph-backend-prefill=disabled",
    ],
)
def test_explicit_graph_settings_win(monkeypatch, override):
    args = ["--tp", "8", override]
    assert launch(monkeypatch, args, reduced_prefill_graphs=True) == args


def test_restore_and_reduce(monkeypatch, tmp_path, tuning, snapshot):
    args = ["--tp-size=8", "--cuda-graph-max-bs-decode", "1"]
    assert launch(
        monkeypatch, args, reduced_prefill_graphs=True, tuning_snapshot=snapshot
    ) == [
        *args,
        "--cuda-graph-bs-prefill",
        "4",
        "8",
        "12",
        "24",
        "64",
        "128",
        "256",
        "512",
        "1024",
        "2048",
    ]
    installed = tmp_path / "target/flashinfer/autotune"
    for path in tuning.rglob("*.json"):
        assert (installed / path.relative_to(tuning)).read_bytes() == path.read_bytes()
    # The consumer's private copy can be modified without mutating the snapshot.
    local = next(installed.rglob("*.json"))
    local.write_text("local")
    launch(monkeypatch, tuning_snapshot=snapshot)
    assert local.read_text() == "local"


@pytest.mark.parametrize(
    "failure", ["missing", "mismatch", "corrupt", "incomplete", "unset"]
)
def test_miss_leaves_no_partial_install(failure, monkeypatch, tmp_path, snapshot):
    if failure == "missing":
        snapshot["path"] = str(tmp_path / "missing")
    elif failure == "mismatch":
        monkeypatch.setenv("MX_ARTIFACT_COMPILE_CONFIG_DIGEST", "tp4-recipe")
    elif failure == "corrupt":
        Path(snapshot["path"]).write_bytes(b"damaged")
    elif failure == "incomplete":
        snapshot["tp_size"] = 16
    else:
        monkeypatch.delenv("MX_ARTIFACT_COMPILE_CONFIG_DIGEST")
    assert launch(monkeypatch, tuning_snapshot=snapshot) == ["--tp", "8"]
    assert not (tmp_path / "target/flashinfer/autotune").exists()


@pytest.mark.parametrize(
    "bad", ["{}", '{"_metadata":{"gpu":"GB200"},"op":["runner",2]}', None]
)
def test_reject_bad_rank(tuning, tmp_path, bad):
    rank = next(tuning.rglob("rank_tp7*.json"))
    if bad is None:
        rank.unlink()
    else:
        rank.write_text(bad)
    with pytest.raises(ValueError):
        seal_tuning_snapshot(tuning, tmp_path / "bundle", tp_size=8)


def test_target_tp_must_match(monkeypatch, snapshot, tmp_path):
    for args in ([], ["--tp", "4"], ["--tensor-parallel-size=16"]):
        assert launch(monkeypatch, args, tuning_snapshot=snapshot) == args
        assert not (tmp_path / "target").exists()


@pytest.mark.parametrize("joined", [True, False])
def test_config_file_keeps_prefill_policy(monkeypatch, tmp_path, joined):
    path = tmp_path / "target.yaml"
    path.write_text("cuda-graph-bs-prefill: [64]\n")
    args = [f"--config={path}"] if joined else ["--config", str(path)]
    assert launch(monkeypatch, args, reduced_prefill_graphs=True) == args
