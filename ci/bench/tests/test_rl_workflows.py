# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared lifecycle contracts for every RL GPU E2E lane."""

import json
from pathlib import Path
import os
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def workflow(name):
    return yaml.safe_load((ROOT / f".github/workflows/{name}").read_text())


@pytest.mark.parametrize("lane", ["generator-only", "vime", "primerl"])
def test_rl_build_and_gpu_lifecycle_are_consistent(lane):
    parent = workflow("modelexpress-rl-ci.yml")["jobs"]
    build, call = parent[f"build-{lane}"], parent[f"test-{lane}"]
    assert build["needs"] == (["validate", "build-generator-only"] if lane == "primerl" else "validate")
    assert build["runs-on"] == "prod-modelexpress-builder-amd-v1"
    assert build["timeout-minutes"] == 60
    assert "worker_image" in build["outputs"]
    assert "containerimage.digest" in str(build["steps"])
    assert call["with"]["worker_image"] == f"${{{{ needs.build-{lane}.outputs.worker_image }}}}"
    assert call["with"]["sha"] == "${{ needs.validate.outputs.sha }}"
    assert call["with"]["harness_sha"] == "${{ needs.validate.outputs.harness_sha }}"
    child = workflow(f"modelexpress-rl-{lane}-gpu-ci.yml")
    inputs = child.get("on", child.get(True))["workflow_call"]["inputs"]
    for name in ["sha", "harness_sha", "worker_image", "gpu_limit", "gpu_slot"]:
        assert inputs[name]["required"] is True
    assert inputs["upload_evidence"]["default"] is True
    assert set(child["jobs"]) == {"test", "cleanup"}
    test = child["jobs"]["test"]
    assert test["runs-on"] == "prod-deploy-tester-v1"
    assert test["timeout-minutes"] == 120
    assert "modelexpress-rl-gpu-" in test["concurrency"]["group"]
    assert test["concurrency"]["cancel-in-progress"] is False
    steps = test["steps"]
    assert steps[0]["with"]["ref"] == "${{ inputs.harness_sha }}"
    names = [step.get("name", "") for step in steps]
    collect, upload, cleanup = [names.index(name) for name in [
        "Collect evidence", "Upload evidence", "Cleanup owned workload",
    ]]
    assert collect < upload < cleanup == len(steps) - 1
    assert steps[collect]["if"] == steps[cleanup]["if"] == "always()"
    assert "inputs.upload_evidence" in steps[upload]["if"]
    fallback = child["jobs"]["cleanup"]
    assert fallback["needs"] == "test"
    assert "always()" in fallback["if"]
    assert "concurrency" not in fallback
    assert fallback["steps"][0]["with"]["ref"] == "${{ inputs.harness_sha }}"


def test_rl_status_waits_for_all_lanes_without_parent_cleanup():
    jobs = workflow("modelexpress-rl-ci.yml")["jobs"]
    assert "cleanup" not in jobs
    assert set(jobs["status-check"]["needs"]) == {
        "validate", "build-generator-only", "test-generator-only", "build-vime", "test-vime",
        "build-primerl", "test-primerl",
    }


def test_vime_collection_retains_full_logs_in_the_selected_namespace(tmp_path):
    fake = tmp_path / "kubectl"
    fake.write_text('''#!/bin/bash
echo "$*" >> "$CALLS"
if [[ " $* " == *" get pods -n "* ]]; then echo pod/rollout;
elif [[ " $* " == *" logs "* ]]; then
  for ((i=0; i<300; i++)); do echo "line-$i"; done
else echo fixture;
fi
''')
    fake.chmod(0o755)
    output = tmp_path / "evidence"
    result = subprocess.run(
        ["bash", "ci/rl/vime/cluster.sh", "collect"], cwd=ROOT,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
             "CALLS": str(tmp_path / "calls"), "RESULTS_DIR": str(output),
             "NAMESPACE": "mx-ci-vime-fixture", "KUBE_CONTEXT": "fixture"},
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "rollout.log").read_text().splitlines() == [f"line-{i}" for i in range(300)]
    calls = (tmp_path / "calls").read_text().splitlines()
    assert all("--context=fixture" in call and "-n mx-ci-vime-fixture" in call for call in calls)
    assert "--tail=-1" in calls[-1]


@pytest.mark.parametrize("lane,resource", [
    ("vime", "pods,jobs"), ("vime", "events"), ("vime", "pods -n"),
    ("primerl", "pods,jobs"), ("primerl", "events"),
])
@pytest.mark.parametrize("error,expected,calls", [
    ("unexpected EOF", 0, 2),
    ("Forbidden", 17, 1),
])
def test_evidence_collection_retries_only_transient_reads(tmp_path, lane, resource, error, expected, calls):
    fake = tmp_path / "kubectl"
    fake.write_text(f'''#!/bin/bash
if [[ " $* " == *" get {resource}"* ]]; then
  n=$(cat "$CALLS" 2>/dev/null || echo 0)
  n=$((n + 1)); echo "$n" > "$CALLS"
  if [ "$n" -eq 1 ]; then echo '{error}' >&2; exit 17; fi
fi
if [[ " $* " == *" get pods -n "* ]]; then echo pod/worker; else echo fixture; fi
''')
    fake.chmod(0o755)
    # Avoid real sleeps while exercising the production retry helper.
    bash_env = tmp_path / "bash-env"
    bash_env.write_text("sleep() { :; }\n")
    output = tmp_path / "evidence"
    result = subprocess.run(
        ["bash", f"ci/rl/{lane}/cluster.sh", "collect"], cwd=ROOT,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "BASH_ENV": str(bash_env),
             "CALLS": str(tmp_path / "calls"), "RESULTS_DIR": str(output),
             "NAMESPACE": "mx-ci-fixture", "KUBE_CONTEXT": "fixture",
             "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"},
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == expected, result.stderr
    assert int((tmp_path / "calls").read_text()) == calls
    if expected == 0:
        assert (output / "events.txt").read_text().strip() == "fixture"


def run_summary(tmp_path, lane, result="success"):
    steps = workflow(f"modelexpress-rl-{lane}-gpu-ci.yml")["jobs"]["test"]["steps"]
    step = next(s for s in steps if s.get("name") == "RL performance summary")
    assert step["if"] == "always()"
    summary = tmp_path / "summary.md"
    output = subprocess.check_output(
        ["bash", "-eo", "pipefail", "-c", step["run"]], cwd=ROOT, text=True,
        env={**os.environ, "RESULTS_DIR": str(tmp_path), "TEST_SHA": "b" * 40,
             "WORKLOAD_RESULT": result, "GITHUB_STEP_SUMMARY": str(summary)},
    )
    assert output == summary.read_text()
    assert "b" * 40 in output and result in output
    return output


def test_generator_summary_uses_one_slowest_rank(tmp_path):
    (tmp_path / "report.json").write_text("""{
        "measurement_status": "VALID",
        "latency_summary": {"s3": {
            "model_load_seconds": 10, "refit_rpc_seconds": 4,
            "per_rank": {
                "0": {"stage_seconds": 1.5, "install_seconds": 0.5, "total_seconds": 2},
                "1": {"stage_seconds": 1, "install_seconds": 2, "total_seconds": 3}
            }
        }}
    }""")
    output = run_summary(tmp_path, "generator-only")
    assert "3.000 s (stage 1.000 s, install 2.000 s)" in output
    assert "10.000 s" in output and "4.000 s" in output


def test_vime_summary_keeps_partial_timings_without_replaying_logs(tmp_path):
    (tmp_path / "vllm.log").write_text(
        "ModelExpress weight update finished version=v1\n" * 2
        + "ModelExpress receiver metric perf/mx_receive_stage_weight_time=1e-3\n"
        + "ModelExpress receiver metric perf/mx_receive_stage_weight_time=0.005\n"
        + "::error::untrusted log text\n"
    )
    output = run_summary(tmp_path, "vime", "failure")
    assert "Completed weight updates | 1" in output
    assert "3.00 ms (2 samples)" in output
    assert "untrusted" not in output


def test_primerl_summary_reads_latest_copied_attempt(tmp_path):
    logs = tmp_path / "run/outputs/reverse-text-modelexpress/logs"
    (logs / "attempt_9").mkdir(parents=True)
    attempt = logs / "attempt_10"
    attempt.mkdir()
    (attempt / "trainer.log").write_text("".join(
        f"SUCCESS Step {i} | Mismatch KL {kl:.4f} | Throughput {100*i} tokens/s | Peak Mem. {i}.5 GiB\n"
        for i, kl in enumerate([0.2, 0.001, 0.002, 0.003], 1)
    ))
    (attempt / "orchestrator.log").write_text(
        "SUCCESS Step 1 | Reward 0.1000\nSUCCESS Step 4 | Reward 0.7000\n"
    )
    output = run_summary(tmp_path, "primerl")
    assert "250 tokens/s" in output and "4.5 GiB" in output
    assert "0.1000 → 0.7000" in output and "0.00200" in output


@pytest.mark.parametrize("missing", [False, True])
def test_primerl_refit_window_and_device_identity(tmp_path, missing):
    run = tmp_path / "run"
    monitor = run / "outputs/reverse-text-modelexpress/monitors/file"
    monitor.mkdir(parents=True)

    def write(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    steps = range(1, 16)
    write(monitor / "metrics.jsonl", [
        {"step": i, "time/broadcast_weights": i if i >= 6 else 500} for i in steps
    ])
    write(run / "mx-watcher.jsonl", [dict(step=i, inference_update_s=i / 2) for i in steps])
    write(run / "mx-publication.jsonl", [
        dict(step=i, uid=f"v{i}", gpu="abc", publish_s=i / 10) for i in steps
    ])
    write(run / "mx-apply.jsonl", [
        dict(uid=f"v{i}", gpu="GPU-def", wire_s=i / 100, streaming_apply_s=i / 10,
             extra_allocated_bytes=2**31) for i in reversed(steps) if not (missing and i == 7)
    ])
    (run / "gpu.csv").write_text("GPU-def, 1024\nGPU-abc, 3072\nGPU-def, 2048\n")
    output = run_summary(tmp_path, "primerl")
    assert "Trainer blocked, median | 10.500 s" in output
    assert "Trainer blocked, P95 | 15.000 s" in output
    assert "Inference update, median | 5.250 s" in output
    assert "Inference update, P95 | 7.500 s" in output
    assert "Publication, median | 1.050 s" in output
    assert "Sampled trainer GPU peak | 3.00 GiB" in output
    assert "Sampled inference GPU peak | 2.00 GiB" in output
    if missing:
        assert "9/10 matched installs" in output
        assert "Streaming apply, median | Unavailable" in output
    else:
        assert "Streaming apply, median | 1.050 s" in output
        assert "Wire time (overlaps apply), median | 0.105 s" in output
        assert "Extra inference GPU memory, median | 2.000 GiB" in output


@pytest.mark.parametrize("lane", ["generator-only", "vime", "primerl"])
def test_missing_evidence_still_shows_workload_result(tmp_path, lane):
    assert "Unavailable" in run_summary(tmp_path, lane, "skipped")
