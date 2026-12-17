# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print selected RL measurements for the Actions log and job summary."""

import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import sys


def generator(root):
    report = json.loads((root / "report.json").read_text())
    if report["measurement_status"] != "VALID":
        return
    for role in ("s3", "peer"):
        data = report["latency_summary"].get(role)
        if data:
            rank = max(data["per_rank"].values(), key=lambda row: row["total_seconds"])
            yield f"{role.upper()} cold load", f"{data['model_load_seconds']:.3f} s"
            yield f"{role.upper()} refit RPC", f"{data['refit_rpc_seconds']:.3f} s"
            yield f"{role.upper()} slowest rank", (
                f"{rank['total_seconds']:.3f} s "
                f"(stage {rank['stage_seconds']:.3f} s, install {rank['install_seconds']:.3f} s)"
            )


def log_text(path):
    if not path.is_file():
        return ""
    return re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace"))


def receiver(log):
    versions = set(re.findall(r"ModelExpress weight update finished version=(\S+)", log))
    if versions:
        yield "Completed weight updates", len(versions)
    for metric, label in [("stage_weight", "Stage"), ("install", "Install")]:
        samples = re.findall(
            rf"ModelExpress receiver metric perf/mx_receive_{metric}_time=(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b",
            log,
        )
        if samples:
            yield f"{label} mean", f"{mean(map(float, samples)) * 1000:.2f} ms ({len(samples)} samples)"


def records(path):
    for line in log_text(path).splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def refit_metrics(run, output):
    trainer = {r["step"]: r["time/broadcast_weights"]
               for r in records(output / "monitors/file/metrics.jsonl") if "time/broadcast_weights" in r}
    watcher = {r["step"]: r["inference_update_s"] for r in records(run / "mx-watcher.jsonl")}
    published = {r["step"]: r for r in records(run / "mx-publication.jsonl")}
    applied = {r["uid"]: r for r in records(run / "mx-apply.jsonl")}
    steps = range(6, 16)
    updates = [applied.get(published.get(i, {}).get("uid"), {}) for i in steps]
    yield "Refit window", f"Steps 6–15 ({sum(bool(row) for row in updates)}/10 matched installs)"
    for label, values in [
        ("Trainer blocked", [trainer.get(i) for i in steps]),
        ("Inference update", [watcher.get(i) for i in steps]),
        ("Streaming apply", [row.get("streaming_apply_s") for row in updates]),
        ("Wire time (overlaps apply)", [row.get("wire_s") for row in updates]),
        ("Publication", [published.get(i, {}).get("publish_s") for i in steps]),
        ("Extra inference GPU memory", [row.get("extra_allocated_bytes") for row in updates]),
    ]:
        valid = all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values)
        if label == "Extra inference GPU memory":
            yield label + ", median", f"{median(values) / 2**30:.3f} GiB" if valid else "Unavailable"
            continue
        yield label + ", median", f"{median(values):.3f} s" if valid else "Unavailable"
        if label in ("Trainer blocked", "Inference update"):
            # Nearest-rank P95 of ten measurements is the maximum.
            yield label + ", P95", f"{max(values):.3f} s" if valid else "Unavailable"

    peaks = {}
    for uuid, mib in re.findall(r"^GPU-([\da-fA-F-]+),\s*(\d+)$", log_text(run / "gpu.csv"), re.M):
        peaks[uuid] = max(peaks.get(uuid, 0), int(mib))
    for role, rows in [("trainer", published), ("inference", applied)]:
        devices = {str(row.get("gpu")).removeprefix("GPU-") for row in rows.values()}
        peak = peaks.get(devices.pop()) if len(devices) == 1 else None
        yield f"Sampled {role} GPU peak", f"{peak / 1024:.2f} GiB" if peak is not None else "Unavailable"


def primerl(root):
    output = root / "run/outputs/reverse-text-modelexpress"
    yield from refit_metrics(root / "run", output)
    logs = output / "logs"
    # kubectl cp skips the latest symlink.
    attempt = max(
        (p for p in logs.glob("attempt_*") if p.name[8:].isdigit()),
        key=lambda p: int(p.name[8:]), default=logs / "latest",
    )

    def steps(name):
        return "\n".join(line for line in log_text(attempt / name).splitlines()
                         if "SUCCESS" in line and "Step" in line)

    trainer = steps("trainer.log")
    throughput = re.findall(r"Throughput (\d+) tokens/s", trainer)
    if throughput:
        yield "Mean trainer step throughput", f"{mean(map(int, throughput)):,.0f} tokens/s ({len(throughput)} steps)"
    memory = re.findall(r"Peak Mem\. (\d+\.\d+) GiB", trainer)
    if memory:
        yield "Peak trainer memory", f"{max(map(float, memory)):.1f} GiB"
    rewards = re.findall(r"Reward:?\s+(\d+\.\d{4})", steps("orchestrator.log"))
    if len(rewards) >= 2:
        yield "Reward (first to last)", f"{rewards[0]} → {rewards[-1]}"
    kl = re.findall(r"Mismatch KL:?\s+(\d+\.\d{4})", trainer)
    if len(kl) >= 3:
        yield "Mean mismatch KL (last 3 steps)", f"{mean(map(float, kl[-3:])):.5f}"
    yield from receiver(log_text(attempt / "inference.log"))


if __name__ == "__main__":
    lane = sys.argv[1]
    root = Path(os.environ["RESULTS_DIR"])
    print(f"### RL performance — {lane}\n")
    print(f"Workload **{os.environ['WORKLOAD_RESULT']}** · Revision `{os.environ['TEST_SHA']}`\n")
    print("| Measurement | Value |\n| --- | ---: |")
    try:
        if lane == "generator-only":
            rows = generator(root)
        elif lane == "primerl":
            rows = primerl(root)
        else:
            rows = receiver(log_text(root / "vllm.log"))
        measurements = list(rows)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        measurements = []
    for label, value in measurements or [("Metrics", "Unavailable")]:
        print(f"| {label} | {value} |")
