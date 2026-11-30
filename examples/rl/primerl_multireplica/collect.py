# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare fresh transport arms and write per-update and summary CSVs."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text())


def compare(left, right, atol=1e-5):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    fields = (
        "topology",
        "model_config_sha256",
        "model_snapshot",
        "seed",
        "updates",
        "warmup",
        "sequence_length",
        "trainer_ep",
        "receive_buffer_bytes",
        "runtime",
        "verify",
        "harness_sha256",
    )
    plans = [load(directory / "resolved-plan.json") for directory in (left, right)]
    if any(plan["updates"] < 3 for plan in plans):
        raise ValueError("Correctness requires at least three changing versions")
    for field in fields:
        if plans[0][field] != plans[1][field]:
            raise ValueError(f"Arms differ in {field}")
    if not all(plan["verify"] for plan in plans):
        raise ValueError("Correctness comparison requires --verify on both arms")
    if {plan["transport"] for plan in plans} != {"nccl_m2n", "nixl"}:
        raise ValueError("Expected one M2N arm and one NIXL arm")
    for directory in (left, right):
        if load(directory / "execution.json")["status"] != "COMPLETED":
            raise ValueError("Both executions must finish successfully")
    for rank in range(plans[0]["topology"]["trainers"]):
        source = [
            load(directory / f"trainer-{rank}.json") for directory in (left, right)
        ]
        if any(
            [row["step"] for row in records] != list(range(plans[0]["updates"]))
            for records in source
        ):
            raise ValueError(f"Missing or duplicated update at trainer {rank}")
        hashes = [[row["source_sha256"] for row in records] for records in source]
        if (
            len(hashes[0]) != plans[0]["updates"]
            or hashes[0] != hashes[1]
            or any(not h for h in hashes[0])
        ):
            raise ValueError(f"Source versions differ at trainer {rank}")
        if len(set(hashes[0])) < min(3, plans[0]["updates"]):
            raise ValueError(f"Insufficient changing source versions at trainer {rank}")
    receivers = [load(directory / "receiver.json") for directory in (left, right)]
    if any(len(rows) != plans[0]["updates"] for rows in receivers):
        raise ValueError("Missing receiver update")
    if any(
        [row["step"] for row in records] != list(range(plans[0]["updates"]))
        for records in receivers
    ):
        raise ValueError("Missing or duplicated receiver update")
    max_difference = 0.0
    for a, b in zip(*receivers, strict=True):
        if (
            a["step"] != b["step"]
            or len(a["oracle"]) != plans[0]["topology"]["replicas"]
            or len(b["oracle"]) != len(a["oracle"])
        ):
            raise ValueError("Missing or mismatched replica observation")
        reference = (a if plans[0]["transport"] == "nixl" else b)["oracle"][0]
        for result in a["oracle"] + b["oracle"]:
            probabilities = result["logprobs"]["token_logprobs"]
            if not probabilities or len(probabilities) != len(
                result["logprobs"]["tokens"]
            ):
                raise ValueError(
                    "Immediate inference returned no complete token oracle"
                )
            if not any(value is not None for value in probabilities):
                raise ValueError("Immediate inference returned no measured logprob")
            if (
                result["text"] != reference["text"]
                or result["logprobs"]["tokens"] != reference["logprobs"]["tokens"]
            ):
                raise ValueError(f"Immediate inference differs at update {a['step']}")
            for actual, expected in zip(
                result["logprobs"]["token_logprobs"],
                reference["logprobs"]["token_logprobs"],
                strict=True,
            ):
                if actual is None or expected is None:
                    if actual != expected:
                        raise ValueError("Mismatched missing logprob")
                    continue
                delta = abs(actual - expected)
                if not math.isfinite(delta) or delta > atol:
                    raise ValueError(
                        f"Logprob mismatch {delta} exceeds declared tolerance {atol}"
                    )
                max_difference = max(max_difference, delta)
    return dict(
        status="PASS",
        scope="immediate generated tokens and sampled token logprobs",
        updates=plans[0]["updates"],
        replicas=plans[0]["topology"]["replicas"],
        atol=atol,
        max_sampled_logprob_difference=max_difference,
        limitations="Not a complete state, all-logit, retained-KV, graph, or failure qualification",
    )


def quantile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def rows_for(directory):
    plan = load(directory / "resolved-plan.json")
    if load(directory / "execution.json")["status"] != "COMPLETED":
        raise ValueError("Refusing successful performance report for failed execution")
    trainers = [
        load(directory / f"trainer-{rank}.json")
        for rank in range(plan["topology"]["trainers"])
    ]
    receiver = load(directory / "receiver.json")
    if len(receiver) != plan["updates"] or any(
        len(rows) != plan["updates"] for rows in trainers
    ):
        raise ValueError("Incomplete update records")
    for row in receiver:
        step = row["step"]
        common = dict(
            transport=plan["transport"],
            replicas=plan["topology"]["replicas"],
            placement=plan["topology"]["placement"],
            step=step,
            warm=step >= plan["warmup"],
            fleet_ready_s=row["fleet_ready_s"],
            pause_through_resume_s=row["lifecycle_s"],
            trainer_max_local_s=max(
                records[step]["trainer_local_s"] for records in trainers
            ),
        )
        for replica in range(plan["topology"]["replicas"]):
            yield dict(
                common,
                replica=replica,
                **{
                    f"replica_{name}_s": values[replica]
                    for name, values in row["phases"].items()
                },
            )


def report(directories, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = [row for directory in directories for row in rows_for(directory)]
    with (output / "per-update.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for arm in sorted({row["transport"] for row in rows}):
        for metric in (
            "fleet_ready_s",
            "pause_through_resume_s",
            "trainer_max_local_s",
        ):
            values = [
                row[metric]
                for row in rows
                if row["transport"] == arm and row["warm"] and row["replica"] == 0
            ]
            if not values:
                raise ValueError("No measured warm updates")
            summary.append(
                dict(
                    transport=arm,
                    metric=metric,
                    count=len(values),
                    minimum=min(values),
                    median=statistics.median(values),
                    mean=statistics.mean(values),
                    p95=quantile(values, 0.95),
                    maximum=max(values),
                )
            )
    with (output / "summary.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    result = compare(args.left, args.right, args.atol)
    report([args.left, args.right], args.output)
    (args.output / "correctness.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
