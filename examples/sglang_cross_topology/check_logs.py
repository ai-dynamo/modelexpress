# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check one combined SGLang log per replica for a cold launch and peer pulls."""

import argparse
import re
from pathlib import Path

ASSIGNMENT = re.compile(
    r"MX_CROSSTOP replica=(\w+) rank=(\d+) assignment=(\S+) "
    r"decision=(\w+) wait_s=([0-9.]+)"
)


def check(path: Path, width: int) -> tuple[str, str]:
    log = path.read_text(errors="replace")
    rows = ASSIGNMENT.findall(log)
    decisions = {(replica, slot, decision) for replica, _, slot, decision, _ in rows}
    if len(decisions) != 1 or sorted(int(r[1]) for r in rows) != list(range(width)):
        raise ValueError(
            f"{path} needs one consistent assignment for all {width} ranks"
        )
    (replica, _, decision) = decisions.pop()
    if decision == "cold_start":
        ranks = re.findall(r"CROSS_TOPOLOGY_SOURCE rank=(\d+)", log)
    elif decision == "pull_from_peer":
        if "loading shards:" in log.lower():
            raise ValueError(f"{path} contains a disk load on a peer receiver")
        ranks = re.findall(r"CROSS_TOPOLOGY_INSTALLED rank=(\d+)", log)
        if log.count("CROSS_TOPOLOGY_RECEIVED ") != width:
            raise ValueError(f"{path} lacks a completed read for every rank")
    else:
        raise ValueError(f"{path} has an unexpected decision {decision}")
    if sorted(map(int, ranks)) != list(range(width)):
        raise ValueError(f"{path} lacks completion for all {width} ranks")
    wait = max(float(r[4]) for r in rows)
    print(f"{path}  TP{width}  {decision}  max wait {wait:.2f}s")
    return replica, decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", metavar="TP=LOG")
    args = parser.parse_args()
    try:
        results = []
        for spec in args.logs:
            tp, filename = spec.split("=", 1)
            results.append(check(Path(filename), int(tp)))
        if len(results) < 2 or len({r[0] for r in results}) != len(results):
            parser.error("supply at least two distinct replica logs")
        if sum(d == "cold_start" for _, d in results) != 1:
            parser.error("expected exactly one cold replica")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
