# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent checkpoint-domain and final target-weight checks for the POC."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from modelexpress.cross_topology.capture import tensor_digest
from modelexpress.cross_topology.session import CheckpointReads
from safetensors import safe_open


def verify_source(checkpoint, endpoints, group_id):
    checked = 0
    with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
        for endpoint in endpoints:
            with closing(CheckpointReads()) as reads:
                manifest = json.loads(reads.read(endpoint, group_id, 256 * 1024**2))
            for name, entry in manifest["tensors"].items():
                tensor = weights.get_tensor(name)
                if list(tensor.shape) != entry["shape"]:
                    raise ValueError(f"checkpoint shape mismatch: {name}")
                view = tensor[
                    tuple(
                        slice(o, o + n)
                        for o, n in zip(entry["offset"], entry["local_shape"])
                    )
                ]
                if tensor_digest(view) != entry["digest"]:
                    raise ValueError(
                        f"checkpoint shard mismatch: rank={manifest['rank']} {name}"
                    )
                checked += 1
    if not checked:
        raise ValueError("no checkpoint domains checked")
    return {"checkpoint_domains_verified": checked}


def compare_weights(baseline, target, tp):
    if tp <= 0:
        raise ValueError("tp must be positive")
    total = 0
    expected = {f"rank-{rank}.json" for rank in range(tp)}
    for folder in (baseline, target):
        if {p.name for p in folder.glob("rank-*.json")} != expected:
            raise ValueError(f"incomplete rank files: {folder}")
    for name in sorted(expected):
        left = json.loads((baseline / name).read_text())
        right = json.loads((target / name).read_text())
        if not left or left != right:
            raise ValueError(f"final weights differ: {name}")
        total += len(left)
    return {
        "target_ranks_verified": tp,
        "parameters_verified": total,
        "exact_match": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("source")
    source.add_argument("--checkpoint", type=Path, required=True)
    source.add_argument("--group-id", required=True)
    source.add_argument("--source-endpoints", nargs="+", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--target", type=Path, required=True)
    compare.add_argument("--tp", type=int, required=True)
    args = parser.parse_args()
    if args.command == "source":
        result = verify_source(args.checkpoint, args.source_endpoints, args.group_id)
    else:
        result = compare_weights(args.baseline, args.target, args.tp)
    print(json.dumps(result))
