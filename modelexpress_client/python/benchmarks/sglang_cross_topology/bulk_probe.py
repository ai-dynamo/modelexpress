# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure repeated validated DRAM-to-VRAM reads from a captured source.

Run with torchrun on the same target placement as the engine test. Configuration
is the target MX_P2P_CROSS_TOPOLOGY JSON; output is one JSON per global rank.
No model installation is performed. Timed reads include submission/completion,
not registration, planning, checksums, or control barriers.
"""

import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from modelexpress.cross_topology import transfer as ct


def verify(tensor, domains):
    for shard in domains:
        view = tensor[
            tuple(slice(o, o + n) for o, n in zip(shard.shard_offset, shard.shape))
        ]
        if ct.tensor_digest(view) != shard.digest:
            raise ValueError("bulk probe checksum mismatch")


def counters():
    values = {}
    for path in Path("/sys/class/infiniband").glob("*/ports/*/counters/port_*_data"):
        try:
            values[str(path)] = int(path.read_text())
        except (OSError, ValueError):
            pass
    return values


def all_gather_state(state):
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, state)
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("repeats must be positive")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    options = json.loads(os.environ["MX_P2P_CROSS_TOPOLOGY"])
    adapter = SimpleNamespace(
        get_device_id=lambda: local_rank,
        get_target_device=lambda: torch.device("cuda", local_rank),
        all_gather_state=all_gather_state,
    )
    with ct._rank_phase(adapter, "probe manifest"):
        reads = ct.CheckpointReads()
        try:
            manifest = ct._read_manifest(options["source_endpoints"][0], options, reads)
        finally:
            reads.close()
        identity = {
            k: manifest[k]
            for k in (
                "schema",
                "config_digest",
                "checkpoint_revision",
                "group_id",
                "model_dtype",
                "quantization",
            )
        }
        for key in ("checkpoint_revision", "group_id"):
            if identity[key] != options[key]:
                raise ValueError(f"unexpected source {key}")
        del manifest
    result = probe(adapter, options, identity, rank, args.repeats)
    dist.destroy_process_group()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"bulk-{rank}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "trials"}), flush=True)


def probe(adapter, options, identity, rank, repeats):
    started = time.perf_counter()
    with ct.receive_session(adapter, options, identity) as stream:
        return run_trials(stream, rank, repeats, time.perf_counter() - started)


def run_trials(stream, rank, repeats, setup_seconds):
    result = {
        "rank": rank,
        "manifest_setup_seconds": setup_seconds,
        "trials": [],
    }
    name = max(
        stream.shapes,
        key=lambda n: math.prod(stream.shapes[n]) * stream.dtypes[n].itemsize,
    )
    tensor = ct._receive_buffer(stream.shapes[name], stream.dtypes[name], stream.device)
    stream.arenas[name] = tensor
    nbytes = tensor.numel() * tensor.element_size()
    result.update(tensor=name, bytes_per_read=nbytes)
    started = time.perf_counter()
    stream.manager.register_additional_tensors({name: tensor})
    result["registration_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    descriptors = ct.plan_tensor(name, tensor, stream.domains[name])
    result["planning_seconds"] = time.perf_counter() - started
    stream._read_batch(descriptors)
    verify(tensor, stream.domains[name])
    for readers in (1, dist.get_world_size()):
        for trial in range(3):
            dist.barrier()
            before = counters()
            dist.barrier()
            started = time.perf_counter()
            if rank < readers:
                for _ in range(repeats):
                    stream._read_batch(descriptors)
            elapsed = time.perf_counter() - started
            dist.barrier()
            after = counters()
            durations = [None] * dist.get_world_size()
            dist.all_gather_object(durations, elapsed)
            result["trials"].append(
                {
                    "readers": readers,
                    "trial": trial,
                    "repeats": repeats,
                    "local_seconds": elapsed,
                    "max_reader_seconds": max(durations[:readers]),
                    "aggregate_payload_GBps": readers
                    * repeats
                    * nbytes
                    / max(durations[:readers])
                    / 1e9,
                    "port_counter_delta_words": {
                        k: after[k] - v for k, v in before.items() if k in after
                    },
                }
            )
    verify(tensor, stream.domains[name])
    result["checksum_before_after"] = True
    stream.manager.deregister_tensors([name])
    return result


if __name__ == "__main__":
    main()
