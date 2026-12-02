# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A deterministic refit-only driver using PrimeRL's transport interfaces.

No background generation runs here. Every update is followed immediately by a
public HTTP inference probe, before releasing trainers for the next version.
This is not a continual-training or AdamW memory qualification workload.
"""

import argparse
import asyncio
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def broadcast_config(plan):
    from prime_rl.configs.shared import (
        M2NWeightBroadcastConfig,
        NIXLWeightBroadcastConfig,
    )

    data = dict(
        host=plan["hosts"][0],
        port=plan["coordinator_port"],
        session_id=plan["session"],
        timeout=plan["timeout_s"],
        inference_world_size=plan["topology"]["inference_world_size"],
    )
    if plan["transport"] == "nccl_m2n":
        return M2NWeightBroadcastConfig(
            **data,
            inference_replica_count=plan["topology"]["replicas"],
            receive_buffer_bytes=plan["receive_buffer_bytes"],
        )
    return NIXLWeightBroadcastConfig(**data)


def fingerprint(model):
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        local = value.to_local() if hasattr(value, "to_local") else value
        digest.update(f"{name}:{local.dtype}:{tuple(local.shape)}".encode())
        # Bound the extra host allocation even for a large unsharded parameter.
        raw = local.detach().contiguous().view(torch.uint8).flatten()
        for offset in range(0, raw.numel(), 16 * 1024 * 1024):
            digest.update(
                raw[offset : offset + 16 * 1024 * 1024].cpu().numpy().tobytes()
            )
    return digest.hexdigest()


def wait_file(path, timeout):
    started = time.monotonic()
    while not path.exists():
        if time.monotonic() - started >= timeout:
            raise TimeoutError(f"Timed out waiting for {path.name}")
        time.sleep(0.05)


def trainer(plan):
    import torch
    import torch.distributed as dist
    from prime_rl.configs.trainer import ModelConfig
    from prime_rl.trainer.model import setup_model
    from prime_rl.trainer.parallel_dims import ParallelDims
    from prime_rl.transports.weights import setup_weight_sender
    from prime_rl.utils.logger import setup_logger

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    setup_logger("info")
    torch.manual_seed(plan["seed"])
    dims = ParallelDims(
        dp_replicate=1,
        dp_shard=plan["topology"]["trainers"],
        cp=1,
        pp=1,
        ep=plan["trainer_ep"],
        world_size=plan["topology"]["trainers"],
    )
    config = ModelConfig(
        name=plan["model"],
        conversion_dir=Path(plan["conversion_dir"]),
        ep=plan["trainer_ep"],
        compile=None,
        offload="none",
        attn="flash_attention_2",
        seq_len=plan["sequence_length"],
        optimization_dtype="float32",
        reduce_dtype="float32",
        freeze_moe_router=True,
    )
    model = setup_model(config, dims)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    output = Path(plan["output"])
    sender = setup_weight_sender(output, broadcast_config(plan), dims)
    records = []
    try:
        for step in range(plan["updates"]):
            if step:
                optimizer.zero_grad(set_to_none=True)
                tokens = (
                    torch.arange(plan["sequence_length"], device="cuda").reshape(1, -1)
                    + 11
                    + rank
                    + step
                ).long()
                loss = (
                    model(
                        input_ids=tokens,
                        labels=tokens.roll(-1, dims=1),
                        seq_lens=torch.tensor([tokens.numel()]),
                    )["loss"]
                    / tokens.numel()
                )
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss at update {step}")
                loss.backward()
                optimizer.step()
            checksum = fingerprint(model) if plan["verify"] else None
            dist.barrier()
            if rank == 0:
                write(
                    output / f"ready-{step}.json",
                    {"step": step, "all_trainers_ready": True},
                )
            started = time.perf_counter()
            sender.broadcast(model, step)
            records.append(
                dict(
                    step=step,
                    rank=rank,
                    source_sha256=checksum,
                    trainer_local_s=time.perf_counter() - started,
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
            )
            write(output / f"trainer-{rank}.json", records)
            # Keep this source version unchanged through the immediate forward.
            wait_file(output / f"probed-{step}.json", plan["timeout_s"])
            dist.barrier()
    except BaseException:
        traceback.print_exc()
        raise
    else:
        dist.destroy_process_group()


async def probe(client, plan, step):
    response = await client.post(
        "/completions",
        json=dict(
            model=plan["model"],
            prompt=[11, 12, 13, 14, 15],
            temperature=0,
            max_tokens=8,
            logprobs=1,
            seed=plan["seed"],
        ),
        timeout=plan["timeout_s"],
    )
    response.raise_for_status()
    data = response.json()
    if len(data.get("choices", [])) != 1 or data["choices"][0].get("logprobs") is None:
        raise ValueError(f"Missing inference oracle for update {step}")
    return {
        "text": data["choices"][0]["text"],
        "logprobs": data["choices"][0]["logprobs"],
    }


async def receiver(plan):
    import httpx
    from prime_rl.configs.shared import ClientConfig
    from prime_rl.orchestrator.clients import AdminPlane
    from prime_rl.transports.weights import setup_weight_receiver
    from prime_rl.utils.pathing import get_broadcast_dir
    from prime_rl.utils.logger import setup_logger

    setup_logger("info")
    urls = [
        f"http://{plan['hosts'][r['node']]}:{plan['inference_port'] + r['replica']}/v1"
        for r in plan["topology"]["replica_processes"]
    ]
    # Ordered URLs are the global rank assignment used by both transports.
    admin = AdminPlane(
        ClientConfig(
            base_url=urls[0],
            admin_base_url=urls,
            wait_for_ready_timeout=plan["timeout_s"],
        )
    )
    output = Path(plan["output"])
    consumers = [httpx.AsyncClient(base_url=url) for url in urls]
    try:
        await admin.wait_for_ready(plan["model"])
        rx = setup_weight_receiver(
            get_broadcast_dir(output), broadcast_config(plan), admin, plan["model"]
        )
        await rx.initialize()
        records = []
        for step in range(plan["updates"]):
            await asyncio.to_thread(
                wait_file, output / f"ready-{step}.json", plan["timeout_s"]
            )
            started = time.perf_counter()
            await rx.sync_startup(step, timeout=plan["timeout_s"])
            fleet_s = time.perf_counter() - started
            # No hash RPC, device synchronization, or reference install precedes this probe.
            oracles = await asyncio.gather(
                *(probe(client, plan, step) for client in consumers)
            )
            record = dict(
                step=step,
                fleet_ready_s=fleet_s,
                lifecycle_s=admin.update_lifecycle_s,
                phases=admin.update_times,
                oracle=oracles,
            )
            records.append(record)
            write(output / "receiver.json", records)
            write(
                output / f"probed-{step}.json", {"step": step, "replicas": len(oracles)}
            )
    finally:
        await asyncio.gather(*(client.aclose() for client in consumers))
        await admin.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["trainer", "receiver"])
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    traceback_seconds = float(os.environ.get("MX_REFIT_TRACEBACK_SECONDS", "0"))
    trace_file = None
    if traceback_seconds > 0:
        rank = os.environ.get("RANK", "0")
        trace_file = (Path(plan["output"]) / f"{args.role}-{rank}-stacks.log").open("x")
        faulthandler.dump_traceback_later(traceback_seconds, repeat=True, file=trace_file)
    try:
        if args.role == "trainer":
            trainer(plan)
        else:
            asyncio.run(receiver(plan))
    finally:
        faulthandler.cancel_dump_traceback_later()
        if trace_file is not None:
            trace_file.close()


if __name__ == "__main__":
    main()
