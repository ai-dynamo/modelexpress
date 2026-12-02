# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare explicit replica placements and supervise each node's processes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time

from driver import write
from topology import topology


ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def runtime_check(runtime):
    for name in ("python", "server", "redis"):
        if not Path(runtime[name]).is_file() or not os.access(runtime[name], os.X_OK):
            raise ValueError(f"Missing executable: {name}")
    if not runtime.get("artifacts") or not runtime.get("sources"):
        raise ValueError("Runtime needs hashed artifacts and exact source revisions")
    for name, pin in runtime["sources"].items():
        if not re.fullmatch(r"[a-f0-9]{40}", pin["revision"]):
            raise ValueError(f"Unpinned source: {name}")
    for artifact in runtime["artifacts"]:
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError(f"Runtime artifact checksum mismatch: {artifact['path']}")
    for key in runtime.get("environment", {}):
        if key == "NCCL_COMM_BLOCKING":
            raise ValueError(
                "Do not override communicator blocking globally; MX configures its own communicators"
            )
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or re.search(
            r"TOKEN|SECRET|PASSWORD|API_KEY", key
        ):
            raise ValueError(
                f"Credential or invalid variable in runtime manifest: {key}"
            )


def prepare(args):
    runtime = json.loads(args.runtime.read_text())
    runtime_check(runtime)
    tp = (4 // args.replicas) if args.smoke else 4
    places = topology(
        args.replicas,
        4 if args.smoke else args.trainers,
        tp,
        smoke=args.smoke,
        isolated=args.isolated,
        gpus_per_node=args.gpus_per_node,
    )
    output = args.output.resolve()
    if output.exists():
        raise ValueError(
            "Output must be a new directory; each arm uses a fresh process and state"
        )
    model = args.model.resolve()
    if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
        raise ValueError("Model must be a staged local safetensors checkpoint")
    if args.scheduler == "slurm" and not re.fullmatch(
        r"[A-Za-z0-9_.-]+", args.account or ""
    ):
        raise ValueError("Slurm requires a valid account")
    if args.scheduler == "kubernetes":
        validate_hosts(args.hosts, places["nodes"])
    output.mkdir(parents=True)
    plan = dict(
        schema_version=1,
        scope="refit-only",
        scheduler=args.scheduler,
        transport=args.transport,
        topology=places,
        runtime=runtime,
        output=str(output),
        model=str(model),
        model_config_sha256=sha256(model / "config.json"),
        model_snapshot=args.model_snapshot,
        session=output.name,
        updates=args.updates,
        warmup=args.warmup,
        verify=args.verify,
        sequence_length=16 if args.smoke else 128,
        trainer_ep=1 if args.smoke else 4,
        receive_buffer_bytes=536870912,
        timeout_s=args.timeout,
        seed=1729,
        coordinator_port=18080,
        redis_port=18079,
        inference_port=18100,
        conversion_dir=str(args.conversion_dir.resolve()),
        harness_sha256={p.name: sha256(p) for p in ROOT.glob("*.py")},
    )
    if args.scheduler == "kubernetes":
        plan["hosts"] = args.hosts
        write(output / "plan.json", plan)
        write(output / "resolved-plan.json", plan)
        print(
            json.dumps(
                {
                    "plan": str(output / "resolved-plan.json"),
                    "allocated_gpus": places["allocated_gpus"],
                }
            )
        )
        return
    write(output / "plan.json", plan)
    command = shlex.join(
        [
            runtime["python"],
            str(ROOT / "campaign.py"),
            "launch",
            str(output / "plan.json"),
        ]
    )
    script = (
        "#!/bin/bash\n"
        f"#SBATCH --account={args.account}\n#SBATCH --partition={args.partition}\n"
        f"#SBATCH --nodes={places['nodes']}\n#SBATCH --ntasks-per-node=1\n"
        "#SBATCH --exclusive\n#SBATCH --constraint=h100\n#SBATCH --time=04:00:00\n"
        f"#SBATCH --job-name={args.account}-refit.r{args.replicas}-{args.transport}\n"
        f"#SBATCH --chdir={shlex.quote(str(output))}\n"
        f"#SBATCH --output={shlex.quote(str(output / 'slurm-%j.log'))}\n"
        "set -euo pipefail\n" + command + "\n"
    )
    (output / "job.sbatch").write_text(script)
    print(
        json.dumps(
            {
                "plan": str(output / "plan.json"),
                "allocated_gpus": places["allocated_gpus"],
                "submit_command": shlex.join(["sbatch", str(output / "job.sbatch")]),
            },
            indent=2,
        )
    )


def environment(plan):
    env = dict(os.environ)
    # Torch and vLLM own separate communicators; MX configures its own explicitly.
    env.pop("NCCL_COMM_BLOCKING", None)
    env.update(plan["runtime"].get("environment", {}))
    # Invoking the interpreter by absolute path does not activate its tool scripts.
    tool_paths = [str(Path(plan["runtime"]["python"]).parent)]
    if env.get("CUDA_HOME"):
        tool_paths.append(str(Path(env["CUDA_HOME"]) / "bin"))
    env["PATH"] = os.pathsep.join([*tool_paths, env.get("PATH", os.defpath)])
    env.update(
        OMP_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
        WANDB_MODE="disabled",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
    )
    return env


def runtime_tools(env):
    inventory = {}
    for name in ("ninja", "c++", "nvcc"):
        executable = shutil.which(name, path=env["PATH"])
        if executable is None:
            raise ValueError(f"Missing vLLM JIT build tool on runtime PATH: {name}")
        result = subprocess.run(
            [executable, "--version"],
            env=env,
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        inventory[name] = dict(
            path=executable, sha256=sha256(executable), version=result.stdout.strip()
        )
    return inventory


def wait_port(host, port, process=None, timeout=120):
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Service exited before port {port} became ready")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"Service not ready: {host}:{port}")


def stop(processes):
    for process, _ in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process, _ in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)


def validate_hosts(hosts, expected):
    if not hosts or len(hosts) != expected or len(set(hosts)) != expected:
        raise ValueError("Provide one distinct ordered host per topology node")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", host) for host in hosts):
        raise ValueError("Invalid node host")


def validate_node(plan, node_rank, run_id):
    validate_hosts(plan.get("hosts"), plan["topology"]["nodes"])
    if not 0 <= node_rank < plan["topology"]["nodes"]:
        raise ValueError("Node rank outside topology")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("Invalid run ID")
    for filename, expected in plan["harness_sha256"].items():
        if sha256(ROOT / filename) != expected:
            raise ValueError(f"Harness changed after preparation: {filename}")


def node(plan_path, node_rank, run_id):
    def interrupted(signum, frame):
        raise InterruptedError(f"Node launcher received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    plan = json.loads(plan_path.read_text())
    runtime_check(plan["runtime"])
    validate_node(plan, node_rank, run_id)
    output, env = Path(plan["output"]), environment(plan)
    python = plan["runtime"]["python"]
    processes = []
    terminal = []
    started = time.monotonic()

    def spawn(name, command, extra=None, terminal_component=False):
        with (output / f"{name}.log").open("x") as log:
            process = subprocess.Popen(
                command,
                env=dict(env, **(extra or {})),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        processes.append((process, name))
        if terminal_component:
            terminal.append((process, name))
        return process

    try:
        inventory = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv"],
            text=True,
            capture_output=True,
            check=True,
        )
        write(
            output / f"node-{node_rank}.json",
            dict(
                host=socket.gethostname(),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                gpu_inventory=inventory.stdout,
                build_tools=runtime_tools(env),
            ),
        )
        if node_rank == 0:
            state = output / "coordinator"
            state.mkdir()
            redis = spawn(
                "redis",
                [
                    plan["runtime"]["redis"],
                    "--port",
                    str(plan["redis_port"]),
                    "--bind",
                    "127.0.0.1",
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                    "--dir",
                    str(state),
                ],
            )
            wait_port("127.0.0.1", plan["redis_port"], redis)
            server = spawn(
                "coordinator",
                [
                    plan["runtime"]["server"],
                    "--port",
                    str(plan["coordinator_port"]),
                    "--cache-directory",
                    str(state / "cache"),
                ],
                dict(
                    MX_METADATA_BACKEND="redis",
                    REDIS_URL=f"redis://127.0.0.1:{plan['redis_port']}",
                ),
            )
            wait_port("127.0.0.1", plan["coordinator_port"], server)
        wait_port(plan["hosts"][0], plan["coordinator_port"])
        for replica in plan["topology"]["replica_processes"]:
            if replica["node"] != node_rank:
                continue
            index = replica["replica"]
            config = dict(
                server=dict(host="0.0.0.0", port=plan["inference_port"] + index),
                router=None,
                weight_broadcast=dict(type=plan["transport"]),
                env_vars=dict(
                    OMP_NUM_THREADS="4",
                    TRITON_CACHE_DIR=f"/tmp/mx-refit-{run_id}-{index}/triton",
                    VLLM_CACHE_ROOT=f"/tmp/mx-refit-{run_id}-{index}/vllm",
                    FLASHINFER_WORKSPACE_BASE=f"/tmp/mx-refit-{run_id}-{index}/flashinfer",
                ),
                vllm=dict(
                    model=plan["model"],
                    tensor_parallel_size=replica["tp"],
                    data_parallel_size=1,
                    dtype="bfloat16",
                    enforce_eager=True,
                    max_model_len=512,
                    max_num_seqs=1,
                    gpu_memory_utilization=0.6,
                    enable_prefix_caching=False,
                    enable_expert_parallel=plan["trainer_ep"] > 1,
                    seed=plan["seed"],
                ),
            )
            config_path = output / f"inference-{index}.json"
            write(config_path, config)
            spawn(
                f"inference-{index}",
                [python, "-m", "prime_rl.entrypoints.inference", "@", str(config_path)],
                dict(
                    CUDA_VISIBLE_DEVICES=",".join(map(str, replica["gpus"])),
                    VLLM_RPC_BASE_PATH=f"/tmp/mx-refit-{run_id}-{index}",
                ),
            )
        for trainer in plan["topology"]["trainer_processes"]:
            if trainer["node"] != node_rank:
                continue
            command = [
                python,
                "-m",
                "torch.distributed.run",
                f"--nnodes={plan['topology']['trainer_nodes']}",
                f"--nproc-per-node={len(trainer['gpus'])}",
                f"--node-rank={trainer['trainer_node_rank']}",
                f"--master-addr={plan['hosts'][0]}",
                "--master-port=29500",
                str(ROOT / "driver.py"),
                "trainer",
                str(plan_path),
            ]
            spawn(
                f"trainer-node-{node_rank}",
                command,
                dict(CUDA_VISIBLE_DEVICES=",".join(map(str, trainer["gpus"]))),
                True,
            )
        if node_rank == 0:
            spawn(
                "receiver",
                [python, str(ROOT / "driver.py"), "receiver", str(plan_path)],
                terminal_component=True,
            )
        while True:
            failures = list(output.glob("failed-node-*.json"))
            if failures:
                raise RuntimeError(f"A peer node failed: {failures}")
            for process, name in processes:
                if process.poll() is not None and (
                    process.returncode != 0 or (process, name) not in terminal
                ):
                    raise RuntimeError(
                        f"{name} exited unexpectedly: {process.returncode}"
                    )
            if (
                terminal
                and all(process.poll() == 0 for process, _ in terminal)
                and not (output / f"done-node-{node_rank}.json").exists()
            ):
                write(output / f"done-node-{node_rank}.json", {"status": "COMPLETED"})
            trainer_done = all(
                (output / f"done-node-{t['node']}.json").exists()
                for t in plan["topology"]["trainer_processes"]
            )
            if trainer_done:
                break
            if time.monotonic() - started > plan["timeout_s"]:
                raise TimeoutError("External process deadline reached")
            time.sleep(1)
    except Exception as error:
        write(
            output / f"failed-node-{node_rank}.json",
            {"error": str(error), "type": type(error).__name__},
        )
        raise
    finally:
        stop(processes)


def launch(path):
    if "SLURM_JOB_ID" not in os.environ:
        raise ValueError("launch requires an existing Slurm allocation")
    plan = json.loads(path.read_text())
    for filename, expected in plan["harness_sha256"].items():
        if sha256(ROOT / filename) != expected:
            raise ValueError(f"Harness changed after preparation: {filename}")
    hosts = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
    ).split()
    if len(hosts) != plan["topology"]["nodes"]:
        raise ValueError("Slurm allocation does not match prepared topology")
    plan["hosts"] = hosts
    resolved = path.with_name("resolved-plan.json")
    write(resolved, plan)
    command = [
        "srun",
        "--ntasks-per-node=1",
        f"--ntasks={len(hosts)}",
        f"--cpus-per-task={int(os.environ['SLURM_CPUS_ON_NODE'])}",
        "--cpu-bind=none",
        "--kill-on-bad-exit=1",
        plan["runtime"]["python"],
        str(ROOT / "campaign.py"),
        "node",
        str(resolved),
        "--run-id",
        os.environ["SLURM_JOB_ID"],
    ]
    result = subprocess.run(command, env=environment(plan))
    write(
        path.with_name("execution.json"),
        dict(
            job_id=os.environ["SLURM_JOB_ID"],
            hosts=hosts,
            status="COMPLETED" if result.returncode == 0 else "FAILED",
            return_code=result.returncode,
        ),
    )
    raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--runtime", type=Path, required=True)
    prep.add_argument("--model", type=Path, required=True)
    prep.add_argument("--model-snapshot", required=True)
    prep.add_argument("--conversion-dir", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--scheduler", choices=["slurm", "kubernetes"], default="slurm")
    prep.add_argument("--gpus-per-node", type=int, choices=[4, 8], default=8)
    prep.add_argument("--hosts", nargs="+")
    prep.add_argument("--account")
    prep.add_argument("--partition", default="batch", choices=["batch"])
    prep.add_argument("--replicas", type=int, choices=[1, 2, 4], required=True)
    prep.add_argument("--trainers", type=int, choices=[8, 16], default=8)
    prep.add_argument("--transport", choices=["nccl_m2n", "nixl"], required=True)
    prep.add_argument("--smoke", action="store_true")
    prep.add_argument("--isolated", action="store_true")
    prep.add_argument("--updates", type=int, default=3)
    prep.add_argument("--warmup", type=int, default=0)
    prep.add_argument("--verify", action="store_true")
    prep.add_argument("--timeout", type=int, default=900)
    for command in ("launch", "node"):
        sub = commands.add_parser(command)
        sub.add_argument("plan", type=Path)
        if command == "node":
            sub.add_argument("--node-rank", type=int)
            sub.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.updates < 1 or not 0 <= args.warmup < args.updates:
            parser.error(
                "updates must be positive and warmup must leave measured samples"
            )
        if args.verify and args.updates < 3:
            parser.error(
                "The correctness gate requires at least three changing versions"
            )
        prepare(args)
    elif args.command == "launch":
        launch(args.plan)
    else:
        rank = args.node_rank
        if rank is None:
            if "SLURM_PROCID" not in os.environ:
                parser.error("node requires --node-rank outside Slurm")
            rank = int(os.environ["SLURM_PROCID"])
        node(args.plan, rank, args.run_id)


if __name__ == "__main__":
    main()
