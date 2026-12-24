<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run SGLang benchmarks across TP sizes on Slurm

Several jobs may start the same checkpoint with different tensor parallel (TP)
sizes, context limits or speculative decoding settings. Give each job its usual
allocation. When jobs overlap, one SGLang replica can read storage and let the
others pull weights from its host memory. No extra GPU allocation is required
for this mode.

**Start with two pure TP replicas.** Try a small BF16 checkpoint at TP2 and
TP4 first, then the [GLM 1M context example](#run-glm-at-tp4-and-tp8).
Keep your existing benchmark client and request trace. The change is in how
the server gets its weights before the first request.

| What you want to measure | Launch mode | What to expect |
|---|---|---|
| Independent SGLang baseline | `disk` | Each replica loads the checkpoint itself. |
| Two jobs start together or overlap | `auto` | [Draft #1211](https://github.com/ai-dynamo/modelexpress/pull/1211) elects one reader. Peers wait for publication and read via NIXL. |
| A known source is already running | [`manual`](manual.md) | [Merged #1169](https://github.com/ai-dynamo/modelexpress/pull/1169) takes explicit source addresses. No election or Redis required. |
| Fastest compatible GPU install | [`manual` with a frozen donor](manual.md#frozen-gpu-donor) | Dedicated GPU source. It cannot serve requests. |
| Jobs never overlap | `disk` or a new `auto` election | Redis stores leases and addresses. No checkpoint survives source exit. A persistent CPU-only weight seed is outside this branch. |

This branch includes #1169 and #1211 at `71704c39` plus these examples.
Use [the option reference](manual.md) for native vs optimized installation,
checksums, GPU snapshots, prefetch and startup tuning. For an automated run,
follow the [measurement and acceptance checklist](validation.md).

## Hand this to a benchmark agent

> Use this checkout for the MX server and every SGLang worker. Inspect the
> existing Slurm submission script and preserve its image, network setup,
> graph configuration, speculative decoding and request trace. First confirm
> both jobs use pure TP and the same pinned checkpoint. Run a disk control,
> a concurrent automatic launch with native installation, then an optimized
> automatic launch. Keep the winning job alive for a second, ready-source
> target. Report which group read storage, how long each group waited,
> which path each rank took, weight load time, time to healthy, output
> agreement and source p99 latency during transfers. Keep frozen donor
> results separate. If the jobs never overlap, report the new disk election.

Start with the [launcher](serve.sh) and the [test matrix](validation.md#what-to-run).
For debugging, follow the [worker admission loop](../../../modelexpress_client/python/modelexpress/checkpoint_fanout.py),
[Redis assignment scripts](../../../modelexpress_server/src/fanout/backend/redis/scripts)
and [SGLang loader](../../../modelexpress_client/python/modelexpress/engines/sglang/cross_topology.py).

## Before booking GPUs

- Start with **PP=DP=EP=1** and one distributed world per TP group.
  The automatic path cannot combine PP4 prefill with DEP32 decode. For a
  disaggregated deployment, qualify each eligible TP group independently.
  Each distributed replica still needs its normal intra-job placement.
- Use the same absolute model path, verified snapshot, effective HF config,
  model dtype and quantization in both jobs. Every automatic candidate needs
  the full checkpoint because it can win. A serving context limit may vary.
  Do not change RoPE or model config to manufacture a match.
- Use identical SGLang and MX builds across nodes. Supported inputs include
  unquantized weights, serialized ModelOpt NVFP4 and the supported serialized
  compressed-tensors MXFP4 format. Online quantization and FP8 **weights** are
  outside this path. See [format constraints](../../DEPLOYMENT.md#experimental-sglang-cross-topology-poc).
- Allow private IPv4 connectivity from workers to MX and **between jobs** to
  ephemeral worker gRPC ports. Keep these unauthenticated worker listeners
  inside one trusted group. Expose the RDMA devices, UCX and NIXL in every
  worker container. Cross-job reads can use RDMA without a shared NVLink
  domain. Check fabric counters. A successful transfer alone cannot prove RDMA.
- Reserve pinned host RAM on every potential source for roughly the checkpoint
  divided by TP, plus alignment, temporary loader memory and the running engine.
  Check Slurm memory limits and `ulimit -l` inside the container. At TP4 the
  GLM example registered about 480 GB across the node.

## Build from one checkout

```bash
git clone --branch kavink/sglang-slurm-guide --single-branch \
  https://github.com/ai-dynamo/modelexpress.git mx-slurm
cd mx-slurm
export MX_ROOT="$PWD"
git rev-parse HEAD
```

On the CPU coordinator, use a recent stable Rust toolchain, Cargo and
`protoc`. Build for that node's architecture. A debug server is sufficient
for the first control-plane check. Weight bytes never flow through it.

```bash
cargo build --locked -p modelexpress-server
export MX_BIN="${CARGO_TARGET_DIR:-$PWD/target}/debug/modelexpress-server"
"$MX_BIN" --version
```

Build the wheel **inside the GPU runtime image** or on a matching Python,
OS and CPU architecture. Use a clean copy of your SGLang image with working
CUDA, PyTorch, NIXL and UCX. GLM examples use SGLang 0.5.22. A wheel built
on x86 may not install on a Grace CPU. Rebuild for each platform.

```bash
cd "$MX_ROOT"
wheel_dir=$(mktemp -d)
python -m pip wheel --no-deps -w "$wheel_dir" ./modelexpress_client/python
python -m pip install --force-reinstall --no-deps "$wheel_dir"/modelexpress-*.whl
python -m pip check
python - <<'PY'
import modelexpress, modelexpress.checkpoint_fanout, sglang, torch
from modelexpress_rl.refit.reshard.geometry import build_lazy_weights
from nixl._api import nixl_agent
print(modelexpress.__file__, sglang.__version__, torch.__version__)
PY
```

`--no-deps` preserves the existing runtime. Resolve missing requirements in
the image before launching. Package the resulting environment for **all**
worker nodes. Check the module path on each node to catch a preinstalled
wheel or stale `PYTHONPATH`. The version string alone cannot identify a
branch build. The examples assume the checkout is mounted at `$MX_ROOT`.

## Start one coordinator per campaign

Use a private Redis instance or dedicated database. Run the following in a
long-lived CPU allocation on a trusted network. Replace the example IP with
the coordinator's **local, worker-reachable** private IP. This example
assumes Redis is running locally. If needed, start it first in a separate
step with a free port and empty working directory on the same CPU node.
Use a private database for each independent test campaign.

```bash
# Optional separate terminal on the coordinator, only if Redis is absent
# redis-server --bind 127.0.0.1 --port 6379 --save "" --appendonly no
export MX_IP=10.0.0.10
export MX_REDIS_URL=redis://127.0.0.1:6379/0
redis-cli -h 127.0.0.1 -p 6379 ping  # expect PONG from your dedicated Redis
export MX_METADATA_BACKEND=redis MX_CROSSTOP=1
export MX_CROSSTOP_PREFERRED_TP=4
export MX_CROSSTOP_MAX_TRANSFERS_PER_SOURCE=1
"$MX_BIN" --host "$MX_IP" --port 8001 --metrics-port 0 \
  --cache-directory "$(mktemp -d)"
```

Keep Redis and MX alive across jobs. Never flush a shared database.

- Omit `MX_CROSSTOP_PREFERRED_TP` for first arrival. With `4`, other widths
  give TP4 up to 25 seconds to join when storage is free. TP8 alone can pay
  that delay. A ready source is immediately usable. A late TP4 cannot replace
  an active reader.
- Start with one concurrent **replica** pull. For a TP4 source and two
  simultaneous TP8 readers, set `MX_CROSSTOP_MAX_TRANSFERS_PER_SOURCE=2`
  before starting MX. Check serving latency before using it for scored runs.
- The CPU allocation needs no checkpoint or GPU. Host weight buffers belong
  to the elected **GPU job**. A receiver does not automatically become a
  replacement source.

## Launch a first pair

Use one Slurm allocation per replica, one launcher task per node and all
local GPUs for that task. SGLang starts its TP ranks. Run these commands
inside each job with the usual site-specific container, mounts, account and
network settings. For separate submissions, export the same campaign
variables in each job. Keep the source job alive until the last read finishes.

```bash
# Both jobs. Point at a verified local Qwen3-0.6B snapshot.
export MX_ROOT=/shared/mx-slurm
export MODEL=/models/Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
export MX_CROSSTOP_REVISION=c1899de289a04d12100db370d81485cdf75e47ca
export MX_SERVER_ADDRESS=10.0.0.10:8001
export MX_P2P_CROSS_TOPOLOGY='{"optimized_install":false}'
export TP=2  # set 4 in the second allocation
export NNODES=1
python - <<'PY'
import grpc, os, torch
assert torch.cuda.device_count() >= int(os.environ["TP"]) // int(os.environ["NNODES"])
with grpc.insecure_channel(os.environ["MX_SERVER_ADDRESS"]) as channel:
    grpc.channel_ready_future(channel).result(timeout=10)
PY
srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --kill-on-bad-exit=1 \
  bash "$MX_ROOT/docs/guides/sglang-slurm/serve.sh" auto --dtype bfloat16
```

For TP2 as the intended source, unset the TP4 preference on the server and
start TP2 first. For a race test, launch both together and record the winner.
The key must be a verified 40- or 64-hex revision. A supplied digest is an
operator assertion. MX does not verify the underlying files against it.

[serve.sh](serve.sh) uses the ordinary SGLang entry point for `disk` and `auto`.
For MX it selects `--load-format remote_instance`,
`--remote-instance-weight-loader-backend modelexpress` and
`--modelexpress-config '{"transport":"nixl"}'` with the `INFERENCE` policy.
Pass normal engine arguments after the mode. Use clean shells to avoid
inheriting conflicting load settings. The wrapper clears legacy aliases,
artifact transfer and the separate cold-start flag. It defaults to HTTP on
loopback port 30000. Set `HTTP_HOST` to a reachable private bind address
for an external client, and `HTTP_PORT` if required. If MX picks the wrong
NIC, set `MX_WORKER_HOST` separately **inside each node's task** to that
node's reachable IPv4 address.

## Run GLM at TP4 and TP8

This is a GB200 starting point with four GPUs per node. TP4 uses one node
and a 128K context. TP8 uses two nodes and a 1,048,576-token context.
The example caps concurrency at one to isolate startup. A context limit
does not generate a million-token request. Use your benchmark's actual
prompt mix, concurrency, graph sizes and speculative settings for scoring.

```bash
# In both job scripts, after the scheduler has allocated the nodes.
export MX_ROOT=/shared/mx-slurm MX_SERVER_ADDRESS=10.0.0.10:8001
export MX_CROSSTOP_REVISION=6e389189d564d9d3e4ea7fa284fe91f136d8ae2a
export MODEL="/models/RadixArk/GLM-5.3-NVFP4/snapshots/$MX_CROSSTOP_REVISION"
export MX_P2P_CROSS_TOPOLOGY='{"max_staging_bytes":154618822656,"max_batch_bytes":268435456,"optimized_install":true,"prefetch":true,"batch_scales":true}'
export NNODES="$SLURM_NNODES"
export TP=$((4 * NNODES))
export LEADER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
case "$TP" in
  4) context=131072; tokens=147456 ;;
  8) context=1048576; tokens=1114112 ;;
  *) echo 'Expected one or two four-GPU nodes' >&2; exit 2 ;;
esac
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
  --kill-on-bad-exit=1 --output="server-%j-%t.log" \
  bash "$MX_ROOT/docs/guides/sglang-slurm/serve.sh" auto \
  --dtype bfloat16 --quantization modelopt_fp4 --mem-fraction-static 0.85 \
  --context-length "$context" --max-total-tokens "$tokens" \
  --max-running-requests 1 --chunked-prefill-size 8192 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 1 \
  --watchdog-timeout 4800
```

Every potential TP4 source needs at least 144 GiB of available pinned RAM
**per rank** for this example. Check headroom separately for the engine.
Raise job and harness readiness timeouts to cover cold storage, up to 55
minutes of admission wait and local initialization. A launcher watchdog
does not extend a Slurm time limit.

For independent submissions, put the GLM block in your usual Bash batch
script. Submit it once per replica, for example with
`sbatch --nodes=1 --gpus-per-node=4 glm.sbatch` and
`sbatch --nodes=2 --gpus-per-node=4 glm.sbatch`. Preserve site-specific
partition, time, placement and container options. Separate submissions
do not guarantee overlap. Use the allocation timestamps to tell a cold
race from a late arrival.

For the control, change `auto` to `disk` in both jobs. Then repeat `auto`
with `optimized_install`, `prefetch` and `batch_scales` set to `false` for
native SGLang installation over P2P. Keep all other workload settings fixed.
Use the [validation checklist](validation.md) before interpreting a speedup.
