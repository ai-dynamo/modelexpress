<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Benchmark and verify a new topology

[Deployment](README.md) · [Install options](manual.md)

Keep one result directory per run. Record the checkout SHA, runtime image,
checkpoint revision, GPU and NIC mapping, TP and node counts, context and
token budgets, graph settings, draft model, workload, cache state and launch
mode. Exclude credentials and worker registration metadata from shared logs.

## What to run

| Trial | Procedure | Evidence to collect |
|---|---|---|
| Disk control | Start both jobs with `disk`. | Process to healthy per job, time until both are ready and a target-TP correctness reference. |
| Concurrent cold start | Start both with `auto` on a fresh campaign with no live publisher. Prefer TP4. | One group reads storage. The other waits, then pulls. Include wait time. |
| Ready source | Keep the elected source alive. Start a new target with installation optimizations off, then on. | Compare the same target TP and cache state. Check the selected route on every rank. |
| Two simultaneous readers | Repeat with two target jobs and a server limit of one, then two. | Queue time, shared bandwidth, slowest target and any change in source latency. |
| Gap between jobs | End all jobs after reads drain, wait for the old publication to expire, then submit again. | New storage election. The coordinator cannot serve the previous weights. |
| Optional GPU ceiling | Run the [manual frozen experiment](manual.md#frozen-gpu-donor). | Count the dedicated source separately. Never send benchmark traffic to that donor. |

For an existing sweep, change the loader first. Keep speculative decoding,
sampling, attention backend, graph policy and request trace fixed. Then try
different speculative step counts, e.g. 3, 4 and 5, in separate jobs. Only
the main model takes the cross-TP path. A draft model has its own loader.

## Check serving and issue traffic

Run on the leader in a separate shell using the same tokenizer path. Set
`URL` to the reachable leader if the client runs elsewhere. Start timing
at process launch. Allow enough time for the initial storage load.

```bash
export URL=http://127.0.0.1:30000
deadline=$((SECONDS + 7200))
until curl -fsS --max-time 10 "$URL/health" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then echo 'Health timeout' >&2; exit 1; fi
  sleep 2
done
date -u +%FT%TZ
curl -fsS --max-time 120 "$URL/generate" -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16},"return_logprob":true,"top_logprobs_num":5}'
```

Use the existing harness for scored traffic. For an SGLang 0.5.22 smoke
test, the following sends synthetic token IDs at concurrency one. Use a
new output path for each trial.

```bash
python -m sglang.benchmark.serving --backend sglang --base-url "$URL" \
  --model "$MODEL" --tokenizer "$MODEL" --dataset-name random-ids \
  --random-input-len 1024 --random-output-len 128 --random-range-ratio 1 \
  --num-prompts 32 --seed 42 --max-concurrency 1 \
  --output-file "smoke-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
```

For long-context qualification send a real long prompt as a separate test.
Measure tokenized length with the actual tokenizer and reserve space for
system tokens, chat formatting and output. An input that already consumes
the entire context window leaves no room for generation.

## Read the logs

```bash
grep -E 'MX_CROSSTOP|CROSS_TOPOLOGY|frozen GPU donor ready' server-*.log
```

- Group by replica key and assignment ID. Expect one `decision=cold_start`
  group, one `CROSS_TOPOLOGY_SOURCE` line per source rank and a complete
  `decision=pull_from_peer` group per receiver. A rank-zero `decision=wait`
  can indicate election delay, publication in progress or a busy transfer slot.
- Publication happens when all source ranks have loaded and registered.
  Receivers can start before source HTTP readiness. Wait for every receiver
  rank to finish installation before releasing the source job.
- Inspect `CROSS_TOPOLOGY_RECEIVED` and `CROSS_TOPOLOGY_INSTALLED`. Look
  for `direct install`, `selective expert matrices`, `NVFP4 direct`,
  `prefetched_batches` or `native fallback`. Record actual bytes and path.
  Frozen snapshots also report `finalized GPU experts` and `dense GPU tensors`.
  A flag or healthy endpoint alone cannot verify a transfer.
- Keep the admission wait, metadata/plan, registration, read, install,
  warmup, graph capture and time to first successful request separate.
  Read timers include software overhead. Use NIC counters for actual wire
  traffic. Overlapping spans cannot be added to get wall time.
- Compare the slowest rank per stage, process to health and wall time from
  first launch to both healthy. Report startup GPU-hours as the sum of
  GPU count × seconds to health / 3,600 over replicas. Track separate donor
  or idle allocation costs. Repeat with fresh and warm target caches.

Keep transfers outside the scored serving window for the first run. There
is no built-in pause for benchmark traffic. To measure interference, use
the same source load before, during and after a pull. Record p50/p99 time
to first token, inter-token latency, tokens/s, errors and NIC throughput.
If latency moves outside the campaign tolerance, serialize pulls, move them
before measurement or isolate the donor. Do not describe a run with
overlapping transfers as an isolated serving result.

## Check installed weights separately

For a new model or runtime, compare against disk at the **target TP**.
Compare greedy output text, token IDs and log probabilities on the same
prompts. Also check the installed parameters and buffers. Use the included
[audit launcher](../../../modelexpress_client/python/benchmarks/sglang_cross_topology/launch.py)
only on nodes with an isolated, private `/tmp`. It reads a fixed settings
path. On **every target node** set the following before the same launch.
Use a different, empty output directory for each pass on shared storage.

```bash
export AUDIT_LAUNCHER="$MX_ROOT/modelexpress_client/python/benchmarks/sglang_cross_topology/launch.py"
export AUDIT_ROOT=/shared/private/qualification-001
export PASS=baseline  # change to peer on the second pass
umask 077
mkdir -p "$AUDIT_ROOT/$PASS"
jq -n --arg mode "$PASS" --arg output "$AUDIT_ROOT/$PASS" \
  '{mode:$mode,output:$output,include_buffers:true,profile_loading:true}' \
  > /tmp/mx-test-settings.json
```

Keep the MX loader arguments on **both** audit passes, using `auto` or
`manual` in the wrapper. `baseline` explicitly invokes SGLang's native disk
loader. Give that target the full checkpoint. For `peer`, keep a source
alive and verify a pull occurred. Do not enable the audit launcher on the
donor. Once both passes finish, compare the rank files.

```bash
python "$MX_ROOT/modelexpress_client/python/benchmarks/sglang_cross_topology/verify.py" \
  compare --baseline "$AUDIT_ROOT/baseline" --target "$AUDIT_ROOT/peer" --tp "$TP"
unset AUDIT_LAUNCHER
```

Require `exact_match` and all target ranks. Compare at the same lifecycle
point because some runtime buffers grow during warmup. Isolate a mismatch
before using the result. Remove audit settings from the job environment
and relaunch fresh processes before timing. Ordinary `verify_checksums`
checks source shards and changes the installation path. It cannot prove
the optimized layout is correct.

## Failure triage

| Symptom | First check |
|---|---|
| Both jobs read storage | Did they overlap? Compare MX address, model path, pin, effective config, dtype, quantization and transfer domain. Check that all workers use the same branch. |
| Peers keep waiting | Inspect the slowest source rank, server logs and transfer slots. A 55-minute admission timeout fails the load. The scheduler decides when to resubmit. |
| Manifest or connection error | Check worker IPv4 reachability, ephemeral ports, matching client versions, manifest size, lease lifetime and the source process. |
| Allocation or registration error | Check pinned RAM, locked-memory limits, arena capacity, HBM and exposed RDMA devices. Confirm NIXL and UCX inside the worker container. |
| Little speedup | Separate storage wait from target install, confirm the chosen route and inspect fabric counters. A cold source can dominate pair readiness. |
| Read fails mid-install | Discard the whole target group. Restart cleanly. To return to ordinary disk loading, use `disk` in fresh jobs. Stop all campaign workers before stopping the coordinator. |

## Historical reference points

Earlier GB200 measurements provide sanity checks. The automatic and
manual experiments answer different questions.

| Experiment | Control | With MX |
|---|---|---|
| Simultaneous GLM TP4 + TP8, both healthy | Both from storage, 1,354.3 s | Preferred TP4 reader, 1,173.5 s including 942.4 s of TP8 wait |
| Ready GLM TP4 donor → cold TP8, slowest rank load | Native install over MX, 63.89 s | Frozen GPU snapshot, 5.60 s |
| Same ready-source comparison, TP8 process to health | 236.93 s | 178.88 s |

The simultaneous pair used an earlier orchestration prototype, one run
per configuration. The manual comparison used 1M context, ten prefill
graph sizes and full batch-one decode graphs on both receivers. It excludes
source startup. These runs predate the final rebase. Re-measure with the
actual scheduler, checkpoint, network and traffic before forecasting savings.
