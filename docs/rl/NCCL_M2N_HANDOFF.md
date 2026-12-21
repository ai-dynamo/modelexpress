<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PrimeRL and NCCL M2N: design and review handoff

This is the entry point for the NCCL M2N team and an agent continuing the work.
It connects the implementation branches, ownership boundaries, measured results,
and remaining decisions. This branch contains documentation only; checking it out
will not install the experimental integration or optional optimizations.

**Goal:** keep NIXL as the default transport within ModelExpress, while allowing
PrimeRL users to select NCCL M2N through the same MX-facing integration. PrimeRL's
overall weight-broadcast default is a separate setting: select
`type = "modelexpress"` explicitly. M2N is experimental and never silently falls
back to NIXL.

The review branches have CPU validation, but they are not a released, locked,
GPU-qualified stack. The latest verified clean GPU measurement for this integration
is the December 11, 2026 run below, on older pinned commits. No NIXL comparison
numbers are included here.

## 1. Branch map: start here

Branch links are convenient for review. Pin the full commit below when reproducing
or reporting results; branches can move.

| Layer | Repository and branch | Purpose / dependency |
|---|---|---|
| Framework | [PrimeRL: `feat/modelexpress-m2n-upstream`](https://github.com/KavinKrishnan/prime-rl/tree/feat/modelexpress-m2n-upstream) | Optional M2N backend, two-phase worker dispatch, source refresh and complete update timing. Requires the MX public API branch below. |
| Shared MX API | [ModelExpress: `kavink/rl-m2n-public-api`](https://github.com/ai-dynamo/modelexpress/tree/kavink/rl-m2n-public-api) | Public refit session plus FSDP publisher and vLLM loader adapters. Does not include the optional optimizations below. |
| Native optional optimization | [nccl-extensions: `kavink/m2n-prepared-geometry`](https://github.com/KavinKrishnan/nccl-extensions/tree/kavink/m2n-prepared-geometry), [PR #62](https://github.com/NVIDIA/nccl-extensions/pull/62) | Reuse Python descriptor geometry for the existing `Handle.reshard` interface. Requires an API decision from native owners. |
| MX optional consumer | [ModelExpress: `kavink/m2n-prepared-geometry`](https://github.com/ai-dynamo/modelexpress/tree/kavink/m2n-prepared-geometry), [PR #1159](https://github.com/ai-dynamo/modelexpress/pull/1159) | Prepare descriptors once per handle; validates and binds current buffers every update. Preparation activates only with #62's API. |
| MX independent optimization | [ModelExpress: `kavink/m2n-update-watchdog`](https://github.com/ai-dynamo/modelexpress/tree/kavink/m2n-update-watchdog), [PR #1140](https://github.com/ai-dynamo/modelexpress/pull/1140) | One diagnostic watcher per update, armed during submissions. Does not interrupt NCCL or enforce deadlines. |

| Branch | Reviewed head |
|---|---|
| PrimeRL integration | `ebc0a0bf848a99aacb1108e9c28f2fcd152ef9b9` |
| MX public API | `a36b14689c2029fac3096e0602f8297dbe97da84` |
| Native #62 | `6df3883eb666ca8a9406751d4b7665913ccf8232` |
| MX #1159 | `809d099a28255c2e6f28c963dd515488d111e02e` |
| MX #1140 | `84fe885d68ee5aa34efb41d058ac5da5684bcaa1` |

PrimeRL starts from upstream `caf79a4c1`; it is hosted on the contributor fork
because that account cannot push to the upstream repository. Its diff excludes
the old fork feature stack, run skills and packaging helpers. MX's public API
branch starts from `060cdf4b`. Native #62 includes main through `065fc1a`.

**Review order:** review the PrimeRL and MX API branches together. Review #1140
independently. Agree the native API in #62 before adopting #1159's prepared path.
Neither optimization is required to exercise the basic integration. The two MX
optimization heads were checked to merge cleanly together; combining them with a
newer API/main tree still requires inspection and testing.

## 2. Components and ownership

| Component | Owns | Does not own |
|---|---|---|
| PrimeRL trainer | Current training state, source selection, dtype overrides, invocation at a safe update point | Native M2N descriptors or engine packing rules |
| PrimeRL orchestrator / worker RPCs | Pause/resume, fixed replica ranks, prepare/execute dispatch, serving version | A second transport implementation or independent installer |
| MX public session and engine adapters | Backend selection, version/operation lifecycle, source bindings, layout admission, mapped installation | Optimizer scheduling or rollout policy |
| MX collective backend | Communicator/handle lifetime, native submission, completion and failure cleanup | Whether an RL update is statistically useful |
| Native NCCL M2N | Cross-group tensor redistribution over NCCL; native transport execution | RL version IDs, engine checkpoint loading, serving pause semantics |

M2N is an extension built on NCCL, not PrimeRL's native `type = "nccl"` broadcast.
The latter is a different path. MX adds the lifecycle and engine adaptation needed
around M2N for refit.

NIXL uses MX's publish/stage/apply/release path. The M2N route needs coordinated
participation from the trainer and receiver groups, so it has an explicit prepare
and execute protocol. Sharing an MX boundary does not make those execution
semantics identical.

The relevant files at the pinned review heads are:

- [PrimeRL collective dispatch](https://github.com/KavinKrishnan/prime-rl/blob/ebc0a0bf848a99aacb1108e9c28f2fcd152ef9b9/src/prime_rl/transports/weights/modelexpress_collective.py): public MX calls, run/layout descriptor and exact operation identity.
- [PrimeRL sender](https://github.com/KavinKrishnan/prime-rl/blob/ebc0a0bf848a99aacb1108e9c28f2fcd152ef9b9/src/prime_rl/transports/weights/sender/modelexpress.py) and [receiver](https://github.com/KavinKrishnan/prime-rl/blob/ebc0a0bf848a99aacb1108e9c28f2fcd152ef9b9/src/prime_rl/transports/weights/receiver/modelexpress.py): current upstream's split modules; no restored legacy combined transport.
- [PrimeRL admin plane](https://github.com/KavinKrishnan/prime-rl/blob/ebc0a0bf848a99aacb1108e9c28f2fcd152ef9b9/src/prime_rl/orchestrator/clients.py): prepare all replicas, execute, keep failures paused, record timings.
- [MX public session](https://github.com/ai-dynamo/modelexpress/blob/a36b14689c2029fac3096e0602f8297dbe97da84/modelexpress_client/python/modelexpress_rl/refit_session.py): public backend and operation lifecycle.
- [MX FSDP/vLLM adapters](https://github.com/ai-dynamo/modelexpress/blob/a36b14689c2029fac3096e0602f8297dbe97da84/modelexpress_client/python/modelexpress_rl/collective_engines.py): stable source specification, current values and shared captured installer.

## 3. One M2N update

1. Each trainer obtains current weights and refreshes source buffers. Layout
   agreement covers shape, dtype, mesh and placements. Keep the current buffers
   alive until transfer completion.
2. Trainer rank zero publishes the run/layout descriptor in the broadcast
   directory. The orchestrator pauses inference and forwards it to all replicas.
3. Trainer and receiver sessions prepare concurrently. MX owns collective
   admission and execution setup; every participant must agree on the plan.
4. Trainer rank zero creates **one exact operation** for this version and
   broadcasts its identity to the other trainer ranks. The orchestrator obtains
   that identity after receiver preparation succeeds and forwards it to receivers.
5. All participants execute the operation. Each receiver installs through MX's
   existing captured vLLM mapping. A prepare RPC alone does not advance the served
   version.
6. Only successful aggregate completion permits trainer buffer release and
   inference resume. Incomplete installation leaves inference paused; recover by
   restarting the failed group, not by serving stale or partially updated weights.

Current configuration:

```toml
[weight_broadcast]
type = "modelexpress"
backend = "nccl_m2n"
staging_mode = "COPY_TO_DEVICE"
staging_buffers_count = 1

[trainer.model]
dp_replicate = 1
cp = 1
ep = 1
```

Omit `backend` to retain MX/NIXL behavior. PrimeRL's normal lock still pins MX
0.8.0, which lacks the new public adapters. Matching development client/server
sources and a compatible native runtime are prerequisites; merely changing this
TOML on released packages is insufficient. An agreed published dependency and
locked-environment test are required before upstream adoption.

## 4. What is implemented versus proposed

Implemented scope: regular, evenly sharded 1D FSDP GPU sources; fixed equal-width
vLLM TP replicas; current-value source refresh; exact operation identity; shared
mapped installation; failure containment. CPU staging, HSDP, CP, EP, LoRA,
quantized refit, dynamic membership, inference PP/internal DP are outside this
initial M2N adapter's qualified scope.

**Mapped installation is already used.** The gap is earlier in the pipeline:
every inference GPU receives the full logical model update. The captured plan
is validated and replayed for installation, but its source selections are not
compiled into selective native receive geometry. A small `staging_buffer_bytes`
value is an admission ceiling here, not a bounded-streaming implementation.

The next optimizations, in priority order, are:

1. Profile installation subphases with CPU spans and CUDA events: allocation and
   zeroing, mapped copies, post-load transforms, runtime-storage restoration and
   final completion. Avoid a synchronization per layer that changes the workload.
2. Compile canonical TP/MoE receive geometry from the shared capture analysis.
   All ranks must agree on the resulting plan before preparation; shrinking only
   receiver allocations is invalid. Qwen30 expert tensors account for about
   58 GB of its 61 GB logical BF16 model, so dense-QKV-only rules miss most bytes.
3. Add bounded receive/install pipelining with one reload transaction, preserving
   aliases, runtime addresses and required post-load transformations. A streaming
   installer interface does not by itself prove transfer/install overlap.
4. Measure registration churn and native setup before changing buffer ownership.
   Reusable Python descriptors do **not** imply reused RDMA registrations. Count
   registrations/cache hits and correlate with changing trainer allocations.
5. Qualify additional RDMA rails separately. The recorded run exposed one verbs
   device per pod; do not describe it as a multi-rail measurement.

### Native API decision

Native main now includes the persistent connector/request API:
`get_connector_from_comm`, `reshard_init`, `sync`, `start`, and `wait`.
[Its contract at the reviewed main](https://github.com/NVIDIA/nccl-extensions/blob/065fc1a/python/nccl/m2n/README.md#persistent-resharding-api)
retains fixed buffers and prepares matching/planning within the native runtime.
Our integration still calls the existing reshard interface; #62 optimizes that
interface's Python descriptor construction.

Before adopting another public preparation surface, native owners should decide
whether #62 is useful or whether MX should move to persistent requests instead.
A migration must explicitly handle changing trainer allocations, stable staging
buffers, generation sync, source replicas, completion and failed-request cleanup.
It is not a flag change and is not implemented by these branches.

## 5. Latest verified performance for this integration

**Model/framework:** Qwen/Qwen3-30B-A3B BF16, PrimeRL + MX + vLLM 0.34.0.
**Topology:** two GB200 nodes, four FSDP trainer GPUs on one node and one TP4
inference replica on the other; eight GPUs total, EP disabled, eager inference.
**Workload:** synthetic alternating parameter deltas and refit, without optimizer
or backward passes. Ten updates, first two excluded, eight warm samples in one launch.
Generation probes are outside the receiver timer. No full-buffer audit hashing.

| Metric | Median | Observed min–max | Meaning |
|---|---:|---:|---|
| Receiver sync → fleet ready | **3.7767 s** | 3.7298–3.8264 s | Primary warm receiver-clock update interval; not pure wire time or full RL step time |
| Admin transfer RPC | **3.5317 s** | 3.4846–3.5453 s | Includes installation; excludes the separate preparation RPC |
| Trainer rank-zero broadcast | **3.8129 s** | 3.8064–3.8148 s | Trainer-clock interval; overlaps receiver activity |
| Pause RPC | 24.584 ms | 24.165–24.873 ms | Time to pause, not the total duration inference remains paused |
| Resume RPC | 3.501 ms | 3.378–3.746 ms | Resume RPC interval |
| First cold receiver update | 25.027 s | One observation | Cold setup; not part of warm statistics |
| Observed trainer GPU memory peaks | — | 49.86–49.94 GiB | Per-GPU sampled peak range across four trainer GPUs |
| Observed inference GPU memory peaks | — | 126.69–126.78 GiB | Per-GPU sampled peak range across four receiver GPUs |

These intervals overlap and must not be summed. With eight samples, nearest-rank
P95 equals the observed maximum; this is not a robust tail-latency characterization.
There was no clean enclosing pause-duration metric in that run. The current
PrimeRL branch adds that metric, but has not been GPU-remeasured.

[Machine-readable result and provenance](evidence/m2n-handoff/qwen30-clean-summary.json)
include exact values, runtime versions and source pins. The measured code was
PrimeRL `6f662c82ae5513185a083ba498ee93f1d669da68` and MX
`ec7cf44a19692a6f1643c06c503bbe62ba8be53d`, **not** the newer review heads in section 1.
The run used a development native wheel (`0.3.0.dev0`) and NCCL 2.30.7; do not
copy that NCCL pin onto a newer public wheel with different requirements.

Correctness evidence: initial generation/log probabilities matched exactly;
each update had a successful generation probe. Independent later-version
installed-reference parity and a real optimizer workload remain outstanding.
The separate hash-instrumented run's roughly 44.5-second warm intervals are not
clean performance measurements. Removing that audit work corrected measurement;
it was not a production transport speedup.

The logical model contains 61,064,245,248 tensor bytes. Each receiver allocates
the full logical update; multiplying that by four describes logical receive
volume, not measured NIC traffic. NIC byte counters were unavailable. No wire
bandwidth or multi-rail throughput is inferred here. Sub-two-second full refit
remains a target, not an achieved result.

## 6. Validation of review branches

| Candidate | Validation recorded | Limit |
|---|---|---|
| PrimeRL integration | 37 passed; 12 failed | The same 12 fail on untouched upstream main (25 passed) due to local `torchvision::nms` import failure. Ruff passes. |
| MX public API/adapters | 30 passed, 1 GPU test skipped | Source-overlay CPU tests, not a locked runtime or full model qualification |
| Native #62 | 27 CPU boundary tests passed after main refresh | Real compiled binding structs, recorded native calls; latest native C/CUDA library not rebuilt/executed |
| MX #1159 | 277 backend/client/plan tests; 7 final focused preparation checks | CPU-only |
| MX #1140 | 284 backend/client/plan tests | CPU-only |
| Final combined MX optimization backend | 116 passed; combined native boundary check passed | Sender/receiver, ordinary/grouped routing, changing pointers and teardown; no GPU transfers |

These test counts are not performance results. The MX CPU suites require GPUs
hidden because fake test streams must not enter actual CUDA event handling.
Check each PR's current CI on the exact head before landing; old green checks do
not certify later commits. No new GPU claim follows from this documentation branch.

## 7. Continuation instructions for another agent

1. Read this document, then each target repository's `AGENTS.md` and applicable
   contribution guidance. Fetch the listed branches into isolated code worktrees
   and record the full heads. Keep the documentation branch separate from code.
2. Review the MX public boundary and PrimeRL dispatch together. Preserve NIXL's
   default behavior, upstream sender/receiver separation, current host wiring,
   dtype overrides, fresh sources and fail-stop installation semantics.
3. Ask native owners to choose between existing-API preparation and the persistent
   request API. Record the decision before designing another cache or silently
   migrating buffer ownership. Neither agreement nor GPU qualification is implied
   by the existing draft PRs.
4. For optional optimization testing, combine #1159 and #1140 with the MX API
   branch explicitly; install native #62 only if testing that prepared API.
   Inspect the resulting diff and prove which path executes. An older native
   wrapper only exercises #1159's ordinary compatibility path.
5. Resolve a matching runtime in a new environment and rerun CPU checks without
   masking failures. Record package versions, native library path/version and
   all source pins. The public API branch is not yet an updated PrimeRL lock.
6. Begin GPU qualification with a small BF16 model and disjoint trainer/receiver
   GPUs. Require actual optimizer steps, advancing installed versions and an
   independent expected-weight/output check. A two-GPU TP1 trial validates wiring,
   not meaningful multi-rank resharding or cross-node RDMA performance.
7. Test changing buffers, grouped submissions, multiple layer groups, completion,
   preparation failures, native failures and recovery. Keep failed inference
   paused; never manually resume after an incomplete install.
8. Only then run the pinned Qwen30 topology and time warm/cold phases separately.
   Collect installation subphases, registration counts, exposed NICs/rails and
   NIC counters where available. Keep hashes and generation probes outside timed
   intervals. Compare exact candidates with equal workload and topology.
9. Publish evidence with commits, commands, hardware, model revision, sample count,
   correctness criteria, failures and cleanup. Do not notify reviewers, merge,
   reserve shared GPUs, modify shared services or delete old branches based solely
   on this handoff; follow the current owner's task authorization.

## 8. Supporting context, not prerequisites

- [Small-model run skills](https://github.com/KavinKrishnan/prime-rl/tree/exp/primerl-mx-run-skills/dev/examples/mx-transports): a separate pinned manager-box trial with NIXL and M2N instructions. Two RTX A6000s are a proposed target, not yet GPU-qualified. Do not assume its launch instructions apply unchanged to newer upstream launchers.
- [Old MX prerequisite pin](https://github.com/ai-dynamo/modelexpress/tree/exp/primerl-run-skills-prerequisite): retained for that trial's reproducibility; use the current public-API branch for integration review.
- [PrimeRL fork #5](https://github.com/KavinKrishnan/prime-rl/pull/5) and [MX #1139](https://github.com/ai-dynamo/modelexpress/pull/1139): historical source-refresh and Kubernetes fixture work. They are not dependencies of the new upstream-targeted integration. Current upstream already refreshes sources; the fixture needs adaptation to current APIs before qualification use.
- Internal durable evidence, if Pensieve is available: `RL/MX_RL_API_2026/09_UPSTREAM_PRIMERL_INTEGRATION_2026_12_11.md`, `10_QWEN30_TEST_2026_12_11.md`, `11_QWEN30_STACK_FIX_2026_12_11.md`, `12_NCCL_TEAM_HANDOFF_2026_12_18.md`, and `13_UPSTREAM_BRANCH_HANDOFF.md`. Raw timing artifacts live under `RL/MX_RL_API_2026/evidence/20261211-qwen30-clean/`. This document contains the essential design and result summary without requiring access to that repository.
