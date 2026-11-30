PrimeRL M2N / NIXL: two- and four-replica campaign
================================================

Proposed November 30, 2026. This is a build, deployment and validation plan,
not a launch approval or a claim that multi-replica M2N already works. The
previous campaign remains stopped. No GPU jobs were submitted for this plan.

Recommendation and capacity
---------------------------

Use **Qwen/Qwen3-30B-A3B in BF16** as the primary model, with eight trainers
and independent TP4/EP4 rollout replicas. Keep a one-replica control, then
compare two and four replicas. This tests expert and non-expert resharding
without the 288-GPU footprint of the previous GLM experiment.

At approximately 12:10 PST on November 30, the existing EOS account remained
associated with normal QoS and the batch partition was up. No applicable
reservation or plain idle batch nodes were visible. Read-only scheduler
checks accepted three-node and five-node, four-hour requests; forecasts were
late that evening. **These forecasts do not reserve capacity or guarantee a
start time.** Four hours is the batch per-job limit, not an allocation expiry.
There is no verified 100-GPU reservation to plan against.

Request **three exclusive eight-H100-80GB nodes (24 allocated GPUs)** for the
primary campaign. If guaranteed access is needed, request an initial 12-hour
reservation window and split work into jobs no longer than four hours. This is
a proposed work window, not a completion estimate. Use a separate five-node
window for placement sensitivity if available. Neither reservation has been
requested by this plan.

Model choice and memory gate
---------------------------

The official model card lists 30.5B total parameters, 3.3B active per token,
48 layers and 128 experts. Refit transfers the complete weight state, not just
the active experts. The existing local checkpoint has 61,064,245,248 bytes
of BF16 tensor payload (56.8705 GiB). Its snapshot identity is
``ad44e777bcd18fa416d9da3bd8f70d33ebb85d39``.

* Trainer: PP1, TP1, CP1, FSDP8, replicated DP1, EP4. Expert weights retain
  a two-rank FSDP shard dimension. This is a proposed topology with supported
  dimensions, not a previously measured fit for this campaign.
* Each rollout server: PP1, TP4, EP4, internal DP1. Two or four independent
  servers provide outer replica count R=2 or R=4. Do not equate this with
  internal vLLM DP2/DP4, or treat TP as TP8/TP16 across replicas.
* Initial fit settings: sequence length 512, completion cap 128, activation
  checkpointing, optimizer CPU offload, eager inference, no prefix caching,
  no online quantization. Use explicit non-thinking prompts for controlled
  generation. Keep settings identical between transport arms.
* The existing Qwen adapter requests BF16 wire values for all weights; training
  parameters can remain FP32. Verify the selected build's manifests and preserve
  any explicit exception in both arms rather than inheriting GLM's dtype policy.
* Initial weight-only estimate is about 14.22 GiB per inference GPU at TP4;
  replicated weights, KV, allocator reserve and processing add to this.
* Eight-trainer FP32 parameters, gradients and two optimizer moments have an
  ideal sharded lower bound near 56.87 GiB per GPU. Persistent BF16 source
  staging could add roughly 7.11 GiB before padding. **CPU optimizer offload
  does not eliminate the optimizer GPU peak:** PrimeRL brings state back to
  the GPU for the step. Measure steady-state peaks after moments initialize.
* Run initialization plus several real optimizer/refit steps before accepting
  the fit. Record native allocations as well as Torch peaks, host RSS and
  pinned memory. Require at least 10 GiB of headroom at measured peaks for this pilot; do not solve an
  OOM by changing precision in only one transport arm.
* If eight trainers do not fit reliably, use FSDP16/EP4 (four-way expert
  sharding) on two trainer nodes. The packed R=4 allocation then becomes
  four nodes / 32 allocated and active GPUs. Rerun every baseline with that
  trainer count; do not mix trainer sizes in scaling plots.

Qwen3-0.6B is already cached and suitable for cheap functional smoke tests.
Qwen3-8B is a dense-model fallback if resources are tighter, but it does not
replace the MoE acceptance gate. GLM-5 remains a later confirmation: retaining
256 trainers and 32 GPUs per replica would require 320 GPUs for R=2 and
384 GPUs for R=4, with correspondingly larger allocation risk.

Primary physical placement
--------------------------

Keep the same three allocated nodes for R=1, R=2 and R=4. Trainer GPUs are always
node 0 GPUs 0–7. All trainer-to-rollout traffic crosses nodes.

.. list-table:: Packed campaign, fixed trainer count and per-replica layout
   :header-rows: 1

   * - Rollout replicas
     - Rollout placement
     - Active GPUs
     - Allocated GPUs
   * - 1
     - Node 1 GPUs 0–3
     - 8 + 4 = 12
     - 24
   * - 2
     - One TP4 replica on each of nodes 1 and 2
     - 8 + 8 = 16
     - 24
   * - 4
     - Two disjoint TP4 replicas on each of nodes 1 and 2
     - 8 + 16 = 24
     - 24

At R=4, pairs of replicas share a node's CPU, PCIe and network resources. This
is a deliberate packed-deployment test, not pure isolated-replica scaling.
Pin disjoint GPU sets and appropriate CPU/NUMA affinity; do not assume two
replicas have independent NIC bandwidth. Use identical placement for M2N and
NIXL. Record device-to-NIC mappings and actual CPU masks.

Secondary placement sensitivity: keep TP4/EP4 and give each replica its own
node. Four replicas plus one trainer node require **five nodes / 40 allocated
GPUs, with 24 active GPUs**. Changing to TP8 instead would change both the
resharding and inference work, so it is a separate experiment.

Correctness-critical implementation work
---------------------------------------

1. **Represent replicas explicitly.** Existing server initialization assigns
   global rank offsets, but M2N destination geometry currently uses the total
   inference worker count as the sharding width. Increasing worker count can
   lose slice eligibility or shard across replicas instead of delivering a
   complete model to each one.

   Add replica count, per-replica width and layout identity to agreed topology.
   Separate global membership rank from rank within a replica. For supported
   layouts, use destination mesh ``(R, 4)`` with Replicate on the replica axis
   and the correct Shard placement on the within-replica axis. Replicated
   tensors replicate on both axes. Update buffer sizing, slice proofs, replay
   offsets and source-to-destination mapping consistently.

   MX currently supports at most two mesh dimensions. If a destination needs
   more than one shard axis before adding replicas, explicitly normalize and
   prove the layout or reject it. Never silently claim optimal payload after
   falling back to whole-tensor receives.

2. **Keep one synchronous activation boundary initially.** All trainers and
   rollout workers participate in one agreed M2N attempt and deterministic
   schedule. Pause all replicas, complete transfer/install/finalization on all
   ranks, commit the version, then resume. One failed replica fails the
   attempt. Retain source data until safely consumed or quiesced.

   Do not create concurrent independent per-replica sessions on shared
   trainers in this phase. Independent activation/failure domains need
   explicit communicator scheduling and shared-source lease ownership.

3. **Close the immediate-forward validation gap.** After each M2N install,
   run a deterministic public-API forward on every replica before reference
   installation or diagnostic hash synchronization. Then compare against the
   same immutable source version loaded through the reference path. Enumerate
   parameters, buffers and derived state separately. Test fresh requests and
   retained KV in distinct cases. Matching weight hashes alone is insufficient.

4. **Make failure behavior explicit for both transports.** The current M2N
   path fails closed; native NIXL's integration can resume from a finally block
   after update failure. Qualify a common fail-closed integration policy in a
   separate, visible change. Do not describe that arm as untouched upstream.
   Preserve success-path timing and source ownership. Native abort may itself
   hang; a diagnostic watchdog is not a guarantee of bounded recovery. Use an
   external job/process deadline and documented worker restart path.

Remaining preparation and integration debt
-----------------------------------------

* Cache submission order, meshes and immutable geometry through owning APIs.
  Existing experimental work already does much of this; audit the selected
  upstream baseline before porting or counting any savings again. Preserve
  fresh pointer/storage checks and epoch invalidation.
* Implement one watchdog per update, rearmed only during active submissions.
  Preserve stalled-call diagnostics, deadlines and cleanup on every exit.
  Test idle periods, callback exceptions, abort and thread shutdown races.
* Reconcile the prepared-descriptor prototype with RFC 1072. Prefer immutable
  backing metadata with fresh lightweight call structs unless profiling and
  lifetime proof justify pooling. Retain current-buffer checks, absent-side
  handling, handle ownership, locks, source retention and quarantine.
* Replace the shared-filesystem operation-reference handoff with a small,
  idempotent control-plane lookup keyed by session, version, epoch, geometry
  and attempt identity. One creator, many waiters; bound timeout and reject
  stale/duplicate conflicting attempts. Avoid per-group RPCs.
* Audit heartbeat expiry and worker-liveness settings before failure tests;
  benchmark-only long retention settings must not stand in for production
  failure detection. Keep membership freshness checks.
* Retain bounded depth-one installation initially. Two-slot overlap and
  trainer COPY_TO_HOST are separate experiments with explicit memory budgets,
  backend support and stream/lifetime qualification.
* Migrate engine installation toward the public vLLM reload/load-plan API on
  a separate branch after baseline replica correctness. First resolve public
  loaded-coverage and plan-lifetime hooks. Do not make this larger migration
  a hidden dependency of the initial fan-out benchmark or change the loader
  only on the M2N arm.

Build and deployment
--------------------

A. Recover the previous frozen stack as a historical control. Its native
   ``7a9bbf1`` library already includes earlier fan-in, prefix-offset and
   copy-coalescing changes. Later Python caching work added no new C++, but
   the complete old stack must not be described as unmodified upstream or
   Python-only.

B. Select supported upstream PrimeRL, MX, NCCL/M2N, vLLM, Torch and NIXL pins
   for the new eight-trainer topology. Check whether earlier native patches
   are already upstream or no longer required. If a fork is still necessary,
   list every delta. Freeze one native revision for the new benchmark; no
   new native kernel, private binding bridge or runtime monkey patch.

C. Build an immutable image or the existing content-addressed wheel/overlay
   artifact set, with exact source and binary hashes. Use the same dependencies,
   framework, loader and dtype policy for both transports. Separate commits:
   replica mapping; failure policy/metrics; control handoff; watchdog; prepared
   descriptors. Keep an easy rollback to each qualified candidate.

D. Provide a deployment directory with a build entry point, locked manifest,
   explicit model snapshot, R=1/2/4 configs, topology map, preflight script,
   Slurm renderer, launcher, collector and metric glossary. Document actual
   supported commands after implementation; no placeholder command is presented
   here as runnable. Configuration contains no credentials or personal paths.

E. Validate one eight-GPU functional job first using a small model, followed
   by the 24-GPU Qwen memory/geometry gate. Stage checkpoints and artifacts
   once on shared storage; no network package installation inside timed arms.
   CPU/NUMA placement and node/NIC identity are recorded at launch.

F. Submit distinct jobs of at most four hours only after authorization and
   available capacity. Use one submission owner and durable receipts; start a
   collector immediately. Poll every 30 seconds, notify only on state changes,
   and preserve raw rank logs, resolved config, source hashes and scheduler
   outcome before emitting CSVs. Never release the held historical GLM job as
   a shortcut to this new campaign.

Test gates and experiment matrix
--------------------------------

**Gate 1 — CPU/API:** R=1/2/4 topology, slice coverage, non-leading shards,
replicated weights, aliases, mixed dtypes, changed source pointers, epochs,
unsupported geometry, overlapping groups, watchdog races and abort cleanup.
Assert per-rank bytes do not grow merely because another replica is added.

**Gate 2 — GPU correctness:** at least three changing versions, both backend
initialization orders, every replica. Check immediate forwards, exact state
where deterministic, numerical tolerances fixed in advance where required,
and deliberate corruption/skipped-write controls. Before immediate-forward checks, stop new scheduling, drain existing tasks
and confirm zero unfinished engine requests. Only then temporarily resume for
the controlled probe. Keep retained-KV testing separate; a pause flag alone
does not drain old requests. Add graph-mode qualification separately
from the first eager baseline. Keep reduced MLA/GLM tests for model-specific
coverage; a Qwen success does not close the old GLM serving gap.

**Gate 3 — failures:** delayed or missing replica before admission, failure
mid-transfer and mid-install, failed finalization, lost completion response,
duplicate version, stale epoch, rank restart and source loss. No partial
version may be served or reported as successful. Measure detection, quiescence
and recovery time; distinguish clean recovery from process restart.

**Gate 4 — refit performance:** R=1/2/4, M2N and pinned native PrimeRL NIXL,
same source-version sequence and placement. Generate authentic changed versions
from fixed optimizer inputs; freeze/replay the same sequence through both arms.
This isolates transfer/update behavior without letting different rollouts
change subsequent training weights. Clearly label replay results as refit-only,
not full continual-training E2E.

For each topology, warm up three updates and collect 100 warm updates per arm.
Run balanced AB/BA orders, preferably ABBA within an allocation, with fresh
processes and identical reset policy per arm. Repeat on at least three matched
allocations when capacity permits. Use predeclared warmup/outlier policy and
retain all failures and samples. Smaller early runs are pilots, not acceptance.

**Gate 5 — real continual training:** run at least 30 measured updates after
warmup with genuine reward/advantage computation and fixed initial weights,
input source, sampling settings and staleness policy. Avoid the prior positive-
only debug signal as the acceptance workload. Record generated tokens, prompt
batches and policy-version spans; asynchronous trajectories may still diverge.
Use total fixed rollout concurrency for primary scaling, then fixed concurrency
per replica as a separately labeled load-scaling experiment.

First compare the qualified baseline against native NIXL. Then evaluate each
preparation change separately on the same topology before combining winners.
Never attribute an E2E difference to a CPU microbenchmark alone. Keep profile-
on diagnostics separate from profile-off performance runs.

Performance analysis and acceptance
-----------------------------------

Report these per update, with min/mean/median/P95/max summaries:

* Trainer rank-0 local and maximum-rank local broadcast durations, optimizer
  completion spread, source preparation, readiness and control-plane waits.
* Each replica's receiver E2E, pause acquisition, paused interval, transfer/
  install/finalization and resume. Track rank/replica spread separately.
* Fleet completion on one orchestrator clock: observation of all-trainer
  version-ready through all required replicas resumed. The current rank-0
  sender-ready marker is not an all-trainer readiness event. Keep a separate framework-entry clock that
  includes trainer readiness skew. A backend may not win by moving waits
  outside its timer or returning earlier than the common serving boundary.
* Host planning/descriptor/watchdog work, device transfer and engine copy/
  finalization with overlap shown. Native host-call duration is not wire time.
* Logical needed bytes, physically planned bytes, padding/replication and
  measured NIC bytes where available. A rough four-way BF16 weight average
  is 15.27 GB/rank, but actual manifests determine the payload. Aggregate
  replica delivery is approximately R times a model, not a guarantee about
  trainer NIC egress because collective routing can redistribute traffic.
* Incremental and peak CPU/GPU memory, pinned DRAM, native workspace, per-
  replica throughput and total serving pause. Do not report only Torch memory.

For every update compute the fleet maximum across replica completion times,
then calculate its quantiles across updates. Do not average replicas away or
call rank P95 the update P95. Do not sum independent stage medians. Use paired
per-allocation comparisons and uncertainty intervals, keeping correlated ranks
and repeated updates within their allocation blocks. Do not subtract
unsynchronized timestamps across hosts to infer optimizer skew. Use local
durations and same-host spread, or coordinator-observed arrival spread
explicitly labeled as including message delay.

The performance target is M2N fleet-ready median and P95 at or below native
NIXL for R=2 and R=4, with R=1 as the control and no correctness or memory
regression. Report both run orders; an aggregate win cannot erase an order
that loses. If variability prevents a reliable conclusion, report inconclusive
rather than selecting the fastest allocation. The prior 2.312-second GLM
result is context, not the target for this different model/topology.

Publish raw logs with nonempty archive verification, manifests, per-update
CSVs, summary CSVs and the glossary on the existing public review branch or
a dedicated results branch. Explain packed versus isolated-node placement on
every chart. Close work only after another engineer reproduces the deployment
and reviews numerical, failure and performance evidence.

Later work
----------

Independent replica activation/recovery, late consumer admission, selective
source readiness, direct destinations, two-slot overlap, CPU-prepared weights
and automatic backend selection remain separate features. They should not
change the synchronous contract halfway through this comparison.

Sources
-------

* `Official Qwen3-30B-A3B model card <https://huggingface.co/Qwen/Qwen3-30B-A3B>`_.
* `Official Qwen3-8B model card <https://huggingface.co/Qwen/Qwen3-8B>`_.
* `Preparation RFC 1072 <https://github.com/ai-dynamo/modelexpress/issues/1072>`_.
* `Existing source patches and measurements <https://github.com/ai-dynamo/modelexpress/tree/kavink/m2n-primerl-rfc1072-review/docs/reviews/rfc1072-primerl>`_.

Capacity is a November 30 snapshot. Proposed topology and memory estimates
require live validation; source review and model-file size are not GPU results.
