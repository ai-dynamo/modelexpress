PrimeRL independent-replica refit fixture
========================================

This fixture launches independent PrimeRL vLLM servers and compares MX M2N
against PrimeRL's native NIXL weight transport. It exercises real checkpoint
loading, FSDP source shards, three changing SGD versions, and an immediate
public HTTP inference request on every replica after every refit.

It is a **refit-only fixture**, not a continual-training workload or an AdamW
memory qualification. It deliberately has no concurrent generation requests.
The immediate forward happens before any reference installation or diagnostic
hash synchronization. The trainers retain the source version until every
replica finishes that request.

Supported placements
--------------------

* Smoke: one eight-GPU node, four trainers, and four rollout GPUs split as
  one TP4, two TP2, or four TP1 independent servers. Trainer EP1, internal
  inference DP1, Qwen3-0.6B BF16.
* Primary: three eight-GPU nodes, eight trainers on node 0, TP4/EP4 servers
  on nodes 1 and 2. R=1 uses node 1 GPUs 0--3. R=2 uses GPUs 0--3 on each
  rollout node. R=4 additionally uses GPUs 4--7 on each rollout node.
* Trainer memory fallback: sixteen trainers on two nodes, plus the same
  two rollout nodes. Keep the trainer count fixed across comparison arms.
* Isolated placement: one separate node per TP4 server, plus trainer nodes.

The explicit topology map is saved in ``plan.json``. It separates each
replica's local TP rank from global M2N membership rank. The launcher does
not use the RL launcher's automatic internal-DP expansion.

Build and stage prerequisites
-----------------------------

Follow `BUILD.rst <BUILD.rst>`_ to freeze the source revisions and build the
shared runtime. The public companion framework branch is
`feat/m2n-rollout-replicas <https://github.com/KavinKrishnan/prime-rl/tree/feat/m2n-rollout-replicas>`_.

Use the same complete runtime for both arms. Build the pinned PrimeRL source,
its ``prime-rl-configs`` package, MX Python client, MX server, and NCCL M2N
binding with matching CUDA major before entering a timed run. Use the exact
dependency lock and build instructions accompanying the selected stack.
This directory does not manufacture a new dependency lock from whatever
packages happen to be installed.

The runtime manifest contains these required fields::

    {
      "python": "/shared/runtime/venv/bin/python",
      "server": "/shared/runtime/bin/modelexpress-server",
      "redis": "/shared/runtime/bin/redis-server",
      "sources": {
        "primerl": {"revision": "<40-character source commit>"},
        "mx": {"revision": "<40-character source commit>"},
        "nccl_m2n": {"revision": "<40-character source commit>"}
      },
      "artifacts": [
        {"path": "/shared/runtime/bin/modelexpress-server", "sha256": "<sha256>"}
      ],
      "environment": {
        "PYTHONPATH": "/shared/runtime/primerl:/shared/runtime/mx:/shared/runtime/native",
        "LD_LIBRARY_PATH": "/shared/runtime/cuda/lib:/shared/runtime/nccl/lib"
      }
    }

This illustrates the schema; it is not a usable lock. The build owner must
include **every overlay source file and native binary** in ``artifacts``,
along with dependency/wheel hashes and source revisions. Both prepare and
each node verify these hashes. Exact immutable images may provide the base
environment, but their digest must also be recorded with the build artifacts.
Do not place credentials in the manifest. Do not install dependencies inside
the benchmark job.

Stage this entire directory, runtime, checkpoint and conversion cache on
storage visible at identical paths from every compute node. Run preparation
from the staged harness: its resolved location is embedded in the Slurm
script, and its Python files are hashed. A submit-host-only home directory
is insufficient. A model snapshot name and config hash are recorded;
separately retain checkpoint shard checksums in the build/deployment manifest.
The output directory and conversion cache must be writable from compute nodes;
the runtime, harness and checkpoint only need read access. A mount writable on
the submission host may be read-only on compute nodes. Put the batch log on a
known writable shared mount so an early launch failure remains visible.

Prepare and launch
------------------

Set ``RUNTIME``, ``MODEL``, ``MODEL_SNAPSHOT``, ``CONVERSION_DIR``, ``OUT`` and
``SLURM_ACCOUNT`` to the staged local deployment. From the staged harness::

    python campaign.py prepare --runtime "$RUNTIME" --model "$MODEL" \
      --model-snapshot "$MODEL_SNAPSHOT" --conversion-dir "$CONVERSION_DIR" \
      --output "$OUT/m2n-r2" --account "$SLURM_ACCOUNT" \
      --replicas 2 --smoke --transport nccl_m2n --verify

    python campaign.py prepare --runtime "$RUNTIME" --model "$MODEL" \
      --model-snapshot "$MODEL_SNAPSHOT" --conversion-dir "$CONVERSION_DIR" \
      --output "$OUT/nixl-r2" --account "$SLURM_ACCOUNT" \
      --replicas 2 --smoke --transport nixl --verify

Inspect each ``plan.json`` and generated ``job.sbatch`` before the designated
submission owner calls ``sbatch``. The preparation command does not submit
anything. Each arm requires a new output directory and fresh processes.
For the smoke, run both initialization orders and R=2 and R=4 before moving
to Qwen3-30B-A3B. Remove ``--smoke`` for the primary placement; use
``--trainers 16`` or ``--isolated`` only as separately declared campaigns.

Jobs request exclusive H100 nodes, have a four-hour limit, and use
``srun --kill-on-bad-exit=1`` with an additional process deadline. The generated
job uses its shared output directory as its working directory. Cleanup targets
only process groups spawned by this launcher. It never kills
unrelated cluster processes or releases historical queued jobs. Coordinator
Redis state belongs to the current arm; no existing Redis instance is flushed.

The current fixture performs SGD updates with fixed inputs. ``--verify``
records every trainer's local source checksum before the transfer, outside
the timed interval. The collector requires identical source sequences in
both arms and at least three distinct source versions. The immediate public
request checks emitted tokens and their log probabilities, with a declared
absolute tolerance. This is not an all-logit or complete installed-state proof.
The two arms repeat SGD independently; MoE or GPU nondeterminism can therefore
produce different sources. The checksum gate rejects that case. This is a
pilot fixture, not yet the campaign's immutable frozen-version replay source.

Collect and inspect
-------------------

After both jobs complete::

    python collect.py "$OUT/m2n-r2" "$OUT/nixl-r2" --output "$OUT/comparison-r2"

The collector rejects failed/incomplete arms, changed source versions between
arms, missing replicas, differing generated tokens and out-of-tolerance sampled
log probabilities. CPU tests include altered source, missing-replica and stale
forward fixtures. **Those tests are not a GPU skipped-install negative control**;
that control remains a separate gate before performance acceptance.

``receiver.json`` contains each immediate oracle and the existing PrimeRL
admin timing fields. ``trainer-<rank>.json`` contains local publication timing,
source checksum and Torch allocation peaks. Raw server, trainer, coordinator,
receiver and Slurm logs remain in the arm directory. ``node-<rank>.json``
records CPU affinity and GPU inventory. Native allocations, pinned host memory,
NIC counters, and independent-replica latency spans need separate profilers;
the Torch figures must not be presented as total process memory.

The CSV summaries compute min, median, mean, P95 and max across updates.
Repeated fleet metrics in per-replica rows are counted once per update.
Three-update verification runs are pilots; their quantiles are not performance
acceptance results. Run the campaign's predeclared warmup/count/order policy
only after the correctness and memory gates are complete.

Metric glossary
---------------

``fleet_ready_s``
    One receiver-clock interval from observing the all-trainer-ready marker
    to return from the complete receiver update. Trainers create the marker
    only after a trainer barrier. It includes the common refit handshake and
    transfer lifecycle, but excludes earlier optimizer readiness skew and the
    diagnostic forward request. This is not full framework E2E.

``pause_through_resume_s``
    PrimeRL AdminPlane's wall-clock interval covering pause, update and resume
    of all required engines. It excludes receiver work before that lifecycle.
    M2N pauses before acknowledging the trainer; native NIXL acknowledges and
    waits for trainer readiness before pausing. This span therefore includes
    different readiness work in the two integrations. Use ``fleet_ready_s``
    as the primary comparable refit interval in this fixture.

``trainer_max_local_s``
    Maximum local ``WeightSender.broadcast`` duration among trainers in one
    update. It starts after this fixture's explicit readiness barrier. It
    therefore differs from unmodified training-loop broadcast timing.

``replica_pause_s``, ``replica_transfer_s``, ``replica_resume_s``
    Existing PrimeRL per-server HTTP spans. Transfer includes installation
    and transport/control work; it is not isolated device wire time. Their
    individual medians must not be added to reconstruct an E2E median.

``warm``
    Whether the update index is at least the configured ``warmup`` count.
    Failures and pilot observations are never silently discarded as outliers.

Local checks
------------

The topology and collector tests require only the Python standard library::

    python -m unittest -v test_campaign
    python -m compileall -q .

Validate the actual selected PrimeRL config constructors and import origins
before GPU submission. Passing these CPU checks does not prove the new
multi-replica transport path is correct on GPU.

Four-GPU Kubernetes nodes
-------------------------

Use ``prepare --scheduler kubernetes --gpus-per-node 4 --hosts ...`` with
ordered pod DNS names. The smoke placement uses two nodes: four trainers on
node zero and independent replicas on node one. Larger placements use complete
four-GPU nodes for trainers and one node per TP4 replica. Each node process
receives ``--node-rank`` and ``--run-id`` explicitly; Slurm remains the default.

``kubernetes.py`` renders a headless service and one pod per topology node.
Provide an image digest, dedicated campaign directory under ``/shared``, a
shared output PVC, and a read-only model PVC. Create ``runtime`` and the exact per-arm output and conversion
subdirectories before submitting; Kubernetes subPath mounts require them. The runtime contains the
committed sources at ``runtime/source/mx``. Runtime and models mount read-only;
each arm's output and conversion directory have separate writable mounts. Pods request four
GPUs and one RDMA rail, require distinct physical nodes, and expire after the
configured run timeout plus scheduling allowance. The renderer targets the
GB200 ``customer-gpu-o7v`` pool without other tenants' reservation tolerations.

Render manifests before creating resources. Always pass an explicit context to
``kubectl``. Use a fresh run ID and output directory for every arm; record actual
pod image IDs and node assignments. The external supervisor must collect all
pod exit codes, write ``execution.json`` with ``status=COMPLETED`` only after
all nodes succeed, and delete only resources created for that run. A peer
failure marker aborts the other node supervisors and terminates their process
groups. CPU tests validate placement and deployment contracts; GPU transfer and
correctness gates remain mandatory before reporting performance.

For a diagnostic run, set ``MX_REFIT_TRACEBACK_SECONDS=60`` in the frozen
runtime environment to emit periodic trainer and receiver Python stacks
in separate per-rank files.
The default disables this diagnostic. Retain this setting in paired runs.

A private checkpoint staged on the output PVC must use the same PVC name for
``--model-pvc`` and ``--shared-pvc``, plus ``--model-subpath`` pointing below
``<campaign>/models/`` or ``<campaign>/runs/models/``. The checkpoint directory
is mounted at ``/models-cache`` read-only from the single shared volume; set
the plan's model path accordingly. Do not declare the same PVC again as a
read-only volume source: that can make the output mount read-only too.

The collector checks cross-transport consistency, not independent installation
correctness. Both senders can share a bug. Before accepting timings, compare
every version with an ordinary checkpoint load, run immediate inference before
diagnostic synchronization, and exercise corruption and failed-replica controls.
Candidate source materialization must be included in a declared complete-update
timer; the receiver's fleet-ready interval alone is not that timer.
