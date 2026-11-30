PrimeRL NCCL M2N: code and results for RFC 1072
============================================

This branch contains MX changes and historical measurements for
`RFC 1072 <https://github.com/ai-dynamo/modelexpress/issues/1072>`_. The current
product source includes reusable submission geometry, public mesh descriptors,
one diagnostic watcher per update, and support for two source shard axes with
the qualified upstream M2N runtime. No PR is open.

The `independent-replica fixture <../../../examples/rl/primerl_multireplica/README.rst>`_
provides build, launch and collection instructions. Its companion
`PrimeRL branch <https://github.com/KavinKrishnan/prime-rl/tree/feat/m2n-rollout-replicas>`_
adds explicit rollout replica topology. CPU validation passed; GPU qualification
of this new campaign is pending. The GLM figures below remain historical results,
not measurements of this branch's latest runtime.

What overlaps the RFC
---------------------

* **Submission metadata: implemented and in the measured runtime.** Group
  ordering, mesh/placement geometry and absent-side descriptors are prepared
  and reused. Current-buffer checks, streams, epochs and abort checks remain.
  Review patches 01–03 and ``snapshots/mx-measured-backend.py.txt``.
* **One watchdog per update: implemented on this branch.** The historical
  measured implementation starts a watchdog per group. The current implementation
  reuses one watcher while preserving idle behavior, diagnostics and shutdown;
  its latency impact has not yet been measured on GPU.
* **Prepared native descriptors: prototype only.** Patches 04–05 add a public
  Python ``Handle.prepare_reshard()`` facility and its MX integration. They
  passed reduced GPU state checks, but are excluded from the performance
  numbers below. Full-model and performance qualification remain outstanding.

The prototype reuses mutable descriptor structs under existing locks, binds
current pointers for each call and clears them afterward. The RFC instead
proposes fresh lightweight structs with reusable immutable backing metadata.
These designs need reconciliation before upstreaming; they are not identical.
The prototype changes no C++, Cython, transport kernel or compiled library.
Host-descriptor reuse relies on the pinned native implementation copying the
metadata before host return; tensor buffers remain held through GPU completion.

Code review entry points
-----------------------

* `Metadata and descriptor patches <patches/>`_: include the associated tests
  and documentation changes, with no dependence on an internal notes repository.
* `Measured MX backend <snapshots/mx-measured-backend.py.txt>`_: exact backend
  source used for the results, saved as text to avoid accidental execution.
* `Prototype M2N Python handle <snapshots/nccl-prototype-handle.py.txt>`_.
* `Prototype MX backend <snapshots/mx-prototype-backend.py.txt>`_.
* `Source identities and patch parents <provenance.json>`_.

Each patch targets its recorded historical parent. Intervening unrelated
commits are omitted, so this is not a sequential patch series for current main.
The first three changes have been ported into the product source on this branch;
patches 04–05 remain unapplied prototypes.
The snapshots provide review context, not a complete deployment distribution.
The full benchmark also used framework and coordinator changes identified in
``provenance.json``; its latency cannot be attributed to these cache patches alone.

Measured GLM-5 result
--------------------

288 H100 GPUs across 36 nodes; 256 trainers and one 32-GPU inference replica.
Trainer PP1, TP1, EP32, FSDP256, replicated DP1; expert weights sharded over
8 ranks. Inference PP1, TP32, EP32, DP1, BF16. Transfer dtype retains selected
FP32 routing biases. Eager execution, prefix caching disabled, optimizer CPU
offload and retained active request context.

Ten warm updates, versions 4–13. The per-update CSV also retains versions 1–3.
All numbers below are seconds.

.. list-table:: M2N only
   :header-rows: 1
   :widths: 55 20 25

   * - Metric
     - Median
     - P95
   * - Receiver E2E
     - 2.312093
     - 2.484500
   * - HTTP pause → update → resume
     - 2.312083
     - 2.484491
   * - Trainer broadcast, rank 0 local
     - 3.055656
     - 3.191882

`Per-update CSV <m2n-per-update.csv>`_ |
`Min / mean / median / P95 / max CSV <m2n-warm-summary.csv>`_

The CSVs retain M2N rows from the validated export, removing internal scheduler
and run labels. Numerical values and source/build identities are unchanged.
P95 uses linear interpolation across updates, not ranks. Cold/setup costs are
not represented by this warm summary. No native wire/install split was recorded
in this profile-off run.

Timing definitions
------------------

* ``receiver_e2e_s``: receiver update-call interval around the HTTP lifecycle.
* ``http_lifecycle_s``: pause request through completed resume. This includes
  pause acquisition; it is not solely the interval after pause has completed.
* ``http_transfer_s``: HTTP update duration, including readiness, transfer,
  installation and completion. The historical column name does not mean wire-only.
* ``trainer_broadcast_s``: trainer rank-0 local broadcast interval; includes
  synchronization, readiness and transfer/completion work, not a rank maximum.
* ``trainer_receiver_duration_gap_s``: difference between two local durations,
  not a directly observed coordination span.
* ``receiver_pre_post_http_s``: receiver E2E minus the enclosing HTTP lifecycle.
* ``http_lifecycle_other_s``: HTTP lifecycle minus pause, update and resume spans.
* ``receiver_other_s``: sum of those two residuals, calculated per update first.
* ``wait_for_sender_ready_s``: integration readiness wait, not MX internal
  discovery. Trainer step/data/compute columns include work outside refit.
* ``trainer_peak_reserved_gib``: reported trainer allocator peak, not incremental
  memory caused by M2N. Loss and gradient norm are diagnostic training outputs.

Nested metrics are not additive. Do not subtract independent medians to infer
an unmeasured stage. These results are from one completed execution order;
reverse-order confirmation was not completed before the campaign stopped.

Correctness and comparability limits
-----------------------------------

The full same-source gate matched enumerated parameters, registered buffers,
derived MLA state and held-source immutability across 14 versions. However,
it replaced the candidate with the reference installation before resuming
inference. It does not establish immediate full-model candidate serving parity.

The performance run exhibited sustained output-format drift and shorter
responses. The reference arm also exhibited the same malformed-output class
transiently; initial sampled batches differed before refit. No corruption cause
was established. These differences limit workload comparability and remain
unresolved. The numbers are measurements, not a final production acceptance.

Prepared-descriptor prototype evidence
-------------------------------------

* Fourteen focused Python tests covered changed pointers, absent endpoints,
  geometry/owner checks, cleanup, exceptions and concurrent submission.
* All 3,408 GLM geometry/role comparisons passed.
* Reduced GPU gate: four trainer and four generator GPUs, both initialization
  orders, three versions, exact state/source checks. Deliberate corruption and
  stale-value restoration were detected. This is not full serving qualification.
* CPU public-call benchmark across 1,704 tensors: generator preparation median
  43.548 ms → 15.243 ms; trainer 43.538 ms → 15.041 ms, over 21 alternating warm
  trials. The final native call was replaced by a test-local no-op. These are
  host preparation measurements, not GPU transfer or E2E savings.

The remaining work is agreement on descriptor ownership/API, full-model forward
qualification and matched performance measurements. The
prepared-descriptor prototype must not be credited for the 2.312 s result.

Current campaign
----------------

See the `two- and four-replica build and validation plan <multireplica-plan.rst>`_
for Qwen3-30B-A3B topology, memory gates, remaining technical debt and the
matched M2N/NIXL performance protocol. Implementation is now authorized and the
first executable fixture is available. It uses changing SGD versions and an
immediate public inference request after each candidate update. Immutable source
replay, AdamW memory qualification, GPU negative controls and the full performance
protocol remain acceptance gates; the pilot does not replace them.
