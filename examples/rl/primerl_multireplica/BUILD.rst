Build and freeze the pilot runtime
=================================

Use Linux x86-64, Python 3.12 and CUDA 13 for this campaign. Build outside the
Slurm allocation, then place the runtime, harness and checkpoint on storage
available at identical paths on every node. No dependency installation runs
inside a timed job.
Runtime storage may be read-only on compute nodes. Keep run outputs and the
model conversion cache on a separate shared path with verified compute-node
write access; do not assume the build directory is a suitable output directory.

Sources and dependencies
------------------------

Clone MX at ``kavink/m2n-primerl-rfc1072-review`` and PrimeRL at
``feat/m2n-rollout-replicas`` from the linked companion repository in README.rst.
Record and check out exact commit hashes before building. Initialize PrimeRL's
dependency submodules with ``git submodule update --init --recursive``. A clone
using HTTPS may need equivalent HTTPS submodule URLs if SSH is unavailable.

The qualified pilot dependency environment has these packages:

* Python 3.12, Torch 2.13.0+cu130, vLLM 0.32.0.
* nccl4py 0.6.0, NVIDIA NCCL 2.30.7, nixl-cu13 0.10.1.
* The remaining dependencies from the companion PrimeRL ``uv.lock``.
* The M2N-only CUDA 13 overlay described in
  `native-overlay.rst <../../../docs/reviews/rfc1072-primerl/native-overlay.rst>`_.

The build below reuses an existing pinned dependency environment and does not
claim to qualify a fresh dependency bootstrap. For a new deployment, create a
Python 3.12 environment from the companion lock with the GPU and M2N extras,
then verify the package versions above before proceeding. Preserve its lock,
dependency inventory and immutable image digest, when an image is used. Do not
silently replace an unavailable version with a newer release.

The native overlay assembler verifies that a retained binary's source is
identical to the selected upstream M2N implementation. It does not compile new
C++ or modify a transport kernel. The package version alone is insufficient:
M2N ABI 2 also exists in older components without two-axis source sharding.
The manifest records both the native binary's original source and the current
Python facade revision, with file hashes. The initial pilot does not apply the
optional prepared-native-descriptor prototype.

Do not export ``NCCL_COMM_BLOCKING`` globally. MX creates its nonblocking
bootstrap and blocking data-plane communicators with explicit NCCL configs.
A global override also affects Torch and vLLM; forcing nonblocking mode can
fail the trainer's first barrier before any refit starts. The launcher removes
an inherited override and rejects it in the runtime manifest.

vLLM also compiles its own kernels during engine initialization. Install
``ninja`` in the pinned Python environment and provide a compatible system
C++ compiler and CUDA toolkit. The launcher puts that environment's ``bin``
and ``CUDA_HOME/bin`` first on ``PATH``. It checks ``ninja``, ``c++`` and
``nvcc`` on each compute node before starting workers and records their paths,
versions and executable hashes in ``node-<rank>.json``. These are vLLM's
existing runtime build tools, not additional MX native code. JIT cache output
uses node-local writable storage.

Build
-----

Set the following deployment paths locally; do not commit credentials or
machine-specific paths into this directory::

    export MX_CHECKOUT=/path/to/modelexpress
    export PRIMERL_CHECKOUT=/path/to/prime-rl
    export UV=/path/to/uv
    export PYTHON=/shared/dependencies/bin/python
    export NATIVE_ARTIFACT=/shared/native-m2n-overlay
    export REDIS=/path/to/redis-server
    export CUDA_TOOLKIT=/shared/cuda-13.0
    export BUILD=/shared/campaign/build-unique-id
    export RUNTIME_LIBS=/shared/cuda/compat:/shared/dependencies/lib/python3.12/site-packages/nvidia/cu13/lib:/shared/dependencies/lib/python3.12/site-packages/nvidia/nccl/lib

Put Rust, Cargo and protoc on ``PATH``. Cargo downloads follow ``Cargo.lock``;
``CARGO_TARGET_DIR`` may point to a retained build cache. Run::

    "$UV" run --no-project --python "$PYTHON" python \
      "$MX_CHECKOUT/examples/rl/primerl_multireplica/build.py" \
      --mx-checkout "$MX_CHECKOUT" --primerl-checkout "$PRIMERL_CHECKOUT" \
      --uv "$UV" --python "$PYTHON" --native-artifact "$NATIVE_ARTIFACT" \
      --redis "$REDIS" --library-path "$RUNTIME_LIBS" --cuda-home "$CUDA_TOOLKIT" \
      --output "$BUILD"

Use a new output directory each time. Tracked source changes must be committed.
``--dependency-checkout`` may name another PrimeRL checkout with initialized
submodules; every dependency must match the selected PrimeRL commit's gitlink.
The builder archives committed sources, builds wheels for MX, PrimeRL, its
config package and its three editable Python dependencies, and builds the MX
server with ``cargo build --locked --release``. It does not modify the base
Python environment. Wheels and the attested native overlay form a shared
``PYTHONPATH``; their files, executables and dependency inventory are hashed in
``runtime.json``. The base environment itself is not copied or fully hashed.

Inspect ``wheel-build.log``, ``server-build.log``, ``dependencies.json`` and
``runtime.json``. Run CPU tests from README.rst and check import origins using
the manifest's environment before submission. The five former editable
packages must resolve inside ``$BUILD/runtime``. CUDA native components must
resolve inside the attested overlay or declared shared dependency environment.

Copy this harness directory to shared storage, retain checkpoint shard
checksums, and use ``$BUILD/runtime.json`` with ``campaign.py prepare``. Never
edit staged code after preparation: each generated plan pins the harness and
runtime hashes. A changed source requires a new build and a new plan.

Acceptance
----------

Build completion proves that artifacts were assembled and checksummed. It does
not establish GPU compatibility, immediate serving correctness or performance.
Run the small R2/R4 gates in both transport orders first. Full-model performance
is publishable only after the campaign's remaining correctness and memory gates.
