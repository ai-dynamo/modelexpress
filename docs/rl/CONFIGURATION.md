<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RL configuration reference

This page covers settings registered by the optional RL package. Shared ModelExpress client settings remain in [base configuration](../CONFIGURATION.md); S3 transfer settings shared with normal client operations remain in the [Python client README](../../modelexpress_client/python/README.md#canonical-s3-transfer-tuning). RL variables are read by `modelexpress_rl` APIs and registered in the source package `modelexpress_rl/envs.py`.

## RL environment settings

RL-specific settings are registered in `modelexpress_rl/envs.py` and imported through the installed `modelexpress_rl` namespace. See [base configuration](../CONFIGURATION.md) for shared settings.

| Variable | Default | Description |
|----------|---------|-------------|
| `MX_LOAD_STRATEGY_CHAIN` | `INFERENCE` | Select the engine-neutral initial-load policy. With `RL`, a configured desired UID permits only desired-version P2P and object-storage replay; without one, loading falls back through `MX_MODEL_URI` and then the engine default. With `RL` and a configured desired UID, a vLLM speculative draft loaded through ModelExpress must copy the desired version from a generator that publishes the draft with its target. Otherwise, loading fails: object-storage replay contains only the target. For separate-checkpoint draft P2P, set `MX_ENABLE_SEPARATE_DRAFT_P2P=1` on all replicas. Speculative drafts loaded through ModelExpress are rejected when `pipeline_parallel_size` is greater than 1. |
| `MX_REFIT_DESIRED_VERSION_UID` | (unset) | Exact version required when `MX_LOAD_STRATEGY_CHAIN=RL`; startup fails rather than using a version-agnostic fallback when neither P2P nor object storage can load it |
| `MX_GENERATOR_SOURCE_ORDER` | Auto-detected | Ordered RL weight sources. Desired-version cold start defaults to `GENERATOR,OBJECT_STORAGE`; `OBJECT_STORAGE` disables P2P for both cold start and active refit. `TRAINER` applies only to active refit and is rejected for desired-version cold start. |
| `MX_MAX_REPLAY_CHAIN_LENGTH` | `64` | Positive cold-start object-storage replay limit, including the full checkpoint root; align with the running engine's `max_replay_chain_length` when accepting longer chains |
| `MX_REFIT_CHECKPOINT_DIR` | (unset) | Host-local cache for RL full checkpoints, deltas, and materialized checkpoints from S3 or Azure; the object-storage startup strategy skips when it is unset |
| `MX_REFIT_CHECKPOINT_MAX_SIZE_GB` | `2000` | Positive decimal GB cache quota used by default in vLLM weight-transfer initialization. An explicit `refit_checkpoint_max_size_gb`, including `null`, overrides this setting. |
| `MX_REFIT_METADATA_PORT` | `7555` | Base NIXL metadata-listener port for RL generator refit; each rank adds its local device ID. Kept separate from `MX_METADATA_PORT`, which may remain owned by the boot-time loader |
| `MX_RESHARD_MAX_SEGMENTS_PER_COPY` | `64` | Maximum exact descriptors for one no-gather refit copy before a compatible dim-0-sharded source is pulled once into contiguous staging and sliced locally |
| `MX_REFIT_STAGE_RECORD` | `1` | Emit one `refit-stage-v2` JSON record per refit, giving a benchmark harness the per-stage timings without parsing logs. Set to `0` to silence it |
| `MX_REFIT_PACK_MODULES` | `1` | Legacy setting with no effect on ordered source replay. Trainer transfers batch consecutive captured writes up to the staging limit |
| `MX_RESHARD_MIN_GBPS` | `0` | Per-rank floor in Gbps. Below it, the refit emits a `refit-slow-throughput-v1` JSON warning naming the rate, the bound and the shortfall. Applies to staged trainer transfers and generator-peer pulls. Warns rather than aborting a correct transfer, so enforcement belongs in a CI gate reading the record rather than in a running job. `0` disables it. Worth setting for any throughput run — a 20x collapse has been observed with byte counts exact, descriptor counts exact, coverage 100%, fallback 0 and no error anywhere, and without a lower bound there is nothing in the telemetry that dissents. When choosing a value, note that it is compared per rank against the rate one receiver sees *while its siblings are also receiving*, which is well below the rate a single receiver reaches alone; sizing it against the solo number puts the floor above the healthy concurrent rate and it will fire on good runs. Aim between the two — roughly the geometric mean of the collapsed rate and the healthy concurrent rate leaves both verdicts off a tight margin |
| `MX_RESHARD_PUBLISH_DIGEST` | `0` | Have each trainer publish a position-sensitive digest of every shard it advertises, so a receiver can later confirm it installed the bytes the publisher held. Off by default: the reduction costs a pass over every published tensor, which is large next to a ~1.5 s wire, so turn it on when qualifying a build rather than when measuring throughput |
| `MX_MODEL_NAME_OVERRIDE` | (unset) | Override vLLM's MX model identity without changing its model-loading path. Set before worker startup and use the same name for RL trainers and WeightVersions. Unset or empty preserves vLLM's configured model path/ID, including rewritten S3 cache paths. |
| `MX_REFIT_DELTA_BUCKET_BYTES` | `536870912` (512 MiB) | Optional framework integration override for canonical delta tensor-bucket size; native framework bucket settings take precedence. |
| `MX_REFIT_DELTA_WORKERS` | `min(32, CPU count)` | CPU worker pool for XOR delta computation and application. |
| `MX_S3_DOWNLOAD_BACKEND` | `transfer_manager` | Canonical S3 artifact downloader: `transfer_manager` or opt-in `preallocated`. See [transfer tuning](../../modelexpress_client/python/README.md#canonical-s3-transfer-tuning) for compatibility and memory requirements. |
| `MX_REFIT_DOWNLOAD_WORKERS` | `MX_S3_DOWNLOAD_WORKERS`, then `16` | Concurrent shard downloads for S3 and Azure; also sets the per-client S3 data GET concurrency for either backend. |
| `MX_S3_DOWNLOAD_WORKERS` | `16` | Legacy fallback when `MX_REFIT_DOWNLOAD_WORKERS` is unset. |
| `MX_REFIT_UPLOAD_WORKERS` | `MX_S3_UPLOAD_WORKERS`, then `8` | Concurrent full-checkpoint shard uploads for S3 and Azure. S3 multipart concurrency still uses `MX_S3_UPLOAD_WORKERS`. |
| `MX_REFIT_CHECKSUM_FORMAT` | `adler32` | Checksum format written by canonical S3 and Azure trainers. |
| `MX_REFIT_FULL_CHECKPOINT_BATCH_BYTES` | `4294967296` (4 GiB) | Maximum tensor bytes grouped into one full-checkpoint safetensors object; oversized tensors occupy a separate object. |
| `MX_REFIT_DELTA_SURGICAL` | `false` | Experimental vLLM delta install: reload only the destination modules touched by the delta chain instead of the whole prepared checkpoint. Falls back to a full reload when lineage or the live version is unknown, or when a fed module is incomplete. See the [S3 delta refit guide](S3_DELTA_WEIGHT_REFIT.md). |
| `MX_REFIT_DEBUG_VALIDATE_PLAN` | `0` | Recheck cached whole-model and owning-module transfer coverage. |
| `MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT` | `0` | Validate that the generator layout has not changed. |
| `MX_REFIT_PREFETCH_REPLICA_METADATA` | `0` | Fetch stable metadata for all replicas in needed logical-shard groups on first preparation. |
| `MX_REFIT_DEBUG_VALIDATE_REPLICAS` | `0` | Check that replicas in each logical-shard group have equivalent canonical coverage. |
| `MX_REFIT_FULL_STREAMING` | `false` | Experimental vLLM full-HF refit: use ModelStreamer once and tee tensors to a bounded background disk writer. Requires distributed ModelStreamer for TP greater than one. Requires `runai-model-streamer>=0.17.0`. Checksummed artifacts and delta replay retain canonical preparation. For S3-compatible storage, set matching `AWS_ENDPOINT_URL` and `AWS_DEFAULT_REGION` in every generator's engine container. For path-style endpoints, also set `RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0`. The `object_storage_endpoint_url` and `object_storage_region_name` settings apply to the index reader. See [Experimental streamed full refit](ARCHITECTURE.md#experimental-streamed-full-refit). |
| `MX_REFIT_STREAM_WINDOW_LAYERS` | `2` | Decoder layers per ranged ModelStreamer request during streamed full refit. Bounds GPU memory held by partially loaded layers; `0` streams the whole checkpoint in one request. |
| `MX_REFIT_STAGE_PROCESS` | `true` | Run the generator client's staging step in a child process of the engine process, one per rank. Applies only when object storage is the client's only source; other source orders stage in the engine process. The client itself stages a streamed full checkpoint (`MX_REFIT_FULL_STREAMING`). Set `false`, or `stage_process: false` in the generator configuration, to stage in the engine process. |

The selected download worker count must be a positive integer. An invalid
`MX_REFIT_DOWNLOAD_WORKERS` value fails validation without falling back.
`MX_REFIT_UPLOAD_WORKERS` also requires a positive integer and does not fall back
when explicitly set to an invalid value.
`MX_S3_MAX_POOL_CONNECTIONS` separately controls the Botocore HTTP connection pool.
Azure's per-blob concurrency and connection pool remain controlled by
`MX_AZURE_DOWNLOAD_CONCURRENCY` and `MX_AZURE_MAX_POOL_CONNECTIONS`.

## Collective Refit (NCCL M2N) Environment Variables

Client-side policy for the NCCL M2N collective refit path
(`modelexpress_rl.collective`), which is a sibling of the NIXL pull path
rather than a mode of it. Every value is validated when it is read: a
non-numeric, zero or negative setting raises rather than falling back to the
default, so a typo fails loudly at startup instead of silently restoring
stock behavior. Design: [NCCL_M2N_REFIT.md](../NCCL_M2N_REFIT.md).

| Variable | Default | Description |
|----------|---------|-------------|
| `MX_NCCL_REFIT_GROUP_TIMEOUT_S` | `600.0` | Deadline for group formation, from join until the group reports `READY` with every participant admitted. |
| `MX_NCCL_REFIT_POLL_INTERVAL_S` | `0.25` | Backoff floor for `GetCollectiveGroup` polling while waiting for formation and for lane bootstrap ids to be published. |
| `MX_NCCL_REFIT_COMM_INIT_TIMEOUT_S` | `300.0` | Deadline for bringing up one lane's NCCL communicator once its bootstrap id is published. Communicators are created non-blocking, and this bounds the poll to `ncclSuccess`. Setting `NCCL_COMM_BLOCKING` to anything other than `0` is rejected at startup, because blocking initialization would defeat this deadline. |
| `MX_NCCL_REFIT_TRANSFER_TIMEOUT_S` | `600.0` | Deadline for the reshard itself, armed per weight version and checked between submissions, not inside them. A native `nccl.m2n.reshard` call, or the `nccl.m2n.group()` exit that issues a grouped submission (its group end), that blocks the host cannot be interrupted by it: the deadline cannot fire while it blocks, and the client only logs that the call is still blocking. The launcher must therefore bound each trainer and generator process with its own process-level timeout (the reference `examples/rl/m2n_collective_refit/run_e2e.sh` does so only when `PROC_TIMEOUT_S` is set; see [NCCL_M2N_REFIT.md](../NCCL_M2N_REFIT.md) section 8.2). `READY` only means the group formed, so this bounds what happens after it; on expiry the client aborts its lanes, because peers that disagree about which collectives completed cannot be recovered on the same communicator. The abort is local: the group epoch moves when that failure is reported against the operation `start_weight_update` bound (every round call reports on failure, best effort), or when membership changes. Until then the group stays at its epoch and a re-join cannot bootstrap fresh communicators. |
| `MX_NCCL_REFIT_ABORT_TIMEOUT_S` | `10.0` | Shared budget for aborting every lane of a group, data and control communicators included. An overrun raises `CommunicatorWedgedError`, and a wedged abort can only be recovered by exiting the process (see [NCCL_M2N_REFIT.md](../NCCL_M2N_REFIT.md) section 8.2). |
| `MX_NCCL_REFIT_NUM_STREAMS` | `2` | Size of the CUDA stream pool an integration builds when it does not pass its own `streams`. `RefitClientTrainer` and `RefitClientGenerator` do not read it: they use the `streams` the caller passes, or the current stream. |
| `MX_NCCL_REFIT_BLOCKING_DATA_PLANE` | `1` | On by default; set `0` to run data traffic on the non-blocking communicator instead. When on, each lane is still initialized as a non-blocking communicator, bounded by `MX_NCCL_REFIT_COMM_INIT_TIMEOUT_S`, and the reshard and broadcast traffic then runs on a blocking communicator split off it, also under that deadline. On the M2N NVLink path a non-blocking communicator costs roughly 0.4 ms of host time per reshard call, so this cuts a single-node refit of a few hundred parameters several-fold; over the network the per-call cost is already small and this changes little. Abort tears down both communicators. With it off, a rank whose peer dies in the middle of a refit can block past `MX_NCCL_REFIT_TRANSFER_TIMEOUT_S` instead of raising. Read once per client and part of the plan digest, so a cohort that disagrees on it stays `FORMING`. |
| `MX_NCCL_REFIT_GROUPED_SUBMISSION` | `0` | Opt in to recording each layer group as one `nccl.m2n.group()` instead of one `nccl.m2n.reshard` call per entry. Requires GIN: nccl-extensions 0.1.0 fails a group of two or more reshards at group end on every rank without it. Read once per client and part of the plan digest, so a cohort that disagrees on it stays `FORMING`. |
| `MX_NCCL_REFIT_PIPELINE_DEPTH` | `2` | How many layer groups `RefitClientGenerator.update_weights` keeps in flight before installing the oldest. At 2, group N is installed while group N+1 is on the wire; every group is installed before `finish_weight_update` returns. `1` installs each group before `update_weights` returns. Each extra level keeps one more group's outstanding receive buffers alive (at most `MX_NCCL_REFIT_RECEIVE_WINDOW_BYTES` of `pre` scratch per group on the default per-call path). |
| `MX_NCCL_REFIT_RECEIVE_WINDOW_BYTES` | `1073741824` | Generator-side bound on the `pre` scratch receive buffers one layer group keeps alive on the per-call path. Calls are closed into windows of half this size; once two are closed, the older is waited on (its lane events) and dropped, so a group holding the whole bulk does not keep all of its scratch at once. Peak scratch per group is about this budget plus two calls. `0` keeps every buffer until the group is waited on. Ignored with `MX_NCCL_REFIT_GROUPED_SUBMISSION=1`, where nothing is issued before the group closes. |
| `MX_NCCL_REFIT_SEND_WINDOW_BYTES` | `1073741824` | Trainer-side counterpart of `MX_NCCL_REFIT_RECEIVE_WINDOW_BYTES`: bounds the `pre` scratch one layer group keeps alive while it is sent, for example grouped experts stacked into a fresh buffer per call. Without it every such buffer stays allocated until the finish-time drain, so an integration that empties the allocator cache between rounds allocates and frees the whole set each round. `0` keeps every buffer until the drain. Ignored with `MX_NCCL_REFIT_GROUPED_SUBMISSION=1`. |
| `MX_NCCL_REFIT_REGISTRATION_TTL_S` | `3 x MX_HEARTBEAT_INTERVAL_SECS`, so `90` | How long a participant's registration stays alive without a heartbeat. Derived from `MX_HEARTBEAT_INTERVAL_SECS` (default `30`), so raising the heartbeat interval raises this with it. |

## Generator refit connection settings

vLLM's `init_info` and SGLang's `--modelexpress-config` select the checkpoint
reader with `object_storage_type`: `S3` or `AZURE`. SGLang defaults to `S3` when
the field is omitted. For S3, `object_storage_endpoint_url` and
`object_storage_region_name` map to the SDK's
`ObjectStorageGeneratorConfig.endpoint_url` and `.region_name`. Omit the endpoint
to use the S3 default. Miles uses `object_storage_uri_prefix` for trainer
publication. See the [backend setup examples](S3_DELTA_WEIGHT_REFIT.md).

Azure reads and trainer writes require the Python `azure` extra and `az://container/blob`
sources. Authentication uses `AZURE_STORAGE_CONNECTION_STRING` first. Otherwise,
set `AZURE_STORAGE_ACCOUNT_URL` or `AZURE_STORAGE_ACCOUNT_NAME` and use
`DefaultAzureCredential`, including managed identity or AKS workload identity.
Azure rejects `object_storage_endpoint_url` and `object_storage_region_name`.
The server accepts Azure publications, and generators support full checkpoints
and XOR delta replay during live updates and exact desired-version startup.
For trainer publication, set `ObjectStorageConfig.storage_type=ObjectStorageType.AZURE`
and an `az://container/prefix` in `uri_prefix`. Keep `WRITE_TO_STORAGE` and
`XOR_DELTA` in the trainer configuration; individual registered versions can be
full checkpoints or XOR deltas. The SDK rejects S3 `endpoint_url` and `region_name`
fields for Azure. The orchestrator marks a version `READY` only after all trainer
ranks complete publication. See the shared retry limits in the
[trainer publication lifecycle](ARCHITECTURE.md).

Upgrade every serving ModelExpress server replica before publishing Azure
versions. Older replicas read only the S3 mirror and cannot consume Azure sources.
Existing records without a provider remain S3. This change does not repair
Azure records that were stored with the wrong provider.

Exact-version startup selects the reader from the registered version's storage
provider. The server permits S3 and Azure versions within the same run, including
delta-base relationships across providers. Generators cannot replay these mixed
chains: all versions in one replay chain must use the same provider, S3 or Azure.
Set `MX_REFIT_CHECKPOINT_DIR` for local reconstruction. The generator verifies
cached artifacts before reuse and downloads missing or damaged artifacts before
engine loading. Only successful loading on all ranks permits activation.

The startup strategy name in telemetry is now `desired_version_object_storage`
(previously `desired_version_s3`). Its collective phase labels now use the
`object_storage_` prefix. Use the same client build on all ranks; mixed old and
new labels cause a startup phase disagreement.

### SGLang trainer refit

The `TRAINER` path requires CUDA rollout weights and an SGLang build with
the hook registry and `ModelRunner.init_weight_updater`. XPU rollout ranks
are unsupported.

Set `MX_TRANSFER_TIMEOUT` (default 900 seconds) on trainer and rollout workers
to bound each wait for a bucket, including the first pack, and for reader
acknowledgements. `rpc_timeout_seconds` applies to control-plane calls.

#### Optional SGLang peer pulls

Keep `weight_source=TRAINER` in the SGLang config. Without an explicit
`MX_GENERATOR_SOURCE_ORDER`, only the trainer supplies weights. To use peers,
set the existing environment variable per engine before startup.

| Engine | `MX_GENERATOR_SOURCE_ORDER` | Behavior |
|---|---|---|
| Seed | `TRAINER,GENERATOR` | Try trainer shards first, then a compatible peer. Publish the installed version. |
| Follower | `GENERATOR` | Pull the requested version from a peer and publish it for other followers. |

Use a paired SGLang build that delegates weight restoration to MX. Both
target runners must have non-overlapping CUDA weights and the same
quantization, backend, and installed tensor layout, including scale shapes,
strides, dtypes and swizzled buffers.
For example, use Qwen3.6-35B-A3B-FP8 with the same MoE backend, model path
and parallel layout on both engines. The trainer can supply newly packed FP8
weights to the seed. A follower copies the seed’s installed weights and scales
without quantizing them again. MX checks layout compatibility at runtime.
Each backend must expose all weight-dependent state as parameters or
supported derived buffers, or refresh it locally. Validate each backend
against a reference before serving.

Set `MX_P2P_METADATA=1` and a reachable `MX_WORKER_HOST` on each rollout worker. Reserve `MX_METADATA_PORT` and `MX_WORKER_GRPC_PORT`
plus the local GPU ordinal for each worker. Use separate port ranges for
co-located processes. A peer-enabled rank registers the live parameters with
a dedicated NIXL agent in addition to any trainer receiver.

The orchestrator must assign trainer slots only to seeds. Wait for every
seed rank to complete its update, release the trainer publications, then
request the same version on followers. Keep the logical version READY until
all followers finish. Do not update the last seed for a version while new
followers still need it. This sequence requires orchestration outside MX.
The standard Miles launch below still assigns all engines to the trainer.

#### Launch with Miles

Set `MX_SERVER_ADDRESS` on trainer and rollout workers. Set `MX_WORKER_HOST`
on each trainer to an address the rollout workers can reach. Add these flags
to the Miles launch command.

```bash
--update-weight-transfer-mode modelexpress \
--modelexpress-config '{"type":"nixl"}' \
--sglang-enable-engine-info-bootstrap
```

Miles sets SGLang's `weight_source` to `TRAINER`, uses the run UUID as the
model name, and takes the RPC timeout from `--update-weight-engine-request-timeout`.
Leave `--sglang-modelexpress-config` unset. The bootstrap server supplies
rank layout information. MX registers the GPU parameters for NIXL reads,
so this path does not need SGLang's native P2P seed flags.

Use one independent data-parallel replica and one pipeline stage per engine.
Attention DP partitions the TP ranks within that replica. It requires an
SGLang build that collects replies from every attention-DP leader for the
ModelExpress endpoint, including when local control broadcast is enabled.

A frozen speculative draft keeps its startup weights. Training the draft
alongside the target is unsupported.

Separate engines with matching rank layouts can share a packed group. For block
quantization, choose a parallel layout that keeps each shard aligned with
the checkpoint's quantization blocks. Enable `--check-weight-transfer-checksum`
in Miles or set `MX_RESHARD_PUBLISH_DIGEST` on the trainer to verify each
bucket before acknowledgement.

#### Implement a buffered trainer source

Miles provides this integration. For another trainer, pass
`ModelExpressTrainerClient.Config(..., buffered_slots=True)` to
`ModelExpressTrainerClient.initialize(config)`. Keep the default staging mode
(`IN_PLACE`) and payload format (`FULL_TENSOR`). Pass a `BufferedTensorSource`
to `bind_tensors(source)` with these members.

- `buffers` holds stable, contiguous, pinned CPU byte buffers.
- `readers` is a frozen set of `(endpoint, rank, role)` tuples. Use `None`
  for a single engine or each engine's `dist_init_addr` for multiple engines.
  The role is `target` or `draft`.
- `subscribe(*, on_bucket, on_finish)` stores the callbacks for this version.
  Start producing groups after subscription returns. Call
  `on_bucket(readers, pack)` serially. The callback waits for a free slot
  and calls `pack(slot)` synchronously. Return named views into the slot
  matching the destination parameter shapes, strides and dtypes, including
  any quantization scales. Propagate packing errors and call `on_finish()`
  once when production ends, even on failure.

See [SGLang refit integration](ARCHITECTURE.md#sglang-refit-integration)
for mesh setup, publication, installation and release.

### Runnable Azure refit example

[`examples/rl/dynamo_vllm_azure_refit`](../../examples/rl/dynamo_vllm_azure_refit)
runs the trainer, Redis-backed ModelExpress server, and one Dynamo/vLLM generator
with Azurite. It publishes a full checkpoint and two XOR deltas, applies each
version, then replaces the generator. The replacement must restore the final
version from Blob storage. The default `SCENARIO=blob` disables peer loading and
requests one GPU and zero RDMA devices.

Set `SCENARIO=p2p` to use two generators with RDMA. For each version, one generator
loads from Azure and the other receives weights through generator P2P. The script
then replaces one generator and requires recovery from the surviving peer. It
rejects a run that falls back to Blob storage during peer recovery. This scenario
requires two available GPUs and an `rdma/ib` resource for each generator.

The publisher also reconstructs the final checkpoint on the CPU and compares
every canonical tensor. The generator checks its reported version and runs
inference after each update and replacement. These checks do not compare every
tensor installed on the GPU or measure model quality.

Before each update, the orchestrator aborts active requests and clears the KV
cache on every generator. It resumes generation only after every generator
reports the requested version and the desired-version ConfigMap is updated.
A failed update leaves paused generators paused. Inspect the failure before
restarting a generator; its startup uses the last persisted desired version.

#### Requirements

Use a dedicated namespace with the Dynamo v1beta1 operator, one available GPU,
`hf-token-secret`, and `nvcr-imagepullsecret`. Populate the `shared-model-cache`
PVC with a complete Hugging Face checkpoint, including model configuration and
tokenizer files. The example mounts this checkpoint read-only. Its default model
is `Qwen/Qwen3-0.6B`, the small model used by the existing S3 example. Changing
models can require larger memory, GPU, and cache limits in the manifests.

The model PVC must support concurrent mounts from all nodes running the
generators and publication Job. Use a `ReadWriteMany` claim for this layout;
the example mounts the checkpoint read-only.

Install `kubectl` and `envsubst`. Prepare the namespace, secrets, and model PVC
before running the example. Resource names are fixed; use a fresh namespace for
each run.

#### Build

Build from the repository root. Use matching Dynamo source and frontend image
revisions. The following pair is also used by the S3 example:

```bash
export REGISTRY=registry.example.com/project
export WORKER_IMAGE="$REGISTRY/modelexpress-dynamo-vllm:azure-refit"
export DYNAMO_FRONTEND_IMAGE=nvcr.io/nvidia/ai-dynamo/dynamo-frontend-nightly:20260909-c3e05f0

git clone https://github.com/ai-dynamo/dynamo.git /tmp/dynamo-azure-example
git -C /tmp/dynamo-azure-example checkout c3e05f0244ae6264d7953f68e2499c6dc2f54723
docker buildx build --platform linux/amd64 \
  -f examples/rl/dynamo_vllm_azure_refit/Dockerfile \
  --build-context dynamo=/tmp/dynamo-azure-example \
  --push -t "$WORKER_IMAGE" .
```

#### Run

For Blob recovery with one generator:

```bash
export NAMESPACE=my-azure-refit-example
export RUN_ID="azure-$(date +%s)"
export MODEL_NAME=Qwen/Qwen3-0.6B
export MODEL_SUBPATH=Qwen/Qwen3-0.6B
examples/rl/dynamo_vllm_azure_refit/run.sh
```

To exercise peer transfer and peer recovery, prepare a separate namespace with
the same secrets and model PVC, then run:

```bash
NAMESPACE=my-azure-refit-p2p SCENARIO=p2p RUN_ID="azure-p2p-$(date +%s)" \
  examples/rl/dynamo_vllm_azure_refit/run.sh
```

The script leaves resources for inspection. To remove them, delete
the dedicated namespace when its model PVC is no longer needed.

#### Validation

Azurite uses public example credentials and temporary storage. Redis also has no
persistence in this example. The restart check replaces only the generator; it
does not test storage or catalog recovery. A successful run ends with
`E2E PASS: Azure full checkpoint, two deltas, and blob replacement recovery`
or the corresponding `p2p replacement recovery` message.
This example does not validate Azure managed identity, live Azure performance,
or full-checkpoint streaming into the GPU.

Install the Python `azure` and `dev` extras, then run the focused tests without a GPU:

```bash
cd modelexpress_client/python
python -m pytest tests/test_azure_refit_example.py
```

To include the real publication/replay test, set
`MX_AZURE_EXAMPLE_TEST_SERVER_URL` to a disposable Redis-backed ModelExpress
server and `AZURE_STORAGE_CONNECTION_STRING` to Azurite. The test creates and
deletes its own Blob container. Its version records remain in the test server.
Without these services, only the real-service test is skipped.

## Staging, streaming, and verification

Trainer staging choices govern how framework tensors remain valid while a version is published; see [FSDP precision and trainer staging](#fsdp-precision-and-trainer-staging) below. Generator streaming limits bound registered receive arenas; scratch and engine-owned materialization need additional memory. Read [staged transfer architecture](ARCHITECTURE.md#staged-transfer-caching-and-failure-handling) before tuning arena sizes, descriptor reuse, checksum verification, or throughput thresholds.


## Generator refit checkpoint cache


In vLLM weight-transfer initialization, `refit_checkpoint_max_size_gb` defaults to
`MX_REFIT_CHECKPOINT_MAX_SIZE_GB` (2000 decimal GB per model). An explicit
init-info value, including `null`, takes precedence over the environment setting.
Other initialization paths retain their existing 2000 GB default.

Streamed full replacement may need space for the protected old full checkpoint,
a materialized checkpoint with deltas applied, and the incoming full checkpoint
at the same time. A downloaded, not streamed, full checkpoint adds a
[working copy](S3_DELTA_WEIGHT_REFIT.md#working-copies) of itself when there is
room for both copies. Size the quota and backing volume for this peak plus retained delta artifacts and
headroom; increasing the quota does not add disk capacity.

At initialization, the generator caps this quota at existing cache bytes plus
free disk space and
logs any reduction. Free space is checked again before known writes and copies,
including when `null` disables the configured quota. See the
[S3 refit cache configuration](S3_DELTA_WEIGHT_REFIT.md#refit_checkpoint_dir)
for setup and eviction behavior.

## FSDP precision and trainer staging


The FSDP publisher transfers floating tensors in BF16 by default; tensors of
other dtypes, such as integer lookup tables, travel unchanged. Frameworks
whose models require higher precision for selected tensors can provide exact
state-dict names through the trainer context:

```python
import torch
from modelexpress_rl import FSDPTrainerContext, ModelExpressTrainerConfig

config = ModelExpressTrainerConfig(
    engine_context=FSDPTrainerContext(
        wire_dtype_overrides={"model.layers.0.mlp.router.selection_bias": torch.float32},
    ),
    model_name="my-model",
    device_id=0,
    server_url="localhost:8001",
)
```

Model-specific name selection belongs to the framework. Overrides accept
`torch.float16`, `torch.bfloat16`, and `torch.float32`; these are unquantized
tensor dtypes, not packed FP8/FP4 format support. Other floating-point tensors
retain the BF16 default; non-floating tensors retain their source dtype. An
override for an unknown name or non-floating tensor is rejected rather than
silently ignoring a precision exception. Names must match the state dict supplied
by that trainer, including any wrapper prefixes.

`COPY_TO_HOST` and `COPY_TO_DEVICE` register persistent buffers in each selected
dtype and copy subsequent versions into those buffers. `IN_PLACE` requires the source dtype to
match the selected dtype. The adapter copies the override mapping at creation;
changing the caller's mapping does not change an active adapter. A source dtype
change after initialization is rejected before writing a new version. Recreate
the adapter and rebind when the model's precision policy changes.

Manifests describe each served tensor's dtype and element size, and byte totals
sum their actual sizes. Existing receiver dtype conversion remains available,
but casting a rounded BF16 value back to FP32 cannot recover source precision.
Verify installed parameters and generation separately from transfer completion.

### Choosing trainer staging for synchronous refits

Choose an existing `TrainerStagingMode` explicitly for the integration:

| Mode | Recommendation | Lifetime and memory cost |
|---|---|---|
| `IN_PLACE` | First choice and lowest staging latency for synchronous integrations. Trainers wait for receivers to finish and retire/delete the version before updating its source bytes. | Registers existing contiguous storage without a second weight copy. Addresses must remain stable across updates; bytes must remain immutable while the version can be read. |
| `COPY_TO_HOST` | First choice when `IN_PLACE` is unavailable, including trainer-side dtype conversion or moving source storage. | Keeps a persistent wire-format copy in pinned host RAM on CUDA and XPU hosts. GPU-to-host staging and host-to-receiver transfer add latency, but avoid a persistent second weight copy in VRAM. |
| `COPY_TO_DEVICE` | Explicit exception when measured latency justifies the VRAM cost, typically for small models where `IN_PLACE` is unavailable. | Keeps an additional wire-format copy on the trainer device. It is generally faster than host staging but can consume substantial VRAM; budget all rank-local shards, including replicated tensors. |

`IN_PLACE` cannot perform trainer-side conversion: each source must already have
the selected transfer dtype and representation. A conversion plugin also rules
out this mode. CPU offload or state-dict rematerialization can invalidate its
stable-address requirement even when the dtypes match. Do not silently fall back
to a device copy when these checks fail.

The FSDP adapter supports all three modes for full-tensor payloads. Host staging
preserves the per-tensor dtype overrides above and registers its persistent CPU
buffers once. Copy completion is fenced before publication on every accelerator
device the snapshot touches, using that device's own current stream rather than
the process current device. `COPY_TO_DEVICE` allocates each arena in the
registered-buffer scope of its own device, selected by that device's
`AcceleratorBackend`: the classic-allocation pool on CUDA and the default
allocator on XPU. The scope applies to the arena's device even when another
device is current. The served snapshot and its registration remain live until
version retirement. Conversion can still require temporary device workspace; host staging eliminates the
persistent wire-format device copy, not every transient allocation. Support for
arbitrary conversion plugins remains adapter-specific.

FP32 trainer shards transferred as BF16 with selected FP32 exceptions require
conversion, so they cannot use `IN_PLACE`. Use `COPY_TO_HOST` for this precision
policy unless a measured latency requirement justifies the additional VRAM
needed by `COPY_TO_DEVICE`.

Trainer `COPY_TO_HOST` is independent of the generator's `staging_device="cpu"`
setting: the former changes where source snapshots live, while the latter
changes where receivers land incoming bytes. Host-source manifests use the
internal `mx.reshard.shard_table.v2` format, so both ends must run a host-aware
client. Older readers reject this format. Device-only manifests retain v1.


### Replica metadata diagnostics

`none` sorts workers by ID. `rotate` sorts them and rotates the order by engine
rank; it is the default. `random` shuffles once when the complete group is
constructed; its list order remains stable for that mesh generation. Metadata prefetch is
limited to replica members of logical-shard groups needed by the transfer plan.
An unavailable nonselected replica remains unresolved and can be retried later;
`replica_metadata_prefetch_unavailable` records incomplete prefetch. Digest and
identity errors still fail preparation. Debug validation requires all published
replicas to resolve and fails if any is unavailable.
Replica equivalence compares canonical tensor coverage and geometry while
ignoring physical addresses, which vary by replica.

`MX_REFIT_PREFETCH` (default `false`) enables autonomous discovery in the shared
stage process introduced in #1063. One worker per host cache holds the discovery
lock; other workers can take over after it exits. This compatibility mode prepares
the next registered version while serving even when vLLM has no `stage_weights`
hook. Registered targets use the existing client staging path and version leases.
Explicit requests are checked before another discovery poll; a preparation already
in progress finishes before the request runs. Discovery stops while an explicit
staged handle is held and does not advance past an unactivated cache head.

The stage process remains enabled by default for foreground object-storage-only
updates. `MX_REFIT_STAGE_PROCESS=false` disables that foreground offload, but
`MX_REFIT_PREFETCH=true` still needs the shared worker for background preparation.
With mixed sources the parent retains its configured fallback order and the child
only prepares object-storage targets. Streamed full checkpoints remain on the
explicit update path. S3 and Azure reuse their canonical readers.

`MX_REFIT_PREFETCH_S3_WATCH` (default `false`) also discovers complete S3 deltas
before registration when `MX_REFIT_PREFETCH` is enabled. Speculation is one delta
deep; matching registered sources adopt it and other requests restore the untouched
base. `MX_REFIT_PREFER_PREPARED` (default `false`) prioritizes an exact prepared
object-storage target over generator peers without changing source availability.
Neither flag enables discovery by itself.

`MX_REFIT_PREFETCH_WORKERS` defaults to `min(8, CPU count)`, must be positive,
and caps background delta workers together with `MX_REFIT_DELTA_WORKERS` and the
CPU count. The foreground worker limit is restored after each poll.

Background preparation preserves the previous checkpoint tree for recovery and
requests on a different lineage. Files are reflinked where supported and fully
copied otherwise: on a filesystem without reflink, each newly prepared background
delta can require a full checkpoint copy. Budget disk capacity and serving I/O
accordingly. This path does not enable in-place installation, surgical reload, or
full-checkpoint streaming. An explicit staging integration should disable
autonomous discovery when it needs sole control over staging schedules.

`MX_REFIT_INPLACE` (default `false`) stages verified XOR bytes for supported vLLM
installations. Checkpoint files are still fully materialized before activation.
The installer selects expert, generic XOR, or target-value reload paths according
to kernel capabilities; unsupported configurations retain checkpoint reloads.
GPU/host input placement is automatic. SGLang never stages these artifacts.
After a failed live install the replica must stop serving and recover every rank
from a verified checkpoint before accepting more traffic.

Optional XOR collection uses a host-memory budget derived from available memory
and cgroup limits. Exhaustion discards the entire partial staging result while
checkpoint materialization continues; installation then uses the verified
checkpoint reload. Non-expert reload correction keeps its snapshots on the host
and transfers bounded chunks instead of cloning whole groups on the GPU. If the
snapshots do not fit the host budget, ranks agree to use checkpoint reload before
any in-place writes. Ranks also agree on staging availability and validity before
entering staged-byte collectives and agree again before a post-install reload
fallback. A fatal installation error fails all participating ranks instead of
resuming only the successful ones. With `MX_REFIT_INPLACE=false`, these additional
in-place collectives are skipped.
