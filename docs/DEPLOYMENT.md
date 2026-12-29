<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ModelExpress deployment

This page is the deployment reference for the standalone server, Helm, Kubernetes metadata topologies, and worker rollout requirements. Start with [Choose a ModelExpress path](guides/choose-a-path.md) if you have not selected a topology. See [Configuration](CONFIGURATION.md) for settings, [Integrations](integrations/README.md) for runtime setup, [Troubleshooting](TROUBLESHOOTING.md) for operational symptoms, and [Architecture](ARCHITECTURE.md) for internals.

For RL generator checkpoint-cache capacity and
`MX_REFIT_CHECKPOINT_MAX_SIZE_GB`, see the
[RL checkpoint-cache configuration](rl/CONFIGURATION.md#generator-refit-checkpoint-cache).

For canonical S3 refit and recovery downloads, `MX_S3_DOWNLOAD_BACKEND=preallocated`
opts in to parallel reads into a preallocated buffer. TransferManager remains
the default. See [S3 transfer tuning](../modelexpress_client/python/README.md#canonical-s3-transfer-tuning)
for concurrency, endpoint compatibility, and memory sizing.

## Server Configuration

ModelExpress uses a layered configuration system. Sources are applied in order of precedence:

1. **Command line arguments** (highest priority)
2. **Environment variables** (`MODEL_EXPRESS_*` prefix)
3. **Configuration file** (YAML)
4. **Default values** (lowest priority)

> Most environment variables the code reads — including their defaults and fallback chains — are defined in one place per language: `modelexpress_common/src/envs.rs` (Rust server/client) and `modelexpress_client/python/modelexpress/envs.py` (Python client). Treat those modules as the canonical inventory; the tables below mirror them, and the documented exceptions are called out where needed.

### Generating a Configuration File

```bash
cargo run --bin config_gen -- --output model-express.yaml
```

The generated file contains all options with their defaults:

```yaml
server:
  host: "0.0.0.0"
  port: 8001

cache:
  directory: "./cache"
  max_size_bytes: null
  eviction:
    enabled: true
    policy:
      type: lru
      unused_threshold: "7d"
      max_models: null
      min_free_space_bytes: null
    check_interval: "1h"

logging:
  level: info
  format: pretty
  file: null
  structured: false
```

### Starting the Server

The server requires `MX_METADATA_BACKEND` (`redis` or `kubernetes`) plus the connection
env vars for the chosen backend — the server refuses to start without them. See
[Distributed backend selection](#distributed-backend-selection) below for the full env
contract.

```bash
# Redis backend
export MX_METADATA_BACKEND=redis
export REDIS_URL=redis://localhost:6379
cargo run --bin modelexpress-server

# Kubernetes backend (typically only useful in-cluster)
export MX_METADATA_BACKEND=kubernetes
export POD_NAMESPACE=default   # or MX_METADATA_NAMESPACE
cargo run --bin modelexpress-server

# With a configuration file (backend env vars still required)
MX_METADATA_BACKEND=redis REDIS_URL=redis://localhost:6379 \
  cargo run --bin modelexpress-server -- --config model-express.yaml

# With CLI overrides
MX_METADATA_BACKEND=redis REDIS_URL=redis://localhost:6379 \
  cargo run --bin modelexpress-server -- --port 8080 --log-level debug

# Validate config without starting (backend env vars still required — the validator
# parses the full startup path including MX_METADATA_BACKEND)
MX_METADATA_BACKEND=redis REDIS_URL=redis://localhost:6379 \
  cargo run --bin modelexpress-server -- --config model-express.yaml --validate-config
```

### Configuration Options

#### Server Settings

| Option | CLI Flag | Env Var | Default | Description |
|--------|----------|---------|---------|-------------|
| host | `--host` | `MODEL_EXPRESS_SERVER_HOST` | `0.0.0.0` | Bind address |
| port | `--port`, `-p` | `MODEL_EXPRESS_SERVER_PORT` | `8001` | gRPC port |
| metrics_port | `--metrics-port` | `MODEL_EXPRESS_SERVER_METRICS_PORT` | `9401` | Prometheus `/metrics` port. `0` disables the listener. Deliberately not the gRPC port: tonic serves HTTP/2 only, so a scrape aimed at `--port` can never complete. See [METRICS.md](METRICS.md). |

> The env var above reaches the server **only** through the `--metrics-port` clap
> override. The layered config loader reads environment variables as
> `Environment::with_prefix("MODEL_EXPRESS").separator("_")`, so
> `MODEL_EXPRESS_SERVER_METRICS_PORT` resolves to the key path
> `server.metrics.port`, matches no field, and is dropped by serde without a
> warning. In a config file the field is `server.metrics_port`.

#### Distributed backend selection

Model lifecycle state (download status, LRU timestamps) and P2P worker metadata are both
persisted to a distributed backend. The server fails fast at startup if no backend is
reachable.

| Env var | Values | Required | Notes |
|---------|--------|----------|-------|
| `MX_METADATA_BACKEND` | `redis` \| `kubernetes` | yes | Selects the backend for both the P2P metadata store and the model registry |
| `REDIS_URL` | e.g. `redis://host:6379` | when Redis | Redis connection (or set `MX_REDIS_HOST` / `MX_REDIS_PORT`) |
| `POD_NAMESPACE` / `MX_METADATA_NAMESPACE` | e.g. `default` | when Kubernetes | Namespace for the `ModelMetadata` and `ModelCacheEntry` CRDs |

To use the Kubernetes backend in a standalone deployment, apply
`examples/crds.yaml` before the first deployment and reapply it when upgrading
ModelExpress (it installs or updates both the `ModelMetadata` P2P CRD and the
`ModelCacheEntry` registry CRD). When using the Helm chart, follow the CRD
installation and upgrade instructions in [`helm/README.md`](../helm/README.md);
Helm does not update an existing CRD from the chart's `crds/` directory. Then
either enable `serviceAccount.rbac.enabled=true` on the Helm chart or apply
`examples/p2p_transfer_k8s/server/kubernetes_backend/rbac-modelmetadata.yaml`.

Both CRD manifests are generated from the Rust types: after editing `modelexpress_server/src/{p2p,registry}/k8s_types.rs`, run `cargo run -p modelexpress-server --bin crdgen > examples/crds.yaml` and copy the output to `helm/crds/modelexpress-crds.yaml`; CI fails when `examples/crds.yaml` is stale.
The chart creates a `ClusterRole` and `ClusterRoleBinding`, allowing the server
to run in a dedicated namespace while accessing metadata resources in another
namespace.

The Kubernetes backend also needs the projected service account token to
authenticate against the API server. The chart's `values.yaml` currently
sets `serviceAccount.automount: false`; if the `serviceAccount.automount`
key is absent from `values.yaml`, it defaults to `true`. Set
`serviceAccount.automount: true` explicitly when using the Kubernetes
backend.

For automatic cleanup of P2P metadata, expose the client Pod identity through
the Kubernetes Downward API. The checked-in vLLM, SGLang, and Dynamo manifests
already include these fields:

```yaml
env:
  - name: POD_NAME
    valueFrom:
      fieldRef:
        fieldPath: metadata.name
  - name: POD_UID
    valueFrom:
      fieldRef:
        fieldPath: metadata.uid
  - name: POD_NAMESPACE
    valueFrom:
      fieldRef:
        fieldPath: metadata.namespace
```

With the Kubernetes metadata backend, a complete same-namespace identity makes
the Pod the owner of every weight or artifact `ModelMetadata` CR it publishes.
Kubernetes then garbage-collects those records when the Pod is deleted. Missing,
partial, or cross-namespace identity does not block publication; ModelExpress
omits the owner reference and retains the previous reaper-based lifecycle. Redis
and non-Kubernetes deployments ignore these fields.

With [ServiceAccount authentication](#serviceaccount-authentication) enabled, a
complete identity is also checked against the caller's verified token. A
`POD_NAMESPACE` that differs from the ServiceAccount's namespace, or a
`POD_NAME`/`POD_UID` that differs from the pod the token is bound to, rejects
the publish. A token with no bound pod cannot confirm the claim, so the record is
published without an owner reference. Partial identity is not checked and
behaves as above.

#### Storage access modes

MX has one configurable filesystem path, the model weights cache (`MODEL_EXPRESS_CACHE_DIRECTORY`, default `./cache`). Its access-mode requirement depends on deployment topology, not on MX itself:

| Mode | Cache volume | Notes |
|------|-------------|-------|
| Single-replica MX, all pods on one node, RWO cache | RWO | Simplest option |
| Multi-container sharing the cache (e.g. vLLM worker on a different node) | RWX | Operator choice; MX doesn't force it |
| Multi-replica MX with `MODEL_EXPRESS_NO_SHARED_STORAGE=true` on clients (gRPC streaming) | RWO per replica OR ephemeral | Needs an MX-aware init container in the client pod; no ready-made vLLM recipe today (tracked MX-290) |
| ModelStreamer from object storage on clients | none | Clients stream through a bounded CPU staging buffer without landing the checkpoint on local disk |
| ModelStreamer from a local path on clients | Existing local/PVC path | Reads the configured local checkpoint through the pipelined ModelStreamer path |
| P2P RDMA receivers, weights only | none on receiver | Weights land in GPU HBM; the source may have bootstrapped through server cache, InstantTensor, ModelStreamer, GDS, or the native loader |
| P2P RDMA receivers, weights and artifacts | Writable local staging and runtime cache paths | Weights land in GPU HBM. File-backed artifacts are staged locally, verified, and installed into the target engine's filesystem caches. |

For new multi-replica deployments, prefer the no-shared-storage row: each MX replica can use its own RWO or ephemeral cache while Redis or Kubernetes coordinates lifecycle state. The RWX row is mainly for existing shared-cache topologies, and the single-replica row is a local/dev simplification.

#### Cache Settings

| Option | CLI Flag | Env Var | Default | Description |
|--------|----------|---------|---------|-------------|
| directory | `--cache-directory` | `MODEL_EXPRESS_CACHE_DIRECTORY` | `./cache` | Model cache directory |
| max_size_bytes | - | - | null (unlimited) | Max cache size in bytes |
| eviction.enabled | `--cache-eviction-enabled` | `MODEL_EXPRESS_CACHE_EVICTION_ENABLED` | `true` | Enable LRU eviction |

Eviction policy settings (in config file only):
- `eviction.policy.unused_threshold` - Evict models unused for this duration (default: 7 days)
- `eviction.policy.max_models` - Max models to keep (default: unlimited)
- `eviction.check_interval` - How often to check for eviction (default: 1 hour)

#### Logging Settings

| Option | CLI Flag | Env Var | Default | Description |
|--------|----------|---------|---------|-------------|
| level | `--log-level`, `-l` | `MODEL_EXPRESS_LOG_LEVEL` | `info` | trace, debug, info, warn, error |
| format | `--log-format` | `MODEL_EXPRESS_LOG_FORMAT` | `pretty` | json, pretty, compact |
| file | - | - | null (stdout) | Log file path |
| structured | - | - | `false` | Structured logging |

### Environment Variable Examples

```bash
export MODEL_EXPRESS_SERVER_HOST="127.0.0.1"
export MODEL_EXPRESS_SERVER_PORT=8080
export MODEL_EXPRESS_CACHE_DIRECTORY="/data/cache"
export MODEL_EXPRESS_CACHE_EVICTION_ENABLED=true
export MODEL_EXPRESS_LOG_LEVEL=debug
export MODEL_EXPRESS_LOG_FORMAT=json
export MX_METADATA_BACKEND=redis
export REDIS_URL=redis://redis:6379
```

## Client Configuration

The CLI client also uses layered configuration: CLI args > env vars > config file > defaults.

| Env Var | Default | Description |
|---------|---------|-------------|
| `MODEL_EXPRESS_ENDPOINT` | `http://localhost:8001` | Server endpoint |
| `MODEL_EXPRESS_TIMEOUT` | `30` | Request timeout (seconds) |
| `MODEL_EXPRESS_CONNECT_WAIT_SECS` | `10` | Initial server connection retry budget before direct download (seconds, 0 disables) |
| `MODEL_EXPRESS_CACHE_DIRECTORY` | (auto) | Cache path override |
| `MODEL_EXPRESS_NO_SHARED_STORAGE` | `false` | Use gRPC streaming instead of shared storage |
| `MODEL_EXPRESS_TRANSFER_CHUNK_SIZE` | `32768` | Transfer chunk size (bytes) |

Cache directory resolution for HuggingFace: `MODEL_EXPRESS_CACHE_DIRECTORY` -> `HF_HUB_CACHE` -> `~/.cache/huggingface/hub`.

Hugging Face token resolution: `HF_TOKEN` -> the token file at `$HF_HOME/token`, default `~/.cache/huggingface/token`. Set `HF_HUB_DISABLE_IMPLICIT_TOKEN` to use `HF_TOKEN` only. `HF_TOKEN_PATH` is not consulted.

Cache directory resolution for NGC: `MODEL_EXPRESS_CACHE_DIRECTORY` -> `~/.cache/ngc`.

GCS uses the configured/default ModelExpress cache root; `MODEL_EXPRESS_CACHE_DIRECTORY` overrides it. Cached GCS models are stored under `<cache>/gcs/<bucket>/<object-prefix>`. See [`GCS_PROVIDER.md`](GCS_PROVIDER.md) for provider internals.

See [`CLI.md`](CLI.md) for full CLI usage documentation.

### Generator refit connection settings

See the [RL generator connection settings](rl/CONFIGURATION.md#generator-refit-connection-settings)
for S3 and Azure readers, and [RL environment settings](rl/CONFIGURATION.md#rl-environment-settings)
for download concurrency and provider connection pools.

### Generator refit checkpoint cache

See the [RL checkpoint cache reference](rl/CONFIGURATION.md#generator-refit-checkpoint-cache) for quota, capacity, and eviction behavior.

## ServiceAccount Authentication

Optional, off by default. When enabled, the server authenticates every gRPC caller
(except health checks) against a Kubernetes ServiceAccount token and authorizes them
against an exact-match allowlist. No sidecar or service mesh is required: the server
calls the Kubernetes `TokenReview` API in-process.

- **AuthN**: the caller presents a projected ServiceAccount token; the server verifies it
  via `TokenReview` and extracts `system:serviceaccount:<namespace>:<serviceaccount>`.
- **AuthZ**: that `<namespace>:<serviceaccount>` must exactly match a configured allowlist
  entry.

> **Warning: only enable auth over an encrypted transport.** The server and clients
> speak plaintext gRPC; neither terminates TLS itself. Without encryption the bearer
> token crosses the wire in cleartext and anyone who can sniff the traffic can replay
> it until it expires. Run enforce mode only where the transport is encrypted, e.g. a
> service mesh providing mTLS (Istio/Linkerd sidecars) or a TLS-terminating proxy in
> front of the server.

Other properties to be aware of:

- Auth is enforced when each RPC starts. A long-lived streaming RPC that was accepted
  keeps flowing even if the token expires or the ServiceAccount is revoked mid-stream;
  revocation takes effect on the next RPC (bounded by the cache TTL below).
- Definitive rejections are cached per token; backend errors (e.g. an unreachable
  apiserver) return `UNAVAILABLE` and are not cached. A caller cycling unique invalid
  tokens sends one `TokenReview` to the Kubernetes API server per token. The gRPC port
  should not be reachable from untrusted networks.

### Modes

| Mode | Behavior |
|------|----------|
| `off` (default) | No auth. Tokens are ignored. |
| `enforce` | Verify every call and reject unauthenticated or non-allowlisted callers. |

### Server configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `MODEL_EXPRESS_SECURITY_MODE` | `off` | `off` \| `enforce` |
| `MODEL_EXPRESS_SECURITY_TOKEN_AUDIENCES` | (none) | Comma-separated audiences the token must carry. Required for `enforce`. |
| `MODEL_EXPRESS_SECURITY_ALLOWED_SERVICE_ACCOUNTS` | (none) | Comma-separated `<namespace>:<serviceaccount>` allowlist. Required for `enforce`. |
| `MODEL_EXPRESS_SECURITY_CACHE_TTL_SECS` | `60` | TTL for the verified-token and rejection caches. |

`enforce` fails config validation if either the audience list or the allowlist is empty,
so an omitted list can't silently deny-all or accept-any-audience. Configured values
still need to be correct.

The server's ServiceAccount needs permission to create `TokenReview`s (a cluster-scoped
subresource), via a `ClusterRoleBinding` to the built-in `system:auth-delegator` role.
The Helm chart creates this automatically when it also creates the ServiceAccount
(`serviceAccount.create=true`, the default) and `security.enabled=true`; with an
existing ServiceAccount, create the equivalent binding separately:

```yaml
security:
  enabled: true
  mode: enforce
  tokenAudiences: ["modelexpress"]
  allowedServiceAccounts:
    - "vllm:worker"
    - "vllm:router"
```

### Client configuration

Clients (Rust and Python) attach the token automatically when a projected token file is
present, and send nothing when it is absent (so the same client works against an `off`
server, including off-cluster). Mount a projected token into each worker pod with an
audience that matches the server's, then point the client at it:

```yaml
volumes:
  - name: mx-token
    projected:
      sources:
        - serviceAccountToken:
            path: modelexpress
            audience: modelexpress
            expirationSeconds: 3600
# mounted at /var/run/secrets/tokens/modelexpress
```

| Env Var | Default | Description |
|---------|---------|-------------|
| `MX_AUTH_TOKEN_PATH` | `/var/run/secrets/tokens/modelexpress` | Projected token file path |
| `MX_AUTH_TOKEN_TTL_SECONDS` | `60` | How often to re-read the token (rotation is also picked up on mtime change) |

## Docker

### Production Image

The multi-stage Dockerfile builds all binaries (server, CLI, test tools):

```bash
docker build -f docker/Dockerfile -t model-express .
docker run -p 8001:8001 model-express
```

### Docker Compose

Local development setup. Brings up the server plus a Redis metadata backend:

```bash
docker compose -f docker/docker-compose.yml up --build
```

### Python Client Distributions

`docker/Dockerfile.client-wheel` builds the publishable artifacts for the
Python client on top of `quay.io/pypa/manylinux_2_28_${arch}`. Per target
platform it produces:

- `manylinux_2_28_x86_64` or `manylinux_2_28_aarch64` wheels for cp311,
  cp312, cp313 (each compiles the `modelexpress.vmm._alloc_ext` shim
  against the matching CPython ABI and is hardened with `auditwheel repair`)
- `py3-none-any` pure-Python wheel built with `MX_SKIP_EXT=1` (no compiled
  extension; runtime falls back to the pool-reg path)
- sdist tarball

The `manylinux_2_28` base images and `auditwheel` are pinned (by digest and
version respectively) so published artifacts are reproducible. Refresh the
base-image digests deliberately with
`docker buildx imagetools inspect quay.io/pypa/manylinux_2_28_<arch>`.

The Dockerfile is multi-arch. Pick the target with buildx `--platform`:

```bash
# x86_64 only -> ./dist/*.whl, ./dist/*.tar.gz
docker buildx build --platform linux/amd64 \
  -f docker/Dockerfile.client-wheel \
  --target export --output type=local,dest=./dist .

# arm64 only -> ./dist/*.whl, ./dist/*.tar.gz
docker buildx build --platform linux/arm64 \
  -f docker/Dockerfile.client-wheel \
  --target export --output type=local,dest=./dist .

# Both at once -> ./dist/linux_amd64/* and ./dist/linux_arm64/*
docker buildx build --platform linux/amd64,linux/arm64 \
  -f docker/Dockerfile.client-wheel \
  --target export --output type=local,dest=./dist .
```

Cross-platform builds need QEMU emulation registered with buildx
(`docker run --privileged --rm tonistiigi/binfmt --install all` once per
host). Native builds on the matching arch run without emulation.

Without buildx (single arch, matches the host):

```bash
docker build -f docker/Dockerfile.client-wheel --target builder -t mx-wheel-builder .
docker run --rm -v "$PWD/dist:/out" mx-wheel-builder bash -lc 'cp -r /dist/. /out/'
```

#### CI builds and nightly uploads

`.github/workflows/build-wheels.yml` builds this Dockerfile for both archs
on velonix self-hosted runners on every PR (via `copy-pr-bot` mirroring
into `pull-request/<pr_id>` branches) and every push to `main` /
`release/**`. These runs only build; nothing is uploaded.

Only the [Nightly pipeline](#nightly-pipeline) uploads, to NV Artifactory:

| Artifact | Repository | Subpath |
|---|---|---|
| Nightly wheels + sdist | `${ARTIFACTORY_PYPI_REPO_NAME}` | `nightly/<run_id>/` |
| Nightly crates (`.crate`) | `${ARTIFACTORY_CARGO_REPO_NAME}` | `nightly/<run_id>/` |

The upload step is gated on the
`automated-release` GitHub environment, which holds `ARTIFACTORY_URL`,
`ARTIFACTORY_TOKEN` (JFrog identity token), and
`ARTIFACTORY_PYPI_REPO_NAME`. Registry and repository
names are secrets so they stay out of this public repo and are masked in
run logs: `MX_IMAGE_REPO`, `NGC_PUBLISH_ORG` (repo scope) and `ARTIFACTORY_CARGO_REPO_NAME`
(`automated-release`).

### Nightly pipeline

`.github/workflows/nightly-ci.yml` runs daily at 09:00 UTC (01:00 PST)
against `main`, builds every release artifact from that commit, runs the
core, inference and RL test suites, and stages the artifacts. GitLab
release-automation then scans and publishes them. It can also be
dispatched manually; a manual run only stages after approval through the
`manual-release-approval` GitHub environment.

Only the first attempt of a scheduled run stages without approval. Every
later attempt, and every manual run, stages and triggers GitLab only after
a devops approval given in that same attempt. "Re-run failed jobs" on a run
therefore stages nothing; to retry staging, use "Re-run all jobs" or a new
dispatch from `main`, and approve it.

Scheduled and manual runs require the upstream repository and `refs/heads/main`,
including runs that only build and test. The nightly calls
`modelexpress-core-ci.yml`, `modelexpress-inference-ci.yml` and
`modelexpress-rl-ci.yml`; `nightly-status` requires all three to succeed when
`run_tests` is enabled. The RL suite runs the same Nemotron delta-refit and
Vime coverage as E2E CI, using the exact triggering `main` SHA.

Every job runs on the velonix self-hosted runners. The runner override reaches
the child workflows' control jobs while GPU jobs keep their dedicated runners.
Core CI defaults to read-only repository contents; only its coverage job receives
OIDC token permission.
Run-specific caller groups prevent one nightly from cancelling another; the
GPU children retain the repository-wide capacity queues shared with PR tests.
Nightly GPU slots use the run ID, while PR runs continue using the PR number.
PR mirror and `/bench` authorization checks remain in place. Nightlies suppress
RL evidence uploads to preserve the compliance-only GitHub artifact policy.

| Artifact | Version | Destination |
|---|---|---|
| Server image (amd64 + arm64) | tag `<date>-<sha7>` | `nvcr.io/${NGC_PUBLISH_ORG}/ai-dynamo/modelexpress-server-nightly` (+ floating `:latest`, and `modelexpress-server:nightly`) |
| Python wheels + sdist | `<base>.dev<date>` | `${ARTIFACTORY_PYPI_REPO_NAME}/nightly/<run_id>/` |
| Rust crates (`.crate`) | `<base>-nightly.<date>.g<sha7>` | `${ARTIFACTORY_CARGO_REPO_NAME}/nightly/<run_id>/` |
| Helm chart `modelexpress-nightly` | `<base>-nightly.<date>.g<sha7>` | `helm.ngc.nvidia.com/${NGC_PUBLISH_ORG}/ai-dynamo` |

Wheel versions deliberately identify the UTC day rather than the commit.
Two runs on the same day can therefore contain different code under the same
wheel version. Use the run-specific Artifactory path to select an exact build;
the wheel version alone does not identify its source commit.

GitLab release-automation then publishes the nightly: the image as
`nvcr.io/nvidia/ai-dynamo/modelexpress-server-nightly:<date>-<sha7>` (and
`:latest`), the chart as `modelexpress-nightly` in
`https://helm.ngc.nvidia.com/nvidia/ai-dynamo`, the wheels on PyPI as
`modelexpress==<base>.dev<date>`, and the crates on crates.io as
`<base>-nightly.<date>.g<sha7>`.

The packaged nightly chart is stamped to reference the public nightly
server image (the `repository` in `helm/values.yaml` plus `-nightly`), so
`helm install` of a nightly chart deploys nightly code.

No ModelExpress artifact is uploaded to GitHub artifact storage. Compliance
scan results are the only permitted GitHub artifact. `package-helm-chart`
and `stage-helm-ngc` each build the chart through
`.github/scripts/package_helm_chart.sh`; keep both on that script so they
cannot package different charts.

The `compliance` job uploads the two GitHub artifacts the nightly is allowed
to produce, both dependency lists for OSRB review. Neither contains a build
artifact. Both use Dynamo's OSRB CSV columns
(`ecosystem,name,version,spdx,source_url,notes`).

| Artifact | Contents | OSRB bug |
|---|---|---|
| `compliance-<sha>-modelexpress-server` | `linux_<arch>/osrb-modelexpress-server-<arch>-<sha8>.csv`: the dpkg and Python packages the image adds on top of its base image, plus the Rust crates compiled into its binaries. `.diff.csv`: what changed since the previous scheduled nightly, with a `change` column. `baseline/`: the baseline's provenance and CSV. | container |
| `license-<sha>-modelexpress` | `osrb-modelexpress-deps-<sha8>.csv`: the crate closure of the published crates with all features, and the Python closure of the wheel with its user-facing extras on Python 3.11 to 3.13. `.diff.csv` and `baseline/BASELINE.md` as above. | source and crates |

The diff baseline is the newest earlier scheduled `nightly-ci.yml` run on
`main` whose GitLab trigger succeeded and that still has the same artifact
(`.github/scripts/compliance/baseline.py`). Without one, the diff holds a
single `baseline_unavailable` row; a failed lookup fails the job, and GitLab
is only triggered when the compliance scan succeeds. Every row needs a valid
SPDX expression. Add an entry with a source link to
`.github/scripts/compliance/license_overrides.toml` to set a dpkg or image
Python license, or to fill one that a crate or wheel dependency's metadata
lacks.

The image is scanned without running it: `.github/scripts/compliance/Dockerfile.extract`
bind-mounts each arch's filesystem into an extractor on the runner's own
platform. A syft scan of each arch's image and base image then cross-checks the
CSV (`.github/scripts/compliance/audit_image.py`): the job fails if the image
adds a package the CSV lacks, or a file no package owns that is not one of the
binaries or `NOTICES` copied into `/app`. A new first-party file copied into
`/app` goes in that script's `FIRST_PARTY_FILES`. release-automation's `nvbug:attach-compliance` and
`nvbug:attach-license` jobs attach these files on every security nightly.
The artifact names and layout are the contract of its
`nvbug-attach-compliance.py` and `nvbug-attach-license.py`.

After staging, the workflow triggers the internal GitLab
release-automation pipeline, which scans and publishes the artifacts. A
Slack thread is opened at the start of every release run, and its
`thread_ts` is forwarded to GitLab as `SLACK_THREAD_TS`, so GitLab posts
its scan, nSpect and publish updates on the same thread. Staging results
and the GitLab handoff are replied on that thread too. A channel-level
alert goes out through `SLACK_NOTIFY_NIGHTLY_WEBHOOK_URL` only when a run
is red. The single job to watch is `nightly-status`.
Failure messages JSON-escape job names so quotes, backslashes and newlines do
not break the Slack payload.

The alert mentions `SLACK_MENTION_OPS_SUPPORT`, `SLACK_MENTION_DYNAMO_BOT`
and `SLACK_MENTION_MX_DEV_TEAM`. All three are repository variables holding
full Slack mention syntax (`<!subteam^ID>` for a user group, `<@ID>` for
a user or bot), so the IDs stay out of this public repository.

Test failures do **not** block staging. Release runs always run the core
suite, and a failed core suite blocks the GitLab publish handoff, as
Dynamo's pre-merge suite does. The inference and RL suites never block it.

Additional secrets in the `automated-release` environment, which admits
only `main` and `release/*`: `NGC_PUBLISH_USERNAME`, `NGC_PUBLISH_TOKEN`,
`GITLAB_PIPELINE_URL` and `GITLAB_TRIGGER_TOKEN`. Repository scope holds
`SLACK_RELEASE_BOT_TOKEN`, `SLACK_RELEASE_CHANNEL_ID` and
`SLACK_NOTIFY_NIGHTLY_WEBHOOK_URL`.

### Inference CI vCluster

Inference CI reuses the persistent `mx-ci-cluster` vCluster in the AKS CI host
namespace `mx-ci`. Per-run cleanup removes test namespaces and workloads; it
does not destroy the shared vCluster. Bootstrap runs only when the vCluster
is absent.

Before deploying workers, the workflow reads the nodes synced from AKS into
the vCluster. It selects ready, schedulable A100 nodes from the existing
`nvidia.com/gpu.product` label and allocatable `nvidia.com/gpu` resources.
Nodes with untolerated `NoSchedule` or `NoExecute` taints do not count toward
pool capacity. The workflow exports the eligible AKS `agentpool` values as
`MX_CI_ELIGIBLE_GPU_POOLS` for required node affinity. Kubernetes chooses the
individual nodes within those pools.

- **Fleet-scale and rolling-update tests** can use hosts across domains. The
  eligible nodes must have enough allocatable GPUs for the configured fleet size.
- **RDMA tests** only allow domains with enough hosts for the case and at
  least one allocatable `rdma/ib` device per host. Dynamo disaggregation needs
  three distinct hosts.
- **Multi-node tests** require at least two hosts in the domain, each with two
  allocatable GPUs, two `rdma/ib` devices, and `nvidia.com/mig.config: all-disabled`.

RDMA pod affinity uses the existing AKS `agentpool` label as the IB topology
key. Each eligible pool must correspond to one IB domain. Once the first
worker schedules, its peers stay in the same domain. Discovery checks node
capacity. Kubernetes still checks available resources and taints when
scheduling each worker.

Drain active inference runs and let their workloads finish cleanup before
switching to topology-based placement. GitHub queues and CI namespace labels
are now keyed by workload placement. See the
[CI test plan](../ci/TEST_PLAN.md#gpu-test-admission-and-readiness-budgets) for
the queue limits.

`.github/actions/setup-mx-vcluster/action.yml` pins Kubernetes `v1.36.5` to match
the AKS host's 1.36 minor. The workflow checks the live host and vCluster
versions on every run and rejects a vCluster minor below the host's. Updating
the pin does not change an existing vCluster.

The pinned vCluster CLI release `v0.36.0` supports Kubernetes 1.36. Its
[CoreDNS version map](https://github.com/loft-sh/vcluster/blob/v0.36.0/pkg/constants/coredns.go)
uses CoreDNS `1.14.2` for that minor. Bootstrap pulls the matching image from
`registry.k8s.io` to avoid authentication failures through the ACR mirror.

To rebuild an existing vCluster after a version-pin change:

1. Pause new inference CI runs and let active runs using the shared vCluster
   finish. Recreation deletes its virtual-cluster state.
2. With AKS CI host access, delete the vCluster while preserving `mx-ci`:

   ```bash
   KUBECONFIG=/path/to/aks-ci-kubeconfig \
     vcluster delete mx-ci-cluster --namespace mx-ci --delete-namespace=false --wait
   ```

3. Start a fresh inference CI run from the commit containing the updated pin.
   Bootstrap recreates the vCluster, applies the ModelExpress CRD and installs
   the Dynamo operator. Verify the version guard passes, CoreDNS and the
   operator are Ready, and the inference GPU tests execute before resuming
   normal CI traffic.

### Custom Client Image (P2P Transfers)

For GPU-to-GPU weight transfers with vLLM:

```bash
docker build -f examples/p2p_transfer_k8s/client/vllm/Dockerfile \
  -t your-registry/mx-client:TAG .
docker push your-registry/mx-client:TAG
```

For SGLang:

```bash
docker build -f examples/p2p_transfer_k8s/client/sglang/Dockerfile \
  -t your-registry/sglang-modelexpress:TAG .
docker push your-registry/sglang-modelexpress:TAG
```

The SGLang example image starts from the known-good release image
`lmsysorg/sglang:v0.5.13.post1` and installs the ModelExpress Python package
with `--no-deps` so the base image's CUDA/NIXL/Torch dependency stack stays
intact.

For the Mooncake TransferEngine SGLang example, add
`--build-arg INSTALL_MOONCAKE=true` to install
`mooncake-transfer-engine-cuda13>=0.3.14`. A receiving weight loader requires the
native `submit_scatter_read` completion-ticket API and rejects unsupported
runtimes after source discovery, before preparing or registering destination
weights. A seed with no source can load natively and publish using an older
runtime without the ticket API. Pending tickets retain their buffers while
draining and warn every 30 seconds with rank, elapsed time, and batch bytes;
after submission, native fallback is allowed only after a drained failure. An
undrainable operation requires supervised worker recovery.

The Dynamo examples use their own runtime image Dockerfile:
`examples/dynamo_p2p_transfer_k8s/Dockerfile`.

## Kubernetes

### Standalone Deployment

Deploy the server using one of the example manifests under `examples/`:

- **With Redis backend**: `examples/p2p_transfer_k8s/server/redis_backend/modelexpress-server-redis.yaml`
- **With Kubernetes CRD backend**: `examples/p2p_transfer_k8s/server/kubernetes_backend/modelexpress-server-kubernetes.yaml`
- **Dynamo model cache**: `examples/dynamo_model_cache_k8s/agg.yaml`

### HuggingFace Token

Most deployments need a HuggingFace token for model downloads:

```bash
export HF_TOKEN=your_hf_token
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN=${HF_TOKEN} \
  -n ${NAMESPACE}
```

### NGC API Key

To download models from NVIDIA NGC, set an NGC API key. The server resolves it in this order:

1. `NGC_API_KEY` environment variable
2. `NGC_CLI_API_KEY` environment variable
3. `~/.ngc/config` (written by `ngc config set`)

```bash
export NGC_API_KEY=your_ngc_api_key
kubectl create secret generic ngc-api-key-secret \
  --from-literal=NGC_API_KEY=${NGC_API_KEY} \
  -n ${NAMESPACE}
```

Pass it to the server pod via `envFrom` or individual `env` entries in your deployment manifest.

### Google Cloud Storage Credentials

To download models from Google Cloud Storage with the direct `gcs` provider, use a full `gs://<bucket>/<object-prefix>` model name and configure Google Application Default Credentials for the process doing the download. The identity needs permission to list and read objects under the model prefix, for example `storage.objects.list` and `storage.objects.get`.

Common credential options:

1. Set `GOOGLE_APPLICATION_CREDENTIALS` to a mounted service account JSON key.
2. Use `gcloud auth application-default login` for local development.
3. Use GKE Workload Identity or another platform-provided ADC source in Kubernetes.

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/var/secrets/google/service-account.json
kubectl create secret generic gcs-service-account-key \
  --from-file=service-account.json=/path/to/service-account.json \
  -n ${NAMESPACE}
```

Mount the secret into the server or client pod and set `GOOGLE_APPLICATION_CREDENTIALS` to the mounted file path. When using Workload Identity, no key secret is needed. For cache layout, manifest behavior, and failure modes, see [`GCS_PROVIDER.md`](GCS_PROVIDER.md).

### Helm Chart

The `helm/` directory provides a full Helm chart with configurable replicas, PVC, ingress, and resource limits.

```bash
# Deploy with defaults (1 replica, 10Gi PVC)
helm/deploy.sh --namespace my-ns

# Development (debug logging, 512Mi memory)
helm/deploy.sh --namespace my-ns --values helm/values-development.yaml

# Production (3 replicas, 2Gi memory, ingress, pod anti-affinity)
helm/deploy.sh --namespace my-ns --values helm/values-production.yaml

# Local testing (no PVC, emptyDir)
helm/deploy.sh --namespace my-ns --values helm/values-local-storage.yaml
```

See [`../helm/README.md`](../helm/README.md) for the full parameter reference and installation guide.

### Monitoring

The chart defaults to `prometheus.io/*` pod annotations, which
**kube-prometheus-stack ignores entirely** — it discovers targets only through
PodMonitor resources. On an Operator cluster the metrics endpoint is served and
never scraped, which is indistinguishable from a crashed exporter. Switch:

```bash
helm upgrade --install modelexpress ./helm \
  --set metrics.podAnnotations=false \
  --set metrics.podMonitor.enabled=true \
  --set metrics.podMonitor.additionalLabels.release=kube-prometheus-stack \
  --set metrics.rules.enabled=true \
  --set metrics.rules.additionalLabels.release=kube-prometheus-stack \
  --set metrics.dashboard.enabled=true
```

`additionalLabels` is not optional in practice: Prometheus only adopts a
PodMonitor or PrometheusRule whose labels match its `podMonitorSelector` /
`ruleSelector`, and kube-prometheus-stack defaults both to its own release name.
An unmatched resource installs cleanly and is then ignored with no error.

Client metrics live in the inference engine's pod, which this chart does not
deploy, and need `metrics.clientPodMonitor` with a selector you supply.

See [METRICS.md](METRICS.md) for the discovery models, the alert runbook and the
dashboard.

### FSDP refit tensor precision

See the [RL FSDP precision guide](rl/CONFIGURATION.md#fsdp-precision-and-trainer-staging) for dtype overrides, supported precisions, and validation.

### Choosing trainer staging for synchronous refits

See the [RL trainer staging guide](rl/CONFIGURATION.md#choosing-trainer-staging-for-synchronous-refits) for mode selection, tensor lifetime, conversion, and memory requirements.

### Dynamo Model Cache Deployment

For deploying ModelExpress alongside Dynamo with a vLLM worker:

```bash
kubectl apply -f examples/dynamo_model_cache_k8s/agg.yaml
```

See [`../examples/dynamo_model_cache_k8s/README.md`](../examples/dynamo_model_cache_k8s/README.md) for the full guide.

For RL cold start and active refit, see the [RL Dynamo deployment guide](../examples/rl/dynamo_vllm_reshard_refit/README.md) and [RL architecture](rl/ARCHITECTURE.md#rl-cold-start-deployment).

## P2P GPU Weight Transfers

ModelExpress supports GPU-to-GPU model weight transfers between supported inference instances using NVIDIA NIXL over RDMA. vLLM 0.23.0 and newer recognize `--load-format modelexpress` natively, which runs the fixed priority chain P2P RDMA -> server cache -> cross-topology -> checkpoint seed -> InstantTensor -> ModelStreamer -> GDS -> native loader; the ModelExpress Python package must still be installed, and `mx` remains a backward-compatible alias. SGLang uses `remote_instance` with the `modelexpress` backend; see [SGLang Clients](#sglang-clients).

### Cross-Vendor (CUDA/XPU) Compatibility

ModelExpress supports cross-family weight transfer between `cuda` and `xpu` only for unquantized model weights.

A weight identity is considered unquantized when:

- `SourceIdentity.quantization` is empty or `none`
- `SourceIdentity.dtype` is on the plain-dtype allowlist (`float16`, `bfloat16`,
  `float32`, and their aliases). The check is an allowlist, not a denylist: any
  dtype not on it (for example `int8`, `int4`, `qint8`, `auto`, or an unknown
  future quantized dtype) fails closed and is treated as quantized, so a
  hardware-specific layout is never silently admitted cross-vendor.

Quantized models are not transferred across accelerator families. This includes models using quantization methods or storage formats such as:

- `fp8`
- `fp4`
- `nvfp4`
- `mxfp4`
- `mxfp8`
- `awq`
- `gptq`
- other non-empty quantization methods

The reason is that ModelExpress transfers post-processed in-memory tensor bytes, not raw checkpoint files. For quantized models, the post-processed layout can depend on the accelerator family, GPU architecture, selected kernel, and framework quantization backend. For example, FP8 scale packing or FP4/NVFP4 swizzling may differ between CUDA and XPU kernels. Copying those bytes across vendors can make the transfer succeed while causing silent inference corruption.

If a target finds only cross-family sources for a quantized model, it skips P2P RDMA and falls through to the next eligible load strategy, such as server cache, InstantTensor, ModelStreamer, GDS, or native loading. Expect a slower cold start instead of an RDMA receive in mixed CUDA/XPU fleets serving quantized weights.

Same-family transfer is unaffected. Quantized transfer remains allowed for:

- `cuda` to `cuda`
- `xpu` to `xpu`

because source and target are expected to use the same accelerator-family post-processing layout.

Every transfer fails closed with a `ManifestMismatchError` when the target
registers a tensor the source manifest does not name, since that tensor would
keep its dummy values while RDMA reports success. Cross-family transfers also
require the reverse: a source-only name or a zero-match transfer fails closed,
because it can be a vendor-specific hidden or derived tensor. Same-family
transfers warn on source-only names and continue.

Future work may validate specific quantized CUDA/XPU combinations on hardware. If a specific pair is proven inference-correct after RDMA, ModelExpress may add an explicit allowlist for that quantization/layout pair. ModelExpress does not currently dequantize, requantize, or convert post-processed tensor layouts during transfer. See the accelerator-compatibility rule in [`ARCHITECTURE.md`](ARCHITECTURE.md).

### Choosing a Metadata Backend

Pick based on workload, not operational preference. The choice has structural consequences for what the system can do.

| Workload shape                                                         | Backend          | Why                                                                                                                                            |
|------------------------------------------------------------------------|------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| Stable-weight inference. Weights fixed at pod startup, no mid-life refit. Simple K8s deployment. | `k8s-service`    | Lowest deployment footprint. No server, no Redis, no CRDs. Matches the homogeneous pool assumption that Service-routing requires.             |
| Live RL refit with per-worker source selection | `redis` | Only the Redis backend exposes the required `RefitService` control plane and per-worker addressability. See the [RL refit architecture](rl/ARCHITECTURE.md). |
| Mixed-version fleet. Multiple revisions serving concurrently, callers dispatch by revision. | `redis` or `kubernetes` | Central store indexes by `mx_source_id`, so multiple identities coexist cleanly. k8s-service requires one Service pool per identity.          |
| Heterogeneous hardware. Some sources on H100, some on B200, callers match on topology. | `redis` or `kubernetes` | Central store carries per-worker metadata including identity fields; k8s-service's pool assumption requires all pods to be interchangeable.   |
| Multiple checkpoints in parallel (base + LoRA, fp16 + nvfp4, etc.).   | Either           | Different `SourceIdentity` produces different `mx_source_id`. Each identity gets its own Service (k8s-service) or its own source records (central). Both work. |

The central-coordinator backends (`redis`, `kubernetes`) are the default. Reach for `k8s-service` specifically when the deployment meets three criteria: (1) weights stay fixed for each pod's lifetime, (2) every pod behind a given Service serves the exact same checkpoint, and (3) dropping the `modelexpress-server` / Redis / CRD components is a material simplification.

See [`K8S_SERVICE_BACKEND.md`](K8S_SERVICE_BACKEND.md) for the design rationale, limitations, and the structural reasons these backend families differ.

### RDMA-only Loading

Set `MX_LOAD_STRATEGY_CHAIN=RDMA_ONLY` in a Python inference worker to run only
the built-in RDMA strategy. Missing or incompatible peers, unavailable RDMA,
and exhausted transfer attempts raise `RuntimeError`; no storage strategy runs.
Fatal recovery errors propagate unchanged. Ranks use the same availability and
phase agreement as the default `INFERENCE` policy. `MX_LOAD_PLUGIN` must be
unset or empty; selecting a plugin with this policy raises `ValueError` before
loading.

For a vLLM process restore, map the captured weight allocations before calling
`reload_model(..., restore=True)`, pin the model revision, and select this policy
only in the restoring process. A fresh source still needs `INFERENCE` or another
loading path. This prevents storage fallback from rebuilding derived tensors
at addresses different from those referenced by captured CUDA graphs. It does
not compare received bytes with the captured weights or provide peers itself.

### Loading Strategy Plugins

External loading strategies run after RDMA and before ServerCache by default in the shared `INFERENCE` chain. In that order, RDMA success skips the plugin's `load()`; plugin failure follows the existing recovery and fallback lifecycle. RL and SGLang's `transfer_engine` path are unchanged.

Implement `is_available`, `load`, and `rollback` in the [strategy template](../examples/plugins/mx_plugin_example.py) before enabling it. The template raises `NotImplementedError` for each method. Mount the plugin directory read-only into each worker and set:

```bash
export MX_PLUGIN_DIR=/opt/modelexpress/plugins
export MX_LOAD_PLUGIN=example
```

Set `MX_LOAD_PLUGIN_BEFORE` to insert the plugin immediately before a built-in strategy: `rdma`, `tcp`, `server-cache`, `cross_topology`, `checkpoint_seed`, `instant_tensor`, `model_streamer`, `gds`, or `default`. The default is `server-cache`. For example, `export MX_LOAD_PLUGIN_BEFORE=rdma` tries the plugin first. Built-in strategies retain their relative order. Unknown or empty target names fail before discovery or weight loading; the setting is ignored when no plugin is selected.

The directory must contain `mx_plugin_example.py`, whose no-argument `register_plugin()` returns a strategy class named `example`. No inference-engine code or `PYTHONPATH` changes are required. Multiple entries may be mounted; all are imported and validated, but only the selected class is instantiated. Entry imports, registration, and construction must not download or load weights.

Unset or empty `MX_LOAD_PLUGIN` disables discovery. An unknown selection, missing plugin directory, invalid entry, or name collision fails before weight loading.

Plugins execute inside the worker without sandboxing. Deploy trusted artifacts and restart workers to activate updates; imported modules are cached for the worker lifetime. See [External Loading Strategies](ARCHITECTURE.md#external-loading-strategies) for the interface and failure contract.

### P2P Environment Variables

`MX_SERVER_ADDRESS` is the variable ModelExpress is standardizing on for the client's gRPC server address; `MODEL_EXPRESS_URL` is deprecated and will be removed in a future release. During the transition, set both to the same value: some client paths (notably the TRT-LLM live-transfer integration) currently read only `MODEL_EXPRESS_URL`, and when both are set `MODEL_EXPRESS_URL` takes precedence. Do not drop `MODEL_EXPRESS_URL` yet.

| Variable | Default | Description |
|----------|---------|-------------|
| `MX_METADATA_BACKEND` | (required on server; `""` on client) | Server: `redis` or `kubernetes`. Client: `""`/`server`/`redis`/`kubernetes` (central server) or `k8s-service` (decentralized via K8s Service routing). |
| `MX_SERVER_ADDRESS` | `localhost:8001` | Client's gRPC server address (recommended; ignored when client uses `k8s-service` backend) |
| `MODEL_EXPRESS_URL` | `localhost:8001` | Deprecated in favor of `MX_SERVER_ADDRESS`. Still read by all client paths and still takes precedence when both are set, because the TRT-LLM live-transfer integration reads only this name. It is removed once that path reads `MX_SERVER_ADDRESS`; until then set both to the same value. |
| `MX_DISABLE_PATCHES` | `0` | Emergency escape hatch that skips all runtime compatibility patches. Set to `1`, `true`, `yes`, or `on` if a patch is incompatible with the installed engine. |
| `MX_P2P_SOURCE_SELECTOR` | `random` | P2P source-ordering policy for the RDMA load path. `random` (behavior-preserving default; local-RNG shuffle), `rendezvous_hash` (stateless deterministic spreading via HRW hashing; stable across restarts and minimally disrupted by source-set changes), `load_aware` (biases `rendezvous_hash` away from sources with high `source_load`; collapses to `rendezvous_hash` when load is 0/unset), or `topology_aware` (locality-first: prefer sources in the narrowest shared RDMA domain, rendezvous jitter as tiebreak). Unknown values log a warning and fall back to `random`. Ordering only — the `MAX_SOURCE_RETRIES=3` retry budget is unchanged. On the `kubernetes` metadata backend, `load_aware` needs the `ModelMetadata` CRD shipped with this release (`status.worker.sourceLoad`): the API server prunes fields the installed schema lacks, and Helm does not update `crds/` on upgrade, so reapply the CRD as described under [Distributed backend selection](#distributed-backend-selection) or `source_load` is silently dropped and the policy degrades to `rendezvous_hash`. |
| `MX_P2P_LOAD_WEIGHT` | `1.0` | Weight of the `source_load` penalty in the `load_aware` selector (`score = unit_hash − w · source_load`). Higher values steer more aggressively away from busy sources; `0` makes `load_aware` behave like `rendezvous_hash`. |
| `MX_P2P_RUNTIME_METRICS_URL` | *(unset)* | Optional `/metrics` URL of the co-located inference runtime (vLLM/SGLang). When set, the source's published `source_load` is `max(NIC utilization, runtime serving load)` — the runtime signal (vLLM KV-cache usage / SGLang token usage) is predictive of imminent RDMA. Unset or unreachable ⇒ NIC-only. |
| `MX_P2P_TOPOLOGY_LEVELS` | (unset) | For `topology_aware`. Comma-separated **Grove `ClusterTopology` domains**, broad → narrow, matching the cluster's `clustertopologies.grove.io` `spec.levels` order. Domains are the fixed set `region,zone,datacenter,block,rack,host,numa` (a level outside this set still works but is logged, since it would misalign this node's map with the fleet). Typical inter-node RDMA set: `region,zone,datacenter,block,rack`. Unset or empty → defaults to the full Grove order `region,zone,datacenter,block,rack,host,numa`, so `topology_aware` still ranks. It is this node's `MX_P2P_TOPOLOGY` being unset that collapses the policy to `rendezvous_hash`. |
| `MX_P2P_TOPOLOGY` | (unset) | For `topology_aware`. This node's `{domain: value}` map as JSON, e.g. `{"block":"b1","rack":"r3","host":"node7"}`, populated by the operator from the node's labels using the `ClusterTopology` domain→key mapping. Published once at registration and surfaced on `SourceInstanceRef.topology`. Unset/unparseable → this node shares no domain (rendezvous ordering). |
| `MX_P2P_TOPOLOGY_LOAD_WEIGHT` | `0.0` (falls back to `MX_P2P_LOAD_WEIGHT`) | For `topology_aware`. When `> 0`, the within-tier tiebreak becomes `unit_hash − w·source_load` (source_load read defensively), so within a locality tier selection also steers away from busy sources — composing topology- and load-aware selection. If left unset, it falls back to `MX_P2P_LOAD_WEIGHT` (the load_aware weight) when that feature is deployed, so a single knob turns on both. `0` keeps the pure rendezvous jitter. Clamped to finite `≥ 0`. |
| `MX_P2P_TOPOLOGY_DOMAIN` | (unset) | Transfer-domain policy for weights and NIXL artifacts, independent of `MX_P2P_SOURCE_SELECTOR`. Names the optional topology domain (e.g. `zone`) used for filtering and ordering sources. This node's value comes from `MX_P2P_TOPOLOGY` or the Dynamo topology mount (`DYN_TOPOLOGY_MOUNT_PATH`, default `/etc/dynamo/topology`), polled for up to 30s under `required` or `adaptive` (once per process; `preferred` reads it once without waiting) because the Dynamo operator populates the mount after scheduling. NIXL artifact publication reads topology on each background publish attempt without waiting; an unknown required value fails that attempt so the existing publisher can retry after topology arrives. Use `zone` on AWS: EFA traffic cannot cross Availability Zones. Unset disables domain filtering and same-domain priority; `adaptive` TCP retries remain enabled. |
| `MX_P2P_TOPOLOGY_ENFORCEMENT` | `required` | P2P domain enforcement and TCP retry mode. `required` drops every source outside this node's domain value (and sources that published none) before metadata fetch or transfer. If this node's value is unknown, weight loading falls through to the next strategy and NIXL artifact lookup returns a cache miss for local rebuild. Old artifact sources without published topology are ineligible under `required`. `preferred` keeps all sources but moves same-domain ones first, preserving the selector's order within each group. `adaptive` tries automatic UCX, then forced TCP. With a configured domain, UCX is limited to same-domain sources and TCP prefers them; without a domain, both use all compatible sources. See [Cross-domain model loading](#cross-domain-model-loading) for supported loads and source prerequisites. Any other value logs a warning and is treated as `required`. |
| `MX_METRICS_ENABLED` | `0` | Opt-in Prometheus metrics collector for the client. `1` enables the collectors (requires the `metrics` extra, `prometheus-client`, which the vLLM, SGLang and TensorRT-LLM engine images already provide). Off by default; selection signals are always emitted as structured logs regardless. See [METRICS.md](METRICS.md). |
| `PROMETHEUS_MULTIPROC_DIR` | (unset) | Pod-local directory shared by every rank, so one endpoint serves the merged union of all of them. **Required on any pod with more than one worker process**, and it must be set in the pod manifest: `prometheus_client` latches its value class at import, so assigning it from Python produces zero data with no error. Wipe it at the container entrypoint with `python -m modelexpress.metrics --reset`, never from worker code. |
| `MX_METRICS_PORT` | (unset) | With metrics enabled, serve a pull `/metrics` endpoint on this port. One rank per pod wins the bind and serves every rank's data; the rest re-attempt periodically so the endpoint migrates if the winner exits. |
| `MX_METRICS_PUSHGATEWAY` | (unset) | With metrics enabled, push to this Pushgateway host:port. An escape hatch for pure-batch pods; mutually exclusive with `MX_METRICS_PORT`, enforced in code, because running both double-counts every series. One push per pod, keyed on the pod UID. |
| `MX_METRICS_BIND_RETRY_SECS` | `15` | How often a rank that lost the `/metrics` bind re-attempts it, so endpoint ownership migrates when the current owner exits. |
| `MX_METRICS_SOURCE_ID_LABEL` | `0` | Restore the per-peer `source_worker_id` label on `mx_p2p_source_selections_total`, for comparing source-selection policies; it likewise gates the label on `mx_p2p_source_load`. **Benchmark runs only:** the id is `uuid4().hex[:8]` minted per process, so its label domain grows with process count over time rather than with cluster size. Point such a run at a throwaway Prometheus. |
| `MX_METRICS_SCHEME` | `""` | Optional run/scheme label, so multiple runs compare on one dashboard. On the client it is a label on `mx_build_info` **and** on every `mx_p2p_*` family; on the server it is on `mx_build_info` only. |
| `MX_POOL_REG` | `1` (`0` with `MX_VMM_ARENA=1`) | Allocation-level NIXL registration via `cuMemGetAddressRange`. Registers each unique cudaMalloc block instead of each tensor, typically 80-99% fewer registrations, without changing transfer semantics. `MX_VMM_ARENA=1` uses direct arena registration and does not require pool-reg. |
| `MX_VMM_ARENA` | `0` | Route weight allocations into a CUDA VMM arena via PyTorch's `CUDAPluggableAllocator`, then register the used arena range as one NIXL MR with dmabuf at end-of-load. Reserves 16.0 TiB of VA by default, with no physical commit until allocations are mapped. Requires torch >= 2.8 (older torch can free arena memory with `cudaFree` on `empty_cache()`) and the `modelexpress.vmm._alloc_ext` C extension to have built at install time; if either is missing, this flag is a no-op with a warning and the loader falls back to the pool-reg path. See [VMM Arena](#vmm-arena-single-mr-registration). |
| `MX_ARENA_SINGLE_MR` | `0` | Keep single-MR arena registration even when the arena spans several `cuMemCreate` handles. Only safe on transports that can register across handles (dmabuf/IB); cuda_ipc cannot, so the default falls back to per-tensor registration. See [VMM Arena](#vmm-arena-single-mr-registration). |
| `UCX_CUDA_COPY_REG_WHOLE_ALLOC` | (UCX default) | Set to `off` with `MX_VMM_ARENA=1` on any UCX predating the `cuda_copy_md` length-truncation fix (openucx/ucx#11461). Scoped to the `cuda_copy` transport; it does not affect `cuda_ipc`. |
| `MX_NIXL_BACKEND` | `UCX` | NIXL backend for GPU-to-GPU RDMA. `UCX` (default) for InfiniBand / RoCE. `LIBFABRIC` for AWS EFA — see [NIXL Backend Selection](#nixl-backend-selection). |
| `MX_NIXL_METADATA_TIMEOUT` | `120.0` | Timeout in seconds for fetching peer NIXL metadata during RDMA loading, separate from `MX_TRANSFER_TIMEOUT`. Accepts finite positive numbers, including fractions. Invalid values fall back to the default. |
| `MX_RDMA_NIC_PIN` | (unset) | Per-rank IB NIC pinning. `auto` runs a topology probe; comma-separated NIC list is an explicit override. Addresses both openucx/ucx#11259 and rail convergence, the latter measured at 4.45x on an under-provisioned pod. |
| `MX_RDMA_NIC_PIN_MIN_RATE_GBPS` | (auto, max-rate filter) | Override the auto-detect rate filter with an explicit lower bound (Gb/s). |
| `MX_UCX_DISABLE_MEM_EVENTS` | `0` | Opt-in. `1` sets `UCX_MEM_EVENTS=n` before NIXL agent creation on the UCX backend (no-op on `LIBFABRIC`), which roughly halves NIXL agent creation time by skipping UCX's mem-hook / VM-unmap tracking. Off by default because the effect is process-wide and permanent: `UCX_MEM_EVENTS` backs registration-cache invalidation for every UCP context in the process, not just ModelExpress's, so this is only safe when the process owns UCX exclusively for ModelExpress transfers. Never overrides an operator-set `UCX_MEM_EVENTS`. UCX reads this option in a shared-library constructor, so if UCX was already loaded elsewhere in the process before agent creation, setting it here can be a no-op. |
| `MODEL_EXPRESS_LOG_LEVEL` | (inherits vLLM) | Override log level for `modelexpress.*` loggers. `DEBUG` enables per-tensor checksums and adopted tensor details |
| `MX_P2P_METADATA` | `1` | Enable P2P metadata exchange (source workers only). Set to `0` to publish full metadata through a central-coordinator backend. This setting is ignored on backends that require P2P metadata, currently `k8s-service`. |
| `MX_DISABLE_DRAFT_P2P` | `0` | Set to `1` to disable draft P2P receive/publication and load from storage. Applies to SGLang NIXL and TransferEngine drafts, and vLLM NIXL drafts. This overrides `MX_ENABLE_SEPARATE_DRAFT_P2P`. Main-model P2P and cold-load shard selection are unchanged. |
| `MX_ENABLE_SEPARATE_DRAFT_P2P` | `0` | Set to `1` to enable vLLM separate-checkpoint draft P2P. This flag is vLLM-only and has no effect on SGLang. Compatible same-checkpoint MTP drafts remain enabled by default. Identity and compatibility checks still apply, with storage fallback if no compatible READY source is available. |
| `MX_METADATA_PORT` | `5555` | Base NIXL listen port. The main model listens on `MX_METADATA_PORT + device_id`. |
| `MX_WORKER_GRPC_PORT` | `6555` | Base worker gRPC port for P2P tensor and artifact manifest serving. The main model listens on `MX_WORKER_GRPC_PORT + device_id`. |
| `MX_DRAFT_PORT_OFFSET` | `10000` | SGLang NIXL draft port offset. Draft `i` adds `(i + 1) * offset` to the usual metadata and worker gRPC ports. Expose non-overlapping port ranges within 1–65535 and use the same offset on peers. Ignored by TransferEngine. |
| `MX_WORKER_HOST` | (auto-detect) | Override worker IP/hostname for P2P endpoints |
| `MX_ARTIFACT_TRANSFER` | `0` | Opt in to cache artifact transfer. The vLLM loader uses it for torch compile, Triton, DeepGEMM, TileLang, CuTe DSL, and FlashInfer JIT caches, including persistent autotune files when supported by vLLM. The SGLang NIXL loader uses the same artifact lifecycle for compatible torch compile, Triton, TVM-FFI, DeepGEMM, TileLang, CuTe DSL, and FlashInfer caches. |
| `MX_ARTIFACT_BACKEND` | `nixl` | Select exactly one artifact backend: `nixl` or `mooncake`. There is no fallback. |
| `MX_ARTIFACT_TRANSFER_CHUNK_SIZE` | `67108864` | Artifact transfer chunk size in bytes. Default is 64 MiB; maximum is 4 GiB. Larger values reduce manifest/RPC overhead but increase registered DRAM buffer memory, approximately `chunk_size * max_inflight_chunks` per source and target worker. |
| `MX_ARTIFACT_BUNDLE_ROOT` | `$TMPDIR/modelexpress-artifacts` | Staging root for tarred cache artifact bundles. |
| `MX_ARTIFACT_MOONCAKE_NAMESPACE` | `modelexpress/artifacts` | Key prefix used by the Mooncake artifact backend. |
| `MX_MOONCAKE_CONFIG_PATH` | (unset) | Optional Mooncake JSON configuration file; `MOONCAKE_CONFIG_PATH` is the fallback. |
| `MX_P2P_COLD_START` | `0` | Opt in to lease-coordinated concurrent cold starts with vLLM and a centralized Redis-backed MX server. Supports fixed non-elastic TP, PP, DP, EP and speculative decoding. TP, DP and PP have been validated on GPUs; EP has not. Prefill or decode context parallelism greater than one is rejected by the opt-in path; reload, sleep/wake and elastic EP are unsupported. |
| `MX_P2P_COLD_START_WAIT_TIMEOUT_SECS` | `600` | Maximum time in seconds for cold-start donor discovery and election before skipping RDMA and continuing with the remaining load strategies. Also caps total donor lease renewal time from acquisition. Must be positive and less than 1500 seconds; invalid values use the default. This leaves a margin below the default 1800-second Gloo timeout, but deployments with a shorter CPU process-group timeout must configure a shorter MX wait. |
| `MX_ARTIFACT_READY_URL` | engine-specific | Explicit HTTP readiness override for weights and artifacts. When unset, empty, or whitespace-only, both engines derive their health URLs from resolved serving settings. |
| `MX_ARTIFACT_READY_TIMEOUT_SECS` | `1800` | Maximum time to wait for readiness and successful artifact publication before giving up. |
| `MX_ARTIFACT_COMPILE_CONFIG_DIGEST` | `""` (unset) | Adds compile configuration as a partitioning dimension for the torch compile and kernel JIT cache (Triton, DeepGEMM, TileLang, CuTe DSL, FlashInfer; SGLang also TVM-FFI) artifact source pools. Workers that share a value discover each other's caches; workers with different values do not. Unset removes **only this dimension** — the pool is still partitioned by every other `SourceIdentity` field (model, tensor/pipeline/expert parallel size, dtype, quantization, revision, vLLM/torch/CUDA/Triton versions, GPU arch), so workers matching on all of those share one pool even when their compile configurations differ. See [Pairing workers by compile configuration](#pairing-workers-by-compile-configuration). |
| `MX_MODEL_REVISION` | (from engine config) | Override for `SourceIdentity.revision`, used to distinguish checkpoint versions in the P2P source identity. Use the exact HF commit SHA or an immutable checkpoint version matching the weights actually loaded. Also the revision a [checkpoint seed](#checkpoint-seeds-any-parallel-layout) serves and the one its workers require. This value only labels the identity: it does not pin downloads or verify weight contents. Pin the checkpoint through the engine's revision setting or an immutable storage location. Required for decentralized backends. |
| `MX_DRAFT_MODEL_REVISION` | (conditional main override, then draft config) | SGLang draft identity revision override; does not pin weights. See [draft inheritance rules](#modelstreamer-object-storage--local-disk). |
| `MX_COLD_START_FORMAT` | `auto` | Load format of the engine-native disk fallback, the last strategy in the load chain (and the vLLM loader's `download_model`/`load_weights`). `auto` keeps the engine's default, which for vLLM also accepts `.bin` and `.pt` checkpoints and loads them with `torch.load`. `safetensors` refuses those, so a checkpoint without safetensors fails with vLLM's `Cannot find any model weights` instead of being unpickled. Must be a vLLM `DefaultModelLoader` format (`auto`, `hf`, `safetensors`, `fastsafetensors`, `instanttensor`, `mistral`, `pt`, `npcache`); any other value fails at startup. vLLM only: the SGLang and TensorRT-LLM fallbacks ignore it. |
| `MX_K8S_SERVICE_PATTERN` | `mx-sources` | DNS template for the `k8s-service` backend. `{rank}` is substituted with the worker's own rank. If the resolved pattern has no `:port`, the client auto-appends `:{MX_WORKER_GRPC_PORT + rank}` (multi-GPU-per-pod shape); if it has an explicit port, that port is used verbatim (1-GPU-per-pod shape). SGLang NIXL drafts add their draft offset in either case; expose these ports on the Service. |
| `MX_K8S_SOURCE_RETRIES` | `5` | `k8s-service` backend: max retries on `FAILED_PRECONDITION` (revision mismatch during rolling updates). Each retry opens a fresh gRPC channel so kube-proxy re-picks a backend. |
| `MX_K8S_SOURCE_BACKOFF_SECONDS` | `0.5` | `k8s-service` backend: sleep between retry attempts. |
| `REDIS_URL` | `redis://localhost:6379` | Redis connection URL (Redis backend only) |
| `MX_METADATA_NAMESPACE` | `default` | K8s namespace for CRD backend |
| `VLLM_RPC_TIMEOUT` | `7200000` | vLLM RPC timeout in ms (2 hours for large models) |
| `VLLM_PLUGINS` | - | For vLLM versions older than 0.23.0, set to `modelexpress` to register the `modelexpress` and `mx` loaders. vLLM 0.23.0 and newer recognize the load format natively. |

RL initial-load, refit, and generator-source settings are listed in the [RL configuration reference](rl/CONFIGURATION.md).

**Restricting P2P to one Availability Zone.** Set `MX_P2P_TOPOLOGY_DOMAIN=zone` (enforcement defaults to `required`). On a Dynamo-managed cluster the zone needs no MX wiring: setting `spec.experimental.kvTransferPolicy` on the DynamoGraphDeployment to `{labelKey: topology.kubernetes.io/zone, domain: zone}` makes the operator copy the node's zone label onto each worker pod and project it to `/etc/dynamo/topology/zone`, which MX reads. Use `enforcement: preferred, preferredWeight: 0` there to get the mount without changing Dynamo's prefill/decode routing. Roll out in this order, because under `required` a source with no published zone is ineligible and the target silently loads from disk:

1. The server (and, for the Kubernetes backend, the CRDs). A server that predates `SourceInstanceRef.topology` drops it, so every source looks zone-less.
2. Every source, onto a client that publishes topology and with the zone mount in place. A source on a client from before topology metadata never publishes a zone.
3. Targets with `MX_P2P_TOPOLOGY_DOMAIN`. Alternatively, run `MX_P2P_TOPOLOGY_ENFORCEMENT=preferred` until every source has republished, then switch to `required`.

When `required` leaves no source although some passed the accelerator check, the client logs `No P2P source shares <domain>=...` with how many sources published no valid zone and how many are in another one. Missing, empty, and whitespace-only values count as unknown, not as another zone.

Topology values must be non-empty strings. Empty, whitespace-only, null, and
non-string JSON values are treated as unknown, not coerced into domain names.
Under `required`, equal empty values never establish a shared domain for weight
selection or NIXL artifact publication and discovery.

NIXL artifact publication checks the required local domain before preparing a
cache bundle, so retries do not repeatedly tar and checksum caches while the
domain is unknown. The final publication check remains in place to validate
the current topology after preparation. Background retries can publish once
the domain becomes available.

**Combining topology- and load-aware selection.** To rank primarily by RDMA locality *and* steer away from busy sources within each locality tier, set `MX_P2P_SOURCE_SELECTOR=topology_aware` and a non-zero blend weight (`MX_P2P_TOPOLOGY_LOAD_WEIGHT`, or just `MX_P2P_LOAD_WEIGHT` since topology falls back to it). Locality is always the primary key — a closer source outranks a farther one regardless of load; the load term only orders equidistant peers.

Each GPU worker publishes independently using its global rank (`torch.distributed.get_rank()`). No inter-worker coordination or barriers required.

### Cross-domain model loading

Enable cross-domain P2P on a target worker with:

```bash
export MX_P2P_TOPOLOGY_DOMAIN=fabric
export MX_P2P_TOPOLOGY='{"fabric":"fabric-a"}'
export MX_P2P_TOPOLOGY_ENFORCEMENT=adaptive
```

`MX_P2P_TOPOLOGY_DOMAIN` is optional. `fabric` is an operator-defined topology key;
sources advertise its value through `MX_P2P_TOPOLOGY` or the existing topology
directory. With `MX_NIXL_BACKEND=UCX`, `adaptive` selects sources as follows:

| Domain configuration | Automatic UCX | Forced TCP |
| --- | --- | --- |
| Unset or blank | All compatible sources | All compatible sources, in the same order |
| Configured, local value known | Same-domain sources only | Same-domain sources first, then other and unknown domains |
| Configured, local value unknown after the topology wait | Skipped | All compatible sources |

TCP runs when automatic UCX has no eligible source or exhausts its recoverable
attempts. Each strategy uses its own `MAX_SOURCE_RETRIES` limit and reuses the
same compatible source list. If TCP also fails, the ordinary storage loading
strategies run after recovery. Local model errors skip TCP.

The TCP context uses `UCX_TLS=tcp,cuda_copy` and `UCX_NET_DEVICES=all`, bypassing
RDMA NIC pinning and `NIXL_UCX_TLS` overrides during its creation. Its temporary
environment is restored afterward. Sources must already enable UCX TCP, advertise
reachable network addresses, and support GPU reads over TCP with their UCX build.
Enabling the target policy cannot add TCP support to an RDMA-only source.

Temporary receivers using an OS-assigned metadata port require **NIXL >=1.2.0**.
Earlier NIXL versions interpret `listen_port=0` as the fixed port 8888, which
collides across ranks. MX skips forced TCP before preparing the target model
when the loaded NIXL wheel is older or its version cannot be verified; upgrade
the CUDA-matching NIXL wheel to enable this path. Fixed-port automatic
receivers keep their existing version requirements.

This release enables `adaptive` for SGLang and vLLM main-model first loads with
CUDA and direct worker discovery. Adapters must explicitly opt in; TRT-LLM
skips P2P under `adaptive` and uses storage loading.
With `MX_NIXL_BACKEND=LIBFABRIC`, the target retains P2P through
LIBFABRIC, restricted to the domain when configured, and skips the UCX-only TCP
strategy. If no eligible source succeeds, it continues to storage loading. Draft, reload, and Service discovery
skip P2P under `adaptive` and retain storage loading. SGLang `transfer_engine`
skips peer transfer. Remote JIT cache fetching is deferred under `adaptive`;
the engine compiles locally.
`required` and `preferred` retain their existing behavior.

### Collective Refit (NCCL M2N) Topology

Four roles, and the split that decides placement is that **no weight byte crosses
the ModelExpress server**. It brokers admission, rank assignment and the NCCL
`uniqueId`; the weights move directly between trainer and generator ranks.

| Role | Count | Runs where | Needs |
|---|---|---|---|
| ModelExpress server | one endpoint | any node with network reach; for this path it needs no GPU and no fast fabric | gRPC reachable from every rank, plus a metadata backend |
| Metadata backend | one | beside the server | **Redis, required.** The collective service is only registered on a Redis backend; with the in-memory or Kubernetes backend the server starts without it |
| Trainer ranks | one per trainer GPU | inside the training job's own worker processes | the policy weights, the framework's own process group, gRPC to the server, NCCL to the generator ranks |
| Generator ranks | one per inference-engine GPU | **inside the inference engine's own worker processes** | gRPC to the server, NCCL to the trainer ranks |
| Coordinator | one | anywhere with gRPC reach | drives `start_weight_update` / publish / `finish_weight_update` on both sides in lockstep |

Five constraints bind the layout:

1. **The generator client is not separately deployable.** It has to run in the
   engine's worker processes, because the destination storage is the engine's
   and exists nowhere else. For vLLM that is a `worker_extension_cls` driven by
   `collective_rpc`; for any other engine it is whatever that engine's
   equivalent per-worker extension point is. A sidecar cannot do this.
2. **The server is off the data path,** so it does not scale with model size and
   does not want a GPU. Sizing it against the weights is the common mistake.
3. **Every rank needs two different networks:** ordinary TCP to the server for
   the control plane, and whatever NCCL needs for the data plane. They have
   different reachability requirements and are worth checking separately.
4. **Rank order inside a lane is trainers first, generators after,** and the
   server assigns it. A deployment does not choose ranks; it chooses membership.
5. **Both sides derive the same plan independently,** so both need a consistent
   view of the canonical parameter set. Deriving it from the checkpoint the two
   sides already share is the least surprising way to guarantee that.

Preflight, in this order, because each one fails in a way that does not name
itself:

1. **NCCL 2.30.7 or newer, LOADED.** `torch.cuda.nccl.version()` reports what
   torch was compiled against, not what is mapped into the process, and the
   mismatch fails inside the native reshard call rather than at import. Read it
   with `ctypes.CDLL("libnccl.so.2").ncclGetVersion()`. Where an image ships its
   own older `libnccl`, `LD_PRELOAD` the one the wheels installed.
2. **`nccl-extensions` matching the CUDA major** (`[cu12]` or `[cu13]`). A bare
   install resolves and then fails to import.
3. **gRPC from a trainer rank and from a generator rank to the server**, checked
   separately: in an inference deployment those two are frequently on different
   networks.
4. **A one-GPU-per-side reshard between the two placements you intend to use.**
   If trainers and generators will sit on different nodes, prove the data plane
   crosses that boundary before scaling anything up.

Scope of what has been measured, because the boundary matters more than the
numbers: **all ranks on a single node is exercised end to end against a live
inference engine.** Cross-node is not, and has been seen to fail below
ModelExpress inside NCCL's transport layer on at least one fabric, with one
trainer and one generator, so it is not a scale effect. More than one source
partition (pipeline stage) is supported by the protocol and has not been
exercised against a real engine.

### Collective Refit (NCCL M2N) Environment Variables

The collective refit environment variables are documented in the [RL configuration guide](rl/CONFIGURATION.md#collective-refit-nccl-m2n-environment-variables).

### NIXL Backend Selection

`MX_NIXL_BACKEND` selects the NIXL plugin used for GPU-to-GPU RDMA.
The default `UCX` covers InfiniBand and RoCE clusters. Set
`MX_NIXL_BACKEND=LIBFABRIC` on AWS EFA, where the UCX backend can
silently fall back to TCP depending on the libibverbs / EFA installer
combination on the host.

Both source and target workers must use the same backend — backends
do not interoperate. Confirm via worker logs:

```
NIXL agent 'mx-auto-worker0-...' created on device 0 (backend=LIBFABRIC)
```

### NIC Pinning (UCX Workaround)

`MX_RDMA_NIC_PIN=auto` addresses two things.

The first is
[openucx/ucx#11259](https://github.com/openucx/ucx/issues/11259), where
UCX may pick a NIC on a different NUMA node from a worker's GPU when
the IB device pool spans multiple NUMA domains; the resulting CUDA
RDMA traffic crosses the CPU interconnect and loses bandwidth.

The second is **rail convergence**, which is the one measured to cost
real throughput. UCX picks a NIC per process without knowing what the
other ranks on the host picked. On an under-provisioned pod — fewer
usable rails than GPUs, or rails allocated on the wrong socket — every
rank independently makes the same locally-correct choice and they all
land on one adapter. Measured on such a pod, with four inference GPUs
and only one allocated rail on their NUMA node:

| | per reader | aggregate |
|---|---|---|
| all four on one rail | 1.5 GB/s | 6.1 GB/s |
| one reader per rail | 6.75 GB/s | 27.0 GB/s |

Aggregate with four readers sharing was *lower* than a single reader
alone (26.1 GB/s), so throughput is destroyed rather than divided.
A refit can move the exact planned bytes and still run far below the fabric
limit. RL throughput diagnostics and the `MX_RESHARD_MIN_GBPS` threshold are
documented in the [RL configuration reference](rl/CONFIGURATION.md).

The probe runs at worker startup, walks PCIe sysfs, and computes a
**host-wide** GPU-to-NIC assignment — every rank derives the same map from
the same sysfs snapshot, so no coordination is needed — then sets
`UCX_NET_DEVICES` for its own rank before the NIXL agent is constructed.
Ranking is rail distinctness first, then PCIe depth, then NUMA locality.

The GPU set comes from the PCI listing rather than from
`torch.cuda.device_count()`, so it is the same in every rank regardless of
how the workers were launched. That distinction is load-bearing: Some multi-process workloads give each worker its own `CUDA_VISIBLE_DEVICES`;
a map built from that visible set would have each rank see one GPU, count from
zero, and pick the same rail as all of its peers — the convergence the probe
exists to prevent.

One case it cannot solve alone: if the container is device-isolated so
that only one GPU appears in the PCI listing too, there is nothing to
spread across. The probe logs a warning naming that condition rather than
reporting a one-entry map as a success; set `UCX_NET_DEVICES` or
`MX_RDMA_NIC_PIN` explicitly for those ranks.

PCIe depth is the shared-prefix length of the two devices' sysfs paths.
It separates PIX from everything else, but it cannot separate NODE from
SYS: the root complex appears in the path as `pci0000:97`, which is
filtered out as not BDF-shaped, so two devices on the same root complex
but different root ports score 0 exactly as two devices on opposite
sockets do. The NUMA term breaks the ties that leaves, which on an
under-provisioned pod is most of them — on the measured node, 15 of 16
GPU-rail pairs tied at 0.

Distinctness leads deliberately. On that pod, sharing a rail cost 4.45x
while crossing a socket cost nothing measurable (6.745 GB/s on the
affine rail against 6.747 on cross-socket ones), so ranking NUMA
locality higher trades a large loss for an unmeasurable gain. When rails
are adequately provisioned, one PIX rail per GPU, distinctness changes
nothing and each GPU still gets its closest NIC.

Recommended on any multi-GPU host, not only where the pool spans NUMA:
convergence is possible whenever ranks outnumber usable rails. Leave
unset when you manage `UCX_NET_DEVICES` per rank externally. Note the
upstream UCX fix addresses only the affinity half; the convergence half
needs a component that can see all ranks at once, so this probe remains
useful after it lands.

**Provisioning matters more than this flag, and co-tenancy drives
provisioning.** On the measured node the bad rail set was a leftover: 8
rails total, a co-tenant pod holding 4, and the 4 remaining were 3 on the
far socket plus 1 affine rail. Requesting more rails does not fix that —
it fails to schedule while the co-tenant is resident. What is needed is
for GPUs to be co-scheduled with their affine rails. The probe makes the
best of the rails a pod holds; it cannot conjure one that was never
allocated.

`MX_RDMA_NIC_PIN_MIN_RATE_GBPS` overrides the default max-rate filter
for clusters with multiple rate tiers in the compute fabric.
`MX_RDMA_NIC_PIN` also accepts a comma-separated NIC list indexed by
`device_id` for unusual topologies where the auto-probe can't infer
the mapping.

### VMM Arena (Single-MR Registration)

`MX_VMM_ARENA=1` installs a `CUDAPluggableAllocator` that routes weight
allocations issued during `initialize_model`, `load_weights`, and
`process_weights_after_loading` into a CUDA VMM arena. The arena reserves
16.0 TiB of virtual address space at startup with `cuMemAddressReserve`.
That reservation only consumes VA. It does not commit VRAM until an
allocation is mapped with `cuMemMap`, so the large default is safe on CUDA
systems with a 49-bit device VA space.

Each allocation from PyTorch maps its own physical VMM handle at the next
arena address. Frees unmap and release that handle, so replacement tensors
created during post-processing can return physical memory before the final
registration step. At end-of-load, ModelExpress registers the used arena
range once through dmabuf and publishes all tensor descriptors against
that single MR — but only when the arena is backed by a single physical
allocation. An arena that spans several `cuMemCreate` handles falls back to
per-tensor registration; see [Multi-handle arenas](#multi-handle-arenas) below.

Recommended source-worker setting:

```bash
MX_VMM_ARENA=1
UCX_CUDA_COPY_REG_WHOLE_ALLOC=off
```

`MX_POOL_REG=1` is not required for the arena path. Pool-reg still helps
non-arena deployments by deduplicating normal cudaMalloc allocations, but
arena registration bypasses the pool-reg path and calls `register_arena`
directly. The arena produces one MR for the used range regardless of the
pool-reg setting.

Set `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` on any UCX predating the
`cuda_copy_md` length-truncation fix (openucx/ucx#11461). Without it, UCX
can truncate a multi-handle VMM registration to the first physical
handle, and RDMA operations that cross into later handles fail. See the
reproducer and fix notes in this gist:
<https://gist.github.com/nicolasnoble/e0e57eb5a1b902057ae3d1df59c039cf>.

That knob covers the `cuda_copy` transport only. It has no effect on
`cuda_ipc`, which has its own multi-handle limitation described in
[Multi-handle arenas](#multi-handle-arenas) below.

#### Multi-handle arenas

A CUDA fabric/IPC handle names exactly one `cuMemCreate` allocation. UCX
cuda_ipc resolves a registered region with `cuMemRetainAllocationHandle` and
`cuMemGetAddressRange`, both of which report the allocation holding the base
pointer rather than the whole reserve. Registering a multi-allocation arena as
one MR therefore publishes an rkey covering only its first chunk, and the peer
reads past what it mapped — measured on GB200 MNNVL as a segfault in
`cuMemcpyDtoDAsync_v2` with an arena spanning 1019 chunks.

ModelExpress detects this (`live_allocation_count > 1`) and falls back to
per-tensor registration, which is correct because each arena allocation is one
handle, so every tensor lies wholly inside one. The log line names the count:

```text
register_arena: arena spans 1019 physical allocations; a single MR would publish
an rkey covering only the first, which cuda_ipc cannot address. Falling back to
per-tensor registration ...
```

`UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` does not cover this case: it applies to
cuda_copy, while the truncation above is in cuda_ipc, and UCX 1.21 has no
cuda_ipc equivalent. Upstream fixes are in flight for both sides —
[openucx/ucx#11283](https://github.com/openucx/ucx/pull/11283) for cuda_ipc and
[openucx/ucx#11461](https://github.com/openucx/ucx/pull/11461) for the
cuda_copy/dmabuf length truncation.

Set `MX_ARENA_SINGLE_MR=1` to keep the single-MR path on deployments where it
was validated, i.e. dmabuf/IB, where `ibv_reg_dmabuf_mr` does span several
handles.

### P2P Metadata Exchange

With `MX_P2P_COLD_START=1`, replica rank zero coordinates via a 60-second
Redis lease, renewed every 20 seconds. Followers check READY ranks every two
seconds. The server accepts lease terms from 1 to 600 seconds; this limits each
term. The configured cold-start wait timeout also caps total donor renewal time
from acquisition, after which the donor attempts to release the lease. The lease
may also be released earlier after READY ranks are discovered. Transient discovery
and election RPC failures are retried for up to three seconds after the first failure,
within the overall wait deadline.
If coordination fails or the configured cold-start wait timeout expires, the replica's workers skip the
built-in RDMA strategy and continue through the remaining loading strategies;
successful loads can still be published as peers. Plugins are unaffected, and
multiple replicas may then load from storage concurrently. Subsequent strategy
selection and runtime failures are not coordinated across workers and can still
prevent startup. The timeout starts after worker-group validation; it does not
bound collective operations or subsequent model loading. A donor can continue
loading after its lease is released or expires; it is not fenced from publishing,
and another donor can load from storage concurrently. The lease is scoped to source identity, not accelerator
compatibility, and the normal load strategy can fall back to object storage.
Election runs at weight loading and does not prevent earlier downloads. For
server-backed, non-shared storage, set `MODEL_EXPRESS_NO_SHARED_STORAGE=1`
and configure the MX server so the vLLM loader leaves weight acquisition to
the strategy chain. Metadata may still be fetched before election.

On UCX/RC deployments where short GPU reads are emulated in the source process,
peer reads during CUDA graph capture can invalidate capture. Operators may set
`UCX_RC_MLX5_TX_INLINE_RESP=0` and `UCX_PROTO_EMULATION_ENABLE=n` for affected
configurations, or explicitly defer publication using `MX_ARTIFACT_READY_URL`.
Validate UCX protocol selection and performance for the deployment.

P2P metadata exchange is enabled by default. Source workers expose their own per-worker gRPC `WorkerService` (the `WorkerGrpcServer` on `MX_WORKER_GRPC_PORT`) and their NIXL agent metadata directly on the worker's NIXL listen thread (`MX_METADATA_PORT`). Targets fetch tensor manifests or artifact manifests directly from the source worker rather than pulling them through the central store. For file-backed cache artifacts, targets call `PrepareArtifactChunk` and `ReleaseArtifactChunk` while bytes move through NIXL into target-local staging, then install the staged artifact into the runtime cache directory. The division of responsibility depends on which metadata backend is in use:

RL generator peer leases and in-place update safety are described in the [RL refit architecture](rl/ARCHITECTURE.md#generator-peer-lease-behavior).

- **Central-coordinator backends (`redis`, `kubernetes`):** the source publishes only a lightweight pointer (its `worker_grpc_endpoint` and NIXL listen address) to the central server, and targets use that pointer to connect directly to the source for the MB-scale data. Set `MX_P2P_METADATA=0` to publish full tensor metadata (NIXL blobs + tensor descriptors) to the central server instead. Targets auto-detect which mode a source is using based on whether `worker_grpc_endpoint` is populated in the server's metadata; no configuration is needed on the target side.
- **`k8s-service` backend:** auto-enabled for tensor metadata. The backend declares itself decentralized (via a class attribute `REQUIRES_P2P_METADATA = True`), so the client forces the P2P tensor path regardless of the env var. Deployers don't need to set `MX_P2P_METADATA` themselves. If the env var is explicitly set to `0` alongside this backend, the client logs a warning that the setting is ignored but otherwise proceeds correctly. File-backed artifact transfer currently requires a central-coordinator backend (`redis` or `kubernetes`) because `k8s-service` does not yet publish `artifact_source` discovery metadata.

Set `MX_METADATA_PORT` and `MX_WORKER_GRPC_PORT` to fixed ports when running in K8s (port 0 picks an ephemeral port). Set `MX_WORKER_HOST` if the pod IP auto-detection doesn't produce a routable address.

The main model listens on `base + device_id` for each setting, reserving `base` through `base + num_local_devices - 1` (for example `5555`–`5562` for NIXL on an 8-GPU node). Each SGLang NIXL draft shifts both ranges by `(draft_model_idx + 1) * MX_DRAFT_PORT_OFFSET`. Keep these ranges clear of each other and of other services in the pod, such as the inference engine's ZMQ or HTTP ports. If a port is already taken, the worker logs the setting, device, and any session offset and continues without P2P serving.

Worker metadata endpoints may use DNS hostnames or numeric IPv4/IPv6 addresses.
Before fetching NIXL metadata, the client resolves hostnames using the system
resolver and selects the first IPv4 or IPv6 address in resolver order; it does
not retry other addresses if the connection fails. Numeric addresses bypass
DNS, bracketed IPv6 literals are normalized, and IPv6 scope IDs are preserved.
DNS failures are reported before calling NIXL. IPv6 socket metadata exchange
requires a NIXL build containing
[IPv6 support from PR #2236](https://github.com/ai-dynamo/nixl/pull/2236).

### Artifact Transfer Backends

Set `MX_ARTIFACT_TRANSFER=1` on source and target workers. The vLLM and SGLang
NIXL loaders install compatible artifacts before model initialization, then
schedule publisher threads after successful load. Each publisher waits for
readiness and for the cache file count, total size, and max mtime to settle
before sealing the artifact.

`MX_ARTIFACT_BACKEND=nixl` is the default. It uses worker discovery,
manifest/chunk RPC, and NIXL data transfer, and therefore requires
`MX_P2P_METADATA=1` plus a central metadata backend (`redis` or `kubernetes`).

Unsupported backend values produce a warning and skip artifact transfer.

`MX_ARTIFACT_BACKEND=mooncake` uses a shared Mooncake store instead. Install a
package that exposes `mooncake.store`, configure at least
`MX_MC_METADATA_ADDR` and `MX_MC_MASTER_SERVER` (or provide
`MX_MOONCAKE_CONFIG_PATH`), and optionally set `MX_MC_PROTOCOL`,
`MX_MC_DEVICE_NAME`, and `MX_ETCD_*` credentials. This backend does not contact
the MX server and does not require `MX_P2P_METADATA`. See
[`CONFIGURATION.md`](CONFIGURATION.md#artifact-transfer) for all settings.

Mooncake repair owners stop starting further repair operations when their
marker reaches the same ten-minute deadline used for takeover. The deadline
is checked before deletion, on each deletion retry, and before uploading.
These checks are best-effort, not atomic fencing against a paused owner.

vLLM publishes torch compile (`VLLM_CACHE_ROOT/torch_compile_cache`), Triton (`TRITON_CACHE_DIR`, or `~/.triton/cache`), DeepGEMM (`DG_JIT_CACHE_DIR`, or `VLLM_CACHE_ROOT/deep_gemm`), TileLang (`TILELANG_CACHE_DIR`, or `~/.tilelang/cache`), CuTe DSL (`CUTE_DSL_CACHE_DIR`, or `$TMPDIR/<user>/cutlass_python_cache`), and FlashInfer (`FLASHINFER_WORKSPACE_BASE/.cache/flashinfer`, or `~/.cache/flashinfer`) caches. The FlashInfer artifact also includes vLLM's persistent autotune directory from `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, or `VLLM_CACHE_ROOT/flashinfer_autotune_cache` when unset; ModelExpress does not change either path.

SGLang's NIXL loader publishes torch compile (`TORCHINDUCTOR_CACHE_DIR`, or PyTorch Inductor's runtime `cache_dir()`), Triton (`TRITON_CACHE_DIR`, or `~/.triton/cache`), TVM-FFI (`TVM_FFI_CACHE_DIR`, or `~/.cache/tvm-ffi`), DeepGEMM (`SGLANG_DG_CACHE_DIR`, or `~/.cache/deep_gemm`), TileLang (`TILELANG_CACHE_DIR`, or `~/.tilelang/cache`), CuTe DSL (`CUTE_DSL_CACHE_DIR`, or `$TMPDIR/<user>/cutlass_python_cache`), and FlashInfer (`FLASHINFER_WORKSPACE_BASE/.cache/flashinfer`, or `~/.cache/flashinfer`) caches. The FlashInfer artifact also includes SGLang's persistent autotune directory from `SGLANG_CACHE_DIR/flashinfer/autotune`, or `~/.cache/sglang/flashinfer/autotune` when unset. SGLang runs that autotuner only for eligible FlashInfer MoE or FP4 backends; DeepGEMM + DeepEP does not produce an autotune cache. SGLang's Mooncake TransferEngine selection for model weights is independent of `MX_ARTIFACT_BACKEND`; its TransferEngine model-loading mode remains weight-only, while the NIXL loader can use either artifact backend.

Artifacts are sealed as tar archives holding regular files and directories
only. Symlinks in a cache directory are left out of the archive rather than
followed or copied verbatim, because engines treat them as derived state and
rebuild them on demand: FlashInfer, for example, relinks each
`trtllmGen_*_export` include path to its cubin directory on every JIT module
lookup, so a link carried across pods would be deleted and recreated anyway.
Skipping one costs the link entry alone -- neither the packaging walk nor tar
descends through a symlinked directory, so no subtree is lost. A link that
resolves inside the cache root is logged at debug (its target is archived under
its real path); a link that leaves the root or dangles is logged as a warning
naming the paths. Symlinks never fail an artifact publish.

#### Pairing workers by compile configuration

A torch compile cache is only reusable by a worker whose compile configuration
matches the one that produced it. vLLM enforces this itself: it derives its own
cache directory name from a hash that includes scheduler and compilation
settings, so a worker started with a different `--max-num-batched-tokens` or
`--max-model-len` looks in a different directory and recompiles from scratch.

ModelExpress cannot reproduce that hash at load time — part of it depends on
files traced by Dynamo, which are only known after compilation. Artifact
discovery therefore keys on `MX_ARTIFACT_COMPILE_CONFIG_DIGEST`, and **that
variable is unset by default**.

The source pool is still partitioned by every other `SourceIdentity` field, so
workers differing in model, parallelism sizes, dtype, quantization, revision,
vLLM/torch/CUDA/Triton version, or GPU architecture never see each other's
caches. What an unset digest removes is **only the compile-configuration
dimension**: workers matching on all of the above land in one pool even when
their compile settings differ, so one can be handed a cache built under a
different compile configuration. The bytes transfer and install successfully;
vLLM then ignores them and recompiles. The result is wasted transfer, not
incorrect output.

That single missing dimension is exactly the one that separates prefill from
decode in a disaggregated deployment — the two roles otherwise agree on every
field above.

Set the variable to a distinct value per compile configuration whenever a
deployment runs more than one — most commonly prefill and decode workers in a
disaggregated setup, which differ in `max_num_batched_tokens`:

```yaml
# prefill workers
- name: MX_ARTIFACT_COMPILE_CONFIG_DIGEST
  value: "prefill-mnbt8192"
# decode workers
- name: MX_ARTIFACT_COMPILE_CONFIG_DIGEST
  value: "decode-mnbt1024"
```

The value is opaque to ModelExpress; it only has to be equal across workers that
should share caches and different across those that should not. Note that this
partitions the pool but does not by itself make prefill and decode share a
cache — they cannot, because vLLM's own cache keys already differ.

The same digest partitions the kernel JIT caches (Triton, DeepGEMM, TileLang,
CuTe DSL, FlashInfer, and SGLang's TVM-FFI). Their files are keyed per kernel,
so a bundle from another compile configuration is never wrong, but it can be
incomplete: which kernels a worker JIT-compiles follows its configuration, most
visibly `max_num_batched_tokens`, which bounds the GEMM shapes DeepGEMM warms up.
A prefill worker that installs a decode worker's DeepGEMM bundle reuses the
smaller shape set and compiles the rest at startup. With the digest set per
compile configuration, each worker installs only bundles produced under its own.

To check whether a transferred cache was actually used, look for the
effectiveness line the vLLM loader emits once the engine is up:

```text
vLLM selected torch.compile cache directory <path>, which ModelExpress installed
```

A `WARNING` naming a different directory means the installed artifact was inert
and this worker recompiled — the signal that the pool needs partitioning. You
can confirm independently by comparing the `Using cache directory:` hash that
each worker logs.

In multi-node deployments, the artifact key includes the framework `node_rank`,
so each target node selects the corresponding source-node artifact without
making it worker-specific. For NIXL, that rank is carried in artifact metadata;
artifact discovery requires a central coordinator (`redis` or `kubernetes`),
and Kubernetes deployments must use the matching `ModelMetadata` CRD containing
`status.worker.artifactSource.nodeRank`. Mooncake includes the same rank in its
deterministic object key and needs no MX metadata record.

#### Artifact startup readiness

`MX_ARTIFACT_READY_URL` remains an optional HTTP(S) override. When unset, empty,
or whitespace-only:

- vLLM probes its resolved HTTP host and port, including CLI/config-file
  overrides. For example, `vllm serve MODEL --port 8001 --load-format modelexpress`
  probes `http://127.0.0.1:8001/health` without another setting.
- SGLang probes its resolved HTTP listener without plugin hooks. Python follower
  nodes use their local plain-HTTP health listener, including when the head uses
  TLS. Rust listener placement follows SGLang's native helper.

Both paths wait for cache files to settle. Weight-metadata policy is unchanged.
Startup completion does not cover specializations compiled by later requests.

vLLM carries the parsed endpoint to workers through its general-plugin
compatibility adapter, without changing source identities or compilation-cache
hashes. Wildcard bind hosts become loopback addresses. TLS selects HTTPS with
normal certificate verification. Without serving configuration, the fallback
is `http://127.0.0.1:8000/health`; this also applies when compatibility patches
are disabled. UDS, gRPC-only serving, dynamic ports, and custom frontends require
an explicit reachable HTTP(S) URL. Headless workers retain head-address routing.
SGLang needs no runtime compatibility patch for listener discovery. Its fallback
is `http://127.0.0.1:30000/health`; TLS uses normal certificate verification.
No vLLM worker extension or endpoint plugin is required. Worker-local readiness
is supplied through `LoadContext.artifact_ready_fn`; the artifact layer adds cache
settling and keeps publication closed if the callback is missing. The serialized
URL travels in `model_loader_extra_config` through a single CLI-conversion
wrapper; MX removes its key from copies passed to native loaders.
Automatic discovery only attaches metadata for MX loaders while artifact
transfer is enabled and no explicit URL is set. Unsupported hook shapes, missing
parsed arguments, or read-only configuration are logged; use
`MX_ARTIFACT_READY_URL` when discovery cannot run.

#### Multi-node readiness

SGLang's inferred local follower health listeners are probed locally. The
following head-address routing applies to other loopback health URLs.

Only the head node of a multi-node engine serves HTTP; the others run headless
(for vLLM, `--headless`, which starts the executor and no API server), so a
pod-local address such as `http://127.0.0.1:9090/health` can never be satisfied
there. Those nodes would never publish, leaving no source with `nodeRank=N` for
node N of a target replica to install.

The client therefore rewrites a **loopback** readiness host onto the head's
address, keeping the configured port and path; a configured **non-loopback**
host is used verbatim. The head address comes from the engine's own
distributed-init address (for vLLM, `parallel_config.master_addr`, populated
from `--master-addr` by the orchestrator), falling back to
`LWS_LEADER_ADDRESS`. Since the distributed process group is already
established through that address, no extra configuration is needed: the shipped
multi-node examples work unchanged with their loopback `MX_ARTIFACT_READY_URL`.

Cache artifacts may contain executable code. Transfer checksums detect corruption
but do not authenticate the publishing replica or attest the artifact. Enable
artifact transfer only within a trusted deployment, and network-isolate the MX
server, worker gRPC endpoints, and Mooncake store from untrusted clients.
ModelExpress does not currently sign cache artifacts.

RL refit also uses plaintext trainer metadata and checksum RPCs; keep its server and worker endpoints on a trusted, isolated network. See [RL security and protocol upgrades](rl/ARCHITECTURE.md#rl-protocol-trust-and-upgrades).

Canonical S3 publication, full-checkpoint caching, and the example S3 fixture are described in the [RL refit architecture](rl/ARCHITECTURE.md#canonical-s3-checkpoint-publication-and-cache-operations) and [S3 delta guide](rl/S3_DELTA_WEIGHT_REFIT.md).


### Server-Backed Model Cache (No Shared Storage)

For workers that cannot reach the Hugging Face Hub themselves, ModelExpress Server can act as the only route to the model. The worker asks the server for repository files; the server downloads the model once on a cold miss and serves every later worker from its own cache.

Weights and everything else are fetched at different times. Config, tokenizer, and index files arrive before the engine starts, because the engine resolves the model path (and fails offline) long before any weight loader runs. Weights stay behind the strategy chain, so a live P2P source is still the first choice and the server is only asked after `RdmaStrategy` finds nothing. Fetching metadata early does not weaken P2P-first — no weight moves on that path.

Enable it on the worker:

```yaml
MODEL_EXPRESS_URL: http://<model-express-service>:8001
MODEL_EXPRESS_NO_SHARED_STORAGE: "1"
MODEL_EXPRESS_CACHE_DIRECTORY: /home/dynamo/.cache/huggingface/hub
HF_HUB_CACHE: /home/dynamo/.cache/huggingface/hub
HF_HUB_OFFLINE: "1"
```

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_EXPRESS_NO_SHARED_STORAGE` | `0` | Fetch repository files from ModelExpress Server. When unset, nothing changes: no extra RPCs and no change to P2P or local loading. |
| `MODEL_EXPRESS_URL` | unset | ModelExpress Server address. Required together with the switch above; without an address the feature stays off. |
| `MX_SERVER_ADDRESS` | unset | Alternative spelling of the server address, accepted for parity with the P2P client. Either variable satisfies the requirement. |
| `MODEL_EXPRESS_CACHE_DIRECTORY` | `HF_HUB_CACHE` | Where the worker installs snapshots. Point it at the same path as `HF_HUB_CACHE` so the engine reads what ModelExpress wrote. |
| `MODEL_EXPRESS_TRANSFER_CHUNK_SIZE` | `1048576` | gRPC file-stream chunk size in bytes. Values outside 1..`MAX_CHUNK_SIZE` fall back to the default rather than failing startup. |

Requirements and limits:

- ModelExpress Server needs a writable cache directory, egress to Hugging Face, and `HF_TOKEN` for private repositories. The worker needs none of these.
- The server must be from a release newer than v0.5.0 — the first generation that keys registry entries on the weight mode. The metadata phase claims a metadata-only download; an older server records that claim against the model name alone, which marks the model complete, so the weight phase finds nothing left to fetch and the worker falls through to a native load that an offline pod cannot perform.
- Mount the cache path as a volume shared by every container that touches it. Without a volume the snapshot lands in the container's writable layer, invisible to other containers and lost on restart.
- A pinned revision is honoured. On a metadata cache miss, the engine's `revision` — a commit hash, a branch, or a tag — is what the server is asked for, and the snapshot is installed so that the engine's own offline lookup finds it: under `snapshots/<commit>/`, plus a `refs/<revision>` entry unless the requested revision is already the commit hash, which resolves by directory name. A pin for anything other than `main` leaves `refs/main` untouched, so it cannot misdirect a later unpinned resolution in this worker or the next one sharing the cache. A server that does not confirm the requested revision fails the install rather than quietly serving its default — one predating pinned-revision support reports no revision at all, and a commit hash that resolves to a different commit is refused outright. This requires `MODEL_EXPRESS_CACHE_DIRECTORY` and `HF_HUB_CACHE` to be the same path, as above.
- Successful revision-confirmed metadata installs attempt to persist a private inventory in `models--<org>--<name>/.modelexpress-metadata/<commit>.json`, next to (not inside) `snapshots/`. Preserve this directory when persisting the cache. A lowercase 40-hex commit request can reuse a complete inventory without contacting the server, creating an RPC stub or acquiring the repository lock, even when another process holds that lock for a cold mutable-ref request. The reader rechecks all recorded file sizes and safe cache paths; it does not assume a particular tokenizer file format. Such a hit writes no refs and fetches no weights.
- Sidecar persistence failures, including reserved-name collisions, symlinks, read-only storage and a full device, emit a warning but do not fail metadata that has already been validated and published or reused. Conflicting directory-name entries and non-regular inventory targets are left untouched. Invalid manifests or incomplete metadata remain errors. Without a valid inventory, repeated prefetch calls may repeat RPCs or streams; a remembered directory is not enough for memo reuse.
- Branches, tags, uppercase hashes and requests without a revision still use server confirmation in the metadata installer. An inventory-less cache takes its existing RPC path; a confirmed manifest can promote an already complete snapshot without retransmitting it. Missing, partial, dangling or malformed cache entries are not inventoried warm hits, and invalid or unreadable inventories emit diagnostics. An unconfirmed legacy response can still install metadata, but cannot create an inventory that bypasses later pin confirmation.
- `ServerCacheStrategy` specifically preserves the old weight path for an existing standard snapshot directory with no inventory: it does not introduce a metadata pin RPC before `install_weight_files`. This permits legacy servers that do not confirm a revision, and retains the weight client's pinned-RPC-error fallback and stream commit check. This is a legacy weight target, not a claim of complete metadata. A missing directory, an invalid inventory, or missing metadata covered by an inventory still requires strict metadata recovery; directory existence cannot hide those failures.
- The weight phase pins to the commit its snapshot is named after, so a server whose default revision has moved past that snapshot serves the snapshot's own weights instead of failing the phase; when the pinned call fails with a `grpc.RpcError` (resolving a pin needs the Hub, and its failure takes this shape) it degrades to the unpinned request — a download failure the server reports through the status stream is raised, not retried. Weights whose commit differs from the local snapshot directory are refused rather than mixed in.
- The weight phase writes into the snapshot root the engine resolved, not into whichever root this worker would default to. Without shared storage the two are not always the same: a multi-node engine resolves the model on one node and loads weights in an `EngineCore` process on another, which receives a standard snapshot path it has nothing at. That path carries both the cache root and the commit, so the shared metadata helper restores that exact missing snapshot before the server-cache strategy installs weights. Existing inventoried snapshots are revalidated; existing inventory-less directories retain the legacy weight-target behavior described above. Ordinary local and nonstandard paths keep their previous behavior.
- Inventory validation does not add an earlier engine lifecycle hook. Metadata recovery in the server-cache strategy still runs after a P2P miss; it does not by itself guarantee tokenizer or processor files are present during earlier initialization in an isolated Core or worker filesystem. The existing integration or storage setup must make those files available at the time they are consumed.
- `MX_MODEL_REVISION` does not pin anything. It labels the worker's P2P source identity and accepts any string, including one that names no Hugging Face revision at all. Pin through the engine's own revision setting instead.
- Outside the inventoried immutable-pin shortcut, reusing a local snapshot requires the server to name its revision. A server that already holds an unpinned model may answer without naming one, so the worker restreams metadata rather than assume the copy on disk is current. A metadata inventory records paths and sizes, not content hashes that detect equal-size modifications.
- On a cold server the metadata phase waits only for the non-weight files. The weights are downloaded later, and only if P2P found no source. The server keys its registry entry on the weight mode, so the metadata-only request does not mark the model complete.
- The server dedups the upstream download but not the per-worker stream. Concurrent workers on a cold model all wait on one Hugging Face fetch, then each streams its own copy, so N replicas starting together cost N x model size in server egress. Size the server's network accordingly, or stagger large rollouts.
- An unreachable server costs about 20 seconds per worker before loading falls through to the next strategy. That is the TCP connect timeout; a shorter deadline would abort legitimate cold-cache downloads, which can take minutes.

### Checkpoint Seeds (Any Parallel Layout)

P2P RDMA needs a READY source with the same model, engine and parallel layout, because a source publishes its own post-processed shards. A checkpoint seed removes that condition: it holds the checkpoint's raw safetensors bytes in host memory and serves them over NIXL, and each worker streams every tensor into GPU staging and hands it to the engine's own loader, which shards, fuses and post-processes exactly as it does for files read from disk. One seed therefore serves workers of any tensor, expert or pipeline layout, and any model architecture or quantization format the engine can load from disk. It needs no GPU memory and no running engine.

Start a seed on a node with an RDMA NIC that the workers can reach:

```bash
python -m modelexpress.checkpoint_seed --model-path /models/Qwen3-30B-A3B --port 19500
```

It reads the files listed in `model.safetensors.index.json` (every `*.safetensors` file when there is no index) into host memory, registers them with NIXL as DRAM, and logs `CHECKPOINT_SEED_READY url=...` when the manifest is served at `/manifest`. A checkpoint larger than one node's memory is split across seeds with `--shard i/n` on each of `n` nodes; workers list all of them. `--ready-file PATH` writes the URL to a file once serving, for orchestrators. `--revision` names the immutable checkpoint version served; it defaults to `MX_MODEL_REVISION`, else the commit of a Hugging Face snapshot directory (`.../snapshots/<commit>`).

Point workers at the seeds:

| Variable | Default | Description |
|---|---|---|
| `MX_CHECKPOINT_SEED_URLS` | unset | Comma-separated seed URLs (`http://host:port`). Enables the checkpoint-seed strategy, which runs after P2P RDMA and server cache and before InstantTensor. |
| `MX_CHECKPOINT_SEED_STAGING_BYTES` | `4294967296` | GPU staging per worker, split into two buffers so the next read overlaps the loader. Raised automatically to hold the largest tensor the worker reads; released when loading finishes. |

Each worker transfers only the tensors its engine would read from disk. On vLLM that excludes weights the model marks unused (for example the vision tower under `--language-model-only`) and, when `--enable-ep-weight-filter` is set with expert parallelism, the routed experts other ranks own; other engines read the whole checkpoint and keep what their layout needs. A draft loads from the seeds only when it shares their checkpoint, as an MTP draft does: its local checkpoint must match the seeds' fingerprint, and its engine must select the draft's own tensors (on vLLM, the MTP layers the draft model keeps); any other draft falls through to the next strategy. Before any read, the worker checks what the seeds serve. When the engine's weight directory (its weights override, else its model path) is a local directory holding the checkpoint's files, the worker compares their names and safetensors headers with the seed's fingerprint; with a Hub model ID or no local weight files there is nothing to compare. Headers cannot tell two fine-tunes of one model apart, so the worker also compares revisions: its own is `MX_MODEL_REVISION`, else the snapshot commit of its local model directory, else the engine's revision when it is a full commit hash (a branch or tag can move). A worker that knows its revision refuses seeds that serve another one or none; a worker that does not know it trusts the seeds and logs a warning. All seeds must serve the same revision. The worker also refuses an incomplete set of seeds: every seed declares a complete raw checkpoint and lists its files, each file must be served by one of the seeds in `MX_CHECKPOINT_SEED_URLS`, and each tensor by exactly one file. The manifest endpoint has no authentication and exposes memory registration metadata: run seeds only on trusted networks.

### Cross-Topology Loading (Experimental)

A checkpoint seed holds raw bytes in host memory, so every worker still post-processes the whole model. Cross-topology loading starts a worker from a running vLLM engine with a different tensor or expert parallel layout instead. A routed expert's row in an expert-parallel MoE parameter is the same bytes in any layout, so the worker reads each of its experts GPU to GPU from the source rank that holds it, after post-processing, and skips their load and transform. Every other tensor streams from the sources' host memory through the engine's own loader, as from a checkpoint seed.

Each expert-parallel rank of the source publishes itself after its engine has loaded, with `modelexpress.engines.vllm.cross_topology.publish_vllm_source(model, model_path, port_base, vllm_config)`, which serves a manifest of kind `hybrid` at `http://<host>:<port_base + rank>/manifest`. The rank's share of the non-expert tensors is read from the checkpoint into pinned host memory; its routed-expert parameters are registered where they are. There is no command-line entry point yet; call it from the worker process and pass the worker's `vllm_config`. Targets read the experts from the source's GPU memory while it serves, so the source must not reload or update its weights. When the engine runs with sleep mode, EPLB or weight offloading, or its configuration is unknown, the source cannot rule that out and serves every tensor, the routed experts included, from host memory instead. Each publication carries the checkpoint revision (resolved as for a [checkpoint seed](#checkpoint-seeds-any-parallel-layout)) and a generation that is new every time a source starts.

| Variable | Default | Description |
|---|---|---|
| `MX_CROSS_TOPOLOGY_URLS` | unset | Comma-separated source URLs, one per expert-parallel rank of the source engine. Enables the cross-topology strategy, which runs before the checkpoint-seed strategy. |
| `MX_CROSS_TOPOLOGY_PEER_PORT` | `0` | First of one localhost port per GPU on the node. When set, the node's workers split the non-expert tensors: each pulls one share from the sources into its own routed-expert parameters, which are not loaded yet, and reads the others' shares from its peers over NVLink, so the sources serve each byte once per node instead of once per worker. Sharing allocates no GPU memory, and the experts overwrite the shares once every peer has read them. A tensor larger than the largest expert parameter (for example the embedding) is still read from the sources by every worker. Every GPU of the node must run a worker of the same engine with sharing on, since the peer count is the node's GPU count from NVML: a node with an idle GPU or another engine waits for the missing peers until a 10-minute timeout and then falls through to the next strategy. The workers must also hold the same number of local experts each; otherwise their plans differ and they fall through at once. A worker that fails tells its peers, so the others fall through without waiting for the timeout. `0` reads every tensor from the sources. |

The worker refuses sources that are not one complete set of ranks serving one checkpoint and revision, whose expert layout (row size, shape or dtype per parameter) differs from its own, or whose expert kernel differs: another MoE layer or quantization method class, other code converting the weights for the selected MoE backend, another routed precision (the DeepGEMM MegaMoE weight format), another scale format (DeepGEMM UE8M0 scales, block size), or another installed version of vLLM, SGLang, DeepGEMM or FlashInfer. It does so before it changes any weight, since raw expert rows are only valid in the kernel layout that produced them. All workers of the engine vote before any read: when one cannot use the sources, or the workers saw different generations because a source restarted, they all fall through to the next strategy. Experts are read GPU to GPU in operations of at most 1 GiB, one per source at a time, and each round completes before the next is posted; node peers share no chunk larger than that, so those are read from the sources. Experts move GPU to GPU only in MoE layers that expose vLLM's EPLB expert views (`get_expert_weights()`, `experts_start_idx`, `num_local_experts`, `num_experts`) with contiguous, non-redundant local experts and EPLB off, as vLLM's DeepGEMM MegaMoE layer does; the target post-processes before the experts arrive, so those views must already be in their final layout. A source whose model has no such layer (a dense model, or a MoE backend without these attributes), or whose layers split each expert across tensor-parallel ranks (tensor parallelism without expert parallelism), serves its routed experts as checkpoint bytes, and the worker loads them through its own loader as from a checkpoint seed. So does a source whose checkpoint names no tensor per routed expert (fused expert tensors). A worker with such layers loads every expert the same way from a source that serves none GPU to GPU. A worker whose expert layers differ from the sources' refuses them and falls through to the next strategy. A model that mixes the two kinds of MoE layer serves every routed expert as checkpoint bytes, as if it had no layer with the views, since the routed experts of the other layers would otherwise not be served. The checkpoint-seed strategy refuses every `hybrid` manifest, since it lists no checkpoint files: list the sources in `MX_CROSS_TOPOLOGY_URLS`, not `MX_CHECKPOINT_SEED_URLS`. The strategy serves cold loads only: the main model, and a draft that shares its checkpoint (an MTP draft), which takes its own tensors as checkpoint bytes, without node sharing, and refuses sources that serve routed experts GPU to GPU, since those do not include the draft's. The manifest and peer endpoints have no authentication and expose memory registration metadata: run them only on trusted networks.

Use NIXL 1.6.0 or later on the workers. Older NIXL bundles a UCX whose CUDA IPC cache keeps each source's GPU memory mapped in the worker until the worker exits, so a source that stops does not return its GPU memory. The strategy logs a warning when it loads an older NIXL.

### InstantTensor (Fast Local Safetensors)

InstantTensor loads the model's own safetensors directly onto CUDA using distributed loading, pipelined prefetching, and direct I/O, with GPUDirect Storage when the hardware supports it. It follows server-backed loading, cross-topology loading and checkpoint seeds in the fixed chain: when no peer source is already serving, ModelExpress tries server cache first when no-shared-storage mode is enabled, then cross-topology loading when `MX_CROSS_TOPOLOGY_URLS` is set, then checkpoint seeds when `MX_CHECKPOINT_SEED_URLS` is set, then uses InstantTensor when eligible before falling back to ModelStreamer, GDS, or the native loader. Unlike ModelStreamer it needs no `MX_MODEL_URI`; it reuses vLLM's built-in `--load-format instanttensor` path, so the engine resolves the model's weight files (downloading from the Hugging Face Hub into the local cache first if they are not already local). When `MX_MODEL_URI` is set, to an object-store URI or a local path, ModelExpress skips InstantTensor and tries ModelStreamer for that source. If ModelStreamer is unavailable or fails, the chain continues to GDS or the native loader; InstantTensor is not a fallback in that case.

The strategy is enabled by default. The `instanttensor` package is a core dependency on Linux (installed automatically alongside `runai-model-streamer`), so no extra install step is needed. The strategy activates on a CUDA device **when the engine adapter implements the InstantTensor capability**. Currently only the vLLM adapter implements it; on engines that do not (for example SGLang today), the strategy falls through even when `instanttensor` and a CUDA device are available. If the package is unavailable (for example on a non-Linux platform) the chain simply skips to the next strategy.

| Variable | Default | Description |
|----------|---------|-------------|
| `MX_INSTANT_TENSOR` | `1` | Enable the InstantTensor strategy. Set to `0` to disable it and fall through to ModelStreamer/GDS/native loading after any eligible server-cache path. |

InstantTensor also honors its own `INSTANTTENSOR_BACKEND` environment variable (`URING`, `AIO`, `CUFILE` for GDS, `MMAP`) for selecting the I/O backend; ModelExpress passes it through unchanged.

When a vLLM image sets `max_split_size_mb=20` during loading, ModelExpress temporarily uses 21 MiB while consuming InstantTensor weights and restores all runtime allocator settings afterward. Images already using 21 MiB are unchanged. This avoids accumulation of unused 20 MiB blocks during InstantTensor loading without requiring an updated vLLM image.

### ModelStreamer (Object Storage & Local Disk)

ModelStreamer reads safetensor ranges concurrently through a bounded CPU staging buffer and pipelines completed tensors into the inference engine while later reads continue. It supports S3, GCS, Azure Blob Storage, and local filesystem (PVC) paths. This storage-loading path does not require P2P by itself. If the same deployment also enables ModelExpress P2P metadata and RDMA resources, later replicas can receive weights from an already-loaded source instead of streaming from storage again.

All storage backends (S3, GCS, Azure) are included as core dependencies — no extra install step needed. The client requires `runai-model-streamer>=0.18.0`. An image that installs the client with `--no-deps` keeps the streamer from its base image; with an older streamer, a local `MX_MODEL_URI` load can be slower than InstantTensor, so upgrade the streamer in such images. For main loads, the strategy activates when `MX_MODEL_URI` is set. SGLang drafts use the URI rules below. See [`../examples/model_streamer_k8s/`](../examples/model_streamer_k8s/) for Kubernetes examples, including the Azure Blob recipe.

**General configuration:**

| Variable | Default | Description |
|----------|---------|-------------|
| `MX_MODEL_URI` | (none) | Main model location. Enables ModelStreamer for main loads. Accepts a remote URI (`s3://bucket/model`, `gs://...`, `az://...`) or absolute local path (`/models/deepseek-ai/DeepSeek-V4-Pro`). |
| `MX_DRAFT_MODEL_URI` | (conditional main override, then draft config) | SGLang draft ModelStreamer location. Explicit values override the inheritance rules below. |
| `MX_MS_DISTRIBUTED` | `1` | Divide ModelStreamer reads across tensor-parallel ranks (on vLLM, also prefill context-parallel ranks) and share the results instead of having every rank read the full checkpoint. Requires more than one such rank and a CUDA-capable platform; a no-op at TP1 without PCP. Reads are divided among the ranks on each node; set `RUNAI_STREAMER_DIST_GLOBAL=1` to divide them across nodes. On by default. Set to `0` to disable. |
| `RUNAI_STREAMER_CONCURRENCY` | `8` | Number of concurrent read threads |
| `RUNAI_STREAMER_MEMORY_LIMIT` | (none) | CPU staging buffer size in bytes. `0` reuses a single-tensor buffer (most memory efficient). See [runai-model-streamer docs](https://github.com/run-ai/runai-model-streamer). |

For SGLang draft P2P, use `--load-format remote_instance`,
`--remote-instance-weight-loader-backend modelexpress`, and
`--speculative-draft-load-format remote_instance`. Set
`--speculative-draft-model-path` for a separate draft checkpoint. NIXL and
TransferEngine drafts use independent identities and publication. Use the same
pinned draft checkpoint and SGLang/ModelExpress builds on source and target.

`MX_DRAFT_MODEL_URI` configures ModelStreamer storage for the draft;
`MX_DRAFT_MODEL_REVISION` labels its P2P identity. Explicit draft values take
precedence. When SGLang's resolved main/draft paths and checkpoint revisions
match, unset draft values inherit `MX_MODEL_URI` and `MX_MODEL_REVISION`.
An omitted draft path or revision uses the main default. If the settings differ,
cannot be resolved, or the main override is unset, the draft uses its own
configuration. An explicit draft URI different from the main's effective URI
also prevents revision inheritance. Pin actual weights through SGLang's revision
setting or immutable storage. TransferEngine's native storage fallback uses
SGLang's model configuration.

On a cold load, ModelStreamer uses known model rules and a valid
`model.safetensors.index.json` to select main/draft shard files; otherwise it
reads the full file list. Mixed shards may be read by both loads. Shard selection
does not affect P2P eligibility. Drafts may retain replaced embedding/head
tensors for P2P. See
[SGLang draft sessions](ARCHITECTURE.md#sglang-loader) for tensor matching and
sharing behavior.

With vLLM, `MX_MODEL_URI` can also be a Hugging Face model ID. vLLM first downloads the safetensors into its local Hugging Face cache, then ModelStreamer reads those local files; ModelStreamer does not stream directly from the Hub.

For vLLM MTP with a shared checkpoint, configure both the main and speculative draft loads through ModelExpress and use the same pinned checkpoint, revision, vLLM build, and MX build on source and target. One main NIXL listener serves both role-scoped tensor sets; do not allocate a second metadata port for the draft. On cold start, ModelStreamer prefers the model's `is_unused_checkpoint_weight` hook and delegates to a compatible RunAI loader or uses vLLM's local filter and the checkpoint index. Older engines without the hook can use the bounded Qwen3.5, Qwen3-Next, DeepSeek and GLM MTP compatibility paths described in [vLLM Loader](ARCHITECTURE.md#vllm-loader). Other models and unusable optional metadata retain full-file loading. Main models without their own hook also retain full-file loading. Logs identify whether shard selection used the model-owned hook or the legacy compatibility rule. Mixed shards can be read by both passes. With `MX_VMM_ARENA=1`, the main weights use the arena while draft tensors are registered individually; the draft must not replace the live main arena.

For vLLM separate-checkpoint drafts, configure both loads through ModelExpress and set `MX_ENABLE_SEPARATE_DRAFT_P2P=1` on all replicas. The draft joins the main model's NIXL publication under a namespace derived from its checkpoint identity, revision, speculative method and vLLM version. Use matching immutable main and draft checkpoints, revisions and software builds on all replicas. A nonempty draft revision is required but does not pin or verify the checkpoint contents. If the identity is incomplete or a compatible source is unavailable, loading falls back to storage.

**S3 / S3-compatible:**

| Variable | Description |
|----------|-------------|
| `AWS_ACCESS_KEY_ID` | S3 credentials (auto-detected by boto3) |
| `AWS_SECRET_ACCESS_KEY` | S3 credentials |
| `AWS_SESSION_TOKEN` | Required for temporary credentials (SSO/IRSA) |
| `AWS_DEFAULT_REGION` | AWS region |
| `AWS_ENDPOINT_URL` | Custom endpoint for S3-compatible storage (MinIO, Ceph) |

**Google Cloud Storage:**

| Variable | Description |
|----------|-------------|
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to service account JSON key file |

Also supports GKE Workload Identity and Application Default Credentials (ADC) — no env vars needed when running on GKE with a properly configured service account.

**Azure Blob Storage:**

| Variable | Description |
|----------|-------------|
| `AZURE_STORAGE_ACCOUNT_NAME` | Storage account name |
| `AZURE_CLIENT_ID` | Service principal or workload identity client ID |
| `AZURE_CLIENT_SECRET` | Service principal client secret |
| `AZURE_TENANT_ID` | Azure tenant ID |

Use service principal auth, Azure Managed Identity, or AKS workload identity through `DefaultAzureCredential`. The identity needs `Storage Blob Data Reader` on the storage account or container.

Credentials are auto-detected by the underlying cloud SDKs. No credentials flow through the MX server or gRPC.

### UCX/NIXL Tuning

| Variable | Recommended | Description |
|----------|-------------|-------------|
| `UCX_RNDV_SCHEME` | `get_zcopy` | Zero-copy RDMA reads |
| `UCX_RNDV_THRESH` | `0` | Force rendezvous for all transfers |
| `NIXL_LOG_LEVEL` | `INFO` | NIXL logging (DEBUG for troubleshooting) |
| `UCX_LOG_LEVEL` | `WARN` | UCX logging (DEBUG for troubleshooting) |

### P2P Kubernetes Deployment

Deploy multiple identical instances - the first one loads from disk and subsequent ones receive via RDMA.

#### Redis Backend

```bash
NAMESPACE=my-namespace

# Deploy server with Redis sidecar
kubectl -n $NAMESPACE apply -f examples/p2p_transfer_k8s/server/redis_backend/modelexpress-server-redis.yaml

# Deploy single-node vLLM (TP=8, 1 node)
kubectl -n $NAMESPACE apply -f examples/p2p_transfer_k8s/client/vllm/vllm-single-node.yaml
```

#### Kubernetes CRD Backend

```bash
# Install CRDs and RBAC
kubectl apply -f examples/crds.yaml
kubectl -n $NAMESPACE apply -f examples/p2p_transfer_k8s/server/kubernetes_backend/rbac-modelmetadata.yaml

# Deploy server with CRD backend
kubectl -n $NAMESPACE apply -f examples/p2p_transfer_k8s/server/kubernetes_backend/modelexpress-server-kubernetes.yaml

# Deploy multi-node vLLM (TP=8, PP=2, 2 nodes)
kubectl -n $NAMESPACE apply -f examples/p2p_transfer_k8s/client/vllm/vllm-multi-node.yaml
```

See [`../examples/p2p_transfer_k8s/README.md`](../examples/p2p_transfer_k8s/README.md) for the full P2P transfer guide including architecture, prerequisites, and performance expectations.

#### Sharing One Server Across Namespaces

Workers do not have to run in the server's namespace. One server can back workers in several workload namespaces, and every worker that talks to it joins the same P2P source pool — a namespace added later boots over RDMA from the workers already registered with that server instead of reading the weights from storage. Running a separate server per namespace splits the pool instead: each namespace then loads from storage on its first start and shares sources only within itself.

Only the worker's server address changes. A worker outside the server's namespace has to qualify the Service name with the server's namespace, because the Pod's DNS search path resolves a bare name only within its own namespace:

```yaml
# Worker pods, in any namespace.
# <server-service>   the server's Service name — "modelexpress-server" in the
#                    example manifests, the Helm release's fullname when installed
#                    from the chart.
# <server-namespace> the namespace that Service lives in, not the worker's.
env:
  - name: MX_SERVER_ADDRESS
    value: "<server-service>.<server-namespace>.svc.cluster.local:8001"
  - name: MODEL_EXPRESS_URL   # deprecated alias; keep identical during the transition
    value: "<server-service>.<server-namespace>.svc.cluster.local:8001"
```

For a server deployed as `modelexpress-server` in a namespace named `modelexpress`, that is `modelexpress-server.modelexpress.svc.cluster.local:8001`. Workers that do run in the server's namespace can keep the short `modelexpress-server:8001` used by the example manifests.

`MX_METADATA_NAMESPACE` is a server setting, not a worker one: it selects the namespace the server writes `ModelMetadata` and `ModelCacheEntry` CRs into, and the client does not read it. The metadata RBAC in [Distributed backend selection](#distributed-backend-selection) is likewise needed only by the server — workers publish and list sources over gRPC and never call the Kubernetes API, and the weight transfer is Pod-to-Pod RDMA. The source pool is scoped by the server a worker connects to and by `SourceIdentity`, not by the worker's own namespace.

Three consequences:

- **Ownership falls back to the reaper.** Kubernetes does not let a Pod own a namespaced object in another namespace, so `ModelMetadata` CRs published by workers outside the server's `MX_METADATA_NAMESPACE` carry no `ownerReference` — the cross-namespace identity behavior described under [Distributed backend selection](#distributed-backend-selection). Rather than disappearing with the Pod, those records go STALE after `MX_HEARTBEAT_TIMEOUT_SECS` (default 90s) and are garbage-collected after `MX_GC_TIMEOUT_SECS` (default 3600s); see [Source Lifecycle](metadata.md#source-lifecycle). Setting `POD_NAME` / `POD_UID` / `POD_NAMESPACE` on such workers is harmless — ignored for ownership, and used if the worker later moves into the server's namespace.
- **The auth allowlist is per ServiceAccount.** `MODEL_EXPRESS_SECURITY_ALLOWED_SERVICE_ACCOUNTS` is an exact-match list of `<namespace>:<serviceaccount>`, so under `enforce` a shared server needs one entry per allowed ServiceAccount in each workload namespace — two entries for `vllm:worker` and `vllm:router`, not one for `vllm`. Every workload namespace adds its own entries. See [ServiceAccount Authentication](#serviceaccount-authentication).
- **Model files stay per namespace.** PersistentVolumeClaims are namespaced, and the engine reads the model's config and tokenizer from the `--model` path even when every weight arrives over RDMA. That path must still resolve inside the worker's own namespace.

#### K8s-Service-Routed Backend

No `modelexpress-server`, no Redis, no CRDs. Source pods sit behind a Kubernetes Service; clients hit the Service DNS and kube-proxy load-balances. See [`K8S_SERVICE_BACKEND.md`](K8S_SERVICE_BACKEND.md) for when to use this backend and when to prefer the central-coordinator alternatives.

Two deployment topologies are supported; pick based on your TP parallelism needs:

1. **Multi-GPU-per-pod** (TP ranks share NVLink inside one pod). One Service with N named ports. Default pattern: `MX_K8S_SERVICE_PATTERN=mx-sources`, client auto-computes `:{MX_WORKER_GRPC_PORT + rank}`.
2. **1-GPU-per-pod** (one rank per pod; rank partitioning via labels). N Services with rank selectors. Pattern: `MX_K8S_SERVICE_PATTERN=mx-sources-rank-{rank}:6555`.

**Deploy the multi-GPU-per-pod shape (the common case for TP inference):**

```bash
# 1. Create the HF token secret (once per namespace).
export HF_TOKEN=your_hf_token
kubectl -n $NAMESPACE create secret generic hf-token-secret \
  --from-literal=HF_TOKEN=${HF_TOKEN}

# 2. Apply the source pool: one Service with N named ports + one
#    Deployment with multi-GPU pods.
kubectl -n $NAMESPACE apply -f examples/k8s_service_sources/sources-tp2-single-pod.yaml

# 3. Wait for the first replica to finish loading (can take minutes for
#    large models). Readiness probe flips when the WorkerGrpcServer is
#    serving.
kubectl -n $NAMESPACE wait --for=condition=Ready pod -l app=mx-sources --timeout=15m

# 4. Verify the Service has live endpoints.
kubectl -n $NAMESPACE get svc mx-sources
kubectl -n $NAMESPACE get endpoints mx-sources

# 5. Scale up. New replicas will pull weights via P2P RDMA from the
#    existing ready pods rather than re-downloading from storage.
kubectl -n $NAMESPACE scale deployment mx-sources --replicas=4
```

**Deploy the 1-GPU-per-pod shape:**

```bash
kubectl -n $NAMESPACE apply -f examples/k8s_service_sources/sources-tp2.yaml
kubectl -n $NAMESPACE wait --for=condition=Ready pod -l app=mx-sources --timeout=15m
kubectl -n $NAMESPACE apply -f examples/k8s_service_sources/target.yaml
```

**Minimal inline YAML for the single-Service / multi-port shape:**

```yaml
apiVersion: v1
kind: Service
metadata:
  name: mx-sources
spec:
  selector: { app: mx-sources }
  ports:
    - { name: rank-0, port: 6555, targetPort: 6555 }
    - { name: rank-1, port: 6556, targetPort: 6556 }
    # ... one port per rank, port = 6555 + rank
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mx-sources
spec:
  replicas: 2
  selector: { matchLabels: { app: mx-sources } }
  template:
    metadata: { labels: { app: mx-sources } }
    spec:
      containers:
        - name: vllm
          image: your-registry/modelexpress-client:TAG
          env:
            - { name: MX_METADATA_BACKEND, value: "k8s-service" }
            - { name: MX_MODEL_REVISION,   value: "<pinned-commit-sha>" }
            - { name: MX_WORKER_GRPC_PORT, value: "6555" }
            # MX_K8S_SERVICE_PATTERN defaults to `mx-sources`; omit unless overriding.
          args: ["--model", "$(MODEL_NAME)", "--load-format", "modelexpress", "--tensor-parallel-size", "2"]
          resources: { limits: { nvidia.com/gpu: 2 } }
```

**Common operations:**

```bash
# Check which rank a pod's workers are serving.
kubectl -n $NAMESPACE logs deploy/mx-sources -c vllm | grep -i "worker_rank"

# Inspect the Service's port -> backend mapping.
kubectl -n $NAMESPACE describe svc mx-sources

# Rolling update to a new model revision. Update MX_MODEL_REVISION env
# in the Deployment; K8s rolls pods one by one; during the transition
# kube-proxy may route to either version. The client handshake returns
# FAILED_PRECONDITION on mismatch, and targets retry on a fresh channel.
kubectl -n $NAMESPACE set env deployment/mx-sources MX_MODEL_REVISION=<new-sha>
kubectl -n $NAMESPACE rollout status deployment/mx-sources

# Tear down.
kubectl -n $NAMESPACE delete -f examples/k8s_service_sources/sources-tp2-single-pod.yaml
```

See [`../examples/k8s_service_sources/README.md`](../examples/k8s_service_sources/README.md) for the annotated manifests and [`K8S_SERVICE_BACKEND.md`](K8S_SERVICE_BACKEND.md) for the design rationale.

#### SGLang Clients

ModelExpress also works as the remote-instance weight loader for SGLang via
upstream [sgl-project/sglang#24723](https://github.com/sgl-project/sglang/pull/24723),
included in the known-good release image `lmsysorg/sglang:v0.5.13.post1`. The
integration supports both NIXL and Mooncake TransferEngine transports. See
[`SGLANG.md`](SGLANG.md) for the user-facing guide.

## Debugging

```bash
# Stream server logs
kubectl -n $NAMESPACE logs -f deploy/modelexpress-server

# Stream vLLM instance logs
kubectl -n $NAMESPACE logs -f deploy/mx-vllm

# Check Redis state (P2P metadata)
kubectl -n $NAMESPACE exec deploy/modelexpress-server -c redis -- redis-cli KEYS 'mx:source:*'

# Inspect a source index (identity + worker list)
kubectl -n $NAMESPACE exec deploy/modelexpress-server -c redis -- redis-cli HGETALL 'mx:source:<source_id>'

# Flush Redis (clear stale metadata - do this on redeploy)
kubectl -n $NAMESPACE exec deploy/modelexpress-server -c redis -- redis-cli FLUSHALL

# Check Kubernetes CRD state (P2P worker metadata + model registry)
kubectl -n $NAMESPACE get modelmetadatas
kubectl -n $NAMESPACE get modelcacheentries   # model registry (lifecycle state, LRU)

# Test inference
kubectl -n $NAMESPACE exec deploy/mx-vllm -- curl -s http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-ai/DeepSeek-V4-Pro", "prompt": "Hello", "max_tokens": 10}'
```

## Performance Reference

### Bounded GPU refit

See the [RL bounded GPU refit guide](rl/ARCHITECTURE.md#bounded-gpu-refit-deployment-guidance) for setup, memory limits, update safety, retries, and streaming timings.

### Reference transfer results

| Model | Total Data | Transfer Time | Per-Worker Speed |
|-------|-----------|---------------|------------------|
| DeepSeek-V3 (671B, FP8) | 681 GB (8 GPUs) | ~15 seconds | ~45 Gbps |
| Llama 3.3 70B | 140 GB (8 GPUs) | ~5 seconds | ~28 Gbps |

### Internal streaming diagnostics

See the [RL configuration reference](rl/CONFIGURATION.md#rl-environment-settings) for diagnostic settings and the [RL architecture](rl/ARCHITECTURE.md#bounded-streaming-internals-and-diagnostics) for cache and execution behavior.

## ModelExpress benchmark CI harness

The RL refit benchmark deployment, experiment contract, validation, timing, and cleanup details have moved to the [RL benchmark CI architecture](rl/ARCHITECTURE.md#modelexpress-benchmark-ci-harness).

### Trigger benchmark CI with a PR comment

See the [trigger and authorization guide](rl/ARCHITECTURE.md#trigger-benchmark-ci-with-a-pr-comment).

### Manual CLI and environments

See [manual CLI and environments](rl/ARCHITECTURE.md#manual-cli-and-environments).

### Shared RL refit experiment contract

See the [shared experiment contract](rl/ARCHITECTURE.md#shared-rl-refit-experiment-contract).

### Validation, timing, and cleanup

See [validation, timing, and cleanup](rl/ARCHITECTURE.md#validation-timing-and-cleanup).

RL background preparation and prepared-target priority retain their existing
`MX_REFIT_PREFETCH`, `MX_REFIT_PREFETCH_S3_WATCH`, `MX_REFIT_PREFETCH_WORKERS`,
and `MX_REFIT_PREFER_PREPARED` controls; see [RL configuration](rl/CONFIGURATION.md).

`MX_REFIT_INPLACE` defaults to `false`. Supported vLLM generators can opt into
verified XOR staging and live installation, including through the shared stage
worker. Checkpoint files are still materialized first. See
[RL configuration](rl/CONFIGURATION.md) for bounded-memory fallback and the
required recovery after a failed live install.

### Experimental SGLang cross-topology POC

For a minimal TP2 to TP4 deployment, see the [source and target pods](../examples/p2p_transfer_k8s/client/sglang/sglang-cross-topology.yaml).
Use the same client revision on both sides. The shared configuration key is
currently enabled only in SGLang. Replace the experimental
`MX_SGLANG_CROSS_TOPOLOGY` setting with `MX_P2P_CROSS_TOPOLOGY`, remove
`receive_mode` and use `source_endpoints` with gRPC host:port pairs.

`MX_P2P_CROSS_TOPOLOGY` is an opt-in JSON configuration for HF-input
TP-to-TP loading. It requires the NIXL transport and the INFERENCE policy.
Leave `MX_ARTIFACT_TRANSFER` off. The cross-topology loader bypasses the
artifact lifecycle and rejects `MX_ARTIFACT_TRANSFER=1`.
Only the main model uses this path. Speculative draft models follow their
usual loading policy. The source loads
from disk and the target must receive every weight over NIXL, with no disk
fallback. Start and health-check the source before starting the target. This
path does not elect a disk seed, discover sources, or coordinate concurrent
cold starts. It supports PP=DP=1, unquantized weights and serialized ModelOpt NVFP4
checkpoints (`--quantization modelopt_fp4`), and serialized compressed-tensors
MXFP4 checkpoints (`mxfp4-pack-quantized`, static symmetric 4-bit float weights
with groups of 32). Packed weights and scales are captured before native
transforms and replayed through the target native loader; MX does not repack
them. Nested text-model quantization is checked for multimodal configurations.
Online quantization and FP8 weight checkpoints remain excluded. The
native and optimized NVFP4 paths accept ModelOpt's static FP8 KV scheme with exactly
`{"dynamic":false,"num_bits":8,"type":"float"}`. SGLang initializes the
attention scales. Other explicit KV quantization settings are unsupported.
Kimi-K3.1 requires a runtime that registers
`KimiK31ForConditionalGeneration`; a generic Transformers fallback is not a
qualified substitute. Format support alone does not qualify every model or
parallel layout. A reduced Kimi-K3.1-Pro checkpoint (four layers, 32 experts)
was validated on GB200 with a TP2 source and TP1 target on separate nodes:
all 296 final tensors and three greedy generations, including log probabilities,
matched native loading exactly. This does not qualify the full 1.56 TB model.
All source ranks must consume the same complete HF tensor catalog. Iterator order may differ
between source ranks. Receivers replay source rank zero's order even if
the endpoint list is reordered. Deploy both sides together. Manifest v5
requires a common publication ID, registered CPU arena bounds and an active
read lease. The optimized endpoint uses `compact-v2`. Older
manifests are rejected. Use a fresh group ID for each load on a trusted,
isolated network because the worker gRPC endpoints expose registration
metadata without authentication.

For a TP2 source, set:

```sh
export MX_P2P_CROSS_TOPOLOGY='{"role":"source","checkpoint_revision":"c1899de289a04d12100db370d81485cdf75e47ca","group_id":"unique-test-run","port":19000}'
```

For a TP4 target, use the same checkpoint revision and unique run ID:

```sh
export MX_P2P_CROSS_TOPOLOGY='{"role":"target","checkpoint_revision":"c1899de289a04d12100db370d81485cdf75e47ca","group_id":"unique-test-run","source_endpoints":["SOURCE_IP:19000","SOURCE_IP:19001"],"max_staging_bytes":2147483648}'
```

Both use SGLang's `--load-format remote_instance
--remote-instance-weight-loader-backend modelexpress
--modelexpress-config '{"transport":"nixl"}'`, with `--tp 2` or `--tp 4` and
`--dtype bfloat16`. Point the source at the pinned Qwen3-0.6B checkpoint and the
target at a directory containing its configuration/tokenizer but no weight
files. The revision field is an operator assertion: it must match the actual
checkpoint supplied. Each source rank serves the MX worker gRPC API on `port + rank`;
`bind_host` defaults to `0.0.0.0`. Do not expose these endpoints publicly.

During native disk loading, the POC captures each HF tensor before SGLang
can fuse, shard, cast or mutate it. Each source rank retains a disjoint slice
along dimension zero (scalars live on rank zero), independent of the runtime
TP layout. Names, shapes, dtypes and order come from that captured stream;
there is no model-specific tensor catalog or reverse-fusion code. Target ranks reuse MX's domain intersection
planner and NIXL reshard transport to reconstruct full HF tensors by default. SGLang's
native loader then handles the target layout. Source config, tensor catalog,
and domain coverage are always checked before installation. Optional shard
SHA-256 validation is controlled by `verify_checksums`.
All target ranks must finish installation before the loader returns.

Target options in the same JSON control verification and receive batching:

| Option | Default | Meaning |
|---|---|---|
| `verify_checksums` | `false` | Strict JSON boolean; verify each reconstructed source shard before native consumption. Enable for correctness qualification. |
| `optimized_install` | `false` | Enable selective installation on targets. Also required on sources publishing finalized expert weights. |
| `batch_scales` | `false` | Target-only JSON boolean. Gather NVFP4 scalar scales from the tiny arena on the optimized fused path. |
| `finalized_experts` | `false` | Transfer finalized experts from a frozen donor. Requires `optimized_install` on each participating side. See restrictions below. |
| `prefetch` | `false` | Target-only JSON boolean. Overlap one read with installation on selective expert paths. |
| `max_staging_bytes` | `2147483648` | Aggregate target receive-arena capacity, including alignment. |
| `max_batch_bytes` | `67108864` | Target size for general batches; a larger individual input is allowed if it fits the staging budget. |
| `max_batch_descriptors` | `4096` | Maximum descriptor ranges per read set, from 1 to 65536. |

With `optimized_install` omitted or false, the full HF stream goes through
SGLang's native loader. With it enabled, all ranks must agree before writing.
The target checks what its loader can consume before selecting a path.

- **Dense models** can read directly into registered GPU parameters when
  the loader trace covers each parameter exactly once. Supported inputs
  are unquantized FP16, BF16 and FP32 with matching target dtypes.
  `max_batch_descriptors` bounds each read submission.
- **MoE models** with TP greater than one and EP1 can load just the local
  rows of per-expert gate and up matrices. MX recognizes `gate_proj` and
  `up_proj` or `w1` and `w3` under `experts.<index>`. It checks the
  instantiated fused expert's slicing callback before enabling this path.
  Scales and down projections normally use the full native input.
- **ModelOpt NVFP4 on SGLang 0.5.22 with FlashInfer TRT-LLM** can also place gate/up
  weights and block scales directly into fused buffers. MX checks the native
  ordering on scratch tensors first. If the layout is ineligible, the group
  can still use selective rows with native copies. Down projections and
  scalar scales use the runtime's expert callbacks. SGLang still runs its
  normal postprocessing. The registration metric includes the existing model
  buffers, which are outside the receive staging budget.
  On this path, `batch_scales` groups scalar writes by parameter after a
  scratch check of the native layout. The log reports the number of replaced
  callbacks under `batched_scales`. Missing tiny slots keep the native callbacks.

For selective expert reads, set `optimized_install` and `prefetch` to true on
the target to overlap batched reads with installation. Two windows share
the existing receive arena. Oversized inputs transfer synchronously.
`prefetched_batches` counts batches posted ahead of consumption. Serial
reads and native fallback report zero.

On the ordinary HF path, an unsupported plan on any rank or
`verify_checksums: true` selects full native installation over MX for all
ranks. This does not extend the checkpoint formats listed above. Frozen
layouts have additional requirements described below.
A failed read or unexpected expert slice after planning aborts loading.
Look for `CROSS_TOPOLOGY NVFP4 direct=`, `CROSS_TOPOLOGY direct install`, `CROSS_TOPOLOGY selective expert matrices`
or `CROSS_TOPOLOGY native fallback` in each rank's log.

To qualify a new model, start with `optimized_install: true` on the target
and leave frozen donor options off. Check the selected path on every rank,
then compare the installed tensors and greedy generations against a disk
load at the **target** TP size. A healthy endpoint alone cannot establish
which path ran. On GB200 the Llama loader for SmolLM2-135M-Instruct used
direct reads at TP1 to TP3. Both TP3 controls used SGLang's fallback logits
collective because its Triton kernel required a power-of-two group. A
two-layer BF16 Mixtral fixture with four experts used selective rows at
TP1 to TP2. These tests cover the loader contracts for those layouts.

**GPU checkpoint cache (experimental).** For any supported checkpoint
format, the source can keep a bounded copy of raw checkpoint data on
the GPU. The CPU copy remains available for native loads. Unlike finalized
experts, cached inputs retain their checkpoint layout, so SGLang still
applies the model's normal quantization and packing on each target.

For example, add these options to the source JSON to reserve up to 8 GiB
of extra GPU memory per source rank.

```json
{"optimized_install":true,"optimized_metadata":true,"gpu_cache_bytes":8589934592}
```

On the target, set `optimized_install` and `optimized_metadata` to true.
Each read uses VRAM when its whole source arena fits the cache and DRAM
otherwise. The source fills arenas in capture order, skipping any that
exceed the remaining budget. The default budget is zero. Allow room for
the serving engine and KV cache. A failed allocation or registration
aborts publication. Check `CROSS_TOPOLOGY cached_bytes` on each source
rank. The cache lasts for this publication only. Full checksum verification
uses the original CPU manifest. Keep `finalized_experts` disabled with
this option.

**GPU-only reads.** Set `optimized_install`, `optimized_metadata` and
`gpu_only` on both sides. The donor now mirrors every required checkpoint
arena in HBM. A nonzero `gpu_cache_bytes` caps this allocation. With
`gpu_only` and no explicit cap, budget for all local checkpoint shards,
including alignment and arena slack. A partial cache is insufficient.
The target checks coverage before writing. Disable `verify_checksums` and
`overlap_reads` when requesting GPU-only reads. Other targets can still
consume the CPU publication by leaving optimization off.

**Optional column tiling for dense layers.** When using the GPU checkpoint
cache, set `gpu_cache_target_tp` on the source to the expected receiver TP
(for example, 4 for TP2 to TP4). Both sides need `optimized_install` and
`optimized_metadata`. Use a positive `gpu_cache_bytes` or `gpu_only` on
the source. Leave `finalized_experts` disabled. Zero disables tiling.

The source rearranges matching GPU mirrors so a receiver can read a
column slice in one contiguous transfer per source. It needs temporary
HBM for the largest local matrix being rearranged. The registered CPU
checkpoint remains in its original order. Receivers with a different TP
still plan from the published domains and can require more descriptors.
Both endpoints need support for the compact column tile format.

**Frozen expert donors.** This optional path requires a single source node,
EP1, target TP twice the source TP, and aligned, uniformly shaped experts.
MX inspects the installed quantization method and tensor geometry. Check
the runtime against the two supported storage formats.

| Format | Required runtime |
| --- | --- |
| ModelOpt NVFP4 | SGLang 0.5.22 with FlashInfer TRT-LLM fused gated experts |
| Compressed-tensors MXFP4 | SGLang `0.0.0.dev1+ge79de62d2.d20261104` with FlashInfer 0.7.2 TRT-LLM SM100 |

Add the following options to both source and target JSON.

```json
{"optimized_install":true,"optimized_metadata":true,"finalized_experts":true}
```

The source retains the native CPU checkpoint and registers the finalized
expert tensors. **This donor cannot serve inference.** Wait for
`frozen GPU donor ready` on every rank. Keep the process and its weights
unchanged until every reader has finished or exited. Stop the dedicated
source process to release the registrations.

**Finalized parameters on NVFP4.** For supported doubled-TP layouts,
a frozen donor can also pack the remaining parameters and expert input
scales. The following settings support both snapshot and raw GPU readers.

```json
{"optimized_install":true,"optimized_metadata":true,"finalized_experts":true,"gpu_only":true,"packed_down":true,"finalized_parameters":true}
```

For a donor serving only snapshots and native CPU readers, omit `gpu_only`
on the source to avoid a second GPU copy of raw checkpoint inputs.
Keep `gpu_only` on the snapshot target. Raw GPU readers still need the
donor mirror.

This route needs SGLang 0.5.22, a compatible ModelOpt NVFP4 layout, and
additional donor HBM for a packed copy of the local dense weights and
scales. Replicas are packed once per source rank. Each target parameter
must fit in the smaller of the staging budget and 1 GiB. The target reads
only the frozen inventory. A missing inventory or unrecognized module
fails the requested route before installation. Start a fresh receiver with
compatible options if a different route is needed. For other quantization
formats leave `finalized_parameters` off.

By default the target reads the remaining inputs from DRAM. Add
`gpu_only` on both sides to mirror those inputs in HBM. SGLang still
processes them. Use the following switches to tune the transfer.

| Switch | Where | Effect |
| --- | --- | --- |
| `packed_down` | Both | Pre-split down projections and scales on a frozen donor. Reserve extra HBM equal to their local size. |
| `overlap_reads` | Hybrid target | Read finalized experts on a separate NIXL agent while installing CPU-backed inputs. |
| `node_sharing` | Target | Divide replicated windows among local GPUs and gather them in place. Requires compact metadata, identical visible device lists and contiguous full-node TP groups. Disable prefetch, checksums, overlap and GPU-only reads. |

#### Optional SGLang target startup

For the experimental optimized path use `python -m modelexpress.engines.sglang.startup`
with the standard SGLang server arguments on both target nodes. SGLang
resolves graph sizes before it calls the weight loader, so these two options
need the launcher. The example audit launcher also calls the helper.
Running the ordinary SGLang entry point leaves its graph and cache policy unchanged.

Set these fields in the existing `MX_P2P_CROSS_TOPOLOGY` target JSON.
Both options default off and require `"optimized_install": true`. Sources,
native targets and whole-shard verification skip both.

- `"reduced_prefill_graphs": true` requests prefill sizes 4, 8, 12, 24, 64,
  128, 256, 512, 1024 and 2048. Explicit prefill or global graph settings
  take precedence. When launching through `--config`, set the prefill
  sizes in the configuration file. MX leaves that file in control.
  Decode settings are unchanged. Larger prefill chunks still run eagerly.
- `"tuning_snapshot": {...}` restores FlashInfer tuning JSON generated by
  a previous compatible **target**. Keep an explicit matching `--tp` and
  a private, writable `SGLANG_CACHE_DIR` on each node. Enable normal
  FlashInfer autotuning. An existing local autotune directory takes precedence.

Use a trusted producer. Set `MX_ARTIFACT_COMPILE_CONFIG_DIGEST` to the same
nonempty digest of the target recipe on the producer and consumers. Include
the checkpoint revision, model path, image and GPU, parallel layout, engine
and kernel versions, quantization, backends, context and graph settings.
Exclude worker rank, peer addresses and the private cache path.

After a successful target warmup, gather the contents of each node's
`$SGLANG_CACHE_DIR/flashinfer/autotune` into one clean directory, preserving
the relative paths. For TP8, PP1 and DP1 this must contain all eight
`rank_tp*_pp0_dp0.json` files from one tuning key. Use a fresh bundle directory.

```python
from pathlib import Path

from modelexpress.engines.sglang.startup import seal_tuning_snapshot

snapshot = seal_tuning_snapshot(
    Path("/staging/autotune"), Path("/staging/bundle"), tp_size=8
)
```

Stage the returned `snapshot["path"]` archive on both target nodes. Pass
the returned dictionary as `tuning_snapshot`, updating only its path to
the local file. The operator provides the archive and trusted descriptor.
This experimental launcher uses MX's FlashInfer archive format. It does
not require or perform artifact discovery from the weight donor.

The launcher checks the recipe digest, TP, SHA-256 and rank set, then
installs the tuning tree atomically on each node. A miss leaves the
engine to tune locally. SGLang also checks its native cache key and rank
agreement. The archive contains no model weights, CUDA graphs or binaries.

Earlier GLM and reduced Kimi runs used model-specific installation code.
Requalify the current layout on the intended checkpoint and target TP before
using those measurements for capacity planning.

Source digests remain in the manifest regardless of target verification mode.
Disabling verification skips target hashing and its GPU-to-CPU copies; it does
not disable revision/config/group identity, domain coverage, transfer completion,
or installation agreement. Receive logs report the effective verification mode.
All target ranks must use the same receive settings.

On the native path, tiny inputs occupy disjoint slots in a persistent registered GPU arena. Other
inputs are read in bounded batches into a reusable registered arena, then copied
into independently owned GPU tensors before native handoff. SGLang receives the
original catalog order and may retain or mutate those inputs. Staging reuse waits
for GPU copies/consumers; uncertain transfers retain all potentially live arenas.
The existing completion polling policy is unchanged: batching reduces the number
of separate read/wait sets. With optimization off, every target rank still reads the entire model.

The staging cap does not include independently owned handoff tensors, inputs
retained by the native loader, GPU model destinations or postprocessing workspace.
Allow headroom for those allocations and for the extra device-to-device copy.
The largest input reserves capacity before selecting tiny slots; when it occupies
the entire staging budget, tiny prefetch is disabled rather than exceeding the cap.
For verified runs, hashing additionally uses a temporary CPU copy of each domain.

Source capture packs an extra checkpoint copy into pinned CPU chunks, distributed
across the source group. Its `max_staging_bytes` caps the total captured bytes per
source rank (also 2 GiB by default). Size host RAM explicitly before increasing
it; this includes chunk padding. NIXL registers the chunks rather than every
individual scale or weight. It does not eliminate normal disk reads. The model owns the source server and registrations.
Before unloading a source, call `modelexpress.cross_topology.close_source(model)`.
It drains readers before releasing pinned memory. A timeout blocks reload.
Use the same checkpoint protocol on both ends. The `hf-v5` reader confirms
receipt of the manifest before issuing reads. Older `hf-v4` peers cannot join.
Restart the affected workers after a failed transfer with uncertain completion.
`max_manifest_bytes` caps each checkpoint manifest returned over gRPC (default 8 MiB;
configurable up to 256 MiB for large catalogs). This is separate from tensor staging.

For correctness runs, `modelexpress_client/python/benchmarks/sglang_cross_topology/launch.py` accepts normal
SGLang server arguments and writes final per-rank parameter digests. Its local
`/tmp/mx-test-settings.json` specifies `mode` (`baseline`, `source`, or `target`)
and an `output` directory. `baseline` forces native disk loading. Compare TP4
target digests to TP4 baseline digests, validate source shard digests against
the checkpoint, and compare deterministic inference outputs. Require
`CROSS_TOPOLOGY_RECEIVED ... verified=true` on every target rank and verify
UCX used RDMA, not TCP. GPU evidence should include the pinned image, model
revision, topology, transferred bytes, startup timing, and failure checks.

The original, pre-capture implementation at commit `03cb383e` was tested with
GB200 Qwen3-0.6B on two nodes (TP2 source, TP4 target),
SGLang 0.5.22, and checkpoint `c1899de289a04d12100db370d81485cdf75e47ca`.
All 507 source domains matched checkpoint bytes. All 904 final parameter
hashes across four target ranks matched the native TP4 disk baseline;
three prompts produced identical text and 93 identical token log-probabilities.
The target had only config/tokenizer files and no checkpoint volume. NIXL's
UCX transports were restricted to `rc,cuda_copy,cuda_ipc` across the two nodes.
Each target rank received 310 HF tensors / 1,192,099,840 bytes. Initial
instrumented weight-load times were 3.37 s for cross-topology versus 7.41 s
for native disk; transfer plus checksum verification took 1.38–1.41 s per
rank. These are single-run observations with CUDA graphs disabled, not a
repeatable performance benchmark. Source publication/preparation is separate.

Use `modelexpress_client/python/benchmarks/sglang_cross_topology/verify.py source --checkpoint
/path/to/model.safetensors --group-id unique-test-run --source-endpoints SOURCE_IP:19000 SOURCE_IP:19001` for independent source
checks, and `verify.py compare --baseline BASELINE_DIR --target TARGET_DIR
--tp 4` for exact final-weight comparisons.

The HF-input capture refactor was also checked on two GB200 nodes, TP2 to TP4:

- Qwen3-0.6B BF16: 622 captured domains matched the checkpoint, 904 target
  parameter hashes matched the earlier native TP4 baseline, and three prompts
  matched text and all 93 numeric token log-probabilities. A bad shard digest
  was rejected after a live RDMA read. Target weight loading took 3.31 s in
  this single run; each target rank received 311 tensors / 1,503,264,768 bytes.
  The extra tensor is an HF checkpoint entry ignored by the native loader.
- A synthetic 1,445,120-parameter Llama with attention biases (seed 17): 58
  captured domains matched its checkpoint, all 76 target parameter hashes
  matched a fresh native TP4 baseline, and three token-input prompts matched
  output tokens and all 44 numeric token log-probabilities. The target's local
  checkpoint was removed before the P2P run.

These early checks covered two architectures. Capturing during native loading
avoids architecture-specific reverse mapping; host staging, native input retention
and manifest sizes still need sizing for each model. PP/DP, other quantization
modes and loaders with rank-specific checkpoint streams remain unqualified.

The bounded-input path also passed TP2-to-TP4 GB200 checks with a synthetic
2,233,856-parameter Qwen3Moe (84 final parameter hashes and 44 numeric
log-probabilities) and a ModelOpt-exported NVFP4 Llama (248 final parameter/buffer
hashes and 44 numeric log-probabilities). For the NVFP4 case, each target received
1,002,096 bytes while registering at most 131,072 bytes under a 256 KiB cap.
Both targets matched native TP4 disk loading after their checkpoint files were
removed. These are small regression fixtures, not full-model qualification.
Set `include_buffers: true` in the test launcher's local settings to audit
registered buffers as well as parameters for quantized models.

Full `RadixArk/GLM-5.3-NVFP4` was qualified on December 11, 2026 with checkpoint
`6e389189d564d9d3e4ea7fa284fe91f136d8ae2a` and SGLang 0.5.22. A TP4 source on
one four-GPU GB200 node served a TP8 target on two other four-GPU nodes. The
target pods had config/tokenizer files only, no checkpoint volume, and offline
HF loading enabled. All 20,288 final parameter/buffer hashes matched native TP8
loading exactly. Three greedy-generation requests matched text, output tokens,
92 numeric token log-probabilities and all requested top-log-probability lists.

| Full GLM TP8 observation | Native disk | P2P from TP4 |
| --- | --- | --- |
| Instrumented weight load, slowest rank | 1,440 s | 840 s |
| Target checkpoint access | Read-only PVC | None |

These are single runs including final hash audits, with CUDA graphs disabled.
The disk reference overlapped source preparation; this is not a controlled
performance benchmark. P2P transfer/registration/checksum work took 614–734 s
per rank. Each target received 232,385 tensors / 464,795,267,072 bytes, with at
most 1,903,165,440 bytes registered under a 2 GiB input cap. Target pod host-memory
peaks were 20.47 and 18.86 GB. Source capture required about 120.07 GB of registered
CPU storage per rank under a 128 GiB cap; its pod peaked near 680 GiB including
native loading and file cache. Metadata responses used a 128 MiB cap.

NIXL UCX transports were restricted to `rc,cuda_copy,cuda_ipc`. SGLang TP
collectives used RoCE through NCCL NET/IB. Pods lacked IMEX access, so both TP8
runs set `NCCL_MNNVL_ENABLE=0`, `NCCL_CUMEM_ENABLE=0`, and the NCCL/Gloo socket
interfaces to `eth0`. This qualifies the specified NVFP4 checkpoint and topology,
not every GLM precision or model family.

For stage profiling, set `profile_loading: true` in the cross-topology test
launcher's `/tmp/mx-test-settings.json`. It writes `profile-<rank>.json` next to
weight hashes, excluding the final audit. Timings cover metadata setup, buffer
allocation/registration, planning, read submission, completion polling (including
poll sleeps), checksum work, deregistration, native input consumption, CUDA
fences, postprocessing, and group agreement. Sum **exclusive** times across
stages; inclusive times overlap. These are host wall timings on the loading
thread. Completion latency includes software polling and is not pure wire time.
Input counts and phase timings are also grouped by input size.

`modelexpress_client/python/benchmarks/sglang_cross_topology/bulk_probe.py` runs under `torchrun` on the same
target placement using `MX_P2P_CROSS_TOPOLOGY` target options. Pass `--output`
for a result directory and optionally `--repeats` (default 20). It reads the
largest captured HF input repeatedly with registration and planning outside the
timed loop, first with one reader and then all ranks. Checksums run before and
after; three trials report aggregate payload throughput and per-port counter
deltas. Counter values are host-visible and may include unrelated traffic;
standard IB data counters count four-byte words. This is an observed bulk-read
baseline for the same memory path, not a hardware line-rate guarantee or an
end-to-end model load benchmark.

### Experimental vLLM checkpoint load plans

Set `VLLM_RELOAD_MODE=direct` before cold start and
`MX_REFIT_CHECKPOINT_LOAD_PLAN=true` on every receiver. The MX option defaults
to `false`. This requires vLLM's public direct-reload and load-plan APIs.
MX calls vLLM's `check_plannable` at receiver initialization to reject an
incompatible reload mode or EPLB before staging begins.

Set `seed_checkpoint_path` to an immutable local HF safetensors directory
matching the initial model, especially when starting from a Hub ID or a peer.
If omitted, MX reads the headers from `model_config.model`, which must then be
a local directory. Keep the files available through the first full update.

The prepared checkpoint must contain the required seed weights with matching
shapes. Each source tensor must match the resolved serving dtype (unquantized
BF16, FP16 or FP32). For example, an FP32 checkpoint served in FP16 under
`dtype=auto` is rejected before reload because casting can force a full
checkpoint copy per rank. Secondary weight sources and native-to-HF converters
are unsupported.

To isolate full-checkpoint installation with child-process staging, use object
storage as the only refit source and configure the receiver as follows.

```bash
export VLLM_RELOAD_MODE=direct
export MX_GENERATOR_SOURCE_ORDER=OBJECT_STORAGE
export MX_REFIT_STAGE_PROCESS=true
export MX_REFIT_CHECKPOINT_LOAD_PLAN=true
export MX_REFIT_INPLACE=false
export MX_REFIT_FULL_STREAMING=false
export MX_REFIT_DELTA_SURGICAL=false
```

When enabled, in-place installation gets the first attempt for eligible deltas.
An unsupported attempt can fall through to a full checkpoint. A failed live
write propagates. Streaming and surgical routes use separate installers.
Full checkpoint installs report `installation_checkpoint_load_plan` as 1 for
planned installation or 0 for the ordinary loader.

Keep inference paused until installation succeeds on all ranks. Every full
update reloads all weights and runs vLLM post-processing. The first update also
builds the plan. All tensor-parallel ranks must apply the same update. With
load plans enabled, ranks wait for each other after staging and compare their
installation paths before taking cache locks or writing live weights. If only
some ranks found a donor, the update fails before transfer. Release the staged
handles and retry with a common source. Set `MX_GENERATOR_SOURCE_ORDER=OBJECT_STORAGE`
on every receiver at startup to use object storage consistently.

Ranks also agree on validation before reload and on the result after
synchronization. A validation failure permits a corrected retry.
After any reload failure, keep the replica paused and recreate the engine
across ranks before serving again.
