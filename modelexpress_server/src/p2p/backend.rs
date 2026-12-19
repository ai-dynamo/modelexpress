// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metadata backend abstraction for P2P model metadata.
//!
//! Backends:
//! - **Redis**: Persistent storage via Redis keys + atomic Lua merge
//! - **Kubernetes**: CRDs and ConfigMaps for native K8s integration
//! - **Memory** (`memory-backend` feature): non-persistent, single-process, for tests
//!   and local dev
//!
//! Select the backend via `MX_METADATA_BACKEND=redis`, `=kubernetes`, or `=memory`.

use async_trait::async_trait;
use modelexpress_common::grpc::p2p::{
    ArtifactSourceMetadata, SourceIdentity, SourceStatus, TensorMemoryType, TensorSourceMetadata,
    WorkerMetadata,
};
use std::collections::HashMap;
use std::sync::Arc;

pub mod instrumented;
pub mod kubernetes;
#[cfg(feature = "memory-backend")]
pub mod memory;
pub mod redis;

/// Result type for metadata operations
pub type MetadataResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Model metadata record returned from backends
#[derive(Debug, Clone)]
pub struct ModelMetadataRecord {
    /// 16-char hex key derived from SourceIdentity hash
    pub source_id: String,
    /// Unique identifier for this running worker (UUID)
    pub worker_id: String,
    /// Human-readable model name from SourceIdentity
    pub model_name: String,
    pub workers: Vec<WorkerRecord>,
    pub published_at: i64,
    /// Full SourceIdentity that produced ``source_id``.
    ///
    /// Older records (written before this field was added) leave it ``None``.
    /// New v2 RL clients (NemoRL `update_weights_via_mx`) read framework-level
    /// state from `identity.extra_parameters` (training_step, role, shape
    /// registry, dirty experts). Backends are responsible for round-tripping
    /// the entire SourceIdentity message; pre-existing records continue to
    /// work because the field is optional.
    pub identity: Option<SourceIdentity>,
}

/// Lightweight reference to a source worker (no tensor metadata).
/// Used by `list_workers` to support the `ListSources` RPC.
#[derive(Debug, Clone)]
pub struct SourceInstanceInfo {
    pub source_id: String,
    pub worker_id: String,
    pub model_name: String,
    /// Global rank of this worker.
    pub worker_rank: u32,
    /// Worker lifecycle status (maps to `SourceStatus` proto enum).
    pub status: i32,
    /// Timestamp of last status update (unix millis).
    pub updated_at: i64,
    /// Runtime accelerator family for compatibility filtering (e.g. "cuda").
    /// Empty when unknown (records that predate the field).
    pub accelerator: String,
    /// Source-published busyness in [0, 1] (default provider: RDMA NIC
    /// utilization), refreshed via UpdateStatus heartbeats. `None` when the
    /// source has not reported one (older client, or a provider with no
    /// signal); `Some(0.0)` is a measured idle. Consumed by the client
    /// `load_aware` selector, which ranks `None` as a neutral prior.
    pub source_load: Option<f32>,
    /// Datacenter topology domain values keyed by level. Empty when unknown.
    pub topology: HashMap<String, String>,
    /// Replica this worker belongs to. Empty when unknown.
    pub replica_key: String,
    /// Training step/version from SourceIdentity.extra_parameters, when present.
    pub training_step: Option<u64>,
    /// Stable topology/registry digest, when published by the source.
    pub layout_signature: Option<String>,
}

/// The READY ranks of one replica of a source.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadyReplica {
    /// Empty for the group of workers whose replica key is unknown. Their ranks
    /// may belong to several replicas, so the group is never a complete
    /// replica; it only says which ranks some such worker can serve.
    pub replica_key: String,
    /// Distinct ranks currently READY, one per listed `worker_id`: a worker
    /// that publishes several ranks under one `worker_id` counts once.
    pub ready_ranks: u32,
    /// Topology values shared by every READY rank. A level whose value differs
    /// between ranks, or that some rank did not publish, is left out.
    pub topology: HashMap<String, String>,
}

/// Whether a READY worker's last heartbeat is recent enough to serve. Workers
/// that stopped heartbeating stay READY until the reaper marks them STALE.
pub(crate) fn ready_source_is_fresh(
    info: &SourceInstanceInfo,
    now_ms: i64,
    heartbeat_timeout_ms: u64,
) -> bool {
    if info.updated_at <= 0 {
        return false;
    }

    let age_ms = now_ms.saturating_sub(info.updated_at).max(0) as u64;
    age_ms <= heartbeat_timeout_ms
}

/// Counts only READY ranks that are alive by the same rule `ListSources` uses,
/// so every replica counted here can be found there.
pub(crate) fn group_ready_replicas(
    workers: Vec<SourceInstanceInfo>,
    now_ms: i64,
    heartbeat_timeout_ms: u64,
) -> Vec<ReadyReplica> {
    let mut by_replica: HashMap<String, (std::collections::HashSet<u32>, HashMap<String, String>)> =
        HashMap::new();
    for worker in workers {
        if worker.status != SourceStatus::Ready as i32
            || !ready_source_is_fresh(&worker, now_ms, heartbeat_timeout_ms)
        {
            continue;
        }
        match by_replica.get_mut(&worker.replica_key) {
            Some((ranks, topology)) => {
                ranks.insert(worker.worker_rank);
                topology.retain(|level, value| worker.topology.get(level) == Some(value));
            }
            None => {
                by_replica.insert(
                    worker.replica_key,
                    (
                        std::collections::HashSet::from([worker.worker_rank]),
                        worker.topology,
                    ),
                );
            }
        }
    }
    by_replica
        .into_iter()
        .map(|(replica_key, (ranks, topology))| ReadyReplica {
            replica_key,
            ready_ranks: u32::try_from(ranks.len()).unwrap_or(u32::MAX),
            topology,
        })
        .collect()
}

pub(crate) fn parse_training_step(extra_parameters: &HashMap<String, String>) -> Option<u64> {
    extra_parameters
        .get("training_step")
        .or_else(|| extra_parameters.get("version"))
        .and_then(|value| value.parse::<u64>().ok())
}

/// Stored tensor records omit the VRAM default, so they match records written
/// before `mem_type` existed.
pub(crate) fn is_vram_mem_type(mem_type: &i32) -> bool {
    *mem_type == TensorMemoryType::Vram as i32
}

pub(crate) fn parse_layout_signature(extra_parameters: &HashMap<String, String>) -> Option<String> {
    extra_parameters
        .get("layout_signature")
        .filter(|value| !value.is_empty())
        .cloned()
}

/// Backend-specific metadata for a worker
#[derive(Debug, Clone, PartialEq)]
pub enum BackendMetadataRecord {
    /// Serialized NIXL agent metadata for RDMA connections
    Nixl(Vec<u8>),
    /// Mooncake TransferEngine session ID ("ip:port")
    TransferEngine(String),
    /// No backend metadata provided
    None,
}

impl BackendMetadataRecord {
    /// Reconstruct from flat fields (used by Redis JSON and K8s CRD deserialization).
    ///
    /// When `backend_type` is provided, it is used as the authoritative discriminator.
    /// Falls back to field-inference for backwards compatibility with records written
    /// before `backend_type` was persisted.
    pub fn from_flat(
        nixl_metadata: Vec<u8>,
        transfer_engine_session_id: Option<String>,
        backend_type: Option<&str>,
    ) -> Self {
        match backend_type {
            Some("transfer_engine") => {
                let sid = transfer_engine_session_id.unwrap_or_default();
                Self::TransferEngine(sid)
            }
            Some("nixl") => Self::Nixl(nixl_metadata),
            Some("none") => Self::None,
            // Unknown or missing backend_type: infer from fields (backwards compat)
            _ => {
                if let Some(sid) = transfer_engine_session_id
                    && !sid.is_empty()
                {
                    return Self::TransferEngine(sid);
                }
                if !nixl_metadata.is_empty() {
                    return Self::Nixl(nixl_metadata);
                }
                Self::None
            }
        }
    }

    /// Returns the backend type string for persistence.
    pub fn backend_type_str(&self) -> &'static str {
        match self {
            Self::Nixl(_) => "nixl",
            Self::TransferEngine(_) => "transfer_engine",
            Self::None => "none",
        }
    }
}

/// Worker metadata record
#[derive(Debug, Clone)]
pub struct WorkerRecord {
    pub worker_rank: u32,
    pub backend_metadata: BackendMetadataRecord,
    pub tensors: Vec<TensorRecord>,
    /// Worker lifecycle status (maps to `SourceStatus` proto enum)
    pub status: i32,
    /// Timestamp of last status update (unix millis)
    pub updated_at: i64,
    /// P2P: NIXL listen thread endpoint (host:port)
    pub metadata_endpoint: String,
    /// P2P: NIXL agent name for remote identification
    pub agent_name: String,
    /// P2P: Worker gRPC endpoint for tensor manifest (host:port)
    pub worker_grpc_endpoint: String,
    /// Runtime accelerator family for compatibility filtering.
    pub accelerator: String,
    /// Source-published busyness in [0, 1]. Not carried on WorkerMetadata;
    /// set by UpdateStatus heartbeats (see `update_status`).
    pub source_load: Option<f32>,
    /// Datacenter topology domain values keyed by level. Static per node.
    pub topology: HashMap<String, String>,
    /// Replica this worker belongs to. Static per worker; empty when unknown.
    pub replica_key: String,
    /// Small discovery summary for file-backed artifact sources.
    pub artifact_source: Option<ArtifactSourceMetadataRecord>,
}

/// Tensor descriptor record
#[derive(Debug, Clone)]
pub struct TensorRecord {
    pub name: String,
    pub addr: u64,
    pub size: u64,
    pub device_id: u32,
    pub dtype: String,
    /// Memory type of addr (maps to `TensorMemoryType` proto enum)
    pub mem_type: i32,
}

/// Bounded artifact discovery summary stored with worker metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ArtifactSourceMetadataRecord {
    pub artifact_id: String,
    pub total_size: u64,
    pub file_count: u32,
    pub chunk_count: u32,
    pub node_rank: u32,
}

// Conversions from gRPC types
impl From<WorkerMetadata> for WorkerRecord {
    #[allow(deprecated)]
    fn from(meta: WorkerMetadata) -> Self {
        use modelexpress_common::grpc::p2p::worker_metadata::BackendMetadata;
        use modelexpress_common::grpc::p2p::worker_metadata::SourcePayload;
        let backend_metadata = match meta.backend_metadata {
            Some(BackendMetadata::NixlMetadata(data)) => BackendMetadataRecord::Nixl(data),
            Some(BackendMetadata::TransferEngineSessionId(sid)) => {
                BackendMetadataRecord::TransferEngine(sid)
            }
            None => BackendMetadataRecord::None,
        };
        let (tensors, artifact_source) = match meta.source_payload {
            Some(SourcePayload::TensorSource(tensor_source)) => (tensor_source.tensors, None),
            Some(SourcePayload::ArtifactSource(artifact)) => (
                Vec::new(),
                Some(ArtifactSourceMetadataRecord::from(artifact)),
            ),
            None => (meta.tensors, None),
        };
        Self {
            worker_rank: meta.worker_rank,
            backend_metadata,
            tensors: tensors.into_iter().map(TensorRecord::from).collect(),
            status: meta.status,
            updated_at: meta.updated_at,
            metadata_endpoint: meta.metadata_endpoint,
            agent_name: meta.agent_name,
            worker_grpc_endpoint: meta.worker_grpc_endpoint,
            accelerator: meta.accelerator,
            // Not on WorkerMetadata; refreshed via UpdateStatus heartbeats.
            source_load: None,
            topology: meta.topology,
            replica_key: meta.replica_key,
            artifact_source,
        }
    }
}

impl From<modelexpress_common::grpc::p2p::TensorDescriptor> for TensorRecord {
    fn from(desc: modelexpress_common::grpc::p2p::TensorDescriptor) -> Self {
        Self {
            name: desc.name,
            addr: desc.addr,
            size: desc.size,
            device_id: desc.device_id,
            dtype: desc.dtype,
            mem_type: desc.mem_type,
        }
    }
}

// Conversions back to gRPC types
impl From<WorkerRecord> for WorkerMetadata {
    #[allow(deprecated)]
    fn from(record: WorkerRecord) -> Self {
        use modelexpress_common::grpc::p2p::worker_metadata::BackendMetadata;
        use modelexpress_common::grpc::p2p::worker_metadata::SourcePayload;
        let tensors: Vec<modelexpress_common::grpc::p2p::TensorDescriptor> = record
            .tensors
            .into_iter()
            .map(modelexpress_common::grpc::p2p::TensorDescriptor::from)
            .collect();
        let (legacy_tensors, source_payload) = match record.artifact_source {
            Some(artifact) => (
                Vec::new(),
                SourcePayload::ArtifactSource(ArtifactSourceMetadata::from(artifact)),
            ),
            None => (
                tensors.clone(),
                SourcePayload::TensorSource(TensorSourceMetadata {
                    tensors: tensors.clone(),
                }),
            ),
        };
        let backend_metadata = match record.backend_metadata {
            BackendMetadataRecord::Nixl(data) => Some(BackendMetadata::NixlMetadata(data)),
            BackendMetadataRecord::TransferEngine(sid) => {
                Some(BackendMetadata::TransferEngineSessionId(sid))
            }
            BackendMetadataRecord::None => None,
        };
        Self {
            worker_rank: record.worker_rank,
            backend_metadata,
            status: record.status,
            updated_at: record.updated_at,
            metadata_endpoint: record.metadata_endpoint,
            agent_name: record.agent_name,
            worker_grpc_endpoint: record.worker_grpc_endpoint,
            accelerator: record.accelerator,
            topology: record.topology,
            replica_key: record.replica_key,
            tensors: legacy_tensors,
            source_payload: Some(source_payload),
        }
    }
}

impl From<TensorRecord> for modelexpress_common::grpc::p2p::TensorDescriptor {
    fn from(record: TensorRecord) -> Self {
        Self {
            name: record.name,
            addr: record.addr,
            size: record.size,
            device_id: record.device_id,
            dtype: record.dtype,
            mem_type: record.mem_type,
        }
    }
}

impl From<ArtifactSourceMetadata> for ArtifactSourceMetadataRecord {
    fn from(meta: ArtifactSourceMetadata) -> Self {
        Self {
            artifact_id: meta.artifact_id,
            total_size: meta.total_size,
            file_count: meta.file_count,
            chunk_count: meta.chunk_count,
            node_rank: meta.node_rank,
        }
    }
}

impl From<ArtifactSourceMetadataRecord> for ArtifactSourceMetadata {
    fn from(record: ArtifactSourceMetadataRecord) -> Self {
        Self {
            artifact_id: record.artifact_id,
            total_size: record.total_size,
            file_count: record.file_count,
            chunk_count: record.chunk_count,
            node_rank: record.node_rank,
        }
    }
}

/// Trait for metadata backend implementations
#[cfg_attr(test, mockall::automock)]
#[allow(clippy::too_many_arguments)]
#[async_trait]
pub trait MetadataBackend: Send + Sync {
    /// Connect to the backend (initialize connections, etc.)
    async fn connect(&self) -> MetadataResult<()>;

    /// Attempt to acquire an opt-in cold-start donor lease.
    async fn try_acquire_donor_lease(
        &self,
        _compatibility_key: &str,
        _owner_token: &str,
        _duration: std::time::Duration,
    ) -> MetadataResult<bool> {
        Err("donor leases are not supported by this metadata backend".into())
    }

    /// Renew an owned cold-start donor lease.
    async fn renew_donor_lease(
        &self,
        _compatibility_key: &str,
        _owner_token: &str,
        _duration: std::time::Duration,
    ) -> MetadataResult<bool> {
        Err("donor leases are not supported by this metadata backend".into())
    }

    /// Release an owned cold-start donor lease.
    async fn release_donor_lease(
        &self,
        _compatibility_key: &str,
        _owner_token: &str,
    ) -> MetadataResult<bool> {
        Err("donor leases are not supported by this metadata backend".into())
    }

    /// Publish metadata for a source worker.
    /// `worker_id` uniquely identifies this running pod/process among all replicas
    /// with the same identity. The backend derives `mx_source_id` from `identity`.
    async fn publish_metadata(
        &self,
        identity: &SourceIdentity,
        worker_id: &str,
        worker: WorkerMetadata,
        pod_name: &str,
        pod_uid: &str,
        pod_namespace: &str,
    ) -> MetadataResult<()>;

    /// Get full tensor metadata for one specific worker.
    /// Returns `None` if the worker is not found.
    async fn get_metadata(
        &self,
        source_id: &str,
        worker_id: &str,
    ) -> MetadataResult<Option<ModelMetadataRecord>>;

    /// List available workers, optionally filtered by source_id and status.
    /// `source_id`: if `Some`, return only workers for that source; if `None`, all sources.
    /// `status_filter`: if `Some(s)`, return only workers where at least one rank has
    /// status `s`.
    async fn list_workers(
        &self,
        source_id: Option<String>,
        status_filter: Option<SourceStatus>,
    ) -> MetadataResult<Vec<SourceInstanceInfo>>;

    /// List workers with lightweight discovery predicates applied before the
    /// caller fetches full tensor metadata. Backends may override this to push
    /// filtering and batching into their storage engine.
    async fn list_workers_filtered(
        &self,
        source_id: Option<String>,
        status_filter: Option<SourceStatus>,
        model_name_filter: Option<String>,
        worker_rank_filter: Option<u32>,
        min_training_step: Option<u64>,
        min_updated_at: Option<i64>,
        limit: Option<usize>,
    ) -> MetadataResult<Vec<SourceInstanceInfo>> {
        let mut workers = self.list_workers(source_id, status_filter).await?;
        workers.retain(|worker| {
            model_name_filter
                .as_ref()
                .is_none_or(|model| worker.model_name == *model)
                && worker_rank_filter.is_none_or(|rank| worker.worker_rank == rank)
                && min_training_step
                    .is_none_or(|step| worker.training_step.is_some_and(|v| v >= step))
                && min_updated_at.is_none_or(|timestamp| worker.updated_at >= timestamp)
        });
        workers.sort_by_key(|worker| std::cmp::Reverse(worker.updated_at));
        if let Some(limit) = limit.filter(|value| *value > 0) {
            workers.truncate(limit);
        }
        Ok(workers)
    }

    /// Replicas of a source with their READY rank counts, grouped by
    /// `replica_key`. Workers without a replica key are grouped under an empty
    /// key. A replica is fully ready when `ready_ranks` equals its world size,
    /// which the caller supplies (fan-out gets it in each request).
    async fn list_ready_replicas(&self, source_id: &str) -> MetadataResult<Vec<ReadyReplica>> {
        let workers = self
            .list_workers_filtered(
                Some(source_id.to_string()),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .await?;
        Ok(group_ready_replicas(
            workers,
            chrono::Utc::now().timestamp_millis(),
            modelexpress_common::envs::heartbeat_timeout_secs().saturating_mul(1000),
        ))
    }

    /// Remove all workers of a source by mx_source_id
    async fn remove_metadata(&self, source_id: &str) -> MetadataResult<()>;

    /// Remove a single worker by source_id and worker_id.
    /// Used by the reaper to garbage-collect individual stale entries.
    async fn remove_worker(&self, source_id: &str, worker_id: &str) -> MetadataResult<()>;

    /// List all registered source IDs and their model names
    async fn list_sources(&self) -> MetadataResult<Vec<(String, String)>>;

    /// Patch the status of a worker for a specific worker.
    async fn update_status(
        &self,
        source_id: &str,
        worker_id: &str,
        worker_rank: u32,
        status: SourceStatus,
        updated_at: i64,
        source_load: Option<f32>,
    ) -> MetadataResult<()>;
}

pub use crate::backend_config::BackendConfig;

/// Create a backend from configuration.
pub async fn create_backend(config: BackendConfig) -> MetadataResult<Arc<dyn MetadataBackend>> {
    match config {
        BackendConfig::Redis { url } => {
            let backend = redis::RedisBackend::new(&url);
            backend.connect().await?;
            Ok(Arc::new(backend) as Arc<dyn MetadataBackend>)
        }
        BackendConfig::RedisCluster { .. } => {
            Err("redis-cluster backend is not yet supported for P2P metadata".into())
        }
        BackendConfig::Kubernetes { namespace } => {
            let backend = kubernetes::KubernetesBackend::new(&namespace).await?;
            backend.connect().await?;
            Ok(Arc::new(backend) as Arc<dyn MetadataBackend>)
        }
        #[cfg(feature = "memory-backend")]
        BackendConfig::Memory => {
            let backend = memory::InMemoryMetadataBackend::new();
            backend.connect().await?;
            Ok(Arc::new(backend) as Arc<dyn MetadataBackend>)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ReadyReplica, SourceInstanceInfo, group_ready_replicas, parse_layout_signature,
        parse_training_step,
    };
    use modelexpress_common::grpc::p2p::SourceStatus;
    use std::collections::HashMap;

    const NOW_MS: i64 = 1_700_000_000_000;
    const HEARTBEAT_TIMEOUT_MS: u64 = 90_000;

    fn worker(
        replica_key: &str,
        rank: u32,
        status: SourceStatus,
        rack: &str,
    ) -> SourceInstanceInfo {
        SourceInstanceInfo {
            source_id: "abc123def456abcd".to_string(),
            worker_id: format!("{replica_key}-{rank}"),
            model_name: "my-model".to_string(),
            worker_rank: rank,
            status: status as i32,
            updated_at: NOW_MS,
            accelerator: String::new(),
            source_load: None,
            topology: HashMap::from([
                ("zone".to_string(), "a".to_string()),
                ("rack".to_string(), rack.to_string()),
            ]),
            replica_key: replica_key.to_string(),
            training_step: None,
            layout_signature: None,
        }
    }

    #[test]
    fn groups_ready_ranks_by_replica_key() {
        let mut expired = worker("r4", 0, SourceStatus::Ready, "r1");
        expired.updated_at = NOW_MS - HEARTBEAT_TIMEOUT_MS as i64 - 1;
        let mut no_timestamp = worker("r5", 0, SourceStatus::Ready, "r1");
        no_timestamp.updated_at = 0;
        let mut replicas = group_ready_replicas(
            vec![
                worker("r1", 0, SourceStatus::Ready, "r1"),
                worker("r1", 1, SourceStatus::Ready, "r2"),
                // A republished rank counts once.
                worker("r1", 1, SourceStatus::Ready, "r2"),
                worker("r2", 0, SourceStatus::Ready, "r1"),
                worker("r2", 1, SourceStatus::Stale, "r1"),
                worker("r3", 0, SourceStatus::Initializing, "r1"),
                // READY but past the heartbeat timeout, as ListSources treats it.
                expired,
                // READY but with no timestamp recorded.
                no_timestamp,
                // Workers from writers that predate replica_key share the empty
                // key, whichever replica they belong to.
                worker("", 0, SourceStatus::Ready, "r1"),
                worker("", 0, SourceStatus::Ready, "r1"),
                worker("", 1, SourceStatus::Ready, "r1"),
            ],
            NOW_MS,
            HEARTBEAT_TIMEOUT_MS,
        );
        replicas.sort_by(|a, b| a.replica_key.cmp(&b.replica_key));

        assert_eq!(
            replicas,
            vec![
                ReadyReplica {
                    replica_key: String::new(),
                    ready_ranks: 2,
                    topology: HashMap::from([
                        ("zone".to_string(), "a".to_string()),
                        ("rack".to_string(), "r1".to_string()),
                    ]),
                },
                ReadyReplica {
                    replica_key: "r1".to_string(),
                    ready_ranks: 2,
                    // The ranks disagree on rack, so only zone is shared.
                    topology: HashMap::from([("zone".to_string(), "a".to_string())]),
                },
                ReadyReplica {
                    replica_key: "r2".to_string(),
                    ready_ranks: 1,
                    topology: HashMap::from([
                        ("zone".to_string(), "a".to_string()),
                        ("rack".to_string(), "r1".to_string()),
                    ]),
                },
            ]
        );
    }

    #[cfg(feature = "memory-backend")]
    #[tokio::test]
    async fn memory_backend_lists_ready_replicas() {
        use super::{MetadataBackend, memory::InMemoryMetadataBackend};
        use crate::p2p::source_identity::compute_mx_source_id;
        use modelexpress_common::grpc::p2p::{SourceIdentity, WorkerMetadata};

        let backend = InMemoryMetadataBackend::new();
        let identity = SourceIdentity {
            model_name: "my-model".to_string(),
            tensor_parallel_size: 2,
            ..Default::default()
        };
        for (worker_id, replica_key, rank) in [("w0", "r1", 0), ("w1", "r1", 1), ("w2", "", 0)] {
            backend
                .publish_metadata(
                    &identity,
                    worker_id,
                    WorkerMetadata {
                        worker_rank: rank,
                        status: SourceStatus::Ready as i32,
                        updated_at: chrono::Utc::now().timestamp_millis(),
                        replica_key: replica_key.to_string(),
                        ..Default::default()
                    },
                    "",
                    "",
                    "",
                )
                .await
                .expect("publish");
        }

        let source_id = compute_mx_source_id(&identity).expect("source id");
        let mut replicas = backend
            .list_ready_replicas(&source_id)
            .await
            .expect("list ready replicas");
        replicas.sort_by(|a, b| a.replica_key.cmp(&b.replica_key));
        let counts: Vec<(&str, u32)> = replicas
            .iter()
            .map(|replica| (replica.replica_key.as_str(), replica.ready_ranks))
            .collect();
        assert_eq!(counts, vec![("", 1), ("r1", 2)]);
    }

    #[cfg(feature = "memory-backend")]
    #[tokio::test]
    async fn memory_backend_rejects_donor_leases() {
        use super::{MetadataBackend, memory::InMemoryMetadataBackend};
        use std::time::Duration;

        let backend = InMemoryMetadataBackend::new();
        let ttl = Duration::from_secs(10);
        let errors = [
            backend.try_acquire_donor_lease("key", "owner", ttl).await,
            backend.renew_donor_lease("key", "owner", ttl).await,
            backend.release_donor_lease("key", "owner").await,
        ];
        for result in errors {
            assert!(matches!(
                result,
                Err(error) if error.to_string().contains(
                    "donor leases are not supported by this metadata backend"
                )
            ));
        }
    }

    #[test]
    fn parses_training_step_with_version_fallback() {
        let mut values = HashMap::new();
        values.insert("version".to_string(), "41".to_string());
        assert_eq!(parse_training_step(&values), Some(41));

        values.insert("training_step".to_string(), "42".to_string());
        assert_eq!(parse_training_step(&values), Some(42));

        values.insert("training_step".to_string(), "not-a-number".to_string());
        assert_eq!(parse_training_step(&values), None);
    }

    #[test]
    fn parses_non_empty_layout_signature() {
        let mut values = HashMap::new();
        assert_eq!(parse_layout_signature(&values), None);
        values.insert("layout_signature".to_string(), String::new());
        assert_eq!(parse_layout_signature(&values), None);
        values.insert("layout_signature".to_string(), "abc123".to_string());
        assert_eq!(parse_layout_signature(&values).as_deref(), Some("abc123"));
    }
}
