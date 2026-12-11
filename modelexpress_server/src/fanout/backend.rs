// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend abstraction for fan-out assignments.
//!
//! Requests here are the gRPC requests after validation, plus what the service
//! adds: the candidate peers from the P2P registry and the slot limits.

use async_trait::async_trait;

pub mod redis;

pub type FanoutResult<T> = Result<T, FanoutBackendError>;

#[derive(Debug, thiserror::Error)]
pub enum FanoutBackendError {
    #[error("{0}")]
    InvalidArgument(String),
    /// The assignment is no longer current: it expired, was revoked or
    /// replaced, or the replica finished loading.
    #[error("assignment is no longer current")]
    Stale,
    /// The request disagrees with what the replica's other ranks sent.
    #[error("{0}")]
    Mismatch(String),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    Unavailable(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdPool {
    Storage,
    Trainer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainEnforcement {
    Required,
    Preferred,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferDomain {
    /// "<domain>=<value>", for example "zone=us-east-1a".
    pub domain: String,
    pub enforcement: DomainEnforcement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferOutcome {
    Success,
    FailedSource,
    FailedLocal,
}

/// One rank of a replica. Every request names the group its keys live in
/// (model and revision), the weights (mx_source_id) and the replica.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaRank {
    pub model_name: String,
    pub revision: String,
    pub mx_source_id: String,
    pub replica_key: String,
    pub worker_rank: u32,
}

/// A ready peer replica that can serve this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub replica_key: String,
    /// The peer's "<domain>=<value>" for the requesting replica's domain key,
    /// or empty when the replica has no domain or the peer published none.
    pub domain: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotLimits {
    /// Pulls in flight from one source replica (c).
    pub max_transfers_per_source: u32,
    /// Cold starts in flight per pool and domain (k).
    pub max_cold_starts: u32,
    pub lease_ttl_ms: u64,
    /// Time an assignment has to finish, not extended by renewing.
    pub deadline_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcquireRequest {
    pub replica: ReplicaRank,
    pub replica_world_size: u32,
    pub cold_pool: ColdPool,
    pub transfer_domain: Option<TransferDomain>,
    pub candidates: Vec<Candidate>,
    /// Sources without a replica key (older clients) cover every rank.
    pub existing_sources: bool,
    pub limits: SlotLimits,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    PullFromPeer { source_replica_key: String },
    ColdStart { pool: ColdPool },
    UseExistingSources,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    pub decision: Decision,
    pub assignment_id: String,
    pub ttl_ms: u64,
    pub attempt: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcquireOutcome {
    Assigned(Assignment),
    Wait { attempt: u32 },
}

#[async_trait]
pub trait FanoutBackend: Send + Sync {
    /// Returns the replica's current assignment, makes one, or asks it to wait.
    async fn acquire(&self, request: &AcquireRequest) -> FanoutResult<AcquireOutcome>;

    /// Extends the assignment's lease and returns the time left before it
    /// expires, which the deadline can make shorter than `lease_ttl_ms`.
    async fn renew(
        &self,
        replica: &ReplicaRank,
        assignment_id: &str,
        lease_ttl_ms: u64,
    ) -> FanoutResult<u64>;

    /// Records one rank's outcome for the assignment.
    async fn release(
        &self,
        replica: &ReplicaRank,
        assignment_id: &str,
        outcome: TransferOutcome,
    ) -> FanoutResult<()>;
}
