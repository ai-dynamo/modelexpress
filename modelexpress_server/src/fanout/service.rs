// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in checkpoint contract. Never reinterpret a legacy rank-paired request.

use super::backend::{
    AcquireOutcome, AcquireRequest, ColdPool, Decision, FanoutBackend, FanoutBackendError,
    ReplicaRank, SlotLimits, TransferOutcome,
    redis::{RedisFanoutBackend, SnapshotRelease},
};
use modelexpress_common::grpc::fanout::{
    self as pb, acquire_slot_response::Decision as Reply, fanout_service_server::FanoutService,
};
use std::collections::HashSet;
use std::net::SocketAddrV4;
use tonic::{Request, Response, Status};

const VERSION: u32 = 1;
const MAX_RANKS: u32 = 1024;
const LIMITS: SlotLimits = SlotLimits {
    max_transfers_per_source: 1,
    max_cold_starts: 1,
    lease_ttl_ms: 60_000,
    deadline_ms: 3_300_000,
};

// SGLang workers reach admission after distributed initialization. Give a
// preferred replica time to join even when both processes launch together.
const COLD_GRACE_MS: u64 = 25_000;

pub(crate) struct CheckpointFanout {
    backend: RedisFanoutBackend,
    preferred_tp: Option<u32>,
    max_transfers_per_source: u32,
}

fn status(error: FanoutBackendError) -> Status {
    match error {
        FanoutBackendError::Stale => Status::failed_precondition("stale fan-out assignment"),
        FanoutBackendError::InvalidArgument(message) | FanoutBackendError::Mismatch(message) => {
            Status::invalid_argument(message)
        }
        FanoutBackendError::Unavailable(_) => Status::unavailable("fan-out backend unavailable"),
        FanoutBackendError::Internal(_) => Status::internal("fan-out backend error"),
    }
}

fn hex_id(value: &str, size: usize) -> bool {
    value.len() == size
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn member(
    key: Option<pb::CheckpointKey>,
    replica_key: String,
    worker_rank: u32,
) -> Result<ReplicaRank, &'static str> {
    let key = key.ok_or("checkpoint protocol required")?;
    if key.version != VERSION
        || !hex_id(&key.digest, 64)
        || !hex_id(&replica_key, 32)
        || worker_rank >= MAX_RANKS
        || key.domain.len() > 256
        || !key
            .domain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"=-_./:".contains(&b))
    {
        return Err("invalid checkpoint or replica key");
    }
    // A dedicated namespace keeps the domain and raw representation separate
    // from legacy layout hashes. No domain relaxation across trusted campaigns.
    Ok(ReplicaRank {
        model_name: format!("checkpoint-v1/{}", key.domain),
        revision: key.digest.clone(),
        mx_source_id: key.digest,
        replica_key,
        worker_rank,
    })
}

impl CheckpointFanout {
    pub(crate) async fn connect(url: &str) -> Result<Self, FanoutBackendError> {
        let preferred_tp = modelexpress_common::envs::cross_topology_preferred_tp()
            .map_err(FanoutBackendError::InvalidArgument)?;
        if let Some(tp) = preferred_tp {
            if tp > MAX_RANKS {
                return Err(FanoutBackendError::InvalidArgument(format!(
                    "preferred TP exceeds {MAX_RANKS} ranks"
                )));
            }
            tracing::info!(tp, grace_ms = COLD_GRACE_MS, "Preferred checkpoint reader");
        }
        let max_transfers_per_source =
            modelexpress_common::envs::cross_topology_max_transfers_per_source()
                .map_err(FanoutBackendError::InvalidArgument)?;
        tracing::info!(max_transfers_per_source, "Checkpoint pull capacity");
        Ok(Self {
            max_transfers_per_source,
            backend: RedisFanoutBackend::connect(url).await?,
            preferred_tp,
        })
    }
}

#[tonic::async_trait]
impl FanoutService for CheckpointFanout {
    async fn acquire_slot(
        &self,
        request: Request<pb::AcquireSlotRequest>,
    ) -> Result<Response<pb::AcquireSlotResponse>, Status> {
        let q = request.into_inner();
        if q.identity.is_some()
            || q.cold_pools != [pb::ColdPool::Storage as i32]
            || q.replica_world_size > MAX_RANKS
            || q.worker_rank >= q.replica_world_size
            || !q.transfer_domain.is_empty()
            || q.transfer_domain_enforcement != 0
            || q.wait_timeout_ms != 0
        {
            return Err(Status::invalid_argument(
                "expected a checkpoint storage request",
            ));
        }
        let req = AcquireRequest {
            replica: member(q.checkpoint, q.replica_key, q.worker_rank)
                .map_err(Status::invalid_argument)?,
            replica_world_size: q.replica_world_size,
            cold_pool: ColdPool::Storage,
            transfer_domain: None,
            candidates: Vec::new(),
            existing_sources: false,
            limits: SlotLimits {
                max_transfers_per_source: self.max_transfers_per_source,
                ..LIMITS
            },
        };
        let mut response = pb::AcquireSlotResponse {
            checkpoint_version: VERSION,
            ..Default::default()
        };
        let grace_ms = match self.preferred_tp {
            Some(tp) if tp != req.replica_world_size => COLD_GRACE_MS,
            _ => 0,
        };
        match self
            .backend
            .acquire_inner(&req, Some(grace_ms))
            .await
            .map_err(status)?
        {
            AcquireOutcome::Wait { attempt } => {
                response.attempt = attempt;
                response.decision = Some(Reply::Wait(pb::Wait {}));
            }
            AcquireOutcome::Assigned(slot) => {
                response.assignment_id = slot.assignment_id;
                response.attempt = slot.attempt;
                response.ttl_ms = slot.ttl_ms as u32;
                response.decision = Some(match slot.decision {
                    Decision::ColdStart {
                        pool: ColdPool::Storage,
                    } => Reply::ColdStart(pb::ColdStart {
                        pool: pb::ColdPool::Storage as i32,
                    }),
                    Decision::PullFromPeer { source_replica_key } => {
                        let data = self
                            .backend
                            .snapshot(&req.replica, &response.assignment_id)
                            .await
                            .map_err(status)?;
                        let (generation, endpoints) = serde_json::from_str(&data)
                            .map_err(|_| Status::internal("invalid stored publication"))?;
                        Reply::PullFromPeer(pb::PullFromPeer {
                            source_replica_key,
                            publication: Some(pb::CheckpointPublication {
                                generation,
                                endpoints,
                            }),
                        })
                    }
                    _ => return Err(Status::internal("unexpected checkpoint decision")),
                });
            }
        }
        Ok(Response::new(response))
    }

    async fn renew_slot(
        &self,
        request: Request<pb::RenewSlotRequest>,
    ) -> Result<Response<pb::RenewSlotResponse>, Status> {
        let q = request.into_inner();
        if q.identity.is_some() || q.assignment_id.is_empty() {
            return Err(Status::invalid_argument("expected checkpoint assignment"));
        }
        let rank =
            member(q.checkpoint, q.replica_key, q.worker_rank).map_err(Status::invalid_argument)?;
        let ttl = if q.generation.is_empty() {
            self.backend
                .renew(&rank, &q.assignment_id, LIMITS.lease_ttl_ms)
                .await
                .map_err(status)?
        } else {
            self.backend
                .heartbeat(&rank, &q.assignment_id, &q.generation, LIMITS.lease_ttl_ms)
                .await
                .map_err(status)?;
            LIMITS.lease_ttl_ms
        };
        Ok(Response::new(pb::RenewSlotResponse { ttl_ms: ttl as u32 }))
    }

    async fn release_slot(
        &self,
        request: Request<pb::ReleaseSlotRequest>,
    ) -> Result<Response<pb::ReleaseSlotResponse>, Status> {
        let q = request.into_inner();
        if q.identity.is_some() || q.assignment_id.is_empty() {
            return Err(Status::invalid_argument("expected checkpoint assignment"));
        }
        let rank =
            member(q.checkpoint, q.replica_key, q.worker_rank).map_err(Status::invalid_argument)?;
        let outcome = match pb::TransferOutcome::try_from(q.outcome).unwrap_or_default() {
            pb::TransferOutcome::Success => TransferOutcome::Success,
            pb::TransferOutcome::FailedSource => TransferOutcome::FailedSource,
            pb::TransferOutcome::FailedLocal => TransferOutcome::FailedLocal,
            _ => return Err(Status::invalid_argument("missing outcome")),
        };
        let part = q.publication.unwrap_or_default();
        let world = part.endpoints.len();
        let publication = if world == 0 && part.generation.is_empty() {
            String::new()
        } else {
            let mut seen = HashSet::new();
            if outcome != TransferOutcome::Success
                || !hex_id(&part.generation, 64)
                || world == 0
                || world > MAX_RANKS as usize
                || !part.endpoints.iter().all(|s| {
                    s.parse::<SocketAddrV4>().is_ok_and(|a| {
                        a.port() != 0
                            && !a.ip().is_unspecified()
                            && !a.ip().is_multicast()
                            && seen.insert(a)
                    })
                })
            {
                return Err(Status::invalid_argument("invalid checkpoint publication"));
            }
            serde_json::to_string(&(&part.generation, part.endpoints))
                .map_err(|_| Status::internal("cannot encode publication"))?
        };
        let snapshot = SnapshotRelease {
            publication,
            world,
            generation: part.generation,
            ttl_ms: LIMITS.lease_ttl_ms,
        };
        self.backend
            .release_inner(&rank, &q.assignment_id, outcome, Some(snapshot))
            .await
            .map_err(status)?;
        Ok(Response::new(pb::ReleaseSlotResponse {}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn service() -> (CheckpointFanout, pb::CheckpointKey) {
        let url = std::env::var("MX_TEST_REDIS_URL")
            .unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string());
        let service = CheckpointFanout {
            backend: RedisFanoutBackend::connect(&url).await.expect("Redis"),
            preferred_tp: Some(4),
            max_transfers_per_source: 2,
        };
        let checkpoint = pb::CheckpointKey {
            version: VERSION,
            digest: uuid::Uuid::new_v4().simple().to_string().repeat(2),
            ..Default::default()
        };
        (service, checkpoint)
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn tp4_can_win_after_tp8_polls_first() {
        let (service, checkpoint) = service().await;
        let request = |tp, rank| {
            Request::new(pb::AcquireSlotRequest {
                checkpoint: Some(checkpoint.clone()),
                replica_key: format!("{tp:032x}"),
                replica_world_size: tp,
                worker_rank: rank,
                cold_pools: vec![pb::ColdPool::Storage as i32],
                ..Default::default()
            })
        };

        let first = service.acquire_slot(request(8, 0)).await.expect("TP8");
        assert!(matches!(first.into_inner().decision, Some(Reply::Wait(_))));
        let reader = service.acquire_slot(request(4, 0)).await.expect("TP4");
        assert!(matches!(
            reader.into_inner().decision,
            Some(Reply::ColdStart(_))
        ));
        let other = service
            .acquire_slot(request(8, 7))
            .await
            .expect("TP8 rank 7");
        assert!(matches!(other.into_inner().decision, Some(Reply::Wait(_))));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn concurrent_pulls_hold_one_slot_per_replica_until_all_ranks_finish() {
        let (service, checkpoint) = service().await;
        let acquire = |id: u32, rank| {
            service.acquire_slot(Request::new(pb::AcquireSlotRequest {
                checkpoint: Some(checkpoint.clone()),
                replica_key: format!("{id:032x}"),
                replica_world_size: if id == 0 { 4 } else { 2 },
                worker_rank: rank,
                cold_pools: vec![pb::ColdPool::Storage as i32],
                ..Default::default()
            }))
        };
        let release = |id: u32, rank, slot: &pb::AcquireSlotResponse| {
            service.release_slot(Request::new(pb::ReleaseSlotRequest {
                checkpoint: Some(checkpoint.clone()),
                replica_key: format!("{id:032x}"),
                worker_rank: rank,
                assignment_id: slot.assignment_id.clone(),
                outcome: pb::TransferOutcome::Success as i32,
                publication: (id == 0).then(|| pb::CheckpointPublication {
                    generation: "a".repeat(64),
                    endpoints: (1..=4).map(|p| format!("127.0.0.1:{p}")).collect(),
                }),
                ..Default::default()
            }))
        };
        let source = acquire(0, 0).await.expect("cold reader").into_inner();
        for rank in 0..4 {
            release(0, rank, &source).await.expect("publish");
        }
        let first = acquire(1, 0).await.expect("first").into_inner();
        let second = acquire(2, 0).await.expect("second").into_inner();
        for slot in [&first, &second] {
            assert!(matches!(slot.decision, Some(Reply::PullFromPeer(_))));
        }
        assert_ne!(first.assignment_id, second.assignment_id);
        let sibling = acquire(1, 1).await.expect("join").into_inner();
        assert_eq!(first.assignment_id, sibling.assignment_id);
        release(1, 0, &first).await.expect("partial release");
        let queued = acquire(3, 0).await.expect("queued").into_inner();
        assert!(matches!(queued.decision, Some(Reply::Wait(_))));
        release(1, 1, &first).await.expect("free slot");
        let next = acquire(3, 0).await.expect("next").into_inner();
        assert!(matches!(next.decision, Some(Reply::PullFromPeer(_))));
    }
}
