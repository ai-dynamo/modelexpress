// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Redis implementation of the fan-out backend. Each operation is one Lua
//! script; `scripts/common.lua` documents the keys.

use std::sync::LazyLock;

use async_trait::async_trait;
use redis::aio::ConnectionManager;
use redis::{AsyncCommands, Script};

use super::{
    AcquireOutcome, AcquireRequest, Assignment, ColdPool, Decision, DomainEnforcement,
    FanoutBackend, FanoutBackendError, FanoutResult, ReplicaRank, TransferOutcome,
};

const COMMON_LUA: &str = include_str!("redis/scripts/common.lua");

// Redis EVAL has no `require`, so each script runs with the shared helpers
// in front of it.
fn with_common(script: &str) -> Script {
    Script::new(&format!("{COMMON_LUA}\n{script}"))
}

static ACQUIRE_SCRIPT: LazyLock<Script> =
    LazyLock::new(|| with_common(include_str!("redis/scripts/acquire.lua")));
static RENEW_SCRIPT: LazyLock<Script> =
    LazyLock::new(|| with_common(include_str!("redis/scripts/renew.lua")));
static RELEASE_SCRIPT: LazyLock<Script> =
    LazyLock::new(|| with_common(include_str!("redis/scripts/release.lua")));

static HEARTBEAT_SCRIPT: LazyLock<Script> =
    LazyLock::new(|| with_common(include_str!("redis/scripts/heartbeat.lua")));

/// Keys of one fan-out group, every mx_source_id of a model and revision,
/// under one hash tag so a script's keys share a cluster slot. The model name
/// is prefixed with its length, so names and revisions containing ':' cannot
/// produce the same tag.
struct GroupKeys {
    prefix: String,
}

impl GroupKeys {
    fn new(replica: &ReplicaRank) -> Self {
        Self {
            prefix: format!(
                "mx:fanout:{{{}:{}:{}}}:",
                replica.model_name.len(),
                replica.model_name,
                replica.revision
            ),
        }
    }

    fn group(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    fn replica(&self, name: &str, replica_key: &str) -> String {
        format!("{}{name}:{replica_key}", self.prefix)
    }
}

fn redis_error(error: redis::RedisError) -> FanoutBackendError {
    if error.is_io_error()
        || error.is_cluster_error()
        || matches!(
            error.kind(),
            redis::ErrorKind::BusyLoadingError
                | redis::ErrorKind::MasterDown
                | redis::ErrorKind::ClusterConnectionNotFound
        )
    {
        FanoutBackendError::Unavailable(error.to_string())
    } else {
        FanoutBackendError::Internal(error.to_string())
    }
}

/// The scripts split values on "|", so keys and domains must not contain it.
fn check_name(what: &str, value: &str, allow_empty: bool) -> FanoutResult<()> {
    if (!allow_empty && value.is_empty()) || value.contains('|') {
        return Err(FanoutBackendError::InvalidArgument(format!(
            "{what} must be non-empty and must not contain '|'"
        )));
    }
    Ok(())
}

fn check_replica(replica: &ReplicaRank) -> FanoutResult<()> {
    check_name("model_name", &replica.model_name, false)?;
    check_name("mx_source_id", &replica.mx_source_id, false)?;
    check_name("replica_key", &replica.replica_key, false)
}

fn pool_name(pool: ColdPool) -> &'static str {
    match pool {
        ColdPool::Storage => "STORAGE",
        ColdPool::Trainer => "TRAINER",
    }
}

fn outcome_name(outcome: TransferOutcome) -> &'static str {
    match outcome {
        TransferOutcome::Success => "SUCCESS",
        TransferOutcome::FailedSource => "FAILED_SOURCE",
        TransferOutcome::FailedLocal => "FAILED_LOCAL",
    }
}

/// Error for a reply that is not a success: STALE, MISMATCH, BAD_ARGS, or
/// anything unexpected.
fn script_error(reply: &[String]) -> FanoutBackendError {
    match reply.first().map(String::as_str) {
        Some("STALE") => FanoutBackendError::Stale,
        Some("MISMATCH") => FanoutBackendError::Mismatch(
            "request disagrees with the replica's assignment".to_string(),
        ),
        Some("BAD_ARGS") => FanoutBackendError::InvalidArgument(format!(
            "fan-out script rejected {}",
            reply.get(1).map(String::as_str).unwrap_or("its arguments")
        )),
        _ => FanoutBackendError::Internal(format!("unexpected fan-out script reply: {reply:?}")),
    }
}

fn parse_number<T: std::str::FromStr>(reply: &[String], value: &str) -> FanoutResult<T> {
    value.parse().map_err(|_| {
        FanoutBackendError::Internal(format!("unexpected fan-out script reply: {reply:?}"))
    })
}

fn parse_acquire(reply: &[String]) -> FanoutResult<AcquireOutcome> {
    match reply {
        [status, decision, source, assignment_id, ttl_ms, attempt] if status == "OK" => {
            let decision = match (decision.as_str(), source.as_str()) {
                ("PULL", source) => Decision::PullFromPeer {
                    source_replica_key: source.to_string(),
                },
                ("COLD", "STORAGE") => Decision::ColdStart {
                    pool: ColdPool::Storage,
                },
                ("COLD", "TRAINER") => Decision::ColdStart {
                    pool: ColdPool::Trainer,
                },
                ("EXISTING", _) => Decision::UseExistingSources,
                _ => return Err(script_error(reply)),
            };
            Ok(AcquireOutcome::Assigned(Assignment {
                decision,
                assignment_id: assignment_id.clone(),
                ttl_ms: parse_number(reply, ttl_ms)?,
                attempt: parse_number(reply, attempt)?,
            }))
        }
        [status, attempt] if status == "WAIT" => Ok(AcquireOutcome::Wait {
            attempt: parse_number(reply, attempt)?,
        }),
        _ => Err(script_error(reply)),
    }
}

#[derive(Clone)]
pub struct RedisFanoutBackend {
    redis: ConnectionManager,
}

impl RedisFanoutBackend {
    pub async fn connect(redis_url: &str) -> FanoutResult<Self> {
        let client = redis::Client::open(redis_url).map_err(redis_error)?;
        let redis = ConnectionManager::new(client).await.map_err(redis_error)?;
        Ok(Self { redis })
    }
}

#[async_trait]
impl FanoutBackend for RedisFanoutBackend {
    async fn acquire(&self, request: &AcquireRequest) -> FanoutResult<AcquireOutcome> {
        self.acquire_inner(request, None).await
    }

    async fn renew(
        &self,
        replica: &ReplicaRank,
        assignment_id: &str,
        lease_ttl_ms: u64,
    ) -> FanoutResult<u64> {
        check_replica(replica)?;
        let keys = GroupKeys::new(replica);
        let reply: Vec<String> = RENEW_SCRIPT
            .key(keys.replica("replica", &replica.replica_key))
            .key(keys.replica("tried", &replica.replica_key))
            .key(keys.replica("ranks_done", &replica.replica_key))
            .key(keys.group("expiries"))
            .arg(&replica.replica_key)
            .arg(&replica.mx_source_id)
            .arg(assignment_id)
            .arg(replica.worker_rank)
            .arg(lease_ttl_ms)
            .invoke_async(&mut self.redis.clone())
            .await
            .map_err(redis_error)?;
        match reply.as_slice() {
            [status, ttl_ms] if status == "OK" => parse_number(&reply, ttl_ms),
            _ => Err(script_error(&reply)),
        }
    }

    async fn release(
        &self,
        replica: &ReplicaRank,
        assignment_id: &str,
        outcome: TransferOutcome,
    ) -> FanoutResult<()> {
        self.release_inner(replica, assignment_id, outcome, None)
            .await
    }
}

pub(crate) struct SnapshotRelease {
    pub publication: String,
    pub generation: String,
    pub world: usize,
    pub ttl_ms: u64,
}

impl RedisFanoutBackend {
    pub(crate) async fn acquire_inner(
        &self,
        request: &AcquireRequest,
        checkpoint_grace_ms: Option<u64>,
    ) -> FanoutResult<AcquireOutcome> {
        let replica = &request.replica;
        check_replica(replica)?;
        let (domain, enforcement) = match &request.transfer_domain {
            Some(transfer_domain) => {
                check_name("transfer_domain", &transfer_domain.domain, false)?;
                let enforcement = match transfer_domain.enforcement {
                    DomainEnforcement::Required => "REQUIRED",
                    DomainEnforcement::Preferred => "PREFERRED",
                };
                (transfer_domain.domain.as_str(), enforcement)
            }
            None => ("", ""),
        };
        for candidate in &request.candidates {
            check_name("candidate replica_key", &candidate.replica_key, false)?;
            check_name("candidate domain", &candidate.domain, true)?;
        }

        let keys = GroupKeys::new(replica);
        let limits = &request.limits;
        let mut invocation = ACQUIRE_SCRIPT.prepare_invoke();
        invocation
            .key(keys.replica("replica", &replica.replica_key))
            .key(keys.replica("tried", &replica.replica_key))
            .key(keys.replica("ranks_done", &replica.replica_key))
            .key(keys.group("xfer_n"))
            .key(keys.group("inflight"))
            .key(keys.group("cold"))
            .key(keys.group("suspect"))
            .key(keys.group("expiries"))
            .key(keys.group("seq"));
        if checkpoint_grace_ms.is_some() {
            invocation
                .key(keys.group("snapshot"))
                .key(keys.group("heartbeats"));
            let oldest: Vec<String> = self
                .redis
                .clone()
                .zrange(keys.group("expiries"), 0, 7)
                .await
                .map_err(redis_error)?;
            for key in oldest {
                invocation
                    .key(keys.replica("replica", &key))
                    .key(keys.replica("ranks_done", &key));
            }
        }
        invocation
            .arg(&replica.replica_key)
            .arg(&replica.mx_source_id)
            .arg(domain)
            .arg(enforcement)
            .arg(request.replica_world_size)
            .arg(replica.worker_rank)
            .arg(pool_name(request.cold_pool))
            .arg(limits.max_transfers_per_source)
            .arg(limits.max_cold_starts)
            .arg(limits.lease_ttl_ms)
            .arg(limits.deadline_ms)
            .arg(if request.existing_sources { "1" } else { "0" })
            .arg(checkpoint_grace_ms.unwrap_or_default());
        for candidate in &request.candidates {
            invocation.arg(format!("{}|{}", candidate.replica_key, candidate.domain));
        }
        let reply: Vec<String> = invocation
            .invoke_async(&mut self.redis.clone())
            .await
            .map_err(redis_error)?;
        parse_acquire(&reply)
    }

    pub(crate) async fn release_inner(
        &self,
        replica: &ReplicaRank,
        assignment_id: &str,
        outcome: TransferOutcome,
        snapshot: Option<SnapshotRelease>,
    ) -> FanoutResult<()> {
        check_replica(replica)?;
        let keys = GroupKeys::new(replica);
        let mut invocation = RELEASE_SCRIPT.prepare_invoke();
        invocation
            .key(keys.replica("replica", &replica.replica_key))
            .key(keys.replica("tried", &replica.replica_key))
            .key(keys.replica("ranks_done", &replica.replica_key))
            .key(keys.group("xfer_n"))
            .key(keys.group("inflight"))
            .key(keys.group("cold"))
            .key(keys.group("suspect"))
            .key(keys.group("expiries"))
            .arg(&replica.replica_key)
            .arg(&replica.mx_source_id)
            .arg(assignment_id)
            .arg(replica.worker_rank)
            .arg(outcome_name(outcome));
        if let Some(snapshot) = snapshot {
            invocation
                .key(keys.group("snapshot"))
                .key(keys.group("heartbeats"))
                .arg(snapshot.publication)
                .arg(snapshot.generation)
                .arg(snapshot.ttl_ms)
                .arg(snapshot.world);
        }
        let reply: Vec<String> = invocation
            .invoke_async(&mut self.redis.clone())
            .await
            .map_err(redis_error)?;
        match reply.as_slice() {
            [status] if status == "OK" => Ok(()),
            _ => Err(script_error(&reply)),
        }
    }

    pub(crate) async fn snapshot(
        &self,
        replica: &ReplicaRank,
        assignment: &str,
    ) -> FanoutResult<String> {
        let keys = GroupKeys::new(replica);
        let (current, publication): (Option<String>, Option<String>) = redis::cmd("HMGET")
            .arg(keys.replica("replica", &replica.replica_key))
            .arg("assignment_id")
            .arg("pinned_snapshot")
            .query_async(&mut self.redis.clone())
            .await
            .map_err(redis_error)?;
        if current.as_deref() != Some(assignment) {
            return Err(FanoutBackendError::Stale);
        }
        publication.ok_or(FanoutBackendError::Stale)
    }

    pub(crate) async fn heartbeat(
        &self,
        replica: &ReplicaRank,
        assignment: &str,
        generation: &str,
        ttl_ms: u64,
    ) -> FanoutResult<()> {
        let keys = GroupKeys::new(replica);
        let reply: Vec<String> = HEARTBEAT_SCRIPT
            .key(keys.group("snapshot"))
            .key(keys.group("heartbeats"))
            .arg(&replica.replica_key)
            .arg(assignment)
            .arg(generation)
            .arg(replica.worker_rank)
            .arg(ttl_ms)
            .invoke_async(&mut self.redis.clone())
            .await
            .map_err(redis_error)?;
        match reply.as_slice() {
            [status] if status == "OK" => Ok(()),
            _ => Err(script_error(&reply)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fanout::backend::{Candidate, SlotLimits, TransferDomain};
    use redis::AsyncCommands;

    fn reply(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn parses_script_replies() {
        assert_eq!(
            parse_acquire(&reply(&["OK", "COLD", "TRAINER", "1-1", "500", "2"]))
                .expect("cold reply"),
            AcquireOutcome::Assigned(Assignment {
                decision: Decision::ColdStart {
                    pool: ColdPool::Trainer
                },
                assignment_id: "1-1".to_string(),
                ttl_ms: 500,
                attempt: 2,
            })
        );
        assert_eq!(
            parse_acquire(&reply(&["WAIT", "3"])).expect("wait reply"),
            AcquireOutcome::Wait { attempt: 3 }
        );
        assert!(matches!(
            parse_acquire(&reply(&["MISMATCH"])),
            Err(FanoutBackendError::Mismatch(_))
        ));
        assert!(matches!(
            parse_acquire(&reply(&["BAD_ARGS", "ARGV[8]"])),
            Err(FanoutBackendError::InvalidArgument(message)) if message.contains("ARGV[8]")
        ));
        for unexpected in [
            reply(&["OK", "COLD", "TAPE", "1-1", "500", "2"]),
            reply(&["OK", "PULL", "p", "1-1", "soon", "2"]),
            reply(&["WAIT"]),
            reply(&[]),
        ] {
            assert!(matches!(
                parse_acquire(&unexpected),
                Err(FanoutBackendError::Internal(_))
            ));
        }
        assert!(matches!(
            script_error(&reply(&["STALE"])),
            FanoutBackendError::Stale
        ));
    }

    #[test]
    fn group_keys_share_one_hash_tag() {
        let keys = |model_name: &str, revision: &str| {
            GroupKeys::new(&ReplicaRank {
                model_name: model_name.to_string(),
                revision: revision.to_string(),
                mx_source_id: "sid".to_string(),
                replica_key: "r1".to_string(),
                worker_rank: 0,
            })
        };
        let group = keys("org/model", "abc");
        assert_eq!(group.group("cold"), "mx:fanout:{9:org/model:abc}:cold");
        assert_eq!(
            group.replica("tried", "r1"),
            "mx:fanout:{9:org/model:abc}:tried:r1"
        );
        assert_ne!(keys("a:b", "c").prefix, keys("a", "b:c").prefix);
    }

    // The tests below run the scripts against a real Redis. Each uses its own
    // model name, so tests do not share keys. c, k, the lease ttl and the
    // deadline all differ, so arguments passed out of order show up.

    const LIMITS: SlotLimits = SlotLimits {
        max_transfers_per_source: 2,
        max_cold_starts: 1,
        lease_ttl_ms: 30_000,
        deadline_ms: 600_000,
    };
    const SOURCE_ID: &str = "sid";

    async fn backend() -> RedisFanoutBackend {
        let redis_url = std::env::var("MX_TEST_REDIS_URL")
            .unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string());
        RedisFanoutBackend::connect(&redis_url)
            .await
            .expect("connect to Redis")
    }

    fn new_model() -> String {
        format!("fanout-test/{}", uuid::Uuid::new_v4())
    }

    fn rank(model: &str, replica_key: &str, worker_rank: u32) -> ReplicaRank {
        ReplicaRank {
            model_name: model.to_string(),
            revision: "rev".to_string(),
            mx_source_id: SOURCE_ID.to_string(),
            replica_key: replica_key.to_string(),
            worker_rank,
        }
    }

    /// Rank 0 of a two-rank replica with no domain, asking with the given
    /// candidates as "<replica>" or "<replica>|<domain>".
    fn request(model: &str, replica_key: &str, candidates: &[&str]) -> AcquireRequest {
        AcquireRequest {
            replica: rank(model, replica_key, 0),
            replica_world_size: 2,
            cold_pool: ColdPool::Storage,
            transfer_domain: None,
            candidates: candidates
                .iter()
                .map(|candidate| {
                    let (replica_key, domain) =
                        candidate.split_once('|').unwrap_or((*candidate, ""));
                    Candidate {
                        replica_key: replica_key.to_string(),
                        domain: domain.to_string(),
                    }
                })
                .collect(),
            existing_sources: false,
            limits: LIMITS,
        }
    }

    fn in_domain(mut request: AcquireRequest, enforcement: DomainEnforcement) -> AcquireRequest {
        request.transfer_domain = Some(TransferDomain {
            domain: "zone=a".to_string(),
            enforcement,
        });
        request
    }

    async fn assigned(backend: &RedisFanoutBackend, request: &AcquireRequest) -> Assignment {
        match backend.acquire(request).await.expect("acquire") {
            AcquireOutcome::Assigned(assignment) => assignment,
            AcquireOutcome::Wait { attempt } => {
                panic!("expected an assignment, got WAIT at attempt {attempt}")
            }
        }
    }

    fn pull(source: &str) -> Decision {
        Decision::PullFromPeer {
            source_replica_key: source.to_string(),
        }
    }

    async fn release_all(
        backend: &RedisFanoutBackend,
        model: &str,
        replica_key: &str,
        assignment: &Assignment,
        outcome: TransferOutcome,
    ) {
        for worker_rank in 0..2 {
            backend
                .release(
                    &rank(model, replica_key, worker_rank),
                    &assignment.assignment_id,
                    outcome,
                )
                .await
                .expect("release");
        }
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn cold_starts_are_capped_per_pool_and_domain() {
        let backend = backend().await;
        let model = new_model();

        let first = assigned(&backend, &request(&model, "r1", &[])).await;
        assert_eq!(
            first.decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
        assert_eq!(first.attempt, 1);
        assert_eq!(first.ttl_ms, LIMITS.lease_ttl_ms);

        // k = 1: the storage pool without a domain is full.
        assert_eq!(
            backend
                .acquire(&request(&model, "r2", &[]))
                .await
                .expect("acquire"),
            AcquireOutcome::Wait { attempt: 0 }
        );

        let mut trainer = request(&model, "r3", &[]);
        trainer.cold_pool = ColdPool::Trainer;
        assert_eq!(
            assigned(&backend, &trainer).await.decision,
            Decision::ColdStart {
                pool: ColdPool::Trainer
            }
        );

        let zoned = in_domain(request(&model, "r4", &[]), DomainEnforcement::Required);
        assert_eq!(
            assigned(&backend, &zoned).await.decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );

        // A failed cold start frees the slot for the next replica.
        backend
            .release(
                &rank(&model, "r1", 0),
                &first.assignment_id,
                TransferOutcome::FailedLocal,
            )
            .await
            .expect("release");
        assert_eq!(
            assigned(&backend, &request(&model, "r2", &[]))
                .await
                .decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn peers_serve_up_to_c_pulls_least_busy_first() {
        let backend = backend().await;
        let model = new_model();
        let candidates = ["p1", "p2"];

        let mut sources = Vec::new();
        for replica_key in ["r1", "r2", "r3", "r4"] {
            let assignment = assigned(&backend, &request(&model, replica_key, &candidates)).await;
            sources.push(assignment.decision);
        }
        assert_eq!(
            sources,
            vec![pull("p1"), pull("p2"), pull("p1"), pull("p2")]
        );

        // Both peers are at c = 2, and a peer beats a free cold slot.
        assert_eq!(
            backend
                .acquire(&request(&model, "r5", &candidates))
                .await
                .expect("acquire"),
            AcquireOutcome::Wait { attempt: 0 }
        );
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn ranks_share_one_assignment() {
        let backend = backend().await;
        let model = new_model();
        let rank0 = assigned(&backend, &request(&model, "r1", &["p1"])).await;

        let mut rank1 = request(&model, "r1", &["p1"]);
        rank1.replica.worker_rank = 1;
        let again = assigned(&backend, &rank1).await;
        assert_eq!(again.assignment_id, rank0.assignment_id);
        assert_eq!(again.decision, rank0.decision);
        assert_eq!(again.attempt, 1);

        let mut other_world = rank1.clone();
        other_world.replica_world_size = 4;
        let mut out_of_range = rank1.clone();
        out_of_range.replica.worker_rank = 2;
        let mut other_source = rank1.clone();
        other_source.replica.mx_source_id = "other".to_string();
        for mismatched in [other_world, out_of_range, other_source] {
            assert!(matches!(
                backend.acquire(&mismatched).await,
                Err(FanoutBackendError::Mismatch(_))
            ));
        }

        let mut wrong_source = rank(&model, "r1", 0);
        wrong_source.mx_source_id = "other".to_string();
        assert!(matches!(
            backend
                .renew(&wrong_source, &rank0.assignment_id, LIMITS.lease_ttl_ms)
                .await,
            Err(FanoutBackendError::Mismatch(_))
        ));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn renew_extends_the_lease_up_to_the_deadline() {
        let backend = backend().await;
        let model = new_model();
        let assignment = assigned(&backend, &request(&model, "r1", &[])).await;
        let replica = rank(&model, "r1", 1);

        assert_eq!(
            backend
                .renew(&replica, &assignment.assignment_id, 40_000)
                .await
                .expect("renew"),
            40_000
        );
        assert!(matches!(
            backend.renew(&replica, "not-the-id", 40_000).await,
            Err(FanoutBackendError::Stale)
        ));
        // A shorter renew keeps the later expiry.
        let left = backend
            .renew(&replica, &assignment.assignment_id, 1_000)
            .await
            .expect("renew");
        assert!(left > 30_000, "renew shortened the lease: {left}");

        let mut short = request(&model, "r2", &[]);
        short.limits.max_cold_starts = 2;
        short.limits.deadline_ms = 5_000;
        let short_assignment = assigned(&backend, &short).await;
        assert!(short_assignment.ttl_ms <= 5_000);
        let left = backend
            .renew(
                &rank(&model, "r2", 0),
                &short_assignment.assignment_id,
                40_000,
            )
            .await
            .expect("renew");
        assert!(left <= 5_000, "renew went past the deadline: {left}");
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn expired_assignments_cannot_be_renewed_or_released() {
        let backend = backend().await;
        let model = new_model();
        let mut conn = backend.redis.clone();
        let keys = GroupKeys::new(&rank(&model, "r1", 0));
        let mut short = request(&model, "r1", &["p1"]);
        short.limits.max_transfers_per_source = 1;
        short.limits.lease_ttl_ms = 100;
        let assignment = assigned(&backend, &short).await;
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        assert!(matches!(
            backend
                .renew(&rank(&model, "r1", 0), &assignment.assignment_id, 30_000)
                .await,
            Err(FanoutBackendError::Stale)
        ));
        // Release revokes it and drops the outcome: no report, slot freed.
        assert!(matches!(
            backend
                .release(
                    &rank(&model, "r1", 1),
                    &assignment.assignment_id,
                    TransferOutcome::FailedSource
                )
                .await,
            Err(FanoutBackendError::Stale)
        ));
        let reported: bool = conn
            .hexists(keys.group("suspect"), "p1")
            .await
            .expect("hexists");
        assert!(!reported);
        let mut other = short.clone();
        other.replica.replica_key = "r2".to_string();
        assert_eq!(assigned(&backend, &other).await.decision, pull("p1"));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn assigned_state_has_no_ttl_until_the_slot_is_freed() {
        let backend = backend().await;
        let model = new_model();
        let mut conn = backend.redis.clone();
        let state_key = GroupKeys::new(&rank(&model, "r1", 0)).replica("replica", "r1");

        let first = assigned(&backend, &request(&model, "r1", &[])).await;
        backend
            .release(
                &rank(&model, "r1", 0),
                &first.assignment_id,
                TransferOutcome::FailedLocal,
            )
            .await
            .expect("release");
        let ttl: i64 = conn.pttl(&state_key).await.expect("pttl");
        assert!(ttl > 0, "freed state should expire, pttl {ttl}");

        // A new assignment clears the ttl set when the last one ended.
        assigned(&backend, &request(&model, "r1", &[])).await;
        let ttl: i64 = conn.pttl(&state_key).await.expect("pttl");
        assert_eq!(ttl, -1);
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn full_success_frees_the_slot_and_forgets_the_replica() {
        let backend = backend().await;
        let model = new_model();
        let mut one_pull = request(&model, "r1", &["p1"]);
        one_pull.limits.max_transfers_per_source = 1;
        let assignment = assigned(&backend, &one_pull).await;

        let mut next = one_pull.clone();
        next.replica.replica_key = "r2".to_string();
        backend
            .release(
                &rank(&model, "r1", 0),
                &assignment.assignment_id,
                TransferOutcome::Success,
            )
            .await
            .expect("release rank 0");
        assert_eq!(
            backend.acquire(&next).await.expect("acquire"),
            AcquireOutcome::Wait { attempt: 0 }
        );

        backend
            .release(
                &rank(&model, "r1", 1),
                &assignment.assignment_id,
                TransferOutcome::Success,
            )
            .await
            .expect("release rank 1");
        assert_eq!(assigned(&backend, &next).await.decision, pull("p1"));

        // The assignment ended, and the replica's state with it.
        assert!(matches!(
            backend
                .renew(&rank(&model, "r1", 0), &assignment.assignment_id, 1_000)
                .await,
            Err(FanoutBackendError::Stale)
        ));
        let mut conn = backend.redis.clone();
        let keys = GroupKeys::new(&rank(&model, "r1", 0));
        let exists: bool = conn
            .exists(keys.replica("replica", "r1"))
            .await
            .expect("exists");
        assert!(!exists);
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn a_failure_needs_every_rank_on_the_next_assignment() {
        let backend = backend().await;
        let model = new_model();
        let mut one_pull = request(&model, "r1", &["p1"]);
        one_pull.limits.max_transfers_per_source = 1;
        let first = assigned(&backend, &one_pull).await;

        backend
            .release(
                &rank(&model, "r1", 0),
                &first.assignment_id,
                TransferOutcome::Success,
            )
            .await
            .expect("release rank 0");
        backend
            .release(
                &rank(&model, "r1", 1),
                &first.assignment_id,
                TransferOutcome::FailedLocal,
            )
            .await
            .expect("release rank 1");

        let second = assigned(&backend, &one_pull).await;
        assert_eq!(second.decision, pull("p1"));
        assert_eq!(second.attempt, 2);

        // Rank 0's success on the first assignment does not carry over.
        let mut next = one_pull.clone();
        next.replica.replica_key = "r2".to_string();
        backend
            .release(
                &rank(&model, "r1", 1),
                &second.assignment_id,
                TransferOutcome::Success,
            )
            .await
            .expect("release rank 1");
        assert_eq!(
            backend.acquire(&next).await.expect("acquire"),
            AcquireOutcome::Wait { attempt: 0 }
        );

        backend
            .release(
                &rank(&model, "r1", 0),
                &second.assignment_id,
                TransferOutcome::Success,
            )
            .await
            .expect("release rank 0");
        assert_eq!(assigned(&backend, &next).await.decision, pull("p1"));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn failed_sources_are_avoided_then_skipped_for_everyone() {
        let backend = backend().await;
        let model = new_model();
        let candidates = ["p1", "p2"];

        // r1 fails with p1, so it moves to p2 on its next attempt.
        let first = assigned(&backend, &request(&model, "r1", &candidates)).await;
        assert_eq!(first.decision, pull("p1"));
        backend
            .release(
                &rank(&model, "r1", 0),
                &first.assignment_id,
                TransferOutcome::FailedSource,
            )
            .await
            .expect("release");
        let second = assigned(&backend, &request(&model, "r1", &candidates)).await;
        assert_eq!(second.decision, pull("p2"));
        assert_eq!(second.attempt, 2);
        assert!(matches!(
            backend
                .release(
                    &rank(&model, "r1", 1),
                    &first.assignment_id,
                    TransferOutcome::Success
                )
                .await,
            Err(FanoutBackendError::Stale)
        ));

        // One report is not enough to skip p1 for others; a second one is.
        let r2 = assigned(&backend, &request(&model, "r2", &candidates)).await;
        assert_eq!(r2.decision, pull("p1"));
        backend
            .release(
                &rank(&model, "r2", 0),
                &r2.assignment_id,
                TransferOutcome::FailedSource,
            )
            .await
            .expect("release");
        assert_eq!(
            assigned(&backend, &request(&model, "r3", &candidates))
                .await
                .decision,
            pull("p2")
        );
        // With only p1 listed, a replica cold starts rather than waiting on it.
        assert_eq!(
            assigned(&backend, &request(&model, "r4", &["p1"]))
                .await
                .decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn local_failures_do_not_count_against_the_source() {
        let backend = backend().await;
        let model = new_model();
        let first = assigned(&backend, &request(&model, "r1", &["p1"])).await;
        backend
            .release(
                &rank(&model, "r1", 0),
                &first.assignment_id,
                TransferOutcome::FailedLocal,
            )
            .await
            .expect("release");
        let second = assigned(&backend, &request(&model, "r1", &["p1"])).await;
        assert_eq!(second.decision, pull("p1"));
        assert_eq!(second.attempt, 2);
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn a_full_pull_clears_reports_about_its_source() {
        let backend = backend().await;
        let model = new_model();
        let mut conn = backend.redis.clone();
        let keys = GroupKeys::new(&rank(&model, "r1", 0));

        let failed = assigned(&backend, &request(&model, "r1", &["p1"])).await;
        backend
            .release(
                &rank(&model, "r1", 0),
                &failed.assignment_id,
                TransferOutcome::FailedSource,
            )
            .await
            .expect("release");
        let reported: bool = conn
            .hexists(keys.group("suspect"), "p1")
            .await
            .expect("hexists");
        assert!(reported);

        let loaded = assigned(&backend, &request(&model, "r2", &["p1"])).await;
        release_all(&backend, &model, "r2", &loaded, TransferOutcome::Success).await;
        let reported: bool = conn
            .hexists(keys.group("suspect"), "p1")
            .await
            .expect("hexists");
        assert!(!reported);
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn expired_assignment_is_revoked_on_the_next_acquire() {
        let backend = backend().await;
        let model = new_model();
        let mut short = request(&model, "r1", &["p1"]);
        short.limits.max_transfers_per_source = 1;
        short.limits.deadline_ms = 100;
        let first = assigned(&backend, &short).await;
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        // Until something revokes it, the expired assignment holds its slot.
        let mut other = short.clone();
        other.replica.replica_key = "r2".to_string();
        assert_eq!(
            backend.acquire(&other).await.expect("acquire"),
            AcquireOutcome::Wait { attempt: 0 }
        );

        let second = assigned(&backend, &short).await;
        assert_ne!(second.assignment_id, first.assignment_id);
        assert_eq!(second.decision, pull("p1"));
        assert_eq!(second.attempt, 2);
        assert!(matches!(
            backend
                .renew(&rank(&model, "r1", 0), &first.assignment_id, 1_000)
                .await,
            Err(FanoutBackendError::Stale)
        ));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn transfer_domain_limits_or_orders_peers() {
        let backend = backend().await;
        let model = new_model();

        // REQUIRED never takes a peer outside its domain.
        let required = in_domain(
            request(&model, "r1", &["pb|zone=b"]),
            DomainEnforcement::Required,
        );
        assert_eq!(
            assigned(&backend, &required).await.decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );

        // PREFERRED takes its own domain first, then any other.
        let candidates = ["pb|zone=b", "pa|zone=a"];
        let mut sources = Vec::new();
        for replica_key in ["r2", "r3", "r4"] {
            let preferred = in_domain(
                request(&model, replica_key, &candidates),
                DomainEnforcement::Preferred,
            );
            sources.push(assigned(&backend, &preferred).await.decision);
        }
        assert_eq!(sources, vec![pull("pa"), pull("pa"), pull("pb")]);

        // pa is full, so a REQUIRED replica in zone a waits for it.
        let waiting = in_domain(
            request(&model, "r5", &["pa|zone=a"]),
            DomainEnforcement::Required,
        );
        assert_eq!(
            backend.acquire(&waiting).await.expect("acquire"),
            AcquireOutcome::Wait { attempt: 0 }
        );
        let mut conn = backend.redis.clone();
        let keys = GroupKeys::new(&rank(&model, "r1", 0));
        let in_zone: u32 = conn
            .hget(keys.group("inflight"), format!("{SOURCE_ID}|zone=a"))
            .await
            .expect("hget");
        let total: u32 = conn
            .hget(keys.group("inflight"), SOURCE_ID)
            .await
            .expect("hget");
        assert_eq!((in_zone, total), (2, 3));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn existing_sources_beat_a_cold_start_and_take_no_slot() {
        let backend = backend().await;
        let model = new_model();
        let mut legacy = request(&model, "r1", &[]);
        legacy.existing_sources = true;
        let assignment = assigned(&backend, &legacy).await;
        assert_eq!(assignment.decision, Decision::UseExistingSources);

        // The cold slot (k = 1) is still free.
        assert_eq!(
            assigned(&backend, &request(&model, "r2", &[]))
                .await
                .decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
        release_all(
            &backend,
            &model,
            "r1",
            &assignment,
            TransferOutcome::Success,
        )
        .await;
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn malformed_requests_are_rejected() {
        let backend = backend().await;
        let model = new_model();

        let mut no_ttl = request(&model, "r1", &[]);
        no_ttl.limits.lease_ttl_ms = 0;
        let mut long_deadline = request(&model, "r1", &[]);
        long_deadline.limits.deadline_ms = 3_600_000;
        let piped_key = request(&model, "r|1", &[]);
        let mut empty_domain = request(&model, "r1", &[]);
        empty_domain.transfer_domain = Some(TransferDomain {
            domain: String::new(),
            enforcement: DomainEnforcement::Required,
        });
        for malformed in [no_ttl, long_deadline, piped_key, empty_domain] {
            assert!(matches!(
                backend.acquire(&malformed).await,
                Err(FanoutBackendError::InvalidArgument(_))
            ));
        }
    }

    async fn checkpoint_assignment(
        backend: &RedisFanoutBackend,
        req: &AcquireRequest,
    ) -> Assignment {
        match backend
            .acquire_inner(req, Some(0))
            .await
            .expect("checkpoint acquire")
        {
            AcquireOutcome::Assigned(slot) => slot,
            other => panic!("expected assignment, got {other:?}"),
        }
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn checkpoint_grace_expires_once_for_the_whole_replica() {
        let backend = backend().await;
        let model = new_model();
        let mut early = request(&model, "early", &[]);
        assert!(matches!(
            backend.acquire_inner(&early, Some(20)).await,
            Ok(AcquireOutcome::Wait { .. })
        ));
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        early.replica.worker_rank = 1;
        let Ok(AcquireOutcome::Assigned(slot)) = backend.acquire_inner(&early, Some(20)).await
        else {
            panic!("another rank must see the expired grace period")
        };
        assert_eq!(
            slot.decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
        early.replica.worker_rank = 0;
        assert!(matches!(
            backend.acquire_inner(&early, Some(20)).await,
            Ok(AcquireOutcome::Assigned(other)) if other.assignment_id == slot.assignment_id
        ));
        let late = request(&model, "late", &[]);
        assert!(matches!(
            backend.acquire_inner(&late, Some(0)).await,
            Ok(AcquireOutcome::Wait { .. })
        ));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn checkpoint_waiter_reclaims_a_dead_cold_reader() {
        let backend = backend().await;
        let model = new_model();
        let mut cold = request(&model, "dead", &[]);
        let other = request(&model, "next", &[]);
        cold.limits.lease_ttl_ms = 20;
        let slot = checkpoint_assignment(&backend, &cold).await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let next = checkpoint_assignment(&backend, &other).await;
        assert_ne!(next.assignment_id, slot.assignment_id);
        assert_eq!(
            next.decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
        assert!(matches!(
            backend.renew(&cold.replica, &slot.assignment_id, 100).await,
            Err(FanoutBackendError::Stale)
        ));
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn checkpoint_requires_all_ranks_and_stops_when_one_heartbeat_expires() {
        let backend = backend().await;
        let model = new_model();
        let cold = request(&model, "source", &[]);
        let mut reader = request(&model, "target", &[]);
        reader.limits.max_transfers_per_source = 1;
        let mut later = request(&model, "later", &[]);
        let assignment = checkpoint_assignment(&backend, &cold).await;
        let id = &assignment.assignment_id;
        let publication = |marker: &str| {
            Some(SnapshotRelease {
                publication: marker.into(),
                generation: "gen".into(),
                world: 2,
                ttl_ms: 30_000,
            })
        };
        backend
            .release_inner(
                &cold.replica,
                id,
                TransferOutcome::Success,
                publication("v1"),
            )
            .await
            .expect("rank 0");
        assert!(matches!(
            backend.acquire_inner(&reader, Some(0)).await,
            Ok(AcquireOutcome::Wait { .. })
        ));
        let rank1 = rank(&model, "source", 1);
        assert!(matches!(
            backend
                .release_inner(&rank1, id, TransferOutcome::Success, publication("wrong"))
                .await,
            Err(FanoutBackendError::Mismatch(_))
        ));
        backend
            .release_inner(&rank1, id, TransferOutcome::Success, publication("v1"))
            .await
            .expect("rank 1");
        let Ok(AcquireOutcome::Assigned(assigned)) =
            backend.acquire_inner(&reader, Some(25_000)).await
        else {
            panic!("a complete publication must bypass the cold grace period")
        };
        assert_eq!(assigned.decision, pull("source"));
        assert_eq!(
            backend
                .snapshot(&reader.replica, &assigned.assignment_id)
                .await
                .expect("snapshot"),
            "v1"
        );
        later.limits.max_transfers_per_source = 1;
        assert!(matches!(
            backend.acquire_inner(&later, Some(0)).await,
            Ok(AcquireOutcome::Wait { .. })
        ));
        assert!(matches!(
            backend.heartbeat(&rank1, id, "old", 30_000).await,
            Err(FanoutBackendError::Stale)
        ));
        backend
            .heartbeat(&cold.replica, id, "gen", 30_000)
            .await
            .expect("renew");
        // Expire only rank 1 without relying on sub-second test scheduling.
        let _: usize = backend
            .redis
            .clone()
            .zadd(GroupKeys::new(&rank1).group("heartbeats"), 1, 0)
            .await
            .expect("expire");
        assert!(matches!(
            backend.heartbeat(&rank1, id, "gen", 30_000).await,
            Err(FanoutBackendError::Stale)
        ));
        assert_eq!(
            checkpoint_assignment(&backend, &later).await.decision,
            Decision::ColdStart {
                pool: ColdPool::Storage
            }
        );
        assert!(matches!(
            backend.acquire_inner(&reader, Some(0)).await,
            Err(FanoutBackendError::Stale)
        ));
        let empty = SnapshotRelease {
            publication: String::new(),
            generation: String::new(),
            world: 0,
            ttl_ms: 30_000,
        };
        assert!(matches!(
            backend
                .release_inner(
                    &reader.replica,
                    &assigned.assignment_id,
                    TransferOutcome::Success,
                    Some(empty)
                )
                .await,
            Err(FanoutBackendError::Stale)
        ));
    }
}
