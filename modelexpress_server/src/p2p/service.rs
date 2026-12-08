// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! P2P Metadata Service implementation for storing and retrieving NIXL/RDMA metadata.
//!
//! Metadata is keyed by mx_source_id, a 16-char hex hash of SourceIdentity.
//! Clients send the full SourceIdentity; the server computes and returns the hash.

use crate::auth::CallerIdentity;
use crate::metrics::grpc::RpcOutcome;
use crate::p2p::backend::SourceInstanceInfo;
use crate::p2p::source_identity::{compute_mx_source_id, validate_identity, validate_worker_id};
use crate::p2p::state::P2pStateManager;
use modelexpress_common::grpc::p2p::{
    DonorLeaseAction, DonorLeaseRequest, DonorLeaseResponse, GetMetadataRequest,
    GetMetadataResponse, ListSourcesRequest, ListSourcesResponse, PublishMetadataRequest,
    PublishMetadataResponse, SourceInstanceRef, SourceStatus, UpdateStatusRequest,
    UpdateStatusResponse, WorkerMetadata, p2p_service_server::P2pService,
};
use std::sync::Arc;
use tonic::{Request, Response, Status};
use tracing::{debug, error, info, warn};

/// What to do with the pod fields a publisher asserts about itself.
///
/// `PublishMetadataRequest` carries `pod_name`, `pod_uid` and `pod_namespace`,
/// which the caller fills in from the downward API and which become the
/// `ownerReference` on the `ModelMetadata` CR. Nothing else checks them
/// against the caller the auth layer verified, so a publisher can claim to be
/// any pod and re-parent an existing record. These are the three answers.
#[derive(Debug, PartialEq, Eq)]
enum PodClaimCheck {
    /// Consistent with the verified caller, or there is nothing to check.
    Accept,
    /// Auth is enabled but the caller's token carries no bound pod identity, so
    /// the claim cannot be checked against anything. The publish proceeds with
    /// the ownership fields cleared, which costs garbage collection rather than
    /// the record.
    Drop(&'static str),
    /// The claim contradicts the verified caller.
    Reject(String),
}

/// Check a publisher's self-asserted pod identity against the authenticated one.
///
/// `caller` is `None` when the auth layer is not enabled, in which case there is
/// no verified identity to compare against and the claim is accepted as-is.
/// That is deliberate: gRPC auth is opt-in, and a server without it configured
/// must keep publishing.
fn check_pod_claim(
    caller: Option<&CallerIdentity>,
    pod_name: &str,
    pod_uid: &str,
    pod_namespace: &str,
) -> PodClaimCheck {
    // An incomplete claim (any of the three fields empty, including all of
    // them) never becomes an ownerReference: the Kubernetes backend omits it
    // unless name, UID and namespace are all present. There is no ownership to
    // forge, and DEPLOYMENT.md promises that partial identity does not block
    // publication, so it passes through exactly as it did before this check.
    if pod_name.is_empty() || pod_uid.is_empty() || pod_namespace.is_empty() {
        return PodClaimCheck::Accept;
    }

    let Some(caller) = caller else {
        return PodClaimCheck::Accept;
    };

    // A pod's ServiceAccount lives in the pod's own namespace, so the verified
    // SA namespace is the authority on which namespace the caller runs in.
    if pod_namespace != caller.namespace {
        return PodClaimCheck::Reject(format!(
            "pod_namespace '{}' does not match the authenticated namespace '{}'",
            pod_namespace, caller.namespace
        ));
    }

    match (caller.pod_name.as_deref(), caller.pod_uid.as_deref()) {
        (Some(name), Some(uid)) => {
            if pod_name != name {
                return PodClaimCheck::Reject(format!(
                    "pod_name '{pod_name}' does not match the authenticated pod '{name}'"
                ));
            }
            if pod_uid != uid {
                return PodClaimCheck::Reject(
                    "pod_uid does not match the authenticated pod".to_string(),
                );
            }
            PodClaimCheck::Accept
        }
        _ => PodClaimCheck::Drop(
            "caller token carries no bound pod identity, so the asserted pod ownership cannot be \
             verified; publishing without an ownerReference",
        ),
    }
}

/// Return `body` with the handler's own verdict attached.
///
/// Every handler in this file reports failure **in band**: `Ok` carrying
/// `success: false`, or an empty `instances` list, rather than `Err(Status)`.
/// That is deliberate and stays as it is -- clients depend on it -- but it means
/// the status code reads `Ok` straight through a backend outage, so nothing
/// outside the handler can tell an outage from an empty-but-healthy answer.
///
/// This publishes the real outcome into the response extensions, where
/// [`crate::metrics::grpc`] reads it. The tag is metrics-only: it does not touch
/// the response body or the status code, and losing it degrades the metric to
/// `outcome="ok"` rather than breaking the call.
#[allow(clippy::result_large_err)] // Returns the handlers' own tonic::Status result type.
fn tagged<T>(body: T, outcome: RpcOutcome) -> Result<Response<T>, Status> {
    let mut response = Response::new(body);
    response.extensions_mut().insert(outcome);
    Ok(response)
}

const MAX_DONOR_LEASE_TTL_SECONDS: u64 = 600;

/// P2P Service implementation
pub struct P2pServiceImpl {
    state: Arc<P2pStateManager>,
}

impl P2pServiceImpl {
    /// Create a new P2P service
    pub fn new(state: Arc<P2pStateManager>) -> Self {
        Self { state }
    }
}

fn ready_source_is_fresh(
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

fn worker_tensor_count(worker: &WorkerMetadata) -> usize {
    use modelexpress_common::grpc::p2p::worker_metadata::SourcePayload;

    match &worker.source_payload {
        Some(SourcePayload::TensorSource(tensor_source)) => tensor_source.tensors.len(),
        Some(SourcePayload::ArtifactSource(_)) => 0,
        _ => legacy_worker_tensor_count(worker),
    }
}

#[allow(deprecated)]
fn legacy_worker_tensor_count(worker: &WorkerMetadata) -> usize {
    worker.tensors.len()
}

#[tonic::async_trait]
impl P2pService for P2pServiceImpl {
    async fn donor_lease(
        &self,
        request: Request<DonorLeaseRequest>,
    ) -> Result<Response<DonorLeaseResponse>, Status> {
        let req = request.into_inner();
        let identity = req
            .identity
            .ok_or_else(|| Status::invalid_argument("identity is required"))?;
        validate_identity(&identity).map_err(Status::invalid_argument)?;
        if req.owner_token.is_empty() {
            return Err(Status::invalid_argument("owner_token is required"));
        }
        let source_id = compute_mx_source_id(&identity)
            .map_err(|err| Status::internal(format!("failed to compute source id: {err}")))?;
        let action = DonorLeaseAction::try_from(req.action)
            .map_err(|_| Status::invalid_argument("invalid lease action"))?;
        if matches!(action, DonorLeaseAction::Acquire | DonorLeaseAction::Renew)
            && !(1..=MAX_DONOR_LEASE_TTL_SECONDS).contains(&req.ttl_seconds)
        {
            return Err(Status::invalid_argument(format!(
                "lease TTL must be between 1 and {MAX_DONOR_LEASE_TTL_SECONDS} seconds"
            )));
        }
        let result = match action {
            DonorLeaseAction::Acquire => {
                let duration = std::time::Duration::from_secs(req.ttl_seconds);
                self.state
                    .try_acquire_donor_lease(&source_id, &req.owner_token, duration)
                    .await
            }
            DonorLeaseAction::Renew => {
                let duration = std::time::Duration::from_secs(req.ttl_seconds);
                self.state
                    .renew_donor_lease(&source_id, &req.owner_token, duration)
                    .await
            }
            DonorLeaseAction::Release => {
                self.state
                    .release_donor_lease(&source_id, &req.owner_token)
                    .await
            }
            _ => return Err(Status::invalid_argument("invalid lease action")),
        }
        .map_err(|err| Status::unavailable(format!("donor lease backend: {err}")))?;
        Ok(Response::new(DonorLeaseResponse { success: result }))
    }

    async fn publish_metadata(
        &self,
        mut request: Request<PublishMetadataRequest>,
    ) -> Result<Response<PublishMetadataResponse>, Status> {
        // Taken before `into_inner()`, which consumes the message and drops the
        // extensions the auth layer attached the verified caller to.
        let caller = request.extensions_mut().remove::<CallerIdentity>();
        let req = request.into_inner();

        let identity = match req.identity {
            Some(id) => id,
            None => {
                return tagged(
                    PublishMetadataResponse {
                        success: false,
                        message: "identity is required".to_string(),
                        mx_source_id: String::new(),
                        worker_id: String::new(),
                    },
                    RpcOutcome::InvalidArgument,
                );
            }
        };

        if let Err(e) = validate_identity(&identity) {
            return tagged(
                PublishMetadataResponse {
                    success: false,
                    message: e,
                    mx_source_id: String::new(),
                    worker_id: String::new(),
                },
                RpcOutcome::InvalidArgument,
            );
        }

        if let Err(e) = validate_worker_id(&req.worker_id) {
            return tagged(
                PublishMetadataResponse {
                    success: false,
                    message: e,
                    mx_source_id: String::new(),
                    worker_id: String::new(),
                },
                RpcOutcome::InvalidArgument,
            );
        }

        let (pod_name, pod_uid, pod_namespace) = match check_pod_claim(
            caller.as_ref(),
            &req.pod_name,
            &req.pod_uid,
            &req.pod_namespace,
        ) {
            PodClaimCheck::Accept => (req.pod_name, req.pod_uid, req.pod_namespace),
            PodClaimCheck::Drop(reason) => {
                warn!(
                    caller_namespace = caller.as_ref().map(|c| c.namespace.as_str()),
                    caller_service_account = caller.as_ref().map(|c| c.service_account.as_str()),
                    worker_id = %req.worker_id,
                    "PublishMetadata: {reason}"
                );
                (String::new(), String::new(), String::new())
            }
            PodClaimCheck::Reject(reason) => {
                warn!(
                    caller_namespace = caller.as_ref().map(|c| c.namespace.as_str()),
                    caller_service_account = caller.as_ref().map(|c| c.service_account.as_str()),
                    worker_id = %req.worker_id,
                    reason = %reason,
                    "PublishMetadata: rejected pod ownership claim"
                );
                return tagged(
                    PublishMetadataResponse {
                        success: false,
                        message: reason,
                        mx_source_id: String::new(),
                        worker_id: String::new(),
                    },
                    RpcOutcome::Unauthenticated,
                );
            }
        };

        let worker = match req.worker {
            Some(w) => w,
            None => {
                return tagged(
                    PublishMetadataResponse {
                        success: false,
                        message: "worker is required".to_string(),
                        mx_source_id: String::new(),
                        worker_id: String::new(),
                    },
                    RpcOutcome::InvalidArgument,
                );
            }
        };

        let source_id = match compute_mx_source_id(&identity) {
            Ok(id) => id,
            Err(e) => {
                error!("Failed to compute source id: {}", e);
                return tagged(
                    PublishMetadataResponse {
                        success: false,
                        message: format!("Failed to compute source id: {e}"),
                        mx_source_id: String::new(),
                        worker_id: String::new(),
                    },
                    RpcOutcome::Error,
                );
            }
        };
        let worker_id = req.worker_id.clone();
        let model_name = identity.model_name.clone();
        let worker_rank = worker.worker_rank;
        let tensor_count = worker_tensor_count(&worker);

        match self
            .state
            .publish_metadata(
                &identity,
                &worker_id,
                worker,
                &pod_name,
                &pod_uid,
                &pod_namespace,
            )
            .await
        {
            Ok(()) => {
                info!(
                    "PublishMetadata: model='{}' source_id={} worker_id={} worker_rank={} tensors={}",
                    model_name, source_id, worker_id, worker_rank, tensor_count
                );
                tagged(
                    PublishMetadataResponse {
                        success: true,
                        message: format!(
                            "Published metadata for '{}' (source_id={}, worker_id={}, worker_rank={}, {} tensors)",
                            model_name, source_id, worker_id, worker_rank, tensor_count
                        ),
                        mx_source_id: source_id,
                        worker_id,
                    },
                    RpcOutcome::Ok,
                )
            }
            Err(e) => {
                error!("Failed to publish metadata: {}", e);
                tagged(
                    PublishMetadataResponse {
                        success: false,
                        message: format!("Failed to publish metadata: {e}"),
                        mx_source_id: String::new(),
                        worker_id: String::new(),
                    },
                    RpcOutcome::BackendError,
                )
            }
        }
    }

    async fn list_sources(
        &self,
        request: Request<ListSourcesRequest>,
    ) -> Result<Response<ListSourcesResponse>, Status> {
        let req = request.into_inner();

        // Resolve optional source_id filter
        let source_id_filter = match req
            .identity
            .as_ref()
            .filter(|id| !id.model_name.is_empty())
            .map(compute_mx_source_id)
            .transpose()
        {
            Ok(filter) => filter,
            Err(e) => {
                error!("Failed to compute source id: {}", e);
                return tagged(
                    ListSourcesResponse {
                        instances: Vec::new(),
                    },
                    RpcOutcome::Error,
                );
            }
        };

        // Convert raw proto i32 to typed enum — None means no filter
        let status_filter = req
            .status_filter
            .and_then(|s| SourceStatus::try_from(s).ok());

        let workers: Vec<SourceInstanceInfo> = match self
            .state
            .list_workers_filtered(
                source_id_filter,
                status_filter,
                req.model_name_filter,
                req.worker_rank_filter,
                req.min_training_step,
                req.min_updated_at,
                req.limit.map(|value| value as usize),
            )
            .await
        {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to list workers: {}", e);
                if req.strict {
                    return Err(Status::unavailable(format!("metadata backend: {e}")));
                }
                return tagged(
                    ListSourcesResponse {
                        instances: Vec::new(),
                    },
                    RpcOutcome::BackendError,
                );
            }
        };

        let workers = if status_filter == Some(SourceStatus::Ready) {
            let now_ms = chrono::Utc::now().timestamp_millis();
            let heartbeat_timeout_ms =
                modelexpress_common::envs::heartbeat_timeout_secs().saturating_mul(1000);
            workers
                .into_iter()
                .filter(|info| ready_source_is_fresh(info, now_ms, heartbeat_timeout_ms))
                .collect()
        } else {
            workers
        };

        let refs: Vec<SourceInstanceRef> = workers
            .into_iter()
            .map(|info| SourceInstanceRef {
                mx_source_id: info.source_id,
                worker_id: info.worker_id,
                model_name: info.model_name,
                worker_rank: info.worker_rank,
                accelerator: info.accelerator,
                updated_at: info.updated_at,
                training_step: info.training_step,
                layout_signature: info.layout_signature,
                source_load: info.source_load,
                topology: info.topology,
                replica_key: info.replica_key,
            })
            .collect();

        debug!("ListSources: returning {} instances", refs.len());

        tagged(ListSourcesResponse { instances: refs }, RpcOutcome::Ok)
    }

    async fn get_metadata(
        &self,
        request: Request<GetMetadataRequest>,
    ) -> Result<Response<GetMetadataResponse>, Status> {
        let req = request.into_inner();

        // Validated on the read path too, so the caller gets an explicit answer
        // rather than whatever the backend makes of an unusable object name. On
        // Kubernetes nothing this rejects could have been published, since the
        // CR create would have failed. Redis stored worker IDs verbatim before
        // this check, so a record published under a custom ID that is now
        // invalid (uppercase, for example) still lists but can no longer be
        // fetched or updated; such IDs have to change when upgrading. The
        // built-in producers emit IDs that pass, and the deployment guide has
        // stale Redis metadata flushed on redeploy, so no migration path is
        // provided.
        if req.mx_source_id.is_empty() || validate_worker_id(&req.worker_id).is_err() {
            return tagged(
                GetMetadataResponse {
                    found: false,
                    worker: None,
                    mx_source_id: String::new(),
                    worker_id: String::new(),
                    identity: None,
                },
                RpcOutcome::InvalidArgument,
            );
        }

        match self
            .state
            .get_metadata(&req.mx_source_id, &req.worker_id)
            .await
        {
            Ok(Some(record)) => {
                // Each worker_id maps to exactly one worker record; take the first.
                let identity = record.identity.clone();
                let worker = record.workers.into_iter().next().map(WorkerMetadata::from);
                let found = worker.is_some();
                info!(
                    "GetMetadata '{}' (source_id={}, worker_id={}): {} tensors, identity_present={}",
                    record.model_name,
                    req.mx_source_id,
                    req.worker_id,
                    worker.as_ref().map_or(0, worker_tensor_count),
                    identity.is_some(),
                );
                // A record with no workers is the same answer as no record at
                // all, so it carries the same outcome. Reporting it as Ok would
                // make an absent worker look like a successful lookup.
                let outcome = if found {
                    RpcOutcome::Ok
                } else {
                    RpcOutcome::NotFound
                };
                tagged(
                    GetMetadataResponse {
                        found,
                        worker,
                        mx_source_id: req.mx_source_id,
                        worker_id: req.worker_id,
                        identity,
                    },
                    outcome,
                )
            }
            Ok(None) => {
                info!(
                    "No metadata found for source_id={} worker_id={}",
                    req.mx_source_id, req.worker_id
                );
                tagged(
                    GetMetadataResponse {
                        found: false,
                        worker: None,
                        mx_source_id: req.mx_source_id,
                        worker_id: req.worker_id,
                        identity: None,
                    },
                    RpcOutcome::NotFound,
                )
            }
            Err(e) => {
                error!("Failed to get metadata: {}", e);
                tagged(
                    GetMetadataResponse {
                        found: false,
                        worker: None,
                        mx_source_id: String::new(),
                        worker_id: String::new(),
                        identity: None,
                    },
                    RpcOutcome::BackendError,
                )
            }
        }
    }

    async fn update_status(
        &self,
        request: Request<UpdateStatusRequest>,
    ) -> Result<Response<UpdateStatusResponse>, Status> {
        let req = request.into_inner();

        if req.mx_source_id.is_empty() {
            return tagged(
                UpdateStatusResponse {
                    success: false,
                    message: "mx_source_id is required".to_string(),
                },
                RpcOutcome::InvalidArgument,
            );
        }

        if let Err(e) = validate_worker_id(&req.worker_id) {
            return tagged(
                UpdateStatusResponse {
                    success: false,
                    message: e,
                },
                RpcOutcome::InvalidArgument,
            );
        }

        let status = match SourceStatus::try_from(req.status) {
            Ok(s) => s,
            Err(_) => {
                return tagged(
                    UpdateStatusResponse {
                        success: false,
                        message: format!("invalid status value: {}", req.status),
                    },
                    RpcOutcome::InvalidArgument,
                );
            }
        };

        // Publisher-asserted and public. A non-finite value would serialize as
        // JSON null in the status summary and make the rank unreadable, so it is
        // treated as "no reading" rather than rejected: rejecting the heartbeat
        // would trip the client's re-registration path over a telemetry glitch.
        let source_load = req
            .source_load
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 1.0));

        match self
            .state
            .update_worker_status(
                &req.mx_source_id,
                &req.worker_id,
                req.worker_rank,
                status,
                source_load,
            )
            .await
        {
            Ok(()) => tagged(
                UpdateStatusResponse {
                    success: true,
                    message: format!(
                        "Updated status for source '{}' worker_id '{}' rank {}",
                        req.mx_source_id, req.worker_id, req.worker_rank
                    ),
                },
                RpcOutcome::Ok,
            ),
            Err(e) => {
                error!("Failed to update status: {}", e);
                tagged(
                    UpdateStatusResponse {
                        success: false,
                        message: format!("Failed to update status: {e}"),
                    },
                    RpcOutcome::BackendError,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p::backend::{
        BackendMetadataRecord, MockMetadataBackend, ModelMetadataRecord, WorkerRecord,
    };
    use crate::p2p::state::P2pStateManager;
    use modelexpress_common::grpc::p2p::worker_metadata::SourcePayload;
    use modelexpress_common::grpc::p2p::{
        ArtifactSourceMetadata, MxSourceType, SourceIdentity, SourceStatus, TensorSourceMetadata,
    };
    use std::collections::HashMap;

    fn caller(namespace: &str, pod_name: Option<&str>, pod_uid: Option<&str>) -> CallerIdentity {
        CallerIdentity {
            namespace: namespace.to_string(),
            service_account: "publisher".to_string(),
            pod_name: pod_name.map(str::to_string),
            pod_uid: pod_uid.map(str::to_string),
        }
    }

    #[test]
    fn pod_claim_accepts_a_matching_caller() {
        let c = caller("team-a", Some("worker-0"), Some("uid-0"));
        assert_eq!(
            check_pod_claim(Some(&c), "worker-0", "uid-0", "team-a"),
            PodClaimCheck::Accept
        );
    }

    #[test]
    fn pod_claim_accepts_when_nothing_is_asserted() {
        // No ownerReference is set downstream, so there is nothing to forge.
        let c = caller("team-a", Some("worker-0"), Some("uid-0"));
        assert_eq!(check_pod_claim(Some(&c), "", "", ""), PodClaimCheck::Accept);
    }

    #[test]
    fn pod_claim_accepts_a_partial_claim() {
        // A client that only sets POD_NAMESPACE (or any other incomplete subset)
        // never produced an ownerReference, and partial identity is documented
        // as not blocking publication, so a bound-pod token must not turn it
        // into a rejection.
        let c = caller("team-a", Some("worker-0"), Some("uid-0"));
        assert_eq!(
            check_pod_claim(Some(&c), "", "", "team-a"),
            PodClaimCheck::Accept
        );
        assert_eq!(
            check_pod_claim(Some(&c), "worker-0", "", "team-a"),
            PodClaimCheck::Accept
        );
        assert_eq!(
            check_pod_claim(Some(&c), "", "uid-0", ""),
            PodClaimCheck::Accept
        );
    }

    #[test]
    fn pod_claim_is_unchanged_when_auth_is_disabled() {
        // gRPC auth is opt-in. With no verified caller there is nothing to
        // compare against, and a server without auth configured must keep
        // publishing with the claim accepted as-is.
        assert_eq!(
            check_pod_claim(None, "someone-elses-pod", "someone-elses-uid", "team-b"),
            PodClaimCheck::Accept
        );
    }

    #[test]
    fn pod_claim_rejects_a_foreign_pod_name() {
        let c = caller("team-a", Some("worker-0"), Some("uid-0"));
        assert!(matches!(
            check_pod_claim(Some(&c), "victim-pod", "uid-0", "team-a"),
            PodClaimCheck::Reject(_)
        ));
    }

    #[test]
    fn pod_claim_rejects_a_foreign_pod_uid() {
        // The UID is what actually binds the ownerReference, so a matching name
        // with a foreign UID must not pass.
        let c = caller("team-a", Some("worker-0"), Some("uid-0"));
        assert!(matches!(
            check_pod_claim(Some(&c), "worker-0", "victim-uid", "team-a"),
            PodClaimCheck::Reject(_)
        ));
    }

    #[test]
    fn pod_claim_rejects_a_cross_namespace_claim() {
        let c = caller("team-a", Some("worker-0"), Some("uid-0"));
        assert!(matches!(
            check_pod_claim(Some(&c), "worker-0", "uid-0", "team-b"),
            PodClaimCheck::Reject(_)
        ));
    }

    #[test]
    fn pod_claim_drops_an_unverifiable_claim() {
        // A token with no bound pod extras cannot confirm or deny the claim.
        // Publishing proceeds, but the ownership fields are cleared rather than
        // trusted, which costs GC instead of the record.
        let c = caller("team-a", None, None);
        assert!(matches!(
            check_pod_claim(Some(&c), "worker-0", "uid-0", "team-a"),
            PodClaimCheck::Drop(_)
        ));
        let half = caller("team-a", Some("worker-0"), None);
        assert!(matches!(
            check_pod_claim(Some(&half), "worker-0", "uid-0", "team-a"),
            PodClaimCheck::Drop(_)
        ));
    }

    fn make_service(mock: MockMetadataBackend) -> P2pServiceImpl {
        P2pServiceImpl::new(Arc::new(P2pStateManager::with_backend(Arc::new(mock))))
    }

    fn empty_tensor_source() -> Option<SourcePayload> {
        Some(SourcePayload::TensorSource(TensorSourceMetadata {
            tensors: vec![],
        }))
    }

    fn test_identity() -> SourceIdentity {
        SourceIdentity {
            mx_version: "0.8.0".to_string(),
            mx_source_type: MxSourceType::Weights as i32,
            model_name: "my-model".to_string(),
            backend_framework: 1,
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            expert_parallel_size: 0,
            dtype: "bfloat16".to_string(),
            quantization: String::new(),
            extra_parameters: Default::default(),
            revision: String::new(),
            backend_framework_version: String::new(),
            torch_version: String::new(),
            cuda_version: String::new(),
            triton_version: String::new(),
            gpu_arch: String::new(),
            compile_config_digest: String::new(),
        }
    }

    fn test_artifact_identity() -> SourceIdentity {
        SourceIdentity {
            mx_source_type: MxSourceType::TorchCompileCache as i32,
            ..test_identity()
        }
    }

    #[tokio::test]
    async fn donor_lease_service_validates_ttl() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_try_acquire_donor_lease()
            .times(2)
            .returning(|_, _, _| Ok(true));
        mock.expect_renew_donor_lease()
            .times(2)
            .returning(|_, _, _| Ok(true));
        mock.expect_release_donor_lease()
            .times(2)
            .returning(|_, _| Ok(true));
        let svc = make_service(mock);
        let request = |action: DonorLeaseAction, ttl| {
            Request::new(DonorLeaseRequest {
                identity: Some(test_identity()),
                owner_token: "owner".to_string(),
                action: action as i32,
                ttl_seconds: ttl,
            })
        };
        for action in [DonorLeaseAction::Acquire, DonorLeaseAction::Renew] {
            for ttl in [0, MAX_DONOR_LEASE_TTL_SECONDS + 1, u64::MAX] {
                assert_eq!(
                    svc.donor_lease(request(action, ttl))
                        .await
                        .expect_err("invalid TTL")
                        .code(),
                    tonic::Code::InvalidArgument
                );
            }
            for ttl in [1, MAX_DONOR_LEASE_TTL_SECONDS] {
                assert!(
                    svc.donor_lease(request(action, ttl))
                        .await
                        .expect("valid TTL")
                        .into_inner()
                        .success
                );
            }
        }
        for ttl in [0, u64::MAX] {
            assert!(
                svc.donor_lease(request(DonorLeaseAction::Release, ttl))
                    .await
                    .expect("release")
                    .into_inner()
                    .success
            );
        }
    }

    #[tokio::test]
    async fn donor_lease_service_rejects_invalid_action() {
        let svc = make_service(MockMetadataBackend::new());
        for action in [DonorLeaseAction::Unspecified as i32, i32::MAX] {
            let request = Request::new(DonorLeaseRequest {
                identity: Some(test_identity()),
                owner_token: "owner".to_string(),
                action,
                ttl_seconds: 0,
            });
            let error = svc.donor_lease(request).await.expect_err("invalid action");
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert_eq!(error.message(), "invalid lease action");
        }
    }

    #[tokio::test]
    #[ignore = "requires Redis at MX_TEST_REDIS_URL"]
    async fn donor_lease_service_uses_redis_and_fences_owners() {
        use crate::metrics::backend::BackendMetrics;
        use crate::p2p::backend::instrumented::InstrumentedMetadataBackend;
        use crate::p2p::backend::redis::RedisBackend;
        use prometheus_client::registry::Registry;

        let url = std::env::var("MX_TEST_REDIS_URL")
            .unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string());
        let metrics = BackendMetrics::register(&mut Registry::default());
        let backend = InstrumentedMetadataBackend::wrap(Arc::new(RedisBackend::new(&url)), metrics);
        let svc = P2pServiceImpl::new(Arc::new(P2pStateManager::with_backend(backend)));
        let mut identity = test_identity();
        identity.model_name = uuid::Uuid::new_v4().to_string();
        let request = |action: DonorLeaseAction, owner: &str, ttl| {
            Request::new(DonorLeaseRequest {
                identity: Some(identity.clone()),
                owner_token: owner.to_string(),
                action: action as i32,
                ttl_seconds: ttl,
            })
        };
        for (action, owner, ttl, expected) in [
            (DonorLeaseAction::Acquire, "first", 10, true),
            (DonorLeaseAction::Acquire, "second", 10, false),
            (DonorLeaseAction::Renew, "first", 10, true),
            (DonorLeaseAction::Renew, "second", 10, false),
            (DonorLeaseAction::Release, "second", 0, false),
            (DonorLeaseAction::Release, "first", 0, true),
            (DonorLeaseAction::Acquire, "second", 10, true),
            (DonorLeaseAction::Release, "second", 0, true),
        ] {
            assert_eq!(
                svc.donor_lease(request(action, owner, ttl))
                    .await
                    .expect("lease RPC")
                    .into_inner()
                    .success,
                expected
            );
        }
        for invalid in [
            Request::new(DonorLeaseRequest::default()),
            request(DonorLeaseAction::Acquire, "", 10),
            request(DonorLeaseAction::Acquire, "first", 0),
            request(DonorLeaseAction::Unspecified, "first", 10),
        ] {
            assert_eq!(
                svc.donor_lease(invalid)
                    .await
                    .expect_err("invalid request")
                    .code(),
                tonic::Code::InvalidArgument
            );
        }
    }

    // ── publish_metadata ────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_publish_metadata_missing_identity() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .publish_metadata(Request::new(PublishMetadataRequest {
                identity: None,
                worker: None,
                worker_id: "worker-uuid-1".to_string(),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(resp.mx_source_id.is_empty());
    }

    #[tokio::test]
    async fn test_publish_metadata_empty_model_name() {
        let svc = make_service(MockMetadataBackend::new());
        let mut id = test_identity();
        id.model_name = String::new();
        let resp = svc
            .publish_metadata(Request::new(PublishMetadataRequest {
                identity: Some(id),
                worker: None,
                worker_id: "worker-uuid-1".to_string(),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
    }

    #[tokio::test]
    async fn test_publish_metadata_missing_worker_id() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .publish_metadata(Request::new(PublishMetadataRequest {
                identity: Some(test_identity()),
                worker: None,
                worker_id: String::new(),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(resp.message.contains("worker_id"));
    }

    #[tokio::test]
    async fn test_publish_metadata_success() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_publish_metadata()
            .withf(|_, _, _, pod_name, pod_uid, pod_namespace| {
                pod_name == "vllm-worker-0" && pod_uid == "pod-uid-1" && pod_namespace == "default"
            })
            .once()
            .returning(|_, _, _, _, _, _| Ok(()));

        let svc = make_service(mock);
        let resp = svc
            .publish_metadata(Request::new(PublishMetadataRequest {
                identity: Some(test_identity()),
                worker: Some(WorkerMetadata {
                    worker_rank: 0,
                    backend_metadata: Some(
                        modelexpress_common::grpc::p2p::worker_metadata::BackendMetadata::NixlMetadata(vec![1, 2, 3]),
                    ),
                    source_payload: empty_tensor_source(),
                    status: SourceStatus::Initializing as i32,
                    updated_at: 0,
                    ..Default::default()
                }),
                worker_id: "worker-uuid-1".to_string(),
                pod_name: "vllm-worker-0".to_string(),
                pod_uid: "pod-uid-1".to_string(),
                pod_namespace: "default".to_string(),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.success);
        assert!(!resp.mx_source_id.is_empty());
        assert_eq!(resp.mx_source_id.len(), 16);
        assert_eq!(resp.worker_id, "worker-uuid-1");
    }

    /// A publish request asserting a complete pod identity, carrying `caller` in
    /// its extensions the way the auth layer attaches it.
    fn publish_as(
        caller: CallerIdentity,
        pod_name: &str,
        pod_uid: &str,
        pod_namespace: &str,
    ) -> Request<PublishMetadataRequest> {
        let mut request = Request::new(PublishMetadataRequest {
            identity: Some(test_identity()),
            worker: Some(WorkerMetadata {
                worker_rank: 0,
                source_payload: empty_tensor_source(),
                status: SourceStatus::Initializing as i32,
                ..Default::default()
            }),
            worker_id: "worker-uuid-1".to_string(),
            pod_name: pod_name.to_string(),
            pod_uid: pod_uid.to_string(),
            pod_namespace: pod_namespace.to_string(),
        });
        request.extensions_mut().insert(caller);
        request
    }

    #[tokio::test]
    async fn test_publish_metadata_rejects_a_forged_owner_before_writing() {
        // The handler, not just check_pod_claim, has to see the verified caller:
        // a claim naming someone else's pod must never reach the backend.
        let mut mock = MockMetadataBackend::new();
        mock.expect_publish_metadata().never();

        let svc = make_service(mock);
        let resp = svc
            .publish_metadata(publish_as(
                caller("team-a", Some("worker-0"), Some("uid-0")),
                "victim-pod",
                "victim-uid",
                "team-a",
            ))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(
            resp.message.contains("does not match"),
            "unexpected message: {}",
            resp.message
        );
    }

    #[tokio::test]
    async fn test_publish_metadata_clears_an_unverifiable_owner() {
        // A token with no bound pod cannot vouch for the claim, so the backend
        // must receive empty ownership fields and the publish still succeeds.
        let mut mock = MockMetadataBackend::new();
        mock.expect_publish_metadata()
            .withf(|_, _, _, pod_name, pod_uid, pod_namespace| {
                pod_name.is_empty() && pod_uid.is_empty() && pod_namespace.is_empty()
            })
            .once()
            .returning(|_, _, _, _, _, _| Ok(()));

        let svc = make_service(mock);
        let resp = svc
            .publish_metadata(publish_as(
                caller("team-a", None, None),
                "worker-0",
                "uid-0",
                "team-a",
            ))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.success, "{}", resp.message);
    }

    #[tokio::test]
    async fn test_publish_metadata_forwards_a_verified_owner() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_publish_metadata()
            .withf(|_, _, _, pod_name, pod_uid, pod_namespace| {
                pod_name == "worker-0" && pod_uid == "uid-0" && pod_namespace == "team-a"
            })
            .once()
            .returning(|_, _, _, _, _, _| Ok(()));

        let svc = make_service(mock);
        let resp = svc
            .publish_metadata(publish_as(
                caller("team-a", Some("worker-0"), Some("uid-0")),
                "worker-0",
                "uid-0",
                "team-a",
            ))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.success, "{}", resp.message);
    }

    #[tokio::test]
    async fn test_publish_metadata_backend_error() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_publish_metadata()
            .once()
            .returning(|_, _, _, _, _, _| Err("storage unavailable".into()));

        let svc = make_service(mock);
        let resp = svc
            .publish_metadata(Request::new(PublishMetadataRequest {
                identity: Some(test_identity()),
                worker: Some(WorkerMetadata {
                    worker_rank: 0,
                    backend_metadata: None,
                    source_payload: empty_tensor_source(),
                    status: SourceStatus::Initializing as i32,
                    updated_at: 0,
                    ..Default::default()
                }),
                worker_id: "worker-uuid-1".to_string(),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(resp.message.contains("storage unavailable"));
    }

    // ── get_metadata ────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_get_metadata_empty_source_id() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: String::new(),
                worker_id: "worker-uuid-1".to_string(),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.found);
        assert!(resp.worker.is_none());
    }

    #[tokio::test]
    async fn test_get_metadata_found() {
        let expected_identity = test_identity();
        let returned_identity = expected_identity.clone();
        let mut mock = MockMetadataBackend::new();
        mock.expect_get_metadata()
            .once()
            .returning(move |source_id, worker_id| {
                Ok(Some(ModelMetadataRecord {
                    source_id: source_id.to_string(),
                    worker_id: worker_id.to_string(),
                    model_name: "my-model".to_string(),
                    workers: vec![WorkerRecord {
                        worker_rank: 0,
                        backend_metadata: BackendMetadataRecord::None,
                        tensors: vec![],
                        status: SourceStatus::Ready as i32,
                        updated_at: 1234567890000,
                        metadata_endpoint: String::new(),
                        agent_name: String::new(),
                        worker_grpc_endpoint: String::new(),
                        accelerator: String::new(),
                        source_load: None,
                        topology: Default::default(),
                        replica_key: String::new(),
                        artifact_source: None,
                    }],
                    published_at: 1234567890,
                    identity: Some(returned_identity.clone()),
                }))
            });

        let svc = make_service(mock);
        let resp = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.found);
        assert!(resp.worker.is_some());
        assert_eq!(
            resp.worker.expect("worker should be present").status,
            SourceStatus::Ready as i32
        );
        assert_eq!(resp.mx_source_id, "abc123def456abcd");
        assert_eq!(resp.worker_id, "worker-uuid-1");
        assert_eq!(resp.identity, Some(expected_identity));
    }

    #[tokio::test]
    async fn test_get_metadata_not_found() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_get_metadata().once().returning(|_, _| Ok(None));

        let svc = make_service(mock);
        let resp = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.found);
        assert!(resp.worker.is_none());
        assert_eq!(resp.mx_source_id, "abc123def456abcd");
    }

    // ── update_status ───────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_update_status_invalid_status_value() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .update_status(Request::new(UpdateStatusRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
                worker_rank: 0,
                status: 99,
                source_load: None,
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(resp.message.contains("99"));
    }

    #[tokio::test]
    async fn test_update_status_empty_source_id() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .update_status(Request::new(UpdateStatusRequest {
                mx_source_id: String::new(),
                worker_id: "worker-uuid-1".to_string(),
                worker_rank: 0,
                status: SourceStatus::Ready as i32,
                source_load: None,
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
    }

    #[tokio::test]
    async fn test_update_status_empty_worker_id() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .update_status(Request::new(UpdateStatusRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: String::new(),
                worker_rank: 0,
                status: SourceStatus::Ready as i32,
                source_load: None,
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
    }

    #[tokio::test]
    async fn test_update_status_success() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_update_status()
            // Assert the request's source_load reaches the backend unchanged.
            .withf(|_, _, _, _, _, source_load| {
                source_load.is_some_and(|v| (v - 0.42).abs() < f32::EPSILON)
            })
            .once()
            .returning(|_, _, _, _, _, _| Ok(()));

        let svc = make_service(mock);
        let resp = svc
            .update_status(Request::new(UpdateStatusRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
                worker_rank: 3,
                status: SourceStatus::Ready as i32,
                source_load: Some(0.42),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.success);
    }

    // ── publish_metadata (missing worker) ────────────────────────────────

    #[tokio::test]
    async fn test_publish_metadata_missing_worker() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .publish_metadata(Request::new(PublishMetadataRequest {
                identity: Some(test_identity()),
                worker: None,
                worker_id: "worker-uuid-1".to_string(),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(resp.message.contains("worker is required"));
    }

    // ── list_sources ────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_list_sources_returns_instances() {
        let now = chrono::Utc::now().timestamp_millis();
        let identity = test_identity();
        let expected_source_id = compute_mx_source_id(&identity).expect("source id");
        let mut mock = MockMetadataBackend::new();
        mock.expect_list_workers_filtered()
            .withf(
                move |source_id,
                      status_filter,
                      model_name_filter,
                      worker_rank_filter,
                      min_training_step,
                      min_updated_at,
                      limit| {
                    source_id.as_deref() == Some(expected_source_id.as_str())
                        && *status_filter == Some(SourceStatus::Ready)
                        && model_name_filter.as_deref() == Some("my-model")
                        && *worker_rank_filter == Some(1)
                        && *min_training_step == Some(40)
                        && *min_updated_at == Some(1_700_000_000_000)
                        && *limit == Some(2)
                },
            )
            .once()
            .returning(move |_, _, _, _, _, _, _| {
                Ok(vec![
                    SourceInstanceInfo {
                        source_id: "abc123def456abcd".to_string(),
                        worker_id: "w1".to_string(),
                        model_name: "my-model".to_string(),
                        worker_rank: 0,
                        status: SourceStatus::Ready as i32,
                        updated_at: now,
                        accelerator: "cuda".to_string(),
                        source_load: Some(0.25),
                        topology: HashMap::from([("rack".to_string(), "r3".to_string())]),
                        replica_key: "replica-a".to_string(),
                        training_step: Some(42),
                        layout_signature: Some("layout-a".to_string()),
                    },
                    SourceInstanceInfo {
                        source_id: "abc123def456abcd".to_string(),
                        worker_id: "w2".to_string(),
                        model_name: "my-model".to_string(),
                        worker_rank: 1,
                        status: SourceStatus::Ready as i32,
                        updated_at: now,
                        accelerator: "cuda".to_string(),
                        source_load: Some(0.75),
                        topology: Default::default(),
                        replica_key: String::new(),
                        training_step: Some(42),
                        layout_signature: Some("layout-a".to_string()),
                    },
                ])
            });

        let svc = make_service(mock);
        let resp = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: Some(identity),
                status_filter: Some(SourceStatus::Ready as i32),
                model_name_filter: Some("my-model".to_string()),
                worker_rank_filter: Some(1),
                min_training_step: Some(40),
                min_updated_at: Some(1_700_000_000_000),
                limit: Some(2),
                strict: false,
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert_eq!(resp.instances.len(), 2);
        assert_eq!(resp.instances[0].worker_id, "w1");
        assert_eq!(resp.instances[0].worker_rank, 0);
        assert_eq!(resp.instances[0].source_load, Some(0.25));
        assert_eq!(
            resp.instances[0].topology.get("rack").map(String::as_str),
            Some("r3"),
            "topology surfaces onto the SourceInstanceRef"
        );
        assert_eq!(resp.instances[0].replica_key, "replica-a");
        assert_eq!(resp.instances[0].accelerator, "cuda");
        assert_eq!(resp.instances[0].updated_at, now);
        assert_eq!(resp.instances[0].training_step, Some(42));
        assert_eq!(
            resp.instances[0].layout_signature.as_deref(),
            Some("layout-a")
        );
        assert_eq!(resp.instances[1].worker_id, "w2");
        assert_eq!(resp.instances[1].worker_rank, 1);
        assert_eq!(resp.instances[1].source_load, Some(0.75));
    }

    #[tokio::test]
    async fn test_list_sources_filters_artifact_sources_by_worker_status() {
        let now = chrono::Utc::now().timestamp_millis();
        let identity = test_artifact_identity();
        let expected_source_id = compute_mx_source_id(&identity).expect("source id");
        let mut mock = MockMetadataBackend::new();
        mock.expect_list_workers_filtered()
            .withf(move |source_id, status_filter, _, _, _, _, _| {
                source_id.as_deref() == Some(expected_source_id.as_str())
                    && *status_filter == Some(SourceStatus::Ready)
            })
            .once()
            .returning(move |source_id, _, _, _, _, _, _| {
                Ok(vec![SourceInstanceInfo {
                    source_id: source_id.expect("source id"),
                    worker_id: "artifact-worker".to_string(),
                    model_name: "my-model".to_string(),
                    worker_rank: 0,
                    status: SourceStatus::Ready as i32,
                    updated_at: now,
                    accelerator: "cuda".to_string(),
                    source_load: None,
                    topology: Default::default(),
                    replica_key: String::new(),
                    training_step: None,
                    layout_signature: None,
                }])
            });

        let svc = make_service(mock);
        let resp = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: Some(identity),
                status_filter: Some(SourceStatus::Ready as i32),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();

        assert_eq!(resp.instances.len(), 1);
        assert_eq!(resp.instances[0].worker_id, "artifact-worker");
    }

    #[tokio::test]
    async fn test_list_sources_ready_filter_excludes_expired_heartbeats() {
        let now = chrono::Utc::now().timestamp_millis();
        let expired_updated_at =
            now - ((modelexpress_common::envs::heartbeat_timeout_secs() + 1) * 1000) as i64;

        let mut mock = MockMetadataBackend::new();
        mock.expect_list_workers_filtered()
            .once()
            .returning(move |_, _, _, _, _, _, _| {
                Ok(vec![
                    SourceInstanceInfo {
                        source_id: "abc123def456abcd".to_string(),
                        worker_id: "fresh-worker".to_string(),
                        model_name: "my-model".to_string(),
                        worker_rank: 0,
                        status: SourceStatus::Ready as i32,
                        updated_at: now,
                        accelerator: "cuda".to_string(),
                        source_load: None,
                        topology: Default::default(),
                        replica_key: String::new(),
                        training_step: None,
                        layout_signature: None,
                    },
                    SourceInstanceInfo {
                        source_id: "abc123def456abcd".to_string(),
                        worker_id: "expired-worker".to_string(),
                        model_name: "my-model".to_string(),
                        worker_rank: 1,
                        status: SourceStatus::Ready as i32,
                        updated_at: expired_updated_at,
                        accelerator: "cuda".to_string(),
                        source_load: None,
                        topology: Default::default(),
                        replica_key: String::new(),
                        training_step: None,
                        layout_signature: None,
                    },
                ])
            });

        let svc = make_service(mock);
        let resp = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: Some(test_identity()),
                status_filter: Some(SourceStatus::Ready as i32),
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();

        assert_eq!(resp.instances.len(), 1);
        assert_eq!(resp.instances[0].worker_id, "fresh-worker");
    }

    #[tokio::test]
    async fn test_get_metadata_preserves_artifact_source_status() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_get_metadata()
            .once()
            .returning(|source_id, worker_id| {
                Ok(Some(ModelMetadataRecord {
                    source_id: source_id.to_string(),
                    worker_id: worker_id.to_string(),
                    model_name: "my-model".to_string(),
                    workers: vec![WorkerRecord {
                        worker_rank: 0,
                        backend_metadata: BackendMetadataRecord::None,
                        tensors: vec![],
                        status: SourceStatus::Ready as i32,
                        updated_at: 1234567890000,
                        metadata_endpoint: "10.0.0.1:5555".to_string(),
                        agent_name: "artifact-agent".to_string(),
                        worker_grpc_endpoint: "10.0.0.1:6555".to_string(),
                        accelerator: "cuda".to_string(),
                        source_load: None,
                        topology: Default::default(),
                        replica_key: String::new(),
                        artifact_source: Some(
                            ArtifactSourceMetadata {
                                artifact_id: "sha256:artifact".to_string(),
                                total_size: 1024,
                                file_count: 1,
                                chunk_count: 2,
                                node_rank: 0,
                            }
                            .into(),
                        ),
                    }],
                    published_at: 1234567890,
                    identity: Some(test_artifact_identity()),
                }))
            });

        let svc = make_service(mock);
        let resp = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: "artifact-source-id".to_string(),
                worker_id: "artifact-worker".to_string(),
            }))
            .await
            .expect("rpc")
            .into_inner();

        let worker = resp.worker.expect("worker should be present");
        assert_eq!(worker.status, SourceStatus::Ready as i32);
        assert!(matches!(
            worker.source_payload,
            Some(SourcePayload::ArtifactSource(ref artifact))
                if artifact.artifact_id == "sha256:artifact"
        ));
    }

    #[tokio::test]
    async fn test_list_sources_no_identity() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_list_workers_filtered()
            .once()
            .returning(|_, _, _, _, _, _, _| Ok(vec![]));

        let svc = make_service(mock);
        let resp = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: None,
                status_filter: None,
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.instances.is_empty());
    }

    #[tokio::test]
    async fn test_list_sources_backend_error_respects_strict() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_list_workers_filtered()
            .times(2)
            .returning(|_, _, _, _, _, _, _| Err("backend down".into()));

        let svc = make_service(mock);
        let error = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: Some(test_identity()),
                strict: true,
                ..Default::default()
            }))
            .await
            .expect_err("strict request should report backend failure");
        assert_eq!(error.code(), tonic::Code::Unavailable);
        assert!(error.message().contains("backend down"));

        let response = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: Some(test_identity()),
                strict: false,
                ..Default::default()
            }))
            .await
            .expect("rpc");

        // The reason the tag exists: on the wire this is indistinguishable from
        // a healthy "no peers have published yet" -- same Ok, same empty list.
        // Only the handler knows it was an outage, so only the handler can say so.
        assert_eq!(
            response.extensions().get::<RpcOutcome>(),
            Some(&RpcOutcome::BackendError)
        );

        let resp = response.into_inner();
        assert!(resp.instances.is_empty());
    }

    #[tokio::test]
    async fn test_list_sources_empty_model_name_no_filter() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_list_workers_filtered()
            .withf(|source_id, _, _, _, _, _, _| source_id.is_none())
            .once()
            .returning(|_, _, _, _, _, _, _| Ok(vec![]));

        let svc = make_service(mock);
        let mut id = test_identity();
        id.model_name = String::new();
        let resp = svc
            .list_sources(Request::new(ListSourcesRequest {
                identity: Some(id),
                status_filter: None,
                ..Default::default()
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(resp.instances.is_empty());
    }

    // ── get_metadata (additional) ───────────────────────────────────────────

    #[tokio::test]
    async fn test_get_metadata_empty_worker_id() {
        let svc = make_service(MockMetadataBackend::new());
        let resp = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: String::new(),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.found);
        assert!(resp.worker.is_none());
    }

    #[tokio::test]
    async fn test_get_metadata_backend_error() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_get_metadata()
            .once()
            .returning(|_, _| Err("storage error".into()));

        let svc = make_service(mock);
        let resp = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.found);
        assert!(resp.worker.is_none());
        assert!(resp.mx_source_id.is_empty());
    }

    #[tokio::test]
    async fn test_get_metadata_record_with_empty_workers() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_get_metadata()
            .once()
            .returning(|source_id, worker_id| {
                Ok(Some(ModelMetadataRecord {
                    source_id: source_id.to_string(),
                    worker_id: worker_id.to_string(),
                    model_name: "my-model".to_string(),
                    workers: vec![],
                    published_at: 0,
                    identity: None,
                }))
            });

        let svc = make_service(mock);
        let response = svc
            .get_metadata(Request::new(GetMetadataRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
            }))
            .await
            .expect("rpc");

        // A record that exists but carries no workers is the same answer as no
        // record at all, and must not be reported as a successful lookup.
        assert_eq!(
            response.extensions().get::<RpcOutcome>(),
            Some(&RpcOutcome::NotFound)
        );

        let resp = response.into_inner();
        assert!(!resp.found);
        assert!(resp.worker.is_none());
    }

    // ── update_status (additional) ──────────────────────────────────────────

    #[tokio::test]
    async fn test_update_status_backend_error() {
        let mut mock = MockMetadataBackend::new();
        mock.expect_update_status()
            .once()
            .returning(|_, _, _, _, _, _| Err("write failed".into()));

        let svc = make_service(mock);
        let resp = svc
            .update_status(Request::new(UpdateStatusRequest {
                mx_source_id: "abc123def456abcd".to_string(),
                worker_id: "worker-uuid-1".to_string(),
                worker_rank: 0,
                status: SourceStatus::Ready as i32,
                source_load: None,
            }))
            .await
            .expect("rpc")
            .into_inner();
        assert!(!resp.success);
        assert!(resp.message.contains("write failed"));
    }
}
