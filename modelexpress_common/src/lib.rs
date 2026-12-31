// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(not(any(feature = "tls-rustls", feature = "tls-native")))]
compile_error!(
    "no TLS backend selected: enable `tls-rustls` (default) or `tls-native`/`openssl`. \
     Without one, reqwest builds with no TLS support and every HTTPS request fails at runtime."
);

use serde::{Deserialize, Serialize};
use std::error::Error as StdError;

pub mod artifact_manifest;
pub mod cache;
pub mod client_config;
pub mod config;
pub mod digest;
pub mod download;
pub mod envs;
pub mod models;
pub mod providers;
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support;

// Generated gRPC code
#[allow(clippy::similar_names)]
#[allow(clippy::default_trait_access)]
#[allow(clippy::doc_markdown)]
#[allow(clippy::must_use_candidate)]
#[allow(clippy::result_large_err)]
pub mod grpc {
    pub mod health {
        tonic::include_proto!("model_express.health");
    }
    pub mod api {
        tonic::include_proto!("model_express.api");
    }
    pub mod model {
        tonic::include_proto!("model_express.model");
    }
    pub mod p2p {
        tonic::include_proto!("model_express.p2p");
    }
    pub mod refit {
        tonic::include_proto!("model_express.refit");
    }
    pub mod refit_collective {
        tonic::include_proto!("model_express.refit_collective");
    }
    pub mod fanout {
        tonic::include_proto!("model_express.fanout");
    }
}

/// Defines the shared response format between server and client (legacy HTTP)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response<T> {
    pub success: bool,
    pub data: Option<T>,
    pub error: Option<String>,
}

/// Common error types that both client and server can use
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Server returned error: {0}")]
    Server(String),

    #[error("I/O error: {0}")]
    Io(String),

    #[error("Validation error: {0}")]
    Validation(String),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("gRPC error: {0}")]
    Grpc(#[from] tonic::Status),

    #[error("Transport error: {0}")]
    Transport(String),

    #[error("Generic error: {0}")]
    Generic(String),
}

fn format_error_chain(err: &(dyn StdError + 'static)) -> String {
    let mut parts = Vec::new();
    let mut current = Some(err);

    while let Some(error) = current {
        let part = error.to_string();
        if !part.is_empty() && parts.last() != Some(&part) {
            parts.push(part);
        }
        current = error.source();
    }

    if parts.len() > 1 && parts.first().is_some_and(|part| part == "transport error") {
        parts.remove(0);
    }

    if parts.is_empty() {
        "transport error".to_string()
    } else {
        parts.join(": ")
    }
}

// Implement From traits for Box<Error> to work with the Result<T> type
impl From<tonic::Status> for Box<Error> {
    fn from(err: tonic::Status) -> Self {
        Box::new(Error::Grpc(err))
    }
}

impl From<tonic::transport::Error> for Error {
    fn from(err: tonic::transport::Error) -> Self {
        Error::Transport(format_error_chain(&err))
    }
}

impl From<tonic::transport::Error> for Box<Error> {
    fn from(err: tonic::transport::Error) -> Self {
        Box::new(Error::from(err))
    }
}

/// Common result type for the project
pub type Result<T> = std::result::Result<T, Box<Error>>;

/// Marker struct to use Utils methods
pub struct Utils;

impl Utils {
    /// Get home directory from environment variables ([`envs::HOME`], then
    /// [`envs::USERPROFILE`]).
    pub fn get_home_dir() -> std::result::Result<String, Box<Error>> {
        envs::home_dir()
    }
}

/// Constants shared between client and server
pub mod constants {
    use std::num::NonZeroU16;

    pub const DEFAULT_CACHE_PATH: &str = ".model-express/cache";
    pub const DEFAULT_HF_CACHE_PATH: &str = ".cache/huggingface/hub";
    pub const DEFAULT_CONFIG_PATH: &str = ".model-express/config.yaml";

    pub const DEFAULT_GRPC_PORT: NonZeroU16 = NonZeroU16::new(8001).expect("8001 is non-zero");
    pub const DEFAULT_TIMEOUT_SECS: u64 = 30;

    /// Default total budget, in seconds, for retrying the initial server connection in
    /// `Client::request_model_with_smart_fallback*` before falling back to a direct
    /// download from the provider.
    pub const DEFAULT_CONNECT_WAIT_SECS: u64 = 10;

    /// Default port for the server's Prometheus `/metrics` listener.
    ///
    /// Deliberately not [`DEFAULT_GRPC_PORT`]: tonic serves HTTP/2 only, so a
    /// scrape aimed at the gRPC port can never succeed. Chosen clear of the
    /// ports already in play around a ModelExpress deployment — 8001/8002 (gRPC
    /// and the client worker service) and 9090 (Dynamo's health endpoint).
    pub const DEFAULT_METRICS_PORT: NonZeroU16 = NonZeroU16::new(9401).expect("9401 is non-zero");

    /// Default setting for shared storage mode (true = client and server share a network drive)
    pub const DEFAULT_SHARED_STORAGE: bool = true;

    /// Default chunk size for file transfer streaming in bytes (32 KB)
    pub const DEFAULT_TRANSFER_CHUNK_SIZE: usize = 32 * 1024;
}

// Conversion utilities between gRPC and legacy models
impl From<&models::Status> for grpc::health::HealthResponse {
    fn from(status: &models::Status) -> Self {
        Self {
            version: status.version.clone(),
            status: status.status.clone(),
            uptime: status.uptime,
        }
    }
}

impl From<grpc::health::HealthResponse> for models::Status {
    fn from(response: grpc::health::HealthResponse) -> Self {
        Self {
            version: response.version,
            status: response.status,
            uptime: response.uptime,
        }
    }
}

impl From<models::ModelProvider> for grpc::model::ModelProvider {
    fn from(provider: models::ModelProvider) -> Self {
        match provider {
            models::ModelProvider::HuggingFace => grpc::model::ModelProvider::HuggingFace,
            models::ModelProvider::Ngc => grpc::model::ModelProvider::Ngc,
            models::ModelProvider::Gcs => grpc::model::ModelProvider::Gcs,
            models::ModelProvider::S3 => grpc::model::ModelProvider::S3,
        }
    }
}

impl From<grpc::model::ModelProvider> for models::ModelProvider {
    fn from(provider: grpc::model::ModelProvider) -> Self {
        match provider {
            grpc::model::ModelProvider::HuggingFace => models::ModelProvider::HuggingFace,
            grpc::model::ModelProvider::Ngc => models::ModelProvider::Ngc,
            grpc::model::ModelProvider::Gcs => models::ModelProvider::Gcs,
            grpc::model::ModelProvider::S3 => models::ModelProvider::S3,
        }
    }
}

impl From<models::ModelStatus> for grpc::model::ModelStatus {
    fn from(status: models::ModelStatus) -> Self {
        match status {
            models::ModelStatus::DOWNLOADING => grpc::model::ModelStatus::Downloading,
            models::ModelStatus::DOWNLOADED => grpc::model::ModelStatus::Downloaded,
            models::ModelStatus::ERROR => grpc::model::ModelStatus::Error,
        }
    }
}

impl From<grpc::model::ModelStatus> for models::ModelStatus {
    fn from(status: grpc::model::ModelStatus) -> Self {
        match status {
            grpc::model::ModelStatus::Downloading => models::ModelStatus::DOWNLOADING,
            grpc::model::ModelStatus::Downloaded => models::ModelStatus::DOWNLOADED,
            grpc::model::ModelStatus::Error => models::ModelStatus::ERROR,
        }
    }
}

impl From<&models::ModelStatusResponse> for grpc::model::ModelStatusUpdate {
    fn from(response: &models::ModelStatusResponse) -> Self {
        Self {
            model_name: response.model_name.clone(),
            status: grpc::model::ModelStatus::from(response.status) as i32,
            message: None,
            provider: grpc::model::ModelProvider::from(response.provider) as i32,
            resolved_revision: None,
        }
    }
}

impl From<grpc::model::ModelStatusUpdate> for models::ModelStatusResponse {
    fn from(update: grpc::model::ModelStatusUpdate) -> Self {
        Self {
            model_name: update.model_name,
            status: grpc::model::ModelStatus::try_from(update.status)
                .unwrap_or(grpc::model::ModelStatus::Error)
                .into(),
            provider: grpc::model::ModelProvider::try_from(update.provider)
                .unwrap_or(grpc::model::ModelProvider::HuggingFace)
                .into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::io;

    #[test]
    fn test_status_conversion_from_models_to_grpc() {
        let status = models::Status {
            version: "1.0.0".to_string(),
            status: "ok".to_string(),
            uptime: 3600,
        };

        let grpc_response: grpc::health::HealthResponse = (&status).into();

        assert_eq!(grpc_response.version, status.version);
        assert_eq!(grpc_response.status, status.status);
        assert_eq!(grpc_response.uptime, status.uptime);
    }

    #[derive(Debug, thiserror::Error)]
    #[error("outer error")]
    struct OuterError(#[source] io::Error);

    #[derive(Debug, thiserror::Error)]
    #[error("transport error")]
    struct TransportWrapper(#[source] io::Error);

    #[test]
    fn test_format_error_chain_includes_nested_causes() {
        let err = OuterError(io::Error::other("connection reset by peer"));
        assert_eq!(
            format_error_chain(&err),
            "outer error: connection reset by peer"
        );
    }

    #[test]
    fn test_format_error_chain_skips_repeated_transport_prefix() {
        let err = TransportWrapper(io::Error::other("underlying cause"));
        assert_eq!(format_error_chain(&err), "underlying cause");
    }

    #[test]
    fn test_status_conversion_from_grpc_to_models() {
        let grpc_response = grpc::health::HealthResponse {
            version: "1.0.0".to_string(),
            status: "ok".to_string(),
            uptime: 3600,
        };

        let status: models::Status = grpc_response.into();

        assert_eq!(status.version, "1.0.0");
        assert_eq!(status.status, "ok");
        assert_eq!(status.uptime, 3600);
    }

    #[test]
    fn test_model_provider_conversion_both_ways() {
        for model_provider in [
            models::ModelProvider::HuggingFace,
            models::ModelProvider::Ngc,
            models::ModelProvider::Gcs,
            models::ModelProvider::S3,
        ] {
            let grpc_provider: grpc::model::ModelProvider = model_provider.into();
            let back_to_model: models::ModelProvider = grpc_provider.into();
            assert_eq!(model_provider, back_to_model);
        }
    }

    #[test]
    fn test_model_status_conversion_both_ways() {
        let statuses = vec![
            models::ModelStatus::DOWNLOADING,
            models::ModelStatus::DOWNLOADED,
            models::ModelStatus::ERROR,
        ];

        for status in statuses {
            let grpc_status: grpc::model::ModelStatus = status.into();
            let back_to_model: models::ModelStatus = grpc_status.into();
            assert_eq!(status, back_to_model);
        }
    }

    #[test]
    fn test_model_status_response_conversion_from_models_to_grpc() {
        let response = models::ModelStatusResponse {
            model_name: "test-model".to_string(),
            status: models::ModelStatus::DOWNLOADED,
            provider: models::ModelProvider::HuggingFace,
        };

        let grpc_update: grpc::model::ModelStatusUpdate = (&response).into();

        assert_eq!(grpc_update.model_name, response.model_name);
        assert_eq!(
            grpc_update.status,
            grpc::model::ModelStatus::Downloaded as i32
        );
        assert_eq!(
            grpc_update.provider,
            grpc::model::ModelProvider::HuggingFace as i32
        );
        assert!(grpc_update.message.is_none());
    }

    #[test]
    fn test_model_status_response_conversion_from_grpc_to_models() {
        let grpc_update = grpc::model::ModelStatusUpdate {
            model_name: "test-model".to_string(),
            status: grpc::model::ModelStatus::Downloaded as i32,
            message: Some("Test message".to_string()),
            provider: grpc::model::ModelProvider::HuggingFace as i32,
            resolved_revision: None,
        };

        let response: models::ModelStatusResponse = grpc_update.into();

        assert_eq!(response.model_name, "test-model");
        assert_eq!(response.status, models::ModelStatus::DOWNLOADED);
        assert_eq!(response.provider, models::ModelProvider::HuggingFace);
    }

    #[test]
    fn test_error_types() {
        let server_error = Error::Server("Internal error".to_string());
        assert!(server_error.to_string().contains("Server returned error"));

        let io_error = Error::Io("Permission denied".to_string());
        assert!(io_error.to_string().contains("I/O error"));

        let validation_error = Error::Validation("Unsafe path".to_string());
        assert!(validation_error.to_string().contains("Validation error"));

        let serialization_error = Error::Serialization("JSON parse error".to_string());
        assert!(
            serialization_error
                .to_string()
                .contains("Serialization error")
        );
    }

    #[test]
    fn test_constants() {
        assert_eq!(constants::DEFAULT_GRPC_PORT.get(), 8001);
        assert_eq!(constants::DEFAULT_METRICS_PORT.get(), 9401);
        // The scrape target must never be the gRPC listener: tonic is HTTP/2
        // only and Prometheus scrapes with an HTTP/1.1 GET.
        assert_ne!(
            constants::DEFAULT_METRICS_PORT,
            constants::DEFAULT_GRPC_PORT
        );
        assert_eq!(constants::DEFAULT_TIMEOUT_SECS, 30);
        assert_eq!(constants::DEFAULT_TRANSFER_CHUNK_SIZE, 32 * 1024);
    }

    #[test]
    fn test_response_creation() {
        let success_response = Response {
            success: true,
            data: Some("test data".to_string()),
            error: None,
        };

        assert!(success_response.success);
        assert!(success_response.data.is_some());
        assert!(success_response.error.is_none());

        let error_response: Response<String> = Response {
            success: false,
            data: None,
            error: Some("test error".to_string()),
        };

        assert!(!error_response.success);
        assert!(error_response.data.is_none());
        assert!(error_response.error.is_some());
    }

    #[test]
    fn test_utils_get_home_dir() {
        let home_dir = Utils::get_home_dir();

        if let Ok(home_dir) = home_dir {
            assert!(!home_dir.is_empty());
            // Check against HOME or USERPROFILE
            if let Ok(expected_home) = env::var("HOME") {
                assert_eq!(home_dir, expected_home);
            } else if let Ok(expected_home) = env::var("USERPROFILE") {
                assert_eq!(home_dir, expected_home);
            }
        }
    }
}
