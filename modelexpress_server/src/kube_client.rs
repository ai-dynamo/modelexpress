// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes client setup for the server.
//!
//! `kube::Client::try_default()` in kube 4.x differs from kube 0.98 in ways the
//! server cannot accept, so every Kubernetes user in the server builds its
//! client with [`connect`].

use std::time::Duration;

use kube::config::{KubeConfigOptions, KubeconfigError};

/// Read timeout for every Kubernetes API request. kube 0.98 used 295 s by
/// default. kube 4.x sets none, so a stalled connection waits forever.
pub const READ_TIMEOUT: Duration = Duration::from_secs(295);

/// Error type of this module. The metadata and registry backends use the same.
pub type KubeClientError = Box<dyn std::error::Error + Send + Sync>;

/// Build a client like `kube::Client::try_default()`, with the settings from
/// [`configure`] and without kubeconfig YAML details in the error text.
pub async fn connect() -> Result<kube::Client, KubeClientError> {
    Ok(kube::Client::try_from(infer_config().await?)?)
}

/// Load the configuration like `kube::Config::infer()`: the kubeconfig first,
/// then the in-cluster service account. Unlike `infer()`, this does not quote a
/// kubeconfig YAML parse error, because the parser quotes the lines near the
/// error, and those lines can hold a token or a key.
pub async fn infer_config() -> Result<kube::Config, KubeClientError> {
    let config = match kube::Config::from_kubeconfig(&KubeConfigOptions::default()).await {
        Ok(config) => config,
        Err(kubeconfig) => match kube::Config::incluster() {
            Ok(config) => config,
            Err(in_cluster) => {
                return Err(format!(
                    "failed to infer Kubernetes config: in-cluster: ({in_cluster}), kubeconfig: ({})",
                    describe_kubeconfig_error(&kubeconfig)
                )
                .into());
            }
        },
    };
    Ok(configure(config))
}

/// Apply the debug overrides that `kube::Config::infer()` applies, then the
/// server's settings: a read timeout, and no built-in retries. kube 4.x retries
/// HTTP 429, 503 and 504 up to 15 times for every method, so a write that the
/// API server already committed can run again and return a misleading conflict.
pub fn configure(mut config: kube::Config) -> kube::Config {
    config.apply_debug_overrides();
    config.read_timeout = Some(READ_TIMEOUT);
    config.default_retry = false;
    config
}

/// Describe a kubeconfig error without quoting the kubeconfig file.
pub fn describe_kubeconfig_error(error: &KubeconfigError) -> String {
    match error {
        KubeconfigError::Parse(_) => "kubeconfig YAML parse error (details withheld)".to_owned(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const TOKEN: &str = "test-token-0123456789abcdef";

    /// Answer every request with HTTP 503 and count the requests.
    async fn spawn_unavailable_server() -> (http::Uri, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let uri = format!("http://{}", listener.local_addr().expect("address"))
            .parse()
            .expect("valid URL");
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&hits);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let counter = Arc::clone(&counter);
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                        match socket.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => request.extend_from_slice(chunk.get(..n).unwrap_or_default()),
                        }
                    }
                    counter.fetch_add(1, Ordering::SeqCst);
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                        )
                        .await;
                });
            }
        });
        (uri, hits)
    }

    fn write_request() -> http::Request<Vec<u8>> {
        http::Request::post("/api/v1/namespaces")
            .header("content-type", "application/json")
            .body(b"{}".to_vec())
            .expect("request")
    }

    #[tokio::test]
    async fn configured_client_sends_a_failed_write_once() {
        let (uri, hits) = spawn_unavailable_server().await;

        // Control: with the kube 4.x defaults, the client sends the write again.
        let default_client =
            kube::Client::try_from(kube::Config::new(uri.clone())).expect("client");
        let _ = tokio::time::timeout(
            Duration::from_millis(500),
            default_client.request::<serde_json::Value>(write_request()),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let control = hits.swap(0, Ordering::SeqCst);
        assert!(
            control >= 2,
            "default client sent the write {control} time(s)"
        );

        // The server's settings send it once and return the 503 to the caller.
        let client = kube::Client::try_from(configure(kube::Config::new(uri))).expect("client");
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            client.request::<serde_json::Value>(write_request()),
        )
        .await
        .expect("the request does not hang");
        assert!(result.is_err());
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    fn base_config() -> kube::Config {
        kube::Config::new("https://127.0.0.1:6443".parse().expect("valid URL"))
    }

    #[test]
    fn configure_sets_read_timeout_and_turns_off_retries() {
        let config = base_config();
        // The kube 4.x defaults that the server must not use.
        assert_eq!(config.read_timeout, None);
        assert!(config.default_retry);

        let config = configure(config);
        assert_eq!(config.read_timeout, Some(READ_TIMEOUT));
        assert!(!config.default_retry);
    }

    #[test]
    fn kubeconfig_parse_error_text_is_withheld() {
        // A malformed value on the line after a valid token.
        let yaml = format!(
            "apiVersion: v1\nkind: Config\nusers:\n- name: u\n  user:\n    token: {TOKEN}\n    client-key-data: [unclosed\n"
        );
        let error = kube::config::Kubeconfig::from_yaml(&yaml).expect_err("malformed YAML");
        assert!(matches!(error, KubeconfigError::Parse(_)));
        // The parser's own message quotes the token.
        assert!(error.to_string().contains(TOKEN), "{error}");

        let described = describe_kubeconfig_error(&error);
        assert!(!described.contains(TOKEN));
        assert_eq!(described, "kubeconfig YAML parse error (details withheld)");
    }

    #[test]
    fn other_kubeconfig_errors_keep_their_text() {
        let error = KubeconfigError::LoadContext("missing-context".to_owned());
        assert_eq!(describe_kubeconfig_error(&error), error.to_string());
    }
}
