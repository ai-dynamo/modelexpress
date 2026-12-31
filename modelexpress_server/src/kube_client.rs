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
/// then the in-cluster service account, and then the `KUBE_RS_DEBUG_*`
/// overrides. Unlike `infer()`, this does not quote a kubeconfig YAML parse
/// error, because the parser quotes the lines near the error, and those lines
/// can hold a token or a key.
pub async fn infer_config() -> Result<kube::Config, KubeClientError> {
    let mut config = match kube::Config::from_kubeconfig(&KubeConfigOptions::default()).await {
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
    config.apply_debug_overrides();
    Ok(configure(config))
}

/// Apply the server's settings: a read timeout, and no built-in retries. kube
/// 4.x retries HTTP 429, 503 and 504 up to 15 times for every method, so a
/// write that the API server already committed can run again and return a
/// misleading conflict.
pub fn configure(mut config: kube::Config) -> kube::Config {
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
    use modelexpress_common::test_support::{EnvVarGuard, acquire_env_mutex};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const TOKEN: &str = "test-token-0123456789abcdef";
    const OVERRIDE_URL: &str = "http://127.0.0.1:9";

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
                    if read_request(&mut socket).await.is_none() {
                        return;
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

    /// Read one request, body included, so that closing the socket does not
    /// reset the connection. `None` means that the client closed it first.
    async fn read_request(socket: &mut tokio::net::TcpStream) -> Option<()> {
        let mut request = Vec::new();
        let mut chunk = [0_u8; 4096];
        loop {
            if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(request.get(..end)?).to_ascii_lowercase();
                let body_len = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if request.len() >= end.checked_add(4)?.checked_add(body_len)? {
                    return Some(());
                }
            }
            match socket.read(&mut chunk).await {
                Ok(0) | Err(_) => return None,
                Ok(n) => request.extend_from_slice(chunk.get(..n)?),
            }
        }
    }

    fn write_request() -> http::Request<Vec<u8>> {
        http::Request::post("/api/v1/namespaces")
            .header("content-type", "application/json")
            .body(b"{}".to_vec())
            .expect("request")
    }

    /// Run a future on its own runtime, so that a test can hold the environment
    /// lock without holding it across an `.await`.
    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(future)
    }

    /// Write `contents` to a kubeconfig file in `dir` and return its path.
    fn write_kubeconfig(dir: &tempfile::TempDir, contents: &str) -> String {
        let path = dir.path().join("kubeconfig");
        std::fs::write(&path, contents).expect("write kubeconfig");
        path.to_str().expect("UTF-8 path").to_owned()
    }

    #[tokio::test]
    async fn configured_client_sends_a_failed_write_once() {
        // Control: with the kube 4.x defaults, the client sends the write again.
        // kube backs off before each retry, so keep the request polled until the
        // server has seen it twice or the client gives up.
        let (control_uri, control_hits) = spawn_unavailable_server().await;
        let default_client =
            kube::Client::try_from(kube::Config::new(control_uri)).expect("client");
        let control = default_client.request::<serde_json::Value>(write_request());
        let _ = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::pin!(control);
            loop {
                tokio::select! {
                    _ = &mut control => return,
                    () = tokio::time::sleep(Duration::from_millis(10)) => {
                        if control_hits.load(Ordering::SeqCst) >= 2 {
                            return;
                        }
                    }
                }
            }
        })
        .await;
        let control = control_hits.load(Ordering::SeqCst);
        assert!(
            control >= 2,
            "default client sent the write {control} time(s)"
        );

        // The server's settings send it once and return the 503 to the caller.
        let (uri, hits) = spawn_unavailable_server().await;
        let client = kube::Client::try_from(configure(kube::Config::new(uri))).expect("client");
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            client.request::<serde_json::Value>(write_request()),
        )
        .await
        .expect("the request does not hang");
        assert!(
            matches!(&result, Err(kube::Error::Api(status)) if status.code == 503),
            "{result:?}"
        );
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
        // kube 0.98's default read timeout.
        assert_eq!(config.read_timeout, Some(Duration::from_secs(295)));
        assert!(!config.default_retry);
    }

    #[test]
    fn only_infer_config_applies_the_debug_url_override() {
        let env_lock = acquire_env_mutex();
        let _override = EnvVarGuard::set(&env_lock, "KUBE_RS_DEBUG_OVERRIDE_URL", OVERRIDE_URL);
        let override_url: http::Uri = OVERRIDE_URL.parse().expect("valid URL");

        // A caller of configure() keeps the URL it chose.
        assert_eq!(
            configure(base_config()).cluster_url,
            base_config().cluster_url
        );

        // infer_config() applies the override, as kube::Config::infer() does.
        let dir = tempfile::tempdir().expect("temp dir");
        let yaml = format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: c\n  cluster:\n    server: https://127.0.0.1:6443\nusers:\n- name: u\n  user:\n    token: {TOKEN}\ncontexts:\n- name: x\n  context:\n    cluster: c\n    user: u\ncurrent-context: x\n"
        );
        let path = write_kubeconfig(&dir, &yaml);
        let _kubeconfig = EnvVarGuard::set(&env_lock, "KUBECONFIG", &path);
        // No in-cluster fallback, also when the tests run in a pod.
        let _host = EnvVarGuard::remove(&env_lock, "KUBERNETES_SERVICE_HOST");
        let _port = EnvVarGuard::remove(&env_lock, "KUBERNETES_SERVICE_PORT");
        let config = block_on(infer_config()).expect("kubeconfig loads");
        assert_eq!(config.cluster_url, override_url);
        assert_eq!(config.read_timeout, Some(READ_TIMEOUT));
        assert!(!config.default_retry);
    }

    #[test]
    fn connect_withholds_a_kubeconfig_parse_error() {
        // A malformed value on the line after a valid token.
        let yaml = format!(
            "apiVersion: v1\nkind: Config\nusers:\n- name: u\n  user:\n    token: {TOKEN}\n    client-key-data: [unclosed\n"
        );
        // Control: the parser's own message quotes the token.
        let error = kube::config::Kubeconfig::from_yaml(&yaml).expect_err("malformed YAML");
        assert!(matches!(error, KubeconfigError::Parse(_)));
        assert!(error.to_string().contains(TOKEN), "{error}");

        let env_lock = acquire_env_mutex();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = write_kubeconfig(&dir, &yaml);
        let _kubeconfig = EnvVarGuard::set(&env_lock, "KUBECONFIG", &path);
        // No in-cluster fallback, also when the tests run in a pod.
        let _host = EnvVarGuard::remove(&env_lock, "KUBERNETES_SERVICE_HOST");
        let _port = EnvVarGuard::remove(&env_lock, "KUBERNETES_SERVICE_PORT");
        let error = block_on(connect())
            .err()
            .expect("no usable config")
            .to_string();
        assert!(!error.contains(TOKEN), "{error}");
        assert!(
            error.contains("kubeconfig YAML parse error (details withheld)"),
            "{error}"
        );
    }

    #[test]
    fn other_kubeconfig_errors_keep_their_text() {
        let error = KubeconfigError::LoadContext("missing-context".to_owned());
        assert_eq!(describe_kubeconfig_error(&error), error.to_string());
    }
}
