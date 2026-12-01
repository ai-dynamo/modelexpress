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

    const TOKEN: &str = "test-token-0123456789abcdef";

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
