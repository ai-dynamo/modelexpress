// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub mod auth;
pub mod backend_config;
pub mod cache;
pub mod config;
pub mod fanout;
pub mod kube_client;
pub mod metrics;
pub mod p2p;
pub mod redis_conn;
pub mod refit;
pub mod refit_collective;
pub mod registry;
pub mod server;
pub mod services;

// Re-export for testing
pub use cache::*;
pub use config::*;
pub use server::run_server;
pub use services::*;
