// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Weight fan-out: replicas that finish loading become sources for the rest,
//! and the server decides who pulls from whom. See `fanout.proto`.

pub mod backend;
pub(crate) mod service;
