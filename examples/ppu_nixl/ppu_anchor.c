/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
/* The PPU CUDA shim fails pointer/range queries with NOT_INITIALIZED in
 * processes that only dlopen libcuda. Linking this library against libcuda
 * and LD_PRELOADing it pulls libcuda into the initial link namespace. */
void ppu_cuda_anchor(void) {}
