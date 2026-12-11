# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Runtime environment for the PPU NIXL build. Source, don't execute:
#   source env.sh [PREFIX]
# PPU_SDK defaults to /usr/local/PPU_SDK; override if installed elsewhere.
_ppu_prefix="${1:-/opt/ppu_nixl}"
_ppu_sdk="${PPU_SDK:-/usr/local/PPU_SDK}"

export NIXL_PLUGIN_DIR="$_ppu_prefix/lib64/plugins"
export LD_LIBRARY_PATH="$_ppu_prefix/lib:$_ppu_prefix/lib64:$_ppu_sdk/CUDA_SDK/lib64:$_ppu_sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for _d in "$_ppu_prefix"/lib64/python3.*/site-packages; do
    [ -d "$_d" ] && export PYTHONPATH="$_d${PYTHONPATH:+:$PYTHONPATH}"
done

# Shim pointer queries fail in processes that only dlopen libcuda; the anchor
# pulls libcuda into the initial link namespace. Prepend so it stays first.
export LD_PRELOAD="$_ppu_prefix/lib/libppuanchor.so${LD_PRELOAD:+:$LD_PRELOAD}"

unset _ppu_prefix _ppu_sdk _d
