#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build UCX + NIXL for PPU accelerators.
#
# Usage:
#   PPU_SDK=/usr/local/PPU_SDK PREFIX=/opt/ppu_nixl ./build.sh
#
# Run on a PPU host or inside a PPU container.
#
# System packages required (host: yum, container: apt):
#   gcc g++ make autoconf automake libtool git pkg-config
#   numactl-devel / libnuma-dev
#   libibverbs-devel librdmacm-devel / libibverbs-dev librdmacm-dev
#   python3.12-devel / python3-dev  (Python.h for the NIXL bindings; must
#   match the selected Python, e.g. python3.12-devel when using python3.12)
# cmake/ninja/meson/pybind11/numpy are installed into a private venv.
#
# Output: $PREFIX (UCX + NIXL libs, plugins, python package nixl_cu13).
# Source env.sh to use it.
set -euo pipefail

PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}"
PREFIX="${PREFIX:-$PWD/install}"
WORKDIR="${WORKDIR:-$PWD/work}"
JOBS="${JOBS:-$(nproc)}"
UCX_REF="v1.19.0"
NIXL_REF="720d7dece21b254d30453a3fdd82e0690e02f380"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CUDA_SDK="$PPU_SDK/CUDA_SDK"
[ -f "$CUDA_SDK/include/cuda.h" ] || { echo "missing $CUDA_SDK/include/cuda.h" >&2; exit 1; }
[ -f "$CUDA_SDK/lib64/libcuda.so" ] || { echo "missing $CUDA_SDK/lib64/libcuda.so" >&2; exit 1; }

# NIXL needs C++20 (<latch>); stock host gcc may be too old. Prefer the
# newest gcc-toolset when present.
_ts="$(ls -d /opt/rh/gcc-toolset-* 2>/dev/null | sort -V | tail -1 || true)"
if [ -n "$_ts" ] && [ -x "$_ts/root/usr/bin/g++" ]; then
    export PATH="$_ts/root/usr/bin:$PATH"
fi
unset _ts
for tool in gcc g++ make autoconf automake libtoolize git pkg-config; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 1; }
done
g++ -std=c++20 -x c++ -fsyntax-only - <<< '#include <latch>' 2>/dev/null \
    || { echo "g++ lacks C++20 <latch>; install gcc-toolset-12 or newer" >&2; exit 1; }
# NIXL bindings need Python >= 3.10.
PYTHON="${PYTHON:-$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)}"
"$PYTHON" -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" \
    || { echo "need Python >= 3.10 (set PYTHON=/path/to/python3.12)" >&2; exit 1; }
"$PYTHON" -c "import sysconfig, os; p=sysconfig.get_paths()['include']; exit(0 if os.path.exists(p+'/Python.h') else 1)" \
    || { echo "missing Python.h (install python3-devel / python3-dev)" >&2; exit 1; }

mkdir -p "$WORKDIR" "$PREFIX"
TOOLS_VENV="$WORKDIR/tools-venv"
if [ ! -x "$TOOLS_VENV/bin/meson" ]; then
    "$PYTHON" -m venv "$TOOLS_VENV"
    "$TOOLS_VENV/bin/pip" install -q cmake ninja meson pybind11 numpy
fi
export PATH="$TOOLS_VENV/bin:$PATH"

# MLNX OFED may install headers/libs under /usr/local.
EXTRA_CPPFLAGS=""
EXTRA_LDFLAGS=""
if [ -f /usr/local/include/infiniband/verbs.h ]; then
    EXTRA_CPPFLAGS="-I/usr/local/include"
    EXTRA_LDFLAGS="-L/usr/local/lib -Wl,-rpath,/usr/local/lib"
fi

if [ ! -d "$WORKDIR/ucx" ]; then
    git clone --depth 1 --branch "$UCX_REF" https://github.com/openucx/ucx.git "$WORKDIR/ucx"
fi
cd "$WORKDIR/ucx"
if git apply --check "$SCRIPT_DIR/ucx-ppu-support.patch" 2>/dev/null; then
    git apply "$SCRIPT_DIR/ucx-ppu-support.patch"
elif ! git apply --check --reverse "$SCRIPT_DIR/ucx-ppu-support.patch" 2>/dev/null; then
    echo "ucx tree is neither clean nor fully patched; run 'git checkout -- .' in $WORKDIR/ucx and retry" >&2
    exit 1
fi
./autogen.sh
# --enable-mt is mandatory: NIXL rejects UCX builds without multi-threading.
CPPFLAGS="$EXTRA_CPPFLAGS" LDFLAGS="$EXTRA_LDFLAGS" \
./configure --prefix="$PREFIX" \
    --with-cuda="$CUDA_SDK" \
    --disable-gtest --enable-mt
make -j"$JOBS"
make install

if [ ! -d "$WORKDIR/nixl" ]; then
    git clone https://github.com/ai-dynamo/nixl.git "$WORKDIR/nixl"
fi
cd "$WORKDIR/nixl"
git checkout --detach "$NIXL_REF"
# -Wno-error=restrict: GCC 12 false positive on libstdc++ string inlining.
MESON_SETUP_ARGS=(
    -Dlibdir=lib64
    -Ducx_path="$PREFIX"
    -Dcudapath_inc="$CUDA_SDK/include"
    -Dcudapath_lib="$CUDA_SDK/lib64"
    -Ddisable_gds_backend=true
    -Denable_plugins=UCX
    -Dnixl_cuda_arch_list=89
    -Dcpp_args=-Wno-error=restrict -Dc_args=-Wno-error=restrict
    --prefix="$PREFIX"
)
if [ -d build ]; then
    meson setup --reconfigure build "${MESON_SETUP_ARGS[@]}"
else
    meson setup build "${MESON_SETUP_ARGS[@]}"
fi
meson compile -C build
meson install -C build

cp "$SCRIPT_DIR/env.sh" "$PREFIX/env.sh"
echo "BUILD_OK prefix=$PREFIX"
