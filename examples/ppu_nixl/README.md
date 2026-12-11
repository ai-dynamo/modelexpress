# PPU NIXL Build

Builds UCX + NIXL against the PPU CUDA compatibility layer (SAIL SDK),
enabling ModelExpress NIXL transfers on PPU accelerators. Verified on
ZW-M890P (SAIL 2.2.1): cross-node P2P weight transfer of 1.07 GB at
47 GB/s over 4-rail RoCE, bit-exact.

## Files

| File | Purpose |
|---|---|
| `build.sh` | Clone pinned UCX/NIXL, apply patch, build, install |
| `ucx-ppu-support.patch` | UCX v1.19.0 workarounds for CUDA-shim bugs (below) |
| `ppu_anchor.c` | Anchor lib keeping libcuda in the initial link namespace |
| `env.sh` | Runtime environment (source it) |
| `Dockerfile` | Reproducible image on top of the SAIL runtime image |
| `smoke_test.py` | DRAM + VRAM loopback verification |

## Usage

Host build (RHEL-family PPU host):

```bash
sudo yum install -y libtool numactl-devel libibverbs-devel librdmacm-devel python3.12-devel
PPU_SDK=/usr/local/PPU_SDK PREFIX=/opt/ppu_nixl ./build.sh
source /opt/ppu_nixl/env.sh /opt/ppu_nixl
python3 smoke_test.py --vram --device 1   # pick an idle device
```

Container build:

```bash
docker build -t ppu-nixl:dev .
docker run --rm --privileged --network host --ipc host ppu-nixl:dev \
    bash -c "source /opt/ppu_nixl/env.sh && python3 /opt/ppu_nixl/smoke_test.py --vram"
```

ModelExpress needs no code change: with `env.sh` sourced, the client's
`_nixl.py` picks up the built `nixl_cu13` package automatically (torch reports
CUDA 13.0 through the shim).

## Patch rationale

All five hunks work around CUDA-shim bugs and should be removable once the
shim is fixed. Upstream UCX behavior on NVIDIA drivers is unchanged in
intent; the patch is PPU-specific and not intended for upstream UCX as-is.

| Hunk | Shim bug | Workaround |
|---|---|---|
| `ib_md.c` | GPUDirect probe only knows `nvidia_peermem` | Also accept `/sys/module/alixpu_peermem` (the PPU peer-memory driver; without this the IB transport refuses VRAM registration) |
| `cuda_copy_md.c` (scan) | `cuPointerGetAttributes` returns garbage MEMORY_TYPE/CONTEXT; pointer queries need a current context | Detect device memory by scanning primary contexts with `cuMemGetAddressRange` |
| `cuda_copy_md.c` (managed) | Classic `cudaMalloc` pointers report NULL context | Do not type them as stream-ordered/managed |
| `cuda_md.c` | `cuDevicePrimaryCtxGetState` misreports inactive from UCX worker threads | Always retain the primary context |
| `ucp_mm.c` | UCX's 1-byte self-probe allocation is misdetected as host, aborting init | Trust the allocation's mem_type instead of asserting |

`ppu_anchor.c` addresses a separate shim bug: in processes that only `dlopen`
libcuda, pointer/range queries fail with `CUDA_ERROR_NOT_INITIALIZED`;
preloading a library linked against libcuda restores them.

## Known shim issues

1. `cuPointerGetAttributes` / `cuPointerGetAttribute(MEMORY_TYPE|CONTEXT)`
   return garbage values.
2. Pointer/range queries fail in pure-`dlopen` processes (anchor workaround).
3. Driver `cuMemcpyDtoH_v2` fails with invalid argument under certain call
   orders when additional CUDA-linked libraries are loaded (runtime
   `cudaMemcpy` is unaffected).
4. `cuDevicePrimaryCtxGetState` reports inactive from fresh UCX threads while
   the primary context is retained.
