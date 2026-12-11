# PPU NIXL Build

Builds UCX + NIXL for PPU accelerators. ModelExpress needs no code change:
with `env.sh` sourced, the client picks up the built `nixl_cu13` package
automatically.

Verified on ZW-M890P (SAIL 2.2.1): cross-node P2P weight transfer of 1.07 GB
at 47 GB/s over 4-rail RoCE, bit-exact.

## Files

| File | Purpose |
|---|---|
| `build.sh` | Clone pinned UCX/NIXL, apply patch, build, install |
| `ucx-ppu-support.patch` | Small UCX v1.19.0 patch for PPU (below) |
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

## Patch

Small PPU-specific adjustments, not intended for upstream UCX as-is;
upstream behavior on NVIDIA drivers is unchanged:

- `ib_md.c`: also accept the PPU peer-memory module in the GPUDirect probe
- `cuda_copy_md.c`: identify device memory via `cuMemGetAddressRange` on
  primary contexts, and keep device typing for null-context allocations
- `cuda_md.c`: always retain the primary context
- `ucp_mm.c`: trust the allocation's mem_type when detection disagrees
