# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NIXL loopback smoke test for PPU hosts.
#   source env.sh [PREFIX]
#   python3 smoke_test.py [--vram] [--device N]
# DRAM test needs no accelerator; --vram allocates a short-lived buffer on an
# idle device and verifies the RDMA payload via the CUDA runtime memcpy path.
import argparse
import ctypes
import time


def load_api():
    try:
        from nixl._api import nixl_agent, nixl_agent_config
    except ImportError:
        from nixl_cu13._api import nixl_agent, nixl_agent_config
    return nixl_agent, nixl_agent_config


def dram_test(nixl_agent, nixl_agent_config):
    a = nixl_agent("smoke_a", nixl_agent_config(backends=["UCX"]))
    b = nixl_agent("smoke_b", nixl_agent_config(backends=["UCX"]))
    n = 4 * 1024 * 1024
    src = ctypes.create_string_buffer(n)
    dst = ctypes.create_string_buffer(n)
    ctypes.memset(src, 0xAB, n)
    ctypes.memset(dst, 0, n)
    ra = a.register_memory([(ctypes.addressof(src), n, 0, "")], mem_type="DRAM")
    rb = b.register_memory([(ctypes.addressof(dst), n, 0, "")], mem_type="DRAM")
    remote = b.add_remote_agent(a.get_agent_metadata())
    da = a.get_xfer_descs([(ctypes.addressof(src), n, 0)], mem_type="DRAM")
    db = b.get_xfer_descs([(ctypes.addressof(dst), n, 0)], mem_type="DRAM")
    handle = b.initialize_xfer("READ", db, da, remote)
    b.transfer(handle)
    while True:
        st = b.check_xfer_state(handle)
        if st in ("DONE", "SUCCESS"):
            break
        if st in ("ERR", "ERROR", "FAIL"):
            raise RuntimeError(f"DRAM transfer failed: {st}")
        time.sleep(0.001)
    assert dst.raw[0] == 0xAB and dst.raw[n - 1] == 0xAB, "DRAM data mismatch"
    print("DRAM_PASS")
    a.deregister_memory(ra)
    b.deregister_memory(rb)
    b.remove_remote_agent(remote)


def vram_test(nixl_agent, nixl_agent_config, device):
    cu = ctypes.CDLL("libcuda.so.1")
    rt = ctypes.CDLL("libcudart.so.13")
    assert cu.cuInit(0) == 0
    dev = ctypes.c_int()
    assert cu.cuDeviceGet(ctypes.byref(dev), device) == 0
    ctx = ctypes.c_void_p()
    assert cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    cu.cuCtxSetCurrent(ctx)
    n = 64 * 1024 * 1024
    sp = ctypes.c_ulonglong()
    dp = ctypes.c_ulonglong()
    assert cu.cuMemAlloc_v2(ctypes.byref(sp), n) == 0
    assert cu.cuMemAlloc_v2(ctypes.byref(dp), n) == 0
    assert cu.cuMemsetD8_v2(sp, 0xAB, n) == 0
    assert cu.cuMemsetD8_v2(dp, 0, n) == 0
    assert cu.cuCtxSynchronize() == 0

    a = nixl_agent("smoke_vram_a", nixl_agent_config(backends=["UCX"]))
    b = nixl_agent("smoke_vram_b", nixl_agent_config(backends=["UCX"]))
    ra = a.register_memory([(sp.value, n, device, "")], mem_type="VRAM")
    rb = b.register_memory([(dp.value, n, device, "")], mem_type="VRAM")
    remote = b.add_remote_agent(a.get_agent_metadata())
    da = a.get_xfer_descs([(sp.value, n, device)], mem_type="VRAM")
    db = b.get_xfer_descs([(dp.value, n, device)], mem_type="VRAM")
    handle = b.initialize_xfer("READ", db, da, remote)
    t0 = time.perf_counter()
    b.transfer(handle)
    while True:
        st = b.check_xfer_state(handle)
        if st in ("DONE", "SUCCESS"):
            break
        if st in ("ERR", "ERROR", "FAIL"):
            raise RuntimeError(f"VRAM transfer failed: {st}")
        time.sleep(0.001)
    dt = time.perf_counter() - t0
    # Verify through the runtime API: the shim's driver cuMemcpyDtoH_v2 has a
    # call-order quirk when extra CUDA-linked libraries are loaded.
    buf = ctypes.create_string_buffer(n)
    r = rt.cudaMemcpy(buf, ctypes.c_void_p(dp.value), n, 2)
    assert r == 0 and buf.raw[0] == 0xAB and buf.raw[n // 2] == 0xAB and buf.raw[n - 1] == 0xAB, \
        "VRAM data mismatch"
    print(f"VRAM_PASS {n / dt / 1e9:.2f} GB/s (device {device}, loopback)")
    a.deregister_memory(ra)
    b.deregister_memory(rb)
    b.remove_remote_agent(remote)
    cu.cuMemFree_v2(sp)
    cu.cuMemFree_v2(dp)
    cu.cuDevicePrimaryCtxRelease_v2(dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vram", action="store_true")
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    agent, config = load_api()
    dram_test(agent, config)
    if args.vram:
        vram_test(agent, config, args.device)
    print("SMOKE_OK")
