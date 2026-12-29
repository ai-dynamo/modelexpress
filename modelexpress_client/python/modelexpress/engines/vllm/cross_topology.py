# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-topology loading: routed experts GPU to GPU, every other tensor as raw checkpoint bytes.

An expert-parallel MoE layer keeps one row per local expert in each routed-expert
parameter, already in the kernel layout (the views vLLM's EPLB moves between ranks).
An expert's row is the same bytes whatever the tensor or expert parallel size, so a
target reads each of its experts from the source rank that holds it and skips their
loading and post-processing. Every other tensor is sharded or fused per layout, so the
target loads those through its own loader from raw checkpoint tensors. A model without
such layers serves its routed experts as raw checkpoint tensors too.

A source engine publishes one checkpoint-seed manifest of kind ``hybrid`` per
expert-parallel rank, which a plain checkpoint-seed client refuses:

* ``files``: one virtual file holding this rank's share of the non-expert checkpoint
  tensors in pinned host memory, which the seed client streams like any seed file;
* ``cross_topology``: the rank's routed-expert parameters, registered in GPU memory.

``generation`` is new each time a source starts publishing, so target ranks that saw
different publications refuse them together.

With node peers, the ranks of a target node split the non-expert tensors: each pulls
one share from the sources into its not yet loaded routed-expert parameters and reads
the others' shares over NVLink, so the sources serve each byte once per node instead
of once per rank.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Iterator, Sequence

import torch

from ...checkpoint_seed import (
    MANIFEST_PATH,
    MANIFEST_SCHEMA,
    STAGING_ALIGN,
    Chunk,
    TensorEntry,
    _read_into,
    checkpoint_files,
    checkpoint_fingerprint,
    checkpoint_revision,
    iterate_chunks,
    merge_manifests,
    plan_chunks,
    read_safetensors_header,
    read_timeout,
    serve_manifest,
    staging_chunk_bytes,
)
from ...cross_topology.gpu_reads import _read_batches

logger = logging.getLogger("modelexpress.engines.vllm.cross_topology")

SCHEMA = "mx.cross_topology.v1"
PEER_SCHEMA = "mx.cross_topology.node_share.v1"
HYBRID = "hybrid"
DRAM, VRAM = "DRAM", "VRAM"
# Largest GPU-to-GPU read per NIXL operation; each is waited for before the next is posted.
GPU_READ_LIMIT = 1 << 30
_ROUTED_EXPERT = re.compile(r"\.experts\.\d+\.")
_EXPERTS_MODULE = re.compile(r"(^|\.)experts$")
# Sources stay alive for the life of the worker process that published them.
_PUBLISHED: list["CrossTopologySource"] = []


def is_routed_expert(name: str) -> bool:
    return _ROUTED_EXPERT.search(name) is not None


def warn_if_old_nixl() -> None:
    """NIXL before 1.6.0 bundles a UCX whose CUDA IPC cache keeps remote GPU memory mapped until exit."""
    for dist in ("nixl", "nixl-cu13", "nixl-cu12"):
        try:
            installed = version(dist)
        except PackageNotFoundError:
            continue
        m = re.match(r"(\d+)\.(\d+)", installed)
        if m and (int(m[1]), int(m[2])) < (1, 6):
            logger.warning(
                "NIXL %s keeps each source's GPU memory mapped in this worker after the source frees it "
                "or exits; use NIXL 1.6.0 or later",
                installed,
            )
        return


# --------------------------------------------------------------------------- experts


@dataclass(frozen=True)
class ExpertParam:
    name: str
    view: torch.Tensor  # (local experts, row elements), contiguous
    row_shape: tuple[int, ...]

    @property
    def row_bytes(self) -> int:
        return self.view.shape[1] * self.view.element_size()


@dataclass(frozen=True)
class ExpertLayer:
    prefix: str
    num_experts: int
    start: int
    count: int
    params: tuple[ExpertParam, ...]
    kernel: dict | None = None  # see expert_kernel()


# Packages whose version decides how post-processed expert weights are laid out on the GPU.
EXPERT_FORMAT_PACKAGES = ("vllm", "sglang", "deep_gemm", "flashinfer-python")


def expert_format() -> dict:
    """Installed versions of the packages that decide the routed experts' kernel layout,
    and whether DeepGEMM scales are packed as UE8M0."""
    found: dict = {}
    for dist in EXPERT_FORMAT_PACKAGES:
        try:
            found[dist] = version(dist)
        except PackageNotFoundError:
            pass
    try:
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

        found["deep_gemm_e8m0"] = bool(is_deep_gemm_e8m0_used())
    except Exception:  # noqa: BLE001 - not vLLM, or a version without the switch
        pass
    return found


def check_expert_format(manifests: Sequence[dict], local: dict[str, str]) -> None:
    """Raw-byte expert copies need the sources to lay experts out exactly as this engine does."""
    if not any(m["cross_topology"]["experts"] for m in manifests):
        return
    for m in manifests:
        remote = m["cross_topology"].get("format")
        if remote != local:
            raise ValueError(f"source expert kernel packages {remote} differ from this engine's {local}")


_SCALE_FLAGS = ("weight_block_size", "block_quant")


def _weight_prep(cls: type) -> list[str]:
    """The functions that convert loaded weights to ``cls``'s kernel layout, by defining class."""
    return sorted(
        f"{n}={getattr(cls, n).__qualname__}"
        for n in dir(cls)
        if n == "process_weights_after_loading" or (n.startswith("prepare_") and n.endswith("_weights"))
    )


def expert_kernel(module: torch.nn.Module) -> dict:
    """What decides the bytes of a post-processed expert row besides package versions: the
    layer and quantization classes, the code that converts weights for the selected
    kernel backend, the scale block size, and the expert placement (EPLB is refused).

    Only state fixed when the layer is built: a source describes its layers after
    post-processing, a target before.
    """
    quant = getattr(module, "quant_method", None)
    kernel: dict = {
        "layer": type(module).__qualname__,
        "quant": type(quant).__qualname__ if quant is not None else "-",
        "expert_map": "identity",
    }
    if isinstance(experts := getattr(quant, "experts_cls", None), type):
        kernel["weight_prep"] = _weight_prep(experts)
    # Layers that own their kernel layout, such as DeepGEMM MegaMoE, name the routed precision.
    if (weight_format := getattr(module, "weight_format", None)) is not None:
        kernel["weight_format"] = str(getattr(weight_format, "name", weight_format))
    for flag in _SCALE_FLAGS:
        value = getattr(quant, flag, None)
        if isinstance(value, (bool, int, str)):
            kernel[flag] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, int) for v in value):
            kernel[flag] = list(value)
    return kernel


def expert_layers(model: torch.nn.Module) -> list[ExpertLayer]:
    """Every expert-parallel layer whose routed parameters hold one row per local expert."""
    layers = []
    for prefix, module in model.named_modules():
        get = getattr(module, "get_expert_weights", None)
        if not callable(get) or not all(
            hasattr(module, a) for a in ("experts_start_idx", "num_local_experts", "num_experts")
        ):
            continue
        params = [(n, p) for n, p in module.named_parameters(recurse=False) if not n.startswith("shared_")]
        views = list(get())
        if len(views) != len(params):
            raise ValueError(f"{prefix}: {len(views)} expert views for {len(params)} routed parameters")
        num_experts, count = int(module.num_experts), int(module.num_local_experts)
        if int(getattr(module, "num_logical_experts", num_experts)) != num_experts:
            raise ValueError(f"{prefix}: redundant (EPLB) experts are not supported")
        # EPLB may move logical experts between physical slots, so a row's position no longer names its expert.
        if getattr(getattr(module, "eplb_state", None), "logical_to_physical_map", None) is not None:
            raise ValueError(f"{prefix}: EPLB is not supported")
        for (name, _), view in zip(params, views):
            if view.dim() != 2 or view.shape[0] != count or not view.is_contiguous():
                raise ValueError(f"{prefix}.{name}: expert view {tuple(view.shape)} is not one row per expert")
        layers.append(
            ExpertLayer(
                prefix,
                num_experts,
                int(module.experts_start_idx),
                count,
                tuple(ExpertParam(n, v, tuple(p.shape[1:])) for (n, p), v in zip(params, views)),
                expert_kernel(module),
            )
        )
    covered = {layer.prefix for layer in layers}
    outside = [
        name
        for name, _ in model.named_parameters()
        if (owner := name.rpartition(".")[0]) not in covered
        and (is_routed_expert(name) or _EXPERTS_MODULE.search(owner))
    ]
    if layers and outside:
        # The sources drop every routed expert from the checkpoint bytes once any layer pulls them GPU to GPU,
        # so nothing would load these.
        logger.warning(
            "Routed experts outside the expert-parallel layers (%s); serving every expert as checkpoint bytes",
            outside[0],
        )
        return []
    return layers


def post_all(manager, batches: Sequence[tuple[str, list, dict]], timeout: float) -> list:
    """Post one READ batch per ``(agent, ranges, kwargs)``. When a post fails, waits for the
    batches already in flight before raising, so none lands in memory freed while unwinding."""
    posted, start = [], time.perf_counter()
    try:
        for agent, ranges, kwargs in batches:
            posted.append(manager.post_read_batch(agent, ranges, **kwargs))
    except BaseException:
        try:
            manager.await_read_batches(posted, timeout_seconds=read_timeout(start, timeout))
        except Exception:  # noqa: BLE001 - the failed post is the error to report
            logger.warning("A read posted before the failure also failed", exc_info=True)
        raise
    return posted


def read_capped(manager, by_agent: dict[str, list], kwargs: dict, timeout: float) -> tuple[int, int]:
    """Read every agent's ranges in operations of at most GPU_READ_LIMIT bytes: one per
    agent at a time, each round waited for before the next is posted."""
    batches = [
        [(agent, batch, kwargs) for batch in _read_batches([r for r in ranges if r[2]], GPU_READ_LIMIT)]
        for agent, ranges in by_agent.items()
    ]
    moved = count = 0
    for round_ in itertools.zip_longest(*batches):
        start = time.perf_counter()
        posted = post_all(manager, [b for b in round_ if b is not None], timeout)
        n, c, _ = manager.await_read_batches(posted, timeout_seconds=read_timeout(start, timeout))
        moved, count = moved + n, count + c
    return moved, count


def describe_expert_layers(layers: Sequence[ExpertLayer]) -> list[dict]:
    return [
        {
            "prefix": layer.prefix,
            "kernel": layer.kernel,
            "num_experts": layer.num_experts,
            "start": layer.start,
            "count": layer.count,
            "params": [
                {
                    "name": p.name,
                    "addr": p.view.data_ptr(),
                    "row_bytes": p.row_bytes,
                    "row_shape": list(p.row_shape),
                    "dtype": str(p.view.dtype),
                }
                for p in layer.params
            ],
        }
        for layer in layers
    ]


@dataclass(frozen=True)
class ExpertRead:
    agent: str
    remote_addr: int
    local_addr: int
    nbytes: int
    remote_device: int


def check_sources(manifests: Sequence[dict]) -> int:
    """The sources are the ranks 0..world-1 of one engine, each once; returns world."""
    infos = [m.get("cross_topology") for m in manifests]
    if not infos or any(not i or i.get("schema") != SCHEMA or m.get("kind") != HYBRID for m, i in zip(manifests, infos)):
        raise ValueError("not a cross-topology source manifest")
    if any(not m.get("generation") for m in manifests):
        raise ValueError("a source names no publication generation")
    world = infos[0]["world"]
    if any(i["world"] != world for i in infos) or sorted(i["rank"] for i in infos) != list(range(world)):
        raise ValueError(f"sources must be ranks 0..{world - 1} of one engine, each once")
    if len({m["fingerprint"] for m in manifests}) != 1:
        raise ValueError("sources serve different checkpoints")
    return world


def publication(manifests: Sequence[dict]) -> tuple[tuple[int, str], ...]:
    """Which start of each source rank the manifests describe; target ranks must agree on it."""
    return tuple(sorted((m["cross_topology"]["rank"], m["generation"]) for m in manifests))


def gpu_expert_layers(model: torch.nn.Module, manifests: Sequence[dict]) -> list[ExpertLayer]:
    """The local layers to fill GPU to GPU: none when the sources serve every routed expert as checkpoint bytes."""
    if not any(m["cross_topology"]["experts"] for m in manifests):
        return []
    return expert_layers(model)


def plan_expert_reads(local: Sequence[ExpertLayer], manifests: Sequence[dict]) -> list[ExpertRead]:
    """For each local expert row, one read from the source rank that holds it.

    Rows of consecutive experts on one source rank are one read per parameter.
    """
    held: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for m in manifests:
        for layer in m["cross_topology"]["experts"]:
            held[layer["prefix"]].append((m, layer))
    # The sources do not serve these experts as checkpoint bytes, so nothing else would load them.
    if missing := sorted(held.keys() - {layer.prefix for layer in local}):
        raise ValueError(f"target has no expert-parallel layer for source layers {missing[:3]}")
    reads = []
    for layer in local:
        sources = sorted(held.get(layer.prefix, []), key=lambda ms: ms[1]["start"])
        if not sources:
            raise ValueError(f"no source serves {layer.prefix}")
        end = 0
        for _, s in sources:
            if s.get("kernel") != layer.kernel:
                raise ValueError(f"{layer.prefix}: source expert kernel {s.get('kernel')} differs from {layer.kernel}")
            if s["num_experts"] != layer.num_experts:
                raise ValueError(f"{layer.prefix}: source has {s['num_experts']} experts, target {layer.num_experts}")
            if s["start"] != end:
                raise ValueError(f"{layer.prefix}: sources leave a gap or overlap at expert {end}")
            end = s["start"] + s["count"]
        if end != layer.num_experts:
            raise ValueError(f"{layer.prefix}: sources hold experts 0..{end - 1} of {layer.num_experts}")
        lo_need, hi_need = layer.start, layer.start + layer.count
        for m, s in sources:
            lo, hi = max(lo_need, s["start"]), min(hi_need, s["start"] + s["count"])
            if lo >= hi:
                continue
            remote = {p["name"]: p for p in s["params"]}
            if set(remote) != {p.name for p in layer.params}:
                raise ValueError(f"{layer.prefix}: source parameters {sorted(remote)} differ from the target's")
            for p in layer.params:
                r = remote[p.name]
                if (r["row_bytes"], tuple(r["row_shape"]), r["dtype"]) != (p.row_bytes, p.row_shape, str(p.view.dtype)):
                    raise ValueError(f"{layer.prefix}.{p.name}: source expert layout differs from the target's")
                reads.append(
                    ExpertRead(
                        m["agent"],
                        r["addr"] + (lo - s["start"]) * p.row_bytes,
                        p.view.data_ptr() + (lo - layer.start) * p.row_bytes,
                        (hi - lo) * p.row_bytes,
                        m["cross_topology"]["device_id"],
                    )
                )
    return reads


def pull_experts(
    model: torch.nn.Module,
    manifests: Sequence[dict],
    manager,
    agents: dict[str, str],
    timeout: float = 600,
) -> dict:
    """Read every local routed-expert row from the sources' GPUs into the model.

    ``agents`` maps each source manifest's agent to the name ``manager`` added it under.
    """
    layers = gpu_expert_layers(model, manifests)
    if not layers:
        return {"layers": 0}
    reads = plan_expert_reads(layers, manifests)
    t0 = time.perf_counter()
    manager.register_additional_tensors(
        {f"xtopo.experts.{layer.prefix}.{p.name}": p.view for layer in layers for p in layer.params}
    )
    t1 = time.perf_counter()
    by_agent: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for r in reads:
        by_agent[agents[r.agent]].append((r.remote_addr, r.local_addr, r.nbytes, r.remote_device))
    moved, count = read_capped(manager, by_agent, {"mem_type": VRAM}, timeout)
    return {
        "bytes": moved,
        "reads": count,
        "sources": len(by_agent),
        "layers": len(layers),
        "register_seconds": t1 - t0,
        "seconds": time.perf_counter() - t1,
    }


# --------------------------------------------------------------------------- non-expert tensors


@dataclass(frozen=True)
class DenseTensor:
    path: Path
    file_offset: int  # absolute offset of the tensor's bytes in the file
    entry: TensorEntry


def dense_tensors(files: Sequence[Path], skip_routed: bool = True) -> list[DenseTensor]:
    """The checkpoint's tensors in file order, without the routed experts when ``skip_routed``."""
    out = []
    for path in files:
        header = read_safetensors_header(path)
        out += [
            DenseTensor(path, header.data_offset + t.start, t)
            for t in header.tensors
            if not (skip_routed and is_routed_expert(t.name))
        ]
    return out


def partition(tensors: Sequence[DenseTensor], parts: int) -> list[list[DenseTensor]]:
    """Consecutive runs of ``tensors`` with about equal bytes each; every rank computes the same split."""
    total = sum(t.entry.nbytes for t in tensors) or 1
    out: list[list[DenseTensor]] = [[] for _ in range(parts)]
    done = 0
    for t in tensors:
        out[min(parts - 1, done * parts // total)].append(t)
        done += t.entry.nbytes
    return out


def pack(tensors: Sequence[DenseTensor]) -> tuple[list[tuple[DenseTensor, int]], int]:
    """Offsets of the tensors in one buffer, each aligned like a staging buffer."""
    placed, used = [], 0
    for t in tensors:
        offset = -(-used // STAGING_ALIGN) * STAGING_ALIGN
        placed.append((t, offset))
        used = offset + t.entry.nbytes
    return placed, used


def read_dense(placed: Sequence[tuple[DenseTensor, int]], buffer: torch.Tensor, threads: int = 16) -> None:
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda to: _read_into(to[0].path, to[0].file_offset, buffer[to[1] : to[1] + to[0].entry.nbytes]), placed))


def dense_file(rank: int, placed: Sequence[tuple[DenseTensor, int]], addr: int, used: int) -> dict:
    """This rank's share as one checkpoint-seed manifest file."""
    return {
        "name": f"cross-topology-rank{rank}",
        "addr": addr,
        "data_bytes": used,
        "tensors": [[t.entry.name, t.entry.dtype, list(t.entry.shape), off, off + t.entry.nbytes] for t, off in placed],
    }


# --------------------------------------------------------------------------- target dense stream


def node_place() -> tuple[int, int]:
    """This process's GPU index on its node and the node's GPU count.

    vLLM may narrow CUDA_VISIBLE_DEVICES to one GPU per data-parallel engine, so the
    index comes from that list and the count from NVML.
    """
    current = torch.cuda.current_device()
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if visible and not all(v.isdigit() for v in visible):
        raise ValueError("node sharing needs CUDA_VISIBLE_DEVICES to list GPU indices")
    index = int(visible[current]) if visible else current
    try:
        import pynvml

        pynvml.nvmlInit()
        size = pynvml.nvmlDeviceGetCount()
    except Exception:
        size = torch.cuda.device_count()
    if not 0 <= index < size:
        raise ValueError(f"GPU index {index} outside the node's {size} GPUs")
    return index, size


def chunk_extent(chunk: Chunk) -> int:
    return max(off + t.nbytes for t, off in chunk.tensors)


@dataclass(frozen=True)
class DensePlan:
    """Every served tensor in chunks. A shared chunk has an owner among the node ranks
    and a place ``(region, offset)`` in that rank's regions; any other chunk is read
    from the sources by every rank."""

    chunks: tuple[Chunk, ...]
    owners: tuple[int | None, ...]
    places: tuple[tuple[int, int] | None, ...]
    share_bytes: tuple[int, ...]
    digest: str


def plan_dense(
    files,
    chunk_bytes: int,
    node_size: int,
    selected: Callable[[str], bool] | None = None,
    region_sizes: Sequence[int] = (),
) -> DensePlan:
    """Split the chunks across ``node_size`` ranks whose regions have ``region_sizes``.

    Node ranks may select different tensors, so a shared plan covers all of them, in
    chunks no larger than the largest region or GPU_READ_LIMIT. A larger chunk, a host
    chunk, or one that fits no region of its owner, stays with the sources.
    """
    shared = node_size > 1 and bool(region_sizes)
    # Peers read shared chunks GPU to GPU, one operation each.
    cap = min(max(region_sizes), GPU_READ_LIMIT) if shared else 0
    chunks = plan_chunks(files, min(chunk_bytes, cap) if shared else chunk_bytes, None if shared else selected)
    owners: list[int | None] = [None] * len(chunks)
    places: list[tuple[int, int] | None] = [None] * len(chunks)
    used = [[0] * len(region_sizes) for _ in range(node_size if shared else 0)]
    if shared:
        sizes = [chunk_extent(c) for c in chunks]
        # A host chunk is read into host memory, which no peer region serves.
        fits = [n <= cap and not c.host for n, c in zip(sizes, chunks)]
        total = sum(n for n, ok in zip(sizes, fits) if ok) or 1
        done = 0
        for i, (n, ok) in enumerate(zip(sizes, fits)):
            if not ok:
                continue
            k = min(node_size - 1, done * node_size // total)
            done += n
            for r, cap in enumerate(region_sizes):
                off = -(-used[k][r] // STAGING_ALIGN) * STAGING_ALIGN
                if off + n <= cap:
                    owners[i], places[i] = k, (r, off)
                    used[k][r] = off + n
                    break
    layout = [[c.file.entry.name, c.file.agent, c.file.addr, [list(r) for r in c.runs]] for c in chunks]
    digest = hashlib.sha256(json.dumps([layout, owners, places, list(region_sizes)]).encode()).hexdigest()
    share = tuple(
        sum(chunk_extent(c) for c, o in zip(chunks, owners) if o == k) for k in range(len(used))
    )
    return DensePlan(tuple(chunks), tuple(owners), tuple(places), share, digest)


class _StateServer:
    """Serve a JSON state that the owner updates in place."""

    def __init__(self, port: int, host: str, state: dict):
        self.state = state
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != MANIFEST_PATH:
                    self.send_error(404)
                    return
                payload = json.dumps(server.state).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def announce_failure(peer_port: int, host: str = "127.0.0.1") -> _StateServer | None:
    """Serve a failed node-share state so node peers stop waiting for a rank that never shares."""
    try:
        index, _ = node_place()
        return _StateServer(peer_port + index, host, {"schema": PEER_SCHEMA, "index": index, "failed": True, "done": True})
    except Exception as e:
        logger.warning("cannot tell node peers that this rank failed: %s", e)
        return None


def _peer_states(
    urls: Sequence[str],
    ready: Callable[[dict | None], bool],
    timeout: float,
    started: bool = False,
) -> list[dict | None]:
    """Poll each peer until ``ready`` accepts its state.

    Once peers have ``started`` serving, a refused connection means the peer stopped
    and its state is None; before that it means the peer is not up yet.
    """
    deadline = time.monotonic() + timeout
    states: list[dict | None] = [None] * len(urls)
    pending = set(range(len(urls)))
    while pending:
        for i in sorted(pending):
            try:
                with urllib.request.urlopen(urls[i] + MANIFEST_PATH, timeout=5) as response:
                    states[i] = json.loads(response.read())
            except (urllib.error.URLError, ConnectionError) as exc:
                refused = isinstance(getattr(exc, "reason", exc), ConnectionRefusedError)
                if not (started and refused):
                    continue
                states[i] = None
            except OSError:
                continue
            if ready(states[i]):
                pending.discard(i)
        if pending:
            if time.monotonic() > deadline:
                raise TimeoutError(f"node peers {sorted(pending)} not ready after {timeout:.0f} s")
            time.sleep(0.05)
    return states


class DenseStream:
    """Stream the sources' non-expert tensors into the loader in checkpoint order.

    Without node peers every chunk is read straight from a source's host memory. With
    them, each node rank first pulls the chunks it owns into ``regions``, GPU memory it
    does not need until every peer has read them, then reads the other ranks' chunks
    from their regions. The cross-topology loader passes the routed-expert parameters,
    which are read last: nothing is allocated or freed for sharing, so no peer's
    mapping of it can pin freed memory. ``release`` returns once every node peer has
    finished reading; ``close`` drops the staging buffers, which stay registered with
    ``manager`` until it shuts down.
    """

    def __init__(
        self,
        manifests: Sequence[dict],
        manager,
        agents: dict[str, str],
        device: torch.device,
        device_id: int,
        staging_bytes: int,
        expected_fingerprint: str | None = None,
        select: Callable[[list[str]], set[str] | None] | None = None,
        expected_revision: str | None = None,
        node: tuple[int, int] = (0, 1),
        peer_port: int = 0,
        regions: Sequence[torch.Tensor] = (),
        peer_host: str = "127.0.0.1",
        timeout: float = 600,
    ):
        self.manager, self.agents, self.device, self.device_id = manager, agents, device, device_id
        # The sources together serve every tensor (check_sources), but none lists the checkpoint's files.
        self.files = merge_manifests(manifests, expected_fingerprint, expected_revision, complete=False)
        names = [t.name for f in self.files for t in f.entry.tensors]
        keep = select(names) if select is not None else None
        self.wanted = (lambda _: True) if keep is None else keep.__contains__
        self.index, size = node if peer_port and regions else (0, 1)
        # A shared plan stages every tensor, selected by this rank or not.
        self.chunk_bytes = staging_chunk_bytes(self.files, staging_bytes, None if size > 1 else self.wanted)
        if any(r.dtype != torch.uint8 or r.dim() != 1 or r.data_ptr() % STAGING_ALIGN for r in regions):
            raise ValueError(f"node share regions must be flat uint8 views aligned to {STAGING_ALIGN} bytes")
        self.regions = list(regions) if size > 1 else []
        self.plan = plan_dense(self.files, self.chunk_bytes, size, self.wanted, [r.numel() for r in self.regions])
        self.peer_urls = [f"http://{peer_host}:{peer_port + i}" for i in range(size)] if size > 1 else []
        self.peer_host, self.peer_port, self.timeout = peer_host, peer_port, timeout
        self.staging: list[torch.Tensor] = []
        self.server: _StateServer | None = None
        self.stats: dict = {}
        self._sync = torch.cuda.synchronize if device.type == "cuda" else (lambda *a: None)

    def _pull_share(self) -> None:
        t0 = time.perf_counter()
        self.manager.register_additional_tensors({f"xtopo.region.{i}": r for i, r in enumerate(self.regions)})
        addrs = [r.data_ptr() for r in self.regions]
        t_reg = time.perf_counter()
        by_agent: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        for chunk, owner, place in zip(self.plan.chunks, self.plan.owners, self.plan.places):
            if owner == self.index:
                base = addrs[place[0]] + place[1]
                for lo, hi, off in chunk.runs:
                    by_agent[chunk.file.agent].append((chunk.file.addr + lo, base + off, hi - lo, 0))
        start = time.perf_counter()
        posted = post_all(
            self.manager,
            [(self.agents[a], r, {"mem_type": DRAM, "local_mem_type": VRAM}) for a, r in by_agent.items()],
            self.timeout,
        )
        moved, _, _ = self.manager.await_read_batches(posted, timeout_seconds=read_timeout(start, self.timeout))
        t1 = time.perf_counter()
        state = {
            "schema": PEER_SCHEMA,
            "plan": self.plan.digest,
            "index": self.index,
            "agent": self.manager.agent_name,
            "metadata": base64.b64encode(self.manager.refresh_agent_metadata()).decode(),
            "device_id": self.device_id,
            "regions": addrs,
            "done": False,
        }
        self.server = _StateServer(self.peer_port + self.index, self.peer_host, state)
        states = _peer_states(self.peer_urls, lambda s: s is not None, self.timeout)
        for i, s in enumerate(states):
            if s.get("failed"):
                raise RuntimeError(f"node peer {i} failed to load")
            if s.get("schema") != PEER_SCHEMA or s.get("plan") != self.plan.digest or s.get("index") != i:
                raise ValueError(f"node peer {i} serves a different dense plan")
        self.peers = [
            None
            if i == self.index
            else (self.manager.add_remote_agent(base64.b64decode(s["metadata"])), s["regions"], s["device_id"])
            for i, s in enumerate(states)
        ]
        self.stats.update(
            share_bytes=moved,
            region_register_seconds=t_reg - t0,
            share_seconds=t1 - t_reg,
            peer_wait_seconds=time.perf_counter() - t1,
        )

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        staging = [torch.empty(self.chunk_bytes + STAGING_ALIGN, dtype=torch.uint8, device=self.device) for _ in range(2)]
        self.manager.register_tensors({f"xtopo.staging.{i}": s for i, s in enumerate(staging)})
        self.staging = staging
        if self.peer_urls:
            self._pull_share()
        where = {id(c): (o, p) for c, o, p in zip(self.plan.chunks, self.plan.owners, self.plan.places)}
        spent = {"wait": 0.0, "consumer": 0.0}
        moved = {"source": 0, "peer": 0, "local": 0, "host": 0}
        host_registered: dict[int, object] = {}
        t0 = time.perf_counter()
        # Host chunks always come from the sources (no peer region holds one), so a rank skips those it does not load.
        chunks = [c for c in self.plan.chunks if not c.host or any(self.wanted(t.name) for t, _ in c.tensors)]
        host_names = {t.name for c in chunks if c.host for t, _ in c.tensors}

        def post_read(chunk: Chunk, buffer: torch.Tensor):
            owner, place = where[id(chunk)]
            start = time.perf_counter()
            if owner is None:
                moved["source"] += chunk.nbytes
                if chunk.host:
                    moved["host"] += chunk.nbytes
                    host_registered[id(chunk)] = self.manager.register_dram_buffer(buffer)
                ranges = [(chunk.file.addr + lo, buffer.data_ptr() + off, hi - lo, 0) for lo, hi, off in chunk.runs]
                return start, self.manager.post_read_batch(
                    self.agents[chunk.file.agent], ranges, mem_type=DRAM, local_mem_type=DRAM if chunk.host else VRAM
                )
            n = chunk_extent(chunk)
            region, off = place
            if owner == self.index:
                moved["local"] += n
                buffer[:n].copy_(self.regions[region][off : off + n])
                return None
            moved["peer"] += n
            agent, addrs, device = self.peers[owner]
            return start, self.manager.post_read_batch(
                agent, [(addrs[region] + off, buffer.data_ptr(), n, device)], mem_type=VRAM
            )

        def wait(posted) -> None:
            if posted is not None:
                t = time.perf_counter()
                start, handle = posted
                self.manager.await_read_batches([handle], timeout_seconds=read_timeout(start, self.timeout))
                spent["wait"] += time.perf_counter() - t

        def release(chunk: Chunk, buffer: torch.Tensor) -> None:
            self.manager.deregister_memory(host_registered.pop(id(chunk), None))

        sent = 0
        for name, view in iterate_chunks(chunks, staging, post_read, wait, lambda v: v, self._sync, release):
            if not self.wanted(name):
                continue
            # A host chunk's buffer is its own and never reused; staging is.
            tensor = view if name in host_names else view.clone()
            del view
            t = time.perf_counter()
            yield name, tensor
            del tensor
            spent["consumer"] += time.perf_counter() - t
            sent += 1
        self._sync()
        self.stats.update(
            bytes=moved["source"] + moved["peer"] + moved["local"],
            source_bytes=moved["source"],
            host_bytes=moved["host"],
            peer_bytes=moved["peer"],
            local_bytes=moved["local"],
            tensors=sent,
            chunks=len(chunks),
            seconds=time.perf_counter() - t0,
            wait_seconds=spent["wait"],
            consumer_seconds=spent["consumer"],
        )

    def release(self) -> None:
        """Return once every node peer has read what it needs from this rank's regions."""
        if self.server is not None:
            t = time.perf_counter()
            self.server.state = {**self.server.state, "done": True}
            _peer_states(self.peer_urls, lambda s: s is None or s.get("done") is True, self.timeout, started=True)
            self.stats["release_wait_seconds"] = time.perf_counter() - t
        if self.server is not None:
            self.server.close()
            self.server = None

    def fail(self) -> None:
        """Tell node peers this rank stopped loading, without waiting for them."""
        if not self.peer_urls:
            return
        state = {"schema": PEER_SCHEMA, "index": self.index, "failed": True, "done": True}
        if self.server is not None:
            self.server.state = state
            return
        try:
            self.server = _StateServer(self.peer_port + self.index, self.peer_host, state)
        except OSError as e:
            logger.warning("cannot tell node peers that this rank failed: %s", e)

    def abort(self) -> None:
        """Stop serving peers without waiting; only safe once no peer reads this rank's regions."""
        if self.server is not None:
            self.server.close()
            self.server = None
        self.staging = []

    def close(self) -> None:
        self.staging = []


# --------------------------------------------------------------------------- source


class CrossTopologySource:
    """Publish one engine rank's routed experts (GPU) and share of the other tensors (host).

    Without ``gpu_experts`` every tensor, the routed experts included, is served from
    host memory, for engines that may move or free their weights while serving.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        model_path: Path,
        rank: int,
        world: int,
        device_id: int,
        revision: str | None = None,
        gpu_experts: bool = True,
    ):
        self.model, self.model_path = model, model_path
        self.rank, self.world, self.device_id = rank, world, device_id
        self.revision, self.gpu_experts = revision, gpu_experts
        self.manager = None
        self.buffer: torch.Tensor | None = None
        self.server = None

    def start(self, port: int, host: str = "0.0.0.0", read_threads: int = 16) -> dict:
        import json

        from ...nixl_transfer import NixlTransferManager

        t0 = time.perf_counter()
        files = checkpoint_files(self.model_path)
        layers = expert_layers(self.model) if self.gpu_experts else []
        tensors = dense_tensors(files, skip_routed=False)
        if layers and not any(is_routed_expert(t.entry.name) for t in tensors):
            # Fused expert names would be served as dense tensors and loaded over the expert parameters.
            logger.warning("No checkpoint tensor is named per routed expert; serving the experts as checkpoint bytes")
            layers = []
        if layers:
            tensors = [t for t in tensors if not is_routed_expert(t.entry.name)]
        placed, used = pack(partition(tensors, self.world)[self.rank])
        self.buffer = torch.empty(max(used, 1), dtype=torch.uint8, pin_memory=True)
        read_dense(placed, self.buffer, read_threads)
        t1 = time.perf_counter()
        self.manager = NixlTransferManager(f"mx-xtopo-source-{uuid.uuid4().hex[:8]}", self.device_id)
        self.manager.initialize()
        self.manager.register_dram_buffer(self.buffer)
        self.manager.register_tensors(
            {f"{layer.prefix}.{p.name}": p.view for layer in layers for p in layer.params},
            force_per_tensor=True,
        )
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "kind": HYBRID,
            "generation": uuid.uuid4().hex,
            "fingerprint": checkpoint_fingerprint(files),
            "revision": self.revision,
            "agent": self.manager.agent_name,
            "metadata": base64.b64encode(self.manager.refresh_agent_metadata()).decode(),
            "files": [dense_file(self.rank, placed, self.buffer.data_ptr(), used)] if placed else [],
            "cross_topology": {
                "schema": SCHEMA,
                "rank": self.rank,
                "world": self.world,
                "device_id": self.device_id,
                "format": expert_format(),
                "experts": describe_expert_layers(layers),
            },
        }
        self.server = serve_manifest(json.dumps(manifest).encode(), port, host)
        stats = {
            "dense_tensors": len(placed),
            "dense_bytes": used,
            "dense_read_seconds": t1 - t0,
            "expert_layers": len(layers),
            "expert_bytes": sum(p.view.numel() * p.view.element_size() for layer in layers for p in layer.params),
            "seconds": time.perf_counter() - t0,
        }
        logger.info("CROSS_TOPOLOGY_SOURCE rank=%d/%d port=%d %s", self.rank, self.world, port, stats)
        return stats


def unsafe_to_share(vllm_config) -> list[str]:
    """Engine features that may move or free weights while targets read them."""
    model, parallel = getattr(vllm_config, "model_config", None), getattr(vllm_config, "parallel_config", None)
    offload = getattr(vllm_config, "offload_config", None)
    found = []
    if getattr(model, "enable_sleep_mode", False):
        found.append("sleep mode")
    if getattr(parallel, "enable_eplb", False):
        found.append("EPLB")
    if (
        getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
        or getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)
        or getattr(getattr(vllm_config, "cache_config", None), "cpu_offload_gb", 0)
    ):
        found.append("weight offloading")
    return found


def publish_vllm_source(model: torch.nn.Module, model_path: str, port_base: int, vllm_config=None) -> dict:
    """Serve this vLLM worker's rank on ``port_base + expert-parallel rank``.

    ``vllm_config`` is the worker's; by default the current one. The routed experts are
    served from GPU memory only when no engine feature may move or free them; the
    engine must not reload or update its weights while it serves.
    """
    from vllm.distributed import get_ep_group

    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        except ImportError:
            pass
    unsafe = ["unknown engine configuration"] if vllm_config is None else unsafe_to_share(vllm_config)
    if unsafe:
        logger.warning("Serving routed experts from host memory: %s may move GPU weights", ", ".join(unsafe))
    engine_revision = getattr(getattr(vllm_config, "model_config", None), "revision", None)
    group = get_ep_group()
    source = CrossTopologySource(
        model,
        Path(model_path),
        group.rank_in_group,
        group.world_size,
        torch.cuda.current_device(),
        revision=checkpoint_revision(Path(model_path), engine_revision),
        gpu_experts=not unsafe,
    )
    port = port_base + group.rank_in_group
    stats = source.start(port)
    _PUBLISHED.append(source)
    return {"rank": group.rank_in_group, "world": group.world_size, "port": port, **stats}
