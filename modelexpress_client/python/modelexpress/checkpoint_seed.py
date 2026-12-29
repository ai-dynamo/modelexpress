# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint seed: serve a checkpoint's raw safetensors bytes to any topology.

A seed process reads the checkpoint's safetensors files into host memory once,
registers them with NIXL and publishes a manifest of every tensor's file, byte
range, dtype and shape. A worker of any tensor, expert or pipeline layout then
streams the tensors over RDMA and hands them to the engine's own loader, which
does the sharding, fusion and quantization post-processing exactly as it does
for files read from disk. Nothing here depends on the model architecture.

Run a seed (one per node; ``--shard i/n`` splits the files across nodes)::

    python -m modelexpress.checkpoint_seed --model-path /models/X --port 19500

and point workers at it with ``MX_CHECKPOINT_SEED_URLS=http://HOST:19500``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import struct
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import torch

from . import envs
from .model_snapshot import is_snapshot_commit_directory

logger = logging.getLogger("modelexpress.checkpoint_seed")

MANIFEST_SCHEMA = "mx.checkpoint_seed.v1"
# A seed serves every tensor of the checkpoint as file bytes; other producers may serve a subset.
RAW_COMPLETE = "raw_complete"
MANIFEST_PATH = "/manifest"
# Manifests list every checkpoint tensor; MoE checkpoints have hundreds of thousands.
MAX_MANIFEST_BYTES = 1 << 30
READ_CHUNK_BYTES = 64 << 20
DEFAULT_STAGING_BYTES = 4 << 30
READ_TIMEOUT_SECONDS = 300.0
STAGING_ALIGN = 256
# A tensor above this size reads into its own host buffer instead of GPU staging, as a disk loader hands it over:
# two staging buffers of such a size (DeepSeek-V4's engram tables are about 91 GiB) would not fit beside the model.
HOST_TENSOR_BYTES = 16 << 30

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
for _name, _attr in (
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
    ("F8_E8M0", "float8_e8m0fnu"),
    ("U16", "uint16"),
    ("U32", "uint32"),
    ("U64", "uint64"),
):
    if hasattr(torch, _attr):
        _SAFETENSORS_DTYPES[_name] = getattr(torch, _attr)


def torch_dtype(name: str) -> torch.dtype:
    try:
        return _SAFETENSORS_DTYPES[name]
    except KeyError:
        raise ValueError(f"unsupported safetensors dtype {name!r}") from None


# --------------------------------------------------------------------------- files


@dataclass(frozen=True)
class TensorEntry:
    """One tensor of a safetensors file, as a byte range of the file's data region."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class FileEntry:
    """One safetensors file: where its data region starts and what it holds."""

    name: str
    data_offset: int
    data_bytes: int
    tensors: tuple[TensorEntry, ...]


def read_header_bytes(path: Path) -> bytes:
    """A safetensors file's JSON header, unparsed."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = f.read(length)
    if len(header) != length:
        raise ValueError(f"truncated safetensors header in {path}")
    return header


def read_safetensors_header(path: Path) -> FileEntry:
    """Parse a safetensors header without reading the tensor data."""
    header = read_header_bytes(path)
    meta = json.loads(header)
    tensors = []
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        start, end = (int(x) for x in info["data_offsets"])
        torch_dtype(info["dtype"])
        tensors.append(TensorEntry(name, info["dtype"], tuple(int(d) for d in info["shape"]), start, end))
    tensors.sort(key=lambda t: t.start)
    data_bytes = max((t.end for t in tensors), default=0)
    return FileEntry(path.name, 8 + len(header), data_bytes, tuple(tensors))


def checkpoint_files(model_path: Path) -> list[Path]:
    """The weight files an engine loads: the index's files, else every *.safetensors."""
    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [model_path / n for n in names]
    files = sorted(model_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {model_path}")
    return files


def checkpoint_revision(model_path: Path | None, engine_revision: str | None = None) -> str | None:
    """The checkpoint's immutable version: ``MX_MODEL_REVISION``, else the commit of a
    Hugging Face snapshot directory, else ``engine_revision`` when it is a commit hash
    (a branch or tag can move), else None."""
    if envs.MX_MODEL_REVISION:
        return envs.MX_MODEL_REVISION
    if model_path is not None:
        path = Path(model_path)
        if path.parent.name == "snapshots" and is_snapshot_commit_directory(path.name):
            return path.name
    if engine_revision and is_snapshot_commit_directory(engine_revision):
        return engine_revision
    return None


def check_revision(served: str | None, expected: str | None) -> None:
    """Refuse a seed whose revision differs from the worker's, or that names none
    when the worker knows its own. Headers alone cannot tell two fine-tunes apart."""
    if expected is not None and served != expected:
        raise ValueError(f"checkpoint seeds serve revision {served!r}, this worker loads {expected!r}")


def checkpoint_fingerprint(paths: Iterable[Path]) -> str:
    """Digest of every file's name and header: tensor names, dtypes, shapes, offsets.

    It proves the checkpoint's structure only; the revision identifies its contents.
    Hashes the raw header bytes: parsing a header with hundreds of thousands of
    tensors costs seconds per worker and the digest does not need it.
    """
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda p: p.name):
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(hashlib.sha256(read_header_bytes(p)).digest())
    return h.hexdigest()


def shard_files(files: Sequence[Path], index: int, count: int) -> list[Path]:
    """Files for seed ``index`` of ``count``: greedy by size so seeds hold similar bytes."""
    if not 0 <= index < count:
        raise ValueError(f"shard index {index} out of range for {count} shards")
    loads = [0] * count
    owned: list[list[Path]] = [[] for _ in range(count)]
    for path in sorted(files, key=lambda p: (-p.stat().st_size, p.name)):
        i = loads.index(min(loads))
        owned[i].append(path)
        loads[i] += path.stat().st_size
    return sorted(owned[index])


# --------------------------------------------------------------------------- seed


def _read_into(path: Path, offset: int, buffer: torch.Tensor) -> None:
    view = memoryview(buffer.numpy())
    with open(path, "rb", buffering=0) as f:
        f.seek(offset)
        done = 0
        while done < len(view):
            n = f.readinto(view[done : done + READ_CHUNK_BYTES])
            if not n:
                raise IOError(f"unexpected end of {path} at byte {offset + done}")
            done += n
        # The seed holds the bytes now; a page-cache copy would double the host memory used.
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class CheckpointSeed:
    """Hold a set of safetensors files in host memory and serve them over NIXL."""

    def __init__(self, model_path: Path, files: Sequence[Path], device_id: int = 0, read_threads: int = 16):
        self.model_path = model_path
        self.paths = list(files)
        self.device_id = device_id
        self.read_threads = read_threads
        self.entries: list[FileEntry] = []
        self.buffers: dict[str, torch.Tensor] = {}
        self.manager = None
        self._registrations: list = []

    def load(self) -> float:
        start = time.perf_counter()
        self.entries = [read_safetensors_header(p) for p in self.paths]
        for p, e in zip(self.paths, self.entries):
            self.buffers[e.name] = torch.empty(e.data_bytes, dtype=torch.uint8)
        with ThreadPoolExecutor(self.read_threads) as pool:
            list(pool.map(lambda pe: _read_into(pe[0], pe[1].data_offset, self.buffers[pe[1].name]),
                          zip(self.paths, self.entries)))
        return time.perf_counter() - start

    def register(self) -> None:
        from .nixl_transfer import NixlTransferManager

        self.manager = NixlTransferManager(f"mx-seed-{uuid.uuid4().hex[:8]}", self.device_id)
        self.manager.initialize()
        for buffer in self.buffers.values():
            if buffer.numel():
                self._registrations.append(self.manager.register_dram_buffer(buffer))

    def manifest(self, fingerprint: str, checkpoint_files: Sequence[str], revision: str | None = None) -> dict:
        """``checkpoint_files`` names every file of the checkpoint, so a worker can tell when a seed is missing."""
        return {
            "schema": MANIFEST_SCHEMA,
            "kind": RAW_COMPLETE,
            "fingerprint": fingerprint,
            "revision": revision,
            "checkpoint_files": sorted(checkpoint_files),
            "agent": self.manager.agent_name,
            "metadata": base64.b64encode(self.manager.nixl_metadata).decode(),
            "files": [
                {
                    "name": e.name,
                    "addr": self.buffers[e.name].data_ptr(),
                    "data_bytes": e.data_bytes,
                    "tensors": [[t.name, t.dtype, list(t.shape), t.start, t.end] for t in e.tensors],
                }
                for e in self.entries
            ],
        }


def serve_manifest(payload: bytes, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != MANIFEST_PATH:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--port", type=int, default=19500)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--shard", default="0/1", help="i/n: serve this seed's share of the files")
    parser.add_argument("--device-id", type=int, default=0, help="GPU whose NIC locality NIXL uses")
    parser.add_argument("--read-threads", type=int, default=16)
    parser.add_argument("--ready-file", type=Path, help="written with the manifest URL once serving")
    parser.add_argument(
        "--revision",
        help="immutable checkpoint version served (default: MX_MODEL_REVISION, else the HF snapshot commit)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    all_files = checkpoint_files(args.model_path)
    revision = args.revision or checkpoint_revision(args.model_path)
    if revision is None:
        logger.warning("No checkpoint revision: workers that know theirs will refuse this seed")
    fingerprint = checkpoint_fingerprint(all_files)
    index, count = (int(x) for x in args.shard.split("/"))
    seed = CheckpointSeed(args.model_path, shard_files(all_files, index, count), args.device_id, args.read_threads)
    seconds = seed.load()
    total = sum(e.data_bytes for e in seed.entries)
    logger.info("CHECKPOINT_SEED_LOADED files=%d bytes=%d seconds=%.1f GB/s=%.2f",
                len(seed.entries), total, seconds, total / max(seconds, 1e-9) / 1e9)
    seed.register()
    payload = json.dumps(seed.manifest(fingerprint, [p.name for p in all_files], revision), separators=(",", ":")).encode()
    serve_manifest(payload, args.port, args.host)
    url = f"http://{os.uname().nodename}:{args.port}"
    logger.info("CHECKPOINT_SEED_READY url=%s fingerprint=%s revision=%s shard=%s manifest_bytes=%d",
                url, fingerprint, revision, args.shard, len(payload))
    if args.ready_file:
        args.ready_file.write_text(url + "\n")
    threading.Event().wait()


# --------------------------------------------------------------------------- client


@dataclass(frozen=True)
class SeedFile:
    """A file as a seed serves it."""

    agent: str
    addr: int
    entry: FileEntry


def fetch_manifests(urls: Sequence[str], timeout: float = 60) -> list[dict]:
    manifests = []
    for url in urls:
        url = url.rstrip("/")
        if not url.endswith(MANIFEST_PATH):
            url += MANIFEST_PATH
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read(MAX_MANIFEST_BYTES + 1)
        if len(payload) > MAX_MANIFEST_BYTES:
            raise ValueError(f"seed manifest from {url} is too large")
        manifest = json.loads(payload)
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"{url} is not a checkpoint seed ({manifest.get('schema')!r})")
        manifests.append(manifest)
    return manifests


def _tensor_entry(file: str, data_bytes: int, raw: Sequence) -> TensorEntry:
    name, dtype, shape, start, end = raw
    t = TensorEntry(str(name), str(dtype), tuple(int(n) for n in shape), int(start), int(end))
    itemsize = torch_dtype(t.dtype).itemsize
    count = 1
    for n in t.shape:
        if n < 0:
            raise ValueError(f"{file}: tensor {t.name} has a negative dimension")
        count *= n
    if not 0 <= t.start <= t.end <= data_bytes or t.end - t.start != count * itemsize:
        raise ValueError(f"{file}: tensor {t.name} has an invalid byte range")
    return t


def merge_manifests(
    manifests: Sequence[dict],
    expected_fingerprint: str | None = None,
    expected_revision: str | None = None,
    *,
    complete: bool = True,
) -> list[SeedFile]:
    """Every file across the seeds, each served once, all from one checkpoint revision.

    With ``complete``, the seeds must also declare the whole checkpoint as raw bytes
    and together serve every file of its inventory; a producer that serves a subset
    of the tensors (for example only the non-expert ones) is refused.
    """
    if not manifests:
        raise ValueError("no checkpoint seed manifests")
    fingerprints = {m["fingerprint"] for m in manifests}
    if len(fingerprints) != 1:
        raise ValueError("checkpoint seeds serve different checkpoints")
    if expected_fingerprint is not None and expected_fingerprint not in fingerprints:
        raise ValueError("checkpoint seed does not serve this model's checkpoint")
    revisions = {m.get("revision") for m in manifests}
    if len(revisions) != 1:
        raise ValueError(f"checkpoint seeds serve different revisions: {sorted(map(str, revisions))}")
    check_revision(next(iter(revisions)), expected_revision)
    if complete:
        if kinds := sorted({str(m.get("kind")) for m in manifests} - {RAW_COMPLETE}):
            raise ValueError(f"not a complete raw checkpoint ({kinds[0]}): a seed must serve every tensor")
        if any("checkpoint_files" not in m for m in manifests):
            raise ValueError("a checkpoint seed does not list the checkpoint's files")
    files: dict[str, SeedFile] = {}
    owner: dict[str, str] = {}
    for m in manifests:
        for f in m["files"]:
            if f["name"] in files:
                raise ValueError(f"file {f['name']} is served by more than one seed")
            data_bytes = int(f["data_bytes"])
            tensors = tuple(_tensor_entry(f["name"], data_bytes, raw) for raw in f["tensors"])
            for t in tensors:
                if t.name in owner:
                    raise ValueError(f"tensor {t.name} is in both {owner[t.name]} and {f['name']}")
                owner[t.name] = f["name"]
            files[f["name"]] = SeedFile(m["agent"], int(f["addr"]), FileEntry(f["name"], 0, data_bytes, tensors))
    listed = {tuple(m["checkpoint_files"]) for m in manifests if "checkpoint_files" in m}
    if len(listed) > 1:
        raise ValueError("checkpoint seeds list different checkpoint files")
    if listed and (missing := sorted(set(next(iter(listed))) - files.keys())):
        raise ValueError(
            f"no seed serves {len(missing)} checkpoint file(s), e.g. {missing[0]}: list every seed in MX_CHECKPOINT_SEED_URLS"
        )
    return [files[n] for n in sorted(files)]


@dataclass(frozen=True)
class Chunk:
    """Whole tensors of one file, read as contiguous runs into one staging buffer.

    ``runs`` holds ``(file_start, file_end, staging_offset)`` and ``tensors``
    holds ``(tensor, staging_offset)``. Each run keeps the file's byte alignment
    modulo ``STAGING_ALIGN``, so every tensor view is as aligned as on disk.
    """

    file: SeedFile
    runs: tuple[tuple[int, int, int], ...]
    tensors: tuple[tuple[TensorEntry, int], ...]
    host: bool = False  # one tensor above HOST_TENSOR_BYTES, read into host memory

    @property
    def nbytes(self) -> int:
        return sum(end - start for start, end, _ in self.runs)


def plan_chunks(
    files: Sequence[SeedFile],
    chunk_bytes: int,
    selected: Callable[[str], bool] | None = None,
    host_bytes: int | None = None,
) -> list[Chunk]:
    """Group the selected tensors of each file into chunks that fit ``chunk_bytes``
    of staging, merging tensors adjacent in the file into one read. A tensor above
    ``host_bytes`` (default HOST_TENSOR_BYTES) is a host chunk of its own."""
    host_bytes = HOST_TENSOR_BYTES if host_bytes is None else host_bytes
    chunks = []
    for f in files:
        runs: list[list[int]] = []
        placed: list[tuple[TensorEntry, int]] = []
        used = 0
        for t in f.entry.tensors:
            if selected is not None and not selected(t.name):
                continue
            if t.nbytes > host_bytes:
                if placed:
                    chunks.append(_chunk(f, runs, placed))
                    runs, placed, used = [], [], 0
                chunks.append(Chunk(f, ((t.start, t.end, 0),), ((t, 0),), host=True))
                continue
            extend = bool(runs) and runs[-1][1] == t.start
            offset = used if extend else used + (t.start - used) % STAGING_ALIGN
            if placed and offset + t.nbytes > chunk_bytes:
                chunks.append(_chunk(f, runs, placed))
                runs, placed, used = [], [], 0
                extend, offset = False, t.start % STAGING_ALIGN
            if extend:
                runs[-1][1] = t.end
            else:
                runs.append([t.start, t.end, offset])
            placed.append((t, offset))
            used = offset + t.nbytes
        if placed:
            chunks.append(_chunk(f, runs, placed))
    return chunks


def _chunk(f: SeedFile, runs: list[list[int]], placed: list[tuple[TensorEntry, int]]) -> Chunk:
    return Chunk(f, tuple((s, e, o) for s, e, o in runs), tuple(placed))


ReadFn = Callable[[Chunk, torch.Tensor], object]
WaitFn = Callable[[object], None]


def host_chunk_buffer(chunk: Chunk) -> torch.Tensor:
    return torch.empty(max(off + t.nbytes for t, off in chunk.tensors), dtype=torch.uint8, device="cpu")


def iterate_chunks(
    chunks: Sequence[Chunk],
    staging: Sequence[torch.Tensor],
    post_read: ReadFn,
    wait: WaitFn,
    copy_out: Callable[[torch.Tensor], torch.Tensor],
    before_reuse: Callable[[], None] = lambda: None,
    release: Callable[[Chunk, torch.Tensor], None] = lambda chunk, buffer: None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Double-buffered stream of ``(name, tensor)``: read chunk k+1 while the
    caller consumes chunk k. Every yielded tensor is a copy, so a loader that
    keeps a reference never sees a staging buffer being overwritten.

    A host chunk reads into a host buffer of its own, yielded without a copy and
    handed to ``release`` once consumed. It is read only after the chunk before it
    is consumed, so a worker holds one such buffer, or two when the engine still
    holds the previous host tensor while it asks for the next."""
    if not chunks:
        return
    buffers: dict[int, torch.Tensor] = {}

    def post(k: int):
        buffers[k] = host_chunk_buffer(chunks[k]) if chunks[k].host else staging[k % len(staging)]
        return post_read(chunks[k], buffers[k])

    pending = None
    try:
        pending = post(0)
        for k, chunk in enumerate(chunks):
            # The wait owns the handle from here and releases it even when it raises.
            posted, pending = pending, None
            wait(posted)
            buffer = buffers[k]
            ahead = k + 1 < len(chunks) and not chunks[k + 1].host
            if ahead:
                before_reuse()
                pending = post(k + 1)
            for t, offset in chunk.tensors:
                raw = buffer[offset : offset + t.nbytes]
                view = raw.view(torch_dtype(t.dtype)).reshape(t.shape)
                yield t.name, view if chunk.host else copy_out(view)
            del buffers[k]
            if chunk.host:
                release(chunk, buffer)
            del buffer, raw, view
            if k + 1 < len(chunks) and not ahead:
                pending = post(k + 1)
    finally:
        # A read still in flight would write into staging after the caller frees it.
        if pending is not None:
            try:
                wait(pending)
            except Exception as e:
                logger.warning("checkpoint stream stopped with a read in flight that did not complete: %s", e)
        for k, buffer in buffers.items():
            if chunks[k].host:
                release(chunks[k], buffer)


def read_timeout(posted_at: float, limit: float = READ_TIMEOUT_SECONDS) -> float:
    """Seconds left of a read's deadline, counted from when it was posted, not from the wait."""
    return max(limit - (time.perf_counter() - posted_at), 0.01)


def staging_chunk_bytes(
    files: Sequence[SeedFile],
    staging_bytes: int,
    selected: Callable[[str], bool] | None = None,
    host_bytes: int | None = None,
) -> int:
    """Bytes per staging buffer: half of ``staging_bytes``, raised to hold the largest tensor this worker
    reads through staging (tensors above ``host_bytes``, default HOST_TENSOR_BYTES, read into host memory)."""
    host_bytes = HOST_TENSOR_BYTES if host_bytes is None else host_bytes
    largest = max(
        (
            t.nbytes
            for f in files
            for t in f.entry.tensors
            if (selected is None or selected(t.name)) and t.nbytes <= host_bytes
        ),
        default=0,
    )
    return max(staging_bytes // 2, largest + STAGING_ALIGN)


def stream_from_seeds(
    urls: Sequence[str],
    device: torch.device,
    device_id: int,
    staging_bytes: int = DEFAULT_STAGING_BYTES,
    expected_fingerprint: str | None = None,
    stats: dict | None = None,
    select: Callable[[list[str]], set[str] | None] | None = None,
    expected_revision: str | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream checkpoint tensors from the seeds into GPU staging and yield
    independent GPU copies in checkpoint file order.

    ``select`` receives every tensor name and returns the names this worker
    loads, or None for all of them; unselected tensors are never transferred.
    """
    from .nixl_transfer import NIXL_DRAM_MEM_TYPE, NixlTransferManager

    manifests = fetch_manifests(urls)
    files = merge_manifests(manifests, expected_fingerprint, expected_revision)
    metadata = {m["agent"]: m["metadata"] for m in manifests}
    names = [t.name for f in files for t in f.entry.tensors]
    keep = select(names) if select is not None else None
    selected = None if keep is None else keep.__contains__
    chunk_bytes = staging_chunk_bytes(files, staging_bytes, selected)
    chunks = plan_chunks(files, chunk_bytes, selected)
    manager = NixlTransferManager(f"mx-seed-reader-{uuid.uuid4().hex[:8]}", device_id)
    manager.initialize()
    try:
        staging = [torch.empty(chunk_bytes + STAGING_ALIGN, dtype=torch.uint8, device=device) for _ in range(2)]
        manager.register_tensors({f"seed_staging_{i}": s for i, s in enumerate(staging)})
        agents = {name: manager.add_remote_agent(base64.b64decode(md)) for name, md in metadata.items()}
        local_mem = manager.accelerator_backend.nixl_mem_type
        moved = 0
        host_moved = 0
        spent = {"post": 0.0, "wait": 0.0, "sync": 0.0, "consumer": 0.0}
        start = time.perf_counter()
        host_registered: dict[int, object] = {}

        def post_read(chunk: Chunk, buffer: torch.Tensor):
            nonlocal moved, host_moved
            t = time.perf_counter()
            moved += chunk.nbytes
            if chunk.host:
                host_moved += chunk.nbytes
                host_registered[id(chunk)] = manager.register_dram_buffer(buffer)
            base = buffer.data_ptr()
            handle = manager.post_read_batch(
                agents[chunk.file.agent],
                [(chunk.file.addr + lo, base + off, hi - lo, 0) for lo, hi, off in chunk.runs],
                mem_type=NIXL_DRAM_MEM_TYPE,
                local_mem_type=NIXL_DRAM_MEM_TYPE if chunk.host else local_mem,
            )
            spent["post"] += time.perf_counter() - t
            return handle

        def release(chunk: Chunk, buffer: torch.Tensor) -> None:
            manager.deregister_memory(host_registered.pop(id(chunk), None))

        def wait(posted):
            if posted is not None:
                t = time.perf_counter()
                manager.await_read_batches([posted], timeout_seconds=read_timeout(posted.posted_at))
                spent["wait"] += time.perf_counter() - t

        def before_reuse():
            t = time.perf_counter()
            torch.cuda.synchronize(device)
            spent["sync"] += time.perf_counter() - t

        for item in iterate_chunks(chunks, staging, post_read, wait, lambda view: view.clone(), before_reuse, release):
            t = time.perf_counter()
            yield item
            # A host tensor is freed as soon as the engine drops it, before the next one is read.
            del item
            spent["consumer"] += time.perf_counter() - t
        torch.cuda.synchronize(device)
        if stats is not None:
            sent = sum(len(c.tensors) for c in chunks)
            stats.update(
                bytes=moved,
                host_bytes=host_moved,
                seconds=time.perf_counter() - start,
                chunks=len(chunks),
                files=len(files),
                revision=manifests[0].get("revision"),
                tensors=sent,
                skipped=len(names) - sent,
                **{f"{k}_seconds": v for k, v in spent.items()},
            )
    finally:
        manager.shutdown()


if __name__ == "__main__":
    main()
