# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimized metadata for the checkpoint capture's fixed row partition."""

import hashlib
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from modelexpress_rl.refit.reshard.slice_plan import Shard

logger = logging.getLogger(__name__)
_SNAPSHOT = "mx.finalized.v1"
_FORMAT = "mx.row-shards.v1"
_TILED = "mx.column-tiles.v1"


def _format(part):
    return _TILED if "column_tiles" in part.get("gpu_cache", {}) else _FORMAT


def _encode(value):
    return json.dumps(value, separators=(",", ":")).encode()


def _digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _partition(shape, rank, tp):
    if not shape:
        return ((), ()) if rank == 0 else None
    start = shape[0] * rank // tp
    stop = shape[0] * (rank + 1) // tp
    if start == stop:
        return None
    return (start,) + (0,) * (len(shape) - 1), (stop - start, *shape[1:])


def _parts(manifest):
    rank, tp = manifest["rank"], manifest["tp"]
    catalog = manifest["catalog"]
    ordered = sorted(catalog, key=lambda row: row[0])
    bindings = []
    tensors = manifest["tensors"]
    for index, (name, spec) in enumerate(ordered):
        shape = tuple(spec["shape"])
        expected = _partition(shape, rank, tp)
        if expected is None:
            continue
        t = tensors[name]
        if (
            tuple(t["shape"]) != shape
            or (tuple(t["offset"]), tuple(t["local_shape"])) != expected
        ):
            raise ValueError("unexpected compact checkpoint geometry")
        bindings.append([index, t["addr"], t["digest"]])
    if len(bindings) != len(tensors):
        raise ValueError("unexpected compact checkpoint shard")
    header = {
        k: v
        for k, v in manifest.items()
        if k not in ("catalog", "tensors", "metadata", "regions")
    }
    header.update(format=_format(header), catalog_hash=_digest(ordered))
    part = dict(
        header,
        metadata=manifest["metadata"],
        bindings=bindings,
        regions=manifest["regions"],
    )
    if rank == 0:
        part["catalog"] = catalog
    parts = {"compact-v2": part}
    if "dense" in manifest.get("finalized", {}):
        # A finalized receiver computes its own inventory. Retain the same
        # source identity and lease, but omit all raw checkpoint bindings.
        snapshot = dict(header, format=_SNAPSHOT)
        snapshot.pop("gpu_cache", None)
        parts[_SNAPSHOT] = snapshot
    return parts


def publish(manifest, adapter):
    """Bind every representation to one source group before serving any of them."""
    from .transfer import _rank_phase

    with _rank_phase(adapter, "compact source planning"):
        parts = _parts(manifest)
        digests = {name: _digest(part) for name, part in parts.items()}
    group = adapter.all_gather_state(digests)
    with _rank_phase(adapter, "compact source encoding"):
        if len(group) != manifest["tp"] or any(
            item.keys() != parts.keys() for item in group
        ):
            raise ValueError("incomplete compact source group")
        responses = {
            name: _encode(dict(part, generation=[item[name] for item in group]))
            for name, part in parts.items()
        }
    return responses


def _read(endpoint, limit, identity, deadline, reads, snapshot=False):
    started = time.monotonic()
    if started >= deadline:
        raise TimeoutError("metadata deadline elapsed")
    data = reads.read(
        endpoint,
        identity["group_id"],
        limit,
        _SNAPSHOT if snapshot else "compact-v2",
        timeout=deadline - started,
    )
    if len(data) > limit:
        raise ValueError("source manifest too large")
    received = time.monotonic()
    part = json.loads(data)
    decoded = time.monotonic()
    expected = _SNAPSHOT if snapshot else _format(part)
    if part.get("format") != expected or any(
        k not in part or part[k] != v for k, v in identity.items()
    ):
        raise ValueError("source checkpoint, config or group mismatch")
    if part.get("memory_type") != "DRAM" or part.get("device") != 0:
        raise ValueError("source must publish host checkpoint shards")
    generation = part.pop("generation")
    rank = part["rank"]
    if (
        type(rank) is not int
        or len(generation) != part["tp"]
        or not 0 <= rank < len(generation)
        or generation[rank] != _digest(part)
    ):
        raise ValueError("invalid checkpoint publication digest")
    part["generation"] = _digest(generation)
    elapsed = time.monotonic()
    logger.info(
        "CROSS_TOPOLOGY metadata rank=%d bytes=%d fetch_s=%.6f decode_s=%.6f digest_s=%.6f",
        rank,
        len(data),
        received - started,
        decoded - received,
        elapsed - decoded,
    )
    return part


def _fetch_parts(endpoints, limit, identity, reads, *, snapshot=False):
    if not endpoints or not 0 < limit <= 256 * 1024**2:
        raise ValueError("invalid source endpoints or manifest size limit")
    deadline = time.monotonic() + 15
    pool = ThreadPoolExecutor(max_workers=min(4, len(endpoints)))
    try:
        futures = [
            pool.submit(_read, url, limit, identity, deadline, reads, snapshot)
            for url in endpoints
        ]
        parts = [f.result() for f in as_completed(futures, timeout=15)]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    parts.sort(key=lambda p: p["rank"])
    if any(
        p["rank"] != i
        or p["tp"] != len(parts)
        or p["generation"] != parts[0]["generation"]
        or p["catalog_hash"] != parts[0]["catalog_hash"]
        or p.get("publication_id") != parts[0].get("publication_id")
        for i, p in enumerate(parts)
    ) or len({p["agent"] for p in parts}) != len(parts):
        raise ValueError("mixed or incomplete compact checkpoint publication")
    return parts


def cache_session(agent):
    """Separate memory types for batched reads from a single NIXL peer."""
    return agent + "/vram"


def _cache_regions(part, host_regions):
    from .transfer import _region_bounds

    if "gpu_cache" not in part:
        return {}
    cache = part["gpu_cache"]
    if type(cache["device"]) is not int or cache["device"] < 0 or not cache["regions"]:
        raise ValueError("invalid checkpoint cache device")
    hosts = dict(host_regions)
    mirrors = {}
    gpu_regions = []
    for host, gpu, size in cache["regions"]:
        if type(host) is not int or hosts.get(host) != size or host in mirrors:
            raise ValueError("invalid checkpoint cache mapping")
        mirrors[host] = gpu
        gpu_regions.append((gpu, size))
    _region_bounds(sorted(gpu_regions))
    return mirrors


def _decode(parts, budget):
    from .transfer import (
        _check_binding,
        _region_bounds,
        checkpoint_dtype,
        validate_domains,
    )

    catalog = parts[0].pop("catalog")
    specs = dict(catalog)
    if not specs or len(specs) != len(catalog):
        raise ValueError("empty or duplicate checkpoint catalog")
    ordered = sorted(catalog, key=lambda row: row[0])
    if _digest(ordered) != parts[0]["catalog_hash"]:
        raise ValueError("inconsistent source catalog hash")
    shapes = {name: tuple(spec["shape"]) for name, spec in specs.items()}
    types = {spec["dtype"] for spec in specs.values()}
    dtypes = {t: checkpoint_dtype(t) for t in types}
    dtypes = {name: dtypes[spec["dtype"]] for name, spec in specs.items()}
    domains = {name: [] for name in specs}
    for name, shape in shapes.items():
        if any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("invalid checkpoint shape")
        if math.prod(shape) * dtypes[name].itemsize > budget:
            raise ValueError("an HF loader input exceeds staging budget")
    for rank, part in enumerate(parts):
        regions = part.pop("regions")
        bounds = _region_bounds(regions)
        mirrors = _cache_regions(part, regions)
        if mirrors and any(p["agent"] == cache_session(part["agent"]) for p in parts):
            raise ValueError("checkpoint cache session collision")
        tiles = part.get("gpu_cache", {}).get("column_tiles", {})
        if not isinstance(tiles, dict):
            raise TypeError("invalid column tile catalog")
        tiles = tiles.copy()
        previous = -1
        cache = {}
        for ordinal, addr, digest in part.pop("bindings"):
            if type(ordinal) is not int or not previous < ordinal < len(ordered):
                raise ValueError("invalid compact shard ordinal")
            previous = ordinal
            name = ordered[ordinal][0]
            shape = shapes[name]
            if shape not in cache:
                cache[shape] = _partition(shape, rank, len(parts))
            layout = cache[shape]
            if layout is None or type(addr) is not int:
                raise ValueError("unexpected source shard")
            offset, local = layout
            size = dtypes[name].itemsize
            base = _check_binding(bounds, addr, math.prod(local) * size)
            session = part["agent"]
            if base in mirrors:
                addr = mirrors[base] + (addr - base)
                session = cache_session(session)
            if name not in tiles:
                domains[name].append(Shard(offset, local, session, addr, size, digest))
                continue
            count = tiles.pop(name)
            if (
                base not in mirrors
                or len(local) != 2
                or type(count) is not int
                or not 2 <= count <= 64
                or local[1] % count
            ):
                raise ValueError("invalid cached column partition")
            rows, width = local[0], local[1] // count
            for i in range(count):
                domains[name].append(
                    Shard(
                        (offset[0], i * width),
                        (rows, width),
                        session,
                        addr + i * rows * width * size,
                        size,
                    )
                )
        if tiles:
            raise ValueError("unbound cached column partition")
    checked = set()
    for name, shape in shapes.items():
        validate_domains(shape, domains[name], dtypes[name].itemsize, checked=checked)
    return specs, shapes, dtypes, domains


def fetch_snapshot(endpoints, limit, identity, reads):
    """Read only the frozen GPU inventory under the normal source leases."""
    parts = _fetch_parts(endpoints, limit, identity, reads, snapshot=True)
    if any("dense" not in part.get("finalized", {}) for part in parts):
        raise ValueError("incomplete finalized parameter group")
    return parts


def fetch(
    endpoints,
    manifest_limit,
    identity,
    *,
    reads,
    max_staging_bytes=2 * 1024**3,
):
    """Fetch one publication and validate registration extents before binding."""
    started = time.monotonic()
    parts = _fetch_parts(endpoints, manifest_limit, identity, reads)
    fetched = time.monotonic()
    result = _decode(parts, max_staging_bytes)
    logger.info(
        "CROSS_TOPOLOGY compact metadata parts=%d acquisition_s=%.6f validation_s=%.6f",
        len(parts),
        fetched - started,
        time.monotonic() - fetched,
    )
    return parts, *result
