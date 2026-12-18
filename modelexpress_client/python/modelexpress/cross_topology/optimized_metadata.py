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
_FORMAT = "mx.row-shards.v1"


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


def publish(manifest, adapter):
    """Keep the original manifest available. Serve one catalog across all ranks."""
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
    header.update(format=_FORMAT, catalog_hash=_digest(ordered))
    part = dict(
        header,
        metadata=manifest["metadata"],
        bindings=bindings,
        regions=manifest["regions"],
    )
    if rank == 0:
        part["catalog"] = catalog
    # Bind every response to one publication. NIXL agent names are fresh UUIDs.
    hashes = list(adapter.all_gather_state((_digest(part), _digest(header))))
    if len(hashes) != tp:
        raise ValueError("incomplete compact source group")
    part["generation"] = [h[0] for h in hashes]
    responses = {"compact-v1": _encode(part)}
    if "finalized" in header:
        header["generation"] = [h[1] for h in hashes]
        responses["gpu-v1"] = _encode(header)
    return responses


def _read(endpoint, limit, identity, gpu_only, deadline, reads):
    started = time.monotonic()
    if started >= deadline:
        raise TimeoutError("metadata deadline elapsed")
    data = reads.read(
        endpoint,
        identity["group_id"],
        limit,
        "gpu-v1" if gpu_only else "compact-v1",
        timeout=deadline - started,
    )
    if len(data) > limit:
        raise ValueError("source manifest too large")
    received = time.monotonic()
    part = json.loads(data)
    decoded = time.monotonic()
    if part.get("format") != _FORMAT or any(
        k not in part or part[k] != v for k, v in identity.items()
    ):
        raise ValueError("source checkpoint, config or group mismatch")
    if part.get("memory_type") != "DRAM" or part.get("device") != 0:
        raise ValueError("source must publish host checkpoint shards")
    if gpu_only and not part.get("finalized"):
        raise ValueError("missing GPU publication")
    generation = part.pop("generation")
    rank = part["rank"]
    if (
        type(rank) is not int
        or not 0 <= rank < len(generation)
        or generation[rank] != _digest(part)
    ):
        raise ValueError("invalid checkpoint publication digest")
    part["generation"] = _digest(generation)
    elapsed = time.monotonic()
    logger.info(
        "CROSS_TOPOLOGY metadata rank=%d gpu_only=%s bytes=%d fetch_s=%.6f decode_s=%.6f digest_s=%.6f",
        rank,
        gpu_only,
        len(data),
        received - started,
        decoded - received,
        elapsed - decoded,
    )
    return part


def _fetch_parts(endpoints, limit, identity, gpu_only, reads):
    if not endpoints or not 0 < limit <= 256 * 1024**2:
        raise ValueError("invalid source endpoints or manifest size limit")
    deadline = time.monotonic() + 15
    pool = ThreadPoolExecutor(max_workers=min(4, len(endpoints)))
    try:
        futures = [
            pool.submit(_read, url, limit, identity, gpu_only, deadline, reads)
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
            domains[name].append(Shard(offset, local, session, addr, size, digest))
    checked = set()
    for name, shape in shapes.items():
        validate_domains(shape, domains[name], dtypes[name].itemsize, checked=checked)
    return specs, shapes, dtypes, domains


def fetch(
    endpoints,
    manifest_limit,
    identity,
    *,
    reads,
    gpu_only=False,
    max_staging_bytes=2 * 1024**3,
):
    """Fetch one publication and validate registration extents before binding."""
    started = time.monotonic()
    parts = _fetch_parts(endpoints, manifest_limit, identity, gpu_only, reads)
    fetched = time.monotonic()
    result = ({}, {}, {}, {}) if gpu_only else _decode(parts, max_staging_bytes)
    logger.info(
        "CROSS_TOPOLOGY compact metadata parts=%d gpu_only=%s acquisition_s=%.6f validation_s=%.6f",
        len(parts),
        gpu_only,
        fetched - started,
        time.monotonic() - fetched,
    )
    return parts, *result
