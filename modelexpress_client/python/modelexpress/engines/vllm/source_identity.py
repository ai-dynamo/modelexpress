# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SourceIdentity construction from vLLM config objects.

Lives under the vLLM engine rather than in metadata/ because every field here
is read off vLLM's own config objects. The expert-parallel derivation in
particular depends on vLLM internals, and keeping it in an engine-agnostic
module is how a read of a nonexistent ParallelConfig attribute went unnoticed.
"""

from __future__ import annotations

import re
from importlib.metadata import version as pkg_version

from ... import envs
from ... import p2p_pb2

_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def _derive_expert_parallel_size(parallel) -> int:
    """Derive the expert-parallel world size from a vLLM ParallelConfig.

    vLLM has no ``expert_parallel_size`` attribute. ``ParallelConfig`` carries
    only ``enable_expert_parallel``, and the effective expert-parallel world
    size is the tensor-parallel size flattened across data parallelism and
    prefill-context parallelism, per
    ``vllm.model_executor.layers.fused_moe.config``. The expert-parallel group
    spans data-parallel replicas, so two deployments differing only in
    data-parallel degree hold different expert subsets per rank and must not
    share an ``mx_source_id``.

    ``prefill_context_parallel_size`` is absent on vLLM releases predating
    prefill-context parallelism, where a default of 1 is correct.
    ``decode_context_parallel_size`` is deliberately excluded: it does not
    participate in the expert-parallel group.
    """
    if not getattr(parallel, "enable_expert_parallel", False):
        return 1

    tp_size = getattr(parallel, "tensor_parallel_size", 1) or 1
    dp_size = getattr(parallel, "data_parallel_size", 1) or 1
    pcp_size = getattr(parallel, "prefill_context_parallel_size", 1) or 1
    return max(1, tp_size * dp_size * pcp_size)


def _vllm_version() -> str:
    try:
        import vllm

        version = getattr(vllm, "__version__", "")
        if isinstance(version, str) and version:
            return version
    except Exception:
        pass
    try:
        return pkg_version("vllm")
    except Exception:
        return ""


def build_source_identity(
    vllm_config, model_config,
) -> p2p_pb2.SourceIdentity:
    """Build a SourceIdentity from vLLM config objects."""
    try:
        mx_version = pkg_version("modelexpress")
    except Exception:
        mx_version = "0.0.0"

    parallel = vllm_config.parallel_config
    tp_size = getattr(parallel, "tensor_parallel_size", 1)
    pp_size = getattr(parallel, "pipeline_parallel_size", 1)
    ep_size = _derive_expert_parallel_size(parallel)

    # torch.dtype.__str__ returns e.g. "torch.bfloat16"; strip the prefix
    dtype = str(model_config.dtype).replace("torch.", "")
    quantization = model_config.quantization or ""

    return p2p_pb2.SourceIdentity(
        mx_version=mx_version,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_WEIGHTS,
        model_name=model_config.model,
        backend_framework=p2p_pb2.BACKEND_FRAMEWORK_VLLM,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        expert_parallel_size=ep_size,
        dtype=dtype,
        quantization=quantization,
        revision=_resolve_model_revision(model_config),
        # Parameter names and post-processed layouts can change between vLLM
        # releases, so workers on different versions must not share a source.
        backend_framework_version=_vllm_version(),
        extra_parameters=_runtime_layout_parameters(vllm_config),
    )


def _runtime_layout_parameters(vllm_config) -> dict[str, str]:
    """Engine settings that change which tensors a rank holds or what they mean.

    Data and context parallelism shard the post-processed tensors differently
    (decode context parallelism adds per-rank MLA projections), and the KV-cache
    dtype selects how attention scales are stored and used. Workers that differ
    in any of these must not share a source.
    """
    parallel = vllm_config.parallel_config
    parameters = {
        f"vllm_{name}": str(getattr(parallel, name, 1) or 1)
        for name in (
            "data_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        )
    }
    cache_config = getattr(vllm_config, "cache_config", None)
    parameters["vllm_kv_cache_dtype"] = str(
        getattr(cache_config, "cache_dtype", None) or "auto"
    )
    return parameters


def _resolve_model_revision(model_config) -> str:
    """Resolve the model revision for content-addressed identity.

    Priority:
    1. MX_MODEL_REVISION env var (explicit deployer override, useful
       for local checkpoints or non-HF sources).
    2. model_config.revision (from vLLM's ModelConfig; typically the
       HuggingFace commit SHA or branch/tag that was loaded).
    3. Empty string (unknown revision; handshake relies on the other
       identity fields only, and decentralized deployments lose the
       bit-identical guarantee).
    """
    override = envs.MX_MODEL_REVISION
    if override:
        return override
    revision = getattr(model_config, "revision", None)
    return revision or ""


def is_pinned_revision(model_config) -> bool:
    """Whether the identity revision names one checkpoint.

    A deployer override counts as pinned. A vLLM revision must be a full commit
    hash, since a branch or tag can move under the same name.
    """
    if envs.MX_MODEL_REVISION:
        return True
    return _COMMIT_HASH.fullmatch(_resolve_model_revision(model_config)) is not None
