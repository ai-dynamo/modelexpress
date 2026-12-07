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


def _is_speculative_draft(vllm_config, model_config) -> bool:
    """True for the draft pass of a speculative load.

    vLLM gives the draft ModelConfig runner="draft" and the target "generate".
    Reading runner_type avoids the ngram/custom_class case where the draft
    config aliases the target's.
    """
    if getattr(vllm_config, "speculative_config", None) is None:
        return False
    return getattr(model_config, "runner_type", None) == "draft"


def speculative_target_config(vllm_config):
    """Return the target ModelConfig, including from a draft-scoped VllmConfig."""
    spec = getattr(vllm_config, "speculative_config", None)
    target = getattr(spec, "target_model_config", None)
    if target is None:
        target = getattr(vllm_config, "model_config", None)
    return None if getattr(target, "runner_type", None) == "draft" else target


def _checkpoint_config(model_config) -> tuple[str, str]:
    def value(name):
        v = getattr(model_config, name, None)
        return v if isinstance(v, str) else ""

    return value("model"), value("model_weights")


def draft_uses_main_checkpoint(vllm_config, draft) -> bool:
    """Whether the draft can inherit the target's storage and identity overrides."""
    target = speculative_target_config(vllm_config)
    if target is None:
        return False

    target_model, target_weights = _checkpoint_config(target)
    draft_model, draft_weights = _checkpoint_config(draft)
    target_paths = {target_model, target_weights} - {""}

    target_uri = envs.MX_MODEL_URI or target_weights or target_model
    draft_uri = envs.MX_DRAFT_MODEL_URI

    # Older vLLM MTP configs copy the target's local cache path without model_weights.
    return (
        (draft_weights or draft_model) in target_paths
        and getattr(draft, "revision", None) == getattr(target, "revision", None)
        and (not draft_uri or draft_uri == target_uri)
    )


def _revision_override(vllm_config, model_config) -> str:
    if _is_speculative_draft(vllm_config, model_config):
        override = envs.MX_DRAFT_MODEL_REVISION
        if override or not draft_uses_main_checkpoint(vllm_config, model_config):
            return override
    return envs.MX_MODEL_REVISION


def build_source_identity(
    vllm_config, model_config,
) -> p2p_pb2.SourceIdentity:
    """Build a SourceIdentity from vLLM config objects."""
    try:
        mx_version = pkg_version("modelexpress")
    except Exception:
        mx_version = "0.0.0"

    # Use the layout passed to the loader. MTP can keep the target's expert
    # and data parallelism even when draft_parallel_config omits them.
    parallel = vllm_config.parallel_config
    extra = {}
    if _is_speculative_draft(vllm_config, model_config):
        extra["model_role"] = "draft"
    if envs.MX_P2P_COLD_START:
        for name in (
            "data_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size",
        ):
            extra[f"vllm_{name}"] = str(getattr(parallel, name, 1) or 1)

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
        revision=_resolve_model_revision(vllm_config, model_config),
        # Parameter names and post-processed layouts can change between vLLM
        # releases, so workers on different versions must not share a source.
        backend_framework_version=_vllm_version(),
        extra_parameters=extra,
    )


def _resolve_model_revision(vllm_config, model_config) -> str:
    """Resolve the source identity revision, preferring the override for this model."""
    return (
        _revision_override(vllm_config, model_config)
        or getattr(model_config, "revision", None)
        or ""
    )


def is_pinned_revision(vllm_config, model_config) -> bool:
    """An explicit revision override or a full vLLM commit hash pins a restore."""
    return bool(_revision_override(vllm_config, model_config)) or (
        _COMMIT_HASH.fullmatch(getattr(model_config, "revision", None) or "") is not None
    )
