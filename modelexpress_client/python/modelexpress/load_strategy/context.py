# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared context objects for ModelExpress load strategies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, TypeVar

import torch
from torch import nn

from .. import p2p_pb2
from ..accelerators import AcceleratorBackend, CudaAcceleratorBackend
from ..client import MxClientBase

if TYPE_CHECKING:
    from sglang.srt.configs.load_config import LoadConfig as SglangLoadConfig
    from sglang.srt.configs.model_config import ModelConfig as SglangModelConfig
    from vllm.config import ModelConfig as VllmModelConfig
    from vllm.config.load import LoadConfig as VllmLoadConfig

    from ..adapter import EngineAdapter
    from ..nixl_transfer import NixlTransferManager
    from ..vmm import VmmArena

    EngineModelConfig: TypeAlias = VllmModelConfig | SglangModelConfig
    EngineLoadConfig: TypeAlias = VllmLoadConfig | SglangLoadConfig
else:
    EngineModelConfig = object
    EngineLoadConfig = object


T = TypeVar("T")

# Namespace for speculative-draft tensors in the main load's shared manifest.
# Draft module names (e.g. Qwen3.5 MTP "model.layers.0.*", or the draft's own
# "model.embed_tokens.weight") can collide with the target's, and a duplicate
# name in one manifest would make a peer RDMA-read two different sources into
# the same destination tensor.
DRAFT_TENSOR_PREFIX = "mx_draft::"


def is_draft_tensor_name(name: str) -> bool:
    return name.startswith(DRAFT_TENSOR_PREFIX)


@dataclass
class LoadResult(Generic[T]):
    """Stable envelope passed through strategies and adapter hooks."""

    value: T
    model: nn.Module | None = None
    publishable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def model_for_publish(self) -> nn.Module | None:
        return self.model if self.publishable else None


@dataclass
class LoadContext:
    """Shared state passed to all loading strategies."""

    model_config: EngineModelConfig
    load_config: EngineLoadConfig
    target_device: torch.device
    # Unique process rank in the engine's distributed world.
    global_rank: int
    # Model-shard key used to match compatible MX source and target workers.
    worker_rank: int
    # Process rank within its node; local rank 0 coordinates node-local state.
    local_rank: int
    # Local accelerator ordinal; topology must not be inferred from this value.
    device_id: int
    identity: p2p_pb2.SourceIdentity
    mx_client: MxClientBase
    worker_id: str
    mx_server_url: str | None = None
    donor_lease: Any = None
    node_rank: int = 0
    # Head address from the engine's own distributed config (for vLLM,
    # parallel_config.master_addr). Non-head nodes rewrite a pod-local
    # readiness URL onto this host, since loopback serves nothing there.
    head_addr: str | None = None
    adapter: EngineAdapter | None = None
    accelerator_backend: AcceleratorBackend = field(
        default_factory=CudaAcceleratorBackend
    )
    # "main" for the primary load; "draft" for a speculative model load.
    p2p_role: str = "main"
    # A separate draft is advertised within its main model's publication.
    p2p_source_identity: p2p_pb2.SourceIdentity | None = None
    # Independent drafts must not inherit the main checkpoint's MX_MODEL_URI.
    model_streamer_uri: str | None = None
    # Independent models on the same rank own separate serving resources.
    # Empty retains the primary/legacy shared-draft publication.
    publication_namespace: str = ""
    port_offset: int = 0
    # Draft manifests can refine this to a compatibility-digested namespace.
    draft_tensor_namespace: str = DRAFT_TENSOR_PREFIX
    # False keeps a load out of P2P entirely (no registration, no RDMA).
    p2p_enabled: bool = True
    # Replica-wide cold-start fallback skips peer reads but still publishes.
    skip_rdma: bool = False
    # False still lets this load receive weights over P2P but keeps it from
    # being advertised as a source: publish_metadata() becomes a no-op.
    serve_p2p_source: bool = True
    # Legacy shared draft only: the main load's initialized NIXL manager. The
    # draft registers into it instead of binding MX_METADATA_PORT + device_id
    # a second time.
    shared_nixl_manager: NixlTransferManager | None = None
    # Set only after the draft's descriptors have extended the main publication.
    draft_published: bool = False
    # RL cold start snapshots this once after distributed rank agreement.
    desired_version_uid: str | None = None
    # A draft's control-plane weight version belongs to its target model.
    version_model_name: str | None = None
    # Optional engine-level gate checked before weight metadata is advertised.
    source_ready_fn: Callable[[], bool] | None = None
    # Optional engine gate checked before artifact cache settling.
    artifact_ready_fn: Callable[[], bool] | None = None
    nixl_manager: NixlTransferManager | None = None
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    # When MX_VMM_ARENA=1, maybe_enter_vmm_arena populates this with the
    # active VmmArena. Strategies that register tensors with NIXL can use
    # the arena's (base, used_bytes) range as a single registration via
    # cuMemGetHandleForAddressRange + ibv_reg_dmabuf_mr, collapsing
    # O(plugin_calls) MRs to 1.
    vmm_arena: VmmArena | None = None
    # Whether this run refreshes weights in an already-initialized model
    # rather than loading into a freshly built one. Each strategy's prepare(),
    # finalize() and abort() decide what that changes for it.
    is_reload: bool = False
    # Reload only: identity of the weights the model holds right now, or None
    # when unknown. RDMA reloads skip the target-side post-processing, so they
    # are only correct when restoring these same weights.
    loaded_identity: p2p_pb2.SourceIdentity | None = None
    # Reload only: refuse a peer catalog that does not name every target
    # tensor before any write, instead of warning and refilling a subset.
    require_exact_tensor_catalog: bool = False
    # Immutable identity of the configured checkpoint. Strategies may rewrite
    # identity.revision to the version actually loaded and published.
    checkpoint_identity: p2p_pb2.SourceIdentity | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def shares_main_publication(self) -> bool:
        return self.p2p_role == "draft" and not self.publication_namespace


def versioned_source_identity(ctx: LoadContext, version_id: str) -> p2p_pb2.SourceIdentity:
    """Keep the draft checkpoint distinguishable under a target weight version."""
    identity = p2p_pb2.SourceIdentity()
    identity.CopyFrom(ctx.identity)
    if ctx.p2p_role == "draft" and ctx.checkpoint_identity is not None:
        if revision := ctx.checkpoint_identity.revision:
            identity.extra_parameters["draft_checkpoint_revision"] = revision
    identity.revision = version_id
    return identity
