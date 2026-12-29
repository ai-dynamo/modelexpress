# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine adapter contract for ModelExpress loading strategies."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import torch

from . import p2p_pb2

if TYPE_CHECKING:
    from .load_strategy.context import LoadResult
    from .types import TensorDescriptor


class UnsupportedCapability(NotImplementedError):
    """Raised by default bodies for adapter capabilities."""


class StrategyFailed(RuntimeError):
    """Expected strategy miss that lets the chain try the next strategy.

    Set mutated=True when the current strategy may have changed model weights
    or model structure before failing. The chain will run rollback() for
    strategy-owned cleanup, then ask the adapter to re-initialize the model.
    """

    def __init__(self, message: str, *, mutated: bool = False):
        super().__init__(message)
        self.mutated = mutated


class StrategyRecoveryError(RuntimeError):
    """Raised when a failed strategy cannot restore a safe model state.

    The strategy chain must stop immediately: trying another loader with a
    partially cleared or otherwise unrecoverable model would hide the original
    recovery failure and may publish invalid weights.
    """


def gated_capability(method):
    """Create an optional adapter method that engines must override to support it.

    Strategies compare their required EngineAdapter methods by object identity.
    If an engine inherits this default method, the strategy is not eligible; if
    the engine overrides it, the strategy may call the engine implementation.
    Calling the inherited default still raises UnsupportedCapability.
    """

    @functools.wraps(method)
    def default(self, *args, **kwargs):
        raise UnsupportedCapability(method.__name__)

    default.__gated_capability__ = True
    return default


class EngineAdapter:
    """Engine-specific boundary used by shared loading strategies.

    Load strategies own ModelExpress policy: fallback order, metadata
    publishing, RDMA transfer, and retry decisions. Engine adapters own the
    operations that depend on a framework's model object, device mapping, and
    post-load processing rules.

    Methods decorated with @gated_capability are optional capabilities. A
    strategy lists the exact adapter methods it needs in its `requires` tuple;
    the strategy is eligible only when the concrete engine overrides those
    methods. Plain lifecycle hooks below are no-op by default because they are
    safe extension points around an already-selected strategy.
    """

    # Opt in after validating cross-channel recovery and rank agreement.
    supports_adaptive_p2p: bool = False

    @gated_capability
    def build_identity(self) -> p2p_pb2.SourceIdentity:
        """Return the stable identity used to match compatible source workers."""
        ...

    @gated_capability
    def get_worker_rank(self) -> int:
        """Return the model-shard key used to pair source and target workers.

        Data-parallel replicas should normally return the same key because
        their weights are interchangeable. Tensor, pipeline, and expert
        parallel shards should return distinct keys when they own distinct
        model weights.
        """
        ...

    @gated_capability
    def get_global_rank(self) -> int:
        """Return the engine's global distributed rank for logging and metadata."""
        ...

    @gated_capability
    def get_device_id(self) -> int:
        """Return the local CUDA device id owned by this adapter instance."""
        ...

    @gated_capability
    def discover_tensors(self, result: LoadResult) -> dict[str, torch.Tensor]:
        """Return publishable tensors from the loaded engine model.

        Strategies call this after weights are ready. Implementations may run
        engine-specific tensor adoption or normalization before collecting the
        tensors, but should not change model weights.
        """
        ...

    @gated_capability
    def apply_weight_iter(
        self,
        result: LoadResult,
        weights_iter: Iterator[tuple[str, torch.Tensor]],
    ) -> LoadResult:
        """Apply a stream of named tensors to the engine model.

        This hook may mutate model weights. If a strategy catches an exception
        from this method, it should raise StrategyFailed(mutated=True) so the
        chain reinitializes the model before trying another strategy.
        """
        ...

    @gated_capability
    def build_model_streamer_weight_iter(
        self,
        model_uri: str,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Return the engine-native ModelStreamer weight iterator.

        The shared strategy owns fallback and registration policy. Engines own
        the concrete ModelStreamer integration because native loader APIs and
        distributed-device selection are framework-specific. Some engine-native
        loaders need the initialized model to discover secondary weight sources.
        """
        ...

    @gated_capability
    def build_instanttensor_weight_iter(
        self,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Return the engine-native InstantTensor weight iterator.

        InstantTensor loads the model's local safetensors directly onto CUDA
        with distributed loading, pipelined prefetching, and direct I/O (with
        GPUDirect Storage when available). Unlike ModelStreamer it needs no
        streaming URI; the engine resolves the model's own weight files. Some
        engine-native loaders need the initialized model to discover secondary
        weight sources.
        """
        ...

    @gated_capability
    def load_via_native(self, result: LoadResult) -> LoadResult:
        """Load the model using the engine's native disk/checkpoint loader."""
        ...

    @gated_capability
    def load_with_checkpoint_capture(self, result: LoadResult, transform) -> LoadResult:
        """Pass the engine's original HF iterator through transform before loading."""
        ...

    @gated_capability
    def reinit_for_retry(self, result: LoadResult) -> LoadResult:
        """Restore a possibly-mutated model to freshly initialized state.

        Adapters may return a different model object, or preserve the root
        object's identity while replacing its complete internal state when an
        engine-owned caller retains the original root reference.
        """
        ...

    def select_checkpoint_tensors(self, result: LoadResult, names: Sequence[str]) -> set[str] | None:
        """Return the checkpoint tensor names this worker loads, or None for all.

        Strategies that stream individual tensors skip the rest before moving
        any bytes. Engines return the subset their own disk loader would read.
        """
        return None

    def get_unique_id(self) -> str:
        """Return a best-effort unique id for engines without custom identity."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return f"rank-{torch.distributed.get_rank()}"
        return f"pid-{os.getpid()}"

    def get_target_device(self) -> torch.device:
        """Return the torch device where target model state should live."""
        return torch.device(f"cuda:{self.get_device_id()}")

    def is_cuda_alike(self) -> bool:
        """Return whether this engine is running on a CUDA-like platform."""
        return False

    def uses_main_checkpoint(self) -> bool:
        """Return whether a draft can inherit the main ModelStreamer URI."""
        return False

    def requires_exact_tensor_catalog(self) -> bool:
        """Return whether RDMA must cover every source and target tensor."""
        return False

    def discovers_host_parameters(self) -> bool:
        """Return whether tensor discovery includes parameters in host memory.

        When False, a model with parameters in host memory is not served or
        received over RDMA.
        """
        return False

    def begin_streaming_reload(self, result: LoadResult) -> None:
        """Enter the engine's layerwise reload before a streaming reload.

        Entered by a strategy whose weights reach the engine through its own
        load_weights() callbacks, and only when reloading an initialized
        model. Engines without deferred materialization leave this a no-op.
        """
        return None

    def end_streaming_reload(self, result: LoadResult) -> None:
        """Leave the engine's streaming reload on successful load.

        Always paired with begin_streaming_reload().
        """
        return None

    def abort_streaming_reload(self, result: LoadResult) -> None:
        """Leave or reset the engine's streaming reload after a failed load.

        Defaults to end_streaming_reload() so engines using deferred meta
        materialization do not leave a fallback against half-materialized layers.
        """
        self.end_streaming_reload(result)

    def prepare_rdma_target(self, result: LoadResult) -> LoadResult:
        """Prepare target-side model storage before receiving RDMA weights."""
        return result

    def before_rdma_receive(self, result: LoadResult) -> LoadResult:
        """Run engine post-processing needed before RDMA writes into tensors."""
        return result

    def prepare_rdma_target_from_manifest(
        self, result: LoadResult, source_tensors: list[TensorDescriptor]
    ) -> None:
        """Allocate donor-dependent cold-load storage before registration.

        Called after before_rdma_receive, with the scoped source manifest held
        under its read lease where supported. Must not replace the model root.
        """
        return None

    def after_rdma_receive(self, result: LoadResult) -> LoadResult:
        """Run engine post-processing after RDMA weights have been received."""
        return result

    def after_weight_iter_load(self, result: LoadResult) -> LoadResult:
        """Run engine post-processing after apply_weight_iter() succeeds."""
        return result

    def after_native_load(self, result: LoadResult) -> LoadResult:
        """Run engine post-processing after load_via_native() succeeds."""
        return result

    def all_gather_state(self, state: Any) -> tuple[Any, ...]:
        """All-gather one state value from every engine rank."""
        return (state,)

    def broadcast_state(self, state: Any) -> Any:
        """Broadcast one state value from global rank zero."""
        return state
