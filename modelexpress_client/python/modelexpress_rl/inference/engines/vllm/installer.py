# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared contract for vLLM trainer geometry and weight installation."""

from __future__ import annotations

import time
from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from modelexpress.accelerators import accelerator_backend_for
from modelexpress.engines.vllm.host_quantization import refresh_host_quantization_state
from modelexpress_rl.inference.plan import (
    EngineInstaller,
    PreparedArtifact,
    PreparedRuntimeTensors,
    PreparedStreamingTensors,
)
from modelexpress_rl.refit.reshard.types import CaptureResult, IncompleteRefit
from modelexpress_rl.refit.timing import refit_span

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig

    from ...methods.load_time_tensor import LoadTimeTensorNixlUpdateMethod


class _VllmInstaller(EngineInstaller):
    """Pair a layout planner with the reload lifecycle that owns its destinations."""

    trainer_update_method: type[LoadTimeTensorNixlUpdateMethod]

    def __init__(
        self,
        *,
        model: Module,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        device: torch.device,
        convert_native_to_hf: Callable[[dict], dict] | None = None,
        runtime_tensors: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self._model = model
        self._vllm_config = vllm_config
        self._model_config = model_config
        self._device = device
        self._convert_native_to_hf = convert_native_to_hf
        self._runtime_tensors = runtime_tensors

    @abstractmethod
    def capture_generator_fingerprint(self) -> tuple:
        """Identify the model layout for cached trainer reads."""

    @abstractmethod
    def capture(
        self, manifest: list[tuple[str, torch.dtype, tuple[int, ...]]]
    ) -> tuple[CaptureResult, dict[str, tuple[tuple[int, ...], torch.dtype]]]:
        """Map trainer weights to the shared shard planner's input geometry."""

    @abstractmethod
    def install_streaming(self, prepared: PreparedStreamingTensors) -> None:
        """Consume the planned slices inside the matching reload lifecycle."""

    def install(self, prepared: PreparedArtifact) -> dict[str, float]:
        started = time.perf_counter()
        metrics = self._install(prepared)
        metrics.setdefault("installation_tied_input_peak_bytes", 0)
        if isinstance(prepared, PreparedStreamingTensors):
            metrics["streaming_apply_s"] = time.perf_counter() - started
        else:
            metrics["perf/mx_receive_install_time"] = time.perf_counter() - started
        return metrics

    def _install(self, prepared: PreparedArtifact) -> dict[str, float]:
        if isinstance(prepared, PreparedStreamingTensors):
            self.install_streaming(prepared)
        elif isinstance(prepared, PreparedRuntimeTensors):
            self.install_runtime_tensors(prepared.staged.tensors)
        else:
            raise TypeError(f"unsupported prepared artifact {type(prepared).__name__}")
        return prepared.metrics

    def _synchronize(self) -> None:
        if self._device.type != "cpu":
            accelerator_backend_for(self._device).synchronize(self._device.index)

    def install_runtime_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        """Finish a direct peer transfer into existing graph-bound storage."""
        if self._runtime_tensors is None:
            raise RuntimeError("vLLM runtime tensor installation is unavailable")
        destinations = self._runtime_tensors
        local_only = sorted(set(destinations) - set(tensors))
        source_only = sorted(set(tensors) - set(destinations))
        if local_only or source_only:
            raise IncompleteRefit(
                "vLLM runtime tensor set differs from the staged peer: "
                f"{len(local_only)} local-only, {len(source_only)} source-only"
            )
        for name, source in tensors.items():
            if destinations[name] is not source:
                raise IncompleteRefit(
                    "vLLM runtime P2P must write directly into live storage"
                )

        if getattr(self._model_config, "enforce_eager", False):
            with refit_span("post_install"):
                refresh_host_quantization_state(
                    self._model,
                    self._vllm_config,
                    accelerator_backend_for(self._device),
                    allow_warm=True,
                )
