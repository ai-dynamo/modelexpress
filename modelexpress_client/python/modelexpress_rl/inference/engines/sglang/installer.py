# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install prepared weights into a live SGLang model runner."""

from __future__ import annotations

import time

import torch

from modelexpress.engines.sglang.runtime_state import _refresh_runtime_state
from modelexpress_rl.utils import tied_tensor_names

from ...plan import (
    EngineCapabilities,
    EngineInstaller,
    InstalledRuntimeTensors,
    PreparedArtifact,
    PreparedCheckpointArtifact,
    PreparedRuntimeTensors,
)
from ...receiver import PreparedCheckpoint, ReceiverInstallError


class _SglangInstaller(EngineInstaller):
    def __init__(
        self,
        model_runner,
        *,
        artifact_types: frozenset[type[PreparedArtifact]] = frozenset(
            {PreparedCheckpointArtifact}
        ),
    ) -> None:
        self._model_runner = model_runner
        self._capabilities = EngineCapabilities(artifact_types=artifact_types)

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._capabilities

    @torch.no_grad()
    def install(self, prepared: PreparedArtifact) -> dict[str, float]:
        if not isinstance(prepared, tuple(self.capabilities.artifact_types)):
            expected = ", ".join(
                sorted(
                    artifact.__name__ for artifact in self.capabilities.artifact_types
                )
            )
            raise TypeError(f"SGLang requires a prepared artifact of type {expected}")
        if isinstance(prepared, PreparedCheckpointArtifact):
            checkpoint = prepared.checkpoint
            if not isinstance(checkpoint, PreparedCheckpoint):
                raise TypeError("checkpoint preparation has an invalid value")
            started = time.perf_counter()
            self._install_checkpoint(checkpoint)
            return {"perf/mx_receive_install_time": time.perf_counter() - started}
        if isinstance(prepared, InstalledRuntimeTensors):
            # end_weight_update() always runs quantization postprocessing,
            # even with run_post_load=False. Only refresh local dispatch state.
            _refresh_runtime_state(self._model_runner.model, live_refit=True)
            return {}
        if isinstance(prepared, PreparedRuntimeTensors):
            error = self._model_runner.weight_updater.end_weight_update(
                run_post_load=True
            )
            if error is not None:
                raise ReceiverInstallError(error)
        return {}

    def _install_checkpoint(self, prepared: PreparedCheckpoint) -> None:
        runner = self._model_runner
        try:
            from sglang.srt.configs.load_config import LoadConfig, LoadFormat
            from sglang.srt.model_loader.loader import (
                DefaultModelLoader,
                get_model_loader,
            )

            loader = get_model_loader(
                LoadConfig(
                    load_format=LoadFormat.SAFETENSORS,
                    download_dir=runner.server_args.download_dir,
                    model_loader_extra_config=(
                        runner.server_args.model_loader_extra_config
                    ),
                ),
                runner.model_config,
            )
            if not isinstance(loader, DefaultModelLoader):
                raise TypeError("ModelExpress requires DefaultModelLoader")
            weights = loader._get_weights_iterator(
                DefaultModelLoader.Source(
                    model_or_path=str(prepared.path),
                    revision=None,
                    prefix="",
                    fall_back_to_pt=False,
                    model_config=runner.model_config,
                )
            )
            # A delta leaves the seed's tied alias bytes stale on disk.
            tied = tied_tensor_names(prepared.path)
            if tied:
                weights = (item for item in weights if item[0] not in tied)
        except Exception as error:
            raise ReceiverInstallError(str(error)) from error

        try:
            from sglang.srt.model_loader.utils import set_default_torch_dtype

            runner.weight_updater.begin_weight_update()
            with set_default_torch_dtype(runner.model_config.dtype):
                loader.load_weights_and_postprocess(
                    runner.model,
                    weights,
                    torch.device(runner.device),
                )
            device = torch.get_device_module(runner.device)
            if hasattr(device, "synchronize"):
                device.synchronize()
        except Exception as error:
            raise ReceiverInstallError(str(error)) from error


__all__: list[str] = []
