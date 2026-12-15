# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install prepared weights into a live SGLang model runner."""

from __future__ import annotations

import time

import torch

from modelexpress_rl.refit.reshard.geometry import (
    build_lazy_weights,
    capture_weights,
    tensor_layout_fingerprint,
)

from modelexpress_rl.refit.reshard.types import IncompleteRefit, run_epilogue

from ...plan import (
    EngineCapabilities,
    EngineInstaller,
    PreparedArtifact,
    PreparedCheckpointArtifact,
    PreparedEngineTensors,
    PreparedStreamingTensors,
    SourceReplayBatch,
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
        self._captured_replay = None
        self._capabilities = EngineCapabilities(artifact_types=artifact_types)

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._capabilities

    @property
    def device(self) -> torch.device:
        return torch.device(self._model_runner.device, self._model_runner.gpu_id)

    @torch.no_grad()
    def install(self, prepared: PreparedArtifact) -> dict[str, float]:
        if not isinstance(prepared, tuple(self.capabilities.artifact_types)):
            expected = ", ".join(
                sorted(artifact.__name__ for artifact in self.capabilities.artifact_types)
            )
            raise TypeError(f"SGLang requires a prepared artifact of type {expected}")
        if isinstance(prepared, PreparedCheckpointArtifact):
            checkpoint = prepared.checkpoint
            if not isinstance(checkpoint, PreparedCheckpoint):
                raise TypeError("checkpoint preparation has an invalid value")
            started = time.perf_counter()
            self._install_checkpoint(checkpoint)
            return {"perf/mx_receive_install_time": time.perf_counter() - started}
        self._install_staged_tensors(prepared)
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
        except Exception as error:
            raise ReceiverInstallError(str(error)) from error

        try:
            from sglang.srt.model_loader.utils import set_default_torch_dtype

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

    def fingerprint(self) -> tuple:
        return tuple(
            (name, *tensor_layout_fingerprint(parameter))
            for name, parameter in self._model_runner.model.named_parameters()
        )

    @torch.no_grad()
    def capture(self, manifest):
        model = self._model_runner.model
        capture = capture_weights(
            model,
            build_lazy_weights(manifest, device=self.device),
            load_weights=model.load_weights,
            source_replay=True,
        )
        layout = {
            name: (tuple(param.shape), param.dtype)
            for name, param in model.named_parameters()
        }
        capture.generator_fingerprint = self.fingerprint()
        self._captured_replay = (capture.replay_id, len(capture.copies), capture.generator_fingerprint)
        return capture, layout

    def _install_staged_tensors(
        self, prepared: PreparedEngineTensors | PreparedStreamingTensors
    ) -> None:
        if self._captured_replay is None:
            raise IncompleteRefit("SGLang trainer replay has no captured loader plan")
        replay_id, expected_writes, fingerprint = self._captured_replay
        if self.fingerprint() != fingerprint:
            raise IncompleteRefit("SGLang parameters changed since loader capture")
        parameters = dict(self._model_runner.model.named_parameters())
        next_write = 0

        def install_batch(batch: SourceReplayBatch) -> None:
            nonlocal next_write
            if not isinstance(batch, SourceReplayBatch) or batch.replay_id != replay_id:
                raise IncompleteRefit("SGLang batch does not match the captured replay")
            for index, write, source in batch.writes:
                if index != next_write or index >= expected_writes:
                    raise IncompleteRefit("SGLang source replay is not in recorded order")
                parameter = parameters[write.param_name]
                destination = parameter.as_strided(
                    write.dest_shape,
                    write.dest_stride,
                    parameter.storage_offset() + write.dest_offset,
                )
                value = source
                for op_name, args, kwargs in write.op_chain:
                    value = getattr(value, op_name)(*args, **dict(kwargs))
                if value.shape != destination.shape or parameter.dtype != write.dest_dtype:
                    raise IncompleteRefit("SGLang replay shape or dtype differs from capture")
                destination.copy_(value, non_blocking=True)
                if write.epilogue:
                    parameter.copy_(run_epilogue(parameter, write.epilogue))
                next_write += 1

        def validate_complete() -> None:
            if next_write != expected_writes:
                raise IncompleteRefit("SGLang replay ended before all writes completed")

        if isinstance(prepared, PreparedStreamingTensors):
            with prepared.consume(self._synchronize):
                prepared.apply(install_batch)
                validate_complete()
        else:
            try:
                install_batch(prepared.staged.tensors)
                validate_complete()
            finally:
                self._synchronize()

    def _synchronize(self) -> None:
        device = self.device
        torch.get_device_module(device).synchronize(device)


__all__: list[str] = []
