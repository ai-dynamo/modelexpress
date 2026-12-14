# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local checkpoint installation through vLLM's direct reload and load plan."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import torch

from modelexpress_rl.refit.reshard.types import IncompleteRefit


def _layout(model):
    return tuple(
        (
            name,
            id(tensor),
            tensor.data_ptr(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
    )


class CheckpointLoadPlanInstaller:
    """Own the cached upstream plan and sources until the device fence completes.

    All calls, including the first plan build, require a paused engine. A failed
    reload is not rolled back: retain its sources and require engine recreation.
    """

    def __init__(
        self, model, vllm_config, model_config, device, synchronize: Callable[[], None]
    ) -> None:
        self._model = model
        self._vllm_config = vllm_config
        self._model_config = model_config
        self._device = device
        self._synchronize = synchronize
        self._plan = None
        self._key = None
        self._failed_sources = None

    def check_healthy(self) -> None:
        if self._failed_sources is not None:
            raise IncompleteRefit(
                "direct checkpoint install failed; recreate the engine before retrying"
            )

    @torch.no_grad()
    def install(self, path: str | Path, *, use_plan: bool = True) -> None:
        self.check_healthy()
        try:
            from vllm.config import set_current_vllm_config
            from vllm.distributed.weight_transfer.base import ParamMeta
            from vllm.model_executor.model_loader.default_loader import (
                DefaultModelLoader,
            )
            from vllm.model_executor.model_loader.reload import (
                check_plannable,
                finish_reload,
                load_planned,
                plan_loads,
                start_reload,
            )
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                "checkpoint load plans require vLLM's public direct-reload/load-plan APIs"
            ) from error

        if getattr(self._model, "secondary_weights", ()):
            raise IncompleteRefit(
                "checkpoint load plans do not support secondary weight sources"
            )
        with set_current_vllm_config(self._vllm_config):
            # Checks the mode recorded at cold start, not just the current env var.
            check_plannable(self._model)
            load_config = copy.copy(self._vllm_config.load_config)
            object.__setattr__(load_config, "load_format", "safetensors")
            model_config = copy.copy(self._model_config)
            object.__setattr__(model_config, "model", str(path))
            object.__setattr__(model_config, "revision", None)
            loader = DefaultModelLoader(load_config)
            # Use the same names/filtering as the cold-start loader. Keep each
            # source storage alive, including mmap views, until synchronization.
            sources = list(loader.get_all_weights(model_config, self._model))
            names = [name for name, _ in sources]
            if not sources or len(set(names)) != len(names):
                raise IncompleteRefit(
                    "checkpoint weights must be nonempty and uniquely named"
                )
            if any(
                t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                for _, t in sources
            ):
                raise IncompleteRefit(
                    "checkpoint load plans currently require floating-point weights"
                )
            schema = tuple(
                (name, tensor.dtype, tuple(tensor.shape)) for name, tensor in sources
            )
            key = (schema, _layout(self._model))
            held = []
            try:
                start_reload(self._model)
                if self._plan is None or self._key != key:
                    self._plan = plan_loads(
                        self._model,
                        [
                            ParamMeta(name, dtype, shape)
                            for name, dtype, shape in schema
                        ],
                    )
                # Fallback loaders may mutate inputs. The native benchmark arm
                # uses the same source copies so both arms preserve the base.
                held = [
                    (
                        name,
                        tensor.clone() if self._plan.get_dest(name) is None else tensor,
                    )
                    for name, tensor in sources
                ]
                if use_plan:
                    load_planned(self._model, self._plan, held)
                else:
                    self._model.load_weights(held)
                finish_reload(self._model, self._model_config, self._device)
                self._synchronize()
                self._key = (schema, _layout(self._model))
            except BaseException:
                self._plan = self._key = None
                self._failed_sources = (sources, held)
                raise
