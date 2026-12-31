# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the SGLang engine runtime for trainer-sourced refit."""

from __future__ import annotations

import torch

from ....refit.buffered.protocol import buffered_reader_id
from ...plan import PreparedRuntimeTensors
from ...runtime import BufferedTrainerCapability, EngineRuntime
from .installer import _SglangInstaller


def _validate_trainer_receiver(parallel) -> None:
    # A slot is addressed by engine, TP rank and role. Attention DP groups
    # partition TP ranks, while independent DP replicas and PP stages repeat them.
    if parallel.dp_size != 1 or parallel.pp_size != 1:
        raise ValueError(
            "trainer-packed refit requires one rollout replica and one pipeline stage"
        )


def _is_optional_kv_scale(name: str, param: torch.Tensor) -> bool:
    # SGLang initializes these scales locally when the checkpoint omits them.
    return (
        name.rsplit(".", 1)[-1] in ("k_scale", "v_scale")
        and getattr(param, "_skip_weight_check", False)
        and param.dtype == torch.float32
        and param.numel() == 1
    )


def create_trainer_engine_runtime(runner) -> EngineRuntime:
    """Configure SGLang to install trainer weights in rollout layout."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    _validate_trainer_receiver(parallel)
    role = "draft" if getattr(runner, "is_draft_worker", False) else "target"
    engine = getattr(runner.server_args, "dist_init_addr", None)
    return EngineRuntime(
        model_name=runner.model_config.model_path,
        installer=_SglangInstaller(
            runner, artifact_types=frozenset({PreparedRuntimeTensors})
        ),
        buffered_trainer=BufferedTrainerCapability(
            device_id=runner.gpu_id,
            device=torch.device(runner.device, runner.gpu_id),
            reader_id=buffered_reader_id(engine, parallel.tp_rank, role),
            parameters=lambda: dict(runner.model.named_parameters()),
            is_optional=_is_optional_kv_scale,
        ),
    )
