# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the SGLang engine runtime for trainer-sourced refit."""

from __future__ import annotations

import torch

from ....refit.buffered_pull import buffered_reader_id
from ...plan import PreparedRuntimeTensors
from ...runtime import BufferedTrainerCapability, EngineRuntime
from .installer import _SglangInstaller


def create_trainer_engine_runtime(runner) -> EngineRuntime:
    """Configure SGLang to install trainer weights in rollout layout."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    role = "draft" if getattr(runner, "is_draft_worker", False) else "target"
    engine = getattr(runner.server_args, "dist_init_addr", None)
    if parallel.dp_size != 1 or parallel.pp_size != 1:
        raise ValueError(
            "trainer-packed refit requires one rollout replica and one pipeline stage"
        )
    return EngineRuntime(
        model_name=runner.model_config.model_path,
        installer=_SglangInstaller(
            runner, artifact_types=frozenset({PreparedRuntimeTensors})
        ),
        buffered_trainer=BufferedTrainerCapability(
            device_id=runner.gpu_id,
            device=torch.device(runner.device, runner.gpu_id),
            worker_rank=parallel.tp_rank,
            reader_id=buffered_reader_id(engine, parallel.tp_rank, role),
            parameters=lambda: dict(runner.model.named_parameters()),
        ),
    )
