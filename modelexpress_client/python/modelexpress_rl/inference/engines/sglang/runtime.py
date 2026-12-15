# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the SGLang engine runtime for trainer-sourced refit."""

from __future__ import annotations

import inspect

from ...runtime import EngineRuntime, FullTensorEngineCapability
from ...plan import PreparedEngineTensors, PreparedStreamingTensors
from .installer import _SglangInstaller


def create_trainer_engine_runtime(runner) -> EngineRuntime:
    """Configure SGLang to install trainer weights in HF layout."""
    from sglang.srt.runtime_context import get_parallel

    model = runner.model
    if runner.model_config.quantization is not None:
        raise ValueError("SGLang NIXL refit requires an unquantized model")
    if runner.server_args.moe_runner_backend != "triton":
        raise ValueError("SGLang NIXL refit requires the Triton MoE backend")
    if "weight_loader_override" not in inspect.signature(model.load_weights).parameters:
        raise ValueError(
            "SGLang HF-layout NIXL refit requires the weight_loader_override hook"
        )
    installer = _SglangInstaller(
        runner, artifact_types=frozenset({PreparedEngineTensors, PreparedStreamingTensors})
    )
    return EngineRuntime(
        model_name=runner.model_config.model_path,
        installer=installer,
        full_tensor=FullTensorEngineCapability(
            device_id=runner.gpu_id,
            device=installer.device,
            worker_rank=get_parallel().tp_rank,
            capture_layout=installer.capture,
            generator_fingerprint=installer.fingerprint,
            runtime_tensors=None,
            source_worker_id=None,
            unpublish_runtime_tensors=lambda: None,
            publish_runtime_tensors=lambda _version: None,
            build_identity=_no_peer_identity,
        ),
    )


def _no_peer_identity(_version: str):
    raise RuntimeError("SGLang NIXL refit supports trainer sources only")
