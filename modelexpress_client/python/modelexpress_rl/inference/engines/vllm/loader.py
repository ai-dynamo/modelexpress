# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RL policy for the shared vLLM loader orchestration."""

from modelexpress.engines.vllm.loader import MxModelLoader
from modelexpress.engines.vllm.source_identity import _is_speculative_draft
from ...load_strategy import RLLoadStrategyChain


def _reject_pipeline_parallel_draft(vllm_config) -> None:
    """Fail on every rank before a draft pass that cannot complete.

    vLLM loads the draft only on the last pipeline stage, while the RL chain
    agrees on its strategy across every rank.
    """
    spec = getattr(vllm_config, "speculative_config", None)
    draft = getattr(spec, "draft_model_config", None)
    if not _is_speculative_draft(vllm_config, draft):
        return
    draft_load = getattr(spec, "draft_load_config", None)
    if getattr(draft_load, "load_format", None) not in (None, "mx", "modelexpress"):
        return
    parallel = getattr(vllm_config, "parallel_config", None)
    pp_size = getattr(parallel, "pipeline_parallel_size", 1)
    if pp_size > 1:
        raise ValueError(
            "RL initial loading does not support speculative draft models with "
            f"pipeline_parallel_size={pp_size}"
        )


class RLMxModelLoader(MxModelLoader):
    def __init__(self, load_config):
        from .. import configure_engine_logging

        configure_engine_logging("vllm")
        super().__init__(load_config)

    def _load_or_reload_model(self, vllm_config, model_config, *args, **kwargs):
        _reject_pipeline_parallel_draft(vllm_config)
        return super()._load_or_reload_model(vllm_config, model_config, *args, **kwargs)

    def _validate_load_policy(self, *, is_speculative_draft: bool = False) -> None:
        """Skip the base chain's validation; the RL chain replaces that chain."""

    def _run_load_strategy_chain(self, model, ctx):
        return RLLoadStrategyChain.run(model, ctx)

    def download_model(self, model_config) -> None:
        """Leave acquisition to the RL cold-start policy."""
