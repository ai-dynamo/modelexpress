# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in generation check with a local Qwen3 checkpoint and real vLLM."""

import os
import subprocess
import sys
import traceback
from unittest.mock import patch

import pytest


@pytest.mark.gpu
def test_direct_reload_fences_cuda_graph_generation():
    if not os.environ.get("MX_TEST_QWEN3_CHECKPOINT"):
        pytest.skip("set MX_TEST_QWEN3_CHECKPOINT to a local Qwen3 checkpoint")
    subprocess.run(
        [sys.executable, __file__],
        env=dict(
            os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_RELOAD_MODE="direct"
        ),
        timeout=600,
        check=True,
    )


def run():
    import torch
    from vllm import LLM, SamplingParams

    from modelexpress.adapter import StrategyRecoveryError
    from modelexpress_rl.inference.engines.vllm.load_plan import (
        _LoadPlanDirectInstaller,
    )
    from modelexpress_rl.inference.plan import (
        PreparedStreamingTensors,
        SourceReplayBatch,
    )

    llm = LLM(
        model=os.environ["MX_TEST_QWEN3_CHECKPOINT"],
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.25,
        enable_prefix_caching=False,
        attention_backend="FLASH_ATTN",
        compilation_config={"cudagraph_mode": "FULL", "cudagraph_capture_sizes": [1]},
    )
    params = SamplingParams(temperature=0, max_tokens=1)

    def generate():
        return llm.generate([{"prompt_token_ids": [42]}], params, use_tqdm=False)

    def fail_after_write(model):
        config = llm.llm_engine.vllm_config
        weight = model.model.norm.weight
        installer = _LoadPlanDirectInstaller(
            model=model,
            vllm_config=config,
            model_config=config.model_config,
            device=weight.device,
        )

        def batches():
            capture, _ = installer.capture(
                [("model.norm.weight", weight.dtype, tuple(weight.shape))]
            )
            (copy,) = capture.copies
            value = torch.full_like(weight, 0.125)
            assert not torch.equal(weight, value)
            yield SourceReplayBatch(((0, copy, value),), capture.replay_id)
            assert torch.equal(weight, value)
            raise RuntimeError("injected failure after live write")

        with pytest.raises(RuntimeError, match="injected failure after live write"):
            installer.install(PreparedStreamingTensors(batches, None, {}))
        if hasattr(model, "compute_logits_local"):
            with pytest.raises(StrategyRecoveryError, match="recreate"):
                model.compute_logits_local(weight.unsqueeze(0))

    replays = []
    replay = torch.cuda.CUDAGraph.replay

    def record_replay(graph):
        replay(graph)
        replays.append(graph)

    with patch.object(torch.cuda.CUDAGraph, "replay", record_replay):
        assert generate()[0].outputs[0].token_ids
        assert replays, "warm generation did not replay a CUDA graph"
        warm_graph = replays[-1]
        llm.apply_model(fail_after_write)
        replays.clear()
        with pytest.raises(StrategyRecoveryError, match="recreate") as failure:
            generate()
        assert warm_graph in replays, "generation failed before CUDA graph replay"
        frames = traceback.extract_tb(failure.value.__traceback__)
        assert any("compute_logits(" in frame.line for frame in frames), frames
    print("CUDA graph replay reached the logits fence after a partial direct reload")


if __name__ == "__main__":
    run()
