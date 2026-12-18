# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in integration with vLLM's real FP8 pairing and layerwise accounting."""

import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("stranded", [False, True])
@pytest.mark.parametrize("scale_first", [False, True])
def test_fp8_indexer_pair_replay_during_layerwise_reload(stranded, scale_first):
    if os.environ.get("MX_TEST_INDEXER_PAIR_RELOAD") != "1":
        pytest.skip(
            "set MX_TEST_INDEXER_PAIR_RELOAD=1 with CUDA and real vLLM installed"
        )

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import sys
            from types import SimpleNamespace
            from unittest.mock import patch

            import torch
            from torch import nn
            from vllm.model_executor.model_loader.reload import layerwise
            from vllm.model_executor.models.deepseek_v2 import _try_load_fp8_indexer_wk
            from modelexpress.engines.vllm.adapter import VllmAdapter
            from modelexpress.load_strategy.context import LoadResult

            assert torch.cuda.is_available(), "a CUDA GPU is required"
            stranded, scale_first = (value == "True" for value in sys.argv[1:])
            prefix = "model.layers.0.self_attn.indexer"
            fused_name = prefix + ".wk_weights_proj.weight"

            def shard_loader(param, loaded_weight, shard_id):
                param.data.narrow(0, shard_id * 2, 2).copy_(loaded_weight)

            class Model(nn.Module):
                def __init__(self):
                    super().__init__()
                    parent = self
                    for part in prefix.split("."):
                        child = nn.Module()
                        parent.add_module(part, child)
                        parent = child
                    projection = nn.Module()
                    projection.weight = nn.Parameter(
                        torch.zeros(4, 2, dtype=torch.bfloat16), requires_grad=False,
                    )
                    projection.weight.weight_loader = shard_loader
                    parent.add_module("wk_weights_proj", projection)
                    self._pending_indexer_wk_fp8 = {}
                    self.calls = 0
                    self.first_pending = None

                def load_weights(self, items):
                    self.calls += 1
                    params = dict(self.named_parameters())
                    loaded = set()
                    for name, tensor in items:
                        # Inject an incomplete first pass; replay must finish it.
                        if self.calls == 1 and stranded and "weight_scale" in name:
                            continue
                        if _try_load_fp8_indexer_wk(
                            name, tensor, self._pending_indexer_wk_fp8,
                            params, loaded, [],
                        ):
                            continue
                        assert name == prefix + ".weights_proj.weight"
                        param = params[fused_name]
                        param.weight_loader(param, tensor, 1)
                    if self.calls == 1:
                        self.first_pending = layerwise.get_layerwise_info(projection).can_load()

            with torch.device("cuda"):
                model = Model()
                projection = model.get_submodule(prefix + ".wk_weights_proj")
                original = projection.weight
                pointer = original.data_ptr()
                layerwise.record_metadata_for_reloading(model)
                adapter = object.__new__(VllmAdapter)
                adapter.model_config = SimpleNamespace(dtype=torch.bfloat16)
                state = LoadResult(value=model, model=model)
                weight = torch.ones(2, 2).to(torch.float8_e4m3fn)
                scale = torch.full((2,), 2.0)
                pair = [(prefix + ".wk.weight", weight),
                        (prefix + ".wk.weight_scale_inv", scale)]
                if scale_first:
                    pair.reverse()

                def stream():
                    for name, tensor in pair:
                        yield name, tensor
                        tensor.zero_()
                    yield prefix + ".weights_proj.weight", torch.full(
                        (2, 2), 7.0, dtype=torch.bfloat16,
                    )

                processed = []
                process = layerwise._layerwise_process

                def record_process(layer, info):
                    if layer is projection:
                        processed.append(info.load_numel)
                    return process(layer, info)

                with patch.object(layerwise, "_layerwise_process", record_process):
                    adapter.begin_streaming_reload(state)
                    adapter.apply_weight_iter(state, stream())
                    assert model.first_pending == stranded
                    assert not layerwise.get_layerwise_info(projection).can_load()
                    assert processed == [original.numel()]
                    adapter.end_streaming_reload(state)
                    assert processed == [original.numel()]
                assert model.calls == 2
                assert not model._pending_indexer_wk_fp8
                assert projection.weight is original
                assert projection.weight.data_ptr() == pointer
                expected = torch.tensor([[2, 2], [2, 2], [7, 7], [7, 7]],
                                        dtype=torch.bfloat16)
                torch.testing.assert_close(projection.weight, expected)
                torch.cuda.synchronize()
        """),
            str(stranded),
            str(scale_first),
        ],
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
