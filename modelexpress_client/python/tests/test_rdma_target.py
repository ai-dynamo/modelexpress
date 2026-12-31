# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from modelexpress.engines.vllm.adapter import VllmAdapter


def _make_adapter(extra_config):
    load_config = SimpleNamespace(
        device=None,
        load_format="modelexpress",
        model_loader_extra_config=extra_config,
    )
    vllm_config = MagicMock()
    vllm_config.load_config = load_config
    vllm_config.device_config.device = "cuda"
    vllm_config.parallel_config.tensor_parallel_size = 8
    model_config = SimpleNamespace(model="test/model", revision="main")
    return VllmAdapter(vllm_config, model_config), load_config


class _VocabParallelEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(8, 4, dtype=torch.float8_e4m3fn), requires_grad=False
        )


class _ParallelLMHead(_VocabParallelEmbedding):
    pass


def _patch_dummy_loader():
    loader_instance = MagicMock()
    loader_cls = MagicMock(return_value=loader_instance)
    module = SimpleNamespace(DummyModelLoader=loader_cls)
    return (
        patch.dict(
            sys.modules,
            {
                "vllm.model_executor.model_loader.dummy_loader": module,
                "vllm.model_executor.layers.vocab_parallel_embedding": SimpleNamespace(
                    VocabParallelEmbedding=_VocabParallelEmbedding,
                    ParallelLMHead=_ParallelLMHead,
                ),
            },
        ),
        loader_cls,
    )


def test_prepare_rdma_target_strips_extra_config_for_dummy_loader():
    # The RDMA target allocates empty tensors via the dummy loader, which
    # rejects any model_loader_extra_config. Streamer-oriented extra config
    # (distributed / memory_limit) on the source config must not leak into it,
    # otherwise the dummy load raises and the whole RDMA strategy is skipped.
    adapter, source_config = _make_adapter(
        {"distributed": True, "memory_limit": 10_000_000_000}
    )
    patcher, loader_cls = _patch_dummy_loader()
    result = SimpleNamespace(model=torch.nn.Module())

    with patcher:
        adapter.prepare_rdma_target(result)

    dummy_config = loader_cls.call_args.args[0]
    assert dummy_config.load_format == "dummy"
    assert dummy_config.model_loader_extra_config == {}
    # The source config is untouched, so the streamer fallback still gets it.
    assert source_config.model_loader_extra_config == {
        "distributed": True,
        "memory_limit": 10_000_000_000,
    }


def test_prepare_rdma_target_handles_empty_extra_config():
    # Default MX usage has no extra config; behaviour must be unchanged.
    adapter, _source_config = _make_adapter({})
    patcher, loader_cls = _patch_dummy_loader()
    result = SimpleNamespace(model=torch.nn.Module())

    with patcher:
        adapter.prepare_rdma_target(result)

    dummy_config = loader_cls.call_args.args[0]
    assert dummy_config.load_format == "dummy"
    assert dummy_config.model_loader_extra_config == {}


@pytest.mark.parametrize("fail", [False, True])
def test_host_fp8_embedding_dummy_value_is_temporary(fail):
    adapter, _ = _make_adapter({})
    model = torch.nn.Module()
    model.ple = _VocabParallelEmbedding()
    model.ple.weight_scale = torch.nn.Parameter(torch.ones(1))
    table = model.ple.weight
    model.tokens = torch.nn.Embedding.from_pretrained(
        torch.empty_like(table, dtype=torch.float8_e5m2)
    )
    model.custom = _VocabParallelEmbedding()
    model.custom.weight.dummy_weight_value = 1.0
    model.other = torch.nn.Embedding(8, 4)
    model.meta = torch.nn.Embedding(8, 4, dtype=table.dtype, device="meta")
    model.lm_head = _ParallelLMHead()
    model.embedding = torch.nn.Module()
    model.embedding.weight = torch.nn.Parameter(torch.empty_like(table), requires_grad=False)
    result = SimpleNamespace(model=model)
    patcher, loader = _patch_dummy_loader()

    def load_weights(target, _config):
        assert target.ple.weight.dummy_weight_value == 0.0
        assert target.tokens.weight.dummy_weight_value == 0.0
        assert target.custom.weight.dummy_weight_value == 1.0
        for param in (
            target.ple.weight_scale,
            target.other.weight,
            target.meta.weight,
            target.lm_head.weight,
            target.embedding.weight,
        ):
            assert not hasattr(param, "dummy_weight_value")
        if fail:
            raise RuntimeError("dummy load failed")

    loader.return_value.load_weights.side_effect = load_weights
    with patcher:
        if fail:
            with pytest.raises(RuntimeError, match="dummy load failed"):
                adapter.prepare_rdma_target(result)
        else:
            assert adapter.prepare_rdma_target(result) is result
    loader.return_value.load_weights.assert_called_once_with(model, adapter.model_config)
    assert not hasattr(model.ple.weight, "dummy_weight_value")
    assert not hasattr(model.tokens.weight, "dummy_weight_value")
    assert model.custom.weight.dummy_weight_value == 1.0
