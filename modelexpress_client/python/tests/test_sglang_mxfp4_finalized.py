# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise finalized FlashInfer splits on CPU with byte-addressed fake reads."""

import ctypes
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from modelexpress.engines.sglang import expert_down, finalized
from modelexpress.engines.sglang import mxfp4_finalized as mxfp4
from modelexpress.engines.sglang.adapter import SglangAdapter
from modelexpress_rl.refit.reshard.types import UnsupportedReshard

PREFIX = "language_model.model.layers.1.mlp.experts"
ROOT = PREFIX.replace(".mlp.", ".block_sparse_moe.")


def checkpoint():
    shapes = {"dense": (1,)}
    for i in range(2):
        for key in ("w1", "w2", "w3"):
            for suffix, cols in (("weight_packed", 128), ("weight_scale", 8)):
                shapes[f"{ROOT}.{i}.{key}.{suffix}"] = (256, cols)
    return SimpleNamespace(shapes=shapes, dtypes=dict.fromkeys(shapes, torch.uint8))


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("packed", [True, False])
def test_transfer_and_finalize(monkeypatch, rank, packed):
    stream = checkpoint()
    shapes = mxfp4._shapes(2, 256, 256)
    raw = {}
    for k, shape in shapes.items():
        t = torch.empty(shape, dtype=mxfp4._dtype(k))
        t.view(torch.uint8).random_(0, 256)
        raw[f"{PREFIX}.{k}"] = t
    part = {
        "layout": mxfp4._layout(1),
        "agents": ["donor"],
        "device": 0,
        "regions": {n: [t.data_ptr(), t.nbytes] for n, t in raw.items()},
        "metadata": "YQ==",
    }
    if packed:
        arena = expert_down.pack_down(raw, layout=finalized.down_layout(raw))
        part["packed_down"] = expert_down.packed_manifest(arena)
    stream.gpu_parts = {0: part}
    stream.packed_down = packed
    layer = torch.nn.Module()
    params = {}
    for k, shape in mxfp4._shapes(2, 256, 128).items():
        t = torch.empty(shape, dtype=mxfp4._dtype(k))
        params[f"{PREFIX}.{k}"] = t
        if t.element_size() == 1:
            setattr(
                layer, k, torch.nn.Parameter(t.view(torch.uint8), requires_grad=False)
            )
    monkeypatch.setattr(mxfp4, "_layers", lambda *_: ({PREFIX: layer}, 2, 256, 128))
    monkeypatch.setattr(mxfp4, "_parameters", lambda *args, **kwargs: params)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    plan = mxfp4.Mxfp4Experts(torch.nn.Module(), stream, rank, 2)

    def read(peer, ranges, **kwargs):
        for src, dst, n, dev in ranges:
            assert dev == 0
            ctypes.memmove(dst, src, n)
        return ranges

    manager = Mock()
    manager.add_remote_agent.return_value = "donor"
    manager.post_read_batch.side_effect = read
    manager.await_read_batches.side_effect = lambda batches, **kw: (
        sum(r[2] for r in batches[0]),
        len(batches[0]),
        0,
    )
    stream.manager, stream.device = manager, "cpu"
    stream.max_batch_descriptors = 2
    plan.install(stream, None)
    assert all(
        len(call.args[1]) <= 2 for call in manager.post_read_batch.call_args_list
    )
    assert stream.shapes == {"dense": (1,)}
    adapter = Mock()
    result = object()
    plan.postprocess(adapter, result)
    assert layer._situ_routing_bias_bf16 is None
    adapter.after_weight_iter_load.assert_called_once_with(
        result, finalized_modules={PREFIX: layer}
    )
    for k in shapes:
        src = raw[f"{PREFIX}.{k}"].view(torch.uint8)
        dst = getattr(layer, k)
        assert dst.dtype == mxfp4._dtype(k)
        if k.startswith("w13"):
            src = src.chunk(2, 1)[rank]
        elif k == "w2_weight":
            src = src.chunk(2, 2)[rank]
        elif k == "w2_weight_scale":
            src = src.view(2, 2, 2, 512)[:, :, rank, :].reshape(2, 256, 4)
        assert torch.equal(src, dst.view(torch.uint8))


@pytest.mark.parametrize("case", ["missing", "extra", "dtype", "shape"])
def test_requires_complete_inputs(case):
    stream = checkpoint()
    key = f"{ROOT}.0.w2.weight_scale"
    if case == "missing":
        del stream.shapes[key]
    elif case == "extra":
        stream.shapes[f"{ROOT}.0.w2.bias"] = (1,)
    elif case == "dtype":
        stream.dtypes[key] = torch.int8
    else:
        stream.shapes[key] = (128, 4)
    with pytest.raises(UnsupportedReshard):
        mxfp4._inputs(stream, [PREFIX], 2, 256, 256)


def test_unsupported_topology_and_tiles():
    with pytest.raises(UnsupportedReshard):
        mxfp4.Mxfp4Experts(None, SimpleNamespace(gpu_parts={0: {}}), 0, 4)
    with pytest.raises(UnsupportedReshard):
        mxfp4._shapes(896, 3584, 192)
    with pytest.raises(ValueError):
        expert_down.down_halves(torch.empty(1, 128, 12), scale=True)


def test_postprocessing_skips_exact_modules_only(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Linear(1, 1))
    for layer in model:
        layer.quant_method = Mock()
    loader = SimpleNamespace(device_loading_context=lambda *a: nullcontext())
    monkeypatch.setitem(sys.modules, "sglang.srt.model_loader.loader", loader)
    adapter = SimpleNamespace(target_device="cpu")
    result = SimpleNamespace(model=model)
    call = SglangAdapter._process_weights_after_loading
    assert call(adapter, result, {"0": model[0]}) is result
    model[0].quant_method.process_weights_after_loading.assert_not_called()
    model[1].quant_method.process_weights_after_loading.assert_called_once_with(
        model[1]
    )
    with pytest.raises(RuntimeError, match="replaced"):
        call(adapter, result, {"0": model[1]})
    with pytest.raises(RuntimeError, match="missing"):
        call(adapter, result, {"2": model[1]})


@pytest.mark.parametrize("source_tp", [1, 2, 4])
def test_mxfp4_scale_tile_order_for_each_tp(source_tp):
    # A full-width expert has 96 scale columns, four per 512-byte tile.
    cols = 96 // source_tp
    tiles = torch.arange(cols // 4, dtype=torch.uint8).view(1, 1, -1, 1)
    scale = tiles.expand(1, 28, -1, 512).contiguous().view(1, 3584, cols)
    for rank in range(2):
        dest = torch.empty(1, 3584, cols // 2, dtype=torch.uint8)
        finalized._split_down(scale, dest, rank, scale=True)
        expected = tiles.chunk(2, dim=2)[rank].expand(1, 28, -1, 512)
        assert torch.equal(dest.view_as(expected), expected)
        assert not torch.equal(dest, scale.chunk(2, dim=2)[rank])


def test_shared_expert_storage_rejected():
    model = torch.nn.Linear(4, 4, bias=False)
    params = {"weight": model.weight}
    finalized.check_storage(model, params)
    model.register_buffer("view", model.weight[0])
    with pytest.raises(ValueError, match="aliased"):
        finalized.check_storage(model, params)


def test_mxfp4_rebound_after_read():
    plan = object.__new__(mxfp4.Mxfp4Experts)
    plan.layers = {PREFIX: SimpleNamespace(w13_weight=torch.empty(1))}
    plan.shapes = {"w13_weight": (1,)}
    plan.params = {f"{PREFIX}.w13_weight": torch.empty(1)}
    with pytest.raises(RuntimeError, match="rebound"):
        plan.postprocess(Mock(), object())


def test_alternative_checkpoint_names():
    stream = checkpoint()

    def remap(key):
        return (
            key.replace(ROOT, "stack.ffn.experts")
            .replace(".w1.", ".gate_proj.")
            .replace(".w2.", ".down_proj.")
            .replace(".w3.", ".up_proj.")
        )

    stream.shapes = {remap(k): v for k, v in stream.shapes.items()}
    stream.dtypes = dict.fromkeys(stream.shapes, torch.uint8)
    assert mxfp4._inputs(stream, ["stack.ffn.experts"], 2, 256, 256) == set(
        stream.shapes
    ) - {"dense"}
