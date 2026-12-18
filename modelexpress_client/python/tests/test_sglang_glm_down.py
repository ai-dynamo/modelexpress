# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU parity and shape validation for TP4-to-TP8 packed down projections."""

import pytest
import torch
from modelexpress.engines.sglang import expert_down as down
from modelexpress.engines.sglang import finalized
from modelexpress.engines.sglang import glm_finalized as gpu


def test_packed_real_tile_geometry(monkeypatch):
    monkeypatch.setattr(gpu, "_PREFIXES", ("layer",))
    # A smaller weight and real scale tiles exercise different axis layouts.
    monkeypatch.setattr(
        gpu, "_SHAPES", {"w2_weight": (2, 3, 8), "w2_weight_scale": (256, 6144, 32)}
    )
    raw = {
        "layer.w2_weight": torch.arange(48, dtype=torch.uint8).view(2, 3, 8),
        "layer.w2_weight_scale": torch.randint(
            0, 256, (256, 6144, 32), dtype=torch.uint8
        ).view(torch.float8_e4m3fn),
    }
    layout = down.down_layout(gpu._PREFIXES, gpu._SHAPES)
    extra = down.pack_down(raw, layout=layout)
    pub = down.packed_manifest(extra)
    assert pub["bytes"] == sum(p.numel() for p in raw.values())
    parts = {
        i: {
            "regions": {k: [p.data_ptr(), p.numel()] for k, p in raw.items()},
            "packed_down": pub,
        }
        for i in range(4)
    }
    cursor = pub["addr"]
    for half in (0, 1):
        local = {
            k: torch.empty((*p.shape[:-1], p.shape[-1] // 2), dtype=p.dtype)
            for k, p in raw.items()
        }
        plan = down.PackedDown(parts, 6 + half, local, layout=layout, tp=4)
        for name, original in raw.items():
            src, dst, n, device = plan.read(name)
            assert (src, n, device) == (cursor, original.numel() // 2, 3)
            assert dst == local[name].data_ptr()
            slot = extra[down._ARENA].view(-1).narrow(0, src - pub["addr"], n)
            local[name].view(torch.uint8).view(-1).copy_(slot)
            cursor += n
            actual = local[name].view(torch.uint8)
            expected = torch.empty_like(actual)
            finalized._split_down(
                original.view(torch.uint8),
                expected,
                half,
                scale=name.endswith("_scale"),
            )
            assert torch.equal(actual, expected)
    assert cursor == pub["addr"] + pub["bytes"]


@pytest.mark.parametrize(
    "case",
    ["missing", "layout", "short", "overflow", "overlap", "dense", "rank", "target"],
)
def test_reject_invalid_layout(monkeypatch, case):
    monkeypatch.setattr(gpu, "_PREFIXES", ("a", "b"))
    monkeypatch.setattr(
        gpu, "_SHAPES", {"w2_weight": (2, 3, 8), "w2_weight_scale": (2, 3, 4)}
    )
    parts = {
        i: {
            "regions": {"w": [12, 24]},
            "packed_down": {"addr": 256, "bytes": 144, "layout": down._LAYOUT},
        }
        for i in range(4)
    }
    layout = down.down_layout(gpu._PREFIXES, gpu._SHAPES)
    local = {
        k: torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8)
        for k, shape in layout
    }
    assert (
        down.PackedDown(parts, 1, local, layout=layout, tp=4).read("a.w2_weight")[0]
        == 328
    )
    pub = parts[3]["packed_down"]
    rank = 1
    if case == "missing":
        del parts[3]["packed_down"]
    elif case == "layout":
        pub["layout"] = "other"
    elif case == "short":
        pub["bytes"] -= 1
    elif case == "overflow":
        pub["addr"] = 2**64 - 1
    elif case == "overlap":
        pub["addr"] = 20
    elif case == "dense":
        parts[3]["dense"] = {"addr": 399, "bytes": 20}
    elif case == "rank":
        rank = 8
    else:
        local["a.w2_weight"] = torch.empty(3)
    with pytest.raises(ValueError):
        down.PackedDown(parts, rank, local, layout=layout, tp=4)


def test_malformed_source(monkeypatch):
    monkeypatch.setattr(gpu, "_PREFIXES", ("a",))
    with pytest.raises(ValueError, match="invalid frozen"):
        down.pack_down(
            {"a.w2_weight": torch.zeros(2), "a.w2_weight_scale": torch.zeros(4)},
            layout=down.down_layout(gpu._PREFIXES, gpu._SHAPES),
        )
