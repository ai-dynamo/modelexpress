# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import ModuleType, SimpleNamespace
from urllib.parse import urlsplit

import pytest
import torch
from modelexpress_rl.inference.engines.vllm.stream_windows import (
    layer_windows,
    windowed_weights,
)


def test_layer_windows_group_decoder_layers_after_other_tensors():
    names = [
        "model.layers.3.mlp.experts.0.w",
        "lm_head.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.1.mlp.gate.weight",
        "vision_tower.blocks.0.wo.weight",
        "model.layers.2.input_layernorm.weight",
        "model.layers.10.mlp.gate.weight",
    ]

    assert layer_windows(names, 2) == [
        ["lm_head.weight", "vision_tower.blocks.0.wo.weight"],
        ["model.layers.0.self_attn.o_proj.weight", "model.layers.1.mlp.gate.weight"],
        ["model.layers.2.input_layernorm.weight", "model.layers.3.mlp.experts.0.w"],
        ["model.layers.10.mlp.gate.weight"],
    ]


def test_layer_windows_zero_disables_windowing():
    names = ["model.layers.1.w", "embed.weight", "model.layers.0.w"]
    assert layer_windows(names, 0) == [sorted(names)]


def test_layer_windows_rejects_negative_size():
    with pytest.raises(ValueError):
        layer_windows(["a"], -1)


class _Metadata:
    def __init__(self, name, value):
        self.name = name
        self.value = value


class _Chunks:
    def __init__(self, id, path, offsets, sizes):
        self.id, self.path, self.offsets, self.sizes = id, path, offsets, sizes

    @staticmethod
    def contiguous(id, path, offset, sizes):
        offsets = []
        for size in sizes:
            offsets.append(offset)
            offset += size
        return _Chunks(id, path, offsets, sizes)


def _install_fake_streamer(monkeypatch, files):
    events = []

    class Streamer:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("exit")

        def stream_files(self, requests, credentials, device, is_distributed):
            events.append(
                (
                    "stream",
                    [(r.id, r.path, list(r.offsets), list(r.sizes)) for r in requests],
                    device,
                    is_distributed,
                )
            )
            self._pending = [
                (r.id, i, (r.path, offset))
                for r in requests
                for i, offset in enumerate(r.offsets)
            ]

        def get_chunks(self):
            yield from reversed(self._pending)

    def prepare_request(fs, paths, credentials):
        events.append(("metadata", list(paths)))
        result = []
        for path in paths:
            header, tensors = files[path]
            result.append(
                (
                    header,
                    [_Metadata(name, value) for name, _, value in tensors],
                    [size for _, size, _ in tensors],
                )
            )
        return result

    by_location = {}
    for path, (header, tensors) in files.items():
        offset = header
        for name, size, value in tensors:
            by_location[(path, offset)] = (name, value)
            offset += size

    def create_torch_tensor(buffer, metadata):
        name, value = by_location[buffer]
        assert name == metadata.name
        return torch.tensor([value])

    root = ModuleType("runai_model_streamer")
    root.DistributedStreamer = Streamer
    root.FileChunks = _Chunks
    package = ModuleType("runai_model_streamer.safetensors_streamer")
    pytorch = ModuleType(
        "runai_model_streamer.safetensors_streamer.safetensors_pytorch"
    )
    pytorch.prepare_request = prepare_request
    pytorch.create_torch_tensor = create_torch_tensor
    package.safetensors_pytorch = pytorch
    root.safetensors_streamer = package
    monkeypatch.setitem(sys.modules, "runai_model_streamer", root)
    monkeypatch.setitem(
        sys.modules, "runai_model_streamer.safetensors_streamer", package
    )
    monkeypatch.setitem(
        sys.modules,
        "runai_model_streamer.safetensors_streamer.safetensors_pytorch",
        pytorch,
    )
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(
        is_cuda_alike=lambda: True, current_device=lambda: 3
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    return events


def test_windowed_weights_stream_each_window_once_with_exact_ranges(monkeypatch):
    files = {
        "s3://b/a.safetensors": (
            100,
            [
                ("model.layers.0.w", 10, 0.0),
                ("model.layers.1.w", 20, 1.0),
                ("embed.weight", 5, 9.0),
            ],
        ),
        "s3://b/b.safetensors": (
            50,
            [("model.layers.1.v", 7, 1.5), ("model.layers.2.w", 3, 2.0)],
        ),
    }
    events = _install_fake_streamer(monkeypatch, files)
    windows = [
        ["embed.weight"],
        ["model.layers.0.w", "model.layers.1.v", "model.layers.1.w"],
        ["model.layers.2.w"],
    ]

    loaded = list(windowed_weights(list(files), windows, is_distributed=True))

    assert [name for name, _ in loaded] == [
        "embed.weight",
        "model.layers.1.v",
        "model.layers.1.w",
        "model.layers.0.w",
        "model.layers.2.w",
    ]
    assert {n: t.item() for n, t in loaded}["model.layers.1.v"] == 1.5
    assert events == [
        "enter",
        ("metadata", list(files)),
        ("stream", [(0, "s3://b/a.safetensors", [130], [5])], "cuda:3", True),
        (
            "stream",
            [
                (0, "s3://b/a.safetensors", [100, 110], [10, 20]),
                (1, "s3://b/b.safetensors", [50], [7]),
            ],
            "cuda:3",
            True,
        ),
        ("stream", [(1, "s3://b/b.safetensors", [57], [3])], "cuda:3", True),
        "exit",
    ]


def test_windowed_weights_use_cpu_when_not_distributed(monkeypatch):
    files = {"s3://b/a.safetensors": (8, [("model.layers.0.w", 4, 1.0)])}
    events = _install_fake_streamer(monkeypatch, files)

    list(windowed_weights(list(files), [["model.layers.0.w"]], is_distributed=False))

    assert events[2][2:] == ("cpu", False)


def test_windowed_weights_reject_windows_that_do_not_cover_checkpoint(monkeypatch):
    files = {
        "s3://b/a.safetensors": (
            8,
            [("model.layers.0.w", 4, 1.0), ("model.layers.1.w", 4, 2.0)],
        )
    }
    events = _install_fake_streamer(monkeypatch, files)

    with pytest.raises(ValueError, match="windows"):
        list(windowed_weights(list(files), [["model.layers.0.w"]], is_distributed=True))
    assert not any(isinstance(e, tuple) and e[0] == "stream" for e in events)


@pytest.fixture
def path_style_s3(monkeypatch):
    objects = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = objects.get(urlsplit(self.path).path)
            if payload is None:
                self.send_error(404)
                return
            value = self.headers.get("Range")
            if value is None or not value.startswith("bytes="):
                self.send_error(400)
                return
            start, end = map(int, value.removeprefix("bytes=").split("-"))
            part = payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.send_header("ETag", '"test-etag"')
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
        monkeypatch.setenv("RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING", "0")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield objects
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.skipif(sys.platform != "linux", reason="ModelStreamer requires Linux")
@pytest.mark.parametrize("storage", ["local", "s3"])
def test_windowed_weights_real_streamer_across_shards_and_windows(
    monkeypatch, tmp_path, request, storage
):
    from safetensors.torch import save_file

    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(is_cuda_alike=lambda: False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    shards = [
        {
            "embed.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "model.layers.0.weight": torch.tensor([1.0, 2.0]),
            "model.layers.2.scale": torch.tensor([3.0], dtype=torch.bfloat16),
        },
        {
            "model.layers.0.bias": torch.tensor([4.0]),
            "model.layers.1.weight": torch.arange(4, dtype=torch.float16),
            "model.layers.2.weight": torch.tensor([5, 6], dtype=torch.int32),
        },
    ]
    paths = []
    expected = {}
    objects = request.getfixturevalue("path_style_s3") if storage == "s3" else None
    for index, tensors in enumerate(shards):
        path = tmp_path / f"shard-{index}.safetensors"
        save_file(tensors, str(path))
        if objects is None:
            paths.append(str(path))
        else:
            objects[f"/checkpoints/c/{path.name}"] = path.read_bytes()
            paths.append(f"s3://checkpoints/c/{path.name}")
        expected.update(tensors)
    windows = layer_windows(expected, 1)
    assert len(windows) == 4

    loaded = list(windowed_weights(paths, windows, is_distributed=False))

    assert len(loaded) == len(expected)
    assert {name for name, _ in loaded} == set(expected)
    cursor = 0
    for window in windows:
        assert {name for name, _ in loaded[cursor:cursor + len(window)]} == set(window)
        cursor += len(window)
    for name, tensor in loaded:
        assert tensor.device.type == "cpu"
        assert tensor.dtype == expected[name].dtype
        assert torch.equal(tensor, expected[name])


@pytest.mark.skipif(sys.platform != "linux", reason="ModelStreamer requires Linux")
def test_windowed_weights_reports_s3_metadata_read_failure(monkeypatch, path_style_s3):
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(is_cuda_alike=lambda: False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    weights = windowed_weights(
        ["s3://checkpoints/c/missing.safetensors"], [["weight"]], is_distributed=False
    )
    with pytest.raises(
        ValueError, match="ModelStreamer could not read safetensors metadata"
    ) as error:
        next(weights)
    assert "File access error" in str(error.value.__cause__)
