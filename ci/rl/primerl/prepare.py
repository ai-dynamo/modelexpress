# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import json
import os
from pathlib import Path
import tomllib

from huggingface_hub import snapshot_download
import tomli_w
import torch

assert torch.cuda.device_count() == 2, "PrimeRL CI requires exactly two visible GPUs"
revision = "c97a910849ec6aa962add3dc253a0817d61c0210"
model = "PrimeIntellect/Qwen3-0.6B-Reverse-Text-SFT"
snapshot = snapshot_download(model, revision=revision, local_dir=f"/models/primerl-reverse-text-{revision}")
path = Path("tests/integration/configs/reverse-text/start.toml")
config = tomllib.loads(path.read_text())
assert config["model"]["name"] == model
assert config["max_steps"] == 15
config["ckpt"]["output_dir"] = "/checkpoints/reverse-text-modelexpress"
config["model"]["name"] = snapshot
config["weight_broadcast"].update(type="modelexpress", staging_buffer_bytes=1 << 30, staging_buffers_count=2)
config.setdefault("deployment", {}).update(
    type="single_node", num_train_gpus=1, num_infer_gpus=1,
)
path.write_text(tomli_w.dumps(config))
evidence = Path(os.environ["PYTEST_OUTPUT_DIR"]).parent
(evidence / "runtime.json").write_text(json.dumps({
    "primerl_tag": "v0.12.1",
    "primerl_sha": "d293fd0813c97d46ad3e4fe00655fa0c9b349eca",
    "mx_sha": os.environ["MX_TEST_SHA"],
    "model": model, "model_revision": revision,
    "versions": {name: importlib.metadata.version(name) for name in (
        "modelexpress", "torch", "vllm", "nixl", "verifiers", "renderers"
    )},
}, indent=2))
(evidence / "start.toml").write_text(path.read_text())
