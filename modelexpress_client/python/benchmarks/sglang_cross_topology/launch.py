# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test launcher: write exact final-weight digests on every SGLang rank.

Launch with the normal sglang.launch_server arguments. The local test settings
file selects a native-disk baseline or the opt-in cross-topology path.
"""

import json
import logging
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path

from modelexpress.cross_topology.capture import tensor_digest
from modelexpress.engines.sglang.adapter import SglangAdapter, is_sglang_draft_model
from modelexpress.engines.sglang.loader import MxModelLoader
from modelexpress.load_strategy.context import LoadResult

logger = logging.getLogger(__name__)
_original = MxModelLoader.load_model


def audited_load(self, *, model, model_config, device_config):
    import torch

    settings = json.loads(Path("/tmp/mx-test-settings.json").read_text())
    adapter = SglangAdapter(self.load_config, model_config, device_config)
    draft = is_sglang_draft_model(model_config)
    profile = None
    if not draft and settings.get("profile_loading"):
        from loading_profile import LoadingProfile

        profile = LoadingProfile()
    with profile.instrument() if profile else nullcontext():
        if settings["mode"] == "baseline":
            result = adapter.load_via_native(LoadResult(value=model, model=model)).model
        else:
            result = _original(
                self,
                model=model,
                model_config=model_config,
                device_config=device_config,
            )
        torch.cuda.synchronize()
    if draft:
        return result
    if profile:
        output = Path(settings["output"])
        output.mkdir(parents=True, exist_ok=True)
        (output / f"profile-{adapter.get_worker_rank()}.json").write_text(
            json.dumps(profile.payload(), indent=2)
        )
    logger.info("CROSS_TOPOLOGY_AUDIT native load complete; hashing final tensors")
    payload = {}
    for index, (name, tensor) in enumerate(result.named_parameters()):
        payload[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": tensor_digest(tensor),
        }
        if (index + 1) % 128 == 0:
            logger.info("CROSS_TOPOLOGY_AUDIT hashed_parameters=%d", index + 1)
    if settings.get("include_buffers"):
        payload.update(
            {
                f"buffer:{name}": {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "sha256": tensor_digest(tensor),
                }
                for name, tensor in result.named_buffers()
            }
        )
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    (output / f"rank-{adapter.get_worker_rank()}.json").write_text(
        json.dumps(payload, sort_keys=True)
    )
    return result


MxModelLoader.load_model = audited_load

if __name__ == "__main__":
    from modelexpress.engines.sglang.startup import prepare_launch

    sys.argv[1:] = prepare_launch(sys.argv[1:])
    runpy.run_module("sglang.launch_server", run_name="__main__")
