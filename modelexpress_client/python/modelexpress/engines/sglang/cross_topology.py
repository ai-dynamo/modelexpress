# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang model identity, loader policy and native installation hooks."""

from __future__ import annotations

import hashlib
import json
import logging

import torch

from modelexpress import envs
from modelexpress.cross_topology import close_source, transfer
from modelexpress.cross_topology.transfer import _rank_phase, receive_settings
from modelexpress.load_strategy.context import LoadResult

from .adapter import SglangAdapter, _get_sglang_parallel_context

logger = logging.getLogger(__name__)


def _serialized_mxfp4(checkpoint):
    if (
        checkpoint.get("quant_method") != "compressed-tensors"
        or checkpoint.get("format") != "mxfp4-pack-quantized"
        or checkpoint.get("quantization_status") != "compressed"
        or checkpoint.get("kv_cache_scheme") is not None
    ):
        return False
    groups = checkpoint.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        return False
    for group in groups.values():
        if not isinstance(group, dict):
            return False
        weights = group.get("weights")
        if (
            group.get("format", checkpoint["format"]) != checkpoint["format"]
            or group.get("input_activations") is not None
            or group.get("output_activations") is not None
            or not isinstance(weights, dict)
            or weights.get("num_bits") != 4
            or weights.get("type") != "float"
            or weights.get("strategy") != "group"
            or weights.get("group_size") != 32
            or weights.get("symmetric") is not True
            or weights.get("dynamic", False) is not False
        ):
            return False
    return True


def checkpoint_quantization(model_config):
    quantization = getattr(model_config, "quantization", None)
    config = model_config.hf_config
    checkpoint = getattr(config, "quantization_config", None)
    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        text_config = getattr(config, "text_config", None)
    nested = (
        text_config.get("quantization_config")
        if isinstance(text_config, dict)
        else getattr(text_config, "quantization_config", None)
    )
    if checkpoint is not None and nested is not None and checkpoint != nested:
        raise ValueError("conflicting root and text checkpoint quantization")
    if checkpoint is None:
        checkpoint = nested
    if quantization is None and not checkpoint:
        return None
    if isinstance(checkpoint, dict):
        if (
            quantization == "modelopt_fp4"
            and checkpoint.get("quant_method") in ("modelopt", "modelopt_fp4")
            and checkpoint.get("quant_algo") == "NVFP4"
            and checkpoint.get("kv_cache_scheme") in (None, "auto")
            and checkpoint.get("kv_cache_quant_algo") in (None, "auto")
        ):
            return quantization
        if quantization == "compressed-tensors" and _serialized_mxfp4(checkpoint):
            return quantization
    raise ValueError(
        "cross-topology POC supports unquantized, serialized ModelOpt NVFP4, "
        "or serialized compressed-tensors MXFP4 checkpoints"
    )


def load_cross_topology(model, load_config, model_config, device_config, raw_options):
    adapter = SglangAdapter(load_config, model_config, device_config)
    with _rank_phase(adapter, "checkpoint configuration"):
        if (
            getattr(load_config, "modelexpress_transport", "nixl") != "nixl"
            or envs.MX_LOAD_STRATEGY_CHAIN != "INFERENCE"
        ):
            raise ValueError(
                "SGLang cross-topology loading requires NIXL and INFERENCE"
            )
        if envs.MX_ARTIFACT_TRANSFER:
            raise ValueError(
                "MX_ARTIFACT_TRANSFER=1 is incompatible with MX_P2P_CROSS_TOPOLOGY"
            )
        native_identity = adapter.build_identity()
        config = model_config.hf_config
        # Each DP replica can have its own TP-sized world and bind the same ports.
        parallel = _get_sglang_parallel_context()
        dp_size = getattr(parallel, "num_dp_ranks", getattr(parallel, "dp_size", 1))
        if (
            dp_size != 1
            or native_identity.pipeline_parallel_size != 1
            or torch.distributed.get_world_size()
            != native_identity.tensor_parallel_size
        ):
            raise ValueError("cross-topology POC requires TP with PP=DP=1")
        options = json.loads(raw_options or "{}")
        if (
            not isinstance(options, dict)
            or options.get("role") not in ("source", "target")
            or not all(
                isinstance(options.get(k), str) and options[k]
                for k in ("checkpoint_revision", "group_id")
            )
        ):
            raise ValueError(
                "role, checkpoint_revision and unique group_id are required"
            )
        receive_settings(options)
        config_dict = config.to_dict()
        for key in ("_name_or_path", "_commit_hash", "transformers_version"):
            config_dict.pop(key, None)
        config_digest = hashlib.sha256(
            json.dumps(config_dict, sort_keys=True).encode()
        ).hexdigest()
        identity = {
            "schema": transfer._SCHEMA,
            "config_digest": config_digest,
            "checkpoint_revision": options["checkpoint_revision"],
            "group_id": options["group_id"],
            "model_dtype": str(model_config.dtype),
            "quantization": checkpoint_quantization(model_config),
        }

    # A worker can bind its own interface, but all ranks must enter the
    # same branch with the same checkpoint and receive policy.
    agreement = (identity, {k: v for k, v in options.items() if k != "bind_host"})
    if any(state != agreement for state in adapter.all_gather_state(agreement)):
        raise ValueError("checkpoint identity, role or policy differs across ranks")
    with _rank_phase(adapter, "previous checkpoint drain"):
        close_source(model)
    return _install(model, adapter, native_identity, options, identity)


def _install(model, adapter, native_identity, options, identity):
    result = LoadResult(value=model, model=model)
    if options["role"] == "source":
        result, capture = transfer.capture_native(
            adapter, result, native_identity.tensor_parallel_size, options
        )
        session = transfer._publish(capture, adapter, options, identity)
        session.attach(result.model)
    else:
        with (
            _rank_phase(adapter, "target receive"),
            transfer.receiving(adapter, options, identity) as stream,
        ):
            result = adapter.apply_weight_iter(result, iter(stream))
        del stream
        with _rank_phase(adapter, "target postprocessing"):
            result = adapter.after_weight_iter_load(result)
            torch.cuda.synchronize()
        logger.info(
            "CROSS_TOPOLOGY_INSTALLED rank=%d tp=%d",
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
        )
    return result.model.eval()
