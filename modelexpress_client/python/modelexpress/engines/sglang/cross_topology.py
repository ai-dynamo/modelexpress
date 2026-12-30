# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang model identity, loader policy and native installation hooks."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import socket
import threading
from contextlib import closing, nullcontext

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


def _static_fp8_kv(scheme):
    # ModelOpt can declare static FP8 attention while serializing NVFP4
    # experts. SGLang initializes KV on both installation paths.
    return (
        isinstance(scheme, dict)
        and scheme.keys() == {"dynamic", "num_bits", "type"}
        and scheme["dynamic"] is False
        and scheme["num_bits"] == 8
        and scheme["type"] == "float"
    )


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
            and (
                checkpoint.get("kv_cache_scheme") in (None, "auto")
                or _static_fp8_kv(checkpoint.get("kv_cache_scheme"))
            )
            and checkpoint.get("kv_cache_quant_algo") in (None, "auto")
        ):
            return quantization
        if quantization == "compressed-tensors" and _serialized_mxfp4(checkpoint):
            return quantization
    raise ValueError(
        "cross-topology POC supports unquantized, serialized ModelOpt NVFP4, "
        "or serialized compressed-tensors MXFP4 checkpoints"
    )


def _target_policy(adapter, options):
    optimized = options.get("optimized_install", False)
    try:
        if type(optimized) is not bool:
            raise TypeError("optimized_install must be a JSON boolean")
        policy = dict(
            receive_settings(options),
            optimized_install=optimized,
            **transfer._features(options),
        )
    except (TypeError, ValueError) as exc:
        policy = {"error": str(exc)}
    states = adapter.all_gather_state(policy)
    for state in states:
        if "error" in state:
            raise ValueError(state["error"])
    if any(state != policy for state in states):
        raise ValueError("target receive settings differ across ranks")
    return optimized


def _try_selective_install(adapter, model, stream, quantization):
    from modelexpress_rl.refit.reshard.types import UnsupportedReshard

    from .expert_rows import ExpertRows, has_expert_inputs, plan_expert_rows
    from .selective_install import plan_install

    stream.wrap_rows = ExpertRows
    plan = windows = placement = finalized = None
    error = reason = None
    try:
        if stream.verify_checksums:
            raise UnsupportedReshard("whole-shard verification requested")
        if stream.share_adapter is not None and not stream.gpu_parts:
            # Node peers must consume an identical series of whole HF inputs.
            raise UnsupportedReshard("node sharing requires replicated inputs")
        if quantization is not None or has_expert_inputs(stream.shapes):
            rank, tp = adapter.get_global_rank(), torch.distributed.get_world_size()
            windows = plan_expert_rows(model, stream, quantization, rank, tp)
            if stream.gpu_parts and quantization == "compressed-tensors":
                from .mxfp4_finalized import Mxfp4Experts

                finalized = Mxfp4Experts(model, stream, rank, tp)
            if (
                quantization == "modelopt_fp4"
                and torch.device(stream.device).type == "cuda"
            ):
                from .nvfp4_placement import plan_nvfp4_placement

                try:
                    placement = plan_nvfp4_placement(
                        model,
                        stream,
                        windows,
                        rank,
                        tp,
                        batch_scales=stream.batch_scales,
                    )
                    if stream.gpu_parts and len(stream.gpu_parts) * 2 == tp:
                        from .nvfp4_finalized import (
                            FinalizedExperts,
                            _unused_prediction_inputs,
                        )

                        finalized = FinalizedExperts(
                            model,
                            placement,
                            stream.gpu_parts,
                            rank,
                            tp,
                            packed_down=stream.packed_down,
                        )
                        if stream.gpu_only and stream.host_inputs:
                            unused = _unused_prediction_inputs(
                                model, stream.host_inputs - finalized.replaced
                            )
                            logger.info(
                                "CROSS_TOPOLOGY skipped NextN inputs=%d", len(unused)
                            )
                            finalized.replaced.update(unused)
                except (ImportError, UnsupportedReshard) as exc:
                    logger.info("CROSS_TOPOLOGY keeping native expert copies: %s", exc)
        elif stream.shapes and all(
            dtype in (torch.float16, torch.bfloat16, torch.float32)
            for dtype in stream.dtypes.values()
        ):
            from sglang.srt.model_loader.weight_utils import default_weight_loader

            plan = plan_install(model, stream, default_weight_loader)
        else:
            raise UnsupportedReshard("unsupported loader or dtype")
    except UnsupportedReshard as exc:
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001
        # A peer must not enter the read phase after a local planning failure.
        error = f"{type(exc).__name__}: {exc}"
    if stream.share_adapter is not None and not finalized and windows:
        reason = "node sharing requires replicated inputs"
    if stream.gpu_only is True:
        replaced = finalized.replaced if finalized else set()
        missing = stream.host_inputs - replaced
        if missing and error is None:
            error = reason or (
                "gpu_only requires GPU coverage of every remaining checkpoint input"
                f" (first missing: {min(missing)})"
            )
    route = ("direct", 0)
    if windows:
        # Compare keys, not offsets. Each TP rank requests different rows.
        route = (
            "nvfp4_placement" if placement else "expert_rows",
            bool(placement and placement.scales),
            finalized.agents if finalized else None,
            hashlib.sha256(json.dumps(list(windows)).encode()).hexdigest(),
        )
    states = adapter.all_gather_state((error, reason, route))
    for failure, _, _ in states:
        if failure is not None:
            raise RuntimeError(f"selective installation planning failed: {failure}")
    reasons = [reason for _, reason, _ in states]
    if any(r is not None for r in reasons) or any(
        peer != route for _, _, peer in states
    ):
        if stream.gpu_only is True and stream.host_inputs:
            raise RuntimeError("gpu_only cannot fall back to missing GPU inputs")
        logger.info("CROSS_TOPOLOGY native fallback states=%s", states)
        return False
    if windows:
        # Keep the native iterator and quantization hooks. Only the receive
        # buffers shrink. The planner still uses the original source domains.
        if placement:
            stream.placement = placement
            windows = placement.windows
            logger.info(
                "CROSS_TOPOLOGY NVFP4 direct=%d staged=%d",
                len(placement.direct),
                len(placement.staged),
            )
        if finalized:
            # Node sharing enters a new collective at the first iterator step.
            # No peer may start it while another is unwinding a failed READ.
            with (
                _rank_phase(adapter, "finalized expert installation")
                if stream.share_adapter is not None
                else nullcontext()
            ):
                stream.finalized = finalized
                if stream.overlap_reads:
                    finalized.exclude_inputs(stream, placement)
                else:
                    finalized.install(stream, placement)
                if placement is None:
                    windows = {}
        stream.geometry = {}
        stream.windows = windows
        logger.info("CROSS_TOPOLOGY selective expert matrices=%d", len(windows))
        return False
    stream.install_direct(*plan)
    logger.info(
        "CROSS_TOPOLOGY direct install bytes=%d descriptors=%d padded_rows=%d",
        stream.transport.bytes_moved,
        len(plan[1]),
        sum(plan[2].values()),
    )
    return True


def _auto_options(options, native, config):
    allowed = {
        "optimized_install",
        "verify_checksums",
        "max_staging_bytes",
        "max_batch_bytes",
        "max_batch_descriptors",
        "max_manifest_bytes",
        "batch_scales",
        "prefetch",
    }
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError(
            "automatic admission rejects manual roles, endpoints and GPU donor options"
        )
    if native.expert_parallel_size != 1 or not native.model_name:
        raise ValueError("automatic admission requires a model name and EP1")
    revisions = {
        r.lower()
        for r in (
            envs.MX_CROSSTOP_REVISION,
            native.revision,
            getattr(config, "_commit_hash", None),
        )
        if r and re.fullmatch(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", r)
    }
    if len(revisions) != 1 or (
        envs.MX_CROSSTOP_REVISION and envs.MX_CROSSTOP_REVISION.lower() not in revisions
    ):
        raise ValueError("one pinned checkpoint revision is required")
    options = dict(options, checkpoint_revision=revisions.pop())
    options.setdefault("max_manifest_bytes", 256 * 1024**2)
    if (
        type(options["max_manifest_bytes"]) is not int
        or not 0 < options["max_manifest_bytes"] <= 256 * 1024**2
    ):
        raise ValueError("invalid manifest limit")
    if type(options.get("optimized_install", False)) is not bool:
        raise ValueError("optimized_install must be a JSON boolean")
    options["group_id"] = native.model_name
    return options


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
        auto = envs.MX_CROSSTOP
        if auto:
            options = _auto_options(options, native_identity, config)
        elif (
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
        if auto:
            # SGLang adds this serving limit. Keep the checkpoint's RoPE and position limits.
            config_dict.pop("context_len", None)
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
    agreement = (auto, identity, {k: v for k, v in options.items() if k != "bind_host"})
    if any(state != agreement for state in adapter.all_gather_state(agreement)):
        raise ValueError("checkpoint identity, role or policy differs across ranks")
    with _rank_phase(adapter, "previous checkpoint drain"):
        close_source(model)
    if not auto:
        return _install(model, adapter, native_identity, options, identity)

    from modelexpress.checkpoint_fanout import admission
    from modelexpress.metadata.publish import _get_worker_host

    checkpoint = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    identity["group_id"] = checkpoint
    options["group_id"] = checkpoint
    with admission(
        adapter,
        checkpoint,
        native_identity.tensor_parallel_size,
        json.dumps(options, sort_keys=True),
    ) as lease:
        if lease.cold:
            with _rank_phase(adapter, "listener address"):
                options.update(
                    role="source",
                    port=0,
                    bind_host=socket.gethostbyname(_get_worker_host()),
                )
        else:
            publication = lease.slot.pull_from_peer.publication
            identity["publication_id"] = publication.generation
            options.update(role="target", source_endpoints=list(publication.endpoints))
        return _install(model, adapter, native_identity, options, identity, lease)


def _install(model, adapter, native_identity, options, identity, lease=None):
    result = LoadResult(value=model, model=model)
    if options["role"] == "source":
        with _rank_phase(adapter, "source policy"):
            features = transfer._features(options)
            if (
                features["finalized_parameters"]
                and identity["quantization"] != "modelopt_fp4"
            ):
                raise ValueError("finalized_parameters requires ModelOpt NVFP4")
        cache_filter = None
        if features["gpu_only"] and features["finalized_experts"]:
            from .expert_rows import cache_input

            cache_filter = cache_input
        result, capture = transfer.capture_native(
            adapter,
            result,
            native_identity.tensor_parallel_size,
            options,
            cache_filter=cache_filter,
        )
        if features["finalized_experts"]:
            from .finalized import publish

            frozen_registrations = []
            with publish(
                result.model,
                adapter,
                identity,
                frozen_registrations,
                packed_down=features["packed_down"],
                finalized_parameters=features["finalized_parameters"],
            ) as publication:
                source = transfer._publish(
                    capture, adapter, options, dict(identity, finalized=publication)
                )
            # Frozen storage must never be handed to a serving engine that
            # can mutate, refit or offload it. Keep both registrations alive.
            logger.info("CROSS_TOPOLOGY frozen GPU donor ready")
            threading.Event().wait()
        else:
            source = transfer._publish(
                capture, adapter, options, identity, model=result.model
            )
            source.attach(result.model)
            if lease is not None:
                lease.publish(
                    source.generation, f"{options['bind_host']}:{source.server.port}"
                )
                source.on_close.callback(lease.lifetime.close)
    else:
        optimized = _target_policy(adapter, options)
        with (
            _rank_phase(adapter, "target receive"),
            transfer.receiving(adapter, options, identity) as stream,
        ):
            snapshot = transfer._feature(options, "finalized_parameters")
            if snapshot:
                from .nvfp4_finalized import install_snapshot

                install_snapshot(adapter, result.model, stream)
            elif not optimized or not _try_selective_install(
                adapter, result.model, stream, identity["quantization"]
            ):
                overlap = (
                    stream.finalized.overlap(stream)
                    if optimized and stream.overlap_reads is True and stream.finalized
                    else nullcontext()
                )
                with overlap, closing(iter(stream)) as inputs:
                    result = adapter.apply_weight_iter(result, inputs)
            finalized = (
                stream.finalized if transfer._finalized_enabled(options) else None
            )
        del stream
        with _rank_phase(adapter, "target postprocessing"):
            if snapshot:
                # Direct copies bypass model.load_weights, including its hook
                # that derives attention buffers before quantization.
                from .adapter import capture_tensor_attrs

                with capture_tensor_attrs(adapter.accelerator_backend):
                    result = adapter._post_load_weights(result)
            if finalized:
                result = finalized.postprocess(adapter, result)
            else:
                result = adapter.after_weight_iter_load(result)
            torch.cuda.synchronize()
        logger.info(
            "CROSS_TOPOLOGY_INSTALLED rank=%d tp=%d",
            adapter.get_worker_rank(),
            native_identity.tensor_parallel_size,
        )
    return result.model.eval()
