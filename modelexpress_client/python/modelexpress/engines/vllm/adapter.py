# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM implementation of the ModelExpress engine adapter contract."""

from __future__ import annotations

import copy
from contextlib import nullcontext, suppress
import gc
import inspect
import json
import logging
import os
import re
import tempfile
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Iterator, Sequence

import torch

from ... import envs
from ...adapter import EngineAdapter
from ...accelerators import accelerator_backend_for
from ...load_strategy.context import LoadContext, LoadResult
from ...metadata.artifact_lifecycle import _is_loopback
from ...metadata.client_factory import create_metadata_client
from ...rank_utils import get_global_rank
from ...tensor_utils import (
    adopt_hidden_tensors,
    capture_tensor_attrs,
    collect_module_tensors,
    symmetric_memory_pointer_tables,
)
from .host_quantization import refresh_host_quantization_state
from .source_identity import build_source_identity

logger = logging.getLogger("modelexpress.engines.vllm.adapter")

_VLLM_PRE_RDMA_FINALIZER_NAMES = (
    # MegaMoE changes the model's tensor layout. It must run before tensor
    # discovery and RDMA registration so the target exposes the same regions
    # that the source published.
    "finalize_mega_moe_weights",
    # DeepSeek V4.1 permutes wq_b rows and wo_a columns (and their scales)
    # for FlashMLA mega attention. Native load_weights() runs it before quant
    # post-processing; the later model-level post-load hook is then a no-op.
    "finalize_mega_attn_weights",
)

_VLLM_POST_RDMA_FINALIZER_NAMES = (
    # DeepSeek V4 derives this tensor from hc_attn_fn. Unlike MegaMoE, it is
    # target-local and is not sent by RDMA, so it must be built only after
    # hc_attn_fn has received its real weight values.
    "finalize_mhc_broadcast_weights",
)

_SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"

# Registries on compilation_config that vLLM keys by layer name.
_LAYER_REGISTRY_FIELDS: tuple[str, ...] = (
    "static_forward_context",
    "static_all_moe_layers",
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def cold_start_expected_workers(vllm_config) -> int:
    parallel = vllm_config.parallel_config
    if getattr(parallel, "enable_elastic_ep", False):
        raise RuntimeError("MX cold start does not support elastic expert parallelism")
    for name in ("prefill_context_parallel_size", "decode_context_parallel_size"):
        if (getattr(parallel, name, 1) or 1) > 1:
            raise RuntimeError("MX cold start does not support context parallelism")
    expected = 1
    for name in (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "prefill_context_parallel_size",
    ):
        expected *= getattr(parallel, name, 1) or 1
    return expected

_PROCESS_LOCAL_HIDDEN_CLASSES = frozenset(
    {
        ("vllm.models.kimi_k3.nvidia.ops.latent_moe_tail", "KimiK3LatentMoETailOp"),
        ("vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar", "GemmRsAr"),
        ("vllm.models.common.ops.gemm_rs_ar", "GemmRsAr"),
        ("vllm.v1.attention.ops.dcp", "MLADCPManager"),
        ("vllm.v1.attention.ops.cp_common", "DirectCPWorkspace"),
    }
)


def _local_runtime_tensors(model: torch.nn.Module) -> list[torch.Tensor]:
    """Identify local attention and collective state by engine type."""
    tensors = []
    for module in model.modules():
        local_fields = {
            ("vllm.models.kimi_k3.nvidia.latent_moe_runner",
             "LatentMoERunner"): "_zero_residual",
            ("vllm.model_executor.models.kimi_k25_vit",
             "Rope2DPosEmbRepeated"): "freqs_cis",
        }
        for cls in type(module).__mro__:
            name = local_fields.get((cls.__module__, cls.__name__))
            if name is not None:
                tensor = getattr(module, name, None)
                if isinstance(tensor, torch.Tensor):
                    tensors.append(tensor)
        backend = getattr(module, "attn_backend", None)
        get_name = getattr(backend, "get_name", None)
        if not callable(get_name):
            continue
        fields = {
            "FLASHINFER_MLA": ("_multi_ctas_kv_counter_buffer",),
            "FLASHINFER_MLA_SPARSE": (
                "topk_indices_buffer", "_workspace_buffer",
            ),
            "FLASHINFER_MLA_SPARSE_SM120": (
                "topk_indices_buffer", "_workspace_buffer",
            ),
        }.get(get_name(), ())
        impl = getattr(module, "impl", None)
        for name in fields:
            tensor = getattr(impl, name, None)
            if isinstance(tensor, torch.Tensor):
                tensors.append(tensor)
    return tensors


@contextmanager
def _instanttensor_allocator_context() -> Iterator[None]:
    """Keep 20 MiB allocator segments reusable while loading InstantTensor weights."""
    if (
        not torch.cuda.is_initialized()
        or torch.cuda.memory.get_allocator_backend() != "native"
    ):
        yield
        return

    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    if getter is not None:
        original = getter()
    else:
        original = torch.cuda.memory._snapshot().get("allocator_settings", {}).get(
            "PYTORCH_CUDA_ALLOC_CONF", ""
        )
    match = re.search(r"\bmax_split_size_mb\s*:\s*(\d+)", original)
    if match is None or int(match.group(1)) != 20:
        yield
        return

    settings = original[: match.start(1)] + "21" + original[match.end(1) :]
    torch.cuda.memory._set_allocator_settings(settings)
    try:
        yield
    finally:
        torch.cuda.memory._set_allocator_settings(original)


def _is_speculative_draft(vllm_config, model_config) -> bool:
    """True for the draft pass of a speculative load.

    vLLM gives the draft ModelConfig runner="draft" and the target "generate".
    Reading runner_type avoids the ngram/custom_class case where the draft
    config aliases the target's.
    """
    if getattr(vllm_config, "speculative_config", None) is None:
        return False
    return getattr(model_config, "runner_type", None) == "draft"


def _legacy_draft_weight_rule(model) -> Callable[[str], bool] | None:
    """Bounded compatibility for MTP loaders predating model-owned hooks."""
    model_type = type(model)
    module = inspect.getmodule(model_type)
    if module is None or not module.__name__.startswith("vllm.model_executor.models."):
        return None
    identity = (module.__name__.rsplit(".", 1)[-1], model_type.__name__)
    if identity in {
        ("qwen3_5_mtp", "Qwen3_5MTP"),
        ("qwen3_5_mtp", "Qwen3_5MoeMTP"),
        ("qwen3_next_mtp", "Qwen3NextMTP"),
    }:
        # These legacy load_weights methods also consume the shared embedding/head.
        return lambda name: not name.startswith("mtp.") and not any(
            key in name for key in ("embed_tokens", "lm_head")
        )
    if identity not in {
        ("deepseek_mtp", "DeepSeekMTP"),
        ("glm4_moe_mtp", "Glm4MoeMTP"),
        ("glm4_moe_lite_mtp", "Glm4MoeLiteMTP"),
    }:
        return None
    # Reuse the installed loader's helper and config, including its draft overrides.
    select_layer = getattr(module, "get_spec_layer_idx_from_weight_name", None)
    config = getattr(model, "config", None)
    layers = getattr(config, "num_nextn_predict_layers", None)
    base = getattr(config, "num_hidden_layers", None)
    if (
        not callable(select_layer)
        or type(layers) is not int or layers <= 0
        or type(base) is not int or base < 0
    ):
        return None
    shared = {"lm_head.weight", "model.embed_tokens.weight"} if (
        model_type.__name__ == "Glm4MoeMTP"
    ) else set()
    return lambda name: name not in shared and select_layer(config, name) is None


def _target_shared_draft_prefixes(model, vllm_config) -> tuple[str, ...]:
    """Tensor-name prefixes vLLM swaps for the target's after an MTP draft loads.

    Mirrors the MTP branch of vLLM's proposer ``_maybe_share_embeddings`` /
    ``_maybe_share_lm_head``: a draft without ``has_own_embed_tokens`` always
    takes the target's embedding (single pipeline stage), and the base MTP
    proposer shares the target's ``lm_head`` and each ``shared_head.head``.
    Step3p5MTP is different: its proposer keeps each layer's own head (older
    vLLM releases do not mark this with ``has_own_lm_head``). Draft copies
    replaced by the base proposer are discarded, so they are neither served
    nor received over P2P; holding them for NIXL
    would pin memory vLLM frees to size the KV cache. EAGLE drafts carry the
    ``has_own_*`` attributes and are compared by content, so nothing is
    dropped for them.
    """
    prefixes: list[str] = []
    parallel = getattr(vllm_config, "parallel_config", None)
    if (
        not hasattr(model, "has_own_embed_tokens")
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
    ):
        prefixes.append("model.embed_tokens.")
    if not hasattr(model, "has_own_lm_head") and type(model).__name__ != "Step3p5MTP":
        prefixes.append("lm_head.")
        for name, module in model.named_modules():
            if name.endswith("shared_head") and hasattr(module, "head"):
                prefixes.append(f"{name}.head.")
    return tuple(prefixes)


def _read_local_json(directory: str, name: str) -> dict | None:
    """Read a JSON file by name from a local directory."""
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _read_json(model_uri: str, name: str) -> dict | None:
    """Read a JSON file by name from a local dir or object store.

    Returns the parsed JSON, or None if it cannot be read.
    """
    local = _read_local_json(model_uri, name)
    if local is not None:
        return local

    from runai_model_streamer import pull_files

    with tempfile.TemporaryDirectory() as tmp:
        # runai's allow_pattern is a glob matched against the full object key,
        # so a bare filename never matches; anchor it with a leading wildcard.
        pull_files(model_uri, tmp, allow_pattern=[f"*{name}"])
        for root, _dirs, files in os.walk(tmp):
            if name in files:
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    return json.load(handle)
    return None


def _read_local_json_near_shards(
    hf_weights_files: list[str], name: str
) -> dict | None:
    """Read a JSON file from the first resolved shard directory that has it.

    _prepare_weights has already resolved model_uri (which may be an HF repo id)
    to local shard paths, so the index sits next to them.
    """
    seen: set[str] = set()
    for shard in hf_weights_files:
        directory = os.path.dirname(shard)
        if not directory or directory in seen:
            continue
        seen.add(directory)
        found = _read_local_json(directory, name)
        if found is not None:
            return found
    return None


def _read_safetensors_index(model_uri: str) -> dict | None:
    """Read model.safetensors.index.json from a local dir or object store."""
    index = _read_json(model_uri, _SAFETENSORS_INDEX_NAME)
    if index is None:
        logger.warning(
            "safetensors index %s not found under %s; shard selection "
            "will fall back to streaming all shards",
            _SAFETENSORS_INDEX_NAME,
            model_uri,
        )
    return index


def _load_safetensors_index(
    model_uri: str,
    hf_weights_files: list[str],
) -> dict | None:
    """Read the checkpoint index, preferring the resolved shards' directory,
    then model_uri for shards the streamer hands back as object-store paths."""
    local = _read_local_json_near_shards(hf_weights_files, _SAFETENSORS_INDEX_NAME)
    return local if local is not None else _read_safetensors_index(model_uri)


def _select_remote_weight_files(
    model_uri: str,
    files: list[str],
    is_unused_weight: Callable[[str], bool],
) -> list[str]:
    """Use optional index metadata to skip wholly unused object-store shards.

    A missing, malformed, or incomplete index preserves the original file list.
    Unknown files are retained. The model-owned predicate is evaluated outside
    the metadata-error boundary so a broken model rule is never hidden.
    """
    try:
        index = _load_safetensors_index(model_uri, files)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("missing weight_map")
        names = [os.path.basename(path) for path in files]
        if len(set(names)) != len(names):
            raise ValueError("ambiguous shard basenames")
        for tensor_name, shard in weight_map.items():
            if (
                not isinstance(tensor_name, str)
                or not isinstance(shard, str)
                or not shard
                or shard != os.path.basename(shard)
                or shard in (".", "..")
            ):
                raise ValueError("invalid index entry")
        indexed = set(weight_map.values())
        if not indexed.issubset(names):
            raise ValueError("index references unresolved shards")
    except Exception as exc:
        logger.warning("Cannot select RunAI shards from checkpoint index: %s", exc)
        return files

    needed = {
        shard for name, shard in weight_map.items() if not is_unused_weight(name)
    }
    selected = [
        path
        for path in files
        if os.path.basename(path) not in indexed or os.path.basename(path) in needed
    ]
    return selected or files


def _converge_streamer_files(
    files: list[str] | None, selected: list[str] | None, distributed: bool
) -> list[str] | None:
    """Distributed RunAI ranks must stream the same union of selected files.

    A rank that failed to list or select its files passes ``None``; every rank
    then raises.
    """
    if not distributed or not torch.distributed.is_initialized():
        return selected
    from vllm.distributed import get_world_group

    group = get_world_group()
    selections = [None] * group.world_size
    torch.distributed.all_gather_object(
        selections, (files, selected), group=group.cpu_group
    )
    if any(original is None for original, _ in selections):
        raise RuntimeError("A distributed rank failed to list or select its streamer files")
    if any(original != files for original, _ in selections):
        return files
    needed = {path for _, subset in selections for path in subset}
    return [path for path in files if path in needed]


def _streams_across_ranks(loader) -> bool:
    """Whether vLLM's RunAI loader gathers and streams across the world group.

    As in the loader, a model built on a single pipeline stage streams alone.
    """
    if not getattr(loader, "_is_distributed", False) or not torch.distributed.is_initialized():
        return False
    try:
        from vllm.distributed import in_single_pp_stage
    except ImportError:
        return True
    return not in_single_pp_stage()


@contextmanager
def _fail_with_peers(distributed: bool):
    """When the block raises, join the peers' file gather with no files so they raise too."""
    try:
        yield
    except Exception:
        with suppress(RuntimeError):
            _converge_streamer_files(None, None, distributed)
        raise


def _own_buffered_indexer_tensors(
    weights: Iterator[tuple[str, torch.Tensor]],
    recorded: dict[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Copy and record FP8 indexer wk tensors, which vLLM pairs across calls.

    Streaming iterators may yield views into reused read buffers.
    """
    for name, tensor in weights:
        if ".indexer.wk." in name and "wk_weights" not in name and (
            (name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn)
            or "weight_scale" in name
        ):
            tensor = tensor.clone()
            recorded[name] = tensor
        yield name, tensor


def _pending_indexer_pairs(model: torch.nn.Module) -> Iterator[dict]:
    """Find buffers on the wrapper and the inner modules vLLM loads."""
    modules = model.modules() if isinstance(model, torch.nn.Module) else (model,)
    for module in modules:
        pending = getattr(module, "_pending_indexer_wk_fp8", None)
        if pending:
            yield pending


def _clear_pending_indexer_pairs(model: torch.nn.Module) -> None:
    for pending in _pending_indexer_pairs(model):
        logger.warning("Clearing pending FP8 indexer wk pairs: %s", sorted(pending))
        pending.clear()


def _rewrite_indexer_wk_pairs(model: torch.nn.Module, recorded: dict[str, torch.Tensor]) -> None:
    """Feed each streamed FP8 indexer wk weight again together with its scale.

    vLLM writes the fused ``wk_weights_proj`` shard only once both halves are
    buffered together, so a half the stream stranded would leave it unwritten.
    """
    _clear_pending_indexer_pairs(model)
    pairs: dict[str, dict[str, tuple[str, torch.Tensor]]] = {}
    for name, tensor in recorded.items():
        prefix = name.rsplit(".wk.", 1)[0]
        pairs.setdefault(prefix, {})["scale" if "weight_scale" in name else "weight"] = (name, tensor)
    pairs = {prefix: parts for prefix, parts in pairs.items() if "weight" in parts}
    incomplete = sorted(prefix for prefix, parts in pairs.items() if "scale" not in parts)
    if incomplete:
        raise RuntimeError(f"the stream lacks an FP8 indexer wk weight or scale: {incomplete}")
    if pairs:
        try:
            from vllm.model_executor.model_loader.mtp_validation import disable_mtp_completeness_check
        except ImportError:
            replay = nullcontext()
        else:
            replay = disable_mtp_completeness_check()
        with replay:
            model.load_weights(item for _prefix, parts in sorted(pairs.items()) for item in parts.values())
    if any(_pending_indexer_pairs(model)):
        raise RuntimeError("FP8 indexer wk pairs remain pending after the rewrite")


# Formats vLLM's DefaultModelLoader._prepare_weights accepts; anything else (a typo, or a
# format served by another loader such as runai_streamer) fails only once a worker reaches
# the disk fallback, as "Unknown load_format" without naming the variable.
COLD_START_FORMATS = frozenset(
    {"auto", "hf", "safetensors", "fastsafetensors", "instanttensor", "mistral", "pt", "npcache"}
)


def validate_cold_start_format() -> str:
    """Return ``MX_COLD_START_FORMAT``.

    Raises ``ValueError`` if vLLM's DefaultModelLoader cannot use it.
    """
    fmt = envs.MX_COLD_START_FORMAT
    if fmt not in COLD_START_FORMATS:
        raise ValueError(
            f"MX_COLD_START_FORMAT={fmt!r} is not a vLLM DefaultModelLoader format; "
            f"expected one of {sorted(COLD_START_FORMATS)}"
        )
    return fmt


def cold_start_load_config(load_config):
    """Copy of ``load_config`` with the load format of the disk fallback.

    ``MX_COLD_START_FORMAT`` (default ``auto``) selects the format. ``safetensors`` refuses
    ``.bin``/``.pt`` checkpoints, which ``auto`` would load through ``torch.load``.
    """
    disk_config = copy.copy(load_config)
    # ModelStreamer options are not accepted by the default checkpoint loader.
    extra_config = {
        key: value
        for key, value in (getattr(load_config, "model_loader_extra_config", None) or {}).items()
        if key not in {
            "memory_limit",
            "concurrency",
            "distributed",
            "cpu_weight_files",
            "cpu_memory_limit",
        }
    }
    _set_load_config_extra_config(disk_config, extra_config)
    fmt = validate_cold_start_format()
    try:
        disk_config.load_format = fmt
    except AttributeError:
        object.__setattr__(disk_config, "load_format", fmt)
    return disk_config


# Classes defined under these modules hold process-local communicator state.
# The torch entries stay narrow so helpers such as
# torch.distributed.checkpoint.stateful.Stateful are still scanned.
_DISTRIBUTED_MODULE_PREFIXES = (
    "vllm.distributed.",
    "torch.distributed.distributed_c10d.",
    "torch._C._distributed_c10d.",
    "torch.distributed._symmetric_memory.",
)


class VllmAdapter(EngineAdapter):
    """Adapter that maps strategy hooks onto vLLM's native loader APIs."""

    supports_adaptive_p2p = True

    def __init__(self, vllm_config, model_config, prefix=""):
        self.vllm_config = vllm_config
        self.model_config = model_config
        self.prefix = prefix
        # Resolve the MX name separately from vLLM's model-loading configuration.
        self._identity_model_config = copy.copy(model_config)
        self._identity_model_config.model = (
            envs.MX_MODEL_NAME_OVERRIDE or model_config.model
        )
        self.load_config = _native_load_config(vllm_config.load_config)
        self.target_device = self._resolve_target_device()
        self.accelerator_backend = accelerator_backend_for(self.target_device)

    def build_identity(self):
        return build_source_identity(self.vllm_config, self._identity_model_config)

    def get_worker_rank(self) -> int:
        return _get_vllm_worker_rank(self.vllm_config, self.target_device)

    def get_global_rank(self) -> int:
        return get_global_rank(self.target_device)

    def get_device_id(self) -> int:
        return _get_vllm_device_id(self.target_device)

    def get_target_device(self) -> torch.device:
        return self.target_device

    def is_cuda_alike(self) -> bool:
        from vllm.platforms import current_platform

        return bool(current_platform.is_cuda_alike())

    def all_gather_state(self, state) -> tuple[object, ...]:
        """Gather rank-local state through vLLM's CPU process group."""
        from vllm.distributed import get_world_group

        group = get_world_group()
        states = [None] * group.world_size
        torch.distributed.all_gather_object(
            states,
            state,
            group=group.cpu_group,
        )
        return tuple(states)

    def broadcast_state(self, state):
        """Broadcast rank-zero state through vLLM's world group."""
        from vllm.distributed import get_world_group

        return get_world_group().broadcast_object(state, src=0)

    @staticmethod
    def _exclude_hidden_tensor_object(obj: object) -> bool:
        """Keep K3 peer pointers, barriers, and collective workspaces local.

        Classes listed in _PROCESS_LOCAL_HIDDEN_CLASSES (K3 latent-MoE tail,
        GEMM-RS/AR, MLA DCP manager, direct CP workspaces) are matched by
        exact module and name anywhere in the MRO.

        Also keeps distributed process-group and communicator state local
        (GroupCoordinator, device communicators, custom all-reduce, symm_mem):
        their buffers hold peer-GPU memory, epochs, and rank-local pointers.
        Matches classes defined under vllm.distributed,
        torch.distributed.distributed_c10d, torch._C._distributed_c10d, or
        torch.distributed._symmetric_memory, with an MRO walk so subclasses
        defined outside those modules match too.
        """
        mro = type(obj).__mro__
        if any(
            (cls.__module__, cls.__name__) in _PROCESS_LOCAL_HIDDEN_CLASSES
            for cls in mro
        ):
            return True
        return any(
            isinstance(module := getattr(base, "__module__", None), str)
            and (module + ".").startswith(_DISTRIBUTED_MODULE_PREFIXES)
            for base in mro
        )

    def discovers_host_parameters(self) -> bool:
        return True

    def discover_tensors(self, result: LoadResult) -> dict[str, torch.Tensor]:
        """Collect transferable tensors while preserving process-local state."""
        if result.model is None:
            raise RuntimeError("vLLM tensor discovery requires result.model")
        local_tensors = _local_runtime_tensors(result.model)
        local_ids = {id(tensor) for tensor in local_tensors}

        def exclude(obj: object) -> bool:
            return id(obj) in local_ids or self._exclude_hidden_tensor_object(obj)

        adopt_hidden_tensors(
            result.model,
            self.accelerator_backend,
            exclude=exclude,
        )
        local_tensors += symmetric_memory_pointer_tables(result.model)
        tensors = collect_module_tensors(
            result.model,
            self.accelerator_backend,
            preserve_local=local_tensors,
            include_host_parameters=self.discovers_host_parameters(),
        )
        if _is_speculative_draft(self.vllm_config, self.model_config):
            prefixes = _target_shared_draft_prefixes(result.model, self.vllm_config)
            if prefixes:
                tensors = {
                    name: tensor
                    for name, tensor in tensors.items()
                    if not name.startswith(prefixes)
                }
        return tensors

    def begin_streaming_reload(self, result: LoadResult) -> None:
        if result.model is None:
            raise RuntimeError("vLLM streaming reload requires result.model")

        from vllm.config import set_current_vllm_config

        try:
            from vllm.model_executor.model_loader.reload import start_reload
        except ImportError:
            from vllm.model_executor.model_loader.reload import (
                initialize_layerwise_reload,
            )

            with set_current_vllm_config(self.vllm_config):
                initialize_layerwise_reload(result.model)
            return

        with set_current_vllm_config(self.vllm_config):
            start_reload(result.model)

    def end_streaming_reload(self, result: LoadResult) -> None:
        if result.model is None:
            return

        from vllm.config import set_current_vllm_config

        try:
            from vllm.model_executor.model_loader.reload import finish_reload
        except ImportError:
            from vllm.model_executor.model_loader.reload import (
                finalize_layerwise_reload,
            )

            with set_current_vllm_config(self.vllm_config):
                finalize_layerwise_reload(result.model, self.model_config)
            return

        with set_current_vllm_config(self.vllm_config):
            finish_reload(result.model, self.model_config, self.target_device)

    def abort_streaming_reload(self, result: LoadResult) -> None:
        if result.model is None:
            return

        try:
            from vllm.model_executor.model_loader.reload import lifecycle
            from vllm.model_executor.model_loader.reload.direct import (
                direct_reload_active,
            )
        except ImportError:
            self.end_streaming_reload(result)
            return

        if callable(direct_reload_active) and direct_reload_active(result.model) is True:
            # vLLM has no public direct-abort hook. Clear attempt state without
            # post-processing partial weights; the next strategy reloads in full.
            result.model.__dict__.pop("_direct_reload_begun", None)
            result.model.__dict__.pop("_loaded_params", None)
            lifecycle._weight_update_active = False
            return

        self.end_streaming_reload(result)

    def prepare_rdma_target(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM RDMA target preparation requires result.model")

        from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

        dummy_config = copy.copy(self.load_config)
        try:
            dummy_config.load_format = "dummy"
        except AttributeError:
            object.__setattr__(dummy_config, "load_format", "dummy")
        # DummyModelLoader rejects any model_loader_extra_config. The RDMA
        # target only allocates empty tensors, so strip the streamer-oriented
        # extra config (e.g. distributed / memory_limit) the source config may
        # carry. Rebind rather than mutate: the shared dict is still used by the
        # streamer fallback path.
        _set_load_config_extra_config(dummy_config, {})
        DummyModelLoader(dummy_config).load_weights(result.model, self.model_config)
        return result

    def before_rdma_receive(self, result: LoadResult) -> LoadResult:
        # Native vLLM load_weights() runs model-specific finalizers before
        # post-load processing. RDMA targets use the dummy loader, so run
        # those hooks before receiving tensors to expose the same target
        # tensor layout and hidden buffers that the source published.
        result = self._finalize_model_specific_weights(
            result, _VLLM_PRE_RDMA_FINALIZER_NAMES
        )
        # vLLM's model-level post-load hook also calls the target-local
        # finalizers. Their tensors are not sent by RDMA, so keep them out of
        # tensor discovery until after_rdma_receive builds them.
        with self._defer_model_specific_finalizers(
            result, _VLLM_POST_RDMA_FINALIZER_NAMES
        ):
            return self._process_weights_after_loading(result)

    def after_rdma_receive(self, result: LoadResult) -> LoadResult:
        """Build target-local tensors derived from the received weights."""
        # Native load_weights() builds these outside tensor capture, so a
        # source does not publish them. Keep them bare here as well, or a later
        # discovery on this worker would register tensors no source provides.
        result = self._finalize_model_specific_weights(
            result, _VLLM_POST_RDMA_FINALIZER_NAMES, capture_tensors=False
        )
        result = self._refresh_host_quantization_state(result)
        # Release idle post-processing storage after the receive is complete,
        # before later loaders (for example an MTP draft) allocate NCCL buffers.
        # Live tensors, including registered weight storage, stay allocated.
        self.accelerator_backend.synchronize()
        self.accelerator_backend.empty_cache()
        return result

    def apply_weight_iter(
        self,
        result: LoadResult,
        weights_iter: Iterator[tuple[str, torch.Tensor]],
    ) -> LoadResult:
        """Load streamed tensors, then replay owned FP8 indexer pairs together."""
        if result.model is None:
            raise RuntimeError("vLLM weight iterator loading requires result.model")
        recorded: dict[str, torch.Tensor] = {}
        _clear_pending_indexer_pairs(result.model)
        result.model.load_weights(_own_buffered_indexer_tensors(weights_iter, recorded))
        _rewrite_indexer_wk_pairs(result.model, recorded)
        return result

    def uses_main_checkpoint(self) -> bool:
        """Whether this draft reads the target's checkpoint at the same revision, as an MTP draft does."""
        if not _is_speculative_draft(self.vllm_config, self.model_config):
            return False
        target = getattr(self.vllm_config.speculative_config, "target_model_config", None)
        if target is None:
            return False

        def weights(config):  # the directory the weights load from, as vLLM resolves it
            return getattr(config, "model_weights", None) or getattr(config, "model", None)

        draft = weights(self.model_config)
        return (
            isinstance(draft, str) and bool(draft) and draft == weights(target)
            and getattr(self.model_config, "revision", None) == getattr(target, "revision", None)
        )

    def select_checkpoint_tensors(self, result: LoadResult, names: Sequence[str]) -> set[str] | None:
        """Drop tensors the model marks unused (an MTP draft keeps its own layers)
        and, with vLLM's EP weight filter on, the experts this rank does not own.

        None for a draft without such a rule: its share of the checkpoint is unknown."""
        is_unused = getattr(result.model, "is_unused_checkpoint_weight", None)
        draft = _is_speculative_draft(self.vllm_config, self.model_config)
        if not callable(is_unused) and draft:
            is_unused = _legacy_draft_weight_rule(result.model)
        if not callable(is_unused):
            if draft:
                return None
            is_unused = None
        local_expert_ids = self._local_expert_ids(result.model)
        if is_unused is None and local_expert_ids is None:
            return None
        if local_expert_ids is not None:
            from vllm.model_executor.model_loader.ep_weight_filter import should_skip_weight

        def wanted(name: str) -> bool:
            if is_unused is not None and is_unused(name):
                return False
            return local_expert_ids is None or not should_skip_weight(name, local_expert_ids)

        return {n for n in names if wanted(n)}

    def _local_expert_ids(self, model) -> set[int] | None:
        """The experts vLLM's own loader would read on this rank, or None for all."""
        if model is None:
            return None
        try:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

            loader = DefaultModelLoader(cold_start_load_config(self.load_config))
            init = getattr(loader, "_init_ep_weight_filter", None)
            if not callable(init):
                return None
            with set_current_vllm_config(self.vllm_config):
                init(model, self.model_config)
            return getattr(loader, "local_expert_ids", None)
        except Exception as e:
            logger.warning("EP weight filter unavailable, reading every expert: %s", e)
            return None

    def build_model_streamer_weight_iter(
        self,
        model_uri: str,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        from vllm.model_executor.model_loader.runai_streamer_loader import (
            RunaiModelStreamerLoader,
        )

        load_config = copy.copy(self.load_config)
        extra_config = dict(getattr(load_config, "model_loader_extra_config", None) or {})
        if self._model_streamer_distributed_enabled():
            extra_config["distributed"] = True
        _set_load_config_extra_config(load_config, extra_config)

        loader = RunaiModelStreamerLoader(load_config)
        revision = getattr(self.model_config, "revision", None)
        try:
            loader_params = inspect.signature(loader._get_weights_iterator).parameters
        except (TypeError, ValueError):
            loader_params = {}

        # Without the model's borrow rule, vLLM's RunAI loader clones every
        # CPU-staged tensor, even those the model copies before the next one.
        borrow = {}
        can_borrow_weight = getattr(model, "can_borrow_checkpoint_weight", None)
        if callable(can_borrow_weight) and "can_borrow_weight" in loader_params:
            borrow["can_borrow_weight"] = can_borrow_weight

        distributed = _streams_across_ranks(loader)
        if distributed:
            # List the checkpoint on every rank before any file or stream
            # collective, and have vLLM's loader reuse that listing, so a rank
            # that cannot list it fails its peers instead of out of step.
            with _fail_with_peers(distributed):
                files = loader._prepare_weights(model_uri, revision)
            _converge_streamer_files(files, files, distributed)
            loader._prepare_weights = lambda *_args: files

        is_unused_weight = getattr(model, "is_unused_checkpoint_weight", None)
        rule_source = "vLLM model"
        if not callable(is_unused_weight) and _is_speculative_draft(
            self.vllm_config, self.model_config
        ):
            is_unused_weight = _legacy_draft_weight_rule(model)
            rule_source = "legacy vLLM MTP compatibility rule"
        if not callable(is_unused_weight):
            return loader._get_weights_iterator(model_uri, revision, **borrow)

        # Once vLLM's RunAI loader accepts the model-owned rule, delegate the
        # entire selection path (including distributed agreement) to it.
        if "is_unused_weight" in loader_params:
            return loader._get_weights_iterator(
                model_uri, revision, is_unused_weight, **borrow
            )

        from vllm.model_executor.model_loader.weight_utils import (
            runai_safetensors_weights_iterator,
        )
        from vllm.transformers_utils.runai_utils import is_runai_obj_uri

        try:
            from vllm.model_executor.model_loader.weight_utils import (
                filter_safetensors_files_by_weight_name,
            )
        except ImportError:
            filter_safetensors_files_by_weight_name = None

        files = loader._prepare_weights(model_uri, revision)
        with _fail_with_peers(distributed):
            if is_runai_obj_uri(model_uri) or filter_safetensors_files_by_weight_name is None:
                selected = _select_remote_weight_files(
                    model_uri, files, is_unused_weight
                )
            else:
                selected = filter_safetensors_files_by_weight_name(
                    files, is_unused_weight
                )
        selected = _converge_streamer_files(files, selected, distributed)
        logger.info(
            "Streaming %d/%d safetensors shards selected by the %s",
            len(selected),
            len(files),
            rule_source,
        )
        return runai_safetensors_weights_iterator(
            selected, load_config.use_tqdm_on_load, loader._is_distributed
        )

    def build_instanttensor_weight_iter(
        self,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if model is None:
            raise RuntimeError("vLLM InstantTensor loading requires the initialized model")

        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

        # vLLM's DefaultModelLoader selects instanttensor_weights_iterator when
        # load_format == "instanttensor"; get_all_weights() resolves the model's
        # own safetensors (and any secondary sources). The iterator handles the
        # CUDA check and TP process group internally.
        load_config = copy.copy(self.load_config)
        try:
            load_config.load_format = "instanttensor"
        except AttributeError:
            object.__setattr__(load_config, "load_format", "instanttensor")

        loader = DefaultModelLoader(load_config)

        def weights():
            with _instanttensor_allocator_context():
                yield from loader.get_all_weights(self.model_config, model)

        return weights()

    def load_via_native(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM native loading requires result.model")

        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

        DefaultModelLoader(cold_start_load_config(self.load_config)).load_weights(
            result.model, self.model_config
        )
        return result

    def after_weight_iter_load(self, result: LoadResult) -> LoadResult:
        return self._finish_checkpoint_load(result)

    def after_native_load(self, result: LoadResult) -> LoadResult:
        return self._finish_checkpoint_load(result)

    def _finish_checkpoint_load(self, result: LoadResult) -> LoadResult:
        from vllm.model_executor.model_loader.base_loader import _has_online_quant

        if result.model is not None and _has_online_quant(result.model):
            self._release_loader_cache()
        return self._process_weights_after_loading(result)

    def reinit_for_retry(self, result: LoadResult) -> LoadResult:
        from vllm.model_executor.model_loader.utils import initialize_model

        stale_model = result.model
        if stale_model is None:
            raise RuntimeError("vLLM retry reinitialization requires result.model")
        result.value = None
        result.model = None
        self._unregister_model_layers(stale_model)
        # Native tensor aliases can retain child modules through weight-loader
        # callbacks beyond Python GC. Preserve shared parameterless caches,
        # such as rotary embeddings, while releasing the discarded weights.
        for module in list(stale_model.modules()):
            if module is stale_model or module._parameters:
                module.__dict__.clear()
        del module, stale_model
        gc.collect()
        self.accelerator_backend.empty_cache()
        logger.info(
            "[Worker %s] Re-initializing vLLM model after failed strategy",
            self.get_global_rank(),
        )
        with self.target_device:
            model = initialize_model(
                vllm_config=self.vllm_config,
                model_config=self.model_config,
                prefix=self.prefix,
            )
        return LoadResult(value=model, model=model, publishable=result.publishable)

    def _process_weights_after_loading(
        self,
        result: LoadResult,
    ) -> LoadResult:
        """Run the post-load steps of vLLM's ``BaseModelLoader.load_model``.

        ModelExpress loads through the standalone ``load_weights`` API, so it
        also runs the layerwise finalizer that native loading applies to online
        quantized models. Without it, post-load processing can receive Meta
        tensors.
        """
        if result.model is None:
            raise RuntimeError("vLLM post-load processing requires result.model")

        from vllm.model_executor.model_loader.base_loader import _has_online_quant
        from vllm.model_executor.model_loader.reload import (
            finalize_layerwise_processing,
        )
        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        with capture_tensor_attrs(self.accelerator_backend):
            if _has_online_quant(result.model):
                finalize_layerwise_processing(result.model, self.model_config)
            process_weights_after_loading(
                result.model,
                self.model_config,
                self.target_device,
            )
        return result

    def _release_loader_cache(self) -> None:
        """Release allocator blocks cached by online-quantized checkpoint loading.

        Native vLLM does this between ``load_weights`` and post-processing.
        RDMA target preparation skips it and releases the cache only after a
        successful receive.
        """
        gc.collect()
        self.accelerator_backend.empty_cache()

    def _refresh_host_quantization_state(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("vLLM RDMA post-load processing requires result.model")
        refresh_host_quantization_state(
            result.model, self.vllm_config, self.accelerator_backend
        )
        return result

    def _finalize_model_specific_weights(
        self,
        result: LoadResult,
        finalizer_names: tuple[str, ...],
        *,
        capture_tensors: bool = True,
    ) -> LoadResult:
        """Run selected model finalizers that vLLM normally calls in load_weights()."""

        if result.model is None:
            raise RuntimeError("vLLM RDMA post-load processing requires result.model")

        finalized_prefixes: list[str] = []
        capture = (
            capture_tensor_attrs(self.accelerator_backend)
            if capture_tensors
            else nullcontext()
        )
        with capture:
            for name, module in result.model.named_modules():
                # Some vLLM finalizers are model-level hooks that recursively
                # transform child layers. If a parent ran one, do not call another
                # matching hook on its descendants and risk duplicate repacking.
                if any(
                    _is_same_or_descendant(name, prefix)
                    for prefix in finalized_prefixes
                ):
                    continue

                module_finalized = False
                for finalizer_name in finalizer_names:
                    finalizer = getattr(module, finalizer_name, None)
                    if not callable(finalizer):
                        continue

                    logger.info(
                        "Running vLLM model finalizer %s on %s",
                        finalizer_name,
                        name or type(module).__name__,
                    )
                    finalizer()
                    module_finalized = True

                if module_finalized:
                    finalized_prefixes.append(name)
        return result

    @contextmanager
    def _defer_model_specific_finalizers(
        self,
        result: LoadResult,
        finalizer_names: tuple[str, ...],
    ) -> Iterator[None]:
        """Make selected model finalizers no-ops while post-load processing runs."""

        if result.model is None:
            raise RuntimeError("vLLM RDMA post-load processing requires result.model")

        deferred: list[tuple[torch.nn.Module, str]] = []
        try:
            for name, module in result.model.named_modules():
                for finalizer_name in finalizer_names:
                    if not callable(getattr(module, finalizer_name, None)):
                        continue

                    logger.debug(
                        "Deferring vLLM model finalizer %s on %s",
                        finalizer_name,
                        name or type(module).__name__,
                    )
                    module.__dict__[finalizer_name] = lambda: None
                    deferred.append((module, finalizer_name))
            yield
        finally:
            for module, finalizer_name in deferred:
                module.__dict__.pop(finalizer_name, None)

    def _resolve_target_device(self) -> torch.device:
        load_device = (
            self.vllm_config.device_config.device
            if self.load_config.device is None
            else self.load_config.device
        )
        return torch.device(load_device)

    def _unregister_model_layers(self, stale_model: torch.nn.Module | None) -> None:
        """Remove `stale_model`'s layers from vLLM's layer registries.

        The registries live on compilation_config, so dropping the model leaves
        its entries behind and the rebuild fails vLLM's duplicate-name check.
        Clearing them is wrong: one compilation_config is shared by every model
        built from a VllmConfig, so under MTP they also hold the live target's
        layers. Remove only what this model registered, matched by its own
        modules or the `layer_name` they registered under.

        Args:
            stale_model: Model being discarded, or None to clear outright.
        """
        owned_ids: set[int] = set()
        owned_names: set[str] = set()
        for module in stale_model.modules() if stale_model is not None else ():
            owned_ids.add(id(module))
            layer_name = getattr(module, "layer_name", None)
            if isinstance(layer_name, str):
                owned_names.add(layer_name)

        for attr in _LAYER_REGISTRY_FIELDS:
            registry = getattr(self.vllm_config.compilation_config, attr, None)
            if registry is None:
                continue
            if stale_model is None:
                registry.clear()
            else:
                _drop_owned_entries(attr, registry, owned_ids, owned_names)

    def _model_streamer_distributed_enabled(self) -> bool:
        parallel = self.vllm_config.parallel_config
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        # Prefill context-parallel ranks read the whole checkpoint, as TP ranks do.
        pcp_size = getattr(parallel, "prefill_context_parallel_size", 1) or 1
        return (
            tp_size * pcp_size > 1
            and envs.MX_MS_DISTRIBUTED
        )


def _native_load_config(load_config):
    """Keep MX discovery metadata out of native loader options without mutating config."""
    options = getattr(load_config, "model_loader_extra_config", None)
    if not isinstance(options, dict) or "modelexpress_artifact_ready_url" not in options:
        return load_config
    native_config = copy.copy(load_config)
    options = dict(options)
    options.pop("modelexpress_artifact_ready_url")
    _set_load_config_extra_config(native_config, options)
    return native_config


def _set_load_config_extra_config(load_config, extra_config: dict) -> None:
    try:
        load_config.model_loader_extra_config = extra_config
    except AttributeError:
        object.__setattr__(load_config, "model_loader_extra_config", extra_config)


def _is_same_or_descendant(name: str, prefix: str) -> bool:
    return prefix == "" or name == prefix or name.startswith(f"{prefix}.")


def _drop_owned_entries(
    attr: str,
    registry,
    owned_ids: set[int],
    owned_names: set[str],
) -> None:
    """Remove one compilation registry's entries belonging to a single model."""

    def is_owned(entry) -> bool:
        return id(entry) in owned_ids or (isinstance(entry, str) and entry in owned_names)

    if isinstance(registry, dict):
        for key in [k for k, v in registry.items() if is_owned(k) or is_owned(v)]:
            del registry[key]
    elif isinstance(registry, set):
        registry.difference_update({e for e in registry if is_owned(e)})
    elif isinstance(registry, list):
        registry[:] = [e for e in registry if not is_owned(e)]
    else:
        # A leftover entry only fails the rebuild's duplicate-name check, while
        # clearing blind could unregister a co-owner's layers.
        logger.warning(
            "compilation_config.%s is a %s, which cannot be filtered by owner; "
            "leaving it untouched",
            attr,
            type(registry).__name__,
        )


def _get_vllm_worker_rank(
    vllm_config: VllmConfig, target_device: torch.device
) -> int:
    """Return the vLLM model-shard key (torch.distributed world rank).

    Falls back to vllm_config.parallel_config.rank when torch.distributed is
    not initialised and the target device has no index (pre-init / bare-cuda
    test paths), so workers in the same DP still get distinct keys.
    """
    worker_rank = get_global_rank(target_device)
    if worker_rank == 0 and target_device.index is None:
        worker_rank = int(vllm_config.parallel_config.rank)
    logger.debug("vLLM worker rank: %d", worker_rank)
    return worker_rank


def _get_vllm_device_id(target_device: torch.device) -> int:
    """Return the local CUDA ordinal vLLM assigned to this worker."""
    if target_device.index is not None:
        device_id = int(target_device.index)
        logger.debug("Got vLLM device id from target_device: %d", device_id)
        return device_id

    from vllm.platforms import current_platform

    device_id = int(current_platform.current_device())
    logger.debug("Got vLLM device id from current_platform: %d", device_id)
    return device_id


def _int_attr(obj: object, name: str, default: int) -> int:
    value = getattr(obj, name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _uses_ray_executor(parallel_config) -> bool:
    if getattr(parallel_config, "use_ray", False) is True:
        return True
    backend = getattr(parallel_config, "distributed_executor_backend", None)
    return backend == "ray" or (
        isinstance(backend, type) and getattr(backend, "uses_ray", False) is True
    )


def _get_local_device_count() -> int:
    try:
        from vllm.platforms import current_platform
    except ImportError:
        current_platform = None
    if current_platform is not None:
        device_count = getattr(current_platform, "device_count", None)
        if callable(device_count):
            try:
                count = device_count()
            except RuntimeError:
                logger.debug("vllm current_platform.device_count() failed", exc_info=True)
            else:
                if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                    return count
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if isinstance(count, int) and count > 0:
            return count
    return 0


def _get_vllm_node_rank(
    parallel_config,
    *,
    global_rank: int,
    local_rank: int,
) -> int:
    """Resolve the node index for vLLM artifact matching.

    vLLM only populates ``parallel_config.node_rank`` for the ``mp`` executor;
    under Ray every node sees the default ``0``. Derive the node index from the
    worker's rank placement (flattened across DP replicas) so each node maps to
    its own rank slice in ``torch_compile_cache``.

    Assumes uniform, fully allocated nodes (all visible GPUs on each node are
    used by vLLM). Layouts where a node sees more GPUs than vLLM uses (for
    example, partial-GPU placement or separate-host DP without restricting
    ``CUDA_VISIBLE_DEVICES``) are out of scope and may not produce unique node
    ranks.
    """
    configured = _int_attr(parallel_config, "node_rank", 0)
    if configured != 0 or not _uses_ray_executor(parallel_config):
        return configured

    dp_size = max(_int_attr(parallel_config, "data_parallel_size", 1), 1)
    dp_rank = max(_int_attr(parallel_config, "data_parallel_rank", 0), 0)
    world_size = _int_attr(parallel_config, "world_size", 0)
    if world_size <= 0:
        tp_size = max(_int_attr(parallel_config, "tensor_parallel_size", 1), 1)
        pp_size = max(_int_attr(parallel_config, "pipeline_parallel_size", 1), 1)
        world_size = tp_size * pp_size

    dp_offset = dp_rank * world_size if dp_size > 1 and world_size > 0 else 0
    # Standard DP offsets torch.distributed rank by dp_offset; per-DP groups
    # (e.g. elastic EP) keep global_rank within [0, world_size).
    if dp_offset > 0 and global_rank < world_size:
        rank_within_dp = global_rank
        flat_rank = dp_offset + global_rank
    else:
        rank_within_dp = max(global_rank - dp_offset, 0)
        flat_rank = global_rank
    node_base_within_dp = max(rank_within_dp - local_rank, 0)
    node_base = flat_rank - local_rank
    if node_base <= 0:
        return 0

    # TODO: Derive node rank from Ray node/placement metadata instead of local
    # GPU count if nodes where vLLM uses fewer GPUs than are visible need to
    # be supported.
    ranks_per_node = _get_local_device_count()
    # Divide when on the first node of a DP replica (node_base_within_dp == 0,
    # e.g. multiple DP replicas on one node) or when evenly divisible by
    # ranks_per_node.
    if ranks_per_node > 0 and (
        node_base_within_dp == 0
        or (
            node_base_within_dp % ranks_per_node == 0
            and node_base % ranks_per_node == 0
        )
    ):
        return node_base // ranks_per_node
    return node_base


def _get_vllm_head_addr(parallel_config, *, node_rank: int) -> str | None:
    """Resolve the engine head address for readiness probes.

    vLLM defaults ``parallel_config.master_addr`` to ``127.0.0.1`` and only
    updates it for ``mp``. On non-head Ray nodes, ignore that loopback default
    so readiness falls back to ``data_parallel_master_ip`` or
    ``LWS_LEADER_ADDRESS`` instead of probing the headless worker's loopback.
    """
    master_addr = getattr(parallel_config, "master_addr", None)
    if not isinstance(master_addr, str):
        master_addr = None
    if not _uses_ray_executor(parallel_config) or node_rank == 0:
        return master_addr
    if master_addr and not _is_loopback(master_addr):
        return master_addr
    dp_master_ip = getattr(parallel_config, "data_parallel_master_ip", None)
    if isinstance(dp_master_ip, str) and dp_master_ip and not _is_loopback(dp_master_ip):
        return dp_master_ip
    return None


def build_vllm_load_context(vllm_config, model_config, prefix="") -> LoadContext:
    """Build a LoadContext from vLLM config objects."""

    from vllm.distributed import get_world_group

    from . import artifacts

    adapter = VllmAdapter(vllm_config, model_config, prefix)
    global_rank = adapter.get_global_rank()
    worker_rank = adapter.get_worker_rank()
    identity = adapter.build_identity()
    checkpoint_identity = type(identity)()
    checkpoint_identity.CopyFrom(identity)
    local_rank = int(get_world_group().local_rank)
    parallel_config = vllm_config.parallel_config
    node_rank = _get_vllm_node_rank(
        parallel_config,
        global_rank=global_rank,
        local_rank=local_rank,
    )
    head_addr = _get_vllm_head_addr(parallel_config, node_rank=node_rank)
    ctx = LoadContext(
        model_config=model_config,
        load_config=vllm_config.load_config,
        target_device=adapter.get_target_device(),
        global_rank=global_rank,
        worker_rank=worker_rank,
        local_rank=local_rank,
        device_id=adapter.get_device_id(),
        identity=identity,
        mx_client=create_metadata_client(worker_rank=worker_rank),
        worker_id=uuid.uuid4().hex[:8],
        checkpoint_identity=checkpoint_identity,
        node_rank=node_rank,
        head_addr=head_addr,
        adapter=adapter,
        accelerator_backend=adapter.accelerator_backend,
    )
    ctx.artifact_ready_fn = lambda: artifacts._vllm_health_ready(ctx)
    return ctx
