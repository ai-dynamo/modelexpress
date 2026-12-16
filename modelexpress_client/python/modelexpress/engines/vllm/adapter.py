# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM implementation of the ModelExpress engine adapter contract."""

from __future__ import annotations

import copy
from contextlib import nullcontext
import gc
import importlib.util
import inspect
import json
import logging
import os
import re
import tempfile
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Iterator

import torch

from ... import envs
from ...adapter import EngineAdapter
from ...accelerators import accelerator_backend_for
from ...load_strategy.context import LoadContext, LoadResult
from ...metadata.artifact_lifecycle import _is_loopback
from ...metadata.client_factory import create_metadata_client
from ...rank_utils import get_global_rank
from ...tensor_utils import adopt_hidden_tensors, capture_tensor_attrs, collect_module_tensors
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
    files: list[str], selected: list[str], distributed: bool
) -> list[str]:
    """Distributed RunAI ranks must stream the same union of selected files."""
    if not distributed or not torch.distributed.is_initialized():
        return selected
    from vllm.distributed import get_world_group

    group = get_world_group()
    selections = [None] * group.world_size
    torch.distributed.all_gather_object(
        selections, (files, selected), group=group.cpu_group
    )
    if any(original != files for original, _ in selections):
        return files
    needed = {path for _, subset in selections for path in subset}
    return [path for path in files if path in needed]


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
        if key not in {"memory_limit", "concurrency", "distributed"}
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

    def __init__(self, vllm_config, model_config):
        self.vllm_config = vllm_config
        self.model_config = model_config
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
            (cls.__module__, cls.__name__) in {
                ("vllm.models.kimi_k3.nvidia.ops.latent_moe_tail",
                 "KimiK3LatentMoETailOp"),
                ("vllm.v1.attention.ops.cp_common", "DirectCPWorkspace"),
            }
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

    def ignored_undiscovered_parameters(
        self, model: torch.nn.Module
    ) -> frozenset[str]:
        """Ignore direct ``meta`` parameters on modules where vLLM's
        ``no_init_weights`` stubbed out a modality tower or stage with
        ``StageMissingLayer`` (e.g. ``--language-model-only`` or ``PP > 1``)."""
        ignored: set[str] = set()
        for mod_name, mod in model.named_modules():
            has_stubbed_stage = any(
                child is not None and type(child).__name__ == "StageMissingLayer"
                for child in mod._modules.values()
            )
            if not has_stubbed_stage:
                continue
            for p_name, param in mod._parameters.items():
                if param is not None and param.device.type == "meta":
                    qual = f"{mod_name}.{p_name}" if mod_name else p_name
                    ignored.add(qual)
        return frozenset(ignored)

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
        return self._process_weights_after_loading(result)

    def after_rdma_receive(self, result: LoadResult) -> LoadResult:
        """Build target-local tensors derived from the received weights."""
        result = self._finalize_model_specific_weights(
            result, _VLLM_POST_RDMA_FINALIZER_NAMES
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
        self._last_loaded_weights = result.model.load_weights(
            _own_buffered_indexer_tensors(weights_iter, recorded)
        )
        _rewrite_indexer_wk_pairs(result.model, recorded)
        return result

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

        is_unused_weight = getattr(model, "is_unused_checkpoint_weight", None)
        rule_source = "vLLM model"
        if not callable(is_unused_weight) and _is_speculative_draft(
            self.vllm_config, self.model_config
        ):
            is_unused_weight = _legacy_draft_weight_rule(model)
            rule_source = "legacy vLLM MTP compatibility rule"
        if not callable(is_unused_weight):
            return loader._get_weights_iterator(model_uri, revision)

        # Once vLLM's RunAI loader accepts the model-owned rule, delegate the
        # entire selection path (including distributed agreement) to it.
        try:
            supports_rule = "is_unused_weight" in inspect.signature(
                loader._get_weights_iterator
            ).parameters
        except (TypeError, ValueError):
            supports_rule = False
        if supports_rule:
            return loader._get_weights_iterator(
                model_uri, revision, is_unused_weight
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
        if is_runai_obj_uri(model_uri) or filter_safetensors_files_by_weight_name is None:
            selected = _select_remote_weight_files(
                model_uri, files, is_unused_weight
            )
        else:
            selected = filter_safetensors_files_by_weight_name(
                files, is_unused_weight
            )
        selected = _converge_streamer_files(files, selected, loader._is_distributed)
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
    ) -> LoadResult:
        """Run selected model finalizers that vLLM normally calls in load_weights()."""

        if result.model is None:
            raise RuntimeError("vLLM RDMA post-load processing requires result.model")

        finalized_prefixes: list[str] = []
        with capture_tensor_attrs(self.accelerator_backend):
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
        tp_size = getattr(self.vllm_config.parallel_config, "tensor_parallel_size", 1)
        return (
            tp_size > 1
            and envs.MX_MS_DISTRIBUTED
        )

    def can_stream_cold_start_donor(self, ctx: LoadContext) -> bool:
        """True when this model can stream layer/chunk weights progressively."""
        if envs.MX_MODEL_URI:
            return False
        fmt = validate_cold_start_format()
        if fmt not in ("auto", "hf", "safetensors", "fastsafetensors", "instanttensor"):
            return False
        model_ref = getattr(self.model_config, "model_weights", None) or getattr(
            self.model_config, "model", ""
        )
        return isinstance(model_ref, str) and bool(model_ref)

    def load_streaming_donor(
        self,
        result: LoadResult,
        ctx: LoadContext,
    ) -> LoadResult:
        """Read local safetensors layer-by-layer with pinned host staging,
        run incremental post-load processing per completed unit, register newly
        finalized tensors with NIXL, and publish bounded byte-slice chunks."""
        if result.model is None:
            raise RuntimeError("vLLM streaming donor requires result.model")

        import struct
        from collections import defaultdict
        from safetensors import safe_open
        from vllm.model_executor.model_loader.base_loader import _has_online_quant
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

        from ...load_strategy.base import _init_nixl_manager, unpublish_metadata
        from ...metadata.publish import (
            promote_streaming_publication_to_ready,
            start_streaming_publication,
        )
        from ...streaming_fanout import slice_tensors_into_chunks

        if _has_online_quant(result.model):
            raise RuntimeError(
                "Online meta-deferred quantization is not supported by streaming donor"
            )

        disk_config = cold_start_load_config(self.load_config)
        native_loader = DefaultModelLoader(disk_config)
        init_ep = getattr(native_loader, "_init_ep_weight_filter", None)
        if callable(init_ep):
            init_ep(result.model, self.model_config)
        init_mm = getattr(native_loader, "_init_mm_encoder_only_weight_filter", None)
        if callable(init_mm):
            init_mm(result.model, self.model_config)

        init_new = getattr(DefaultModelLoader.Source, "init_new", None)
        if callable(init_new):
            primary_source = init_new(self.model_config, result.model)
        else:
            model_or_path = (
                getattr(self.model_config, "model_weights", None)
                or self.model_config.model
            )
            src_kwargs: dict[str, Any] = {
                "prefix": "",
                "fall_back_to_pt": getattr(
                    result.model, "fall_back_to_pt_during_load", True
                ),
                "allow_patterns_overrides": getattr(
                    result.model, "allow_patterns_overrides", None
                ),
            }
            if (
                "is_unused_weight"
                in inspect.signature(DefaultModelLoader.Source).parameters
            ):
                src_kwargs["is_unused_weight"] = getattr(
                    result.model, "is_unused_checkpoint_weight", None
                )
            primary_source = DefaultModelLoader.Source(
                model_or_path,
                getattr(self.model_config, "revision", None),
                **src_kwargs,
            )

        secondary_sources = list(getattr(result.model, "secondary_weights", ()) or ())
        all_sources = [primary_source, *secondary_sources]
        prepared_sources: list[tuple[Any, list[str]]] = []
        prep_params = list(inspect.signature(native_loader._prepare_weights).parameters)
        has_subfolder_arg = len(prep_params) >= 2 and prep_params[1] == "subfolder"

        for src in all_sources:
            if has_subfolder_arg:
                prep = native_loader._prepare_weights(
                    src.model_or_path,
                    getattr(src, "subfolder", None),
                    src.revision,
                    fall_back_to_pt=False,
                    allow_patterns_overrides=src.allow_patterns_overrides,
                )
            else:
                prep = native_loader._prepare_weights(
                    src.model_or_path,
                    src.revision,
                    fall_back_to_pt=False,
                    allow_patterns_overrides=src.allow_patterns_overrides,
                )
            shard_files = prep[1] if isinstance(prep, tuple) else prep
            if not shard_files or not all(
                isinstance(f, str) and f.endswith(".safetensors") and os.path.isfile(f)
                for f in shard_files
            ):
                raise RuntimeError(
                    "Progressive streaming donor requires local .safetensors shards "
                    "for primary and all secondary weight sources"
                )
            prepared_sources.append((src, list(shard_files)))

        # Initialize NIXL + publish INITIALIZING endpoint upfront so followers
        # exit cold_start.coordinate immediately and build their target layouts
        # and two-tier relay tree in parallel with our first shard read.
        if ctx.nixl_manager is None:
            listen_port = envs.MX_METADATA_PORT + ctx.port_offset + ctx.device_id
            ctx.nixl_manager = _init_nixl_manager(
                ctx.global_rank,
                ctx.device_id,
                "auto",
                listen_port,
                ctx.accelerator_backend,
            )
        grpc_server, hub, mx_source_id, _host = start_streaming_publication(
            mx_client=ctx.mx_client,
            nixl_manager=ctx.nixl_manager,
            worker_rank=ctx.worker_rank,
            device_id=ctx.device_id,
            identity=ctx.identity,
            worker_id=ctx.worker_id,
            accelerator=ctx.accelerator_backend.name,
            publication_namespace=ctx.publication_namespace,
            port_offset=ctx.port_offset,
        )

        try:
            # Map layer index -> (full_prefix, module) across standard & VL wrappers.
            layers_by_idx: dict[int, tuple[str, torch.nn.Module]] = {}
            engrams_by_idx: dict[int, tuple[str, torch.nn.Module]] = {}
            for mod_name, mod in result.model.named_modules():
                if (
                    mod_name == "layers" or mod_name.endswith(".layers")
                ) and isinstance(mod, torch.nn.ModuleList):
                    for idx, child in enumerate(mod):
                        if type(child).__name__ == "PPMissingLayer":
                            continue
                        prefix = f"{mod_name}.{idx}"
                        layers_by_idx[idx] = (prefix, child)
                        engram_child = getattr(child, "engram", None)
                        if isinstance(engram_child, torch.nn.Module):
                            engrams_by_idx[idx] = (f"{prefix}.engram", engram_child)

            # Parse lightweight 8-byte + JSON safetensors headers (~2 ms total)
            # across primary and secondary sources, grouping checkpoint tensors
            # into ordered module completion units.
            units_map: dict[
                tuple[int, int, int, str], list[tuple[str, str, str, int]]
            ] = defaultdict(list)
            for src, shard_files in prepared_sources:
                unused_fn = getattr(src, "is_unused_weight", None)
                src_prefix = getattr(src, "prefix", "") or ""
                for shard_path in shard_files:
                    with open(shard_path, "rb") as f:
                        (hdr_len,) = struct.unpack("<Q", f.read(8))
                        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                    for ckpt_name, info in hdr.items():
                        if ckpt_name == "__metadata__":
                            continue
                        if callable(unused_fn) and unused_fn(ckpt_name):
                            continue
                        offsets = info.get("data_offsets", (0, 0))
                        nbytes = int(offsets[1]) - int(offsets[0])
                        full_name = f"{src_prefix}{ckpt_name}"
                        unit_key = _classify_streaming_unit(full_name)
                        units_map[unit_key].append(
                            (src_prefix, shard_path, ckpt_name, nbytes)
                        )

            ordered_units = sorted(units_map.keys())
            pinned_cap = 64 * 1024 * 1024
            pinned_staging: torch.Tensor | None = None
            if torch.cuda.is_available():
                try:
                    pinned_staging = torch.empty(
                        pinned_cap, dtype=torch.uint8, pin_memory=True
                    )
                except Exception:
                    pinned_staging = None

            try:
                from vllm.model_executor.model_loader.mtp_validation import (
                    disable_mtp_completeness_check,
                )
            except ImportError:
                disable_mtp_completeness_check = None

            try:
                from vllm.model_executor.model_loader.reload.direct import (
                    direct_reload_enabled,
                    record_checkpoint_layout,
                    track_loaded_params,
                )
            except ImportError:
                direct_reload_enabled = lambda: False  # noqa: E731
                record_checkpoint_layout = None
                track_loaded_params = None

            try:
                from vllm.model_executor.model_loader.utils import (
                    maybe_retie_word_embeddings,
                )
            except ImportError:
                try:
                    from vllm.model_executor.model_loader.weight_utils import (
                        maybe_retie_word_embeddings,
                    )
                except ImportError:
                    maybe_retie_word_embeddings = None

            if direct_reload_enabled() and callable(track_loaded_params):
                track_loaded_params(result.model)

            layout_recorded = False

            def _ensure_checkpoint_layout_recorded() -> None:
                nonlocal layout_recorded
                if layout_recorded:
                    return
                with capture_tensor_attrs(self.accelerator_backend):
                    if callable(maybe_retie_word_embeddings):
                        maybe_retie_word_embeddings(result.model, self.model_config)
                    if direct_reload_enabled() and callable(record_checkpoint_layout):
                        record_checkpoint_layout(result.model)
                        req = result.model.__dict__.get("_required_params")
                        if isinstance(req, set):
                            result.model._loaded_params = set(req)
                layout_recorded = True

            processed_quant: set[torch.nn.Module] = set()
            processed_hooks: set[torch.nn.Module] = set()
            finalized_pre_rdma: set[torch.nn.Module] = set()
            published_names: set[str] = set()
            chunk_bytes = envs.MX_P2P_STREAM_CHUNK_BYTES

            local_tensors = _local_runtime_tensors(result.model)
            local_ids = {id(t) for t in local_tensors}

            def exclude(obj: object) -> bool:
                return id(obj) in local_ids or self._exclude_hidden_tensor_object(obj)

            # Launch an 8-thread 16 MiB pread background shard prefetcher in exact
            # ordered_units visit order so CPU Engram and mmap reads hit warm RAM
            # instead of serialized 4 KiB page faults.
            import concurrent.futures
            import threading

            prefetch_stop = threading.Event()
            ordered_shards: list[str] = []
            seen_shards: set[str] = set()
            for ukey in ordered_units:
                for _pfx, sp, _cn, _nb in units_map[ukey]:
                    if sp not in seen_shards:
                        seen_shards.add(sp)
                        ordered_shards.append(sp)

            def _prefetch_one_shard(path: str) -> None:
                if prefetch_stop.is_set():
                    return
                buf = bytearray(16 * 1024 * 1024)
                mv = memoryview(buf)
                try:
                    with open(path, "rb", buffering=0) as f:
                        while not prefetch_stop.is_set():
                            n = f.readinto(mv)
                            if not n:
                                break
                except Exception:
                    pass

            from contextlib import ExitStack

            hf_cfg = getattr(self.model_config, "hf_config", None)
            text_cfg = getattr(hf_cfg, "text_config", None)
            tied_emb = bool(
                getattr(hf_cfg, "tie_word_embeddings", False)
                or getattr(text_cfg, "tie_word_embeddings", False)
            )
            use_instanttensor = bool(
                envs.MX_INSTANT_TENSOR
                and importlib.util.find_spec("instanttensor") is not None
                and self.is_cuda_alike()
                and not tied_emb
                and not getattr(native_loader, "ep_filter_enabled", False)
            )

            prefetch_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="mx-stream-prefetch"
            )
            if not use_instanttensor:
                for sp_path in ordered_shards:
                    prefetch_pool.submit(_prefetch_one_shard, sp_path)

            shard_stack = ExitStack()
            open_shards: dict[str, Any] = {}

            def _get_open_shard(sp: str):
                sf = open_shards.get(sp)
                if sf is None:
                    sf = shard_stack.enter_context(
                        safe_open(sp, framework="pt", device="cpu")
                    )
                    open_shards[sp] = sf
                return sf

            def _iter_unit_weights(items: list[tuple[str, str, str, int]]):
                by_shard: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(
                    list
                )
                for pfx, sp, cn, nb in items:
                    by_shard[(pfx, sp)].append((cn, nb))
                for (pfx, sp), entries in by_shard.items():
                    sf = _get_open_shard(sp)
                    for cn, nb in entries:
                        t = sf.get_tensor(cn)
                        if (
                            pinned_staging is not None
                            and 0 < nb <= pinned_cap
                            and t.is_contiguous()
                            and "engram" not in cn.lower()
                        ):
                            raw_src = t.view(torch.uint8).reshape(-1)
                            dst = pinned_staging[: raw_src.numel()]
                            dst.copy_(raw_src)
                            t = dst.view(t.dtype).reshape(t.shape)
                        yield f"{pfx}{cn}", t

            def _publish_completed_unit(
                tier: int, layer_idx: int, sub_tier: int
            ) -> None:
                target_entry: tuple[str, torch.nn.Module] | None = None
                if tier == 1 and sub_tier == 0:
                    target_entry = engrams_by_idx.get(layer_idx)
                elif tier == 1 and sub_tier == 1:
                    target_entry = layers_by_idx.get(layer_idx)
                if target_entry is None:
                    return

                _ensure_checkpoint_layout_recorded()
                sub_prefix, sub_mod = target_entry

                # Keep an engram child isolated to its dedicated (1, layer_idx, 0)
                # unit so GPU layer weights streamed ahead of CPU Engram tables
                # can post-process and stream immediately without touching an
                # unloaded engram child.
                masked_engram: torch.nn.Module | None = None
                engram_pair = engrams_by_idx.get(layer_idx)
                if (
                    sub_tier == 1
                    and engram_pair is not None
                    and sub_mod._modules.get("engram") is engram_pair[1]
                ):
                    masked_engram = engram_pair[1]
                    sub_mod._modules["engram"] = None

                try:
                    _incremental_postprocess_submodule(
                        sub_mod,
                        self.model_config,
                        self.target_device,
                        self.accelerator_backend,
                        finalized_pre_rdma=finalized_pre_rdma,
                        processed_quant=processed_quant,
                        processed_hooks=processed_hooks,
                    )
                    adopt_hidden_tensors(
                        sub_mod, self.accelerator_backend, exclude=exclude
                    )
                    rel_tensors = collect_module_tensors(
                        sub_mod,
                        self.accelerator_backend,
                        preserve_local=local_tensors,
                        include_host_parameters=self.discovers_host_parameters(),
                    )
                finally:
                    if masked_engram is not None:
                        sub_mod._modules["engram"] = masked_engram

                new_unit_tensors = {
                    f"{sub_prefix}.{rel_name}": t
                    for rel_name, t in rel_tensors.items()
                    if f"{sub_prefix}.{rel_name}" not in published_names
                }
                if not new_unit_tensors:
                    return

                # Ensure GPU post-processing kernels have retired before RDMA READs.
                self.accelerator_backend.synchronize(ctx.device_id)
                meta_blob = ctx.nixl_manager.register_additional_tensors(
                    new_unit_tensors
                )
                chunks = slice_tensors_into_chunks(
                    new_unit_tensors,
                    ctx.device_id,
                    self.accelerator_backend,
                    chunk_bytes,
                )
                for chunk_slices in chunks:
                    hub.publish_chunk(chunk_slices, meta_blob, is_final=False)
                published_names.update(new_unit_tensors.keys())

            accumulated_loaded: set[str] | None = set()
            try:
                if use_instanttensor:
                    _ensure_checkpoint_layout_recorded()
                    key_to_unit: dict[str, tuple[int, int, int, str]] = {}
                    remaining_keys: dict[tuple[int, int, int, str], int] = defaultdict(
                        int
                    )
                    for ukey, uitems in units_map.items():
                        for pfx, _sp, cn, _nb in uitems:
                            fname = f"{pfx}{cn}"
                            # Count every shard occurrence (not just unique names)
                            # so overridden keys across shards never trigger early
                            # layer post-processing before the final shard writes.
                            key_to_unit[fname] = ukey
                            remaining_keys[ukey] += 1

                    weights_stream = self.build_instanttensor_weight_iter(
                        model=result.model
                    )
                    with ExitStack() as it_stack:
                        close_fn = getattr(weights_stream, "close", None)
                        if callable(close_fn):
                            it_stack.callback(close_fn)
                        it = iter(weights_stream)
                        exhausted = False
                        completed_batch: list[tuple[int, int, int, str]] = []
                        while not exhausted:
                            completed_batch.clear()

                            def _next_stream_batch():
                                nonlocal exhausted
                                for fname, tensor in it:
                                    yield fname, tensor
                                    ukey = key_to_unit.get(fname)
                                    if ukey is not None:
                                        rem_k = remaining_keys[ukey] - 1
                                        remaining_keys[ukey] = rem_k
                                        if rem_k == 0:
                                            completed_batch.append(ukey)
                                            if ukey[0] == 1:
                                                return
                                exhausted = True

                            mtp_ctx = (
                                disable_mtp_completeness_check()
                                if callable(disable_mtp_completeness_check)
                                else nullcontext()
                            )
                            with mtp_ctx:
                                self._last_loaded_weights = None
                                self.apply_weight_iter(result, _next_stream_batch())
                                unit_loaded = self._last_loaded_weights
                            if unit_loaded is None:
                                accumulated_loaded = None
                            elif accumulated_loaded is not None:
                                accumulated_loaded.update(unit_loaded)

                            for c_tier, c_lidx, c_sub, _c_tag in completed_batch:
                                _publish_completed_unit(c_tier, c_lidx, c_sub)
                else:
                    for unit_pos, (tier, layer_idx, sub_tier, tag) in enumerate(
                        ordered_units
                    ):
                        items = units_map[(tier, layer_idx, sub_tier, tag)]
                        mtp_ctx = (
                            disable_mtp_completeness_check()
                            if callable(disable_mtp_completeness_check)
                            and unit_pos + 1 < len(ordered_units)
                            else nullcontext()
                        )
                        with mtp_ctx:
                            self._last_loaded_weights = None
                            self.apply_weight_iter(result, _iter_unit_weights(items))
                            unit_loaded = self._last_loaded_weights
                        if unit_loaded is None:
                            accumulated_loaded = None
                        elif accumulated_loaded is not None:
                            accumulated_loaded.update(unit_loaded)

                        _publish_completed_unit(tier, layer_idx, sub_tier)
            finally:
                prefetch_stop.set()
                prefetch_pool.shutdown(wait=False, cancel_futures=True)
                open_shards.clear()
                shard_stack.close()

            # Validate loaded-parameter completeness across primary + secondary sources
            # and finalize root model (skipping already-processed submodules!).
            enable_track = getattr(native_loader, "enable_weights_track", None)
            if enable_track is None:
                enable_track = (
                    self.model_config.quantization is None
                    and accumulated_loaded is not None
                )
            track_fn = getattr(native_loader, "track_weights_loading", None)
            if enable_track and callable(track_fn):
                track_fn(
                    result.model,
                    accumulated_loaded,
                    quantized=self.model_config.quantization is not None,
                )

            _ensure_checkpoint_layout_recorded()
            if "_loaded_params" in result.model.__dict__:
                tracked = result.model.__dict__.pop("_loaded_params")
                if "_required_params" in result.model.__dict__:
                    result.model._required_params = tracked

            _incremental_finish_root_model(
                result.model,
                self.model_config,
                self.target_device,
                self.accelerator_backend,
                finalized_pre_rdma=finalized_pre_rdma,
                processed_quant=processed_quant,
                processed_hooks=processed_hooks,
            )
            self.accelerator_backend.synchronize(ctx.device_id)
            all_tensors = self.discover_tensors(result)
            ctx.tensors = all_tensors
            remaining = {
                k: v for k, v in all_tensors.items() if k not in published_names
            }
            if remaining:
                meta_blob = ctx.nixl_manager.register_additional_tensors(remaining)
                tail_chunks = slice_tensors_into_chunks(
                    remaining,
                    ctx.device_id,
                    self.accelerator_backend,
                    chunk_bytes,
                )
            else:
                meta_blob = ctx.nixl_manager.nixl_metadata
                tail_chunks = [[]]
            if not tail_chunks:
                tail_chunks = [[]]
            for idx_c, chunk_slices in enumerate(tail_chunks):
                hub.publish_chunk(
                    chunk_slices,
                    meta_blob,
                    is_final=(idx_c == len(tail_chunks) - 1),
                )

            promote_streaming_publication_to_ready(
                mx_client=ctx.mx_client,
                nixl_manager=ctx.nixl_manager,
                tensors=ctx.tensors,
                worker_rank=ctx.worker_rank,
                device_id=ctx.device_id,
                identity=ctx.identity,
                worker_id=ctx.worker_id,
                mx_source_id=mx_source_id,
                grpc_server=grpc_server,
                accelerator=ctx.accelerator_backend.name,
                ready_fn=ctx.source_ready_fn,
                publication_namespace=ctx.publication_namespace,
                accelerator_backend=self.accelerator_backend,
            )
            ctx.already_published_by_stream = True
            logger.info(
                "[Worker %d] Streaming donor finished: %d chunks, %d tensors published",
                ctx.global_rank,
                hub.chunks_published,
                len(ctx.tensors),
            )
            return result
        except BaseException as exc:
            hub.abort(str(exc))
            unpublish_metadata(ctx)
            raise


_STREAM_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def _classify_streaming_unit(ckpt_name: str) -> tuple[int, int, int, str]:
    """Group checkpoint tensor names into ordered module completion units."""
    if ckpt_name.startswith(
        ("vision.", "aligner.", "image_", "mtp.", "model.mtp.")
    ) or any(seg in ckpt_name for seg in (".vision.", ".aligner.", ".mtp.")):
        return (2, 0, 0, "tail")
    m = _STREAM_LAYER_RE.search(ckpt_name)
    if m is not None:
        layer_idx = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("engram.") or ".engram." in rest:
            return (1, layer_idx, 0, f"layers.{layer_idx}.engram")
        return (1, layer_idx, 1, f"layers.{layer_idx}")
    if any(
        tok in ckpt_name
        for tok in (
            "embed.",
            "embed_tokens.",
            "wte.",
            "wpe.",
            "tok_embeddings.",
            "word_embeddings.",
            "lm_head.",
            "output.",
        )
    ):
        return (0, 0, 0, "embed_head")
    return (2, 0, 0, "tail")


def _run_module_quant_and_hooks(
    root_module: torch.nn.Module,
    model_config,
    target_device: torch.device,
    *,
    finalized_pre_rdma: set[torch.nn.Module],
    processed_quant: set[torch.nn.Module],
    processed_hooks: set[torch.nn.Module],
) -> None:
    """Run vLLM pre-RDMA finalizers, quant_method post-processing, and module
    post-load hooks once per submodule in post-order without ever repeating."""
    from vllm.model_executor.layers.attention import is_deferred_attention_layer
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.utils import device_loading_context

    for _name, module in root_module.named_modules():
        if module not in finalized_pre_rdma:
            for finalizer_name in _VLLM_PRE_RDMA_FINALIZER_NAMES:
                fn = getattr(module, finalizer_name, None)
                if callable(fn):
                    fn()
                    finalized_pre_rdma.add(module)

    for _name, module in root_module.named_modules():
        if module in processed_quant:
            continue
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            loading_ctx = (
                device_loading_context(module, target_device)
                if quant_method.requires_device_loading
                else nullcontext()
            )
            with loading_ctx:
                shared_expert_loader = getattr(
                    module, "shared_expert_online_loader", None
                )
                if shared_expert_loader is not None:
                    shared_expert_loader.finalize(module)
                quant_method.process_weights_after_loading(module)
            if hasattr(module, "update_param_tp_status"):
                module.update_param_tp_status()
            processed_quant.add(module)

    def _children_first(mod: torch.nn.Module):
        quantized = isinstance(getattr(mod, "quant_method", None), QuantizeMethodBase)
        for child in () if quantized else mod.children():
            if child not in processed_hooks:
                processed_hooks.add(child)
                yield from _children_first(child)
        yield mod

    if root_module not in processed_hooks:
        processed_hooks.add(root_module)
        for mod in _children_first(root_module):
            if isinstance(mod, QuantizeMethodBase):
                continue
            hook = getattr(mod, "process_weights_after_loading", None)
            if callable(hook):
                dev = target_device if is_deferred_attention_layer(mod) else None
                with device_loading_context(mod, dev):
                    hook()


def _incremental_postprocess_submodule(
    submod: torch.nn.Module,
    model_config,
    target_device: torch.device,
    accelerator_backend,
    *,
    finalized_pre_rdma: set[torch.nn.Module],
    processed_quant: set[torch.nn.Module],
    processed_hooks: set[torch.nn.Module],
) -> None:
    with capture_tensor_attrs(accelerator_backend):
        _run_module_quant_and_hooks(
            submod,
            model_config,
            target_device,
            finalized_pre_rdma=finalized_pre_rdma,
            processed_quant=processed_quant,
            processed_hooks=processed_hooks,
        )


def _incremental_finish_root_model(
    model: torch.nn.Module,
    model_config,
    target_device: torch.device,
    accelerator_backend,
    *,
    finalized_pre_rdma: set[torch.nn.Module],
    processed_quant: set[torch.nn.Module],
    processed_hooks: set[torch.nn.Module],
) -> None:
    try:
        from vllm.model_executor.model_loader.reload.direct import (
            direct_reload_enabled,
            record_checkpoint_layout,
        )
    except ImportError:
        direct_reload_enabled = lambda: False  # noqa: E731
        record_checkpoint_layout = None
    try:
        from vllm.model_executor.model_loader.utils import (
            maybe_retie_word_embeddings,
        )
    except ImportError:
        try:
            from vllm.model_executor.model_loader.weight_utils import (
                maybe_retie_word_embeddings,
            )
        except ImportError:
            maybe_retie_word_embeddings = None

    with capture_tensor_attrs(accelerator_backend):
        if callable(maybe_retie_word_embeddings):
            maybe_retie_word_embeddings(model, model_config)
        if direct_reload_enabled() and callable(record_checkpoint_layout):
            record_checkpoint_layout(model)
        _run_module_quant_and_hooks(
            model,
            model_config,
            target_device,
            finalized_pre_rdma=finalized_pre_rdma,
            processed_quant=processed_quant,
            processed_hooks=processed_hooks,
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


def build_vllm_load_context(vllm_config, model_config) -> LoadContext:
    """Build a LoadContext from vLLM config objects."""

    from vllm.distributed import get_world_group

    from . import artifacts

    adapter = VllmAdapter(vllm_config, model_config)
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
