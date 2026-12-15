# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled layer replay for staged and streaming vLLM weight updates.

ModelExpress stages independent source slices and replays captured writes in order.
One reload plan materializes each owner before its first write, invokes native
post-load processing after its last dependency, and restores graph-bound storage.
Native finalization handles deferred attention after every layer has arrived.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import ExitStack, nullcontext, closing
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import ref

import torch
from modelexpress import envs
from modelexpress.accelerators import accelerator_backend_for
from modelexpress.engines.vllm.host_quantization import (
    refresh_host_quantization_state,
)
from modelexpress_rl.refit.reshard.geometry import (
    capture_weights,
    convert_source_weights,
    overlapping_destination_groups,
)
from modelexpress_rl.refit.reshard.slice_plan import _row_major_strides
from modelexpress_rl.refit.reshard.types import (
    CaptureResult,
    IncompleteRefit,
    RecordedCopy,
)
from modelexpress_rl.refit.timing import refit_span

from modelexpress_rl import envs as rl_envs
from modelexpress_rl.inference.staging import StagedDelta
from modelexpress_rl.inference.engines.vllm.inplace import (
    InPlaceInstaller,
    InPlaceUnsupported,
    Peers,
    xor_into,
    xor_restore,
)
from modelexpress_rl.inference.engines.vllm.surgical import (
    changed_since,
    module_groups,
)
from modelexpress_rl.inference.engines.vllm.stream_windows import (
    layer_windows,
    windowed_weights,
)

from modelexpress_rl.inference.engines.vllm.install_plan import (
    EngineInstallPlan,
    SourceInstallPlan,
    _EngineRuntimeBindings,
    _InputOwner,
    _InputSlot,
    _is_deferred_attention_layer,
)
from modelexpress_rl.inference.plan import (
    EngineCapabilities,
    EngineInstaller,
    PreparedArtifact,
    PreparedCheckpointArtifact,
    PreparedEngineTensors,
    PreparedRuntimeTensors,
    PreparedStreamingTensors,
    SourceReplayBatch,
)
from modelexpress_rl.inference.receiver import PreparedCheckpoint
from modelexpress_rl.utils import index_checkpoint_tensors

if TYPE_CHECKING:
    from modelexpress_rl.inference.streaming_checkpoint import StreamedCheckpoint
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig

logger = logging.getLogger("modelexpress_rl.inference.engines.vllm.installer")
_LAYERWISE_LOGGER = "vllm.model_executor.model_loader.reload.layerwise"


class _UnloadedLayerFilter(logging.Filter):
    """Count vLLM's per-layer warning for layers a delta leaves untouched."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg == "%s: Failed to load weights":
            self.count += 1
            return False
        return True


_MODULE_GETATTRIBUTE = torch.nn.Module.__getattribute__
_MODULE_GETATTR = torch.nn.Module.__getattr__
_MODULE_GET_SUBMODULE = torch.nn.Module.get_submodule
_MODULE_SETATTR = torch.nn.Module.__setattr__
_MODULE_REGISTER_PARAMETER = torch.nn.Module.register_parameter


def _rows_read(root: torch.Tensor, views) -> range | None:
    """The leading-dim rows of ``root`` that ``views`` read, when every one is a view
    of it and some rows go unread; otherwise ``None``."""
    if root.dim() == 0 or any(view._base is not root for view in views):
        return None
    row = root.stride(0)
    first = min(view.storage_offset() for view in views) // row
    last = max(
        view.storage_offset() + sum((size - 1) * stride for size, stride in zip(view.shape, view.stride()))
        for view in views
    ) // row
    if first == 0 and last == root.shape[0] - 1:
        return None
    return range(first, last + 1)


def _tensor_geometry(tensor):
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        tensor.data_ptr(),
    )


def _runtime_tensor_layout(module):
    return tuple(
        (registry, name, _tensor_geometry(tensor))
        for registry in ("_parameters", "_buffers")
        for name, tensor in getattr(module, registry).items()
        if tensor is not None
    )


def _validate_runtime_tensor_layout(path, module, layout):
    for registry, name, geometry in layout:
        tensor = getattr(module, registry).get(name)
        if (
            not isinstance(tensor, torch.Tensor)
            or getattr(module, name, None) is not tensor
            or _tensor_geometry(tensor) != geometry
        ):
            raise IncompleteRefit(
                f"runtime tensor {path}.{name} disappeared or changed storage/geometry"
            )


@dataclass(frozen=True)
class _AliasEdge:
    path: str
    parent: Module
    name: str
    child: Module


@dataclass(frozen=True)
class _ParameterAliases:
    root: Module
    owners: tuple[tuple[str, Module], ...]
    edges: tuple[_AliasEdge, ...] | None
    groups: tuple[tuple[tuple[Module, str], ...], ...]
    ties: tuple[tuple[tuple[Module, str], ...], ...]
    writers: tuple[tuple[Module, type], ...]
    attributes: tuple[tuple[type, str], ...]

    @cached_property
    def by_owner(self):
        """Share each complete tie group with every layer that can change it."""
        modules = {"": self.root}
        if self.edges is None:
            return None
        for edge in self.edges:
            modules[edge.path] = edge.child
        owners = iter(self.owners)
        groups_by_owner = {}
        for group in self.groups:
            named = tuple((next(owners)[0], module, leaf) for module, leaf in group)
            for module in dict.fromkeys(module for module, _ in group):
                groups_by_owner.setdefault(module, []).append(named)
        return {
            module: _compile_parameter_aliases(self.root, groups, modules)
            for module, groups in groups_by_owner.items()
        }


def _compile_parameter_aliases(model, groups, modules) -> _ParameterAliases:
    groups = tuple(groups)
    owners, edges, full_groups, ties, writers, attributes = [], {}, [], [], {}, {}
    visited_paths = set()
    complete_paths = modules.get("") is model
    for group in groups:
        if len(group) < 2:
            continue
        slots = {}
        full_groups.append(tuple((module, leaf) for _, module, leaf in group))
        for path, module, leaf in group:
            owners.append((path, module))
            if modules.get(path) is not module:
                complete_paths = False
            slots.setdefault((id(module), leaf), (module, leaf))
            writers.setdefault(id(module), (module, type(module)))
            attributes.setdefault((type(module), leaf), None)
            pending = []
            if (
                type(path) is not str
                or path.startswith(".")
                or path.endswith(".")
                or ".." in path
            ):
                parent_path = ""
                for name in path.split(".") if path else ():
                    child_path = f"{parent_path}.{name}" if parent_path else name
                    pending.append((parent_path, name, child_path))
                    parent_path = child_path
                pending.reverse()
            else:
                child_path = path
                while child_path and child_path not in visited_paths:
                    parent_path, _, name = child_path.rpartition(".")
                    pending.append((parent_path, name, child_path))
                    child_path = parent_path
            for parent_path, name, child_path in reversed(pending):
                if parent_path not in modules or child_path not in modules:
                    complete_paths = False
                    break
                parent, child = modules[parent_path], modules[child_path]
                key = (id(parent), name)
                edge = edges.get(key)
                if edge is None:
                    edges[key] = _AliasEdge(child_path, parent, name, child)
                elif edge.child is not child:
                    complete_paths = False
                visited_paths.add(child_path)
        if len(slots) > 1:
            ties.append(tuple(slots.values()))
    return _ParameterAliases(
        model,
        tuple(owners),
        tuple(edges.values()) if complete_paths else None,
        tuple(full_groups),
        tuple(ties),
        tuple(writers.values()),
        tuple(attributes),
    )


def _has_descriptor(cls, name):
    for base in cls.__mro__:
        if name in base.__dict__:
            return hasattr(type(base.__dict__[name]), "__get__")
    return False


def _standard_lookup_containers(attributes):
    try:
        return (
            type(attributes.get("_parameters")) is dict
            and type(attributes.get("_buffers")) is dict
            and type(attributes.get("_modules")) is dict
        )
    except StopIteration as error:
        # Preserve the failure classification used by preparation retries.
        raise RuntimeError("generator raised StopIteration") from error


def _standard_module_access(module, name, checked_classes, checked_attributes):
    cls = type(module)
    if cls not in checked_classes:
        if (
            cls.__getattribute__ is not _MODULE_GETATTRIBUTE
            or getattr(cls, "__getattr__", None) is not _MODULE_GETATTR
        ):
            return False
        checked_classes.add(cls)
    key = (cls, name)
    if key not in checked_attributes:
        if _has_descriptor(cls, name):
            return False
        checked_attributes.add(key)
    # Custom lookup containers can also make repeated attribute reads dynamic.
    attributes = object.__getattribute__(module, "__dict__")
    return _standard_lookup_containers(attributes)


def _standard_parameter_writes(aliases: _ParameterAliases) -> bool:
    from torch.nn.modules.module import _global_parameter_registration_hooks

    if _global_parameter_registration_hooks:
        return False
    checked = set()
    for module, cls in aliases.writers:
        attributes = object.__getattribute__(module, "__dict__")
        if (
            type(module) is not cls
            or "register_parameter" in attributes
            or not _standard_lookup_containers(attributes)
        ):
            return False
        if cls not in checked:
            if (
                cls.__setattr__ is not _MODULE_SETATTR
                or cls.register_parameter is not _MODULE_REGISTER_PARAMETER
                or cls.__getattribute__ is not _MODULE_GETATTRIBUTE
                or getattr(cls, "__getattr__", None) is not _MODULE_GETATTR
            ):
                return False
            checked.add(cls)
    if any(_has_descriptor(cls, name) for cls, name in aliases.attributes):
        return False
    # Recheck ordinary registries without repeating custom truth callbacks.
    hooks = torch.nn.modules.module._global_parameter_registration_hooks
    if type(hooks) is dict or type(hooks) is OrderedDict:
        return not hooks
    return hooks is _global_parameter_registration_hooks


def _reserve_runtime_buffer_slots(model: Module, layerwise_info) -> None:
    """Keep late-created kernel buffers registered while PWAL runs again."""
    for layer in model.modules():
        info = layerwise_info.get(layer)
        if info is None or info.kernel_tensors is None:
            continue
        _, buffers = info.kernel_tensors
        for name, buffer in buffers.items():
            if name in layer._buffers:
                continue
            if hasattr(layer, name):
                raise IncompleteRefit(
                    f"{type(layer).__name__}.{name} conflicts with a runtime buffer"
                )
            layer.register_buffer(name, buffer)


_PENDING_FP8_INDEXER_WK = "_pending_indexer_wk_fp8"


def _clear_pending_fp8_indexer_wk(model: Module) -> None:
    pending = getattr(model, _PENDING_FP8_INDEXER_WK, None)
    if pending:
        logger.warning(
            "Discarding stale FP8 indexer wk entries before reload: %s", sorted(pending)
        )
        pending.clear()


def _require_no_pending_fp8_indexer_wk(model: Module) -> None:
    pending = getattr(model, _PENDING_FP8_INDEXER_WK, None)
    if pending:
        raise IncompleteRefit(
            f"FP8 indexer wk weight and scale pairs left pending after reload: {sorted(pending)}"
        )


def _tensor_parallel_peers() -> Peers | None:
    """The tensor-parallel ranks of this pipeline stage, which share staged bytes."""
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
    except (ImportError, AssertionError):
        return None
    if group.world_size == 1:
        return None

    def agree(flags: torch.Tensor) -> torch.Tensor:
        agreed = flags.clone()
        torch.distributed.all_reduce(
            agreed, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        return agreed

    return Peers(
        group.rank_in_group,
        group.world_size,
        lambda tensor: group.all_gather(tensor, dim=0),
        agree,
    )


class _VllmInstaller(EngineInstaller):
    """Capture engine load geometry and run native vLLM installation.

    Own the captured source plan and enter vLLM's graph-safe reload window. Delegate
    ordered write progress and owner processing to the plan's execution, and bounded
    batch lifetime to the streaming artifact. Preserve graph-bound storage while
    vLLM performs its native post-load processing and finalization.
    """

    def __init__(
        self,
        *,
        model: Module,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        device: torch.device,
        convert_native_to_hf: Callable[[dict], dict] | None = None,
        runtime_tensors: dict[str, torch.Tensor] | None = None,
        install_through_loader: bool = False,
    ) -> None:
        self._model = model
        self._vllm_config = vllm_config
        self._model_config = model_config
        self._device = device
        self._convert_native_to_hf = convert_native_to_hf
        self._runtime_tensors = runtime_tensors
        self._install_through_loader = install_through_loader
        # Version whose checkpoint bytes the engine holds; None when unknown.
        self._live_version: str | None = None
        self._inplace: InPlaceInstaller | None = None
        self._debug_validate_generator_layout = (
            rl_envs.MX_REFIT_DEBUG_VALIDATE_GENERATOR_LAYOUT
        )
        self.source_install_plan = None
        # (cache key, (capture, staging layout)) of the sources vLLM's own loader installs.
        self._loader_replay: tuple[tuple, tuple[CaptureResult, dict], dict[str, list]] | None = None
        self._tied_input_peak_bytes = 0

    @cached_property
    def _original_loader(self) -> Callable:
        try:
            from vllm.model_executor.model_loader.reload.layerwise import (
                _get_original_loader,
            )
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                "ModelExpress refit requires vLLM's layerwise reload APIs"
            ) from error
        return _get_original_loader

    def capture_generator_fingerprint(self):
        if not self._debug_validate_generator_layout:
            return ()

        original_loader = self._original_loader

        def function_identity(function):
            return (
                id(getattr(function, "__func__", function)),
                id(function.__self__) if hasattr(function, "__self__") else None,
            )

        parameters = tuple(
            (
                name,
                id(parameter),
                parameter.data_ptr(),
                tuple(parameter.shape),
                tuple(parameter.stride()),
                parameter.dtype,
                parameter.device,
                function_identity(original_loader(parameter)),
            )
            for name, parameter in self._model.named_parameters(remove_duplicate=False)
        )
        modules = tuple(
            (name, id(module), function_identity(getattr(module, "load_weights", None)))
            for name, module in self._model.named_modules()
        )
        buffers = tuple(
            (
                name,
                id(buffer),
                buffer.data_ptr(),
                tuple(buffer.shape),
                tuple(buffer.stride()),
                buffer.dtype,
                buffer.device,
                function_identity(original_loader(buffer)),
                None
                if buffer.is_floating_point() or buffer.is_complex()
                else (
                    hashlib.sha256(
                        buffer.detach().cpu().contiguous().numpy().tobytes()
                    ).digest()
                    if buffer.is_inference()
                    else buffer._version
                ),
            )
            for name, buffer in self._model.named_buffers(remove_duplicate=False)
        )
        return (
            parameters,
            modules,
            buffers,
            id(self._convert_native_to_hf),
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            artifact_types=frozenset(
                {
                    PreparedEngineTensors,
                    PreparedRuntimeTensors,
                    PreparedCheckpointArtifact,
                    PreparedStreamingTensors,
                }
            ),
            staged_checkpoints=True,
            streamed_checkpoints=(
                getattr(
                    getattr(self._vllm_config, "parallel_config", None),
                    "tensor_parallel_size",
                    1,
                )
                == 1
                or envs.MX_MS_DISTRIBUTED
            ),
        )

    def install(self, prepared: PreparedArtifact) -> dict[str, float]:
        started = time.perf_counter()
        self._tied_input_peak_bytes = 0
        metrics = prepared.metrics
        live_version, self._live_version = self._live_version, None
        if isinstance(prepared, PreparedEngineTensors):
            self.install_tensors(prepared.staged.tensors)
        elif isinstance(prepared, PreparedStreamingTensors):
            self.install_streaming(prepared)
            # install_streaming records into the artifact's own metrics dict;
            # re-read it so those entries travel with the install timing.
            metrics = prepared.metrics
            metrics["streaming_apply_s"] = time.perf_counter() - started
        elif isinstance(prepared, PreparedRuntimeTensors):
            self.install_runtime_tensors(prepared.staged.tensors)
        elif isinstance(prepared, PreparedCheckpointArtifact):
            checkpoint = prepared.checkpoint
            if not isinstance(checkpoint, PreparedCheckpoint):
                raise TypeError("checkpoint preparation has an invalid value")
            if checkpoint.streaming is not None:
                self.install_streamed_checkpoint(checkpoint.streaming)
                metrics.update(checkpoint.streaming.cache_metrics)
            else:
                inplace = self._install_in_place(checkpoint, live_version=live_version)
                if inplace is None:
                    changed = (
                        changed_since(
                            checkpoint.delta_changes,
                            live_version=live_version,
                            target_version=checkpoint.target_version,
                        )
                        if rl_envs.MX_REFIT_DELTA_SURGICAL
                        else None
                    )
                    if changed is None:
                        self.install_checkpoint(checkpoint.path)
                    else:
                        metrics.update(
                            self.install_changed_tensors(checkpoint.path, changed)
                        )
                else:
                    metrics.update(inplace)
            self._live_version = checkpoint.target_version
        else:
            raise TypeError(f"unsupported prepared artifact {type(prepared).__name__}")
        if not isinstance(prepared, PreparedStreamingTensors):
            metrics["perf/mx_receive_install_time"] = time.perf_counter() - started
        metrics["installation_tied_input_peak_bytes"] = self._tied_input_peak_bytes
        return metrics

    @property
    def _is_quantized(self) -> bool:
        """Whether the live model uses a post-load quantized kernel layout."""
        return getattr(self._vllm_config, "quant_config", None) is not None

    @staticmethod
    def _parameter_aliases(model: Module) -> _ParameterAliases:
        groups: dict[int, list[tuple[str, Module, str]]] = {}
        modules = {}
        for path, module in model.named_modules(remove_duplicate=False):
            modules[path] = module
            for name, parameter in module._parameters.items():
                if parameter is not None:
                    groups.setdefault(id(parameter), []).append((path, module, name))
        return _compile_parameter_aliases(model, groups.values(), modules)

    def _validate_alias_owners(self, aliases: _ParameterAliases) -> None:
        if self._model is not aliases.root:
            raise IncompleteRefit("parameter alias root was replaced during refit")
        standard = (
            aliases.edges is not None
            and type(self._model).get_submodule is _MODULE_GET_SUBMODULE
            and "get_submodule" not in object.__getattribute__(self._model, "__dict__")
        )
        checked_classes, checked_attributes = set(), set()
        if standard:
            for edge in aliases.edges:
                if not _standard_module_access(
                    edge.parent, edge.name, checked_classes, checked_attributes
                ):
                    standard = False
                    break
                try:
                    current = getattr(edge.parent, edge.name)
                except AttributeError as error:
                    raise IncompleteRefit(
                        f"parameter alias owner {edge.path!r} disappeared during refit"
                    ) from error
                if current is not edge.child:
                    raise IncompleteRefit(
                        f"parameter alias owner {edge.path!r} was replaced during refit"
                    )
        if standard:
            return
        for path, module in aliases.owners:
            try:
                current = self._model.get_submodule(path)
            except AttributeError as error:
                raise IncompleteRefit(
                    f"parameter alias owner {path!r} disappeared during refit"
                ) from error
            if current is not module:
                raise IncompleteRefit(
                    f"parameter alias owner {path!r} was replaced during refit"
                )

    def _load_time_parameter_aliases(
        self, aliases: _ParameterAliases, layerwise_info: Mapping
    ) -> _ParameterAliases:
        """Exclude runtime-only slots using vLLM's recorded load-time metadata."""
        self._validate_alias_owners(aliases)
        owners = iter(aliases.owners)
        groups = []
        changed = False
        for group in aliases.groups:
            load_group = []
            for module, name in group:
                path, _ = next(owners)
                info = layerwise_info.get(module)
                metadata = getattr(info, "restore_metadata", None)
                if metadata is not None and name not in metadata[0]:
                    changed = True
                    continue
                load_group.append((path, module, name))
            groups.append(load_group)
        if not changed:
            return aliases
        modules = dict(self._model.named_modules(remove_duplicate=False))
        return _compile_parameter_aliases(self._model, groups, modules)

    @staticmethod
    def _runtime_alias_slots(
        aliases: _ParameterAliases, layerwise_info: Mapping
    ) -> frozenset[str]:
        """Name alias slots that vLLM's reload keeps live beside a reloaded slot.

        vLLM rebuilds only the tensors it recorded at load. A slot it leaves out
        (an MoE kernel's ``e_score_correction_bias`` holding the router's bias
        parameter, say) keeps the live tensor while the recorded slot in its
        group gets a load-time skeleton. The reload copies the recorded slot back
        into that same live tensor, so the left-out slot is written through it
        and is not a destination of its own.
        """
        owners = iter(aliases.owners)
        names = set()
        for group in aliases.groups:
            loaded, runtime = [], []
            for module, name in group:
                path, _ = next(owners)
                info = layerwise_info.get(module)
                metadata = getattr(info, "restore_metadata", None)
                full_name = f"{path}.{name}" if path else name
                if metadata is not None and name not in metadata[0]:
                    runtime.append(full_name)
                else:
                    loaded.append(full_name)
            if loaded:
                names.update(runtime)
        return frozenset(names)

    def _restore_parameter_aliases(self, aliases: _ParameterAliases) -> None:
        # vLLM restores metadata separately for each module. Reconnect shared
        # parameters so a tied loader still covers one canonical destination.
        self._validate_alias_owners(aliases)
        standard = _standard_parameter_writes(aliases)
        for group in aliases.ties if standard else aliases.groups:
            first_module, first_name = group[0]
            parameter = getattr(first_module, first_name)
            for module, name in group[1:]:
                other = getattr(module, name)
                if other.shape != parameter.shape or other.dtype != parameter.dtype:
                    raise IncompleteRefit(
                        "tied parameters have incompatible load-time layouts"
                    )
                if not standard or other is not parameter:
                    setattr(module, name, parameter)

    def capture(
        self, manifest: list[tuple[str, torch.dtype, tuple[int, ...]]]
    ) -> tuple[
        CaptureResult,
        dict[str, tuple[tuple[int, ...], torch.dtype]],
    ]:
        """Record how published tensors map into vLLM's load-time parameters.

        Captures on the LIVE model with its params reverted to engine load-time
        skeletons via layerwise reload; graph-bound kernel tensors are restored
        afterward without finalizing (finalizing would commit the empty skeletons
        and corrupt the live params).
        """

        gen_key = self.capture_generator_fingerprint()

        cached = self.source_install_plan
        if cached is not None and cached.cache_key == (gen_key, tuple(manifest)):
            logger.info(
                "reusing cached vLLM load layout (%d copies)",
                len(cached.capture_result[0].copies),
            )
            return copy.deepcopy(cached.capture_result)
        if self._install_through_loader:
            return self._loader_capture(manifest, gen_key)
        self.source_install_plan = None
        self.__dict__.pop("_reload_plan", None)
        try:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.reload.layerwise import (
                LAYERWISE_INFO,
                _place_kernel_tensors,
                initialize_layerwise_reload,
            )
            from vllm.model_executor.model_loader.weight_utils import (
                default_weight_loader,
            )
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                "ModelExpress refit requires vLLM's layerwise reload APIs"
            ) from error

        original_loader = self._original_loader
        model = self._model
        aliases = self._reload_plan.load_aliases
        with torch.device(self._device), set_current_vllm_config(self._vllm_config):
            initialize_layerwise_reload(model)
            try:
                self._restore_parameter_aliases(aliases)
                engine = self._capture_engine_install_plan()
                # Trace the ORIGINAL loaders, not the reload shims they were wrapped in.
                for _, param in (*model.named_parameters(), *model.named_buffers()):
                    param.weight_loader = original_loader(param)
                # The explicit default loader stamps params without a custom
                # weight_loader (norms) so their copies are attributed, not dropped.
                capture = capture_weights(
                    model,
                    convert_source_weights(
                        self._convert_native_to_hf, manifest, device=self._device
                    ),
                    default_weight_loader=default_weight_loader,
                    source_replay=True,
                )
                runtime_slots = self._reload_plan.runtime_alias_slots
                param_layout = {
                    name: (tuple(p.shape), p.dtype)
                    for name, p in model.named_parameters()
                    if name not in runtime_slots
                }
                copied = {item.param_name for item in capture.copies}
                persistent_names = frozenset(
                    name
                    for name, value in (
                        *model.named_parameters(),
                        *model.named_buffers(),
                    )
                    if name in copied and not value.is_meta
                )
                load_buffer_names = frozenset(
                    name for name, _ in model.named_buffers() if name in copied
                )
                param_layout.update(
                    (name, (tuple(buffer.shape), buffer.dtype))
                    for name, buffer in model.named_buffers()
                    if name in load_buffer_names
                )
            finally:
                for layer in model.modules():
                    info = LAYERWISE_INFO.get(layer)
                    if info is not None:
                        if info.kernel_tensors is not None:
                            _place_kernel_tensors(layer, info)
                        info.reset()
                if hasattr(model, "_original_do_torchao_reload"):
                    model._do_torchao_reload = model._original_do_torchao_reload
        logger.info(
            "captured %d copies and %d unsupported sources (quantized=%s)",
            len(capture.copies),
            len(capture.unsupported),
            self._is_quantized,
        )
        gen_key = self.capture_generator_fingerprint()
        capture.generator_fingerprint = gen_key
        self.source_install_plan = SourceInstallPlan.compile(
            engine=engine,
            capture=capture,
            buffer_names=load_buffer_names,
            persistent_names=persistent_names,
            cache_key=(gen_key, tuple(manifest)),
            capture_result=(capture, param_layout),
        )
        return capture, param_layout

    def _loader_capture(
        self,
        manifest: list[tuple[str, torch.dtype, tuple[int, ...]]],
        gen_key: tuple,
    ) -> tuple[CaptureResult, dict[str, tuple[tuple[int, ...], torch.dtype]]]:
        """Stage only the rows of each source that this rank's vLLM loader keeps.

        The trainer's converter runs on meta tensors. When every weight vLLM's
        checkpoint filter keeps from a source is a view of it, as with per-expert
        weights of stacked experts, only the rows they read are staged and
        installation rebuilds the views on them. Other sources are staged whole
        and converted at install; a source the filter drops entirely is never read.
        """
        from vllm.config import set_current_vllm_config

        key = (gen_key, tuple(manifest))
        if self._loader_replay is None or self._loader_replay[0] != key:
            to_hf = self._convert_native_to_hf or dict
            with set_current_vllm_config(self._vllm_config):
                other_ranks = self._other_ranks_expert_filter()
            copies, layout, source_to_views = [], {}, {}
            for name, dtype, shape in manifest:
                root = torch.empty(shape, dtype=dtype, device="meta")
                kept = {hf_name: view for hf_name, view in to_hf({name: root}).items() if not other_ranks(hf_name)}
                if not kept:
                    continue
                rows = _rows_read(root, kept.values())
                staged_shape = tuple(shape) if rows is None else (len(rows), *shape[1:])
                op_chain = () if rows is None else (("narrow", (0, rows.start, len(rows)), ()),)
                if rows is not None:
                    source_to_views[name] = [
                        (hf_name, tuple(view.shape), view.stride(), view.storage_offset() - rows.start * root.stride(0))
                        for hf_name, view in kept.items()
                    ]
                copies.append(
                    RecordedCopy(name, op_chain, name, 0, staged_shape, tuple(_row_major_strides(staged_shape)), dtype)
                )
                layout[name] = (tuple(shape), dtype)
            capture = CaptureResult(
                copies=copies,
                generator_fingerprint=gen_key,
                source_replay=True,
                loader_replay=True,
            )
            self._loader_replay = (key, (capture, layout), source_to_views)
        return copy.deepcopy(self._loader_replay[1])

    @torch.no_grad()
    def _load_staged_sources(self, prepared: PreparedStreamingTensors | SourceReplayBatch) -> None:
        """Install a version through vLLM's own reload, as a checkpoint reload does.

        Staged batches stream into one ``load_weights`` call between vLLM's
        ``initialize_layerwise_reload`` and ``finalize_layerwise_reload``, and nothing
        else touches the model: vLLM processes each layer as its last weight arrives
        and restores its kernel tensors in place. Every weight is copied to the device
        before vLLM sees it, so nothing vLLM keeps aliases a staging arena that the
        stream reuses. Other ranks' experts are dropped first, as vLLM's checkpoint
        loader does.
        """
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.reload.layerwise import (
            finalize_layerwise_reload,
            initialize_layerwise_reload,
        )

        assert self._loader_replay is not None
        replay_id = self._loader_replay[1][0].replay_id
        source_to_views = self._loader_replay[2]
        if prepared.replay_id != replay_id:
            raise IncompleteRefit("staged sources belong to a different loader replay plan")
        to_hf = self._convert_native_to_hf or dict
        streamed = not isinstance(prepared, SourceReplayBatch)

        def weights(other_ranks: Callable[[str], bool]):
            for batch in prepared.batches() if streamed else (prepared,):
                if batch.replay_id != replay_id:
                    raise IncompleteRefit("staged sources belong to a different loader replay plan")
                whole = {}
                for _, write, source in batch.writes:
                    views = source_to_views.get(write.src_name)
                    if views is None:
                        whole[write.src_name] = source
                        continue
                    for name, shape, stride, offset in views:
                        view = source.as_strided(shape, stride, source.storage_offset() + offset)
                        yield name, view.to(self._device, copy=True)
                for name, tensor in to_hf(whole).items():
                    if not other_ranks(name):
                        yield name, tensor.to(self._device, copy=True)

        def reload() -> None:
            with torch.device(self._device), set_current_vllm_config(self._vllm_config):
                initialize_layerwise_reload(self._model)
                # vLLM computes expert ownership from the current config.
                self._model.load_weights(weights(self._other_ranks_expert_filter()))
                finalize_layerwise_reload(self._model, self._model_config)

        if streamed:
            with prepared.consume(self._drain_streaming):
                reload()
        else:
            reload()
        with refit_span("post_install"):
            self._synchronize()

    def _other_ranks_expert_filter(self) -> Callable[[str], bool]:
        """vLLM's own test for a checkpoint expert weight another EP rank owns."""
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
        from vllm.model_executor.model_loader.ep_weight_filter import should_skip_weight

        load_config = copy.copy(self._vllm_config.load_config)
        object.__setattr__(load_config, "load_format", "safetensors")
        loader = DefaultModelLoader(load_config)
        loader._init_ep_weight_filter(self._model_config)
        local_expert_ids = loader.local_expert_ids
        return lambda name: should_skip_weight(name, local_expert_ids)

    def install_tensors(self, tensors: SourceReplayBatch) -> None:
        """Replay verified source writes without changing graph addresses."""
        if not isinstance(tensors, SourceReplayBatch):
            raise IncompleteRefit("vLLM installation requires ordered source replay")
        if self._install_through_loader:
            self._load_staged_sources(tensors)
            return

        captured = self._captured_source_plan()

        def load(aliases: _ParameterAliases) -> None:
            execution = captured.new_execution(
                self._model, self._restore_parameter_aliases
            )
            execution.apply(tensors)
            execution.finish()
            self._tied_input_peak_bytes = execution.tied_input_peak_bytes

        self._reload(load)
        # Synchronization is paid once per install, separately from per-layer work.
        with refit_span("post_install"):
            self._synchronize()

    def _synchronize(self) -> None:
        if self._device.type != "cpu":
            accelerator_backend_for(self._device).synchronize(self._device.index)

    def _drain_streaming(self) -> None:
        self._synchronize()

    @torch.no_grad()
    def install_streaming(self, prepared: PreparedStreamingTensors) -> None:
        """Replay source writes into engine storage before arena reuse."""
        if self._install_through_loader:
            self._load_staged_sources(prepared)
            return
        metrics = prepared.transfer_metrics
        load_s = 0.0
        live_storages = {
            tensor.untyped_storage().data_ptr()
            for tensor in (*self._model.parameters(), *self._model.buffers())
            if tensor.device.type != "meta"
        }
        captured = self._captured_source_plan()

        def load(initial_aliases: _ParameterAliases) -> None:
            nonlocal load_s
            load_started = time.perf_counter()
            execution = captured.new_execution(
                self._model, self._restore_parameter_aliases, bounded=True
            )
            if captured.replay_id != prepared.replay_id:
                raise IncompleteRefit(
                    "captured replay plan was invalidated before installation"
                )

            def install_batch(tensors):
                if not isinstance(tensors, SourceReplayBatch):
                    raise IncompleteRefit(
                        "vLLM installation requires ordered source replay"
                    )
                received_storages = {
                    tensor.untyped_storage().data_ptr() for tensor in tensors.values()
                }
                if (received_storages & live_storages) - {0}:
                    raise IncompleteRefit(
                        "received streaming tensor aliases live storage"
                    )
                execution.apply(tensors)

            prepared.apply(install_batch)
            execution.finish()
            self._tied_input_peak_bytes = execution.tied_input_peak_bytes
            load_s = time.perf_counter() - load_started

        reload_started = time.perf_counter()
        with prepared.consume(self._drain_streaming):
            self._reload(load)
            reload_s = time.perf_counter() - reload_started - load_s

        metrics["reload_s"] = reload_s

    def install_runtime_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        """Finish a direct peer transfer into existing graph-bound storage."""
        if self._runtime_tensors is None:
            raise RuntimeError("vLLM runtime tensor installation is unavailable")
        destinations = self._runtime_tensors
        local_only = sorted(set(destinations) - set(tensors))
        source_only = sorted(set(tensors) - set(destinations))
        if local_only or source_only:
            raise IncompleteRefit(
                "vLLM runtime tensor set differs from the staged peer: "
                f"{len(local_only)} local-only, {len(source_only)} source-only"
            )
        for name, source in tensors.items():
            if destinations[name] is not source:
                raise IncompleteRefit(
                    "vLLM runtime P2P must write directly into live storage"
                )

        if getattr(self._model_config, "enforce_eager", False):
            with refit_span("post_install"):
                refresh_host_quantization_state(
                    self._model,
                    self._vllm_config,
                    accelerator_backend_for(self._device),
                    allow_warm=True,
                )

    def install_streamed_checkpoint(self, checkpoint: StreamedCheckpoint) -> None:
        """Stream once through graph-safe reload and tee to one writer per node."""
        from vllm.distributed import get_world_group
        from vllm.model_executor.model_loader.runai_streamer_loader import (
            RunaiModelStreamerLoader,
        )
        from vllm.model_executor.model_loader.weight_utils import (
            runai_safetensors_weights_iterator,
        )

        tp_size = getattr(
            getattr(self._vllm_config, "parallel_config", None),
            "tensor_parallel_size",
            1,
        )
        load_config = copy.copy(self._vllm_config.load_config)
        extra = dict(getattr(load_config, "model_loader_extra_config", None) or {})
        extra["distributed"] = tp_size > 1 and envs.MX_MS_DISTRIBUTED
        object.__setattr__(load_config, "model_loader_extra_config", extra)
        loader = RunaiModelStreamerLoader(load_config)
        window_layers = rl_envs.MX_REFIT_STREAM_WINDOW_LAYERS
        if window_layers:
            weights = windowed_weights(
                list(checkpoint.shard_uris),
                layer_windows(checkpoint.tensor_metadata, window_layers),
                is_distributed=loader._is_distributed,
            )
        else:
            weights = runai_safetensors_weights_iterator(
                list(checkpoint.shard_uris),
                load_config.use_tqdm_on_load,
                is_distributed=loader._is_distributed,
            )
        cache = get_world_group().local_rank == 0
        with (
            closing(weights),
            closing(checkpoint.validate(weights, cache=cache)) as verified,
        ):
            self._reload(lambda _aliases: self._model.load_weights(verified))
        if not checkpoint._complete:
            raise RuntimeError("full checkpoint stream was not completely consumed")
        with refit_span("post_install"):
            self._synchronize()

    def record_live_version(self, version_id: str) -> None:
        """Record the version whose checkpoint bytes the engine holds."""
        self._live_version = version_id

    def _install_in_place(
        self, checkpoint: PreparedCheckpoint, *, live_version: str | None
    ) -> dict[str, float] | None:
        """XOR a staged delta into live weights, or return None to reload instead."""
        if not rl_envs.MX_REFIT_INPLACE:
            return None
        with ExitStack() as resources:
            peers = _tensor_parallel_peers()
            eligible = (
                checkpoint.staging is not None
                and live_version is not None
                and checkpoint.staging_base == live_version
            )
            if eligible:
                try:
                    validated = StagedDelta(checkpoint.staging)
                    resources.callback(validated.close)
                    if self._inplace is None:
                        self._inplace = InPlaceInstaller(
                            self._model,
                            device=self._device,
                            generic_reload=lambda load: self._reload(load, xor=True),
                            peers=peers,
                        )
                except Exception:
                    logger.warning(
                        "Staging is unavailable; coordinating checkpoint reload",
                        exc_info=True,
                    )
                    eligible = False
            if peers is not None:
                eligible = bool(
                    peers.agree(torch.tensor([int(eligible)], dtype=torch.int32))[0]
                )
            if not eligible:
                return None
            error = None
            status = 2
            try:
                metrics = self._inplace.install(
                    checkpoint.path,
                    validated,
                    reload_values=lambda names: self.install_changed_tensors(
                        checkpoint.path, frozenset(names)
                    ),
                )
            except InPlaceUnsupported as failure:
                error, status = failure, 1
            except Exception as failure:
                error, status = failure, 0
            if peers is not None:
                status = int(peers.agree(torch.tensor([status], dtype=torch.int32))[0])
            if status == 0:
                if error is not None:
                    raise error
                raise RuntimeError(
                    "in-place installation failed on a tensor-parallel peer; recover every rank"
                )
            if status == 1:
                logger.warning(
                    "In-place install unavailable on a peer; reloading checkpoint: %s",
                    error,
                )
                return None
            logger.info(
                "In-place install version=%s expert_layers=%d sparse_expert_layers=%d "
                "generic_tensors=%d value_tensors=%d seconds=%.3f",
                checkpoint.target_version,
                int(metrics["perf/mx_receive_inplace_expert_layers"]),
                int(metrics["perf/mx_receive_inplace_sparse_expert_layers"]),
                int(metrics["perf/mx_receive_inplace_generic_tensors"]),
                int(metrics["perf/mx_receive_inplace_value_tensors"]),
                metrics["perf/mx_receive_inplace_time"],
            )
            return metrics

    def install_checkpoint(self, path: str | Path) -> None:
        """Reload a prepared safetensors checkpoint into the live model."""
        try:
            from vllm.model_executor.model_loader.default_loader import (
                DefaultModelLoader,
            )
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                "ModelExpress refit requires vLLM's default model loader"
            ) from error

        load_config = copy.copy(self._vllm_config.load_config)
        try:
            load_config.load_format = "safetensors"
        except AttributeError:
            object.__setattr__(load_config, "load_format", "safetensors")
        model_config = copy.copy(self._model_config)
        model_config.model = str(path)
        model_config.revision = None
        loader = DefaultModelLoader(load_config)

        self._reload(lambda _aliases: loader.load_weights(self._model, model_config))
        # Same synchronize as install_tensors, so a checkpoint refit
        # reports the stage too rather than charging it to the caller's total.
        with refit_span("post_install"):
            self._synchronize()

    def install_changed_tensors(
        self, path: str | Path, changed: frozenset[str]
    ) -> dict[str, float]:
        """Reload only the modules whose checkpoint tensors a delta changed.

        Untouched layers receive no weights, so vLLM's finalize places their
        existing kernel tensors back. If a fed module is still incomplete, the
        rest of the checkpoint is streamed through the same reload, which is
        then exactly a full reload.
        """
        from safetensors import safe_open
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

        started = time.perf_counter()
        _, locations, _ = index_checkpoint_tensors(path)
        packed: dict[str, list[str]] = {}
        for module in self._model.modules():
            packed.update(getattr(module, "packed_modules_mapping", None) or {})
        names = module_groups(changed, locations, packed)
        by_file: dict[Path, list[str]] = {}
        for name in sorted(
            names, key=lambda n: (str(locations[n][0]), locations[n][1])
        ):
            by_file.setdefault(locations[name][0], []).append(name)
        fallback = False

        def subset():
            for file, file_names in by_file.items():
                with safe_open(str(file), framework="pt") as tensors:
                    for name in file_names:
                        yield name, tensors.get_tensor(name)

        def load(_aliases: _ParameterAliases) -> None:
            nonlocal fallback
            self._model.load_weights(subset())
            incomplete = [
                type(layer).__name__
                for layer, info in LAYERWISE_INFO.items()
                if info.can_load()
                and 0 < info.load_numel < info.load_numel_total
                and not _is_deferred_attention_layer(layer)
            ]
            if not incomplete:
                return
            fallback = True
            logger.warning(
                "Surgical checkpoint install left %d modules incomplete (%s); "
                "loading the rest of the checkpoint",
                len(incomplete),
                sorted(set(incomplete))[:5],
            )
            load_config = copy.copy(self._vllm_config.load_config)
            object.__setattr__(load_config, "load_format", "safetensors")
            model_config = copy.copy(self._model_config)
            model_config.model = str(path)
            model_config.revision = None
            rest = DefaultModelLoader(load_config).get_all_weights(
                model_config, self._model
            )
            self._model.load_weights(
                (name, tensor) for name, tensor in rest if name not in names
            )

        unloaded = _UnloadedLayerFilter()
        layerwise_logger = logging.getLogger(_LAYERWISE_LOGGER)
        layerwise_logger.addFilter(unloaded)
        try:
            self._reload(load)
        finally:
            layerwise_logger.removeFilter(unloaded)
        with refit_span("post_install"):
            self._synchronize()
        logger.info(
            "Surgical checkpoint install changed=%d loaded=%d untouched_layers=%d "
            "fallback=%s seconds=%.3f",
            len(changed),
            len(names),
            unloaded.count,
            fallback,
            time.perf_counter() - started,
        )
        return {
            "perf/mx_receive_surgical_tensors": float(len(names)),
            "perf/mx_receive_surgical_fallback": float(fallback),
        }

    def _capture_engine_install_plan(self):
        inputs = []
        runtime_slots = self._reload_plan.runtime_alias_slots
        for path, layer in self._model.named_modules():
            slots = []
            for is_buffer, values in (
                (False, layer._parameters),
                (True, layer._buffers),
            ):
                for leaf, tensor in values.items():
                    name = f"{path}.{leaf}" if path else leaf
                    if tensor is not None and name not in runtime_slots:
                        slots.append(_InputSlot(name, leaf, id(tensor), is_buffer))
            inputs.append(_InputOwner(path, ref(layer), tuple(slots)))
        return EngineInstallPlan(self._reload_plan, tuple(inputs))

    def _captured_source_plan(self):
        plan = self.source_install_plan
        if plan is None:
            raise IncompleteRefit(
                "trainer installation requires a captured source replay plan"
            )
        return plan

    @cached_property
    def _reload_plan(self):
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

        # Deferred post-load hooks can replace bare tensors and registered buffers.
        # Preserve both for graph consumers and ModelExpress tensor registrations.
        owners = tuple(
            (path, ref(module))
            for path, module in self._model.named_modules(remove_duplicate=False)
        )
        runtime_layouts = {}
        for path, reference in owners:
            module = reference()
            if module is not None and id(module) not in runtime_layouts:
                runtime_layouts[id(module)] = (
                    path,
                    reference,
                    _runtime_tensor_layout(module),
                )
        del module
        bare_tensors = [
            (
                path,
                module,
                {
                    name: (
                        value,
                        _tensor_geometry(value),
                        name not in module._non_persistent_buffers_set
                        if name in module._buffers
                        else None,
                    )
                    for name, value in {**module.__dict__, **module._buffers}.items()
                    if isinstance(value, torch.Tensor)
                    and value.device.type == self._device.type
                    and (
                        self._device.index is None
                        or value.device.index == self._device.index
                    )
                },
            )
            for path, module in ((path, reference()) for path, reference in owners)
            if module is not None
        ]
        bare_tensors = [entry for entry in bare_tensors if entry[2]]
        runtime_tensors = dict(
            (
                *self._model.named_parameters(remove_duplicate=False),
                *self._model.named_buffers(remove_duplicate=False),
            )
        )
        replay_groups = overlapping_destination_groups(runtime_tensors.items())
        replay_tensors = {
            name: runtime_tensors[name]
            for group in replay_groups
            if len({id(runtime_tensors[name]) for name in group}) > 1
            for name in group
        }
        aliases = self._parameter_aliases(self._model)
        load_aliases = self._load_time_parameter_aliases(aliases, LAYERWISE_INFO)
        runtime_alias_slots = self._runtime_alias_slots(aliases, LAYERWISE_INFO)

        return _EngineRuntimeBindings(
            owners,
            runtime_layouts,
            bare_tensors,
            replay_groups,
            replay_tensors,
            aliases,
            load_aliases,
            runtime_alias_slots,
        )

    @torch.no_grad()
    def _reload(
        self, load: Callable[[_ParameterAliases], None], *, xor: bool = False
    ) -> None:
        """Run one weight loader inside vLLM's graph-safe reload window.

        With ``xor``, processed tensors are XORed into live storage instead of
        copied, for installing a delta in place. A failure there can leave
        tensors partly XORed that a fallback reload would not rewrite, so it
        fails the refit.
        """
        with xor_restore() if xor else nullcontext():
            try:
                self._reload_window(load, xor=xor)
            except InPlaceUnsupported as error:
                if not xor:
                    raise
                raise IncompleteRefit(
                    f"in-place reload stopped partway: {error}"
                ) from error

    def _reload_window(
        self, load: Callable[[_ParameterAliases], None], *, xor: bool = False
    ) -> None:
        """Run one weight loader inside vLLM's graph-safe reload window."""
        try:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.layers.quantization.base_config import (
                QuantizeMethodBase,
            )
            from vllm.model_executor.model_loader.reload.layerwise import (
                LAYERWISE_INFO,
                _copy_and_restore_kernel_tensors,
                finalize_layerwise_reload,
                initialize_layerwise_reload,
            )
            from vllm.model_executor.model_loader.reload.meta import materialize_layer
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                f"ModelExpress refit requires vLLM's layerwise reload APIs: {error}"
            ) from error

        if not all(
            callable(api)
            for api in (
                QuantizeMethodBase,
                _copy_and_restore_kernel_tensors,
                materialize_layer,
                initialize_layerwise_reload,
                finalize_layerwise_reload,
            )
        ):
            raise RuntimeError(
                "ModelExpress refit requires vLLM's layerwise reload APIs"
            )

        runtime = (
            self.source_install_plan.engine.runtime
            if self.source_install_plan is not None
            else self._reload_plan
        )
        owners = runtime.modules
        runtime_layouts = runtime.layouts
        bare_tensors = runtime.bare_tensors
        aliases = runtime.aliases
        load_aliases = runtime.load_aliases

        # Native materialization enters each layer's recorded restore device.
        # PWAL also creates host tensors, so it must keep the ambient device.
        with set_current_vllm_config(self._vllm_config):
            initialize_layerwise_reload(self._model)
            self._restore_parameter_aliases(load_aliases)
            _reserve_runtime_buffer_slots(self._model, LAYERWISE_INFO)
            _clear_pending_fp8_indexer_wk(self._model)
            load(load_aliases)
            _require_no_pending_fp8_indexer_wk(self._model)
            finalize_layerwise_reload(self._model, self._model_config)
            for path, reference in owners:
                try:
                    module = self._model.get_submodule(path)
                except AttributeError as error:
                    raise IncompleteRefit(
                        f"reload owner {path!r} disappeared during refit"
                    ) from error
                if module is not reference():
                    raise IncompleteRefit(
                        f"reload owner {path!r} was replaced during refit"
                    )
            self._restore_parameter_aliases(aliases)
            self._validate_alias_owners(aliases)

            # Preserve storage referenced by existing graph consumers.
            for path, module, attributes in bare_tensors:
                if self._model.get_submodule(path) is not module:
                    raise IncompleteRefit(
                        f"graph-bound tensor owner {path!r} was replaced"
                    )
                for name, (
                    graph_tensor,
                    original_geometry,
                    persistent,
                ) in attributes.items():
                    current = getattr(module, name, None)
                    if (
                        not isinstance(current, torch.Tensor)
                        or _tensor_geometry(graph_tensor) != original_geometry
                        or current.shape != graph_tensor.shape
                        or current.dtype != graph_tensor.dtype
                        or current.device != graph_tensor.device
                    ):
                        raise IncompleteRefit(
                            f"graph-bound tensor {path}.{name} disappeared or changed geometry"
                        )
                    if current is not graph_tensor:
                        if xor:
                            xor_into(graph_tensor, current)
                        else:
                            graph_tensor.copy_(current)
                    if persistent is None:
                        # A plain attribute, possibly holding another module's
                        # Parameter (vLLM's routed experts keep the gate's
                        # hash-routing table this way). Module.__setattr__ would
                        # register it as a parameter of this module.
                        module.__dict__[name] = graph_tensor
                        continue
                    setattr(module, name, graph_tensor)
                    if persistent:
                        module._non_persistent_buffers_set.discard(name)
                    else:
                        module._non_persistent_buffers_set.add(name)
            for path, reference, layout in runtime_layouts.values():
                _validate_runtime_tensor_layout(path, reference(), layout)

        # A parameter left on meta has no backing storage. CUDA-graph replay would
        # read an invalid address, so reject the update and let the framework
        # restart the engine.
        meta_parameters = [
            name
            for name, parameter in self._model.named_parameters()
            if parameter.device.type == "meta"
        ]
        if meta_parameters:
            raise IncompleteRefit(
                "vLLM refit left parameters on the meta device; "
                f"count={len(meta_parameters)}, names={meta_parameters[:10]}"
            )


__all__: list[str] = []
