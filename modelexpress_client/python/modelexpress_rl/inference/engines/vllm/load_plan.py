# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM-owned load geometry over the shared MX trainer-shard transport."""

from __future__ import annotations

import logging
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch

from modelexpress.adapter import StrategyRecoveryError
from modelexpress_rl.inference.plan import (
    EngineCapabilities,
    PreparedRuntimeTensors,
    PreparedStreamingTensors,
    SourceReplayBatch,
)
from modelexpress_rl.inference.replay import ReplayChunk, ReplayCursor, copy_chunk
from modelexpress_rl.refit.reshard.geometry import convert_source_weights
from modelexpress_rl.refit.reshard.slice_plan import _row_major_strides
from modelexpress_rl.refit.reshard.types import (
    CaptureResult,
    IncompleteRefit,
    RecordedCopy,
)

from ...methods.load_time_tensor import InstallTimeTensorNixlUpdateMethod
from .install_plan import _tensor_geometry
from .installer import _VllmInstaller

logger = logging.getLogger(__name__)


def _reject_failed_reload(*args, **kwargs):
    raise StrategyRecoveryError("direct reload failed; recreate the vLLM engine")


def _model_targets(model):
    yield from model.named_parameters(remove_duplicate=False)
    for path, module in model.named_modules(remove_duplicate=False):
        for name, value in module.named_buffers(recurse=False, remove_duplicate=False):
            if name not in module._non_persistent_buffers_set:
                yield f"{path}.{name}" if path else name, value


@dataclass(frozen=True)
class _SourceSlice:
    checkpoint_name: str
    destinations: tuple[torch.Tensor, ...]
    scratch_shape: tuple[int, ...] | None = None
    flush_to: tuple[torch.Tensor, ...] = ()


def _source_slices(name, part, targets):
    # A loader fallback needs one owned tensor, even across multiple batches.
    scratch_shape = None
    if not targets:
        scratch_shape = tuple(part.shape)
        targets = [torch.empty(scratch_shape, device="meta", dtype=part.dtype)]
    if part._concat is None:
        yield part, _SourceSlice(name, tuple(targets), scratch_shape)
        return

    # Split the requested box, preserving each destination's physical strides.
    try:
        views = [target.view(part.shape) for target in targets]
    except RuntimeError:
        # Split dimensions with independent strides cannot be flattened as a view.
        # Assemble just this box, then copy into the original views on its last piece.
        scratch = torch.empty(part.shape, device="meta", dtype=part.dtype)
        pieces = part._copy_pieces(scratch)
        for index, (source, view) in enumerate(pieces):
            yield (
                source,
                _SourceSlice(
                    name,
                    (view,),
                    tuple(part.shape),
                    tuple(targets) if index == len(pieces) - 1 else (),
                ),
            )
        return
    groups = [part._copy_pieces(view) for view in views]
    for pieces in zip(*groups, strict=True):
        yield (
            pieces[0][0],
            _SourceSlice(name, tuple(target for _, target in pieces), scratch_shape),
        )


def _copy_destination(destination, shape, recorded, value, position):
    if recorded.dest_shape == shape:
        if isinstance(position, ReplayChunk):
            copy_chunk(destination, position.offset, value)
        else:
            destination.copy_(value.reshape(destination.shape))
        return

    # Packed columns arrive in [shard, row, column] order.
    shards, rows, width = recorded.dest_shape
    if not isinstance(position, ReplayChunk):
        if destination.is_contiguous():
            destination.as_strided(recorded.dest_shape, recorded.dest_stride).copy_(
                value
            )
        else:
            destination.copy_(value.transpose(0, 1).reshape(destination.shape))
        return
    try:
        packed = destination.view(rows, shards, width).transpose(0, 1)
    except RuntimeError:
        # A split, strided target may not expose the logical matrix as a view.
        offset = position.offset
        while value.numel():
            block, column = divmod(offset, width)
            shard, row = divmod(block, rows)
            count = min(width - column, value.numel())
            start = (row * shards + shard) * width + column
            copy_chunk(destination, start, value[:count])
            offset += count
            value = value[count:]
    else:
        copy_chunk(packed, position.offset, value)


@dataclass(frozen=True)
class _LoadPlan:
    schema: tuple[tuple[str, torch.dtype, tuple[int, ...]], ...]
    capture: CaptureResult
    input_layout: dict[str, tuple[tuple[int, ...], torch.dtype]]
    slices: tuple[_SourceSlice, ...]
    target_names: tuple[str, ...]


class _LoadPlanUnavailable(RuntimeError):
    """The installed vLLM or the live model cannot plan direct reloads."""


class _LoadPlanDirectInstaller(_VllmInstaller):
    """Install trainer slices inside vLLM's direct reload lifecycle.

    CaptureResult is only a transport geometry format here. vLLM supplies all
    loader geometry. Only the trainer conversion is recorded by MX.
    """

    trainer_update_method = InstallTimeTensorNixlUpdateMethod

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        try:
            from vllm.distributed.weight_transfer.base import ParamMeta
            from vllm.model_executor.model_loader.reload import (
                LoadPlan,
                check_plannable,
                finish_reload,
                plan_loads,
                start_reload,
            )
            from vllm.model_executor.model_loader.reload.direct import mark_loaded
        except ImportError as error:
            raise _LoadPlanUnavailable(
                f"missing vLLM load-plan API: {error}"
            ) from error
        if not all(
            callable(getattr(LoadPlan, name, None))
            for name in ("get_boxes", "get_dest")
        ):
            raise _LoadPlanUnavailable("vLLM LoadPlan lacks get_boxes or get_dest")
        try:
            check_plannable(self._model)
        except RuntimeError as error:
            raise _LoadPlanUnavailable(str(error)) from error
        # A dummy start leaves vLLM's required set empty until the first update.
        # Never let that update define its own completeness contract.
        required = getattr(self._model, "_required_params", None) or getattr(
            self._model, "_ckpt_param_names", None
        )
        if not required:
            raise _LoadPlanUnavailable("no independent checkpoint parameter inventory")
        self._required = frozenset(required)
        self._param_meta = ParamMeta
        self._check_plannable = check_plannable
        self._start_reload = start_reload
        self._finish_reload = finish_reload
        self._plan_loads = plan_loads
        self._mark_loaded = mark_loaded
        self._ensure_reload = None
        self._load_plan: _LoadPlan | None = None

    def _validate_coverage(self, loaded):
        # Names here are in the unwrapped checkpoint layout. Ties count once.
        if self._required <= loaded:
            return
        params = dict(self._model.named_parameters(remove_duplicate=False))
        covered = {params.get(name, name) for name in loaded}
        preserved = getattr(self._model_config, "sleep_preserve_parameter_names", ())
        missing = []
        for name in self._required:
            param = params.get(name, name)
            if param in covered or any(fnmatchcase(name, p) for p in preserved):
                continue
            checkpoint = getattr(param, "_ckpt", None)
            if checkpoint is not None and checkpoint[0] is not self._model._ckpt_owner:
                continue
            missing.append(name)
        if missing:
            raise IncompleteRefit(
                f"direct reload missing {len(missing)} checkpoint parameters: "
                f"{sorted(missing)[:10]}"
            )

    def _check_engine(self):
        if self._model.forward is _reject_failed_reload:
            _reject_failed_reload()

    def install(self, prepared):
        self._check_engine()
        return super().install(prepared)

    @property
    def capabilities(self):
        self._check_engine()
        return EngineCapabilities(
            artifact_types=frozenset({PreparedStreamingTensors, PreparedRuntimeTensors})
        )

    def capture_generator_fingerprint(self):
        return tuple(
            (
                name,
                id(value),
                _tensor_geometry(value),
                value.untyped_storage().data_ptr(),
                value.untyped_storage().nbytes(),
            )
            for name, value in _model_targets(self._model)
        )

    def capture(self, manifest):
        if self._ensure_reload is None:
            raise RuntimeError("load-plan geometry requires an active reload")
        schema = tuple(manifest)
        if self._load_plan is not None and self._load_plan.schema == schema:
            return self._load_plan.capture, self._load_plan.input_layout

        # Record trainer operations before vLLM mutates the live model layout.
        weights = convert_source_weights(
            self._convert_native_to_hf, schema, device=self._device
        )
        metadata = [
            self._param_meta(name=name, dtype=value.dtype, shape=tuple(value.shape))
            for name, value in sorted(weights.items())
        ]
        fingerprint = self._ensure_reload()
        started = time.perf_counter()
        plan = self._plan_loads(self._model, metadata)
        capture = CaptureResult(source_replay=True)
        slices, layout = [], {}
        target_bytes: Counter[str] = Counter()
        fallback_count = 0
        for name, weight in sorted(weights.items()):
            boxes = plan.get_boxes(name)
            if boxes is None:
                continue
            destinations = plan.get_dest(name)
            by_box = {box: [] for box in boxes}
            full_box = tuple((0, size) for size in weight.shape)
            if destinations is None:
                fallback_count += 1
                if boxes != (full_box,):
                    raise IncompleteRefit(
                        f"{name}: loader fallback needs a full tensor"
                    )
            else:
                # vLLM emits destinations in write order and routes overlapping
                # writes through the native loader. Count each direct region once.
                for write, (box, target) in zip(
                    plan.entries[name].writes, destinations, strict=True
                ):
                    key = (
                        f"{write.module}.{write.tensor}"
                        if write.module
                        else write.tensor
                    )
                    target_bytes[key] += target.nbytes
                    if box not in by_box:
                        raise IncompleteRefit(
                            f"{name}: destination outside planned boxes"
                        )
                    by_box[box].append(target)
            for box, targets in by_box.items():
                if destinations is not None and not targets:
                    raise IncompleteRefit(f"{name}: missing load-plan destination")
                part = weight
                if box != full_box:
                    part = weight[tuple(slice(start, stop) for start, stop in box)]
                for source, item in _source_slices(name, part, targets):
                    slot = f"{name}.__mx_load_plan_{len(slices)}"
                    shape = tuple(source.shape)
                    capture.copies.append(
                        RecordedCopy(
                            src_name=source._name,
                            op_chain=source._ops,
                            param_name=slot,
                            dest_offset=0,
                            dest_shape=shape,
                            dest_stride=tuple(_row_major_strides(shape)),
                            dest_dtype=source.dtype,
                        )
                    )
                    slices.append(item)
                    layout[slot] = (shape, source.dtype)
        # A subset of a fused parameter can still have the right target name.
        targets = dict(_model_targets(self._model))
        for name, written in target_bytes.items():
            if name not in targets:
                raise IncompleteRefit(f"unknown direct load target: {name}")
            target = targets[name]
            # vLLM excludes alignment padding from the checkpoint element count.
            numel = getattr(target, "weight_loader_numel", target.numel())
            expected = numel * target.element_size()
            if written != expected:
                raise IncompleteRefit(
                    f"incomplete direct load for {name}: planned {written} of {expected} bytes"
                )
        capture.generator_fingerprint = fingerprint
        self._load_plan = _LoadPlan(
            schema, capture, layout, tuple(slices), tuple(sorted(target_bytes))
        )
        logger.info(
            "ModelExpress vLLM load plan: %d slices, %d loader fallbacks, %.3fs",
            len(slices),
            fallback_count,
            time.perf_counter() - started,
        )
        return capture, layout

    @contextmanager
    def _reload_window(self, fingerprint, prepared):
        started = False

        def ensure_reload():
            nonlocal started
            if not started:
                started = True
                try:
                    self._start_reload(self._model)
                except Exception as error:
                    raise StrategyRecoveryError(
                        "failed to start direct reload; recreate the vLLM engine"
                    ) from error
            return fingerprint

        self._ensure_reload = ensure_reload
        try:
            yield ensure_reload
        except BaseException as error:
            # Rank-local source selection can bypass this installer on peers.
            # Only a single-rank engine can prove local rejection is unanimous.
            parallel = getattr(self._vllm_config, "parallel_config", None)
            if (
                not started
                and isinstance(error, Exception)
                and not prepared.release_blocked
                and not isinstance(error, StrategyRecoveryError)
                and getattr(parallel, "world_size", None) == 1
                and getattr(parallel, "data_parallel_size", None) == 1
            ):
                prepared._preflight_rejected = True
            else:
                # Full CUDA graph replay bypasses forward. Block logits as well.
                self._model.forward = _reject_failed_reload
                self._model.compute_logits = _reject_failed_reload
                if hasattr(self._model, "compute_logits_local"):
                    self._model.compute_logits_local = _reject_failed_reload
            raise
        finally:
            self._ensure_reload = None

    @torch.no_grad()
    def install_streaming(self, prepared):
        from vllm.config import set_current_vllm_config

        # vLLM temporarily unwraps LoRA modules inside the reload window.
        fingerprint = self.capture_generator_fingerprint()
        if (
            self._load_plan is not None
            and fingerprint != self._load_plan.capture.generator_fingerprint
        ):
            raise IncompleteRefit("vLLM load-plan storage changed; restart the engine")
        cursor = ReplayCursor()
        scratch = {}

        def install_batch(batch):
            plan = self._load_plan
            if not isinstance(batch, SourceReplayBatch) or plan is None:
                raise IncompleteRefit("load-plan installation requires source slices")
            if batch.replay_id != plan.capture.replay_id:
                raise IncompleteRefit("load-plan source geometry was invalidated")
            ensure_reload()
            for position, recorded, value in batch.writes:
                index = cursor.index
                complete = cursor.advance(position, recorded, value, len(plan.slices))
                if recorded.param_name != plan.capture.copies[index].param_name:
                    raise IncompleteRefit(
                        "load-plan writes are incomplete or out of order"
                    )
                item = plan.slices[index]
                for operation, args, kwargs in recorded.op_chain:
                    value = getattr(value, operation)(*args, **dict(kwargs))
                shape = plan.capture.copies[index].dest_shape
                destinations = item.destinations
                if item.scratch_shape is not None:
                    name = item.checkpoint_name
                    if name not in scratch:
                        scratch[name] = value.new_empty(item.scratch_shape)
                    (view,) = destinations
                    destinations = (
                        scratch[name].as_strided(
                            view.shape, view.stride(), view.storage_offset()
                        ),
                    )
                for destination in destinations:
                    _copy_destination(destination, shape, recorded, value, position)
                if complete and item.flush_to:
                    box = scratch.pop(item.checkpoint_name)
                    for target in item.flush_to:
                        target.copy_(box.view(target.shape))

        with (
            self._reload_window(fingerprint, prepared) as ensure_reload,
            set_current_vllm_config(self._vllm_config),
            prepared.consume(self._synchronize),
        ):
            self._check_plannable(self._model)
            prepared.apply(install_batch)
            if self._load_plan is None or cursor.index != len(self._load_plan.slices):
                raise IncompleteRefit("load-plan update did not receive every slice")
            ensure_reload()
            loaded = set(self._load_plan.target_names)
            if scratch:
                # Only native loader fallbacks retain their inputs until finish.
                loaded.update(self._model.load_weights(scratch.items()) or ())
            self._validate_coverage(loaded)
            for name in self._load_plan.target_names:
                self._mark_loaded(self._model, name)
            self._finish_reload(self._model, self._model_config, self._device)
