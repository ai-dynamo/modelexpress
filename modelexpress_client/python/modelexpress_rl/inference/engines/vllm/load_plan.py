# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM-owned load geometry over the shared MX trainer-shard transport."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from modelexpress.adapter import StrategyRecoveryError
from modelexpress_rl.inference.plan import (
    EngineCapabilities,
    PreparedRuntimeTensors,
    PreparedStreamingTensors,
    SourceReplayBatch,
)
from modelexpress_rl.refit.reshard.geometry import convert_source_weights
from modelexpress_rl.refit.reshard.slice_plan import _row_major_strides
from modelexpress_rl.refit.reshard.types import (
    CaptureResult,
    IncompleteRefit,
    RecordedCopy,
)

from ...methods.load_time_tensor import InstallTimeTensorNixlUpdateMethod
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
    loader_shape: tuple[int, ...] | None = None


def _source_slices(name, part, targets):
    # A loader fallback needs one owned tensor, even across multiple batches.
    loader_shape = None
    if not targets:
        loader_shape = tuple(part.shape)
        targets = [torch.empty(loader_shape, device="meta", dtype=part.dtype)]
    if part._concat is None:
        yield part, _SourceSlice(name, tuple(targets), loader_shape)
        return

    # Split the requested box, preserving each destination's physical strides.
    groups = [part._copy_pieces(target.view(part.shape)) for target in targets]
    for pieces in zip(*groups, strict=True):
        yield (
            pieces[0][0],
            _SourceSlice(name, tuple(target for _, target in pieces), loader_shape),
        )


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
        self._param_meta = ParamMeta
        self._check_plannable = check_plannable
        self._start_reload = start_reload
        self._finish_reload = finish_reload
        self._plan_loads = plan_loads
        self._mark_loaded = mark_loaded
        self._ensure_reload = None
        self._load_plan: _LoadPlan | None = None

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
        weights = convert_source_weights(self._convert_native_to_hf, schema)
        metadata = [
            self._param_meta(name=name, dtype=value.dtype, shape=tuple(value.shape))
            for name, value in sorted(weights.items())
        ]
        self._ensure_reload()
        started = time.perf_counter()
        plan = self._plan_loads(self._model, metadata)
        capture = CaptureResult(source_replay=True)
        slices, layout = [], {}
        for name, weight in sorted(weights.items()):
            boxes = plan.get_boxes(name)
            if boxes is None:
                continue
            destinations = plan.get_dest(name)
            by_box = {box: [] for box in boxes}
            full_box = tuple((0, size) for size in weight.shape)
            if destinations is None:
                if boxes != (full_box,):
                    raise IncompleteRefit(
                        f"{name}: loader fallback needs a full tensor"
                    )
            else:
                for box, target in destinations:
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
        # Match vLLM's completeness accounting even when parameters share storage.
        target_names = {
            f"{write.module}.{write.tensor}" if write.module else write.tensor
            for entry in plan.entries.values()
            for write in entry.writes or ()
        }
        capture.generator_fingerprint = self.capture_generator_fingerprint()
        self._load_plan = _LoadPlan(
            schema, capture, layout, tuple(slices), tuple(sorted(target_names))
        )
        logger.info(
            "ModelExpress vLLM load plan: %d slices, %d loader fallbacks, %.3fs",
            len(slices),
            len(
                {
                    item.checkpoint_name
                    for item in slices
                    if item.loader_shape is not None
                }
            ),
            time.perf_counter() - started,
        )
        return capture, layout

    @contextmanager
    def _reload_window(self):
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

        self._ensure_reload = ensure_reload
        try:
            yield ensure_reload
        except BaseException:
            if started:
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

        self._check_plannable(self._model)
        if (
            self._load_plan is not None
            and self.capture_generator_fingerprint()
            != self._load_plan.capture.generator_fingerprint
        ):
            raise IncompleteRefit("vLLM load-plan storage changed; restart the engine")
        next_write = 0
        fallbacks = {}

        def install_batch(batch):
            nonlocal next_write
            plan = self._load_plan
            if not isinstance(batch, SourceReplayBatch) or plan is None:
                raise IncompleteRefit("load-plan installation requires source slices")
            if batch.replay_id != plan.capture.replay_id:
                raise IncompleteRefit("load-plan source geometry was invalidated")
            ensure_reload()
            for index, recorded, value in batch.writes:
                if (
                    index != next_write
                    or index >= len(plan.slices)
                    or recorded.param_name != plan.capture.copies[index].param_name
                ):
                    raise IncompleteRefit(
                        "load-plan writes are incomplete or out of order"
                    )
                item = plan.slices[index]
                for operation, args, kwargs in recorded.op_chain:
                    value = getattr(value, operation)(*args, **dict(kwargs))
                shape = plan.capture.copies[index].dest_shape
                destinations = item.destinations
                if item.loader_shape is not None:
                    name = item.checkpoint_name
                    if name not in fallbacks:
                        fallbacks[name] = value.new_empty(item.loader_shape)
                    (view,) = destinations
                    destinations = (
                        fallbacks[name].as_strided(
                            view.shape, view.stride(), view.storage_offset()
                        ),
                    )
                for destination in destinations:
                    if recorded.dest_shape == shape:
                        destination.copy_(value.reshape(destination.shape))
                    elif destination.is_contiguous():
                        # Packed column reads describe a strided write into the box.
                        destination.as_strided(
                            recorded.dest_shape, recorded.dest_stride
                        ).copy_(value)
                    else:
                        # A vLLM view may already have its own physical strides.
                        destination.copy_(
                            value.transpose(0, 1).reshape(destination.shape)
                        )
                next_write += 1

        with (
            self._reload_window() as ensure_reload,
            set_current_vllm_config(self._vllm_config),
            prepared.consume(self._synchronize),
        ):
            prepared.apply(install_batch)
            if self._load_plan is None or next_write != len(self._load_plan.slices):
                raise IncompleteRefit("load-plan update did not receive every slice")
            ensure_reload()
            if fallbacks:
                self._model.load_weights(fallbacks.items())
            for name in self._load_plan.target_names:
                self._mark_loaded(self._model, name)
            self._finish_reload(self._model, self._model_config, self._device)
