# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM-owned load geometry over the shared MX trainer-shard transport."""

from __future__ import annotations

import logging
import time

import torch

from modelexpress_rl.inference.plan import (
    EngineCapabilities,
    PreparedRuntimeTensors,
    PreparedStreamingTensors,
    SourceReplayBatch,
)
from modelexpress_rl.refit.reshard.slice_plan import (
    _row_major_strides,
    _view_to_box_perm,
)
from modelexpress_rl.refit.reshard.types import (
    CaptureResult,
    IncompleteRefit,
    RecordedCopy,
    UnsupportedReshard,
)

from .installer import _VllmInstaller

logger = logging.getLogger(__name__)


def _source_views(manifest, convert):
    sources = {
        name: torch.empty(shape, dtype=dtype, device="meta")
        for name, dtype, shape in manifest
    }
    owners = {
        value.untyped_storage()._cdata: (name, value) for name, value in sources.items()
    }
    converted = dict(sources) if convert is None else convert(dict(sources))
    result = {}
    for name, value in converted.items():
        if not isinstance(value, torch.Tensor) or not value.is_meta:
            raise UnsupportedReshard(
                "load-plan source conversion must return meta views"
            )
        owner = owners.get(value.untyped_storage()._cdata)
        if owner is None or value.dtype != owner[1].dtype:
            raise UnsupportedReshard(
                f"{name}: load-plan source conversion must preserve source storage and dtype"
            )
        result[name] = (owner[0], owner[1], value)
    return result


def _source_ops(source, part):
    box, permutation = _view_to_box_perm(
        part.storage_offset(), tuple(part.shape), tuple(part.stride()), source.shape
    )
    operations = [
        ("__getitem__", (tuple(slice(start, stop) for start, stop in box),), ())
    ]
    axes = tuple(permutation) + tuple(
        axis for axis in range(source.ndim) if axis not in permutation
    )
    if axes != tuple(range(source.ndim)):
        operations.append(("permute", (axes,), ()))
    operations.append(("reshape", (tuple(part.shape),), ()))
    return tuple(operations)


def _byte_bounds(value):
    start = value.storage_offset() * value.element_size()
    size = 1 + sum((n - 1) * stride for n, stride in zip(value.shape, value.stride()))
    return start, start + size * value.element_size()


def _model_targets(model):
    yield from model.named_parameters(remove_duplicate=False)
    for path, module in model.named_modules(remove_duplicate=False):
        for name, value in module.named_buffers(recurse=False, remove_duplicate=False):
            if name not in module._non_persistent_buffers_set:
                yield f"{path}.{name}" if path else name, value


def _target_names(owners, view):
    first, last = _byte_bounds(view)
    return tuple(
        name
        for name, start, end in owners.get(view.untyped_storage()._cdata, ())
        if start <= first and last <= end
    )


class _VllmLoadPlanInstaller(_VllmInstaller):
    """Install trainer slices inside vLLM's direct reload lifecycle.

    CaptureResult is only a transport geometry format here. vLLM supplies all
    loader geometry; no LazyWeight capture or MX layerwise replay is used.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        try:
            from vllm.model_executor.model_loader.reload import (
                check_plannable,
                finish_reload,
                plan_loads,
                start_reload,
            )
            from vllm.model_executor.model_loader.reload.direct import mark_loaded
        except ImportError as error:
            raise RuntimeError(
                "MX_REFIT_VLLM_USE_LOAD_PLAN requires vLLM's load-plan APIs"
            ) from error
        self._check_plannable = check_plannable
        self._start_reload = start_reload
        self._finish_reload = finish_reload
        self._plan_loads = plan_loads
        self._mark_loaded = mark_loaded
        self._check_plannable(self._model)
        self._active_reload = False
        self._plan = None
        self._schema = None
        self._capture = None
        self._slots = {}
        self._storage_fingerprint = None

    @property
    def capabilities(self):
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
        if not self._active_reload:
            raise RuntimeError("load-plan geometry requires an active reload")
        schema = tuple(manifest)
        if self._schema == schema:
            return self._capture, self._input_layout

        from vllm.distributed.weight_transfer.base import ParamMeta

        views = _source_views(manifest, self._convert_native_to_hf)
        metadata = [
            ParamMeta(name=name, dtype=view.dtype, shape=tuple(view.shape))
            for name, (_, _, view) in views.items()
        ]
        started = time.perf_counter()
        plan = self._plan_loads(self._model, metadata)
        capture = CaptureResult(source_replay=True)
        slots, layout = {}, {}
        owners_by_storage = {}
        for name, parameter in _model_targets(self._model):
            owners_by_storage.setdefault(parameter.untyped_storage()._cdata, []).append(
                (name, *_byte_bounds(parameter))
            )
        for name, (source_name, source, view) in views.items():
            boxes = plan.get_boxes(name)
            if boxes is None:
                continue
            destinations = plan.get_dest(name)
            writes = (
                [(tuple((0, size) for size in view.shape), None)]
                if destinations is None
                else destinations
            )
            for index, (box, destination) in enumerate(writes):
                part = view[tuple(slice(start, stop) for start, stop in box)]
                slot = f"{name}.__mx_load_plan_{index}"
                shape = tuple(part.shape)
                capture.copies.append(
                    RecordedCopy(
                        src_name=source_name,
                        op_chain=_source_ops(source, part),
                        param_name=slot,
                        dest_offset=0,
                        dest_shape=shape,
                        dest_stride=tuple(_row_major_strides(shape)),
                        dest_dtype=part.dtype,
                    )
                )
                slots[slot] = (
                    name,
                    destination,
                    ()
                    if destination is None
                    else _target_names(owners_by_storage, destination),
                )
                layout[slot] = (shape, part.dtype)
        capture.generator_fingerprint = self.capture_generator_fingerprint()
        self._storage_fingerprint = capture.generator_fingerprint
        self._plan, self._schema = plan, schema
        self._slots, self._input_layout, self._capture = slots, layout, capture
        logger.info(
            "ModelExpress vLLM load plan: %d writes, %d loader fallbacks, %.3fs",
            len(slots),
            sum(destination is None for _, destination, _ in slots.values()),
            time.perf_counter() - started,
        )
        return capture, layout

    @torch.no_grad()
    def install_streaming(self, prepared):
        from vllm.config import set_current_vllm_config

        self._check_plannable(self._model)
        if (
            self._storage_fingerprint is not None
            and self.capture_generator_fingerprint() != self._storage_fingerprint
        ):
            raise IncompleteRefit("vLLM load-plan storage changed; restart the engine")
        next_write = 0
        fallbacks = []

        def install_batch(batch):
            nonlocal next_write
            if not isinstance(batch, SourceReplayBatch) or self._capture is None:
                raise IncompleteRefit("load-plan installation requires source slices")
            if batch.replay_id != self._capture.replay_id:
                raise IncompleteRefit("load-plan source geometry was invalidated")
            for index, recorded, value in batch.writes:
                if index != next_write or index >= len(self._capture.copies):
                    raise IncompleteRefit(
                        "load-plan writes are incomplete or out of order"
                    )
                name, destination, owners = self._slots[recorded.param_name]
                for operation, args, kwargs in recorded.op_chain:
                    value = getattr(value, operation)(*args, **dict(kwargs))
                if destination is None:
                    # A native loader may retain its input after returning.
                    fallbacks.append((name, value.clone()))
                else:
                    destination.copy_(value.reshape(destination.shape))
                    for owner in owners:
                        self._mark_loaded(self._model, owner)
                next_write += 1

        with (
            set_current_vllm_config(self._vllm_config),
            prepared.consume(self._synchronize),
        ):
            self._start_reload(self._model)
            self._active_reload = True
            try:
                prepared.apply(install_batch)
                if self._capture is None or next_write != len(self._capture.copies):
                    raise IncompleteRefit(
                        "load-plan update did not receive every slice"
                    )
                if fallbacks:
                    self._model.load_weights(fallbacks)
                self._finish_reload(self._model, self._model_config, self._device)
            finally:
                self._active_reload = False
