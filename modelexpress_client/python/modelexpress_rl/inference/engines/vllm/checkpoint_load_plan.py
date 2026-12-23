# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local checkpoint installation through vLLM's direct reload and load plan."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

import torch

from modelexpress_rl.refit.reshard.types import IncompleteRefit
from modelexpress_rl.refit.timing import refit_span
from modelexpress_rl.utils import index_checkpoint_tensors, tied_tensor_names

from .inplace import Peers, with_staged_deltas
from .install_plan import _tensor_geometry


def checkpoint_loader(load_config, path: str | Path):
    """Return vLLM's default loader for the prepared checkpoint at ``path``.

    A delta leaves the seed's tied alias bytes stale on disk, so the loader
    drops the aliases that the checkpoint's config.json ties.
    """
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    tied = tied_tensor_names(path)
    if not tied:
        return DefaultModelLoader(load_config)

    class _TiedAliasFilter(DefaultModelLoader):
        def get_all_weights(self, model_config, model):
            for item in super().get_all_weights(model_config, model):
                if item[0] not in tied:
                    yield item

    return _TiedAliasFilter(load_config)


def _layout(model, device):
    # Graphs can also reference tensors kept outside PyTorch's registries.
    plain = (
        (f"{path}.{name}", value)
        for path, module in model.named_modules(remove_duplicate=False)
        for name, value in vars(module).items()
        if isinstance(value, torch.Tensor)
        and value.device.type == device.type
        and (device.index is None or value.device.index == device.index)
    )
    return tuple(
        (name, id(tensor), _tensor_geometry(tensor))
        for name, tensor in (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
            *plain,
        )
    )


@contextmanager
def _agree(peers: Peers | None, phase: str) -> Iterator[None]:
    """All TP ranks must pass validation before writing, and reload before commit."""
    success = False
    try:
        yield
        success = True
    finally:
        if peers is not None:
            status = torch.tensor([int(success)], dtype=torch.int32, device="cpu")
            agreed = peers.agree(status)
            if success and not agreed[0]:
                raise IncompleteRefit(
                    f"checkpoint {phase} failed on a tensor-parallel peer"
                )


class CheckpointLoadPlanInstaller:
    """Own the cached upstream plan and sources until the device fence completes.

    All calls, including the first plan build, require a paused engine. A failed
    reload is not rolled back: retain its sources and require engine recreation.
    """

    def __init__(
        self,
        model,
        vllm_config,
        model_config,
        device,
        synchronize: Callable[[], None],
        *,
        seed_checkpoint_path: str | Path | None,
    ) -> None:
        try:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.reload import check_plannable
        except ImportError as error:
            raise RuntimeError(
                "checkpoint load plans require vLLM's public direct-reload/load-plan APIs"
            ) from error

        with set_current_vllm_config(vllm_config):
            check_plannable(model)
        if getattr(model, "secondary_weights", ()):
            raise IncompleteRefit(
                "checkpoint load plans do not support secondary weight sources"
            )
        self._seed_checkpoint_path = seed_checkpoint_path
        self._model = model
        self._vllm_config = vllm_config
        self._model_config = model_config
        self._device = device
        self._synchronize = synchronize
        self._plan = None
        self._key = None
        self._failed_sources = None

    def check_healthy(self) -> None:
        if self._failed_sources is not None:
            raise IncompleteRefit(
                "direct checkpoint install failed; recreate the engine before retrying"
            )

    @cached_property
    def _seed_shapes(self) -> dict[str, tuple[int, ...]]:
        # vLLM 0.34 can plan a subset. Check the cold checkpoint headers once
        # so even the first update cannot leave part of a fused weight stale.
        seed = self._seed_checkpoint_path or self._model_config.model
        try:
            _, _, metadata = index_checkpoint_tensors(seed)
        except (OSError, ValueError) as error:
            raise IncompleteRefit(
                f"checkpoint load plans require local safetensors at {seed!r}"
            ) from error
        unused = getattr(self._model, "is_unused_checkpoint_weight", None)
        return {
            name: tuple(info["shape"])
            for name, info in metadata.items()
            if unused is None or not unused(name)
        }

    def _validate_sources(self, sources):
        schema = tuple(
            (name, tensor.dtype, tuple(tensor.shape)) for name, tensor in sources
        )
        shapes = {name: shape for name, _, shape in schema}
        if not schema or len(shapes) != len(schema):
            raise IncompleteRefit(
                "checkpoint weights must be nonempty and uniquely named"
            )
        for name, dtype, _ in schema:
            if dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise IncompleteRefit(
                    f"unsupported checkpoint dtype {dtype} for {name!r}"
                )
            if dtype != self._model_config.dtype:
                raise IncompleteRefit(
                    f"checkpoint tensor {name!r} has dtype {dtype}, expected serving "
                    f"dtype {self._model_config.dtype} for direct installation"
                )
        for name, expected in self._seed_shapes.items():
            if shapes.get(name) != expected:
                raise IncompleteRefit(
                    f"checkpoint tensor {name!r} expected shape {expected}, "
                    f"got {shapes.get(name, 'missing')}"
                )
        return schema

    @torch.no_grad()
    def install(
        self, path: str | Path, *, peers: Peers | None, overlay: Sequence[Path] = ()
    ) -> None:
        self.check_healthy()
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(self._vllm_config):
            with _agree(peers, "validation"):
                from vllm.distributed.weight_transfer.base import ParamMeta
                from vllm.model_executor.model_loader.reload import (
                    finish_reload,
                    load_planned,
                    plan_loads,
                    start_reload,
                )

                if not Path(path).is_dir():
                    raise IncompleteRefit(
                        f"expected a local checkpoint directory at {path!r}"
                    )
                load_config = copy.copy(self._vllm_config.load_config)
                object.__setattr__(load_config, "load_format", "safetensors")
                model_config = copy.copy(self._model_config)
                object.__setattr__(model_config, "model", str(path))
                object.__setattr__(model_config, "revision", None)
                loader = checkpoint_loader(load_config, path)
                # Keep source storage, including mmap views, until synchronization.
                weights = loader.get_all_weights(model_config, self._model)
                sources = list(with_staged_deltas(weights, overlay))
                schema = self._validate_sources(sources)
                runtime_layout = _layout(self._model, self._device)
            held = []
            try:
                with _agree(peers, "reload"):
                    start_reload(self._model)
                    # The plan holds views into checkpoint storage. Post-processing
                    # can restore the same runtime layout over different views.
                    key = (schema, _layout(self._model, self._device))
                    if self._plan is None or self._key != key:
                        self._plan = plan_loads(
                            self._model,
                            [
                                ParamMeta(name, dtype, shape)
                                for name, dtype, shape in schema
                            ],
                        )
                    # Native fallback loaders may mutate their inputs.
                    held = [
                        (
                            name,
                            tensor.clone()
                            if self._plan.get_dest(name) is None
                            else tensor,
                        )
                        for name, tensor in sources
                    ]
                    load_planned(self._model, self._plan, held)
                    finish_reload(self._model, self._model_config, self._device)
                    with refit_span("post_install"):
                        self._synchronize()
                    if _layout(self._model, self._device) != runtime_layout:
                        raise IncompleteRefit(
                            "direct reload changed graph-bound runtime tensors"
                        )
                self._key = key
            except BaseException:
                self._plan = self._key = None
                self._failed_sources = (sources, held)
                raise
