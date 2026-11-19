# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in host timing for one collective refit, without device synchronization."""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

from . import envs


def _emit_record(record: dict[str, Any]) -> None:
    # Framework loggers can suppress INFO or propagate to several handlers.
    # This private sink is created only for an enabled profile's final record.
    logger = logging.Logger(__name__, level=logging.INFO)
    logger.propagate = False
    directory = envs.MX_NCCL_REFIT_PROFILE_DIR
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        path /= f"{socket.gethostname()}.{os.getpid()}.mx_collective.log"
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    else:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("M2N_PROFILE_JSON %s", json.dumps(record, separators=(",", ":")))
    finally:
        handler.close()


class RefitProfile:
    def __init__(self, **identity: Any):
        self.identity = identity
        self.spans: list[dict[str, Any]] = []
        self.aggregates: dict[tuple, dict[str, Any]] = {}
        self._stack: list[dict[str, Any]] = []
        self._emitted = False

    @contextmanager
    def span(self, name: str, *, group_id=None, aggregate=False):
        parent = self._stack[-1] if self._stack else None
        if group_id is None and parent is not None:
            group_id = parent["group_id"]
        item = {
            "name": name,
            "parent_span_id": parent["span_id"] if parent is not None else None,
            "group_id": group_id,
        }
        if not aggregate:
            item["span_id"] = len(self.spans)
            self.spans.append(item)
            self._stack.append(item)
        started = time.monotonic()
        try:
            yield
        except BaseException as error:
            item["error_type"] = type(error).__name__
            raise
        finally:
            ended = time.monotonic()
            if aggregate:
                key = (name, item["parent_span_id"], group_id)
                total = self.aggregates.setdefault(
                    key, {**item, "duration_s": 0.0, "count": 0, "error_count": 0}
                )
                total["duration_s"] += ended - started
                total["count"] += 1
                total["error_count"] += int("error_type" in item)
            else:
                item.update(start_s=started, end_s=ended, duration_s=ended - started)
                self._stack.pop()

    def emit(self, status: str) -> None:
        if self._emitted:
            return
        self._emitted = True
        record = {
            "schema_version": 1,
            "component": "mx_collective",
            "profile_enabled": True,
            "clock": "time.monotonic",
            "completion_scope": "local_worker",
            **self.identity,
            "status": status,
            "spans": self.spans,
            "aggregated_host_spans": list(self.aggregates.values()),
        }
        try:
            _emit_record(record)
        except Exception:
            # A diagnostics sink must not change the round's outcome.
            pass


def span(profile: RefitProfile | None, name: str, **kwargs):
    return nullcontext() if profile is None else profile.span(name, **kwargs)


def profiled(name: str, *, group_arg: str | None = None, aggregate=False):
    """Time a normal method, taking its current round recorder from ``self``."""

    def decorate(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            profile = self._profile
            if profile is None:
                return method(self, *args, **kwargs)
            group_id = None
            if group_arg is not None:
                group_id = args[0] if args else kwargs.get(group_arg)
            with profile.span(name, group_id=group_id, aggregate=aggregate):
                return method(self, *args, **kwargs)

        return call

    return decorate


def profiled_round(*, begin=False, finish=False, cleanup=False):
    """Buffer one client round, retaining it while a success report is pending."""

    def decorate(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            if not self._profile_enabled:
                return method(self, *args, **kwargs)
            version = args[0] if args else kwargs.get("version")
            if begin and not self._round_started and not self._report_pending:
                if (
                    self._profile is not None
                    and self._profile.identity["version"] != version
                ):
                    self._profile.emit("abandoned")
                    self._profile = None
                if self._profile is None:
                    self._profile = RefitProfile(
                        model_name=self._model_name,
                        version=version,
                        role=self._profile_role,
                        rank=self._index_in_role,
                        worker_id=self._worker_id,
                    )
            profile = self._profile
            if profile is None:
                return method(self, *args, **kwargs)
            if self._half is not None:
                self._half._profile = profile
            status = None
            try:
                with profile.span(method.__name__):
                    result = method(self, *args, **kwargs)
                if finish:
                    status = "completed"
                elif cleanup:
                    status = "aborted"
                return result
            except BaseException:
                if not self._round_started and not self._report_pending:
                    status = "failed"
                raise
            finally:
                if status is not None:
                    profile.emit(status)
                    self._profile = None
                    if self._half is not None:
                        self._half._profile = None

        return call

    return decorate


class _TimedContext:
    """Measure context entry/exit without changing exception suppression."""

    def __init__(self, profile, name, context):
        self.profile, self.name, self.context = profile, name, context

    def __enter__(self):
        with span(self.profile, self.name + ".enter"):
            return self.context.__enter__()

    def __exit__(self, *exc):
        with span(self.profile, self.name + ".exit"):
            return self.context.__exit__(*exc)


def timed_context(profile, name, context):
    return context if profile is None else _TimedContext(profile, name, context)
