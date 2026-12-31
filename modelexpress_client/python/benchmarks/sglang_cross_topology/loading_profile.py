# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, test-only host-wall profiling; does not change transfer behavior."""

import functools
import math
import threading
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def size_bucket(nbytes):
    for limit, name in (
        (8, "<=8B"),
        (4096, "<=4KiB"),
        (2**20, "<=1MiB"),
        (64 * 2**20, "<=64MiB"),
    ):
        if nbytes <= limit:
            return name
    return ">64MiB"


class LoadingProfile:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.owner = threading.get_ident()
        self.stack = []
        self.bucket = "setup"
        self.stats = defaultdict(lambda: [0, 0.0, 0.0])
        self.inputs = defaultdict(lambda: [0, 0])
        self.allocations = defaultdict(lambda: [0, 0])

    @contextmanager
    def span(self, name):
        # Background engine and HTTP work is not part of this rank's serial path.
        if threading.get_ident() != self.owner:
            yield
            return
        frame = [self.clock(), 0.0, self.bucket, name]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = self.clock() - frame[0]
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            row = self.stats[(frame[2], name)]
            row[0] += 1
            row[1] += elapsed
            row[2] += elapsed - frame[1]

    def wrap(self, name, fn):
        @functools.wraps(fn)
        def timed(*args, **kwargs):
            with self.span(name):
                return fn(*args, **kwargs)

        return timed

    def iterate(self, iterator):
        try:
            while True:
                self.bucket = "stream"
                with self.span("stream_next"):
                    try:
                        item = next(iterator)
                    except StopIteration:
                        return
                tensor = item[1]
                self.bucket = size_bucket(tensor.numel() * tensor.element_size())
                del tensor
                with self.span("native_install"):
                    yield item
                del item
        finally:
            iterator.close()
            self.bucket = "setup"

    def payload(self):
        return {
            "units": "host_wall_seconds",
            "scope": "loading_thread_only; inclusive spans overlap; exclusive spans partition wall time",
            "stages": [
                {
                    "bucket": bucket,
                    "stage": stage,
                    "calls": row[0],
                    "inclusive_seconds": row[1],
                    "exclusive_seconds": row[2],
                }
                for (bucket, stage), row in sorted(self.stats.items())
            ],
            "allocations": {
                k: {"count": v[0], "bytes": v[1]} for k, v in self.allocations.items()
            },
            "inputs": {
                k: {"count": v[0], "bytes": v[1]} for k, v in self.inputs.items()
            },
        }

    @contextmanager
    def instrument(self):
        import torch

        from modelexpress import nixl_transfer
        from modelexpress.cross_topology import capture
        from modelexpress.cross_topology import transfer as ct
        from modelexpress.engines.sglang import nvfp4_placement
        from modelexpress.engines.sglang.adapter import SglangAdapter

        manager = nixl_transfer.NixlTransferManager
        transport = ct.NixlReshardTransport
        original_iter = ct.ReceivedWeights.__iter__
        original_buffer = ct._receive_buffer
        original_verify = ct.ReceivedWeights._verify
        original_reads = ct.ReceivedWeights._read_views
        original_sync = torch.cuda.synchronize
        original_cpu = torch.Tensor.cpu
        original_hashlib = capture.hashlib
        profile = self

        @contextmanager
        def bucket(name):
            previous = profile.bucket
            profile.bucket = name
            try:
                yield
            finally:
                profile.bucket = previous

        def allocate(shape, dtype, device):
            nbytes = math.prod(shape) * dtype.itemsize
            with bucket(size_bucket(nbytes)), profile.span("allocate"):
                profile.allocations[profile.bucket][0] += 1
                profile.allocations[profile.bucket][1] += nbytes
                return original_buffer(shape, dtype, device)

        def verify(stream, name, tensor):
            nbytes = tensor.numel() * tensor.element_size()
            with bucket(size_bucket(nbytes)):
                profile.inputs[profile.bucket][0] += 1
                profile.inputs[profile.bucket][1] += nbytes
                return original_verify(stream, name, tensor)

        def reads(stream, items):
            with bucket("batch"):
                return original_reads(stream, items)

        def synchronize(*args, **kwargs):
            parent = profile.stack[-1][3] if profile.stack else ""
            stage = {"stream_next": "consumer_fence", "await_fence": "read_fence"}.get(
                parent, "cuda_fence"
            )
            with profile.span(stage):
                return original_sync(*args, **kwargs)

        def cpu(tensor, *args, **kwargs):
            if profile.stack and profile.stack[-1][3] == "checksum":
                with profile.span("checksum_d2h"):
                    return original_cpu(tensor, *args, **kwargs)
            return original_cpu(tensor, *args, **kwargs)

        class HashProxy:
            def __getattr__(self, name):
                return getattr(original_hashlib, name)

            def sha256(self, *args, **kwargs):
                with profile.span("checksum_hash"):
                    return original_hashlib.sha256(*args, **kwargs)

        class ClockProxy:
            def __getattr__(self, name):
                return getattr(time, name)

            def sleep(self, seconds):
                with profile.span("poll_sleep"):
                    time.sleep(seconds)

        hooks = [
            (ct, "_receive", "manifest_setup"),
            (ct, "plan_tensor", "planning"),
            (nvfp4_placement, "plan_nvfp4_placement", "expert_planning"),
            (nvfp4_placement.ExpertPlacement, "load_staged", "expert_install"),
            (ct, "tensor_digest", "checksum"),
            (ct.ReceivedWeights, "_copy_owned", "handoff_copy"),
            (manager, "initialize", "agent_init"),
            (manager, "add_remote_agent", "remote_metadata"),
            (manager, "register_additional_tensors", "registration"),
            (manager, "deregister_tensors", "deregistration"),
            (manager, "post_read_batch", "prepare_submit"),
            (manager, "_wait_for_xfers", "completion_poll"),
            (manager, "_release_xfer_handle", "handle_release"),
            (manager, "await_read_batches", "await_fence"),
            (manager, "shutdown", "shutdown"),
            (transport, "post_reads", "read_dispatch"),
            (SglangAdapter, "after_weight_iter_load", "postprocess"),
        ]
        with ExitStack() as patches:
            patches.enter_context(patch.object(torch.Tensor, "cpu", cpu))
            patches.enter_context(patch.object(capture, "hashlib", HashProxy()))
            patches.enter_context(patch.object(torch.cuda, "synchronize", synchronize))
            gather = self.wrap("group_agreement", SglangAdapter.gather_load_state)
            patches.enter_context(
                patch.object(SglangAdapter, "gather_load_state", staticmethod(gather))
            )
            for obj, attr, stage in hooks:
                patches.enter_context(
                    patch.object(obj, attr, self.wrap(stage, getattr(obj, attr)))
                )
            patches.enter_context(patch.object(ct, "_receive_buffer", allocate))
            patches.enter_context(patch.object(ct.ReceivedWeights, "_verify", verify))
            patches.enter_context(
                patch.object(ct.ReceivedWeights, "_read_views", reads)
            )
            patches.enter_context(patch.object(nixl_transfer, "time", ClockProxy()))
            patches.enter_context(
                patch.object(
                    ct.ReceivedWeights,
                    "__iter__",
                    lambda stream: self.iterate(original_iter(stream)),
                )
            )
            with self.span("load_total"):
                yield
