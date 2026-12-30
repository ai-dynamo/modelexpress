# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replica admission for immutable checkpoint inputs, independent of engine layout."""

from __future__ import annotations

import logging
import random
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import grpc

from . import auth, envs, fanout_pb2_grpc, topology
from . import fanout_pb2 as pb
from .client import _parse_server_address

logger = logging.getLogger(__name__)
_VERSION = 1
_RPC_TIMEOUT = 5
_WAIT_TIMEOUT = 3300


def gather_results(adapter, stage, operation):
    """Make local validation and RPC errors visible to all ranks in this round."""
    try:
        value = operation()
        error = None
    except Exception as exc:  # noqa: BLE001 - every rank must enter the vote
        value = None
        error = f"{type(exc).__name__}: {exc}"
    states = adapter.all_gather_state((error, value))
    for failure, _ in states:
        if failure is not None:
            raise RuntimeError(f"checkpoint {stage} failed: {failure}")
    return [v for _, v in states]


@dataclass(frozen=True)
class Group:
    server: str
    checkpoint: str
    domain: str
    world: int
    policy: str


def _group(checkpoint, world, policy):
    if not envs.MX_SERVER_ADDRESS or envs.MX_P2P_COLD_START:
        raise ValueError(
            "MX_CROSSTOP requires MX_SERVER_ADDRESS and no second cold election"
        )
    placement = topology.resolve_policy()
    if placement and (placement.enforcement != "required" or not placement.local_value):
        raise ValueError(
            "checkpoint fan-out requires a known, required transfer domain"
        )
    domain = f"{placement.domain}={placement.local_value}" if placement else ""
    return Group(
        _parse_server_address(envs.MX_SERVER_ADDRESS), checkpoint, domain, world, policy
    )


class _Heartbeat:
    """A load slot and a published source have separate lifetimes."""

    def __init__(self, stub, request, ttl_ms):
        self.stub = stub
        self.request = request
        self.failed = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(ttl_ms,), daemon=True)
        self.thread.start()

    def _run(self, ttl_ms):
        try:
            while not self.stop.wait(ttl_ms / 3000):
                ttl_ms = self.stub.RenewSlot(self.request, timeout=_RPC_TIMEOUT).ttl_ms
                if ttl_ms <= 0:
                    raise RuntimeError("expired lease")
        except (grpc.RpcError, RuntimeError) as exc:
            self.failed = exc
            logger.error("Checkpoint lease lost: %s", exc)

    def close(self):
        self.stop.set()
        self.thread.join()

    def check(self):
        if self.failed is not None:
            raise RuntimeError("lost checkpoint lease") from self.failed


class Assignment:
    def __init__(self, adapter, stub, member, slot):
        self.adapter = adapter
        self.stub = stub
        self.member = dict(member, assignment_id=slot.assignment_id)
        self.slot = slot
        self.cold = slot.HasField("cold_start")
        self.lifetime = ExitStack()
        self.publication = None
        self.part = None
        self.heartbeat = _Heartbeat(
            stub, pb.RenewSlotRequest(**self.member), slot.ttl_ms
        )

    def publish(self, generation, endpoint):
        if not self.cold:
            raise RuntimeError("only the disk reader may publish")
        self.part = (generation, endpoint)

    def _release(self, outcome):
        request = pb.ReleaseSlotRequest(**self.member, outcome=outcome)
        if outcome == pb.TRANSFER_OUTCOME_SUCCESS and self.publication:
            request.publication.CopyFrom(self.publication)
        self.stub.ReleaseSlot(request, timeout=_RPC_TIMEOUT)

    def commit(self, failure=None):
        def validate():
            if failure is not None:
                raise failure
            self.heartbeat.check()
            if self.cold and not self.part:
                raise RuntimeError("missing source publication")

            return self.part

        parts = gather_results(self.adapter, "install", validate)
        if self.cold:
            generation = parts[0][0]
            if any(g != generation for g, _ in parts):
                raise ValueError("source ranks disagree on publication")
            self.publication = pb.CheckpointPublication(
                generation=generation, endpoints=[address for _, address in parts]
            )
        self.heartbeat.close()
        gather_results(
            self.adapter, "release", lambda: self._release(pb.TRANSFER_OUTCOME_SUCCESS)
        )
        if self.cold:
            request = pb.RenewSlotRequest(
                **self.member, generation=self.publication.generation
            )
            # Renew once synchronously to confirm the final release committed.
            periods = gather_results(
                self.adapter,
                "publish",
                lambda: self.stub.RenewSlot(request, timeout=_RPC_TIMEOUT).ttl_ms,
            )
            self.heartbeat = _Heartbeat(self.stub, request, min(periods))

    def abort(self):
        self.heartbeat.close()
        try:
            self._release(pb.TRANSFER_OUTCOME_FAILED_LOCAL)
        except grpc.RpcError:
            logger.debug(
                "Failed or already revoked checkpoint assignment", exc_info=True
            )


def _acquire(adapter, stub, member, world):
    request = pb.AcquireSlotRequest(
        **member, replica_world_size=world, cold_pools=[pb.COLD_POOL_STORAGE]
    )
    deadline = time.monotonic() + _WAIT_TIMEOUT
    delay = 0.1
    logged_wait = False

    def poll():
        if time.monotonic() >= deadline:
            raise TimeoutError("checkpoint admission timed out")
        slot = stub.AcquireSlot(request, timeout=_RPC_TIMEOUT)
        if slot.checkpoint_version != _VERSION:
            raise ValueError("incompatible fan-out service")
        decision = slot.WhichOneof("decision")
        if decision == "wait":
            return None
        if not slot.assignment_id or not slot.ttl_ms:
            raise ValueError("missing checkpoint lease")
        if decision == "pull_from_peer":
            pub = slot.pull_from_peer.publication
            if not pub.endpoints or not pub.generation:
                raise ValueError("missing checkpoint publication")
        elif decision != "cold_start" or slot.cold_start.pool != pb.COLD_POOL_STORAGE:
            raise ValueError("unexpected checkpoint decision")
        return slot.SerializeToString()

    while True:
        replies = gather_results(adapter, "acquire", poll)
        if None not in replies:
            slots = [pb.AcquireSlotResponse.FromString(reply) for reply in replies]
            ttl = min(s.ttl_ms for s in slots)
            for slot in slots:
                slot.ttl_ms = ttl
            if any(s != slots[0] for s in slots):
                raise RuntimeError("checkpoint assignments differ across ranks")
            return slots[0]
        if not logged_wait and request.worker_rank == 0:
            logger.info(
                "MX_CROSSTOP replica=%s tp=%d decision=wait checkpoint=%s timeout_s=%d",
                request.replica_key,
                world,
                request.checkpoint.digest,
                _WAIT_TIMEOUT,
            )
            logged_wait = True
        # A source can commit in the middle of the round. Every rank polls
        # again, including ranks that already received an assignment.
        time.sleep(random.uniform(delay / 2, delay))
        delay = min(delay * 2, 2.0)


@contextmanager
def admission(adapter, checkpoint, world, policy):
    """Hold one assignment until all ranks have installed their weights."""
    rank = adapter.get_worker_rank()
    groups = gather_results(adapter, "join", lambda: _group(checkpoint, world, policy))
    group = groups[0]
    if len(groups) != world or any(g != group for g in groups):
        raise ValueError("inconsistent checkpoint group or policy")
    keys = adapter.all_gather_state(uuid.uuid4().hex if rank == 0 else None)
    if not keys[0] or any(keys[1:]):
        raise ValueError("expected one replica leader")
    member = {
        "checkpoint": pb.CheckpointKey(
            version=_VERSION, digest=checkpoint, domain=group.domain
        ),
        "replica_key": keys[0],
        "worker_rank": rank,
    }
    channel = auth.with_auth(grpc.insecure_channel(group.server))
    keep = False
    try:
        stub = fanout_pb2_grpc.FanoutServiceStub(channel)
        started = time.monotonic()
        slot = _acquire(adapter, stub, member, world)
        logger.info(
            "MX_CROSSTOP replica=%s rank=%d assignment=%s decision=%s wait_s=%.3f",
            keys[0],
            rank,
            slot.assignment_id,
            slot.WhichOneof("decision"),
            time.monotonic() - started,
        )
        assignment = Assignment(adapter, stub, member, slot)
        try:
            failure = None
            try:
                yield assignment
            except Exception as exc:  # noqa: BLE001 - vote down the entire installation
                failure = exc
            assignment.commit(failure)
            if assignment.cold:
                # The model owns publication renewals independently of active read leases.
                assignment.lifetime.callback(channel.close)
                assignment.lifetime.callback(assignment.heartbeat.close)
                keep = True
        except BaseException:
            assignment.abort()
            raise
    finally:
        if not keep:
            channel.close()
