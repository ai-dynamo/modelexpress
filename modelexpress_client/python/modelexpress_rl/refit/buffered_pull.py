# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slot names and notifications shared by both ends of a buffered pull."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

BUFFERED_SLOT_PREFIX = "mx-buffered-slot/"
BUFFERED_HEADER_PREFIX = "mx-buffered-header/"
BUFFERED_HEADER_BYTES = 1024**2
POLL_SECONDS = 0.001
SLOT_SCHEMA = "mx.reshard.buffered_slots.v1"
_NOTIFICATION_PREFIX = b"mx-bucket:"


@dataclass(frozen=True)
class PublishedSlot:
    """A reader's registered DRAM range and its fixed-size bucket header."""

    reader_id: str
    slot_id: int
    addr: int
    capacity_bytes: int
    header_addr: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.reader_id, str)
            or not self.reader_id
            or type(self.slot_id) is not int
            or self.slot_id < 0
            or any(
                type(x) is not int or x <= 0
                for x in (self.addr, self.capacity_bytes, self.header_addr)
            )
        ):
            raise ValueError("invalid trainer slot registration")


@dataclass(frozen=True)
class SlotManifest:
    agent_metadata: bytes
    agent_name: str
    metadata_endpoint: str
    slots: list[PublishedSlot]

    def __post_init__(self) -> None:
        self.validate_slots(self.slots)

    @staticmethod
    def validate_slots(slots: list[PublishedSlot]) -> None:
        if not slots or len({(s.reader_id, s.slot_id) for s in slots}) != len(slots):
            raise ValueError("empty or duplicate trainer slot registration")
        # Readers of the same slot share one acknowledgement fence. Different
        # slots can be refilled independently, so their byte ranges must be disjoint.
        end = 0
        owner = None
        for slot in sorted(slots, key=lambda s: s.addr):
            if slot.addr < end and slot.slot_id != owner:
                raise ValueError("independently reusable trainer slots overlap")
            end = max(end, slot.addr + slot.capacity_bytes)
            owner = slot.slot_id

    def encode(self) -> bytes:
        return json.dumps(
            {
                "schema": SLOT_SCHEMA,
                "agent_meta_b64": base64.b64encode(self.agent_metadata).decode("ascii"),
                "agent_name": self.agent_name,
                "metadata_endpoint": self.metadata_endpoint,
                "slots": [asdict(slot) for slot in self.slots],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()

    @classmethod
    def from_payload(cls, payload: dict) -> SlotManifest:
        if (
            payload.get("schema") != SLOT_SCHEMA
            or "tensors" in payload
            or not isinstance(payload.get("slots"), list)
        ):
            raise ValueError("expected a buffered slot manifest")
        slots = [PublishedSlot(**entry) for entry in payload["slots"]]
        return cls(
            base64.b64decode(payload["agent_meta_b64"], validate=True),
            payload["agent_name"],
            payload["metadata_endpoint"],
            slots,
        )


def storage_span(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous physical span starting at the first element, including padding."""
    if tensor.is_contiguous():
        return tensor
    size = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return tensor.as_strided((size if tensor.numel() else 0,), (1,))


def bucket_checksum(tensor: torch.Tensor) -> str:
    import torch

    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    return "sha256:" + hashlib.sha256(raw.cpu().numpy()).hexdigest()


def buffered_reader_id(engine: str | None, rank: int, role: str = "target") -> str:
    suffix = str(rank) if role == "target" else f"{role}/{rank}"
    return f"{engine}/{suffix}" if engine else suffix


def buffered_slot_name(reader: str, slot: int) -> str:
    """Route a stable arena registration to a rank in the rollout layout."""
    return f"{BUFFERED_SLOT_PREFIX}{reader}/{slot}"


def buffered_slot_owner(name: str) -> tuple[str, int]:
    reader, slot = name.removeprefix(BUFFERED_SLOT_PREFIX).rsplit("/", 1)
    if not name.startswith(BUFFERED_SLOT_PREFIX) or not reader or not slot.isdecimal():
        raise ValueError(f"invalid buffered trainer slot name {name!r}")
    return reader, int(slot)


def bucket_notification(*fields) -> bytes:
    return _NOTIFICATION_PREFIX + json.dumps(fields, separators=(",", ":")).encode()


def decode_bucket_notification(message: bytes) -> list | None:
    if not message.startswith(_NOTIFICATION_PREFIX):
        return None
    try:
        fields = json.loads(message[len(_NOTIFICATION_PREFIX) :])
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(fields, list)
        or len(fields) < 3
        or not all(isinstance(value, str) and value for value in fields[:3])
    ):
        return None
    return fields
