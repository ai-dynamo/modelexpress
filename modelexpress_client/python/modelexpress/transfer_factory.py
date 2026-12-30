# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Factory for selecting the ModelExpress weight transfer manager backend."""

from __future__ import annotations

from typing import Any

from . import envs
from .accelerators import AcceleratorBackend

SUPPORTED_TRANSFER_BACKENDS = ("nixl", "mooncake")


def create_transfer_manager(
    *,
    agent_name: str,
    device_id: int,
    listen_port: int | None = None,
    accelerator_backend: AcceleratorBackend | None = None,
    backend: str | None = None,
) -> Any:
    """Create a NIXL or Mooncake transfer manager based on ``MX_TRANSFER_BACKEND``."""
    resolved = (backend or envs.MX_TRANSFER_BACKEND).strip().lower()
    if resolved == "nixl":
        from .nixl_transfer import NixlTransferManager

        return NixlTransferManager(
            agent_name=agent_name,
            device_id=device_id,
            listen_port=listen_port,
            accelerator_backend=accelerator_backend,
        )
    if resolved == "mooncake":
        from .mooncake_transfer import MooncakeTransferManager

        return MooncakeTransferManager(
            agent_name=agent_name,
            device_id=device_id,
            listen_port=listen_port,
            accelerator_backend=accelerator_backend,
        )
    raise ValueError(
        f"Unsupported MX_TRANSFER_BACKEND={resolved!r}; "
        f"supported values are {', '.join(SUPPORTED_TRANSFER_BACKENDS)}"
    )
