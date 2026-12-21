# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate peer endpoints and embedded NIXL registrations before reads."""

from modelexpress.nixl_transfer import NixlTransferManager


def peer_endpoint(endpoint: str, agent_name: str) -> tuple[str, int]:
    try:
        host, port_text = endpoint.rsplit(":", 1)
        port = int(port_text)
    except ValueError as error:
        raise RuntimeError(
            f"Source published an unusable metadata endpoint: {endpoint!r}"
        ) from error
    if not host or not 1 <= port <= 65535 or not agent_name:
        raise RuntimeError(
            "Source published unusable NIXL connection metadata: "
            f"endpoint={endpoint!r}, agent_name={agent_name!r}"
        )
    return host, port


def load_agent_metadata(
    manager: NixlTransferManager, metadata_by_agent: dict[str, bytes]
) -> None:
    """Load the exact source registrations carried by the version manifests."""
    for expected_agent, metadata in metadata_by_agent.items():
        loaded_agent = manager.add_remote_agent(metadata)
        if isinstance(loaded_agent, bytes):
            loaded_agent = loaded_agent.decode("utf-8")
        if loaded_agent != expected_agent:
            raise RuntimeError(
                "NIXL metadata agent does not match its manifest: "
                f"expected {expected_agent!r}, got {loaded_agent!r}"
            )
