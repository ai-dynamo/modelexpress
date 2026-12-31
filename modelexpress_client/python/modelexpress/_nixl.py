# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIXL Python package compatibility."""

from __future__ import annotations

import importlib
import re
from importlib.metadata import PackageNotFoundError, version as package_version
from types import ModuleType

from packaging.version import InvalidVersion, Version


def require_ephemeral_listener(api: ModuleType) -> None:
    """Reject older NIXL wheels where listen_port=0 means the fixed port 8888."""
    package = api.__name__.split(".", 1)[0]
    try:
        installed = package_version(package)
        supported = Version(installed) >= Version("1.2.0")
    except (PackageNotFoundError, InvalidVersion) as exc:
        raise RuntimeError(
            f"Cannot verify {package}: an ephemeral metadata listener requires NIXL >=1.2.0"
        ) from exc
    if not supported:
        raise RuntimeError(
            f"An ephemeral metadata listener requires NIXL >=1.2.0; "
            f"loaded {package}=={installed}. Upgrade the NIXL wheel before using "
            "TCP or an independent draft receiver."
        )


def load_nixl_api() -> ModuleType | None:
    """Prefer the NIXL wheel matching PyTorch's CUDA build.

    Both CUDA wheels can be installed; importing another major can load
    incompatible UCX libraries before NIXL initializes.
    """
    from torch.version import cuda

    packages = (
        (f"nixl_cu{cuda.split('.', 1)[0]}", "nixl")
        if cuda else ("nixl", "nixl_cu13", "nixl_cu12")
    )
    wheel_error = None
    for package in packages:
        module_name = f"{package}._api"
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name not in {package, module_name}:
                raise
            continue
        except ImportError as exc:
            # Without a CUDA build of PyTorch, the meta package still picks a wheel
            # from any imported cuda.bindings, even if that wheel is not installed.
            cause = exc.__cause__
            if (
                cuda
                or package != "nixl"
                or not isinstance(cause, ModuleNotFoundError)
                or not re.fullmatch(r"nixl_cu\d+", cause.name or "")
            ):
                raise
            wheel_error = exc
    if wheel_error is not None:
        raise wheel_error
    return None
