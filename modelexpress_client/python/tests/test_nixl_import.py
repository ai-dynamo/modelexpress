# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
from types import ModuleType

import pytest
import torch

from modelexpress._nixl import load_nixl_api


@pytest.mark.parametrize("cuda", ["12.9", "13.0"])
def test_load_nixl_api_prefers_matching_cuda_package(monkeypatch, cuda) -> None:
    monkeypatch.setattr(torch.version, "cuda", cuda)
    expected = f"nixl_cu{cuda.split('.')[0]}._api"
    apis = {name: ModuleType(name) for name in ("nixl_cu12._api", "nixl_cu13._api")}
    attempted = []

    def import_module(name: str) -> ModuleType:
        attempted.append(name)
        if name in apis:
            return apis[name]
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", import_module)

    assert load_nixl_api() is apis[expected]
    assert attempted == [expected]


def test_load_nixl_api_does_not_try_other_cuda_major(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    attempted = []

    def import_module(name):
        attempted.append(name)
        raise ModuleNotFoundError(name, name=name)

    monkeypatch.setattr(importlib, "import_module", import_module)
    assert load_nixl_api() is None
    assert attempted == ["nixl_cu12._api", "nixl._api"]


def test_load_nixl_api_falls_back_to_meta_package(monkeypatch) -> None:
    api = ModuleType("nixl._api")

    def import_module(name: str) -> ModuleType:
        if name == "nixl._api":
            return api
        raise ModuleNotFoundError(f"No module named {name}", name=name)

    monkeypatch.setattr(importlib, "import_module", import_module)

    assert load_nixl_api() is api


def _meta_package_error(wheel: str) -> ImportError:
    error = ImportError(f"{wheel} is not installed")
    error.__cause__ = ModuleNotFoundError(f"No module named {wheel}", name=wheel)
    return error


@pytest.mark.parametrize("selected", ["nixl_cu13", "nixl_cu14"])
def test_load_nixl_api_uses_installed_wheel_without_cuda(monkeypatch, selected) -> None:
    monkeypatch.setattr(torch.version, "cuda", None)
    api = ModuleType("nixl_cu12._api")

    def import_module(name: str) -> ModuleType:
        if name == "nixl._api":
            raise _meta_package_error(selected)
        if name == api.__name__:
            return api
        raise ModuleNotFoundError(name, name=name.split(".")[0])

    monkeypatch.setattr(importlib, "import_module", import_module)

    assert load_nixl_api() is api


@pytest.mark.parametrize("cuda", [None, "12.9"])
def test_load_nixl_api_reraises_missing_wheel(monkeypatch, cuda) -> None:
    monkeypatch.setattr(torch.version, "cuda", cuda)
    error = _meta_package_error("nixl_cu13")

    def import_module(name: str) -> ModuleType:
        if name == "nixl._api":
            raise error
        raise ModuleNotFoundError(name, name=name.split(".")[0])

    monkeypatch.setattr(importlib, "import_module", import_module)

    with pytest.raises(ImportError) as exc_info:
        load_nixl_api()
    assert exc_info.value is error


@pytest.mark.parametrize(
    "cause",
    [
        ModuleNotFoundError("No module named nixl_cu13._api", name="nixl_cu13._api"),
        ModuleNotFoundError("No module named libfoo", name="libfoo"),
        ImportError("broken native dependency", name="nixl_cu13"),
    ],
)
def test_load_nixl_api_reraises_broken_wheel(monkeypatch, cause) -> None:
    monkeypatch.setattr(torch.version, "cuda", None)
    error = ImportError("cannot load NIXL")
    error.__cause__ = cause
    attempted = []

    def import_module(name: str) -> ModuleType:
        attempted.append(name)
        raise error

    monkeypatch.setattr(importlib, "import_module", import_module)

    with pytest.raises(ImportError) as exc_info:
        load_nixl_api()
    assert exc_info.value is error
    assert attempted == ["nixl._api"]


def test_load_nixl_api_reraises_internal_import_error(monkeypatch) -> None:
    def import_module(name: str) -> ModuleType:
        raise ImportError(f"{name} has a broken native dependency")

    monkeypatch.setattr(importlib, "import_module", import_module)

    try:
        load_nixl_api()
    except ImportError as exc:
        assert "broken native dependency" in str(exc)
    else:
        raise AssertionError("internal ImportError was swallowed")


def test_load_nixl_api_reraises_missing_dependency(monkeypatch) -> None:
    def import_module(name: str) -> ModuleType:
        raise ModuleNotFoundError("No module named libfoo", name="libfoo")

    monkeypatch.setattr(importlib, "import_module", import_module)

    try:
        load_nixl_api()
    except ModuleNotFoundError as exc:
        assert exc.name == "libfoo"
    else:
        raise AssertionError("missing dependency was swallowed")
