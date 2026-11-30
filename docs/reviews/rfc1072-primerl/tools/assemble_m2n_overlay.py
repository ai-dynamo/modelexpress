#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse a qualified M2N binary only when its source and bindings are unchanged.

This assembles an overlay, not a fresh native build or an EP qualification.
The base artifact must provide include/, lib/, python-overlay/ and a
native-manifest.json recording its revision, library_sha256 and header_sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path


NATIVE_PATHS = (
    "nccl_m2n/src",
    "nccl_m2n/Makefile",
    "nccl_m2n/Makefile.common",
    "nccl_m2n/CMakeLists.txt",
    "python/nccl/_extensions/bindings/nccl_m2n.pyx",
    "python/nccl/_extensions/bindings/cynccl_m2n.pyx",
    "python/nccl/_extensions/bindings/nccl_m2n.pxd",
    "python/nccl/_extensions/bindings/cynccl_m2n.pxd",
    "python/nccl/_extensions/_binding_helpers.py",
    "python/nccl/_extensions/_runtime.py",
    "third_party/nccl",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *args])


def assemble(source: Path, revision: str, base: Path, output: Path) -> dict:
    revision = git(source, "rev-parse", f"{revision}^{{commit}}").decode().strip()
    original = json.loads((base / "native-manifest.json").read_text())
    binary_revision = original["revision"]
    diff = git(source, "diff", binary_revision, revision, "--", *NATIVE_PATHS)
    if diff:
        raise ValueError(
            "native source or bindings changed; rebuild the native artifact"
        )
    library_hash = sha256(base / "lib/libnccl_m2n.so")
    if library_hash != original["library_sha256"]:
        raise ValueError("base native library hash differs from its manifest")
    if sha256(base / "include/nccl_m2n.h") != original["header_sha256"]:
        raise ValueError("base native header hash differs from its manifest")
    recorded_library = Path(original["library"])
    relative_library = Path(
        *recorded_library.parts[recorded_library.parts.index("python-overlay") :]
    )
    if sha256(base / relative_library) != library_hash:
        raise ValueError("base overlay does not contain the attested native library")
    archive = git(source, "archive", revision, "python/nccl/m2n")
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("include", "lib", "python-overlay"):
        shutil.copytree(
            base / directory,
            output / directory,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    # Replace the facade as a whole so removed Python modules cannot survive.
    facade = output / "python-overlay/nccl/m2n"
    for path in facade.iterdir():
        if path.name == "lib":
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    # The retained environment may also contain a wheel's other CUDA variant.
    # Only the variant covered by the native manifest belongs in this artifact.
    shutil.rmtree(facade / "lib")
    target_library = output / relative_library
    target_library.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / relative_library, target_library)
    (output / "python-source.tar").write_bytes(archive)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        for member in files:
            if not member.isfile():
                continue
            relative = Path(member.name).relative_to("python/nccl/m2n")
            if ".." in relative.parts or relative.is_absolute():
                raise ValueError("invalid source archive path")
            destination = facade / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            stream = files.extractfile(member)
            if stream is None:
                raise ValueError(f"missing archive member {member.name}")
            destination.write_bytes(stream.read())
    manifest = {
        "kind": "m2n-only-source-equivalent-overlay",
        "python_m2n_revision": revision,
        "native_binary_built_from_revision": binary_revision,
        "native_source_equivalence_verified_against": revision,
        "identical_native_paths": NATIVE_PATHS,
        "library_sha256": library_hash,
        "library": str(relative_library),
        "base_manifest_sha256": sha256(base / "native-manifest.json"),
        "assembly_host_architecture": platform.machine(),
        "native_version": original.get("native_version"),
        "abi_version": original.get("abi_version"),
        "target": original.get("target"),
        "installed_packages": original.get("installed_packages", {}),
        "qualification": "CPU/GPU preflight required; EP bindings remain from the base artifact",
        "files": {
            str(path.relative_to(output)): sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
    }
    (output / "native-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="nccl-extensions Git checkout"
    )
    parser.add_argument(
        "--revision", required=True, help="exact intended Python source commit"
    )
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="new artifact directory"
    )
    args = parser.parse_args()
    manifest = assemble(args.source, args.revision, args.base_artifact, args.output)
    print(
        json.dumps(
            {"output": str(args.output), "library_sha256": manifest["library_sha256"]}
        )
    )


if __name__ == "__main__":
    main()
