# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Freeze committed sources and build the shared runtime for a refit campaign."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True
    ).strip()


def source(checkout, output, name, paths):
    if git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Commit tracked changes before building {name}")
    revision = git(checkout, "rev-parse", "HEAD")
    archive = output / f"{name}-source.tar"
    subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "archive",
            "--format=tar",
            f"--output={archive}",
            revision,
            *paths,
        ],
        check=True,
    )
    destination = output / "source" / name
    destination.mkdir(parents=True)
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")
    return revision, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "mx-checkout",
        "primerl-checkout",
        "uv",
        "python",
        "native-artifact",
        "redis",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument(
        "--cuda-home", type=Path, help="CUDA toolkit used for runtime JIT compilation"
    )
    parser.add_argument(
        "--dependency-checkout",
        type=Path,
        help="PrimeRL checkout with initialized dependency submodules; defaults to --primerl-checkout",
    )
    parser.add_argument(
        "--library-path",
        required=True,
        help="CUDA compatibility and NCCL directories for this deployment",
    )
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists():
        raise ValueError("Use a new build directory")
    native_manifest = json.loads(
        (args.native_artifact / "native-manifest.json").read_text()
    )
    for relative, expected in native_manifest["files"].items():
        if digest(args.native_artifact / relative) != expected:
            raise ValueError(f"Native artifact changed: {relative}")
    if (
        native_manifest["native_source_equivalence_verified_against"]
        != "35c49bd571a3b121a5746a146a2e32d7076de7d0"
    ):
        raise ValueError("This campaign requires the reviewed upstream M2N source pin")
    environment = dict(os.environ, MX_SKIP_EXT="1", PYTHONDONTWRITEBYTECODE="1")
    output.mkdir(parents=True)
    mx_revision, mx_source = source(
        args.mx_checkout, output, "mx", ["modelexpress_client/python"]
    )
    primerl_revision, primerl_source = source(
        args.primerl_checkout, output, "primerl", []
    )
    dependency_sources = []
    dependency_revisions = {}
    dependency_checkout = args.dependency_checkout or args.primerl_checkout
    for name in ("verifiers", "renderers", "pydantic-config"):
        submodule = f"deps/{name}"
        expected = git(args.primerl_checkout, "rev-parse", f"HEAD:{submodule}")
        checkout = dependency_checkout / submodule
        if not (checkout / "pyproject.toml").is_file():
            raise ValueError(f"Initialize the pinned dependency submodule: {submodule}")
        if git(checkout, "rev-parse", "HEAD") != expected:
            raise ValueError(
                f"Dependency does not match the PrimeRL gitlink: {submodule}"
            )
        revision, archived = source(checkout, output, name, [])
        dependency_revisions[name] = {"revision": revision}
        dependency_sources.append(archived)
    wheels = output / "wheels"
    wheels.mkdir()
    with (output / "wheel-build.log").open("w") as log:
        for package in (
            mx_source / "modelexpress_client/python",
            primerl_source,
            primerl_source / "packages/prime-rl-configs",
            *dependency_sources,
        ):
            subprocess.run(
                [
                    str(args.uv),
                    "build",
                    "--wheel",
                    "--no-sources",
                    "--python",
                    str(args.python),
                    "--out-dir",
                    str(wheels),
                    str(package),
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    runtime = output / "runtime"
    runtime.mkdir()
    for wheel in wheels.glob("*.whl"):
        with zipfile.ZipFile(wheel) as bundle:
            if bundle.testzip() is not None:
                raise ValueError(f"Invalid wheel: {wheel.name}")
            for name in bundle.namelist():
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid wheel member: {name}")
            bundle.extractall(runtime)
    native = output / "native"
    shutil.copytree(args.native_artifact, native)
    binaries = output / "bin"
    binaries.mkdir()
    cargo_target = output / "cargo-target"
    # A caller may share Cargo's target cache; the captured executable remains immutable.
    cargo_environment = dict(environment)
    cargo_environment.setdefault("CARGO_TARGET_DIR", str(cargo_target))
    with (output / "server-build.log").open("w") as log:
        subprocess.run(
            [
                args.cargo,
                "build",
                "--locked",
                "--release",
                "--bin",
                "modelexpress-server",
            ],
            cwd=args.mx_checkout,
            env=cargo_environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    built_server = (
        Path(cargo_environment["CARGO_TARGET_DIR"]) / "release/modelexpress-server"
    )
    shutil.copy2(built_server, binaries / "modelexpress-server")
    shutil.copy2(args.redis, binaries / "redis-server")
    inventory_code = (
        "import importlib.metadata as m,json,platform; "
        "print(json.dumps({'python':platform.python_version(),"
        "'packages':{d.metadata['Name']:d.version for d in m.distributions()}}))"
    )
    inventory = json.loads(
        subprocess.check_output(
            [
                str(args.uv),
                "run",
                "--no-project",
                "--python",
                str(args.python),
                "python",
                "-c",
                inventory_code,
            ],
            text=True,
            env=environment,
        )
    )
    required = {
        "torch": "2.13.0+cu130",
        "vllm": "0.32.0",
        "nccl4py": "0.6.0",
        "nixl-cu13": "0.10.1",
    }
    if not inventory["python"].startswith("3.12."):
        raise ValueError("This runtime requires Python 3.12")
    for name, version in required.items():
        if inventory["packages"].get(name) != version:
            raise ValueError(f"Unexpected dependency version: {name}")
    (output / "dependencies.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n"
    )
    manifest = dict(
        python=str(args.python.absolute()),
        server=str(binaries / "modelexpress-server"),
        redis=str(binaries / "redis-server"),
        sources={
            "mx": {"revision": mx_revision},
            "primerl": {"revision": primerl_revision},
            "nccl_m2n": {
                "revision": native_manifest[
                    "native_source_equivalence_verified_against"
                ]
            },
            **dependency_revisions,
        },
        environment={
            "PYTHONPATH": f"{runtime}:{native / 'python-overlay'}",
            "LD_LIBRARY_PATH": args.library_path,
            "MX_NCCL_REFIT_PIPELINE_DEPTH": "1",
            "MX_NCCL_REFIT_PROFILE": "0",
            "NCCL_COMM_BLOCKING": "0",
            "PRIMERL_WEIGHT_BROADCAST_PROFILE": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        artifacts=[
            {"path": str(path), "sha256": digest(path)}
            for directory in (runtime, native, binaries, wheels)
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        ],
        dependency_inventory={
            "path": str(output / "dependencies.json"),
            "sha256": digest(output / "dependencies.json"),
        },
        base_environment="Existing pinned environment; fresh dependency bootstrap has not been qualified by this build",
    )
    if args.cuda_home is not None:
        manifest["environment"]["CUDA_HOME"] = str(args.cuda_home.absolute())
    manifest["artifacts"].append(manifest["dependency_inventory"])
    (output / "runtime.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {"runtime": str(output / "runtime.json"), "sources": manifest["sources"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
