# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional target-side launcher for cross-topology SGLang startup."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import runpy
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from ... import envs, p2p_pb2
from ...metadata.artifact_transfer import flashinfer_cache_artifact_transfer

logger = logging.getLogger(__name__)

_PREFILL_BUCKETS = ("4", "8", "12", "24", "64", "128", "256", "512", "1024", "2048")
_GRAPH_OVERRIDES = {
    # Let SGLang resolve its own file settings without a CLI override.
    "--config",
    "--cuda-graph-bs-prefill",
    "--cuda-graph-max-bs-prefill",
    "--cuda-graph-config",
    "--cuda-graph-backend-prefill",
    "--disable-prefill-cuda-graph",
    "--disable-cuda-graph",
}


def _check_tuning_files(root: Path, tp_size: int) -> None:
    """Accept one complete PP1, DP1 tuning set with identical decisions."""
    if type(tp_size) is not int or tp_size < 1:
        raise ValueError("invalid target TP size")
    paths = [p for p in root.rglob("*") if not p.is_dir()]
    if len(paths) != tp_size or len({p.parent for p in paths}) != 1:
        raise ValueError("expected one complete FlashInfer tuning directory")
    expected = {f"rank_tp{i}_pp0_dp0.json" for i in range(tp_size)}
    if {p.name for p in paths} != expected:
        raise ValueError("missing or unexpected tuning rank")
    reference = None
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected regular tuning files")
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or not data.get("_metadata") or len(data) < 2:
            raise ValueError("missing FlashInfer tuning data")
        if reference is not None and data != reference:
            raise ValueError("FlashInfer ranks disagree")
        reference = data


def seal_tuning_snapshot(root: Path, bundle_dir: Path, *, tp_size: int) -> dict:
    """Seal a trusted, quiescent target's combined flashinfer/autotune tree."""
    digest = envs.MX_ARTIFACT_COMPILE_CONFIG_DIGEST
    if not digest:
        raise ValueError("set MX_ARTIFACT_COMPILE_CONFIG_DIGEST for this target recipe")
    _check_tuning_files(root, tp_size)
    bundle = flashinfer_cache_artifact_transfer(root, root, bundle_dir).prepare_source()
    return {
        "path": str(bundle.tar_path),
        "sha256": hashlib.sha256(bundle.tar_path.read_bytes()).hexdigest(),
        "compile_config_digest": digest,
        "tp_size": tp_size,
    }


def _restore_tuning_snapshot(snapshot: dict, args: list[str]) -> None:
    """Validate privately before publishing. SGLang also checks its native key."""
    digest = envs.MX_ARTIFACT_COMPILE_CONFIG_DIGEST
    if not digest or snapshot["compile_config_digest"] != digest:
        raise ValueError("target compile configuration mismatch")
    parser = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    parser.add_argument("--tp", "--tp-size", "--tensor-parallel-size", type=int)
    parallel, _ = parser.parse_known_args(args)
    if parallel.tp != snapshot["tp_size"]:
        raise ValueError("tuning snapshot requires an explicit matching --tp")
    if not envs.SGLANG_CACHE_DIR:
        raise ValueError("set a private SGLANG_CACHE_DIR for the target")
    parent = Path(envs.SGLANG_CACHE_DIR).expanduser() / "flashinfer"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / "autotune"
    if destination.exists():
        raise ValueError("preserving existing local tuning directory")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        archive = stage / "artifact.tar"
        shutil.copyfile(snapshot["path"], archive)
        with archive.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha256 != snapshot["sha256"]:
            raise ValueError("FlashInfer tuning archive checksum mismatch")
        extracted = stage / "extracted"
        transfer = flashinfer_cache_artifact_transfer(extracted, extracted, stage)
        header = p2p_pb2.GetArtifactManifestHeaderResponse(
            artifact_id=sha256,
            total_size=archive.stat().st_size,
            files=[p2p_pb2.ArtifactManifestFile(path=str(archive))],
        )
        transfer.install(header)
        _check_tuning_files(extracted, snapshot["tp_size"])
        extracted.rename(destination)


def prepare_launch(args: list[str]) -> list[str]:
    """Apply explicit target options before SGLang resolves graph settings."""
    options = json.loads(envs.MX_P2P_CROSS_TOPOLOGY or "{}")
    if (
        options.get("role") != "target"
        or options.get("optimized_install") is not True
        or options.get("verify_checksums", False)
    ):
        return args
    reduced = options.get("reduced_prefill_graphs", False)
    if type(reduced) is not bool:
        raise TypeError("reduced_prefill_graphs must be a JSON boolean")
    if reduced and not any(arg.partition("=")[0] in _GRAPH_OVERRIDES for arg in args):
        args = [*args, "--cuda-graph-bs-prefill", *_PREFILL_BUCKETS]
    snapshot = options.get("tuning_snapshot")
    if snapshot is not None:
        start = time.perf_counter()
        try:
            _restore_tuning_snapshot(snapshot, args)
        except (
            argparse.ArgumentError,
            KeyError,
            TypeError,
            ValueError,
            OSError,
            RuntimeError,
            tarfile.TarError,
        ) as exc:
            logger.warning(
                "Skipping FlashInfer tuning snapshot, using local tuning: %s", exc
            )
        else:
            logger.info(
                "Restored FlashInfer tuning snapshot in %.3f s",
                time.perf_counter() - start,
            )
    return args


if __name__ == "__main__":
    sys.argv[1:] = prepare_launch(sys.argv[1:])
    runpy.run_module("sglang.launch_server", run_name="__main__")
