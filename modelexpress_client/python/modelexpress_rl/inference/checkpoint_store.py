# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local persistence for canonical checkpoint artifacts."""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import shutil
import stat
import sys
import threading
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import BinaryIO, TextIO
from urllib.parse import quote

logger = logging.getLogger(__name__)

_COPY_CHUNK_BYTES = 256 * 1024**2
# How often a cancellable wait retries a busy store lock.
_LOCK_POLL_SECONDS = 0.05


class CheckpointCopyCancelled(RuntimeError):
    """A cancellable checkpoint copy stopped before it finished."""


def _copy_checkpoint_file(
    source: str,
    destination: str,
    *,
    cancelled: threading.Event | None = None,
) -> str:
    """Copy a file with copy2 metadata, using Linux copy-on-write if supported.

    With ``cancelled``, a copy that cannot clone stops between chunks once set.
    """
    if cancelled is not None and cancelled.is_set():
        raise CheckpointCopyCancelled("checkpoint copy was cancelled")
    if sys.platform != "linux" or not stat.S_ISREG(Path(source).stat().st_mode):
        return shutil.copy2(source, destination)

    # FICLONE from linux/fs.h; Python exposes the constant starting in 3.12.
    with open(source, "rb") as src, open(destination, "xb") as dst:
        try:
            fcntl.ioctl(
                dst.fileno(), getattr(fcntl, "FICLONE", 0x40049409), src.fileno()
            )
        except OSError as error:
            # Whole-file cloning can be unsupported for a filesystem, mount
            # pair, or file layout. Permission, capacity and I/O errors are fatal.
            if error.errno not in {
                errno.EBADF,  # Also means the source filesystem cannot reflink.
                errno.EOPNOTSUPP,
                errno.ENOTTY,
                errno.EXDEV,
                errno.EINVAL,
                errno.ENOSYS,
            }:
                raise
        else:
            shutil.copystat(source, destination)
            return destination
        if cancelled is not None:
            _copy_file_chunks(src, dst, cancelled)

    if cancelled is None:
        # Let copy2 create the file: its reopen would truncate this one, and
        # ext4 (auto_da_alloc) writes a truncated file back to disk on close.
        os.unlink(destination)
        return shutil.copy2(source, destination)
    shutil.copystat(source, destination)
    return destination


def _copy_file_chunks(
    source: BinaryIO,
    destination: BinaryIO,
    cancelled: threading.Event,
) -> None:
    """Copy an open file from its start, checking ``cancelled`` between chunks."""
    # A failed clone may have written part of the file. Truncating an empty
    # file instead would make ext4 write it back to disk on close.
    if os.fstat(destination.fileno()).st_size:
        destination.seek(0)
        destination.truncate()
    offset = 0
    while True:
        if cancelled.is_set():
            raise CheckpointCopyCancelled("checkpoint copy was cancelled")
        copied = os.sendfile(
            destination.fileno(), source.fileno(), offset, _COPY_CHUNK_BYTES
        )
        if not copied:
            return
        offset += copied


def _wait_for_lock(handle: TextIO, operation: int, cancelled: threading.Event) -> bool:
    """Take a file lock, retrying while it is busy, until ``cancelled`` is set."""
    while not cancelled.is_set():
        try:
            fcntl.flock(handle, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            cancelled.wait(_LOCK_POLL_SECONDS)
        else:
            return True
    return False


def _encode_cache_component(value: str) -> str:
    """Encode an opaque ID as exactly one filesystem path component."""
    # quote() never escapes dots, even with safe="". Encode dot-only IDs
    # explicitly so Path does not interpret them as the current or parent path.
    if value in {".", ".."}:
        return value.replace(".", "%2E")
    return quote(value, safe="")


class CheckpointState(str, Enum):
    """Preparation state persisted across receiver processes.

    ``STAGED`` means the target's delta is verified and staged, while the
    checkpoint files still hold an earlier version, the record's ``base``. The
    deltas between them in the target's chain are staged too.
    """

    READY = "READY"
    STAGED = "STAGED"
    UPDATING = "UPDATING"


@dataclass(frozen=True)
class CheckpointRecord:
    """Typed representation of the preparation transaction in ``state.json``."""

    status: CheckpointState
    version: str
    files: dict[str, list[int]] | None = None
    source: dict[str, str] | None = None
    # The earlier version whose bytes the checkpoint files hold, when STAGED.
    base: str | None = None

    @classmethod
    def from_dict(cls, value: dict | None) -> CheckpointRecord | None:
        if value is None or not isinstance(value.get("version"), str):
            return None
        try:
            status = CheckpointState(value.get("status"))
        except (TypeError, ValueError):
            return None
        files = value.get("files")
        source = value.get("source")
        base = value.get("base")
        if files is not None and not isinstance(files, dict):
            return None
        if source is not None and not isinstance(source, dict):
            return None
        if (status is CheckpointState.STAGED) != isinstance(base, str):
            return None
        return cls(
            status=status,
            version=value["version"],
            files=files,
            source=source,
            base=base,
        )

    @property
    def files_version(self) -> str:
        """The version whose bytes the checkpoint files hold."""
        return self.base if self.base is not None else self.version

    def to_dict(self) -> dict[str, object]:
        value: dict[str, object] = {
            "status": self.status.value,
            "version": self.version,
        }
        if self.files is not None:
            value["files"] = self.files
        if self.source is not None:
            value["source"] = self.source
        if self.base is not None:
            value["base"] = self.base
        return value


class CheckpointCacheCapacityError(RuntimeError):
    """The protected cache working set cannot admit an incoming write."""


def checkpoint_files_state(
    paths: Iterable[Path],
) -> dict[str, list[int]]:
    """Return the size and modification time of indexed checkpoint files."""
    return {
        path.name: [path.stat().st_size, path.stat().st_mtime_ns]
        for path in sorted(set(paths))
    }


def _artifact_files_state(path: Path) -> dict[str, list[int]]:
    return {
        str(file.relative_to(path)): [file.stat().st_size, file.stat().st_mtime_ns]
        for file in sorted(path.rglob("*"))
        if file.is_file() and file.name != ".source.json"
    }


class LocalCheckpointStore:
    """Persist one model's immutable lineage and activation state.

    Layout, locking, fingerprints, and temporary-directory promotion stay
    behind this concrete interface. Tensor reconstruction and object-storage
    access remain the receiver's responsibility.
    """

    def __init__(
        self,
        *,
        root: str | Path,
        model_name: str,
        max_size_bytes: int | None = None,
    ) -> None:
        # Per-model cache layout:
        #
        #   <cache>/
        #     full/<version>/           immutable full HF checkpoints
        #     deltas/<version>/         immutable delta index and shards
        #     chains/<version>.json     full ancestor plus ordered deltas
        #     materialized/<version>/   derived, installable full checkpoints,
        #                               or a full checkpoint's working copy
        #     state.json                current preparation transaction
        #     active.json               version committed after engine install
        #     .lock                     cross-process cache coordination
        #     .prepare.lock             serializes preparation and the seed copy
        #     .install.lock             excludes mutation during engine install
        #
        # Full checkpoints, deltas, and chain manifests are the canonical
        # lineage. Materialized checkpoints are rebuildable outputs for engines
        # that require an ordinary checkpoint directory. Preparation updates
        # state.json without changing active.json; installation advances
        # active.json only after the engine reload succeeds.
        self.cache = Path(root) / _encode_cache_component(model_name)
        self.full_cache = self.cache / "full"
        self.delta_cache = self.cache / "deltas"
        self.chain_cache = self.cache / "chains"
        self.staging_cache = self.cache / "staging"
        self.materialized_cache = self.cache / "materialized"
        self.speculation_path = self.cache / "speculation.json"
        self.state_path = self.cache / "state.json"
        self.active_path = self.cache / "active.json"
        self.lock_path = self.cache / ".lock"
        self.prepare_lock_path = self.cache / ".prepare.lock"
        self.install_lock_path = self.cache / ".install.lock"
        self.max_size_bytes = max_size_bytes

    def initialize(self) -> None:
        self.cache.mkdir(parents=True, exist_ok=True)
        for path in (
            self.full_cache,
            self.delta_cache,
            self.staging_cache,
            self.chain_cache,
            self.materialized_cache,
        ):
            path.mkdir(exist_ok=True)

        with self.locked(shared=True):
            free_bytes = shutil.disk_usage(self.cache).free
            disk_limit = self.cache_size_bytes() + free_bytes
            if self.max_size_bytes is None or self.max_size_bytes > disk_limit:
                self.max_size_bytes = disk_limit
                logger.info(
                    "Refit checkpoint cache %s capped at %.2f GB (free=%.2f GB)",
                    self.cache,
                    disk_limit / 1_000_000_000,
                    free_bytes / 1_000_000_000,
                )

    @contextmanager
    def _locked(
        self,
        path: Path,
        shared: bool,
        blocking: bool = True,
        cancelled: threading.Event | None = None,
    ) -> Iterator[bool]:
        """Lock ``path`` and yield whether the lock was taken.

        Without blocking, a busy lock is not taken. With ``cancelled``, waiting
        for a busy lock stops once ``cancelled`` is set.
        """
        with path.open("a+") as handle:
            operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            if cancelled is not None:
                acquired = _wait_for_lock(handle, operation, cancelled)
            else:
                try:
                    fcntl.flock(
                        handle, operation if blocking else operation | fcntl.LOCK_NB
                    )
                except BlockingIOError:
                    acquired = False
                else:
                    acquired = True
            yield acquired

    def locked(self, *, shared: bool = False, cancelled: threading.Event | None = None):
        return self._locked(self.lock_path, shared=shared, cancelled=cancelled)

    def installation_locked(
        self, *, shared: bool = False, cancelled: threading.Event | None = None
    ):
        return self._locked(self.install_lock_path, shared=shared, cancelled=cancelled)

    def preparation_locked(self, *, blocking: bool = True):
        """Serialize preparation; without blocking, yield whether it was taken."""
        return self._locked(self.prepare_lock_path, shared=False, blocking=blocking)

    @contextmanager
    def replace_directory(
        self,
        target: Path,
        *,
        copy_from: Path | None = None,
    ) -> Iterator[Path]:
        """Populate a temporary directory and promote it to ``target``."""
        temporary = target.with_name(f".checkpoint-{uuid.uuid4().hex}")
        temporary.mkdir(parents=True)
        try:
            if copy_from is not None:
                shutil.copytree(
                    copy_from,
                    temporary,
                    copy_function=_copy_checkpoint_file,
                    dirs_exist_ok=True,
                )
            yield temporary
            shutil.rmtree(target, ignore_errors=True)
            temporary.replace(target)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    @staticmethod
    def copy_directory(
        source: Path,
        target: Path,
        *,
        cancelled: threading.Event,
    ) -> None:
        """Copy an artifact's files to a new ``target`` until ``cancelled`` is set.

        The copy stops at the first file that fails. It has no record until
        ``record_copy``, and a cancelled or failed copy leaves ``target``
        partially written.
        """

        def copy_file(source_file: str, target_file: str) -> str:
            try:
                return _copy_checkpoint_file(
                    source_file, target_file, cancelled=cancelled
                )
            except OSError as error:
                # copytree would collect the error and copy every other file.
                raise RuntimeError(f"could not copy {source_file}") from error

        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns(".source.json"),
            copy_function=copy_file,
        )

    def _version_path(self, root: Path, version: str) -> Path:
        return root / _encode_cache_component(version)

    def full_path(self, version: str) -> Path:
        return self._version_path(self.full_cache, version)

    def delta_path(self, version: str) -> Path:
        return self._version_path(self.delta_cache, version)

    def staging_path(self, version: str) -> Path:
        return self._version_path(self.staging_cache, version)

    def materialized_path(self, version: str) -> Path:
        return self._version_path(self.materialized_cache, version)

    def speculation(self) -> dict | None:
        """Return the unregistered target prepared ahead of its registration."""
        return self._read_json(self.speculation_path)

    def write_speculation(
        self,
        *,
        version: str,
        uri: str,
        base_version: str,
        base_source: dict[str, str] | None,
    ) -> None:
        self._write_json(
            self.speculation_path,
            {
                "version": version,
                "uri": uri,
                "base_version": base_version,
                "base_source": base_source,
            },
        )

    def clear_speculation(self) -> None:
        self.speculation_path.unlink(missing_ok=True)

    def rename_version(self, old: str, new: str) -> None:
        """Move one version's artifacts and chain references to another ID.

        Callers hold the exclusive cache lock and own the state transition.
        """
        for path_for in (
            self.full_path,
            self.delta_path,
            self.materialized_path,
            self.staging_path,
        ):
            source, target = path_for(old), path_for(new)
            if source.exists():
                shutil.rmtree(target, ignore_errors=True)
                source.replace(target)
        for chain_file in sorted(self.chain_cache.glob("*.json")):
            chain = self._read_json(chain_file)
            if chain is None:
                continue
            renamed = dict(chain)
            for key in ("version", "full_version"):
                if renamed.get(key) == old:
                    renamed[key] = new
            if isinstance(renamed.get("deltas"), list):
                renamed["deltas"] = [
                    new if delta == old else delta for delta in renamed["deltas"]
                ]
            if renamed != chain:
                self._write_json(chain_file, renamed)
        old_chain = self.chain_path(old)
        if old_chain.exists():
            old_chain.replace(self.chain_path(new))

    def chain_path(self, version: str) -> Path:
        return self.chain_cache / f"{_encode_cache_component(version)}.json"

    @staticmethod
    def path_size_bytes(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        if not path.is_dir():
            return 0
        return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())

    @staticmethod
    def _payload_size_bytes(path: Path) -> int:
        """Return bytes stored in the cache, counting symlinks as links."""
        if path.is_file():
            return 0 if path.name == ".source.json" else path.lstat().st_size
        if not path.is_dir():
            return 0
        return sum(
            file.lstat().st_size
            for file in path.rglob("*")
            if file.is_file() and file.name != ".source.json"
        )

    def cache_size_bytes(self) -> int:
        return sum(
            self._payload_size_bytes(root)
            for root in (
                self.full_cache,
                self.delta_cache,
                self.staging_cache,
                self.materialized_cache,
            )
        )

    def _protected_paths(self, versions: Iterable[str]) -> set[Path]:
        protected: set[Path] = set()
        for version in versions:
            protected.update(
                {
                    self.chain_path(version),
                    self.full_path(version),
                    self.delta_path(version),
                    self.staging_path(version),
                    self.materialized_path(version),
                }
            )
            chain = self.chain(version)
            if chain is None:
                continue
            full_version = chain.get("full_version")
            if isinstance(full_version, str):
                protected.add(self.full_path(full_version))
            deltas = chain.get("deltas")
            if isinstance(deltas, list):
                protected.update(
                    self.delta_path(delta) for delta in deltas if isinstance(delta, str)
                )
        return protected

    def _eviction_candidates(self, protected: set[Path]) -> list[Path]:
        groups = (
            self.materialized_cache,
            self.delta_cache,
            self.staging_cache,
            self.full_cache,
        )
        candidates: list[Path] = []
        for root in groups:
            candidates.extend(
                sorted(
                    (path for path in root.iterdir() if path not in protected),
                    key=lambda path: path.stat().st_mtime_ns,
                )
            )
        return candidates

    def _remove_orphaned_chain(self, encoded_version: str) -> None:
        if any(
            (root / encoded_version).exists()
            for root in (
                self.full_cache,
                self.delta_cache,
                self.staging_cache,
                self.materialized_cache,
            )
        ):
            return
        (self.chain_cache / f"{encoded_version}.json").unlink(missing_ok=True)

    def can_admit(
        self,
        additional_bytes: int,
        *,
        protected_versions: Iterable[str] = (),
        protected_paths: Iterable[Path] = (),
    ) -> bool:
        """Return whether ``ensure_capacity`` would succeed, without evicting."""
        protected = self._protected_paths(protected_versions)
        protected.update(protected_paths)
        evictable_bytes = sum(
            self._payload_size_bytes(candidate)
            for candidate in self._eviction_candidates(protected)
        )
        if (
            self.max_size_bytes is not None
            and self.cache_size_bytes() - evictable_bytes + additional_bytes
            > self.max_size_bytes
        ):
            return False
        return shutil.disk_usage(self.cache).free + evictable_bytes >= additional_bytes

    def ensure_capacity(
        self,
        additional_bytes: int,
        *,
        protected_versions: Iterable[str] = (),
        protected_paths: Iterable[Path] = (),
    ) -> None:
        """Evict stale entries before adding bytes, or reject the write."""
        if additional_bytes < 0:
            raise ValueError("additional_bytes must not be negative")

        size = self.cache_size_bytes()
        protected = self._protected_paths(protected_versions)
        protected.update(protected_paths)

        def has_capacity() -> bool:
            quota_available = (
                self.max_size_bytes is None
                or size + additional_bytes <= self.max_size_bytes
            )
            return (
                quota_available
                and shutil.disk_usage(self.cache).free >= additional_bytes
            )

        for candidate in self._eviction_candidates(protected):
            if has_capacity():
                break
            freed_bytes = self._payload_size_bytes(candidate)
            if candidate.is_dir():
                shutil.rmtree(candidate)
            else:
                candidate.unlink()
            self._remove_orphaned_chain(candidate.name)
            size -= freed_bytes

        if not has_capacity():
            reasons = []
            if (
                self.max_size_bytes is not None
                and size + additional_bytes > self.max_size_bytes
            ):
                reasons.append(
                    f"checkpoint cache quota of {self.max_size_bytes} bytes cannot "
                    f"accommodate {additional_bytes} additional bytes"
                )
            free_bytes = shutil.disk_usage(self.cache).free
            if free_bytes < additional_bytes:
                reasons.append(
                    f"checkpoint cache filesystem has {free_bytes} bytes free but "
                    f"requires {additional_bytes} bytes"
                )
            raise CheckpointCacheCapacityError("; ".join(reasons))

    def enforce_capacity(self, *, protected_versions: Iterable[str] = ()) -> None:
        self.ensure_capacity(0, protected_versions=protected_versions)

    @staticmethod
    def _write_json(path: Path, value: dict[str, object]) -> None:
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(json.dumps(value, sort_keys=True))
        temporary.replace(path)

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def state(self) -> CheckpointRecord | None:
        return CheckpointRecord.from_dict(self._read_json(self.state_path))

    def write_state(
        self,
        *,
        status: CheckpointState,
        version: str,
        checkpoint_paths: Iterable[Path],
        source: dict[str, str] | None = None,
        base: str | None = None,
    ) -> CheckpointRecord:
        state = CheckpointRecord(
            status=status,
            version=version,
            files=(
                checkpoint_files_state(checkpoint_paths)
                if status is not CheckpointState.UPDATING
                else None
            ),
            source=source,
            base=base,
        )
        self._write_json(self.state_path, state.to_dict())
        return state

    def chain(self, version: str) -> dict | None:
        return self._read_json(self.chain_path(version))

    def write_chain(self, version: str, chain: dict[str, object]) -> None:
        self._write_json(self.chain_path(version), chain)

    def checkpoint_path(self, version: str) -> Path:
        chain = self.chain(version)
        if chain is None:
            raise RuntimeError(f"checkpoint chain for {version!r} is missing")
        if chain.get("deltas"):
            return self.materialized_path(version)
        return self.full_path(version)

    def active_version(self) -> str:
        active = self._read_json(self.active_path)
        if active is None or not isinstance(active.get("version"), str):
            raise RuntimeError("active checkpoint version is missing")
        return active["version"]

    def activate(self, version: str) -> None:
        self._write_json(self.active_path, {"version": version})

    @staticmethod
    def _source_path(artifact: Path) -> Path:
        return artifact / ".source.json"

    def record_artifact(
        self,
        artifact: Path,
        *,
        source: dict[str, str] | None = None,
    ) -> None:
        self._write_json(
            self._source_path(artifact),
            {
                "source": source,
                "files": _artifact_files_state(artifact),
            },
        )

    def record_copy(self, artifact: Path, copy: Path, record: dict) -> None:
        """Record ``copy`` as a complete copy of ``artifact`` while it had ``record``.

        The copy is recorded with its own modification times, which the cache
        filesystem may store more coarsely than the artifact's filesystem.
        """
        if self._verified_artifact_metadata(artifact) != record:
            raise ValueError("cached checkpoint artifact changed while copying")
        sizes = {name: size for name, (size, _) in _artifact_files_state(copy).items()}
        if sizes != {name: size for name, (size, _) in record["files"].items()}:
            raise ValueError("checkpoint copy is incomplete")
        self.record_artifact(copy, source=record.get("source"))

    def working_copy(self, version: str) -> Path | None:
        """Return the recorded working copy of full checkpoint ``version``.

        The next delta renames this copy of ``full/<version>`` and mutates it.
        A copy that is incomplete or has a different source is deleted.
        """
        copy = self.materialized_path(version)
        if not copy.is_dir():
            return None
        try:
            if self.artifact_source(copy) == self.artifact_source(
                self.full_path(version)
            ):
                return copy
        except (OSError, ValueError):
            pass
        shutil.rmtree(copy, ignore_errors=True)
        return None

    def drop_working_copy(self, version: str) -> None:
        """Delete the working copy of full checkpoint ``version``, if any."""
        shutil.rmtree(self.materialized_path(version), ignore_errors=True)

    def drop_unused_working_copy(self, version: str) -> None:
        """Delete ``version``'s working copy once a newer full checkpoint replaces it.

        A version with deltas keeps ``materialized/<version>``: it is that
        version's checkpoint, not a working copy.
        """
        chain = self.chain(version)
        if chain is not None and not chain.get("deltas"):
            self.drop_working_copy(version)

    def has_artifact_record(self, artifact: Path) -> bool:
        return self._source_path(artifact).exists()

    def _verified_artifact_metadata(self, artifact: Path) -> dict:
        metadata = self._read_json(self._source_path(artifact))
        if metadata is None or metadata.get("files") != _artifact_files_state(artifact):
            raise ValueError("cached checkpoint artifact changed")
        return metadata

    def verify_artifact(self, artifact: Path) -> None:
        self._verified_artifact_metadata(artifact)

    def artifact_record(self, artifact: Path) -> dict:
        """Return the recorded source and files after verifying local files."""
        return self._verified_artifact_metadata(artifact)

    def artifact_source(self, artifact: Path) -> dict[str, str] | None:
        """Return the recorded immutable source after verifying local files."""
        return self._verified_artifact_metadata(artifact).get("source")

    def verify_artifact_source(
        self,
        artifact: Path,
        expected_source: dict[str, str],
    ) -> None:
        if self.artifact_source(artifact) != expected_source:
            raise ValueError("prepared checkpoint has different source identity")


__all__ = [
    "CheckpointCacheCapacityError",
    "CheckpointCopyCancelled",
    "CheckpointRecord",
    "CheckpointState",
    "LocalCheckpointStore",
    "checkpoint_files_state",
]
