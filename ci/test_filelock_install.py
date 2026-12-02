# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the installed wheel's security floor and cache-lock compatibility."""

import importlib.metadata
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from filelock import FileLock, SoftFileLock
from packaging.requirements import Requirement
from packaging.version import Version


class FilelockInstallTests(unittest.TestCase):
    def test_wheel_requires_patched_filelock(self):
        requirements = [
            Requirement(value)
            for value in importlib.metadata.requires("modelexpress") or []
        ]
        requirements = [r for r in requirements if r.name == "filelock"]
        self.assertEqual(len(requirements), 1)
        requirement = requirements[0]
        self.assertIsNone(requirement.marker)
        for vulnerable in ("3.25.0", "4.0.8", "4.2.0"):
            self.assertNotIn(vulnerable, requirement.specifier)
        installed = importlib.metadata.version("filelock")
        self.assertGreaterEqual(Version(installed), Version("4.3.2"))
        self.assertIn(installed, requirement.specifier)

    def test_cache_lock_excludes_other_process_and_releases(self):
        for lock_type in (FileLock, SoftFileLock):
            with self.subTest(lock_type=lock_type.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "cache.lock"
                child = """
import sys
from filelock import FileLock, SoftFileLock, Timeout
lock = (FileLock if sys.argv[2] == 'FileLock' else SoftFileLock)(sys.argv[1])
try:
    with lock.acquire(timeout=0.1):
        sys.exit(1 if sys.argv[3] == 'blocked' else 0)
except Timeout:
    sys.exit(0 if sys.argv[3] == 'blocked' else 1)
"""
                kind = "FileLock" if lock_type is FileLock else "SoftFileLock"
                command = [sys.executable, "-c", child, str(path), kind]
                with lock_type(path).acquire(timeout=2):
                    subprocess.run(command + ["blocked"], check=True, timeout=10)
                subprocess.run(command + ["released"], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
