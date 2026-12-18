# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""apt-install.sh retries `apt-get update` and install, with fake sudo and apt-get on PATH."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "apt-install.sh"

# The fake apt-get logs each call. It fails the first $FAIL_INSTALLS installs or $FAIL_UPDATES updates.
FAKE_APT_GET = """#!/usr/bin/env bash
echo "$*" >> "$LOG"
command="" ; for arg in "$@"; do case "$arg" in update|install) command="$arg" ;; esac; done
count_file="$STATE/$command"
count=$(( $(cat "$count_file" 2>/dev/null || echo 0) + 1 ))
echo "$count" > "$count_file"
if [ "$command" = install ] && [ "$count" -le "${FAIL_INSTALLS:-0}" ]; then
  echo "E: Failed to fetch http://security.ubuntu.com/ubuntu/pool/main/d/dpkg/dpkg_1.22.6ubuntu6.7_amd64.deb  404  Not Found" >&2
  exit 100
fi
if [ "$command" = update ] && [ "$count" -le "${FAIL_UPDATES:-0}" ]; then
  exit 100
fi
"""


class AptInstallTests(unittest.TestCase):
    def run_script(self, *packages, fail_installs=0, fail_updates=0, attempts=3):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (bin_dir / "apt-get").write_text(FAKE_APT_GET)
            (bin_dir / "sudo").write_text('#!/usr/bin/env bash\nexec "$@"\n')
            (bin_dir / "sleep").write_text("#!/usr/bin/env bash\n")
            for tool in bin_dir.iterdir():
                tool.chmod(0o755)
            log = root / "calls.log"
            env = dict(
                os.environ,
                PATH=f"{bin_dir}:{os.environ['PATH']}",
                LOG=str(log),
                STATE=str(root),
                FAIL_INSTALLS=str(fail_installs),
                FAIL_UPDATES=str(fail_updates),
                APT_INSTALL_ATTEMPTS=str(attempts),
            )
            result = subprocess.run(
                ["bash", str(SCRIPT), *packages], env=env, capture_output=True, text=True
            )
            calls = log.read_text().splitlines() if log.exists() else []
            kinds = ["install" if "install" in call.split() else "update" for call in calls]
            return result, kinds, calls

    def test_success_runs_update_and_install_once(self):
        result, kinds, calls = self.run_script("protobuf-compiler", "build-essential")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(kinds, ["update", "install"])
        self.assertTrue(calls[1].endswith("install -y protobuf-compiler build-essential"), calls[1])

    def test_failed_install_runs_update_again_before_the_retry(self):
        # The Dec 15 nightly: the index listed dpkg 1.22.6ubuntu6.7, and the server answered 404 for the file.
        result, kinds, _ = self.run_script("build-essential", fail_installs=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(kinds, ["update", "install", "update", "install"])
        self.assertIn("attempt 1 of 3", result.stderr)

    def test_failed_update_is_retried(self):
        result, kinds, _ = self.run_script("g++", fail_updates=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(kinds, ["update", "update", "install"])

    def test_gives_up_after_the_last_attempt(self):
        result, kinds, _ = self.run_script("build-essential", fail_installs=99, attempts=3)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(kinds, ["update", "install"] * 3)
        self.assertIn("failed 3 times", result.stderr)

    def test_install_options_pass_through(self):
        result, _, calls = self.run_script("--no-install-recommends", "g++")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(calls[1].endswith("install -y --no-install-recommends g++"), calls[1])
        self.assertIn("Acquire::Retries=2", calls[1])


if __name__ == "__main__":
    unittest.main()
