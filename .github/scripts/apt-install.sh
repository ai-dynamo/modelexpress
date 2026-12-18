#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install Ubuntu packages with apt-get, and retry update plus install when it fails.
# Usage: bash .github/scripts/apt-install.sh [APT_INSTALL_ARGS...] PACKAGE...
# An Ubuntu server can list a package in its index before it serves the file, and then
# answer 404 for a few minutes. A later `apt-get update` and install gets the file.
set -euo pipefail

attempts="${APT_INSTALL_ATTEMPTS:-3}"
delay="${APT_INSTALL_RETRY_DELAY_SECONDS:-60}"
apt_options=(-o Acquire::Retries=2 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30)
sudo=()
if [ "$(id -u)" -ne 0 ]; then
  sudo=(sudo)
fi

for ((attempt = 1; ; attempt++)); do
  if "${sudo[@]}" apt-get "${apt_options[@]}" update \
    && "${sudo[@]}" apt-get "${apt_options[@]}" install -y "$@"; then
    exit 0
  fi
  if ((attempt >= attempts)); then
    echo "apt-get update and install failed ${attempts} times" >&2
    exit 1
  fi
  echo "apt-get update and install failed (attempt ${attempt} of ${attempts}); retrying in ${delay} s" >&2
  sleep "${delay}"
done
