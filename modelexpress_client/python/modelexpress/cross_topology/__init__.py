# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-topology checkpoint capture and transfer for inference engines."""

from .session import close_source

__all__ = ["close_source"]
