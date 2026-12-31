# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trainer adapter and publisher for prepacked host buffers."""

from .adapter import BufferedSlotAdapter
from .publisher import BufferedPublication

__all__ = ["BufferedPublication", "BufferedSlotAdapter"]
