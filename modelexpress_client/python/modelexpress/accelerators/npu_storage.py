# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe Ascend storage for raw weight transfers."""

import json
import math

import torch

# Unpadded plain ACL formats whose elements occupy a dense logical byte range:
# NCHW (0), NHWC (1), ND (2), NDHWC (27), NCDHW (30).
_BASE_ND_FORMATS = frozenset({0, 1, 2, 27, 30})


def _normalized_strides(
    shape: tuple[int, ...], strides: tuple[int, ...]
) -> tuple[int, ...]:
    """Normalize arbitrary strides on size-1 dimensions for peer comparison."""
    return tuple(0 if size == 1 else stride for size, stride in zip(shape, strides))


def _has_metadata_key(metadata: object, key: str) -> bool:
    if not isinstance(metadata, dict) or key not in metadata:
        return False
    value = metadata[key]
    if isinstance(value, torch.Tensor):
        return bool(value.numel() > 0)
    return bool(value)


def describe_npu_storage(tensor: torch.Tensor) -> tuple[int, str]:
    """Return the verified byte range and a signature to compare across peers."""
    import torch_npu

    logical_bytes = tensor.numel() * tensor.element_size()
    shape = tuple(tensor.shape)
    strides = tuple(tensor.stride())
    if not logical_bytes:
        return 0, json.dumps(["empty", shape])

    fmt = torch_npu.get_npu_format(tensor)
    storage = tensor.untyped_storage()
    if fmt in _BASE_ND_FORMATS:
        offset = tensor.storage_offset() * tensor.element_size()
        # A transposed linear weight can still occupy one dense byte range.
        # The stride signature below keeps the source and target views identical.
        if not tensor.is_contiguous():
            expected = 1
            for stride, length in sorted(zip(strides, shape)):
                if length == 1:
                    continue
                if stride != expected:
                    raise ValueError(
                        f"NPU ND tensor is not dense: shape={shape}, strides={strides}"
                    )
                expected *= length
        if (
            offset < 0
            or offset + logical_bytes > storage.nbytes()
            or tensor.data_ptr() != storage.data_ptr() + offset
        ):
            raise ValueError(
                f"NPU ND tensor exceeds its storage range: shape={shape}, "
                f"offset={offset}, bytes={logical_bytes}, storage={storage.nbytes()}"
            )
        return logical_bytes, json.dumps(
            [fmt, shape, _normalized_strides(shape, strides)]
        )

    # A detached slice can have no _base and zero offset while covering only
    # part of a padded allocation. Compare to torch_npu's storage descriptor.
    metadata = torch._C._get_tensor_metadata(tensor)
    base_shape = "base_sizes_/" + "".join(f"{n}/" for n in shape)
    base_stride = "base_strides_/" + "".join(f"{n}/" for n in strides)
    if (
        not _has_metadata_key(metadata, base_shape)
        or not _has_metadata_key(metadata, base_stride)
        or tensor.storage_offset() != 0
        or tensor.data_ptr() != storage.data_ptr()
    ):
        raise ValueError("NPU formatted tensor must cover its entire base tensor")

    # torch_npu serialization can report ND dimensions for storage_sizes_.
    # TorchAir reads the actual dimensions from the NPU storage descriptor.
    try:
        from torchair.core import _npu_graph_executor
    except (ImportError, OSError) as exc:
        raise ValueError(
            f"NPU formatted tensor (format={fmt}) requires TorchAir storage introspection"
        ) from exc

    physical_shape = tuple(_npu_graph_executor.GetNpuStorageSizes(tensor))
    physical_bytes = math.prod(physical_shape) * tensor.element_size()
    if (
        not physical_shape
        or any(dim <= 0 for dim in physical_shape)
        or physical_bytes < logical_bytes
        or physical_bytes != storage.nbytes()
    ):
        raise ValueError("Cannot verify NPU tensor physical storage size")
    origin = [key for key in metadata if key.startswith("origin_format_/")]
    if len(origin) != 1:
        raise ValueError("Cannot verify NPU tensor origin format")
    return physical_bytes, json.dumps([fmt, shape, strides, physical_shape, origin[0]])
