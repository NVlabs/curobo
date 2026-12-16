# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cached CUDA device properties for kernel launch and export policies."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from curobo._src.util.logging import log_and_raise


@dataclass(frozen=True)
class DeviceProperties:
    """Hardware limits and capability used by cuRobo launch and export policies."""

    max_shared_memory_per_block_optin: int
    """Opt-in shared-memory limit per block, in bytes."""
    max_shared_memory_per_multiprocessor: int
    """Shared-memory capacity per streaming multiprocessor, in bytes."""
    multiprocessor_count: int
    """Number of streaming multiprocessors visible to the device."""
    compute_capability_major: int
    """Major CUDA compute capability version."""
    compute_capability_minor: int
    """Minor CUDA compute capability version."""


_DEVICE_PROPERTIES: dict[int, DeviceProperties] = {}


def get_device_properties(device: torch.device) -> DeviceProperties:
    """Return a cached hardware snapshot for the tensor's device without switching context.

    Resolve an unindexed CUDA device against PyTorch's current device before looking up
    the cache. Explicit ordinals never depend on the current device.
    """
    if device.type != "cuda":
        log_and_raise("CUDA device properties require a CUDA device")
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _DEVICE_PROPERTIES:
        from cuda.core import Device

        properties = Device(index).properties
        _DEVICE_PROPERTIES[index] = DeviceProperties(
            max_shared_memory_per_block_optin=int(properties.max_shared_memory_per_block_optin),
            max_shared_memory_per_multiprocessor=int(properties.max_shared_memory_per_multiprocessor),
            multiprocessor_count=int(properties.multiprocessor_count),
            compute_capability_major=int(properties.compute_capability_major),
            compute_capability_minor=int(properties.compute_capability_minor),
        )
    return _DEVICE_PROPERTIES[index]

