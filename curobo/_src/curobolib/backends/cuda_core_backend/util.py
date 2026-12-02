# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the cuda.core launch configuration modules."""

def ceil_div(a: int, b: int) -> int:
    """Ceiling division helper."""
    return (a + b - 1) // b


def get_device_max_shared_memory(device) -> int:
    """Return the opt-in shared-memory limit per block of a CUDA device, in bytes.

    PyTorch reports the limit on most builds. NVIDIA's PyTorch wheels for JetPack 6
    expose neither ``shared_memory_per_block_optin`` nor ``shared_memory_per_block``
    on the device properties, so the limit is then read from the CUDA driver through
    cuda.core. The CUDA package is imported only on that path.
    """
    import torch

    device = torch.device(device)
    properties = torch.cuda.get_device_properties(device)
    limit = getattr(properties, "shared_memory_per_block_optin", 0) or getattr(
        properties, "shared_memory_per_block", 0
    )
    if limit:
        return int(limit)
    from cuda.core import Device

    index = device.index if device.index is not None else torch.cuda.current_device()
    return int(Device(index).properties.max_shared_memory_per_block_optin)
