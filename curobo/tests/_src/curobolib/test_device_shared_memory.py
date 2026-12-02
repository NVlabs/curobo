# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests for the per-block shared-memory limit used to size kernel launches."""

# Standard Library
from types import SimpleNamespace

# Third Party
import pytest
import torch

# CuRobo
from curobo._src.curobolib.backends.cuda_core_backend.util import get_device_max_shared_memory


def _properties(monkeypatch: pytest.MonkeyPatch, **fields: int) -> None:
    """Make PyTorch report only the given device-property fields."""
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(**fields)
    )


def test_prefers_opt_in_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the opt-in limit when PyTorch reports it."""
    _properties(monkeypatch, shared_memory_per_block_optin=101376, shared_memory_per_block=49152)
    assert get_device_max_shared_memory(torch.device("cuda", 0)) == 101376


def test_falls_back_to_default_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the default per-block limit when the opt-in limit is zero."""
    _properties(monkeypatch, shared_memory_per_block_optin=0, shared_memory_per_block=49152)
    assert get_device_max_shared_memory(torch.device("cuda", 0)) == 49152


def test_queries_driver_without_pytorch_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the limit through cuda.core when PyTorch reports neither attribute.

    NVIDIA's PyTorch wheels for JetPack 6 omit both attributes; the Orin NX reports
    166912 bytes through the driver.
    """
    cuda_core = pytest.importorskip("cuda.core")
    _properties(monkeypatch)
    queried = []

    class FakeDevice:
        """Stand-in for cuda.core.Device that records the queried ordinal."""

        def __init__(self, index: int) -> None:
            queried.append(index)
            self.properties = SimpleNamespace(max_shared_memory_per_block_optin=166912)

    monkeypatch.setattr(cuda_core, "Device", FakeDevice)
    assert get_device_max_shared_memory(torch.device("cuda", 1)) == 166912
    assert queried == [1]


def test_driver_query_matches_pytorch() -> None:
    """The cuda.core query reports the same opt-in limit as PyTorch on a CUDA device."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from cuda.core import Device

    index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    expected = getattr(properties, "shared_memory_per_block_optin", 0)
    if not expected:
        pytest.skip("PyTorch does not report the opt-in limit on this build")
    assert int(Device(index).properties.max_shared_memory_per_block_optin) == expected
    assert get_device_max_shared_memory(torch.device("cuda", index)) == expected
