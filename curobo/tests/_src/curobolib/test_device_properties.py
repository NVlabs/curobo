# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA device properties are cached by resolved ordinal without changing context."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import cuda.core
import pytest
import torch

from curobo._src.curobolib.backends.cuda_core_backend import device_properties


@pytest.fixture
def device_query(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Isolate the cache and replace driver queries with distinct device properties."""
    monkeypatch.setattr(device_properties, "_DEVICE_PROPERTIES", {})
    query = Mock(
        side_effect=lambda index: SimpleNamespace(properties=SimpleNamespace(
            max_shared_memory_per_block_optin=101376,
            max_shared_memory_per_multiprocessor=102400,
            multiprocessor_count=80 + index,
            compute_capability_major=12,
            compute_capability_minor=0,
        ))
    )
    monkeypatch.setattr(cuda.core, "Device", query)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", Mock(side_effect=AssertionError("PyTorch query"))
    )
    return query


def test_explicit_device_is_cached(device_query: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit ordinals share cached properties and do not inspect the current device."""
    current = Mock(side_effect=AssertionError("current device query"))
    monkeypatch.setattr(torch.cuda, "current_device", current)
    first = device_properties.get_device_properties(torch.device("cuda:1"))
    assert device_properties.get_device_properties(torch.device("cuda:1")) is first
    assert device_properties.get_device_properties(torch.device("cuda:0")) is not first
    assert first.multiprocessor_count == 81
    assert device_query.call_count == 2
    assert [call.args[0] for call in device_query.call_args_list] == [1, 0]


def test_unspecified_device_tracks_current(
    device_query: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve unindexed CUDA devices before caching, including after a device change."""
    monkeypatch.setattr(torch.cuda, "current_device", Mock(side_effect=[0, 1, 0]))
    first = device_properties.get_device_properties(torch.device("cuda"))
    assert device_properties.get_device_properties(torch.device("cuda")).multiprocessor_count == 81
    assert device_properties.get_device_properties(torch.device("cuda")) is first
    assert device_query.call_count == 2


def test_properties_match_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cached hardware limits and capability match the CUDA driver."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    index = torch.cuda.current_device()
    expected = cuda.core.Device(index).properties
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", Mock(side_effect=AssertionError("PyTorch query"))
    )
    actual = device_properties.get_device_properties(torch.device("cuda", index))
    for field in (
        "max_shared_memory_per_block_optin",
        "max_shared_memory_per_multiprocessor", "multiprocessor_count",
        "compute_capability_major", "compute_capability_minor",
    ):
        assert getattr(actual, field) == getattr(expected, field)


def test_properties_are_an_immutable_snapshot(
    device_query: Mock,
) -> None:
    """Cache cuRobo-owned scalar values independently of the driver's property object."""
    driver_properties = SimpleNamespace(
        max_shared_memory_per_block_optin=101376,
        max_shared_memory_per_multiprocessor=102400,
        multiprocessor_count=80,
        compute_capability_major=12,
        compute_capability_minor=0,
    )
    device_query.side_effect = None
    device_query.return_value = SimpleNamespace(properties=driver_properties)
    actual = device_properties.get_device_properties(torch.device("cuda:0"))
    assert isinstance(actual, device_properties.DeviceProperties)
    driver_properties.multiprocessor_count = 1
    assert actual.multiprocessor_count == 80
    with pytest.raises(FrozenInstanceError):
        actual.multiprocessor_count = 1


def test_rejects_cpu(device_query: Mock) -> None:
    """Reject non-CUDA devices before querying the driver."""
    with pytest.raises(ValueError, match="CUDA device"):
        device_properties.get_device_properties(torch.device("cpu"))
    device_query.assert_not_called()


def test_warmed_properties_in_cuda_graph() -> None:
    """Cached properties remain usable during graph capture and replay."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    properties = device_properties.get_device_properties(device)
    value = torch.zeros(1, device=device)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        assert device_properties.get_device_properties(device) is properties
        value.add_(properties.multiprocessor_count)
    graph.replay()
    assert value.item() == properties.multiprocessor_count
