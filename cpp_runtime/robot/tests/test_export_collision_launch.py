# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check native collision kernel specialization and launch sizing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from cuda.core import Device

from cpp_runtime.robot.tools.export_robot_aot import (
    _collision_block_dim,
    _export_collision_kernels,
    validate_native_cubin,
)
from curobo._src.geom.collision.collision_launch import select_collision_block_dim
from curobo._src.util.warp import init_warp


@pytest.mark.parametrize("num_spheres", [1, 32, 33, 64, 65, 128, 129, 176, 512, 1025])
def test_native_collision_width_matches_python(num_spheres: int) -> None:
    """All native discrete and swept export sites share the Python block width."""
    assert _collision_block_dim(num_spheres) == select_collision_block_dim(num_spheres)


@pytest.mark.parametrize("num_spheres", [0, -1])
def test_invalid_sphere_count_is_rejected(num_spheres: int) -> None:
    """Reject invalid layouts consistently in execution and export."""
    for select in (select_collision_block_dim, _collision_block_dim):
        with pytest.raises(ValueError, match="num_spheres must be positive"):
            select(num_spheres)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("trajopt_horizon", [None, 3])
def test_export_equal_capacity_collision_kernels(
    tmp_path: Path, trajopt_horizon: int | None
) -> None:
    """Load the concrete IK and TrajOpt symbols for two equally sized obstacle caches."""
    init_warp()
    arch = f"sm_{int(Device().arch)}"
    kernels = _export_collision_kernels(
        tmp_path, arch, {"cuboid": 11, "mesh": 11, "voxel": 0}, 7, trajopt_horizon=trajopt_horizon
    )
    prefixes = ["collision"]
    if trajopt_horizon is not None:
        prefixes.extend(["metrics_collision", "validation_collision"])
    assert set(kernels) == {
        f"{prefix}_{kind}" for prefix in prefixes for kind in ("cuboid", "mesh")
    }
    for prefix in prefixes:
        cuboid = kernels[f"{prefix}_cuboid"]
        mesh = kernels[f"{prefix}_mesh"]
        assert cuboid["symbol"] != mesh["symbol"]
    for metadata in kernels.values():
        assert metadata["max_obstacles"] == 11
        assert metadata["block_dim"] == select_collision_block_dim(7)
        validate_native_cubin(
            tmp_path / metadata["cubin"], arch, {"collision": metadata["symbol"]}
        )
