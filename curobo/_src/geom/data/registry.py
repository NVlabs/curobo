# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Obstacle types shared by collision queries and native kernel export."""

from __future__ import annotations

# Standard Library
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from curobo._src.geom.data import data_capsule, data_cuboid, data_cylinder, data_mesh, data_voxel


@dataclass(frozen=True)
class ObstacleSpec:
    """Types and distance functions for one obstacle kind."""

    #: Storage class of the instances returned by SceneData.get_valid_data().
    data_type: type

    #: Concrete Warp struct used for the kernel's obstacle argument.
    warp_type: Any

    #: Module implementing the Warp distance and bounds queries.
    sdf_module: ModuleType


# Each module must define:
#   - is_obs_enabled(obs_set, env_idx, local_idx) -> bool
#   - load_obstacle_transform(obs_set, env_idx, local_idx) -> ObstacleTransform
#   - compute_local_sdf(obs_set, env_idx, local_idx, local_point) -> float32
#   - compute_local_sdf_with_grad(obs_set, env_idx, local_idx, local_point, query_distance) -> vec4
#   - compute_swept_sphere_clearance_lower_bound(
#         obs_set,
#         env_idx,
#         local_idx,
#         current_world,
#         sweep_min_world,
#         sweep_max_world,
#         radius_adjusted,
#         sweep_reach,
#     ) -> float32
#
#   - is_swept_sphere_outside_obb(obs_set, env_idx, local_idx, inv_t,
#         local_current, local_previous, local_following, radius_adjusted) -> bool
#     Return False when conservative local bounds are unavailable.
OBSTACLE_SPECS = {
    "cuboid": ObstacleSpec(data_cuboid.CuboidData, data_cuboid.CuboidDataWarp, data_cuboid),
    "capsule": ObstacleSpec(data_capsule.CapsuleData, data_capsule.CapsuleDataWarp, data_capsule),
    "cylinder": ObstacleSpec(
        data_cylinder.CylinderData, data_cylinder.CylinderDataWarp, data_cylinder
    ),
    "mesh": ObstacleSpec(data_mesh.MeshData, data_mesh.MeshDataWarp, data_mesh),
    "voxel": ObstacleSpec(data_voxel.VoxelData, data_voxel.VoxelDataWarp, data_voxel),
}

# Build the reverse lookup once for the Python collision launch path.
OBSTACLE_WARP_TYPES = {spec.data_type: spec.warp_type for spec in OBSTACLE_SPECS.values()}
