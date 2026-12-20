# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Obstacle types shared by scene storage, collision queries and native kernel export."""

from __future__ import annotations

# Standard Library
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from curobo._src.geom.data import data_capsule, data_cuboid, data_cylinder, data_mesh, data_voxel
from curobo._src.geom.data.helper_pose import validate_obstacle_pose
from curobo._src.geom.types import Capsule, Cuboid, Cylinder, Mesh, Obstacle, SceneCfg, VoxelGrid
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.util.logging import log_and_raise


@dataclass(frozen=True)
class ObstacleSpec:
    """Types and distance functions for one obstacle kind."""

    #: Public scene object accepted by this storage.
    obstacle_type: type[Obstacle]

    #: Matching attribute on SceneData and SceneDataWarp.
    storage_field: str

    #: Storage class of the instances returned by SceneData.get_valid_data().
    data_type: type

    #: Concrete Warp struct used for the kernel's obstacle argument.
    warp_type: Any

    #: Module implementing the Warp distance and bounds queries.
    sdf_module: ModuleType

    #: Whether storage and its Warp representation accept a query distance override.
    uses_max_dist: bool = False

    #: Preserve the primitive add() name constraint when replacing a full batch.
    unique_names_on_reload: bool = False

    def create_storage(
        self,
        name: str,
        scene_model: SceneCfg | list[SceneCfg] | None,
        device_cfg: DeviceCfg,
        *,
        num_envs: int,
        env_idx: int,
        reservation: int | dict | None,
        mesh_max_dist: float,
    ) -> Any:
        """Allocate one fixed-size cache and load each environment's obstacle batch."""
        if isinstance(scene_model, list):
            batches = [getattr(scene, name) or [] for scene in scene_model]
        else:
            batches = [] if scene_model is None else [getattr(scene_model, name) or []]
        required = max(map(len, batches), default=0)
        if isinstance(reservation, dict):
            log_and_raise(f"{name.capitalize()} cache requires an integer capacity")
        capacity = required if reservation is None else reservation
        if not isinstance(scene_model, list) and capacity == 0:
            capacity = required
        if capacity <= 0 and not required:
            return None
        if capacity < required:
            log_and_raise(
                f"Cannot load {required} {self.storage_field}, max cache size is {capacity}"
            )
        options = {"max_dist": mesh_max_dist} if self.uses_max_dist else {}
        data = self.data_type.create_cache(capacity, num_envs, device_cfg, **options)
        for index, obstacles in enumerate(batches, start=env_idx):
            if obstacles:
                data.load_batch(obstacles, index)
        return data

    def validate_reload(self, data: Any, obstacles: list[Obstacle]) -> None:
        """Check a replacement batch before mutating any scene buffers."""
        if len(obstacles) > data.max_n:
            log_and_raise(
                f"Cannot load {len(obstacles)} {self.storage_field}, "
                f"max cache size is {data.max_n}"
            )
        names = set()
        for obstacle in obstacles:
            validate_obstacle_pose(obstacle.pose, obstacle.name)
            if self.unique_names_on_reload:
                if obstacle.name in names:
                    log_and_raise(
                        f"{self.obstacle_type.__name__} already exists with name: {obstacle.name}"
                    )
                names.add(obstacle.name)

    def to_warp(self, data: Any, mesh_max_dist: float | None) -> Any:
        """Make the registered Warp struct with any supported distance override."""
        return data.to_warp(mesh_max_dist) if self.uses_max_dist else data.to_warp()


class _VoxelSpec(ObstacleSpec):
    """Voxel storage also needs grid dimensions and can share a single input tensor."""

    def create_storage(
        self,
        name: str,
        scene_model: SceneCfg | list[SceneCfg] | None,
        device_cfg: DeviceCfg,
        *,
        num_envs: int,
        env_idx: int,
        reservation: int | dict | None,
        mesh_max_dist: float,
    ) -> data_voxel.VoxelData | None:
        """Use the input grids' layout or reserve space for an empty voxel cache."""
        if isinstance(scene_model, list):
            if any(scene.voxel for scene in scene_model):
                return self.data_type.from_batch_scene_cfg(scene_model, device_cfg)
        elif scene_model is not None and scene_model.voxel:
            return self.data_type.from_scene_cfg(scene_model, device_cfg, env_idx, num_envs)
        if reservation is None:
            return None
        if not isinstance(reservation, dict):
            log_and_raise("Voxel cache requires a grid configuration dictionary")
        return self.data_type.create_cache(
            max_n=reservation.get("layers", 1),
            num_envs=num_envs,
            device_cfg=device_cfg,
            grid_dims=reservation.get("dims", [1.0, 1.0, 1.0]),
            voxel_size=reservation.get("voxel_size", 0.02),
        )

    def validate_reload(self, data: Any, obstacles: list[Obstacle]) -> None:
        """Check the layer count and the number of features in every grid."""
        data.validate_batch(obstacles)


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
# Keys match SceneCfg fields and cache names. Order determines collision accumulation order.
OBSTACLE_SPECS = {
    "cuboid": ObstacleSpec(
        Cuboid,
        "cuboids",
        data_cuboid.CuboidData,
        data_cuboid.CuboidDataWarp,
        data_cuboid,
        unique_names_on_reload=True,
    ),
    "capsule": ObstacleSpec(
        Capsule,
        "capsules",
        data_capsule.CapsuleData,
        data_capsule.CapsuleDataWarp,
        data_capsule,
        unique_names_on_reload=True,
    ),
    "cylinder": ObstacleSpec(
        Cylinder,
        "cylinders",
        data_cylinder.CylinderData,
        data_cylinder.CylinderDataWarp,
        data_cylinder,
        unique_names_on_reload=True,
    ),
    "mesh": ObstacleSpec(
        Mesh, "meshes", data_mesh.MeshData, data_mesh.MeshDataWarp, data_mesh, uses_max_dist=True
    ),
    "voxel": _VoxelSpec(
        VoxelGrid, "voxels", data_voxel.VoxelData, data_voxel.VoxelDataWarp, data_voxel
    ),
}

# Build the reverse lookup once for the Python collision launch path.
OBSTACLE_WARP_TYPES = {spec.data_type: spec.warp_type for spec in OBSTACLE_SPECS.values()}
