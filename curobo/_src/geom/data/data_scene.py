# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Aggregate GPU data storage for all scene obstacle types.

This module provides:
- SceneData: Container holding analytic primitives, meshes, and voxels
- SceneDataWarp: Warp struct for kernel access to all obstacle types
"""

from __future__ import annotations

# Standard Library
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field
from typing import List, Optional, Union

import torch

# Third Party
import warp as wp

# CuRobo
from curobo._src.geom.data.data_capsule import CapsuleData, CapsuleDataWarp
from curobo._src.geom.data.data_collision_layers import layer_bits_to_int32
from curobo._src.geom.data.data_cuboid import CuboidData, CuboidDataWarp
from curobo._src.geom.data.data_cylinder import CylinderData, CylinderDataWarp
from curobo._src.geom.data.data_mesh import MeshData, MeshDataWarp
from curobo._src.geom.data.data_voxel import VoxelData, VoxelDataWarp
from curobo._src.geom.data.helper_pose import validate_obstacle_pose
from curobo._src.geom.data.registry import OBSTACLE_SPECS
from curobo._src.geom.types import Obstacle, SceneCfg
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.pose import Pose
from curobo._src.util.logging import log_and_raise


def _cache_from_sizes(
    cuboid: int | None,
    capsule: int | None,
    cylinder: int | None,
    mesh: int | None,
    voxel: dict | None,
) -> dict[str, int | dict | None]:
    """Translate the individual SceneData arguments to the collision cache format."""
    return {
        "cuboid": cuboid,
        "capsule": capsule,
        "cylinder": cylinder,
        "mesh": mesh,
        "voxel": voxel,
    }


# =============================================================================
# Python Dataclass
# =============================================================================


@dataclass
class SceneData:
    """Aggregate GPU tensor storage for all scene obstacle types.

    This dataclass holds references to individual data storage for each obstacle
    type (capsules, cuboids, cylinders, meshes, voxels). It provides a unified interface
    for managing scene obstacles while delegating to the appropriate type-specific storage.

    Use this as the primary container for scene data. It can be passed to
    collision checkers, TSDF integrators, or visualizers.

    Example:
        >>> scene = SceneData.from_scene_cfg(scene_cfg, device_cfg)
        >>> scene.add_obstacle(Cuboid(name="box", pose=[0,0,0,1,0,0,0], dims=[0.1,0.1,0.1]))
        >>> scene.update_obstacle_pose("box", new_pose)
    """

    #: Cuboid (OBB) tensor storage. None if no cuboids configured.
    cuboids: Optional[CuboidData] = None

    #: Capsule tensor storage. None if no capsules are configured.
    capsules: Optional[CapsuleData] = None

    #: Finite-cylinder tensor storage. None if no cylinders are configured.
    cylinders: Optional[CylinderData] = None

    #: Mesh tensor storage with Warp BVH. None if no meshes configured.
    meshes: Optional[MeshData] = None

    #: Voxel grid (ESDF) tensor storage. None if no voxels configured.
    voxels: Optional[VoxelData] = None

    #: Number of parallel environments.
    num_envs: int = 1

    #: Device configuration for tensor creation.
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    #: CPU reference to scene configuration (for reference updates).
    scene_model: Optional[Union[SceneCfg, List[SceneCfg]]] = None

    # -------------------------------------------------------------------------
    # Factory Methods
    # -------------------------------------------------------------------------
    def get_valid_data(
        self,
    ) -> List[Union[CuboidData, CapsuleData, CylinderData, MeshData, VoxelData]]:
        """Return initialized type-specific obstacle storage."""
        valid_data = []
        for spec in OBSTACLE_SPECS.values():
            data = getattr(self, spec.storage_field)
            if data is not None:
                valid_data.append(data)
        return valid_data

    def _get_obstacle_data(
        self, name: str, env_idx: int
    ) -> Optional[Union[CuboidData, CapsuleData, CylinderData, MeshData, VoxelData]]:
        """Find the type-specific storage containing an obstacle."""
        for obstacle_data in self.get_valid_data():
            if obstacle_data.has_name(name, env_idx):
                return obstacle_data
        return None

    @classmethod
    def _from_scene_model(
        cls,
        scene_model: SceneCfg | list[SceneCfg] | None,
        device_cfg: DeviceCfg,
        *,
        cache: Mapping[str, int | dict | None],
        num_envs: int = 1,
        env_idx: int = 0,
        mesh_max_dist: float = 0.1,
    ) -> SceneData:
        """Allocate fixed storage for populated and explicitly reserved obstacle types."""
        if isinstance(scene_model, list):
            if not scene_model:
                log_and_raise("At least one scene is required for batch storage")
            num_envs = len(scene_model)
        if not 0 <= env_idx < num_envs:
            log_and_raise("Obstacle environment index is out of range")

        result = cls(num_envs=num_envs, device_cfg=device_cfg)
        for name, spec in OBSTACLE_SPECS.items():
            data = spec.create_storage(
                name,
                scene_model,
                device_cfg,
                num_envs=num_envs,
                env_idx=env_idx,
                reservation=cache.get(name),
                mesh_max_dist=mesh_max_dist,
            )
            setattr(result, spec.storage_field, data)
        if isinstance(scene_model, list):
            # A later replacement must not change the caller's list of input scenes.
            result.scene_model = scene_model.copy()
        elif scene_model is not None:
            result._store_scene_reference(scene_model, env_idx)
        return result

    @classmethod
    def create_cache(
        cls,
        num_envs: int,
        device_cfg: DeviceCfg,
        cuboid_cache: Optional[int] = None,
        mesh_cache: Optional[int] = None,
        mesh_max_dist: float = 0.1,
        voxel_cache: Optional[dict] = None,
        capsule_cache: Optional[int] = None,
        cylinder_cache: Optional[int] = None,
    ) -> SceneData:
        """Create an empty cache for scene obstacles.

        Args:
            num_envs: Number of parallel environments.
            device_cfg: Device and dtype configuration.
            cuboid_cache: Maximum number of cuboids per environment. None to skip.
            mesh_cache: Maximum number of meshes per environment. None to skip.
            mesh_max_dist: Maximum query distance for mesh SDF.
            voxel_cache: Voxel cache configuration dict with keys:
                - layers: Maximum number of voxel grids
                - dims: Grid dimensions [x, y, z] in meters
                - voxel_size: Size of each voxel in meters
            capsule_cache: Maximum number of capsules per environment. None to skip.
            cylinder_cache: Maximum number of cylinders per environment. None to skip.

        Returns:
            Empty SceneData with allocated GPU buffers.
        """
        return cls._from_scene_model(
            None,
            device_cfg,
            num_envs=num_envs,
            cache=_cache_from_sizes(
                cuboid_cache, capsule_cache, cylinder_cache, mesh_cache, voxel_cache
            ),
            mesh_max_dist=mesh_max_dist,
        )

    @classmethod
    def from_scene_cfg(
        cls,
        scene_cfg: SceneCfg,
        device_cfg: DeviceCfg,
        num_envs: int = 1,
        env_idx: int = 0,
        cuboid_cache: Optional[int] = None,
        mesh_cache: Optional[int] = None,
        mesh_max_dist: float = 0.1,
        voxel_cache: Optional[dict] = None,
        capsule_cache: Optional[int] = None,
        cylinder_cache: Optional[int] = None,
    ) -> SceneData:
        """Create SceneData from a scene configuration.

        Args:
            scene_cfg: Scene configuration containing obstacles.
            device_cfg: Device and dtype configuration.
            num_envs: Number of parallel environments.
            env_idx: Environment index to load the obstacles into.
            cuboid_cache: Max cuboids. If None, uses len(scene_cfg.cuboid).
            mesh_cache: Max meshes. If None, uses len(scene_cfg.mesh).
            mesh_max_dist: Maximum query distance for mesh SDF.
            voxel_cache: Voxel cache config. If None, derives from scene_cfg.voxel.
            capsule_cache: Max capsules. If None, uses len(scene_cfg.capsule).
            cylinder_cache: Max cylinders. If None, uses len(scene_cfg.cylinder).

        Returns:
            SceneData populated with obstacles from the scene config.
        """
        return cls._from_scene_model(
            scene_cfg,
            device_cfg,
            num_envs=num_envs,
            env_idx=env_idx,
            cache=_cache_from_sizes(
                cuboid_cache, capsule_cache, cylinder_cache, mesh_cache, voxel_cache
            ),
            mesh_max_dist=mesh_max_dist,
        )

    @classmethod
    def from_batch_scene_cfg(
        cls,
        scene_cfg_list: List[SceneCfg],
        device_cfg: DeviceCfg,
        cuboid_cache: Optional[int] = None,
        mesh_cache: Optional[int] = None,
        mesh_max_dist: float = 0.1,
        voxel_cache: Optional[dict] = None,
        capsule_cache: Optional[int] = None,
        cylinder_cache: Optional[int] = None,
    ) -> SceneData:
        """Create SceneData from a list of scene configurations.

        Each scene config is loaded into a separate environment.

        Args:
            scene_cfg_list: List of scene configurations, one per environment.
            device_cfg: Device and dtype configuration.
            cuboid_cache: Max cuboids per env. If None, uses max across scenes.
            mesh_cache: Max meshes per env. If None, uses max across scenes.
            mesh_max_dist: Maximum query distance for mesh SDF.
            voxel_cache: Voxel cache config.
            capsule_cache: Max capsules per env. If None, uses max across scenes.
            cylinder_cache: Max cylinders per env. If None, uses max across scenes.

        Returns:
            SceneData populated with obstacles from all scene configs.
        """
        return cls._from_scene_model(
            scene_cfg_list,
            device_cfg,
            cache=_cache_from_sizes(
                cuboid_cache, capsule_cache, cylinder_cache, mesh_cache, voxel_cache
            ),
            mesh_max_dist=mesh_max_dist,
        )

    # -------------------------------------------------------------------------
    # Obstacle Management Methods
    # -------------------------------------------------------------------------

    def add_obstacle(self, obstacle: Obstacle, env_idx: int = 0) -> int:
        """Add an obstacle to the scene.

        Automatically routes to the appropriate storage based on obstacle type.

        Args:
            obstacle: Obstacle to add (Capsule, Cuboid, Cylinder, Mesh, or VoxelGrid).
            env_idx: Environment index to add to.

        Returns:
            Index of the added obstacle within its type.

        Raises:
            ValueError: If obstacle type is not supported or cache not initialized.
        """
        for name, spec in OBSTACLE_SPECS.items():
            if isinstance(obstacle, spec.obstacle_type):
                data = getattr(self, spec.storage_field)
                if data is None:
                    log_and_raise(f"{name.capitalize()} cache not initialized")
                return data.add(obstacle, env_idx)
        log_and_raise(f"Unsupported obstacle type: {type(obstacle)}")

    def set_obstacle_layers(self, name: str, layers: int, env_idx: int = 0) -> None:
        """Set uint32 layer membership for one named obstacle without reallocating."""
        bits = layer_bits_to_int32(layers)
        if not 0 <= env_idx < self.num_envs:
            log_and_raise("obstacle environment index is out of range")
        data = self._get_obstacle_data(name, env_idx)
        if data is None:
            log_and_raise(f"Obstacle not found: {name}")
        data.obstacle_layers.view(torch.int32)[env_idx, data.get_idx(name, env_idx)] = bits

    def update_obstacle_pose(
        self,
        name: str,
        pose: Pose,
        env_idx: int = 0,
    ) -> None:
        """Update the pose of an existing obstacle by name.

        Update the stored CPU scene as well as the collision buffers. The pose
        is copied to the host only when the obstacle has a CPU scene reference.

        Args:
            name: Name of the obstacle to update.
            pose: New pose in world frame.
            env_idx: Environment index.

        Raises:
            ValueError: If obstacle not found in any type.
        """
        obstacle_data = self._get_obstacle_data(name, env_idx)
        if obstacle_data is None:
            log_and_raise(f"Obstacle '{name}' not found in environment {env_idx}")
        scene = self.scene_model
        if isinstance(scene, list):
            scene = scene[env_idx]
        obstacle = scene.get_obstacle(name) if scene is not None else None
        if obstacle is not None:
            host_pose = pose.get_pose_vector().reshape(-1).tolist()
            validate_obstacle_pose(host_pose, name)
        obstacle_data.update_pose(name, w_obj_pose=pose, env_idx=env_idx)
        if obstacle is not None:
            # Multiple environments can share a scene or just the same obstacle.
            # Copy only the changed object and the lists that reference it.
            moved = copy(obstacle)
            moved.pose = host_pose
            updated = copy(scene)
            for kind, spec in OBSTACLE_SPECS.items():
                if isinstance(obstacle, spec.obstacle_type):
                    for key in ("objects", kind):
                        items = [moved if obj is obstacle else obj for obj in getattr(scene, key)]
                        setattr(updated, key, items)
                    break
            self._store_scene_reference(updated, env_idx)

    def enable_obstacle(
        self,
        name: str,
        enabled: bool = True,
        env_idx: int = 0,
    ) -> None:
        """Enable or disable an obstacle for collision checking.

        Args:
            name: Name of the obstacle.
            enabled: True to enable, False to disable.
            env_idx: Environment index.

        Raises:
            ValueError: If obstacle not found in any type.
        """
        obstacle_data = self._get_obstacle_data(name, env_idx)
        if obstacle_data is None:
            log_and_raise(f"Obstacle '{name}' not found in environment {env_idx}")
        obstacle_data.set_enabled(name, enabled, env_idx)

    def get_obstacle_names(self, env_idx: int = 0) -> List[str]:
        """Get names of all obstacles in an environment.

        Args:
            env_idx: Environment index.

        Returns:
            List of obstacle names across all types.
        """
        return [name for data in self.get_valid_data() for name in data.get_names(env_idx)]

    def check_obstacle_exists(self, name: str, env_idx: int = 0) -> bool:
        """Check if an obstacle exists in the scene."""
        return self._get_obstacle_data(name, env_idx) is not None

    def clear(self, env_idx: Optional[int] = None) -> None:
        """Clear all obstacles from one or all environments.

        Args:
            env_idx: Environment to clear. If None, clears all environments.
        """
        for data in self.get_valid_data():
            data.clear(env_idx)

    def _store_scene_reference(self, scene: SceneCfg, env_idx: int) -> None:
        """Replace only the loaded environment, retaining the single-scene API."""
        if isinstance(self.scene_model, list):
            self.scene_model[env_idx] = scene
        elif self.num_envs == 1:
            self.scene_model = scene
        else:
            self.scene_model = [SceneCfg() for _ in range(self.num_envs)]
            self.scene_model[env_idx] = scene

    def load_from_scene_cfg(
        self,
        scene_cfg: SceneCfg,
        env_idx: int = 0,
        store_reference: bool = True,
    ) -> None:
        """Load obstacles from a scene configuration into existing storage.

        Args:
            scene_cfg: Scene configuration containing obstacles to load.
            env_idx: Environment index to load obstacles into.
            store_reference: If True, stores scene_cfg in scene_model.
        """
        if not 0 <= env_idx < self.num_envs:
            log_and_raise("Obstacle environment index is out of range")

        # Validate all batches before replacing any part of the current scene.
        updates = []
        for name, spec in OBSTACLE_SPECS.items():
            obstacles = getattr(scene_cfg, name)
            data = getattr(self, spec.storage_field)
            if obstacles:
                if data is None:
                    log_and_raise(f"{name.capitalize()} cache not initialized")
                spec.validate_reload(data, obstacles)
            if data is not None:
                updates.append((data, obstacles))

        for data, obstacles in updates:
            if not obstacles:
                data.clear(env_idx)
            else:
                # load_batch replaces the active prefix. Clearing first would erase
                # inputs when a voxel grid shares the storage's feature tensor.
                data.load_batch(obstacles, env_idx)
        if store_reference:
            self._store_scene_reference(scene_cfg, env_idx)

    # -------------------------------------------------------------------------
    # Query Methods
    # -------------------------------------------------------------------------

    def has_cuboids(self) -> bool:
        """Check if cuboid data is available."""
        return self.cuboids is not None

    def has_capsules(self) -> bool:
        """Check if capsule data is available."""
        return self.capsules is not None

    def has_cylinders(self) -> bool:
        """Check if cylinder data is available."""
        return self.cylinders is not None

    def has_meshes(self) -> bool:
        """Check if mesh data is available."""
        return self.meshes is not None

    def has_voxels(self) -> bool:
        """Check if voxel data is available."""
        return self.voxels is not None

    def get_active_types(self) -> dict[str, bool]:
        """Get a dictionary of active obstacle types.

        Returns:
            Dictionary of obstacle-type availability flags.
        """
        return {
            name: getattr(self, spec.storage_field) is not None
            for name, spec in OBSTACLE_SPECS.items()
        }

    # -------------------------------------------------------------------------
    # Warp Conversion
    # -------------------------------------------------------------------------

    def to_warp(self, mesh_max_dist: Optional[float] = None) -> SceneDataWarp:
        """Convert to Warp struct for kernel launches.

        Args:
            mesh_max_dist: Override max query distance for meshes.

        Returns:
            SceneDataWarp struct for use in Warp kernels.
        """
        s = SceneDataWarp()

        for spec in OBSTACLE_SPECS.values():
            data = getattr(self, spec.storage_field)
            setattr(s, f"has_{spec.storage_field}", data is not None)
            if data is not None:
                setattr(s, spec.storage_field, spec.to_warp(data, mesh_max_dist))

        s.num_envs = self.num_envs
        return s


# =============================================================================
# Warp Struct
# =============================================================================


@wp.struct
class SceneDataWarp:
    """Warp struct for aggregate scene obstacle data.

    Attributes:
        cuboids: Cuboid data (valid if has_cuboids is True).
        capsules: Capsule data (valid if has_capsules is True).
        cylinders: Cylinder data (valid if has_cylinders is True).
        meshes: Mesh data (valid if has_meshes is True).
        voxels: Voxel data (valid if has_voxels is True).
        has_cuboids: Whether cuboid data is present.
        has_capsules: Whether capsule data is present.
        has_cylinders: Whether cylinder data is present.
        has_meshes: Whether mesh data is present.
        has_voxels: Whether voxel data is present.
        num_envs: Number of environments.
    """

    cuboids: CuboidDataWarp
    capsules: CapsuleDataWarp
    cylinders: CylinderDataWarp
    meshes: MeshDataWarp
    voxels: VoxelDataWarp
    has_cuboids: wp.bool
    has_capsules: wp.bool
    has_cylinders: wp.bool
    has_meshes: wp.bool
    has_voxels: wp.bool
    num_envs: wp.int32
