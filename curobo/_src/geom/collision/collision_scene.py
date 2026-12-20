# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Scene collision combining data and operations.

This module provides SceneCollision, a container that bundles:
- SceneData: GPU tensor storage for analytic primitives, meshes, and voxels
- CollisionChecker: Stateless collision operations using generic Warp kernels

The design separates:
- Data (SceneData): Handles obstacle storage and updates
- Operations (CollisionChecker): Handles collision queries
"""

from __future__ import annotations

# Standard Library
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Union

# Third Party
import torch

# CuRobo
from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.geom.collision.checker_collision import CollisionChecker
from curobo._src.geom.data.data_scene import SceneData
from curobo._src.geom.types import Cuboid, SceneCfg
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.pose import Pose
from curobo._src.util.logging import log_and_raise

if TYPE_CHECKING:
    from curobo._src.robot.kinematics.kinematics_state import KinematicsState


@dataclass
class SceneCollisionCfg:
    """Configuration for SceneCollision.

    Attributes:
        device_cfg: Device and dtype configuration.
        scene_model: Scene configuration or list of scene configurations.
        num_envs: Number of parallel environments.
        max_distance: Maximum distance for mesh collision queries.
        cache: Cache sizes for ``cuboid``, ``capsule``, ``cylinder``, ``mesh``, and ``voxel``.
    """

    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    scene_model: Optional[Union[SceneCfg, List[SceneCfg]]] = None
    num_envs: int = 1
    max_distance: float = 0.1
    cache: Optional[Dict[str, int | dict]] = None

    def __post_init__(self) -> None:
        """Post-initialization processing."""
        if self.scene_model is not None and isinstance(self.scene_model, list):
            self.num_envs = len(self.scene_model)


@dataclass
class SceneCollision:
    """Container bundling scene collision data and operations.

    This provides a unified interface for collision checking by combining:
    - SceneData: GPU tensor storage for obstacles
    - CollisionChecker: Stateless collision operations

    Example:
        >>> cfg = SceneCollisionCfg(device_cfg=device_cfg, scene_model=scene_cfg)
        >>> scene = SceneCollision.from_config(cfg)
        >>> dist = scene.get_sphere_distance(state, buffer, weight, act_dist)
    """

    #: GPU tensor storage for obstacles.
    data: SceneData

    #: Collision checking operations.
    checker: CollisionChecker

    #: Device configuration.
    device_cfg: DeviceCfg

    @property
    def scene_model(self) -> SceneCfg | list[SceneCfg] | None:
        """Return the scene references held by the underlying obstacle storage."""
        return self.data.scene_model

    @classmethod
    def from_config(cls, config: SceneCollisionCfg) -> "SceneCollision":
        """Create SceneCollision from configuration.

        Args:
            config: Configuration for scene collision.

        Returns:
            Configured SceneCollision.
        """
        cache = dict(config.cache or {})
        if "cuboid" not in cache:
            cache["cuboid"] = cache.get("primitive", cache.get("obb"))
        data = SceneData._from_scene_model(
            config.scene_model, config.device_cfg, num_envs=config.num_envs, cache=cache
        )

        # Create checker
        checker = CollisionChecker(
            device_cfg=config.device_cfg,
            max_distance=config.max_distance,
        )

        return cls(
            data=data,
            checker=checker,
            device_cfg=config.device_cfg,
        )

    @property
    def collision_types(self) -> Dict[str, bool]:
        """Get active collision types."""
        return self.data.get_active_types()

    @property
    def num_envs(self) -> int:
        """Get number of environments."""
        return self.data.num_envs

    # -------------------------------------------------------------------------
    # Collision Query Methods
    # -------------------------------------------------------------------------

    def get_sphere_distance(
        self,
        state: "KinematicsState",
        collision_buffer: CollisionBuffer,
        weight: torch.Tensor,
        activation_distance: torch.Tensor,
        env_query_idx: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        sum_distance: bool = False,
    ) -> torch.Tensor:
        """Compute signed distance between query spheres and scene obstacles.

        Args:
            state: Kinematics result containing robot_spheres.
            collision_buffer: Pre-allocated buffer for collision queries.
            weight: Collision cost weight.
            activation_distance: Distance outside obstacles to start computing cost.
            env_query_idx: Environment index for each batch.
            return_loss: True if result will be scaled before backward pass.
            sum_distance: Sum collision costs across robot spheres.

        Returns:
            Collision cost tensor with shape ``[batch, horizon, 1]`` when
            ``sum_distance`` is True, otherwise
            ``[batch, horizon, num_spheres]``.
        """
        return self.checker.get_sphere_distance(
            scene=self.data,
            sphere_collision_mask=(
                state.robot_collision_geometry.sphere_collision_mask
                if state.robot_collision_geometry is not None else None
            ),
            query_sphere=state.robot_spheres,
            collision_buffer=collision_buffer,
            weight=weight,
            activation_distance=activation_distance,
            env_query_idx=env_query_idx,
            return_loss=return_loss,
            sum_distance=sum_distance,
        )

    def get_sphere_collision(
        self,
        state: "KinematicsState",
        collision_buffer: CollisionBuffer,
        weight: torch.Tensor,
        activation_distance: torch.Tensor,
        env_query_idx: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        sum_distance: bool = False,
    ) -> torch.Tensor:
        """Compute binary collision between query spheres and scene obstacles.

        Args:
            state: Kinematics result containing robot_spheres.
            collision_buffer: Pre-allocated buffer for collision queries.
            weight: Collision cost weight.
            activation_distance: Distance outside obstacles to start computing cost.
            env_query_idx: Environment index for each batch.
            return_loss: True if result will be scaled before backward pass.
            sum_distance: Sum collision costs across robot spheres.

        Returns:
            Collision cost tensor with shape ``[batch, horizon, 1]`` when
            ``sum_distance`` is True, otherwise
            ``[batch, horizon, num_spheres]``.
        """
        return self.checker.get_sphere_collision(
            scene=self.data,
            sphere_collision_mask=(
                state.robot_collision_geometry.sphere_collision_mask
                if state.robot_collision_geometry is not None else None
            ),
            query_sphere=state.robot_spheres,
            collision_buffer=collision_buffer,
            weight=weight,
            activation_distance=activation_distance,
            env_query_idx=env_query_idx,
            return_loss=return_loss,
            sum_distance=sum_distance,
        )

    def get_swept_sphere_distance(
        self,
        state: "KinematicsState",
        collision_buffer: CollisionBuffer,
        weight: torch.Tensor,
        activation_distance: torch.Tensor,
        trajectory_dt: torch.Tensor,
        enable_speed_metric: bool = False,
        env_query_idx: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        sum_distance: bool = False,
    ) -> torch.Tensor:
        """Compute signed distance between trajectory of spheres and obstacles.

        Args:
            state: Kinematics result containing robot_spheres.
            collision_buffer: Pre-allocated buffer for collision queries.
            weight: Collision cost weight.
            activation_distance: Distance outside obstacles to start computing cost.
            trajectory_dt: Time delta between trajectory steps.
            enable_speed_metric: Scale collision cost by sphere speed.
            env_query_idx: Environment index for each batch.
            return_loss: True if result will be scaled before backward pass.
            sum_distance: Sum collision costs across robot spheres.

        Returns:
            Collision cost tensor with shape ``[batch, horizon, 1]`` when
            ``sum_distance`` is True, otherwise
            ``[batch, horizon, num_spheres]``.
        """
        return self.checker.get_swept_sphere_distance(
            scene=self.data,
            sphere_collision_mask=(
                state.robot_collision_geometry.sphere_collision_mask
                if state.robot_collision_geometry is not None else None
            ),
            query_sphere=state.robot_spheres,
            collision_buffer=collision_buffer,
            weight=weight,
            activation_distance=activation_distance,
            trajectory_dt=trajectory_dt,
            enable_speed_metric=enable_speed_metric,
            env_query_idx=env_query_idx,
            return_loss=return_loss,
            sum_distance=sum_distance,
        )

    def get_swept_sphere_collision(
        self,
        state: "KinematicsState",
        collision_buffer: CollisionBuffer,
        weight: torch.Tensor,
        activation_distance: torch.Tensor,
        trajectory_dt: torch.Tensor,
        enable_speed_metric: bool = False,
        env_query_idx: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        sum_distance: bool = False,
    ) -> torch.Tensor:
        """Compute binary collision between trajectory of spheres and obstacles.

        Args:
            state: Kinematics result containing robot_spheres.
            collision_buffer: Pre-allocated buffer for collision queries.
            weight: Collision cost weight.
            activation_distance: Distance outside obstacles to start computing cost.
            trajectory_dt: Time delta between trajectory steps.
            enable_speed_metric: Scale collision cost by sphere speed.
            env_query_idx: Environment index for each batch.
            return_loss: True if result will be scaled before backward pass.
            sum_distance: Sum collision costs across robot spheres.

        Returns:
            Collision cost tensor with shape ``[batch, horizon, 1]`` when
            ``sum_distance`` is True, otherwise
            ``[batch, horizon, num_spheres]``.
        """
        return self.checker.get_swept_sphere_collision(
            scene=self.data,
            sphere_collision_mask=(
                state.robot_collision_geometry.sphere_collision_mask
                if state.robot_collision_geometry is not None else None
            ),
            query_sphere=state.robot_spheres,
            collision_buffer=collision_buffer,
            weight=weight,
            activation_distance=activation_distance,
            trajectory_dt=trajectory_dt,
            enable_speed_metric=enable_speed_metric,
            env_query_idx=env_query_idx,
            return_loss=return_loss,
            sum_distance=sum_distance,
        )

    # -------------------------------------------------------------------------
    # Raw Query Methods (without KinematicsState)
    # -------------------------------------------------------------------------

    def get_sphere_distance_raw(
        self,
        query_spheres: torch.Tensor,
        collision_buffer: CollisionBuffer,
        weight: torch.Tensor,
        activation_distance: torch.Tensor,
        env_query_idx: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        sum_distance: bool = False,
        sphere_collision_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute collision distance using raw sphere tensor.

        Args:
            query_spheres: Query spheres [batch, horizon, num_spheres, 4].
            collision_buffer: Pre-allocated buffer for collision queries.
            weight: Collision cost weight.
            activation_distance: Distance outside obstacles to start computing cost.
            env_query_idx: Environment index for each batch.
            return_loss: True if result will be scaled before backward pass.
            sum_distance: Sum collision costs across robot spheres.

        Returns:
            Collision cost tensor with shape ``[batch, horizon, 1]`` when
            ``sum_distance`` is True, otherwise
            ``[batch, horizon, num_spheres]``.
        """
        return self.checker.get_sphere_distance(
            scene=self.data,
            sphere_collision_mask=sphere_collision_mask,
            query_sphere=query_spheres,
            collision_buffer=collision_buffer,
            weight=weight,
            activation_distance=activation_distance,
            env_query_idx=env_query_idx,
            return_loss=return_loss,
            sum_distance=sum_distance,
        )

    def get_swept_sphere_distance_raw(
        self,
        query_spheres: torch.Tensor,
        collision_buffer: CollisionBuffer,
        weight: torch.Tensor,
        activation_distance: torch.Tensor,
        trajectory_dt: torch.Tensor,
        enable_speed_metric: bool = False,
        env_query_idx: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        sum_distance: bool = False,
        sphere_collision_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute swept collision distance using raw sphere tensor.

        Args:
            query_spheres: Query spheres [batch, horizon, num_spheres, 4].
            collision_buffer: Pre-allocated buffer for collision queries.
            weight: Collision cost weight.
            activation_distance: Distance outside obstacles to start computing cost.
            trajectory_dt: Time delta between trajectory steps.
            enable_speed_metric: Scale collision cost by sphere speed.
            env_query_idx: Environment index for each batch.
            return_loss: True if result will be scaled before backward pass.
            sum_distance: Sum collision costs across robot spheres.

        Returns:
            Collision cost tensor with shape ``[batch, horizon, 1]`` when
            ``sum_distance`` is True, otherwise
            ``[batch, horizon, num_spheres]``.
        """
        return self.checker.get_swept_sphere_distance(
            scene=self.data,
            sphere_collision_mask=sphere_collision_mask,
            query_sphere=query_spheres,
            collision_buffer=collision_buffer,
            weight=weight,
            activation_distance=activation_distance,
            trajectory_dt=trajectory_dt,
            enable_speed_metric=enable_speed_metric,
            env_query_idx=env_query_idx,
            return_loss=return_loss,
            sum_distance=sum_distance,
        )

    # -------------------------------------------------------------------------
    # Obstacle Management
    # -------------------------------------------------------------------------

    def load_collision_model(self, scene_model: SceneCfg, env_idx: int = 0) -> None:
        """Load scene obstacles for collision checking.

        Args:
            scene_model: Scene configuration with obstacles.
            env_idx: Environment index to load into.
        """
        self.data.load_from_scene_cfg(scene_model, env_idx)

    def update_obstacle_pose(
        self,
        name: str,
        w_obj_pose: Pose,
        env_idx: int = 0,
    ) -> None:
        """Update pose of an obstacle.

        Args:
            name: Name of the obstacle.
            w_obj_pose: New pose in world frame.
            env_idx: Environment index.
        """
        self.data.update_obstacle_pose(name, w_obj_pose, env_idx)

    def enable_obstacle(self, name: str, enable: bool = True, env_idx: int = 0):
        """Enable or disable an obstacle.

        Args:
            name: Name of the obstacle.
            enable: Whether to enable or disable.
            env_idx: Environment index.
        """
        self.data.enable_obstacle(name, enable, env_idx)

    def get_obstacle_names(self, env_idx: int = 0) -> List[str]:
        """Get names of all obstacles in an environment.

        Args:
            env_idx: Environment index.

        Returns:
            List of obstacle names.
        """
        return self.data.get_obstacle_names(env_idx)

    def check_obstacle_exists(self, name: str, env_idx: int = 0) -> bool:
        """Check if an obstacle exists.

        Args:
            name: Name of the obstacle.
            env_idx: Environment index.

        Returns:
            True if obstacle exists.
        """
        return self.data.check_obstacle_exists(name, env_idx)

    def clear_cache(self, env_idx: Optional[int] = None):
        """Clear all obstacles.

        Args:
            env_idx: If provided, clear only this environment.
                    If None, clear all environments.
        """
        self.data.clear(env_idx)

    def get_num_scene_collision_checkers(self) -> int:
        """Get the number of active collision types.

        Returns:
            Count of active collision types.
        """
        return sum(1 for v in self.collision_types.values() if v)

    # -------------------------------------------------------------------------
    # Voxel Access
    # -------------------------------------------------------------------------

    def _voxel_name(self, env_idx: int, name: str | None) -> str | None:
        """Resolve a single grid without silently choosing among multiple layers."""
        if not 0 <= env_idx < self.num_envs:
            log_and_raise("Voxel environment index is out of range")
        voxels = self.data.voxels
        if voxels is None:
            return None
        names = voxels.names[env_idx]
        if not names or names[0] is None:
            return None
        if name is not None:
            return name
        if len(names) > 1 and names[1] is not None:
            log_and_raise("Specify a voxel grid name when multiple grids are loaded")
        return names[0]

    def update_voxel_data(
        self,
        voxel_coords: torch.Tensor,
        features: torch.Tensor,
        env_idx: int = 0,
        *,
        name: str | None = None,
    ) -> None:
        """Update selected ESDF values in an existing voxel grid.

        Args:
            voxel_coords: Unique zero-based grid-local integer xyz indices [N, 3].
            features: ESDF values [N] or [N, 1], cast to the grid's storage dtype.
            env_idx: Environment index.
            name: Required when the environment contains multiple grids.
        """
        name = self._voxel_name(env_idx, name)
        if name is None:
            log_and_raise(f"No voxel grid loaded in environment {env_idx}")
        self.data.voxels.update_features_at(name, voxel_coords, features, env_idx)

    def get_voxel_grid(self, env_idx: int = 0, *, name: str | None = None) -> Optional[Cuboid]:
        """Get the oriented world bounds of a loaded voxel grid.

        Args:
            env_idx: Environment index.
            name: Required when the environment contains multiple grids.

        Returns:
            Cuboid representing voxel grid bounds, or None if no voxels.
        """
        name = self._voxel_name(env_idx, name)
        if name is None:
            return None
        grid = self.data.voxels.get_voxel_grid(name, env_idx)
        return Cuboid(name=grid.name, pose=grid.pose, dims=grid.dims, device_cfg=self.device_cfg)


def create_scene_collision(config: SceneCollisionCfg) -> SceneCollision:
    """Factory function to create SceneCollision.

    Args:
        config: Scene collision configuration.

    Returns:
        Configured SceneCollision instance.
    """
    return SceneCollision.from_config(config)
