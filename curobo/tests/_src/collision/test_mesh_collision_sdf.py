# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Regression tests for mesh obstacle SDF collision queries."""

# Third Party
import pytest
import torch

# CuRobo
from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo._src.geom.types import Cuboid, Mesh, SceneCfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_small_mesh_collision_cost_matches_cuboid(cuda_device_cfg):
    """Small mesh collision costs must match the same geometry as an analytic cuboid."""
    cube_edge = 0.05
    pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    sphere_radius = 0.05
    query_distances_m = [0.08, 0.10, 0.50, 1.00]

    def make_checker(scene_cfg: SceneCfg) -> SceneCollision:
        cfg = SceneCollisionCfg(
            device_cfg=cuda_device_cfg,
            scene_model=scene_cfg,
            cache={"cuboid": 4, "mesh": 4},
        )
        return SceneCollision.from_config(cfg)

    def collision_cost(checker: SceneCollision) -> torch.Tensor:
        spheres = torch.tensor(
            [[[[d, 0.0, 0.0, sphere_radius] for d in query_distances_m]]],
            device=cuda_device_cfg.device,
            dtype=torch.float32,
        )
        buf = CollisionBuffer.from_shape(spheres.shape, cuda_device_cfg)
        return checker.get_sphere_distance_raw(
            query_spheres=spheres,
            collision_buffer=buf,
            weight=torch.tensor([1.0], device=cuda_device_cfg.device),
            activation_distance=torch.tensor([0.01], device=cuda_device_cfg.device),
        )

    cuboid = Cuboid(name="box", dims=[cube_edge, cube_edge, cube_edge], pose=pose)
    trimesh_box = cuboid.get_trimesh_mesh()
    mesh = Mesh(
        name="box",
        vertices=trimesh_box.vertices.tolist(),
        faces=trimesh_box.faces.reshape(-1).tolist(),
        pose=pose,
    )

    cuboid_cost = collision_cost(make_checker(SceneCfg(cuboid=[cuboid])))
    mesh_cost = collision_cost(make_checker(SceneCfg(mesh=[mesh])))

    assert torch.allclose(mesh_cost, cuboid_cost)
    assert mesh_cost.flatten()[0] > 0.0
    assert torch.all(mesh_cost.flatten()[1:] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_swept_mesh_collision_cost_matches_cuboid(cuda_device_cfg):
    """Swept mesh queries must match the equivalent analytic cuboid."""
    cube_edge = 0.05
    pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    cuboid = Cuboid(name="box", dims=[cube_edge, cube_edge, cube_edge], pose=pose)
    trimesh_box = cuboid.get_trimesh_mesh()
    mesh = Mesh(
        name="mesh_box",
        vertices=trimesh_box.vertices.tolist(),
        faces=trimesh_box.faces.reshape(-1).tolist(),
        pose=pose,
    )

    def swept_cost(scene_cfg: SceneCfg) -> torch.Tensor:
        checker = SceneCollision.from_config(
            SceneCollisionCfg(
                device_cfg=cuda_device_cfg,
                scene_model=scene_cfg,
                cache={"cuboid": 4, "mesh": 4},
            )
        )
        spheres = torch.tensor(
            [[[[-0.1, 0.0, 0.0, 0.02]], [[0.0, 0.0, 0.0, 0.02]], [[0.1, 0.0, 0.0, 0.02]]]],
            device=cuda_device_cfg.device,
            dtype=torch.float32,
        )
        buffer = CollisionBuffer.from_shape(spheres.shape, cuda_device_cfg)
        return checker.get_swept_sphere_distance_raw(
            query_spheres=spheres,
            collision_buffer=buffer,
            weight=torch.tensor([1.0], device=cuda_device_cfg.device),
            activation_distance=torch.tensor([0.01], device=cuda_device_cfg.device),
            trajectory_dt=torch.tensor([0.1], device=cuda_device_cfg.device),
        )

    cuboid_cost = swept_cost(SceneCfg(cuboid=[cuboid]))
    mesh_cost = swept_cost(SceneCfg(mesh=[mesh]))
    combined_cost = swept_cost(SceneCfg(cuboid=[cuboid], mesh=[mesh]))

    torch.testing.assert_close(mesh_cost, cuboid_cost, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(combined_cost, cuboid_cost + mesh_cost, rtol=1e-5, atol=1e-6)
    assert torch.any(mesh_cost > 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case, spheres, swept",
    [
        ("discrete_outside", [[[[0.555, 0.0, 0.0, 0.05]]]], False),
        ("discrete_inside", [[[[0.450, 0.0, 0.0, 0.05]]]], False),
        ("swept_outside", [[[[0.555, -0.05, 0.0, 0.05]], [[0.555, 0.05, 0.0, 0.05]]]], True),
    ],
)
def test_mesh_collision_gradient_matches_cuboid(cuda_device_cfg, case, spheres, swept):
    """Mesh collision gradients must match the analytic cuboid inside and outside the surface.

    Spheres outside the box but within radius + activation distance must be pushed away from
    the obstacle, not into it.
    """
    pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    cuboid = Cuboid(name="box", dims=[1.0, 1.0, 1.0], pose=pose)
    trimesh_box = cuboid.get_trimesh_mesh()
    mesh = Mesh(
        name="box",
        vertices=trimesh_box.vertices.tolist(),
        faces=trimesh_box.faces.reshape(-1).tolist(),
        pose=pose,
    )

    def cost_and_grad(scene_cfg: SceneCfg) -> tuple[torch.Tensor, torch.Tensor]:
        checker = SceneCollision.from_config(
            SceneCollisionCfg(
                device_cfg=cuda_device_cfg,
                scene_model=scene_cfg,
                cache={"cuboid": 4, "mesh": 4},
            )
        )
        query = torch.tensor(
            spheres, device=cuda_device_cfg.device, dtype=torch.float32
        ).requires_grad_(True)
        kwargs = dict(
            query_spheres=query,
            collision_buffer=CollisionBuffer.from_shape(query.shape, cuda_device_cfg),
            weight=torch.tensor([1.0], device=cuda_device_cfg.device),
            activation_distance=torch.tensor([0.01], device=cuda_device_cfg.device),
            return_loss=True,
        )
        if swept:
            cost = checker.get_swept_sphere_distance_raw(
                trajectory_dt=torch.tensor([0.1], device=cuda_device_cfg.device), **kwargs
            )
        else:
            cost = checker.get_sphere_distance_raw(**kwargs)
        cost.sum().backward()
        return cost.detach(), query.grad[..., :3]

    cuboid_cost, cuboid_grad = cost_and_grad(SceneCfg(cuboid=[cuboid]))
    mesh_cost, mesh_grad = cost_and_grad(SceneCfg(mesh=[mesh]))

    assert torch.any(cuboid_cost > 0.0)
    torch.testing.assert_close(mesh_cost, cuboid_cost, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mesh_grad, cuboid_grad, rtol=1e-4, atol=1e-5)
    # Box occupies x <= 0.5, so increasing x moves every query sphere out of collision.
    assert mesh_grad[..., 0].sum() < 0.0
