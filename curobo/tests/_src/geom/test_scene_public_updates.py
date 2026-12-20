# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public scene updates preserve obstacle storage and captured collision queries."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

import pytest
import torch

from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo._src.util.warp import init_warp
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import (
    Capsule,
    Cuboid,
    Cylinder,
    Mesh,
    Obstacle,
    Scene,
    SceneData,
    Sphere,
    VoxelGrid,
)
from curobo.types import DeviceCfg, Pose


def make_obstacle(kind: str, name: str) -> Obstacle:
    """Construct public scene objects without allocating GPU data."""
    common = dict(name=name, pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    if kind == "sphere":
        return Sphere(**common, radius=0.2)
    if kind == "cuboid":
        return Cuboid(**common, dims=[0.4, 0.4, 0.4])
    if kind == "capsule":
        return Capsule(**common, radius=0.2, base=[0.0, 0.0, -0.2], tip=[0.0, 0.0, 0.2])
    if kind == "cylinder":
        return Cylinder(**common, radius=0.2, height=0.4)
    if kind == "mesh":
        return Mesh(
            **common,
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces=[[0, 1, 2]],
        )
    return VoxelGrid(**common, dims=[0.8, 0.8, 0.8], voxel_size=0.1)


@pytest.mark.parametrize("kind", ["sphere", "cuboid", "capsule", "cylinder", "mesh", "voxel"])
def test_public_scene_removal_updates_typed_list(kind: str) -> None:
    """Removing a public scene object must also remove it from reload inputs."""
    removed = make_obstacle(kind, "removed")
    kept = make_obstacle(kind, "kept")
    scene = Scene(**{kind: [removed, kept]})
    typed_list = getattr(scene, kind)
    scene.remove_obstacle("removed")
    assert scene.get_obstacle("removed") is None
    assert [item.name for item in typed_list] == ["kept"]
    assert [item.name for item in scene.objects] == ["kept"]
    scene.remove_obstacle("missing")
    assert scene.get_obstacle("kept") is kept
    scene.remove_obstacle("kept")
    assert not scene.objects
    assert not typed_list


def test_public_scene_removal_preserves_aliased_list() -> None:
    """An explicitly shared objects/type list must be updated exactly once."""
    obstacles = [make_obstacle("cuboid", "removed"), make_obstacle("cuboid", "kept")]
    scene = Scene(cuboid=obstacles, objects=obstacles)
    scene.remove_obstacle("removed")
    assert [item.name for item in scene.cuboid] == ["kept"]
    assert scene.objects is obstacles


def test_public_scene_data_reload_retains_multiple_voxel_grids(
    cuda_device_cfg: DeviceCfg,
) -> None:
    """Reloading a scene must retain every configured voxel layer."""
    data = SceneData.create_cache(
        num_envs=1,
        device_cfg=cuda_device_cfg,
        voxel_cache={"layers": 2, "dims": [0.8, 0.8, 0.8], "voxel_size": 0.1},
    )
    grids = [
        VoxelGrid(
            name=name,
            pose=[x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dims=[0.8, 0.8, 0.8],
            voxel_size=0.1,
            feature_tensor=torch.full(
                (512, 1), 0.05, device=cuda_device_cfg.device, dtype=torch.float16
            ),
        )
        for name, x in (("first", 0.0), ("second", 1.0))
    ]
    data.load_from_scene_cfg(Scene(voxel=grids))
    assert data.get_obstacle_names() == ["first", "second"]
    assert data.voxels.get_active_count() == 2
    data.load_from_scene_cfg(Scene(voxel=grids[:1]))
    assert data.get_obstacle_names() == ["first"]
    assert data.voxels.get_active_count() == 1


@pytest.fixture(scope="module")
def public_planner(cuda_device_cfg: DeviceCfg) -> Iterator[MotionPlanner]:
    """Build the public planner with fixed-capacity world storage and CUDA graphs."""
    init_warp(quiet=True, device_cfg=cuda_device_cfg)
    config = MotionPlannerCfg.create(
        robot="franka.yml",
        device_cfg=cuda_device_cfg,
        collision_cache={"cuboid": 41},
        num_ik_seeds=2,
        num_trajopt_seeds=2,
        max_goalset=1,
        use_cuda_graph=True,
    )
    with MotionPlanner(config) as planner:
        yield planner


@pytest.mark.parametrize("swept", [False, True])
def test_public_planner_world_updates_replay(
    public_planner: MotionPlanner,
    cuda_device_cfg: DeviceCfg,
    swept: bool,
) -> None:
    """Public world updates must remain visible to a previously captured query."""
    planner = public_planner
    planner.clear_scene_cache()
    collision = planner.scene_collision_checker
    data = collision.data
    assert isinstance(data, SceneData)
    query = torch.tensor(
        [
            [0.25, 0.03, 0.01, 0.1],
            [1.25, 0.03, 0.01, 0.1],
            [2.25, 0.03, 0.01, 0.1],
            [3.25, 0.03, 0.01, 0.1],
        ],
        **cuda_device_cfg.as_torch_dict(),
    ).repeat(1, 3, 1, 1)
    buffer = CollisionBuffer.from_shape(query.shape, cuda_device_cfg)
    arguments = dict(
        query_spheres=query,
        collision_buffer=buffer,
        weight=torch.ones(1, device=query.device),
        activation_distance=torch.zeros(1, device=query.device),
    )
    if swept:
        arguments["trajectory_dt"] = torch.full((1,), 0.1, device=query.device)
    query_fn = (
        collision.get_swept_sphere_distance_raw if swept else collision.get_sphere_distance_raw
    )
    for _ in range(2):
        query_fn(**arguments)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cost = query_fn(**arguments)

    def check(expected: list[bool], count: int) -> None:
        """Check actual collision output and loaded count after graph replay."""
        graph.replay()
        actual = cost > 0
        target = torch.tensor(expected, device=query.device).repeat(1, 3, 1)
        torch.testing.assert_close(actual, target)
        assert data.cuboids.get_active_count() == count

    def box(name: str, x: float) -> Cuboid:
        """Create separated obstacles addressed by stable public names."""
        return Cuboid(name=name, pose=[x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dims=[0.4, 0.4, 0.4])

    check([False, False, False, False], 0)
    planner.update_world(Scene(cuboid=[box("a", 0.0), box("b", 1.0), box("c", 2.0)]))
    check([True, True, True, False], 3)
    data.enable_obstacle("b", False)
    check([True, False, True, False], 3)
    data.add_obstacle(box("d", 3.0))
    check([True, False, True, True], 4)
    data.update_obstacle_pose(
        "c", Pose.from_list([8.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], cuda_device_cfg)
    )
    check([True, False, False, True], 4)
    data.enable_obstacle("b", True)
    check([True, True, False, True], 4)
    replacement = Scene(cuboid=[box("d", 3.0), box("c", 2.0), box("b", 1.0), box("a", 0.0)])
    replacement.remove_obstacle("b")
    planner.update_world(replacement)
    assert data.get_obstacle_names() == ["d", "c", "a"]
    check([True, False, True, True], 3)
    planner.update_world(Scene(cuboid=[box("b", 1.0)]))
    check([False, True, False, False], 1)
    planner.clear_scene_cache()
    check([False, False, False, False], 0)
    data.add_obstacle(box("new", 3.0))
    check([False, False, False, True], 1)


@pytest.mark.parametrize("swept", [False, True])
def test_public_scene_data_environment_reloads(
    cuda_device_cfg: DeviceCfg,
    swept: bool,
) -> None:
    """Per-environment replacement must update only its own captured prefix."""
    init_warp(quiet=True, device_cfg=cuda_device_cfg)
    boxes = [
        Cuboid(name=name, pose=[x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dims=[0.4, 0.4, 0.4])
        for name, x in (("a", 0.0), ("b", 1.0), ("c", 2.0))
    ]
    collision = SceneCollision.from_config(
        SceneCollisionCfg(
            device_cfg=cuda_device_cfg,
            scene_model=[Scene(cuboid=boxes[:1]), Scene(cuboid=boxes[1:])],
            cache={"cuboid": 41},
        )
    )
    data = collision.data
    query = torch.tensor(
        [[0.25, 0.03, 0.01, 0.1], [1.25, 0.03, 0.01, 0.1], [2.25, 0.03, 0.01, 0.1]],
        **cuda_device_cfg.as_torch_dict(),
    ).repeat(2, 3, 1, 1)
    arguments = dict(
        query_spheres=query,
        collision_buffer=CollisionBuffer.from_shape(query.shape, cuda_device_cfg),
        weight=torch.ones(1, device=query.device),
        activation_distance=torch.zeros(1, device=query.device),
        env_query_idx=torch.tensor([1, 0], device=query.device, dtype=torch.int32),
    )
    if swept:
        arguments["trajectory_dt"] = torch.full((2,), 0.1, device=query.device)
    query_fn = (
        collision.get_swept_sphere_distance_raw if swept else collision.get_sphere_distance_raw
    )
    for _ in range(2):
        query_fn(**arguments)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cost = query_fn(**arguments)

    def check(expected: list[list[bool]], counts: list[int]) -> None:
        """Compare per-query collisions and loaded counts after replay."""
        graph.replay()
        target = torch.tensor(expected, device=query.device).unsqueeze(1).repeat(1, 3, 1)
        torch.testing.assert_close(cost > 0, target)
        assert [len(data.get_obstacle_names(env_idx=i)) for i in range(2)] == counts

    check([[False, True, True], [True, False, False]], [1, 2])
    data.load_from_scene_cfg(Scene(cuboid=boxes[2:]), env_idx=1)
    check([[False, False, True], [True, False, False]], [1, 1])
    data.enable_obstacle("a", False, env_idx=0)
    check([[False, False, True], [False, False, False]], [1, 1])
    data.clear(env_idx=1)
    check([[False, False, False], [False, False, False]], [1, 0])
    data.add_obstacle(boxes[1], env_idx=1)
    check([[False, True, False], [False, False, False]], [1, 1])


def make_voxel(name: str, x: float, device: DeviceCfg) -> VoxelGrid:
    """Create a constant ESDF grid for append and graph-replay tests."""
    return VoxelGrid(
        name=name,
        pose=[x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        dims=[0.8, 0.8, 0.8],
        voxel_size=0.1,
        feature_tensor=torch.full((512, 1), 0.05, device=device.device),
    )


@pytest.mark.parametrize("source", ["empty", "single", "batch"])
def test_mixed_scene_storage(source: str, cuda_device_cfg: DeviceCfg) -> None:
    """All constructors retain type order, reserved slots and environment isolation."""
    init_warp(quiet=True, device_cfg=cuda_device_cfg)
    kinds = ["cuboid", "capsule", "cylinder", "mesh", "voxel"]
    scene = Scene(
        cuboid=[make_obstacle("cuboid", "box")],
        capsule=[make_obstacle("capsule", "cap")],
        cylinder=[make_obstacle("cylinder", "cyl")],
        mesh=[make_obstacle("mesh", "triangle")],
        voxel=[make_voxel("grid", 0.0, cuda_device_cfg)],
    )
    options = dict(cuboid_cache=3, mesh_cache=4, mesh_max_dist=0.35)
    if source == "empty":
        data = SceneData.create_cache(
            2,
            cuda_device_cfg,
            capsule_cache=1,
            cylinder_cache=1,
            voxel_cache={"layers": 1, "dims": [0.8] * 3, "voxel_size": 0.1},
            **options,
        )
        for obstacle in scene:
            assert data.add_obstacle(obstacle, env_idx=1) == 0
    elif source == "single":
        data = SceneData.from_scene_cfg(scene, cuda_device_cfg, num_envs=2, env_idx=1, **options)
    else:
        data = SceneData.from_batch_scene_cfg([Scene(), scene], cuda_device_cfg, **options)

    assert data.get_active_types() == dict.fromkeys(kinds, True)
    assert [storage.max_n for storage in data.get_valid_data()] == [3, 1, 1, 4, 1]
    assert data.get_obstacle_names(0) == []
    assert data.get_obstacle_names(1) == ["box", "cap", "cyl", "triangle", "grid"]
    assert data.to_warp().meshes.max_dist == pytest.approx(0.35)
    assert data.to_warp(mesh_max_dist=0.6).meshes.max_dist == pytest.approx(0.6)
    addresses = [storage.enable.data_ptr() for storage in data.get_valid_data()]
    data.load_from_scene_cfg(scene, env_idx=0)
    data.clear(env_idx=1)
    assert data.get_obstacle_names(0) == ["box", "cap", "cyl", "triangle", "grid"]
    assert data.get_obstacle_names(1) == []
    assert [storage.enable.data_ptr() for storage in data.get_valid_data()] == addresses


@pytest.mark.parametrize(
    "cache, expected",
    [({"obb": 3}, 3), ({"primitive": 4, "obb": 3}, 4), ({"cuboid": 5, "primitive": 4}, 5)],
)
def test_scene_cache_aliases_and_batch_sizes(
    cache: dict[str, int], expected: int, cuda_device_cfg: DeviceCfg
) -> None:
    """Explicit capacities override aliases while other types use the busiest environment."""
    scenes = [
        Scene(capsule=[make_obstacle("capsule", "a")]),
        Scene(capsule=[make_obstacle("capsule", "b"), make_obstacle("capsule", "c")]),
    ]
    collision = SceneCollision.from_config(
        SceneCollisionCfg(device_cfg=cuda_device_cfg, scene_model=scenes, cache=cache)
    )
    assert collision.data.cuboids.max_n == expected
    assert collision.data.capsules.max_n == 2
    assert collision.get_num_scene_collision_checkers() == 2
    assert collision.collision_types == collision.data.get_active_types()
    assert collision.get_obstacle_names(1) == ["b", "c"]


def test_scene_reload_preserves_shared_voxel_features(cuda_device_cfg: DeviceCfg) -> None:
    """Reloading the same grid must not clear the feature tensor shared with the caller."""
    grid = make_voxel("grid", 0.0, cuda_device_cfg)
    scene = Scene(voxel=[grid])
    data = SceneData.from_scene_cfg(scene, cuda_device_cfg)
    expected = grid.feature_tensor.clone()
    data.load_from_scene_cfg(scene)
    assert data.voxels.features.data_ptr() == grid.feature_tensor.data_ptr()
    torch.testing.assert_close(grid.feature_tensor, expected)


def test_voxel_reload_from_larger_cache(cuda_device_cfg: DeviceCfg) -> None:
    """A retrieved grid must reload with its original bounds, pose and active features."""
    data = SceneData.create_cache(
        2, cuda_device_cfg, voxel_cache={"layers": 1, "dims": [0.8] * 3, "voxel_size": 0.1}
    )
    grid = make_voxel("grid", 0.5, cuda_device_cfg)
    grid.dims = [0.2, 0.3, 0.4]
    grid.feature_tensor = grid.feature_tensor[:24].half()
    data.load_from_scene_cfg(Scene(voxel=[grid]), env_idx=1)
    retrieved = data.voxels.get_voxel_grid("grid", env_idx=1)
    assert retrieved.dims == pytest.approx(grid.dims)
    assert retrieved.pose == pytest.approx(grid.pose)
    assert retrieved.voxel_size == pytest.approx(grid.voxel_size)
    torch.testing.assert_close(retrieved.feature_tensor, grid.feature_tensor)
    data.load_from_scene_cfg(Scene(voxel=[retrieved]), env_idx=0)
    torch.testing.assert_close(data.voxels.features[0], data.voxels.features[1])


@pytest.mark.parametrize("operation", ["scene", "batch", "update"])
@pytest.mark.parametrize(
    "failure", ["capacity", "shape", "missing", "short_pose", "nonfinite_pose", "zero_quat"]
)
def test_invalid_voxel_reload_preserves_all_storage(
    operation: str, failure: str, cuda_device_cfg: DeviceCfg
) -> None:
    """Rejected grids leave features, earlier grids, primitives and metadata untouched."""
    old = Scene(
        cuboid=[make_obstacle("cuboid", "old_box")],
        voxel=[make_voxel("old_grid", 0.0, cuda_device_cfg)],
    )
    collision = SceneCollision.from_config(
        SceneCollisionCfg(
            device_cfg=cuda_device_cfg,
            cache={"cuboid": 1, "voxel": {"layers": 2, "dims": [0.8] * 3, "voxel_size": 0.1}},
        )
    )
    collision.load_collision_model(old)
    data = collision.data
    data.set_obstacle_layers("old_grid", 8)
    before = {
        (i, name): tensor.clone()
        for i, storage in enumerate(data.get_valid_data())
        for name, tensor in vars(storage).items()
        if isinstance(tensor, torch.Tensor)
    }
    bad = make_voxel("bad", 2.0, cuda_device_cfg)
    if failure == "capacity":
        bad.dims = [1.0] * 3
        bad.feature_tensor = torch.ones((1000, 1), device=cuda_device_cfg.device)
    elif failure == "shape":
        bad.feature_tensor = bad.feature_tensor[:-1]
    elif failure == "missing":
        bad.feature_tensor = None
    elif failure == "short_pose":
        bad.pose = bad.pose[:-1]
    elif failure == "nonfinite_pose":
        bad.pose[0] = float("nan")
    else:
        bad.pose[3:] = [0.0] * 4
    new_grid = make_voxel("new_grid", 1.0, cuda_device_cfg)
    new_grid.feature_tensor.fill_(0.25)
    replacement = Scene(
        cuboid=[make_obstacle("cuboid", "new_box")],
        voxel=[new_grid, bad],
    )
    with pytest.raises(ValueError, match="(?i)feature|pose"):
        if operation == "scene":
            collision.load_collision_model(replacement)
        elif operation == "batch":
            data.voxels.load_batch(replacement.voxel, env_idx=0)
        else:
            data.voxels.update_data(bad, name="old_grid")
    assert collision.scene_model is data.scene_model is old
    assert data.get_obstacle_names() == ["old_box", "old_grid"]
    for (i, name), expected in before.items():
        torch.testing.assert_close(getattr(data.get_valid_data()[i], name), expected)
    replacement = Scene(voxel=[make_voxel("retry", 1.0, cuda_device_cfg)])
    collision.load_collision_model(replacement)
    assert data.get_obstacle_names() == ["retry"]


@pytest.mark.parametrize("kind", ["cuboid", "capsule", "cylinder", "mesh", "voxel"])
def test_pose_update_isolates_shared_scene(kind: str, cuda_device_cfg: DeviceCfg) -> None:
    """The moved pose must be visible through both CPU lookups for only its environment."""
    init_warp(quiet=True, device_cfg=cuda_device_cfg)
    obj = (
        make_voxel("item", 0.0, cuda_device_cfg)
        if kind == "voxel"
        else make_obstacle(kind, "item")
    )
    scene = Scene(**{kind: [obj]})
    collision = SceneCollision.from_config(
        SceneCollisionCfg(device_cfg=cuda_device_cfg, scene_model=[scene, scene])
    )
    target = [0.5, -0.25, 0.3, 0.8, 0.0, 0.0, 0.6]
    pose = Pose.from_list(target, cuda_device_cfg)
    collision.update_obstacle_pose("item", pose, env_idx=1)
    original, updated = collision.scene_model
    assert original is scene
    assert original.get_obstacle("item").pose[0] == 0.0
    moved = updated.get_obstacle("item")
    assert moved is getattr(updated, kind)[0]
    assert moved.pose == pytest.approx(target)
    storage = collision.data.get_valid_data()[0]
    torch.testing.assert_close(storage.inv_pose[1, 0, :7], pose.inverse().get_pose_vector()[0])
    pose.position.zero_()
    assert moved.pose == pytest.approx(target)


def test_voxel_helpers_select_active_grid(cuda_device_cfg: DeviceCfg) -> None:
    """Use grid-local x, y, z indices and preserve other environments, layers and padding."""
    collision = SceneCollision.from_config(
        SceneCollisionCfg(
            device_cfg=cuda_device_cfg,
            num_envs=2,
            cache={"voxel": {"layers": 2, "dims": [0.8] * 3, "voxel_size": 0.1}},
        )
    )
    assert collision.get_voxel_grid() is None
    grid = make_voxel("small", 0.5, cuda_device_cfg)
    grid.pose[3:] = [0.8, 0.0, 0.0, 0.6]
    grid.dims = [0.2, 0.3, 0.4]
    grid.feature_tensor = grid.feature_tensor[:24]
    collision.load_collision_model(Scene(voxel=[grid]), env_idx=0)
    collision.load_collision_model(
        Scene(voxel=[make_voxel("other", 0.0, cuda_device_cfg), grid]), env_idx=1
    )
    bounds = collision.get_voxel_grid()
    assert bounds.pose == pytest.approx(grid.pose)
    assert bounds.dims == pytest.approx(grid.dims)
    assert collision.get_voxel_grid(1, name="small").pose == pytest.approx(grid.pose)
    coords = torch.tensor([[0, 1, 2], [1, 2, 3]], device=cuda_device_cfg.device, dtype=torch.int32)
    values = torch.tensor([0.25, -0.5], device=cuda_device_cfg.device, dtype=torch.float16)
    features = collision.data.voxels.features
    expected = features.clone()
    expected[0, 0, [6, 23], 0] = values
    collision.update_voxel_data(coords, values)
    torch.testing.assert_close(features, expected)
    expected[1, 1, [6, 23], 0] = values
    collision.update_voxel_data(coords, values, 1, name="small")
    torch.testing.assert_close(features, expected)
    with pytest.raises(ValueError, match="name"):
        collision.update_voxel_data(coords, values, 1)
    with pytest.raises(ValueError, match="name"):
        collision.get_voxel_grid(1)
    with pytest.raises(ValueError, match="environment"):
        collision.get_voxel_grid(-1)
    with pytest.raises(ValueError, match="small"):
        collision.update_voxel_data(coords, values, name="not_small")
    with pytest.raises(ValueError, match="feature"):
        collision.update_voxel_data(coords, values[:1])
    with pytest.raises(ValueError, match="integer"):
        collision.update_voxel_data(coords.float(), values)
    with pytest.raises(ValueError, match="outside"):
        collision.update_voxel_data(coords + 1, values)
    torch.testing.assert_close(features, expected)


@pytest.mark.parametrize(
    "indices", [[[0, 0, 0], [-1, 0, 0]], [[0, 8, 0]], [[0, 0, 8]], [[0, 0]], [[1, 2, 3]] * 2]
)
def test_sparse_voxel_update_rejects_bad_indices(
    indices: list[list[int]], cuda_device_cfg: DeviceCfg
) -> None:
    """Validate every index before modifying even a shared feature tensor."""
    grid = make_voxel("grid", 0.0, cuda_device_cfg)
    collision = SceneCollision.from_config(
        SceneCollisionCfg(device_cfg=cuda_device_cfg, scene_model=Scene(voxel=[grid]))
    )
    expected = grid.feature_tensor.clone()
    coords = torch.tensor(indices, device=cuda_device_cfg.device)
    values = torch.zeros(len(indices), device=cuda_device_cfg.device)
    with pytest.raises(ValueError, match="(?i)voxel"):
        collision.update_voxel_data(coords, values)
    torch.testing.assert_close(grid.feature_tensor, expected)


@pytest.mark.parametrize("source", ["batch", "empty", "single"])
def test_environment_reload_preserves_scene_references(
    source: str, cuda_device_cfg: DeviceCfg
) -> None:
    """The CPU scene list follows per-environment GPU updates without mutating input lists."""
    first = Scene(cuboid=[make_obstacle("cuboid", "first")])
    second = Scene(cuboid=[make_obstacle("cuboid", "second")])
    original = [first, second]
    initial = {"batch": original, "empty": None, "single": first}[source]
    collision = SceneCollision.from_config(
        SceneCollisionCfg(
            device_cfg=cuda_device_cfg, scene_model=initial, num_envs=2, cache={"cuboid": 1}
        )
    )
    updated = Scene(cuboid=[make_obstacle("cuboid", "updated")])
    collision.load_collision_model(updated, env_idx=1)
    refs = collision.scene_model
    assert isinstance(refs, list) and len(refs) == 2
    assert refs is collision.data.scene_model
    assert refs[1] is updated
    assert original[1] is second
    if source == "empty":
        assert len(refs[0]) == 0
    else:
        assert refs[0] is first
    for i, scene in enumerate(refs):
        assert collision.get_obstacle_names(i) == [obj.name for obj in scene]
    previous = refs[0]
    collision.data.load_from_scene_cfg(second, env_idx=0, store_reference=False)
    assert collision.scene_model[0] is previous
    collision.data.load_from_scene_cfg(second, env_idx=0)
    assert collision.scene_model[0] is second
    assert collision.scene_model[1] is updated


def test_nonzero_initial_scene_reference(cuda_device_cfg: DeviceCfg) -> None:
    """A single scene loaded into a nonzero environment must keep that association."""
    scene = Scene(cuboid=[make_obstacle("cuboid", "box")])
    data = SceneData.from_scene_cfg(scene, cuda_device_cfg, num_envs=2, env_idx=1)
    data.load_from_scene_cfg(Scene(), env_idx=0)
    assert data.scene_model[1] is scene
    assert data.get_obstacle_names(1) == ["box"]


@pytest.mark.parametrize("capacity", [None, 1])
def test_rejected_scene_reload_preserves_obstacles(
    capacity: int | None, cuda_device_cfg: DeviceCfg
) -> None:
    """A missing or undersized cache must be detected before clearing the current scene."""
    scene = Scene(cuboid=[make_obstacle("cuboid", "old")])
    data = SceneData.from_scene_cfg(scene, cuda_device_cfg, cylinder_cache=capacity)
    replacement = Scene(
        cuboid=[make_obstacle("cuboid", "new")],
        cylinder=[make_obstacle("cylinder", "a"), make_obstacle("cylinder", "b")],
    )
    with pytest.raises(ValueError, match="(?i)cylinder"):
        data.load_from_scene_cfg(replacement)
    assert data.scene_model is scene
    assert data.get_obstacle_names() == ["old"]


@pytest.mark.parametrize("kind", ["cuboid", "capsule", "cylinder"])
def test_scene_reload_rejects_duplicate_primitive_names(
    kind: str, cuda_device_cfg: DeviceCfg
) -> None:
    """Replacing a primitive batch must retain the name checks used by individual adds."""
    previous = Scene(**{kind: [make_obstacle(kind, "old")]})
    collision = SceneCollision.from_config(
        SceneCollisionCfg(device_cfg=cuda_device_cfg, scene_model=previous, cache={kind: 2})
    )
    duplicate = make_obstacle(kind, "duplicate")
    with pytest.raises(ValueError, match="duplicate"):
        collision.load_collision_model(Scene(**{kind: [duplicate, duplicate]}))
    assert collision.get_obstacle_names() == ["old"]
    assert collision.scene_model is previous


@pytest.mark.parametrize("swept", [False, True])
def test_public_voxel_append_replays(cuda_device_cfg: DeviceCfg, swept: bool) -> None:
    """Appending preserves disabled grids, layers, storage, and captured queries."""
    init_warp(quiet=True, device_cfg=cuda_device_cfg)
    collision = SceneCollision.from_config(
        SceneCollisionCfg(
            device_cfg=cuda_device_cfg,
            cache={"voxel": {"layers": 3, "dims": [0.8] * 3, "voxel_size": 0.1}},
        )
    )
    data = collision.data
    voxels = data.voxels
    fields = ("params", "dims", "inv_pose", "features", "enable", "obstacle_layers", "count")
    pointers = [getattr(voxels, field).data_ptr() for field in fields]
    query = torch.tensor(
        [[0.05, 0.03, 0.01, 0.1], [1.05, 0.03, 0.01, 0.1], [2.05, 0.03, 0.01, 0.1]],
        **cuda_device_cfg.as_torch_dict(),
    ).repeat(1, 3, 1, 1)
    arguments = dict(
        query_spheres=query,
        collision_buffer=CollisionBuffer.from_shape(query.shape, cuda_device_cfg),
        weight=torch.ones(1, device=query.device),
        activation_distance=torch.zeros(1, device=query.device),
    )
    if swept:
        arguments["trajectory_dt"] = torch.full((1,), 0.1, device=query.device)
    query_fn = (
        collision.get_swept_sphere_distance_raw if swept else collision.get_sphere_distance_raw
    )
    for _ in range(2):
        query_fn(**arguments)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cost = query_fn(**arguments)

    def check(expected: list[bool]) -> None:
        """Verify actual collisions on the original captured storage."""
        graph.replay()
        target = torch.tensor(expected, device=query.device).repeat(1, 3, 1)
        torch.testing.assert_close(cost > 0, target)
        assert [getattr(voxels, field).data_ptr() for field in fields] == pointers

    check([False, False, False])
    assert data.add_obstacle(make_voxel("first", 0.0, cuda_device_cfg)) == 0
    check([True, False, False])
    data.set_obstacle_layers("first", 5)
    data.enable_obstacle("first", False)
    first = [getattr(voxels, field)[:, :1].clone() for field in fields[:-1]]
    assert data.add_obstacle(make_voxel("second", 1.0, cuda_device_cfg)) == 1
    for field, original in zip(fields[:-1], first):
        torch.testing.assert_close(getattr(voxels, field)[:, :1], original)
    check([False, True, False])
    data.enable_obstacle("first", True)
    check([True, True, False])
    smaller = make_voxel("third", 2.0, cuda_device_cfg)
    smaller.dims = [0.4] * 3
    smaller.feature_tensor = torch.full((64, 2), 0.05, device=query.device)[:, :1]
    assert data.add_obstacle(smaller) == 2
    assert voxels.get_names() == ["first", "second", "third"]
    assert voxels.get_active_count() == 3
    assert voxels.obstacle_layers[0].tolist() == [5, 1, 1]
    torch.testing.assert_close(
        voxels.features[0, 2, :64], smaller.feature_tensor.to(torch.float16)
    )
    assert torch.count_nonzero(voxels.features[0, 2, 64:]) == 0
    check([True, True, True])
    axis = torch.arange(4, device=query.device)
    coords = torch.cartesian_prod(axis, axis, axis)
    collision.update_voxel_data(coords, torch.ones(64, device=query.device), name="third")
    check([True, True, False])
    data.clear()
    assert data.add_obstacle(make_voxel("replacement", 2.0, cuda_device_cfg)) == 0
    check([False, False, True])


@pytest.mark.parametrize(
    "failure",
    [
        "duplicate",
        "full",
        "oversized",
        "shape",
        "missing",
        "negative_env",
        "env",
        "dims",
        "size",
        "empty_shape",
    ],
)
def test_public_voxel_append_failure_preserves_scene(
    cuda_device_cfg: DeviceCfg, failure: str
) -> None:
    """Rejected voxel additions leave all environments and metadata unchanged."""
    data = SceneData.create_cache(
        num_envs=2,
        device_cfg=cuda_device_cfg,
        voxel_cache={"layers": 2, "dims": [0.8] * 3, "voxel_size": 0.1},
    )
    assert data.add_obstacle(make_voxel("first", 0.0, cuda_device_cfg), env_idx=1) == 0
    data.enable_obstacle("first", False, env_idx=1)
    data.set_obstacle_layers("first", 5, env_idx=1)
    candidate = make_voxel("new", 1.0, cuda_device_cfg)
    env_idx = 1
    if failure == "duplicate":
        candidate.name = "first"
    elif failure == "full":
        data.add_obstacle(make_voxel("second", 2.0, cuda_device_cfg), env_idx=1)
    elif failure == "oversized":
        candidate.dims = [1.0] * 3
        candidate.feature_tensor = torch.zeros((1000, 1), device=cuda_device_cfg.device)
    elif failure == "shape":
        candidate.feature_tensor = candidate.feature_tensor[:32]
    elif failure == "missing":
        candidate.feature_tensor = None
    elif failure == "dims":
        candidate.dims = [0.0, 0.8, 0.8]
    elif failure == "size":
        candidate.voxel_size = 0.0
    elif failure == "empty_shape":
        candidate.dims = [0.001] * 3
    elif failure == "negative_env":
        env_idx = -1
    elif failure == "env":
        env_idx = 2
    voxels = data.voxels
    fields = ("params", "dims", "inv_pose", "features", "enable", "obstacle_layers", "count")
    original = [getattr(voxels, field).clone() for field in fields]
    names = deepcopy(voxels.names)
    with pytest.raises(ValueError):
        data.add_obstacle(candidate, env_idx=env_idx)
    assert voxels.names == names
    for field, expected in zip(fields, original):
        torch.testing.assert_close(getattr(voxels, field), expected)
