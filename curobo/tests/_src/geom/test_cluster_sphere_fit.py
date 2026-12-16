# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Occupied-cell coverage, variable capacity and graph replay for sphere fitting."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import torch

from curobo.sphere_fit import ClusterSphereFitter, SphereFitType, fit_spheres_to_mesh


def cell_gaps(
    points: torch.Tensor, spheres: torch.Tensor, size: float, rotation: torch.Tensor
) -> torch.Tensor:
    """Independently check every cell corner against a single enclosing sphere."""
    offsets = torch.tensor(
        list(itertools.product([-0.5, 0.5], repeat=3)), device=points.device, dtype=torch.float32
    )
    corners = points[:, None] + size * (offsets @ rotation.T)[None]
    active = spheres[spheres[:, 3] >= 0]
    distances = torch.linalg.vector_norm(corners[:, :, None] - active[None, None, :, :3], dim=-1)
    return (distances - active[None, None, :, 3]).amax(dim=1).amin(dim=1)


@pytest.mark.parametrize("count", [1, 3, 17, 32, 33, 65, 129, 513])
def test_arbitrary_sphere_counts(count: int) -> None:
    """Counts need not match a warp, block, or power of two, including K > N."""
    generator = torch.Generator(device="cuda").manual_seed(31)
    points = torch.rand((151, 3), generator=generator, device="cuda") * 0.15
    fitter = ClusterSphereFitter(max_points=151, max_spheres=count)
    rotation = torch.tensor([[0.0, -1.0, 0.0], [0.8, 0.0, -0.6], [0.6, 0.0, 0.8]], device="cuda")
    result = fitter.fit(points, voxel_size=0.005, voxel_rotation=rotation)
    assert result.spheres.shape == (count, 4)
    assert result.status.item() == 0
    assert result.active_count.item() == min(count, len(points))
    assert torch.isfinite(result.spheres).all()
    assert cell_gaps(points, result.spheres, 0.005, rotation).max().item() <= 2.0e-7


def test_graph_replay_uses_current_input_and_clears_unused_slots() -> None:
    """A warmed fitter captures without allocations and does not retain old geometry."""
    points = torch.arange(120, device="cuda", dtype=torch.float32).reshape(40, 3) * 0.001
    fitter = ClusterSphereFitter(max_points=40, max_spheres=65)
    fitter.fit(points, voxel_size=0.005)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fitter.fit(points, voxel_size=0.005)
    graph.replay()
    first = result.spheres.clone()
    points.add_(torch.tensor([0.2, -0.3, 0.1], device="cuda"))
    graph.replay()
    assert result.status.item() == 0
    assert result.active_count.item() == 40
    assert cell_gaps(points, result.spheres, 0.005, torch.eye(3, device="cuda")).max() <= 2.0e-7
    assert not torch.equal(first, result.spheres)
    result = fitter.fit(points, voxel_size=0.005, num_spheres=3)
    assert result.spheres.shape == (3, 4)
    assert result.active_count.item() == 3
    assert torch.all(fitter.spheres[3:, 3] < 0)


def test_empty_duplicate_and_invalid_inputs() -> None:
    """Empty and duplicate clouds disable excess slots; invalid geometry fails closed."""
    fitter = ClusterSphereFitter(max_points=20, max_spheres=17)
    points = torch.zeros((20, 3), device="cuda")
    result = fitter.fit(points, voxel_size=0.005)
    assert result.status.item() == 0
    assert result.active_count.item() == 1
    result = fitter.fit(points[:0], voxel_size=0.005)
    assert result.status.item() == 0
    assert result.active_count.item() == 0
    assert torch.all(result.spheres[:, 3] < 0)
    points[4, 1] = float("nan")
    result = fitter.fit(points, voxel_size=0.005)
    assert result.status.item() != 0
    assert result.active_count.item() == 0
    assert torch.all(result.spheres[:, 3] < 0)
    points.zero_()
    points[0, 0] = 1.0e20
    result = fitter.fit(points, voxel_size=0.005)
    assert result.status.item() != 0
    assert result.active_count.item() == 0
    points.zero_()
    result = fitter.fit(points, voxel_size=0.005, voxel_rotation=torch.ones((3, 3), device="cuda"))
    assert result.status.item() != 0
    assert torch.all(result.spheres[:, 3] < 0)


def test_metadata_validation() -> None:
    """Invalid counts, buffer layouts and negative margins fail before launch."""
    for count in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            ClusterSphereFitter(max_points=20, max_spheres=count)
    fitter = ClusterSphereFitter(max_points=20, max_spheres=17)
    points = torch.zeros((20, 3), device="cuda")
    for count in (0, -1, 18, 1.5, True):
        with pytest.raises(ValueError):
            fitter.fit(points, voxel_size=0.005, num_spheres=count)
    for size in (0.0, -0.001, float("nan")):
        with pytest.raises(ValueError):
            fitter.fit(points, voxel_size=size)
    with pytest.raises(ValueError):
        fitter.fit(points, voxel_size=0.005, padding=-0.001)
    with pytest.raises(ValueError):
        fitter.fit(torch.zeros((21, 3), device="cuda"), voxel_size=0.005)
    with pytest.raises(ValueError):
        fitter.fit(torch.zeros((3, 20), device="cuda").T, voxel_size=0.005)


def test_cluster_mesh_dispatch() -> None:
    """The public mesh strategy uses the same fitter and records voxel preparation."""
    import trimesh

    mesh = trimesh.creation.box(extents=[0.1, 0.15, 0.08])
    result = fit_spheres_to_mesh(mesh, num_spheres=17, fit_type=SphereFitType.CLUSTER)
    assert result.num_spheres == 17
    assert result.debug_info["fit_type"] == "cluster"
    assert result.debug_info["input_voxel_count"] > 17
    assert not result.debug_info["fallback_used"]
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda")
    gaps = (
        torch.linalg.vector_norm(vertices[:, None] - result.centers[None], dim=-1) - result.radii
    )
    assert gaps.amin(dim=1).max().item() < 2.0e-6


def test_comparison_headless_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reference CLI accepts Cluster and writes an image without starting a viewer."""
    import trimesh

    from curobo.examples.reference import sphere_fit_comparison

    mesh = tmp_path / "box.ply"
    image = tmp_path / "comparison.png"
    trimesh.creation.box(extents=[0.1, 0.08, 0.06]).export(mesh)
    monkeypatch.setattr(
        "sys.argv",
        [
            "sphere_fit_comparison",
            "--mesh",
            str(mesh),
            "--methods",
            "cluster",
            "--num-spheres",
            "17",
            "--headless",
            "--save-image",
            str(image),
        ],
    )
    sphere_fit_comparison.main()
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
