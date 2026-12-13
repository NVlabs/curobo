# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU-resident occupied-voxel sphere coverage, shared with the native runtime."""

from __future__ import annotations

import warp as wp

BLOCK_DIM = 128
wp.set_module_options({"enable_backward": False, "block_dim": BLOCK_DIM})


@wp.kernel
def seed_voxel_spheres(
    points: wp.array(dtype=wp.vec3),
    rotation: wp.array(dtype=wp.float32),
    point_count: int,
    sphere_count: int,
    spheres: wp.array(dtype=wp.vec4),
    nearest: wp.array(dtype=wp.float32),
    sums: wp.array(dtype=wp.vec3),
    counts: wp.array(dtype=wp.int32),
    radius_squared: wp.array(dtype=wp.float32),
    metadata: wp.array(dtype=wp.int32),
) -> None:
    """One block performs deterministic farthest-point seeding for arbitrary K."""
    lane = wp.tid()
    lanes = wp.block_dim()
    for cluster in range(lane, spheres.shape[0], lanes):
        spheres[cluster] = wp.vec4(0.0, 0.0, 0.0, -1.0)
        sums[cluster] = wp.vec3(0.0)
        counts[cluster] = 0
        radius_squared[cluster] = -1.0

    local_sum_x = float(0.0)
    local_sum_y = float(0.0)
    local_sum_z = float(0.0)
    local_invalid = int(0)
    for index in range(lane, point_count, lanes):
        p = points[index]
        if not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2]):
            local_invalid = 1
        if not wp.isfinite(wp.length_sq(p) * 16.0):
            local_invalid = 1
        local_sum_x += p[0]
        local_sum_y += p[1]
        local_sum_z += p[2]
    if lane < 9:
        if not wp.isfinite(rotation[lane]):
            local_invalid = 1
        row = lane // 3
        column = lane % 3
        dot = float(0.0)
        for axis in range(3):
            dot += rotation[axis * 3 + row] * rotation[axis * 3 + column]
        expected = float(0.0)
        if row == column:
            expected = 1.0
        if not wp.isfinite(dot) or wp.abs(dot - expected) > 1.0e-4:
            local_invalid = 1
    invalid = wp.tile_max(wp.tile(local_invalid))[0]
    total_x = wp.tile_sum(wp.tile(local_sum_x))[0]
    total_y = wp.tile_sum(wp.tile(local_sum_y))[0]
    total_z = wp.tile_sum(wp.tile(local_sum_z))[0]
    if not wp.isfinite(total_x) or not wp.isfinite(total_y) or not wp.isfinite(total_z):
        invalid = 1
    if lane == 0:
        metadata[0] = invalid
        metadata[1] = 0
    if invalid != 0 or point_count == 0:
        return

    mean = wp.vec3(total_x, total_y, total_z) / float(point_count)
    for index in range(lane, point_count, lanes):
        nearest[index] = wp.length_sq(points[index] - mean)
    seed_count = wp.min(point_count, sphere_count)
    for seed in range(seed_count):
        local_maximum = float(-1.0)
        local_index = int(2147483647)
        for index in range(lane, point_count, lanes):
            distance = nearest[index]
            if distance > local_maximum or (distance == local_maximum and index < local_index):
                local_maximum = distance
                local_index = index
        maximum = wp.tile_max(wp.tile(local_maximum))[0]
        candidate = int(2147483647)
        if local_maximum == maximum:
            candidate = local_index
        selected = wp.tile_min(wp.tile(candidate))[0]
        center = points[selected]
        if lane == 0:
            spheres[seed] = wp.vec4(center[0], center[1], center[2], -1.0)
        for index in range(lane, point_count, lanes):
            distance = wp.length_sq(points[index] - center)
            if seed > 0:
                distance = wp.min(distance, nearest[index])
            nearest[index] = distance


@wp.func
def nearest_voxel_sphere(
    point: wp.vec3,
    spheres: wp.array(dtype=wp.vec4),
    sphere_count: int,
) -> int:
    """Find a center with stable index-based tie breaking."""
    best = int(0)
    distance = float(wp.inf)
    for cluster in range(sphere_count):
        sphere = spheres[cluster]
        delta = point - wp.vec3(sphere[0], sphere[1], sphere[2])
        candidate = wp.length_sq(delta)
        if candidate < distance:
            best = cluster
            distance = candidate
    return best


@wp.kernel
def accumulate_voxel_clusters(
    points: wp.array(dtype=wp.vec3),
    point_count: int,
    sphere_count: int,
    spheres: wp.array(dtype=wp.vec4),
    sums: wp.array(dtype=wp.vec3),
    counts: wp.array(dtype=wp.int32),
    metadata: wp.array(dtype=wp.int32),
) -> None:
    """Accumulate assigned point sums and counts without a host round trip."""
    index = wp.tid()
    if index >= point_count or metadata[0] != 0:
        return
    point = points[index]
    cluster = nearest_voxel_sphere(point, spheres, wp.min(point_count, sphere_count))
    wp.atomic_add(sums, cluster, point)
    wp.atomic_add(counts, cluster, 1)


@wp.kernel
def update_voxel_centers(
    spheres: wp.array(dtype=wp.vec4),
    sums: wp.array(dtype=wp.vec3),
    counts: wp.array(dtype=wp.int32),
) -> None:
    """Update nonempty centers and clear accumulators for the next iteration."""
    cluster = wp.tid()
    count = counts[cluster]
    if count > 0:
        center = sums[cluster] / float(count)
        spheres[cluster] = wp.vec4(center[0], center[1], center[2], -1.0)
    sums[cluster] = wp.vec3(0.0)
    counts[cluster] = 0


@wp.kernel
def enclose_voxel_cells(
    points: wp.array(dtype=wp.vec3),
    rotation: wp.array(dtype=wp.float32),
    point_count: int,
    sphere_count: int,
    voxel_size: float,
    spheres: wp.array(dtype=wp.vec4),
    radius_squared: wp.array(dtype=wp.float32),
    metadata: wp.array(dtype=wp.int32),
) -> None:
    """Reduce the exact farthest-corner distance of each assigned cube."""
    index = wp.tid()
    if index >= point_count or metadata[0] != 0:
        return
    point = points[index]
    cluster = nearest_voxel_sphere(point, spheres, wp.min(point_count, sphere_count))
    sphere = spheres[cluster]
    delta = point - wp.vec3(sphere[0], sphere[1], sphere[2])
    # Columns of rotation are the cube axes in the input point frame.
    projected_l1 = float(0.0)
    for axis in range(3):
        projected = float(0.0)
        for row in range(3):
            projected += rotation[row * 3 + axis] * delta[row]
        projected_l1 += wp.abs(projected)
    half_size = voxel_size * 0.5
    squared = wp.length_sq(delta) + 3.0 * half_size * half_size
    squared += 2.0 * half_size * projected_l1
    wp.atomic_max(radius_squared, cluster, squared)


@wp.kernel
def finish_voxel_spheres(
    spheres: wp.array(dtype=wp.vec4),
    radius_squared: wp.array(dtype=wp.float32),
    padding: float,
    metadata: wp.array(dtype=wp.int32),
) -> None:
    """Disable empty groups and apply only the requested margin and rounding guard."""
    cluster = wp.tid()
    squared = radius_squared[cluster]
    if squared >= 0.0 and metadata[0] == 0:
        sphere = spheres[cluster]
        center = wp.vec3(sphere[0], sphere[1], sphere[2])
        guard = 1.0e-6 * wp.max(1.0, wp.length(center))
        radius = wp.sqrt(squared) + padding + guard
        spheres[cluster] = wp.vec4(center[0], center[1], center[2], radius)
        wp.atomic_add(metadata, 1, 1)


CLUSTER_FIT_KERNELS = (
    seed_voxel_spheres,
    accumulate_voxel_clusters,
    update_voxel_centers,
    enclose_voxel_cells,
    finish_voxel_spheres,
)
