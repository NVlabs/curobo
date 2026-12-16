# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reusable Warp fitter enclosing occupied voxel cells with variable-radius spheres."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Optional

import numpy as np
import torch
import trimesh
import warp as wp

from curobo._src.geom.sphere_fit.kernel_cluster import (
    BLOCK_DIM,
    accumulate_voxel_clusters,
    enclose_voxel_cells,
    finish_voxel_spheres,
    seed_voxel_spheres,
    update_voxel_centers,
)
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.util.logging import log_and_raise
from curobo._src.util.warp import get_warp_device_stream, init_warp


@dataclass
class ClusterSphereFitResult:
    """Device views overwritten by the next call on the same fitter."""

    spheres: torch.Tensor
    """Float32 CUDA ``(K, 4)`` xyz/radius; negative radius disables an unused slot."""
    status: torch.Tensor
    """Int32 CUDA ``(1,)``: zero for success, one for invalid point/rotation values."""
    active_count: torch.Tensor
    """Int32 CUDA ``(1,)`` number of nonempty output groups, at most min(K, N)."""


def _integer(value: int, name: str, minimum: int = 1) -> int:
    """Validate dimensions without silently rounding floats or accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        log_and_raise(f"{name} must be an integer >= {minimum}")
    if value < minimum or value > 2147483647:
        log_and_raise(f"{name} must be between {minimum} and 2147483647")
    return int(value)


class ClusterSphereFitter:
    """Fit spheres that enclose complete observed cells, without a mesh or SDF.

    Construct and warm once, then reuse on one stream at a time. Every positive
    sphere count within the configured capacity is supported, including counts
    larger than a warp or block. Empty groups have radius -1. This covers the
    supplied cells; it does not infer unseen object volume. Calls are asynchronous
    and CUDA graph compatible after warmup with fixed input/output addresses.
    """

    def __init__(
        self,
        max_points: int,
        max_spheres: int,
        iterations: int = 8,
        device_cfg: DeviceCfg = DeviceCfg(),
    ) -> None:
        """Allocate reusable float32 CUDA workspace for the requested capacities."""
        self.max_points = _integer(max_points, "max_points")
        self.max_spheres = _integer(max_spheres, "max_spheres")
        self.iterations = _integer(iterations, "iterations", 0)
        self.device = torch.device(device_cfg.device)
        if self.device.type != "cuda" or device_cfg.dtype != torch.float32:
            log_and_raise("ClusterSphereFitter requires a float32 CUDA device configuration")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        init_warp()
        self.spheres = torch.empty((self.max_spheres, 4), dtype=torch.float32, device=self.device)
        self._nearest = torch.empty(self.max_points, dtype=torch.float32, device=self.device)
        self._sums = torch.empty((self.max_spheres, 3), dtype=torch.float32, device=self.device)
        self._counts = torch.empty(self.max_spheres, dtype=torch.int32, device=self.device)
        self._radius_squared = torch.empty(
            self.max_spheres, dtype=torch.float32, device=self.device
        )
        self._metadata = torch.empty(2, dtype=torch.int32, device=self.device)
        self._identity = torch.eye(3, dtype=torch.float32, device=self.device)
        self._wp_spheres = wp.from_torch(self.spheres, dtype=wp.vec4)
        self._wp_nearest = wp.from_torch(self._nearest)
        self._wp_sums = wp.from_torch(self._sums, dtype=wp.vec3)
        self._wp_counts = wp.from_torch(self._counts)
        self._wp_radius_squared = wp.from_torch(self._radius_squared)
        self._wp_metadata = wp.from_torch(self._metadata)
        self._wp_identity = wp.from_torch(self._identity.view(-1))
        self._status = self._metadata[:1]
        self._active_count = self._metadata[1:]

    def fit(
        self,
        points: torch.Tensor,
        voxel_size: float,
        num_spheres: Optional[int] = None,
        voxel_rotation: Optional[torch.Tensor] = None,
        padding: float = 0.0,
    ) -> ClusterSphereFitResult:
        """Enclose ``(N, 3)`` CUDA cell centers using up to ``num_spheres`` groups.

        Args:
            points: Contiguous float32 CUDA cell centers, in the output sphere frame.
            voxel_size: Positive cube side length in metres, shared by all cells.
            num_spheres: Positive requested count; defaults to ``max_spheres``.
            voxel_rotation: Contiguous float32 CUDA ``(3, 3)`` orthonormal matrix.
                Its columns are the cube axes in the point frame; None means identity.
            padding: Nonnegative additional collision margin in metres. A scale-aware
                float32 rounding guard is applied independently of this margin.

        Returns:
            Device result views; check status before consuming the geometry. Invalid
            point/rotation values produce nonzero status and disabled output slots.
        """
        count = self.max_spheres if num_spheres is None else _integer(num_spheres, "num_spheres")
        if count > self.max_spheres:
            log_and_raise("num_spheres exceeds the configured max_spheres capacity")
        if (
            points.device != self.device
            or points.dtype != torch.float32
            or points.ndim != 2
            or points.shape[1] != 3
            or not points.is_contiguous()
        ):
            log_and_raise("points must be contiguous float32 CUDA (N, 3) on the fitter device")
        if points.shape[0] > self.max_points:
            log_and_raise("point count exceeds the configured max_points capacity")
        maximum_float = torch.finfo(torch.float32).max
        if (
            not math.isfinite(voxel_size)
            or voxel_size <= 0
            or voxel_size > math.sqrt(maximum_float / 16)
        ):
            log_and_raise(
                "voxel_size must be positive and have a representable float32 squared radius"
            )
        if not math.isfinite(padding) or padding < 0 or padding > maximum_float / 2:
            log_and_raise("padding must be nonnegative and have a representable float32 radius")
        rotation = self._wp_identity
        if voxel_rotation is not None:
            if (
                voxel_rotation.device != self.device
                or voxel_rotation.dtype != torch.float32
                or voxel_rotation.shape != (3, 3)
                or not voxel_rotation.is_contiguous()
            ):
                log_and_raise(
                    "voxel_rotation must be contiguous float32 CUDA (3, 3) on the fitter device"
                )
            rotation = wp.from_torch(voxel_rotation.view(-1))
        wp_points = wp.from_torch(points, dtype=wp.vec3)
        device, stream = get_warp_device_stream(points)
        size = points.shape[0]
        wp.launch(
            seed_voxel_spheres,
            dim=BLOCK_DIM,
            inputs=[
                wp_points,
                rotation,
                size,
                count,
                self._wp_spheres,
                self._wp_nearest,
                self._wp_sums,
                self._wp_counts,
                self._wp_radius_squared,
                self._wp_metadata,
            ],
            device=device,
            stream=stream,
            block_dim=BLOCK_DIM,
        )
        for _ in range(self.iterations):
            wp.launch(
                accumulate_voxel_clusters,
                dim=size,
                inputs=[
                    wp_points,
                    size,
                    count,
                    self._wp_spheres,
                    self._wp_sums,
                    self._wp_counts,
                    self._wp_metadata,
                ],
                device=device,
                stream=stream,
                block_dim=BLOCK_DIM,
            )
            wp.launch(
                update_voxel_centers,
                dim=self.max_spheres,
                inputs=[
                    self._wp_spheres,
                    self._wp_sums,
                    self._wp_counts,
                ],
                device=device,
                stream=stream,
                block_dim=BLOCK_DIM,
            )
        wp.launch(
            enclose_voxel_cells,
            dim=size,
            inputs=[
                wp_points,
                rotation,
                size,
                count,
                voxel_size,
                self._wp_spheres,
                self._wp_radius_squared,
                self._wp_metadata,
            ],
            device=device,
            stream=stream,
            block_dim=BLOCK_DIM,
        )
        wp.launch(
            finish_voxel_spheres,
            dim=self.max_spheres,
            inputs=[
                self._wp_spheres,
                self._wp_radius_squared,
                padding,
                self._wp_metadata,
            ],
            device=device,
            stream=stream,
            block_dim=BLOCK_DIM,
        )
        return ClusterSphereFitResult(self.spheres[:count], self._status, self._active_count)


def cluster_fit_mesh(
    mesh: trimesh.Trimesh,
    num_spheres: int,
    iterations: int = 8,
    voxel_size: Optional[float] = None,
    device_cfg: DeviceCfg = DeviceCfg(),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Adapt a CPU mesh to Cluster using filled occupied cells and the shared GPU fitter."""
    count = _integer(num_spheres, "num_spheres")
    if voxel_size is None:
        extents = mesh.extents
        target_cells = max(4096, 8 * count)
        voxel_size = max(
            float(np.prod(extents) / target_cells) ** (1.0 / 3.0), float(np.max(extents)) / 128.0
        )
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        log_and_raise("voxel_size must be positive and finite")
    centers = mesh.voxelized(pitch=voxel_size).fill().points.astype(np.float32)
    if len(centers) == 0:
        log_and_raise("Cluster mesh voxelization produced no occupied cells")
    fitter = ClusterSphereFitter(len(centers), count, iterations=iterations, device_cfg=device_cfg)
    points = torch.as_tensor(centers, dtype=torch.float32, device=device_cfg.device).contiguous()
    result = fitter.fit(points, voxel_size=voxel_size)
    if result.status.item() != 0:
        log_and_raise("Cluster sphere fitting rejected nonfinite voxel geometry")
    packed = result.spheres.cpu().numpy()
    packed = packed[packed[:, 3] >= 0]
    return (
        packed[:, :3].copy(),
        packed[:, 3].copy(),
        {
            "cluster_iterations": iterations,
            "voxel_size": voxel_size,
            "input_voxel_count": len(centers),
            "voxelization": "mesh surface voxelization with enclosed-volume filling",
        },
    )
