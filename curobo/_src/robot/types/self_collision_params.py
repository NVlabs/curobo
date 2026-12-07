# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-collision sphere-pair topology and kernel launch configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

import curobo._src.runtime as curobo_runtime
from curobo._src.curobolib.backends.cuda_core_backend.device_properties import (
    get_device_properties,
)
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.util.logging import log_and_raise, log_debug
from curobo._src.util.torch_util import get_profiler_context, get_profiler_decorator

_LARGE_COLLISION_PAIR_THRESHOLD = 1000


@dataclass
class SelfCollisionKinematicsCfg:
    """Dataclass that stores self collision attributes to pass to cuda kernel."""

    #: Number of spheres in the robot model.
    num_spheres: int = 0

    #: Offset radii for each sphere. This is used to inflate the spheres for self collision
    #: detection. Shape is [num_spheres].
    sphere_padding: Optional[torch.Tensor] = None

    #: Sphere index to use for a given thread. Shape is [num_collision_checks, 2] with each
    #: row having [sphere_idx_1, sphere_idx_2].
    collision_pairs: Optional[torch.Tensor] = None

    #: Sphere indices grouped by compact collision-link index for AABB generation.
    _link_sphere_indices: Optional[torch.Tensor] = None

    #: CSR offsets into ``_link_sphere_indices``. Shape is [num_collision_links + 1].
    _link_sphere_offsets: Optional[torch.Tensor] = None

    #: Compact collision-link pairs. Shape is [num_link_pairs, 2].
    _link_pairs: Optional[torch.Tensor] = None

    #: CSR offsets into ``_grouped_collision_pairs``. Shape is [num_link_pairs + 1].
    _link_pair_offsets: Optional[torch.Tensor] = None

    #: Collision pairs grouped by compact link pair. Shape matches ``collision_pairs``.
    _grouped_collision_pairs: Optional[torch.Tensor] = None

    #: Enable the world-space link AABB broadphase for large pair topologies.
    _use_link_aabb: bool = True

    #: Exact collision launch policy. Use enough warps to keep each thread at or
    #: below the target pair count when possible, without exceeding one 256-thread
    #: block. The link-AABB path uses the same value as its block-size ceiling.
    _max_threads_per_block: int = 256
    _target_collision_pairs_per_thread: int = 3

    @property
    def is_large_collision_topology(self) -> bool:
        """Return whether the configured exact pair list uses the large launch policy."""
        return (
            self.collision_pairs is not None
            and self.collision_pairs.shape[0] > _LARGE_COLLISION_PAIR_THRESHOLD
        )

    @property
    def max_threads_per_block(self) -> int:
        """Return the exact-pair kernel block width for the active launch policy."""
        if self.collision_pairs is None or self.collision_pairs.shape[0] == 0:
            return 32
        target_pairs_per_thread = self._target_collision_pairs_per_thread
        if self.collision_pairs.is_cuda:
            device_properties = get_device_properties(self.collision_pairs.device)
            if curobo_runtime.use_small_gpu_launch_policy(
                device_properties.multiprocessor_count
            ):
                # Small GPUs have enough rollout blocks to fill the device. Fewer
                # threads avoid oversubscribing each exact-pair state block.
                target_pairs_per_thread = max(target_pairs_per_thread, 12)
        required_threads = math.ceil(
            self.collision_pairs.shape[0] / target_pairs_per_thread
        )
        warp_rounded_threads = math.ceil(required_threads / 32) * 32
        return min(self._max_threads_per_block, max(32, warp_rounded_threads))

    @property
    def use_link_aabb(self) -> bool:
        """Return whether the large-topology AABB path is configured and enabled."""
        return (
            self._use_link_aabb
            and self.is_large_collision_topology
            and all(
                tensor is not None
                for tensor in (
                    self._link_sphere_indices,
                    self._link_sphere_offsets,
                    self._link_pairs,
                    self._link_pair_offsets,
                    self._grouped_collision_pairs,
                )
            )
        )

    @property
    def num_collision_links(self) -> int:
        """Return the number of compact collision links used by the broadphase."""
        if self._link_sphere_offsets is None:
            return 0
        return self._link_sphere_offsets.shape[0] - 1

    @property
    def num_link_pairs(self) -> int:
        """Return the number of configured collision-link pairs."""
        if self._link_pairs is None:
            return 0
        return self._link_pairs.shape[0]

    def configure_link_aabb(self, link_sphere_idx_map: torch.Tensor) -> None:
        """Build static CSR groupings for world-space link AABBs and exact sphere pairs.

        Args:
            link_sphere_idx_map: Link index for each collision sphere. Shape is [num_spheres].
        """
        if self.collision_pairs is None:
            log_and_raise("collision_pairs must be initialized before configuring link AABBs")
        if link_sphere_idx_map.shape != (self.num_spheres,):
            log_and_raise(
                f"link_sphere_idx_map shape {link_sphere_idx_map.shape} should be "
                f"({self.num_spheres},)"
            )

        device = self.collision_pairs.device
        sphere_links_cpu = link_sphere_idx_map.detach().to(device="cpu", dtype=torch.int64)
        collision_pairs_cpu = self.collision_pairs.detach().to(device="cpu", dtype=torch.int64)
        unique_links = torch.unique(sphere_links_cpu, sorted=True)
        compact_sphere_links = torch.empty_like(sphere_links_cpu)
        for compact_idx, link_idx in enumerate(unique_links.tolist()):
            compact_sphere_links[sphere_links_cpu == link_idx] = compact_idx

        sphere_order = torch.argsort(compact_sphere_links, stable=True)
        sphere_counts = torch.bincount(compact_sphere_links, minlength=unique_links.shape[0])
        sphere_offsets = torch.zeros(unique_links.shape[0] + 1, dtype=torch.int32)
        sphere_offsets[1:] = torch.cumsum(sphere_counts, dim=0).to(dtype=torch.int32)

        pair_links = compact_sphere_links[collision_pairs_cpu]
        pair_links = torch.sort(pair_links, dim=1).values
        num_links = unique_links.shape[0]
        link_pair_codes = pair_links[:, 0] * num_links + pair_links[:, 1]
        pair_order = torch.argsort(link_pair_codes, stable=True)
        sorted_codes = link_pair_codes[pair_order]
        unique_codes, pair_counts = torch.unique_consecutive(sorted_codes, return_counts=True)
        link_pairs = torch.stack((unique_codes // num_links, unique_codes % num_links), dim=1)
        pair_offsets = torch.zeros(unique_codes.shape[0] + 1, dtype=torch.int32)
        pair_offsets[1:] = torch.cumsum(pair_counts, dim=0).to(dtype=torch.int32)

        self._link_sphere_indices = sphere_order.to(device=device, dtype=torch.int16).contiguous()
        self._link_sphere_offsets = sphere_offsets.to(device=device).contiguous()
        self._link_pairs = link_pairs.to(device=device, dtype=torch.int16).contiguous()
        self._link_pair_offsets = pair_offsets.to(device=device).contiguous()
        self._grouped_collision_pairs = (
            collision_pairs_cpu[pair_order].to(device=device, dtype=torch.int16).contiguous()
        )

    @get_profiler_decorator("SelfCollisionKinematicsCfg.create_from_sphere_pair_distances")
    @staticmethod
    def create_from_sphere_pair_distances(
        sphere_pair_distances: torch.Tensor,
        sphere_padding: torch.Tensor,
    ) -> SelfCollisionKinematicsCfg:
        """Create a SelfCollisionKinematicsCfg from sphere pair distances and padding.

        Args:
            sphere_pair_distances: Tensor of shape [num_spheres, num_spheres] with
                pairwise distances between spheres.
            sphere_padding: Tensor of shape [num_spheres] with padding for each sphere.
        """
        if sphere_padding.ndim != 1:
            log_and_raise(f"sphere_padding shape {sphere_padding.shape} should be (num_spheres)")
        num_spheres = sphere_padding.shape[0]
        if sphere_pair_distances.shape != (num_spheres, num_spheres):
            log_and_raise(
                f"sphere_pair_distances shape {sphere_pair_distances.shape} should be "
                f"{num_spheres, num_spheres}"
            )

        device = sphere_pair_distances.device

        coll_cpu = sphere_pair_distances.cpu()
        num_spheres = coll_cpu.shape[0]
        # Vectorized upper-triangle scan. The per-pair Python loop this replaces ran
        # num_spheres^2/2 individual tensor ops and dominated planner construction time
        # (~22 s for ~1000 spheres on a Jetson AGX Orin); this form is equivalent
        # (same pairs, same row-major order) and runs in milliseconds.
        row_i, col_j = torch.triu_indices(num_spheres, num_spheres, offset=1)
        keep = coll_cpu[row_i, col_j] != -torch.inf
        # Rows that are entirely -inf were skipped by the loop before counting their
        # pairs; reproduce that so the skip-percentage log stays comparable.
        if num_spheres > 0:
            row_active = torch.max(coll_cpu, dim=-1).values != -torch.inf
        else:
            row_active = torch.zeros((0,), dtype=torch.bool)
        counted = row_active[row_i]
        all_val = int(counted.sum())
        skip_count = all_val - int(keep.sum())
        collision_pairs = torch.stack((row_i[keep], col_j[keep]), dim=-1).to(dtype=torch.int16)

        collision_pairs = collision_pairs.contiguous().to(device=device)
        num_self_collisions = collision_pairs.shape[0]
        max_threads_per_block = 512
        skipped_percentage = 100 * float(skip_count) / all_val if all_val else 0.0
        log_debug("Self Collision skipped %: " + str(skipped_percentage))
        log_debug("Self Collision count: " + str(num_self_collisions))
        log_debug(
            "Self Collision per thread: "
            + str(math.ceil(num_self_collisions / max_threads_per_block))
        )

        return SelfCollisionKinematicsCfg(
            num_spheres=num_spheres,
            sphere_padding=sphere_padding,
            collision_pairs=collision_pairs,
        )

    @get_profiler_decorator(
        "SelfCollisionKinematicsCfg.compute_sphere_pair_distance_with_link_pair_ignores"
    )
    @staticmethod
    def compute_sphere_pair_distance_with_link_pair_ignores(
        collision_link_names: List[str],
        link_name_to_sphere_index: Dict[str, int],
        self_collision_link_pair_ignores: Dict[str, List[str]],
        self_collision_link_padding: Dict[str, float],
        all_link_spheres: torch.Tensor,
        link_index_to_sphere_index: torch.Tensor,
        device_cfg: DeviceCfg,
    ) -> torch.Tensor:
        """Compute pairwise distance between spheres, considering link pair ignores.

        Inputs:
        all_link_spheres: [num_spheres, 4]
        link_name_to_index: Dict[str, int]
        link_index_to_sphere_index: [num_links, num_spheres]
        link_pair_ignores: Dict[str, List[str]]
        self_collision_sphere_padding: [num_spheres]

        Outputs:
        sphere_pair_distances: [num_spheres, num_spheres]
        self_collision_sphere_padding: [num_spheres]
        """
        # check if all tensor data is on the same device:
        if all_link_spheres.device.type != device_cfg.device.type:
            log_and_raise(
                f"all_link_spheres is on device: {all_link_spheres.device} as device_cfg "
                f"is on device: {device_cfg.device}"
            )
        if link_index_to_sphere_index.device.type != device_cfg.device.type:
            log_and_raise(
                "link_index_to_sphere_index is on device: "
                f"{link_index_to_sphere_index.device} as device_cfg is on device: "
                f"{device_cfg.device}"
            )

        num_spheres = all_link_spheres.shape[0]
        self_collision_sphere_padding = torch.zeros(
            num_spheres, dtype=device_cfg.dtype, device=device_cfg.device
        )
        self_collision_distance = torch.full(
            (num_spheres, num_spheres),
            fill_value=-torch.inf,
            dtype=device_cfg.dtype,
            device=device_cfg.device,
        )
        # iterate through each link:
        for j_idx, j in enumerate(collision_link_names):
            ignore_links = []
            if j in self_collision_link_pair_ignores.keys():
                ignore_links = self_collision_link_pair_ignores[j]
            link1_idx = link_name_to_sphere_index[j]
            link1_spheres_idx = torch.nonzero(link_index_to_sphere_index == link1_idx)

            rad1 = all_link_spheres[link1_spheres_idx, 3]
            if j not in self_collision_link_padding.keys():
                self_collision_link_padding[j] = 0.0
            c1 = self_collision_link_padding[j]
            self_collision_sphere_padding[link1_spheres_idx] = c1
            for _, i_name in enumerate(collision_link_names):
                if i_name == j or i_name in ignore_links:
                    continue
                if i_name not in collision_link_names:
                    log_and_raise("Self Collision Link name not found in collision_link_names")
                # find index of this link name:
                if i_name not in self_collision_link_padding.keys():
                    self_collision_link_padding[i_name] = 0.0
                c2 = self_collision_link_padding[i_name]
                link2_idx = link_name_to_sphere_index[i_name]
                # update collision distance between spheres from these two links:
                link2_spheres_idx = torch.nonzero(link_index_to_sphere_index == link2_idx)
                rad2 = all_link_spheres[link2_spheres_idx, 3]
                sp1_sp2_distance = rad1 + rad2.view(1, -1) + c1 + c2
                link1_indices = link1_spheres_idx.view(-1)
                link2_indices = link2_spheres_idx.view(-1)
                idx1, idx2 = torch.meshgrid(link1_indices, link2_indices, indexing="ij")

                self_collision_distance[idx1, idx2] = sp1_sp2_distance

        self_collision_distance = self_collision_distance.to(device=device_cfg.device)
        with get_profiler_context("robot_generator/self_collision_min"):
            d_mat = self_collision_distance
            self_collision_distance = torch.minimum(d_mat, d_mat.transpose(0, 1))

        return self_collision_distance, self_collision_sphere_padding

    @get_profiler_decorator("SelfCollisionKinematicsCfg.create_from_link_pairs")
    @staticmethod
    def create_from_link_pairs(
        collision_link_names: List[str],
        link_name_to_sphere_index: Dict[str, int],
        self_collision_link_pair_ignores: Dict[str, List[str]],
        self_collision_link_padding: Dict[str, float],
        all_link_spheres: torch.Tensor,
        link_index_to_sphere_index: torch.Tensor,
        device_cfg: DeviceCfg,
    ) -> SelfCollisionKinematicsCfg:
        """Create a SelfCollisionKinematicsCfg from link pairs."""
        sphere_pair_distances, self_collision_sphere_padding = (
            SelfCollisionKinematicsCfg.compute_sphere_pair_distance_with_link_pair_ignores(
                collision_link_names,
                link_name_to_sphere_index,
                self_collision_link_pair_ignores,
                self_collision_link_padding,
                all_link_spheres,
                link_index_to_sphere_index,
                device_cfg,
            )
        )

        config = SelfCollisionKinematicsCfg.create_from_sphere_pair_distances(
            sphere_pair_distances, self_collision_sphere_padding
        )
        if config.is_large_collision_topology:
            config.configure_link_aabb(link_index_to_sphere_index)
        return config
