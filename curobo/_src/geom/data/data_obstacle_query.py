# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Warp function overloads for obstacle data queries."""

# Third Party
import warp as wp

from curobo._src.geom.data.registry import OBSTACLE_SPECS

is_swept_sphere_outside_obb = None
is_obs_enabled = None
load_obstacle_transform = None
compute_local_sdf = None
compute_local_sdf_with_grad = None
compute_swept_sphere_clearance_lower_bound = None

for _spec in OBSTACLE_SPECS.values():
    _data_module = _spec.sdf_module
    is_swept_sphere_outside_obb = wp.func(
        _data_module.is_swept_sphere_outside_obb, module=__name__
    )
    is_obs_enabled = wp.func(_data_module.is_obs_enabled, module=__name__)
    load_obstacle_transform = wp.func(_data_module.load_obstacle_transform, module=__name__)
    compute_local_sdf = wp.func(_data_module.compute_local_sdf, module=__name__)
    compute_local_sdf_with_grad = wp.func(
        _data_module.compute_local_sdf_with_grad, module=__name__
    )
    compute_swept_sphere_clearance_lower_bound = wp.func(
        _data_module.compute_swept_sphere_clearance_lower_bound, module=__name__
    )

del _spec, _data_module
