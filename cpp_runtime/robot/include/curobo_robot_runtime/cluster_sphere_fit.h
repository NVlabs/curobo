// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>

namespace curobo::robot {

/** Workspace capacities; neither sphere count nor point count needs to be a power of two. */
struct ClusterSphereFitConfig {
  int max_points{0};
  int max_spheres{0};
  int iterations{8};
  int device_ordinal{0};
};

/** Device views owned by the fitter, overwritten by its next call. */
struct ClusterSphereFitView {
  /** Packed xyz/radius float32 [sphere_count,4]; negative radius disables a slot. */
  const float* spheres{nullptr};
  /** Device int32: zero for success, one for invalid point/rotation values. */
  const int32_t* status{nullptr};
  /** Device int32 count of nonempty groups, at most min(sphere_count,point_count). */
  const int32_t* active_count{nullptr};
  int sphere_count{0};
};

/**
 * GPU-resident enclosing fit of observed occupied cube cells, without a mesh/SDF.
 *
 * Uses the same AOT-exported Warp kernels as Python ClusterSphereFitter. Construct
 * once and reuse on one CUDA stream at a time. fit() allocates no GPU storage,
 * performs no host/device copies, and is CUDA graph capturable. Input addresses,
 * counts and scalar arguments are fixed within a captured graph. Unseen object
 * volume is not inferred. Inspect device status before consuming the geometry.
 */
class ClusterSphereFitter final {
 public:
  ClusterSphereFitter(const std::string& artifact_directory,
                      const ClusterSphereFitConfig& config);
  ~ClusterSphereFitter();
  ClusterSphereFitter(const ClusterSphereFitter&) = delete;
  ClusterSphereFitter& operator=(const ClusterSphereFitter&) = delete;
  ClusterSphereFitter(ClusterSphereFitter&&) noexcept;
  ClusterSphereFitter& operator=(ClusterSphereFitter&&) noexcept;

  /**
   * Enqueue a fit of contiguous device float32 [point_count,3] cell centers.
   *
   * sphere_count must be positive and no larger than configured max_spheres.
   * voxel_size is a positive cube side length in metres; padding is a separate
   * nonnegative collision margin. A float32 numerical guard is always applied.
   * voxel_rotation is an optional device row-major orthonormal [3,3] matrix with
   * cube axes in its columns, in the point frame; nullptr selects identity.
   * Empty groups are disabled. Current CUDA device must match device_ordinal.
   */
  ClusterSphereFitView fit(const float* points, int point_count, int sphere_count,
                         float voxel_size, const float* voxel_rotation = nullptr,
                         float padding = 0.0F, cudaStream_t stream = nullptr);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace curobo::robot
