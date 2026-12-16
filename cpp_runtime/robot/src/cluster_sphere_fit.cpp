// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "curobo_robot_runtime/cluster_sphere_fit.h"

#include "cuda_check.h"
#include "robot_runtime.h"
#include "warp_abi.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace curobo::robot {

class ClusterSphereFitter::Impl {
 public:
  Impl(const std::string& directory, const ClusterSphereFitConfig& config) : config_(config) {
    if (config.max_points <= 0 || config.max_spheres <= 0 || config.iterations < 0 ||
        config.device_ordinal < 0 || config.max_spheres > std::numeric_limits<int>::max() / 16 ||
        config.max_points > std::numeric_limits<int>::max() / 12) {
      throw std::invalid_argument("invalid cluster sphere fitter capacities or iteration count");
    }
    int device = -1;
    CRR_CUDA_CHECK(cudaGetDevice(&device));
    if (device != config.device_ordinal) {
      throw std::invalid_argument("current CUDA device does not match cluster fitter device_ordinal");
    }
    const auto path = std::filesystem::path(directory);
    std::ifstream manifest(path / "cluster_sphere_fit.meta");
    std::string kind, warp_version, cubin;
    int version = 0;
    int arch = 0;
    if (!(manifest >> kind >> version >> warp_version >> arch >> block_dim_ >> cubin) ||
        kind != "curobo-cluster-sphere-fit" || version != 1 || block_dim_ != 128) {
      throw std::invalid_argument("invalid cluster sphere fitter kernel manifest");
    }
    for (size_t i = 0; i < kernels_.size(); ++i) {
      std::string symbol;
      if (!(manifest >> symbol >> shared_.at(i)) || shared_.at(i) < 0) {
        throw std::invalid_argument("incomplete cluster sphere fitter kernel manifest");
      }
      kernels_.at(i).load((path / cubin).string(), symbol);
      kernels_.at(i).set_max_dynamic_shared_memory(shared_.at(i));
    }
    spheres_.allocate(static_cast<size_t>(config.max_spheres) * sizeof(float) * 4);
    nearest_.allocate(static_cast<size_t>(config.max_points) * sizeof(float));
    sums_.allocate(static_cast<size_t>(config.max_spheres) * sizeof(float) * 3);
    counts_.allocate(static_cast<size_t>(config.max_spheres) * sizeof(int32_t));
    squared_.allocate(static_cast<size_t>(config.max_spheres) * sizeof(float));
    metadata_.allocate(2 * sizeof(int32_t));
    identity_.allocate(9 * sizeof(float));
    constexpr std::array<float, 9> IDENTITY{1, 0, 0, 0, 1, 0, 0, 0, 1};
    CRR_CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(identity_.ptr()), IDENTITY.data(),
                              sizeof(IDENTITY), cudaMemcpyHostToDevice));
  }

  ClusterSphereFitView fit(const float* points, int point_count, int sphere_count,
                         float voxel_size, const float* rotation, float padding,
                         cudaStream_t stream) {
    if (point_count < 0 || point_count > config_.max_points || sphere_count <= 0 ||
        sphere_count > config_.max_spheres || (point_count > 0 && !points) ||
        !std::isfinite(voxel_size) || voxel_size <= 0 ||
        voxel_size > std::sqrt(std::numeric_limits<float>::max() / 16.0F) ||
        !std::isfinite(padding) || padding < 0 || padding > std::numeric_limits<float>::max() / 2) {
      throw std::invalid_argument("invalid cluster sphere fitter request");
    }
    int device = -1;
    CRR_CUDA_CHECK(cudaGetDevice(&device));
    if (device != config_.device_ordinal) {
      throw std::invalid_argument("current CUDA device does not match cluster fitter device_ordinal");
    }
    auto point_array = detail::warp_array_1d(reinterpret_cast<uint64_t>(points), point_count, 12);
    auto rotation_array = detail::warp_array_1d(
        rotation ? reinterpret_cast<uint64_t>(rotation) : identity_.ptr(), 9, 4);
    auto sphere_array = detail::warp_array_1d(spheres_.ptr(), config_.max_spheres, 16);
    auto nearest_array = detail::warp_array_1d(nearest_.ptr(), config_.max_points, 4);
    auto sum_array = detail::warp_array_1d(sums_.ptr(), config_.max_spheres, 12);
    auto count_array = detail::warp_array_1d(counts_.ptr(), config_.max_spheres, 4);
    auto squared_array = detail::warp_array_1d(squared_.ptr(), config_.max_spheres, 4);
    auto metadata_array = detail::warp_array_1d(metadata_.ptr(), 2, 4);
    auto seed_bounds = detail::warp_bounds_1d(block_dim_);
    auto point_bounds = detail::warp_bounds_1d(point_count);
    auto sphere_bounds = detail::warp_bounds_1d(config_.max_spheres);
    launch(0, block_dim_, stream, {&seed_bounds, &point_array, &rotation_array,
        &point_count, &sphere_count, &sphere_array, &nearest_array, &sum_array,
        &count_array, &squared_array, &metadata_array});
    for (int i = 0; i < config_.iterations; ++i) {
      launch(1, point_count, stream, {&point_bounds, &point_array, &point_count,
          &sphere_count, &sphere_array, &sum_array, &count_array, &metadata_array});
      launch(2, config_.max_spheres, stream,
             {&sphere_bounds, &sphere_array, &sum_array, &count_array});
    }
    launch(3, point_count, stream, {&point_bounds, &point_array, &rotation_array,
        &point_count, &sphere_count, &voxel_size, &sphere_array, &squared_array, &metadata_array});
    launch(4, config_.max_spheres, stream,
           {&sphere_bounds, &sphere_array, &squared_array, &padding, &metadata_array});
    const auto* metadata = reinterpret_cast<const int32_t*>(metadata_.ptr());
    return {reinterpret_cast<const float*>(spheres_.ptr()), metadata, metadata + 1, sphere_count};
  }

 private:
  void launch(size_t index, int count, cudaStream_t stream, const std::vector<void*>& arguments) {
    if (count == 0) return;
    const auto blocks = (static_cast<unsigned int>(count) + block_dim_ - 1) / block_dim_;
    kernels_.at(index).launch(blocks, block_dim_, shared_.at(index), stream, arguments);
  }

  ClusterSphereFitConfig config_;
  int block_dim_{0};
  std::array<curobo_robot_runtime::KernelModule, 5> kernels_;
  std::array<int, 5> shared_{};
  curobo_robot_runtime::DeviceBuffer spheres_, nearest_, sums_, counts_, squared_, metadata_, identity_;
};

ClusterSphereFitter::ClusterSphereFitter(const std::string& directory,
                                     const ClusterSphereFitConfig& config)
    : impl_(std::make_unique<Impl>(directory, config)) {}
ClusterSphereFitter::~ClusterSphereFitter() = default;
ClusterSphereFitter::ClusterSphereFitter(ClusterSphereFitter&&) noexcept = default;
ClusterSphereFitter& ClusterSphereFitter::operator=(ClusterSphereFitter&&) noexcept = default;

ClusterSphereFitView ClusterSphereFitter::fit(const float* points, int point_count, int sphere_count,
                                           float voxel_size, const float* voxel_rotation,
                                           float padding, cudaStream_t stream) {
  return impl_->fit(points, point_count, sphere_count, voxel_size, voxel_rotation, padding, stream);
}

}  // namespace curobo::robot
