// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "curobo_robot_runtime/cluster_sphere_fit.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void cuda_check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
  explicit Buffer(size_t bytes) { cuda_check(cudaMalloc(&data, bytes)); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void* data{};
};

using Point = std::array<float, 3>;
using Sphere = std::array<float, 4>;
constexpr std::array<float, 9> ROTATION{0, -1, 0, .8F, 0, -.6F, .6F, 0, .8F};

void verify(const curobo::robot::ClusterSphereFitView& result,
            const std::vector<Point>& points) {
  int status = -1;
  int active = -1;
  cuda_check(cudaMemcpy(&status, result.status, sizeof(int), cudaMemcpyDeviceToHost));
  cuda_check(cudaMemcpy(&active, result.active_count, sizeof(int), cudaMemcpyDeviceToHost));
  check(status == 0, "native voxel fitting returned failure status");
  check(active > 0 && active <= result.sphere_count, "invalid native active count");
  std::vector<Sphere> spheres(result.sphere_count);
  cuda_check(cudaMemcpy(spheres.data(), result.spheres, spheres.size() * sizeof(Sphere),
                         cudaMemcpyDeviceToHost));
  for (const auto& point : points) {
    bool covered = false;
    for (const auto& sphere : spheres) {
      if (sphere[3] < 0) continue;
      bool encloses_cell = true;
      for (int corner = 0; corner < 8; ++corner) {
        float squared = 0;
        for (int row = 0; row < 3; ++row) {
          float coordinate = point[row];
          for (int axis = 0; axis < 3; ++axis) {
            const float offset = (corner & (1 << axis)) ? .0025F : -.0025F;
            coordinate += ROTATION[row * 3 + axis] * offset;
          }
          const auto delta = coordinate - sphere[row];
          squared += delta * delta;
        }
        encloses_cell = encloses_cell && std::sqrt(squared) <= sphere[3] + 2.e-7F;
      }
      covered = covered || encloses_cell;
    }
    check(covered, "native fit missed an occupied voxel cell");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || argc != 2 ||
        std::string(argv[1]).empty()) return 77;
    std::vector<Point> points(151);
    uint32_t state = 719;
    for (auto& p : points) {
      for (auto& v : p) {
        state = state * 1664525U + 1013904223U;
        v = static_cast<float>(state >> 8U) / 16777216.F * .15F;
      }
    }
    Buffer point_buffer(points.size() * sizeof(Point));
    Buffer rotation_buffer(sizeof(ROTATION));
    cuda_check(cudaMemcpy(point_buffer.data, points.data(), points.size() * sizeof(Point),
                           cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(rotation_buffer.data, ROTATION.data(), sizeof(ROTATION),
                           cudaMemcpyHostToDevice));
    curobo::robot::ClusterSphereFitConfig config;
    config.max_points = static_cast<int>(points.size());
    config.max_spheres = 513;
    curobo::robot::ClusterSphereFitter fitter(argv[1], config);
    const auto fit = [&](int count, cudaStream_t stream = nullptr) {
      return fitter.fit(static_cast<const float*>(point_buffer.data), config.max_points,
                        count, .005F, static_cast<const float*>(rotation_buffer.data), 0, stream);
    };
    for (int count : {1, 3, 17, 32, 33, 65, 129, 513}) verify(fit(count), points);

    cudaStream_t stream{};
    cuda_check(cudaStreamCreate(&stream));
    fit(32, stream);
    cuda_check(cudaStreamSynchronize(stream));
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const auto graph_result = fit(32, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
      for (auto& point : points) point[0] += .1F;
      cuda_check(cudaMemcpyAsync(point_buffer.data, points.data(), points.size() * sizeof(Point),
                                  cudaMemcpyHostToDevice, stream));
      cuda_check(cudaGraphLaunch(executable, stream));
      cuda_check(cudaStreamSynchronize(stream));
      verify(graph_result, points);
    }
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));

    auto empty = fitter.fit(nullptr, 0, 17, .005F);
    int active = -1;
    cuda_check(cudaMemcpy(&active, empty.active_count, sizeof(int), cudaMemcpyDeviceToHost));
    check(active == 0, "empty native cloud retained geometry");
    points[0][1] = std::numeric_limits<float>::quiet_NaN();
    cuda_check(cudaMemcpy(point_buffer.data, points.data(), points.size() * sizeof(Point),
                           cudaMemcpyHostToDevice));
    auto invalid = fit(32);
    int status = 0;
    cuda_check(cudaMemcpy(&status, invalid.status, sizeof(int), cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(&active, invalid.active_count, sizeof(int), cudaMemcpyDeviceToHost));
    check(status != 0 && active == 0, "invalid native cloud did not fail closed");
    bool rejected = false;
    try {
      fit(514);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "native fitter accepted a request beyond capacity");
    std::cout << "Native variable-count voxel coverage and graph replay passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
