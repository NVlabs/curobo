<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Changelog

## Latest Commit

### New Features
- Add GPU occupied-cell clustering for enclosing sphere fits in Python and C++,
  with reusable workspace, CUDA graph capture, and a mesh-fitting strategy.
- Improve RRT growth sampling to have signifcantly higher chance of finding a path.
- Add flag to disable inverse dynamics during motion planning, including TimeOpt
  and final validation.
- Support moving starts in Cartesian waypoint planning and previous-trajectory
  warm starts in the C++ motion planner.
- Add C++ spline sampling and time-window interpolation.

### Bug Fixes & Misc.

- Speed up Python scene reloads by batching obstacles by type and reusing collision
  buffers. Reloading one environment preserves the scenes in other environments.
- Check obstacle poses, cache capacity, and voxel feature counts before replacing
  a Python scene so failed checks leave the current scene intact.
- Fix the Python collision checker's `get_voxel_grid()` to return oriented bounds
  in meters and `update_voxel_data()` to update selected cells in place using
  zero-based `(x, y, z)` indices. Pass `name` when an environment has multiple grids.
- Compile the tiled collision kernels per obstacle type, so a second solver whose cache gives
  one obstacle type the size another type has in an earlier solver no longer rebuilds a Warp
  module under the earlier solver's CUDA graphs (CUDA error 716 or 700).
- Fit attached-object spheres in the obstacle frame. In Python, `attach_from_scene()`
  defaults to the current pose in each environment, including changes made with
  `update_obstacle_pose()`. An explicit `world_objects_pose_offset` takes precedence.
- Fix `AttachmentManager.update` crashing when a single sphere is attached with a pose offset.
- Turn `torch.compile` off automatically when Triton is not installed (for example on Jetson),
  instead of printing a failure traceback for every compiled function and slowing startup.
- Honor `self_collision_check=False` during solver validation as well as optimization.
- Preserve omitted URDF link inertials at configured locked positions and retain
  moving mimic branches in the dynamics model. Re-export affected C++ models.
- Fix mimic-joint offsets on negative axes so active and locked joints match URDF
  forward kinematics. Re-export affected models for the C++ runtime.
- Apply joint-limit scales once during robot loading and preserve scaled limits
  when cloning the model.
- Avoid planner cleanup during interpreter shutdown and safely release initialized
  components after construction failures.
- Fix ESDF seeding and sign recovery for mixed stamped and sensor TSDFs in Python and C++.
- Accelerate L-BFGS in Python and C++, and fuse native IK/TrajOpt cost reductions.
- Speed up swept collision checks with oriented bounding-box rejection.
- Fix B-spline interpolation gradients and derivative scaling in native
  moving-start trajectory seeds.
- Allocate MPC validation buffers independently and reduce motion-planning
  buffer memory.
- Fix `motion_cross_S` writing the prismatic-joint velocity-product term to the
  angular components instead of the linear components of the spatial vector.
- Speed up self-collision pair extraction during robot configuration construction
  and handle empty or fully ignored collision topologies.
- Fix B-spline goal boundary control-point ordering and derivative signs so
  trajectories satisfy the requested goal position, velocity, acceleration, and jerk.
- Fix voxel grid dimension rounding in static and swept collision queries to
  prevent false collisions and missed obstacles caused by float32 truncation.
- Use the tensor device's cached shared-memory capacity when sizing RNEA launch
  configurations instead of assuming a fixed 100 KB per SM. Export C++ runtime
  launch profiles using the target GPU's per-SM capacity.
- Fix `Capsule.get_trimesh_mesh()` centering the mesh on the capsule frame instead of on the
  `base`-to-`tip` segment. Meshes made from a capsule, such as those from
  `Scene.get_mesh_world()`, were shifted along z unless `base` and `tip` were symmetric
  about the origin.

### Breaking Changes

- Re-export robot and mapper artifacts for TrajOpt schema 25 and mapper schema 2.

## Version 0.9.0

### New Features
- Add cuRoboV2-Fast for payload-aware, torque-limited collision-free motion
  planning with B-spline trajectory optimization, accelerated GPU robot
  computations, and differentiable inverse dynamics. See the
  [project page](https://research.nvidia.com/labs/lpr/curobov2-fast/).
- Add Cartesian waypoint motion planning through
  `MotionPlanner.plan_pose_waypoints()` and
  `BatchMotionPlanner.plan_pose_waypoints()`, with ordered tool targets,
  position-only or full-pose tracking, and separate path and final tolerances.
  Include an interactive Viser tutorial for editing targets and previewing
  validated trajectories.
- Add GPU bidirectional RRT with parallel candidate search, collision-checked
  shortcutting, and B-spline fitting for trajectory seeds, with optional
  trajectory-optimization refinement.
- Add TimeOpt fixed-path time optimization under sampled joint velocity,
  acceleration, jerk, and torque constraints, using local spline support
  and banded Newton systems on the GPU.
- Add a C++ deployment runtime for robot kinematics and Jacobians, IK,
  motion planning, MPC, collision checking, attachments, payload dynamics,
  and volumetric mapping. Export precompiled CUDA artifacts for deployment
  on another GPU, including Jetson platforms.
- Add robot pose calibration with global ICP initialization and local
  mesh-distance refinement, including a separate C++ calibration API
  and an interactive Python reference example.
- Add deferred fused-feature rendering with `Mapper.render_features()`. Compact int32 block and
  int16 node images support full images, absolute-coordinate patches, batched cameras, optional
  semantic filtering, and fp16/fp32 materialization of contiguous feature-channel slices.
- Add reusable semantic filtering for mapper outputs. `SemanticFilter` supports cosine similarity,
  argmax equality, or both for one-hot and latent feature grids, with `only` and `exclude` modes
  applied before occupied-voxel, render, ESDF, mesh, and textured-mesh generation.
- Add feature-aware volumetric mapping. `CameraObservation` can carry an
  optional channels-last `feature_grid`; `MapperCfg.feature_dim` enables
  RGB and neural-feature fusion into per-block accumulators.
- Allow RGB and neural features to use independent per-block spatial
  resolutions. `feature_block_grid_size` controls feature storage and
  integration independently from `color_grid_size`, so applications can
  trade feature detail against memory without reducing RGB detail. It
  defaults to `1`.
- Add feature-query helpers for mapped volumes. `extract_occupied_voxels()`
  returns `OccupiedVoxels`, and `get_matching_feature_voxels()` returns
  `MatchedVoxels` with matched block ids, cosine scores, and
  `scores_per_voxel()`. Feature matching also supports optional
  `minimum_score` filtering. `OccupiedVoxels` and `MatchedVoxels` are
  exported from `curobo.perception`.
- Add visibility-tested textured mapper outputs. `Mapper.extract_textured_mesh()`
  exports textured meshes from RGB observations, and
  `Mapper.extract_occupied_voxels()` supports `subvoxel_factor`, `max_points`,
  and `texture_observations` for textured surface previews without per-frame
  mesh extraction.
- Speed up mapper mesh extraction for real-time visualization by using a
  contiguous triangle-soup output path that avoids shared-vertex sorting and
  lookup overhead.
- Make mapper block size configurable per mapper instance. `MapperCfg`,
  `BlockSparseTSDFCfg`, `BlockSparseTSDFIntegratorCfg`, and
  `BlockSparseESDFIntegratorCfg` now expose `block_size`, replacing the
  old module-level `BLOCK_SIZE` constant.
- Replace mapper per-block RGB storage with a per-block local RGB control
  grid. `BlockSparseTSDFCfg`, `BlockSparseTSDFIntegratorCfg`, and
  `BlockSparseESDFIntegratorCfg` now expose `color_grid_size`, a
  construction-time kernel specialization value in `[1, block_size]`.
  RGB readout, raycast, mesh, and occupied-voxel extraction sample the
  nearest color-grid node.
- Integrate camera RGB into the mapper color grid with weighted bilinear
  RGB-D sampling. The camera RGB kernel reads pixels as packed `wp.vec3ub`
  values.
- Add a cached per-`(block_size, seeding_method)` Warp kernel factory for
  block-sparse mapper kernels. Mapper construction now specializes kernels
  for the selected block size and compiles only the pipeline stages that
  are enabled by configuration.
- Store mapper color-grid RGB and feature accumulators in fp16 and cap
  their weights with `MapperCfg.accumulator_w_max`. This reduces
  feature-map memory use and gives old observations EMA-like decay for
  dynamic scenes.
- Add feature-mapping docs, videos, and an interactive getting-started
  example at `curobo/examples/getting_started/feature_mapping.py`.
- Add repository-level `AGENTS.md` guidance for coding agents, covering cuRobo
  development, testing, Python/CUDA, naming, and documentation conventions to
  make agent-assisted contributions easier and more consistent.
- Add polygon-face mesh construction with quad triangulation support.
- Add compact mapper TSDF block checkpointing. `Mapper.save_blocks()`,
  `Mapper.load_blocks()`, and `Mapper.import_blocks()` persist active sparse
  TSDF/RGB/feature blocks with metadata, validate target compatibility, and
  rebuild hash state when importing into an empty mapper.
- Demonstrate mapper block checkpoint save/resume in the getting-started
  volumetric mapping example.
- Add LiDAR range-image integration for the mapper. `LidarObservation`
  represents batched range, RGB, optional feature grids, poses, valid ranges,
  and elevation bounds; `MapperCfg` now exposes LiDAR image/support settings,
  and `Mapper.integrate(lidar_observation=...)` fuses LiDAR TSDF, RGB, and
  feature observations.
- Add `lidar_volumetric_mapping.py`, a mapper reference example for the
  targeted Oxford Spires LiDAR sequence with optional C-RADIO feature fusion
  and Hugging Face CLI setup plus sequence-only download commands.
- Add `live_volumetric_mapping_mpc.py`, a live RGB-D TSDF/ESDF mapping
  reference example with Franka MPC using a RealSense backend.

### Bug Fixes & Misc.
- Fix Levenberg–Marquardt IK step acceptance in Python and C++ to reject
  invalid or worsening steps and preserve the accepted objective after
  rejected updates. Make joint-limit costs consistent with their residual
  derivatives.
- Make IK retargeting accept feasible approximate link targets, reject
  infeasible initialization, and hold the previous feasible pose when a
  local update remains infeasible after joint and velocity bound correction.
- Fix SDF pose refinement so CUDA graph warmup cannot overwrite the initial
  pose's cost and Jacobian through shared scratch buffers.
- Synchronize native Warp mesh construction before subsequent GPU queries.
- Refresh public API documentation, tutorials, and native export examples.
- Reduce GPU memory consumption for batched motion planning by 3x with
  batch-aware IK and TrajOpt seed defaults and a smaller interpolation buffer.
- Fix `MotionPlanner` and `BatchMotionPlanner` attachment-manager access so
  attached collision geometry is shared correctly across IK and TrajOpt.
- Fix batch-planner warmup to exercise both pose and c-space planning and
  correctly forward TrajOpt refinement settings.
- Fix scene obstacle pose and enable updates to use name-based routing without
  swallowing runtime errors or synchronizing GPU obstacle counts.
- Make TrajOpt interpolation capacity configurable through `MotionPlannerCfg`
  and report how to adjust buffer size or interpolation timestep when capacity
  is exceeded.
- Fix B-spline MPC command extraction to skip the start-boundary support window.
- Keep TrajOpt c-space solves on implicit seed goals to avoid changing goal-buffer
  structure when alternating with pose planning under CUDA graphs.
- Fix bug in LinearConnector that caused colliding joint configurations to be added to PRM.
- Improve CUDA kinematics kernels two-phase local/cumulative transform computation, and fused
  Jacobian-gradient backward while preserving the saved cumulative-transform
  autograd contract.
- Update ``wp.torch`` calls to ``wp.device_from_torch`` as warp has changed api in 1.13.
- Make num_cameras, feature_grid, grid_size as compile time constants in mapper kernels.
- Fix inverse_kinematics differential example.
- Fix `RobotBuilder.save()` emitting runtime-only fields
  (`load_collision_spheres`, `num_envs`) that caused duplicate-kwarg
  `TypeError` when the saved YAML was reloaded via `RobotCfg.create`.
  `build_robot_model --test` now roundtrips through `Kinematics` + FK.
- Fix mapper block allocation and storage bugs found while exercising
  non-default block sizes and feature-grid integration.
- Fix `BlockSparseRaycastPoseRefiner` so its tiled ray-SDF alignment kernel
  uses the integrator's actual TSDF kernel specialization instead of always
  falling back to default block-size samplers.
- Add regression coverage for mapper kernel factories, block integration,
  feature grids, feature matching, generated observations, and multi-camera
  behavior.
- Add a guard to `MPCSolverCfg` creation: `interpolation_steps` must be `4`;
  use `optimization_dt` to change the command rate.
- Export `ToolPoseCriteria` from `curobo.types`.
- Cleaned up internal _src package initializers by replacing barrel imports with concrete module
  imports, leaving only the runtime backend selector as a non-marker initializer.
- Validate kinematics c-space and lock-joint names against parser actuated
  and mimic joint names, preserving explicit c-space-only lock joints for full
  joint-state reconstruction.
- Fix mesh obstacle SDF queries so small meshes do not report false-positive
  collisions for far-away spheres whose radius exceeds the mesh AABB query cap.
- Split mapper camera and LiDAR projective integration paths, including
  camera/LiDAR-specific kernel factories, frustum-decay support, integration
  stats, and focused regression tests for block checkpointing and LiDAR
  projection.
- Add `log_and_raise(..., exception_type=...)` so logging-backed validation can
  preserve `TypeError` for Python API misuse while keeping `ValueError` as the
  default.

### Breaking Changes
- Re-export native IK artifacts to include the updated LM objective-update
  kernel and manifest entry.
- `MapperCfg` now requires `image_height` and `image_width` so the
  voxel-project scratch buffer can be allocated during mapper construction.
- `MapperCfg.block_size`, `BlockSparseTSDFCfg.block_size`,
  `BlockSparseTSDFIntegratorCfg.block_size`, and
  `BlockSparseESDFIntegratorCfg.block_size` are regular dataclass fields
  instead of read-only properties backed by `BLOCK_SIZE`. Config equality,
  hashing, and repr now include `block_size`.
- `MapperCfg.block_size` now defaults to `8` instead of `4`. Set
  `block_size=4` explicitly to preserve the previous `MapperCfg` default.
- `Mapper.extract_mesh()` no longer accepts the `approximate` argument and now
  always returns triangle-soup topology. Its `refine_iterations` default changes
  from `2` to `0`.
- `constants.BLOCK_SIZE` is removed. Use `cfg.block_size` for mapper
  configuration or `constants.REFERENCE_BLOCK_SIZE` for allocation scaling.
- `MapperCfg.rgb_scale`, `MapperCfg.block_fill_ratio`, and
  `integration_method` are removed. Voxel-project is now the only TSDF
  integration backend; the old `sort_filter` integration path and
  `SortFilterIntegrator` are gone.
- `Mapper.extract_occupied_voxels()` now defaults to `surface_only=True`
  and returns an `OccupiedVoxels` object instead of tuple-like outputs.
  Use `.centers`, `.colors_uint8()`, `.features()`, and `len(voxels)`.
- `Mapper.get_matching_feature_voxels()` now returns `MatchedVoxels`.
  Code that accessed matched voxel fields directly should use
  `matched.voxels`, for example `matched.voxels.centers`.
- Raw mapper RGB storage `tsdf.data.block_rgb` is removed. Use
  `tsdf.data.block_grid_rgb`, shaped
  `(max_blocks, color_grid_size ** 3, 4)`, with fp16 normalized RGBW
  accumulators. `use_color_grid` and `has_color_grid` are also removed; the
  color grid is always present and `color_grid_size` defines its resolution.
  `block_features` and `block_feature_weight` remain fp16 and are now shaped
  `(max_blocks, feature_block_grid_size ** 3, feature_dim)` and
  `(max_blocks, feature_block_grid_size ** 3)`, respectively. Upcast to
  `float()` before doing arithmetic on them directly.
- Mapper block checkpoint schema `1.0` stores `block_grid_rgb` and includes
  both `color_grid_size` and `feature_block_grid_size` in metadata. Earlier
  checkpoint schemas, including checkpoints that contain only `block_rgb`,
  are not supported.
- Direct imports from removed internal mapper kernel modules such as
  `wp_hash`, `wp_coord`, `wp_raycast`, and `wp_raycast_common` must move to
  the per-instance kernel factory accessors.
- Direct imports from the old internal mapper camera projective modules
  `builder_integrate` and `wp_integrate_voxel_project` must move to
  `builder_camera_integrate` and `wp_integrate_camera_project`.
- `Mapper.integrate(observation=...)` is deprecated. Use
  `Mapper.integrate(camera_observation=...)` or
  `Mapper.integrate(lidar_observation=...)` for keyword calls. Positional
  `Mapper.integrate(obs)` remains supported.
- Remove unused `PoseCostMetric` and `update_pose_cost_metric` solver APIs;
  the downstream cost manager did not consume the metric, so the API was
  effectively a no-op.

## Version 0.8.0

### New Features
- Bring features from cuRoboV2 research: https://arxiv.org/abs/2603.05493
- Major refactor to a flat, inheritance-free architecture (curobov2). Introduce
  `Optimizer` (`curobo._src.optim.optimizer_protocol.Optimizer`) and `Rollout`
  (`curobo._src.rollout.rollout_protocol.Rollout`) `typing.Protocol`s; the
  optimizer stack (MPPI, evolution strategies, gradient descent, L-BFGS,
  L-SR1, CG), cost manager, rollout, and solver layers are now standalone
  classes composed rather than inherited. CUDA graph support is a constructor
  parameter (`use_cuda_graph`) instead of a mixin/subclass.
- Reorganise implementation under `curobo._src/` with clear module boundaries
  (`types`, `geom`, `motion`, `solver`, `rollout`, `optim`, `cost`,
  `perception`, `transition`, `graph_planner`).
- New `MotionPlanner` / `MotionPlannerCfg` built on flat composition, with
  first-class batch planning (`max_batch_size`, `multi_env`, `max_goalset`)
  and batched grasp planning.
- New tool-frame abstractions: `Pose`, `GoalToolPose`, and `SequenceToolPose`.
  `MotionPlanner.plan_pose` now takes
  `GoalToolPose.from_poses({tool_frame: Pose(...)}, ordered_tool_frames=...)`
  for multi-tool targets.
- New `curobo._src.perception.mapper.Mapper` subsystem: block-sparse TSDF with
  primitive stamping (`update_static_obstacles`) and ESDF extraction
  (`compute_esdf`). The resulting `VoxelGrid` can be passed directly to motion
  planning for voxel-based collision checking. Includes batched depth-image
  filtering and batched cameras for multi-camera / multi-env fusion.
- Add `ActionSeedManager` to centralise action seed generation and preparation
  for reach tasks, removing per-task duplication.
- Add CPU backend for `Pose`.
- Add self-collision debugger script.
- Benchmark overhaul: minimal refactored motion-plan / IK / cost-gradient
  benchmarks,
  and unit-tagged result keys (`time_ms`, `time_per_sample_ms`, `memory_mb`)
  in `benchmark/cost_gradient_benchmark.py`.

### BugFixes & Misc.
- Fix bug in LBFGS where buffers were not reinitialized upon change in history.
- Make global_cumul_mat be 4,3 instead of 4,4.
- Fix bug in lbfgs reduction.
- Add support for odd number of interpolation steps with bspline.
- Add graph planner support for bspline trajopt.
- Add warp is finite check in mesh collision checking kernels. If a non finite sphere is given, then
distance is reported as zero.
- When batch size is less than max per block, kinematics kernels now only launch threads to compute
batch size instead of launching a full block.

### Breaking Changes
- Major refactor breaks most existing api.


## Version 0.7.7

### New Features
- Add cpu support for types.math.Pose
- Add cdist fallback for robot segmentation when triton is not available. Requires half the memory.

### BugFixes & Misc.
- Fix bug in LBFGS where buffers were not reinitialized upon change in history.
- Isaac Sim 4.5 support for examples. All but one example works now. ``load_all_robots.py`` does
not work correctly.
- Fix bug in jerk gradient calculation. Improves convergence in trajectory optimization. Multi-arm
reacher is slightly improved (see isaac sim example).


## Version 0.7.6

### Changes in Default Behavior
- Acceleration and Jerk in Output trajectory from motion_gen is not filtered. Previously, this was
filtered with a sliding window to remove aliasing artifacts. To get previous behavior, set
`filter_robot_command=True` in `MotionGenConfig.load_from_robot_config()`.
- Terminal action for motion planning is now fixed from initial seed. This improves accuracy (10x).
To get previous behavior, set `trajopt_fix_terminal_action=True` and also
`trajopt_js_fix_terminal_action=True` in `MotionGenConfig.load_from_robot_config()`.
- Introduce higher accuracy weights for IK in `gradient_ik_autotune.yml`. To use old file,
pass `gradient_ik_file='gradient_ik.yml'` in `MotionGenConfig.load_from_robot_config()`. Similarly
for IKSolver, pass `gradient_file='gradient_ik.yml'` in `IKSolverConfig.load_from_robot_config()`.

### New Features
- Add fix terminal action in quasi-netwon solvers. This keeps the final action constant (from
initial seed) and only optimizing for the remaining states. Improved accuracy in
reaching targets (10x improvement for Cartesian pose targets and exact reaching for joint position
targets).


### BugFixes & Misc.

- Fix bug (opposite sign) in gradient calculation for jerk. Trajectory optimizaiton generates
shorter motion time trajectories.
- Fix numerical precision issues when calculating linear interpolated seeds by copying terminal
state to final action of trajectory after interpolation.


## Version 0.7.5

### Changes in Default Behavior
- Remove explicit global seed setting for numpy and random. To enforce deterministic behavior,
use `np.random.seed(2)` and `random.seed(2)` in your program.
- geom.types.VoxelGrid now uses a different algorithm to calculate number of voxels per dimension
and also to compute xyz locations in a grid. This new implementation matches implementation in
nvblox.

### New Features
- Add pose cost metric to MPC to allow for partial pose reaching.
- Update obstacle poses in cpu reference with an optional flag.
- Add planning to grasp API in ``MotionGen.plan_grasp`` that plans a sequence of motions to grasp
an object given grasp poses. This API also provides args to disable collisions during the grasping
phase.
- Constrained planning can now use either goal frame or base frame at runtime.

### BugFixes & Misc.
- Fixed optimize_dt not being correctly set when motion gen is called in reactive mode.
- Add documentation for geom module.
- Add descriptive api for computing kinematics.
- Fix cv2 import order in isaac sim realsense examples.
- Fix attach sphere api mismatch in ``TrajOptSolver``.
- Fix bug in ``get_spline_interpolated_trajectory`` where
numpy array was created instead of torch tensor.
- Fix gradient bug when sphere origin is exactly at face of a cuboid.
- Add support for parsing Yaml 1.2 format with an updated regex for scientific notations.
- Move to yaml `SafeLoader` from `Loader`.
- Graph search checks if a node exists before attempting to find a path.
- Fix `steps_max` becoming 0 when optimized dt has NaN values.
- Clone `MotionGenPlanConfig` instance for every plan api.
- Improve sphere position to voxel location calculation to match nvblox's implementation.
- Add self collision checking support for spheres > 1024 and number of checks > 512 * 1024.
- Fix gradient passthrough in warp batch transform kernels.
- Remove torch.Size() initialization with device kwarg.

## Version 0.7.4

### Changes in Default Behavior

- Cuda graph capture of optimization iterations resets solver before recording.
- ``join_path(a, b)`` now requires ``a`` to not have a trailing slash to make the file compatible with Windows.
- Drop examples support for Isaac Sim < 4.0.0.
- asset_root_path can be either empty string or None.
- Order of variables in ``SelfCollisionKinematicsConfig`` has changed. Unused variables
moved to bottom.
- Remove requirement of warmup for using ``offset_waypoint`` in ``PoseCost``.

### New Features

- Interpolated metrics calculation now recreates cuda graph if interpolation steps exceed existing buffer size.
- Add experimental ``CUDAGraph.reset`` usage as ``cuda>=12.0`` is not crashing when an existing captured CUDAGraph is freed and recaptured with new memory pointers. Try this experimental feature by
setting an environment variable ``export CUROBO_TORCH_CUDA_GRAPH_RESET=1``. This feature will allow for changing the problem type in ``motion_gen`` and ``ik_solver`` without requiring recreation of the class.
- Add partial support for Windows.
- Add Isaac Sim 4.0.0 docker support.
- Examples now work with Isaac Sim 4.0.0.
- Add XRDF support.
- Add curobo.types.file_path.ContentPath to store paths for files representing robot and world. This
improves development on top of cuRobo with custom robots living external of cuRobo library.
- Add attach external objects to robot link API to CudaRobotModel.
- Add MotionGenStatus.DT_EXCEPTION to report failures due to trajectory exceeding user specified
maximum trajectory dt.
- Add reading of end-effector mesh if available when rendering trajectory with ``UsdHelper``, also
supports goalset rendering.
- Kinematics module (`curobo.cuda_robot_model`) has complete API documentation.

### BugFixes & Misc.

- Minor documentation fixes to install instructions.
- Add support for older warp versions (<1.0.0) as it's not possible to run older isaac sim with newer warp versions.
- Add override option to mpc dataclass.
- Fix bug in ``PoseCost.forward_pose()`` which caused ``torch_layers_example.py`` to fail.
- Add warp constants to make module hash depend on robot dof, for modules that generate runtime
warp kernels. This fixes issues using cuRobo in isaac sim.
- Add ``plan_config.timeout`` check to ``plan_single_js()``.
- Recreation of interpolation buffer now copies the joint names from raw trajectory.
- Fix bug in running captured cuda graph on deleted memory pointers
when getting metrics on interpolated trajectory
- Change order of operations in cuda graph capture of particle opt to get correct results
during graph capture phase.
- Franka Panda now works in Isaac Sim 4.0.0. The fix was to add inertial parameters to all links in
the urdf.
- Create new instances of rollouts in wrap classes to ensure cuda graph rollouts are not
accidentally used in other pipelines.
- Add cuda graph check for ``get_metrics``.
- Remove aligned address assumption for float arrays inside kernel (local memory).
- Add check for existing warp kernel in a module before creating a new one to avoid corruption of
existing cuda graphs.

## Version 0.7.3

### New Features
- Add start state checks for world collision, self-collision, and joint limits.
- Add finetune with dt scaling for `motion_gen.plan_single_js` to get more time optimal
trajectories in joint space planning.
- Improve joint space planning convergence, now succeeds in more planning problems with higher
accuracy.

### Changes in default behavior
- Some warp kernels are now compiled based on runtime parameters (dof), causing a slowdown in load
time for motion_gen. To avoid this slowdown, add an environment variable `CUROBO_USE_LRU_CACHE=1`
which will cache the runtime generated kernels.

### BugFixes & Misc.
- Fix bug in evaluator to account for dof maximum acceleration and jerk.
- Add unit test for different acceleration and jerk limits.
- Add a check in self-collision kernels to avoid computing over inactive threads.
- Add `link_poses` as an additional property to kinematics to be more descriptive.
- Add `g_dim` check for `int` in batched planning.
- Add `link_poses` for motion_gen.warmup() in batch planning mode.
- Add `link_poses` as input to `batch_goalset`.
- Add finetune js trajopt solver.
- Pass raw velocity, acceleration, and jerk values to dt computation function to prevent
interpolation errors from causing out of joint limit failures
- Add `finetune_js_dt_scale` with a default value > 1.0 as joint space trajectories are
time optimal in sparse obstacle environments.
- Add note on deterministic behavior to website. Use lbfgs history < 12 for deterministic
optimization results.
- Add warning when adding a mesh with the same name as in existing cache.
- Remove warmup for batch motion gen reacher isaac sim example.
- Fix python examples in getting started webpage.
- Refactor warp mesh query kernels to use a `wp.func` for signed distance queries.

## Version 0.7.2

### New Features
- Significant improvements for generating slow trajectories. Added re-timing post processing to
slow down optimized trajectories. Use `MotionGenPlanConfig.time_dilation_factor<1.0` to slow down a
planned trajectory. This is more robust than setting `velocity_scale<1.0` and also allows for
changing the speed of trajectories between planning calls
- `curobo.util.logging` adds `logger_name` as an input, enabling use of logging api with other
packages.

### Changes in default behavior
- Move `CudaRobotModelState` from `curobo.cuda_robot_model.types` to
`curobo.cuda_robot_model.cuda_robot_model`
- Activation distance for bound cost in now a ratio instead of absolute value to account for very
small range of joint limits when `velocity_scale<0.1`.
- `TrajResult` is renamed to `TrajOptResult` to be consistent with other solvers.
- Order of inputs to `get_batch_interpolated_trajectory` has changed.
- `MpcSolverConfig.load_from_robot_config` uses `world_model` instead of `world_cfg` to be
consistent with other wrappers.

### BugFixes & Misc.
- Fix bug in `MotionGen.plan_batch_env` where graph planner was being set to True. This also fixes
isaac sim example `batch_motion_gen_reacher.py`.
- Add `min_dt` as a parameter to `MotionGenConfig` and `TrajOptSolverConfig` to improve readability
and allow for having smaller `interpolation_dt`.
- Add `epsilon` to `min_dt` to make sure after time scaling, joint temporal values are not exactly
at their limits.
- Remove 0.02 offset for `max_joint_vel` and `max_joint_acc` in `TrajOptSolver`
- Bound cost now scales the cost by `1/limit_range**2` when `limit_range<1.0` to be robust to small
joint limits.
- Added documentation for `curobo.util.logging`, `curobo.wrap.reacher.motion_gen`,
`curobo.wrap.reacher.mpc`, and `curobo.wrap.reacher.trajopt`.
- When interpolation buffer is smaller than required, a new buffer is created with a warning
instead of raising an exception.
- `torch.cuda.synchronize()` now only synchronizes specified cuda device with
`torch.cuda.synchronize(device=self.tensor_cfg.device)`
- Added python example for MPC.

## Version 0.7.1

### New Features
- Add mimic joint parsing and optimization support. Check `ur5e_robotiq_2f_140.yml`.
- Add `finetune_dt_scale` as a parameter to `MotionGenPlanConfig` to dynamically change the
time-optimal scaling on a per problem instance.
- `MotionGen.plan_single()` will now try finetuning in a for-loop, with larger and larger dt
until convergence. This also warm starts from previous failure.
- Add `high_precision` mode to `MotionGenConfig` to support `<1mm` convergence.

### Changes in default behavior
- collision_sphere_buffer now supports having offset per link. Also, collision_sphere_buffer only
applies to world collision while self_collision_buffer applies for self collision. Previously,
self_collision_buffer was added on top of collision_sphere_buffer.
- `TrajEvaluatorConfig` cannot be initialized without dof as now per-joint jerk and acceleration
limits are used. Use `TrajEvaluatorConfig.from_basic()` to initialize similar to previous behavior.
- `finetune_dt_scale` default value is 0.9 from 0.95.

### BugFixes & Misc.
- Fix bug in `WorldVoxelCollision` where `env_query_idx` was being overwritten.
- Fix bug in `WorldVoxelCollision` where parent collision types were not getting called in some
cases.
- Change voxelization dimensions to include 1 extra voxel per dim.
- Added `seed` parameter to `IKSolverConfig`.
- Added `sampler_seed` parameter `RolloutConfig`.
- Fixed bug in `links_goal_pose` where tensor could be non contiguous.
- Improved `ik_solver` success by removing gaussian projection of seed samples.
- Added flag to sample from ik seeder instead of `rollout_fn` sampler.
- Added ik startup profiler to `benchmark/curobo_python_profile.py`.
- Reduced branching in Kinematics kernels and added mimic joint computations.
- Add init_cache to WorldVoxelCollision to create cache for Mesh and Cuboid obstacles.
- `TrajEvaluator` now uses per-joint acceleration and jerk limits.
- Fixed regression in `batch_motion_gen_reacher.py` example where robot's position was not being
set correctly.
- Switched from smooth l2 to l2 for BoundCost as that gives better convergence.
- `requires_grad` is explicitly stored in a varaible before `tensor.detach()` in warp kernel calls
as this can get set to False in some instances.
- Fix dt update in `MotionGen.plan_single_js()` where dt was not reset after finetunestep, causing
joint space planner to fail often.
- Improve joint space planner success by changing smooth l2 distance cost to l2 distance. Also,
added fallback to graph planner when linear path is not possible.
- Retuned weigths for IKSolver, now 98th percentile accuracy is 10 micrometers wtih 16 seeds
(vs 24 seeds previously).
- Switch float8 precision check from `const` to macro to avoid compile errors in older nvcc, this
fixes docker build issues for isaac sim 2023.1.0.

## Version 0.7.0
### Changes in default behavior
- Increased default collision cache to 50 in RobotWorld.
- Changed `CSpaceConfig.position_limit_clip` default to 0 as previous default of 0.01 can make
default start state in examples be out of bounds.
- MotionGen uses parallel_finetune by default. To get previous motion gen behavior, pass
`warmup(parallel_finetune=False)` and `MotionGenPlanConfig(parallel_finetune=False)`.
- MotionGen loads Mesh Collision checker instead of Primitive by default.
- UR10e and UR5e now don't have a collision sphere at tool frame for world collision checking. This
sphere is only active for self collision avoidance.
- With torch>=2.0, cuRobo will use `torch.compile` instead of `torch.jit.script` to generate fused
kernels. This can take several seconds during the first run. To enable this feature, set
environment variable `export CUROBO_TORCH_COMPILE_DISABLE=0`.

### Breaking Changes
- Renamed `copy_if_not_none` to `clone_if_not_none` to be more descriptive. Now `copy_if_not_none`
will try to copy data into reference.
- Renamed `n_envs` in curobo.opt module to avoid confusion between parallel environments and
parallel problems in optimization.
- Added more inputs to pose distance kernels. Check `curobolib/geom.py`.
- Pose cost `run_vec_weight` should now be `[0,0,0,0,0,0]` instead of `[1,1,1,1,1,1]`
- ``max_distance`` is now tensor from ``float`` and is an input to collision kernels.
- Order of inputs to ``SweptSdfMeshWarpPy`` has changed.


### New Features
- Add function to disable and enable collision for specific links in KinematicsTensorConfig.
- Add goal index to reacher results to return index of goal reached when goalset planning.
- Add locked joint state update api in MotionGen class.
- Add goalset warmup padding to handle varied number of goals during goalset planning and also when
calling plan_single after warmup of goalset.
- Add new trajopt config to allow for smooth solutions at slow speeds (`velocity_scale<=0.25`).
Also add error when `velocity_scale<0.1`.
- Add experimental robot image segmentation module to enable robot removal in depth images.
- Add constrained planning mode to motion_gen.
- Use `torch.compile` to leverage better kernel fusion in place of `torch.jit.script`.
- Significantly improved collision computation for cuboids and meshes. Mesh collision checker is
now only 2x slower than cuboid (from 5x slower). Optimization convergence is also improved.
- LBFGS kernels now support ``history <= 31`` from ``history <= 15``.
- 2x faster LBFGS kernel that allocates upto 68kb of shared memory, preventing use in CUDA devices
with compute capability ``<7.0``.
- On benchmarking Dataset, Planning time is now 42ms on average from 50ms. Higher quality solutions
are also obtained.
- Add ``WorldCollisionVoxel``, a new collision checking implementation that uses a voxel grid
of signed distances (SDF) to compute collision avoidance metrics. Documentation coming soon, see
``benchmark/curobo_voxel_benchmark.py`` for an example.
- Add API for ESDF computation from world representations, see
``WorldCollision.get_esdf_in_bounding_box()``.
- Add partial support for isaac sim 2023.1.1. Most examples run for UR robots. `Franka Panda` is
unstable.

### BugFixes & Misc.
- refactored wp.index() instances to `[]` to avoid errors in future releases of warp.
- Fix bug in gaussian transformation to ensure values are not -1 or +1.
- Fix bug in ik_solver loading ee_link_name from argument.
- Fix bug in batch_goalset planning, where pose cost was selected as GOALSET instead of
BATCH_GOALSET.
- Added package data to also export `.so` files.
- Fixed bug in transforming link visual mesh offset when reading from urdf.
- Fixed bug in MotionGenPlanConfig.clone() that didn't clone the state of parallel_finetune.
- Increased weighting from 1.0 to 10.0 for optimized_dt in TrajEvaluator to select shorter
trajectories.
- Improved determinism by setting global seed for random in `graph_nx.py`.
- Added option to clear obstacles in WorldPrimitiveCollision.
- Raise error when reference of tensors change in MotionGen, IKSolver, and TrajOpt when cuda graph
is enabled.
- plan_single will get converted to plan_goalset when a plan_goalset was used to initialize cuda
graph.
- plan_goalset will pad for extra goals when called with less number of goal than initial creation.
- Improved API documentation for Optimizer class.
- Set `use_cuda_graph` to `True` as default from `None` in `MotionGenConfig.load_from_robot_config`
- Add batched mode to robot image segmentation, supports single robot multiple camera and batch
robot batch camera.
- Add `log_warn` import to `arm_reacher.py`
- Remove negative radius check in self collision kernel to allow for self collision checking with
spheres of negative radius.
- Added `conftest.py` to disable `torch.compile` for tests.
- Added UR5e robot with robotiq gripper (2f-140) with improved sphere model.
- Fix bug in aarch64.dockerfile where curobo was cloned to wrong path.
- Fix bug in aarch64.dockerfile where python was used instead of python3.
- Remove unused variables in kernels.
- Added ``pybind11`` as a dependency as some pytorch dockers for Jetson do not have this installed.
- Fix incorrect dimensions in ``MotionGenResult.success`` in ``MotionGen.plan_batch()`` when
trajectory optimization fails.
- Added unit tests for collision checking functions.
- Fix bug in linear interpolation which was not reading the new ``optimized_dt`` to interpolate
velocity, acceleration, and jerk.
- Remove torch.jit.script wrapper for lbfgs as it causes TorchScript error if history is different
between trajopt and finetune_trajopt.


### Known Bugs (WIP)
- `Franka Panda` robot loading from urdf in isaac sim 2023.1.1 is unstable.

## Version 0.6.2
### New Features
- Added support for actuated axis to be negative (i.e., urdf joints with `<axis xyz="0 -1 0"/>` are
now natively supported).
- Improved gradient calculation to account for terminal state. Trajectory optimization can reach
within 1mm of accuracy (median across 2600 problems at 0.017mm).
- Improved estimation of previous positions based on start velocity and acceleration. This enables
Trajectory optimization to optimize from non-zero start velocity and accelerations.
- Added graph planner and finetuning step to joint space planning (motion_gen.plan_single_js). This
improves success and motion quality when planning to reach joint space targets.
- Added finetuning across many seeds in motion_gen, improving success rate and motion quality.
- Add urdf support to usd helper to export optimization steps as animated usd files for debugging
motion generation. Check `examples/usd_examples.py` for an example.
- Retuned weights for IK and Trajectory optimization. This (+ other fixes) significantly improves
pose reaching accuracy, IK accuracy improves by 100x (98th percentile < 10 micrometers) and motion
generation median at 0.017mm (with). IK now solves most problems with 24 seeds (vs 30 seeds prev.).
Run `benchmark/ik_benchmark.py` to get the latest results.
- Added `external_asset_path` to robot configuration to help in loading urdf and meshes from an
external directory.


### BugFixes & Misc.
- Update nvblox wrappers to work with v0.0.5 without segfaults. Significantly improves stability.
- Remove mimic joints in franka panda to maintain compatibility with Isaac Sim 2023.1.0 and
2022.2.1
- Cleanup docker scripts. Use `build_docker.sh` instead of `build_dev_docker.sh`. Added isaac sim
development docker.
- Fixed bug in backward kinematics kernel, helped improve IK and TO pose reaching accuracy..
- Changed `panda_finger_joint2` from `<axis xyz="0 1 0"/>`
 to `<axis xyz="0 -1 0"/>` in `franka_panda.urdf` to match real robot urdf as cuRobo now supports
 negative axis.
- Changed benchmarking scripts to use lock joint state of [0.025,0.025] for mpinets dataset.
- Added scaling of mesh to Mesh.get_trimesh_mesh() to help in debugging mesh world.
- Improved stability and accuracy of MPPI for MPC.
- Added NaN checking in STOMP covariance computation to account for cases when cholesky decomp
fails.
- Added ground truth collision check validation in `benchmarks/curobo_nvblox_benchmark.py`.

### Performance Regressions
- cuRobo now generates significantly shorter paths then previous version. E.g., cuRobo obtains
2.2 seconds 98th percentile motion time on the 2600 problems (`benchmark/curobo_benchmark.py`),
where previously it was at 3 seconds (1.36x quicker motions). This was obtained by retuning the
weights and slight reformulations of trajectory optimization. These changes have led to a slight
degrade in planning time, 20ms slower on 4090 and 40ms on ORIN MAXN. We will address this slow down
in a later release. One way to avoid this regression is to set `finetune_dt_scale=1.05` in
`MotionGenConfig.load_from_robot_config()`.


## Version 0.6.1

- Added changes to `examples/isaac_sim` to support Isaac Sim 2023.1.0
- Added dockerfiles and notes to run cuRobo from a docker
- Minor cleanup of examples
- Added option to generate log with UsdHelper from URDF file (check `examples/usd_example.py`)
- Fix typos in robot sphere generation tutorial (thanks @cedricgoubard)

## Version 0.6.0

- First version of CuRobo.
