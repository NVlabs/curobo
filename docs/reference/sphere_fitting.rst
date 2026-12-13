.. _sphere_fitting_note:

Fitting Spheres to Geometry
==================================

cuRobo represents robots and grasped objects as sets of spheres for collision checking.
This page describes the available sphere fitting techniques.

.. _attach_object_note:

Use Cases
----------

- **Grasped objects**: During pick-and-place, the grasped object must be checked for collisions
  with the world. cuRobo approximates it as spheres and attaches them to the robot's kinematic
  model.
- **Robot links**: Robot geometry is approximated with spheres for self-collision and world
  collision checking. See :ref:`tutorial_build_robot_model` for configuring robot spheres.

Entry Point
-----------

The main function is :func:`curobo.sphere_fit.fit_spheres_to_mesh`:

.. code-block:: python

   from curobo.sphere_fit import fit_spheres_to_mesh, SphereFitType
   import trimesh

   mesh = trimesh.load("my_object.obj")

   # Automatic sphere count with default density
   result = fit_spheres_to_mesh(mesh)

   # Explicit sphere count
   result = fit_spheres_to_mesh(mesh, num_spheres=50)

   # With quality metrics
   result = fit_spheres_to_mesh(mesh, compute_metrics=True)
   print(f"Coverage: {result.metrics.coverage:.2%}, Protrusion: {result.metrics.protrusion:.2%}")

.. list-table:: Parameters
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Description
   * - ``num_spheres``
     - Number of spheres to fit. When ``None``, estimated automatically from
       bounding-box volume and ``sphere_density``.
   * - ``sphere_density``
     - Density multiplier for auto sphere count (default ``1.0``).
       ``2.0`` doubles the count, ``0.5`` halves it. Range: ``0.1`` -- ``10.0``.
   * - ``fit_type``
     - Fitting algorithm (default ``MORPHIT``). See below.
   * - ``surface_radius``
     - Radius for surface-sampled spheres. Only affects ``SURFACE`` fit type.
   * - ``iterations``
     - Optimization iterations for ``MORPHIT`` (default ``200``).
   * - ``cluster_iterations``
     - Centroid update iterations for ``CLUSTER`` (default ``8``).
   * - ``voxel_size``
     - Mesh voxelization pitch in metres for ``CLUSTER``. ``None`` selects an
       automatic pitch from the mesh bounds and sphere count.
   * - ``compute_metrics``
     - When ``True``, populates quality metrics on the result.
   * - ``clip_plane``
     - Half-plane constraint ``((nx, ny, nz), offset)`` in mesh-local coordinates.
       Spheres that cross the plane are penalised during MorphIt optimization and
       hard-clamped afterwards.  Useful for keeping base-link spheres from
       protruding into a mounting surface.


Fit Types
----------

cuRobo provides four methods via :class:`curobo.sphere_fit.SphereFitType`:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Type
     - Description
   * - ``SURFACE``
     - Samples the mesh surface evenly with fixed-radius spheres. Fast fallback
       for thin or degenerate meshes.
   * - ``VOXEL``
     - Voxelizes the bounding box, filters by SDF to keep interior voxels, and
       assigns inscribed radii. Good for convex shapes.
   * - ``MORPHIT``
     - Initialises with ``VOXEL``, then runs Adam optimization to minimise
       coverage gaps and protrusion. Best quality, recommended default.
   * - ``CLUSTER``
     - Clusters filled occupied mesh cells and encloses each group with a
       variable-radius sphere. See :ref:`cluster_sphere_fitting` for the
       GPU-resident cell API and native runtime contract.

.. figure:: ../images/sphere_approx.png
   :width: 690
   :align: center

   Comparison of the three fit types on robot link meshes. From left to right:
   MORPHIT (pink), VOXEL (green), SURFACE (blue).

To visually compare the fit types interactively, run the comparison demo:

.. code-block:: bash

   python -m curobo.examples.reference.sphere_fit_comparison

This launches a `Viser <https://viser.studio>`_ viewer showing each fit type as a column of
coloured spheres next to the original mesh. You can customise the robot, links, and methods:

.. code-block:: bash

   python -m curobo.examples.reference.sphere_fit_comparison --robot franka.yml
   python -m curobo.examples.reference.sphere_fit_comparison --robot franka.yml --links panda_link0 panda_link7
   python -m curobo.examples.reference.sphere_fit_comparison --methods surface voxel morphit cluster

The demo includes all four methods by default. ``--num-spheres`` sets the common sphere
budget, and ``--cluster-iterations`` / ``--voxel-size`` configure Cluster.
``--save-image PATH`` saves the fitted geometry as a PNG. ``--headless`` requires
``--save-image`` and exits without starting Viser. ``--mesh PATH`` compares a mesh file
instead of robot links.

The fitting pipeline automatically handles degenerate cases:

- **Hollow/thin meshes**: Watertight meshes with extremely low fill ratio are replaced
  with their convex hull before fitting.
- **Fallback chain**: If the primary method produces no spheres, falls back to ``VOXEL``,
  then ``SURFACE``.


Result
-------

:class:`curobo.sphere_fit.SphereFitResult` contains:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Description
   * - ``centers``
     - Sphere centre positions, shape ``(N, 3)``.
   * - ``radii``
     - Sphere radii, shape ``(N,)``.
   * - ``num_spheres``
     - Number of fitted spheres.
   * - ``fit_time_s``
     - Wall-clock fitting time in seconds.

.. _cluster_sphere_fitting:

Cluster Sphere Fitting
----------------------

:class:`curobo.sphere_fit.ClusterSphereFitter` fits enclosing spheres to occupied cube
cells using farthest-point initialization, Lloyd centroid updates, and enclosing
per-cluster radii. It operates on float32 CUDA tensors without mesh construction or
SDF queries. ``SphereFitType.VOXEL`` uses an inscribed mesh-SDF fit.

Python Interface
~~~~~~~~~~~~~~~~

.. code-block:: python

   ClusterSphereFitter(max_points, max_spheres, iterations=8, device_cfg=DeviceCfg())
   fitter.fit(points, voxel_size, num_spheres=None, voxel_rotation=None, padding=0.0)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Contract
   * - ``max_points``, ``max_spheres``
     - Positive integer workspace capacities allocated at construction.
   * - ``iterations``
     - Nonnegative integer number of centroid updates.
   * - ``points``
     - Contiguous float32 CUDA ``(N, 3)`` cell centers in the output sphere frame.
   * - ``voxel_size``
     - Positive cube side length in metres, shared by all cells.
   * - ``num_spheres``
     - Any positive integer within ``max_spheres``; defaults to capacity.
       No power-of-two restriction.
   * - ``voxel_rotation``
     - Optional contiguous float32 CUDA ``(3, 3)`` orthonormal matrix; columns are
       cube axes in the point frame. Default identity.
   * - ``padding``
     - Nonnegative collision margin in metres, separate from the numerical rounding guard.

:class:`curobo.sphere_fit.ClusterSphereFitResult` contains device views owned by the fitter:

.. list-table:: Result Fields
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Contract
   * - ``spheres``
     - Float32 CUDA ``(num_spheres, 4)`` xyz/radius. Negative radius disables an empty group.
   * - ``status``
     - Int32 CUDA ``(1,)``. Zero means success; one means invalid or unrepresentable
       point/rotation values. All slots are disabled on failure.
   * - ``active_count``
     - Int32 CUDA ``(1,)``. At most ``min(N, num_spheres)``. Duplicate cells or empty
       groups can reduce this count.

Every input cell is assigned to one output group. Its complete cube is contained in
that group's sphere, subject to float32 precision. The enclosing radius uses the exact
farthest-corner formula and a scale-aware float32 rounding guard of at least one micrometre.
The fit covers supplied occupied cells; it does not reconstruct unseen geometry or fill
interior space. The caller selects any uncertainty or planning margin explicitly.

Calls are asynchronous, reuse GPU workspace, and must be serialized per fitter instance.
Result views are overwritten by the next call. CUDA graph capture is supported after warmup;
captured input addresses, counts, and scalar arguments remain fixed during replay.

Mesh Interface
~~~~~~~~~~~~~~

``fit_spheres_to_mesh(..., fit_type=SphereFitType.CLUSTER, cluster_iterations=8,
voxel_size=None)`` voxelizes the mesh surface, fills enclosed volume, and calls the same GPU
fitter. An explicit ``voxel_size`` controls resolution. The automatic pitch targets at least
4096 bounding-box cells, increases resolution with sphere count, and limits the longest
axis to approximately 128 cells. ``debug_info`` records pitch, voxel count, and preparation policy.

This convenience interface includes CPU voxelization, workspace construction, transfers,
and synchronization. Its fit time is different from GPU-resident fitting latency. Mesh
filling can change cavities, and the dispatcher's optional clip plane can remove or shrink
spheres, changing the full-cell coverage property.

Native Interface and Artifacts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``curobo_robot_runtime/cluster_sphere_fit.h`` exposes ``curobo::robot::ClusterSphereFitter``,
``ClusterSphereFitConfig``, and ``ClusterSphereFitView``. The native API consumes device
``float[N,3]`` centers and an optional row-major device rotation, and returns packed device
spheres plus status and active count. It uses the same Warp kernels as Python.

``cpp_runtime/robot/tools/export_cluster_sphere_fit.py`` accepts ``--arch SM_NUMBER`` or
``--device-json PATH``, and ``--output DIRECTORY``. It exports one generic kernel set with
runtime point and sphere counts. Python, PyTorch and Warp Python are export-time
dependencies; the C++ fitter loads the exported cubin directly with CUDA.

Quality Metrics
----------------

When ``compute_metrics=True``, the following fields are populated:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Metric
     - Description
   * - ``coverage``
     - Fraction of interior sample points covered by at least one sphere.
   * - ``protrusion``
     - Fraction of sphere-surface sample points outside the mesh.
   * - ``protrusion_dist_mean``
     - Mean distance (m) of protruding points to the mesh surface.
   * - ``protrusion_dist_p95``
     - 95th-percentile protrusion distance (m).
   * - ``surface_gap_mean``
     - Mean gap (m) from mesh surface samples to nearest sphere surface.
   * - ``surface_gap_p95``
     - 95th-percentile surface gap (m).
   * - ``max_uncovered_gap``
     - Maximum gap (m) from mesh surface to nearest sphere.
   * - ``volume_ratio``
     - Total sphere volume divided by mesh volume.

Inspecting Fit Quality
-----------------------

Pass ``--compute-metrics`` to the robot builder script to print a per-link
quality report after sphere fitting:

.. code-block:: bash

   python -m curobo.examples.getting_started.build_robot_model \
       --urdf robot.urdf --asset-path meshes/ --output robot.yml \
       --compute-metrics

The same metrics are available programmatically via
``builder.link_metrics`` (a dict of :class:`SphereFitMetrics`).


Clip Planes
------------

When a robot is mounted on a stand or bolted to the floor, base-link spheres
may protrude into the mounting surface.  Pass ``--clip-link`` to prevent this:

.. code-block:: bash

   python -m curobo.examples.getting_started.build_robot_model \
       --urdf robot.urdf --asset-path meshes/ --output robot.yml \
       --clip-link base_link z 0.0

This adds a half-plane constraint during MorphIt optimization (as a
differentiable loss term) and applies a hard clamp after fitting, so no sphere
on ``base_link`` extends below ``z=0`` in link-local coordinates.  The flag can
be repeated for multiple links.

Programmatically, pass ``clip_links`` to :meth:`RobotBuilder.fit_collision_spheres`:

.. code-block:: python

   builder.fit_collision_spheres(clip_links={"base_link": ("z", 0.0)})


Geometry Helper
----------------

Individual geometry objects also provide a convenience method for sphere fitting:

.. code-block:: python

   from curobo.scene import Capsule, Scene

   capsule = Capsule(
      name="capsule",
      radius=0.2,
      base=[0, 0, 0],
      tip=[0, 0, 0.5],
      pose=[0.0, 5, 0.0, 0.043, -0.471, 0.284, 0.834],
   )

   sph = capsule.get_bounding_spheres(num_spheres=500)
   Scene(sphere=sph).save_scene_as_mesh("bounding_spheres.obj")
