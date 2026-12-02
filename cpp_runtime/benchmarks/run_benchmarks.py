#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare inputs, run native IK/motion benchmarks, and aggregate their measured results."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ROBOTS = ("unitree_g1_29dof", "dual_ur10e", "franka")


def run(command: list[str], log: Path | None = None) -> str:
    """Run a checked subprocess from the checkout, optionally retaining its output."""
    if log is not None:
        with log.open("w") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return ""
    return subprocess.check_output(command, cwd=ROOT, text=True)


def sha256(path: Path) -> str:
    """Hash a file without loading large trajectory buffers into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_native(command: list[str], log: Path, profile: str | None) -> None:
    """Optionally trace the public-API calls after sustained warmup with Nsight Systems."""
    if profile is not None:
        command = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            f"--cuda-graph-trace={profile}",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--export=sqlite",
            "--force-overwrite=true",
            f"--output={log.with_suffix('')}_profile",
            *command,
            "--profile",
        ]
    run(command, log)


def save_json(path: Path, value: Any) -> None:
    """Write strict, human-readable JSON."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_provenance() -> dict[str, Any]:
    """Record the revision and actual runtime/exporter source content, including edits."""
    paths = run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "curobo",
            "cpp_runtime/robot",
        ]
    ).splitlines()
    hashes = {name: sha256(ROOT / name) for name in paths if (ROOT / name).is_file()}
    return {
        "commit": run(["git", "rev-parse", "HEAD"]).strip(),
        "status": run(["git", "status", "--short"]),
        "runtime_source_sha256": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
        "source_files": hashes,
    }


def write_values(stream: TextIO, values: Any) -> None:
    """Write one row of float32-compatible native input values."""
    stream.write(
        " ".join(format(float(value), ".9g") for value in np.asarray(values).ravel()) + "\n"
    )


def write_scene(stream: TextIO, boxes: list[dict[str, Any]]) -> None:
    """Write converted OBB geometry consumed by the native Scene API."""
    stream.write(f"{len(boxes)}\n")
    for box in boxes:
        write_values(stream, box["pose"] + box["dims"])


def scene_boxes(obstacles: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply the canonical benchmark's OBB conversion to all obstacle types."""
    from copy import deepcopy

    from curobo._src.geom.types import SceneCfg

    world = SceneCfg.create(deepcopy(obstacles)).get_obb_world()
    boxes = [{"pose": list(box.pose), "dims": list(box.dims)} for box in world.cuboid]
    return boxes


def motion_interpolation_buffer_size(num_knots: int) -> int:
    """Retain the 1,024-sample benchmark floor and fit the default native timestep range."""
    from curobo._src.types.spline_layout import SplineLayout

    return max(1024, SplineLayout(num_knots).dense_horizon(0.2, 0.025))


def export_artifact(
    config: Path,
    artifact: Path,
    source_hash: str,
    expansion: float = 0.0,
    motion_max_cuboids: int | None = None,
    num_knots: int = 16,
    max_ik_seeds: int = 32,
    target_device: Path | None = None,
) -> None:
    """Export fresh kernels or reuse an artifact with matching source and configuration hashes."""
    signature = {
        "source": source_hash,
        "config": sha256(config),
        "joint_limit_expansion": expansion,
        "num_knots": num_knots,
        "max_ik_seeds": max_ik_seeds,
    }
    if target_device is not None:
        from cpp_runtime.robot.tools.export_device import ExportDevice

        signature["target_device"] = ExportDevice.from_file(target_device).to_dict()
    export_options = {}
    if motion_max_cuboids is not None:
        export_options = {
            "max-cuboids": motion_max_cuboids,
            "max-capsules": 0,
            "max-cylinders": 0,
            "max-meshes": 0,
            "max-voxel-grids": 0,
            "interpolation-buffer-size": motion_interpolation_buffer_size(num_knots),
        }
        signature["export_options"] = export_options
    stamp = artifact / "benchmark_export.json"
    if stamp.exists() and json.loads(stamp.read_text()) == signature:
        return
    artifact.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {config.stem}", flush=True)
    run(
        [
            sys.executable,
            "cpp_runtime/robot/tools/export_robot.py",
            "--robot-config",
            str(config),
            "--out",
            str(artifact),
            "--max-ik-seeds",
            str(max_ik_seeds),
            "--max-trajopt-seeds",
            "4",
            "--joint-limit-expansion",
            str(expansion),
            "--num-knots",
            str(num_knots),
            *(["--target-device", str(target_device.resolve())] if target_device else []),
            *[
                part
                for name, value in export_options.items()
                for part in (f"--{name}", str(value))
            ],
        ],
        artifact / "export.log",
    )
    save_json(stamp, signature)


def prepare_motion(
    output: Path, limit: int, source_hash: str, num_knots: int = 16,
    target_device: Path | None = None,
) -> dict[str, Any]:
    """Freeze the complete corpus, exclusions, OBB inputs, and dataset-specific robot models."""
    from robometrics.file_structure import get_dataset_path

    datasets = {}
    max_cuboids = 0
    for name, filename in (("motion_benchmaker", "mb_set.yaml"), ("mpinets", "mpinets_set.yaml")):
        path = get_dataset_path() / filename
        with path.open() as stream:
            corpus = yaml.load(stream, Loader=yaml.CSafeLoader)
        records, excluded = [], []
        for scene, problems in corpus.items():
            for index, problem in enumerate(problems):
                identity = {"dataset": name, "scene": scene, "problem": index}
                if problem["collision_buffer_ik"] < 0:
                    excluded.append({**identity, "reason": "negative collision_buffer_ik"})
                    continue
                records.append(
                    {
                        **identity,
                        "start": problem["start"],
                        "goal_pose": problem["goal_pose"],
                        "boxes": scene_boxes(problem["obstacles"]),
                    }
                )
        if limit:
            records = records[:limit]
        max_cuboids = max(max_cuboids, max((len(row["boxes"]) for row in records), default=0))
        save_json(output / f"{name}_problems.json", records)
        save_json(output / f"{name}_excluded.json", excluded)
        input_path = output / f"{name}.txt"
        with input_path.open("w") as stream:
            stream.write(f"{len(records)}\n")
            for record in records:
                write_values(stream, record["start"])
                write_values(stream, record["goal_pose"]["position_xyz"])
                write_values(stream, record["goal_pose"]["quaternion_wxyz"])
                write_scene(stream, record["boxes"])
        config = yaml.safe_load((ROOT / "curobo/content/configs/robot/franka.yml").read_text())
        robot = config["robot_cfg"]
        robot["load_dynamics"] = True
        kin = robot["kinematics"]
        kin["collision_sphere_buffer"] = 0.0
        kin["collision_link_names"].remove("attached_object")
        kin["tool_frames"] = ["panda_hand"]
        if name == "mpinets":
            kin["lock_joints"] = {"panda_finger_joint1": 0.025, "panda_finger_joint2": 0.025}
        config_path = output / f"franka_{name}.yml"
        config_path.write_text(yaml.safe_dump(config))
        artifact = output / "artifacts" / name
        datasets[name] = {
            "input": str(input_path),
            "artifact": str(artifact),
            "config": str(config_path),
            "count": len(records),
            "excluded": len(excluded),
            "dataset_sha256": sha256(path),
            "input_sha256": sha256(input_path),
            "num_knots": num_knots,
            "interpolation_buffer_size": motion_interpolation_buffer_size(num_knots),
        }
    for dataset in datasets.values():
        dataset["max_cuboids"] = max_cuboids
        export_artifact(
            Path(dataset["config"]),
            Path(dataset["artifact"]),
            source_hash,
            expansion=0.2,
            motion_max_cuboids=max_cuboids,
            num_knots=num_knots,
            target_device=target_device,
        )
    return datasets


def align_joint_samples(
    samples: np.ndarray,
    sample_names: list[str],
    native_names: list[str],
    default_position: np.ndarray,
) -> np.ndarray:
    """Map sampled [B,D] joints into native order, filling omitted joints with model defaults."""
    if samples.shape[1] != len(sample_names) or default_position.shape != (len(native_names),):
        raise ValueError("joint sample/model dimensions do not match their joint names")
    indices = [native_names.index(name) for name in sample_names]
    result = np.broadcast_to(default_position, (samples.shape[0], len(native_names))).copy()
    result[:, indices] = samples
    return result


def prepare_ik(
    output: Path, source_hash: str, input_dir: Path | None = None,
    target_device: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate five reachable 100-query batches per robot/mode with rejection sampling."""
    import torch

    from benchmark.ik_benchmark import create_ik_config, sample_ik_configs
    from curobo._src.solver.solver_ik import IKSolver

    torch.manual_seed(2)
    np.random.seed(2)
    from curobo._src.util_file import get_scene_configs_path

    scene_path = Path(get_scene_configs_path()) / "collision_table.yml"
    boxes = scene_boxes(yaml.safe_load(scene_path.read_text()))
    cases = []
    for robot in ROBOTS:
        config_path = ROOT / f"curobo/content/configs/robot/{robot}.yml"
        artifact = output / "artifacts" / robot
        for collision_free in (False, True):
            name = f"{robot}_{'collision_free' if collision_free else 'pose_only'}"
            print(f"Preparing {name}", flush=True)
            input_path = output / f"{name}.txt"
            config = create_ik_config(config_path.name, collision_free=collision_free)
            sampler = IKSolver(config)
            lm = sampler.seed_ik_solver.config
            settings = {
                "lm_num_seeds": lm.num_seeds,
                "lm_iterations": lm.max_iterations,
                "num_seeds": config.num_seeds,
                "lbfgs_iterations": config.optimizer_configs[0].num_iters,
                "position_tolerance": config.position_tolerance,
                "orientation_tolerance": config.orientation_tolerance,
                "optimizer_collision_activation_distance": (
                    config.optimizer_collision_activation_distance
                ),
            }
            profile_path = output / f"{name}_config.txt"
            with profile_path.open("w") as stream:
                write_values(stream, list(settings.values()))
            if not collision_free:
                export_artifact(
                    config_path, artifact, source_hash, max_ik_seeds=lm.num_seeds,
                    target_device=target_device,
                )
            manifest = json.loads((artifact / "robot_kinematics_manifest.json").read_text())
            native_names = manifest["joint_names"]
            default_position = np.fromfile(
                artifact / "default_joint_position.f32", dtype=np.float32
            )
            if input_dir is not None:
                saved_manifest = json.loads(
                    (
                        input_dir / "artifacts" / robot / "robot_kinematics_manifest.json"
                    ).read_text()
                )
                if saved_manifest["joint_names"] != native_names:
                    raise ValueError("Saved IK joint order differs from the exported robot")
                input_path.write_bytes((input_dir / f"{name}.txt").read_bytes())
            else:
                with input_path.open("w") as stream:
                    write_scene(stream, boxes)
                    stream.write("100 5\n")
                    for _ in range(5):
                        aligned = align_joint_samples(
                            sample_ik_configs(sampler, 100).cpu().numpy(),
                            sampler.joint_names,
                            native_names,
                            default_position,
                        )
                        write_values(stream, aligned)
            del sampler
            torch.cuda.empty_cache()
            cases.append(
                {
                    "name": name,
                    "robot": robot,
                    "collision_free": collision_free,
                    "input": str(input_path),
                    "artifact": str(artifact),
                    "num_dof": len(native_names),
                    "num_tool_frames": manifest["num_tool_frames"],
                    "input_sha256": sha256(input_path),
                    "config": str(profile_path),
                    "solver_settings": settings,
                }
            )
    return cases


def read_records(path: Path, expected: int) -> list[dict[str, Any]]:
    """Reject partial native runs instead of silently reporting a reduced denominator."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != expected:
        raise ValueError(f"{path}: expected {expected} records, got {len(rows)}")
    return rows


def statistics(values: list[float]) -> dict[str, float] | None:
    """Return population statistics, preserving unavailable metrics as null."""
    if not values:
        return None
    data = np.asarray(values)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite benchmark metric")
    return {
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        **{
            name: float(np.percentile(data, percentile))
            for name, percentile in (("median", 50), ("p75", 75), ("p98", 98))
        },
    }


def aggregate_ik(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Include every query in success and average the five successful-query error percentiles."""
    batches = sorted({row["batch"] for row in rows})
    position, orientation, times = [], [], []
    for batch in batches:
        group = [row for row in rows if row["batch"] == batch]
        times.append(group[0]["time_s"] * 1000.0)
        valid = [row for row in group if row["success"]]
        if valid:
            position.append(
                float(np.percentile([r["position_error_m"] * 1000 for r in valid], 90))
            )
            orientation.append(
                float(np.percentile([np.degrees(r["orientation_error_rad"]) for r in valid], 90))
            )
    return {
        "queries": len(rows),
        "successes": sum(bool(row["success"]) for row in rows),
        "success_percent": 100 * sum(bool(row["success"]) for row in rows) / len(rows),
        "batch_size": len(rows) // len(batches),
        "batch_time_ms": float(np.mean(times)),
        "position_error_p90_mm": float(np.mean(position)) if position else None,
        "orientation_error_p90_deg": float(np.mean(orientation)) if orientation else None,
    }


def trajectory_metrics(
    states: np.ndarray, dt: float, model: Any, data: Any, *, inverse_dynamics: bool = True
) -> dict[str, float | None]:
    """Score executable [4,T,D] states; leave torque and energy unset when dynamics are off."""
    import pinocchio as pin

    q, v, a, jerk = states
    metrics = {
        "path_length_rad": float(np.linalg.norm(np.diff(q, axis=0), axis=-1).sum()),
        "jerk_rad_s3": float(np.max(np.abs(jerk))),
        "energy_j": None,
        "torque_nm": None,
    }
    if inverse_dynamics:
        torques = np.asarray(
            [pin.rnea(model, data, qi, vi, ai).copy() for qi, vi, ai in zip(q, v, a)]
        )
        metrics["energy_j"] = float(np.sum(np.abs(torques * v)) * dt)
        metrics["torque_nm"] = float(np.max(np.abs(torques)))
    return metrics


def read_spline_samples(raw: np.ndarray, row: dict[str, Any], dof: int) -> np.ndarray:
    """Read required native spline samples [4,T,D], without reconstructing joint chords."""
    if row.get("trajectory_sampling") != "spline":
        raise ValueError("Spline samples are required; rebuild and rerun the benchmark")
    offset, steps, dt = row["state_offset"], row["steps"], row["dt"]
    end = offset + 4 * steps * dof
    if (
        offset < 0
        or steps < 2
        or end > raw.size
        or not np.isfinite(dt)
        or not 0 < dt <= 0.025 + 1e-7
    ):
        raise ValueError("Invalid native spline samples")
    samples = raw[offset:end].reshape(4, steps, dof)
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite native spline samples")
    return samples


def aggregate_motion(output: Path, datasets: dict[str, Any], has_payload: bool) -> dict[str, Any]:
    """Score all native attempts using the matching robot inertia."""
    import pinocchio as pin

    from curobo._src.types.robot import RobotCfg

    rows = []
    for name, dataset in datasets.items():
        path = output / f"{name}_{'3kg' if has_payload else '0kg'}.jsonl"
        records = read_records(path, dataset["count"])
        identities = json.loads((output / f"{name}_problems.json").read_text())
        config = yaml.safe_load(Path(dataset["config"]).read_text())["robot_cfg"]
        kin = RobotCfg.create(config).kinematics.kinematics_config
        kin.link_masses_com[kin.link_name_to_idx_map["attached_object"], 3] = (
            3.0 if has_payload else 0.0
        )
        urdf = output / f"dynamics_{name}_{int(has_payload)}.urdf"
        kin.export_to_urdf(robot_name="benchmark", output_path=str(urdf), include_spheres=False)
        model = pin.buildModelFromUrdf(str(urdf))
        data = model.createData()
        states = (
            np.memmap(str(path) + ".states.f32", dtype=np.float32, mode="r")
            if any(r["success"] for r in records)
            else None
        )
        for index, row in enumerate(records):
            if row["index"] != index:
                raise ValueError("native motion output is out of order")
            row.update({key: identities[index][key] for key in ("dataset", "scene", "problem")})
            if row["success"]:
                trajectory = read_spline_samples(states, row, model.nq)
                row.update(
                    trajectory_metrics(
                        trajectory,
                        row["dt"],
                        model,
                        data,
                        inverse_dynamics=row["inverse_dynamics"],
                    )
                )
                row["position_error_mm"] = row["position_error_m"] * 1000
            rows.append(row)
    save_json(output / f"motion_{'3kg' if has_payload else '0kg'}_metrics.json", rows)
    success = [row for row in rows if row["success"]]
    metrics = (
        "plan_time_s",
        "position_error_mm",
        "path_length_rad",
        "motion_time_s",
        "jerk_rad_s3",
        "energy_j",
        "torque_nm",
    )
    return {
        "problems": len(rows),
        "successes": len(success),
        "success_percent": 100 * len(success) / len(rows),
        "excluded": sum(d["excluded"] for d in datasets.values()),
        "statistics": {
            key: statistics([row[key] for row in success if row[key] is not None])
            for key in metrics
        },
        "all_attempt_plan_time_s": statistics([row["plan_time_s"] for row in rows]),
        "failures": [
            {key: row[key] for key in ("dataset", "scene", "problem", "attempts")}
            for row in rows
            if not row["success"]
        ],
    }


def render_tables(summary: dict[str, Any]) -> str:
    """Render all benchmark metrics in the reference page's original grid-table format."""
    from tabulate import tabulate

    sections = []
    labels = (
        ("plan_time_s", "Plan Time (s)"),
        ("position_error_mm", "Position Error (mm)"),
        ("path_length_rad", "Path Length (rad.)"),
        ("motion_time_s", "Motion Time(s)"),
        ("jerk_rad_s3", "Jerk (rad/s³)"),
        ("energy_j", "Energy (J)"),
        ("torque_nm", "Torque (N·m)"),
    )
    for name, result in summary["motion"].items():
        caption = (
            "Unloaded (0 kg):"
            if name == "0kg"
            else f"With torque limits at full payload of {name.removesuffix('kg')} kg:"
        )
        kinematic = not summary.get("motion_inverse_dynamics", True)
        if kinematic:
            caption = f"Payload {name.removesuffix('kg')} kg, inverse dynamics disabled:"
        rows = [
            [
                "Kinematic successes" if kinematic else "Successful problems",
                f"{result['successes']} / {result['problems']}",
            ],
            [
                "Kinematic success %" if kinematic else "Success %",
                f"{result['success_percent']:.2f}",
            ],
        ]
        for key, label in labels:
            value = result["statistics"].get(key)
            precision = 5 if key == "plan_time_s" else 3
            description = (
                "Unavailable"
                if value is None
                else (
                    f"mean: {value['mean']:.{precision}f} ± {value['std']:.{precision}f}  "
                    f"median: {value['median']:.{precision}f}  "
                    f"75%: {value['p75']:.{precision}f}  98%: {value['p98']:.{precision}f}"
                )
            )
            rows.append([label, description])
        sections.append(
            caption
            + "\n\n"
            + tabulate(rows, headers=["Metric", "Value"], tablefmt="grid", disable_numparse=True)
        )
    if summary["ik"]:
        headers = [
            "robot",
            "IK-time(ms)",
            "Batch-Size",
            "Success-IK",
            "Position-Error(mm)",
            "Orientation-Error(deg)",
            "C-Free-IK-time(ms)",
            "Success-C-Free-IK",
            "Position-Error-C-Free-IK(mm)",
            "Orientation-Error-C-Free-IK(deg)",
        ]

        def metric(result: dict[str, Any] | None, key: str) -> str:
            """Format one IK metric while preserving missing measurements."""
            value = result.get(key) if result is not None else None
            return f"{value:.6g}" if value is not None else "Unavailable"

        rows = []
        for robot in ROBOTS:
            pose = summary["ik"].get(f"{robot}_pose_only")
            collision_free = summary["ik"].get(f"{robot}_collision_free")
            if pose is None and collision_free is None:
                continue
            rows.append(
                [
                    f"{robot}.yml",
                    metric(pose, "batch_time_ms"),
                    metric(pose or collision_free, "batch_size"),
                    metric(pose, "success_percent"),
                    metric(pose, "position_error_p90_mm"),
                    metric(pose, "orientation_error_p90_deg"),
                    metric(collision_free, "batch_time_ms"),
                    metric(collision_free, "success_percent"),
                    metric(collision_free, "position_error_p90_mm"),
                    metric(collision_free, "orientation_error_p90_deg"),
                ]
            )
        sections.append(
            tabulate(rows, headers=headers, tablefmt="grid", showindex=True, disable_numparse=True)
        )
    return "\n\n".join(sections) + "\n\n" if sections else ""


def build_executable(output: Path) -> Path:
    """Configure and build ``curobo_benchmark`` for the visible GPU."""
    import torch

    build = output / "build"
    capability = torch.cuda.get_device_capability()
    run(
        [
            "cmake",
            "-S",
            "cpp_runtime/benchmarks",
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={capability[0]}{capability[1]}",
            "-DBUILD_TESTING=OFF",
        ],
        output / "configure.log",
    )
    run(["cmake", "--build", str(build), "-j", "4"], output / "build.log")
    return build / "curobo_benchmark"


def execute(
    output: Path,
    executable: Path,
    datasets: dict[str, Any],
    cases: list[dict[str, Any]],
    provenance: dict[str, Any],
    profile: str | None,
    disable_inverse_dynamics: bool,
    partial: bool,
) -> None:
    """Run prepared motion and IK inputs natively and write the scored summary."""
    summary: dict[str, Any] = {
        "backend": "C++ runtime",
        "profile": profile,
        "cuda_graph": True,
        "timeopt": True,
        "partial": partial,
        "motion": {},
        "ik": {},
    }
    if datasets:
        first = next(iter(datasets.values()))
        summary["motion_num_knots"] = first["num_knots"]
        summary["motion_inverse_dynamics"] = not disable_inverse_dynamics
        summary["motion_scene_capacities"] = {
            "cuboid": first["max_cuboids"],
            "capsule": 0,
            "cylinder": 0,
            "mesh": 0,
            "voxel": 0,
        }
        summary["motion_interpolation_buffer_size"] = first["interpolation_buffer_size"]
    for has_payload in (False, True):
        if not datasets:
            break
        for name, dataset in datasets.items():
            stem = f"{name}_{'3kg' if has_payload else '0kg'}"
            print(f"Running {stem}: {dataset['count']} problems", flush=True)
            run_native(
                [
                    str(executable),
                    "motion",
                    dataset["artifact"],
                    dataset["input"],
                    str(output / f"{stem}.jsonl"),
                    str(int(has_payload)),
                    "0",
                    str(dataset["max_cuboids"]),
                    str(dataset["num_knots"]),
                    *(["--disable-inverse-dynamics"] if disable_inverse_dynamics else []),
                ],
                output / f"{stem}.log",
                profile,
            )
        summary["motion"]["3kg" if has_payload else "0kg"] = aggregate_motion(
            output, datasets, has_payload
        )
        save_json(output / "summary.json", summary)
    for case in cases:
        print(f"Running {case['name']}: 500 IK queries", flush=True)
        path = output / f"{case['name']}.jsonl"
        run_native(
            [
                str(executable),
                "ik",
                case["artifact"],
                case["input"],
                str(path),
                str(int(case["collision_free"])),
                case["config"],
            ],
            output / f"{case['name']}.log",
            profile,
        )
        summary["ik"][case["name"]] = aggregate_ik(read_records(path, 500))
        save_json(output / "summary.json", summary)
    provenance["completed_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["executable_sha256"] = sha256(executable)
    provenance["results"] = {
        p.name: sha256(p) for p in output.iterdir() if p.suffix in (".jsonl", ".f32")
    }
    save_json(output / "provenance.json", provenance)
    (output / "tables.rst").write_text(render_tables(summary))
    print(json.dumps(summary, indent=2), flush=True)


def run_prepared(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Build the executable on this device and run an earlier ``--prepare-only`` output.

    Preparation with ``--target-device`` exports artifacts for another GPU and stops. On
    that GPU, this mode builds ``curobo_benchmark``, checks that the checkout and the
    device match the preparation, and runs the recorded inputs without exporting again.
    """
    output = args.output.resolve()
    try:
        inputs = json.loads((output / "inputs.json").read_text())
        provenance = json.loads((output / "provenance.json").read_text())
    except FileNotFoundError as error:
        parser.error(f"--run-prepared needs a --prepare-only output; missing {error.filename}")
    if source_provenance()["runtime_source_sha256"] != provenance.get("runtime_source_sha256"):
        parser.error(
            "runtime sources differ from the preparation; prepare again with this checkout"
        )
    target_path = output / "target_device.json"
    if target_path.exists():
        import torch

        from cpp_runtime.robot.tools.export_device import ExportDevice

        prepared = ExportDevice.from_file(target_path)
        local = ExportDevice.current(torch.cuda.current_device())
        limits = ("arch", "sm_count", "max_shared_memory_per_block")
        if any(getattr(prepared, name) != getattr(local, name) for name in limits):
            parser.error(
                f"inputs were prepared for {prepared.name} ({prepared.arch}); "
                f"this device is {local.name} ({local.arch})"
            )
    provenance["run_prepared"] = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "gpu": run(["nvidia-smi"]),
        "command": sys.argv,
    }
    save_json(output / "provenance.json", provenance)
    execute(
        output,
        build_executable(output),
        inputs["motion"] if args.suite != "ik" else {},
        inputs["ik"] if args.suite != "motion" else [],
        provenance,
        args.profile,
        disable_inverse_dynamics=inputs.get("motion_inverse_dynamics") is False,
        partial=provenance.get("max_problems", 0) > 0,
    )


def main() -> None:
    """Build, prepare, run and summarize the selected native benchmark suite."""
    from curobo._src.types.spline_layout import MAX_SPLINE_KNOTS, MIN_TRAJOPT_KNOTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("all", "motion", "ik"), default="all")
    parser.add_argument(
        "--max-problems", type=int, default=0, help="Per-corpus motion limit; zero runs all"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--disable-inverse-dynamics",
        action="store_true",
        help="disable motion inverse dynamics, including retiming, validation, and torque scoring",
    )
    parser.add_argument(
        "--target-device", type=Path,
        help="prepare artifacts for a device JSON; requires --prepare-only and skips host build",
    )
    parser.add_argument(
        "--run-prepared",
        action="store_true",
        help="build the executable here and run an earlier --prepare-only output in --output",
    )
    parser.add_argument(
        "--profile",
        choices=("node", "graph"),
        help="Trace the first 50 warmed calls per case; profiled times are diagnostic only",
    )
    parser.add_argument(
        "--ik-input-dir", type=Path, help="Reuse a previous native run's IK targets"
    )
    parser.add_argument(
        "--num-knots",
        type=int,
        default=16,
        choices=range(MIN_TRAJOPT_KNOTS, MAX_SPLINE_KNOTS + 1),
        metavar="N",
        help=f"Fixed spatial control count for motion ({MIN_TRAJOPT_KNOTS}..{MAX_SPLINE_KNOTS})",
    )
    args = parser.parse_args()
    if args.run_prepared:
        if args.prepare_only or args.target_device is not None or args.ik_input_dir is not None:
            parser.error(
                "--run-prepared runs the recorded inputs; "
                "omit --prepare-only, --target-device and --ik-input-dir"
            )
        run_prepared(args, parser)
        return
    if args.target_device is not None and not args.prepare_only:
        parser.error(
            "--target-device requires --prepare-only; run the C++ executable on the target"
        )
    if args.target_device is not None:
        from cpp_runtime.robot.tools.export_device import ExportDevice

        target = ExportDevice.from_file(args.target_device)
    if args.max_problems < 0:
        parser.error("--max-problems must be nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    provenance = source_provenance()
    if args.target_device is not None:
        provenance["target_device"] = target.to_dict()
        save_json(output / "target_device.json", target.to_dict())
    provenance.update(
        {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "suite": args.suite,
            "max_problems": args.max_problems,
            "motion_num_knots": args.num_knots if args.suite != "ik" else None,
            "motion_inverse_dynamics": (
                not args.disable_inverse_dynamics if args.suite != "ik" else None
            ),
            "gpu": run(["nvidia-smi"]),
            "command": sys.argv,
            "python_ik_benchmark_sha256": sha256(ROOT / "benchmark/ik_benchmark.py"),
            "benchmark_sources": {
                p.name: sha256(p) for p in Path(__file__).parent.iterdir() if p.is_file()
            },
        }
    )
    save_json(output / "provenance.json", provenance)
    executable = (
        build_executable(output)
        if args.target_device is None
        else output / "build" / "curobo_benchmark"
    )
    source_hash = provenance["runtime_source_sha256"]
    datasets = (
        prepare_motion(
            output, args.max_problems, source_hash, num_knots=args.num_knots,
            **({"target_device": args.target_device} if args.target_device is not None else {}),
        )
        if args.suite != "ik"
        else {}
    )
    cases = (
        prepare_ik(
            output, source_hash, args.ik_input_dir,
            **({"target_device": args.target_device} if args.target_device is not None else {}),
        )
        if args.suite != "motion" else []
    )
    save_json(
        output / "inputs.json",
        {
            "motion": datasets,
            "ik": cases,
            "motion_inverse_dynamics": (
                not args.disable_inverse_dynamics if datasets else None
            ),
        },
    )
    artifact_paths = {Path(case["artifact"]) for case in cases}
    artifact_paths.update(Path(dataset["artifact"]) for dataset in datasets.values())
    save_json(
        output / "artifact_hashes.json",
        {
            str(path.relative_to(output)): sha256(path)
            for artifact in sorted(artifact_paths)
            for path in sorted(artifact.iterdir())
            if path.is_file() and path.suffix != ".log"
        },
    )
    if args.prepare_only:
        return
    execute(
        output,
        executable,
        datasets,
        cases,
        provenance,
        args.profile,
        disable_inverse_dynamics=args.disable_inverse_dynamics,
        partial=args.max_problems > 0,
    )


if __name__ == "__main__":
    main()
