# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export occupied-voxel fitting kernels for Python-free native CUDA deployment."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import warp as wp

from curobo._src.geom.sphere_fit.kernel_cluster import BLOCK_DIM, CLUSTER_FIT_KERNELS


def export_sphere_fit(output: Path, arch: int) -> None:
    """Export one generic kernel set; N and K remain runtime arguments."""
    if arch < 75:
        raise ValueError("Voxel sphere fitting requires an SM75 or newer target")
    output.mkdir(parents=True, exist_ok=True)
    module = CLUSTER_FIT_KERNELS[0].module
    with tempfile.TemporaryDirectory(prefix="curobo_cluster_sphere_fit_") as temporary:
        wp.compile_aot_module(
            module, arch=arch, module_dir=temporary, use_ptx=False, strip_hash=True
        )
        compiled = Path(temporary)
        metadata = json.loads(next(compiled.glob("*.meta")).read_text())
        cubin = f"cluster_sphere_fit.sm_{arch}.cubin"
        shutil.copyfile(next(compiled.glob("*.cubin")), output / cubin)
        lines = ["curobo-cluster-sphere-fit 1", wp.__version__, str(arch), str(BLOCK_DIM), cubin]
        for kernel in CLUSTER_FIT_KERNELS:
            symbol = f"{kernel.get_mangled_name()}_cuda_kernel_forward"
            lines.append(f"{symbol} {int(metadata.get(symbol + '_smem_bytes', 0))}")
        (output / "cluster_sphere_fit.meta").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Compile for an explicit SM or an existing cuRobo target-device description."""
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--arch", type=int)
    target.add_argument("--device-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arch = args.arch
    if args.device_json:
        record = json.loads(args.device_json.read_text())
        if record.get("schema_version") != 1:
            raise ValueError("Unsupported target-device schema")
        arch = int(record["arch"].removeprefix("sm_"))
    export_sphere_fit(args.output, arch)


if __name__ == "__main__":
    main()
