# OpenMVIS: A Multi-Visual-Inertial Sensor Calibration Benchmark
# Copyright (C) 2026 Yulin Yang
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-FileCopyrightText: 2026 Yulin Yang <contact@openmvis.com>
# SPDX-License-Identifier: GPL-3.0-only
"""What a cam-IMU run records about itself in the run row: the config the
solver got, the per-camera priors, the board, the IMU topics, and the code
version. A reader rebuilds the solver inputs from this (with the capture's
frames and IMU samples), so it holds what was passed, not what was solved.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

__all__ = ["cam_imu_run_config", "config_sha256", "mvis_commit"]

# per-camera solver inputs that are settings; the frames and stamps are in the capture
_CAM_SETTINGS = ("is_fisheye", "model", "image_size", "pin_intrinsics", "estimate_readout",
                 "rolling_mode", "tr_hint", "retime_sensor_clock", "factor_hz", "vision_pose")


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON-serializable in a run config: {type(o).__name__}")


def cam_imu_run_config(solve, board, cams, cam_topics, imu_topics, aux_imus) -> dict:
    """The JSON-plain record of one cam-IMU solve's inputs.

    ``solve`` and ``board`` are the config dataclasses as passed to the solver,
    ``cams`` the per-camera dicts given to it (their ``cal_vec`` is the prior),
    ``aux_imus`` the aux-IMU dicts (``imu_topics[1:]``, with ``gyro_only``).
    Keys a camera does not set (``factor_hz``, ``vision_pose``) stay absent, so
    the reader falls back to the solve config as the solver did."""
    cam_rows = []
    for i, cam in enumerate(cams):
        row = {"topic": cam_topics[i] if i < len(cam_topics) else None,
               "prior": cam["cal_vec"], "has_retime_map": "retime_map" in cam}
        row.update({k: cam[k] for k in _CAM_SETTINGS if k in cam})
        cam_rows.append(row)
    imu_rows = [{"topic": t, "gyro_only": bool(i and aux_imus[i - 1].get("gyro_only", False))}
                for i, t in enumerate(imu_topics[:1 + len(aux_imus)])]
    record = {"kind": "cam_imu", "solve": dataclasses.asdict(solve),
              "board": dataclasses.asdict(board), "cameras": cam_rows, "imus": imu_rows}
    return json.loads(json.dumps(record, default=_plain))


def config_sha256(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def mvis_commit() -> str:
    """The code version of this run: the git commit of the checkout mvis is
    imported from (``-dirty`` when it has uncommitted changes), else the
    installed package version."""
    repo = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "describe", "--always", "--dirty", "--abbrev=40",
             "--exclude=*"], capture_output=True, text=True, timeout=10, encoding="utf-8", errors="replace")
        if out.returncode == 0 and out.stdout.strip() and (repo / "pyproject.toml").is_file():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    from importlib.metadata import PackageNotFoundError, version
    try:
        return f"pymvis-{version('pymvis')}"
    except PackageNotFoundError:
        return "unknown"
