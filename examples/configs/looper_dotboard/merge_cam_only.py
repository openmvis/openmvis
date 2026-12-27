#!/usr/bin/env python3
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
"""Merge N per-camera cam-only intrinsics files into ONE multi-camera intrinsics
file for the cam-IMU `camera_input.path` (rig-agnostic; any camera count).

Solving each camera on its own is steadier than a joint stereo solve on these
rigs, but the cam-IMU stage wants one file listing every camera. This takes each fit's `cameras[0]`, reassigns ids
0..N-1 in argument order (match `input.cam_topics` order), and writes empty
extrinsics/time_offsets (the joint solve derives those).

Usage:
    python merge_cam_only.py -o merged.yaml cam0_fit.yaml cam1_fit.yaml [...]
"""
import argparse

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="+", help="per-camera cam-only output yamls, in camera order")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    cams = []
    for i, path in enumerate(a.fits):
        with open(path) as f:
            doc = yaml.safe_load(f)
        cam = doc["cameras"][0]
        cam["id"] = i
        cams.append(cam)
    merged = {
        "cameras": cams,
        "extrinsics": {"reference_camera": 0, "transforms": []},
        "time_offsets": {"reference_camera": 0, "offsets": []},
    }
    with open(a.out, "w") as f:
        yaml.safe_dump(merged, f, sort_keys=False)
    print(f"merged {len(cams)} cameras -> {a.out}")


if __name__ == "__main__":
    main()
