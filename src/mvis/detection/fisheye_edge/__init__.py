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
"""Fisheye edge views: board detection at the rim of fisheye cameras (75-100+ deg
off-axis), where the native detector misses or mislocates points. Every board with a fixed
geometry (AprilGrid, chessboard, ArUco, ChArUco, circle grid, coded dot board) takes them:
AprilGrid in groups of 4 corners per tag, the others one point at a time
(`detection.edge_views_mixin`).

Per frame and camera: native passes (AprilGrid: one per large-image threshold), then virtual
pinhole views rendered around the rim, gated cheaply, detected in full only where the board
shows up, and merged with the native points by `choose.choose`. Corners map back through the same
camera model, so the round trip is exact. Configured under `board.detection.edge_views`
(see `config.DEFAULTS` and doc/fisheye_edge_views.md); off by default.

* `projection` / `model`: vectorised MVIS camera models (every fisheye model MVIS supports)
* `views`: view layout, remap tables (mmap cache), rendering
* `choose`: merge rules (angle units)
* `config`: defaults, the `l2pro` preset, per-camera resolution, the cache-key signature
* `detector`: the per-frame pipeline for one camera
* `runtime`: the state a board carries (resolved cameras, per-process detectors)
* `two_pass`: camera-only runs: plain pass, solve, edge pass from the solved models
"""
