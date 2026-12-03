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
"""On real L2 Pro frames (skipped without the data; MVIS_L2_MAV0 points elsewhere): the
l2pro preset through load_euroc gives the same frames on the process pool as serially, and
the two cameras get edge-view detections with tags past 75 deg off-axis."""
import os

import numpy as np
import pytest

from mvis.core.paths import datasets_root

MAV0 = os.environ.get("MVIS_L2_MAV0", os.path.join(datasets_root(), "l2_calib", "mav0"))
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(MAV0, "cam0", "data.csv")),
                                reason="needs the L2 Pro mav0 (MVIS_L2_MAV0)")
BOARD = dict(rows=6, cols=6, tag_size=0.065, tag_spacing=0.0195)


def _frames(cams):
    return [[(f.timestamp, [(o.point_id, o.pixel.tolist()) for o in f.observations])
             for f in c["frames"]] for c in cams]


def test_l2pro_pool_equals_serial(tmp_path):
    from mvis.detection.apriltag_board import AprilTagBoard
    from mvis.io.cam_imu_loader import load_euroc
    blk = {"enabled": True, "preset": "l2pro", "runtime": {"map_cache_dir": str(tmp_path / "maps")}}
    t = 1796185141.8353      # both cameras see the board at the rim (20 tags past 80 deg)
    kw = dict(abs_window=(t - 0.35, t + 0.35), min_obs=1)
    subs = (["cam0", "cam1"], ["imu0"])
    serial = load_euroc(MAV0, *subs, AprilTagBoard(**BOARD, edge_views=blk, workers=0), **kw)[0]
    b = AprilTagBoard(**BOARD, edge_views=blk, workers=2)
    pooled = load_euroc(MAV0, *subs, b, cache_dir=str(tmp_path / "cache"), **kw)[0]
    assert _frames(serial) == _frames(pooled) and all(c["frames"] for c in serial)
    m = b.edge_views.cams[0].model
    cen = np.array([np.mean([o.pixel for o in f.observations[i:i + 4]], 0)
                    for c in pooled for f in c["frames"] for i in range(0, len(f.observations), 4)])
    assert len(cen) and np.nanmax(m.theta_deg(cen)) > 75
