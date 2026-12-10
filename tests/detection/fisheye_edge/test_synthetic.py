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
"""Synthetic AprilGrid 78-92 deg off-axis in 200-deg equidistant fisheyes (1280x1024 and
4000x3000): edge views find more tags than native detection, with median corner error
< 0.3 px; both through the bare EdgeDetector and through AprilTagBoard.detect_camera."""
import numpy as np
import pytest

aprilgrid = pytest.importorskip("aprilgrid")
pytest.importorskip("cv2")

from mvis.detection.aprilgrid_fast import make_detector  # noqa: E402
from mvis.detection.fisheye_edge import config as C  # noqa: E402
from mvis.detection.fisheye_edge.detector import EdgeDetector  # noqa: E402
from mvis.detection.fisheye_edge.views import load_views  # noqa: E402
from tests.detection.fisheye_edge.synth import (  # noqa: E402
    corner_errors, edge_block, scene)

SCENES = [(85, 20, 35), (92, 200, 20), (78, 110, 45)]


def detect_fn_factory():
    dets = {}

    def fn(img, lit, max_scale):
        lit = 1000.0 if lit is None else float(lit)
        if lit not in dets:
            dets[lit] = make_detector("t36h11", lit)
        return {int(d.tag_id): np.asarray(d.corners, float).reshape(4, 2) for d in dets[lit].detect(img)}
    return fn


def test_edge_beats_native_on_rim_board_1280x1024():
    _edge_beats_native(1280, 1024, 0.45)


def test_edge_beats_native_on_rim_board_4000x3000():
    _edge_beats_native(4000, 3000, 0.9)


def _edge_beats_native(W, H, dist):
    tot_nat = tot_edge = 0
    errs = []
    fn = detect_fn_factory()
    for theta_c, az, tilt in SCENES:
        img, gt, *_ = scene(W, H, theta_c, az, tilt, dist)
        cam = C.resolve(C.load(edge_block(W, H)), 0, W, H)
        assert cam.views
        det = EdgeDetector(cam, load_views(cam.model, list(cam.views), None), fn)
        nat = det.native(img)
        tags, _st = det.detect(img)
        tot_nat += len(nat)
        tot_edge += len(tags)
        assert set(tags) <= set(gt)
        errs.append(corner_errors(tags, gt))
    e = np.concatenate(errs)
    assert tot_edge > tot_nat, (tot_edge, tot_nat)
    assert len(e) and np.median(e) < 0.3, np.median(e)


def test_board_detect_camera_runs_edge_views(tmp_path):
    from mvis.detection.apriltag_board import AprilTagBoard
    from mvis.detection.fisheye_edge.runtime import CameraProbe
    W, H = 1280, 1024
    img, gt, *_ = scene(W, H, 85, 20, 35, 0.45)
    blk = edge_block(W, H, runtime={"map_cache_dir": str(tmp_path)},
                     cameras={1: {"enabled": False}})
    # tag_decode pinned to the plain reader: the bare-pipeline check below runs outside the
    # edge pass, where threshold / segments auto would read differently (test_tag_decode covers auto)
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.0554, tag_spacing=0.3, edge_views=blk,
                      tag_decode={"threshold": "mean20", "segments": False})
    plain = b.detect(img)
    assert b._edge_sig.startswith("cfg")                       # provisional until prepared
    assert len(b.detect_camera(img, 0)) == len(plain)          # unprepared: plain, warned
    b.prepare_edge_views([CameraProbe("cam0", W, H), CameraProbe("cam1", W, H)])
    assert len(b._edge_sig) == 12
    obs = b.detect_camera(img, 0)
    tags = {}
    for o in obs:
        tags.setdefault(o.point_id // 4, []).append(o.pixel)
    st = b._last_edge_stats
    assert st is not None and st["gated"] > 0 and st["native"] > 0
    assert tags and set(tags) <= set(gt) and all(len(c) == 4 for c in tags.values())
    e = corner_errors({t: np.array(c) for t, c in tags.items()}, gt)
    assert np.median(e) < 0.3
    # the same frame through the bare pipeline with the board's own detector
    ref, _ = b.edge_views.detect(0, img, b._edge_detect_fn)
    assert set(ref) == set(tags)
    assert [o.point_id for o in obs] == sorted(o.point_id for o in obs)
    # camera 1 has edge views off: plain detection
    assert [o.point_id for o in b.detect_camera(img, 1)] == [o.point_id for o in plain]
