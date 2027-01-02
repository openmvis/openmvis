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
"""`edge_views.fit_filter` (true | auto | false, default true): the board-fit filter as its own
switch. With edge views it acts in the detector; without, on the plain detections
(`fit_filter.filter_frames`, cam-IMU loaders)."""
import logging

import numpy as np
import pytest

from mvis.core.config import DetectionConfig
from mvis.core.types import FrameObservations, Observation
from mvis.detection.apriltag_board import AprilTagBoard
from mvis.detection.fisheye_edge import checks
from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.fit_filter import filter_frames
from mvis.io.detect_pool import _Progress

INIT = {"type": "kb4", "params": [500, 500, 640, 512, 0, 0, 0, 0]}


def _cam(block, calibrated=True):
    return C.resolve(C.load(block), 0, 1280, 1024, INIT, calibrated=calibrated)


def test_with_edge_views_the_switch_controls_dropping():
    for ff in (True, "auto"):
        cam = _cam({"enabled": True, "fit_filter": ff})
        assert cam.views and cam.choose.board_fit and cam.choose.fit_drop
    cam = _cam({"enabled": True, "fit_filter": False})
    assert cam.choose.board_fit and not cam.choose.fit_drop        # board fit still decides
    sig = C.edge_sig([cam])
    assert sig.startswith(C.NO_DROP) and sig != C.edge_sig([_cam({"enabled": True})])
    assert not C.edge_sig([_cam({"enabled": True}, calibrated=False)]).startswith(C.NO_DROP)


def test_bad_value_is_refused():
    with pytest.raises(ValueError, match="fit_filter"):
        _cam({"enabled": True, "fit_filter": "yes"})
    found = checks.check_detection(DetectionConfig(edge_views={"fit_filter": "yes"}))
    assert any(f[0] == "fail" and "fit_filter" in f[1] for f in found)
    assert checks.check_detection(DetectionConfig(edge_views={"fit_filter": False})) == []
    warn = checks.check_detection(DetectionConfig(edge_views={"enabled": False, "fit_filter": True}),
                                  camera_only=True)
    assert [f[1] for f in warn] == ["board.detection.edge_views.fit_filter"]


def _board(**ev):
    return AprilTagBoard(5, 5, 0.1, 0.03, edge_views=ev or None)


def _frames(board, bad_tag=12):
    """Two frames of a 5x5 board about 40 deg off-axis; in the first, one corner of `bad_tag`
    is 7 px off."""
    from mvis.detection.fisheye_edge.model import FisheyeModel
    m = FisheyeModel(INIT["type"], INIT["params"])
    X = np.array([board._points_3d[i] for i in range(100)], float)
    uv, ok = m.project(np.c_[X[:, 0] + 0.2, X[:, 1] - 0.26, np.full(100, 0.5)])
    assert ok.all()
    out = []
    for shift in (np.array([6.0, 4.0]), np.zeros(2)):
        px = uv.copy()
        px[bad_tag * 4 + 2] += shift
        out.append(FrameObservations(0, float(len(out)), [Observation(i, p, int(p[1])) for i, p in enumerate(px)],
                                     (1280, 1024)))
    return out


def test_filter_on_plain_detections_is_the_default(caplog):
    board = _board()                                       # no edge_views block at all
    frames = {0: _frames(board)}
    with caplog.at_level(logging.INFO):
        got = filter_frames(board, frames, [INIT])
    ids = [sorted({o.point_id // 4 for o in f.observations}) for f in got[0]]
    assert ids[0] == [t for t in range(25) if t != 12] and ids[1] == list(range(25))
    assert got[0][1] is frames[0][1]                       # an untouched frame is not copied
    assert len(frames[0][0].observations) == 100           # the stored detections stay plain
    assert any("cam 0: dropped 1 of 50" in r.message for r in caplog.records)


def test_filter_skips_what_it_must():
    frames = {0: _frames(_board())}
    for board in (_board(fit_filter=False), _board(fit_filter="auto")):
        assert filter_frames(board, frames, [INIT]) is frames
    assert filter_frames(_board(), frames, None) is frames              # no solved model
    assert filter_frames(_board(), frames, [None])[0] == frames[0]
    # a wider tolerance (defaults.choose.fit_mrad) keeps the tag
    loose = _board(defaults={"choose": {"fit_mrad": 40.0}})
    assert len(filter_frames(loose, frames, [INIT])[0][0].observations) == 100
    # min_obs: a frame left too small goes
    assert [f.timestamp for f in filter_frames(_board(), frames, [INIT], min_obs=100)[0]] == [1.0]


def test_pool_logs_what_the_filter_dropped(caplog):
    p = _Progress(None, 0)
    p.add([(1, 0.0, None, None, None, {"kept": 30, "fit_dropped": 4, "fit_none_dropped": 2}),
           (1, 0.1, None, None, None, {"kept": 36, "fit_dropped": 0}),
           (0, 0.1, None, None, None, {})])                   # camera 0: no filter, no line
    with caplog.at_level(logging.INFO):
        p.report(final=True)
    lines = [r.message for r in caplog.records if "board-fit filter" in r.message]
    assert len(lines) == 1 and "cam 1: dropped 6 of 72" in lines[0] and "8.3 %" in lines[0]
