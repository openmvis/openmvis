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
"""Camera-only two-pass (fisheye_edge.two_pass): the mode switch, the per-camera trigger on
the solved plain-pass model, and the detect / solve sequence with fake callbacks."""
import types

import pytest

from mvis.core.config import BoardConfig, DetectionConfig
from mvis.core.types import CameraParams
from mvis.detection.board_factory import create_board
from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge import two_pass as T
from mvis.io.capture_key import board_fingerprint
from tests.detection.fisheye_edge.synth import lens

W, H = 1280, 1024
F200, CX, CY = lens(W, H)                         # 200 deg equidistant over min(W, H)


def _cam(cid, typ, f, dist=(0, 0, 0, 0)):
    return CameraParams(cid, [f, f, CX, CY], list(dist), typ)


def test_mode():
    assert T.mode({"enabled": False}) == T.mode({"enabled": False, "two_pass": True}) == "off"
    assert T.mode(None) == T.mode({}) == T.mode({"enabled": "auto"}) == "auto"      # the default
    assert T.mode({"two_pass": False}) == "off" and T.mode({"two_pass": True}) == "on"
    assert T.mode({"enabled": True, "two_pass": False}) == "off"
    assert T.mode({"enabled": True}) == T.mode({"enabled": True, "two_pass": "auto"}) == "auto"
    assert T.mode({"enabled": True, "two_pass": True}) == "on"


def test_edge_models_trigger():
    cfg = C.load({"enabled": True})
    sizes = {i: (W, H) for i in range(6)}
    f100 = (W ** 2 + H ** 2) ** 0.5 / 2 / 0.873    # corner at 50 deg: 100 deg full
    cams = [_cam(0, "kb4", F200),                  # wide fisheye
            _cam(1, "kb4", f100),                  # narrow fisheye
            _cam(2, "radtan", 300.0),              # ~130 deg diagonal, but pinhole-step
            _cam(3, "equidistant", F200, [0, 0, 0, 0, 9]),   # extra coefficient trimmed
            _cam(4, "kb8", F200, [0] * 8)]          # unsupported
    logs = []
    em = T.edge_models(cams, sizes, "auto", cfg, log=logs.append)
    assert set(em) == {0, 3} and len(em[3]["params"]) == 8
    assert em[0] == {"type": "kb4", "params": [F200, F200, CX, CY, 0, 0, 0, 0]}
    assert T.full_fov_deg(em[0], W, H) > T.TWO_PASS_FOV_DEG
    assert T.full_fov_deg({"type": "kb4", "params": [f100, f100, CX, CY, 0, 0, 0, 0]}, W, H) \
        == pytest.approx(100, abs=0.5)
    assert any("cam 0: FOV" in m and "edge views" in m for m in logs)
    assert set(T.edge_models(cams, sizes, "on", cfg, log=logs.append)) == {0, 1, 3}
    # an explicit model (here keyed by topic) decides even for a wide camera; a camera
    # with edge views off stays out
    ex = C.load({"enabled": True, "cameras": {"/cam1": {"model": {"type": "kb4", "params":
                                                        [F200, F200, CX, CY, 0, 0, 0, 0]}},
                                              0: {"enabled": False}}})
    em = T.edge_models(cams[:2], sizes, "auto", ex, {0: "/cam0", 1: "/cam1"}, logs.append)
    assert em == {1: None}


class _Det:
    def __init__(self, n):
        corner = types.SimpleNamespace(pixel=(CX + 300.0, CY))
        obs = types.SimpleNamespace(observations=[corner] * n)
        self.all_frames_full_rate = {0: [obs], 1: [obs]}
        self.image_sizes = {0: (W, H), 1: (W, H)}


def _board_cfg(edge_views):
    return BoardConfig(board_type="apriltag", rows=6, cols=6, tag_size=0.05, tag_spacing=0.3,
                       detection=DetectionConfig(edge_views=edge_views))


def _res(cameras, median, **k):
    return types.SimpleNamespace(cameras=cameras, reprojection_errors=[
        types.SimpleNamespace(camera_id=c.camera_id, median=median) for c in cameras], **k)


def _run(edge_views, cameras, fail=False, board=None, fail_edge=False, models=("kb4", "kb4"), medians=None,
         bc=None):
    bc = bc if bc is not None else _board_cfg(edge_views)
    board = board if board is not None else create_board(bc)
    calls = []

    def detect(b, name, em):
        calls.append(("detect", b, name, em))
        return _Det(10 if em is None else 12)

    def solve(det, b, start):
        calls.append(("solve", b, start))
        edge = calls[-2][3] is not None
        res = None if fail or (fail_edge and edge) else _res(cameras, (medians or (0.2, 0.2))[edge])
        return res, 1.0, {}
    out = T.detect_and_solve(board, bc, detect, solve, {0: "/cam0", 1: "/cam1"},
                             log=lambda m: None, models=models)
    return board, calls, out


def test_off_is_one_pass():
    for ev in ({"enabled": False}, {"enabled": True, "two_pass": False}):
        board, calls, (_d, _r, name) = _run(ev, [_cam(0, "kb4", F200)])
        assert [c[0] for c in calls] == ["detect", "solve"] and name == T.FINAL
        assert calls[0][1] is board and calls[0][3] is None


@pytest.mark.parametrize("ev", [{}, {"enabled": True}])
def test_board_without_edge_views_is_one_pass(ev):
    charuco_like = types.SimpleNamespace()
    _b, calls, (_d, _r, name) = _run(ev, [_cam(0, "kb4", F200)], board=charuco_like)
    assert [c[0] for c in calls] == ["detect", "solve"] and calls[0][1] is charuco_like
    assert name == T.FINAL


@pytest.mark.parametrize("ev", [{}, None, {"enabled": "auto"}])
def test_nothing_set_wide_fisheye_gets_the_edge_pass(ev):
    board, calls, (det, _r, name) = _run(ev, [_cam(0, "kb4", F200), _cam(1, "radtan", 600.0)],
                                         models=("kb4", "radtan"))
    assert [c[0] for c in calls] == ["detect", "solve", "detect", "solve"] and name == T.FINAL
    assert calls[0][1] is board and board.edge_views is None        # the plain pass is plain
    assert calls[2][1].edge_views is not None and set(calls[2][3]) == {0}
    assert len(det.all_frames_full_rate[0][0].observations) == 12


@pytest.mark.parametrize("bc", [
    BoardConfig(board_type="chessboard", rows=6, cols=9, square_size=0.03),
    BoardConfig(board_type="dotboard", rows=7, cols=5, square_size=0.03, dot_diameter=0.015),
    BoardConfig(board_type="charuco", rows=6, cols=8, square_size=0.03, marker_size=0.022,
                aruco_dict="DICT_5X5_250"),
], ids=["chessboard", "dotboard", "charuco"])
def test_every_board_gets_the_edge_pass_on_a_wide_fisheye(bc):
    """User, 2026-12-28: edge views for every board pattern on a lens over 140 deg."""
    _board, calls, (_d, _r, name) = _run({}, [_cam(0, "kb4", F200)], bc=bc, models=("kb4",))
    assert [c[0] for c in calls] == ["detect", "solve", "detect", "solve"] and name == T.FINAL
    assert calls[0][1].edge_views is None and calls[2][1].edge_views is not None


def test_nothing_set_narrow_fisheye_stays_plain():
    f100 = (W ** 2 + H ** 2) ** 0.5 / 2 / 0.873
    board, calls, (_d, _r, name) = _run({}, [_cam(0, "kb4", f100)])
    assert [c[0] for c in calls] == ["detect", "solve"] and calls[0][1] is board and name == T.PLAIN


def test_nothing_set_without_a_fisheye_model_is_one_pass():
    _b, calls, (_d, _r, name) = _run({}, [_cam(0, "radtan", 600.0)], models=("radtan", "fov"))
    assert [c[0] for c in calls] == ["detect", "solve"] and name == T.FINAL


def test_auto_all_narrow_ends_on_the_plain_pass():
    _b, calls, (_d, _r, name) = _run({"enabled": True}, [_cam(0, "radtan", 600.0)])
    assert [c[0] for c in calls] == ["detect", "solve"] and name == T.PLAIN
    plain = calls[0][1]
    assert calls[0][2] == T.PLAIN and plain._edge_sig is None and plain.edge_views is None
    assert board_fingerprint(plain) == board_fingerprint(create_board(_board_cfg({})))
    assert calls[1][1] is plain


def test_auto_one_wide_camera_gets_the_edge_pass():
    board, calls, (det, _r, name) = _run({"enabled": True},
                                         [_cam(0, "kb4", F200), _cam(1, "radtan", 600.0)])
    assert [c[0] for c in calls] == ["detect", "solve", "detect", "solve"] and name == T.FINAL
    assert calls[2][1] is board and calls[2][2] == T.FINAL and set(calls[2][3]) == {0}
    assert calls[3][1] is board and isinstance(det, _Det)


def test_reach_reaches_the_edge_pass():
    """With reach_margin_deg set, detect_and_solve hands the plain pass's corners on, so the
    edge pass's model carries reach_deg."""
    ev = {"enabled": True, "defaults": {"views": {"reach_margin_deg": 10}}}
    _b, calls, _out = _run(ev, [_cam(0, "kb4", F200)])
    em = calls[2][3][0]
    assert "reach_deg" in em and 0 < em["reach_deg"] < 180
    _b, calls, _out = _run({"enabled": True, "defaults": {"views": {"reach_margin_deg": None}}}, [_cam(0, "kb4", F200)])
    assert "reach_deg" not in calls[2][3][0]


def test_failed_plain_solve_stops():
    _b, calls, (_d, res, name) = _run({"enabled": True}, [_cam(0, "kb4", F200)], fail=True)
    assert [c[0] for c in calls] == ["detect", "solve"] and res[0] is None and name == T.PLAIN


def test_failed_edge_solve_keeps_the_plain_pass():
    _b, calls, (det, res, name) = _run({"enabled": True}, [_cam(0, "kb4", F200)], fail_edge=True)
    assert len(calls) == 4 and res[0] is not None and name == T.PLAIN
    assert len(det.all_frames_full_rate[0][0].observations) == 10


def test_edge_solve_starts_from_the_plain_lens():
    wide, narrow = _cam(0, "eucm", F200, [0.67, 0.77]), _cam(1, "kb4", 3 * F200)
    _b, calls, (_d, _r, name) = _run({}, [wide, narrow], models=("eucm", "kb4"))
    assert [c[2] for c in calls if c[0] == "solve"] == [None, {0: wide}] and name == T.FINAL


@pytest.mark.parametrize("medians, kept", [
    ((0.39, 7.33), T.PLAIN),              # X6 front lens, eucm: the edge solve never left its start
    ((0.22, 0.24), T.FINAL),              # Hilti, kb4: the rim corners cost a little
    ((0.10, 0.40), T.FINAL),              # 4x, but under half a pixel more
    ((14.0, 7.0), T.FINAL),
    ((0.39, float("nan")), T.PLAIN),
])
def test_clearly_worse_edge_pass_is_dropped(medians, kept):
    _b, _c, (det, res, name) = _run({}, [_cam(0, "kb4", F200)], medians=medians)
    assert name == kept
    assert res[0].reprojection_errors[0].median == medians[kept == T.FINAL]
    assert bool(getattr(res[0], "edge_pass_dropped", None)) == (kept == T.PLAIN)
    assert len(det.all_frames_full_rate[0][0].observations) == (10 if kept == T.PLAIN else 12)


@pytest.mark.parametrize("field", ["lm_rescue", "joint_solve"])
def test_edge_pass_with_a_new_fault_is_dropped(field):
    cams = [_cam(0, "kb4", F200)]
    ok, bad = _res(cams, 0.2), _res(cams, 0.2, **{field: {"failed": True}})
    assert T.edge_pass_worse(ok, bad) and T.edge_pass_worse(ok, _res([], 0.2))
    assert T.edge_pass_worse(bad, bad) is None and T.edge_pass_worse(ok, ok) is None


def test_narrow_camera_with_explicit_model_still_takes_the_edge_pass():
    ev = {"enabled": True, "cameras": {0: {"model": {"type": "kb4", "params":
                                                     [F200, F200, CX, CY, 0, 0, 0, 0]}}}}
    _b, calls, (_d, _r, name) = _run(ev, [_cam(0, "radtan", 600.0)])
    assert len(calls) == 4 and calls[2][3] == {0: None} and name == T.FINAL


def test_explicit_model_alone_takes_the_edge_pass():
    """With `enabled: auto` and no fisheye camera model, an explicit edge-view model is enough."""
    ev = {"cameras": {0: {"model": {"type": "kb4", "params": [F200, F200, CX, CY, 0, 0, 0, 0]}}}}
    _b, calls, (_d, _r, name) = _run(ev, [_cam(0, "radtan", 600.0)], models=("radtan",))
    assert len(calls) == 4 and calls[2][3] == {0: None} and name == T.FINAL


@pytest.mark.parametrize("typ,kept", [("equidistant", [20.0, 87.0]), ("kb4", [20.0, 87.0, 89.0, 95.0])])
def test_equidistant_edge_pass_is_solved_without_the_corners_near_90(typ, kept):
    """equidistant has no pixel past 90 deg, and its solve stalls when corners cross that angle."""
    import math
    from mvis.core.types import FrameObservations, Observation
    angles = [20.0, 87.0, 89.0, 95.0]
    solved = []

    def detect(b, name, em):
        frame = FrameObservations(0, 0.0, [Observation(i, [CX + F200 * math.radians(a), CY])
                                           for i, a in enumerate(angles)])
        empty = FrameObservations(0, 1.0, [])
        return types.SimpleNamespace(all_frames={0: [frame, empty]}, all_frames_full_rate={0: [frame, empty]},
                                     image_sizes={0: (W, H)})

    def solve(det, b, start):
        solved.append([angles[o.point_id] for o in det.all_frames[0][0].observations])
        assert len(det.all_frames[0]) == 2                  # frames stay, only corners go
        return types.SimpleNamespace(cameras=[_cam(0, typ, F200)]), 1.0, {}
    bc = _board_cfg({})
    T.detect_and_solve(create_board(bc), bc, detect, solve, log=lambda m: None, models=(typ,))
    assert solved == [angles, kept]                         # the plain pass keeps them all


def test_bad_two_pass_and_board_fit_values_raise():
    with pytest.raises(ValueError):
        T.mode({"enabled": True, "two_pass": "false"})
    m = {"type": "equidistant", "params": [300.0, 300.0, 640.0, 512.0, 0.0, 0.0, 0.0, 0.0]}
    with pytest.raises(ValueError):
        C.resolve(C.load({"defaults": {"choose": {"board_fit": "yes"}}}), 0, 1280, 1024, m)


@pytest.mark.parametrize("fov,wide", [(130, False), (150, True)])
def test_auto_threshold_is_140_deg(fov, wide):
    import math
    f = (W ** 2 + H ** 2) ** 0.5 / 2 / math.radians(fov / 2)    # kb4 with zero k: r = f * theta
    em = T.edge_models([_cam(0, "kb4", f)], {0: (W, H)}, "auto", C.load({"enabled": True}),
                       log=lambda m: None)
    assert T.TWO_PASS_FOV_DEG == 140.0 and (0 in em) is wide


def test_reach_from_plain_pass_corners():
    import math
    import numpy as np
    from mvis.core.types import FrameObservations, Observation
    from mvis.detection.fisheye_edge.model import FisheyeModel
    model = {"type": "kb4", "params": [F200, F200, CX, CY, 0, 0, 0, 0]}
    fm = FisheyeModel(**model)
    px = [fm.project(np.array([[math.sin(math.radians(t)), 0.0, math.cos(math.radians(t))]]))[0][0]
          for t in (20.0, 61.0, 83.5)]
    frames = {0: [FrameObservations(0, 0.0, [Observation(i, p) for i, p in enumerate(px)])]}
    assert T.reach_deg(model, frames[0]) == pytest.approx(83.5, abs=1e-3)
    assert T.reach_deg(model, []) is None
    # only with views.reach_margin_deg set does the edge model carry the reach
    cams, sizes, log = [_cam(0, "kb4", F200)], {0: (W, H)}, (lambda m: None)
    em = T.edge_models(cams, sizes, "on", C.load({"enabled": True, "defaults": {"views": {"reach_margin_deg": None}}}),
                       log=log, frames=frames)
    assert "reach_deg" not in em[0]
    cfg = C.load({"enabled": True, "defaults": {"views": {"reach_margin_deg": 10}}})
    em = T.edge_models(cams, sizes, "on", cfg, log=log, frames=frames)
    assert em[0]["reach_deg"] == pytest.approx(83.5, abs=1e-3)
    assert C.resolve(cfg, 0, W, H, em[0]).theta_max_deg == pytest.approx(93.5, abs=1e-3)
    assert "reach_deg" not in T.edge_models(cams, sizes, "on", cfg, log=log)[0]


def test_dropped_edge_pass_is_in_the_full_yaml():
    from mvis.core.types import CalibrationResult
    from mvis.io.output_writer import OutputWriter
    r = CalibrationResult(cameras=[_cam(0, "kb4", F200)])
    assert "edge_pass_dropped" not in OutputWriter.to_full_dict(r)
    r.edge_pass_dropped = "cam 0 median error 0.39 -> 7.33 px"
    assert OutputWriter.to_full_dict(r)["edge_pass_dropped"] == r.edge_pass_dropped
