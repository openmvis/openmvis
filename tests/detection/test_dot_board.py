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
"""Dot board (`board_type: dotboard`, OpenCV asymmetric circles grid): layout, dot
centres in rendered views, fixed ids under a 180 degree turn, config wiring, the
detection store, and a camera calibration from rendered views."""
import copy
import pickle

import cv2
import numpy as np
import pytest

from mvis.core.config import BoardConfig, CalibrationConfig
from mvis.core.config_validator import validate_config
from mvis.core.types import FrameObservations
from mvis.detection.board_factory import create_board
from mvis.detection.dot_board import MAX_CANDS, DotBoard
from mvis.mvisdb.bridge import board_from_geometry
from mvis.mvisdb.mvisdatabase import BoardType

ROWS, COLS, S, D = 11, 9, 0.0315, 0.0125     # a 9x11 screen board, metres
PPM = 2000.0                                 # rendered canvas pixels per metre
MARGIN = S                                   # white border around the grid (m)
_K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]])
_IMG = (640, 480)
_SS = 4
_UP = np.array([[_SS, 0, (_SS - 1) / 2], [0, _SS, (_SS - 1) / 2], [0, 0, 1.0]])  # image -> 4x
# board metres -> canvas pixel-centre coordinates
_A = np.array([[PPM, 0, MARGIN * PPM - 0.5], [0, PPM, MARGIN * PPM - 0.5], [0, 0, 1.0]])


def _canvas():
    board = DotBoard(ROWS, COLS, S, D)
    w = int(round((2 * (COLS - 1) + 1) * S * PPM + 2 * MARGIN * PPM))
    h = int(round((ROWS - 1) * S * PPM + 2 * MARGIN * PPM))
    img = np.full((h, w), 255, np.uint8)
    sh = 4                                                     # cv2 fixed-point bits
    for x, y, _ in board.all_points_3d():
        u, v = _A[:2] @ [x, y, 1.0]
        cv2.circle(img, (int(round(u * 2 ** sh)), int(round(v * 2 ** sh))),
                   int(round(D / 2 * PPM * 2 ** sh)), 0, -1, cv2.LINE_AA, sh)
    return img


_CANVAS = _canvas()
_CENTRE = np.array([(2 * (COLS - 1) + 1) * S / 2, (ROWS - 1) * S / 2, 0.0])


def _render(rvec, tvec):
    """Pinhole image of the board at pose (rvec, tvec) (board in camera), rendered 4x and
    area-downsampled, and the projected centre of every dot."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    H = _K @ np.column_stack([R[:, 0], R[:, 1], tvec])
    big = cv2.warpPerspective(_CANVAS, _UP @ H @ np.linalg.inv(_A),
                              (_IMG[0] * _SS, _IMG[1] * _SS), flags=cv2.INTER_LINEAR,
                              borderValue=255)
    img = cv2.resize(big, _IMG, interpolation=cv2.INTER_AREA)
    uv, _ = cv2.projectPoints(DotBoard(ROWS, COLS, S).all_points_3d(), np.asarray(rvec, float),
                              np.asarray(tvec, float), _K, np.zeros(5))
    return img, uv.reshape(-1, 2)


def _pose(rng, z=(0.75, 1.0), tilt=0.45, roll=0.0):
    rvec = np.r_[rng.uniform(-tilt, tilt, 2), roll + rng.uniform(-0.3, 0.3)]
    R, _ = cv2.Rodrigues(rvec)
    t = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), rng.uniform(*z)]) - R @ _CENTRE
    return rvec, t


def test_points_follow_opencv_asymmetric_layout():
    board = DotBoard(ROWS, COLS, S)
    pts = board.all_points_3d()
    assert board.num_points() == len(pts) == ROWS * COLS
    # cv::calibrateCamera sample: ((2 * j + i % 2) * s, i * s, 0), i = row, j = column
    expected = [((2 * j + i % 2) * S, i * S, 0.0) for i in range(ROWS) for j in range(COLS)]
    np.testing.assert_allclose(pts, expected, atol=1e-15)
    np.testing.assert_allclose(board.point_3d(COLS + 2), [5 * S, S, 0.0])


def test_grid_columns_are_straight_lines():
    """grid_rc columns hold dots on one board line (constant x): the focal initialisation
    fits lines through them. Plain id % cols columns would zigzag."""
    board = DotBoard(ROWS, COLS, S)
    pts = board.all_points_3d()
    cols = {}
    for pid in range(board.num_points()):
        r, c = board.grid_rc(pid)
        assert r == pid // COLS
        cols.setdefault(c, []).append(pts[pid][0])
    assert len(cols) == 2 * COLS
    assert all(np.ptp(xs) == 0 for xs in cols.values())


def test_frontal_board_every_dot_in_order():
    obs = DotBoard(ROWS, COLS, S).detect(cv2.resize(_CANVAS, None, fx=0.25, fy=0.25,
                                                    interpolation=cv2.INTER_AREA))
    assert [o.point_id for o in obs] == list(range(ROWS * COLS))
    truth = ((DotBoard(ROWS, COLS, S).all_points_3d()[:, :2] + MARGIN) * PPM) * 0.25 - 0.5
    assert np.abs(np.array([o.pixel for o in obs]) - truth).max() < 0.05


def test_tilted_views_dots_within_a_tenth_px():
    """Tilted views, dots about 6-8 px wide: every dot within 0.1 px of its projected
    centre (the ellipse-centre bias is well below that at this size)."""
    board, rng, n = DotBoard(ROWS, COLS, S), np.random.RandomState(1), 0
    for _ in range(8):
        img, truth = _render(*_pose(rng))
        obs = board.detect(img)
        if not obs:
            continue
        n += 1
        err = np.array([o.pixel - truth[o.point_id] for o in obs])
        assert np.abs(err).max() < 0.1
    assert n >= 6


@pytest.mark.parametrize("roll", [0.0, np.pi / 2, np.pi, -np.pi / 2])
def test_ids_stay_on_their_dots_when_the_board_turns(roll):
    """Odd row count: the same physical dot keeps its id at any roll, including upside
    down (an even count would flip the order there)."""
    img, truth = _render(*_pose(np.random.RandomState(2), z=(0.85, 0.9), tilt=0.2, roll=roll))
    obs = DotBoard(ROWS, COLS, S).detect(img)
    assert len(obs) == ROWS * COLS
    assert np.abs(np.array([o.pixel - truth[o.point_id] for o in obs])).max() < 0.1


def test_small_specks_around_the_board_are_ignored():
    """A wide, sharp view (e.g. the Insight 9 RGB camera) shows many dark specks smaller
    than the dots: keys, cables, JPEG noise. They stop OpenCV's grid finder; the retry
    among only the blobs of the dots' size finds every dot, unmoved."""
    board, rng = DotBoard(ROWS, COLS, S), np.random.RandomState(3)
    img, truth = _render(*_pose(rng, z=(0.6, 0.6), tilt=0.2))
    plain = np.array([o.pixel for o in board.detect(img)])
    img, n = img.copy(), 0
    while n < 150:
        u, v = rng.uniform(0, _IMG[0]), rng.uniform(0, _IMG[1])
        if np.hypot(*(truth - (u, v)).T).min() > 12:
            cv2.circle(img, (int(u), int(v)), 2, 0, -1)
            n += 1
    p = cv2.SimpleBlobDetector_Params()
    p.minArea = 8                                            # blobs down to a 3 px dot
    assert not cv2.findCirclesGrid(img, (COLS, ROWS), flags=cv2.CALIB_CB_ASYMMETRIC_GRID,
                                   blobDetector=cv2.SimpleBlobDetector_create(p))[0]
    obs = board.detect(img)
    assert len(obs) == ROWS * COLS
    assert np.abs(np.array([o.pixel for o in obs]) - plain).max() < 1e-3   # same centres


@pytest.mark.parametrize("seed", [0, 2, 4])
def test_dim_screen_darker_at_the_bottom_above_a_dark_frame(seed):
    """A screen seen at white ~170, fading to ~120 toward the bottom, with a dark frame
    (bezel, desk) just below the bottom row, as the Insight 9 sees the monitor. Blob
    thresholds above the local white merged the bottom dots with the frame (2026-12-20:
    up to 0.8 px off, or dropped); thresholds relative to the local white find every dot
    at its centre."""
    img, truth = _render(*_pose(np.random.RandomState(seed), tilt=0.3))
    rng = np.random.RandomState(seed)
    out = img.astype(np.float32) / 255 * np.linspace(170, 120, img.shape[0])[:, None]
    out[int(truth[:, 1].max() + 0.45 * np.linalg.norm(truth[1] - truth[0])):] = 60
    out = np.clip(out + rng.normal(0, 2, out.shape), 0, 255).astype(np.uint8)
    obs = DotBoard(ROWS, COLS, S).detect(out)
    assert len(obs) == ROWS * COLS
    assert np.abs(np.array([o.pixel - truth[o.point_id] for o in obs])).max() < 0.05


def test_dots_washed_out_by_glare_are_found():
    """A reflection on the screen lifts the dots under it to over half the white (seen
    on the Insight 9 stereo cameras): they show only at the higher levels (none at
    DOT_LEVEL alone), and every dot is still found. The glare's slope across a dot moves
    its centre by about 0.1 px (the old blob detector's too, which also lost 5 dots)."""
    img, truth = _render(*_pose(np.random.RandomState(5), tilt=0.3))
    u, v = truth[ROWS // 2 * COLS + COLS // 2]
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    glare = 150 * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 40.0 ** 2))
    out = np.clip(img * 0.65 + glare, 0, 255).astype(np.uint8)
    obs = DotBoard(ROWS, COLS, S).detect(out)
    assert len(obs) == ROWS * COLS
    assert np.abs(np.array([o.pixel - truth[o.point_id] for o in obs])).max() < 0.15


@pytest.mark.parametrize("dot", [0, 30, 50, 98])     # corner, edge, middle, corner
def test_a_dot_pulled_off_the_grid_is_dropped(dot):
    """A dot merged with a guide dash through a soft lens: its centre is pulled toward
    the dash. The neighbour fit drops that dot and keeps every other one."""
    board = DotBoard(ROWS, COLS, S)
    img, _ = _render(*_pose(np.random.RandomState(4), tilt=0.3))
    uv = np.array([o.pixel for o in board.detect(img)])
    assert len(uv) == ROWS * COLS
    s_px = np.linalg.norm(uv[1] - uv[0]) / 2                  # dots in a row are 2s apart
    uv[dot] += [0.1 * s_px, 0.05 * s_px]
    assert list(board._on_grid(uv)) == [i for i in range(ROWS * COLS) if i != dot]
    board._max_grid_dev = 0                                    # 0 switches the filter off
    assert len(board._on_grid(uv)) == ROWS * COLS


def test_small_boards_are_checked_too():
    """3 x 5 = 15 dots, fewer than GRID_NEIGHBOURS: the fit uses all the other dots."""
    small = DotBoard(3, 5, S)
    g = small.all_points_3d()[:, :2] / S
    uv = 40.0 * g + 0.4 * g ** 2 + [100.0, 80.0]                 # a smooth, curved view
    assert len(small._on_grid(uv)) == 15
    uv[7] += [3.0, 0.0]                                          # 0.075 spacing off
    assert 7 not in small._on_grid(uv) and len(small._on_grid(uv)) == 14


def test_the_smallest_board_is_checked_too():
    """3 x 3 = 9 dots, too few for a cubic fit: a lower-order one still drops a bad dot."""
    small = DotBoard(3, 3, S)
    g = small.all_points_3d()[:, :2] / S
    uv = 40.0 * g + [100.0, 80.0]
    assert len(small._on_grid(uv)) == 9
    uv[4] += [3.0, 0.0]                                          # 0.075 spacing off
    assert list(small._on_grid(uv)) == [0, 1, 2, 3, 5, 6, 7, 8]


def test_the_check_stops_once_the_view_is_lost():
    """Past a third of the dots dropped, `detect` rejects the view: no more fits."""
    board = DotBoard(ROWS, COLS, S)
    rng = np.random.RandomState(0)
    uv = 40.0 * board.all_points_3d()[:, :2] / S + rng.uniform(-8, 8, (ROWS * COLS, 2))
    keep = board._on_grid(uv)
    assert len(keep) == int(np.ceil(2 * ROWS * COLS / 3)) - 1


def test_clutter_past_the_cap_is_not_given_to_the_grid_finder():
    board = DotBoard(3, 3, S)
    cands = [(np.array([float(i), 0.0]), 10.0, None) for i in range(MAX_CANDS + 1)]
    seen = []
    board._find_grid = lambda pts: seen.append(len(pts))
    assert board._order(cands) is None and seen == []


def test_a_point_the_grid_finder_adds_is_never_returned():
    """OpenCV's grid finder can add a point where it expects a dot and sees none. Every
    point it returns must be one of the found dots, or the order is not used."""
    board = DotBoard(ROWS, COLS, S)
    img, _ = _render(*_pose(np.random.RandomState(5), tilt=0.3))
    cands = board._candidates(board._flat_field(img))
    assert board._order(cands) is not None
    real_find = board._find_grid

    def adds_a_point(pts):
        found = real_find(pts)
        found[17] += 3.0                # a point 3 px from any found dot
        return found

    board._find_grid = adds_a_point
    assert board._order(cands) is None


def test_missing_dots_give_no_detection():
    img, _ = _render([0.0, 0.0, 0.0], np.array([0.05, 0.0, 0.8]) - _CENTRE)
    img = img.copy()
    img[:, :230] = 255                    # cut off the two left columns of dots
    assert DotBoard(ROWS, COLS, S).detect(img) == []


def test_copies_and_pickles_rebuild_the_detector():
    img, _ = _render([0.1, -0.1, 0.0], np.array([0.0, 0.0, 0.85]) - _CENTRE)
    board = DotBoard(ROWS, COLS, S)
    n = len(board.detect(img))
    assert n == ROWS * COLS
    for other in (copy.deepcopy(board), pickle.loads(pickle.dumps(board))):
        assert len(other.detect(img)) == n


@pytest.mark.parametrize("kw, msg", [
    (dict(rows=10), "odd"),
    (dict(cols=2), "at least 3"),
    (dict(dot_diameter=0.04), "dot_diameter"),
])
def test_bad_boards_are_refused(kw, msg):
    b = dict(board_type="dotboard", rows=ROWS, cols=COLS, square_size=S, dot_diameter=D)
    b.update(kw)
    errors = validate_config(CalibrationConfig(board=BoardConfig(**b)))
    assert any(msg in e for e in errors), errors
    with pytest.raises(ValueError):
        DotBoard(b["rows"], b["cols"], S, b["dot_diameter"])


def test_config_builds_the_board():
    board = create_board(BoardConfig(board_type="dotboard", rows=ROWS, cols=COLS,
                                     square_size=S, dot_diameter=D))
    assert isinstance(board, DotBoard)
    assert (board.rows, board.cols, board.num_points()) == (ROWS, COLS, 99)


def test_store_keeps_the_dot_positions(tmp_path):
    """mvisdb has no 'dotboard' type: the board is stored as chessboard rows, but with
    each point's own position, so the shifted rows survive a save + load."""
    from mvis.mvisdb.bridge import db_from_frame_observations
    from mvis.mvisdb.manager import DatabaseManager
    board = DotBoard(ROWS, COLS, S, D)
    db_board = board_from_geometry(board)
    assert db_board.board_type is BoardType.CHESSBOARD and db_board.corners_per_tag == 1
    np.testing.assert_allclose([db_board.pts[i].board_pt_3d for i in range(99)], board.all_points_3d())
    img, _ = _render([0.1, -0.1, 0.0], np.array([0.0, 0.0, 0.85]) - _CENTRE)
    obs = board.detect(img)
    frames = {0: [FrameObservations(camera_id=0, timestamp=0.0, observations=obs, image_size=_IMG)]}
    db = db_from_frame_observations(frames, board, image_sizes={0: _IMG})
    m = DatabaseManager()
    m.save(db, tmp_path / "d.mvisdb", attach_run=False)
    back = m.load(tmp_path / "d.mvisdb")
    ids = [d.point_id for d in back.camera(0).frames[0].board_detections[0].detections]
    assert ids == list(range(99))
    saved = next(iter(back.boards.values()))
    np.testing.assert_allclose([saved.pts[i].board_pt_3d for i in range(99)], board.all_points_3d())


def test_fingerprint_follows_the_detector_settings():
    from mvis.detection.chessboard import Chessboard
    from mvis.io.capture_key import board_fingerprint
    base = board_fingerprint(DotBoard(ROWS, COLS, S))
    assert base != board_fingerprint(Chessboard(ROWS, COLS, S))
    for knob in ("_min_area", "_max_area", "_min_inertia", "_min_convexity", "_level",
                 "_max_grid_dev", "_detector_rev"):
        b = DotBoard(ROWS, COLS, S)
        setattr(b, knob, getattr(b, knob) * 2)
        assert board_fingerprint(b) != base, knob
    # the dot diameter is written out only: filling it in keeps the cached detections
    assert board_fingerprint(DotBoard(ROWS, COLS, S, D)) == base


def test_board_subclasses_stay_single_point():
    from mvis.detection.corner_subsample import single_point_board, single_point_board_type

    class MyDots(DotBoard):
        pass

    assert single_point_board(MyDots(ROWS, COLS, S)) == "dot"
    assert single_point_board_type("dotboard") == "dot"
    assert single_point_board_type("charuco") == "ChArUco"
    assert single_point_board_type("apriltag") is None


# what looper-insight9 scripts/make_dotboard.py writes for the 2560x1440 monitor
_SCREEN_BOARD = """board:
  board_type: dotboard
  rows: 11
  cols: 9
  square_size: 0.0315158
  dot_diameter: 0.0124976
"""


def test_screen_board_file_parses_with_all_points(tmp_path, caplog):
    from mvis.core.config_parser import parse_cam_imu_config, parse_cam_run_config
    p = tmp_path / "cam_imu.yaml"
    p.write_text("mode: cam-imu\n" + _SCREEN_BOARD + "solve:\n  corner_subsample: two_anti\n", encoding="utf-8")
    with caplog.at_level("WARNING", logger="mvis.core.config_parser"):
        cfg = parse_cam_imu_config(str(p))
    assert "unknown key" not in caplog.text
    assert "no meaning on a dot board" in caplog.text
    assert cfg.solve.corner_subsample == "all"
    assert create_board(cfg.board).num_points() == 99
    q = tmp_path / "cam.yaml"
    q.write_text(_SCREEN_BOARD + "input:\n  cameras: []\n", encoding="utf-8")
    assert parse_cam_run_config(str(q)).corner_subsample == "all"   # default two_anti


def test_doctor_checks_the_dot_block(tmp_path):
    from mvis.doctor import check_config as cc
    p = tmp_path / "c.yaml"
    p.write_text("mode: cam-imu\n" + _SCREEN_BOARD, encoding="utf-8")
    good = {f.id: f.status for f in cc.check_config(str(p))}
    assert good["board.dot_layout"] == "pass" and "config.unknown_key" not in good
    p.write_text("mode: cam-imu\n" + _SCREEN_BOARD.replace("rows: 11", "rows: 10"), encoding="utf-8")
    assert {f.id: f.status for f in cc.check_config(str(p))}["board.dot_layout"] == "fail"


def test_calibrates_a_camera_from_rendered_views(caplog):
    """Rendered tilted views: the camera-only pipeline recovers fx = fy = 500, cx = 320,
    cy = 240, and a two_anti request thins nothing."""
    from mvis.calibration.pipeline_cam import CalibrationPipeline, PipelineConfig
    board, rng, frames = DotBoard(ROWS, COLS, S, D), np.random.RandomState(3), []
    while len(frames) < 14:
        img, _ = _render(*_pose(rng, z=(0.7, 1.0), tilt=0.5))
        obs = board.detect(img)
        if obs:
            frames.append(FrameObservations(camera_id=0, timestamp=0.1 * len(frames),
                                            observations=obs, image_size=_IMG))
    pc = PipelineConfig(max_iterations=10, max_iterations_single=10,
                        rerun_after_outlier_rejection=False,
                        distortion_models={0: "radtan"}, verbose=False)
    pc.corner_subsample = "two_anti"
    with caplog.at_level("INFO", logger="mvis.calibration.pipeline_cam"):
        r = CalibrationPipeline(board, pc).run({0: frames}, {0: _IMG})
    assert "no meaning on a dot board" in caplog.text
    assert "Corner subsample (" not in caplog.text
    fx, fy, cx, cy = np.asarray(r.cameras[0].intrinsics, float)[:4]
    np.testing.assert_allclose([fx, fy, cx, cy], [500, 500, 320, 240], atol=0.5)
    from mvis.io.output_writer import OutputWriter
    b = OutputWriter.to_full_dict(r, board=board)["board"]
    assert (b["type"], b["square_size"], b["dot_diameter"]) == ("DotBoard", S, D)



def test_line_fit_focal_start_uses_straight_dot_columns():
    """Equidistant (and every non-radtan model) starts from circles fitted through board
    rows and columns of a fisheye image. Dot columns zigzag in id order; `grid_rc` gives
    straight ones. Dots projected through an equidistant f = 330 lens (the Insight 9
    stereo cameras): the start lands within 15 % of 330, as it does for a chessboard of
    the same size and poses (363-370 vs 365-372 over four seeds, 2026-12-13); the solve
    refines it."""
    from mvis.calibration.initializer import Initializer
    from mvis.core.types import Observation
    f, size = 330.0, (544, 640)
    board, rng, frames = DotBoard(ROWS, COLS, S), np.random.RandomState(4), []
    for k in range(10):
        rvec, t = _pose(rng, z=(0.4, 0.6), tilt=0.5)
        R, _ = cv2.Rodrigues(rvec)
        p = board.all_points_3d() @ R.T + t
        th = np.arctan2(np.hypot(p[:, 0], p[:, 1]), p[:, 2])
        uv = f * th[:, None] * p[:, :2] / np.hypot(p[:, 0], p[:, 1])[:, None] + [271.5, 319.5]
        obs = [Observation(point_id=i, pixel=uv[i], row=int(uv[i][1])) for i in range(len(uv))]
        frames.append(FrameObservations(camera_id=0, timestamp=0.1 * k, observations=obs,
                                        image_size=size))
    intr, _ = Initializer(board).init_intrinsics_opencv(frames, size, "equidistant")
    assert abs(intr[0] - f) < 0.15 * f, intr


def test_shipped_screen_board_is_found_at_its_sizes():
    """examples/boards: the board file parses, and on its PNG shown 1:1 every dot is found,
    in id order, where the board file's sizes put it at the stated 0.2716875 mm pixel pitch."""
    from pathlib import Path
    import yaml
    root = Path(__file__).parents[2] / "examples" / "boards"
    cfg = yaml.safe_load((root / "dotboard_5x7_2560x1440_mvis.yaml").read_text(encoding="utf-8"))["board"]
    board = create_board(BoardConfig(**cfg))
    img = cv2.imread(str(root / "dotboard_5x7_2560x1440.png"), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (1440, 2560)
    obs = board.detect(img)
    assert [o.point_id for o in obs] == list(range(board.num_points())) == list(range(35))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs]) / 0.2716875e-3   # metres -> screen px
    shift = (uv - xy).mean(axis=0)                 # 1:1 on screen: a pure shift, no scale or turn
    assert np.abs(uv - xy - shift).max() < 0.1
