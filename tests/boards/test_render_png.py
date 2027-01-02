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
"""Tests for mvis.boards.render_png and emit: shipped screen boards regenerate pixel for pixel, MVIS finds every
dot at the board file's sizes, centres are exact, ruler marks stay inside three dots, coded boards read back."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mvis.boards import codes
from mvis.boards.emit import MM_PER_PX_2560, board_block
from mvis.boards.render_png import bold_mark_px, render_coded_dotboard, render_dotboard
from mvis.core.config import BoardConfig
from mvis.detection.board_factory import create_board

BOARDS = Path(__file__).parents[2] / "examples" / "boards"
SHIPPED = {"dotboard_5x7_2560x1440": dict(cols=5, rows=7),
           "dotboard_5x7_big_2560x1440": dict(cols=5, rows=7, spacing_px=191, dot_px=172, mark_px=bold_mark_px(172))}


@pytest.mark.parametrize("stem", SHIPPED)
def test_shipped_board_regenerates_and_its_file_matches(stem):
    img, info = render_dotboard(**SHIPPED[stem])
    file = cv2.imread(str(BOARDS / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    rows, cols = np.flatnonzero((img < 255).any(1)), np.flatnonzero((img < 255).any(0))
    box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    assert np.array_equal(img[box], file[box])        # the pattern; the file also has the text line in its margin
    cfg = yaml.safe_load((BOARDS / f"{stem}_mvis.yaml").read_text(encoding="utf-8"))["board"]
    assert cfg == board_block(info, MM_PER_PX_2560)


def test_big_dot_board_is_found_at_its_sizes():
    cfg = yaml.safe_load((BOARDS / "dotboard_5x7_big_2560x1440_mvis.yaml").read_text(encoding="utf-8"))["board"]
    board = create_board(BoardConfig(**cfg))
    obs = board.detect(cv2.imread(str(BOARDS / "dotboard_5x7_big_2560x1440.png"), cv2.IMREAD_GRAYSCALE))
    assert [o.point_id for o in obs] == list(range(35))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs]) / (MM_PER_PX_2560 / 1000)
    assert np.abs(uv - xy - (uv - xy).mean(axis=0)).max() < 0.1          # 1:1 on screen: a pure shift


@pytest.mark.parametrize("name", ["20x11", "15x8", "12x7"])         # the 10x6 code has no shipped board
def test_shipped_coded_board_is_found_whole_at_its_sizes(name):
    cfg = yaml.safe_load((BOARDS / f"coded_dotboard_{name}_2560x1440_mvis.yaml").read_text(encoding="utf-8"))["board"]
    board = create_board(BoardConfig(**cfg))
    obs = board.detect(cv2.imread(str(BOARDS / f"coded_dotboard_{name}_2560x1440.png"), cv2.IMREAD_GRAYSCALE))
    assert [o.point_id for o in obs] == list(range(board.num_points()))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs]) / (MM_PER_PX_2560 / 1000)
    assert np.abs(uv - xy - (uv - xy).mean(axis=0)).max() < 0.1          # 1:1 on screen: a pure shift


def _centroids(img):
    n, lab, stats, cen = cv2.connectedComponentsWithStats((img < 128).astype(np.uint8), 8)
    return cen[1:], stats[1:, cv2.CC_STAT_AREA]


def test_coded_board_centres_are_exact_and_the_code_reads_back():
    code = codes.own_code("12x7")
    img, info = render_coded_dotboard(code, 205, 136, 84, marks=False)
    cen, area = _centroids(img)
    order = np.lexsort((cen[:, 0], np.round(cen[:, 1])))
    cen, area = cen[order], area[order]
    r, c = np.divmod(np.arange(code.size), code.shape[1])
    want = np.column_stack([info["first_centre"][0] + c * 205, info["first_centre"][1] + r * 205])
    assert np.abs(cen - want).max() < 0.01
    assert np.array_equal((area > area.mean()).astype(int).reshape(code.shape), code)


@pytest.mark.parametrize("bold", [False, True])
def test_marks_stay_in_three_dots_keep_centres_black_and_cost_little_ink(bold):
    d = 172
    kw = dict(cols=5, rows=7, spacing_px=191, dot_px=d, mark_px=bold_mark_px(d) if bold else None)
    plain, info = render_dotboard(**{**kw, "marks": False})
    marked, _ = render_dotboard(**kw)
    changed = np.argwhere(plain != marked)
    s, l, t = info["spacing_px"], info["left"], info["top"]
    tl = [(l, t), (l + 8 * s, t), (l, t + 6 * s)]
    inside = [any(x0 <= x < x0 + d and y0 <= y < y0 + d for x0, y0 in tl) for y, x in changed]
    assert all(inside)
    for x0, y0 in tl:
        assert marked[y0 + d // 2 - 1: y0 + d // 2 + 1, x0 + d // 2 - 1: x0 + d // 2 + 1].max() == 0
    assert len(changed) / (np.pi * d * d / 4) < 0.05 * 3


@pytest.mark.parametrize("kw", [dict(cols=5, rows=6), dict(cols=5, rows=7, spacing_px=100, dot_px=100),
                                dict(cols=5, rows=7, spacing_px=400, dot_px=200)])
def test_dotboard_refuses_bad_layouts(kw):
    with pytest.raises(ValueError):
        render_dotboard(**kw)


def test_small_dots_get_no_marks_and_mixed_parity_is_refused():
    img, info = render_dotboard(15, 21, 1280, 720)                    # 14 px dots: no marks, no error
    assert info["dot_px"] < 20 and info["marked_px"] is None and set(np.unique(img)) <= {0, 255}
    _, ci = render_coded_dotboard(np.ones((5, 6), int), 40, 16, 8)
    assert ci["marked_px"] is None
    with pytest.raises(ValueError):
        render_coded_dotboard(codes.own_code("10x6"), 240, 158, 97)


# chessboard, AprilGrid, ChArUco, ArUco grid: the emitted board block lets MVIS's own detector find every point of
# the rendered image in order, where the block's sizes put it (a pure shift on a 1:1 screen)
from mvis.boards.emit import kalibr_yaml                                    # noqa: E402
from mvis.boards.render_png import (render_aprilgrid, render_aruco_grid,  # noqa: E402
                                    render_charuco, render_chessboard)

ROUND_TRIP = {
    "chessboard_10x7": lambda: render_chessboard(10, 7),
    "aprilgrid_6x6": lambda: render_aprilgrid(6, 6),
    "charuco_14x9": lambda: render_charuco(14, 9, 144, 108, "DICT_5X5_250"),
    "charuco_legacy_6x5": lambda: render_charuco(6, 5, 200, 150, "DICT_5X5_250", legacy=True),
    "aruco_5x4": lambda: render_aruco_grid(5, 4, 220, 60, "DICT_6X6_250"),
}


@pytest.mark.parametrize("name", ROUND_TRIP)
def test_rendered_board_round_trips_through_mvis_detection(name):
    if name.startswith("aprilgrid"):
        pytest.importorskip("aprilgrid")
    img, info = ROUND_TRIP[name]()
    board = create_board(BoardConfig(**board_block(info, MM_PER_PX_2560)))
    obs = board.detect(img)
    ids = [o.point_id for o in obs]
    assert sorted(ids) == list(range(board.num_points())), f"{len(ids)} of {board.num_points()} found"
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs]) / (MM_PER_PX_2560 / 1000)
    if name.startswith("aprilgrid"):
        xy[:, 1] *= -1               # Kalibr's AprilGrid frame: tag 0 bottom left, y up
    # unrefined ArUco corners sit on the centres of the marker's edge pixels: +-0.5 px from the true corner
    tol = 0.51 if name.startswith("aruco") else 0.05
    assert np.abs(uv - xy - (uv - xy).mean(axis=0)).max() < tol


def test_kalibr_files_count_inner_corners_and_tags():
    k = yaml.safe_load(kalibr_yaml(render_chessboard(10, 7)[1], MM_PER_PX_2560))
    assert (k["targetCols"], k["targetRows"], k["rowSpacingMeters"]) == (9, 6, 0.04347)
    pytest.importorskip("aprilgrid")
    a = yaml.safe_load(kalibr_yaml(render_aprilgrid(6, 6)[1], MM_PER_PX_2560))
    assert (a["tagCols"], a["tagSize"], a["tagSpacing"]) == (6, 0.04347, 0.3)


def test_square_boards_small_dictionaries_and_too_many_tags_are_refused():
    with pytest.raises(ValueError):
        render_chessboard(8, 8)
    for bad in (lambda: render_charuco(14, 9, 144, 108, "DICT_4X4_50"),       # 63 markers needed
                lambda: render_aruco_grid(10, 10, 100, 20, "DICT_6X6_50"),   # 100 markers needed
                lambda: render_aruco_grid(3, 3, 100, 20, "DICT_5x5_250")):   # misspelled
        with pytest.raises(ValueError):
            bad()
    pytest.importorskip("aprilgrid")
    with pytest.raises(ValueError):
        render_aprilgrid(30, 30)
