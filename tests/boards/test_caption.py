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
"""The text line in a screen board's margin: it never touches the pattern, and detection does not change."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mvis.boards import codes
from mvis.boards.caption import EDGE_PX, GAP_PX, GREY, caption_parts, draw_caption
from mvis.boards.make import SHIPPED, _screen, make_board
from mvis.core.config import BoardConfig
from mvis.detection.board_factory import create_board

BOARDS = Path(__file__).parents[2] / "examples" / "boards"
SCREEN = [r for r in SHIPPED if "screen" in r]


def _recipe(r):
    if "own" in r:
        code = codes.own_code(r["own"])
        r = {**r, "code": code, "rows": code.shape[0], "cols": code.shape[1]}
    return r


def _name(r):
    return r.get("name") or f"{ {'apriltag': 'aprilgrid'}.get(r['type'], r['type']) }_{r.get('own') or '%dx%d' % (r['cols'], r['rows'])}_2560x1440"


@pytest.mark.parametrize("r", SCREEN, ids=_name)
def test_shipped_screen_board_has_its_text_line_clear_of_the_pattern(r):
    if r["type"] == "apriltag":
        pytest.importorskip("aprilgrid")
    plain, info, _ = _screen(_recipe(r))
    img = plain.copy()
    place = draw_caption(img, caption_parts(info, _name(r)))
    assert place is not None and place["lines"][0].startswith("OpenMVIS") and f"config: {_name(r)}_mvis.yaml" in " ".join(place["lines"])
    assert np.array_equal(img, cv2.imread(str(BOARDS / f"{_name(r)}.png"), cv2.IMREAD_GRAYSCALE))   # what is shipped
    x0, y0, x1, y1 = place["box"]
    changed = img != plain
    assert changed.any() and not changed[:y0].any() and not changed[y1:].any() and not changed[:, :x0].any() and not changed[:, x1:].any()
    assert img[changed].min() >= GREY - 1                      # grey, never black
    ys, xs = np.nonzero(plain < 255)                            # the pattern
    gap = y0 - ys.max() - 1 if place["side"] == "bottom" else xs.min() - x1
    assert gap >= GAP_PX and min(x0, y0, img.shape[1] - x1, img.shape[0] - y1) >= EDGE_PX


@pytest.mark.parametrize("r", SCREEN, ids=_name)
def test_text_line_does_not_change_what_is_detected(r, tmp_path):
    """Plain detector on the board image and on a smaller, turned view of it: same points, same pixels."""
    if r["type"] == "apriltag":
        pytest.importorskip("aprilgrid")
    r = _recipe(r)
    make_board({**r, "caption": False, "name": "plain"}, tmp_path)
    make_board({**r, "name": "text"}, tmp_path)
    board = create_board(BoardConfig(**yaml.safe_load((tmp_path / "text_mvis.yaml").read_text(encoding="utf-8"))["board"]))
    a, b = (cv2.imread(str(tmp_path / f"{n}.png"), cv2.IMREAD_GRAYSCALE) for n in ("plain", "text"))
    assert (a != b).any()
    h, w = a.shape
    views = [np.eye(3), np.array([[0.42, -0.1, 0.34 * w], [0.08, 0.4, 0.25 * h], [0.00004, 0.00002, 1.0]])]
    for H in views:
        pa, pb = ({o.point_id: o.pixel for o in board.detect(cv2.warpPerspective(i, H, (w, h), borderValue=255)) or []}
                  for i in (a, b))
        assert len(pa) > 0 and pa.keys() == pb.keys()
        assert max(float(np.abs(np.subtract(pa[k], pb[k])).max()) for k in pa) < 0.02


def test_no_room_means_no_text_and_no_change():
    img = np.full((200, 300), 255, np.uint8)
    img[10:190, 10:290] = 0                                     # a pattern that fills the image
    before = img.copy()
    assert draw_caption(img, ["OpenMVIS"]) is None and np.array_equal(img, before)
    assert draw_caption(np.full((50, 50), 255, np.uint8), ["OpenMVIS"]) is None    # no pattern at all


def test_no_caption_flag_leaves_the_image_as_rendered(tmp_path):
    from mvis.boards.cli import add_board_subparser, run_board_command
    import argparse
    ap = argparse.ArgumentParser(); add_board_subparser(ap.add_subparsers(dest="cmd"))
    args = ["board", "make", "dotboard", "--cols", "5", "--rows", "7", "--screen", "2560x1440", "--out", str(tmp_path)]
    assert run_board_command(ap.parse_args(args + ["--no-caption"])) == 0
    plain = cv2.imread(str(tmp_path / "dotboard_5x7_2560x1440.png"), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(plain)) == {0, 255}
    assert run_board_command(ap.parse_args(args)) == 0
    assert GREY in np.unique(cv2.imread(str(tmp_path / "dotboard_5x7_2560x1440.png"), cv2.IMREAD_GRAYSCALE))
