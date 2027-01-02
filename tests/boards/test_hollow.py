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
"""Tests for the hollow coded dot board in the board layer: the screen stamp, the board file, print at true scale,
the `mvis board` command, the checks and the ruler rescale."""
import argparse
import shutil
import subprocess

import cv2
import numpy as np
import pytest
import yaml

from mvis.boards import codes
from mvis.boards.check import rescale, ruler_distances, validate_board
from mvis.boards.cli import _load_board, add_board_subparser, run_board_command
from mvis.boards.emit import board_block
from mvis.boards.make import make_board
from mvis.boards.render_png import hole_px_for, render_coded_dotboard, render_hollow_dotboard
from mvis.boards.spec import CodedDotboardSpec
from mvis.core.config import BoardConfig
from mvis.detection.board_factory import create_board
from mvis.detection.coded_dot_board import HollowCodedDotBoard

DPI = 200


def _run(*argv):
    p = argparse.ArgumentParser()
    add_board_subparser(p.add_subparsers(dest="command"))
    return run_board_command(p.parse_args(["board", *argv]))


@pytest.mark.parametrize("dot, ratio, hole", [(136, 0.5, 68), (158, 0.5, 80), (76, 0.5, 38), (137, 0.5, 69),
                                              (136, 0.4, 54), (108, 0.6, 64), (75, 0.4, 31)])
def test_hole_has_the_dots_parity_and_is_nearest_the_ratio(dot, ratio, hole):
    assert hole_px_for(dot, ratio) == hole and hole % 2 == dot % 2


def test_screen_board_differs_from_solid_dots_only_by_centred_holes():
    code = codes.own_code("12x7")
    img, info = render_hollow_dotboard(code, 205, 136, 68, marks=False)
    solid, _ = render_hollow_dotboard(np.zeros_like(code), 205, 136, 68, marks=False)
    same, _ = render_coded_dotboard(np.ones_like(code), 205, 136, 84, marks=False)
    assert np.array_equal(solid, same)                                    # the dots are the size board's large dots
    n, _, stats, cen = cv2.connectedComponentsWithStats((img != solid).astype(np.uint8), 8)
    assert n - 1 == int(code.sum()) and (stats[1:, cv2.CC_STAT_WIDTH] == 68).all()
    r, c = np.divmod(np.flatnonzero(code.ravel()), 12)
    want = np.column_stack([info["first_centre"][0] + c * 205, info["first_centre"][1] + r * 205])
    assert np.abs(cen[1:] - want).max() < 1e-9                            # each hole exactly on its dot's centre
    assert info["marked_px"] is None and info["code_kind"] == "hollow"


def test_cross_marks_sit_in_the_corner_rings_and_leave_the_centre_clear():
    code = codes.own_code("12x7")
    img, info = render_hollow_dotboard(code, 180, 116, 58)
    bare, binfo = render_hollow_dotboard(code, 180, 116, 58, marks=False)
    assert info["marked_px"] == (11 * 180, 6 * 180) and info["mark_px"] == 2 and binfo["marked_px"] is None
    ys, xs = np.nonzero(img != bare)
    fx, fy = info["first_centre"]
    dot = np.round((xs - fx) / 180) + 12 * np.round((ys - fy) / 180)      # which dot each changed pixel is in
    assert set(dot) == {0, 11, 72}                                        # top-left, top-right, bottom-left only
    dx, dy = xs - fx - 180 * np.round((xs - fx) / 180), ys - fy - 180 * np.round((ys - fy) / 180)
    r = np.hypot(dx, dy)
    assert r.min() >= 0.14 * 116 - 1 and r.max() <= 58 / 2 + 1            # in the hole, clear of the centre patch
    assert (np.abs(dx[dot == 11]) <= 1).all() and (np.abs(dy[dot == 72]) <= 1).all()   # vertical arms; horizontal arms
    for d in (0, 11, 72):                                                 # arms mirror about the dot's centre
        assert abs(dx[dot == d].mean()) < 1e-9 and abs(dy[dot == d].mean()) < 1e-9
    small, sinfo = render_hollow_dotboard(code, 60, 40, 12)               # arms would be under 4 px: none drawn
    assert sinfo["marked_px"] is None


def test_print_cross_marks_lie_in_the_corner_holes():
    from mvis.boards.vector import board_shapes
    block = dict(board_type="coded_dotboard", code_kind="hollow", rows=7, cols=12, square_size=0.03,
                 dot_diameter=0.0192, hole_diameter=0.0096, code=codes.code_to_str(codes.own_code("12x7")))
    shapes, W, H, info = board_shapes(block)
    arms = [s for s in shapes if s[0] == "rect"]
    assert len(arms) == 8 and info["ruler_m"] == pytest.approx((11 * 0.03, 6 * 0.03))
    cen = [(0.0096, 0.0096), (0.0096 + 11 * 0.03, 0.0096), (0.0096, 0.0096 + 6 * 0.03)]
    for _, x, y, w, h, gray in arms:
        mx, my = x + w / 2, y + h / 2
        d = min(np.hypot(mx - cx, my - cy) for cx, cy in cen)
        assert gray == 0.0 and 0.14 * 0.0192 < d < 0.0048                 # inside a corner hole, off its centre
    assert board_shapes(block, marks=False)[3]["ruler_m"] is None
    assert not [s for s in board_shapes(block, marks=False)[0] if s[0] == "rect"]


@pytest.mark.parametrize("dot, hole", [(136, 67), (136, 136), (136, 10), (136, 126), (220, 110)])
def test_screen_board_refuses_bad_sizes(dot, hole):
    with pytest.raises(ValueError):          # parity, hole not inside, hole too small, ring too thin, dot over spacing
        render_hollow_dotboard(codes.own_code("12x7"), 205, dot, hole)


def test_made_screen_board_is_found_whole_from_its_own_board_file(tmp_path):
    r = {"type": "coded_dotboard", "code_kind": "hollow", "code": codes.own_code("15x8"), "rows": 8, "cols": 15,
         "screen": (2560, 1440), "mm_per_px": 0.2716875, "spacing_px": 165, "dot_px": 108}
    png, yml = make_board(r, tmp_path)
    block = yaml.safe_load(yml.read_text(encoding="utf-8"))["board"]
    assert block["code_kind"] == "hollow" and "dot_diameter_small" not in block
    assert block["hole_diameter"] == pytest.approx(54 * 0.2716875e-3, abs=1e-7)
    text = yml.read_text(encoding="utf-8")
    assert "1 = ring" in text and "crosses in their holes" in text and "Hollow coded dot board" in text
    board = create_board(BoardConfig(**block))
    obs = board.detect(cv2.imread(str(png), cv2.IMREAD_GRAYSCALE))
    assert type(board) is HollowCodedDotBoard and [o.point_id for o in obs] == list(range(120))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs]) / 0.2716875e-3
    assert np.abs(uv - xy - (uv - xy).mean(axis=0)).max() < 0.1          # 1:1 on screen: a pure shift


@pytest.mark.parametrize("ratio", [0.3, 0.4, 0.5, 0.7])
@pytest.mark.parametrize("how", ["screen", "print"])
def test_every_board_the_generator_writes_loads_back(tmp_path, ratio, how):
    r = {"type": "coded_dotboard", "code_kind": "hollow", "code": codes.own_code("12x7"), "rows": 7, "cols": 12,
         "hole_ratio": ratio, **({"screen": (2560, 1440), "spacing_px": 205, "dot_px": 137} if how == "screen" else
                                  {"print": "A3", "square_size": 0.03})}
    block = yaml.safe_load(make_board(r, tmp_path)[-1].read_text(encoding="utf-8"))["board"]
    assert abs(block["hole_diameter"] / block["dot_diameter"] - ratio) < 0.015
    assert create_board(BoardConfig(**block)).num_points() == 84


@pytest.mark.parametrize("kw", [dict(hole_ratio=0.9), dict(hole_ratio=0.2), dict(hole_ratio=0), dict(hole_px=13, dot_px=101),
                                dict(hole_diameter=0.001)])
@pytest.mark.parametrize("how", ["screen", "print"])
def test_generator_writes_nothing_for_a_hole_mvis_would_refuse(tmp_path, kw, how):
    r = {"type": "coded_dotboard", "code_kind": "hollow", "code": codes.own_code("12x7"), "rows": 7, "cols": 12,
         **({"screen": (2560, 1440), "spacing_px": 205, "dot_px": 137} if how == "screen" else
            {"print": "A3", "square_size": 0.03}), **kw}
    if (how == "screen") == ("hole_diameter" in kw):
        pytest.skip("a size of the other medium")
    with pytest.raises(ValueError):
        make_board(r, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_board_block_of_a_size_board_is_unchanged():
    code = codes.own_code("12x7")
    _, info = render_coded_dotboard(code, 205, 136, 84)
    assert list(board_block(info, 0.25, code)) == ["board_type", "rows", "cols", "square_size", "dot_diameter",
                                                   "dot_diameter_small", "code"]


@pytest.mark.parametrize("tool", ["pdftoppm", "gs"])
def test_printed_hollow_board_is_found_whole_at_true_scale(tmp_path, tool):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed")
    assert _run("make", "coded_dotboard", "--code", "own:12x7", "--code-kind", "hollow", "--hole-ratio", "0.4",
                "--print", "A3", "--square-size", "0.03", "--svg", "--out", str(tmp_path)) == 0
    block = yaml.safe_load((tmp_path / "coded_dotboard_12x7_A3_mvis.yaml").read_text(encoding="utf-8"))["board"]
    assert block["hole_diameter"] == pytest.approx(0.4 * block["dot_diameter"])
    assert (tmp_path / "coded_dotboard_12x7_A3.svg").read_text(encoding="utf-8").count("<circle") == 84 + int(codes.own_code("12x7").sum())
    out = tmp_path / "page"
    pdf = tmp_path / "coded_dotboard_12x7_A3.pdf"
    if tool == "pdftoppm":
        subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-png", "-singlefile", str(pdf), str(out)], check=True)
    else:
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pnggray", f"-r{DPI}",
                        f"-sOutputFile={out}.png", str(pdf)], check=True)
    board = create_board(BoardConfig(**block))
    obs = board.detect(cv2.imread(f"{out}.png", cv2.IMREAD_GRAYSCALE))
    assert [o.point_id for o in obs] == list(range(84))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs])
    assert np.abs((uv - uv[0]) / (DPI / 0.0254) - (xy - xy[0])).max() < 0.0005   # every dot within 0.5 mm of its place


def test_command_makes_checks_and_rescales_a_hollow_board(tmp_path, capsys):
    assert _run("make", "coded_dotboard", "--code", "own:10x6", "--code-kind", "hollow", "--screen", "2560x1440",
                "--mm-per-px", "0.2716875", "--spacing-px", "240", "--dot-px", "158", "--out", str(tmp_path)) == 0
    f = tmp_path / "coded_dotboard_10x6_2560x1440_mvis.yaml"
    capsys.readouterr()
    assert _run("check", str(f), "--image", str(tmp_path / "coded_dotboard_10x6_2560x1440.png"),
                "--measured", "589,326") == 0
    out = capsys.readouterr().out
    assert "hollow coded dot board (1 = ring) 6 x 10 = 60 points" in out and "60 of 60" in out
    new = yaml.safe_load(out.split("mm:\n", 1)[1].split("\nimage ", 1)[0])["board"]
    old = yaml.safe_load(f.read_text(encoding="utf-8"))["board"]
    assert new["code_kind"] == "hollow" and new["code"] == old["code"]
    for key in ("square_size", "dot_diameter", "hole_diameter"):
        assert new[key] == pytest.approx(old[key] * (589 / 586.845 + 326 / 326.025) / 2, rel=1e-5), key


@pytest.mark.parametrize("argv", [
    ("--code", "own:12x7", "--hole-ratio", "0.5"),                               # a hole without --code-kind hollow
    ("--code", "own:12x7", "--code-kind", "hollow", "--small-px", "40"),         # a small dot on a hollow board
    ("--calibu-preset", "small", "--code-kind", "hollow"),                       # presets are size boards
    ("--code", "own:12x7", "--code-kind", "hollow", "--dot-px", "30", "--hole-px", "10", "--spacing-px", "60"),
])
def test_command_refuses_what_is_no_hollow_board(tmp_path, argv):
    assert _run("make", "coded_dotboard", *argv, "--screen", "1920x1080", "--out", str(tmp_path)) == 2


def test_spec_and_checks_of_a_hollow_board(tmp_path):
    code = codes.code_to_str(codes.own_code("12x7"))
    block = dict(board_type="coded_dotboard", code_kind="hollow", rows=7, cols=12, square_size=0.0557,
                 dot_diameter=0.037, hole_diameter=0.0185, code=code)
    sp = CodedDotboardSpec.from_board_config(BoardConfig(**block))
    assert (sp.code_kind, sp.hole_diameter, sp.dot_diameter_small, sp.min_block) == ("hollow", 0.0185, 0.0, 4)
    assert sp.points_m().shape == (84, 3)
    f = tmp_path / "b.yaml"

    def findings(**kw):
        f.write_text(yaml.safe_dump({"board": {**block, **kw}}), encoding="utf-8")
        return {x.id: x.status for x in validate_board(*_load_board(str(f)))}

    assert findings() == {"board.coded_layout": "pass"}
    assert findings(hole_diameter=0.0125)["board.hole_ratio"] == "warn"           # 0.34 of the dot: readable, not advised
    assert findings(hole_diameter=0.009)["board.coded_spec"] == "fail"            # 0.24: the reader refuses it
    assert findings(dot_diameter_small=0.02)["board.coded_spec"] == "fail"
    across, down, what = ruler_distances(block)
    assert (across, down) == pytest.approx((11 * 0.0557, 6 * 0.0557)) and "crosses in their holes" in what
    assert rescale(block, 1000 * across * 1.01)["hole_diameter"] == pytest.approx(0.0185 * 1.01, abs=1e-7)
