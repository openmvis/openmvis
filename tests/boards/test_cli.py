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
"""Tests for `mvis board` (mvis.boards.cli) and the ruler check (boards.check.rescale): list, check with a
measurement and an image, import-calibu, code tables and search."""
import argparse
from pathlib import Path

import pytest
import yaml

from mvis.boards import codes
from mvis.boards.check import rescale, ruler_distances
from mvis.boards.cli import add_board_subparser, run_board_command

ROOT = Path(__file__).parents[2]
BIG = ROOT / "examples" / "boards" / "dotboard_5x7_big_2560x1440"
CALIBU = Path(__file__).parent / "data" / "calibu"


def _run(*argv):
    p = argparse.ArgumentParser()
    add_board_subparser(p.add_subparsers(dest="command"))
    return run_board_command(p.parse_args(["board", *argv]))


def test_list_names_every_board_type_code_and_preset(capsys):
    assert _run("list") == 0
    out = capsys.readouterr().out
    for word in ("chessboard", "apriltag", "aruco", "charuco", "dotboard", "coded_dotboard", "own:20x11", "letter"):
        assert word in out


def test_list_marks_a_code_without_a_shipped_board(capsys, tmp_path):
    assert _run("list") == 0
    lines = {ln.split()[0]: ln for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("own:")}
    assert "code only, no shipped board" in lines["own:10x6"]
    assert all("code only" not in lines[f"own:{n}"] for n in ("20x11", "15x8", "12x7"))
    assert _run("make", "coded_dotboard", "--code", "own:10x6", "--screen", "2560x1440", "--out", str(tmp_path)) == 0


def test_check_gives_the_ruler_rescales_and_finds_the_board_on_its_image(capsys):
    assert _run("check", f"{BIG}_mvis.yaml", "--measured", "420,315", "--image", f"{BIG}.png") == 0
    out = capsys.readouterr().out
    assert "415.1 mm across, 311.4 mm down" in out and "35 of 35 points found" in out
    new = yaml.safe_load(out.split("rescaled from the measured 420,315 mm:\n")[1].split("image ")[0])["board"]
    assert new["square_size"] == pytest.approx(0.0518923 * (420 / 415.1 + 315 / 311.4) / 2, rel=1e-4)


def test_check_refuses_a_stretched_board_and_a_file_without_a_board(tmp_path, capsys):
    assert _run("check", f"{BIG}_mvis.yaml", "--measured", "415.1,330") == 2
    assert "stretched" in capsys.readouterr().err
    f = tmp_path / "x.yaml"
    f.write_text("mode: cam\n", encoding="utf-8")
    assert _run("check", str(f)) == 2


@pytest.mark.parametrize("block, across, down", [
    ({"board_type": "chessboard", "rows": 6, "cols": 9, "square_size": 0.02}, 0.2, 0.14),
    ({"board_type": "apriltag", "rows": 6, "cols": 6, "tag_size": 0.04, "tag_spacing": 0.3}, 0.324, 0.324),
    ({"board_type": "charuco", "rows": 9, "cols": 14, "square_size": 0.02, "marker_size": 0.015}, 0.28, 0.18),
    ({"board_type": "aruco", "rows": 4, "cols": 5, "marker_size": 0.03, "marker_separation": 0.01}, 0.19, 0.15),
    ({"board_type": "dotboard", "rows": 7, "cols": 5, "square_size": 0.02, "dot_diameter": 0.01}, 0.16, 0.12),
    ({"board_type": "coded_dotboard", "rows": 7, "cols": 12, "square_size": 0.02, "dot_diameter": 0.013,
      "dot_diameter_small": 0.008}, 0.22, 0.12),
])
def test_ruler_distances_and_rescale_scale_every_length(block, across, down):
    a, d, _ = ruler_distances(block)
    assert (a, d) == pytest.approx((across, down))
    new = rescale(block, 1000 * across * 1.1)
    for k, v in block.items():
        if k in ("tag_spacing", "rows", "cols", "board_type"):
            assert new[k] == v
        else:
            assert new[k] == pytest.approx(1.1 * v, rel=1e-5)


def test_import_calibu_writes_a_board_file_that_checks(tmp_path, capsys):
    assert _run("import-calibu", str(CALIBU / "calibu-target.pdf"), "--out", str(tmp_path)) == 0
    f = tmp_path / "calibu-target_mvis.yaml"
    b = yaml.safe_load(f.read_text(encoding="utf-8"))["board"]
    assert (b["rows"], b["cols"]) == (10, 19) and b["code"].split("\n")[0] == "0100110011101010100"
    assert "min_block default): 6 x 6" in f.read_text(encoding="utf-8")
    capsys.readouterr()
    assert _run("check", str(f)) == 0
    assert "[pass] board.coded_layout" in capsys.readouterr().out
    assert _run("import-calibu", str(ROOT / "examples" / "boards" / "README.md")) == 2


def test_code_tables_and_search(tmp_path, capsys):
    assert _run("code", "tables", "--code", "own:12x7") == 0
    out = capsys.readouterr().out
    assert "min_block default (every block >= 3 bits apart): 4" in out
    assert _run("code", "tables", "--calibu-seed", "71") == 2            # needs rows and cols
    assert _run("code", "tables", "--code", "own:12x7", "--calibu-preset", "small") == 2
    out_file = tmp_path / "c.txt"
    capsys.readouterr()
    assert _run("code", "search", "--rows", "4", "--cols", "6", "--seed", "3", "--out", str(out_file)) == 0
    assert codes.parse_code(out_file.read_text(encoding="utf-8")).shape == (4, 6)


# `mvis board make` and the shipped set (mvis.boards.make)
import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402

from mvis.boards.make import SHIPPED, make_shipped            # noqa: E402

SHIPPED_DIR = ROOT / "examples" / "boards"


def test_shipped_boards_are_what_make_shipped_writes(tmp_path):
    """examples/boards: PDFs and YAMLs byte for byte, PNGs pixel for pixel; nothing extra, nothing missing."""
    pytest.importorskip("aprilgrid")
    made = {p.name: p for p in make_shipped(tmp_path)}
    have = {p.name for p in SHIPPED_DIR.iterdir()} - {"README.md"}
    assert set(made) == have
    for name, p in made.items():
        if name.endswith(".png"):
            assert np.array_equal(cv2.imread(str(p), 0), cv2.imread(str(SHIPPED_DIR / name), 0)), name
        else:
            assert p.read_bytes() == (SHIPPED_DIR / name).read_bytes(), name
    readme = (SHIPPED_DIR / "README.md").read_text(encoding="utf-8")
    assert all(n in readme for n in have if n.endswith((".png", ".pdf")))
    assert len(SHIPPED) == 22


def test_make_writes_a_screen_board_with_unmeasured_sizes_marked(tmp_path, capsys):
    assert _run("make", "coded_dotboard", "--code", "own:15x8", "--screen", "1920x1080", "--out", str(tmp_path)) == 0
    y = (tmp_path / "coded_dotboard_15x8_1920x1080_mvis.yaml").read_text(encoding="utf-8")
    assert "SIZES NOT MEASURED" in y and yaml.safe_load(y)["board"]["rows"] == 8
    assert cv2.imread(str(tmp_path / "coded_dotboard_15x8_1920x1080.png"), 0).shape == (1080, 1920)
    assert _run("make", "chessboard", "--cols", "10", "--rows", "7", "--screen", "1920x1080", "--mm-per-px", "0.25",
                "--out", str(tmp_path)) == 0
    y = (tmp_path / "chessboard_10x7_1920x1080_mvis.yaml").read_text(encoding="utf-8")
    assert "NOT MEASURED" not in y and yaml.safe_load(y)["board"]["cols"] == 9
    assert (tmp_path / "chessboard_10x7_1920x1080_kalibr.yaml").exists()


def test_make_prints_a_preset_at_its_own_sizes_and_the_file_reads_back(tmp_path):
    from mvis.boards.calibu_file import read_calibu
    assert _run("make", "coded_dotboard", "--calibu-preset", "small", "--print", "A3", "--svg", "--out", str(tmp_path)) == 0
    t = read_calibu(tmp_path / "coded_dotboard_19x10_A3.pdf")
    assert (t.rows, t.cols) == (10, 19) and t.spacing == pytest.approx(0.254 / 18, rel=1e-4)
    assert np.array_equal(t.bits, read_calibu(tmp_path / "coded_dotboard_19x10_A3.svg").bits)


@pytest.mark.parametrize("argv", [
    ("make", "dotboard", "--cols", "5", "--rows", "6", "--screen", "1920x1080"),      # even rows
    ("make", "dotboard", "--cols", "5", "--rows", "7"),                               # neither screen nor print
    ("make", "dotboard", "--cols", "5", "--rows", "7", "--screen", "big"),
    ("make", "chessboard", "--cols", "10", "--rows", "7", "--print", "A4"),           # no square size
    ("make", "chessboard", "--cols", "10", "--rows", "7", "--print", "A4", "--square-size", "0.05"),   # does not fit
    ("make", "coded_dotboard", "--screen", "1920x1080"),                              # no code
    ("make",),
])
def test_make_refuses_what_it_cannot_draw(tmp_path, argv):
    assert _run(*argv, "--out", str(tmp_path)) == 2


def test_bold_marks_follow_a_fitted_dot_and_missing_sizes_come_from_mvis_defaults(tmp_path, capsys):
    from mvis.boards.make import _screen
    _, info, _ = _screen({"type": "dotboard", "cols": 3, "rows": 3, "screen": (2560, 1440), "bold_marks": True})
    assert info["dot_px"] > 100 and info["mark_px"] > 3
    f = tmp_path / "a.yaml"
    f.write_text("board:\n  board_type: apriltag\n  rows: 6\n  cols: 6\n  tag_size: 0.04\n  tag_family: t36h11\n", encoding="utf-8")
    _run("check", str(f))
    from mvis.core.config import BoardConfig
    sp = BoardConfig().tag_spacing
    assert f"{1000 * 0.04 * (6 * (1 + sp) + sp):.1f} mm across" in capsys.readouterr().out


def test_board_blocks_in_the_docs_parse_and_pass_the_checks():
    """Every ```yaml board: block of doc/board_generator.md is a valid board file."""
    import re
    from mvis.boards.check import validate_board
    from mvis.boards.cli import _load_board
    text = (ROOT / "doc" / "board_generator.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```yaml\n(board:\n.*?)```", text, re.S)
    assert len(blocks) == 6
    import tempfile
    for b in blocks:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            f.write(b)
        bc, raw = _load_board(f.name)
        fails = [x.id for x in validate_board(bc, raw) if x.status == "fail"]
        assert fails == [], raw["board_type"]
