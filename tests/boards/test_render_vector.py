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
"""Tests for mvis.boards.vector and render_vector: byte-stable PDF and SVG (golden files), page fitting, and the
independent print check: an outside rasteriser (pdftoppm, Ghostscript) renders the PDF, and MVIS finds every point
at the stated physical scale (coded boards: the code reads back from the dot areas)."""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mvis.boards import codes
from mvis.boards.render_vector import print_page, write_pdf, write_svg
from mvis.core.config import BoardConfig
from mvis.detection.board_factory import create_board

DATA = Path(__file__).parent / "data"
SMALL = {"board_type": "chessboard", "rows": 2, "cols": 3, "square_size": 0.03}
DPI = 200


@pytest.mark.parametrize("ext, writer", [("pdf", write_pdf), ("svg", write_svg)])
def test_print_files_equal_their_golden_bytes(tmp_path, ext, writer):
    out = tmp_path / f"b.{ext}"
    writer(out, SMALL, "A4", version="test")
    assert out.read_bytes() == (DATA / f"print_chessboard_4x3_A4.{ext}").read_bytes()


def test_page_fitting_turns_the_page_and_refuses_what_does_not_fit():
    wide = {"board_type": "chessboard", "rows": 6, "cols": 9, "square_size": 0.018}
    pw, ph, _ = print_page(wide, "A4")
    assert (pw, ph) == (297.0, 210.0)                      # landscape for a wide board
    assert print_page(wide, "300x200")[:2] == (300.0, 200.0)
    with pytest.raises(ValueError):
        print_page({**wide, "square_size": 0.03}, "A4")
    with pytest.raises(ValueError):
        print_page(wide, "B5")
    tiny = {"board_type": "chessboard", "rows": 1, "cols": 2, "square_size": 0.01}
    with pytest.raises(ValueError):                       # the 100 mm bar down would run into the footer
        print_page(tiny, "125x140")                      # too narrow one way, too short the other


PRINTS = {
    "dotboard": ({"board_type": "dotboard", "rows": 7, "cols": 5, "square_size": 0.02, "dot_diameter": 0.01}, "A4"),
    "dotboard_big": ({"board_type": "dotboard", "rows": 7, "cols": 5, "square_size": 0.019, "dot_diameter": 0.017}, "A4"),
    "chessboard": ({"board_type": "chessboard", "rows": 6, "cols": 9, "square_size": 0.018}, "A4"),
    "aprilgrid": ({"board_type": "apriltag", "rows": 6, "cols": 6, "tag_size": 0.025, "tag_spacing": 0.3,
                   "tag_family": "t36h11"}, "A3"),
    "charuco": ({"board_type": "charuco", "rows": 7, "cols": 10, "square_size": 0.02, "marker_size": 0.015,
                 "aruco_dict": "DICT_5X5_250"}, "A4"),
    "charuco_legacy": ({"board_type": "charuco", "rows": 6, "cols": 9, "square_size": 0.02, "marker_size": 0.015,
                        "aruco_dict": "DICT_5X5_250", "charuco_legacy": True}, "A4"),
    "aruco": ({"board_type": "aruco", "rows": 4, "cols": 5, "marker_size": 0.025, "marker_separation": 0.008,
               "aruco_dict": "DICT_6X6_250"}, "A4"),
}


def _raster(pdf: Path, tool: str) -> np.ndarray:
    out = pdf.with_name(f"{pdf.stem}_{tool}")
    if tool == "pdftoppm":
        subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-png", "-singlefile", str(pdf), str(out)], check=True)
    else:
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pnggray", f"-r{DPI}",
                        f"-sOutputFile={out}.png", str(pdf)], check=True)
    return cv2.imread(f"{out}.png", cv2.IMREAD_GRAYSCALE)


@pytest.mark.parametrize("tool", ["pdftoppm", "gs"])
@pytest.mark.parametrize("name", PRINTS)
def test_printed_board_is_found_at_true_scale(tmp_path, name, tool):
    """Required release step where CI lacks the rasteriser (board-layer B4): run locally before a release."""
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed")
    if name == "aprilgrid":
        pytest.importorskip("aprilgrid")
    block, page = PRINTS[name]
    pdf = tmp_path / "b.pdf"
    write_pdf(pdf, block, page)
    board = create_board(BoardConfig(**block))
    obs = board.detect(_raster(pdf, tool))
    assert sorted(o.point_id for o in obs) == list(range(board.num_points()))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs])
    i, j = np.triu_indices(len(uv), 1)
    scale = np.median(np.linalg.norm(uv[i] - uv[j], axis=1) / np.linalg.norm(xy[i] - xy[j], axis=1))
    assert scale / (DPI / 0.0254) == pytest.approx(1, abs=0.005)
    if name.startswith("charuco"):            # ids and positions agree point by point, not only the scale
        rel = (uv - uv[0]) / (DPI / 0.0254) - (xy - xy[0])
        assert np.abs(rel).max() < 0.0005


@pytest.mark.parametrize("tool", ["pdftoppm", "gs"])
def test_printed_coded_board_reads_back_at_true_spacing(tmp_path, tool):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed")
    code = codes.own_code("12x7")
    block = {"board_type": "coded_dotboard", "rows": 7, "cols": 12, "square_size": 0.02, "dot_diameter": 0.013,
             "dot_diameter_small": 0.008, "code": codes.code_to_str(code)}
    pdf = tmp_path / "c.pdf"
    write_pdf(pdf, block, "A4")
    img = _raster(pdf, tool)
    n, lab, st, cen = cv2.connectedComponentsWithStats((img < 128).astype(np.uint8), 8)
    px = DPI / 0.0254
    dl, ds = block["dot_diameter"] * px, block["dot_diameter_small"] * px
    area, wh = st[1:, cv2.CC_STAT_AREA], st[1:, 2:4]
    keep = (area > 0.5 * np.pi * ds ** 2 / 4) & (area < 1.5 * np.pi * dl ** 2 / 4) & (np.abs(wh[:, 0] / wh[:, 1] - 1) < 0.2)
    c, a = cen[1:][keep], area[keep]
    order = np.lexsort((c[:, 0], np.round((c[:, 1] - c[:, 1].min()) / (block["square_size"] * px))))
    bits = (a[order] > np.pi * ((dl + ds) / 2) ** 2 / 4).astype(int)
    assert len(c) == code.size and np.array_equal(bits.reshape(code.shape), code)
    spacing = np.median(np.diff(c[order][:12, 0])) / (block["square_size"] * px)
    assert spacing == pytest.approx(1, abs=0.005)


@pytest.mark.parametrize("tool", ["pdftoppm", "gs"])
@pytest.mark.parametrize("name", ["20x11", "15x8", "12x7"])         # the 10x6 code has no shipped board
def test_shipped_coded_print_is_found_whole_at_true_scale(tmp_path, name, tool):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed")
    boards = Path(__file__).parents[2] / "examples" / "boards"
    block = yaml.safe_load((boards / f"coded_dotboard_{name}_A3_mvis.yaml").read_text(encoding="utf-8"))["board"]
    pdf = tmp_path / "c.pdf"
    shutil.copy(boards / f"coded_dotboard_{name}_A3.pdf", pdf)
    board = create_board(BoardConfig(**block))
    obs = board.detect(_raster(pdf, tool))
    assert [o.point_id for o in obs] == list(range(board.num_points()))
    uv = np.array([o.pixel for o in obs])
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs])
    rel = (uv - uv[0]) / (DPI / 0.0254) - (xy - xy[0])
    assert np.abs(rel).max() < 0.0005                                   # every dot within 0.5 mm of its place
