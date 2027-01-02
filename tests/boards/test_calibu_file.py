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
"""Tests for mvis.boards.calibu_file: Calibu's own print files (EPS from both writers, SVG, its example PDF and a
Ghostscript PDF of its EPS) read back to Calibu's bits and sizes; our own print files round trip; bad files are
refused. Fixtures in data/calibu were written by Calibu's C++ (make_fixtures.cpp.txt)."""
from pathlib import Path

import numpy as np
import pytest

from mvis.boards import codes
from mvis.boards._calibu_presets import PRESETS
from mvis.boards.calibu_file import board_block, read_calibu
from mvis.boards.render_vector import write_pdf, write_svg
from mvis.boards.spec import CodedDotboardSpec
from mvis.core.config import BoardConfig

DATA = Path(__file__).parent / "data" / "calibu"
SEED71, SEED14 = codes.mt19937_bits(71, 10, 19), codes.mt19937_bits(14, 10, 14)


@pytest.mark.parametrize("name, bits, d", [
    ("calibu_seed71_10x19.eps", SEED71, (10.0, 6.0)),            # calib app EPS, id bar 213 ignored
    ("calibu_seed71_10x19.svg", SEED71, (10.0, 6.0)),
    ("calibu_seed14_10x14.svg", SEED14, (10.0, 6.0)),
    ("calibu_randomgrid_seed14_10x14.eps", SEED14, (10.0, 6.0)),  # 270 rotate: read in the board's own orientation
    ("calibu_seed71_10x19_gs.pdf", SEED71, (10.0, 6.0)),         # external PDF writer (Ghostscript)
    ("calibu-target.pdf", codes.parse_code(PRESETS["small"]["bits"]), (8.4667, 5.6444)),
])
def test_calibu_files_read_back_to_their_bits_and_sizes(name, bits, d):
    t = read_calibu(DATA / name)
    assert np.array_equal(t.bits, bits)
    assert t.spacing == pytest.approx(0.254 / 18, rel=1e-4)
    assert (1000 * t.dot_diameter, 1000 * t.dot_diameter_small) == pytest.approx(d, rel=1e-3)


@pytest.mark.parametrize("writer, ext", [(write_pdf, "pdf"), (write_svg, "svg")])
def test_our_print_files_round_trip_to_a_valid_board(tmp_path, writer, ext):
    b = {"board_type": "coded_dotboard", "rows": 7, "cols": 12, "square_size": 0.02, "dot_diameter": 0.013,
         "dot_diameter_small": 0.008, "code": codes.code_to_str(codes.own_code("12x7"))}
    writer(tmp_path / f"b.{ext}", b, "A4")
    bb = board_block(read_calibu(tmp_path / f"b.{ext}"))
    assert bb == b
    assert CodedDotboardSpec.from_board_config(BoardConfig(**bb)).min_block == 4


def _svg(tmp_path, circles, header='width="300mm" height="200mm" viewBox="0 0 300 200"'):
    body = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="black"/>' for x, y, r in circles)
    p = tmp_path / "x.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" {header}>{body}</svg>', encoding="utf-8")
    return p


def _grid(rows=4, cols=5, s=20.0, sx=1.0, big=(0, 3, 7, 12)):
    return [(10 + c * s * sx, 10 + r * s, 6 if (r * cols + c) in big else 4) for r in range(rows) for c in range(cols)]


@pytest.mark.parametrize("circles, msg", [
    (_grid(), None),
    ([(x, y, 4) for x, y, _ in _grid()], "two dot sizes"),
    (_grid(sx=1.01), "spacing differ"),
    (_grid()[:-1], "full"),
    (_grid() + [(200, 150, 4)], "full"),
    ([(x + (1.0 if i == 6 else 0), y, r) for i, (x, y, r) in enumerate(_grid())], "off the grid"),
])
def test_svg_grids_are_checked(tmp_path, circles, msg):
    p = _svg(tmp_path, circles)
    if msg is None:
        t = read_calibu(p)
        assert (t.rows, t.cols, t.bits.sum()) == (4, 5, 4) and t.spacing == pytest.approx(0.02)
    else:
        with pytest.raises(ValueError, match=msg):
            read_calibu(p)


def test_files_without_a_physical_scale_or_with_a_form_xobject_are_refused(tmp_path):
    with pytest.raises(ValueError, match="physical unit"):
        read_calibu(_svg(tmp_path, _grid(), header='width="300" height="200"'))
    pdf = tmp_path / "x.pdf"
    stream = b"q /Fm0 Do Q"
    pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] "
                    b"/Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n4 0 obj\n"
                    b"<< /Length 11 >>\nstream\n" + stream + b"\nendstream\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n")
    with pytest.raises(ValueError, match="XObject"):
        read_calibu(pdf)
    other = tmp_path / "x.txt"
    other.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        read_calibu(other)


def test_transformed_files_are_refused(tmp_path):
    p = _svg(tmp_path, _grid())
    p.write_text(p.read_text(encoding="utf-8").replace("<circle", '<g transform="scale(0.5)"><circle', 1).replace("</svg>", "</g></svg>"), encoding="utf-8")
    with pytest.raises(ValueError, match="transform"):
        read_calibu(p)
    eps = tmp_path / "x.eps"
    eps.write_text("%!PS-Adobe-3.0 EPSF-3.0\n0.5 0.5 scale\n10 10 5 0 360 arc closepath\n0.0 setgray fill\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scale"):
        read_calibu(eps)


def test_a_rotated_pdf_page_reads_as_it_is_viewed(tmp_path):
    code = codes.own_code("12x7")
    b = {"board_type": "coded_dotboard", "rows": 7, "cols": 12, "square_size": 0.02, "dot_diameter": 0.013,
         "dot_diameter_small": 0.008, "code": codes.code_to_str(code)}
    pdf = tmp_path / "r.pdf"
    write_pdf(pdf, b, "A4")
    data = pdf.read_bytes()
    pdf.write_bytes(data.replace(b"/Type /Page /Parent", b"/Type /Page /Rotate 90 /Parent", 1))
    assert np.array_equal(read_calibu(pdf).bits, np.rot90(code, -1))     # /Rotate 90 turns the page clockwise
