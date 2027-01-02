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
"""Tests for mvis.boards.spec and the coded_dotboard config path: code sources, sizes, min_block, points,
the parser's one-code-source rule and the `mvis check` findings."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from mvis.boards import codes
from mvis.boards.spec import CodedDotboardSpec
from mvis.doctor.check_config import check_config

ROOT = Path(__file__).parents[2]
BASE = ROOT / "examples" / "configs" / "example_cam_run.yaml"   # any camera-only config: the tests swap its board block
OWN = "\n".join(" ".join(r) for r in codes.code_to_str(codes.own_code("12x7")).split("\n"))   # spaced rows


def _bc(**kw):
    d = dict(board_type="coded_dotboard", rows=7, cols=12, square_size=0.0557, dot_diameter=0.037,
             dot_diameter_small=0.0228, code=None, pattern_file=None, calibu_seed=None, calibu_preset=None,
             code_kind="size", min_block=None)
    d.update(kw)
    return SimpleNamespace(**d)


def test_inline_code_and_pattern_file_give_the_same_spec(tmp_path):
    f = tmp_path / "code.txt"
    f.write_text(OWN.replace("\n", "\r\n") + "\r\n", encoding="utf-8")
    a = CodedDotboardSpec.from_board_config(_bc(code=OWN))
    b = CodedDotboardSpec.from_board_config(_bc(pattern_file=str(f)))
    assert a.code_str == b.code_str == codes.code_to_str(codes.own_code("12x7"))   # spacing, CR, path: no effect
    assert a.min_block == b.min_block == 4


def test_seed_and_preset_sources():
    s = CodedDotboardSpec.from_board_config(_bc(rows=10, cols=19, calibu_seed=71, square_size=0.0141,
                                                dot_diameter=0.01, dot_diameter_small=0.006))
    assert np.array_equal(s.code, codes.mt19937_bits(71, 10, 19))
    p = CodedDotboardSpec.from_board_config(_bc(calibu_preset="small"))          # rows, cols, sizes from the preset
    assert (p.rows, p.cols, p.min_block) == (10, 19, 6)
    assert p.square_size == pytest.approx(0.254 / 18) and p.dot_diameter == pytest.approx(0.00846)


def test_points_are_row_major_at_the_full_spacing():
    s = CodedDotboardSpec.from_board_config(_bc(code=OWN))
    pts = s.points_m()
    assert pts.shape == (84, 3) and np.allclose(pts[13], (1 * 0.0557, 1 * 0.0557, 0))


@pytest.mark.parametrize("kw", [dict(rows=8), dict(dot_diameter_small=0.04), dict(dot_diameter=0.06),
                                dict(code_kind="hollow"), dict(min_block=2), dict(calibu_preset="tiny", code=None)])
def test_bad_boards_are_refused(kw):
    with pytest.raises(ValueError):
        CodedDotboardSpec.from_board_config(_bc(**{"code": OWN, **kw}))


@pytest.mark.parametrize("name, k", [("20x11", 5), ("15x8", 4), ("12x7", 4), ("10x6", 4)])
def test_default_min_block_of_our_codes(name, k):
    assert codes.default_min_block(codes.own_code(name)) == k


def _cfg(tmp_path, board):
    c = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    c["board"] = board
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    return {f.id: (f.status, f.message) for f in check_config(str(p))}


def test_mvis_check_reads_a_coded_board(tmp_path):
    f = _cfg(tmp_path, dict(board_type="coded_dotboard", rows=7, cols=12, square_size=0.0557, dot_diameter=0.037,
                            dot_diameter_small=0.0228, code=codes.code_to_str(codes.own_code("12x7"))))
    assert f["board.coded_layout"][0] == "pass" and "min_block 4" in f["board.coded_layout"][1]
    assert "board.coded_detector" not in f and not [k for k, v in f.items() if k.startswith("board.") and v[0] == "fail"]


def test_mvis_check_refuses_zero_or_two_code_sources_and_contradicted_presets(tmp_path):
    none = _cfg(tmp_path, dict(board_type="coded_dotboard", rows=7, cols=12))
    two = _cfg(tmp_path, dict(board_type="coded_dotboard", calibu_seed=3, calibu_preset="small"))
    assert none["config.parse"][0] == two["config.parse"][0] == "fail"
    bad = _cfg(tmp_path, dict(board_type="coded_dotboard", calibu_preset="small", rows=9))
    assert bad["board.calibu_preset"][0] == "fail"
