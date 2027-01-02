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
"""Tests for mvis.boards.codes and the Calibu presets: bits equal Calibu's C++ (golden JSON dumped from
MakePattern and LoadGridFromPreset), codes keep their uniqueness margins, parsing normalises."""
import json
from pathlib import Path

import numpy as np
import pytest

from mvis.boards import codes
from mvis.boards._calibu_presets import PRESETS

GOLDEN = json.loads((Path(__file__).parent / "data" / "calibu_golden.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("g", GOLDEN["mt19937"], ids=lambda g: f"seed{g['seed']}_{g['rows']}x{g['cols']}")
def test_seed_boards_equal_calibu_makepattern(g):
    assert codes.code_to_str(codes.mt19937_bits(g["seed"], g["rows"], g["cols"])) == "\n".join(g["bits"])


@pytest.mark.parametrize("name", ["small", "letter", "medium", "large"])
def test_presets_equal_calibu(name):
    g, p = GOLDEN["presets"][name], PRESETS[name]
    assert (p["rows"], p["cols"], p["bits"]) == (g["rows"], g["cols"], tuple(g["bits"]))
    assert p["spacing"] == pytest.approx(g["spacing"], rel=1e-9)
    assert (p["dot_diameter"], p["dot_diameter_small"]) == pytest.approx((2 * g["r_large"], 2 * g["r_small"]), rel=1e-9)


def test_tiny_preset_is_not_shipped():
    assert "tiny" not in PRESETS            # Calibu's radii exceed its spacing


@pytest.mark.parametrize("name, d_min", [("20x11", 2), ("15x8", 3), ("12x7", 4), ("10x6", 4)])
def test_own_codes_load_and_keep_their_4x4_margin(name, d_min):
    cols, rows = map(int, name.split("x"))
    c = codes.own_code(name)
    assert c.shape == (rows, cols) and c[0, 0] == c[0, -1] == c[-1, 0] == 1      # ruler-mark dots large
    assert codes.code_tables(c, [(4, 4)])["4x4"]["d_min"] == d_min


def test_calibu_small_preset_tables():
    t = codes.code_tables(np.array([[int(ch) for ch in row] for row in PRESETS["small"]["bits"]]))
    assert t["5x5"]["d_min"] == 2 and t["4x4"]["duplicate"] > 0
    assert 0.85 < t["4x4"]["margin2"] < 0.9


def test_parse_code_normalises_and_refuses_bad_input():
    a = codes.parse_code("1 0 1\r\n0,1,0\n\n")
    assert codes.code_to_str(a) == "101\n010"
    assert np.array_equal(codes.parse_code(["101", "010"]), a) and np.array_equal(codes.parse_code(a), a)
    for bad in ("102\n010", "10\n010", "", " \n"):
        with pytest.raises(ValueError):
            codes.parse_code(bad)
    with pytest.raises(ValueError):
        codes.parse_code("101\n010", rows=3, cols=3)
    with pytest.raises(ValueError):
        codes.own_code("9x9")
    with pytest.raises(ValueError):
        codes.parse_code(np.array([[0.7, 1.0]]))


def test_search_is_deterministic_and_keeps_the_mark_dots_large():
    a = codes.search_code(5, 6, seed=3, restarts=1, iters=150)
    assert np.array_equal(a, codes.search_code(5, 6, seed=3, restarts=1, iters=150))
    assert a[0, 0] == a[0, -1] == a[-1, 0] == 1
    assert codes.search_code(4, 8, seed=3, restarts=1, iters=50).shape == (4, 8)    # no 5 x 5 window fits
