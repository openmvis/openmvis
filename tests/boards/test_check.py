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
"""Tests for mvis.boards.check: the board-config checks `mvis check` runs (moved from doctor in B1)."""
from types import SimpleNamespace

import pytest

from mvis.boards.check import validate_board


def _ids(findings):
    return {(f.id, f.status) for f in findings}


@pytest.mark.parametrize("raw, want", [
    (dict(board_type="apriltag", tag_family="t36h11", tag_spacing=0.3, tag_size=0.088), set()),
    (dict(board_type="apriltag"), {("board.tag_family", "warn")}),
    (dict(board_type="apriltag", tag_family="t25h9"), {("board.tag_family", "fail")}),
    (dict(board_type="apriltag", tag_family="t36h11", tag_spacing=26.4), {("board.tag_spacing", "fail")}),
    (dict(board_type="apriltag", tag_family="t36h11", tag_size=88.0), {("board.tag_size", "fail")}),
])
def test_apriltag_rules_read_the_block_as_written(raw, want):
    assert _ids(validate_board(None, raw)) == want


def test_dotboard_and_charuco_rules_read_the_parsed_board():
    dot = SimpleNamespace(rows=6, cols=5, square_size=0.0464586, dot_diameter=0.0233651)
    assert _ids(validate_board(dot, {"board_type": "dotboard"})) == {("board.dot_layout", "fail")}
    dot.rows = 7
    assert _ids(validate_board(dot, {"board_type": "dotboard"})) == {("board.dot_layout", "pass")}
    ch = SimpleNamespace(rows=9, cols=14, square_size=0.039, marker_size=0.05, aruco_dict="DICT_5X5_250")
    assert ("board.marker_size", "fail") in _ids(validate_board(ch, {"board_type": "charuco"}))


@pytest.mark.parametrize("raw", [{}, {"board_type": "chessboard"}, {"board_type": "aruco"}])
def test_board_types_without_rules_give_no_findings(raw):
    assert validate_board(SimpleNamespace(), raw) == []
