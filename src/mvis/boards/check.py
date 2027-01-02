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
"""Board-config checks for `mvis check`: one `validate_board` per run config.

Moved unchanged from `mvis.doctor.check_config` (board-layer plan B1, 2026-12-27):
the AprilGrid, ChArUco and dot board rules, their finding ids and messages.
"""
from __future__ import annotations

from mvis.doctor.findings import Finding

TAG_FAMILIES = {"t36h11", "t36h11b1"}


def validate_board(bc, raw: dict) -> list:
    """Findings for a run config's board. `bc` is the parsed board config, `raw` the
    YAML `board:` block as written (some rules read keys exactly as the user gave them)."""
    bt = raw.get("board_type", "chessboard")
    if bt == "apriltag":
        return check_apriltag(raw)
    if bt == "charuco":
        return check_charuco(bc)
    if bt == "dotboard":
        return check_dotboard(bc)
    if bt == "coded_dotboard":
        return check_coded_dotboard(bc, raw)
    return []


def check_apriltag(b: dict) -> list:
    """AprilGrid block as written: a known tag family, tag_spacing a ratio, tag_size in metres."""
    out = []
    fam = b.get("tag_family")
    if fam is None:
        out.append(Finding("board.tag_family", "board", "warn",
                           "tag_family not set; default t36h11 (Kalibr 2-bit border)"))
    elif fam not in TAG_FAMILIES:
        out.append(Finding("board.tag_family", "board", "fail",
                           f"tag_family {fam!r} not in {sorted(TAG_FAMILIES)}"))
    sp = b.get("tag_spacing")
    if sp is not None and not (0.0 < sp < 1.0):
        out.append(Finding("board.tag_spacing", "board", "fail",
                           f"tag_spacing {sp} must be a ratio (gap/tag size), not metres or mm"))
    ts = b.get("tag_size")
    if ts is not None and not (0.005 < ts < 1.0):
        out.append(Finding("board.tag_size", "board", "fail",
                           f"tag_size {ts} must be in metres"))
    return out


def check_charuco(bc) -> list:
    """ChArUco board block: a known dictionary with room for the board's markers, sizes
    in metres, marker inside the square. rows/cols count squares (not inner corners)."""
    from mvis.detection.charuco_board import dictionary_problem
    out = []
    name = bc.aruco_dict
    problem = dictionary_problem(name, bc.rows, bc.cols)
    if problem:
        out.append(Finding("board.aruco_dict", "board", "fail", problem))
    if not 0.002 < bc.square_size < 1.0:
        out.append(Finding("board.square_size", "board", "fail",
                           f"square_size {bc.square_size} must be in metres"))
    if not 0 < bc.marker_size < bc.square_size:
        out.append(Finding("board.marker_size", "board", "fail",
                           f"marker_size {bc.marker_size} must be in (0, square_size)"))
    out.append(Finding("board.charuco_layout", "board", "pass",
                       f"ChArUco {bc.rows} x {bc.cols} squares = "
                       f"{(bc.rows - 1) * (bc.cols - 1)} inner corners, {name}"))
    return out


def check_dotboard(bc) -> list:
    """Dot board block (OpenCV asymmetric circles grid): odd rows, sizes in metres."""
    out = []
    if bc.rows < 3 or bc.cols < 3 or bc.rows % 2 == 0:
        out.append(Finding("board.dot_layout", "board", "fail",
                           f"dot board {bc.rows} rows x {bc.cols} dots: needs at least 3 x 3 "
                           "and an odd row count"))
    if not 0.002 < bc.square_size < 1.0:
        out.append(Finding("board.square_size", "board", "fail",
                           f"square_size {bc.square_size} must be in metres"))
    if not 0 <= bc.dot_diameter < bc.square_size:
        out.append(Finding("board.dot_diameter", "board", "fail",
                           f"dot_diameter {bc.dot_diameter} must be in [0, square_size)"))
    if not out:
        out.append(Finding("board.dot_layout", "board", "pass",
                           f"dot board {bc.rows} rows x {bc.cols} dots = {bc.rows * bc.cols} points"))
    return out


def check_coded_dotboard(bc, raw: dict) -> list:
    """Coded dot board: the code resolves from its one source, sizes in metres, a preset's own sizes are not
    contradicted, min_block against the code's default."""
    from mvis.boards import codes
    from mvis.boards.spec import CodedDotboardSpec
    out = []
    try:
        spec = CodedDotboardSpec.from_board_config(bc)
    except (ValueError, OSError) as e:
        return [Finding("board.coded_spec", "board", "fail", f"coded dot board: {e}")]
    if raw.get("calibu_preset") is not None:
        mine = {"rows": spec.rows, "cols": spec.cols, "square_size": spec.square_size,
                "dot_diameter": spec.dot_diameter, "dot_diameter_small": spec.dot_diameter_small}
        off = [k for k, v in mine.items() if k in raw and abs(float(raw[k]) - v) > 1e-9 * max(1.0, abs(v))]
        if off:
            out.append(Finding("board.calibu_preset", "board", "fail",
                               f"calibu_preset {raw['calibu_preset']} sets {', '.join(off)} itself; remove them, "
                               "or for a print at another scale give the code inline with its measured sizes"))
    default = spec.default_min_block
    if default is None:
        out.append(Finding("board.min_block", "board", "warn",
                           f"no square block of this code reaches a {codes.MIN_MARGIN}-bit margin; one misread dot "
                           "can then give a wrong id"))
    elif spec.min_block is not None and spec.min_block < default:
        out.append(Finding("board.min_block", "board", "warn",
                           f"min_block {spec.min_block} is below the code's {codes.MIN_MARGIN}-bit block {default}"))
    if spec.code_kind == "hollow" and not 0.4 <= spec.hole_diameter / spec.dot_diameter <= 0.6:
        out.append(Finding("board.hole_ratio", "board", "warn",
                           f"hole_diameter is {spec.hole_diameter / spec.dot_diameter:.2f} of dot_diameter; 0.4 to 0.6 "
                           "reads best (a small hole closes at range, a thin ring breaks under blur)"))
    kind = "hollow coded dot board (1 = ring)" if spec.code_kind == "hollow" else "coded dot board"
    out.append(Finding("board.coded_layout", "board", "pass",
                       f"{kind} {spec.rows} x {spec.cols} = {spec.num_points} points, code from {spec.source}, "
                       f"min_block {spec.min_block}"))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Ruler check: what to measure on a shown or printed board, and the board block rescaled from the measurement
# ---------------------------------------------------------------------------------------------------------------
LENGTH_FIELDS = {
    "chessboard": ("square_size",),
    "apriltag": ("tag_size",),                       # tag_spacing is a ratio
    "aruco": ("marker_size", "marker_separation"),
    "charuco": ("square_size", "marker_size"),
    "dotboard": ("square_size", "dot_diameter"),
    "coded_dotboard": ("square_size", "dot_diameter", "dot_diameter_small", "hole_diameter"),
}


def ruler_distances(block: dict):
    """(across_m, down_m, what to measure) for a board block: dot boards between the centres of the corner dots
    (the ruler marks), the others across the whole pattern, outer edge to outer edge."""
    bt, R, C = block["board_type"], block["rows"], block["cols"]
    if bt == "dotboard":
        s = block["square_size"]
        return (2 * C - 2) * s, (R - 1) * s, "centres of the top-left and top-right dots, and top-left and bottom-left"
    if bt == "coded_dotboard" and block.get("code_kind") == "hollow":
        s = block["square_size"]             # crosses in the corner rings' holes; without them, edge to same edge
        return (C - 1) * s, (R - 1) * s, ("centres of the top-left and top-right dots, and top-left and bottom-left "
                                          "(the crosses in their holes; without crosses, from one dot's left or "
                                          "top edge to the same edge of the other)")
    if bt == "coded_dotboard":
        s = block["square_size"]
        return (C - 1) * s, (R - 1) * s, "centres of the top-left and top-right dots, and top-left and bottom-left"
    edge = "outer edges of the pattern, across and down"
    if bt == "chessboard":                           # rows/cols = inner corners
        s = block["square_size"]
        return (C + 1) * s, (R + 1) * s, edge
    if bt == "apriltag":
        t, sp = block["tag_size"], block.get("tag_spacing", 0.3)
        return t * (C * (1 + sp) + sp), t * (R * (1 + sp) + sp), edge + " (corner squares included)"
    if bt == "charuco":                              # rows/cols = squares
        s = block["square_size"]
        return C * s, R * s, edge
    if bt == "aruco":
        m, g = block["marker_size"], block["marker_separation"]
        return C * m + (C - 1) * g, R * m + (R - 1) * g, edge
    raise ValueError(f"no ruler distances for {bt!r}")


def rescale(block: dict, measured_mm) -> dict:
    """The board block with every length scaled by measured / nominal. `measured_mm` is the distance across, or
    (across, down); with both, a difference of more than 0.5 % between the two ratios is refused (the screen or
    print is stretched: show or print at 100 %)."""
    across, down, _ = ruler_distances(block)
    m = (measured_mm,) if isinstance(measured_mm, (int, float)) else tuple(measured_mm)
    ks = [m[0] / (1000 * across)] + ([m[1] / (1000 * down)] if len(m) > 1 else [])
    if min(ks) <= 0:
        raise ValueError("measured distances must be positive")
    if len(ks) == 2 and abs(ks[0] / ks[1] - 1) > 0.005:
        raise ValueError(f"across scales by {ks[0]:.4f} but down by {ks[1]:.4f}: the board is stretched; "
                         "show the image or print the page at 100 % and measure again")
    k = sum(ks) / len(ks)
    out = dict(block)
    for f in LENGTH_FIELDS[block["board_type"]]:
        if f in out:
            out[f] = round(out[f] * k, 7)
    return out
