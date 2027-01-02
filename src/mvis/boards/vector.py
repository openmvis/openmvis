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
"""Boards as vector shapes in metres, for print (PDF, SVG): the same geometry the detectors use.

Frame: x right, y down, origin at the top-left corner of the board's inked extent. Shapes are drawn in order:
("rect", x, y, w, h, gray) and ("disc", cx, cy, d, gray) with gray 0 = black, 1 = white. `board_shapes` returns
(shapes, width, height, info) where info holds the first point's position (for checks) and the ruler distances.
"""
from __future__ import annotations

import numpy as np

from mvis.boards.render_png import MARK_BOLD as MARK_WIDTH, MARK_GAP, MARK_REACH   # print uses bold marks
from mvis.boards.render_png import CROSS_GAP


def _runs(cells: np.ndarray, cell: float, x0: float = 0.0, y0: float = 0.0) -> list:
    """Black runs of a 0/255 cell image as rects (one rect per horizontal run of black cells)."""
    out = []
    for r in range(cells.shape[0]):
        row = cells[r] == 0
        c = 0
        while c < row.size:
            if row[c]:
                e = c
                while e < row.size and row[e]:
                    e += 1
                out.append(("rect", x0 + c * cell, y0 + r * cell, (e - c) * cell, cell, 0.0))
                c = e
            else:
                c += 1
    return out


def _marks(cx: float, cy: float, d: float, which: str) -> list:
    """White ruler marks in a dot centred at (cx, cy): "cross", "vertical" or "horizontal"."""
    w, a, b = MARK_WIDTH * d, MARK_GAP * d, MARK_REACH * d
    v = [("rect", cx - w / 2, cy - b, w, b - a, 1.0), ("rect", cx - w / 2, cy + a, w, b - a, 1.0)]
    h = [("rect", cx - b, cy - w / 2, b - a, w, 1.0), ("rect", cx + a, cy - w / 2, b - a, w, 1.0)]
    return {"cross": v + h, "vertical": v, "horizontal": h}[which]


def board_shapes(block: dict, marks: bool = True):
    """Vector shapes for an MVIS board block (sizes in metres)."""
    bt = block["board_type"]
    R, C = block["rows"], block["cols"]
    if bt == "dotboard":
        s, d = block["square_size"], block["dot_diameter"]
        cen = [((2 * c + r % 2) * s + d / 2, r * s + d / 2) for r in range(R) for c in range(C)]
        shapes = [("disc", x, y, d, 0.0) for x, y in cen]
        if marks:
            shapes += _marks(*cen[0], d, "cross") + _marks(*cen[C - 1], d, "vertical") + _marks(*cen[(R - 1) * C], d, "horizontal")
        W, H = (2 * C - 1) * s + d, (R - 1) * s + d
        ruler = ((2 * C - 2) * s, (R - 1) * s) if marks else None
        return shapes, W, H, {"first_point": cen[0], "ruler_m": ruler}
    if bt == "coded_dotboard":
        from mvis.boards import codes
        s, dl = block["square_size"], block["dot_diameter"]
        code = codes.parse_code(block["code"], R, C)
        cen = [(c * s + dl / 2, r * s + dl / 2) for r in range(R) for c in range(C)]
        if block.get("code_kind") == "hollow":    # every dot one size, a white hole on the rings
            shapes = [("disc", x, y, dl, 0.0) for x, y in cen]
            shapes += [("disc", x, y, block["hole_diameter"], 1.0) for i, (x, y) in enumerate(cen) if code.flat[i]]
            hr, g, w = block["hole_diameter"] / 2, CROSS_GAP * dl, MARK_WIDTH * dl
            marks = marks and bool(code[0, 0] and code[0, C - 1] and code[R - 1, 0]) and hr - g >= 2 * w
            if marks:      # black arms in the corner rings' holes, from the ring inward, clear of the centre
                def arms(i, which):
                    x, y = cen[i]
                    v = [("rect", x - w / 2, y - hr, w, hr - g, 0.0), ("rect", x - w / 2, y + g, w, hr - g, 0.0)]
                    h = [("rect", x - hr, y - w / 2, hr - g, w, 0.0), ("rect", x + g, y - w / 2, hr - g, w, 0.0)]
                    return (v if "v" in which else []) + (h if "h" in which else [])
                shapes += arms(0, "vh") + arms(C - 1, "v") + arms((R - 1) * C, "h")
            return shapes, (C - 1) * s + dl, (R - 1) * s + dl, {"first_point": cen[0],
                                                                "ruler_m": ((C - 1) * s, (R - 1) * s) if marks else None}
        ds = block["dot_diameter_small"]
        shapes = [("disc", x, y, dl if code.flat[i] else ds, 0.0) for i, (x, y) in enumerate(cen)]
        marks = marks and bool(code[0, 0] and code[0, C - 1] and code[R - 1, 0])
        if marks:
            shapes += _marks(*cen[0], dl, "cross") + _marks(*cen[C - 1], dl, "vertical") + _marks(*cen[(R - 1) * C], dl, "horizontal")
        W, H = (C - 1) * s + dl, (R - 1) * s + dl
        return shapes, W, H, {"first_point": cen[0], "ruler_m": ((C - 1) * s, (R - 1) * s) if marks else None}
    if bt == "chessboard":                    # rows/cols = inner corners; squares = +1; top-left square black
        s = block["square_size"]
        sq = ((np.add.outer(np.arange(R + 1), np.arange(C + 1)) % 2) * 255).astype(np.uint8)
        return _runs(sq, s), (C + 1) * s, (R + 1) * s, {"first_point": (s, s), "ruler_m": None}
    if bt == "apriltag":
        from mvis.boards.render_png import APRILGRID_TAG_BITS, _aprilgrid_cells
        if abs(block.get("tag_spacing", 0.3) - 0.3) > 1e-9:
            raise ValueError("print AprilGrids use Kalibr's tag_spacing 0.3 (3 of 10 cells)")
        cells = _aprilgrid_cells(C, R)
        cell = block["tag_size"] / APRILGRID_TAG_BITS
        return _runs(cells, cell), cells.shape[1] * cell, cells.shape[0] * cell, {"first_point": None, "ruler_m": None}
    if bt in ("charuco", "aruco"):
        import cv2
        from mvis.boards.render_png import _aruco_dict
        if bt == "charuco":                   # rows/cols = squares
            s, m = block["square_size"], block["marker_size"]
            d = _aruco_dict(block["aruco_dict"], (R * C) // 2)
            board = cv2.aruco.CharucoBoard((C, R), s, m, d)
            if block.get("charuco_legacy"):
                board.setLegacyPattern(True)
            W, H = C * s, R * s
        else:
            m, sep = block["marker_size"], block["marker_separation"]
            d = _aruco_dict(block["aruco_dict"], R * C)
            board = cv2.aruco.GridBoard((C, R), m, sep, d)
            W, H = C * m + (C - 1) * sep, R * m + (R - 1) * sep
        n = d.markerSize + 2                  # marker cells incl. its 1-cell black border
        shapes, occupied = [], set()
        for corners, mid in zip(board.getObjPoints(), board.getIds().ravel()):
            x0, y0 = float(np.min(corners[:, 0])), float(np.min(corners[:, 1]))
            bits = cv2.aruco.generateImageMarker(d, int(mid), n, borderBits=1)
            shapes += _runs(bits, m / n, x0, y0)
            if bt == "charuco":
                occupied.add((int(y0 // s), int(x0 // s)))
        if bt == "charuco":                   # black squares: the ones without a marker (drawn first)
            sq = [("rect", c * s, r * s, s, s, 0.0) for r in range(R) for c in range(C) if (r, c) not in occupied]
            return sq + shapes, W, H, {"first_point": (s, s), "ruler_m": None}
        return shapes, W, H, {"first_point": (0.0, 0.0), "ruler_m": None}
    raise ValueError(f"no print layout for {bt!r} yet")
