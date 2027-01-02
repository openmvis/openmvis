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
"""A small grey text line in the white margin of a screen board: who made it, what it is, and which file it needs.

The pattern's pixels are never touched. The line goes under the pattern when at least GAP_PX of white stays between
them, else turned 90 degrees into the left margin, else it is left out (`draw_caption` returns None).
"""
from __future__ import annotations

import numpy as np

GUIDE = "openmvis.com/guides/board-setup"
GREY = 150          # of 255: readable on the monitor, faint in a camera image
SCALE = 0.5         # OpenCV Hershey simplex: capital letters about 11 px high
LINE_PX = 18        # line pitch
EDGE_PX = 8         # kept free at the image edge (a monitor's bezel may cover it)
GAP_PX = 36         # least white between the text and the pattern
SEP = "  |  "


def caption_parts(info: dict, name: str) -> list[str]:
    """The pieces of the line: maker, guide, the board in pixels, its board file, and what to do on another screen."""
    t, C, R = info["board_type"], info["cols"], info["rows"]
    if t == "dotboard":
        board = f"dotboard {C}x{R}: spacing {info['spacing_px']} px, dot {info['dot_px']} px"
    elif t == "coded_dotboard" and "hole_px" in info:
        board = f"coded_dotboard hollow {C}x{R}: spacing {info['spacing_px']} px, dot {info['large_px']} px, hole {info['hole_px']} px"
    elif t == "coded_dotboard":
        board = f"coded_dotboard {C}x{R}: spacing {info['spacing_px']} px, dots {info['large_px']} / {info['small_px']} px"
    elif t == "chessboard":
        board = f"chessboard {C}x{R} inner corners: square {info['square_px']} px"
    elif t == "apriltag":
        board = f"apriltag {C}x{R} t36h11: tag {info['tag_px']} px, tag_spacing 0.3"
    elif t == "charuco":
        board = f"charuco {C}x{R} squares {info['aruco_dict']}: square {info['square_px']} px, marker {info['marker_px']} px"
    else:
        board = f"{t} {C}x{R}"
    return ["OpenMVIS", GUIDE, board, f"config: {name}_mvis.yaml",
            f"other screen: measure, then mvis board check {name}_mvis.yaml --measured ACROSS,DOWN"]


def _wrap(parts: list[str], width_px: int) -> list[str] | None:
    """The parts joined into as few lines as fit `width_px`; None when one part alone is too wide."""
    import cv2
    w = lambda s: cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, SCALE, 1)[0][0]
    lines = []
    for p in parts:
        if w(p) > width_px:
            return None
        if lines and w(lines[-1] + SEP + p) <= width_px:
            lines[-1] += SEP + p
        else:
            lines.append(p)
    return lines


def _strip(lines: list[str], width_px: int) -> np.ndarray:
    """The lines drawn grey on white, `width_px` wide."""
    import cv2
    img = np.full((LINE_PX * len(lines), width_px), 255, np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (0, LINE_PX * i + 13), cv2.FONT_HERSHEY_SIMPLEX, SCALE, GREY, 1, cv2.LINE_AA)
    return img


def draw_caption(img: np.ndarray, parts: list[str]) -> dict | None:
    """Draw the caption into the margin of a white-background board image, in place.
    Returns {"side", "lines", "box": (x0, y0, x1, y1)} or None when no margin has room."""
    H, W = img.shape
    ys, xs = np.flatnonzero((img < 255).any(1)), np.flatnonzero((img < 255).any(0))
    if not len(ys):
        return None
    left, bottom = int(xs[0]), int(H - 1 - ys[-1])          # white px left of and under the pattern
    for side, room, length in (("bottom", bottom, W - 2 * EDGE_PX), ("left", left, H - 2 * EDGE_PX)):
        lines = _wrap(parts, length)
        if lines is None or room - EDGE_PX - LINE_PX * len(lines) < GAP_PX:
            continue
        strip = _strip(lines, length)
        if side == "bottom":
            x0, y0 = EDGE_PX, H - EDGE_PX - strip.shape[0]
        else:
            strip, x0, y0 = np.rot90(strip), EDGE_PX, EDGE_PX      # reads bottom to top
        h, w = strip.shape
        img[y0:y0 + h, x0:x0 + w] = strip
        return {"side": side, "lines": lines, "box": (x0, y0, x0 + w, y0 + h)}
    return None
