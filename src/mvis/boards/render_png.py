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
"""Screen boards drawn on whole pixels: every dot of one size is the same pixel stamp, so all centres are exact.

Ported from our earlier board scripts (circle grid and coded dot board); the outputs equal theirs pixel for pixel
for the same sizes.

Centre convention: a stamp of d px whose top-left pixel is x0 has its centre at x0 + d/2 - 0.5 in OpenCV
pixel-centre coordinates. Dots of different sizes share a centre only when their diameters have the same parity.

Ruler marks: white centre marks in three far dots so the scale can be checked with a ruler, a cross in the
top-left dot, a vertical line in the top-right dot and a horizontal line in the bottom-left dot. They stop short
of the dot's edge (reach 0.38 d) and leave its centre black (gap 0.12 d), and they are symmetric, so the centre
does not move. Dots under 20 px get no marks (the renderers skip them; info["marked_px"] is then None). Width: `mark_px`; None draws the classic 2 px (3 on odd dots); `bold_mark_px(d)` is about 3.5 %
of the dot (user, 2026-12-27, for the big-dot circle grid).
"""
from __future__ import annotations

import numpy as np

MARGIN_SPACINGS = 1    # circle grid: white quiet zone around the grid, in spacings (insight9)
DOT_RATIO = 0.5        # circle grid: default dot diameter / spacing (insight9, chosen 2026-12-13)
FIT_DOT_ROOM = 0.4     # circle grid: spacings kept for one dot when fitting (keeps 5 x 7 at 171 px, insight9)
MARK_GAP = 0.12        # x dot diameter: black left around the centre on each side
MARK_REACH = 0.38      # x dot diameter: where a mark stops, leaving the dot's edge whole
MARK_MIN_DOT_PX = 20   # no marks on smaller dots
MARK_BOLD = 0.035      # x dot diameter: width of a bold mark
HOLE_MIN_PX = 12       # hollow coded board on a screen: smallest hole ...
RING_MIN_PX = 6        # ... and smallest ring width


def stamp(d: int) -> np.ndarray:
    """d x d bool disc: pixel (i, j) is in when its centre lies inside the circle of diameter d."""
    o = np.arange(d) + 0.5 - d / 2
    return (o[None, :] ** 2 + o[:, None] ** 2) <= (d / 2) ** 2


def classic_mark_px(d: int) -> int:
    return 2 if d % 2 == 0 else 3


def bold_mark_px(d: int) -> int:
    """About 3.5 % of the dot, at least the classic width, same parity as the dot (stays centred)."""
    w = max(classic_mark_px(d), int(round(MARK_BOLD * d)))
    return w + (w % 2 != d % 2)


def draw_marks(img: np.ndarray, d: int, top_left, top_right, bottom_left, mark_px: int | None = None) -> None:
    """Ruler marks in three dots of diameter d, each given by its stamp's top-left pixel (x0, y0)."""
    if d < MARK_MIN_DOT_PX:
        raise ValueError(f"ruler marks need dots of at least {MARK_MIN_DOT_PX} px (got {d}); draw without marks")
    w = classic_mark_px(d) if mark_px is None else mark_px
    if w % 2 != d % 2:
        raise ValueError(f"mark width {w} px must have the dot's parity ({d} px) to stay centred")
    off = np.arange(d) + 0.5 - d / 2
    across = np.flatnonzero(np.abs(off) < w / 2)
    along = np.flatnonzero((np.abs(off) >= MARK_GAP * d) & (np.abs(off) <= MARK_REACH * d))

    def line(x0, y0, vertical):
        ys, xs = (along, across) if vertical else (across, along)
        img[np.ix_(y0 + ys, x0 + xs)] = 255

    line(*top_left, True); line(*top_left, False)
    line(*top_right, True)
    line(*bottom_left, False)


def fit_dotboard_spacing(cols: int, rows: int, width: int, height: int) -> int:
    """Circle grid: the largest whole number of px per spacing that fits with a one-spacing margin (insight9)."""
    s = min(width // (2 * cols - 1 + FIT_DOT_ROOM + 2 * MARGIN_SPACINGS),
            height // (rows - 1 + FIT_DOT_ROOM + 2 * MARGIN_SPACINGS))
    return int(s)


def render_dotboard(cols: int, rows: int, width: int = 2560, height: int = 1440, spacing_px: int | None = None,
                    dot_px: int | None = None, marks: bool = True, mark_px: int | None = None):
    """OpenCV asymmetric circles grid: dot (r, c) at ((2c + r % 2) s, r s); rows odd. Returns (uint8 image, info).
    Without spacing_px the spacing is fitted (insight9's rule); without dot_px the dot is DOT_RATIO of it."""
    if cols < 3 or rows < 3 or rows % 2 == 0:
        raise ValueError(f"circle grid {rows} rows x {cols}: needs at least 3 x 3 and an odd row count "
                         "(an even count matches itself after a 180 degree turn)")
    s = spacing_px or fit_dotboard_spacing(cols, rows, width, height)
    d = dot_px or round(DOT_RATIO * s)
    if not 4 <= d < s:
        raise ValueError(f"dot diameter {d} px must be at least 4 px and below the spacing {s} px")
    grid_w, grid_h = (2 * cols - 1) * s + d, (rows - 1) * s + d
    if grid_w > width or grid_h > height:
        raise ValueError(f"grid {grid_w} x {grid_h} px does not fit {width} x {height}")
    left, top = (width - grid_w) // 2, (height - grid_h) // 2
    img = np.full((height, width), 255, np.uint8)
    st = stamp(d)
    tl = [(left + (2 * c + r % 2) * s, top + r * s) for r in range(rows) for c in range(cols)]
    for x0, y0 in tl:
        img[y0:y0 + d, x0:x0 + d][st] = 0
    marks = marks and d >= MARK_MIN_DOT_PX          # no marks on small dots (as insight9)
    if marks:     # top-left, top-right (same row), bottom-left (last row is even, so unshifted)
        draw_marks(img, d, tl[0], tl[cols - 1], tl[(rows - 1) * cols], mark_px)
    info = {"board_type": "dotboard", "rows": rows, "cols": cols, "width": width, "height": height,
            "spacing_px": s, "dot_px": d, "left": left, "top": top,
            "first_centre": (left + d / 2 - 0.5, top + d / 2 - 0.5),
            "marked_px": ((2 * cols - 2) * s, (rows - 1) * s) if marks else None,
            "mark_px": (classic_mark_px(d) if mark_px is None else mark_px) if marks else None}
    return img, info


def render_coded_dotboard(code, spacing_px: int, large_px: int, small_px: int, width: int = 2560,
                          height: int = 1440, marks: bool = True, mark_px: int | None = None):
    """Coded dot board: dot (r, c) at (c s, r s), bit 1 = large dot. Both diameters even (or both odd) so the
    two sizes share a centre. Marks need large dots at top-left, top-right and bottom-left. Returns (image, info)."""
    code = np.asarray(code, int)
    R, C = code.shape
    if large_px % 2 != small_px % 2 or not 4 <= small_px < large_px < spacing_px:
        raise ValueError("need 4 <= small < large < spacing px, both diameters of the same parity")
    grid_w, grid_h = (C - 1) * spacing_px + large_px, (R - 1) * spacing_px + large_px
    if grid_w > width or grid_h > height:
        raise ValueError(f"grid {grid_w} x {grid_h} px does not fit {width} x {height}")
    marks = marks and large_px >= MARK_MIN_DOT_PX   # no marks on small dots (as insight9)
    if marks and not (code[0, 0] and code[0, C - 1] and code[R - 1, 0]):
        raise ValueError("ruler marks need large dots at top-left, top-right and bottom-left")
    left, top = (width - grid_w) // 2, (height - grid_h) // 2
    img = np.full((height, width), 255, np.uint8)
    st = {1: stamp(large_px), 0: stamp(small_px)}
    half = large_px // 2
    for r in range(R):
        for c in range(C):
            d = large_px if code[r, c] else small_px
            cx, cy = left + half + c * spacing_px, top + half + r * spacing_px
            img[cy - d // 2:cy - d // 2 + d, cx - d // 2:cx - d // 2 + d][st[code[r, c]]] = 0
    if marks:
        corner = lambda r, c: (left + c * spacing_px, top + r * spacing_px)
        draw_marks(img, large_px, corner(0, 0), corner(0, C - 1), corner(R - 1, 0), mark_px)
    info = {"board_type": "coded_dotboard", "rows": R, "cols": C, "width": width, "height": height,
            "spacing_px": spacing_px, "large_px": large_px, "small_px": small_px, "left": left, "top": top,
            "first_centre": (left + half - 0.5, top + half - 0.5),
            "marked_px": ((C - 1) * spacing_px, (R - 1) * spacing_px) if marks else None,
            "mark_px": (classic_mark_px(large_px) if mark_px is None else mark_px) if marks else None}
    return img, info


def hole_px_for(dot_px: int, ratio: float = 0.5) -> int:
    """The whole-pixel hole nearest ratio x dot with the dot's parity, so hole and dot share one centre."""
    h = int(round(ratio * dot_px))
    return h if h % 2 == dot_px % 2 else h + (1 if ratio * dot_px >= h else -1)


CROSS_GAP = 0.14       # x dot diameter: a cross arm in a hole starts this far from the centre (the bit is read there)
CROSS_MIN_ARM_PX = 4   # shorter arms are not drawn


def render_hollow_dotboard(code, spacing_px: int, dot_px: int, hole_px: int, width: int = 2560, height: int = 1440,
                           marks: bool = True):
    """Hollow coded dot board: dot (r, c) at (c s, r s), every dot `dot_px` wide; bit 1 = ring (a white hole of
    `hole_px` in the dot's middle), bit 0 = solid. Dot and hole of the same parity, so a ring and a solid dot
    have the same centre. Ruler marks are black cross arms in the holes of the three corner rings, running from the
    ring inward and stopping short of the centre, where the bit is read: a cross top-left, vertical arms top-right,
    horizontal arms bottom-left. Left out when a corner dot is solid or the arms would be too short
    (info["marked_px"] is then None). Returns (image, info)."""
    code = np.asarray(code, int)
    R, C = code.shape
    ring = (dot_px - hole_px) // 2
    if dot_px % 2 != hole_px % 2 or not 0 < hole_px < dot_px < spacing_px:
        raise ValueError("need 0 < hole < dot < spacing px, dot and hole of the same parity")
    if hole_px < HOLE_MIN_PX or ring < RING_MIN_PX:
        raise ValueError(f"hole {hole_px} px, ring {ring} px: a screen board needs a hole of at least {HOLE_MIN_PX} px "
                         f"and a ring at least {RING_MIN_PX} px wide")
    grid_w, grid_h = (C - 1) * spacing_px + dot_px, (R - 1) * spacing_px + dot_px
    if grid_w > width or grid_h > height:
        raise ValueError(f"grid {grid_w} x {grid_h} px does not fit {width} x {height}")
    left, top = (width - grid_w) // 2, (height - grid_h) // 2
    img = np.full((height, width), 255, np.uint8)
    dot, hole, half = stamp(dot_px), stamp(hole_px), dot_px // 2
    for r in range(R):
        for c in range(C):
            cx, cy = left + half + c * spacing_px, top + half + r * spacing_px
            img[cy - half:cy - half + dot_px, cx - half:cx - half + dot_px][dot] = 0
            if code[r, c]:
                img[cy - hole_px // 2:cy - hole_px // 2 + hole_px, cx - hole_px // 2:cx - hole_px // 2 + hole_px][hole] = 255
    w, a0, a1 = classic_mark_px(dot_px), int(round(CROSS_GAP * dot_px)), hole_px // 2
    marks = bool(marks and code[0, 0] and code[0, C - 1] and code[R - 1, 0] and a1 - a0 >= CROSS_MIN_ARM_PX)
    if marks:
        m, lo, odd = (dot_px - w) // 2, dot_px // 2, dot_px % 2          # w has the dot's parity: centred
        for (r, c), arms in (((0, 0), "vh"), ((0, C - 1), "v"), ((R - 1, 0), "h")):
            x0, y0 = left + c * spacing_px, top + r * spacing_px        # the dot stamp's top-left pixel
            for a, b in ((lo - a1, lo - a0), (lo + odd + a0, lo + odd + a1)):
                if "v" in arms:
                    img[y0 + a:y0 + b, x0 + m:x0 + m + w] = 0
                if "h" in arms:
                    img[y0 + m:y0 + m + w, x0 + a:x0 + b] = 0
    info = {"board_type": "coded_dotboard", "code_kind": "hollow", "rows": R, "cols": C, "width": width,
            "height": height, "spacing_px": spacing_px, "large_px": dot_px, "hole_px": hole_px, "left": left,
            "top": top, "first_centre": (left + half - 0.5, top + half - 0.5),
            "marked_px": ((C - 1) * spacing_px, (R - 1) * spacing_px) if marks else None,
            "mark_px": w if marks else None}
    return img, info


# ---------------------------------------------------------------------------------------------------------------
# Square-cell boards: chessboard and AprilGrid (ported from looper-insight9 insight9/chessboard.py and board.py),
# ChArUco and ArUco grid (OpenCV's generators, the layouts MVIS's detectors use).
# ---------------------------------------------------------------------------------------------------------------

def _place(width: int, height: int, board: np.ndarray):
    """The board image centred on a white screen; returns (screen, left, top)."""
    bh, bw = board.shape
    if bw > width or bh > height:
        raise ValueError(f"board {bw} x {bh} px does not fit {width} x {height}")
    left, top = (width - bw) // 2, (height - bh) // 2
    img = np.full((height, width), 255, np.uint8)
    img[top:top + bh, left:left + bw] = board
    return img, left, top


def render_chessboard(cols: int, rows: int, width: int = 2560, height: int = 1440, square_px: int | None = None,
                      allow_ambiguous: bool = False):
    """Chessboard of cols x rows SQUARES (MVIS and Kalibr count the inner corners: cols-1 x rows-1), top-left
    square black, one square of white margin when fitted. One odd and one even side unless allow_ambiguous
    (an odd+odd or even+even board matches itself after a turn, so the corner order can flip)."""
    if cols < 2 or rows < 2:
        raise ValueError("a chessboard needs at least two squares each way")
    if (cols + rows) % 2 == 0 and not allow_ambiguous:
        raise ValueError(f"a {cols}x{rows} chessboard matches itself when turned; use one odd and one even side")
    sq = square_px or min(width // (cols + 2), height // (rows + 2))
    if sq < 1:
        raise ValueError(f"a {width}x{height} screen is too small for a {cols}x{rows} chessboard")
    board = np.kron(((np.add.outer(np.arange(rows), np.arange(cols)) % 2) * 255).astype(np.uint8),
                    np.ones((sq, sq), np.uint8))
    img, left, top = _place(width, height, board)
    return img, {"board_type": "chessboard", "squares": (cols, rows), "rows": rows - 1, "cols": cols - 1,
                 "width": width, "height": height, "square_px": sq, "left": left, "top": top}


APRILGRID_TAG_BITS, APRILGRID_GAP_BITS, APRILGRID_BORDER_BITS, APRILGRID_DATA_BITS = 10, 3, 2, 6


def _aprilgrid_cells(cols: int, rows: int) -> np.ndarray:
    """Kalibr's AprilGrid as cells (0 black, 255 white): t36h11 codes, 2-bit black border, tags turned 180 deg,
    tag 0 at the bottom left, gap 3 cells (tag_spacing 0.3), a black square at every tag corner."""
    try:
        from aprilgrid.tag_codes import APRILTAG_CODE_DICT
    except ImportError as e:                       # the [apriltag] extra
        raise ImportError("drawing an AprilGrid needs the aprilgrid package: pip install 'pymvis[apriltag]'") from e
    codes_ = APRILTAG_CODE_DICT["t36h11"]
    if cols < 1 or rows < 1 or cols * rows > len(codes_):
        raise ValueError(f"an AprilGrid needs 1 to {len(codes_)} tags, got {cols} x {rows}")
    T, G, B, D = APRILGRID_TAG_BITS, APRILGRID_GAP_BITS, APRILGRID_BORDER_BITS, APRILGRID_DATA_BITS
    pitch = T + G
    grid = np.full((rows * pitch + G, cols * pitch + G), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            grid[r * pitch:r * pitch + G, c * pitch:c * pitch + G] = 0
    for r in range(rows):                          # r counts from the top; the tag id counts from the bottom
        for c in range(cols):
            x0, y0 = c * pitch + G, r * pitch + G
            grid[y0:y0 + T, x0:x0 + T] = 0
            code = codes_[(rows - 1 - r) * cols + c]
            for i in range(D):
                for j in range(D):
                    if code & (1 << (D * i + j)):  # turned 180 degrees, as Kalibr draws them
                        grid[y0 + B + D - 1 - i, x0 + B + D - 1 - j] = 255
    return grid


def render_aprilgrid(cols: int, rows: int, width: int = 2560, height: int = 1440, px_per_bit: int | None = None):
    """Kalibr AprilGrid on whole pixels (each cell a whole number of px; 3 cells of white margin when fitted)."""
    cells = _aprilgrid_cells(cols, rows)
    k = px_per_bit or min(width // (cells.shape[1] + 6), height // (cells.shape[0] + 6))
    if k < 1:
        raise ValueError(f"a {width}x{height} screen is too small for a {cols}x{rows} AprilGrid")
    img, left, top = _place(width, height, np.kron(cells, np.ones((k, k), np.uint8)))
    return img, {"board_type": "apriltag", "rows": rows, "cols": cols, "width": width, "height": height,
                 "px_per_bit": k, "tag_px": APRILGRID_TAG_BITS * k, "left": left, "top": top}


def _aruco_dict(name: str, markers: int):
    """OpenCV's predefined dictionary `name`, checked to hold at least `markers` markers."""
    import cv2
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary {name!r}")
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    if markers > d.bytesList.shape[0]:
        raise ValueError(f"{name} has {d.bytesList.shape[0]} markers; this board needs {markers}")
    return d


def render_charuco(cols: int, rows: int, square_px: int, marker_px: int, aruco_dict: str = "DICT_5X5_250",
                   width: int = 2560, height: int = 1440, legacy: bool = False):
    """ChArUco of cols x rows SQUARES (as MVIS counts them), OpenCV's layout (legacy: OpenCV < 4.6)."""
    import cv2
    if not 0 < marker_px < square_px:
        raise ValueError("marker must be smaller than the square")
    board = cv2.aruco.CharucoBoard((cols, rows), float(square_px), float(marker_px),
                                   _aruco_dict(aruco_dict, (rows * cols) // 2))
    if legacy:
        board.setLegacyPattern(True)
    img, left, top = _place(width, height, board.generateImage((cols * square_px, rows * square_px), marginSize=0))
    return img, {"board_type": "charuco", "rows": rows, "cols": cols, "width": width, "height": height,
                 "square_px": square_px, "marker_px": marker_px, "aruco_dict": aruco_dict, "legacy": legacy,
                 "left": left, "top": top}


def render_aruco_grid(cols: int, rows: int, marker_px: int, separation_px: int, aruco_dict: str = "DICT_6X6_250",
                      width: int = 2560, height: int = 1440):
    """ArUco grid board (OpenCV GridBoard): cols x rows markers, ids row by row from the top left."""
    import cv2
    board = cv2.aruco.GridBoard((cols, rows), float(marker_px), float(separation_px),
                                _aruco_dict(aruco_dict, cols * rows))
    size = (cols * marker_px + (cols - 1) * separation_px, rows * marker_px + (rows - 1) * separation_px)
    img, left, top = _place(width, height, board.generateImage(size, marginSize=0))
    return img, {"board_type": "aruco", "rows": rows, "cols": cols, "width": width, "height": height,
                 "marker_px": marker_px, "separation_px": separation_px, "aruco_dict": aruco_dict,
                 "left": left, "top": top}
