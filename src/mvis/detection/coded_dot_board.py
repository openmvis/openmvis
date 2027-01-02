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
"""Coded dot boards (`board_type: coded_dotboard`): a square grid of large and small dots.

The large/small pattern is a code (mvis.boards.codes) in which every block of dots appears once in any of the
board's four rotations, so a view of part of the board can tell which dots it shows. Point id = r * cols + c at
(c, r) * square_size, row 0 at the top as seen from the front; bit 1 = large dot.

How a frame is read:
1. Dots: dark elliptical blobs and their centres, as on the dot board (`DotBoard._candidates`, `_centre`), on the
   image over its local white taken at two scales (close-up dots are larger than the dot board's flat field
   allows). A cut dot's centre is off, so a blob touching the image border is dropped, and so is one that is
   not point-symmetric (`_is_cut`: cut by something bright inside the image, such as paper over the board or
   the white outside a lens' image circle).
2. Grid: from a seed dot with two opposite neighbour pairs whose steps reach its near neighbours in whole steps
   (`_seed_basis`), dots are linked breadth first to their four grid neighbours: the first dot along the step
   the links already made predict (so the grid follows lens distortion, also where a fisheye squeezes the dots
   together), and only when the image is white between the two (`_clear_between`: something dark there is a
   dot that was not found, and the link would skip its place). A dot that would take a second grid position is
   left out. Each link is then made again from the finished grid: one that now leads to another dot is dropped
   with both its ends (at a fisheye's rim a first link can go to the diagonal neighbour). Every connected piece
   (island) is kept.
3. Size: a dot's area over its local grid cell's area, against the two values the board's sizes give.
   A dot between the classes stays unknown.
4. Identity: the island's bits against the code in 4 rotations, every position, and the 9 lattice bases two short
   steps can span (under strong perspective the two shortest steps need not be the board's rows and columns:
   they can be off by one or two columns per row). A reading can win only when it holds a full min_block x
   min_block block of dots and has MIN_KNOWN known bits. It is accepted when it is clear of the second best
   (second - best >= 2 and best <= (second - 1) / 2), misreads at most MAX_MISREAD of its known bits, and no
   reading without a full block fits as well (a thin island's true reading holds no block, and a skewed one
   that does can fit somewhere by chance). Of the island, only dots that are a corner of a full 2 x 2 square
   of its dots are reported.
5. Verify: every identified dot against a robust projective fit of its nearest identified dots; one that is
   not where they put it is dropped (ids shifted where the grid linked across a dot it did not see).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from mvis.core.types import Observation
from mvis.detection.chessboard import Chessboard
from mvis.detection.dot_board import (DOT_LEVEL, EDGE_PX, FLAT_FIELD_PX, MAX_AREA_PX, MIN_AREA_PX, MIN_CONVEXITY,
                                      MIN_INERTIA, DotBoard)

FLAT_FRACTIONS = (0.1, 0.3)   # local-white filter widths, as fractions of the image's long side
MAX_BLOBS = 2000              # more dark blobs than this: no detection
NEIGHBOURS = 8                # nearest blobs looked at for a seed's grid directions
OPPOSITE_TOL = 0.3            # two neighbours are opposite when their steps cancel to this fraction
MIN_AXIS_SIN = 0.35           # the second grid direction is at least ~20 deg off the first
NEAR_STEPS = 1.3              # a seed's neighbours within this many steps of it must sit on its two steps' lattice ...
ON_LATTICE = 0.25             # ... to this fraction of a step
LINK_RADIUS = 0.3             # a neighbour lies within this fraction of the local step to the side of it
STEP_RANGE = (0.4, 1.5)       # ... and between these fractions of the local step along it
LOOSE_RADIUS = 0.6            # a dot this close to the line, before the one found, makes the link unclear: no link
OFF_LINE = 0.25               # a dot this far off the line through its two neighbours (in steps across it) is dropped
SIZE_BAND = 2.5               # linked dots differ in diameter by less than this factor
UNKNOWN_BAND = 0.15           # of the log size gap: dots this close to the class threshold stay unknown
MIN_KNOWN = 12                # known bits (and dots) an island needs
MAX_MISREAD = 0.1             # of an island's known bits: more misreads than this is not a reading of the code
VERIFY_NEIGHBOURS = 12        # identified dots around a dot that say where it should be
VERIFY_TOL = 0.3              # a dot this far (x the shorter local grid step) from there is dropped
MIN_DOT_PX = 5.0              # dots smaller than this across are not used: two of them can merge into one blob
CUT_SKEW = 0.05               # a dot whose darkness is less point-symmetric than this (whitened third moments) ...
CUT_SKEW_NOISE = 0.6          # ... plus this over its minor semi-axis in px (the outline's pixel noise) is a cut dot
CUT_MIN_AXIS_PX = 2.5         # dots with a smaller minor semi-axis are not tested: a cut can't be told from pixel noise
GAP_LEVEL = 0.65              # between two linked dots nothing is darker than this, of the way from dot dark to white
FRINGE = 0.5                  # a dot's blurred edge reaches at most this far past its blob, of the blob's length on the link
FRINGE_DIP = 0.02             # ... and darkens by no more than this per sample, of the line's dark-to-white range
SHEARS = ((1, 0, 0, 1), (1, 1, 0, 1), (1, -1, 0, 1), (1, 0, 1, 1), (1, 0, -1, 1),
          (1, 2, 0, 1), (1, -2, 0, 1), (1, 0, 2, 1), (1, 0, -2, 1))   # (i, j) -> (a i + b j, c i + d j)
DETECTOR_REV = 3
# hollow board (solid / ring dots)
CENTRE_PATCH = 0.2            # x dot diameter: the patch at the dot's centre that says solid or ring
RING_BELOW = 0.6              # centre darkness over the largest contrast of the dot and its grid neighbours: below, a ring ...
SOLID_FROM = 0.75             # ... from here a solid dot; between, unknown
MERGED_AREA = 1.6             # x the expected dot area (over its grid cell): two dots merged into one
FRAGMENT_AREA = 0.5           # x the expected dot area: below, no whole dot (a piece of a ring broken by blur)
HOLLOW_REV = 1


class CodedDotBoard(Chessboard):
    """Coded dot board of `rows` x `cols` dots. `code` is the rows of 0/1 (1 = large dot)."""

    _edge_ids_from_layout = False   # ids from its dot code, not the image layout

    single_point_name = "dot"
    _not_in_cache_key = ()
    # the camera-only pose filter keeps frames with 20 % of the expected points: for this board that is the
    # detector's own floor (MIN_KNOWN dots), not a fifth of the whole board, or partial views would be dropped
    expected_points_per_view = 5 * MIN_KNOWN

    def __init__(self, rows: int, cols: int, square_size: float, dot_diameter: float, dot_diameter_small: float,
                 code, min_block: int | None = None):
        from mvis.boards import codes
        bits = codes.parse_code(code, rows, cols)
        if not 0 < dot_diameter_small < dot_diameter < square_size:
            raise ValueError("coded dot board needs 0 < dot_diameter_small < dot_diameter < square_size")
        super().__init__(rows, cols, square_size)
        self._code = codes.code_to_str(bits)            # str scalar: part of the detection-cache key
        self._dot_diameter = float(dot_diameter)
        self._dot_diameter_small = float(dot_diameter_small)
        self._min_block = int(min_block or codes.default_min_block(bits) or min(rows, cols))
        self._min_area, self._max_area = MIN_AREA_PX, MAX_AREA_PX       # the dot board's blob knobs
        self._min_inertia, self._min_convexity, self._level = MIN_INERTIA, MIN_CONVEXITY, DOT_LEVEL
        self._detector_rev = DETECTOR_REV

    @property
    def _bits(self) -> np.ndarray:
        return np.array([[int(ch) for ch in row] for row in self._code.split("\n")], np.int8)

    # ---- 1. dots ----------------------------------------------------------------------------------------------
    @staticmethod
    def _flat_field(gray, fraction):
        """The image over its local white, the white taken over `fraction` of the image's long side."""
        import cv2
        h, w = gray.shape[:2]
        f = FLAT_FIELD_PX / max(h, w)
        small = cv2.resize(gray, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        k = int(FLAT_FIELD_PX * fraction) | 1
        small = cv2.blur(cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), (k, k))
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return gray.astype(np.float32) / np.maximum(bg, 1.0)

    def _dots(self, gray):
        """(centres N x 2, diameters N, label image) of the whole dots in view. The label image holds dot index + 1
        on each dot's blob grown by EDGE_PX (its blurred edge), 0 elsewhere."""
        import cv2
        h, w = gray.shape[:2]
        uv, diam = [], []
        label = np.zeros((h, w), np.float32)
        for fraction in FLAT_FRACTIONS:
            norm = self._flat_field(gray, fraction)
            for centre, d, contour in DotBoard._candidates(self, norm):
                x, y, bw, bh = cv2.boundingRect(contour)
                m = EDGE_PX + 1
                if x < m or y < m or x + bw > w - m or y + bh > h - m:
                    continue                                  # cut by the image border
                if d < MIN_DOT_PX:
                    continue                                  # too small to trust: two such dots can read as one
                if uv and (np.hypot(*(np.array(uv) - centre).T) < np.maximum(np.array(diam), d) / 2).any():
                    continue                                  # found at the other scale already
                dark = DotBoard._darkness(norm, contour)
                if self._is_cut(dark):
                    continue                                  # cut by something bright: its centre is off
                uv.append(DotBoard._centre(norm, contour, dark))
                diam.append(d)
                cv2.drawContours(label, [contour], -1, len(uv), -1)
        label = cv2.dilate(label, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_PX + 1,) * 2))
        return np.array(uv, float).reshape(-1, 2), np.array(diam, float), label

    @staticmethod
    def _is_cut(dark):
        """True when the dot is not point-symmetric: part of it is missing. Every view of a circle is an ellipse,
        and an ellipse is point-symmetric, so its third central moments are zero at any tilt; an ellipse cut by a
        line has them. They are taken of the dot's darkness within 1 px of its blob and whitened with the second
        moments, which makes the measure the same for every ellipse and a function of the cut's depth alone:
        0.06 for 5 % of the diameter cut off, 0.14 for 10 %, 0.30 for 20 %, 0.60 for half."""
        import cv2
        wgt, filled, _, _ = dark
        m = cv2.moments(wgt * cv2.dilate(filled, np.ones((3, 3), np.uint8)))
        if m["m00"] <= 0:
            return False
        var, axes = np.linalg.eigh(np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"])
        if var[0] <= 0 or 2 * np.sqrt(var[0]) < CUT_MIN_AXIS_PX:
            return False
        third = np.array([[[m["mu30"], m["mu21"]], [m["mu21"], m["mu12"]]],
                          [[m["mu21"], m["mu12"]], [m["mu12"], m["mu03"]]]]) / m["m00"]
        w = axes / np.sqrt(var)                               # whitening: x -> w.T x has unit second moments
        skew = np.sqrt((np.einsum("abc,ai,bj,ck->ijk", third, w, w, w) ** 2).sum())
        return bool(skew > CUT_SKEW + CUT_SKEW_NOISE / (2 * np.sqrt(var[0])))

    # ---- 2. grid ----------------------------------------------------------------------------------------------
    @staticmethod
    def _seed_basis(w):
        """Two grid steps (u, v) at a dot from the steps `w` to its nearest neighbours: the two shortest
        directions that have a neighbour on both sides, v at least ~20 deg off u and turned so u x v > 0, and
        such that every near neighbour sits a whole number of steps away. The two steps of a grid reach every
        dot in whole steps; a double step (the dot beside a hidden row) leaves a neighbour at half a step, two
        diagonals (beside missing dots) leave the row neighbour at (1/2, 1/2)."""
        lines = []
        for a in range(len(w)):
            for b in range(a + 1, len(w)):
                la, lb = np.hypot(*w[a]), np.hypot(*w[b])
                if np.hypot(*(w[a] + w[b])) < OPPOSITE_TOL * max(la, lb) and min(la, lb) > 0.6 * max(la, lb):
                    lines.append((w[a] - w[b]) / 2)
        lines.sort(key=lambda s: np.hypot(*s))
        if not lines:
            return None
        u = lines[0]
        for v in lines[1:]:
            cross = u[0] * v[1] - u[1] * v[0]
            if abs(cross) > MIN_AXIS_SIN * np.hypot(*u) * np.hypot(*v):
                ab = np.linalg.solve(np.column_stack([u, v]), w.T).T
                near = ab[np.abs(ab).max(axis=1) <= NEAR_STEPS]
                if (np.abs(near - np.round(near)) <= ON_LATTICE).all():
                    return u, (v if cross > 0 else -v)
        return None

    @staticmethod
    def _next_dot(tree, uv, p, step, other):
        """The first dot from dot `p` along `step`, in the grid's own units: its offset is a x `step` + b x `other`
        (the local step of the other grid direction) with a in STEP_RANGE and |b| <= LINK_RADIUS. The nearest
        one along the step, not the one nearest its end: toward a fisheye's edge each step is shorter than the
        last; where the lines bend so much that a nearer dot sits just off the line, no link is made. Measuring
        sideways in `other` steps matters when the board is tilted: rows can be four times
        closer than columns, and a sideways tolerance in pixels of the long step reaches the next row's dots."""
        B = np.column_stack([step, other])
        if abs(np.linalg.det(B)) < 1e-9:
            return None
        L, Lo = float(np.hypot(*step)), float(np.hypot(*other))
        Binv = np.linalg.inv(B)
        best, best_a, loose_a = None, None, None
        for m in tree.query_ball_point(uv[p], STEP_RANGE[1] * L + LOOSE_RADIUS * Lo):
            if m == p:
                continue
            a, b = Binv @ (uv[m] - uv[p])
            if not STEP_RANGE[0] * 0.6 <= a <= STEP_RANGE[1]:
                continue
            if abs(b) <= LOOSE_RADIUS and (loose_a is None or a < loose_a):
                loose_a = a
            if a >= STEP_RANGE[0] and abs(b) <= LINK_RADIUS and (best_a is None or a < best_a):
                best, best_a = m, a
        if best is not None and loose_a < best_a - 0.15:
            return None       # another dot sits before it, a little off the line: which is next is not clear
        return best

    @staticmethod
    def _clear_between(gray, label, uv, p, q):
        """True when the straight line from dot `p` to dot `q` is white between the two dots. Grid neighbours
        have only the board's white between them: anything dark there is a dot that was not kept (too small,
        squeezed by the lens, merged, cut), and a link across it would skip its grid position. This holds
        whatever the lens does to the step lengths. Dark = below GAP_LEVEL of the way from the line's darkest
        to its brightest value. The two dots' own blobs are not looked at (ruler marks), nor is each dot's
        blurred edge: the unbroken dark run just past its blob, up to FRINGE of the blob's own length on the
        line, and only while it keeps brightening (blur and a rolling shutter smear a large dot's edge over
        many pixels, so a margin in pixels would refuse every link of such a frame; a blurred edge only
        brightens away from its dot, so a dip in it is an unseen dot merged into the edge)."""
        import cv2
        t = np.linspace(0, 1, max(8, int(4 * np.hypot(*(uv[q] - uv[p])))), dtype=np.float32)[None]
        x, y = (np.float32(uv[p][k]) + t * np.float32(uv[q][k] - uv[p][k]) for k in (0, 1))
        level = cv2.remap(gray, x, y, cv2.INTER_LINEAR)[0].astype(float)
        owner = cv2.remap(label, x, y, cv2.INTER_NEAREST)[0]
        lo, hi = level.min(), level.max()
        dark = level < lo + GAP_LEVEL * (hi - lo)
        for own, d, lv in ((owner == p + 1, dark, level), (owner[::-1] == q + 1, dark[::-1], level[::-1])):   # from the dot out
            if not own.any():
                continue
            start = len(own) - int(np.argmax(own[::-1]))       # first sample past the blob
            n = int(np.ceil(FRINGE * own.sum()))
            run = d[start:start + n] & (np.diff(lv[start - 1:start + n]) >= -FRINGE_DIP * (hi - lo))
            d[start:start + (len(run) if run.all() else int(np.argmin(run)))] = False
        return not dark[(owner != p + 1) & (owner != q + 1)].any()

    @staticmethod
    def _local_step(grid, uv, g, d, fallback):
        """The step expected from cell `g` in direction `d`: the last step along the same line; else the same
        step one line over (under perspective a step carried from a far part of the board is the wrong
        length); else `fallback`, the step the dot inherited."""
        (i, j), (di, dj) = g, d
        opp = grid.get((i - di, j - dj))
        if opp is not None:
            return uv[grid[g]] - uv[opp]
        for side in (1, -1):
            n = (i + side * dj, j + side * di)                 # the neighbour across the line
            a = grid.get(n)
            if a is None:
                continue
            b, c = grid.get((n[0] + di, n[1] + dj)), grid.get((n[0] - di, n[1] - dj))
            if b is not None:
                return uv[b] - uv[a]
            if c is not None:
                return uv[a] - uv[c]
        return None if fallback is None else fallback

    @classmethod
    def _either_step(cls, grid, uv, g, d, fallback):
        """The local step along the line of direction `d` through cell `g` (sign does not matter)."""
        i, j = g
        a, b = grid.get((i - d[0], j - d[1])), grid.get((i + d[0], j + d[1]))
        if a is not None and b is not None:
            return (uv[b] - uv[a]) / 2
        if b is not None:
            return uv[b] - uv[grid[g]]
        if a is not None:
            return uv[grid[g]] - uv[a]
        return cls._local_step(grid, uv, g, d, fallback)

    @classmethod
    def _prune(cls, grid, uv):
        """Drop cells that sit off the line through their two neighbours of a row or column by more than
        OFF_LINE of the local step across that line. A dot linked one place too far along a row is on its row's
        line but off its column's."""
        while True:
            bad = []
            for (i, j), p in grid.items():
                for d in ((1, 0), (0, 1)):
                    a, b = grid.get((i - d[0], j - d[1])), grid.get((i + d[0], j + d[1]))
                    if a is None or b is None:
                        continue
                    along = (uv[b] - uv[a]) / 2
                    across = cls._either_step(grid, uv, (i, j), (d[1], d[0]), None)
                    if across is None:
                        across = np.array([-along[1], along[0]])      # no neighbour across: the line's own scale
                    B = np.column_stack([along, across])
                    if abs(np.linalg.det(B)) < 1e-9:
                        continue
                    if abs((np.linalg.inv(B) @ (uv[p] - (uv[a] + uv[b]) / 2))[1]) > OFF_LINE:
                        bad.append((i, j))
                        break
            if not bad:
                return
            for g in bad:
                del grid[g]

    def _link(self, uv, diam, gray, label):
        """Islands of linked dots: a list of {(i, j): dot index}, i along the first grid step, j the second.
        `gray`, `label`: the image and `_dots`' label image, for `_clear_between`."""
        from scipy.spatial import cKDTree
        n = len(uv)
        tree = cKDTree(uv)
        _, nbr = tree.query(uv, k=min(NEIGHBOURS + 1, n))
        taken = np.zeros(n, bool)
        islands = []
        for s in np.argsort(np.hypot(*(uv - np.median(uv, axis=0)).T)):
            if taken[s]:
                continue
            basis = self._seed_basis(uv[nbr[s][1:]] - uv[s])
            if basis is None:
                continue
            grid, where, bas = {(0, 0): s}, {s: (0, 0)}, {s: basis}
            queue = deque([s])
            while queue:
                p = queue.popleft()
                i, j = where[p]
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    g = (i + di, j + dj)
                    if g in grid:
                        continue
                    sgn = di + dj
                    step = self._local_step(grid, uv, (i, j), (di, dj), sgn * bas[p][0 if di else 1])
                    other = self._either_step(grid, uv, (i, j), (dj, di), bas[p][1 if di else 0])
                    q = self._next_dot(tree, uv, p, step, other)
                    if q is None or taken[q] or q in where:
                        continue
                    if not 1 / SIZE_BAND < diam[q] / diam[p] < SIZE_BAND:
                        continue
                    if not self._clear_between(gray, label, uv, p, q):
                        continue                              # something dark between them: not grid neighbours
                    actual = sgn * (uv[q] - uv[p])
                    grid[g], where[q] = q, g
                    bas[q] = (actual, bas[p][1]) if di else (bas[p][0], actual)
                    queue.append(q)
            bad = set()                                       # links the finished grid would not make again
            for (i, j), p in grid.items():
                for di, dj in ((1, 0), (0, 1)):
                    g = (i + di, j + dj)
                    q = grid.get(g)
                    if q is None:
                        continue
                    for a, b, cell, sgn in ((p, q, (i, j), 1), (q, p, g, -1)):
                        step = sgn * self._either_step(grid, uv, cell, (di, dj), bas[a][0 if di else 1])
                        other = self._either_step(grid, uv, cell, (dj, di), bas[a][1 if di else 0])
                        m = self._next_dot(tree, uv, a, step, other)
                        if m is not None and m != b:
                            bad |= {(i, j), g}
            for g in bad:
                del grid[g]
            self._prune(grid, uv)
            if len(grid) >= MIN_KNOWN:
                islands.append(grid)
                taken[list(grid.values())] = True
        return islands

    # ---- 3. size ----------------------------------------------------------------------------------------------
    @staticmethod
    def _cell_ratio(grid, uv, diam):
        """{(i, j): log of the dot's area over its grid cell's area}, for the dots with a grid neighbour along both
        directions (the cell is the parallelogram of the two local grid steps)."""
        def step(g, axis):
            a = grid.get((g[0] - 1, g[1]) if axis == 0 else (g[0], g[1] - 1))
            b = grid.get((g[0] + 1, g[1]) if axis == 0 else (g[0], g[1] + 1))
            p = grid[g]
            if a is not None and b is not None:
                return (uv[b] - uv[a]) / 2
            if b is not None:
                return uv[b] - uv[p]
            if a is not None:
                return uv[p] - uv[a]
            return None

        ratio = {}
        for g, p in grid.items():
            du, dv = step(g, 0), step(g, 1)
            if du is None or dv is None:
                continue
            cell = abs(du[0] * dv[1] - du[1] * dv[0])
            if cell > 0:
                ratio[g] = np.log(np.pi * diam[p] ** 2 / 4 / cell)
        return ratio

    def _dot_marks(self, gray, label, uv):
        """What `_island_bits` needs from the image beyond the dots' sizes, once per frame: nothing here."""
        return None

    def _island_bits(self, grid, uv, diam, marks=None):
        """{(i, j): 1 large, 0 small, -1 unknown, -2 too large to be one dot}: dot area over its grid cell's area
        against the board's two. A blob as far above the large class as the large is above the class limit is two
        blurred dots merged into one (at a fisheye's rim): its centre is neither dot's."""
        s = self._square_size
        want = np.log([np.pi * self._dot_diameter_small ** 2 / (4 * s * s), np.pi * self._dot_diameter ** 2 / (4 * s * s)])
        ratio = self._cell_ratio(grid, uv, diam)
        if not ratio:
            return {}
        r = np.array(list(ratio.values()))
        thr = want.mean()
        lo, hi = r[r < thr], r[r >= thr]
        if len(lo) and len(hi):                     # the island's own two sizes, if they sit as far apart as the board's
            gap = hi.mean() - lo.mean()
            if 0.6 * (want[1] - want[0]) < gap < 1.4 * (want[1] - want[0]):
                thr = (hi.mean() + lo.mean()) / 2
        band, merged = UNKNOWN_BAND * (want[1] - want[0]), thr + (want[1] - want[0])
        return {g: (-2 if v > merged else 1 if v > thr + band else 0 if v < thr - band else -1) for g, v in ratio.items()}

    # ---- 4. identity ------------------------------------------------------------------------------------------
    @staticmethod
    def _has_full_block(filled, k):
        """True when `filled` holds a k x k block with every cell set. The bounding box is not enough: in a
        sheared lattice basis a 3-row piece spans 4 rows with gaps, and can then match the code by chance."""
        c = np.pad(filled.astype(int), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        if filled.shape[0] < k or filled.shape[1] < k:
            return False
        return bool((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k] == k * k).any())

    def _identify(self, grid, bits):
        """{dot index: point id} for an island, or None when no placement on the code is clear. Only dots that
        are a corner of a full 2 x 2 square of the island's dots on the board are returned: a dot at the end of
        a row with nothing beside it is held along one grid line only, and that is where a blob of two merged
        dots, or a link that passed between unseen dots, ends up."""
        code = self._bits
        R, C = code.shape
        best, second, win, thin = None, None, None, None
        for a, b, c, d in SHEARS:
            cells = {(a * i + b * j, c * i + d * j): (p, bits.get((i, j), -1)) for (i, j), p in grid.items()}
            i0, j0 = min(k[0] for k in cells), min(k[1] for k in cells)
            w, h = max(k[0] for k in cells) - i0 + 1, max(k[1] for k in cells) - j0 + 1
            if max(w, h) > max(R, C) or min(w, h) > min(R, C):
                continue
            P = np.full((h, w), -1, np.int8)
            I = np.full((h, w), -1, int)
            for (i, j), (p, bit) in cells.items():
                P[j - j0, i - i0], I[j - j0, i - i0] = bit, p
            for q in range(4):
                Pq, Iq = np.rot90(P, q), np.rot90(I, q)
                hq, wq = Pq.shape
                if hq > R or wq > C:
                    continue
                known = Pq >= 0
                if known.sum() < MIN_KNOWN:
                    continue
                block = self._has_full_block(Iq >= 0, self._min_block)
                for r0 in range(R - hq + 1):
                    for c0 in range(C - wq + 1):
                        err = int((known & (Pq != code[r0:r0 + hq, c0:c0 + wq])).sum())
                        if not block:                         # cannot win; it can only show the winner is not alone
                            thin = err if thin is None else min(thin, err)
                            continue
                        if best is None or err < best:
                            best, second, win = err, best, (Iq, r0, c0, int(known.sum()))
                        elif second is None or err < second:
                            second = err
        if best is None:
            return None
        if second is not None and (second - best < 2 or best > (second - 1) / 2):
            return None
        if second is None and best > 0:
            return None
        Iq, r0, c0, known = win
        if best > MAX_MISREAD * known or (thin is not None and thin <= best):
            return None                                       # a reading without a full block fits as well
        full = Iq >= 0
        full = full[:-1, :-1] & full[1:, :-1] & full[:-1, 1:] & full[1:, 1:]       # top-left corners of full squares
        keep = np.zeros(Iq.shape, bool)
        for dr, dc in ((0, 0), (1, 0), (0, 1), (1, 1)):
            keep[dr:dr + full.shape[0], dc:dc + full.shape[1]] |= full
        return {int(Iq[r, c]): (r0 + r) * C + (c0 + c) for r, c in zip(*np.nonzero(keep))}

    # ---- 5. verify ---------------------------------------------------------------------------------------------
    def _verified(self, found, uv):
        """`found` ({point id: dot index}) without the dots that are not where their neighbours put them: each
        dot against a projective fit (least median, so a few wrong neighbours do not pull it) of its
        VERIFY_NEIGHBOURS nearest identified dots, board to image. A dot more than VERIFY_TOL of the shorter
        local grid step off is dropped. This catches ids shifted by one where the grid linked across a dot it did not see."""
        import cv2
        from scipy.spatial import cKDTree
        if len(found) < 9:
            return found
        pids = np.array(sorted(found))
        img = uv[[found[i] for i in pids]].astype(np.float32)
        brd = (self._points_3d[pids, :2] / self._square_size).astype(np.float32)
        _, nbr = cKDTree(img).query(img, k=min(VERIFY_NEIGHBOURS + 1, len(pids)))
        keep = np.ones(len(pids), bool)
        for k in range(len(pids)):
            nb = nbr[k][1:]
            H, _ = cv2.findHomography(brd[nb], img[nb], cv2.LMEDS)
            if H is None:
                continue
            x, y = brd[k]
            q = (H @ np.array([[x, y, 1.0], [x + 1, y, 1.0], [x, y + 1, 1.0]]).T).T
            if (np.abs(q[:, 2]) < 1e-9).any():
                keep[k] = False
                continue
            q = q[:, :2] / q[:, 2:]
            step = min(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[0])))    # the shorter local grid step
            if np.hypot(*(q[0] - img[k])) > VERIFY_TOL * step:
                keep[k] = False
        return {int(i): found[int(i)] for i in pids[keep]}

    # ---- detect -----------------------------------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> list[Observation]:
        """The dots identified in the image, in id order; [] when no island of the board is identified."""
        import cv2
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        uv, diam, label = self._dots(gray)
        if not MIN_KNOWN <= len(uv) <= MAX_BLOBS:
            return []
        found, marks = {}, self._dot_marks(gray, label, uv)
        for grid in sorted(self._link(uv, diam, gray, label), key=len, reverse=True):
            bits = self._island_bits(grid, uv, diam, marks)
            grid = {g: p for g, p in grid.items() if bits.get(g) != -2}       # merged blobs are no dots
            ids = self._identify(grid, bits)
            if ids is None or set(ids.values()) & set(found):
                continue                                  # unclear, or it claims dots a larger island has
            found.update({pid: p for p, pid in ids.items()})
        found = self._verified(found, uv)
        if len(found) < MIN_KNOWN:
            return []
        return [Observation(point_id=pid, pixel=uv[p], row=int(uv[p][1])) for pid, p in sorted(found.items())]


class HollowCodedDotBoard(CodedDotBoard):
    """Coded dot board whose dots all have one size: `code` 1 = ring (a dot with a round hole of `hole_diameter`),
    0 = solid dot. Dots, grid, identity and the neighbour check are the size board's: a ring's outline is found
    and filled like a solid dot's, so both have the same centre. Only the bit differs: it is read at the dot's
    centre, white for a ring and black for a solid dot."""

    def __init__(self, rows: int, cols: int, square_size: float, dot_diameter: float, hole_diameter: float,
                 code, min_block: int | None = None):
        if not 0 < hole_diameter < dot_diameter < square_size:
            raise ValueError("hollow coded dot board needs 0 < hole_diameter < dot_diameter < square_size")
        super().__init__(rows, cols, square_size, dot_diameter, hole_diameter, code, min_block)
        del self._dot_diameter_small                      # one dot size; the hole is not a dot
        self._hole_diameter = float(hole_diameter)
        self._hollow_rev = HOLLOW_REV

    def _dot_marks(self, gray, label, uv):
        """Per dot (centre darkness, dot contrast), both over the dot's local white so that uneven light cancels:
        the white is the median just outside the dot, the centre the mean of a small patch at the dot's centre,
        the contrast the white minus the dot's darkest tenth."""
        import cv2
        from scipy import ndimage
        n = len(uv)
        h, w = gray.shape[:2]
        centre, contrast = np.full(n, np.nan), np.full(n, np.nan)
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_PX + 1,) * 2)
        m = 2 * EDGE_PX + 1
        for k, sl in enumerate(ndimage.find_objects(label.astype(np.int32), max_label=n)):
            if sl is None:
                continue
            y0, y1 = max(sl[0].start - m, 0), min(sl[0].stop + m, h)
            x0, x1 = max(sl[1].start - m, 0), min(sl[1].stop + m, w)
            roi, lab = gray[y0:y1, x0:x1].astype(np.float32), label[y0:y1, x0:x1]
            own = (lab == k + 1).astype(np.uint8)
            around = (cv2.dilate(own, disc) > own) & (lab == 0)
            white = max(float(np.median(roi[around])) if around.any() else float(roi.max()), 1e-6)
            inside = np.sort(roi[own > 0])
            patch = max(1, int(round(CENTRE_PATCH * 2 * np.sqrt(own.sum() / np.pi)))) | 1
            at = (float(uv[k][0] - x0), float(uv[k][1] - y0))
            centre[k] = (white - float(cv2.getRectSubPix(roi, (patch, patch), at).mean())) / white
            contrast[k] = max((white - float(inside[int(0.1 * (len(inside) - 1))])) / white, 1e-3)
        return centre, contrast

    def _island_bits(self, grid, uv, diam, marks=None):
        """{(i, j): 1 ring, 0 solid, -1 unknown, -2 no single whole dot}. The bit is the dot's centre darkness over
        the largest contrast among the dot and its grid neighbours, about 1 for a solid dot and about 0 for a ring:
        a ring's own ink fades with blur before a solid neighbour's does, so the neighbourhood's black is used, not
        the dot's own. With one dot size, a blob's area over its grid cell's says more than on the size board: far
        above the dot's, two dots merged; far below, a fragment."""
        s = self._square_size
        want = np.log(np.pi * self._dot_diameter ** 2 / (4 * s * s))
        centre, contrast = marks
        out = {}
        for g, v in self._cell_ratio(grid, uv, diam).items():
            near = [grid[q] for q in ((g[0] + a, g[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)) if q in grid]
            f = centre[grid[g]] / np.nanmax(contrast[near]) if np.isfinite(centre[grid[g]]) else np.nan
            if not np.log(FRAGMENT_AREA) <= v - want <= np.log(MERGED_AREA):
                out[g] = -2
            elif not np.isfinite(f):
                out[g] = -1
            else:
                out[g] = 0 if f >= SOLID_FROM else 1 if f < RING_BELOW else -1
        return out
