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
"""Dot board: OpenCV's asymmetric circles grid (dark dots on a light background).

Row r holds `cols` dots, every second row shifted by one spacing, so dot (r, c) sits at
((2c + r % 2) * s, r * s) with s = `square_size` (OpenCV's name for it): dots in a row
are 2s apart, diagonal neighbours s * sqrt(2). With an odd row count the board looks
different after a 180 degree turn, so the dot ids can't flip. The whole grid must be in
view (`cv2.findCirclesGrid`); dots that sit off their neighbours' fit are then dropped.

The measured point is the centre of the dot's image (an ellipse), not the projection
of the dot's centre: under a tilt the two differ, by roughly 0.05 px for a 10 px dot at
f = 600 and 45 degrees, growing with the square of the dot size. Keep dots small in
the image, or correct for it (not done here).
"""

import numpy as np

from mvis.detection.chessboard import Chessboard
from mvis.core.types import Observation

MIN_AREA_PX = 8.0           # blob area bounds (px^2): a 3 px dot ...
MAX_AREA_PX = 1.0e5         # ... up to a ~350 px dot
MIN_INERTIA = 0.05          # ellipse axis ratio^2 floor: keeps views tilted to ~75 deg
MIN_CONVEXITY = 0.85        # blob area / its convex hull's
MAX_FILL_DEV = 0.15         # blob area within this fraction of its fitted ellipse's
DOT_LEVEL = 0.5             # dots are taken at levels (fractions of the local white) ...
LEVEL_STEP = 0.15           # ... from DOT_LEVEL up in these steps ...
MAX_LEVEL = 0.8             # ... to this one
FLAT_FIELD_PX = 160         # long side of the image copy the local white is taken on
EDGE_PX = 2                 # a dot's blurred edge reaches this far past its blob
SIZE_BAND = 2.5             # dots of one view differ in size by less than this factor
MAX_GRID_DEV = 0.05         # drop a dot this far (x spacing) off its neighbours' fit; 0 = off
GRID_NEIGHBOURS = 20        # dots in each neighbour fit, fewer on small boards
MAX_CANDS = 300             # blobs given to the grid finder at most (2 per dot on big boards):
                            # OpenCV 4.13 takes 0.02 s on 300 random blobs, 2 s on 400, 300 s on 2000
# Bump when the detection method changes: it is in the cache key (board_fingerprint).
DETECTOR_REV = 5


class DotBoard(Chessboard):
    """An asymmetric circles grid of `rows` rows of `cols` dots (OpenCV's pattern size
    is (cols, rows)). Point id = r * cols + c, in OpenCV order. `rows` must be odd.

    It is a Chessboard to the rest of MVIS (one point per id, `_tag_family`
    "chessboard", stored as chessboard rows in mvisdb); only the point layout and the
    detector differ. `grid_rc` gives the straight-line row and column of a dot for code
    that fits lines through the board (the focal-length initialisation).

    The detector settings are instance scalars so that `board_fingerprint` (the
    detection-cache key) changes with them; `dot_diameter` is output only and kept out
    of it (`_not_in_cache_key`).
    """

    single_point_name = "dot"           # ids name single points (corner_subsample)
    _not_in_cache_key = ("_dot_diameter",)

    def __init__(self, rows: int, cols: int, square_size: float, dot_diameter: float = 0.0):
        if rows < 3 or cols < 3:
            raise ValueError(f"dot board needs at least 3 rows of 3 dots, got {rows} x {cols}")
        if rows % 2 == 0:
            raise ValueError(f"dot board rows must be odd (got {rows}): with an even count "
                             "the board matches itself after a 180 degree turn and dot ids can flip")
        if square_size <= 0:
            raise ValueError(f"dot board square_size must be positive, got {square_size}")
        if not 0 <= dot_diameter < square_size:
            raise ValueError(f"dot_diameter {dot_diameter} must be in [0, square_size {square_size})")
        super().__init__(rows, cols, square_size)
        r, c = np.divmod(np.arange(rows * cols), cols)
        self._points_3d = np.column_stack([(2 * c + r % 2) * square_size, r * square_size,
                                           np.zeros(rows * cols)]).astype(np.float64)
        self._dot_diameter = float(dot_diameter)   # metres; 0 = not given (output only)
        self._min_area = MIN_AREA_PX
        self._max_area = MAX_AREA_PX
        self._min_inertia = MIN_INERTIA
        self._min_convexity = MIN_CONVEXITY
        self._level = DOT_LEVEL
        self._max_grid_dev = MAX_GRID_DEV
        self._detector_rev = DETECTOR_REV

    def grid_rc(self, point_id: int) -> tuple[int, int]:
        """(row, column) of the straight lines through dot `point_id`: rows are the
        board rows, columns run every second row (x index 2c + r % 2)."""
        r, c = divmod(point_id, self._cols)
        return r, 2 * c + r % 2

    def detect(self, image: np.ndarray) -> list[Observation]:
        """The dots that pass the neighbour check (`_on_grid`), in id order, or [] when
        the grid isn't found or more than a third fail the check. Dots are found here
        (`_candidates`), OpenCV's grid finder only orders them (`_order`), and every
        returned point is a found dot's own centre (`_centre`): none is filled in."""
        import cv2
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        norm = self._flat_field(gray)
        cands = self._candidates(norm)
        idx = self._order(cands)
        if idx is None:
            return []
        uv = np.array([self._centre(norm, cands[i][2]) for i in idx])
        keep = self._on_grid(uv)
        if len(keep) < 2 * len(uv) / 3:
            return []                   # too many dots off the grid: don't trust the order
        return [Observation(point_id=int(i), pixel=uv[i], row=int(uv[i][1])) for i in keep]

    @staticmethod
    def _flat_field(gray):
        """The image over its local white (float32, white ~1): a max filter about a
        tenth of the image wide (wider than any dot of a board that fits in view), on a
        copy shrunk to FLAT_FIELD_PX, smoothed and scaled back. A screen seen darker
        toward one side, or a white well below 255, then needs no global threshold."""
        import cv2
        h, w = gray.shape[:2]
        f = FLAT_FIELD_PX / max(h, w)
        small = cv2.resize(gray, (max(1, round(w * f)), max(1, round(h * f))),
                           interpolation=cv2.INTER_AREA)
        k = FLAT_FIELD_PX // 10 | 1
        small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        small = cv2.blur(small, (k, k))
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return gray.astype(np.float32) / np.maximum(bg, 1.0)

    def _candidates(self, norm):
        """Dark, filled, elliptical blobs: (centre, diameter, contour) of each outer
        contour of `norm` < level (holes, like the ruler marks, ignored) with an area in
        [_min_area, _max_area], area / convex hull >= `_min_convexity`, (minor / major
        axis)^2 >= `_min_inertia`, and an area within MAX_FILL_DEV of its fitted
        ellipse's. Levels from `_level` up in LEVEL_STEP steps to MAX_LEVEL: a dot washed
        out by glare shows only at the higher ones; a blob whose centre lies inside one
        kept at a lower level is the same dot. A dot merged with something dark fails the
        hull or ellipse test at that level, rather than giving a pulled centre."""
        import cv2
        out = []
        for level in np.arange(self._level, MAX_LEVEL + 1e-6, LEVEL_STEP):
            mask = (norm < level).astype(np.uint8)
            contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            lower = np.array([np.r_[p, d / 2] for p, d, _ in out]).reshape(-1, 3)
            if not contours:
                continue
            for k in np.flatnonzero(tree[0][:, 3] < 0):     # outer contours: CCOMP puts
                c = contours[k]                 # them on top, also inside a bezel's hole
                if len(c) < 5:
                    continue
                area = cv2.contourArea(c) + len(c) / 2  # ~ pixel count (contour runs
                if not self._min_area <= area <= self._max_area:    # through edge pixels)
                    continue
                if area < self._min_convexity * (cv2.contourArea(cv2.convexHull(c)) + len(c) / 2):
                    continue
                (u, v), (a, b), _ = cv2.fitEllipse(c)
                a, b = a + 1, b + 1                     # same half-pixel as the area
                if min(a, b) ** 2 < self._min_inertia * max(a, b) ** 2:
                    continue
                if abs(area / (np.pi * a * b / 4) - 1) > MAX_FILL_DEV:
                    continue
                if (np.hypot(lower[:, 0] - u, lower[:, 1] - v) < lower[:, 2]).any():
                    continue
                out.append((np.array([u, v]), 2 * np.sqrt(area / np.pi), c))
        return out

    def _order(self, cands):
        """Indices into `cands` of the grid's dots in OpenCV order, or None. OpenCV's
        grid finder gets the blob centres only (no image); each point it returns must be
        one of them, since it can also add a point where it expects a dot. First all
        blobs, then (clutter can stop the finder) only those in the largest size band
        SIZE_BAND wide that holds rows * cols blobs. A selection of more than
        max(MAX_CANDS, 2 * rows * cols) blobs is skipped: on clutter the finder's time
        has no bound."""
        n = self._rows * self._cols
        cap = max(MAX_CANDS, 2 * n)
        if len(cands) < n:
            return None
        pts = np.array([c[0] for c in cands], np.float32)
        sizes = np.array([c[1] for c in cands])
        tries = [np.arange(len(cands))]
        for hi in np.sort(sizes)[::-1]:
            band = np.flatnonzero((sizes <= hi) & (sizes >= hi / SIZE_BAND))
            if len(band) >= n:
                if len(band) < len(cands):
                    tries.append(band)
                break
        for sel in tries:
            if len(sel) > cap:
                continue
            found = self._find_grid(pts[sel])
            if found is None:
                continue
            dist = np.linalg.norm(found.reshape(-1, 2)[:, None] - pts[sel][None], axis=2)
            near = dist.argmin(axis=1)
            if dist[np.arange(n), near].max() <= 0.01 and len(set(near)) == n:
                return sel[near]
        return None

    @staticmethod
    def _darkness(norm, contour):
        """(darkness, blob mask, x0, y0) of one dot on a patch of `norm` whose corner is
        (x0, y0): darkness = (white - I) / (white - core) clipped to [0, 1], over the blob
        grown by EDGE_PX to take in its blurred edge; the blob's inside counts as fully
        dark, so the ruler marks don't weigh. White = median of a ring just outside, core =
        the blob's 10th percentile: both local, so no threshold or brightness slope
        moves it."""
        import cv2
        x, y, w, h = cv2.boundingRect(contour)
        p = 2 * EDGE_PX + 1
        x0, y0 = max(x - p, 0), max(y - p, 0)
        roi = norm[y0:y + h + p, x0:x + w + p]
        filled = np.zeros(roi.shape, np.uint8)
        cv2.drawContours(filled, [contour], -1, 1, -1, offset=(-x0, -y0))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_PX + 1,) * 2)
        grown = cv2.dilate(filled, disc)
        ring = cv2.dilate(grown, disc) > grown
        white = np.median(roi[ring]) if ring.any() else 1.0
        core = np.percentile(roi[filled > 0], 10)
        wgt = np.clip((white - roi) / max(white - core, 1e-3), 0, 1) * grown
        wgt[cv2.erode(filled, np.ones((3, 3), np.uint8)) > 0] = 1.0
        return wgt, filled, x0, y0

    @staticmethod
    def _centre(norm, contour, dark=None):
        """Sub-pixel centre of one dot: the centroid of its darkness (`_darkness`, or `dark`
        when the caller has it already)."""
        import cv2
        wgt, _, x0, y0 = dark or DotBoard._darkness(norm, contour)
        m = cv2.moments(wgt)
        if m["m00"] <= 0:               # no darkness left (a tiny blob in a dark ring)
            m, x0, y0 = cv2.moments(contour), 0, 0
        return np.array([x0 + m["m10"] / m["m00"], y0 + m["m01"] / m["m00"]])

    def _on_grid(self, uv):
        """Ids of the dots that sit where their neighbours put them: a last check that
        catches a dot merged with something dark or a wrong blob the finder kept. Each dot is
        predicted from a cubic map (board -> image) fitted to its GRID_NEIGHBOURS nearest
        dots, which follows lens distortion and rolling shutter (a homography when
        fewer than 10 neighbours are left: small boards are checked too); the worst
        one past `_max_grid_dev` x the image spacing is dropped and the rest scored again.
        Stops once fewer than 2/3 are left: `detect` rejects the view then anyway."""
        ids = np.arange(len(uv))
        if self._max_grid_dev <= 0:
            return ids
        import cv2
        g = self._points_3d[:, :2] / self._square_size              # board, in spacings
        px_per_s = np.sqrt(cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))
                           / cv2.contourArea(cv2.convexHull(g.astype(np.float32))))
        limit = self._max_grid_dev * px_per_s

        def cubic(q):
            x, y = q[:, 0], q[:, 1]
            return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y,
                                    x ** 3, x * x * y, x * y * y, y ** 3])

        def predict(nb, i):
            if len(nb) >= 10:
                coef = np.linalg.lstsq(cubic(g[nb]), uv[nb], rcond=None)[0]
                return (cubic(g[i:i + 1]) @ coef)[0]
            # fewer: a homography (perspective, no distortion), 4 dots at least
            h, _ = cv2.findHomography(g[nb], uv[nb], 0)
            if h is None:               # degenerate neighbours: this dot can't be checked
                return uv[i]
            return cv2.perspectiveTransform(g[i:i + 1].reshape(1, 1, 2), h).ravel()

        while len(ids) > 4 and len(ids) >= 2 * len(uv) / 3:
            k_nb = min(GRID_NEIGHBOURS, len(ids) - 1)
            err = np.empty(len(ids))
            for k, i in enumerate(ids):
                d = np.linalg.norm(g[ids] - g[i], axis=1)
                d[k] = np.inf
                nb = ids[np.argsort(d)[:k_nb]]
                err[k] = np.linalg.norm(predict(nb, i) - uv[i])
            worst = err.argmax()
            if err[worst] <= limit:
                break
            ids = np.delete(ids, worst)
        return ids

    def _find_grid(self, pts):
        """OpenCV's grid finder on blob centres `pts` (N x 2 float32): the default
        finder, then its clustering one (which holds at steeper tilts); None if both
        fail (OpenCV reports ok only for the whole grid)."""
        import cv2
        p = cv2.CirclesGridFinderParameters()   # the flags set its grid type
        for flags in (cv2.CALIB_CB_ASYMMETRIC_GRID,
                      cv2.CALIB_CB_ASYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING):
            ok, centres = cv2.findCirclesGrid(pts.reshape(-1, 1, 2), (self._cols, self._rows),
                                              flags=flags, blobDetector=None, parameters=p)
            if ok:
                return centres
        return None
