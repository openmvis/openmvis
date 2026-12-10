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
"""Tag quads from image gradients (line segments), a second quad source for AprilGrid detection.

aprilgrid finds quads by thresholding the image and fitting contours. Blur joins a small tag to the
board's separator squares, and the contour then never becomes a 4-corner quad (the main way MVIS loses
rim tags on fisheye lenses). The AprilTag paper (Olson, ICRA 2011) builds quads from gradient line
segments instead, so the junction between a tag and a square never has to be resolved. This module
follows that idea with its own steps:

1. line segments from OpenCV's gradient-based Line Segment Detector (no threshold on the image);
2. each segment oriented so its dark side is on the left;
3. a segment's end linked to the starts of nearby segments that turn the same way;
4. closed loops of four segments with the dark area inside; the quad's corners are the
   intersections of neighbouring lines (they bridge gaps and blurred corners);
5. the caller decodes the quads as found (no corner refinement first) and refines only decoded tags,
   all at once, with `refine_corners`: per corner, lines refitted to sub-pixel gradient edge points on the
   stretch of each of its two sides next to it, then intersected (a curved rim side bends no corner,
   and no window reaches the board's separator squares).

Written fresh from the paper's idea; no code from other detectors.
"""
from __future__ import annotations

import numpy as np

MIN_SIDE_PX = 6.0          # shortest quad side
MAX_ASPECT = 12.0          # longest / shortest side (strong perspective at a fisheye rim)
MIN_CONTRAST = 4.0         # grey levels between the segment's two sides
LINK_FRAC, LINK_MIN, LINK_MAX = 0.5, 4.0, 40.0   # a child starts within frac x length of the parent's end
TURN_MIN_DEG, TURN_MAX_DEG = 25.0, 155.0         # turn between linked segments
# refine_corners: passes; stretch of each side next to the corner (fraction of the side); edge
# samples per stretch; profile half length (px) on the side's normal, sampled every 0.5 px
REFINE_PASSES, REFINE_FRAC, REFINE_N, REFINE_REACH = 2, 0.4, 6, 2.5
_OFFS = np.arange(-REFINE_REACH, REFINE_REACH + 1e-9, 0.5)


def _segments(gray: np.ndarray) -> np.ndarray:
    import cv2
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1.0).detect(gray)[0]   # scale 1: no resampling
    return np.zeros((0, 2, 2)) if lines is None else lines.reshape(-1, 2, 2).astype(np.float64)


def _orient(seg: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Segments (N, 2, 2) with the dark side on the left of p0 -> p1 (image coordinates, y down;
    left of direction (dx, dy) is (dy, -dx)); those without clear contrast are dropped."""
    h, w = gray.shape
    d = seg[:, 1] - seg[:, 0]
    L = np.linalg.norm(d, axis=1)
    keep = L > 2
    seg, d, L = seg[keep], d[keep], L[keep]
    n = np.stack([d[:, 1], -d[:, 0]], 1) / L[:, None]          # left normal
    contrast = np.zeros(len(seg))
    for f in (0.25, 0.5, 0.75):                                   # three samples along the segment
        m = seg[:, 0] + f * d
        for side, sign in ((n, 1.0), (-n, -1.0)):
            p = np.clip(np.rint(m + 1.5 * side), [0, 0], [w - 1, h - 1]).astype(int)
            contrast += sign * gray[p[:, 1], p[:, 0]]
    contrast /= 3.0                                               # left minus right
    flip = contrast > 0                                           # left brighter: reverse
    seg[flip] = seg[flip][:, ::-1]
    return seg[np.abs(contrast) >= MIN_CONTRAST]


def _children(starts: np.ndarray, ends: np.ndarray) -> list[list[int]]:
    """Per segment i, the segments j that start within reach of i's end and turn towards its dark
    (left) side by TURN_MIN_DEG..TURN_MAX_DEG, in index order."""
    from scipy.spatial import cKDTree
    d = ends - starts
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    reach = np.clip(LINK_FRAC * L, LINK_MIN, LINK_MAX)
    pairs = cKDTree(ends).sparse_distance_matrix(cKDTree(starts), LINK_MAX + 1e-6, output_type="ndarray")
    i, j = pairs["i"].astype(np.intp), pairs["j"].astype(np.intp)
    c = u[i, 0] * u[j, 0] + u[i, 1] * u[j, 1]
    cross = u[i, 0] * u[j, 1] - u[i, 1] * u[j, 0]
    cmin, cmax = np.cos(np.radians(TURN_MAX_DEG)), np.cos(np.radians(TURN_MIN_DEG))
    ok = ((i != j) & (np.hypot(*(starts[j] - ends[i]).T) <= reach[i])
          & (cmin <= c) & (c <= cmax) & (cross < 0))
    o = np.lexsort((j[ok], i[ok]))
    i, j = i[ok][o], j[ok][o]
    cut = np.searchsorted(i, np.arange(len(starts) + 1))
    jl = j.tolist()
    return [jl[cut[k]:cut[k + 1]] for k in range(len(starts))]


def find_quads(gray: np.ndarray) -> np.ndarray:
    """Candidate tag quads (M, 4, 2) float32, corners in loop order, dark inside, from line segments."""
    seg = _orient(_segments(gray), gray)
    if len(seg) < 4:
        return np.zeros((0, 4, 2), np.float32)
    starts, ends = seg[:, 0], seg[:, 1]
    children = _children(starts, ends)
    loops, seen = [], set()
    for a in range(len(seg)):
        for b in children[a]:
            for c in children[b]:
                for dd in children[c]:
                    if a in children[dd] and len({a, b, c, dd}) == 4:
                        key = frozenset((a, b, c, dd))
                        if key not in seen:
                            seen.add(key)
                            loops.append((a, b, c, dd))
    if not loops:
        return np.zeros((0, 4, 2), np.float32)
    q = np.array(loops)
    p = np.roll(q, 1, axis=1)                          # corner k joins segments p[k] -> q[k]
    a0, da, b0, db = starts[p], ends[p] - starts[p], starts[q], ends[q] - starts[q]
    den = da[..., 0] * db[..., 1] - da[..., 1] * db[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((b0[..., 0] - a0[..., 0]) * db[..., 1] - (b0[..., 1] - a0[..., 1]) * db[..., 0]) / den
    quad = a0 + t[..., None] * da
    sides = np.linalg.norm(quad - np.roll(quad, -1, 1), axis=2)
    e1, e2 = quad - np.roll(quad, 1, 1), np.roll(quad, -1, 1) - quad
    turn = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
    # corners must lie near the segments they join (no long extrapolation)
    far = np.hypot(*(quad - ends[p]).transpose(2, 0, 1)).max(1)
    smin, smax = sides.min(1), sides.max(1)
    ok = ((np.abs(den) >= 1e-9).all(1) & (smin >= MIN_SIDE_PX) & (smax <= MAX_ASPECT * smin)
          & ((turn < 0).all(1) | (turn > 0).all(1)) & (far <= np.maximum(LINK_MAX, 0.75 * smax)))
    return quad[ok].astype(np.float32)


def decode_quads(quads, gray: np.ndarray, family, max_hamming: int = 1) -> list:
    """Decoded detections [(tag id, (4,2) float32 corners)] of `quads` (FastTagFamily `family`),
    read as found with the `mid` threshold, with at most `max_hamming` wrong bits. The corners are
    in aprilgrid's order for that id."""
    import cv2
    from mvis.detection.aprilgrid_fast import mid_bits
    n, dst = family.marker_edge_bit, family.tag_corners.reshape(-1, 2)
    qs, warps = [], []
    for q in quads:
        q = np.asarray(q, np.float32).reshape(4, 2)
        H, _ = cv2.findHomography(q, dst)
        if H is not None:
            qs.append(q)
            warps.append(cv2.warpPerspective(gray, H, (n, n)))
    if not qs:
        return []
    # every find_quads loop winds the same way (left turns only), which reads the tag mirrored;
    # the reversed loop is the tag itself, and its bits are the rows reversed
    idx, score = family.match(mid_bits(np.array(warps), family.border_bit)[:, ::-1])
    out = []
    for q, ix, hit in zip(qs, idx, score <= max_hamming):
        if hit.any():
            r = int(hit.argmax())
            out.append((int(ix[r]), np.flip(np.roll(q[::-1], -r, axis=0), axis=0)))
    return out


def _refit(g: np.ndarray, q: np.ndarray):
    """One refit pass for quads q (T, 4, 2): per corner, lines through sub-pixel gradient peaks
    on the stretch of its two sides next to it, intersected. Returns (T, 4, 2) and an ok mask (T,)."""
    import cv2
    h, w = g.shape
    f, n = REFINE_FRAC, REFINE_N
    # side 0 of corner k runs q[k-1] -> q[k] (stretch near its end), side 1 q[k] -> q[k+1]
    a = np.stack([np.roll(q, 1, 1), q], 2)                                    # (T, 4, 2, 2)
    d = np.stack([q, np.roll(q, -1, 1)], 2) - a
    L = np.linalg.norm(d, axis=3)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = d / L[..., None]
    nrm = np.stack([-u[..., 1], u[..., 0]], -1)
    s = np.stack([np.linspace(1 - f, 0.92, n), np.linspace(0.08, f, n)])     # (2, n)
    c = a[..., None, :] + s[:, :, None] * d[..., None, :]                     # (T, 4, 2, n, 2)
    p = c[..., None, :] + _OFFS[:, None] * nrm[..., None, None, :]            # (T, 4, 2, n, m, 2)
    inside = ~((p < 1).any((-1, -2)) | (p[..., 0] > w - 2).any(-1) | (p[..., 1] > h - 2).any(-1))
    m = len(_OFFS)
    prof = cv2.remap(g, p[..., 0].astype(np.float32).reshape(-1, m),
                     p[..., 1].astype(np.float32).reshape(-1, m), cv2.INTER_LINEAR).reshape(p.shape[:-1])
    grad = np.abs(np.gradient(prof, axis=-1))
    i = grad.argmax(-1)
    y0, y1, y2 = (np.take_along_axis(grad, np.clip(i + o, 0, m - 1)[..., None], -1)[..., 0] for o in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        sub = np.where(np.abs(den) > 1e-9, 0.25 * (y0 - y2) / den, 0.0)
    pts = c + (_OFFS[i] + sub)[..., None] * nrm[..., None, :]                # (T, 4, 2, n, 2)
    wt = (inside & (i > 0) & (i < m - 1)).astype(float)
    cnt = wt.sum(-1)
    # line fit: centroid and principal direction of each side's points
    mu = (pts * wt[..., None]).sum(-2) / np.maximum(cnt, 1)[..., None]
    r = (pts - mu[..., None, :]) * wt[..., None]
    sxx, syy, sxy = (r[..., 0] ** 2).sum(-1), (r[..., 1] ** 2).sum(-1), (r[..., 0] * r[..., 1]).sum(-1)
    th = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    dirs = np.stack([np.cos(th), np.sin(th)], -1)
    (p1, p2), (d1, d2) = np.moveaxis(mu, 2, 0), np.moveaxis(dirs, 2, 0)
    det = d2[..., 0] * d1[..., 1] - d1[..., 0] * d2[..., 1]
    rr = p2 - p1
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (d2[..., 0] * rr[..., 1] - rr[..., 0] * d2[..., 1]) / det
    ok = (L >= 4).all((1, 2)) & (cnt >= 3).all((1, 2)) & (np.abs(det) >= 1e-6).all(1)
    return p1 + t[..., None] * d1, ok


def refine_corners(gray: np.ndarray, quads) -> np.ndarray:
    """Refined corners (T, 4, 2) of decoded quads (T, 4, 2); NaN rows for quads where a side gives
    too few edge points. Each of REFINE_PASSES passes: per corner, lines fitted to the stretch
    (within REFINE_FRAC of the corner) of its two sides, intersected. Synthetic BF5M rim tags:
    0.19 px mean (cornerSubPix 5x5: 1.13 px)."""
    g = gray.astype(np.float32)
    q = np.array(quads, np.float64).reshape(-1, 4, 2)
    alive = np.arange(len(q))
    for _ in range(REFINE_PASSES):
        if not len(alive):
            break
        new, ok = _refit(g, q[alive])
        q[alive] = new
        q[alive[~ok]] = np.nan
        alive = alive[ok]
    return q


POLISH_AGREE_PX = 0.75     # window_polish keeps a windowed corner only this close to the refit


def window_polish(gray: np.ndarray, seed: np.ndarray, refit: np.ndarray, side: float) -> np.ndarray:
    """Corners from cornerSubPix started at the line-intersection seed with a window scaled to the
    tag (half size max(2, 0.075 x side - 1) + 1 px), each kept only where it lies within
    POLISH_AGREE_PX of the side-line refit (else the refit: a window can snap to a neighbouring
    corner). The window is more precise on sharp tags, the refit more robust on small ones.
    Board-pose stand-in, B2-only tags, mean px: TUM-VI raw 60-80 deg 0.364 -> 0.254, 80-90 deg
    0.424 -> 0.309; TUM-Fisheye BF5M 0.313 -> 0.262, BF2M 0.389 -> 0.367."""
    import cv2
    half = int(max(2.0, 0.075 * side - 1.0)) + 1
    win = cv2.cornerSubPix(gray, np.ascontiguousarray(seed, np.float32).reshape(4, 1, 2), (half, half), (-1, -1),
                           (cv2.TERM_CRITERIA_EPS + cv2.TermCriteria_COUNT, 40, 0.001)).reshape(4, 2).astype(np.float64)
    keep = np.linalg.norm(win - refit, axis=1) <= POLISH_AGREE_PX
    return np.where(keep[:, None], win, refit)
