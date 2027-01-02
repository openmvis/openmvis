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
"""Merge native tags with edge-view candidates (pure; thresholds in angle units).

Rules (the L2 Pro reference detector's, generalised to angle units):
* a view candidate is *confirmed* when a second view agrees within `confirm_px` (fisheye px),
  when its view found the whole board and the native pass missed the point (a 4th tuple item
  True: the detector checked the grid),
  or when it lies within `centre_deg` of its view axis (or `centre_px` of the view centre
  when that absolute override is set), where the view is least stretched;
* beyond `edge_deg` off-axis a confirmed view candidate replaces the native corners;
* native-only tags beyond `drop_native_deg` are dropped unless a view confirms them.

`board_fit` (off by default) replaces the angle test wherever a tag's candidates disagree:
the candidate that fits the tag's neighbours on the board is kept (`choose_board`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChooseCfg:
    edge_deg: float = 55.0
    drop_native_deg: float | None = 75.0
    confirm_px: float = 1.5
    centre_deg: float = 16.7
    centre_px: float | None = None
    board_fit: bool = False        # choose_board() instead of the angle test
    fit_px: float = 2.0            # a candidate fits its neighbours within this (fisheye px)
    fit_reach: float = 2.5         # neighbours: tags within this many tag pitches
    fit_drop: bool = True          # drop a tag that fits its neighbours in no candidate

    def to_dict(self) -> dict:
        """For the cache key: the board-fit fields only when it is on, so the key of every
        run without it stays what it was."""
        d = dict(vars(self))
        if not self.board_fit:
            for k in ("board_fit", "fit_px", "fit_reach", "fit_drop"):
                del d[k]
        return d


def choose(native: dict, cands: dict, theta_deg, cfg: ChooseCfg) -> tuple[dict, dict]:
    """native {tag: (4,2)}, cands {tag: [(fisheye corners (4,2), dist_px, angle_deg[, whole]), ...]},
    theta_deg((N,2) pixels) -> (N,) deg. Returns (tags, stats)."""
    out = dict(native)
    stats = {"added": 0, "replaced": 0, "unconfirmed": 0, "dropped": 0}
    nat_ids = list(native)
    th = {}
    if nat_ids:
        cen = np.array([native[t].mean(0) for t in nat_ids])
        # NaN = past the model's valid range: farther out than any threshold
        th = dict(zip(nat_ids, np.nan_to_num(np.asarray(theta_deg(cen), float), nan=180.0)))
    confirmed: set[int] = set()
    for tag, cs in cands.items():
        cs = sorted(cs, key=lambda c: c[2])
        best, dist, ang = cs[0][:3]
        # a whole-board view confirms only points the native pass missed: replacing a native
        # point still takes a second view or the view centre
        whole = len(cs[0]) > 3 and cs[0][3] and tag not in native
        agree = whole or any(np.abs(best - o[0]).max() <= cfg.confirm_px for o in cs[1:])
        near = dist <= cfg.centre_px if cfg.centre_px is not None else ang <= cfg.centre_deg
        if not (agree or near):
            stats["unconfirmed"] += 1
            continue
        confirmed.add(tag)
        if tag not in native:
            out[tag] = best
            stats["added"] += 1
        elif th[tag] > cfg.edge_deg:
            out[tag] = best
            stats["replaced"] += 1
    if cfg.drop_native_deg is not None:
        for tag in nat_ids:
            if tag not in confirmed and th[tag] > cfg.drop_native_deg:
                del out[tag]
                stats["dropped"] += 1
    return out, stats


def _tangent(rays: np.ndarray):
    """Rows (x, y, z) of a frame whose z is the mean ray: rays @ B.T has the mean on +z."""
    z = rays.mean(0)
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    n = np.linalg.norm(x)
    x = x / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    return np.stack([x, np.cross(z, x), z])


def _fit_residual(tag: int, quads: list, anchors: dict, board, reach: float,
                  robust: bool = True):
    """Worst-corner distance [fisheye px] of each quad of `tag` from where its neighbours
    put the tag, or None when fewer than three neighbours (six single points) can say.

    `quads` and the `anchors` values are (points px (k,2), rays (k,3)) with k = 4 for an
    AprilGrid tag or 1 for a single point; `board` is (point xy / pitch (groups,k,2), group
    centres / pitch (groups,2)). The neighbours are the
    anchor tags within `reach` tag pitches on the board. Their rays, on the plane tangent
    to their mean ray, give a homography from board coordinates (least median of squares
    when `robust`, else least squares); the tag's own board corners go through it. Over a
    few tags the board is a plane seen by a pinhole whatever the lens model, and a smooth
    model error, a rolling shutter or a bent board change that only a little. The distance
    is turned into pixels with the quad's own size (a single point: its neighbours' spacing),
    so no projection is needed."""
    import cv2
    bxy, ctr = board
    nb = np.fromiter(anchors, int, len(anchors))
    nb = nb[(nb != tag) & (np.abs(ctr[nb] - ctr[tag]).max(1) <= reach + 1e-9)]
    k = len(bxy[tag])
    if len(nb) < (3 if k > 1 else 6):        # single points: enough for a robust homography
        return None
    rays = np.concatenate([anchors[t][1] for t in nb] + [q[1] for q in quads])
    n = k * len(nb)
    q = rays @ _tangent(rays[:n]).T
    if (q[:, 2] < 0.2).any():
        return None
    p = q[:, :2] / q[:, 2:3]
    H, _ = cv2.findHomography(bxy[nb].reshape(-1, 2), p[:n], cv2.LMEDS if robust else 0)
    if H is None:
        return None
    pred = cv2.perspectiveTransform(bxy[tag][None], H)[0]
    out = []
    if k == 1:                    # px per tangent unit from the neighbours' spread
        npx = np.concatenate([anchors[t][0] for t in nb]).reshape(-1, 2)
        scale = (np.linalg.norm(npx - npx.mean(0), axis=1).sum()
                 / max(np.linalg.norm(p[:n] - p[:n].mean(0), axis=1).sum(), 1e-12))
    for i, (quad, _) in enumerate(quads):
        pq = p[n + k * i:n + k * i + k]
        if k == 1:
            out.append(float(np.linalg.norm(pq - pred, axis=1).max() * scale))
            continue
        side_t = np.linalg.norm(pq - np.roll(pq, -1, 0), axis=1).mean()
        side_px = np.linalg.norm(quad - np.roll(quad, -1, 0), axis=1).mean()
        out.append(float(np.linalg.norm(pq - pred, axis=1).max() * side_px / side_t))
    return out


def _spacing(xy: np.ndarray) -> float:
    """Median nearest-neighbour distance of the points `xy` (N, 2) along x or y (the
    max-norm, as tag pitches are measured)."""
    d = np.abs(xy[:, None, :] - xy[None, :, :]).max(2)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def choose_board(native: dict, cands: dict, theta_deg, cfg: ChooseCfg, unproject,
                 board_xy) -> tuple[dict, dict]:
    """`choose()`, with the board deciding wherever it can.

    `unproject((N,2) px) -> (rays (N,3), ok (N,))` is the camera model, `board_xy` the
    (4 * tags, 2) board coordinates of every AprilGrid corner, or (groups, k, 2) for any
    board (k = 1: one point per group; neighbour reach in nearest-point spacings). A tag is *settled* when it has native
    corners and a view within `confirm_px` of them, or native corners and no view at all,
    or two views that agree (or one that found the whole board) and no native corners. Every
    other tag that has candidates is *disputed*: its native corners (if any) and each view are measured against the settled
    neighbours (`_fit_residual`), and the best one is kept when it fits within `fit_px`.
    A lone view far from its view axis, which `choose()` drops as unconfirmed, is kept the
    same way. Native corners win ties: a view replaces them only when it fits better by
    more than `confirm_px`. With `fit_drop`, a tag none of whose candidates fits is dropped,
    and so is a settled tag that does not fit its neighbours (a wrong native corner no view
    saw). Where the neighbours cannot say (fewer than three, or six single points), the tag
    gets what `choose()` gives it: the angle rules are the fallback."""
    out, stats = choose(native, cands, theta_deg, cfg)
    stats.update(disputed=0, fit_native=0, fit_view=0, fit_none=0, fit_dropped=0, fit_none_dropped=0)
    bxy = np.asarray(board_xy, float)
    bxy = bxy if bxy.ndim == 3 else bxy.reshape(-1, 4, 2)
    k = bxy.shape[1]
    if len(bxy) < 4:                       # no tag can have three neighbours
        return out, stats
    settled, disputed = {}, {}
    for tag in set(native) | set(cands):
        if not 0 <= tag < len(bxy):        # an id that is not on the board: choose() decides
            continue
        cs = sorted(cands.get(tag, ()), key=lambda c: c[2])
        if tag in native:
            if not cs or any(np.abs(c[0] - native[tag]).max() <= cfg.confirm_px for c in cs):
                settled[tag] = [native[tag]]
            else:
                disputed[tag] = [native[tag]] + [c[0] for c in cs]
        elif (len(cs[0]) > 3 and cs[0][3]) or (len(cs) > 1 and any(
                np.abs(cs[0][0] - o[0]).max() <= cfg.confirm_px for o in cs[1:])):
            settled[tag] = [cs[0][0]]
        else:
            disputed[tag] = [c[0] for c in cs]
    if not settled:
        return out, stats
    # one unproject call for every corner of the frame (an iterative model is slow per call)
    flat = [(t, np.asarray(q, float), d is settled, k == 0 and t in native)
            for d in (settled, disputed) for t, qs in d.items() for k, q in enumerate(qs)]
    rays, ok = unproject(np.concatenate([f[1] for f in flat]))
    anchors, disputed, native_first = {}, {t: [] for t in disputed}, set()
    for (t, q, is_settled, is_native), r, o in zip(flat, rays.reshape(-1, k, 3),
                                                   ok.reshape(-1, k).all(1)):
        if not o:
            continue
        if is_settled:
            anchors[t] = (q, r)
        else:
            disputed[t].append((q, r))
            if is_native:
                native_first.add(t)
    ctr = bxy.mean(1)
    pitch = np.abs(ctr[1] - ctr[0]).max() if k > 1 else _spacing(ctr)
    board = (bxy / pitch, ctr / pitch)
    for tag, qs in disputed.items():
        stats["disputed"] += 1
        res = _fit_residual(tag, qs, anchors, board, cfg.fit_reach) if qs else None
        if res is None:
            continue
        best = int(np.argmin(res))
        if tag in native_first and res[0] <= res[best] + cfg.confirm_px:
            best = 0
        if res[best] > cfg.fit_px:
            stats["fit_none"] += 1
            if cfg.fit_drop and out.pop(tag, None) is not None:
                stats["fit_none_dropped"] += 1
            continue
        out[tag] = qs[best][0]
        stats["fit_native" if tag in native_first and best == 0 else "fit_view"] += 1
    if cfg.fit_drop:
        for tag, quad in anchors.items():
            # least squares first (cheap); a wrong neighbour inflates it, so a miss is
            # checked again with the robust fit before the tag goes
            for robust in (False, True):
                res = _fit_residual(tag, [quad], anchors, board, cfg.fit_reach, robust)
                if res is None or res[0] <= (cfg.fit_px if robust else 0.5 * cfg.fit_px):
                    break
            else:
                if out.pop(tag, None) is not None:
                    stats["fit_dropped"] += 1
    return out, stats
