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
"""Synthetic AprilGrid scenes in equidistant fisheye images (any size), with ground truth,
for the edge-view tests. Pure numpy/cv2/aprilgrid."""
import math

import cv2
import numpy as np

TAG_PX, CELLS = 60, 10             # texture px per tag, cells per tag side (2-bit border)
ROWS = COLS = 6
SPACING = 0.3


def board_texture():
    import aprilgrid
    fam = aprilgrid.detector.TAG_FAMILY_DICT["t36h11"]
    cell = TAG_PX // CELLS
    step = int(TAG_PX * (1 + SPACING))
    margin = TAG_PX
    size = 2 * margin + (COLS - 1) * step + TAG_PX
    tex = np.full((size, size), 235, np.uint8)
    corners = {}
    for r in range(ROWS):
        for c in range(COLS):
            tid = r * COLS + c
            bits = fam.tag_bit_list[tid].reshape(6, 6)
            tag = np.zeros((CELLS, CELLS), np.uint8) + 20
            tag[2:8, 2:8] = np.where(bits, 235, 20)
            y0, x0 = margin + r * step, margin + c * step
            tex[y0:y0 + TAG_PX, x0:x0 + TAG_PX] = np.kron(tag, np.ones((cell, cell), np.uint8))
            corners[tid] = np.array([[x0, y0], [x0 + TAG_PX, y0], [x0 + TAG_PX, y0 + TAG_PX],
                                     [x0, y0 + TAG_PX]], float)
    return tex, corners


def render(f, cx, cy, W, H, R, t, tex, m_per_px, ss=2):
    """Equidistant (r = f theta) fisheye image of the textured plane: plane origin t, axes
    R[:,0] (texture x) and R[:,1] (texture y), supersampled ss x ss."""
    Ws, Hs = W * ss, H * ss
    u, v = np.meshgrid((np.arange(Ws) + 0.5) / ss - 0.5, (np.arange(Hs) + 0.5) / ss - 0.5)
    mx, my = (u - cx) / f, (v - cy) / f
    th = np.hypot(mx, my)
    ph = np.arctan2(my, mx)
    ray = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    n = R[:, 2]
    den = ray @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (t @ n) / den
    P = ray * s[..., None] - t
    tx = (P @ R[:, 0]) / m_per_px - 0.5
    ty = (P @ R[:, 1]) / m_per_px - 0.5
    bad = ~(s > 0) | (th > math.radians(110))
    tx[bad] = -1e6
    ty[bad] = -1e6
    img = cv2.remap(tex, tx.astype(np.float32), ty.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=90)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def project_eq(f, cx, cy, X):
    th = np.arctan2(np.hypot(X[:, 0], X[:, 1]), X[:, 2])
    ph = np.arctan2(X[:, 1], X[:, 0])
    return np.stack([cx + f * th * np.cos(ph), cy + f * th * np.sin(ph)], 1)


def lens(W, H):
    """(f, cx, cy) of the 200-deg equidistant lens used by `scene` (image fills min(W, H))."""
    return min(W, H) / 2 / math.radians(100), (W - 1) / 2, (H - 1) / 2


def scene(W, H, theta_c, az, tilt_deg, dist):
    """Board centre theta_c off-axis at azimuth az, distance dist, turned tilt_deg away from
    facing the camera about its vertical axis. Returns (image, {tag: (4,2) truth}, f, cx, cy)."""
    tex, corners = board_texture()
    side = 0.40                                         # board texture width [m]
    m_per_px = side / tex.shape[1]
    tc, a = math.radians(theta_c), math.radians(az)
    d = np.array([math.sin(tc) * math.cos(a), math.sin(tc) * math.sin(a), math.cos(tc)])
    z = d
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    tl = math.radians(tilt_deg)
    x, z = math.cos(tl) * x + math.sin(tl) * z, -math.sin(tl) * x + math.cos(tl) * z
    R = np.stack([x, y, z], 1)
    t = d * dist - R[:, 0] * side / 2 - R[:, 1] * side / 2
    f, cx, cy = lens(W, H)
    img = render(f, cx, cy, W, H, R, t, tex, m_per_px)
    gt = {tid: project_eq(f, cx, cy, t + (c * m_per_px) @ np.stack([R[:, 0], R[:, 1]]))
          for tid, c in corners.items()}
    return img, gt, f, cx, cy


def edge_block(W, H, **extra):
    """An edge_views block for the synthetic lens (explicit model, outer limit at its
    100 deg half FOV)."""
    f, cx, cy = lens(W, H)
    blk = {"enabled": True,
           "defaults": {"model": {"type": "kb4", "params": [f, f, cx, cy, 0, 0, 0, 0]},
                        "views": {"theta_max_deg": 100.0}}}
    blk.update(extra)
    return blk


def corner_errors(found, gt):
    e = []
    for tid, c in found.items():
        if tid in gt:
            d = np.linalg.norm(np.asarray(c)[:, None, :] - gt[tid][None], axis=2).min(1)
            e.extend(d.tolist())
    return np.array(e)
