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
"""Vectorised projections of the MVIS camera models (rays (N,3) -> pixels (N,2)).

``project(model, p, X)`` maps camera-frame points X (N,3) to pixels (N,2) with
p = [fx, fy, cx, cy, *distortion] in MVIS order; NaN outside the model's domain. Same
formulas and validity tests as MVIS's per-point models (``mvis.camera``), checked against
them in tests/detection/fisheye_edge/test_geometry.py:

* pinhole-step models (``radtan``, ``equidistant``, ``fov``) divide by z first, so rays at
  or beyond 90 deg off-axis are NaN (the per-point ``project(jac=False)`` mirrors them
  instead, which is never wanted here).
* ``kb4`` uses theta = atan2(r, z), stays valid past 90 deg and is invalid past the first
  fold of theta_d(theta), like MVIS ``project_kb``.
* sphere models (``eucm``, ``double_sphere``, ``omni_radtan``, ``ucm``) follow MVIS's
  custom-projection validity. ``ucm`` [alpha] is evaluated as ``eucm`` [alpha, 1].

The edge views use ``model.FisheyeModel``, which evaluates ``kb4`` and ``equidistant``
through their common theta polynomial (valid past 90 deg) and every other model here.
"""
from __future__ import annotations

import numpy as np

N_DIST = {"radtan": 4, "equidistant": 4, "kb4": 4, "fov": 1,
          "eucm": 2, "double_sphere": 2, "omni_radtan": 5, "ucm": 1}


def kb_fold(ks) -> float:
    """First theta in (0, pi) where d theta_d / d theta = 0 (pi when monotonic), on a fine
    grid; MVIS's kb_domain solves the same root exactly."""
    th = np.linspace(1e-4, np.pi, 20000)
    t2 = th * th
    dtd = 1 + sum((2 * i + 3) * k * t2 ** (i + 1) for i, k in enumerate(ks))
    bad = np.nonzero(dtd <= 0)[0]
    return float(th[bad[0]]) if len(bad) else float(np.pi)


def _radtan(x, y, k1, k2, p1, p2):
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    return (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def project(model: str, p: np.ndarray, X: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    if model == "ucm":                      # [alpha] = eucm [alpha, beta = 1]
        return project("eucm", np.r_[p[:5], 1.0], X)
    X = np.atleast_2d(np.asarray(X, float))
    fx, fy, cx, cy = p[:4]
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    if model == "eucm":
        a, b = p[4], p[5]
        d = np.sqrt(b * (x * x + y * y) + z * z)
        den = a * d + (1 - a) * z
        ok = den > 1e-9
        if a > 0.5:
            w = (1 - a) / a if a <= 1 else 1.0
            ok &= z > -w * d
        den = np.where(ok, den, 1.0)
        mx, my = x / den, y / den
    elif model == "equidistant":            # KB4 on x/z (gtsam Cal3Fisheye): z > 0 only
        ok = z > 1e-8
        zz = np.where(ok, z, 1.0)
        r = np.hypot(x / zz, y / zz)
        th = np.arctan(r)
        t2 = th * th
        thd = th * (1 + sum(k * t2 ** (i + 1) for i, k in enumerate(p[4:8])))
        s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
        mx, my = x / zz * s, y / zz * s
    elif model == "kb4":                    # Kannala-Brandt on theta = atan2(r, z)
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        t2 = th * th
        thd = th * (1 + sum(k * t2 ** (i + 1) for i, k in enumerate(p[4:])))
        s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0 / np.maximum(z, 1e-12))
        mx, my = x * s, y * s
        ok = th < np.pi * 0.95
        ok &= th < kb_fold(p[4:])           # MVIS project_kb: invalid past the first fold
    elif model == "double_sphere":          # [xi, alpha]
        xi, al = p[4], p[5]
        d1 = np.sqrt(x * x + y * y + z * z)
        zs = xi * d1 + z
        w = al * np.sqrt(x * x + y * y + zs * zs) + (1 - al) * zs
        ok = w > 1e-10
        w = np.where(ok, w, 1.0)
        mx, my = x / w, y / w
    elif model == "omni_radtan":            # Mei [xi, k1, k2, p1(, p2)]; legacy 4-coeff fits: p2 = 0
        xi, k1, k2, p1 = p[4:8]
        p2 = p[8] if len(p) > 8 else 0.0
        den = z + xi * np.sqrt(x * x + y * y + z * z)
        ok = den > 1e-10
        den = np.where(ok, den, 1.0)
        mx, my = _radtan(x / den, y / den, k1, k2, p1, p2)
    elif model == "radtan":                 # OpenCV [k1, k2, p1, p2] on x/z: z > 0 only
        ok = z > 1e-8
        zz = np.where(ok, z, 1.0)
        mx, my = _radtan(x / zz, y / zz, *p[4:8])
    elif model == "fov":                    # [omega]; pinhole first, so z > 0 only
        om = p[4]
        ok = z > 1e-8
        zz = np.where(ok, z, 1.0)
        ux, uy = x / zz, y / zz
        ru = np.hypot(ux, uy)
        t = np.tan(om / 2)
        s = np.where(ru > 1e-10, np.arctan(2 * ru * t) / (om * np.maximum(ru, 1e-10)), 2 * t / om)
        mx, my = ux * s, uy * s
    else:
        raise ValueError(f"unsupported camera model {model!r}")
    uv = np.stack([fx * mx + cx, fy * my + cy], 1)
    uv[~ok] = np.nan
    return uv


def radial_angle(model: str, p, u: float, v: float, hi_deg: float = 150.0) -> float:
    """Incidence angle [deg] of the ray that ``p`` maps to pixel (u, v), by bisection along
    that pixel's azimuth (radially monotonic models); NaN if out of range."""
    fx, fy, cx, cy = p[:4]
    phi = np.arctan2((v - cy) / fy, (u - cx) / fx)
    target = np.hypot(u - cx, v - cy)
    lo, hi = 0.0, np.radians(hi_deg)
    if model == "kb4":                      # stay on the first branch: past the fold is NaN
        hi = min(hi, kb_fold(p[4:]) * (1 - 1e-6))

    def rpx(th):
        X = np.array([[np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)]])
        q = project(model, p, X)[0]
        return np.hypot(q[0] - cx, q[1] - cy)
    if not np.isfinite(rpx(hi)) or rpx(hi) < target:
        hi = np.radians(89.9)
        if not np.isfinite(rpx(hi)) or rpx(hi) < target:
            return float("nan")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        r = rpx(mid)
        lo, hi = (mid, hi) if np.isfinite(r) and r < target else (lo, mid)
    return float(np.degrees(0.5 * (lo + hi)))
