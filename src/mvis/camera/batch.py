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
"""Vectorized projection and bearings with the scalar kernels' validity rules.

`project_many(cam, P)` maps camera-frame points (..., 3) to pixels (..., 2) and
`bearings_many(cam, uv)` maps pixels (..., 2) to unit rays (..., 3); invalid rows are
NaN. kb4 runs elementwise copies of `custom_projections.project_kb` / `unproject_kb`
(same fold, on-axis branch and safeguarded Newton), so its bearings stay valid past
90 deg. A zero-distortion radtan is closed-form pinhole. Any other model loops over
the scalar `project` / `unproject` with one rule in both directions: only z > 0
(`unproject` is z-depth), a scalar exception gives NaN, and a bearing must project
back to its pixel within 1e-3 px (a non-converged undistortion is rejected).
Used by the camera-only diverged-pose checks (calibration/pipeline_cam.py).
"""

from __future__ import annotations

import numpy as np

from mvis.calibration.factors.custom_projections import (
    _KB_AXIS_EPS, _KB_NEWTON_ITERS, _kb_fold, _kb_poly,
)
from mvis.camera.camera_model import CameraModel


def _kind(cam: CameraModel) -> str:
    name = cam.distortion_model_name()
    if name == "kb4":
        return "kb4"
    if name == "radtan" and not np.any(cam.distortion()):
        return "pinhole"
    return "generic"


def project_many(cam: CameraModel, P: np.ndarray) -> np.ndarray:
    """Camera-frame points (..., 3) -> pixels (..., 2); NaN rows where invalid."""
    P = np.asarray(P, np.float64)
    shape = P.shape[:-1]
    P = P.reshape(-1, 3)
    kind = _kind(cam)
    if kind == "generic":
        uv = np.full((len(P), 2), np.nan)
        for n in np.flatnonzero(P[:, 2] > 0):
            uv[n] = _try(cam.project, P[n])
        return uv.reshape(*shape, 2)
    fx, fy, cx, cy = cam.intrinsics()
    X, Y, Z = P.T
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "pinhole":
            sx, sy, ok = X / Z, Y / Z, Z > 0
        else:
            ks = tuple(float(k) for k in cam.distortion())
            rho2 = X * X + Y * Y
            r2 = rho2 + Z * Z
            rho = np.sqrt(rho2)
            theta = np.arctan2(rho, Z)
            p, dtd = _kb_poly(theta, ks)
            ok = (r2 >= 1e-20) & (theta < np.pi) & (theta < _kb_fold(ks)) & (dtd > 0)
            on_axis = (Z > 0) & (rho < _KB_AXIS_EPS * np.sqrt(r2))
            a = np.where(on_axis, (1.0 - rho2 / (3.0 * Z * Z)) / Z, theta / rho)
            sx, sy = a * p * X, a * p * Y
    uv = np.stack([fx * sx + cx, fy * sy + cy], -1)
    uv[~ok] = np.nan
    return uv.reshape(*shape, 2)


def _try(fn, *a):
    try:
        return fn(*a)
    except (RuntimeError, ValueError):
        return np.nan


def _kb_theta(rd: np.ndarray, ks: tuple, fold: float):
    """Vectorized `unproject_kb` Newton: theta with theta_d(theta) = rd, and validity."""
    lo = np.zeros_like(rd)
    hi = np.full_like(rd, fold)
    theta = np.minimum(rd, 0.5 * fold)
    active = np.ones(rd.shape, bool)
    for _ in range(_KB_NEWTON_ITERS):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        th, r = theta[idx], rd[idx]
        p, dtd = _kb_poly(th, ks)
        f = th * p - r
        exact = (f == 0.0) & (dtd > 0.0)       # exact root: done, no step
        up = (dtd <= 0.0) | (f > 0.0)
        l, h = np.where(up, lo[idx], th), np.where(up, th, hi[idx])
        bis = th - 0.5 * (l + h)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = f / dtd
        nt = th - step
        step = np.where((dtd <= 0.0) | ~((l < nt) & (nt < h)), bis, step)
        th_new = th - step
        done = np.abs(step) < 1e-15 * np.maximum(1.0, th_new)
        keep = ~exact
        lo[idx] = np.where(keep, l, lo[idx])
        hi[idx] = np.where(keep, h, hi[idx])
        theta[idx] = np.where(keep, th_new, th)
        active[idx] = keep & ~done
    p, dtd = _kb_poly(theta, ks)
    ok = (~active & (theta < fold) & (dtd > 0.0)
          & (np.abs(theta * p - rd) <= 1e-9 * np.maximum(1.0, rd)))
    return theta, ok


def bearings_many(cam: CameraModel, uv: np.ndarray) -> np.ndarray:
    """Pixels (..., 2) -> unit camera-frame rays (..., 3); NaN rows where no ray.
    kb4 rays are valid past 90 deg (up to its fold); pinhole rays always have z > 0;
    generic models go through `unproject`, so only rays with z > 0 that project back to
    the pixel."""
    uv = np.asarray(uv, np.float64)
    shape = uv.shape[:-1]
    uv = uv.reshape(-1, 2)
    kind = _kind(cam)
    if kind == "generic":
        out = np.full((len(uv), 3), np.nan)
        for n, px in enumerate(uv):
            r = np.asarray(_try(cam.unproject, px, 1.0), float)
            if np.all(np.isfinite(r)) and r[2] > 0:
                back = np.asarray(_try(cam.project, r), float)
                if np.all(np.abs(back - px) <= 1e-3):     # NaN fails too
                    out[n] = r / np.linalg.norm(r)
        return out.reshape(*shape, 3)
    fx, fy, cx, cy = cam.intrinsics()
    mx, my = (uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy
    plain = np.stack([mx, my, np.ones_like(mx)], -1)
    plain /= np.linalg.norm(plain, axis=-1, keepdims=True)
    if kind == "pinhole":
        return plain.reshape(*shape, 3)
    ks = tuple(float(k) for k in cam.distortion())
    rd = np.hypot(mx, my)
    out = np.full((len(uv), 3), np.nan)
    axis = rd < 1e-12
    out[axis] = plain[axis]
    off = np.flatnonzero(rd >= 1e-12)          # NaN rd falls out of both sets
    if off.size:
        r = rd[off]
        theta, ok = _kb_theta(r, ks, _kb_fold(ks))
        st = np.sin(theta)
        ray = np.stack([st * mx[off] / r, st * my[off] / r, np.cos(theta)], -1)
        ray[~ok] = np.nan
        out[off] = ray
    return out.reshape(*shape, 3)
