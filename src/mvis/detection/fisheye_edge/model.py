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
"""Fisheye camera model for edge views: vectorised project / unproject and the valid range.

``kb4`` and ``equidistant`` (one theta polynomial; MVIS's equidistant is the same KB4
polynomial evaluated through x/z) use theta = arccos(z/|X|), so rays past 90 deg stay valid
and the maps are bit-identical to the L2 Pro reference detector. Every other MVIS model
goes through `projection.project`.
"""
from __future__ import annotations

import math

import numpy as np

from mvis.detection.fisheye_edge import projection

KB_TYPES = ("kb4", "equidistant")
PINHOLE_STEP = ("radtan", "fov")       # no rays at or past 90 deg
SUPPORTED = KB_TYPES + ("ucm", "eucm", "double_sphere", "omni_radtan") + PINHOLE_STEP


class FisheyeModel:
    """type, params = [fx, fy, cx, cy, *dist] (MVIS order)."""

    def __init__(self, type: str, params):
        t = str(type).lower()
        if t not in SUPPORTED:
            raise ValueError(f"unsupported model {type!r}; supported: {', '.join(SUPPORTED)}")
        params = [float(p) for p in params]
        if t == "omni_radtan" and len(params) == 8:         # legacy [xi, k1, k2, p1]: p2 = 0
            params.append(0.0)
        self.type = t
        self.params = tuple(params)
        n = projection.N_DIST["kb4" if t in KB_TYPES else t]
        if len(self.params) != 4 + n:
            raise ValueError(f"{t}: expected {4 + n} params, got {len(self.params)}")

    fx = property(lambda s: s.params[0])
    fy = property(lambda s: s.params[1])
    cx = property(lambda s: s.params[2])
    cy = property(lambda s: s.params[3])

    def to_dict(self) -> dict:
        return {"type": self.type, "params": list(self.params)}

    def __repr__(self):
        return f"FisheyeModel({self.type}, {[round(p, 6) for p in self.params]})"

    # --- projection -------------------------------------------------------------------
    def _raw(self, X: np.ndarray) -> np.ndarray:
        """(...,3) rays -> (...,2) pixels, NaN outside the model domain."""
        X = np.asarray(X, float)
        if self.type in KB_TYPES:
            fx, fy, cx, cy, k1, k2, k3, k4 = self.params
            n = np.linalg.norm(X, axis=-1)
            th = np.arccos(np.clip(X[..., 2] / n, -1.0, 1.0))
            phi = np.arctan2(X[..., 1], X[..., 0])
            t2 = th * th
            r = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            r = np.where(th < self.theta_hi(), r, np.nan)      # past the fold: not a valid ray
            return np.stack([cx + fx * r * np.cos(phi), cy + fy * r * np.sin(phi)], -1)
        shp = X.shape[:-1]
        return projection.project(self.type, np.array(self.params), X.reshape(-1, 3)).reshape(*shp, 2)

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(...,3) rays -> (...,2) pixels and a validity mask (inside the model domain)."""
        uv = self._raw(X)
        return uv, np.isfinite(uv).all(-1)

    # --- inverse ----------------------------------------------------------------------
    def theta_hi(self) -> float:
        if self.type in KB_TYPES:
            if getattr(self, "_kb_hi", None) is None:
                self._kb_hi = projection.kb_fold(self.params[4:]) * (1 - 1e-6)
            return self._kb_hi
        if self.type in PINHOLE_STEP:
            return math.pi / 2 * (1 - 1e-9)
        return self._valid_theta_limit()

    def _valid_theta_limit(self) -> float:
        """Largest theta [rad] with a finite, still-increasing image radius along +u.

        ucm / eucm / double_sphere / omni models stop being valid well before pi (eucm with
        alpha 0.695, beta 0.885 ends near 112 deg), so a fixed pi would put rings past the lens."""
        cached = getattr(self, "_theta_lim", None)
        if cached is not None:
            return cached
        th = np.linspace(1e-4, math.pi * 0.999, 2000)
        q = self._raw(self._ray(th, np.zeros_like(th)))
        r = q[:, 0] - self.cx
        good = np.isfinite(r)
        with np.errstate(invalid="ignore"):
            good[1:] &= np.diff(np.where(good, r, -np.inf)) > 0
        bad = np.nonzero(~good)[0]
        if not len(bad):
            lim = float(th[-1])
        elif bad[0] == 0:
            lim = float(th[0])
        else:                                   # refine between the last good and first bad
            lo, hi = float(th[bad[0] - 1]), float(th[bad[0]])
            r_lo = float(r[bad[0] - 1])
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                rm = self._raw(self._ray(np.array([mid]), np.array([0.0])))[0, 0] - self.cx
                if np.isfinite(rm) and rm > r_lo:
                    lo, r_lo = mid, float(rm)
                else:
                    hi = mid
            lim = lo * (1 - 1e-6)
        object.__setattr__(self, "_theta_lim", lim)
        return lim

    @staticmethod
    def _ray(th, ph):
        s = np.sin(th)
        return np.stack([s * np.cos(ph), s * np.sin(ph), np.cos(th)], -1)

    def unproject(self, uv: np.ndarray, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
        """(N,2) pixels -> (N,3) unit rays and a mask (solution found, residual < 1e-3 px).

        Bisection on theta along the pixel's normalised azimuth (radially monotonic models),
        then two Gauss-Newton steps on (theta, phi) for non-radial terms (radtan p1/p2)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        fx, fy, cx, cy = self.params[:4]
        mx, my = (uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy
        ph = np.arctan2(my, mx)
        target = np.hypot(mx, my)
        lo = np.zeros(len(uv))
        hi = np.full(len(uv), self.theta_hi())

        def rho(th):
            q = self._raw(self._ray(th, ph))
            r = np.hypot((q[:, 0] - cx) / fx, (q[:, 1] - cy) / fy)
            return np.where(np.isfinite(r), r, np.inf)

        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            below = rho(mid) < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        th = 0.5 * (lo + hi)
        h = 1e-7
        for _ in range(2):
            q = self._raw(self._ray(th, ph))
            e = q - uv
            jt = (self._raw(self._ray(th + h, ph)) - q) / h
            jp = (self._raw(self._ray(th, ph + h)) - q) / h
            J = np.stack([jt, jp], -1)                       # (N,2,2)
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            ok = np.isfinite(det) & (np.abs(det) > 1e-12) & np.isfinite(e).all(1)
            d = np.where(ok, det, 1.0)
            dth = (J[:, 1, 1] * e[:, 0] - J[:, 0, 1] * e[:, 1]) / d
            dph = (-J[:, 1, 0] * e[:, 0] + J[:, 0, 0] * e[:, 1]) / d
            th = np.where(ok, th - dth, th)
            ph = np.where(ok, ph - dph, ph)
        q = self._raw(self._ray(th, ph))
        res = np.hypot(*(q - uv).T)
        ok = np.isfinite(res) & (res < 1e-3)
        rays = self._ray(th, ph)
        rays[~ok] = np.nan
        return rays, ok

    def theta_deg(self, uv: np.ndarray) -> np.ndarray:
        """Incidence angle [deg] of pixels (N,2); NaN where unprojection fails."""
        rays, _ = self.unproject(uv)
        return np.degrees(np.arccos(np.clip(rays[:, 2], -1.0, 1.0)))

    def radius_at(self, theta: float) -> float:
        """Distance [px, along +u] of the image of a ray theta [rad] off-axis."""
        q = self._raw(self._ray(np.array([theta]), np.array([0.0])))[0]
        return float(q[0] - self.cx)

    def theta_at_radius(self, r_px: float) -> float:
        """Off-axis angle [rad] of the pixel r_px to the right of the principal point."""
        rays, ok = self.unproject(np.array([[self.cx + r_px, self.cy]]))
        if not ok[0]:
            return float(self.theta_hi())
        return float(math.acos(max(-1.0, min(1.0, rays[0, 2]))))

    def local_scale(self, theta: float, h: float = 1e-5) -> tuple[float, float]:
        """(radial, tangential) px per rad at theta along +u."""
        rad = (self.radius_at(theta + h) - self.radius_at(theta - h)) / (2 * h)
        tan = self.radius_at(theta) / math.sin(theta) if theta > 1e-6 else rad
        return rad, tan

    def px_per_rad(self, theta: float = 0.0) -> float:
        return self.local_scale(max(theta, 1e-4))[0]
