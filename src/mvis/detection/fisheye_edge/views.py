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
"""Virtual pinhole views at the fisheye rim: layout, remap tables (cached), rendering.

A view is a pinhole camera rotated `theta` off the optical axis at azimuth `az`; its y axis
stays in the radial plane. Full maps are built in float32 (bit-identical to the L2 Pro
reference detector), stored fixed point and rendered with cubic interpolation; gate maps go
straight from the fisheye to the gate size (linear), so the cheap "is there a tag?" check
never renders the full view. Maps are cached as .npy in `map_cache_dir` and opened with
mmap, so pool workers share them through the page cache and skip the build.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import asdict, dataclass

import numpy as np


def rot_towards(theta_deg: float, azimuth_deg: float) -> np.ndarray:
    """Rotation R (view -> camera) whose z axis points theta off the optical axis at azimuth."""
    th, az = math.radians(theta_deg), math.radians(azimuth_deg)
    z = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), math.cos(th)])
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


@dataclass(frozen=True)
class ViewSpec:
    theta: float      # deg off-axis
    az: float         # deg
    f: float          # pinhole focal [px]
    size: int         # square view [px]
    gate_size: int    # square gate view [px]


class View:
    """One view: spec, rotation and (after load_maps) its full and gate remap tables."""

    def __init__(self, spec: ViewSpec):
        self.spec = spec
        self.R = rot_towards(spec.theta, spec.az)
        self.f = spec.f
        self.size = spec.size
        self.m1 = self.m2 = self.g1 = self.g2 = None   # full / gate maps, CV_16SC2 + uint16

    @property
    def c(self) -> float:
        return (self.size - 1) / 2.0

    def rays(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - self.c) / self.f, (uv[..., 1] - self.c) / self.f,
                      np.ones(uv.shape[:-1])], -1)
        return d @ self.R.T

    def contains(self, rays: np.ndarray, margin: float) -> np.ndarray:
        """Which camera rays (N,3) fall in this view's FOV widened by margin*size per side."""
        p = rays @ self.R
        z = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = p[:, 0] / z * self.f + self.c
            w = p[:, 1] / z * self.f + self.c
        lo, hi = -margin * self.size, (1 + margin) * self.size
        return (z > 0) & (u > lo) & (u < hi) & (w > lo) & (w < hi)


# --- layout ---------------------------------------------------------------------------
def _per_ring(v, n: int, name: str) -> list:
    if isinstance(v, (list, tuple)):
        if len(v) != n:
            raise ValueError(f"views.{name}: {len(v)} values for {n} rings")
        return list(v)
    return [v] * n


def rings_auto(theta_max: float, start: float, step: float, margin: float,
               order: str = "outside_in") -> list[float]:
    """Rings between `start` and theta_max - margin, `step` apart; one ring at `start` when
    the rim is closer than that; none if theta_max < start. outside_in: the last ring sits at
    theta_max - margin and the others step inwards, so every ring moves with theta_max.
    inside_out: the first ring sits at `start` and the others step outwards, so a change of
    theta_max only adds or drops the outermost ring."""
    if order not in ("outside_in", "inside_out"):
        raise ValueError(f"views.ring_order: {order!r}, expected outside_in | inside_out")
    if theta_max < start:
        return []
    last = theta_max - margin
    if last < start:
        return [float(start)]
    out = []
    if order == "inside_out":
        k = 0
        while start + k * step <= last + 1e-9:
            out.append(round(start + k * step, 3))
            k += 1
        return out
    t = last
    while t >= start - 1e-9:
        out.append(round(t, 3))
        t -= step
    return sorted(out)


def layout(model, vc: dict, theta_max: float) -> list[ViewSpec]:
    """ViewSpecs from a resolved `views:` block (see config.DEFAULTS) for one camera."""
    fov = float(vc["fov_deg"])
    rings = vc["rings_deg"]
    if rings in (None, "auto"):
        rings = rings_auto(theta_max, float(vc["ring_start_deg"]),
                           float(vc["ring_step_frac"]) * fov, float(vc["edge_margin_frac"]) * fov,
                           str(vc.get("ring_order", "outside_in")))
    rings = [float(r) for r in rings]
    lim = math.degrees(model.theta_hi())
    if any(r >= lim for r in rings):
        raise ValueError(f"views.rings_deg {rings}: past the {model.type} model's valid limit "
                         f"{lim:.1f} deg")
    n = len(rings)
    n_az = _per_ring(vc["n_az"], n, "n_az")
    offs = _per_ring(vc["az_offset_deg"], n, "az_offset_deg")
    focal = _per_ring(vc["focal"], n, "focal")
    size = _per_ring(vc["size"], n, "size")
    gate = _per_ring(vc.get("gate_size"), n, "gate_size")
    tan_h = math.tan(math.radians(fov / 2))
    specs = []
    for k, th in enumerate(rings):
        na = n_az[k]
        if na in (None, "auto"):
            na = max(1, math.ceil(360.0 * math.sin(math.radians(th)) / (0.65 * fov)))
        na = int(na)
        off = offs[k]
        if off in (None, "auto"):
            off = (180.0 / na) if k % 2 == 1 else 0.0
        off = float(off)
        f, s = focal[k], size[k]
        if f in (None, "auto"):
            rad, tan = model.local_scale(math.radians(th))
            f = math.sqrt(abs(rad * tan))
        if f == "fov":
            if s in (None, "auto"):
                raise ValueError("views.focal: fov needs an explicit views.size")
            s = int(s)
            f = (s / 2.0) / math.tan(math.radians(fov / 2))
        f = float(f)
        if s in (None, "auto"):
            s = 2 * int(round(f * tan_h))
        s = int(s)
        g = gate[k]
        if g in (None, "auto"):
            g = min(s, max(int(round(float(vc["gate_frac"]) * s)), int(vc.get("gate_min_px", 0) or 0)))
        specs.append([ViewSpec(th, 360.0 * i / na + off, f, s, int(g)) for i in range(na)])
    return [v for ring in specs for v in ring]


# --- maps -----------------------------------------------------------------------------
def _grid_rays(R: np.ndarray, f: float, size: int) -> np.ndarray:
    """Rays of every pixel of a (size x size) view (the reference detector's exact formula)."""
    g = np.arange(size, dtype=float)
    uu, vv = np.meshgrid(g, g)
    uv = np.stack([uu, vv], -1)
    c = (size - 1) / 2.0
    d = np.stack([(uv[..., 0] - c) / f, (uv[..., 1] - c) / f, np.ones(uv.shape[:-1])], -1)
    return d @ R.T


def _float_maps(model, R, f, size):
    uv, ok = model.project(_grid_rays(R, f, size))
    mx, my = uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)
    mx[~ok] = -1
    my[~ok] = -1
    return mx, my


def full_float_maps(model, spec: ViewSpec):
    """Full-size float32 maps of one view."""
    return _float_maps(model, rot_towards(spec.theta, spec.az), spec.f, spec.size)


def view_maps(model, spec: ViewSpec):
    """(full map1 int16x2, full map2 uint16, gate map1, gate map2) for one view.
    Both are fixed point (CV_16SC2): cv2.remap quantises float maps to the same table
    internally (INTER_TAB_SIZE), so cubic renders are bit-identical to float maps, at 6 B/px
    instead of 8."""
    import cv2
    R = rot_towards(spec.theta, spec.az)
    mx, my = _float_maps(model, R, spec.f, spec.size)
    m1, m2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
    del mx, my
    gx, gy = _float_maps(model, R, spec.f * spec.gate_size / spec.size, spec.gate_size)
    g1, g2 = cv2.convertMaps(gx, gy, cv2.CV_16SC2)
    return m1, m2, g1, g2


def maps_key(model, specs) -> str:
    doc = {"model": model.to_dict(), "views": [asdict(s) for s in specs], "v": 3}   # 3: kb4 fold masked
    return hashlib.sha1(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


_NAMES = ("m1", "m2", "g1", "g2")


def map_dir(cache_dir: str, model, specs) -> str:
    return os.path.join(os.path.expanduser(cache_dir), maps_key(model, specs))


def ensure_maps(model, specs, cache_dir: str, log=None) -> str:
    """Build missing maps into <cache_dir>/<key>/ (atomic per file); return that folder."""
    d = map_dir(cache_dir, model, specs)
    os.makedirs(d, exist_ok=True)
    for i, s in enumerate(specs):
        paths = [os.path.join(d, f"v{i:02d}_{n}.npy") for n in _NAMES]
        if all(os.path.exists(p) for p in paths):
            continue
        for p, a in zip(paths, view_maps(model, s)):
            tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp.npy"   # unique per writer
            np.save(tmp, a)
            os.replace(tmp, p)
    if log:
        log(f"maps ready: {d}")
    return d


def load_views(model, specs, cache_dir: str | None) -> list[View]:
    """Views with maps: mmap'd from the cache (built first if missing) or built in memory."""
    views = [View(s) for s in specs]
    if cache_dir is None:
        for v in views:
            v.m1, v.m2, v.g1, v.g2 = view_maps(model, v.spec)
        return views
    d = ensure_maps(model, specs, cache_dir)
    for i, v in enumerate(views):
        arrs = [np.load(os.path.join(d, f"v{i:02d}_{n}.npy"), mmap_mode="r") for n in _NAMES]
        v.m1, v.m2, v.g1, v.g2 = arrs
    return views


def map_bytes(specs) -> int:
    return sum(s.size ** 2 * 6 + s.gate_size ** 2 * 6 for s in specs)


# --- rendering ------------------------------------------------------------------------
def render_full(view: View, gray: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.remap(gray, view.m1, view.m2, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def render_gate(view: View, gray: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.remap(gray, view.g1, view.g2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def to_fisheye(model, view: View, uv_view: np.ndarray):
    return model.project(view.rays(uv_view))
