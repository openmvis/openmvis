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
"""Vectorized project_many / bearings_many against the scalar camera kernels."""

import numpy as np
import pytest

from mvis.calibration.factors.custom_projections import unproject_kb
from mvis.camera.batch import bearings_many, project_many
from mvis.camera.camera_model import build_camera_model

# Four 640x480 KB4 fisheyes like the D3 headset's (fx fy cx cy k1-k4); their image corners
# lie 90-100 deg off-axis.
D3_CALS = (
    [236.0, 235.6, 321.2, 239.1, 0.030, -0.006, 0.0015, -0.0002],
    [234.8, 234.5, 318.7, 241.3, 0.028, -0.005, 0.0012, -0.0002],
    [237.1, 236.9, 320.4, 238.2, 0.031, -0.007, 0.0017, -0.0003],
    [235.5, 235.2, 319.6, 240.6, 0.029, -0.006, 0.0014, -0.0002],
)

CAL0 = D3_CALS[0]
FOLDING = [236.0, 235.6, 321.2, 239.1, 0.0, 0.0, 0.0, -0.02]


def _points(n=2000, seed=0, theta_max=np.radians(140)):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, theta_max, n)
    az = rng.uniform(0, 2 * np.pi, n)
    r = rng.uniform(0.2, 3.0, n)
    P = r[:, None] * np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)], -1)
    P[:5] = [[0, 0, 1], [1e-12, 0, 2], [0, -1e-11, 0.5], [0, 0, -1], [0, 0, 0]]   # axis, back, origin
    return P


def _scalar_project(cam, P):
    return np.array([cam.project(p) for p in P])


@pytest.mark.parametrize("cal", [CAL0, FOLDING], ids=["d3cam0", "folding"])
def test_kb4_project_matches_scalar(cal):
    cam = build_camera_model("kb4", cal)
    P = _points()
    got, want = project_many(cam, P), _scalar_project(cam, P)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = np.isfinite(want).all(1)
    assert np.abs(got[ok] - want[ok]).max() < 1e-9
    if cal is FOLDING:
        assert (~ok).sum() > 100           # points past the fold are rejected


@pytest.mark.parametrize("cal", [CAL0, FOLDING], ids=["d3cam0", "folding"])
def test_kb4_bearings_match_unproject_kb(cal):
    cam = build_camera_model("kb4", cal)
    rng = np.random.default_rng(1)
    uv = np.column_stack([rng.uniform(-200, 840, 2000), rng.uniform(-200, 680, 2000)])
    uv[:5] = [[-0.5, -0.5], [639.5, -0.5], [-0.5, 479.5], [639.5, 479.5], cal[2:4]]
    got = bearings_many(cam, uv)
    ref = [unproject_kb(p, np.asarray(cal, float)) for p in uv]
    none = np.array([r is None for r in ref])
    assert np.array_equal(np.isnan(got).any(1), none)
    want = np.array([r for r in ref if r is not None])
    assert np.abs(got[~none] - want).max() < 1e-12
    if cal is FOLDING:
        assert none.sum() > 100


def test_kb4_round_trip():
    cam = build_camera_model("kb4", CAL0)
    rng = np.random.default_rng(2)
    uv = np.column_stack([rng.uniform(-0.5, 639.5, 2000), rng.uniform(-0.5, 479.5, 2000)])
    back = project_many(cam, bearings_many(cam, uv))
    assert np.abs(back - uv).max() < 1e-8


def test_pinhole_and_generic_fallback():
    pin = build_camera_model("radtan", [300.0, 310.0, 160.0, 120.0, 0, 0, 0, 0])
    P = _points(500, theta_max=np.radians(80))
    want = _scalar_project(pin, P)
    got = project_many(pin, P)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = np.isfinite(want).all(1)
    assert np.abs(got[ok] - want[ok]).max() < 1e-9
    ds = build_camera_model("double_sphere", [200.0, 200.0, 320.0, 240.0, -0.2, 0.6])
    got, want = project_many(ds, P), _scalar_project(ds, P)
    want[P[:, 2] <= 0] = np.nan            # generic rule: z > 0 only, like bearings_many
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.abs(got[ok] - want[ok]).max() < 1e-12
    uv = got[np.isfinite(got).all(1)][:50]
    rays = bearings_many(ds, uv)
    ref = np.array([ds.unproject(p, 1.0) for p in uv])
    assert np.abs(rays - ref / np.linalg.norm(ref, axis=1, keepdims=True)).max() < 1e-12


def test_generic_rules_are_symmetric():
    # the scalar ds / eucm kernels map points behind the camera near the principal point
    for name, cal in (("double_sphere", [200.0, 200.0, 320.0, 240.0, -0.2, 0.6]),
                      ("eucm", [150.0, 150.0, 320.0, 240.0, 0.6, 1.1])):
        cam = build_camera_model(name, cal)
        assert np.isfinite(cam.project(np.array([0.01, 0.0, -1.0]))).all()
        assert np.isnan(project_many(cam, [[0.01, 0, -1], [1, 0, 0], [0, 0, -1]])).all()
        rng = np.random.default_rng(1)
        uv = np.stack([rng.uniform(-0.5, 639.5, 300), rng.uniform(-0.5, 479.5, 300)], -1)
        rays = bearings_many(cam, uv)
        ok = np.isfinite(rays).all(1)
        assert ok.any() and np.all(rays[ok, 2] > 0)
        assert np.abs(project_many(cam, rays[ok]) - uv[ok]).max() < 1e-9
        back = project_many(cam, _points(500))
        fin = np.isfinite(back).all(1)
        assert np.isfinite(bearings_many(cam, back[fin])).all()
    # distorted radtan: the scalar undistortion raises off its domain -> NaN rows
    rt = build_camera_model("radtan", [300.0, 300.0, 320.0, 240.0, -0.3, 0.08, 0, 0])
    with pytest.raises(RuntimeError):
        rt.unproject(np.array([0.0, 0.0]), 1.0)
    uv = np.array([[0.0, 0.0], [320.0, 240.0], [400.0, 300.0]])
    rays = bearings_many(rt, uv)
    assert np.isnan(rays[0]).all() and np.isfinite(rays[1:]).all()
    assert np.abs(project_many(rt, rays[1:]) - uv[1:]).max() < 1e-3


def test_rig_corners_have_rays_past_90deg():
    w, h = 640, 480
    for i, cal in enumerate(D3_CALS):
        cam = build_camera_model("kb4", np.array(cal, float))
        uv = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]])
        ray = bearings_many(cam, uv)
        assert np.isfinite(ray).all(), i
        theta = np.degrees(np.arccos(ray[:, 2]))
        assert np.all((theta >= 90) & (theta <= 100)), (i, theta)
