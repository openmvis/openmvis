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
"""Vectorised projection = MVIS's camera models; FisheyeModel round trips for every MVIS
fisheye model; the l2pro preset reproduces the L2 Pro reference views; map cache."""
import json
from pathlib import Path

import numpy as np
import pytest

from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge import projection
from mvis.detection.fisheye_edge import views as V
from mvis.detection.fisheye_edge.model import FisheyeModel

W, H = 1280, 1024
MODELS = {
    "kb4": [400.0, 401.0, 640.0, 512.0, -0.02, 0.003, -0.001, 0.0002],
    "equidistant": [400.0, 401.0, 640.0, 512.0, -0.02, 0.003, -0.001, 0.0002],
    "ucm": [600.0, 601.0, 640.0, 512.0, 0.6],
    "eucm": [500.0, 501.0, 640.0, 512.0, 0.6, 1.1],
    "double_sphere": [350.0, 351.0, 640.0, 512.0, -0.2, 0.6],
    "omni_radtan": [700.0, 701.0, 640.0, 512.0, 0.9, -0.1, 0.02, 0.0005, -0.0003],
    "radtan": [500.0, 501.0, 640.0, 512.0, -0.1, 0.01, 0.0005, -0.0003],
    "fov": [400.0, 401.0, 640.0, 512.0, 0.9],
}
MAX_TH = {"radtan": 55.0, "fov": 75.0}
VIEWS = Path(__file__).resolve().parents[2] / "data" / "fisheye_edge" / "l2pro_views.json"


def _rays(max_deg, n=200):
    rng = np.random.default_rng(1)
    th = np.radians(rng.uniform(0, max_deg, n))
    ph = rng.uniform(-np.pi, np.pi, n)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)


@pytest.mark.parametrize("name", list(MODELS))
def test_vectorised_projection_matches_mvis_models(name):
    from mvis.camera import create_camera_model
    p = MODELS[name]
    cam = create_camera_model(name, *p[:4], np.array(p[4:]))
    X = _rays(MAX_TH.get(name, 60.0), 60)
    ref = np.array([cam.project(x) for x in X], float).reshape(-1, 2)
    assert np.allclose(projection.project(name, np.array(p), X), ref, atol=1e-6)
    if name not in ("equidistant",):                   # FisheyeModel: equidistant via theta
        assert np.allclose(FisheyeModel(name, p).project(X)[0], ref, atol=1e-6)


@pytest.mark.parametrize("name", list(MODELS))
def test_project_unproject_round_trip(name):
    m = FisheyeModel(name, MODELS[name])
    X = _rays(MAX_TH.get(name, 95.0))
    uv, ok = m.project(X)
    assert ok.all()
    rays, ok2 = m.unproject(uv)
    assert ok2.all()
    back, _ = m.project(rays)
    assert np.abs(back - uv).max() < 1e-6
    assert np.abs(rays - X / np.linalg.norm(X, axis=1, keepdims=True)).max() < 1e-6


@pytest.mark.parametrize("name", [n for n in MODELS if n != "equidistant"])
def test_unproject_theta_matches_radial_angle(name):
    m = FisheyeModel(name, MODELS[name])
    uv, _ = m.project(_rays(MAX_TH.get(name, 85.0), 12))
    th = m.theta_deg(uv)
    ref = [projection.radial_angle(name, np.array(MODELS[name]), u, v) for u, v in uv]
    if name in ("radtan", "omni_radtan"):
        # radial_angle bisects along the pixel azimuth, which tangential terms bend
        sel = np.hypot(uv[:, 0] - 640, uv[:, 1] - 512) < 200
        th, ref = th[sel], np.array(ref)[sel]
    assert np.nanmax(np.abs(th - np.array(ref))) < 0.01


def test_legacy_omni_radtan_params_padded():
    assert FisheyeModel("omni_radtan", [700, 701, 640, 512, 0.9, -0.1, 0.02, 0.0005]).params[-1] == 0.0
    with pytest.raises(ValueError):
        FisheyeModel("kb4", [1, 2, 3])
    with pytest.raises(ValueError):
        FisheyeModel("kb8", [1] * 12)


def test_domain_mask_and_local_scale():
    m = FisheyeModel("eucm", [350, 350, 736, 720, 0.695, 0.885])
    th = np.radians([60.0, 100.0, 150.0])
    _, ok = m.project(np.stack([np.sin(th), 0 * th, np.cos(th)], -1))
    assert ok.tolist() == [True, True, False]                # eucm stops near 112 deg
    m = FisheyeModel("kb4", [300, 300, 640, 512, 0, 0, 0, 0])
    rad, tan = m.local_scale(np.radians(80))
    assert abs(rad - 300) < 1e-3 and abs(tan - 300 * np.radians(80) / np.sin(np.radians(80))) < 1e-3
    assert abs(m.px_per_rad() - 300) < 1e-3


def test_l2pro_views_match_reference():
    """Rotation, focal, size and full-map samples of the 16 l2pro views equal the reference
    detector's (recorded from l2_calib/edge_views.make_views)."""
    ref = json.loads(VIEWS.read_text(encoding="utf-8"))
    cam = C.resolve(C.load({"enabled": True, "preset": "l2pro"}), 0, 4000, 3000)
    assert cam.lits == (2000.0, 1000.0) and cam.native_max_scale == 1.0
    assert cam.choose.confirm_px == 1.5 and cam.choose.centre_px == 300.0
    assert list(cam.model.params) == ref["params"]
    assert len(cam.views) == len(ref["views"]) == 16
    for spec, r in zip(cam.views, ref["views"]):
        assert spec.f == r["f"] and spec.size == r["size"] == 1400 and spec.gate_size == 700
        assert np.allclose(V.rot_towards(spec.theta, spec.az), r["R"], atol=1e-14, rtol=0)
        mx, my = V.full_float_maps(cam.model, spec)
        got = np.array([[float(mx[y, x]), float(my[y, x])] for x, y in ref["positions"]])
        want = np.array(r["map_samples"])
        masked = (want == -1).all(1)                    # the reference masked r > 1550 px
        assert np.allclose(got[~masked], want[~masked], atol=1e-3, rtol=0)
        p = cam.model.params
        assert (np.hypot(got[masked, 0] - p[2], got[masked, 1] - p[3]) > ref["radius"]).all()


def test_fixed_point_full_maps_render_like_float_maps():
    """CV_16SC2 full maps render exactly what float32 maps render (cubic)."""
    import cv2
    cfg = C.load({"enabled": True, "preset": "l2pro",
                  "defaults": {"views": {"rings_deg": [85], "n_az": 3, "az_offset_deg": 0,
                                         "size": 300, "gate_size": 150}}})
    cam = C.resolve(cfg, 0, 4000, 3000)
    views = V.load_views(cam.model, list(cam.views), None)
    rng = np.random.default_rng(1)
    g = (rng.random((3000, 4000)) * 255).astype(np.uint8)
    for v in views:
        mx, my = V.full_float_maps(cam.model, v.spec)
        ref = cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        assert np.array_equal(ref, V.render_full(v, g))


def test_map_cache_round_trip(tmp_path):
    cfg = C.load({"enabled": True, "preset": "l2pro",
                  "defaults": {"views": {"rings_deg": [85], "n_az": 2, "az_offset_deg": 0,
                                         "size": 200, "gate_size": 100}}})
    cam = C.resolve(cfg, 0, 4000, 3000)
    mem = V.load_views(cam.model, list(cam.views), None)
    disk = V.load_views(cam.model, list(cam.views), str(tmp_path))
    again = V.load_views(cam.model, list(cam.views), str(tmp_path))       # cache hit, mmap
    for a, b, c in zip(mem, disk, again):
        for k in ("m1", "m2", "g1", "g2"):
            assert np.array_equal(getattr(a, k), getattr(b, k))
            assert np.array_equal(getattr(a, k), getattr(c, k))
    assert isinstance(again[0].m1, np.memmap)
    g = (np.random.default_rng(0).random((3000, 4000)) * 255).astype(np.uint8)
    assert np.array_equal(V.render_full(mem[0], g), V.render_full(again[0], g))
    assert V.render_gate(again[0], g).shape == (100, 100)


def test_kb4_rays_past_the_fold_are_invalid():
    m = FisheyeModel("kb4", [600, 600, 1000, 750, 0, -0.05, 0, 0])      # folds near 81 deg
    th = np.radians([60.0, 80.0, 85.0, 100.0])
    rays = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], -1)
    _, ok = m.project(rays)
    assert ok.tolist() == [True, True, False, False]
