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
"""edge_views config: defaults, the l2pro preset, per-camera keys, auto rules (LITs, rings,
view focal, gate), the outer limit theta_max, and the cache-key signature."""
import math

import numpy as np
import pytest

from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.views import rings_auto

L2_INIT = {"type": "kb4", "params": [962.0, 961.55, 1993.45, 1511.38, -0.0285, -0.0008, -0.0021, 0.0004]}


def _eq(fov_deg, W, H, r=None):
    """Zero-distortion equidistant model whose lens (radius r [px]) spans fov_deg."""
    r = r or min(W, H) / 2
    f = r / math.radians(fov_deg / 2)
    return {"type": "kb4", "params": [f, f, W / 2, H / 2, 0, 0, 0, 0]}, r


def test_off_by_default():
    cfg = C.load(None)
    assert cfg["enabled"] is False and not C.any_enabled(cfg, 2)
    assert C.load({"preset": "l2pro"})["enabled"] is False          # a preset alone does not turn it on
    assert C.any_enabled(C.load({"enabled": True}), 1)


def test_preset_merge_and_override():
    cfg = C.load({"enabled": True, "preset": "l2pro", "defaults": {"views": {"n_az": 6}}})
    assert cfg["defaults"]["views"]["rings_deg"] == [65, 85]         # from the preset
    assert cfg["defaults"]["views"]["n_az"] == 6                     # user wins
    assert cfg["defaults"]["choose"]["edge_deg"] == 55.0             # from DEFAULTS
    assert cfg["runtime"]["start_method"] == "spawn"
    with pytest.raises(ValueError):
        C.load({"preset": "no_such_preset"})


def test_preset_from_yaml_file(tmp_path):
    p = tmp_path / "rig.yaml"
    p.write_text("edge_views:\n  defaults:\n    views: {rings_deg: [70]}\n")
    assert C.load({"preset": str(p)})["defaults"]["views"]["rings_deg"] == [70]


def test_unknown_keys():
    blk = {"enabled": True, "defualts": {}, "runtime": {"workers": 4},
           "defaults": {"views": {"ring_deg": [60]}}, "cameras": {1: {"choose": {"edge": 1}}}}
    assert set(C.unknown_keys(blk)) == {"defualts", "runtime.workers", "defaults.views.ring_deg",
                                        "cameras.1.choose.edge"}
    assert C.unknown_keys({"enabled": True, "preset": "l2pro",
                           "defaults": {"model": {"source": "init"}}}) == []


def test_camera_keys_by_index_or_topic():
    cfg = C.load({"cameras": {1: {"enabled": False}, "/cam2": {"views": {"fov_deg": 60}},
                              "cam3": {"native": {"lit": [1500]}}}})
    assert C.camera_block(cfg, 0, "/cam0")["enabled"] is True
    assert C.camera_block(cfg, 1, "/cam1")["enabled"] is False
    assert C.camera_block(cfg, 2, "/cam2")["views"]["fov_deg"] == 60
    # the names the loaders pass: EuRoC dir name and bag image topic
    assert C.camera_block(cfg, 2, "cam2")["views"]["fov_deg"] == 60
    assert C.camera_block(cfg, 2, "/cam2/image_raw")["views"]["fov_deg"] == 60
    assert C.camera_block(cfg, 3, "cam3")["views"]["fov_deg"] == 70
    assert C.camera_block(cfg, 3, "/cam3/image_raw")["native"]["lit"] == [1500]
    cfg = C.load({"cameras": {"0": {"enabled": False}}})
    assert C.camera_block(cfg, 0)["enabled"] is False
    cfg = C.load({"cameras": {"/cam5": {"enabled": False}, "/cam2/image_raw": {"enabled": False}}})
    assert C.camera_block(cfg, 5, "cam5")["enabled"] is False
    assert C.camera_block(cfg, 2, "/cam2/image_raw")["enabled"] is False
    assert C.camera_block(cfg, 2, "/cam2/compressed")["enabled"] is True
    assert C.camera_block(cfg, 2, "cam2")["enabled"] is False     # EuRoC dir of that topic
    assert C.any_enabled(C.load({"enabled": True, "cameras": {"/cam0": {"enabled": False}}}),
                         1, ["cam0"]) is False


def test_unmatched_camera_keys():
    cfg = C.load({"cameras": {"/cam2": {}, 1: {}, "/cam9": {}, "7": {}}})
    assert C.unmatched_camera_keys(cfg, 3, ["cam0", "cam1", "cam2"]) == ["/cam9", "7"]


def test_unmatched_camera_key_is_logged(caplog):
    from mvis.detection.fisheye_edge.runtime import CameraProbe, EdgeViews
    ev = EdgeViews({"enabled": True, "preset": "l2pro", "cameras": {"/cam7": {"enabled": False}}})
    with caplog.at_level("WARNING", logger="mvis.detection.fisheye_edge"):
        sig = ev.prepare([CameraProbe("cam0", 4000, 3000)])
    assert sig and any("'/cam7' matches none" in r.getMessage() for r in caplog.records)


def test_camera_model_source_init_overrides_preset():
    cfg = C.load({"preset": "l2pro", "cameras": {1: {"model": {"source": "init"}}}})
    init = {"type": "kb4", "params": [950.0, 950.0, 2000.0, 1500.0, 0, 0, 0, 0]}
    assert list(C.resolve(cfg, 1, 4000, 3000, init).model.params[:4]) == [950.0, 950.0, 2000.0, 1500.0]
    assert C.resolve(cfg, 0, 4000, 3000, init).model.params[0] == 962.7        # preset kept


def test_lits():
    nat = C.DEFAULTS["defaults"]["native"]
    assert C.lits(nat, 4000, 3000) == [2000.0, 1000.0]
    assert C.lits(nat, 1280, 1024) == [1000.0]
    assert C.lits(nat, 800, 600) == [800.0]
    assert C.lits({**nat, "lit": [3000]}, 4000, 3000) == [3000.0]


def test_rings_auto_counts():
    fov = 70.0
    step, margin = 0.29 * fov, 0.17 * fov
    assert len(rings_auto(95.0, 55.0, step, margin)) == 2       # 190 deg lens
    assert len(rings_auto(75.0, 55.0, step, margin)) in (0, 1)  # 150 deg lens
    assert rings_auto(50.0, 55.0, step, margin) == []


@pytest.mark.parametrize("fov,n_rings", [(190, 2), (150, 1), (100, 0)])
def test_auto_layout_from_model(fov, n_rings):
    m, r = _eq(fov, 1280, 1024)
    cam = C.resolve(C.load({"defaults": {"views": {"theta_max_deg": fov / 2}}}), 0, 1280, 1024, m)
    assert abs(cam.theta_max_deg - fov / 2) < 1e-9
    assert len({v.theta for v in cam.views}) == n_rings
    for v in cam.views:
        assert v.size % 2 == 0 and v.gate_size > 0


def test_gate_min_px_small_views_gate_at_full_size():
    m, r = _eq(190, 1280, 1024)
    cam = C.resolve(C.load({"defaults": {"views": {"theta_max_deg": 95}}}), 0, 1280, 1024, m)
    assert cam.views and all(v.gate_size == min(v.size, max(round(0.5 * v.size), 600))
                             for v in cam.views)
    assert all(v.gate_size == v.size for v in cam.views if v.size <= 600)


def test_l2_auto_focal_near_1000():
    cam = C.resolve(C.load({"defaults": {"views": {"theta_max_deg": 99.1}}}), 0, 4000, 3000, L2_INIT)
    rings = sorted({v.theta for v in cam.views})
    assert len(rings) == 2
    for v in cam.views:
        assert abs(v.f - 1000.0) / 1000.0 < 0.05
    assert {sum(1 for v in cam.views if v.theta == t) for t in rings} == {8}


def test_edge_sig_changes_with_any_setting():
    base = {"enabled": True, "preset": "l2pro"}
    sig0 = C.edge_sig([C.resolve(C.load(base), 0, 4000, 3000)])
    changes = [
        {"native": {"lit": [2000]}},
        {"views": {"gate_size": 640}},
        {"views": {"prior_margin": 0.4}},
        {"choose": {"confirm_px": 1.4}},
        {"choose": {"edge_deg": 50}},
        {"views": {"n_az": 6}},
        {"views": {"rings_deg": [60, 85]}},
    ]
    sigs = {sig0}
    for ch in changes:
        cfg = C.load({**base, "defaults": ch})
        sigs.add(C.edge_sig([C.resolve(cfg, 0, 4000, 3000)]))
    assert len(sigs) == len(changes) + 1
    cfg = C.load(base)
    two = [C.resolve(cfg, 0, 4000, 3000), C.resolve(cfg, 1, 4000, 3000)]
    off = C.load({**base, "cameras": {1: {"enabled": False}}})
    assert C.edge_sig(two) != sig0
    assert C.edge_sig([C.resolve(off, 0, 4000, 3000), C.resolve(off, 1, 4000, 3000)]) != C.edge_sig(two)
    assert len(sig0) == 12
    # runtime settings do not change detections, so not the key either
    rt = C.load({**base, "runtime": {"map_cache_dir": "/elsewhere", "jobs_chunk": 4}})
    assert C.provisional_sig(rt) == C.provisional_sig(cfg)


def test_init_model_required_or_explicit():
    with pytest.raises(ValueError):
        C.resolve(C.load({}), 0, 1280, 1024, None)
    m, _ = _eq(190, 1280, 1024)
    cam = C.resolve(C.load({"defaults": {"model": m}}), 0, 1280, 1024, None)
    assert list(cam.model.params) == m["params"]


def test_theta_max_from_frame_and_model_limit():
    """No lens circle: theta_max is the angle of the farthest frame corner, or the model's
    valid limit past it; views.theta_max_deg caps it."""
    W, H = 1280, 1024
    m, _ = _eq(190, W, H)                                # f = 512 / 95 deg
    f = m["params"][0]
    cam = C.resolve(C.load({"defaults": {"model": m}}), 0, W, H)
    assert abs(cam.theta_max_deg - math.degrees(math.hypot(640, 512) / f)) < 0.05  # corner (0, 0)
    capped = C.resolve(C.load({"defaults": {"model": m, "views": {"theta_max_deg": 80}}}), 0, W, H)
    assert capped.theta_max_deg == 80.0
    assert max(v.theta for v in capped.views) < max(v.theta for v in cam.views)
    # L2 Pro: the 4000x3000 frame corners are far outside the lens; the kb4 polynomial
    # extrapolates there (no fold before 180 deg), so theta_max is large and a warning says so
    logs = []
    l2 = C.resolve(C.load({}), 0, 4000, 3000, L2_INIT, log=logs.append)
    assert l2.theta_max_deg > C.WIDE_WARN_DEG and l2.views and "theta_max_deg" in logs[0]
    logs.clear()
    C.resolve(C.load({"defaults": {"views": {"theta_max_deg": 100}}}), 0, 4000, 3000, L2_INIT,
              log=logs.append)
    assert not logs


def test_l2pro_layout_unchanged():
    cam = C.resolve(C.load({"enabled": True, "preset": "l2pro"}), 0, 4000, 3000)
    assert sorted({v.theta for v in cam.views}) == [65.0, 85.0] and len(cam.views) == 16


def test_disabled_camera_keeps_lits_only():
    cam = C.resolve(C.load({"defaults": {"enabled": False}}), 0, 4000, 3000, None)
    assert not cam.enabled and cam.views == () and cam.to_dict() == {"cam": 0, "enabled": False}


def test_eucm_frame_corners_past_valid_radius():
    """Hilti 2026 cam0-like eucm: the frame corners lie past the model's last valid radius.
    theta_max must stop at the model's validity limit (~112 deg), not pi (NaN layout)."""
    m = {"type": "eucm", "params": [350.0, 350.0, 736.0, 720.0, 0.695, 0.885]}
    cam = C.resolve(C.load({}), 0, 1472, 1440, m)
    assert 100.0 < cam.theta_max_deg < 115.0
    assert cam.views and all(np.isfinite(v.theta) for v in cam.views)


def test_explicit_ring_past_model_limit_fails_clearly():
    m = {"type": "eucm", "params": [600.0, 600.0, 1000.0, 750.0, 0.695, 0.885]}   # ends ~115 deg
    with pytest.raises(ValueError, match="valid limit"):
        C.resolve(C.load({"defaults": {"views": {"rings_deg": [65, 120]}}}), 0, 2000, 1500, m)
