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
"""choose(): identical to the L2 Pro reference detector's choose on recorded L2 candidates
(tests/data/fisheye_edge/l2_choose.pkl: native tags, view candidates and the reference
output), invariant when image size and focal length are both scaled, and the rules on
synthetic cases."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.choose import ChooseCfg, choose
from mvis.detection.fisheye_edge.model import FisheyeModel

DATA = Path(__file__).resolve().parents[2] / "data" / "fisheye_edge" / "l2_choose.pkl"


def _records():
    if not DATA.exists():
        pytest.skip("recorded candidates missing")
    with open(DATA, "rb") as f:
        return pickle.load(f)


def _same(a, b):
    return set(a) == set(b) and all(np.array_equal(a[t], b[t]) for t in a)


def test_identical_to_reference_choose_on_recorded_l2():
    cam = C.resolve(C.load({"enabled": True, "preset": "l2pro"}), 0, 4000, 3000)
    recs = _records()
    assert len(recs) >= 8 and sum(len(r["cands"]) for r in recs) > 50
    for r in recs:
        new, st = choose(r["native"], r["cands"], cam.model.theta_deg, cam.choose)
        assert _same(new, r["expected"])
        assert st == r["stats"]


def test_scale_invariance():
    """Image and focal both x2 (angles unchanged): the same tags are chosen."""
    recs = _records()
    m1 = FisheyeModel("kb4", [962.7, 962.4, 1993.0, 1508.8, -0.0288, 0.0006, -0.0030, 0.0006])
    p = list(m1.params)
    m2 = FisheyeModel("kb4", [2 * x for x in p[:4]] + p[4:])

    def cfg(m):   # angle-unit defaults: confirm from mrad, centre in deg
        return ChooseCfg(confirm_px=1.56 * m.px_per_rad() / 1000.0, centre_deg=16.7)
    n_changed = 0
    for r in recs:
        nat, cands = r["native"], r["cands"]
        a, sa = choose(nat, cands, m1.theta_deg, cfg(m1))
        nat2 = {t: 2 * c for t, c in nat.items()}
        cands2 = {t: [(2 * uv, 2 * d, ang) for uv, d, ang in cs] for t, cs in cands.items()}
        b, sb = choose(nat2, cands2, m2.theta_deg, cfg(m2))
        assert set(a) == set(b) and sa == sb
        assert all(np.allclose(2 * a[t], b[t]) for t in a)
        n_changed += sa["added"] + sa["replaced"] + sa["dropped"]
    assert n_changed > 0


def test_rules_on_synthetic_cases():
    m = FisheyeModel("kb4", [1000, 1000, 2000, 1500, 0, 0, 0, 0])

    def tag(theta_deg):
        c = np.array([2000 + 1000 * np.radians(theta_deg), 1500.0])
        return c + np.array([[-5, -5], [5, -5], [5, 5], [-5, 5]], float)
    cfg = ChooseCfg(confirm_px=1.5, centre_deg=16.7)
    a = tag(85)
    out, st = choose({}, {7: [(a, 500.0, 30.0), (a + 0.5, 600.0, 31.0)]}, m.theta_deg, cfg)
    assert st["added"] == 1 and np.array_equal(out[7], a)
    out, st = choose({}, {7: [(a, 500.0, 30.0)]}, m.theta_deg, cfg)
    assert 7 not in out and st["unconfirmed"] == 1
    out, st = choose({}, {7: [(a, 500.0, 10.0)]}, m.theta_deg, cfg)          # near its view axis
    assert 7 in out
    out, st = choose({1: tag(85), 2: tag(65), 3: tag(20)}, {3: [(tag(20) + 3, 10.0, 1.0)]},
                     m.theta_deg, cfg)
    assert set(out) == {2, 3} and np.array_equal(out[3], tag(20)) and st["dropped"] == 1


def test_native_tag_past_model_range_is_dropped():
    """theta NaN (centre past the model's valid range) counts as far rim, not as kept."""
    tag = np.array([[1980.0, 1475], [1990, 1475], [1990, 1485], [1980, 1485]])
    out, st = choose({7: tag}, {}, lambda c: np.full(len(c), np.nan),
                     ChooseCfg(confirm_px=1.5, centre_deg=16.7))
    assert 7 not in out and st["dropped"] == 1
