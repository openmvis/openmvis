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
    # the reference detector's angle rules (the l2pro preset's until 2026-12-05)
    ref = {"choose": {"edge_deg": 55.0, "drop_native_deg": 75.0, "board_fit": False}}
    cam = C.resolve(C.load({"enabled": True, "preset": "l2pro", "defaults": ref}), 0, 4000, 3000)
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


def _board_scene():
    """A 5x5 board (tag 0.1 m, pitch 0.13 m) seen by a kb4 camera about 50 deg off-axis:
    board corner xy (100, 2), their pixels as {tag: (4, 2)}, the model."""
    m = FisheyeModel("kb4", [500, 500, 640, 512, 0, 0, 0, 0])
    xy = np.array([[c * 0.13 + dx, r * 0.13 + dy] for r in range(5) for c in range(5)
                   for dx, dy in ((-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05))])
    X = np.c_[xy[:, 0] + 0.35, xy[:, 1] - 0.26, np.full(len(xy), 0.5)]
    uv, ok = m.project(X)
    assert ok.all()
    return xy, {t: uv[4 * t:4 * t + 4] for t in range(25)}, m


def _board_cfg(**kw):
    return ChooseCfg(edge_deg=85.0, drop_native_deg=None, confirm_px=0.7, board_fit=True, **kw)


def test_board_fit_takes_the_candidate_that_fits_the_neighbours():
    from mvis.detection.fisheye_edge.choose import choose_board
    xy, px, m = _board_scene()
    bad = np.array([[0, 0], [0, 0], [6.0, 4.0], [0, 0]])       # one corner off, like a merged square
    assert 30 < m.theta_deg(px[12].mean(0)[None])[0] < 80       # inside edge_deg: choose() keeps native
    # native wrong, the view right: the view wins, at any angle
    nat = dict(px)
    nat[12] = px[12] + bad
    cands = {12: [(px[12], 50.0, 5.0)]}
    plain, _ = choose(nat, cands, m.theta_deg, _board_cfg())
    assert np.array_equal(plain[12], nat[12])
    out, st = choose_board(nat, cands, m.theta_deg, _board_cfg(), m.unproject, xy)
    assert np.array_equal(out[12], px[12]) and st["fit_view"] == 1 and st["disputed"] == 1
    # native right, the view wrong: native stays
    out, st = choose_board(px, {12: [(px[12] + bad, 50.0, 5.0)]}, m.theta_deg, _board_cfg(),
                           m.unproject, xy)
    assert np.array_equal(out[12], px[12]) and st["fit_native"] == 1
    # a lone view far from its axis (choose() drops it as unconfirmed) is kept when it fits
    nat = {t: c for t, c in px.items() if t != 12}
    far = {12: [(px[12], 400.0, 30.0)]}
    assert 12 not in choose(nat, far, m.theta_deg, _board_cfg())[0]
    assert 12 in choose_board(nat, far, m.theta_deg, _board_cfg(), m.unproject, xy)[0]
    # ... and not when it does not
    far = {12: [(px[12] + bad, 400.0, 30.0)]}
    assert 12 not in choose_board(nat, far, m.theta_deg, _board_cfg(), m.unproject, xy)[0]


def test_board_fit_drops_what_fits_in_no_candidate():
    from mvis.detection.fisheye_edge.choose import choose_board
    xy, px, m = _board_scene()
    bad = np.array([[0, 0], [0, 0], [6.0, 4.0], [0, 0]])
    nat = dict(px)
    nat[12] = px[12] + bad                                      # wrong, and no view saw the tag
    out, st = choose_board(nat, {}, m.theta_deg, _board_cfg(), m.unproject, xy)
    assert set(out) == set(px) - {12} and st["fit_dropped"] == 1
    out, st = choose_board(nat, {}, m.theta_deg, _board_cfg(fit_drop=False), m.unproject, xy)
    assert set(out) == set(px) and st["fit_dropped"] == 0
    # every good tag stays, also with a wrong neighbour among the anchors
    out, st = choose_board(px, {}, m.theta_deg, _board_cfg(), m.unproject, xy)
    assert _same(out, px) and st["fit_dropped"] == 0
    # both candidates wrong: dropped; without fit_drop the choose() result stays
    cands = {12: [(px[12] - bad, 50.0, 5.0)]}
    assert 12 not in choose_board(nat, cands, m.theta_deg, _board_cfg(), m.unproject, xy)[0]
    out, st = choose_board(nat, cands, m.theta_deg, _board_cfg(fit_drop=False), m.unproject, xy)
    assert np.array_equal(out[12], nat[12]) and st["fit_none"] == 1


def test_board_fit_falls_back_to_choose_without_three_neighbours():
    from mvis.detection.fisheye_edge.choose import choose_board
    xy, px, m = _board_scene()
    bad = np.array([[0, 0], [0, 0], [6.0, 4.0], [0, 0]])
    nat = {0: px[0], 1: px[1], 12: px[12] + bad}                # tag 12 has no neighbour in reach
    cands = {12: [(px[12], 50.0, 5.0)]}
    out, st = choose_board(nat, cands, m.theta_deg, _board_cfg(), m.unproject, xy)
    assert _same(out, choose(nat, cands, m.theta_deg, _board_cfg())[0])
    assert st["disputed"] == 1 and st["fit_view"] == st["fit_none"] == st["fit_dropped"] == 0
    assert choose_board({}, {}, m.theta_deg, _board_cfg(), m.unproject, xy)[0] == {}
    # a decoded id that is not on the board, and a one-tag board, go through choose() too
    nat = dict(px)
    nat[99] = px[12] + 300.0
    assert 99 in choose_board(nat, {}, m.theta_deg, _board_cfg(), m.unproject, xy)[0]
    assert 0 in choose_board({0: px[0]}, {}, m.theta_deg, _board_cfg(), m.unproject, xy[:4])[0]


def test_board_fit_config_and_cache_key():
    """Off: the resolved config, and so the cache key, has no board-fit field. On: fit_px
    comes from fit_mrad and the focal length."""
    m = {"type": "kb4", "params": [500, 500, 640, 512, 0, 0, 0, 0]}
    off = C.resolve(C.load({"defaults": {"model": m}}), 0, 1280, 1024)
    assert not off.choose.board_fit
    assert set(off.to_dict()["choose"]) == {"edge_deg", "drop_native_deg", "confirm_px",
                                            "centre_deg", "centre_px"}
    on = C.resolve(C.load({"defaults": {"model": m, "choose": {"board_fit": True}}}), 0, 1280, 1024)
    assert on.choose.board_fit and on.choose.fit_drop
    assert on.choose.fit_px == pytest.approx(4.3 * 500 / 1000)
    assert C.edge_sig([on]) != C.edge_sig([off])
    px = C.resolve(C.load({"defaults": {"model": m, "choose": {"board_fit": True, "fit_px": 3,
                                                               "fit_drop": False}}}), 0, 1280, 1024)
    assert px.choose.fit_px == 3.0 and not px.choose.fit_drop
