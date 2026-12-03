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
"""States in base-camera gaps (solve.fill_state_gaps).

D3 metal headset: states sat only at cam0's accepted frames, so while cam0 did not see the
board every frame of cams 1-3 inside a cam0 gap > max_interp_dt, or before cam0's first frame,
was dropped (18-27% of them).
"""
from types import SimpleNamespace

import gtsam
import numpy as np
import pytest

from mvis.calibration import pipeline_cam_imu as P
from mvis.calibration.pipeline_cam_imu import _gap_fill_states, _lead_velocities
from mvis.core.config import CamImuCalibConfig


def _pose(x):
    """Ground-truth IMU trajectory: 1 m/s along x, yawing."""
    return gtsam.Pose3(gtsam.Rot3.Rz(0.1 * x), gtsam.Point3(x, 0.0, 0.0))


_T_CtoI = {1: gtsam.Pose3(gtsam.Rot3.Rx(0.3), gtsam.Point3(0.05, 0.0, 0.0)),
           2: gtsam.Pose3(gtsam.Rot3.Ry(-0.4), gtsam.Point3(-0.04, 0.02, 0.0))}
_T_BinW = gtsam.Pose3(gtsam.Rot3.Ry(0.2), gtsam.Point3(0.0, 1.0, 0.0))


def _seed(c, td=0.0):
    return SimpleNamespace(T_CtoI=_T_CtoI.get(c, gtsam.Pose3()), td=td)


def _track(c, t_frames, td=0.0):
    """Camera c's PnP poses T_CtoB at its stamps (captured at t + td) for the true trajectory."""
    return (np.asarray(t_frames, float),
            [_T_BinW.inverse().compose(_pose(t + td)).compose(_T_CtoI[c]) for t in t_frames])


def _base(t):
    t = np.asarray(t, float)
    return t, [_pose(x) for x in t]


def test_default_on():
    assert CamImuCalibConfig().fill_state_gaps is True


class TestGapFillStates:
    def test_adds_states_only_in_long_gaps(self):
        t_states, T_states = _base([0.0, 1 / 30, 2.0, 2 + 1 / 30])          # gap 1/30 .. 2.0
        t1 = np.r_[0.01, np.arange(0.5, 1.5, 1 / 30)]                        # 0.01: short interval
        tracks = [(t_states, None), _track(1, t1)]
        t, T, n = _gap_fill_states(t_states, T_states, tracks, [_seed(0), _seed(1)], _T_BinW,
                                   0.3, 30.0)
        assert n == 30
        assert np.all(np.diff(t) > 0)
        assert not np.any(np.isclose(t, 0.01))
        for tb in t_states:
            assert np.any(np.isclose(t, tb))

    def test_seeded_pose_is_imu_pose_at_capture(self):
        # camera 1 captures 4 ms later than the base convention: the state goes at
        # t + td1 - td0 and carries the IMU pose at camera 1's capture
        td0, td1 = 0.003, 0.007
        t_states, T_states = _base([0.0, 1 / 30, 2.0, 2 + 1 / 30])
        t1 = np.arange(0.5, 1.5, 1 / 30)
        tracks = [(t_states, None), _track(1, t1, td=td1)]
        t, T, n = _gap_fill_states(t_states, T_states, tracks, [_seed(0, td0), _seed(1, td1)],
                                   _T_BinW, 0.3, 30.0)
        new = [(ti, Ti) for ti, Ti in zip(t, T) if 0.1 < ti < 1.9]
        assert len(new) == n == len(t1)
        for (ti, Ti), tf in zip(new, t1):
            assert ti == pytest.approx(tf + td1 - td0)
            assert np.allclose(Ti.matrix(), _pose(tf + td1).matrix(), atol=1e-9)

    def test_decimated_to_state_hz(self):
        t_states, T_states = _base([0.0, 1 / 30, 2.0, 2 + 1 / 30])
        tracks = [(t_states, None), _track(1, np.arange(0.5, 1.5, 1 / 30))]
        _, _, n = _gap_fill_states(t_states, T_states, tracks, [_seed(0), _seed(1)], _T_BinW,
                                   0.3, 10.0)
        assert 8 <= n <= 11

    def test_state_hz_zero_never_duplicates_a_time(self):
        # two synced cameras (equal stamps) in the gap, one frame on a base stamp: with
        # state_hz = 0 nothing may land at an existing state time
        t_states, T_states = _base([0.0, 1 / 30, 2.0, 2 + 1 / 30])
        tg = np.r_[np.arange(0.5, 1.5, 1 / 30), 2.0]
        tracks = [(t_states, None), _track(1, tg), _track(2, tg)]
        t, _, n = _gap_fill_states(t_states, T_states, tracks,
                                   [_seed(0), _seed(1), _seed(2)], _T_BinW, 0.3, 0.0)
        assert n > 0 and np.min(np.diff(t)) >= 1e-3

    def test_one_camera_per_gap(self):
        # cams 1 and 2 interleave across the whole gap (cam2 one frame more): only cam2 seeds
        # it, so consecutive states never switch extrinsic seed (no zig-zag)
        t_states, T_states = _base([0.0, 1 / 30, 2.0, 2 + 1 / 30])
        t1 = np.arange(0.5, 1.5, 1 / 15)
        t2 = np.r_[t1 + 1 / 30, t1[-1] + 2 / 30 + 1 / 15]
        tracks = [(t_states, None), _track(1, t1), _track(2, t2)]
        t, _, n = _gap_fill_states(t_states, T_states, tracks,
                                   [_seed(0), _seed(1), _seed(2)], _T_BinW, 0.3, 30.0)
        new = t[(t > 0.1) & (t < 1.9)]
        cam = [1 if np.any(np.isclose(x, t1)) else 2 for x in new]
        # cam2 seeds the whole gap; only the bit before cam2's first frame, still a long gap,
        # is filled by cam1 in the next round: one switch, not a zig-zag
        assert n == len(new) and sum(a != b for a, b in zip(cam, cam[1:])) <= 1
        assert cam.count(2) == len(t2)

    def test_rounds_fill_what_one_camera_leaves(self):
        # cam1 sees the first part of the gap, cam2 the last part: both get states
        t_states, T_states = _base([0.0, 1 / 30, 3.0, 3 + 1 / 30])
        tracks = [(t_states, None), _track(1, np.arange(0.2, 1.2, 1 / 30)),
                  _track(2, np.arange(1.8, 2.8, 1 / 30))]
        t, _, _ = _gap_fill_states(t_states, T_states, tracks,
                                   [_seed(0), _seed(1), _seed(2)], _T_BinW, 0.3, 30.0)
        assert np.sum((t > 0.1) & (t < 1.3)) >= 29 and np.sum((t > 1.7) & (t < 2.9)) >= 29

    def test_single_camera_noop(self):
        t_states, T_states = _base([0.0, 1 / 30, 2.0, 2 + 1 / 30])
        t, T, n = _gap_fill_states(t_states, T_states, [(t_states, None)], [_seed(0)],
                                   _T_BinW, 0.3, 30.0)
        assert n == 0 and np.array_equal(t, t_states)


class TestLeadingStates:
    """D3: cams 1-3 see the board for 3 s (the still start) before cam0's first frame."""

    def _fill(self, cover=(-np.inf, np.inf)):
        t_states, T_states = _base([3.0, 3 + 1 / 30, 3 + 2 / 30])
        tracks = [(t_states, None), _track(1, np.arange(0.0, 3.0, 1 / 30))]
        return _gap_fill_states(t_states, T_states, tracks, [_seed(0), _seed(1)], _T_BinW,
                                0.3, 30.0, cover)

    def test_only_inside_imu_coverage(self):
        assert self._fill()[2] == 90
        assert 28 <= self._fill((2.0, 10.0))[2] <= 30

    def test_lead_velocities_from_positions(self):
        t, T, _ = self._fill()
        v = _lead_velocities(t, T, np.array([3.0]), np.full((len(t), 3), 9.0))
        lead = t < 3.0
        assert np.allclose(v[lead], [1.0, 0.0, 0.0], atol=1e-6)
        assert np.all(v[~lead] == 9.0)

    def test_lead_velocities_damp_seed_noise(self):
        # 2 mm of alternating seed error: the local line spikes far less than np.gradient
        t, T, _ = self._fill()
        noise = np.array([(-1) ** k for k in range(len(t))]) * 0.002
        Tn = [gtsam.Pose3(Ti.rotation(), Ti.translation() + np.array([0.0, e, 0.0]))
              for Ti, e in zip(T, noise)]
        lead = np.flatnonzero(t < 3.0)
        v = _lead_velocities(t, Tn, np.array([3.0]), np.zeros((len(t), 3)))
        g = np.gradient(np.array([Tn[i].translation() for i in lead]), t[lead], axis=0)
        assert np.max(np.abs(v[lead[2:-2], 1])) < 0.5 * np.max(np.abs(g[2:-2, 1]))


def _golden_run(blind, fill):
    """The golden 2-camera sim (a regression fixture: it does not recover the extrinsics in
    absolute terms, ~0.45 m translation error even with all data), optionally with cam0 blind
    for 1.2 s. Returns the result and each camera's (rotation, translation) extrinsic error."""
    import dataclasses
    from tests.cam_imu.test_golden_camimu_multi import golden_scenario, _gt_rig
    cams, pts, t, w, a, cfg = golden_scenario()
    if blind:
        t0 = np.asarray(cams[0]["t_cam"], float)
        hide = (t0 > 2.5) & (t0 < 3.7)
        for k in ("t_cam", "ids_list", "uv_list"):
            cams[0][k] = [x for x, h in zip(cams[0][k], hide) if not h]
    r = P._run_cam_imu_calibration_multi_once(
        cams, pts, t, w, a, config=dataclasses.replace(cfg, max_iterations=8, fill_state_gaps=fill))
    gt = _gt_rig()
    err = []
    for c in (0, 1):
        d = gtsam.Pose3(np.asarray(gt.cams[c]["T_CtoI"], float)).localCoordinates(
            r.cameras[c]["calib"].T)
        err.append((np.linalg.norm(d[:3]), np.linalg.norm(d[3:])))
    return r, np.array(err)


@pytest.mark.slow
def test_end_to_end_no_gaps_is_unchanged():
    """No base gaps: gap fill adds nothing and the solve is identical."""
    off, e_off = _golden_run(blind=False, fill=False)
    on, e_on = _golden_run(blind=False, fill=True)
    assert on.diagnostics["n_gap_states"] == 0
    assert np.array_equal(np.asarray(on.t_states), np.asarray(off.t_states))
    assert np.allclose(e_on, e_off, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_end_to_end_gap_frames_reach_the_solve():
    """cam0 blind for 1.2 s: with gap fill cam1's frames there get vision factors (through
    _assign_brackets and the IMU-coverage check at the call site), and both extrinsics end no
    worse than without it (measured: rotation 43/44 -> 28/37 mrad, translation 459/452 -> 410/396
    mm)."""
    off, e_off = _golden_run(blind=True, fill=False)
    on, e_on = _golden_run(blind=True, fill=True)
    assert on.diagnostics["n_gap_states"] > 20 and off.diagnostics["n_gap_states"] == 0
    # camera factors run at the 10 Hz factor rate: 1.2 s blind -> ~12 frames recovered
    assert on.cameras[1]["n_frames"] >= off.cameras[1]["n_frames"] + 10
    assert np.all(e_on <= e_off * 1.05)
