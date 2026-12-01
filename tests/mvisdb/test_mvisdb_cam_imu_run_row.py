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
"""What a cam-IMU run writes into its run row: solved aux IMU intrinsics, the
board pose, reprojection statistics, and the solve config with its hash."""
from __future__ import annotations

import dataclasses

import numpy as np

from mvis.core.config import BoardConfig, CamImuCalibConfig
from mvis.mvisdb.estimates import estimates_from_cam_imu_result, pose7_to_mat
from mvis.mvisdb.manager import DatabaseManager
from mvis.mvisdb.mvisdatabase import (
    CalibChoice, CalibProvenance, ImuInfo, ImuStream, Run, SensorType,
)
from mvis.mvisdb.run_record import cam_imu_run_config, config_sha256, mvis_commit
from tests.helpers.mvisdb_fixtures import _Pose, _imu_result, _rot, make_db


def _result():
    """Stub result with one full and one gyro-only aux IMU, board pose and statistics."""
    r = _imu_result()
    T = np.eye(4); T[:3, :3] = _rot('x', 0.3); T[:3, 3] = [0.5, -0.2, 1.1]
    r.T_BinW = _Pose(T)
    r.diagnostics = {"reproj_rms_px": 0.321}
    for c, e in enumerate(r.cameras):
        e.update(reproj_rms_px=0.3 + c, reproj_mean_px=0.25 + c, reproj_median_px=0.2 + c,
                 reproj_p90_px=0.5 + c, reproj_p95_px=0.6 + c, reproj_n_corners=1000 + c)
    gyro_xi = np.concatenate([np.linspace(0.01, 0.09, 9), np.zeros(15)])
    r.imus = [
        {"T_IstoI": r.imus[0]["T_IstoI"], "td": 0.001, "gyro_only": False,
         "intr_xi24": np.linspace(-0.1, 0.1, 24), "calib_sigma": np.arange(31.0)},
        {"T_IstoI": r.imus[0]["T_IstoI"], "td": -0.002, "gyro_only": True,
         "intr_xi24": gyro_xi, "calib_sigma": np.full(31, np.nan)},
    ]
    return r


def _cams():
    return [dict(t_cam=np.zeros(3), ids_list=[], uv_list=[], frames=None,
                 cal_vec=np.array([400.0, 401, 320, 240, -0.1, 0.01, 0, 0]),
                 is_fisheye=False, model="radtan", image_size=(640, 480),
                 pin_intrinsics=True, estimate_readout=True, rolling_mode=1,
                 tr_hint=0.03, retime_sensor_clock=False, factor_hz=5.0, vision_pose="imu"),
            dict(t_cam=np.zeros(2), ids_list=[], uv_list=[], frames=None,
                 cal_vec=np.array([402.0, 403, 321, 241, 0.2, 0.1, 0.05, 0.01]),
                 is_fisheye=True, model="equidistant", image_size=(1280, 800),
                 pin_intrinsics=False, estimate_readout=False, rolling_mode=0,
                 tr_hint=0.0, retime_sensor_clock=False)]


def _attach(tmp_path):
    solve = dataclasses.replace(CamImuCalibConfig(), gravity=9.8072, state_hz=50.0,
                                factor_hz=None, sigma_g=0.004, max_iterations=7)
    board = BoardConfig(board_type="aprilgrid", rows=6, cols=6, tag_size=0.088)
    aux = [dict(name="imu1"), dict(name="imu2", gyro_only=True)]
    cfg = cam_imu_run_config(solve, board, _cams(), ["/cam0/image_raw", "/cam1/image_raw"],
                             ["/imu0", "/imu1", "/imu2"], aux)
    r = _result()
    db = make_db(CalibChoice.CAM_IMU)
    db.imus += [ImuStream(1, ImuInfo("imu1")), ImuStream(2, ImuInfo("imu2"))]
    db.run = Run(CalibChoice.CAM_IMU, status="ok", config=cfg,
                 config_sha256=config_sha256(cfg), mvis_commit=mvis_commit())
    db.estimate_states = estimates_from_cam_imu_result(r, state_hz=50.0, board_id=0)
    m = DatabaseManager()
    path = tmp_path / "b.mvisdb"
    return m, path, m.save(db, path), r, solve, board, cfg


def test_aux_imu_intrinsics_are_the_solved_values(tmp_path):
    m, path, rid, r, *_ = _attach(tmp_path)
    by = {s.sensor: s for s in m.state(path, rid).sensor_states}
    for i, entry in enumerate(r.imus, start=1):
        got = by[(SensorType.IMU, i)]
        np.testing.assert_array_equal(got.intrinsics.xi24, entry["intr_xi24"])
        assert got.intrinsics.provenance is CalibProvenance.ESTIMATED
        np.testing.assert_array_equal(got.intrinsics.sigmas, entry["calib_sigma"][7:31])
        assert got.relative.td_x_to_ref_s == entry["td"]
    np.testing.assert_array_equal(by[(SensorType.IMU, 0)].intrinsics.xi24, r.imu_intr_xi)


def test_board_pose_and_reprojection_statistics_round_trip(tmp_path):
    m, path, rid, r, *_ = _attach(tmp_path)
    es = m.state(path, rid)
    np.testing.assert_allclose(pose7_to_mat(es.boards[0]), r.T_BinW.matrix(), atol=1e-15)
    assert es.overall_rms == 0.321
    by = {s.sensor: s for s in es.sensor_states}
    for c in range(2):
        rp = by[(SensorType.CAM, c)].reproj
        assert (rp.rms, rp.mean, rp.median, rp.p90, rp.p95, rp.n_obs) == (
            0.3 + c, 0.25 + c, 0.2 + c, 0.5 + c, 0.6 + c, 1000 + c)
    assert by[(SensorType.CAM, 0)].intrinsics.readout_s == 0.03
    assert by[(SensorType.CAM, 1)].intrinsics.readout_s == 0.0      # 0.0 stays 0.0, not None


def test_stored_config_rebuilds_the_solve_config(tmp_path):
    m, path, rid, _, solve, board, cfg = _attach(tmp_path)
    run = m.load(path, rid).run
    assert run.config == cfg
    assert run.config_sha256 == config_sha256(run.config)
    assert run.mvis_commit and run.mvis_commit != "unknown"
    assert CamImuCalibConfig(**run.config["solve"]) == solve
    stored_board = dict(run.config["board"])
    detection = stored_board.pop("detection")
    assert dataclasses.asdict(BoardConfig(**stored_board))["rows"] == 6
    assert detection == dataclasses.asdict(board.detection)
    cams = run.config["cameras"]
    assert cams[0]["prior"] == [400.0, 401, 320, 240, -0.1, 0.01, 0, 0]
    assert (cams[0]["topic"], cams[0]["model"], cams[0]["image_size"]) == (
        "/cam0/image_raw", "radtan", [640, 480])
    assert (cams[0]["pin_intrinsics"], cams[0]["estimate_readout"], cams[0]["rolling_mode"],
            cams[0]["tr_hint"], cams[0]["factor_hz"], cams[0]["vision_pose"]) == (
        True, True, 1, 0.03, 5.0, "imu")
    assert cams[1]["is_fisheye"] is True
    assert "factor_hz" not in cams[1] and "vision_pose" not in cams[1]   # unset stays unset
    assert not any(k in cams[0] for k in ("t_cam", "ids_list", "uv_list", "frames"))
    assert run.config["imus"] == [{"topic": "/imu0", "gyro_only": False},
                                  {"topic": "/imu1", "gyro_only": False},
                                  {"topic": "/imu2", "gyro_only": True}]


def test_config_hash_follows_the_config():
    solve, board = CamImuCalibConfig(), BoardConfig()
    a = cam_imu_run_config(solve, board, _cams(), ["a", "b"], ["/imu0"], [])
    b = cam_imu_run_config(dataclasses.replace(solve, huber_px=3.0), board, _cams(),
                           ["a", "b"], ["/imu0"], [])
    assert config_sha256(a) == config_sha256(cam_imu_run_config(
        solve, board, _cams(), ["a", "b"], ["/imu0"], []))
    assert config_sha256(a) != config_sha256(b)


# --- schema v4: t_ga, aux first-state biases, chi2/dof, board heights ---------------------------

def _v4_result(estimated: bool):
    r = _result()
    r.diagnostics.update(imu_chi2_dof=0.137, cam_chi2_dof=0.92)
    r.imus[0].update(b_g_s=np.array([1e-3, 2e-3, 3e-3]), b_a_s=np.array([0.01, 0.02, 0.03]))
    r.imus[1].update(b_g_s=np.array([-1e-3, 0.0, 5e-4]), b_a_s=np.zeros(3))
    if estimated:
        r.diagnostics.update(t_ga=-0.0042,
                             board_heights={"heights_m": np.linspace(-1e-3, 1e-3, 16)})
        r.imus[0]["t_ga"] = 0.0017            # the gyro-only aux has no t_ga
    return r


def _save(tmp_path, r, **kw):
    db = make_db(CalibChoice.CAM_IMU)
    db.imus += [ImuStream(1, ImuInfo("imu1")), ImuStream(2, ImuInfo("imu2"))]
    db.run = Run(CalibChoice.CAM_IMU, status="ok")
    db.estimate_states = estimates_from_cam_imu_result(r, state_hz=50.0, **kw)
    m = DatabaseManager()
    path = tmp_path / "v4.mvisdb"
    return m.state(path, m.save(db, path))


def test_v4_values_round_trip_when_estimated(tmp_path):
    r = _v4_result(estimated=True)
    es = _save(tmp_path, r, board_heights=np.zeros(16))
    assert (es.imu_chi2_dof, es.cam_chi2_dof) == (0.137, 0.92)
    np.testing.assert_array_equal(es.board_heights[0], np.linspace(-1e-3, 1e-3, 16))
    by = {s.sensor[1]: s.intrinsics for s in es.sensor_states if s.sensor[0] is SensorType.IMU}
    assert (by[0].t_ga_s, by[1].t_ga_s, by[2].t_ga_s) == (-0.0042, 0.0017, 0.0)
    assert by[0].b_g0 is None and by[0].b_a0 is None       # the base IMU's biases are the knots
    for i in (1, 2):
        np.testing.assert_array_equal(by[i].b_g0, r.imus[i - 1]["b_g_s"])
        np.testing.assert_array_equal(by[i].b_a0, r.imus[i - 1]["b_a_s"])


def test_v4_values_when_not_estimated(tmp_path):
    given = np.linspace(0.0, 2e-3, 16)                     # the board file's heights
    es = _save(tmp_path, _v4_result(estimated=False), board_heights=given)
    np.testing.assert_array_equal(es.board_heights[0], given)
    assert [s.intrinsics.t_ga_s for s in es.sensor_states
            if s.sensor[0] is SensorType.IMU] == [0.0, 0.0, 0.0]
