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
"""Digital twin from the `.mvisdb` a cam-IMU calibration leaves behind.

`capture` builds a twin by running the real solve again, which needs the recording. A
`.mvisdb` written by a cam-IMU run already holds that solve and its inputs: the frame stamps
and corner ids, the raw IMU samples, the solved states and calibration, and the config the
solver got. `solve_from_mvisdb` rebuilds them in the shape `capture_solve` returns, and
`twin_from_mvisdb` hands that to the same code `capture` ends in.

    twin = Twin.from_mvisdb("cache/schema4/cam_imu_x_bag_1a2b3c4d.mvisdb", run_id=3, name="x")
    twin = Twin.from_mvisdb(None, summary="results/x/cam_imu.json", cache_dir="cache", name="x")

The file is opened read-only and is not changed. It should not be written by another process
during the read.
"""
from __future__ import annotations

import dataclasses
import json
import os
from types import SimpleNamespace

import gtsam
import numpy as np

from mvis.calibration import pipeline_cam_imu as P
from mvis.simulation.twin import KNOT_DT, PERTURB_SEED, Twin, twin_of_solve

__all__ = ["MvisDbTwinError", "solve_from_mvisdb", "twin_from_mvisdb"]


class MvisDbTwinError(ValueError):
    """The file or run cannot give a twin; the message says what is missing."""


def _refuse(path, run_id, why: str):
    raise MvisDbTwinError(f"no twin from {os.path.basename(str(path))} run {run_id}: {why}")


def _from_summary(summary, cache_dir):
    """(path, run_id, content_hash, config_sha256) named by a `cam_imu.json`."""
    with open(summary, encoding="utf-8") as f:
        mv = (json.load(f).get("mvisdb") or {})
    if "run_id" not in mv:
        raise MvisDbTwinError(f"{summary} names no stored run"
                              + (f" ({mv['skipped']})" if mv.get("skipped") else ""))
    if mv.get("relative_to") == "summary":          # saved next to the summary
        cache_dir = os.path.dirname(os.path.abspath(str(summary)))
    elif cache_dir is None:
        raise MvisDbTwinError("a summary names its file relative to the run's input.cache_dir: "
                              "pass cache_dir")
    return (os.path.join(cache_dir, mv["file"]), int(mv["run_id"]), mv.get("content_hash"),
            mv.get("config_sha256"))


def solve_from_mvisdb(path, run_id: int | None = None, *, summary=None, cache_dir=None,
                      vision_pose: str | None = None) -> dict:
    """The stored solve of run `run_id` and its inputs, shaped like `capture_solve`'s return:
    `r` (a stand-in result with the fields the twin code reads), `cams`, `board_points`,
    `t_imu`, `w_m`, `a_m`, `config`, `aux_imus`, `cam_topics`.

    The run is named by `run_id`, or by the `summary` (`cam_imu.json`) of the calibration,
    whose file name is relative to `cache_dir`; with a summary the file's content hash and the
    run's config hash must match it. There is no "newest run" default: two configs of one
    recording share one file. Raises `MvisDbTwinError` when the run cannot give a twin."""
    from mvis.calibration.factors.camera_calib import CameraCalib
    from mvis.cli.main import apply_board_heights
    from mvis.core.config import (BoardConfig, CamImuCalibConfig, DetectionConfig,
                                  drop_removed_solve_keys)
    from mvis.detection.board_factory import create_board
    from mvis.io.frame_detector import frames_to_arrays
    from mvis.mvisdb.bridge import frame_observations_from_db
    from mvis.mvisdb.estimates import pose7_to_mat
    from mvis.mvisdb.manager import DatabaseManager
    from mvis.mvisdb.mvisdatabase import CalibChoice, CamImuBaseState, SensorType
    from mvis.mvisdb.run_record import config_sha256

    want_hash = want_cfg = None
    if summary is not None:
        s_path, s_run, want_hash, want_cfg = _from_summary(summary, cache_dir)
        if run_id is not None and int(run_id) != s_run:
            raise MvisDbTwinError(f"run_id {run_id} differs from the summary's run {s_run}")
        path, run_id = (s_path if path is None else path), s_run
    if path is None or run_id is None:
        raise MvisDbTwinError("name the run: a file with run_id, or the calibration's summary")

    mgr = DatabaseManager(read_only=True)
    if want_hash and mgr.capture_info(path)["content_hash"] != want_hash:
        _refuse(path, run_id, "the file's content hash differs from the summary's "
                              "(the recording was detected again since that run)")
    if run_id not in {r["run_id"] for r in mgr.runs(path)}:
        _refuse(path, run_id, "the file has no such run")
    db = mgr.load(path, run_id)
    run, es = db.run, mgr.state(path, run_id)
    cfg = run.config or {}
    if run.calib_choice is not CalibChoice.CAM_IMU or cfg.get("kind") != "cam_imu":
        _refuse(path, run_id, "not a cam-IMU run with a stored solve config "
                              "(cam-only run, or written before the config was stored)")
    if run.status != "ok":
        _refuse(path, run_id, f"the run's status is {run.status!r}")
    if not run.mvis_commit or config_sha256(cfg) != run.config_sha256:
        _refuse(path, run_id, "the run has no code version or its config hash does not match")
    if want_cfg and want_cfg != run.config_sha256:
        _refuse(path, run_id, "the run's config hash differs from the summary's")
    if (es is None or not isinstance(es.base_state, CamImuBaseState) or not es.boards
            or es.imu_chi2_dof is None or not es.board_heights or es.world_frame is None):
        _refuse(path, run_id, "the run lacks values a twin needs (states, board pose, chi2/dof "
                              "or board heights); it was written by an older version")

    s, dropped = drop_removed_solve_keys(cfg["solve"])
    kh = float(dropped.get("knot_hz") or 0.0)
    if kh > 0:
        _refuse(path, run_id, f"it was solved with solve.knot_hz={kh:g} (dense pose knots, "
                              "removed); a stored solve cannot be redone without them")
    solve_cfg = CamImuCalibConfig(**s)
    if vision_pose is not None and vision_pose != getattr(solve_cfg, "vision_pose", None):
        _refuse(path, run_id, f"it was solved with vision_pose "
                              f"{getattr(solve_cfg, 'vision_pose', None)!r}, not {vision_pose!r}; "
                              "a stored solve cannot be redone with another setting")

    # IMU samples: the streams the capture stored must be the ones the run solved with
    topics = [m["topic"] for m in cfg["imus"]]
    stored = [s.info.topic for s in sorted(db.imus, key=lambda s: s.imu_id)]
    # (a EuRoC stream is stored under its mav0 folder name, the config may say "/imu0")
    if stored != topics and stored != [t.strip("/").split("/")[0] for t in topics]:
        _refuse(path, run_id, f"the file stores IMU topics {stored} but the run used {topics}")
    streams = sorted(db.imus, key=lambda s: s.imu_id)
    if any(s.measurements is None or len(s.measurements.t) == 0 for s in streams):
        _refuse(path, run_id, "the file holds no IMU samples")
    aux_imus = []
    for s, m in zip(streams[1:], cfg["imus"][1:]):
        aux = dict(t_imu=s.measurements.t, w_m=s.measurements.gyro, a_m=s.measurements.accel,
                   name=s.info.name)
        if m["gyro_only"]:
            aux["gyro_only"] = True
        aux_imus.append(aux)

    # cameras: every stored frame, with the prior and settings the solver was given
    cams = []
    for c, row in enumerate(cfg["cameras"]):
        if row.get("has_retime_map") or row.get("retime_sensor_clock"):
            _refuse(path, run_id, f"camera {c} was re-stamped on the sensor clock; the stored "
                                  "frame stamps are not the ones the solver used")
        size = db.camera(c).info.resolution
        if size is not None and tuple(size) != tuple(row["image_size"]):
            _refuse(path, run_id, f"camera {c} image size {tuple(row['image_size'])} in the "
                                  f"config differs from the capture's {tuple(size)}")
        t_cam, ids_list, uv_list = frames_to_arrays(frame_observations_from_db(db, c))
        cam = {k: v for k, v in row.items() if k not in ("topic", "prior", "has_retime_map")}
        cam.update(t_cam=t_cam, ids_list=ids_list, uv_list=uv_list,
                   cal_vec=np.asarray(row["prior"], float), image_size=tuple(row["image_size"]))
        cams.append(cam)

    board_cfg = dict(cfg["board"])
    board_cfg["detection"] = DetectionConfig(**board_cfg["detection"])
    board_cfg = BoardConfig(**board_cfg)
    try:
        board_points = apply_board_heights(
            np.asarray(create_board(board_cfg).all_points_3d(), float), board_cfg)
    except OSError as e:
        _refuse(path, run_id, f"the board heights file of the run is not readable ({e})")
    heights = es.board_heights[min(es.board_heights)]
    if len(heights) != len(board_points):
        _refuse(path, run_id, "the stored board heights do not fit the board config")

    by = {s.sensor: s for s in es.sensor_states}
    missing = [k for k in ([(SensorType.IMU, i) for i in range(len(topics))]
                           + [(SensorType.CAM, c) for c in range(len(cams))]) if k not in by]
    if missing or any(by[(SensorType.IMU, i)].intrinsics.t_ga_s is None
                      for i in range(len(topics))):
        _refuse(path, run_id, "the run lacks the result of a sensor, or an IMU's t_ga "
                              "(written by an older version, or for a capture without IMUs)")

    bs = es.base_state
    values = gtsam.Values()
    for k in range(len(bs.t)):
        values.insert(gtsam.symbol_shorthand.X(k), gtsam.Pose3(pose7_to_mat(bs.T_imu_to_world[k])))
        values.insert(P._Vk(k), np.concatenate([bs.v[k], bs.b_g[k], bs.b_a[k]]))
    cam_entries = []
    for c, cam in enumerate(cams):
        ss = by[(SensorType.CAM, c)]
        i = ss.intrinsics
        cam_entries.append(dict(
            calib=CameraCalib(gtsam.Pose3(np.asarray(ss.relative.T_x_to_ref, float)),
                              ss.relative.td_x_to_ref_s, i.readout_s or 0.0,
                              np.concatenate([i.intrinsics, i.distortion]),
                              model=i.camera_model.value),
            image_size=cam["image_size"],
            reproj_rms_px=ss.reproj.rms if ss.reproj is not None else None))
    imu_entries = []
    for n, s in enumerate(streams[1:], start=1):
        ss = by[(SensorType.IMU, n)]
        i = ss.intrinsics
        if i.b_g0 is None or i.b_a0 is None:
            _refuse(path, run_id, f"aux IMU {n} has no stored first-state biases")
        imu_entries.append(dict(
            name=s.info.name, intr_xi24=i.xi24,
            T_IstoI=gtsam.Pose3(np.asarray(ss.relative.T_x_to_ref, float)),
            td=float(ss.relative.td_x_to_ref_s), t_ga=float(i.t_ga_s), b_g_s=i.b_g0,
            b_a_s=i.b_a0, gyro_only=bool(cfg["imus"][n]["gyro_only"])))
    base = by[(SensorType.IMU, 0)].intrinsics
    result = SimpleNamespace(
        ok=True, values=values, t_states=np.asarray(bs.t, float),
        imu_intr_xi=base.xi24, imu_model=base.model.value,
        b_g=np.asarray(bs.b_g[0], float), b_a=np.asarray(bs.b_a[0], float),
        T_BinW=gtsam.Pose3(pose7_to_mat(es.boards[min(es.boards)])),
        cameras=cam_entries, imus=imu_entries,
        diagnostics=dict(gravity=float(es.world_frame.g_magnitude), t_ga=float(base.t_ga_s),
                         board_heights={"heights_m": np.asarray(heights, float)},
                         imu_chi2_dof=float(es.imu_chi2_dof),
                         cam_chi2_dof=es.cam_chi2_dof, reproj_rms_px=es.overall_rms))
    base_imu = streams[0].measurements
    return dict(r=result, cams=cams, board_points=board_points, t_imu=base_imu.t,
                w_m=base_imu.gyro, a_m=base_imu.accel, config=solve_cfg,
                aux_imus=aux_imus or None, cam_topics=[row["topic"] for row in cfg["cameras"]],
                source=dict(file=os.path.basename(str(path)), run_id=int(run_id),
                            content_hash=mgr.capture_info(path)["content_hash"],
                            config_sha256=run.config_sha256, mvis_commit=run.mvis_commit))


def twin_from_mvisdb(path, run_id: int | None = None, *, name: str, summary=None,
                     cache_dir=None, sigma_px=0.0, imu_noise=None, noise_from_residuals=False,
                     vision_pose: str | None = None, knot_dt=KNOT_DT,
                     perturb_seed: int | None = PERTURB_SEED) -> Twin:
    """Twin of a stored cam-IMU run, with `capture`'s arguments and defaults (perturbed by
    default; `noise_from_residuals` runs the IMU pilot solve). `vision_pose` only checks: a
    stored solve made with another setting is refused."""
    grab = solve_from_mvisdb(path, run_id, summary=summary, cache_dir=cache_dir,
                             vision_pose=vision_pose)
    if noise_from_residuals and any(e["reproj_rms_px"] is None for e in grab["r"].cameras):
        raise MvisDbTwinError("the run stores no per-camera reprojection RMS for the noise")
    return twin_of_solve(name, grab, sigma_px=sigma_px, imu_noise=imu_noise,
                         noise_from_residuals=noise_from_residuals, knot_dt=knot_dt,
                         perturb_seed=perturb_seed)
