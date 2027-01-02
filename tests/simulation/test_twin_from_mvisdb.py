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
"""A twin read from a `.mvisdb` equals the twin built from the live solve it stores."""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from mvis.calibration import pipeline_cam_imu as P
from mvis.core.config import BoardConfig
from mvis.core.types import FrameObservations, Observation
from mvis.mvisdb.estimates import estimates_from_cam_imu_result
from mvis.mvisdb.manager import DatabaseManager
from mvis.mvisdb.mvisdatabase import CalibChoice, Run
from mvis.mvisdb.run_record import cam_imu_run_config, config_sha256, mvis_commit
from mvis.mvisdb.shim import SqliteDetectionCache
from mvis.simulation.from_mvisdb import MvisDbTwinError, solve_from_mvisdb, twin_from_mvisdb
from mvis.simulation.twin import (
    Twin, config_for, noise_from_solve, simulate, simulate_aux, twin_of_solve,
)

BOARD = BoardConfig(board_type="apriltag", rows=6, cols=6, tag_size=0.0352, tag_spacing=0.3)
CAM_TOPICS = ["/cam0/image_raw", "/cam1/image_raw"]
IMU_TOPICS = ["/imu0", "/imu1", "/imu2"]


def _source_twin():
    """The rolling-shutter fixture, 2.5 s, with one full and one gyro-only aux IMU and
    settings off their defaults: gravity, knot spacing, readout hint."""
    twin = Twin.load("tests/data/twins/twin_rs.npz")
    twin = twin.window(float(twin.t_traj[0]) + 12.5, 2.5)
    T = np.eye(4); T[:3, 3] = [0.08, -0.02, 0.01]
    T2 = np.eye(4); T2[:3, 3] = [-0.03, 0.05, 0.0]
    aux = [dict(name="imu1", xi24=twin.truth["xi24"], T_IstoI=T.tolist(), td=0.004, t_ga=0.002,
                b_g=[1e-3, -2e-3, 5e-4], b_a=[0.02, -0.01, 0.03], gyro_only=False),
           dict(name="imu2", xi24=twin.truth["xi24"], T_IstoI=T2.tolist(), td=-0.003, t_ga=0.0,
                b_g=[-5e-4, 1e-3, 2e-3], b_a=[0.0, 0.0, 0.0], gyro_only=True)]
    cams = [dict(c, tr_hint=0.012) for c in twin.cams]
    return dataclasses.replace(
        twin, cams=cams, truth={**twin.truth, "aux": aux, "g_inW": [0.0, 0.0, -9.8072]},
        aux_t_imu=[twin.t_imu[::2].copy(), twin.t_imu[1::2].copy()],
        solve_config={**twin.solve_config, "gravity": 9.8072, "max_iterations": 6})


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """One live solve of simulated data, attached to a capture file the way the CLI does."""
    src = _source_twin()
    cams, t, w, a = simulate(src, seed=1)
    aux = simulate_aux(src, seed=1)
    cams[0]["factor_hz"], cams[0]["vision_pose"] = 8.0, "imu"        # per-camera solve settings
    cfg = config_for(src)
    r = P.run_cam_imu_calibration_multi(cams, src.board_points, t, w, a, aux_imus=aux, config=cfg)
    assert r.ok and r.diagnostics.get("board_heights") and len(r.imus) == 2
    live = dict(r=r, cams=cams, board_points=src.board_points, t_imu=t, w_m=w, a_m=a, config=cfg,
                aux_imus=aux)

    folder = tmp_path_factory.mktemp("cache")
    frames = {c: [FrameObservations(
                      camera_id=c, timestamp=float(tc), image_size=tuple(cam["image_size"]),
                      observations=[Observation(point_id=int(i), pixel=np.asarray(p, float),
                                                row=int(p[1])) for i, p in zip(ids, uv)])
                  for tc, ids, uv in zip(cam["t_cam"], cam["ids_list"], cam["uv_list"])]
              for c, cam in enumerate(cams)}
    imus = [dict(name="imu0", topic="/imu0", t=t, w=w, a=a)] + [
        dict(name=x["name"], topic=tp, t=x["t_imu"], w=x["w_m"], a=x["a_m"])
        for x, tp in zip(aux, IMU_TOPICS[1:])]
    cache = SqliteDetectionCache(str(folder / "cam_imu_sim"))
    cache.save(frames, "sim", {}, image_sizes={c: tuple(cam["image_size"])
                                               for c, cam in enumerate(cams)}, imus=imus)
    path = cache._path
    m = DatabaseManager()
    db = m.load(path)
    run_cfg = cam_imu_run_config(cfg, BOARD, cams, CAM_TOPICS, IMU_TOPICS, aux)
    db.run = Run(CalibChoice.CAM_IMU, status="ok", config=run_cfg,
                 config_sha256=config_sha256(run_cfg), mvis_commit=mvis_commit())
    db.estimate_states = estimates_from_cam_imu_result(
        r, state_hz=cfg.state_hz, board_id=min(db.boards, default=0),
        board_heights=src.board_points[:, 2])
    run_id = m.save(db, path)
    summary = folder / "cam_imu.json"
    summary.write_text(json.dumps({"mvisdb": {
        "file": path.name, "run_id": run_id, "config_sha256": db.run.config_sha256,
        "content_hash": m.capture_info(path)["content_hash"]}}), encoding="utf-8")
    return dict(live=live, path=path, run_id=run_id, folder=folder, summary=summary)


def _same(a, b, tol, where=""):
    """Equal structures; floats within `tol` (0 = exact)."""
    if isinstance(a, dict):
        assert set(a) == set(b), where
        for k in a:
            _same(a[k], b[k], tol, f"{where}.{k}")
    elif isinstance(a, (list, tuple)) and not (a and isinstance(a[0], (int, float))):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, tol, f"{where}[{i}]")
    elif isinstance(a, (str, bool, type(None))):
        assert a == b, where
    else:
        np.testing.assert_allclose(np.asarray(b, float), np.asarray(a, float), rtol=0, atol=tol,
                                   err_msg=where)


def _assert_twins_equal(a: Twin, b: Twin, tol=1e-12):
    assert a.name == b.name and a.knot_dt == b.knot_dt
    assert a.solve_config == b.solve_config                       # the solve config, exact
    assert len(a.cams) == len(b.cams)
    for ca, cb in zip(a.cams, b.cams):                            # stamps, ids, settings: exact
        assert set(ca) == set(cb)
        np.testing.assert_array_equal(ca["t_cam"], cb["t_cam"])
        assert all(np.array_equal(x, y) for x, y in zip(ca["ids_list"], cb["ids_list"]))
        for k in set(ca) - {"t_cam", "ids_list", "cal_vec"}:
            assert ca[k] == cb[k], k
        np.testing.assert_array_equal(ca["cal_vec"], cb["cal_vec"])
    np.testing.assert_array_equal(a.board_points, b.board_points)
    np.testing.assert_array_equal(a.t_imu, b.t_imu)
    assert all(np.array_equal(x, y) for x, y in zip(a.aux_t_imu, b.aux_t_imu))
    assert len(a.aux_t_imu) == len(b.aux_t_imu)
    np.testing.assert_array_equal(a.t_traj, b.t_traj)
    np.testing.assert_allclose(b.T_traj, a.T_traj, rtol=0, atol=tol)
    _same(a.truth, b.truth, tol, "truth")
    _same(a.sigma_px, b.sigma_px, tol, "sigma_px")
    assert set(a.imu_noise) == set(b.imu_noise)
    for k in a.imu_noise:
        np.testing.assert_allclose(b.imu_noise[k], a.imu_noise[k], rtol=0, atol=tol)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_twin_from_the_file_equals_the_twin_of_the_live_solve(stored):
    before = _sha(stored["path"])
    for seed in (None, 3):                                        # unperturbed, and the default
        live = twin_of_solve("t", stored["live"], perturb_seed=seed, knot_dt=0.02)
        got = Twin.from_mvisdb(stored["path"], stored["run_id"], name="t", perturb_seed=seed,
                               knot_dt=0.02, vision_pose="imu")
        _assert_twins_equal(live, got)
    assert len(got.aux_t_imu) == 2
    assert got.truth["aux"][1]["gyro_only"] is True and got.truth["g_inW"][2] == -9.8072
    assert got.cams[0]["factor_hz"] == 8.0 and "factor_hz" not in got.cams[1]
    assert got.cams[0]["tr_hint"] == 0.012 and got.solve_config["gravity"] == 9.8072
    assert _sha(stored["path"]) == before                         # the read left the file alone


@pytest.fixture
def pilots(monkeypatch):
    """Stands in for the IMU pilot solve and keeps the twins it was given. A real pilot of a 2.5 s
    twin is badly conditioned: two twins equal but for the last bits gave IMU chi2 3 % apart here
    and 58x apart on CI (2026-11-30). So the tests check that both paths hand the pilot the same
    twin; on whole recordings the real pilots agree to 4e-10 (seven regression twins)."""
    seen = []

    def pilot(twin, **kw):
        seen.append(twin)
        return {"imu_chi2_dof": 0.25}
    monkeypatch.setattr("mvis.simulation.twin.solve", pilot)
    return seen


def test_noise_from_residuals_matches_the_live_solve(stored, pilots):
    r = stored["live"]["r"]
    grab = solve_from_mvisdb(stored["path"], stored["run_id"])
    live_px, live_imu = noise_from_solve(r, stored["live"]["config"])
    got_px, got_imu = noise_from_solve(grab["r"], grab["config"])
    assert got_px == live_px and got_imu == live_imu
    assert grab["r"].diagnostics["imu_chi2_dof"] == r.diagnostics["imu_chi2_dof"]
    live = twin_of_solve("t", stored["live"], noise_from_residuals=True)       # with the pilot solve
    got = twin_from_mvisdb(stored["path"], stored["run_id"], name="t", noise_from_residuals=True)
    assert len(pilots) == 2
    _assert_twins_equal(pilots[0], pilots[1])           # the same pilot input
    _assert_twins_equal(live, got)
    assert got.imu_noise["sigma_w"] != stored["live"]["config"].sigma_g        # the scale was applied


def test_run_named_by_the_summary(stored):
    grab = solve_from_mvisdb(None, summary=stored["summary"], cache_dir=stored["folder"])
    assert grab["source"]["run_id"] == stored["run_id"]
    assert grab["cam_topics"] == CAM_TOPICS
    with pytest.raises(MvisDbTwinError, match="cache_dir"):
        solve_from_mvisdb(None, summary=stored["summary"])
    bad = stored["folder"] / "other.json"
    doc = json.loads(stored["summary"].read_text(encoding="utf-8"))
    doc["mvisdb"]["content_hash"] = "0" * 64
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(MvisDbTwinError, match="content hash"):
        solve_from_mvisdb(None, summary=bad, cache_dir=stored["folder"])
    bad.write_text(json.dumps({"mvisdb": {"skipped": "solve not ok"}}), encoding="utf-8")
    with pytest.raises(MvisDbTwinError, match="solve not ok"):
        solve_from_mvisdb(None, summary=bad, cache_dir=stored["folder"])


def test_refusals_say_why(stored, tmp_path):
    path, rid = stored["path"], stored["run_id"]
    with pytest.raises(MvisDbTwinError, match="name the run"):
        solve_from_mvisdb(path)                                    # no "newest run" default
    with pytest.raises(MvisDbTwinError, match="no such run"):
        solve_from_mvisdb(path, rid + 7)
    with pytest.raises(MvisDbTwinError, match="vision_pose"):
        solve_from_mvisdb(path, rid, vision_pose="interp")
    # a run without the stored config (as written before it was recorded), and a cam-only run
    m = DatabaseManager()
    db = m.load(path)
    db.run = Run(CalibChoice.CAM_IMU, status="ok")
    db.estimate_states = estimates_from_cam_imu_result(stored["live"]["r"], state_hz=30.0)
    copy = tmp_path / "copy.mvisdb"
    copy.write_bytes(path.read_bytes())
    old = m.save(db, copy)
    with pytest.raises(MvisDbTwinError, match="stored solve config"):
        solve_from_mvisdb(copy, old)
    # IMU topics of the run differ from the streams the capture stored
    db = m.load(copy, rid)
    cfg = json.loads(json.dumps(db.run.config))
    cfg["imus"][1]["topic"] = "/other_imu"
    db.run = Run(CalibChoice.CAM_IMU, status="ok", config=cfg, config_sha256=config_sha256(cfg),
                 mvis_commit="x")
    db.estimate_states = m.state(copy, rid)
    with pytest.raises(MvisDbTwinError, match="IMU topics"):
        solve_from_mvisdb(copy, m.save(db, copy))


def _stored_with_solve_key(stored, tmp_path, key, value):
    """A copy of the stored run whose solve config also holds `key: value`, written through
    the mvisdb API so the config hash matches (as a run written by an older version)."""
    path, rid = stored["path"], stored["run_id"]
    copy = tmp_path / "copy.mvisdb"
    copy.write_bytes(path.read_bytes())
    m = DatabaseManager()
    db = m.load(copy, rid)
    cfg = json.loads(json.dumps(db.run.config))
    cfg["solve"][key] = value
    db.run = Run(CalibChoice.CAM_IMU, status="ok", config=cfg, config_sha256=config_sha256(cfg),
                 mvis_commit="x")
    db.estimate_states = m.state(copy, rid)
    return copy, m.save(db, copy)


def test_stored_knot_hz_zero_loads(stored, tmp_path):
    """Runs written while solve.knot_hz existed store it; 0 (knots off) still gives a twin."""
    copy, rid = _stored_with_solve_key(stored, tmp_path, "knot_hz", 0.0)
    grab = solve_from_mvisdb(copy, rid)
    assert grab["config"].gravity == stored["live"]["config"].gravity


def test_stored_knot_hz_refused(stored, tmp_path):
    """A run solved with dense pose knots (removed) cannot be redone: refused, not a TypeError."""
    copy, rid = _stored_with_solve_key(stored, tmp_path, "knot_hz", 10)
    with pytest.raises(MvisDbTwinError, match="knot_hz=10"):
        solve_from_mvisdb(copy, rid)


def test_config_for_drops_knot_hz_zero_refuses_positive():
    twin = Twin.load("tests/data/twins/twin_rs.npz")
    base = config_for(twin)
    off = config_for(dataclasses.replace(twin, solve_config={**twin.solve_config, "knot_hz": 0.0}))
    assert off == base
    with pytest.raises(ValueError, match="knot_hz=10"):
        config_for(dataclasses.replace(twin, solve_config={**twin.solve_config, "knot_hz": 10.0}))


# --- the file a run saves next to its summary when no cache folder is set -----------------------

def test_capture_saved_next_to_the_summary_gives_the_same_twin(stored, tmp_path):
    from mvis.cli.main import _save_capture_next_to_summary
    from mvis.core.config import CamImuOutputConfig
    assert CamImuOutputConfig().save_mvisdb is True               # on by default, with an off switch
    live = stored["live"]
    loaded = [dict(frames=[FrameObservations(
                       camera_id=c, timestamp=float(tc), image_size=tuple(cam["image_size"]),
                       observations=[Observation(point_id=int(i), pixel=np.asarray(p, float),
                                                 row=int(p[1])) for i, p in zip(ids, uv)])
                   for tc, ids, uv in zip(cam["t_cam"], cam["ids_list"], cam["uv_list"])])
              for c, cam in enumerate(live["cams"])]
    imus = [dict(name="imu0", topic="/imu0", t=live["t_imu"], w=live["w_m"], a=live["a_m"])] + [
        dict(name=x["name"], topic=tp, t=x["t_imu"], w=x["w_m"], a=x["a_m"])
        for x, tp in zip(live["aux_imus"], IMU_TOPICS[1:])]
    summary = tmp_path / "out" / "cam_imu.json"
    summary.parent.mkdir()
    path = _save_capture_next_to_summary(str(summary), "/data/x.bag", loaded, imus)
    assert path == str(tmp_path / "out" / "cam_imu.mvisdb")

    def attach():
        m = DatabaseManager()
        db = m.load(path)
        cfg = cam_imu_run_config(live["config"], BOARD, live["cams"], CAM_TOPICS, IMU_TOPICS,
                                 live["aux_imus"])
        db.run = Run(CalibChoice.CAM_IMU, status="ok", config=cfg,
                     config_sha256=config_sha256(cfg), mvis_commit=mvis_commit())
        db.estimate_states = estimates_from_cam_imu_result(
            live["r"], state_hz=live["config"].state_hz, board_heights=live["board_points"][:, 2])
        rid = m.save(db, path)
        summary.write_text(json.dumps({"mvisdb": {
            "file": "cam_imu.mvisdb", "relative_to": "summary", "run_id": rid,
            "config_sha256": db.run.config_sha256,
            "content_hash": m.capture_info(path)["content_hash"]}}), encoding="utf-8")
        return m

    attach()
    got = twin_from_mvisdb(None, summary=summary, name="t")       # no cache folder to pass
    _assert_twins_equal(twin_of_solve("t", live), got)
    # a second run into the same folder replaces the file: one run, not two
    assert _save_capture_next_to_summary(str(summary), "/data/x.bag", loaded, imus) == path
    m = attach()
    assert [r["run_id"] for r in m.runs(path)] == [1]


def test_save_failure_does_not_raise(tmp_path):
    from mvis.cli.main import _save_capture_next_to_summary
    blocked = tmp_path / "file"
    blocked.write_text("x", encoding="utf-8")                                       # a file where a folder is needed
    assert _save_capture_next_to_summary(str(blocked / "cam_imu.json"), "x", [], []) is None


def test_output_switch_parses(tmp_path):
    from mvis.core.config import CamImuRunConfig
    p = tmp_path / "c.yaml"
    p.write_text("mode: cam-imu\ninput: {path: x.bag}\noutput: {path: o.json, save_mvisdb: false}\n", encoding="utf-8")
    assert CamImuRunConfig.from_yaml(str(p)).output.save_mvisdb is False


def test_failed_run_drops_the_earlier_saved_file(tmp_path):
    from mvis.cli.main import _drop_saved_capture
    for name in ("cam_imu.mvisdb", "cam_imu.mvisdb-wal", "other.mvisdb"):
        (tmp_path / name).write_bytes(b"x")
    _drop_saved_capture(str(tmp_path / "cam_imu.json"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.mvisdb"]
    _drop_saved_capture(str(tmp_path / "cam_imu.json"))        # nothing there: no error


def test_capture_keeps_the_save_off(tmp_path, monkeypatch):
    """`capture()` is the twin's source itself; its solve must not leave a second file."""
    from mvis.simulation import twin as T
    seen = {}
    monkeypatch.setattr(T, "capture_solve", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(T, "twin_of_solve", lambda name, grab, **kw: name)
    T.capture("examples/regression/tum_vi_raw/cam_imu_imu1.yaml", "t", work_dir=str(tmp_path))
    assert seen["cfg"].output.save_mvisdb is False


def _script(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_twin_records_its_source_and_keeps_it(stored, tmp_path):
    got = Twin.from_mvisdb(stored["path"], stored["run_id"], name="t", vision_pose="imu")
    assert got.source["file"] == stored["path"].name and got.source["run_id"] == stored["run_id"]
    assert set(got.source) == {"file", "run_id", "content_hash", "config_sha256", "mvis_commit"}
    assert len(got.source["content_hash"]) == 64 and len(got.source["config_sha256"]) == 64
    cut = got.window(float(got.t_traj[0]), 2.0)
    cut.save(str(tmp_path / "a.npz"))
    assert Twin.load(str(tmp_path / "a.npz")).source == got.source
    live = twin_of_solve("t", stored["live"])                    # a live solve names no source,
    live.save(str(tmp_path / "b.npz"))                           # and its file keeps the old layout
    assert live.source is None and Twin.load(str(tmp_path / "b.npz")).source is None
    with np.load(str(tmp_path / "b.npz")) as z:
        assert "source" not in json.loads(str(z["meta"]))


def test_export_tool_builds_the_fixture_from_the_file(stored, tmp_path, monkeypatch, capsys):
    noise = dict(sigma_w=9e-4, sigma_a=8e-3, sigma_bg=2e-5, sigma_ba=4e-4)
    live = twin_of_solve("fx", stored["live"], sigma_px=0.26, imu_noise=noise)
    t0 = float(live.t_traj[0]) + 0.5
    monkeypatch.setattr("sys.argv", [
        "export_twin_fixture.py", "--from-mvisdb", str(stored["path"]), "--run",
        str(stored["run_id"]), "--name", "fx", "--t0", repr(t0), "--seconds", "2", "--sigma-px",
        "0.26", "--noise", "9e-4", "8e-3", "2e-5", "4e-4", "--out-dir", str(tmp_path)])
    _script("export_twin_fixture").main()
    got = Twin.load(str(tmp_path / "fx.npz"))
    _assert_twins_equal(live.window(t0, 2.0), got)
    assert got.source["run_id"] == stored["run_id"]
    assert f"run {stored['run_id']}" in capsys.readouterr().out


def test_twin_regression_takes_a_twin_from_a_stored_run(stored, tmp_path, monkeypatch, pilots):
    import shutil
    from pathlib import Path
    tool = _script("run_twin_regression")
    monkeypatch.setattr(tool, "OUT", Path(tmp_path / "out"))
    monkeypatch.setattr(tool, "KNOT_DT", 0.02)
    runs = tmp_path / "runs" / "sim_row"
    runs.mkdir(parents=True)
    shutil.copy(stored["path"], runs / stored["path"].name)
    doc = json.loads(stored["summary"].read_text(encoding="utf-8"))
    doc["mvisdb"]["relative_to"] = "summary"
    (runs / "cam_imu.json").write_text(json.dumps(doc), encoding="utf-8")
    row = "examples/regression/tum_vi_raw/cam_imu_imu1.yaml"       # read only for its cache folder
    dataset, error = tool.capture_job(("sim_row", row, str(tmp_path / "runs")))
    assert error is None, error
    got = Twin.load(str(tool.twin_path("sim_row")))
    live = twin_of_solve("sim_row", stored["live"], noise_from_residuals=True, knot_dt=0.02)
    _assert_twins_equal(pilots[0], pilots[1])           # the same pilot input
    _assert_twins_equal(live, got)
    assert got.source["run_id"] == stored["run_id"]
    dataset, error = tool.capture_job(("missing_row", row, str(tmp_path / "runs")))
    assert error is not None and "missing_row" in error
