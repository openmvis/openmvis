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
"""`mvis check` and `validate_config` check board.detection: large_image_threshold,
workers, and the fisheye edge_views block (unknown keys, preset, models, camera keys,
initial models, board type)."""
import yaml

from mvis.core.config import BoardConfig, CalibrationConfig, CameraConfig, DetectionConfig
from mvis.core.config_validator import validate_config
from mvis.detection.fisheye_edge.checks import check_detection
from mvis.doctor.check_config import check_config

KB4 = {"type": "kb4", "params": [400, 400, 640, 512, 0, 0, 0, 0]}


def _ids(found, status):
    return [m for s, _i, m in found if s == status]


def test_defaults_pass():
    assert check_detection(DetectionConfig()) == []
    assert check_detection(DetectionConfig(edge_views={"enabled": True, "preset": "l2pro"})) == []


def test_bad_values_fail():
    f = check_detection(DetectionConfig(large_image_threshold=-5, workers="many"))
    assert len(_ids(f, "fail")) == 2
    f = check_detection(DetectionConfig(edge_views={"enabled": True, "preset": "nope"}))
    assert any("preset" in m for m in _ids(f, "fail"))
    f = check_detection(DetectionConfig(edge_views={
        "enabled": True, "defaults": {"model": {"type": "kb8", "params": [1] * 12},
                                      "image_circle": {"radius": 1550}, "views": {"rings": [60]}},
        "cameras": {2: {"model": {"type": "eucm", "params": [1, 2, 3, 4, 5]}}}}))
    msgs = _ids(f, "fail")
    assert any("kb8" in m for m in msgs) and any("unknown key edge_views.defaults.image_circle" in m for m in msgs)
    assert any("views.rings" in m for m in msgs) and any("eucm needs 6" in m for m in msgs)
    # every board with a fixed geometry takes edge views; feature-mode detectors do not
    f = check_detection(DetectionConfig(edge_views={"enabled": True}), board_type="charuco")
    assert not any("board with a fixed geometry" in m for m in _ids(f, "fail"))
    f = check_detection(DetectionConfig(edge_views={"enabled": True}), board_type="aruco_features")
    assert any("board with a fixed geometry" in m for m in _ids(f, "fail"))


def test_camera_keys_and_init_models():
    det = DetectionConfig(edge_views={"enabled": True, "cameras": {"/cam9": {}, 1: {"enabled": False}}})
    f = check_detection(det, topics=["/cam0", "/cam1"], init_models=[KB4, None])
    assert any("'/cam9'" in m for m in _ids(f, "warn")) and not _ids(f, "fail")
    f = check_detection(DetectionConfig(edge_views={"enabled": True}), topics=["/cam0"],
                        init_models=[None])
    assert any("no initial model" in m for m in _ids(f, "fail"))
    f = check_detection(DetectionConfig(edge_views={"preset": "l2pro"}))
    assert any("enabled is not true" in m for m in _ids(f, "warn"))
    # camera-only: auto uses the settings, so they are checked and nothing warns
    assert check_detection(DetectionConfig(edge_views={"preset": "l2pro"}), camera_only=True) == []
    bad = DetectionConfig(edge_views={"defaults": {"model": {"type": "kb8", "params": [1] * 12}}})
    assert any("kb8" in m for m in _ids(check_detection(bad, camera_only=True), "fail"))
    for v in (1, "yes", None):
        assert any("must be auto" in m for m in _ids(check_detection(DetectionConfig(edge_views={"enabled": v})), "fail"))


def test_validate_config_reports_detection_problems():
    cfg = CalibrationConfig(board=BoardConfig(board_type="apriltag", detection=DetectionConfig(
        edge_views={"enabled": True, "cameras": {"/cam5": {}}, "typo": 1})),
        cameras=[CameraConfig(camera_id=0, topic="/cam0")])
    errs = validate_config(cfg)
    assert any("edge_views.typo" in e for e in errs)
    assert any(e.startswith("WARNING") and "/cam5" in e for e in errs)


def test_mvis_check_on_a_cam_imu_config(tmp_path):
    calib = tmp_path / "init.yaml"
    calib.write_text(yaml.safe_dump({"cam0": {"camera_model": "pinhole", "distortion_model": "equidistant",
                                              "intrinsics": [400, 400, 640, 512],
                                              "distortion_coeffs": [0, 0, 0, 0], "resolution": [1280, 1024],
                                              "rostopic": "/cam0/image_raw"}}), encoding="utf-8")
    (tmp_path / "mav0").mkdir()
    cfg = {"mode": "cam-imu",
           "input": {"format": "euroc", "path": str(tmp_path / "mav0"), "cam_topics": ["/cam0"],
                     "imu_topics": ["/imu0"]},
           "board": {"board_type": "apriltag", "rows": 6, "cols": 6, "tag_size": 0.05,
                     "tag_spacing": 0.3, "tag_family": "t36h11",
                     "detection": {"workers": "auto",
                                   "edge_views": {"enabled": True, "cameras": {"/cam4": {}}}}},
           "camera_input": {"path": str(calib)},
           "output": {"path": str(tmp_path / "out" / "cam_imu.json")}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    found = {f.id: f for f in check_config(str(p))}
    assert found["board.detection.edge_views.cameras"].status == "warn"
    assert "config.unknown_key" not in found
    cfg["board"]["detection"]["edge_views"]["defaults"] = {"veiws": {}}
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert any(f.status == "fail" and "veiws" in f.message for f in check_config(str(p)))


def test_auto_model_and_theta_cap_checked():
    f = check_detection(DetectionConfig(edge_views={
        "enabled": True, "defaults": {"model": {"type": "auto", "fov_deg": 190},
                                      "views": {"theta_max_deg": 200}}}))
    msgs = _ids(f, "fail")
    assert any("'auto' not supported" in m for m in msgs)
    assert any("theta_max_deg" in m for m in msgs)


def test_per_ring_lists_need_matching_rings():
    def fails(views):
        f = check_detection(DetectionConfig(edge_views={"enabled": True, "defaults": {"views": views}}))
        return [m for m in _ids(f, "fail") if "views.n_az" in m]
    assert fails({"n_az": [8, 8]})                              # auto rings: count unknown
    assert fails({"rings_deg": [65, 85, 95], "n_az": [8, 8]})
    assert not fails({"rings_deg": [65, 85], "n_az": [8, 8]})
    assert not fails({"n_az": 8})


def test_preset_file_unknown_keys(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("defaults:\n  views:\n    theta_max: 95\n", encoding="utf-8")
    f = check_detection(DetectionConfig(edge_views={"enabled": True, "preset": str(p)}))
    assert any("theta_max" in m for m in _ids(f, "fail"))


def test_board_fit_and_two_pass_are_tri_state():
    def fails(ev):
        return _ids(check_detection(DetectionConfig(edge_views={"enabled": True, **ev})), "fail")
    for bad in ("yes", 1, "on"):
        assert any("board_fit" in m for m in fails({"defaults": {"choose": {"board_fit": bad}}}))
        assert any("board_fit" in m for m in fails({"cameras": {0: {"choose": {"board_fit": bad}}}}))
    for bad in (2, "on", 1):
        assert any("two_pass" in m for m in fails({"two_pass": bad}))
    for ok in ("auto", True, False):
        assert fails({"two_pass": ok, "defaults": {"choose": {"board_fit": ok}}}) == []


def _cam_only_cfg(tmp_path, edge_views):
    (tmp_path / "imgs").mkdir(exist_ok=True)
    cfg = {"mode": "cam",
           "input": {"cameras": [{"camera_id": 0, "source_type": "images",
                                  "source_path": str(tmp_path / "imgs"),
                                  "distortion_model": "kb4"}]},
           "board": {"board_type": "apriltag", "rows": 6, "cols": 6, "tag_size": 0.05,
                     "tag_spacing": 0.3, "tag_family": "t36h11",
                     "detection": {"edge_views": edge_views}},
           "output": {"path": str(tmp_path / "out" / "calib.yaml")}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {f.id: f for f in check_config(str(p))}


def test_camera_only_two_pass_needs_no_initial_model(tmp_path):
    found = _cam_only_cfg(tmp_path, {"enabled": True})
    assert "board.detection.edge_views.model" not in found
    assert found["board.detection.edge_views"].status == "pass"
    found = _cam_only_cfg(tmp_path, {"enabled": True, "two_pass": False})
    assert found["board.detection.edge_views.model"].status == "fail"
