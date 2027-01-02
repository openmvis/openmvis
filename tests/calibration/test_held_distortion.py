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
"""estimate.camera.distortion in the camera-only solver: False holds every
coefficient at its seed, a list of names estimates only those."""

import numpy as np
import pytest
import yaml

from mvis.calibration.pipeline_cam import CalibrationPipeline, PipelineConfig
from mvis.core.camera_models import held_dist
from mvis.core.config_parser import parse_config
from mvis.detection.chessboard import Chessboard
from tests.helpers.cam_frames import _IMG, _gen_frames


def test_held_dist():
    assert held_dist("radtan", None) == [] and held_dist("radtan", True) == []
    assert held_dist("radtan", False) == [0, 1, 2, 3]
    assert held_dist("radtan", ["k1"]) == [1, 2, 3] and held_dist("radtan", "k1") == [1, 2, 3]
    assert held_dist("ucm", False) == [0]
    with pytest.raises(ValueError, match="k3"):
        held_dist("radtan", ["k3"])          # radtan has no k3


def _config(tmp_path, rig=None, own=None, initial=None):
    cam = {"camera_id": 0, "topic": "/cam0", "distortion_model": "radtan"}
    if own is not None:
        cam["estimate"] = {"distortion": own}
    if initial is not None:
        cam["initial_intrinsics"], cam["initial_distortion"] = [500, 500, 320, 240], initial
    d = {"cameras": [cam, {"camera_id": 1, "topic": "/cam1", "distortion_model": "kb4"}]}
    if rig is not None:
        d["estimate"] = {"camera": {"distortion": rig}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return PipelineConfig.from_calibration_config(parse_config(str(p)))


def test_config_to_held_indices(tmp_path):
    assert _config(tmp_path).held_distortion == {}
    assert _config(tmp_path, rig=False).held_distortion == {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
    assert _config(tmp_path, rig=False, own=["k1"]).held_distortion == {0: [1, 2, 3], 1: [0, 1, 2, 3]}
    assert _config(tmp_path, own=True, rig=["k1"]).held_distortion == {1: [1, 2, 3]}


def _solve(held, initial=None, intrinsics=True, initial_intrinsics=None):
    board = Chessboard(7, 7, 0.05)
    frames = _gen_frames(board)           # true lens: pinhole, no distortion
    pc = PipelineConfig(max_iterations=10, max_iterations_single=10, distortion_models={0: "radtan"},
                        held_distortion=held, optimize_intrinsics=intrinsics, verbose=False)
    if initial is not None or initial_intrinsics is not None:
        from mvis.core.config import CameraConfig
        pc.camera_configs = [CameraConfig(camera_id=0, initial_distortion=initial,
                                          initial_intrinsics=initial_intrinsics)]
    return CalibrationPipeline(board, pc).run({0: frames}, {0: _IMG}).cameras[0]


def test_held_coefficients_stay_exactly_at_the_seed():
    free = _solve(None)
    assert np.any(np.asarray(free.distortion) != 0)            # unheld: estimated
    cam = _solve({0: [1, 2, 3]})                                 # estimate k1 only
    d = np.asarray(cam.distortion, float)
    assert d[0] != 0 and (d[1:] == 0).all()                      # bit-exact zero seed
    assert abs(cam.intrinsics[0] - free.intrinsics[0]) < 1      # same focal as the free solve
    cam = _solve({0: [0, 1, 2, 3]}, initial=[0.01, -0.02, 0.0, 0.0])
    assert np.asarray(cam.distortion, float).tolist() == [0.01, -0.02, 0.0, 0.0]


def test_intrinsics_false_holds_fx_fy_cx_cy():
    seed = [480.0, 490.0, 330.0, 235.0]
    cam = _solve(None, intrinsics=False, initial_intrinsics=seed)
    assert list(map(float, cam.intrinsics[:4])) == seed           # exactly the seed
    assert np.any(np.asarray(cam.distortion) != 0)                # distortion still estimated
