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
"""Removed config keys (`config_parser._REMOVED_KEYS`): `solve.knot_hz` (dense pose knots,
removed) is ignored with a specific warning, `mvis check` warns rather than fails, and the
field is gone from `CamImuCalibConfig`."""
import pytest

from mvis.core.config import CamImuCalibConfig
from mvis.core.config_parser import parse_cam_imu_config
from mvis.doctor.check_config import check_config


def _cfg(tmp_path, solve):
    p = tmp_path / "c.yaml"
    p.write_text("mode: cam-imu\ninput: {format: euroc, path: /x}\n" + f"solve: {solve}\n", encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("value", [10, 0])
def test_knot_hz_is_ignored_with_a_removed_key_warning(tmp_path, caplog, value):
    with caplog.at_level("WARNING", logger="mvis.core.config_parser"):
        c = parse_cam_imu_config(_cfg(tmp_path, f"{{knot_hz: {value}, state_hz: 12.0}}"))
    assert not hasattr(c.solve, "knot_hz")
    assert c.solve.state_hz == 12.0                       # the rest of the block still parses
    assert f"removed key 'cam_imu.solve.knot_hz' (= {value})" in caplog.text
    assert "dense pose knots were removed" in caplog.text
    assert "unknown key" not in caplog.text


def test_check_config_warns_not_fails(tmp_path):
    found = check_config(_cfg(tmp_path, "{knot_hz: 10}"))
    rem = [f for f in found if f.id == "config.removed_key"]
    assert len(rem) == 1 and rem[0].status == "warn" and "knot_hz" in rem[0].message
    assert not any(f.id == "config.unknown_key" for f in found)


def test_python_callers_get_a_type_error():
    with pytest.raises(TypeError):
        CamImuCalibConfig(knot_hz=1.0)


def test_knot_hz_leaves_no_trace_in_the_parsed_config(tmp_path):
    """A config that sets the removed key parses to the same solve block as one without it.
    This only covers the parser; that the solve itself is unchanged is checked by the
    bitwise state-dump comparison (MVIS_DUMP_STATE + scripts/compare_cam_imu_state.py)."""
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    with_knots = parse_cam_imu_config(_cfg(tmp_path / "a", "{knot_hz: 10, state_hz: 12.0}"))
    without = parse_cam_imu_config(_cfg(tmp_path / "b", "{state_hz: 12.0}"))
    assert with_knots.solve == without.solve


def test_pipeline_has_no_knot_code_path():
    """No state subdivision and no read of the removed key (e.g. a getattr fallback)."""
    import inspect
    from mvis.calibration import pipeline_cam_imu as P
    assert not hasattr(P, "_subdivide_states")
    src = inspect.getsource(P)
    assert "knot_hz" not in src and "split_rows" not in src
