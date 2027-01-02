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
"""The README quick start must run from the public repository: its config may only read files that are published."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples" / "quickstart" / "cam_imu_virig_april_01_lite.yaml"


def test_quickstart_config_reads_only_files_beside_it():
    prior = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["camera_input"]["path"]
    assert prior.startswith("examples/quickstart/"), "examples/regression is not in the public repository"
    assert (ROOT / prior).is_file()
    assert "examples/regression" not in CONFIG.read_text(encoding="utf-8")


def test_readme_quick_start_names_the_config():
    assert "examples/quickstart/cam_imu_virig_april_01_lite.yaml" in (ROOT / "README.md").read_text(encoding="utf-8")
