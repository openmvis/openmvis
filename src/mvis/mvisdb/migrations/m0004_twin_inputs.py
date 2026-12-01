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
"""v4 — the cam-IMU values a twin needs that had no home: per-IMU t_ga and
first-state biases on result_imu, the IMU and vision chi2/dof on run, and a
'board_heights' state variable (solved board shape, one height per board
point). The columns are nullable ADD COLUMNs, so v3 rows stay valid; the
state_var CHECK is widened by a rebuild in place, as in v2."""

VERSION = 4

_COLS = [
    ("run", "imu_chi2_dof", "REAL"), ("run", "cam_chi2_dof", "REAL"),
    ("result_imu", "t_ga", "REAL"), ("result_imu", "b_g0", "BLOB"),
    ("result_imu", "b_a0", "BLOB"),
]

_DDL = """
CREATE TABLE state_var_v4 (
    run_id      INTEGER NOT NULL REFERENCES run(run_id) ON DELETE CASCADE,
    var_type    TEXT NOT NULL CHECK (var_type IN
                  ('T_imu_to_world','v','b_g','b_a','T_board_to_world','landmark_xyz',
                   'T_cam_to_board','board_heights')),
    sensor_type TEXT NOT NULL CHECK (sensor_type IN ('cam','imu','board','world')),
    sensor_id   INTEGER NOT NULL,
    dtype       TEXT NOT NULL,
    shape       TEXT NOT NULL,
    data        BLOB NOT NULL,
    PRIMARY KEY (run_id, var_type, sensor_type, sensor_id)
) WITHOUT ROWID
"""


def up(conn) -> None:
    for table, col, typ in _COLS:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    conn.execute(_DDL)
    conn.execute("INSERT INTO state_var_v4 SELECT * FROM state_var")
    conn.execute("DROP TABLE state_var")
    conn.execute("ALTER TABLE state_var_v4 RENAME TO state_var")
