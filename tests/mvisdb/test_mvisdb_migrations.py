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
"""Migrations runner tests (I1): forward-only, one transaction, injectable."""
from __future__ import annotations

import sqlite3

import pytest

from mvis.mvisdb.manager import (
    SCHEMA_VERSION, DatabaseManager, SchemaTooNewError,
)
from mvis.mvisdb.migrations import apply_migrations, current_version
from tests.helpers.mvisdb_fixtures import make_db


class _M2:
    VERSION = SCHEMA_VERSION + 1

    @staticmethod
    def up(conn):
        conn.execute("ALTER TABLE run ADD COLUMN note TEXT")


class _M3Bad:
    VERSION = SCHEMA_VERSION + 2

    @staticmethod
    def up(conn):
        raise RuntimeError("boom")


def _fresh(tmp_path):
    path = tmp_path / "bag.mvisdb"
    DatabaseManager().save(make_db(), path)
    return path


def test_apply_forward_and_bump(tmp_path):
    path = _fresh(tmp_path)
    conn = sqlite3.connect(path)
    assert current_version(conn) == SCHEMA_VERSION  # fresh files start current
    assert apply_migrations(conn, [_M2]) == SCHEMA_VERSION + 1
    conn.execute("SELECT note FROM run")            # column exists
    assert apply_migrations(conn, [_M2]) == SCHEMA_VERSION + 1  # idempotent
    conn.close()


def test_failed_migration_rolls_back(tmp_path):
    path = _fresh(tmp_path)
    conn = sqlite3.connect(path)
    with pytest.raises(RuntimeError, match="boom"):
        apply_migrations(conn, [_M2, _M3Bad])
    assert current_version(conn) == SCHEMA_VERSION  # ALL of it rolled back
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT note FROM run")
    conn.close()


def test_too_new_file_refused(tmp_path):
    path = _fresh(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE schema_meta SET schema_version = 99")
    conn.commit(); conn.close()
    with pytest.raises(SchemaTooNewError):
        DatabaseManager().load(path)


# --- migration 4 on a real v3 file --------------------------------------------------------------

_V4_COLS = [("run", "imu_chi2_dof"), ("run", "cam_chi2_dof"),
            ("result_imu", "t_ga"), ("result_imu", "b_g0"), ("result_imu", "b_a0")]
_V3_STATE_VAR = """CREATE TABLE state_var_v3 (
    run_id INTEGER NOT NULL REFERENCES run(run_id) ON DELETE CASCADE,
    var_type TEXT NOT NULL CHECK (var_type IN
      ('T_imu_to_world','v','b_g','b_a','T_board_to_world','landmark_xyz','T_cam_to_board')),
    sensor_type TEXT NOT NULL CHECK (sensor_type IN ('cam','imu','board','world')),
    sensor_id INTEGER NOT NULL, dtype TEXT NOT NULL, shape TEXT NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY (run_id, var_type, sensor_type, sensor_id)) WITHOUT ROWID"""
_TABLES = ("run", "result_imu", "result_camera", "state_var", "state_knot", "extrinsic")


def _v3_file(tmp_path):
    """A schema-3 file with one solved run: a fresh file with what migration 4 adds taken out."""
    from tests.mvisdb.test_mvisdb_manager import rich_db
    path = tmp_path / "v3.mvisdb"
    DatabaseManager().save(rich_db(), path)
    conn = sqlite3.connect(path)
    for table, col in _V4_COLS:
        conn.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
    conn.execute(_V3_STATE_VAR)
    conn.execute("INSERT INTO state_var_v3 SELECT * FROM state_var")
    conn.execute("DROP TABLE state_var")
    conn.execute("ALTER TABLE state_var_v3 RENAME TO state_var")
    conn.execute("UPDATE schema_meta SET schema_version = 3")
    conn.commit(); conn.close()
    return path


def _info(conn):
    return {t: conn.execute(f"PRAGMA table_info({t})").fetchall() for t in _TABLES}


def _old_cols(conn):
    """Every table's rows restricted to the columns a v3 file has."""
    new = {t: {c for tt, c in _V4_COLS if tt == t} for t in _TABLES}
    out = {}
    for t in _TABLES:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})") if r[1] not in new[t]]
        out[t] = conn.execute(f"SELECT {', '.join(cols)} FROM {t} ORDER BY 1, 2").fetchall()
    return out


def test_v3_file_migrates_to_the_fresh_layout_with_rows_unchanged(tmp_path):
    from tests.mvisdb.test_mvisdb_manager import rich_db
    path = _v3_file(tmp_path)
    conn = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError):            # v3 has no home for board heights
        conn.execute("INSERT INTO state_var VALUES (1,'board_heights','board',0,'float64','[1]',x'00')")
    before = _old_cols(conn)
    assert sum(len(v) for v in before.values()) > 0
    conn.close()
    m = DatabaseManager()
    assert len(m.runs(path)) == 1                          # the normal open migrates
    conn = sqlite3.connect(path)
    assert current_version(conn) == SCHEMA_VERSION
    assert _old_cols(conn) == before
    fresh_path = tmp_path / "fresh.mvisdb"
    m.save(rich_db(), fresh_path)
    fresh = sqlite3.connect(fresh_path)
    assert _info(conn) == _info(fresh)                     # same columns, order and types
    for table, col in _V4_COLS:                            # old rows read as empty
        assert conn.execute(f"SELECT COUNT({col}) FROM {table}").fetchone()[0] == 0
    conn.close(); fresh.close()
    es = m.state(path, 1)
    assert es.imu_chi2_dof is None and es.board_heights is None


def test_failed_migration_leaves_a_v3_file_at_v3(tmp_path):
    from mvis.mvisdb.migrations import m0004_twin_inputs
    path = _v3_file(tmp_path)
    conn = sqlite3.connect(path)
    before = _info(conn)
    with pytest.raises(RuntimeError, match="boom"):
        apply_migrations(conn, [m0004_twin_inputs, _M3Bad])
    assert current_version(conn) == 3 and _info(conn) == before
    conn.close()
