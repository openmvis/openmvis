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
"""Read-only manager: a read never changes the file, its folder or its schema."""
from __future__ import annotations

import hashlib
import os
import sqlite3

import numpy as np
import pytest

from mvis.mvisdb.manager import (
    SCHEMA_VERSION, DatabaseManager, MvisDbError, SchemaTooNewError,
)
from mvis.mvisdb.migrations import current_version
from tests.mvisdb.test_mvisdb_manager import rich_db

V3_COLS = [("result_camera", c) for c in ("rms", "mean_err", "median_err", "p90", "p95", "n_obs")]
V3_COLS.append(("run", "overall_rms"))
V4_COLS = [("run", "imu_chi2_dof"), ("run", "cam_chi2_dof"),
           ("result_imu", "t_ga"), ("result_imu", "b_g0"), ("result_imu", "b_a0")]


def _saved(tmp_path):
    path = tmp_path / "bag.mvisdb"
    DatabaseManager().save(rich_db(), path)
    return path


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_all(m: DatabaseManager, path):
    db = m.load(path, 1)
    return (db.run.description, m.state(path, 1), m.runs(path), m.capture_info(path),
            m.stream_resolutions(path), m.frame_arrays(path, 0))


def _as_v2(path) -> None:
    """Turn a fresh file into a schema-2 one: drop the columns migrations 3 and 4 added."""
    conn = sqlite3.connect(path)
    for table, col in V3_COLS + V4_COLS:
        conn.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
    conn.execute("UPDATE schema_meta SET schema_version = 2")
    conn.commit()
    conn.close()


def test_read_only_reads_leave_file_and_folder_alone(tmp_path):
    path = _saved(tmp_path)
    before, listing = _sha(path), sorted(os.listdir(tmp_path))
    desc, es, runs, info, res, arr = _read_all(DatabaseManager(read_only=True), path)
    assert _sha(path) == before
    assert sorted(os.listdir(tmp_path)) == listing        # no -wal / -shm left behind
    desc2, es2, runs2, info2, res2, arr2 = _read_all(DatabaseManager(), path)
    assert (desc, runs, info, res) == (desc2, runs2, info2, res2)
    np.testing.assert_array_equal(es.base_state.T_imu_to_world, es2.base_state.T_imu_to_world)
    for k in arr:
        np.testing.assert_array_equal(arr[k], arr2[k])


def test_read_only_does_not_migrate_an_older_file(tmp_path):
    path = _saved(tmp_path)
    _as_v2(path)
    before = _sha(path)
    m = DatabaseManager(read_only=True)
    es = m.state(path, 1)
    assert es.sensor_states[0].intrinsics.intrinsics[0] == 500.0
    assert es.overall_rms is None                         # a column the file lacks reads as None
    assert _sha(path) == before
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    assert current_version(conn) == 2
    conn.close()
    DatabaseManager().runs(path)                          # the writable open still migrates
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    assert current_version(conn) == SCHEMA_VERSION
    conn.close()


@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0,   # no geteuid on Windows
                    reason="root ignores file modes")
def test_read_only_works_on_a_read_only_folder(tmp_path):
    folder = tmp_path / "published"
    folder.mkdir()
    path = _saved(folder)
    os.chmod(path, 0o444)
    os.chmod(folder, 0o555)
    try:
        assert len(DatabaseManager(read_only=True).runs(path)) == 1
    finally:
        os.chmod(folder, 0o755)


def test_read_only_sees_commits_still_in_the_wal(tmp_path):
    path = _saved(tmp_path)
    writer = sqlite3.connect(path)                        # kept open: the commit stays in the -wal
    writer.execute("UPDATE run SET description = 'from the wal' WHERE run_id = 1")
    writer.commit()
    try:
        assert DatabaseManager(read_only=True).runs(path)[0]["description"] == "from the wal"
    finally:
        writer.close()


def test_read_only_refuses_to_save(tmp_path):
    path = _saved(tmp_path)
    with pytest.raises(MvisDbError, match="read-only"):
        DatabaseManager(read_only=True).save(rich_db(), path)
    with pytest.raises(MvisDbError, match="read-only"):
        DatabaseManager(read_only=True).save(rich_db(), tmp_path / "new.mvisdb")
    assert not (tmp_path / "new.mvisdb").exists()


def test_read_only_still_refuses_a_newer_file(tmp_path):
    path = _saved(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE schema_meta SET schema_version = 99")
    conn.commit()
    conn.close()
    with pytest.raises(SchemaTooNewError):
        DatabaseManager(read_only=True).runs(path)


def test_shared_read_only_sees_a_writer_and_keeps_the_file(tmp_path):
    """shared=True reads through sqlite's locking: correct next to a live writer."""
    path = _saved(tmp_path)
    before = _sha(path)
    m = DatabaseManager(read_only=True, shared=True)
    assert len(m.runs(path)) == 1
    assert _sha(path) == before
    DatabaseManager().save(rich_db(), path)               # another process attaches a run
    assert len(m.runs(path)) == 2
    with pytest.raises(MvisDbError, match="read-only"):
        m.save(rich_db(), path)
