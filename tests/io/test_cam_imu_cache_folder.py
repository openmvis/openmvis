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
"""The cam-IMU capture file lives in a per-schema subfolder of the cache folder."""
from __future__ import annotations

import hashlib
import os

from mvis.io import cam_imu_loader
from mvis.mvisdb.manager import SCHEMA_VERSION, DatabaseManager
from tests.mvisdb.test_mvisdb_manager import rich_db


def _name(sig="sig"):
    return f"cam_imu_x_bag_{hashlib.md5(sig.encode()).hexdigest()[:8]}"


def test_capture_file_is_kept_in_the_schema_subfolder(tmp_path):
    cache = cam_imu_loader._cache(str(tmp_path), "x.bag", "sig")
    assert str(cache._path) == str(tmp_path / f"schema{SCHEMA_VERSION}" / f"{_name()}.mvisdb")
    assert cam_imu_loader._schema_cache_dir("c", 3) == "c"          # the folder older code uses
    assert cam_imu_loader._cache(None, "x.bag", "sig") is None


def test_older_file_is_copied_once_and_left_alone(tmp_path):
    old = tmp_path / f"{_name()}.mvisdb"
    DatabaseManager().save(rich_db(), old)
    (tmp_path / f"{_name()}.mvisdb.thumbs").mkdir()
    before = old.read_bytes()
    cache = cam_imu_loader._cache(str(tmp_path), "x.bag", "sig")
    assert old.read_bytes() == before
    assert len(DatabaseManager().runs(cache._path)) == 1            # the copy carries the runs
    assert os.path.isdir(f"{cache._path}.thumbs")                   # thumbnails linked
    DatabaseManager().save(rich_db(), cache._path)                  # a second run in the new file
    cam_imu_loader._cache(str(tmp_path), "x.bag", "sig")            # must not copy over it
    assert len(DatabaseManager().runs(cache._path)) == 2
    assert old.read_bytes() == before
    assert not [p.name for p in (tmp_path / f"schema{SCHEMA_VERSION}").iterdir()
                if ".seed" in p.name]                               # no temp file left


def test_cache_lookup_does_not_migrate_an_older_file(tmp_path):
    """Stream-store and cache reads leave an older-schema file as it is."""
    import sqlite3
    from mvis.mvisdb.migrations import current_version
    from mvis.mvisdb.shim import SqliteDetectionCache
    from tests.mvisdb.test_mvisdb_migrations import _v3_file
    path = _v3_file(tmp_path)
    before = path.read_bytes()
    cache = SqliteDetectionCache(str(path))
    assert cache.is_valid("some source", {}) is False      # identity differs: a plain miss
    info = cache._reader.capture_info(path)
    assert info["content_hash"]
    assert path.read_bytes() == before
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    assert current_version(conn) == 3
    conn.close()
