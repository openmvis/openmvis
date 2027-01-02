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
"""ROS1 bag → ROS2/mcap twin via the rosbags conversion API.

`convert_rosbag_to_mcap` writes a rosbag2 folder (metadata.yaml + .mcap), as the catalog
conversion always has. `write_mcap_file` writes the hosted form: one `.mcap` file that opens
without metadata.yaml, checked message by message against its source (`verify_mcap_file`)."""
from __future__ import annotations

import json
import shutil
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from mvis.io.fileutil import compute_sha256

# fields a ROS 1 message has and its ROS 2 conversion drops (std_msgs/Header.seq)
ROS1_ONLY_FIELDS = frozenset({"seq"})

# message types some hosted bags carry with an empty definition. realsense2_camera 2.x
# IMUInfo (no header; MD5 a02adb3a99530b11ba18a16f40f9512a): the VI-Rig T265 imu_info topics.
KNOWN_ROS1_TYPES = {
    "realsense2_camera/msg/IMUInfo":
        "string frame_id\nfloat64[12] data\nfloat64[3] noise_variances\nfloat64[3] bias_variances\n",
}


@contextmanager
def _known_definitions():
    """While open, an empty message definition of a KNOWN_ROS1_TYPES type is read as the
    known one (rosbags' AnyReader has no hook for this; its hash check still runs)."""
    # shortcut: patches rosbags' module global for the duration; not thread-safe (one CLI run).
    import rosbags.highlevel.anyreader as ar
    orig = ar.get_types_from_msg

    def fill(text, name):
        return orig(KNOWN_ROS1_TYPES.get(name, text) if not text.strip() else text, name)
    ar.get_types_from_msg = fill
    try:
        yield
    finally:
        ar.get_types_from_msg = orig


def convert_rosbag_to_mcap(input_bag: str | Path,
                           output_mcap: str | Path | None = None) -> Path:
    """Emit an mcap twin next to ``input_bag`` (or at ``output_mcap``)."""
    from rosbags.convert import convert  # lazy: optional extra (CI smoke)
    input_bag = Path(input_bag)
    destination = Path(output_mcap) if output_mcap \
        else input_bag.with_suffix(".mcap")
    if destination.exists():
        return destination
    convert(srcs=[input_bag], dst=destination, dst_storage="mcap",
            dst_version=8, compress=None, compress_mode="file",
            default_typestore=None, typestore=None,
            exclude_topics=[], include_topics=[],
            exclude_msgtypes=[], include_msgtypes=[])
    return destination


def write_mcap_file(input_bag: str | Path, output_mcap: str | Path | None = None) -> Path:
    """One-file ROS 2 twin of a ROS 1 bag: `<bag stem>.mcap` (or `output_mcap`), every topic,
    uncompressed. Stops if the target exists. Verifies the file against the bag and writes
    `<mcap>.json` beside it (source and file SHA-256, rosbags version, type and count per
    topic); a file that fails the check is removed."""
    from rosbags.convert import convert
    src = Path(input_bag)
    dst = Path(output_mcap) if output_mcap else src.with_suffix(".mcap")
    if dst.exists():
        raise FileExistsError(f"{dst} exists; remove it first")
    part = dst.with_name(dst.name + ".part")          # rosbags writes a folder here
    if part.exists():
        shutil.rmtree(part)
    try:
        with _known_definitions():
            convert(srcs=[src], dst=part, dst_storage="mcap", dst_version=8, compress=None,
                    compress_mode="file", default_typestore=None, typestore=None,
                    exclude_topics=[], include_topics=[], exclude_msgtypes=[],
                    include_msgtypes=[])
        inner = sorted(part.glob("*.mcap"))
        if len(inner) != 1:
            raise RuntimeError(f"{part}: expected one .mcap file, found {len(inner)}")
        inner[0].rename(dst)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    try:
        topics = verify_mcap_file(src, dst)
    except BaseException:            # Ctrl-C too: never leave an unchecked file under the final name
        dst.unlink(missing_ok=True)
        raise
    side = {"source": src.name, "source_sha256": compute_sha256(src), "file": dst.name,
            "sha256": compute_sha256(dst), "bytes": dst.stat().st_size,
            "rosbags": version("rosbags"), "topics": topics, "verified": True}
    Path(f"{dst}.json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    return dst


def verify_mcap_file(input_bag: str | Path, mcap_file: str | Path) -> dict:
    """Check a one-file ROS 2 twin against its ROS 1 bag; raises ValueError on the first
    difference. Read with the `mcap` library alone (no metadata.yaml): same topics, ROS 2
    names of the same types, same messages per topic in order, same record times, and every
    field equal after decoding (arrays byte for byte; Header.seq is not in ROS 2), CDR
    little-endian. Returns {topic: {"type", "count"}}."""
    from mcap.reader import make_reader
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    with _known_definitions(), AnyReader([Path(input_bag)]) as bag, open(mcap_file, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        if summary is None:
            raise ValueError(f"{mcap_file}: no summary section")
        mtypes = {}
        store = get_typestore(Stores.EMPTY)
        for sch in summary.schemas.values():
            if sch.encoding != "ros2msg":
                raise ValueError(f"{mcap_file}: schema {sch.name} is {sch.encoding!r}")
            store.register(get_types_from_msg(sch.data.decode(), sch.name))
        for ch in summary.channels.values():
            if ch.message_encoding != "cdr":
                raise ValueError(f"{ch.topic}: message encoding {ch.message_encoding!r}")
            mtypes[ch.topic] = summary.schemas[ch.schema_id].name
        btypes = {c.topic: c.msgtype for c in bag.connections}
        if btypes != mtypes:
            raise ValueError(f"topics or types differ: bag {btypes} vs mcap {mtypes}")

        counts = defaultdict(int)
        qa, qb = defaultdict(deque), defaultdict(deque)
        stream_b = reader.iter_messages(log_time_order=True)

        def check(topic):
            while qa[topic] and qb[topic]:
                (ta, ra), (tb, rb) = qa[topic].popleft(), qb[topic].popleft()
                n = counts[topic]
                if ta != tb:
                    raise ValueError(f"{topic} #{n}: record time {ta} vs {tb}")
                if rb[:2] != b"\x00\x01":
                    raise ValueError(f"{topic} #{n}: not little-endian CDR")
                t = btypes[topic]
                _same(bag.typestore.deserialize_ros1(ra, t), store.deserialize_cdr(rb, t),
                      f"{topic} #{n}")
                counts[topic] += 1

        for conn, ts, raw in bag.messages():
            qa[conn.topic].append((ts, raw))
            check(conn.topic)
            nxt = next(stream_b, None)
            if nxt is not None:
                _, ch, msg = nxt
                qb[ch.topic].append((msg.log_time, msg.data))
                check(ch.topic)
        for _, ch, msg in stream_b:
            qb[ch.topic].append((msg.log_time, msg.data))
            check(ch.topic)
        left = {t: (len(qa[t]), len(qb[t])) for t in set(qa) | set(qb) if qa[t] or qb[t]}
        if left:
            raise ValueError(f"message counts differ (bag, mcap left over): {left}")
    return {t: {"type": btypes[t], "count": counts[t]} for t in sorted(btypes)}


def _same(a, b, where: str) -> None:
    """Field-by-field equality of a decoded ROS 1 and ROS 2 message."""
    if is_dataclass(a):
        fa = {f.name for f in fields(a)}
        fb = {f.name for f in fields(b)} if is_dataclass(b) else set()
        if not is_dataclass(b) or fb - fa or (fa - fb) - ROS1_ONLY_FIELDS:
            raise ValueError(f"{where}: fields differ {sorted(fa)} vs {sorted(fb)}")
        for name in fa & fb:
            _same(getattr(a, name), getattr(b, name), f"{where}.{name}")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError(f"{where}: arrays differ")
    elif isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            raise ValueError(f"{where}: lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    elif type(a) is not type(b) or a != b:
        if not (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)):
            raise ValueError(f"{where}: {a!r} vs {b!r}")
