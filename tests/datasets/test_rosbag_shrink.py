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
"""`mvis datasets shrink`: a smaller ROS1 bag that keeps the frames the cam-IMU solver puts
vision factors on (its start values and states read every frame, so thinning can move a result).

Tiny synthetic bags: one free-running camera, a stereo pair whose stamps jitter against each
other, one IMU over the whole recording and one unrelated topic.
"""
import argparse
import json

import numpy as np
import pytest
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

import mvis
from mvis.calibration.pipeline_cam_imu import _decimate
from mvis.datasets.cli import add_datasets_subparser
from mvis.datasets.converters import rosbag_shrink
from mvis.datasets.converters.rosbag_shrink import _select, shrink_rosbag
from mvis.io.cam_imu_loader import read_imu_only
from mvis.io.image_decode import ros_image_to_gray
from mvis.io.ros_stamp import header_stamp_s
from mvis.io.rosbag_reader import open_bag
from mvis.io.segment_select import select_motion_window

TS = get_typestore(Stores.ROS1_NOETIC)
Header = TS.types["std_msgs/msg/Header"]
Time = TS.types["builtin_interfaces/msg/Time"]
Image = TS.types["sensor_msgs/msg/Image"]
Imu = TS.types["sensor_msgs/msg/Imu"]
Vec = TS.types["geometry_msgs/msg/Vector3"]
Quat = TS.types["geometry_msgs/msg/Quaternion"]
String = TS.types["std_msgs/msg/String"]

MONO, LEFT, RIGHT, IMU, NOTE = "/mono/image_raw", "/left/image_raw", "/right/image_raw", "/imu", "/note"
IMAGE_TOPICS = (MONO, LEFT, RIGHT)
T0 = 1_600_000_000 * 10**9
LATENCY = 7_000_000            # record time is later than the header stamp, as on a live recording
SEGMENT = 4.0                  # s; the IMU is busiest in [10, 14) s of its 20 s
WINDOW = (T0 / 1e9 + 10.0, T0 / 1e9 + 14.0)
H, W = 6, 8


def _header(ns, seq=0):
    return Header(seq=seq, stamp=Time(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="x")


def _image(ns, seq, encoding="mono8"):
    depth = np.uint16 if encoding == "mono16" else np.uint8
    channels = 3 if encoding in ("rgb8", "bgr8") else 1
    pixels = np.random.default_rng(ns % 2**32).integers(0, 256, (H, W * channels)).astype(depth)
    return Image(header=_header(ns, seq), height=H, width=W, encoding=encoding, is_bigendian=0,
                 step=pixels.strides[0], data=np.frombuffer(pixels.tobytes(), np.uint8))


def _imu(ns, seq):
    t = (ns - T0) / 1e9
    busy = 5.0 if 10.0 <= t < 14.0 else 0.2
    w = Vec(x=busy * np.sin(9 * t), y=busy * np.cos(7 * t), z=0.1)
    a = Vec(x=busy * np.sin(5 * t), y=0.0, z=9.81)
    return Imu(header=_header(ns, seq), orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0),
               orientation_covariance=np.zeros(9), angular_velocity=w,
               angular_velocity_covariance=np.zeros(9), linear_acceleration=a,
               linear_acceleration_covariance=np.zeros(9))


def _stamps(start_s, stop_s, jitter_ms, seed):
    """30 Hz header stamps (ns) with a uniform jitter of +-jitter_ms."""
    base = np.arange(start_s, stop_s, 1 / 30.0)
    jitter = np.random.default_rng(seed).uniform(-jitter_ms, jitter_ms, len(base)) * 1e-3
    return [T0 + int(round((b + j) * 1e9)) for b, j in zip(base, jitter)]


@pytest.fixture
def source(tmp_path):
    """mono: 8-16 s; left/right: 9-15 s, stamps up to 6 ms apart; IMU 50 Hz over 0-20 s."""
    return _write_source(tmp_path / "full.bag")


def _write_source(path, encoding="mono8"):
    records = []                                   # (record time, topic, message)
    for topic, stamps in ((MONO, _stamps(8.0, 16.0, 1.0, 1)), (LEFT, _stamps(9.0, 15.0, 3.0, 2)),
                          (RIGHT, _stamps(9.0, 15.0, 3.0, 3))):
        records += [(ns + LATENCY, topic, _image(ns, i, encoding)) for i, ns in enumerate(stamps)]
    records += [(T0 + i * 20_000_000 + LATENCY, IMU, _imu(T0 + i * 20_000_000, i)) for i in range(1001)]
    records += [(T0 + i * 10**9, NOTE, String(data=f"note {i}")) for i in range(20)]
    with Writer(path) as w:
        conns = {t: w.add_connection(t, Image.__msgtype__, typestore=TS, callerid="/camera_driver")
                 for t in IMAGE_TOPICS}
        conns[IMU] = w.add_connection(IMU, Imu.__msgtype__, typestore=TS, callerid="/imu_driver", latching=1)
        conns[NOTE] = w.add_connection(NOTE, String.__msgtype__, typestore=TS)
        for t_ns, topic, msg in sorted(records, key=lambda r: r[0]):
            w.write(conns[topic], t_ns, TS.serialize_ros1(msg, msg.__msgtype__))
    return path


def _messages(bag, topics=None):
    """{topic: [(record time, raw bytes)]} plus the connections of the bag."""
    out = {}
    with Reader(bag) as r:
        for conn, t_ns, raw in r.messages():
            if topics is None or conn.topic in topics:
                out.setdefault(conn.topic, []).append((t_ns, bytes(raw)))
        conns = {c.topic: c for c in r.connections}
    return out, conns


def _image_stamps(bag):
    msgs, _ = _messages(bag, IMAGE_TOPICS)
    return {t: np.array([header_stamp_s(raw, t_ns) for t_ns, raw in m]) for t, m in msgs.items()}


def _in_window(t, window=WINDOW):
    return t[(t >= window[0]) & (t <= window[1])]


def test_other_messages_and_raw_images_are_copied_byte_for_byte(source, tmp_path):
    out = tmp_path / "lite.bag"
    shrink_rosbag(source, out, window=WINDOW, rate=5.0)
    src, src_conns = _messages(source)
    dst, dst_conns = _messages(out)
    for topic in (IMU, NOTE):
        assert dst[topic] == src[topic]            # count, record time and bytes, whole recording
    for topic in (*IMAGE_TOPICS, IMU, NOTE):
        a, b = src_conns[topic], dst_conns[topic]
        assert (b.msgtype, b.msgdef.data, b.digest, b.ext.callerid, b.ext.latching) == \
               (a.msgtype, a.msgdef.data, a.digest, a.ext.callerid, a.ext.latching)
    for topic in IMAGE_TOPICS:
        assert 0 < len(dst[topic]) < len(src[topic])
        assert set(dst[topic]) <= set(src[topic])  # each kept frame: same record time, same bytes


def test_no_options_copies_the_recording(source, tmp_path):
    info = shrink_rosbag(source, tmp_path / "copy.bag", hash_source=False)
    assert _messages(tmp_path / "copy.bag")[0] == _messages(source)[0]
    assert info["window"] is None
    assert all(t["frames_kept"] == t["frames_in"] for t in info["topics"].values())


def test_thinning_keeps_what_the_solver_keeps_and_thinning_again_keeps_all(source, tmp_path):
    out = tmp_path / "lite.bag"
    shrink_rosbag(source, out, window=WINDOW, topic_rates={MONO: 4.0})
    full, lite = _image_stamps(source), _image_stamps(out)
    window_frames = _in_window(full[MONO])
    np.testing.assert_array_equal(lite[MONO], window_frames[_decimate(window_frames, 4.0)])
    assert _decimate(lite[MONO], 4.0).all()        # the solver's own thinning drops nothing more
    for topic in (LEFT, RIGHT):                    # no cap: every frame of the window
        np.testing.assert_array_equal(lite[topic], _in_window(full[topic]))
    again = tmp_path / "again.bag"
    shrink_rosbag(out, again, window=WINDOW, topic_rates={MONO: 4.0})
    assert _messages(again)[0] == _messages(out)[0]


def test_stereo_topics_with_the_same_cap_stay_paired(source, tmp_path):
    out = tmp_path / "lite.bag"
    info = shrink_rosbag(source, out, window=WINDOW, topic_rates={LEFT: 4.0, RIGHT: 4.0})
    full, lite = _image_stamps(source), _image_stamps(out)
    assert np.abs(full[LEFT] - full[RIGHT]).max() > 3e-3          # the jitter is real
    left_frames = _in_window(full[LEFT])
    np.testing.assert_array_equal(lite[LEFT], left_frames[_decimate(left_frames, 4.0)])
    kept_left = np.flatnonzero(np.isin(full[LEFT], lite[LEFT]))
    kept_right = np.flatnonzero(np.isin(full[RIGHT], lite[RIGHT]))
    np.testing.assert_array_equal(kept_right, kept_left)          # the same exposures
    assert _decimate(lite[RIGHT], 4.0).all()
    assert info["topics"][RIGHT]["frames_kept"] == info["topics"][LEFT]["frames_kept"] == len(kept_left)
    assert info["topics"][MONO]["frames_kept"] == len(_in_window(full[MONO]))


def test_margin_keeps_image_time_around_the_window(source, tmp_path):
    out = tmp_path / "lite.bag"
    shrink_rosbag(source, out, window=WINDOW, margin=0.5, rate=4.0)
    full, lite = _image_stamps(source), _image_stamps(out)
    wide = (WINDOW[0] - 0.5, WINDOW[1] + 0.5)
    for topic in IMAGE_TOPICS:
        assert lite[topic].min() < WINDOW[0] and lite[topic].max() > WINDOW[1]
        assert lite[topic].min() >= wide[0] - 0.02 and lite[topic].max() <= wide[1] + 0.02
    inside = _in_window(lite[MONO])                # the window part is still the solver's choice
    window_frames = _in_window(full[MONO])
    np.testing.assert_array_equal(inside, window_frames[_decimate(window_frames, 4.0)])
    assert _decimate(lite[MONO], 4.0).all()


@pytest.mark.parametrize("encoding", ["mono8", "mono16", "bgr8", "rgb8"])
def test_png_gives_the_same_pixels_in_the_mvis_reader(encoding, tmp_path):
    source = _write_source(tmp_path / "full.bag", encoding)
    out = tmp_path / "png.bag"
    shrink_rosbag(source, out, window=WINDOW, rate=5.0, codec="png")

    def read(bag):
        reader, deserialize = open_bag(bag)
        frames = {}
        with reader as r:
            for conn, t_ns, raw in r.messages():
                if conn.topic in IMAGE_TOPICS:
                    msg = deserialize(raw, conn.msgtype)
                    frames[(conn.topic, t_ns, header_stamp_s(raw, t_ns))] = (
                        conn.msgtype, ros_image_to_gray(msg, conn.topic, set()), getattr(msg, "format", None))
        return frames

    full, lite = read(source), read(out)
    assert lite and set(lite) < set(full)           # same topic, record time and header stamp
    for key, (msgtype, pixels, fmt) in lite.items():
        assert msgtype == "sensor_msgs/msg/CompressedImage"
        assert fmt == f"{encoding}; png compressed " + ("bgr8" if encoding in ("bgr8", "rgb8") else "")
        np.testing.assert_array_equal(pixels, full[key][1])
    other = _messages(out, (IMU, NOTE))[0]
    assert other == _messages(source, (IMU, NOTE))[0]


def test_jpeg_writes_compressed_images(source, tmp_path):
    out = tmp_path / "jpeg.bag"
    info = shrink_rosbag(source, out, rate=5.0, codec="jpeg", jpeg_quality=100)
    reader, deserialize = open_bag(out)
    with reader as r:
        conn, _t, raw = next(m for m in r.messages() if m[0].topic == MONO)
        msg = deserialize(raw, conn.msgtype)
    assert msg.format == "mono8; jpeg compressed " and bytes(msg.data[:3]) == b"\xff\xd8\xff"
    assert info["codec"] == "jpeg" and info["jpeg_quality"] == 100


def test_jpeg_keeps_colour(tmp_path):
    import cv2
    out = tmp_path / "jpeg.bag"
    shrink_rosbag(_write_source(tmp_path / "colour.bag", "bgr8"), out, codec="jpeg")
    reader, deserialize = open_bag(out)
    with reader as r:
        conn, _t, raw = next(m for m in r.messages() if m[0].topic == MONO)
        msg = deserialize(raw, conn.msgtype)
    assert msg.format == "bgr8; jpeg compressed bgr8"
    assert cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED).shape == (H, W, 3)


def test_window_auto_is_the_motion_window_of_source_and_output(source, tmp_path):
    out = tmp_path / "lite.bag"
    info = shrink_rosbag(source, out, window="auto", segment_length=SEGMENT, rate=5.0)
    expect = select_motion_window(read_imu_only(source, [IMU]), SEGMENT)
    assert expect == pytest.approx((T0 / 1e9 + 10.0, T0 / 1e9 + 14.0))
    assert tuple(info["window"]) == expect
    assert select_motion_window(read_imu_only(out, [IMU]), SEGMENT) == expect
    stamps = _image_stamps(out)[MONO]
    assert stamps.min() >= expect[0] and stamps.max() <= expect[1]


def test_window_auto_needs_a_long_enough_recording(source, tmp_path):
    with pytest.raises(ValueError, match="shorter"):
        shrink_rosbag(source, tmp_path / "lite.bag", window="auto", segment_length=80.0)
    assert not (tmp_path / "lite.bag").exists()


def test_never_overwrites_and_removes_a_partial_output(source, tmp_path):
    out = tmp_path / "lite.bag"
    out.write_bytes(b"keep me")
    with pytest.raises(Exception, match="exist"):
        shrink_rosbag(source, out)
    assert out.read_bytes() == b"keep me"
    with pytest.raises(Exception, match="exist"):
        shrink_rosbag(source, source)
    bayer = _write_source(tmp_path / "bayer.bag", "bayer_rggb8")
    failed = tmp_path / "failed.bag"
    with pytest.raises(ValueError, match="bayer_rggb8"):   # fails at the first image, after the file exists
        shrink_rosbag(bayer, failed, codec="png")
    assert not failed.exists() and not (tmp_path / "failed.bag.shrink.json").exists()


def test_bad_arguments_are_refused_before_anything_is_written(source, tmp_path):
    out = tmp_path / "lite.bag"
    for kwargs, match in (({"codec": "webp"}, "codec"), ({"topic_rates": {"/nope": 4.0}}, "/nope"),
                          ({"window": (5.0, 1.0)}, "window"), ({"rate": -1.0}, "rate")):
        with pytest.raises(ValueError, match=match):
            shrink_rosbag(source, out, **kwargs)
    assert not out.exists()


def test_sidecar_records_source_and_result(source, tmp_path):
    import hashlib
    out = tmp_path / "lite.bag"
    info = shrink_rosbag(source, out, window=WINDOW, margin=0.25, rate=10.0, topic_rates={MONO: 4.0})
    assert json.loads((tmp_path / "lite.bag.shrink.json").read_text(encoding="utf-8")) == info
    assert info["source"] == {"name": source.name, "size_bytes": source.stat().st_size,
                              "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    assert info["output"] == {"name": "lite.bag", "size_bytes": out.stat().st_size}
    assert str(tmp_path) not in json.dumps(info)             # no local path in a file that is published
    assert info["mvis_version"] == mvis.__version__
    assert info["window"] == list(WINDOW) and info["margin"] == 0.25 and info["codec"] == "raw"
    assert info["topics"][MONO]["rate_hz"] == 4.0 and info["topics"][LEFT]["rate_hz"] == 10.0
    stamps = _image_stamps(out)
    for topic in IMAGE_TOPICS:
        assert info["topics"][topic]["frames_in"] == (240 if topic == MONO else 180)
        assert info["topics"][topic]["frames_kept"] == len(stamps[topic])
    assert shrink_rosbag(source, tmp_path / "nohash.bag", hash_source=False)["source"]["sha256"] is None


def _parse(argv):
    parser = argparse.ArgumentParser()
    add_datasets_subparser(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


def test_cli_shrink(source, tmp_path, capsys):
    out = tmp_path / "cli.bag"
    args = _parse(["datasets", "shrink", "--in", str(source), "--out", str(out),
                   "--window", f"{WINDOW[0]!r},{WINDOW[1]!r}", "--margin", "0.1", "--rate", "10",
                   "--topic-rate", f"{LEFT}=4", "--topic-rate", f"{RIGHT}=4", "--codec", "png",
                   "--png-level", "1", "--no-hash"])
    assert args.func(args) == 0
    info = json.loads((tmp_path / "cli.bag.shrink.json").read_text(encoding="utf-8"))
    assert info["window"] == list(WINDOW) and info["margin"] == 0.1 and info["codec"] == "png"
    assert info["png_level"] == 1 and info["source"]["sha256"] is None
    assert {t: v["rate_hz"] for t, v in info["topics"].items()} == {MONO: 10.0, LEFT: 4.0, RIGHT: 4.0}
    assert str(out) in capsys.readouterr().out
    auto = _parse(["datasets", "shrink", "--in", str(source), "--out", str(tmp_path / "auto.bag"),
                   "--window", "auto", "--segment-length", "4"])
    assert auto.func(auto) == 0
    assert json.loads((tmp_path / "auto.bag.shrink.json").read_text(encoding="utf-8"))["window"] == pytest.approx(list(WINDOW))


def test_cli_shrink_needs_both_paths_and_export_recipes_keeps_its_default(source, tmp_path):
    with pytest.raises(SystemExit):
        args = _parse(["datasets", "shrink", "--in", str(source)])
        args.func(args)
    with pytest.raises(SystemExit):
        _parse(["datasets", "shrink", "--in", str(source), "--out", "x.bag", "--topic-rate", "nonsense"])
    out = tmp_path / "taken.bag"
    out.write_bytes(b"keep me")
    args = _parse(["datasets", "shrink", "--in", str(source), "--out", str(out)])
    with pytest.raises(SystemExit, match="exists"):                # a message, not a traceback
        args.func(args)
    assert out.read_bytes() == b"keep me"
    assert _parse(["datasets", "export-recipes"]).out is None      # run_datasets_command falls back to "recipes"


# --- the selection rule itself, on stamps (no bag) ---

def test_select_window_ends_are_inside():
    t = np.array([0.9, 1.0, 1.5, 2.0, 2.1])
    np.testing.assert_array_equal(_select({"a": t}, {"a": None}, (1.0, 2.0), 0.0)["a"],
                                  [False, True, True, True, False])      # the loader's lo <= t <= hi
    # thinning starts AT a frame stamped exactly on the window start
    np.testing.assert_array_equal(_select({"a": t}, {"a": 1.0}, (1.0, 2.0), 0.0)["a"],
                                  [False, True, False, True, False])


def test_select_threshold_is_three_quarters_of_the_period_inclusive():
    cap = {"a": 3.0}                                                     # 0.75 / 3 = 0.25 s exactly
    assert _select({"a": np.array([0.0, 0.25, 0.5])}, cap, None, 0.0)["a"].all()
    np.testing.assert_array_equal(_select({"a": np.array([0.0, 0.24, 0.5])}, cap, None, 0.0)["a"],
                                  [True, False, True])                   # 0.24 > 0.70 / 3, still dropped


def _stereo(n=300, seed=4):
    """30 Hz pair: the right stamp is 1.7-6.5 ms after the left one, as on a T265."""
    rng = np.random.default_rng(seed)
    left = np.arange(n) / 30.0 + rng.uniform(-1e-3, 1e-3, n)
    return left, left + rng.uniform(1.7e-3, 6.5e-3, n)


def test_select_pairs_synchronised_topics_where_their_own_rules_differ():
    left, right = _stereo()
    stamps, caps = {"l": left, "r": right}, {"l": 20.0, "r": 20.0}
    keep = _select(stamps, caps, None, 0.0)
    own = _decimate(right, 20.0)
    assert (own != keep["l"]).any()                                      # alone, right picks other exposures
    np.testing.assert_array_equal(keep["l"], _decimate(left, 20.0))
    np.testing.assert_array_equal(keep["r"], keep["l"])


def test_select_partner_missing_beyond_half_a_period_is_not_replaced():
    left, right = _stereo()
    keep_l = _decimate(left, 4.0)
    lost = np.flatnonzero(keep_l)[5]                                     # right dropped this exposure
    keep = _select({"l": left, "r": np.delete(right, lost)}, {"l": 4.0, "r": 4.0}, None, 0.0)
    np.testing.assert_array_equal(keep["l"], keep_l)
    np.testing.assert_array_equal(keep["r"], np.delete(keep_l, lost))    # one fewer, no neighbour instead


@pytest.mark.parametrize("first", ["stereo", "free"])
def test_select_unsynchronised_camera_with_the_same_cap_follows_its_own_rule(first):
    left, right = _stereo()
    free = np.arange(0.004, 10.0, 1 / 29.5)                              # another clock: drifts through the pair
    stamps = {"free": free, "l": left, "r": right} if first == "free" else {"l": left, "r": right, "free": free}
    for hz in (4.0, 6.0, 10.0):
        keep = _select(stamps, dict.fromkeys(stamps, hz), (2.0, 8.0), 0.0)
        for topic in ("free", "l"):
            inside = np.flatnonzero((stamps[topic] >= 2.0) & (stamps[topic] <= 8.0))
            np.testing.assert_array_equal(np.flatnonzero(keep[topic]),
                                          inside[_decimate(stamps[topic][inside], hz)])
            assert _decimate(stamps[topic][keep[topic]], hz).all()       # the solver drops nothing more
        np.testing.assert_array_equal(keep["r"], keep["l"])              # the real pair stays a pair


def test_sidecar_says_what_a_second_thinning_keeps(source, tmp_path, capsys):
    """At 7.5 Hz the threshold is 3 whole frames, so the stereo jitter puts paired frames under it."""
    out = tmp_path / "lite.bag"
    args = _parse(["datasets", "shrink", "--in", str(source), "--out", str(out), "--no-hash",
                   "--topic-rate", f"{LEFT}=7.5", "--topic-rate", f"{RIGHT}=7.5"])
    assert args.func(args) == 0
    topics = json.loads((tmp_path / "lite.bag.shrink.json").read_text(encoding="utf-8"))["topics"]
    lite = _image_stamps(out)
    assert topics[LEFT]["paired_with"] is None and topics[RIGHT]["paired_with"] == LEFT
    assert topics[LEFT]["rethin_keeps"] == topics[LEFT]["frames_kept"]
    assert topics[RIGHT]["rethin_keeps"] == int(_decimate(lite[RIGHT], 7.5).sum()) < topics[RIGHT]["frames_kept"]
    assert "rethin_keeps" not in topics[MONO]                            # no cap
    printed = capsys.readouterr().out
    assert f"warning: {RIGHT}" in printed and f"warning: {LEFT}" not in printed


def test_window_without_images_is_refused(source, tmp_path):
    out = tmp_path / "lite.bag"
    with pytest.raises(ValueError, match=r"no image.*1600000008\.\d+.*1600000015\.\d+"):
        shrink_rosbag(source, out, window=(2.0, 6.0))                    # seconds from the start: a typing mistake
    with pytest.raises(ValueError, match="rate"):
        shrink_rosbag(source, out, rate=float("nan"))
    assert list(tmp_path.iterdir()) == [source]


def test_window_auto_records_the_imu_topics(source, tmp_path):
    info = shrink_rosbag(source, tmp_path / "lite.bag", window="auto", segment_length=SEGMENT, hash_source=False)
    assert info["window_imu_topics"] == [IMU]
    assert "window_imu_topics" not in shrink_rosbag(source, tmp_path / "w.bag", window=WINDOW, hash_source=False)


def test_output_has_its_final_name_only_when_complete(source, tmp_path, monkeypatch):
    out, partial = tmp_path / "lite.bag", tmp_path / "lite.bag.partial"
    seen = []

    def encode(*_a, **_k):
        seen.append((out.exists(), partial.exists()))
        raise ValueError("stop here")

    monkeypatch.setattr(rosbag_shrink, "_encode", encode)
    with pytest.raises(ValueError, match="stop here"):
        shrink_rosbag(source, out, codec="png", hash_source=False)
    assert seen == [(False, True)]                                       # a kill here leaves no lite.bag
    assert list(tmp_path.iterdir()) == [source]
    monkeypatch.undo()
    partial.write_bytes(b"another run")
    with pytest.raises(FileExistsError, match="partial"):
        shrink_rosbag(source, out, hash_source=False)
    assert partial.read_bytes() == b"another run" and not out.exists()
    partial.unlink()
    shrink_rosbag(source, out, hash_source=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full.bag", "lite.bag", "lite.bag.shrink.json"]


def test_cli_not_a_bag_is_a_message(tmp_path):
    junk = tmp_path / "junk.bag"
    junk.write_text("not a bag", encoding="utf-8")
    for src in (junk, tmp_path):
        args = _parse(["datasets", "shrink", "--in", str(src), "--out", str(tmp_path / "x.bag")])
        with pytest.raises(SystemExit, match="mvis datasets shrink: "):
            args.func(args)
    assert not (tmp_path / "x.bag").exists()


# ---- sensor_msgs/CompressedImage input (bags that already hold PNG or JPEG frames) ----

Compressed = TS.types["sensor_msgs/msg/CompressedImage"]
CAM = "/cam0/image_raw/compressed"


def _compressed_bag(path, ext=".png", pixels=None, stamps_s=np.arange(8.0, 16.0, 0.1), imu_s=(0.0, 20.0)):
    """One CompressedImage camera (10 Hz, 8-16 s by default) and the 50 Hz IMU; returns {stamp ns: payload}."""
    import cv2
    sent = {}
    with Writer(path) as w:
        cam = w.add_connection(CAM, Compressed.__msgtype__, typestore=TS)
        imu = w.add_connection(IMU, Imu.__msgtype__, typestore=TS)
        rows = [(T0 + int(round(s * 1e9)), "cam") for s in stamps_s]
        rows += [(T0 + int(round(s * 1e9)), "imu") for s in np.arange(imu_s[0], imu_s[1], 0.02)]
        for seq, (ns, kind) in enumerate(sorted(rows)):
            if kind == "imu":
                w.write(imu, ns, TS.serialize_ros1(_imu(ns, seq), Imu.__msgtype__))
                continue
            image = pixels if pixels is not None else \
                np.random.default_rng(ns % 2**32).integers(0, 256, (16, 24)).astype(np.uint8)
            ok, data = cv2.imencode(ext, image)
            assert ok
            sent[ns] = data.tobytes()
            w.write(cam, ns + LATENCY, TS.serialize_ros1(Compressed(
                header=_header(ns, seq), format="png" if ext == ".png" else "jpeg", data=data.reshape(-1)),
                Compressed.__msgtype__))
    return sent


def _read_compressed(path):
    """[(header stamp ns, record time ns, format, payload bytes)] of the camera, and every other raw message."""
    cam, other = [], []
    with Reader(path) as r:
        for conn, t_ns, raw in r.messages():
            if conn.topic != CAM:
                other.append((conn.topic, t_ns, bytes(raw)))
                continue
            assert conn.msgtype == Compressed.__msgtype__
            m = TS.deserialize_ros1(raw, conn.msgtype)
            cam.append((m.header.stamp.sec * 10**9 + m.header.stamp.nanosec, t_ns, m.format, bytes(m.data)))
    return cam, other


def test_png_compressed_becomes_jpeg_with_stamps_and_other_messages_unchanged(tmp_path):
    import cv2
    sent = _compressed_bag(tmp_path / "full.bag")
    info = shrink_rosbag(tmp_path / "full.bag", tmp_path / "lite.bag", codec="jpeg", jpeg_quality=90)
    cam, other = _read_compressed(tmp_path / "lite.bag")
    src_cam, src_other = _read_compressed(tmp_path / "full.bag")
    assert other == src_other and [c[:2] for c in cam] == [c[:2] for c in src_cam] and len(cam) == 80
    for ns, _, fmt, data in cam:
        assert fmt == "mono8; jpeg compressed " and data[:3] == b"\xff\xd8\xff"
        source = cv2.imdecode(np.frombuffer(sent[ns], np.uint8), cv2.IMREAD_UNCHANGED)
        want = cv2.imencode(".jpg", source, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        assert data == want                      # the JPEG of the source's pixels, nothing else
    assert info["topics"][CAM] == {"rate_hz": None, "frames_in": 80, "frames_kept": 80,
                                   "stored": "png", "written": "jpeg"}


@pytest.mark.parametrize("codec", ["raw", "png"])
def test_compressed_bytes_are_kept_inside_a_window(codec, tmp_path):
    """The lossless control: a window on a PNG bag keeps each kept frame's payload."""
    sent = _compressed_bag(tmp_path / "full.bag")
    w = (T0 / 1e9 + 10.0, T0 / 1e9 + 12.0)
    info = shrink_rosbag(tmp_path / "full.bag", tmp_path / "cut.bag", window=w, codec=codec)
    cam, other = _read_compressed(tmp_path / "cut.bag")
    assert other == _read_compressed(tmp_path / "full.bag")[1]
    assert [c[0] for c in cam] == [ns for ns in sorted(sent) if w[0] <= ns / 1e9 <= w[1]] and 20 <= len(cam) <= 21
    assert all(data == sent[ns] and fmt == "png" for ns, _, fmt, data in cam)
    assert info["topics"][CAM]["stored"] == "png" and info["topics"][CAM]["written"] == "copied"


def test_jpeg_compressed_keeps_its_bytes_with_raw_and_is_never_encoded_again(tmp_path):
    sent = _compressed_bag(tmp_path / "full.bag", ext=".jpg")
    w = (T0 / 1e9 + 10.0, T0 / 1e9 + 12.0)
    for codec in ("jpeg", "png"):
        with pytest.raises(ValueError, match="not encoded again"):
            shrink_rosbag(tmp_path / "full.bag", tmp_path / f"{codec}.bag", window=w, codec=codec)
        assert not list(tmp_path.glob(f"{codec}.bag*"))          # refused before anything is written
    info = shrink_rosbag(tmp_path / "full.bag", tmp_path / "cut.bag", window=w)
    cam, _ = _read_compressed(tmp_path / "cut.bag")
    assert cam and all(data == sent[ns] and fmt == "jpeg" for ns, _, fmt, data in cam)
    assert info["topics"][CAM]["stored"] == "jpeg" and info["topics"][CAM]["written"] == "copied"


@pytest.mark.parametrize("pixels", [np.full((16, 24), 300, np.uint16), np.full((16, 24, 3), 7, np.uint8)],
                         ids=["16-bit", "colour"])
def test_only_8_bit_grey_png_is_written_as_jpeg(pixels, tmp_path):
    _compressed_bag(tmp_path / "full.bag", pixels=pixels)
    with pytest.raises(ValueError, match="only 8-bit grey PNG"):
        shrink_rosbag(tmp_path / "full.bag", tmp_path / "lite.bag", codec="jpeg")
    assert not list(tmp_path.glob("lite.bag*"))


def test_window_auto_is_refused_when_a_camera_does_not_cover_it(tmp_path):
    """The window comes from the IMU alone; a camera that stops inside it would give a short lite bag."""
    _compressed_bag(tmp_path / "full.bag", stamps_s=np.arange(8.0, 12.0, 0.1))     # busy IMU part is 10-14 s
    with pytest.raises(ValueError, match="has no images over all of it"):
        shrink_rosbag(tmp_path / "full.bag", tmp_path / "lite.bag", window="auto", segment_length=SEGMENT)
    assert not list(tmp_path.glob("lite.bag*"))
    _compressed_bag(tmp_path / "covered.bag")
    info = shrink_rosbag(tmp_path / "covered.bag", tmp_path / "ok.bag", window="auto", segment_length=SEGMENT,
                         codec="jpeg")
    assert info["topics"][CAM]["frames_kept"] in (40, 41)


def test_bag_without_images_is_refused_when_an_image_option_is_given(tmp_path):
    with Writer(tmp_path / "imu.bag") as w:
        imu = w.add_connection(IMU, Imu.__msgtype__, typestore=TS)
        w.write(imu, T0, TS.serialize_ros1(_imu(T0, 0), Imu.__msgtype__))
    with pytest.raises(ValueError, match="no sensor_msgs/Image or CompressedImage topic"):
        shrink_rosbag(tmp_path / "imu.bag", tmp_path / "lite.bag", codec="jpeg")
