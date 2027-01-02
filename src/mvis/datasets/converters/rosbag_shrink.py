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
"""ROS1 bag → a smaller ROS1 bag for calibration: fewer and/or compressed images, all else kept.

Only image topics change (``sensor_msgs/Image`` and ``sensor_msgs/CompressedImage``): frames
outside a time window are dropped, the rest can be thinned to a rate cap and re-encoded as PNG or
JPEG ``sensor_msgs/CompressedImage`` on the same topic name. Every other message is copied byte
for byte over the whole recording with its record time and connection header, so the motion
window MVIS picks from the IMU data (``io.segment_select``) is the same on the small bag. Kept
images keep their header stamp and record time; with codec ``raw`` their bytes are copied
unchanged.

A topic that already holds compressed images: codec ``raw`` keeps its bytes (window and rate
only); codec ``jpeg`` re-encodes 8-bit grey PNG frames; codec ``png`` keeps PNG bytes. Frames
that are already JPEG are never encoded again (a second lossy pass): use codec ``raw`` for them.

Thinning follows the cam-IMU solver (``pipeline_cam_imu._decimate``): keep a frame once it is
at least 0.75/hz after the last kept one, starting at the first frame inside the window. Each
topic is thinned by this rule on its own stamps, so a solve that thins it to the same rate
again drops nothing more. The exception is a synchronised partner (a stereo pair with the same
cap): it keeps the exposures of the first topic of the pair, and at caps where 0.75/hz is a
whole number of frame periods (7.5 Hz at 30 Hz) the stamp jitter can put some of its frames
under the threshold; the sidecar's ``rethin_keeps`` says how many survive.

What the small bag keeps is the frames the solver puts vision factors on, not everything the
solve reads: start values (PnP tracks, extrinsics, time offset) use every frame of the window
and the states follow the base camera, so a thinned bag gives a close result, not an identical
one. The solver also thins only the frames that pass its PnP check, so its choice on the full
bag can differ where a frame fails that check.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .euroc_folder_to_rosbag import _types

IMAGE, COMPRESSED, IMU = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage",
                          "sensor_msgs/msg/Imu")


def _thin(t, hz, start):
    """Keep-mask of the solver's greedy rule from index ``start`` on; frames before it (the
    margin ahead of the window) get the same rule walking backwards."""
    keep = np.zeros(len(t), bool)
    min_dt, last = 0.75 / hz, -np.inf
    for i in range(start, len(t)):
        if t[i] - last >= min_dt:
            keep[i], last = True, t[i]
    last = t[start] if start < len(t) else np.inf
    for i in range(start - 1, -1, -1):
        if last - t[i] >= min_dt:
            keep[i], last = True, t[i]
    return keep


def _nearest(t, ref):
    """Index into sorted ``t`` (two or more) of the stamp nearest to each ``ref``."""
    after = np.clip(np.searchsorted(t, ref), 1, len(t) - 1)
    return np.where(np.abs(t[after - 1] - ref) <= np.abs(t[after] - ref), after - 1, after)


def _partners(stamps, caps):
    """{topic: the earlier topic it is paired with, or None}.

    A pair has the same cap and is synchronised: 90 % of the topic's frames have a frame of the
    other within a quarter of a frame period, over the whole recording. A camera on another
    clock drifts through the full period and fails this (VI-Rig: T265 pair 4 ms, Blackfly
    against either 10 ms or more, of 33 ms)."""
    partner = {}
    for topic, t in stamps.items():
        partner[topic] = None
        if not caps[topic] or len(t) < 2:
            continue
        for other, ref in stamps.items():
            if other == topic:
                break
            if caps[other] == caps[topic] and partner[other] is None and len(ref) > 1 and \
                    np.percentile(np.abs(ref[_nearest(ref, t)] - t), 90) <= 0.25 * np.median(np.diff(t)):
                partner[topic] = other
                break
    return partner


def _select(stamps, caps, window, margin):
    """{topic: keep-mask} for {topic: sorted header stamps (s)}.

    Each capped topic is thinned by the solver's rule on its own stamps, except a synchronised
    partner (``_partners``): it keeps the frame nearest in stamp to each kept frame of its
    reference (within half its own frame period), so stereo partners stay paired when their
    stamps jitter against each other."""
    keep, partner = {}, _partners(stamps, caps)
    for topic, t in stamps.items():
        inside = np.ones(len(t), bool) if window is None else \
            (t >= window[0] - margin) & (t <= window[1] + margin)
        hz = caps[topic]
        if not hz or not len(t):
            keep[topic] = inside
        elif partner[topic] is None:
            start = 0 if window is None else int(np.searchsorted(t, window[0]))
            keep[topic] = inside & _thin(t, hz, start)
        else:
            ref = stamps[partner[topic]][keep[partner[topic]]]
            nearest = _nearest(t, ref)
            keep[topic] = np.zeros(len(t), bool)
            keep[topic][nearest[np.abs(t[nearest] - ref) <= 0.5 * np.median(np.diff(t))]] = True
    return keep


def _encode(T, msg, codec, jpeg_quality, png_level):
    """A raw mono or 8-bit colour Image as a serialized CompressedImage with the same header.
    Colour stays colour (stored in BGR channel order, as image_transport does)."""
    import cv2
    colour = msg.encoding in ("bgr8", "rgb8")
    depth = np.uint8 if colour else {"mono8": np.uint8, "mono16": np.uint16}.get(msg.encoding)
    if depth is None or (depth is np.uint16 and (codec == "jpeg" or msg.is_bigendian)):
        raise ValueError(f"cannot write {msg.encoding} images as {codec}; use --codec raw")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    if colour:
        image = np.ascontiguousarray(rows[:, :msg.width * 3]).reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image = np.ascontiguousarray(rows[:, :msg.width * depth().itemsize]).view(depth)
    ext, flags = (".png", [cv2.IMWRITE_PNG_COMPRESSION, int(png_level)]) if codec == "png" else \
        (".jpg", [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    ok, data = cv2.imencode(ext, image, flags)
    if not ok:
        raise ValueError(f"{codec} encoding failed")
    Compressed = T.TYPESTORE.types[COMPRESSED]
    # the image_transport form of `format`
    return T.TYPESTORE.serialize_ros1(Compressed(
        header=msg.header, format=f"{msg.encoding}; {codec} compressed " + ("bgr8" if colour else ""),
        data=data.reshape(-1)), COMPRESSED)


def _stored(data) -> str | None:
    """Which codec a CompressedImage payload holds, from its first bytes: "png", "jpeg" or None."""
    head = bytes(data[:8])
    return "png" if head == b"\x89PNG\r\n\x1a\n" else "jpeg" if head[:3] == b"\xff\xd8\xff" else None


def _grey8(topic, data, codec):
    """The decoded 8-bit grey image of a PNG payload that `codec` re-encodes; None when the bytes
    are kept (codec png). Raises for what is not re-encoded: JPEG, unknown, colour or 16-bit."""
    import cv2
    stored = _stored(data)
    if stored != "png":
        raise ValueError(f"{topic} holds {stored or 'unknown'} compressed images; they are not "
                         f"encoded again (a second lossy pass). Use --codec raw to keep their bytes")
    if codec == "png":
        return None
    image = cv2.imdecode(np.asarray(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"{topic}: only 8-bit grey PNG frames are written as jpeg, got "
                         f"{'an unreadable frame' if image is None else f'{image.dtype} {image.shape}'}")
    return image


def _reencode(T, raw, topic, codec, jpeg_quality):
    """A PNG CompressedImage as a JPEG one with the same header; PNG stays as it is."""
    import cv2
    msg = T.TYPESTORE.deserialize_ros1(raw, COMPRESSED)
    image = _grey8(topic, msg.data, codec)                 # every frame, not only the first
    if image is None:
        return raw
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise ValueError("jpeg encoding failed")
    Compressed = T.TYPESTORE.types[COMPRESSED]
    return T.TYPESTORE.serialize_ros1(Compressed(
        header=msg.header, format="mono8; jpeg compressed ", data=data.reshape(-1)), COMPRESSED)


def _covers(stamps, window):
    """Topics whose images do not reach both ends of the window (two frame periods of slack)."""
    short = []
    for topic, t in stamps.items():
        slack = 2 * float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        if not len(t) or t[0] > window[0] + slack or t[-1] < window[1] - slack:
            short.append(topic)
    return short


def shrink_rosbag(src: str | Path, dst: str | Path, *, window=None, margin: float = 0.0,
                  rate: float | None = None, topic_rates: dict | None = None, codec: str = "raw",
                  jpeg_quality: int = 95, png_level: int = 3, segment_length: float = 80.0,
                  hash_source: bool = True) -> dict:
    """Write ``dst`` from ``src`` and a sidecar ``<dst>.shrink.json``; returns the sidecar content.

    ``window``: None (whole recording), ``(t0, t1)`` absolute header seconds, or ``"auto"`` for
    the ``segment_length`` motion window MVIS picks from all IMU topics. ``margin`` keeps that
    many seconds of image time on each side. ``rate`` caps every image topic (Hz), ``topic_rates``
    one topic each. ``dst`` is never overwritten; the bag is written as ``<dst>.partial`` and
    gets its name when it is complete, so an interrupted run leaves no ``dst``."""
    from mvis import __version__
    from mvis.io.cam_imu_loader import read_imu_only
    from mvis.io.fileutil import compute_sha256
    from mvis.io.ros_stamp import header_stamp_s
    from mvis.io.segment_select import select_motion_window
    from mvis.recalib.bagio import copy_connections

    T = _types()  # lazy rosbags surface (CI wheel smoke)
    src, dst = Path(src), Path(dst)
    partial = Path(f"{dst}.partial")
    topic_rates = {t: float(hz) for t, hz in (topic_rates or {}).items()}
    if dst.exists():
        raise FileExistsError(f"{dst} exists; not overwriting")
    if partial.exists():
        raise FileExistsError(f"{partial} exists: another run is writing it, or one was killed "
                              f"(then delete it)")
    if codec not in ("raw", "png", "jpeg"):
        raise ValueError(f"unknown codec {codec!r}: raw, png or jpeg")
    if not margin >= 0 or any(hz is not None and not hz > 0 for hz in (rate, *topic_rates.values())):
        raise ValueError("margin must be >= 0 and every rate > 0")
    if window is not None and window != "auto":
        window = (float(window[0]), float(window[1]))
        if not window[0] < window[1]:
            raise ValueError(f"window {window} is empty: give T0 < T1 in absolute seconds")

    with T.Reader(src) as reader:
        image_conns = [c for c in reader.connections if c.msgtype in (IMAGE, COMPRESSED)]
        topics = list(dict.fromkeys(c.topic for c in image_conns))
        if set(topic_rates) - set(topics):
            raise ValueError(f"no image topic {sorted(set(topic_rates) - set(topics))} "
                             f"in {src}; image topics: {topics}")
        if not topics and (window is not None or rate or codec != "raw"):
            raise ValueError(f"{src} has no sensor_msgs/Image or CompressedImage topic to change")
        caps = {t: topic_rates.get(t, rate) for t in topics}
        imu_topics = None
        auto = window == "auto"
        if auto:
            imu_topics = sorted({c.topic for c in reader.connections if c.msgtype == IMU})
            window = select_motion_window(read_imu_only(src, imu_topics), segment_length)
            if window is None:
                raise ValueError(f"{src}: the IMU data is shorter than the {segment_length:g} s "
                                 f"segment, so there is no motion window; give --window T0,T1")

        # pass 1: header stamps of every image, each frame named by (connection, count on it)
        frames = {t: [] for t in topics}
        count = dict.fromkeys((c.id for c in image_conns), 0)
        stored = {}                      # topic -> what its first frame holds
        for conn, t_ns, raw in reader.messages(connections=image_conns):
            if conn.topic not in stored:
                msg = T.TYPESTORE.deserialize_ros1(raw, conn.msgtype)
                stored[conn.topic] = f"raw {msg.encoding}" if conn.msgtype == IMAGE else _stored(msg.data)
                if conn.msgtype == COMPRESSED and codec != "raw":
                    _grey8(conn.topic, msg.data, codec)             # refuse before anything is written
            frames[conn.topic].append((header_stamp_s(raw, t_ns), conn.id, count[conn.id]))
            count[conn.id] += 1
        for topic in topics:
            frames[topic].sort(key=lambda f: f[0])                  # stable
        stamps = {t: np.array([f[0] for f in frames[t]]) for t in topics}
        if auto and (short := _covers(stamps, window)):
            raise ValueError(
                f"the motion window [{window[0]:.4f}, {window[1]:.4f}] s is picked from the IMU data, and "
                f"{short} has no images over all of it; give --window T0,T1 inside the images")
        masks = _select(stamps, caps, window, margin)
        kept = {f[1:] for t in topics for f, k in zip(frames[t], masks[t]) if k}
        if window is not None and topics and not kept:
            span = [s[[0, -1]] for s in stamps.values() if len(s)]
            raise ValueError(
                f"no image inside the window [{window[0]:.4f}, {window[1]:.4f}] s (absolute seconds); " +
                (f"the images of {src} span [{min(s[0] for s in span):.4f}, {max(s[1] for s in span):.4f}] s"
                 if span else f"{src} has no image"))

        # pass 2: copy in record order
        dst.parent.mkdir(parents=True, exist_ok=True)
        writer = T.Writer(partial)
        writer.open()                    # exclusive create: never replaces a file
        try:
            out = copy_connections(SimpleNamespace(connections=[   # raw Image re-encoded: new connection below
                c for c in reader.connections if c.msgtype != IMAGE or codec == "raw"]), writer)
            for conn in image_conns:
                if conn.id not in out:   # same topic name, CompressedImage type
                    key = (conn.topic, getattr(conn.ext, "callerid", None), getattr(conn.ext, "latching", None))
                    if key not in out:
                        out[key] = writer.add_connection(conn.topic, COMPRESSED, typestore=T.TYPESTORE,
                                                         callerid=key[1], latching=key[2])
                    out[conn.id] = out[key]
            count = dict.fromkeys(count, 0)
            others = 0
            for conn, t_ns, raw in reader.messages():
                if conn.msgtype not in (IMAGE, COMPRESSED):
                    writer.write(out[conn.id], t_ns, raw)
                    others += 1
                    continue
                name = (conn.id, count[conn.id])
                count[conn.id] += 1
                if name in kept:
                    if codec != "raw" and conn.msgtype == IMAGE:
                        raw = _encode(T, T.TYPESTORE.deserialize_ros1(raw, IMAGE), codec,
                                      jpeg_quality, png_level)
                    elif codec != "raw":
                        raw = _reencode(T, raw, conn.topic, codec, jpeg_quality)
                    writer.write(out[conn.id], t_ns, raw)
            writer.close()
            sha256 = compute_sha256(src) if hash_source else None  # before the bag gets its name
            try:
                os.link(partial, dst)    # the name appears only now, and never replaces a file
            except FileExistsError:
                raise
            except OSError:              # a file system without hard links
                if dst.exists():
                    raise FileExistsError(f"{dst} exists; not overwriting") from None
                os.rename(partial, dst)
        except BaseException:
            with contextlib.suppress(Exception):
                writer.close()
            raise
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(partial)       # created above by this call

    partner = _partners(stamps, caps)
    info = {
        "tool": "mvis datasets shrink", "mvis_version": __version__,
        # file names only: the sidecar is published with the bag
        "source": {"name": src.name, "size_bytes": src.stat().st_size, "sha256": sha256},
        "window": None if window is None else list(window), "margin": float(margin),
        "codec": codec,
        # stored: what the source topic holds; written: "copied" (bytes unchanged) or the new codec
        "topics": {t: {"rate_hz": caps[t], "frames_in": len(frames[t]),
                       "frames_kept": int(masks[t].sum()), "stored": stored.get(t),
                       "written": "copied" if codec == "raw" or stored.get(t) == codec else codec}
                   for t in topics},
        "other_messages": others,
        "output": {"name": dst.name, "size_bytes": dst.stat().st_size},
    }
    for t in topics:
        if caps[t]:                      # what the solver's own thinning at this rate keeps of them
            info["topics"][t].update(paired_with=partner[t],
                                     rethin_keeps=int(_thin(stamps[t][masks[t]], caps[t], 0).sum()))
    if imu_topics is not None:
        info["window_imu_topics"] = imu_topics
    if codec != "raw":
        info[f"{codec}_{'level' if codec == 'png' else 'quality'}"] = \
            int(png_level if codec == "png" else jpeg_quality)
    Path(f"{dst}.shrink.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
