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
"""Unified cam-IMU data loader.

One library entry point that loads, for a calibration sequence, the per-camera
board/feature detections + per-IMU (gyro, accel) arrays — for BOTH the camera and
cam-IMU pipelines, across ROS1 bags and EuRoC `mav0` folders. It handles:
  * mono16 images (decoded by io.image_decode, like every reader),
  * header-vs-bag clock mismatch (cam AND imu windowed/stamped on the HEADER clock,
    so they always agree — TUM-VI raw needed this), and
  * EuRoC `mav0` (cam dirs + imuN/data.csv) without converting to a bag.

Detection flows through the shared `io.frame_detector` front-end (the SAME
`board.detect` -> FrameObservations path the camera-calib pipeline uses) and reuses
`io.detection_cache.DetectionCache`, so a `cache_dir` skips re-detection on re-runs.

Returns per cam ``(t_cam, ids_list, uv_list)`` (header
seconds) and per imu ``(t, w, a)``. The cam dicts ALSO carry
``frames`` (the real FrameObservations — the ragged arrays are a derived view
of them, byte-equal by construction) and ``cache_path`` (the bag's capture
db, one file per bag+window, holding frames + IMU streams).
"""
from __future__ import annotations
import logging
import os
import numpy as np

from mvis.io.image_decode import image_file_to_gray, ros_image_to_gray
from mvis.io.imu_reader import euroc_imu_rows, ros1_imu_sample
from mvis.io.rosbag_reader import open_bag
from mvis.io.ros_stamp import header_stamp_s
from mvis.io.capture_key import board_signature, capture_key
from mvis.io.frame_detector import detect_frame, frames_to_arrays

logger = logging.getLogger("mvis.io.cam_imu_loader")


def _cache(cache_dir, basename, sig):
    """DetectionCache for this source+signature, or None when disabled.

    The signature is hashed into the filename so different topics / windows on the
    same bag get distinct cache files (no cross-topic collisions in sweeps). The
    dots of the basename become underscores: the cache's ``with_suffix`` used to
    cut ``.bag_<hash>`` off, so every signature of one bag shared one file (the
    ELP and ELP+T265 rows overwrote each other's capture).

    The file lives in a per-schema subfolder of ``cache_dir`` (see
    ``_schema_cache_dir``), so a checkout with an older schema never opens it.
    """
    if not cache_dir:
        return None
    import hashlib
    from mvis.io.detection_pipeline import _make_cache
    h = hashlib.md5(sig.encode()).hexdigest()[:8]
    stem = str(basename).replace(".", "_")
    name = f"cam_imu_{stem}_{h}"
    folder = _schema_cache_dir(cache_dir)
    os.makedirs(folder, exist_ok=True)
    _seed_from_older_cache(cache_dir, folder, name)
    return _make_cache(os.path.join(folder, name))


def _schema_cache_dir(cache_dir, version=None):
    """Where this code keeps its capture files under ``cache_dir``.

    A checkout whose code is older than a file's schema treats the file as a
    cache miss, detects again and replaces it, which deletes every run stored
    in it. Shared cache folders are used by several checkouts at once, so each
    schema version from 4 on gets its own subfolder; version 3 and older used
    ``cache_dir`` itself."""
    from mvis.mvisdb.manager import SCHEMA_VERSION
    version = SCHEMA_VERSION if version is None else version
    return os.path.join(cache_dir, f"schema{version}") if version >= 4 else cache_dir


def _link_dir(target, link):
    """Symlink the folder `link` to `target`. Windows without the symlink privilege
    (no Developer Mode or admin) gets a directory junction, which needs none."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(target, link)


def _seed_from_older_cache(cache_dir, folder, name):
    """Copy the newest older-schema file of this capture into ``folder`` when
    it has none, so a schema bump costs a copy and not a new detection pass.
    The older file is left as it is; its thumbnails are linked, not copied."""
    import sqlite3
    from mvis.mvisdb.manager import SCHEMA_VERSION
    dst = os.path.join(folder, name + ".mvisdb")
    if os.path.exists(dst):
        return
    for v in range(SCHEMA_VERSION - 1, 2, -1):
        src_base = os.path.join(_schema_cache_dir(cache_dir, v), name)
        if not os.path.exists(src_base + ".mvisdb"):
            continue
        tmp = f"{dst}.seed{os.getpid()}"
        try:
            src = sqlite3.connect(f"file:{src_base}.mvisdb?mode=ro", uri=True)
            out = sqlite3.connect(tmp)
            with out:
                src.backup(out)
            out.close(); src.close()
            os.replace(tmp, dst)                       # atomic: a parallel run sees all or nothing
            if os.path.isdir(src_base + ".mvisdb.thumbs") and not os.path.lexists(
                    dst + ".thumbs"):
                _link_dir(os.path.abspath(src_base + ".mvisdb.thumbs"), dst + ".thumbs")
            logger.info("capture file copied from %s", src_base + ".mvisdb")
        except (OSError, sqlite3.Error) as e:
            logger.warning("could not copy the older capture file %s: %s", src_base, e)
            if os.path.exists(tmp):
                os.remove(tmp)
        return


def _stream_store(cache_dir):
    """The shared per-stream store (io.stream_store) in ``cache_dir``, or None."""
    if not cache_dir:
        return None
    from mvis.io.stream_store import StreamDetectionStore
    return StreamDetectionStore(cache_dir)


def _thumb_dir(cache):
    """Annotated per-frame thumbnails live beside the detection cache file
    (`<cache>.thumbs/cam<N>/` + index.csv); None without a cache."""
    path = getattr(cache, "_path", None) if cache is not None else None
    return f"{path}.thumbs" if path else None


def _thumbs_for(td, cid):
    """The thumbnail dir for the report if camera `cid` has an index there."""
    from mvis.io.detection_pipeline import THUMB_INDEX_NAME
    if td and os.path.exists(os.path.join(td, f"cam{cid}", THUMB_INDEX_NAME)):
        return td
    return None


class _ThumbWriter:
    """Writes the cam-IMU loaders' thumbnails on a fresh detection pass."""

    def __init__(self, cache, board):
        self.dir, self.board, self.n = _thumb_dir(cache), board, {}

    def __call__(self, cid, img, f):
        if self.dir is None:
            return
        from mvis.io.detection_pipeline import write_thumbnail
        idx = self.n.get(cid, 0)
        self.n[cid] = idx + 1
        write_thumbnail(self.dir, self.board, cid, idx, img, f.observations,
                        f.timestamp, reset=(idx == 0))


def _sig(source, names, board, t0, window, min_obs) -> str:
    """Cache signature: the capture key (source, camera topics or dirs, window
    ``(t0, length)``, ``min_obs``) and the board fingerprint."""
    return (capture_key(os.path.abspath(source), names, window=(t0, window), min_obs=min_obs)
            + f"|{board_signature(board)}")


# --- fisheye edge views + process-pool detection (board.detection.edge_views / workers) ---
def _euroc_rows(mav0_dir, cam_subdir):
    """(t_ns, image path) of one EuRoC camera, in data.csv order."""
    import csv
    ddir = os.path.join(mav0_dir, cam_subdir, "data")
    out = []
    with open(os.path.join(mav0_dir, cam_subdir, "data.csv"), encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and not row[0].startswith("#"):
                out.append((int(row[0]), os.path.join(ddir, row[1].strip())))
    return out


def _edge_on(board) -> bool:
    return getattr(board, "edge_views", None) is not None


def _fit_filtered(board, frames_by_cam, init_models, topics, min_obs):
    """The frames the solve uses: the board-fit filter on cameras without edge views
    (`fisheye_edge.fit_filter`). The cache and the stream store keep the plain detections."""
    from mvis.detection.fisheye_edge.fit_filter import filter_frames
    return filter_frames(board, frames_by_cam, init_models, topics, min_obs)


def _log_fit(board) -> None:
    if _edge_on(board):
        board.edge_views.log_fit()       # single-core detection: what the board-fit filter dropped


def _prepare_edge_euroc(board, mav0_dir, cam_subdirs, init_models):
    """Resolve the edge-view cameras (image size from the first frame) before the cache key
    is computed."""
    if not _edge_on(board):
        return
    from mvis.detection.fisheye_edge.runtime import CameraProbe
    from mvis.io.detect_pool import read_gray
    probes = []
    for cs in cam_subdirs:
        rows = _euroc_rows(mav0_dir, cs)
        if not rows:
            raise ValueError(f"no frames in {cs}/data.csv")
        g0 = read_gray(rows[0][1])
        if g0 is None:
            raise ValueError(f"unreadable image: {rows[0][1]}")
        probes.append(CameraProbe(cs, g0.shape[1], g0.shape[0]))
    board.prepare_edge_views(probes, init_models, calibrated=True)   # camera_input.path


def _prepare_edge_ros1(board, bag_path, cam_topics, init_models):
    """As `_prepare_edge_euroc` for a bag: the size from each topic's first image."""
    if not _edge_on(board):
        return
    from mvis.detection.fisheye_edge.runtime import CameraProbe

    def frames(per_topic: int, stride: int):
        want = {tp: [] for tp in cam_topics}
        seen = {tp: 0 for tp in cam_topics}
        reader, deserialize = open_bag(bag_path)
        warned: set = set()
        with reader as r:
            cons = [c for c in r.connections if c.topic in want]
            for conn, _bt, raw in r.messages(connections=cons):
                tp = conn.topic
                seen[tp] += 1
                if len(want[tp]) < per_topic and (seen[tp] - 1) % stride == 0:
                    want[tp].append(ros_image_to_gray(deserialize(raw, conn.msgtype), tp, warned))
                if all(len(v) >= per_topic for v in want.values()) or min(seen.values()) > 400:
                    break
        return want
    first = frames(1, 1)
    probes = []
    for tp in cam_topics:
        if not first[tp]:
            raise ValueError(f"no images on topic {tp} in {bag_path}")
        h, w = first[tp][0].shape[:2]
        probes.append(CameraProbe(tp, w, h))
    board.prepare_edge_views(probes, init_models, calibrated=True)   # camera_input.path


def _detect_euroc_pool(board, workers, mav0_dir, cam_subdirs, lo, hi, min_obs, thumb_dir):
    """The serial EuRoC detection loop of `load_euroc` on a process pool (same frames)."""
    from mvis.io import detect_pool as P
    per_cam = {}
    for cid, cs in enumerate(cam_subdirs):
        rows = [(tn, p) for tn, p in _euroc_rows(mav0_dir, cs) if lo <= tn * 1e-9 <= hi]
        per_cam[cid] = [(tn, p, i if thumb_dir else None) for i, (tn, p) in enumerate(rows)]
    total = sum(map(len, per_cam.values()))
    rt = P.edge_runtime(board)
    jobs = P.chunk_jobs(per_cam, P.chunk_size(total, workers, rt.get("jobs_chunk", P.JOBS_CHUNK)))
    logger.info(f"detecting {total} frames of {len(cam_subdirs)} cameras on {workers} worker "
                "processes")
    frames = {cid: [] for cid in range(len(cam_subdirs))}
    stamps = {cid: [] for cid in range(len(cam_subdirs))}
    for r in P.pool_map(P.run_files, jobs, board, workers, total, thumb_dir,
                        rt.get("start_method", "spawn"), rt.get("log_every", 200)):
        t = int(r[1]) * 1e-9
        f = P.to_frame(r, t)
        stamps[r[0]].append(t)
        if len(f.observations) >= min_obs:
            frames[r[0]].append(f)
    P.write_thumb_index(thumb_dir, stamps)
    return frames


def _detect_ros1_pool(board, workers, bag_path, cam_topics, lo, hi, min_obs, thumb_dir):
    """The serial bag detection loop of `load_ros1` on a process pool: this process reads
    and decodes, the workers detect (8 frames per job, a bounded queue). Returns
    (frames >= min_obs, frames with >= 1 corner, frames read) per camera."""
    from mvis.io import detect_pool as P
    n = len(cam_topics)
    topic_to_cid = {tp: c for c, tp in enumerate(cam_topics)}
    read_by_cam = {c: 0 for c in range(n)}
    stamps = {c: [] for c in range(n)}

    def stream():
        reader, deserialize = open_bag(bag_path)
        warned: set = set()
        with reader as r:
            cons = [c for c in r.connections if c.topic in set(cam_topics)]
            for conn, _bt, raw in r.messages(connections=cons):
                t = header_stamp_s(raw, _bt)
                if not (lo <= t <= hi):
                    continue
                cid = topic_to_cid[conn.topic]
                img = ros_image_to_gray(deserialize(raw, conn.msgtype), conn.topic, warned)
                idx = read_by_cam[cid] if thumb_dir else None
                read_by_cam[cid] += 1
                yield cid, t, img, idx
    rt = P.edge_runtime(board)
    logger.info(f"detecting the {n} camera topics of {bag_path} on {workers} worker processes")
    frames = {c: [] for c in range(n)}
    raw_by_cam = {c: [] for c in range(n)}
    for r in P.pool_map(P.run_arrays, P.batched(stream()), board, workers, None, thumb_dir,
                        rt.get("start_method", "spawn"), rt.get("log_every", 200),
                        window=workers + 2):
        f = P.to_frame(r, r[1])
        stamps[r[0]].append(r[1])
        if f.observations:
            raw_by_cam[r[0]].append(f)
        if len(f.observations) >= min_obs:
            frames[r[0]].append(f)
    P.write_thumb_index(thumb_dir, stamps)
    return frames, raw_by_cam, read_by_cam


def load_ros1(bag_path, cam_topics, imu_topics, board, t0=0.0, window=1e9,
              min_obs=1, cache_dir=None, abs_window=None, init_models=None):
    """Load a ROS bag (ROS1 ``.bag``, or ROS2 folder / ``.db3`` / ``.mcap``, see
    `io.rosbag_reader`) on the HEADER clock (consistent cam+imu windowing).

    cam_topics: list[str] image topics; imu_topics: list[str] (first = base).
    Returns (cams, imus): cams = [{topic,t_cam,ids_list,uv_list}], imus =
    [{topic,name,t,w,a}] (header seconds). Window is [first_cam_header+t0, +window].
    With cache_dir, detections are cached/reused (DetectionCache); IMU is
    always re-read (cheap, no image decode).
    abs_window: optional (lo, hi) absolute header-second override; when set,
    bypasses t0/window computation and uses the provided window directly.
    init_models: per camera {type, params} (the initial intrinsics), for fisheye edge
    views with ``model: {source: init}``.
    Detection runs on a process pool when ``board.detection.workers`` (or edge views)
    asks for one (`io.detect_pool`); the frames are the same as serial detection.
    """
    cam_topics = list(cam_topics); imu_topics = list(imu_topics)
    _prepare_edge_ros1(board, bag_path, cam_topics, init_models)

    # pass 1: earliest camera HEADER stamp -> window origin (header clock)
    with open_bag(bag_path)[0] as r:
        cons = [c for c in r.connections if c.topic in set(cam_topics)]
        first = None
        for conn, _bt, raw in r.messages(connections=cons):
            t = header_stamp_s(raw, _bt)
            first = t if first is None else min(first, t)
            break  # messages are time-ordered by bag-time; header≈monotonic enough
    lo, hi = first + t0, first + t0 + window
    if abs_window is not None:
        lo, hi = float(abs_window[0]), float(abs_window[1])

    # --- camera detections (shared front-end, cached) ---
    # Manual path keeps today's key (t0, window); motion path folds the resolved
    # window so motion windows get distinct cache keys.
    if abs_window is not None:
        sig = _sig(bag_path, cam_topics, board, t0=lo, window=(hi - lo), min_obs=min_obs)
    else:
        sig = _sig(bag_path, cam_topics, board, t0, window, min_obs)
    cache = _cache(cache_dir, os.path.basename(str(bag_path)), sig)
    frames_by_cam = None
    fresh_detect = False
    if cache is not None and cache.is_valid(sig, {}):
        frames_by_cam, _hist, _sz = cache.load(sig, {})
    # Shared per-stream store: detections another run (camera-only included) made
    # of these topics, filtered to this window and min_obs.
    store = _stream_store(cache_dir)
    if frames_by_cam is None and store is not None:
        frames_by_cam = store.get_all(bag_path, cam_topics, board,
                                      lo=lo, hi=hi, min_obs=min_obs)
        fresh_detect = cache is not None and frames_by_cam is not None
        if frames_by_cam is not None:
            logger.warning("thumbnails not available: detections from shared store")
    workers = 0
    if frames_by_cam is None:
        from mvis.io.detect_pool import resolve_workers
        workers = resolve_workers(board)
    if frames_by_cam is None and workers > 0:
        fresh_detect = cache is not None
        frames_by_cam, raw_by_cam, read_by_cam = _detect_ros1_pool(
            board, workers, bag_path, cam_topics, lo, hi, min_obs, _thumb_dir(cache))
        if store is not None:
            for cid, tp in enumerate(cam_topics):
                store.put(bag_path, tp, board, raw_by_cam[cid],
                          frames_read=read_by_cam[cid], lo=lo, hi=hi)
    if frames_by_cam is None:
        fresh_detect = cache is not None
        thumb = _ThumbWriter(cache, board)
        frames_by_cam = {c: [] for c in range(len(cam_topics))}
        raw_by_cam = {c: [] for c in range(len(cam_topics))}     # >= 1 corner, for the store
        read_by_cam = {c: 0 for c in range(len(cam_topics))}
        topic_to_cid = {tp: c for c, tp in enumerate(cam_topics)}
        jpeg_warned = set()
        reader, deserialize = open_bag(bag_path)
        with reader as r:
            cons = [c for c in r.connections if c.topic in set(cam_topics)]
            for conn, _bt, raw in r.messages(connections=cons):
                t = header_stamp_s(raw, _bt)       # before decoding: skip out-of-window frames
                if not (lo <= t <= hi):
                    continue
                m = deserialize(raw, conn.msgtype)
                cid = topic_to_cid[conn.topic]
                img = ros_image_to_gray(m, conn.topic, jpeg_warned)
                f = detect_frame(img, board, cid, t)
                thumb(cid, img, f)
                read_by_cam[cid] += 1
                if f.observations:
                    raw_by_cam[cid].append(f)
                if len(f.observations) >= min_obs:
                    frames_by_cam[cid].append(f)
        _log_fit(board)
        if store is not None:
            for cid, tp in enumerate(cam_topics):
                store.put(bag_path, tp, board, raw_by_cam[cid],
                          frames_read=read_by_cam[cid], lo=lo, hi=hi)

    used = _fit_filtered(board, frames_by_cam, init_models, cam_topics, min_obs)
    cams = []
    for c, tp in enumerate(cam_topics):
        t_cam, ids_list, uv_list = frames_to_arrays(used.get(c, []))
        cams.append(dict(topic=tp, t_cam=t_cam, ids_list=ids_list, uv_list=uv_list,
                         frames=used.get(c, []),
                         thumb_dir=_thumbs_for(_thumb_dir(cache), c),
                         cache_path=(str(getattr(cache, "_path", "")) or None
                                     if cache is not None else None)))

    # --- IMU (always read; image decode skipped) ---
    imus_final = _ros1_imu(bag_path, imu_topics, window=(lo, hi))
    # capture-completeness: the save waits for the IMU read so the capture
    # core declares + stores the bag's IMU streams (result_imu FK target).
    if fresh_detect:
        cache.save(frames_by_cam, sig, {}, imus=imus_final)
    return cams, imus_final


def load_euroc(mav0_dir, cam_subdirs, imu_subdirs, board, t0=0.0, window=1e9,
               min_obs=1, cache_dir=None, abs_window=None, init_models=None):
    """Load an EuRoC `mav0` sequence (cam dirs + imuN/data.csv). Same returns.

    abs_window: optional (lo, hi) absolute header-second override; when set,
    bypasses t0/window computation and uses the provided window directly.
    init_models, process pool: as `load_ros1`.
    """
    import csv
    _prepare_edge_euroc(board, mav0_dir, cam_subdirs, init_models)

    # window origin from first cam stamp
    first = None
    for cs in cam_subdirs:
        for row in csv.reader(open(os.path.join(mav0_dir, cs, "data.csv"), encoding="utf-8")):
            if row and not row[0].startswith("#"):
                first = int(row[0]) * 1e-9; break
        if first is not None:
            break
    lo, hi = first + t0, first + t0 + window
    if abs_window is not None:
        lo, hi = float(abs_window[0]), float(abs_window[1])

    # --- camera detections (shared front-end, cached) ---
    # Manual path keeps today's key (t0, window); motion path folds the resolved
    # window so motion windows get distinct cache keys.
    if abs_window is not None:
        sig = _sig(mav0_dir, cam_subdirs, board, t0=lo, window=(hi - lo), min_obs=min_obs)
    else:
        sig = _sig(mav0_dir, cam_subdirs, board, t0, window, min_obs)
    cache = _cache(cache_dir, os.path.basename(os.path.abspath(mav0_dir)) or "mav0", sig)
    frames_by_cam = None
    fresh_detect = False
    if cache is not None and cache.is_valid(sig, {}):
        frames_by_cam, _hist, _sz = cache.load(sig, {})
    # Shared per-stream store: detections another run (camera-only included) made of
    # these camera folders, filtered to this window and min_obs. Every camera or none.
    store = _stream_store(cache_dir)
    from mvis.io.stream_store import EUROC_TOPIC
    if frames_by_cam is None and store is not None:
        got = {}
        for cid, cs in enumerate(cam_subdirs):
            got[cid] = store.get(os.path.join(mav0_dir, cs), EUROC_TOPIC, board, camera_id=cid,
                                 lo=lo, hi=hi, min_obs=min_obs)
            if got[cid] is None:
                break
        else:
            frames_by_cam, fresh_detect = got, cache is not None
            logger.warning("thumbnails not available: detections from shared store")
    if frames_by_cam is None:
        from mvis.io.detect_pool import resolve_workers
        workers = resolve_workers(board)
        if workers > 0:
            fresh_detect = cache is not None
            frames_by_cam = _detect_euroc_pool(board, workers, mav0_dir, cam_subdirs,
                                               lo, hi, min_obs, _thumb_dir(cache))
    if frames_by_cam is None:
        fresh_detect = cache is not None
        thumb = _ThumbWriter(cache, board)
        frames_by_cam = {}
        for cid, cs in enumerate(cam_subdirs):
            frames_by_cam[cid] = []
            ddir = os.path.join(mav0_dir, cs, "data")
            for row in csv.reader(open(os.path.join(mav0_dir, cs, "data.csv"), encoding="utf-8")):
                if not row or row[0].startswith("#"):
                    continue
                t = int(row[0]) * 1e-9
                if t < lo or t > hi:
                    continue
                fp = os.path.join(ddir, row[1].strip())
                img = image_file_to_gray(fp)
                if img is None:
                    raise ValueError(f"unreadable image: {fp}")
                f = detect_frame(img, board, cid, t)
                thumb(cid, img, f)
                if len(f.observations) >= min_obs:
                    frames_by_cam[cid].append(f)
    _log_fit(board)

    used = _fit_filtered(board, frames_by_cam, init_models, cam_subdirs, min_obs)
    cams = []
    for cid, cs in enumerate(cam_subdirs):
        t_cam, ids_list, uv_list = frames_to_arrays(used.get(cid, []))
        cams.append(dict(topic=cs, t_cam=t_cam, ids_list=ids_list, uv_list=uv_list,
                         frames=used.get(cid, []),
                         thumb_dir=_thumbs_for(_thumb_dir(cache), cid),
                         cache_path=(str(getattr(cache, "_path", "")) or None
                                     if cache is not None else None)))

    imus = _euroc_imu(mav0_dir, imu_subdirs, window=(lo, hi))
    # capture-completeness: the save waits for the IMU read so the capture
    # core declares + stores the sequence's IMU streams (result_imu FK target).
    if fresh_detect:
        cache.save(frames_by_cam, sig, {}, imus=imus)
    return cams, imus


def _finalize_imu(d):
    t = np.asarray(d["t"], float); o = np.argsort(t)
    d["t"] = t[o]; d["w"] = np.asarray(d["w"], float).reshape(-1, 3)[o]
    d["a"] = np.asarray(d["a"], float).reshape(-1, 3)[o]
    return d


def _ros1_imu(bag_path, imu_topics, window=None):
    """IMU streams [{topic,name,t,w,a}] of a ROS1 or ROS2 bag on the header clock, sorted by
    stamp. ``window=(lo, hi)`` keeps the samples within 0.5 s of it; None keeps the whole bag."""
    reader, deserialize = open_bag(bag_path)
    imus = {tp: dict(topic=tp, name=tp.strip("/").split("/")[0], t=[], w=[], a=[])
            for tp in imu_topics}
    with reader as r:
        cons = [c for c in r.connections if c.topic in set(imu_topics)]
        for conn, _bt, raw in r.messages(connections=cons):
            t = header_stamp_s(raw, _bt)
            if window is not None and (t < window[0] - 0.5 or t > window[1] + 0.5):
                continue
            m = deserialize(raw, conn.msgtype)
            d = imus[conn.topic]
            d["t"].append(t)
            w, a = ros1_imu_sample(m)
            d["w"].append(w)
            d["a"].append(a)
    return [_finalize_imu(imus[tp]) for tp in imu_topics]


def _euroc_imu(mav0_dir, imu_subdirs, window=None):
    """IMU streams [{topic,name,t,w,a}] from ``<mav0_dir>/<subdir>/data.csv``, sorted by stamp
    (each subdir is also the stream's topic and name). ``window=(lo, hi)`` keeps the samples
    within 0.5 s of it; None keeps them all."""
    imus = []
    for sub in imu_subdirs:
        d = dict(topic=sub, name=sub, t=[], w=[], a=[])
        for t, w, a in euroc_imu_rows(os.path.join(mav0_dir, sub, "data.csv")):
            if window is None or window[0] - 0.5 <= t <= window[1] + 0.5:
                d["t"].append(t); d["w"].append(w); d["a"].append(a)
        imus.append(_finalize_imu(d))
    return imus


def _read_euroc_imu_only(mav0_dir, imu_subdirs):
    """Read all IMU data from an EuRoC mav0 dir (no windowing, no images). Accepts a bare
    subdir ("imu0") or a topic-style name ("/imu0"), mapped like load_euroc, so a leading "/"
    cannot make os.path.join treat the name as an absolute path."""
    return _euroc_imu(mav0_dir, [ims.strip("/").split("/")[0] for ims in imu_subdirs])


def read_imu_only(bag_path, imu_topics, fmt="ros1"):
    """Whole-bag IMU streams [{topic,name,t,w,a}] (header seconds), no image
    decode — feeds segment_select before windowing."""
    if fmt == "euroc":
        return _read_euroc_imu_only(bag_path, imu_topics)
    return _ros1_imu(bag_path, imu_topics)


def extract_bag(bag_path, cam_topic, imu_topic, t0_off, window, cache_dir,
                board):
    """Single-camera, single-IMU convenience over `load_ros1`.

    Returns the flat 6-tuple ``(t_cam, ids_list, uv_list, t_imu, w_m, a_m)`` (header
    seconds; cam and IMU windowed on the same header clock) for one camera topic and
    one IMU topic of a ROS1 bag. The detection cache is keyed on the board fingerprint.
    """
    cams, imus = load_ros1(bag_path, [cam_topic], [imu_topic], board,
                           t0=t0_off, window=window, min_obs=1,
                           cache_dir=cache_dir)
    c, im = cams[0], imus[0]
    return c["t_cam"], c["ids_list"], c["uv_list"], im["t"], im["w"], im["a"]
