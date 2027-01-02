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
"""Process-pool board detection for the cam-IMU loaders and camera-only runs.

MVIS's serial loaders decode and detect one frame at a time (about two cores busy). This
module spreads the frames over a bounded spawn process pool instead: each worker sets
OpenCV and BLAS to one thread, gets a pickled copy of the board, and runs the same
``io.frame_detector.detect_frame`` the serial path runs, so the output is identical (tested).
Edge-view remap tables are built once by the parent into the on-disk map cache and mmap'd
by every worker (shared through the page cache).

Jobs are either files (EuRoC: ``(cam, [(t, path, thumb_idx), ...])``, contiguous frames of
one camera, cameras interleaved) or decoded arrays (bags, camera-only streams:
``[(cam, t, gray, thumb_idx), ...]``). Results come back in job order, one per frame:
``(cam, t, point_ids, uv, (w, h), stats)``. Workers write the detection thumbnails
(JPEGs) themselves; the parent writes each camera's thumbnail index.

Used when ``board.detection.workers`` resolves to > 0 (see `resolve_workers`): by default
only with edge views on.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np

logger = logging.getLogger("mvis.io.detect_pool")

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
#: frames per job: decoded-array jobs, and the default for file jobs
STREAM_BATCH = 8
JOBS_CHUNK = 16


# --- worker counts -----------------------------------------------------------------------
def physical_cores() -> int:
    """Physical CPU cores (hyperthreads do not help detection: 8 workers on an 8-core Mac
    gave 5.4 frames/s, 12 and 16 gave 5.1 and 5.0)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except ImportError:
        pass
    try:                                   # Linux
        seen = set()
        phys = None
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    seen.add((phys, line.split(":")[1].strip()))
        if seen:
            return len(seen)
    except OSError:
        pass
    try:                                   # macOS
        import subprocess
        return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"]).strip())
    except Exception:                      # noqa: BLE001
        return max(1, (os.cpu_count() or 2) // 2)


def total_ram() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 8 << 30


def auto_workers(per_worker: int = 700 << 20, shared: int = 0) -> int:
    """Physical cores, capped so workers x ~0.7 GB + shared maps fit in 80 % of RAM."""
    cap = max(1, int((0.8 * total_ram() - shared) // per_worker))
    return max(1, min(physical_cores(), cap))


WORKERS_ENV = "MVIS_DETECT_WORKERS"


def resolve_workers(board) -> int:
    """Worker processes for this board's detection: ``board.detection.workers`` (an int,
    ``auto`` = physical cores capped by RAM, 0 = serial); unset = the ``MVIS_DETECT_WORKERS``
    environment variable, else ``auto``. Pool output equals serial detection, so this changes
    speed only. A runner that starts several MVIS processes at once sets the variable to its
    share of the cores (``regression.runner``); the test suite sets 0."""
    spec = getattr(board, "detect_workers", None)
    edge = getattr(board, "edge_views", None)
    edge_on = edge is not None and any(c.enabled for c in edge.cams.values())
    if spec is None:
        spec = os.environ.get(WORKERS_ENV, "auto")
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        return auto_workers(shared=edge.map_bytes() if edge_on else 0)
    try:
        return max(0, int(spec))
    except (TypeError, ValueError):
        raise ValueError(f"board.detection.workers must be an integer, 'auto' or null, "
                         f"got {spec!r}") from None


def edge_runtime(board) -> dict:
    """The pool settings (``edge_views.runtime``; DEFAULTS when edge views are off)."""
    edge = getattr(board, "edge_views", None)
    if edge is not None:
        return edge.runtime
    from mvis.detection.fisheye_edge.config import DEFAULTS
    return DEFAULTS["runtime"]


# --- worker side -------------------------------------------------------------------------
_W: dict = {}


def _init(board, thumb_dir) -> None:
    import signal

    import cv2
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C stops the parent, which cancels
    cv2.setNumThreads(1)
    logging.getLogger("mvis.detection.apriltag_board").setLevel(logging.WARNING)
    _W["board"], _W["thumb_dir"] = board, thumb_dir


def _read_png_l(path: str):
    """8-bit grey PNGs via Pillow: the same pixels as cv2.imread, ~20 % faster (83 vs 105 ms
    on a 4000x3000 frame). None for any other mode or without Pillow. The array is
    read-only; nothing downstream writes into the frame."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as im:
            if im.format == "PNG" and im.mode == "L":
                return np.asarray(im)
    except Exception:          # noqa: BLE001  (the cv2 path reports unreadable files)
        return None
    return None


def read_gray(path: str):
    """A uint8 grey image (as ``image_file_to_gray``), None if unreadable."""
    if str(path).lower().endswith(".png"):
        g = _read_png_l(path)
        if g is not None:
            return g
    from mvis.io.image_decode import image_file_to_gray
    return image_file_to_gray(path)


def _one(cid, t, gray, thumb_idx, t_load=0.0):
    from mvis.io.frame_detector import detect_frame
    board = _W["board"]
    t0 = time.perf_counter()
    f = detect_frame(gray, board, cid, 0.0)
    obs = f.observations
    td = _W.get("thumb_dir")
    if td is not None and thumb_idx is not None:
        from mvis.io.detection_pipeline import write_thumbnail
        write_thumbnail(td, board, cid, thumb_idx, gray, obs)       # JPEG only; index by parent
    pids = np.array([o.point_id for o in obs], np.int64)
    uv = np.array([o.pixel for o in obs], np.float64).reshape(-1, 2)
    st = dict(board.__dict__.pop("_last_edge_stats", None) or {})
    st["t"] = {"load": t_load, "total": time.perf_counter() - t0 + t_load}
    return cid, t, pids, uv, f.image_size, st


def run_files(job):
    """job = (cid, [(t, path, thumb_idx), ...]) -> ([per-frame results], worker peak RSS)."""
    cid, items = job
    out = []
    for t, path, idx in items:
        t0 = time.perf_counter()
        g = read_gray(path)
        if g is None:
            raise ValueError(f"unreadable image: {path}")
        out.append(_one(cid, t, g, idx, time.perf_counter() - t0))
    return out, peak_rss_mb()


def run_arrays(batch):
    """batch = [(cid, t, gray, thumb_idx), ...] -> ([per-frame results], worker peak RSS)."""
    return [_one(cid, t, g, idx) for cid, t, g, idx in batch], peak_rss_mb()


def peak_rss_mb() -> float:
    try:
        import resource
    except ImportError:                    # Windows
        return 0.0
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 20) if sys.platform == "darwin" else r / 1024.0


# --- jobs --------------------------------------------------------------------------------
def chunk_size(total: int, workers: int, chunk: int) -> int:
    """`chunk` frames per job, fewer for short runs so every worker gets >= 4 jobs."""
    return max(1, min(int(chunk), total // max(1, 4 * max(workers, 1))))


def chunk_jobs(per_cam: dict, chunk: int) -> list:
    """{cid: [item, ...]} -> [(cid, items)] with `chunk` contiguous frames each,
    interleaved round-robin across cameras so every camera progresses together."""
    lists = {c: [items[i:i + chunk] for i in range(0, len(items), chunk)]
             for c, items in per_cam.items()}
    out = []
    k = 0
    while any(k < len(v) for v in lists.values()):
        for c in sorted(lists):
            if k < len(lists[c]):
                out.append((c, lists[c][k]))
        k += 1
    return out


def batched(stream, n: int = STREAM_BATCH):
    """[(cid, t, gray, idx), ...] batches of `n` from an iterator of such tuples."""
    b = []
    for item in stream:
        b.append(item)
        if len(b) == n:
            yield b
            b = []
    if b:
        yield b


# --- pool --------------------------------------------------------------------------------
class _Progress:
    def __init__(self, total: int | None, every: int):
        self.total, self.every = total, every
        self.n = 0
        self.t0 = time.perf_counter()
        self.stage: dict = {}
        self.rss = 0.0
        self.next = every
        self.fit: dict = {}            # camera -> [tags kept, tags the board-fit filter dropped]

    def add(self, results, rss: float = 0.0):
        for r in results:
            self.n += 1
            for k, v in r[5].get("t", {}).items():
                self.stage[k] = self.stage.get(k, 0.0) + v
            if "fit_dropped" in r[5]:
                f = self.fit.setdefault(r[0], [0, 0])
                f[0] += r[5].get("kept", 0)
                f[1] += r[5]["fit_dropped"] + r[5].get("fit_none_dropped", 0)
        self.rss = max(self.rss, rss)
        if self.every and self.n >= self.next:
            self.next += self.every
            self.report()

    def report(self, final: bool = False):
        dt = time.perf_counter() - self.t0
        fps = self.n / dt if dt > 0 else 0.0
        ms = " ".join(f"{k}={1e3 * v / max(self.n, 1):.0f}" for k, v in sorted(self.stage.items()))
        tot = f"/{self.total}" if self.total else ""
        eta = ""
        if self.total and fps > 0 and not final:
            eta = f", ETA {(self.total - self.n) / fps / 60:.1f} min"
        logger.info(f"  detect pool: {'done ' if final else ''}{self.n}{tot} frames, {dt:.0f} s, "
                    f"{fps:.2f} frames/s{eta} | ms per frame on one core: {ms} | "
                    f"peak RSS per worker {self.rss:.0f} MB")
        if final:
            from mvis.detection.fisheye_edge.runtime import log_fit
            log_fit(self.fit)


def _bounded(ex, fn, items, window):
    """Ordered map with at most `window` jobs in flight (bounded memory for streams)."""
    q = deque()
    for it in items:
        q.append(ex.submit(fn, it))
        if len(q) >= window:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()


def pool_map(fn, jobs, board, workers: int, total: int | None = None, thumb_dir=None,
             start_method: str = "spawn", log_every: int = 200, window: int | None = None):
    """Per-frame results of `fn` (`run_files` / `run_arrays`) over `jobs`, in job order, on
    `workers` (>= 1) processes. On an error or Ctrl-C the queued jobs are cancelled."""
    edge = getattr(board, "edge_views", None)
    if edge is not None and edge.prepared:
        edge.ensure_maps()                 # once, before the workers mmap them
    thumb_dir = None if thumb_dir is None else str(thumb_dir)
    prog = _Progress(total, log_every)
    old_env = {k: os.environ.get(k) for k in THREAD_ENV}
    for k in THREAD_ENV:
        os.environ.setdefault(k, "1")     # inherited by the spawned workers
    ex = ProcessPoolExecutor(workers, mp_context=mp.get_context(start_method),
                             initializer=_init, initargs=(board, thumb_dir))
    try:
        for res, rss in _bounded(ex, fn, jobs, window or 4 * workers):
            prog.add(res, rss)
            yield from res
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        ex.shutdown(wait=True)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    prog.report(final=True)


def to_frame(result, timestamp: float):
    """One pool result -> FrameObservations (the same values ``detect_frame`` gives)."""
    from mvis.core.types import FrameObservations, Observation
    cid, _t, pids, uv, wh, _st = result
    obs = [Observation(point_id=int(p), pixel=uv[i].copy(), row=int(uv[i, 1]))
           for i, p in enumerate(pids)]
    return FrameObservations(camera_id=cid, timestamp=float(timestamp), observations=obs,
                             image_size=(int(wh[0]), int(wh[1])))


def write_thumb_index(thumb_dir, stamps: dict) -> None:
    """``cam<N>/index.csv`` (``idx,timestamp`` lines) for the thumbnails the workers wrote;
    ``stamps`` = {cid: [t, ...]} in thumbnail order."""
    if thumb_dir is None:
        return
    from mvis.io.detection_pipeline import THUMB_INDEX_NAME
    for cid, ts in stamps.items():
        d = os.path.join(str(thumb_dir), f"cam{cid}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, THUMB_INDEX_NAME), "w", encoding="utf-8") as f:
            f.writelines(f"{i},{t:.9f}\n" for i, t in enumerate(ts))
