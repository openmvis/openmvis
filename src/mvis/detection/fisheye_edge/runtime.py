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
"""Edge-view state carried by a board (`detection.edge_views_mixin`).

`EdgeViews` holds the merged `edge_views` config, the per-camera resolution (`prepare`,
called by the detection paths once they know the cameras, before they compute a cache key)
and the per-process `EdgeDetector`s with their remap tables (built lazily, never pickled:
pool workers rebuild them from the mmap'd map cache).
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
import numpy as np

from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.detector import EdgeDetector
from mvis.detection.fisheye_edge.views import ensure_maps, load_views, map_bytes

logger = logging.getLogger("mvis.detection.fisheye_edge")


@dataclass
class CameraProbe:
    """What resolving one camera needs: its name (topic or folder, for `cameras:` keys)
    and image size."""
    topic: str | None
    width: int
    height: int


def camera_name(cam) -> str:
    """A camera-only CameraConfig's name for `cameras:` keys: topic, name or folder."""
    return cam.topic or cam.name or os.path.basename(str(cam.source_path).rstrip("/"))


def init_model(model: str | None, intrinsics, distortion) -> dict | None:
    """{type, params} from an MVIS model name + [fx, fy, cx, cy] + distortion, or None."""
    if not model or intrinsics is None:
        return None
    return {"type": str(model), "params": list(intrinsics) + list(distortion or [])}


def log_fit(fit: dict) -> None:
    """One line per camera of {camera: [kept, dropped]}."""
    for cam, (kept, dropped) in sorted(fit.items()):
        logger.info(f"  board-fit filter cam {cam}: dropped {dropped} of {kept + dropped} "
                    f"tags or points ({100.0 * dropped / max(kept + dropped, 1):.1f} %)")


class EdgeViews:
    def __init__(self, block: dict | None):
        self.block = dict(block or {})
        self.cfg = C.load(self.block)
        self.cams: dict[int, C.CamCfg] = {}
        self._dets: dict = {}
        self.fit: dict = {}                 # camera -> [kept, dropped by the board-fit filter]

    def __getstate__(self):
        state = dict(vars(self))
        state["_dets"] = {}                 # remap tables: rebuilt per process from the map cache
        return state

    @property
    def enabled(self) -> bool:
        return self.cfg.get("enabled") is True

    @property
    def runtime(self) -> dict:
        return self.cfg["runtime"]

    @property
    def map_cache_dir(self) -> str | None:
        return self.runtime.get("map_cache_dir")

    @property
    def prepared(self) -> bool:
        return bool(self.cams)

    def provisional_sig(self) -> str:
        return C.provisional_sig(self.cfg)

    def prepare(self, cameras, init_models=None, calibrated=()) -> str | None:
        """Resolve every camera: `cameras` is a list of CameraProbe (camera id = position)
        or {camera id: CameraProbe}; `init_models` likewise ({type, params} or None each).
        `calibrated`: camera ids whose init model is a solved one (True = every camera), for
        `choose.board_fit: auto`.
        Returns the cache-key signature, or None when edge views end up off for every camera
        (plain detection, plain key)."""
        if not isinstance(cameras, dict):
            cameras = dict(enumerate(cameras))
        if not isinstance(init_models, dict):
            init_models = dict(enumerate(init_models or []))
        names = {cid: c.topic for cid, c in cameras.items()}
        for k in self.cfg.get("cameras") or {}:
            if not any(C._key_matches(k, cid, t) for cid, t in names.items()):
                logger.warning(f"edge_views: cameras key {k!r} matches none of the "
                               f"{len(cameras)} cameras {names}; ignored")
        self.cams, self._dets = {}, {}
        for cid, cam in sorted(cameras.items()):
            im = init_models.get(cid)
            c = C.resolve(self.cfg, cid, cam.width, cam.height, im, cam.topic,
                          log=logger.warning,
                          calibrated=calibrated is True or cid in calibrated)
            self.cams[cid] = c
            filt = "on" if c.choose.board_fit and c.choose.fit_drop else "off"
            if c.enabled:
                logger.info(f"edge_views cam {cid} ({cam.topic}): {c.width}x{c.height} "
                            f"{c.model.type}, theta_max {c.theta_max_deg:.1f} deg, "
                            f"LIT {list(c.lits)}, {len(c.views)} views at "
                            f"{sorted({round(v.theta, 1) for v in c.views})} deg, "
                            f"board_fit {'on' if c.choose.board_fit else 'off'}, fit filter {filt}")
            else:
                logger.info(f"edge_views cam {cid} ({cam.topic}): off (plain detection)")
        if not any(c.enabled for c in self.cams.values()):
            return None
        return C.edge_sig(self.cams)

    def camera(self, cid) -> C.CamCfg | None:
        c = self.cams.get(cid)
        return c if c is not None and c.enabled else None

    def ensure_maps(self) -> None:
        """Build every enabled camera's remap tables into the map cache (the pool's parent
        does this once, so workers only mmap them)."""
        d = self.map_cache_dir
        if not d:
            return
        for c in self.cams.values():
            if c.enabled and c.views:
                t0 = time.perf_counter()
                path = ensure_maps(c.model, list(c.views), d)
                dt = time.perf_counter() - t0
                if dt > 0.5:
                    logger.info(f"edge_views cam {c.cam_id}: built {len(c.views)} view maps "
                                f"in {dt:.1f} s -> {path}")

    def map_bytes(self) -> int:
        return sum(map_bytes(c.views) for c in self.cams.values() if c.enabled)

    def detector(self, cid, detect_fn) -> EdgeDetector:
        det = self._dets.get(cid)
        if det is None:
            cam = self.cams[cid]
            views = load_views(cam.model, list(cam.views), self.map_cache_dir)
            det = self._dets[cid] = EdgeDetector(cam, views, detect_fn)
        return det

    def detect(self, cid, gray: np.ndarray, detect_fn, board_xy=None, align=None,
               whole=None) -> tuple[dict, dict]:
        """{group: (k,2) pixels}, stats for one frame of edge-enabled camera `cid` (a group is
        an AprilGrid tag's 4 corners or one point of another board).
        `board_xy`: board coordinates of the points, (4 * tags, 2) for AprilGrid or
        (groups, k, 2), for `choose.board_fit`; `align`, `whole`: see `EdgeDetector`."""
        tags, st = self.detector(cid, detect_fn).detect(gray, board_xy, align, whole)
        if "fit_dropped" in st:
            f = self.fit.setdefault(cid, [0, 0])
            f[0] += st["kept"]
            f[1] += st["fit_dropped"] + st["fit_none_dropped"]
        return tags, st

    def log_fit(self) -> None:
        """Log what the board-fit filter dropped in this process (single-core detection; the
        pool logs its workers' counts itself), then reset."""
        log_fit(self.fit)
        self.fit = {}
