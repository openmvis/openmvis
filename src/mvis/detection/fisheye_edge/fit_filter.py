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
"""The board-fit filter on plain detections (`edge_views.fit_filter: true`, the default).

A camera with edge views filters inside its detector (`choose.choose_board`). Every other
camera is filtered here, after detection, from the frames the loader holds: the detections
on disk (cache, stream store) stay plain, so a cam-IMU run still reuses a camera-only run's
detections, and a changed filter setting needs no new detection. It needs a solved lens
model, so only the cam-IMU loaders call it (`camera_input.path`).
"""
from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from . import config as C
from .choose import choose_board
from .model import FisheyeModel
from .runtime import log_fit

logger = logging.getLogger(__name__)


def wanted(board) -> bool:
    """`fit_filter` is true (the default) for this board's detection block."""
    if not hasattr(board, "_init_edge_views"):          # a board without a fixed geometry
        return False
    block = getattr(board, "_runtime", {}).get("edge_block") or {}
    return block.get("fit_filter", True) is True


def _groups(board):
    """(points per group, board xy (groups, k, 2)): an AprilGrid tag's 4 corners, else one point."""
    if hasattr(board, "_num_tags"):
        return 4, np.array([board._points_3d[i][:2] for i in range(board._num_tags * 4)]).reshape(-1, 4, 2)
    return 1, np.asarray(board.all_points_3d())[:, None, :2]


def filter_frames(board, frames_by_cam: dict, init_models, topics=None, min_obs: int = 1) -> dict:
    """`frames_by_cam` with the board-fit filter applied to every camera that has no edge
    views and a solved model in `init_models` ({type, params} per camera); the input is not
    changed. Frames left with fewer than `min_obs` points are dropped. Logs the counts."""
    if not wanted(board) or not init_models:
        return frames_by_cam
    edge = getattr(board, "edge_views", None)
    cfg = C.load(getattr(board, "_runtime", {}).get("edge_block"))
    k, bxy = _groups(board)
    out, tally = dict(frames_by_cam), {}
    for cid, frames in frames_by_cam.items():
        im = init_models[cid] if cid < len(init_models) else None
        if im is None or (edge is not None and edge.camera(cid) is not None):
            continue                                    # no model, or filtered in its detector
        try:
            model = FisheyeModel(im["type"], im["params"])
        except ValueError as e:
            logger.warning(f"board-fit filter cam {cid}: {e}; not filtered")
            continue
        ch = C.camera_block(cfg, cid, topics[cid] if topics else None)["choose"]
        cc = C._choose_cfg(ch, model, fit=True, drop=True)
        kept = dropped = 0
        res = []
        for f in frames:
            by: dict = {}
            for o in f.observations:
                by.setdefault(o.point_id // k, []).append(o)
            nat = {g: np.array([o.pixel for o in sorted(os_, key=lambda o: o.point_id)], float)
                   for g, os_ in by.items() if len(os_) == k}
            good, _ = choose_board(nat, {}, model.theta_deg, cc, model.unproject, bxy)
            obs = [o for o in f.observations if o.point_id // k in good or len(by[o.point_id // k]) != k]
            kept += len(good)
            dropped += len(nat) - len(good)
            if len(obs) >= min_obs:
                res.append(f if len(obs) == len(f.observations) else replace(f, observations=obs))
        out[cid] = res
        tally[cid] = [kept, dropped]
    log_fit(tally)
    return out
