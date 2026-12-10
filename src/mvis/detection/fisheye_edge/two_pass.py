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
"""Camera-only two-pass edge views (`edge_views.two_pass`).

A plain pass (no edge views) is detected and solved; the edge pass then renders its views
from the solved models of the cameras that need them, so it needs no initial model and
`choose.board_fit: auto` turns on there. `auto` picks the fisheye cameras whose solved model
spans more than TWO_PASS_FOV_DEG across the frame corners; `true` takes every fisheye
camera. Cameras with an explicit edge-view model always take the edge pass with that model.
Pinhole-step models (radtan, fov) never do. cam-IMU runs do not use this module.
"""
from __future__ import annotations

import dataclasses
import logging

import numpy as np

from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.model import PINHOLE_STEP, SUPPORTED, FisheyeModel
from mvis.detection.fisheye_edge.projection import N_DIST

logger = logging.getLogger("mvis.detection.fisheye_edge")

TWO_PASS_FOV_DEG = 140.0          # auto: edge pass for a solved full FOV above this
PLAIN = "detections_plain.json"
FINAL = "detections.json"


def mode(edge_block: dict | None) -> str:
    """'off' (no block, enabled false or two_pass false) | 'auto' | 'on'."""
    cfg = C.load(edge_block)
    tp = cfg.get("two_pass", "auto")
    if tp != "auto" and not isinstance(tp, bool):
        raise ValueError(f"edge_views.two_pass: {tp!r}, expected auto | true | false")
    if not cfg.get("enabled") or tp is False:
        return "off"
    return "on" if cfg.get("two_pass") is True else "auto"


def full_fov_deg(model: dict, W: int, H: int) -> float:
    """Full FOV [deg] of {type, params}: twice the farthest frame corner's angle."""
    return 2.0 * C.frame_theta_max_deg(FisheyeModel(model["type"], model["params"]), W, H)


def reach_deg(model: dict, frames) -> float | None:
    """Largest off-axis angle [deg] of the corners in `frames` (FrameObservations) under
    {type, params}; corners the model cannot unproject (past a kb4 turning point) are left out;
    None without corners."""
    px = [o.pixel for f in frames or () for o in f.observations]
    if not px:
        return None
    rays, ok = FisheyeModel(model["type"], model["params"]).unproject(np.asarray(px, float))
    if not ok.any():                 # corners past the model's range carry no angle
        return None
    return float(np.degrees(np.arccos(np.clip(rays[ok, 2], -1.0, 1.0))).max())


def edge_models(cameras, image_sizes: dict, m: str, cfg: dict, topics=None,
                log=logger.info, frames=None) -> dict:
    """{camera id: {type, params} from the solved CameraParams, or None (an explicit edge
    model decides)} of the cameras for the edge pass. `cfg`: the loaded edge_views config;
    `topics`: {camera id: name} for its `cameras:` keys. `frames`: the plain pass's {camera
    id: FrameObservations}; with `views.reach_margin_deg` set, the model also carries
    `reach_deg`, the farthest corner's angle (config.resolve caps theta_max with it)."""
    out = {}
    for cam in cameras:
        cid = cam.camera_id
        cb = C.camera_block(cfg, cid, (topics or {}).get(cid))
        if not cb.get("enabled", True):
            continue
        if (cb.get("model") or {}).get("type"):
            out[cid] = None
            log(f"two-pass cam {cid}: explicit model -> edge views")
            continue
        typ = str(cam.distortion_model).lower()
        if typ not in SUPPORTED or typ in PINHOLE_STEP:
            log(f"two-pass cam {cid}: {typ} -> plain")
            continue
        model = {"type": typ, "params": [float(v) for v in cam.intrinsics]
                 + [float(v) for v in cam.distortion][:N_DIST[typ]]}
        fov = full_fov_deg(model, *image_sizes[cid])
        wide = m == "on" or fov > TWO_PASS_FOV_DEG
        log(f"two-pass cam {cid}: FOV {fov:.1f} deg (plain-pass {typ}) -> "
            f"{'edge views' if wide else 'plain'}")
        if wide:
            if (cb.get("views") or {}).get("reach_margin_deg") is not None:
                r = reach_deg(model, (frames or {}).get(cid))
                if r is not None:
                    model["reach_deg"] = r
                    log(f"two-pass cam {cid}: boards seen to {r:.1f} deg")
            out[cid] = model
    return out


def _corners(det, cid) -> int:
    return sum(len(f.observations) for f in (det.all_frames_full_rate or {}).get(cid, []))


def detect_and_solve(board, board_cfg, detect, solve, topics=None, log=logger.info):
    """Detect and solve one camera-only run; returns (detection, solve result, cache name).

    `detect(board, cache_name, edge_models)` -> DetectionResult and `solve(detection,
    board)` -> (result or None, elapsed, extras) come from the caller; `topics` = {camera
    id: name} for the `cameras:` keys. Without edge views (or two_pass false) this is one
    pass, as before."""
    ev = getattr(board, "edge_views", None)
    m = mode(ev.block) if ev is not None else "off"
    if m == "off":
        det = detect(board, FINAL, None)
        return det, solve(det, board), FINAL
    from mvis.detection.board_factory import create_board
    dc = board_cfg.detection
    plain = create_board(dataclasses.replace(board_cfg, detection=dataclasses.replace(
        dc, edge_views={**dc.edge_views, "enabled": False})))
    log("two-pass: plain pass")
    det1 = detect(plain, PLAIN, None)
    res1 = solve(det1, plain)
    if res1[0] is None:
        return det1, res1, PLAIN
    em = edge_models(res1[0].cameras, det1.image_sizes, m, ev.cfg, topics, log,
                     det1.all_frames_full_rate)
    if not em:
        return det1, res1, PLAIN
    log(f"two-pass: edge pass for cameras {sorted(em)}")
    det2 = detect(board, FINAL, em)
    for cid in sorted(em):
        log(f"two-pass cam {cid}: {_corners(det1, cid)} plain -> {_corners(det2, cid)} edge corners")
    res2 = solve(det2, board)
    if res2[0] is None:
        log("two-pass: edge-pass solve failed, keeping the plain pass")
        return det1, res1, PLAIN
    return det2, res2, FINAL
