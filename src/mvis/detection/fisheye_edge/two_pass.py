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
"""Camera-only two-pass edge views (`edge_views.two_pass`), on by default.

A plain pass (no edge views) is detected and solved; the edge pass then renders its views
from the solved models of the cameras that need them, so it needs no initial model and
`choose.board_fit: auto` turns on there. `auto` picks the fisheye cameras whose solved model
spans more than TWO_PASS_FOV_DEG across the frame corners; `true` takes every fisheye
camera. Cameras with an explicit edge-view model always take the edge pass with that model.
Pinhole-step models (radtan, fov) never do. An `equidistant` camera's edge pass is solved
without the corners past EQUIDISTANT_MAX_DEG. The edge pass is solved from the plain pass's lens, and
its result is dropped when it is clearly worse (`edge_pass_worse`). `edge_views.enabled: false` turns it off. cam-IMU
runs do not use this module.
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
# equidistant (gtsam Cal3Fisheye) has no pixel at or past 90 deg: such a corner costs nothing, then its full
# error once a step moves it inside. The cost jumps, LM rejects the step and stalls (TUM-VI fx 382 -> 397).
EQUIDISTANT_MAX_DEG = 88.0
# the edge pass is dropped when a camera's median error is over both limits: rim corners raise it by up to
# a fifth (63 fits on 7 lenses); a solve stuck at its start raised it 17-19x (X6, eucm, 0.39 -> 7.3 px)
WORSE_FACTOR = 2.0
WORSE_PX = 0.5
PLAIN = "detections_plain.json"
FINAL = "detections.json"


def mode(edge_block: dict | None) -> str:
    """'off' (enabled false or two_pass false) | 'auto' (the default) | 'on'."""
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


def drop_past_equidistant(det, cameras, log=logger.info) -> None:
    """Take the corners past EQUIDISTANT_MAX_DEG, under the solved `cameras`, out of the frames of the
    equidistant ones. The frames themselves and the saved detections stay complete."""
    for cam in cameras:
        if str(cam.distortion_model).lower() != "equidistant":
            continue
        model = FisheyeModel("equidistant", [*cam.intrinsics, *cam.distortion[:N_DIST["equidistant"]]])
        n = 0
        for f in det.all_frames_full_rate.get(cam.camera_id, []):     # all_frames holds the same objects
            if not f.observations:
                continue
            rays, ok = model.unproject(np.asarray([o.pixel for o in f.observations], float))
            keep = ok & (rays[:, 2] > np.cos(np.radians(EQUIDISTANT_MAX_DEG)))
            n += int((~keep).sum())
            f.observations = [o for o, k in zip(f.observations, keep) if k]
        if n:
            log(f"two-pass cam {cam.camera_id}: {n} corners past {EQUIDISTANT_MAX_DEG:.0f} deg left out, "
                f"equidistant cannot use them; kb4 can")


def _corners(det, cid) -> int:
    return sum(len(f.observations) for f in (det.all_frames_full_rate or {}).get(cid, []))


def _may_need_edge(board, cfg: dict, models) -> bool:
    """With `enabled: auto`, whether the run can end in an edge pass: an AprilGrid seen by a
    camera with a fisheye model, or with an explicit edge-view model. Else it is one plain pass,
    as with edge views off."""
    fisheye = any(str(m).lower() in SUPPORTED and str(m).lower() not in PINHOLE_STEP
                  for m in models or ())
    explicit = any(((b or {}).get("model") or {}).get("type")
                   for b in (cfg.get("defaults"), *(cfg.get("cameras") or {}).values()))
    return hasattr(board, "edge_views") and (cfg.get("enabled") is True or fisheye or explicit)


def edge_pass_worse(plain, edge) -> str | None:
    """Why the edge-pass result cannot replace the plain one, or None: its solve is still stuck, its joint
    solve broke, or a camera is missing or fits clearly worse. A fault the plain result has too does not count."""
    for field, what in (("lm_rescue", "the solve is stuck"), ("joint_solve", "the joint solve broke")):
        if (getattr(edge, field, None) or {}).get("failed") and not (getattr(plain, field, None) or {}).get("failed"):
            return what
    new = {e.camera_id: e.median for e in getattr(edge, "reprojection_errors", None) or ()}
    for e in getattr(plain, "reprojection_errors", None) or ():
        if e.camera_id not in new:
            return f"cam {e.camera_id} has no result"
        # written so that a nan median counts as worse
        if not new[e.camera_id] <= max(WORSE_FACTOR * e.median, e.median + WORSE_PX):
            return f"cam {e.camera_id} median error {e.median:.2f} -> {new[e.camera_id]:.2f} px"
    return None


def detect_and_solve(board, board_cfg, detect, solve, topics=None, log=logger.info, models=None):
    """Detect and solve one camera-only run; returns (detection, solve result, cache name).

    `detect(board, cache_name, edge_models)` -> DetectionResult and `solve(detection,
    board, start)` -> (result or None, elapsed, extras) come from the caller; `start` = {camera
    id: solved CameraParams} to start from, None on the plain pass; `topics` = {camera
    id: name} for the `cameras:` keys, `models` = the cameras' configured model names. With
    edge views off, or with nothing that could need them, this is one pass."""
    dc = getattr(board_cfg, "detection", None)
    block = getattr(dc, "edge_views", None) or {}
    m, cfg = mode(block), C.load(block)
    if m == "off" or not _may_need_edge(board, cfg, models):
        det = detect(board, FINAL, None)
        return det, solve(det, board, None), FINAL
    from mvis.detection.board_factory import create_board

    def with_edge(on: bool):
        if (board.edge_views is not None) == on:
            return board
        return create_board(dataclasses.replace(board_cfg, detection=dataclasses.replace(
            dc, edge_views={**block, "enabled": on})))
    plain, edge = with_edge(False), with_edge(True)
    log("two-pass: plain pass")
    det1 = detect(plain, PLAIN, None)
    res1 = solve(det1, plain, None)
    if res1[0] is None:
        return det1, res1, PLAIN
    em = edge_models(res1[0].cameras, det1.image_sizes, m, cfg, topics, log,
                     det1.all_frames_full_rate)
    if not em:
        return det1, res1, PLAIN
    log(f"two-pass: edge pass for cameras {sorted(em)}")
    det2 = detect(edge, FINAL, em)
    for cid in sorted(em):
        log(f"two-pass cam {cid}: {_corners(det1, cid)} plain -> {_corners(det2, cid)} edge corners")
    drop_past_equidistant(det2, [c for c in res1[0].cameras if c.camera_id in em], log)
    res2 = solve(det2, edge, {c.camera_id: c for c in res1[0].cameras if c.camera_id in em})
    why = "the solve failed" if res2[0] is None else edge_pass_worse(res1[0], res2[0])
    if why:
        logger.warning("two-pass: edge pass dropped (%s), keeping the plain pass", why)
        res1[0].edge_pass_dropped = why
        return det1, res1, PLAIN
    return det2, res2, FINAL
