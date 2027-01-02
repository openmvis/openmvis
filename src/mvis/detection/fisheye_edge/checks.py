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
"""Static checks of `board.detection` (large_image_threshold, fast_paths, workers,
edge_views), shared by `core.config_validator` and `mvis check` (doctor). No images needed;
the layout is checked (and logged) when a run resolves the cameras."""
from __future__ import annotations

from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.model import SUPPORTED
from mvis.detection.fisheye_edge.projection import N_DIST


def check_detection(det, board_type: str = "apriltag", topics=None, init_models=None,
                    camera_only: bool = False) -> list:
    """[(status, id, message)] with status 'fail' | 'warn'. `det` is a DetectionConfig;
    `topics` (camera names in camera order) enables the unmatched-key check, `init_models`
    (per camera {type, params} or None; None for the list = unknown) the `source: init` check."""
    out = []
    lit = det.large_image_threshold
    if lit is not None:
        try:
            if float(lit) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            out.append(("fail", "board.detection.large_image_threshold",
                        f"large_image_threshold {lit!r} must be a positive number of pixels"))
    if not isinstance(det.fast_paths, bool):
        out.append(("fail", "board.detection.fast_paths", "fast_paths must be true or false"))
    w = det.workers
    ok_w = w is None or (isinstance(w, str) and w.strip().lower() == "auto") or (
        isinstance(w, int) and not isinstance(w, bool) and w >= 0)
    if not ok_w:
        out.append(("fail", "board.detection.workers",
                    f"workers {w!r} must be an integer >= 0, 'auto' or null"))
    ev = det.edge_views
    if ev is None or ev == {}:
        return out
    if not isinstance(ev, dict):
        return out + [("fail", "board.detection.edge_views", "edge_views must be a mapping")]
    for k in C.unknown_keys(ev):
        out.append(("fail", "board.detection.edge_views",
                    f"unknown key edge_views.{k} (see doc/fisheye_edge_views.md)"))
    try:
        cfg = C.load(ev)
    except (ValueError, OSError) as e:
        return out + [("fail", "board.detection.edge_views.preset", str(e))]
    if not _tri(cfg.get("fit_filter", True)):
        out.append(("fail", "board.detection.edge_views.fit_filter",
                    f"fit_filter {cfg.get('fit_filter')!r} must be auto, true or false"))
    if not _tri(cfg.get("two_pass")):
        out.append(("fail", "board.detection.edge_views.two_pass",
                    f"two_pass {cfg.get('two_pass')!r} must be auto, true or false"))
    on = cfg.get("enabled")
    if not _tri(on):
        return out + [("fail", "board.detection.edge_views.enabled",
                       f"enabled {on!r} must be auto, true or false")]
    from mvis.detection.board_factory import EDGE_VIEW_BOARDS
    auto = on == "auto" and camera_only      # the two-pass decides per camera
    if on is not True and not (auto and board_type in EDGE_VIEW_BOARDS):
        # the board-fit filter runs without edge views too (plain detection, then the filter)
        if ev.get("fit_filter") is True and camera_only:
            out.append(("warn", "board.detection.edge_views.fit_filter",
                        "fit_filter needs a solved lens model: without an edge pass a "
                        "camera-only run has none, so nothing is filtered"))
        if set(ev) - {"enabled", "fit_filter", "defaults", "cameras"} or any(
                set(b or {}) - {"choose"} for b in (ev.get("defaults"), *(ev.get("cameras") or {}).values())):
            out.append(("warn", "board.detection.edge_views",
                        "edge_views settings given but enabled is not true: edge views are off"))
        return out
    if board_type not in EDGE_VIEW_BOARDS:
        out.append(("fail", "board.detection.edge_views",
                    f"edge views need a board with a fixed geometry ({', '.join(EDGE_VIEW_BOARDS)}), "
                    f"not {board_type!r}"))
    if lit is not None and not auto:
        out.append(("warn", "board.detection.large_image_threshold",
                    "with edge views on, large_image_threshold applies to the plain native pass "
                    "(native.plain) and to cameras with edge views off; the extra native passes "
                    "use edge_views native.lit/lit_rel"))
    n = len(topics) if topics is not None else (len(init_models) if init_models else 0)
    if topics is not None:
        for k in C.unmatched_camera_keys(cfg, n, topics):
            out.append(("warn", "board.detection.edge_views.cameras",
                        f"edge_views cameras key {k!r} matches none of the cameras {list(topics)}"))
    blocks = [("defaults", cfg["defaults"])]
    blocks += [(f"cameras.{k}", C.deep_merge(cfg["defaults"], v))
               for k, v in (cfg.get("cameras") or {}).items() if isinstance(v, dict)]
    for name, cb in blocks:
        out += _check_camera_block(name, cb)
    if init_models is not None:
        for i in range(n):
            tp = topics[i] if topics is not None and i < len(topics) else None
            cb = C.camera_block(cfg, i, tp)
            mb = cb.get("model") or {}
            if cb.get("enabled", True) and not mb.get("type") and mb.get("source", "init") == "init":
                im = init_models[i] if i < len(init_models) else None
                if im is None:
                    out.append(("fail", "board.detection.edge_views.model",
                                f"camera {i}: model source init but no initial model "
                                "(camera_input.path / initial_intrinsics)"))
                elif str(im.get("type")).lower() not in SUPPORTED:
                    out.append(("fail", "board.detection.edge_views.model",
                                f"camera {i}: initial model {im.get('type')!r} not supported "
                                f"by edge views ({', '.join(SUPPORTED)})"))
    return out


def _tri(v) -> bool:
    """auto | true | false (not 1, 'yes', 'on')."""
    return v == "auto" or isinstance(v, bool)


def _check_camera_block(name: str, cb: dict) -> list:
    out = []
    fid = "board.detection.edge_views"
    mb = cb.get("model") or {}
    typ = str(mb.get("type") or "").lower()
    if typ:
        if typ not in SUPPORTED:
            out.append(("fail", f"{fid}.model", f"{name}: model type {typ!r} not supported "
                                               f"({', '.join(SUPPORTED)})"))
        else:
            n = 4 + N_DIST["kb4" if typ == "equidistant" else typ]
            got = len(mb.get("params") or [])
            if got != n and not (typ == "omni_radtan" and got == 8):
                out.append(("fail", f"{fid}.model", f"{name}: {typ} needs {n} params "
                                                   f"[fx, fy, cx, cy, dist...], got {got}"))
    elif not typ and mb.get("source", "init") != "init":
        out.append(("fail", f"{fid}.model", f"{name}: model needs source: init or a type "
                                           "with params"))
    if not _tri((cb.get("choose") or {}).get("board_fit", "auto")):
        out.append(("fail", f"{fid}.choose", f"{name}: choose.board_fit must be auto, true or false"))
    if not isinstance(cb.get("split_merged", True), bool):
        out.append(("fail", fid, f"{name}: split_merged must be true or false"))
    v = cb.get("views") or {}
    cap = v.get("theta_max_deg")
    if cap is not None:
        try:
            if not 0 < float(cap) < 180:
                raise ValueError
        except (TypeError, ValueError):
            out.append(("fail", f"{fid}.views", f"{name}: views.theta_max_deg must be in (0, 180)"))
    if v.get("ring_order", "outside_in") not in ("outside_in", "inside_out"):
        out.append(("fail", f"{fid}.views", f"{name}: views.ring_order must be outside_in or inside_out"))
    rm = v.get("reach_margin_deg")
    if rm is not None:
        try:
            if isinstance(rm, bool) or not 0 <= float(rm) < 90:
                raise ValueError
        except (TypeError, ValueError):
            out.append(("fail", f"{fid}.views", f"{name}: views.reach_margin_deg must be null or in [0, 90)"))
    for key in ("fov_deg", "gate_frac"):
        try:
            if float(v.get(key)) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            out.append(("fail", f"{fid}.views", f"{name}: views.{key} must be positive"))
    rings = v.get("rings_deg")
    n_rings = len(rings) if isinstance(rings, (list, tuple)) else None
    for key in ("n_az", "az_offset_deg", "focal", "size", "gate_size"):
        val = v.get(key)
        if isinstance(val, (list, tuple)) and len(val) != n_rings:
            out.append(("fail", f"{fid}.views",
                        f"{name}: views.{key} has {len(val)} values but rings_deg is "
                        + (f"{n_rings} rings" if n_rings is not None else
                           "auto (one value per ring needs an explicit rings_deg list)")))
    if v.get("focal") == "fov" and v.get("size") in (None, "auto"):
        out.append(("fail", f"{fid}.views", f"{name}: views.focal fov needs an explicit views.size"))
    try:
        if int(v.get("gate_min_px") or 0) < 0:
            raise ValueError
    except (TypeError, ValueError):
        out.append(("fail", f"{fid}.views", f"{name}: views.gate_min_px must be >= 0"))
    nat = cb.get("native") or {}
    if nat.get("lit") is not None and (not isinstance(nat["lit"], (list, tuple)) or not nat["lit"]):
        out.append(("fail", f"{fid}.native", f"{name}: native.lit must be a list of px values"))
    if not isinstance(nat.get("plain", True), bool):
        out.append(("fail", f"{fid}.native", f"{name}: native.plain must be true or false"))
    return out
