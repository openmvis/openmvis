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
"""`board.detection.edge_views` config: defaults, presets, per-camera overrides, and the
resolved per-camera values.

Keys are merged in this order (later wins): DEFAULTS < preset < the user's block; for one
camera, `defaults` < `cameras[<key>]`, where the key can be the camera index (0, "0"), the
topic ("/cam0") or its first path part ("cam0"). Every derived value has an absolute override
(`native.lit`, `views.size`, `views.focal`, `views.gate_size`, `choose.confirm_px`,
`choose.centre_px`), which wins. Edge views run only with the top-level `enabled: true`;
a camera's own `enabled: false` gives that camera plain AprilTagBoard detection.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from mvis.detection.fisheye_edge.choose import ChooseCfg
from mvis.detection.fisheye_edge.model import FisheyeModel
from mvis.detection.fisheye_edge.views import layout

CODE_VERSION = "mvis.fisheye_edge/3"   # 2: no lens image circle; 3: kb4 fold masked

DEFAULTS: dict = {
    "enabled": False,
    "preset": None,
    "defaults": {
        "enabled": True,
        # init = the camera's initial model (cam-IMU: camera_input.path; camera-only:
        # cameras[i].distortion_model + initial_intrinsics/initial_distortion)
        # | {type, params}. Views reach out to the model's valid range within the frame.
        "model": {"source": "init"},
        # LIT_i = max(rel_i * max(W,H), min(floor, max(W,H))), deduplicated; `lit` overrides
        "native": {"lit_rel": [0.5, 0.25], "lit_floor": 1000, "lit": None, "max_scale": 1.0},
        "views": {
            "rings_deg": "auto",       # or a list, e.g. [65, 85]
            "theta_max_deg": None,     # optional cap on the outer limit (half the lens FOV)
            "ring_start_deg": 55.0,
            "ring_step_frac": 0.29,    # x fov_deg
            "edge_margin_frac": 0.17,  # last ring <= theta_max - frac * fov_deg
            "n_az": "auto",            # ceil(360 sin(theta) / (0.65 fov)), int or per-ring list
            "az_offset_deg": "auto",   # half-step stagger on odd rings
            "fov_deg": 70.0,
            "focal": "auto",           # sqrt(radial * tangential px/rad at the ring) | fov | px
            "size": "auto",            # 2 f tan(fov/2), even | px
            "gate_frac": 0.5,          # gate view = frac x size (0.36 lost tags on L2) ...
            "gate_min_px": 600,        # ... but at least this (capped at size): small views gate at full res
            "gate_size": None,         # px override
            "prior_margin": 0.5,       # gate only views whose fov widened 50 %/side holds a native tag
            "full_max_scale": None,    # adaptive detect on fired views (None = AprilTagBoard auto)
        },
        "choose": {
            "edge_deg": 55.0,
            "drop_native_deg": 75.0,
            "confirm_mrad": 1.56,      # px = confirm_mrad * f_fisheye / 1000
            "confirm_px": None,
            "centre_deg": 16.7,        # max angle of a view candidate from its view axis
            "centre_px": None,
        },
    },
    "runtime": {
        "map_cache_dir": "~/.cache/mvis/fisheye_edge",
        "start_method": "spawn",
        "jobs_chunk": 16,              # contiguous frames of one camera per pool job
        "log_every": 200,              # pool progress line every N frames (0 = off)
    },
    "cameras": {},
}

# L2 Pro (4000x3000, two ~200 deg fisheyes): reproduces the reference edge_detect.py v1/M1.1
# exactly. One averaged KB4 model serves both cameras (the view round trip is exact for any
# model).
PRESETS: dict = {
    "l2pro": {
        "defaults": {
            "model": {"type": "kb4",
                      "params": [962.7, 962.4, 1993.0, 1508.8, -0.0288, 0.0006, -0.0030, 0.0006]},
            "native": {"lit": [2000, 1000], "max_scale": 1.0},
            "views": {
                "rings_deg": [65, 85],
                "n_az": 8,
                "az_offset_deg": [0, 22.5],
                "fov_deg": 70,
                "focal": "fov",        # (size/2)/tan(fov/2) = 999.7 px
                "size": 1400,
                "gate_size": 700,
            },
            "choose": {"confirm_px": 1.5, "centre_px": 300},
        },
    },
}


# blocks replaced whole, not merged key by key: a camera's `model: {source: init}` must not
# inherit a preset's `type`/`params`
REPLACE_KEYS = frozenset({"model"})


def deep_merge(a: dict, b: dict | None) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in REPLACE_KEYS:
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: str) -> dict:
    import yaml
    with open(os.path.expanduser(path)) as f:
        return yaml.safe_load(f) or {}


def preset_doc(name_or_path: str) -> dict:
    """A built-in preset (`PRESETS`) or a YAML file (its `edge_views:` key or the whole file)."""
    if name_or_path in PRESETS:
        return copy.deepcopy(PRESETS[name_or_path])
    p = os.path.expanduser(str(name_or_path))
    if not os.path.exists(p):
        raise ValueError(f"edge_views preset {name_or_path!r}: not one of {sorted(PRESETS)} "
                         "and no such file")
    doc = _read_yaml(p)
    return doc.get("edge_views", doc)


def load(block: dict | None) -> dict:
    """Full edge config from the `edge_views:` block (None or {} = DEFAULTS, i.e. off)."""
    block = block or {}
    cfg = DEFAULTS
    if block.get("preset"):
        cfg = deep_merge(cfg, preset_doc(block["preset"]))
    return deep_merge(cfg, block)


def unknown_keys(block: dict | None) -> list[str]:
    """Dotted keys of the user's block that DEFAULTS does not have (typos): top level,
    runtime, and every per-camera block (defaults, cameras.<key>, a preset file's too)."""
    out: list[str] = []
    block = block or {}

    def walk(d, ref, path):
        if not isinstance(d, dict):
            return
        for k, v in d.items():
            p = f"{path}.{k}" if path else str(k)
            if k not in ref:
                out.append(p)
            elif isinstance(ref[k], dict) and k not in REPLACE_KEYS:
                walk(v, ref[k], p)
    docs = [("", block)]
    if isinstance(block.get("preset"), str):
        try:
            docs.append((f"preset {block['preset']}: ", preset_doc(block["preset"])))
        except (ValueError, OSError):
            pass                       # load() reports a bad preset
    for pre, doc in docs:
        n0 = len(out)
        walk({k: v for k, v in doc.items() if k != "cameras"}, DEFAULTS, "")
        for k, v in (doc.get("cameras") or {}).items():
            walk(v, DEFAULTS["defaults"], f"cameras.{k}")
        out[n0:] = [pre + p for p in out[n0:]]
    return out


def _key_matches(key, index: int, topic: str | None) -> bool:
    if isinstance(key, int) and not isinstance(key, bool):
        return key == index
    k = str(key).strip().strip("/")
    if k.isdigit():
        return int(k) == index
    if not topic:
        return False
    # "/cam2" or "cam2" matches topic "cam2" (EuRoC dir) and "/cam2/image_raw" (bag topic);
    # a full key "/cam2/image_raw" matches that topic and EuRoC dir "cam2" (the run maps
    # topics to dirs the same way), not "/cam2/other"
    t = str(topic).strip().strip("/")
    return k == t or k == t.split("/")[0] or ("/" not in t and k.split("/")[0] == t)


def camera_block(cfg: dict, index: int, topic: str | None = None) -> dict:
    """`defaults` merged with every `cameras` entry that names this camera (in config order)."""
    out = copy.deepcopy(cfg["defaults"])
    for k, v in (cfg.get("cameras") or {}).items():
        if _key_matches(k, index, topic):
            out = deep_merge(out, v)
    return out


def unmatched_camera_keys(cfg: dict, n_cams: int, topics=None) -> list:
    """`cameras:` keys that name none of the n cameras (a typo, or a topic not in the run)."""
    topics = list(topics or []) + [None] * n_cams
    return [k for k in (cfg.get("cameras") or {})
            if not any(_key_matches(k, i, topics[i]) for i in range(n_cams))]


def any_enabled(cfg: dict, n_cams: int, topics=None) -> bool:
    """Edge views on (top-level `enabled`) for at least one of the n cameras."""
    if not cfg.get("enabled"):
        return False
    topics = list(topics or []) + [None] * n_cams
    return any(camera_block(cfg, i, topics[i]).get("enabled", True) for i in range(n_cams))


def lits(native: dict, W: int, H: int) -> list[float]:
    if native.get("lit"):
        return [float(x) for x in native["lit"]]
    m = float(max(W, H))
    floor = min(float(native["lit_floor"]), m)
    out = []
    for r in native["lit_rel"]:
        v = max(float(r) * m, floor)
        if v not in out:
            out.append(v)
    return out


# --- resolved camera config -------------------------------------------------------------
@dataclass
class CamCfg:
    cam_id: int
    topic: str | None
    enabled: bool
    width: int
    height: int
    model: FisheyeModel | None
    lits: tuple
    native_max_scale: float | None
    views: tuple = ()
    prior_margin: float = 0.5
    full_max_scale: float | None = None
    choose: ChooseCfg = field(default_factory=ChooseCfg)
    theta_max_deg: float = float("nan")

    def to_dict(self) -> dict:
        if not self.enabled:
            return {"cam": self.cam_id, "enabled": False}
        return {
            "cam": self.cam_id, "enabled": True, "size": [self.width, self.height],
            "model": self.model.to_dict(), "lits": list(self.lits),
            "native_max_scale": self.native_max_scale,
            "views": [[v.theta, v.az, v.f, v.size, v.gate_size] for v in self.views],
            "prior_margin": self.prior_margin, "full_max_scale": self.full_max_scale,
            "choose": vars(self.choose),
        }


def _model_from(mb: dict, init_model: dict | None) -> FisheyeModel:
    src = mb.get("source")
    typ = str(mb.get("type") or "").lower()
    if typ:
        return FisheyeModel(typ, mb["params"])
    if src in (None, "init"):
        if init_model is None:
            raise ValueError("edge_views model source 'init' needs the camera's initial model "
                             "(cam-IMU: camera_input.path; camera-only: initial_intrinsics); "
                             "or give model: {type, params}")
        return FisheyeModel(init_model["type"], init_model["params"])
    raise ValueError(f"bad edge_views model block {mb!r}")


WIDE_WARN_DEG = 110.0     # resolve warns above this uncapped auto theta_max


def resolve(cfg: dict, cam_key: int, W: int, H: int, init_model: dict | None = None,
            topic: str | None = None, log=None) -> CamCfg:
    """Resolve one camera. The outer limit theta_max is the angle of the farthest frame
    corner from the principal point, or the model's valid limit when that lies past it,
    capped by `views.theta_max_deg`. The corners keep the full rim reach (Insta360 X6: a
    side-midpoint rule cut theta_max 7-11 deg and lost 7-12 % of the >100-deg corners). On
    a lens whose image ends well inside the frame corners, the outer ring can be empty
    (Hilti 2026: a 103-deg ring, +32 % time): set views.theta_max_deg there."""
    cb = camera_block(cfg, cam_key, topic)
    nat = cb["native"]
    L = tuple(lits(nat, W, H))
    if not cb.get("enabled", True):
        return CamCfg(cam_key, topic, False, W, H, None, L, nat.get("max_scale"))
    model = _model_from(cb["model"], init_model)
    corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
    r_img = float(np.hypot(corners[:, 0] - model.cx, corners[:, 1] - model.cy).max())
    theta_max = math.degrees(model.theta_at_radius(r_img))
    cap = cb["views"].get("theta_max_deg")
    if cap is not None:
        theta_max = min(theta_max, float(cap))
    elif theta_max > WIDE_WARN_DEG and cb["views"].get("rings_deg") in (None, "auto") and log:
        log(f"edge_views cam {cam_key}: theta_max {theta_max:.1f} deg from the frame corners; "
            "if the lens image ends before them (a kb4 polynomial extrapolates past the lens), "
            "the outer rings render empty, costly views: set views.theta_max_deg to the lens's "
            "half FOV")
    vc = cb["views"]
    specs = layout(model, vc, theta_max)
    ch = cb["choose"]
    cpx = ch.get("confirm_px")
    if cpx is None:
        cpx = float(ch["confirm_mrad"]) * model.px_per_rad(0.0) / 1000.0
    choose = ChooseCfg(edge_deg=float(ch["edge_deg"]),
                       drop_native_deg=None if ch.get("drop_native_deg") is None else float(ch["drop_native_deg"]),
                       confirm_px=float(cpx), centre_deg=float(ch["centre_deg"]),
                       centre_px=None if ch.get("centre_px") is None else float(ch["centre_px"]))
    return CamCfg(cam_key, topic, True, int(W), int(H), model, L, nat.get("max_scale"),
                  tuple(specs), float(vc.get("prior_margin", 0.5)), vc.get("full_max_scale"),
                  choose, theta_max)


def edge_sig(cams) -> str:
    """12-char sha1 of the resolved configs of all cameras + CODE_VERSION (the cache key)."""
    cams = cams.values() if isinstance(cams, dict) else cams
    doc = {"code": CODE_VERSION, "cams": sorted((c.to_dict() for c in cams), key=lambda d: d["cam"])}
    return hashlib.sha1(json.dumps(doc, sort_keys=True, default=float).encode()).hexdigest()[:12]


def provisional_sig(cfg: dict) -> str:
    """Hash of the unresolved config (runtime excluded): the board's key until the loader
    resolves its cameras, so no key computed before that can match plain detection."""
    doc = {k: v for k, v in cfg.items() if k != "runtime"}
    return "cfg" + hashlib.sha1(json.dumps({"code": CODE_VERSION, "cfg": doc}, sort_keys=True,
                                           default=str).encode()).hexdigest()[:9]
