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
"""Merge native tags with edge-view candidates (pure; thresholds in angle units).

Rules (the L2 Pro reference detector's, generalised to angle units):
* a view candidate is *confirmed* when a second view agrees within `confirm_px` (fisheye px),
  or when it lies within `centre_deg` of its view axis (or `centre_px` of the view centre
  when that absolute override is set), where the view is least stretched;
* beyond `edge_deg` off-axis a confirmed view candidate replaces the native corners;
* native-only tags beyond `drop_native_deg` are dropped unless a view confirms them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChooseCfg:
    edge_deg: float = 55.0
    drop_native_deg: float | None = 75.0
    confirm_px: float = 1.5
    centre_deg: float = 16.7
    centre_px: float | None = None


def choose(native: dict, cands: dict, theta_deg, cfg: ChooseCfg) -> tuple[dict, dict]:
    """native {tag: (4,2)}, cands {tag: [(fisheye corners (4,2), dist_px, angle_deg), ...]},
    theta_deg((N,2) pixels) -> (N,) deg. Returns (tags, stats)."""
    out = dict(native)
    stats = {"added": 0, "replaced": 0, "unconfirmed": 0, "dropped": 0}
    nat_ids = list(native)
    th = {}
    if nat_ids:
        cen = np.array([native[t].mean(0) for t in nat_ids])
        # NaN = past the model's valid range: farther out than any threshold
        th = dict(zip(nat_ids, np.nan_to_num(np.asarray(theta_deg(cen), float), nan=180.0)))
    confirmed: set[int] = set()
    for tag, cs in cands.items():
        cs = sorted(cs, key=lambda c: c[2])
        best, dist, ang = cs[0]
        agree = any(np.abs(best - o[0]).max() <= cfg.confirm_px for o in cs[1:])
        near = dist <= cfg.centre_px if cfg.centre_px is not None else ang <= cfg.centre_deg
        if not (agree or near):
            stats["unconfirmed"] += 1
            continue
        confirmed.add(tag)
        if tag not in native:
            out[tag] = best
            stats["added"] += 1
        elif th[tag] > cfg.edge_deg:
            out[tag] = best
            stats["replaced"] += 1
    if cfg.drop_native_deg is not None:
        for tag in nat_ids:
            if tag not in confirmed and th[tag] > cfg.drop_native_deg:
                del out[tag]
                stats["dropped"] += 1
    return out, stats
