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
"""Per-frame edge detection for one camera. The board detector is injected
(`detect_fn(img, lit, max_scale) -> {group id: (k,2) pixels}`; `AprilTagBoard` passes its own
adaptive detect at that large-image threshold, one group of 4 corners per tag; every other
board passes its own detect, one group per point, and `multi_lit = False` on the function
asks for a single native pass), so this module needs no board.

Per frame:
1. native: the board's plain detector (`native.plain`, `detect_fn(img, None, None)`), then one
   pass per LIT at `native_max_scale`; the first pass that finds a tag wins;
2. prior: unproject native tag centres, gate only views whose widened FOV holds one
   (all views when native found nothing);
3. gate: direct linear render at gate size, single-scale detect;
4. full: cubic render at full size, adaptive detect at LIT >= view size, only where the gate fired;
5. choose().

`align(ref, view)` (boards numbered by the image layout alone) renumbers each view's
candidates to agree with the native points, or with the views taken so far. `whole`: the
board's point count; a view whose detector finds every point confirms them itself (the
detector has checked the whole grid), as a second view would.
"""
from __future__ import annotations

import time

import numpy as np

from mvis.detection.aprilgrid_fast import share_blur
from mvis.detection.fisheye_edge import views as V
from mvis.detection.fisheye_edge.choose import choose, choose_board


class EdgeDetector:
    STAGES = ("native", "prior", "gate", "full", "choose")

    def __init__(self, cam, views: list, detect_fn):
        self.cam = cam
        self.model = cam.model
        self.views = views
        self.detect_fn = detect_fn
        self.t = {k: 0.0 for k in self.STAGES}
        self.n = {"frames": 0, "gated": 0, "full": 0}

    def native(self, gray) -> dict:
        tags: dict = {}
        multi = getattr(self.detect_fn, "multi_lit", True)
        lits = self.cam.lits if multi else self.cam.lits[:1]
        if multi and self.cam.native_plain:
            # the board's plain detector first (lit None), so edge views never find less on
            # the native frame than a run without them; the LIT passes below only add tags
            tags.update(self.detect_fn(gray, None, None))
        with share_blur():                 # every LIT pass blurs the same frame: blur once
            for lit in lits:
                for t, c in self.detect_fn(gray, lit, self.cam.native_max_scale).items():
                    tags.setdefault(t, c)
        return tags

    def select(self, nat: dict) -> list[int]:
        if not nat or not self.views:
            return list(range(len(self.views)))
        cen = np.array([c.mean(0) for c in nat.values()])
        rays, ok = self.model.unproject(cen)
        rays = rays[ok]
        if not len(rays):
            return list(range(len(self.views)))
        m = self.cam.prior_margin
        return [i for i, v in enumerate(self.views) if v.contains(rays, m).any()]

    def detect(self, gray: np.ndarray, board_xy=None, align=None, whole=None) -> tuple[dict, dict]:
        T = self.t
        t0 = time.perf_counter()
        nat = self.native(gray)
        t1 = time.perf_counter()
        T["native"] += t1 - t0
        sel = self.select(nat) if self.views else []
        t2 = time.perf_counter()
        T["prior"] += t2 - t1
        cands: dict = {}
        for i in sel:
            v = self.views[i]
            ta = time.perf_counter()
            g = v.spec.gate_size
            hit = self.detect_fn(V.render_gate(v, gray), max(1000.0, float(g)), 1.0)
            tb = time.perf_counter()
            T["gate"] += tb - ta
            if not hit:
                continue
            img = V.render_full(v, gray)
            found = self.detect_fn(img, max(1000.0, float(v.size)), self.cam.full_max_scale)
            self.n["full"] += 1
            mapped = {}
            for tag, cv_ in found.items():
                uv, ok = V.to_fisheye(self.model, v, cv_)
                ok &= ((uv[:, 0] >= 0) & (uv[:, 0] <= self.cam.width - 1)
                       & (uv[:, 1] >= 0) & (uv[:, 1] <= self.cam.height - 1))
                if ok.all():
                    d = float(np.hypot(*(cv_.mean(0) - v.c)))
                    mapped[tag] = (uv, d, float(np.degrees(np.arctan(d / v.f))))
            if whole is not None and len(found) == whole:
                mapped = {t: c + (True,) for t, c in mapped.items()}      # self-confirmed
            if align is not None and mapped:
                ref = nat or {t: cs[0][0] for t, cs in cands.items()}
                mapped = align(ref, mapped)
            for tag, c in mapped.items():
                cands.setdefault(tag, []).append(c)
            T["full"] += time.perf_counter() - tb
        t3 = time.perf_counter()
        if self.cam.choose.board_fit and board_xy is not None:
            tags, st = choose_board(nat, cands, self.model.theta_deg, self.cam.choose,
                                    self.model.unproject, board_xy)
        else:
            tags, st = choose(nat, cands, self.model.theta_deg, self.cam.choose)
        T["choose"] += time.perf_counter() - t3
        self.n["frames"] += 1
        self.n["gated"] += len(sel)
        st.update(native=len(nat), gated=len(sel), kept=len(tags))
        return tags, st
