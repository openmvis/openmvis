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
"""How the cameras of a synchronized rig are tied together by the instants at which they see the board.

The joint solve keeps one pose of the reference camera per instant. When the reference camera rarely sees the
board together with another camera, instants seen only by the others need a pose too (`rig_nodes`), and a camera
that never meets the reference is started from the camera it does meet (`link_parents`). `joint_solve_report`
says when the joint solve is not usable, so that such a run cannot pass for a success.
"""
from __future__ import annotations

import numpy as np

from mvis.io.frame_selector import nearest_ref

MIN_LINK_FRAMES = 5          # shared instants that tie two cameras together
WEAK_LINK_FRAMES = 10        # under this many with the reference, a stronger chain is taken
JOINT_BROKEN_PX = 3.0        # a camera is broken when its joint median is over this and over ...
JOINT_BROKEN_FACTOR = 5.0    # ... this many times its median when solved alone


def n_shared(a, b, tol: float) -> int:
    """How many of the sorted stamps `a` have one of the sorted stamps `b` within `tol`."""
    return int((nearest_ref(a, b)[1] <= tol).sum()) if len(a) and len(b) else 0


def cut_off(stamps: dict, ref: int) -> list:
    """Cameras no chain of cameras ties to `ref`: no frame within half a frame spacing of theirs.
    [] without a `ref` (its own solve failed)."""
    if ref not in stamps:
        return []
    ts = {c: np.sort(np.asarray(t, float)) for c, t in stamps.items()}
    gap = max((0.5 * float(np.median(np.diff(t))) for t in ts.values() if len(t) > 1), default=0.0)
    tied = {ref}
    while new := {c for c in ts if c not in tied and any(n_shared(ts[c], ts[o], gap) for o in tied)}:
        tied |= new
    return sorted(set(ts) - tied)


def link_parents(stamps: dict, ref: int, tol: float) -> dict:
    """{camera: the camera to align it to}: a maximum spanning tree over the shared instants, grown from
    `ref`. A camera with WEAK_LINK_FRAMES or more shared with `ref` stays on `ref`. Cameras tied to nothing
    by MIN_LINK_FRAMES are left out."""
    ts = {c: np.sort(np.asarray(t, float)) for c, t in stamps.items()}
    parents = {c: ref for c in ts if c != ref and n_shared(ts[c], ts[ref], tol) >= WEAK_LINK_FRAMES}
    linked = [ref, *parents]
    while True:
        best = max(((n_shared(ts[c], ts[p], tol), c, p) for c in ts if c not in linked for p in linked),
                   default=(0, None, None))
        if best[0] < MIN_LINK_FRAMES:
            return parents
        parents[best[1]] = best[2]
        linked.append(best[1])


def rig_nodes(frames: dict, poses: dict, extrinsics: dict, ref: int, min_pts: int, tol: float) -> list:
    """[(stamp, T_board_ref)] for the instants where a camera other than `ref` has a pose and `ref` has none.
    The pose comes from the camera with the most corners there; `extrinsics` are T_cam_ref."""
    def posed(c):
        return [(f, p) for f, p in zip(frames[c], poses[c]) if p is not None and f.num_points >= min_pts]
    ref_ts = np.sort([f.timestamp for f, _ in posed(ref)])
    free = sorted((f.timestamp, -f.num_points, c, p) for c in frames if c != ref and c in extrinsics
                  for f, p in posed(c) if n_shared([f.timestamp], ref_ts, tol) == 0)
    out, k = [], 0
    while k < len(free):
        same = [x for x in free[k:k + len(frames)] if x[0] - free[k][0] <= tol]
        t, _, c, p = min(same, key=lambda x: x[1])
        out.append((t, p.compose(extrinsics[c])))
        k += len(same)
    return out


def joint_solve_report(result, singles: dict, unlinked: dict) -> dict | None:
    """None when the joint solve is usable, else {failed, cameras, reasons}. `singles` = {camera: its result
    when solved alone}, `unlinked` = {camera: the most instants it shares with the rig}."""
    reasons = {c: f"cam{c} shares {n} views with the rest of the rig (at least {MIN_LINK_FRAMES} are needed), "
                  "so its extrinsic is not determined" for c, n in unlinked.items()}
    alone = {c: e.median for c, r in singles.items() if r is not None for e in r.reprojection_errors
             if e.camera_id == c}
    for e in result.reprojection_errors:
        m = alone.get(e.camera_id)
        if m is not None and not e.median <= max(JOINT_BROKEN_PX, JOINT_BROKEN_FACTOR * m):
            reasons.setdefault(e.camera_id, f"cam{e.camera_id} has a median error of {e.median:.1f} px in the "
                                            f"joint solve and {m:.2f} px when solved alone")
    if not reasons:
        return None
    return {"failed": True, "cameras": sorted(reasons), "reasons": [reasons[c] for c in sorted(reasons)]}
