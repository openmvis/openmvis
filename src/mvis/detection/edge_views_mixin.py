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
"""Fisheye edge views for any board (``detection.fisheye_edge``).

``EdgeViewsMixin`` gives a board the ``board.detection.edge_views`` plumbing the detection
paths look for (``edge_views``, ``detect_workers``, ``prepare_edge_views``, ``detect_camera``).
``AprilTagBoard`` keeps its own ``detect_camera`` (corners grouped per tag, LIT passes,
segment quads); every other board runs the edge pipeline on single points: its own ``detect``
on the native frame and on each rendered view, one group per point id.

Boards whose ids come from the image layout alone (chessboard, circle grid) can be numbered
differently in a rendered view than in the frame: a view is turned against the fisheye image.
``_edge_symmetries`` lists the renumberings that map the board onto itself, and each view's
points are renumbered to agree with the frame's native points (or with the views already
taken) before the choose step compares them id by id.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("mvis.detection.fisheye_edge")


def point_symmetries(xy: np.ndarray, tol: float = 1e-6) -> list[np.ndarray]:
    """Id permutations p (point i lands on point p[i]) of the turns by 90, 180 and 270 degrees
    about the centroid that map the board's points `xy` (N, 2) onto themselves."""
    c = xy.mean(0)
    d = xy - c
    scale = max(float(np.abs(d).max()), 1e-12)
    out = []
    for rot in (np.array([[0.0, -1.0], [1.0, 0.0]]), -np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]])):
        r = d @ rot.T
        dist = np.linalg.norm(r[:, None, :] - d[None, :, :], axis=2)
        p = dist.argmin(1)
        if (dist[np.arange(len(p)), p] <= tol * scale).all() and len(set(p.tolist())) == len(p):
            out.append(p)
    return out


class EdgeViewsMixin:
    """Edge-view state and per-camera detection for a board (see the module doc)."""

    _edge = None                  # class defaults: not in vars(self), so not in the cache key
    _edge_sig = None
    _edge_ids_from_layout = False  # True: ids follow the image layout (no marker or code)

    def _init_edge_views(self, edge_views: dict | None, workers=None) -> None:
        """Set up ``board.detection.edge_views`` (on only with ``enabled: true``; ``auto`` is
        decided by ``fisheye_edge.two_pass``) and ``board.detection.workers``. Knobs that never
        change detections sit in the ``_runtime`` dict, out of the cache key."""
        self._runtime = {**self.__dict__.get("_runtime", {}), "workers": workers, "edge_warned": False}
        self._runtime["edge_block"] = edge_views          # for fit_filter without edge views
        if edge_views and edge_views.get("enabled") is True:
            from mvis.detection.fisheye_edge.runtime import EdgeViews
            self._edge = EdgeViews(edge_views)
            # until a loader resolves the cameras, the key carries the unresolved config
            self._edge_sig = self._edge.provisional_sig()

    @property
    def edge_views(self):
        """The board's ``fisheye_edge.runtime.EdgeViews`` (None when edge views are off)."""
        return self._edge

    @property
    def detect_workers(self):
        """``board.detection.workers`` as given (see ``io.detect_pool.resolve_workers``)."""
        return self.__dict__.get("_runtime", {}).get("workers")

    def prepare_edge_views(self, cameras, init_models=None, calibrated=()) -> None:
        """Resolve the edge-view cameras (``fisheye_edge.runtime.CameraProbe`` per camera,
        in camera order) before a cache key is computed: the key then carries the resolved
        per-camera config, or nothing when every camera ends up off. ``calibrated``: the
        camera ids (or True = all) whose init model is a solved one (board_fit auto)."""
        if self._edge is None:
            return
        self._edge_sig = self._edge.prepare(cameras, init_models, calibrated)

    # ------------------------------------------------------------------
    # Per-camera detection on single points (every board but AprilTagBoard)
    # ------------------------------------------------------------------

    def detect_camera(self, image: np.ndarray, cam_id: int = 0):
        """Detect one frame of camera ``cam_id`` (``io.frame_detector.detect_frame`` calls
        this): the edge-view pipeline for an edge-enabled camera, else ``detect``."""
        from mvis.core.types import Observation
        edge = self._edge
        self._last_edge_stats = None
        if edge is None:
            return self.detect(image)
        if not edge.prepared:
            if not self._runtime["edge_warned"]:
                self._runtime["edge_warned"] = True
                logger.warning("edge_views enabled, but this detection path did not resolve "
                               "the cameras: plain detection")
            return self.detect(image)
        cam = edge.camera(cam_id)
        if cam is None:
            return self.detect(image)
        import cv2
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        board_xy = None
        if cam.choose.board_fit:
            board_xy = self.all_points_3d()[:, None, :2]          # one point per group
        align = self._edge_align if self._edge_ids_from_layout else None
        points, stats = edge.detect(cam_id, gray, self._edge_detect_points, board_xy, align,
                                    whole=self.num_points())
        self._last_edge_stats = stats
        out = []
        for pid in sorted(points):
            px = np.asarray(points[pid], dtype=np.float64).reshape(-1, 2)[0]
            out.append(Observation(point_id=int(pid), pixel=px, row=int(px[1])))
        return out

    def _edge_detect_points(self, img: np.ndarray, lit=None, max_scale=None) -> dict:
        """The edge detector's board detector: {point id: (1, 2) pixel} of ``detect``. The
        AprilGrid scale knobs (``lit``, ``max_scale``) do not apply to this board."""
        return {int(o.point_id): np.asarray(o.pixel, np.float64).reshape(1, 2) for o in self.detect(img)}
    _edge_detect_points.multi_lit = False     # one native pass: the LIT list is AprilGrid's

    def _edge_symmetries(self) -> list[np.ndarray]:
        """Renumberings that map the board onto itself (cached; see ``point_symmetries``)."""
        sym = self.__dict__.get("_edge_sym_cache")
        if sym is None:
            sym = point_symmetries(np.asarray(self.all_points_3d(), float)[:, :2])
            self.__dict__["_edge_sym_cache"] = sym
        return sym

    def _edge_align(self, ref: dict, view: dict) -> dict:
        """``view`` ({id: entry}, entry[0] = fisheye pixels) renumbered by the board symmetry
        (identity included) that puts its points nearest to ``ref`` ({id: pixels}) on the ids
        both have. Unchanged when no symmetry shares an id with ``ref``."""
        best, best_d = None, np.inf
        n = len(self.all_points_3d())
        for p in [np.arange(n)] + list(self._edge_symmetries()):
            d = [float(np.linalg.norm(np.asarray(e[0]).reshape(-1, 2).mean(0)
                                      - np.asarray(ref[int(p[i])]).reshape(-1, 2).mean(0)))
                 for i, e in view.items() if int(p[i]) in ref]
            if d and float(np.median(d)) < best_d:
                best, best_d = p, float(np.median(d))
        if best is None:
            return view
        return {int(best[i]): e for i, e in view.items()}
