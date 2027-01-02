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
"""The native pass of the edge detector starts with the board's plain detector (`native.plain`),
so a run with edge views never finds less on the native frame than a run without."""
from types import SimpleNamespace

import numpy as np

from mvis.detection.apriltag_board import AprilTagBoard
from mvis.detection.fisheye_edge import config as C
from mvis.detection.fisheye_edge.detector import EdgeDetector

A, B, D = np.zeros((4, 2)), np.ones((4, 2)), np.full((4, 2), 2.0)


def _detector(fn, plain=True):
    cam = SimpleNamespace(model=None, lits=(640.0, 320.0), native_max_scale=1.0, native_plain=plain)
    return EdgeDetector(cam, [], fn)


def _fn(calls):
    def fn(img, lit, max_scale):
        calls.append((lit, max_scale))
        return {1: A} if lit is None else {1: B, 2: D}
    return fn


def test_plain_pass_runs_first_and_wins():
    calls = []
    tags = _detector(_fn(calls)).native(np.zeros((8, 8), np.uint8))
    assert calls == [(None, None), (640.0, 1.0), (320.0, 1.0)]
    assert tags[1] is A and tags[2] is D            # plain corners kept, LIT passes only add


def test_plain_off_is_the_lit_passes_alone():
    calls = []
    tags = _detector(_fn(calls), plain=False).native(np.zeros((8, 8), np.uint8))
    assert calls == [(640.0, 1.0), (320.0, 1.0)] and tags[1] is B


def test_single_pass_boards_are_not_run_twice():
    calls = []
    fn = _fn(calls)
    fn.multi_lit = False                             # every board but AprilGrid: its plain detector
    _detector(fn).native(np.zeros((8, 8), np.uint8))
    assert calls == [(640.0, 1.0)]


def test_aprilgrid_plain_call_uses_the_plain_settings(monkeypatch):
    b = AprilTagBoard(6, 6, 0.04, 0.3)
    seen = []
    monkeypatch.setattr(b, "detect", lambda img, **kw: seen.append((kw, b._runtime.get("edge_mid"))) or [])
    b._runtime["edge_mid"] = True                    # as during the edge pass of a kb4 camera
    img = np.zeros((8, 8), np.uint8)
    b._edge_detect_fn(img, None, None, split_merged=True)
    b._edge_detect_fn(img, 640.0, 1.0, split_merged=True)
    assert seen[0] == ({"segments": False}, False)   # no threshold, scale or split override; decode as plain
    assert seen[1][0] == {"max_scale": 1.0, "large_image_threshold": 640.0, "split_merged": True,
                          "segments": False} and seen[1][1] is True
    assert b._runtime["edge_mid"] is True            # restored


def test_plain_is_on_by_default_and_in_the_signature():
    assert C.DEFAULTS["defaults"]["native"]["plain"] is True
    on = C.CamCfg(0, None, True, 640, 480, None, (640.0,), 1.0)
    assert on.native_plain is True


def test_edge_views_keep_every_tag_of_the_plain_detector(tmp_path):
    """End to end on a rendered fisheye frame: with edge views on, AprilTagBoard returns every
    tag the plain detector finds (a rim view may still supply the corners: choose())."""
    from mvis.detection.fisheye_edge.runtime import CameraProbe
    from tests.detection.fisheye_edge.synth import edge_block, scene
    W, H = 1280, 1024
    img, *_ = scene(W, H, 85, 20, 35, 0.45)
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.0554, tag_spacing=0.3,
                      edge_views=edge_block(W, H, runtime={"map_cache_dir": str(tmp_path)}),
                      tag_decode={"threshold": "mean20", "segments": False})
    plain = {o.point_id: o.pixel for o in b.detect(img)}
    b.prepare_edge_views([CameraProbe("cam0", W, H)])
    edge = {o.point_id: o.pixel for o in b.detect_camera(img, 0)}
    assert plain and set(plain) <= set(edge)
