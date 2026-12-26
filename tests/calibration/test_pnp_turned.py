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
"""Board poses for a board near the edge of a very wide lens: PnP on the plane x/z, y/z drops rays
past 80 deg, so such a view kept too few corners and got no pose. It is solved again in a view
turned so the board's mean ray is the axis."""
import cv2
import numpy as np
import pytest

import mvis.calibration.initializer as I
from mvis.camera.camera_model import build_camera_model

K = np.array([[300.0, 0, 640], [0, 300.0, 480], [0, 0, 1]])
MODELS = {"kb4": [0.0, 0.0, 0.0, 0.0], "double_sphere": [-0.25, 0.62]}   # both reach 120 deg off-axis


def _view(model, off_axis_deg, dist=0.35):
    """Board points, pixels and true (rvec, tvec) for a 7 x 9 board of 4 cm squares facing the
    camera, its centre `off_axis_deg` from the axis."""
    g = np.array([[x, y, 0.0] for y in range(9) for x in range(7)]) * 0.04
    g -= g.mean(0)
    a = np.radians(off_axis_deg)
    z = np.array([np.sin(a), 0.0, np.cos(a)])
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    t = dist * z
    cam = build_camera_model(model, np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], MODELS[model]])
    px = np.array([cam.project(p) for p in g @ R.T + t])
    assert np.isfinite(px).all()
    return g, px, cv2.Rodrigues(R)[0], t


def _solve(model, g, px):
    return I.board_pose_pnp(g, px, K, np.array(MODELS[model]), model, cv2.SOLVEPNP_IPPE, 8, 2.0)


@pytest.mark.parametrize("model", list(MODELS))
def test_a_board_past_80_degrees_gets_its_pose(model, monkeypatch):
    g, px, r, t = _view(model, 100)
    with monkeypatch.context() as m:              # the plane alone: the cap leaves too few corners
        m.setattr(I, "_turned_points", lambda *a: None)
        assert _solve(model, g, px) is None
    rv, tv, n = _solve(model, g, px)
    rot = np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(rv)[0].T @ cv2.Rodrigues(r)[0])[0])
    assert rot < 1e-6 and np.linalg.norm(tv.ravel() - t) < 1e-6 and n == len(g)


@pytest.mark.parametrize("model", list(MODELS))
def test_a_view_with_a_pose_on_the_plane_is_not_turned(model, monkeypatch):
    """A board inside 80 deg keeps today's solve: the turned view is not even built."""
    g, px, r, t = _view(model, 40)
    monkeypatch.setattr(I, "_turned_points", lambda *a: pytest.fail("turned"))
    assert _solve(model, g, px) is not None


def test_the_turned_view_only_when_the_cap_cost_corners(monkeypatch):
    """A view that fails with every corner in (here: a gate it cannot pass) is not retried."""
    g, px, r, t = _view("kb4", 40)
    px[::2] += 30.0                               # half the corners 30 px off: no pose passes 2 px
    calls = []
    real = I._turned_points
    monkeypatch.setattr(I, "_turned_points", lambda *a: calls.append(1) or real(*a))
    assert _solve("kb4", g, px) is None and calls == [1]    # built, then not solved: no corner gained
