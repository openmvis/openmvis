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
"""Edge views on every board, not only AprilGrid: chessboard, ChArUco, circle grid and coded dot
board 78-98 deg off-axis in a 200-deg equidistant fisheye (1280 x 1024), through
``board.detect_camera`` (``detection.edge_views_mixin``). Edge views keep the native points at
the same accuracy, add a whole board the native pass misses, and keep one numbering per frame
(the boards numbered by their layout are aligned to the frame's own numbering)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mvis.boards import render_png as RP  # noqa: E402
from mvis.boards.codes import code_to_str, own_code  # noqa: E402
from mvis.detection.fisheye_edge.runtime import CameraProbe  # noqa: E402
from tests.detection.fisheye_edge.synth import edge_block, lens, project_eq, render  # noqa: E402

W, H = 1280, 1024
SIDE = 0.40                      # board texture width [m]
SCENES = [(85, 20, 35), (92, 200, 20), (78, 110, 45)]


def _boards():
    """(name, flat board image, board) with sizes in metres matching the image at SIDE wide."""
    from mvis.detection.charuco_board import CharucoBoard
    from mvis.detection.chessboard import Chessboard
    from mvis.detection.coded_dot_board import CodedDotBoard
    from mvis.detection.dot_board import DotBoard
    out = []
    img, i = RP.render_chessboard(10, 7, 480, 360, square_px=40)
    m = SIDE / img.shape[1]
    out.append(("chessboard", img, Chessboard(6, 9, 40 * m)))
    img, i = RP.render_charuco(8, 6, 50, 36, width=500, height=400)
    m = SIDE / img.shape[1]
    out.append(("charuco", img, CharucoBoard(6, 8, 50 * m, 36 * m, "DICT_5X5_250")))
    img, i = RP.render_dotboard(5, 7, 600, 440, spacing_px=50, dot_px=26, marks=False)
    m = SIDE / img.shape[1]
    out.append(("dotboard", img, DotBoard(7, 5, 50 * m, 26 * m)))
    code = own_code("10x6")
    img, i = RP.render_coded_dotboard(code, 56, 38, 24, 660, 440, marks=False)
    m = SIDE / img.shape[1]
    R, C = code.shape
    out.append(("coded_dotboard", img, CodedDotBoard(R, C, 56 * m, 38 * m, 24 * m, code_to_str(code), None)))
    return out


BOARDS = _boards()


def _scene(tex, theta_c, az, tilt_deg, dist):
    """The flat board image `tex` theta_c off-axis (as synth.scene); returns (fisheye image,
    texture px (edge coordinates) -> fisheye px)."""
    m_per_px = SIDE / tex.shape[1]
    tc, a = math.radians(theta_c), math.radians(az)
    d = np.array([math.sin(tc) * math.cos(a), math.sin(tc) * math.sin(a), math.cos(tc)])
    z = d
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    tl = math.radians(tilt_deg)
    x, z = math.cos(tl) * x + math.sin(tl) * z, -math.sin(tl) * x + math.cos(tl) * z
    R = np.stack([x, y, z], 1)
    t = d * dist - R[:, 0] * SIDE / 2 - R[:, 1] * tex.shape[0] * m_per_px / 2
    f, cx, cy = lens(W, H)
    img = render(f, cx, cy, W, H, R, t, tex, m_per_px)
    to_fish = lambda uv: project_eq(f, cx, cy, t + (np.asarray(uv) * m_per_px) @ np.stack([R[:, 0], R[:, 1]]))
    return img, to_fish


def _truth(board, tex):
    """{id: texture px in edge coordinates} from the board's own detector on its flat image."""
    obs = board.detect(tex)
    assert len(obs) == board.num_points(), "flat board not fully detected"
    return {o.point_id: np.asarray(o.pixel, float) + 0.5 for o in obs}


def _errors(board, found: dict, gt: dict) -> np.ndarray:
    """Per-point distance to the truth [px] under the board numbering (identity or one of the
    board's symmetries) that fits best: a frame must use one numbering throughout."""
    n = board.num_points()
    perms = [np.arange(n)] + list(board._edge_symmetries())
    return min((np.array([np.linalg.norm(found[i] - gt[int(p[i])]) for i in found]) for p in perms),
               key=np.median)


# 95-98 deg: past where this lens finds the chessboard or circle grid at all; 90 / 55: steep tilt
SCENES_ALL = SCENES + [(95, 300, 30), (98, 60, 40), (90, 150, 55)]


@pytest.mark.parametrize("board_fit", [False, True], ids=["angle_rules", "board_fit"])
@pytest.mark.parametrize("name,tex,board", BOARDS, ids=[b[0] for b in BOARDS])
def test_edge_views_on_every_board(name, tex, board, board_fit, tmp_path):
    """Per scene: edge views keep at least the native points, at no worse accuracy (median
    < 0.3 px, at most one more point past 1 px); where the native pass misses the board
    (chessboard, circle grid), a view that holds the whole board adds it. Also with
    `choose.board_fit` on (single points: neighbours' spread for the pixel scale), as a
    camera-only edge pass from a solved model runs it."""
    truth = _truth(board, tex)
    blk = edge_block(W, H, runtime={"map_cache_dir": str(tmp_path)})
    if board_fit:
        blk["defaults"]["choose"] = {"board_fit": True}
    board._init_edge_views(blk)
    board.prepare_edge_views([CameraProbe("cam0", W, H)])
    tot_nat = tot_edge = 0
    for theta_c, az, tilt in SCENES_ALL:
        img, to_fish = _scene(tex, theta_c, az, tilt, 0.45)
        gt = {i: to_fish(p[None])[0] for i, p in truth.items()}
        nat = {o.point_id: np.asarray(o.pixel) for o in board.detect(img)}
        found = {o.point_id: np.asarray(o.pixel) for o in board.detect_camera(img, 0)}
        assert len(found) >= len(nat), (name, theta_c, len(found), len(nat))
        if found:
            e = _errors(board, found, gt)
            assert np.median(e) < 0.3, (name, theta_c, np.median(e))
            far_nat = int((_errors(board, nat, gt) > 1).sum()) if nat else 0
            assert (e > 1).sum() <= far_nat + 1, (name, theta_c, (e > 1).sum(), far_nat)
        tot_nat += len(nat)
        tot_edge += len(found)
    if name in ("chessboard", "dotboard"):
        assert tot_edge > tot_nat, (name, tot_edge, tot_nat)


def test_layout_boards_have_their_symmetries():
    """A 9 x 6 inner-corner chessboard matches itself after a half turn; a 7-row circle grid
    under no turn (odd rows, as the renderer requires); ChArUco and coded dot board ids come
    from markers / code, so no renumbering."""
    by = {n: b for n, _, b in BOARDS}
    assert by["chessboard"]._edge_ids_from_layout and len(by["chessboard"]._edge_symmetries()) == 1
    assert by["dotboard"]._edge_ids_from_layout and by["dotboard"]._edge_symmetries() == []
    assert not by["charuco"]._edge_ids_from_layout and not by["coded_dotboard"]._edge_ids_from_layout


def test_align_renumbers_a_turned_view():
    """A view numbered after a half turn is renumbered onto the frame's ids."""
    _, _, board = BOARDS[0]
    p = board._edge_symmetries()[0]
    xy = board.all_points_3d()[:, :2] * 1000
    ref = {i: xy[i][None] for i in range(len(xy))}
    view = {int(p[i]): (xy[i][None] + 0.2, 1.0, 1.0) for i in range(len(xy))}
    out = board._edge_align(ref, view)
    assert all(np.allclose(out[i][0], xy[i][None] + 0.2) for i in range(len(xy)))
    assert board._edge_align({}, view) is view                 # nothing to agree with


def test_factory_passes_edge_views_to_every_board():
    from mvis.core.config import BoardConfig, DetectionConfig
    from mvis.detection.board_factory import create_board
    det = DetectionConfig(edge_views={"enabled": True}, workers=3)
    for cfg in (BoardConfig(board_type="chessboard", rows=6, cols=9, square_size=0.03, detection=det),
                BoardConfig(board_type="dotboard", rows=7, cols=5, square_size=0.03, dot_diameter=0.015,
                            detection=det)):
        b = create_board(cfg)
        assert b.edge_views is not None and b.detect_workers == 3 and b._edge_sig.startswith("cfg")
    plain = create_board(BoardConfig(board_type="chessboard", rows=6, cols=9, square_size=0.03))
    assert plain.edge_views is None and "_edge_sig" not in vars(plain)     # cache key unchanged
