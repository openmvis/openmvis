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
"""Tests for the hollow coded dot board (mvis.detection.coded_dot_board.HollowCodedDotBoard): every dot one size,
1 = ring, 0 = solid. Whole and partial views, rotations, blur, a ring and a solid dot sharing one centre, what
happens when the hole closes or a solid dot gets a bright spot, the two board kinds not reading each other, and
the wiring into the rest of MVIS."""
import pickle

import cv2
import numpy as np
import pytest

from mvis.boards import codes
from mvis.boards.render_png import render_coded_dotboard, render_hollow_dotboard
from mvis.core.config import BoardConfig
from mvis.detection.board_factory import create_board
from mvis.detection.coded_dot_board import CodedDotBoard, HollowCodedDotBoard

S, D, HOLE = 60, 38, 20                     # px on the rendered board


def _board(name="12x7", hole=HOLE):
    code = codes.own_code(name)
    img, info = render_hollow_dotboard(code, S, D, hole, 1280, 720)
    return HollowCodedDotBoard(code.shape[0], code.shape[1], float(S), float(D), float(hole), code), img, info, code


def _truth(info, code, M=None):
    r, c = np.divmod(np.arange(code.size), code.shape[1])
    xy = np.column_stack([info["first_centre"][0] + c * S, info["first_centre"][1] + r * S])
    return xy if M is None else xy @ M[:, :2].T + M[:, 2]


def _check(obs, truth, tol=0.6):
    assert obs, "nothing detected"
    for o in obs:
        assert np.hypot(*(np.asarray(o.pixel) - truth[o.point_id])) < tol, o.point_id


@pytest.mark.parametrize("name", codes.OWN_CODES)
def test_whole_board_every_dot_at_its_place(name):
    code = codes.own_code(name)
    s, d = (60, 38) if code.shape[1] <= 15 else (40, 26)
    img, info = render_hollow_dotboard(code, s, d, d // 2 + (d // 2) % 2, 1280, 720)
    b = HollowCodedDotBoard(code.shape[0], code.shape[1], float(s), float(d), float(d // 2 + (d // 2) % 2), code)
    obs = b.detect(img)
    assert [o.point_id for o in obs] == list(range(code.size))
    r, c = np.divmod(np.arange(code.size), code.shape[1])
    xy = np.column_stack([info["first_centre"][0] + c * s, info["first_centre"][1] + r * s])
    assert np.abs(np.array([o.pixel for o in obs]) - xy).max() < 0.05      # rings and solid dots: the same centre


@pytest.mark.parametrize("angle", [0, 37, 90, 180, 270])
def test_ids_follow_the_board_when_it_is_turned(angle):
    b, img, info, code = _board()
    M = cv2.getRotationMatrix2D((640, 360), angle, 0.55)
    obs = b.detect(cv2.warpAffine(img, M, (1280, 720), borderValue=255, flags=cv2.INTER_AREA))
    assert len(obs) == code.size
    _check(obs, _truth(info, code, M))


def test_a_ring_and_a_solid_dot_have_the_same_centre_in_a_tilted_blurred_view():
    """The outline is filled before its centroid is taken, so the hole does not move the centre."""
    code = codes.own_code("12x7")
    ring_board, info = render_hollow_dotboard(code, S, D, HOLE, 1280, 720, marks=False)
    solid_board, _ = render_hollow_dotboard(np.zeros_like(code), S, D, HOLE, 1280, 720, marks=False)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1280, 0], [1280, 720], [0, 720]]),
                                    np.float32([[60, 40], [1180, 120], [1120, 640], [100, 600]]))
    view = lambda im: cv2.GaussianBlur(cv2.warpPerspective(im, H, (1280, 720), borderValue=255, flags=cv2.INTER_AREA),
                                       (0, 0), 0.8)
    b = HollowCodedDotBoard(7, 12, float(S), float(D), float(HOLE), code)
    uv_ring, _, _ = b._dots(view(ring_board))
    uv_solid, _, _ = b._dots(view(solid_board))
    assert len(uv_ring) == len(uv_solid) == code.size
    order = lambda uv: uv[np.lexsort((np.round(uv[:, 0]), np.round(uv[:, 1] / 20)))]
    assert np.abs(order(uv_ring) - order(uv_solid)).max() < 0.03


def test_a_part_of_the_board_is_identified_and_cut_dots_are_left_out():
    b, img, info, code = _board()
    x0, y0 = int(info["first_centre"][0] + 2.5 * S), int(info["first_centre"][1] + 0.5 * S)
    obs = b.detect(np.ascontiguousarray(img[y0:y0 + int(5.2 * S), x0:x0 + int(6.3 * S)]))
    ids = [o.point_id for o in obs]
    assert len(ids) >= 25 and all(1 <= i // 12 <= 5 and 3 <= i % 12 <= 8 for i in ids)
    _check(obs, _truth(info, code) - (x0, y0), tol=0.05)


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_a_small_blurred_board_is_still_read(sigma):
    b, img, info, code = _board()
    M = np.float32([[0.3, 0, 100], [0, 0.3, 80]])                         # dots 11 px wide, holes 6 px
    view = cv2.GaussianBlur(cv2.warpAffine(img, M, (640, 480), borderValue=255, flags=cv2.INTER_AREA), (0, 0), sigma)
    obs = b.detect(view)
    assert len(obs) >= 0.9 * code.size
    _check(obs, _truth(info, code, M), tol=0.3)


def test_closed_holes_refuse_the_frame_and_never_give_other_ids():
    """A board too small or too blurred to show its holes reads as all solid dots: no code, so no frame."""
    b, img, info, code = _board()
    M = np.float32([[0.3, 0, 100], [0, 0.3, 80]])
    view = cv2.GaussianBlur(cv2.warpAffine(img, M, (640, 480), borderValue=255, flags=cv2.INTER_AREA), (0, 0), 3.5)
    obs = b.detect(view)
    if obs:
        _check(obs, _truth(info, code, M), tol=1.0)
    solid, _ = render_hollow_dotboard(np.zeros_like(code), S, D, HOLE, 1280, 720)
    assert b.detect(solid) == []


def test_bright_spots_on_a_few_solid_dots_do_not_change_the_ids():
    """A reflection in the middle of a solid dot looks like a hole: the code's margin absorbs a few of them."""
    b, img, info, code = _board()
    truth = _truth(info, code)
    spoiled = img.copy()
    for pid in [i for i in range(code.size) if not code.flat[i]][::14]:    # 3 solid dots spread over the board
        cv2.circle(spoiled, tuple(int(round(v)) for v in truth[pid]), 9, 255, -1)
    obs = b.detect(spoiled)
    assert len(obs) >= code.size - 3
    _check(obs, truth, tol=0.3)


@pytest.mark.parametrize("light", ["shadow", "diagonal shadow", "spot", "slope"])
def test_uneven_light_does_not_change_the_bits(light):
    """A solid dot in shade is darker in grey levels than a lit neighbour's ink is black: the reader works on each
    dot's own white, so the light cancels."""
    b, img, info, code = _board()
    v, u = np.mgrid[0:720, 0:1280].astype(np.float32)
    gain = {"shadow": np.where(u < 650, 0.4, 1.0), "diagonal shadow": np.where(u + v < 1000, 0.5, 1.0),
            "spot": 0.35 + 0.65 * np.exp(-((u - 500) ** 2 + (v - 300) ** 2) / (2 * 70.0 ** 2)),
            "slope": 0.3 + 0.7 * u / 1280}[light]
    view = np.clip(cv2.GaussianBlur(img.astype(np.float32) * gain * 0.9 + 12, (0, 0), 0.7), 0, 255).astype(np.uint8)
    obs = b.detect(view)
    # the dot finder (shared with the size board) drops the one column on the dark side of a hard shadow edge
    assert len(obs) >= code.size - (7 if light == "shadow" else 0)
    _check(obs, _truth(info, code))                    # ids; a dot beside the shadow's edge sits 0.3 px off


def test_black_things_beside_a_pale_board_do_not_change_the_bits():
    """The black level comes from the dot's grid neighbours, not from whatever dark blob is nearest in the image."""
    b, img, info, code = _board()
    pale = (150 + 0.3 * img.astype(np.float32)).astype(np.uint8)          # ink at 150, white at 226
    for x, y in ((30, 100), (30, 360), (1250, 600)):
        cv2.circle(pale, (x, y), 19, 0, -1)
    obs = b.detect(pale)
    assert [o.point_id for o in obs] == list(range(code.size))


def test_the_bit_is_unknown_between_ring_and_solid():
    b, img, info, code = _board()
    grey = img.copy()
    ring = int(np.flatnonzero(code.ravel())[10])
    cv2.circle(grey, tuple(int(round(v)) for v in _truth(info, code)[ring]), HOLE // 2 + 1, 85, -1)   # hole two thirds dark
    uv, diam, label = b._dots(grey)
    marks = b._dot_marks(grey, label, uv)
    k = int(np.hypot(*(uv - _truth(info, code)[ring]).T).argmin())
    assert 0.6 <= marks[0][k] / np.nanmax(marks[1]) < 0.75
    grid = {(int(round((u - uv[:, 0].min()) / S)), int(round((v - uv[:, 1].min()) / S))): i for i, (u, v) in enumerate(uv)}
    bits = b._island_bits(grid, uv, diam, marks)
    assert bits[next(g for g, i in grid.items() if i == k)] == -1
    assert sorted(set(bits.values())) == [-1, 0, 1]


def test_a_fragment_and_a_merged_blob_are_no_dots():
    b, img, info, code = _board()
    uv, diam, label = b._dots(img)
    marks = b._dot_marks(img, label, uv)
    grid = {(int(round((u - uv[:, 0].min()) / S)), int(round((v - uv[:, 1].min()) / S))): i for i, (u, v) in enumerate(uv)}
    small, big = diam.copy(), diam.copy()
    small[grid[(3, 3)]] *= 0.6                                            # 0.36 of the dot's area
    big[grid[(3, 3)]] *= 1.4                                              # 1.96 of it
    assert b._island_bits(grid, uv, small, marks)[(3, 3)] == -2
    assert b._island_bits(grid, uv, big, marks)[(3, 3)] == -2
    assert b._island_bits(grid, uv, diam, marks)[(3, 3)] in (0, 1)


def test_the_two_board_kinds_do_not_read_each_other():
    b, img, info, code = _board()
    size_img, _ = render_coded_dotboard(code, S, D, 24, 1280, 720, marks=False)
    assert b.detect(size_img) == []                                      # every dot solid: no code
    assert CodedDotBoard(7, 12, float(S), float(D), 24.0, code).detect(img) == []   # every dot one size: no code


@pytest.mark.parametrize("dtype, scale", [(np.uint16, 257), (np.float32, 1 / 255)])
def test_other_image_types_read_the_same(dtype, scale):
    b, img, info, code = _board()
    obs = b.detect((img.astype(np.float64) * scale).astype(dtype))
    assert [o.point_id for o in obs] == list(range(code.size))
    assert len(b.detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))) == code.size


def test_factory_builds_the_hollow_board_from_a_config():
    code = codes.code_to_str(codes.own_code("10x6"))
    cfg = dict(board_type="coded_dotboard", rows=6, cols=10, square_size=0.065205, dot_diameter=0.0429267, code=code)
    b = create_board(BoardConfig(code_kind="hollow", hole_diameter=0.0211916, **cfg))
    assert type(b) is HollowCodedDotBoard and b.num_points() == 60 and b._min_block == 4
    assert np.allclose(b.point_3d(13), (3 * 0.065205, 1 * 0.065205, 0))
    assert type(create_board(BoardConfig(dot_diameter_small=0.0266254, **cfg))) is CodedDotBoard
    for bad in (dict(code_kind="hollow"), dict(code_kind="hollow", hole_diameter=0.0211916, dot_diameter_small=0.02),
                dict(code_kind="hollow", hole_diameter=0.04), dict(hole_diameter=0.02, dot_diameter_small=0.0266254),
                dict(code_kind="ring", dot_diameter_small=0.0266254)):
        with pytest.raises(ValueError):
            create_board(BoardConfig(**cfg, **bad))
    with pytest.raises(ValueError):
        create_board(BoardConfig(board_type="coded_dotboard", calibu_preset="small", code_kind="hollow",
                                 hole_diameter=0.004))


def test_the_hole_is_in_the_cache_key_and_a_size_board_keeps_its_key():
    from mvis.io.capture_key import board_fingerprint
    b, _, _, code = _board()
    fp = board_fingerprint(b)
    assert fp != board_fingerprint(HollowCodedDotBoard(7, 12, float(S), float(D), float(HOLE + 2), code))
    size = CodedDotBoard(7, 12, float(S), float(D), float(HOLE), code)
    assert fp != board_fingerprint(size)
    assert not hasattr(b, "_dot_diameter_small") and not hasattr(size, "_hole_diameter")
    assert board_fingerprint(pickle.loads(pickle.dumps(b))) == fp


def test_the_hollow_board_is_one_point_per_dot_to_the_rest_of_mvis():
    from mvis.detection.corner_subsample import single_point_board
    from mvis.mvisdb.bridge import _TYPE_BY_CLASSNAME
    b, _, _, _ = _board()
    assert single_point_board(b) == "dot"
    assert _TYPE_BY_CLASSNAME["HollowCodedDotBoard"] == _TYPE_BY_CLASSNAME["CodedDotBoard"]
    assert b.expected_points_per_view == CodedDotBoard.expected_points_per_view
