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
"""Tests for the coded dot board detector (mvis.detection.coded_dot_board): whole and partial views, rotations,
a misread dot, a cut dot, a wrong-size board file, the board factory, and one test per linking / dot rule (a
link across an unseen dot, a dot held by one link, a dot cut inside the image, a seed beside a hidden column,
a blurred board, a thin island, a grid skewed by two, links at a fisheye's rim, too many misreads, a merged
blob, the neighbour check), and the wiring into the rest of MVIS."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from mvis.boards import codes
from mvis.boards.render_png import render_coded_dotboard
from mvis.core.config import BoardConfig
from mvis.detection.board_factory import create_board
from mvis.detection.coded_dot_board import CodedDotBoard

S, DL, DS = 60, 38, 24                      # px on the rendered board


def _board(name="12x7"):
    code = codes.own_code(name)
    img, info = render_coded_dotboard(code, S, DL, DS, 1280, 720, marks=False)
    return CodedDotBoard(code.shape[0], code.shape[1], float(S), float(DL), float(DS), code), img, info, code


def _truth(info, code, M=None):
    r, c = np.divmod(np.arange(code.size), code.shape[1])
    xy = np.column_stack([info["first_centre"][0] + c * S, info["first_centre"][1] + r * S])
    return xy if M is None else xy @ M[:, :2].T + M[:, 2]


def _check(obs, truth, tol=0.6):
    assert obs, "nothing detected"
    for o in obs:
        assert np.hypot(*(np.asarray(o.pixel) - truth[o.point_id])) < tol, o.point_id


def test_whole_board_every_dot_at_its_place():
    b, img, info, code = _board()
    obs = b.detect(img)
    assert [o.point_id for o in obs] == list(range(code.size))
    _check(obs, _truth(info, code), tol=0.05)


@pytest.mark.parametrize("angle", [0, 37, 90, 180, 270])
def test_ids_follow_the_board_when_it_is_turned(angle):
    b, img, info, code = _board()
    M = cv2.getRotationMatrix2D((640, 360), angle, 0.55)
    view = cv2.warpAffine(img, M, (1280, 720), borderValue=255, flags=cv2.INTER_AREA)
    obs = b.detect(view)
    assert len(obs) == code.size
    _check(obs, _truth(info, code, M))


def test_a_part_of_the_board_is_identified_and_cut_dots_are_left_out():
    b, img, info, code = _board()
    x0, y0 = int(info["first_centre"][0] + 2.5 * S), int(info["first_centre"][1] + 0.5 * S)
    view = img[y0:y0 + int(5.4 * S), x0:x0 + int(6.4 * S)]          # 5 whole rows x 6 whole columns, edges cut dots
    obs = b.detect(np.ascontiguousarray(view))
    truth = _truth(info, code) - (x0, y0)
    _check(obs, truth, tol=0.05)
    rc = {divmod(o.point_id, code.shape[1]) for o in obs}
    assert rc == {(r, c) for r in range(1, 6) for c in range(3, 9)}  # whole dots only


def test_one_misread_dot_does_not_change_the_ids():
    b, img, info, code = _board()
    cx, cy = (int(v) for v in _truth(info, code)[3 * code.shape[1] + 5])
    wrong = img.copy()
    cv2.circle(wrong, (cx, cy), DL // 2 + 2, 255, -1)
    cv2.circle(wrong, (cx, cy), (DS if code[3, 5] else DL) // 2, 0, -1)      # the other size
    obs = b.detect(wrong)
    assert len(obs) == code.size
    _check([o for o in obs if o.point_id != 3 * code.shape[1] + 5], _truth(info, code))    # all but the redrawn dot


def _squeezed(img, info, first=150.0, ratio=0.8, x0=40.0):
    """The board with its columns squeezed toward the right, each step `ratio` of the last (as toward a fisheye's
    edge): (image, x of a board x). Two steps then fit in STEP_RANGE of the step before them."""
    x = np.arange(1280, dtype=np.float32)
    u = np.log(np.maximum(1 - (1 - ratio) * (x - x0) / first, 1e-6)) / np.log(ratio)        # column of an output x
    mx = np.tile(info["first_centre"][0] + u * S, (720, 1)).astype(np.float32)
    my = np.tile(np.arange(720, dtype=np.float32)[:, None], (1, 1280))
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=255)
    return out, lambda bx: x0 + first * (1 - ratio ** ((bx - info["first_centre"][0]) / S)) / (1 - ratio)


@pytest.mark.parametrize("sliver", [0, 120])                # black, and grey as a small blurred dot
def test_no_link_across_a_dot_that_was_not_found(sliver):
    b, img, info, code = _board()
    view, to_x = _squeezed(img, info)
    truth = _truth(info, code)
    truth[:, 0] = to_x(truth[:, 0])
    C = code.shape[1]
    x, y = truth[3 * C + 4]
    cv2.rectangle(view, (int(x) - 30, int(y) - 22), (int(x) + 30, int(y) + 22), 255, -1)
    cv2.rectangle(view, (int(x) - 2, int(y) - 18), (int(x) + 2, int(y) + 18), sliver, -1)   # dot (3, 4) -> a sliver: no blob
    uv, diam, label = b._dots(view)
    left, right = (int(np.argmin(np.hypot(*(uv - truth[3 * C + c]).T))) for c in (3, 5))
    assert np.hypot(*(uv[left] - truth[3 * C + 3])) < 1 and np.hypot(*(uv[right] - truth[3 * C + 5])) < 1
    assert b._clear_between(view, label, uv, left, int(np.argmin(np.hypot(*(uv - truth[3 * C + 2]).T))))
    assert not b._clear_between(view, label, uv, left, right)
    for grid in b._link(uv, diam, view, label):            # the two dots beside the sliver are not grid neighbours
        where = {p: g for g, p in grid.items()}
        if left in where and right in where:
            assert abs(where[left][0] - where[right][0]) + abs(where[left][1] - where[right][1]) > 1
    _check(b.detect(view), truth, tol=4.0)                 # the squeeze moves a wide dot's centroid ~1 px


def test_a_dot_held_by_one_link_is_not_reported():
    b, img, info, code = _board()
    C = code.shape[1]
    truth = _truth(info, code)
    for r in range(code.shape[0]):
        if r != 3:                                          # column 0 keeps one dot: nothing beside it closes a square
            cv2.circle(img, tuple(int(v) for v in truth[r * C]), DL // 2 + 2, 255, -1)
    obs = b.detect(img)
    assert [o.point_id for o in obs] == [i for i in range(code.size) if i % C]
    _check(obs, truth, tol=0.05)


@pytest.mark.parametrize("keep", [3, 8])                    # the large dots lose 42 % and 29 % of their width
def test_dots_cut_inside_the_image_are_left_out(keep):
    b, img, info, code = _board()
    C = code.shape[1]
    truth = _truth(info, code)
    img[:, int(truth[8][0]) + keep:] = 255                  # white from `keep` px right of column 8's centres
    obs = b.detect(img)
    assert [o.point_id for o in obs] == [i for i in range(code.size) if i % C < 8]
    _check(obs, truth, tol=0.05)


@pytest.mark.parametrize("smear", [9, 21])                  # px of motion blur; the large dots are 21 px wide
def test_a_blurred_board_is_still_read(smear):
    b, img, info, code = _board()
    M = cv2.getRotationMatrix2D((640, 360), 12, 0.55)
    view = cv2.warpAffine(img, M, (1280, 720), borderValue=255, flags=cv2.INTER_AREA)
    view = cv2.GaussianBlur(cv2.blur(view, (smear, 1)), (0, 0), 1.5)     # a dot's edge now reaches far past its blob
    obs = b.detect(view)
    assert len(obs) == code.size                            # no link refused for a dot's own blurred edge
    _check(obs, _truth(info, code, M), tol=1.0)


def test_a_seed_beside_missing_dots_does_not_take_two_diagonals_as_its_steps():
    b, img, info, code = _board()
    C = code.shape[1]
    truth = _truth(info, code)
    gone = {r * C + 11 for r in range(code.shape[0])} | {3 * C + 4, 2 * C + 5}      # 11 columns left: dot (3, 5) is
    for i in gone:                                          # the middle one, the first seed; its left and upper
        cv2.circle(img, tuple(int(v) for v in truth[i]), DL // 2 + 2, 255, -1)      # neighbours are missing
    obs = b.detect(img)
    assert [o.point_id for o in obs] == [i for i in range(code.size) if i not in gone]
    _check(obs, truth, tol=0.05)
    near = np.array([[S, 0], [0, S], [S, S], [S, -S], [-S, S], [-S, -S], [2 * S, 0], [-2 * S, 0]], float)
    assert b._seed_basis(near) is None                      # that dot's neighbours: the two diagonals are not its steps
    u, v = b._seed_basis(np.vstack([near[:6], [[-S, 0], [0, -S]]]))
    assert sorted(np.abs(np.r_[u, v])) == [0, 0, S, S]


# Three views the detector once misread, kept as numbers (no image needed): two islands as
# {grid cell: (true point id, bit read)}, and one set of dots as (x, y, diameter, true point id).
THIN = (  # noqa: E501
    {(-4, -2): (65, 1), (-4, -1): (80, 1), (-3, -3): (51, 1), (-3, -2): (66, 1), (-3, -1): (81, 0), (-3, 0):
    (96, 1), (-2, -3): (52, 0), (-2, -2): (67, 1), (-2, -1): (82, 0), (-2, 0): (97, 1), (-2, 1): (112, 1), (-1,
    -2): (68, 1), (-1, -1): (83, 0), (-1, 0): (98, 0), (-1, 1): (113, 1), (0, -2): (69, 0), (0, -1): (84, 1),
    (0, 0): (99, 0), (0, 1): (114, 1), (1, -1): (85, 0), (1, 0): (100, 0), (1, 1): (115, 1), (2, -1): (86, 0),
    (2, 0): (101, 0), (2, 1): (116, 1), (3, 0): (102, 0), (3, 1): (117, 1), (4, 0): (103, 1), (4, 1): (118, 1),
    (5, 1): (119, -1)}
)
SHEAR2 = (  # noqa: E501
    {(-4, -1): (11, 1), (-4, 0): (23, 0), (-3, -2): (0, 1), (-3, -1): (12, 0), (-3, 0): (24, 0), (-3, 1): (36,
    1), (-3, 2): (48, 0), (-2, -2): (1, 0), (-2, -1): (13, 0), (-2, 0): (25, 1), (-2, 1): (37, 1), (-2, 2): (49,
    0), (-1, -2): (2, 0), (-1, -1): (14, 0), (-1, 0): (26, 0), (-1, 1): (38, 1), (0, -2): (3, 1), (0, -1): (15,
    0), (0, 0): (27, 1), (0, 1): (39, 1), (1, -2): (4, 0), (1, -1): (16, 0), (1, 0): (28, 1), (2, -2): (5, 0),
    (2, -1): (17, 0), (2, 0): (29, 0), (3, -2): (6, 0), (3, -1): (18, 1), (4, -2): (7, 1), (4, -1): (19, 1), (5,
    -2): (8, -1), (6, -2): (9, -1)}
)
RIM = (  # noqa: E501
    [(677.2, 617.0, 23.4, 0), (651.8, 602.5, 32.4, 1), (723.6, 577.2, 14.5, 15), (612.8, 577.1, 29.8, 2),
    (708.8, 554.5, 32.0, 16), (763.4, 534.7, 13.5, 30), (549.2, 524.0, 71.4, 3), (685.1, 517.3, 47.0, 17),
    (794.6, 494.0, 11.8, 45), (756.6, 504.1, 28.8, 31), (817.7, 458.3, 10.0, 60), (792.4, 458.6, 15.2, 46),
    (744.8, 457.9, 39.8, 32), (646.1, 452.8, 44.5, 18), (834.3, 428.0, 13.8, 75), (816.8, 421.1, 12.3, 61),
    (463.2, 428.1, 59.4, 4), (846.5, 403.0, 7.4, 90), (786.1, 409.5, 19.3, 47), (833.4, 391.3, 16.0, 76),
    (723.6, 387.5, 34.2, 33), (812.1, 373.5, 15.0, 62), (845.1, 368.1, 13.2, 91), (828.9, 347.2, 18.5, 77),
    (771.1, 343.2, 38.4, 48), (583.6, 345.1, 59.0, 19), (840.6, 327.9, 14.9, 92), (801.0, 314.9, 17.3, 63),
    (848.9, 313.2, 11.9, 107), (819.4, 296.2, 13.0, 78), (393.1, 301.8, 54.3, 5), (831.7, 283.1, 16.0, 93),
    (840.8, 273.6, 8.0, 108), (683.2, 290.6, 65.8, 34), (780.6, 249.1, 18.6, 64), (744.4, 263.2, 43.2, 49),
    (817.8, 235.9, 10.3, 94), (802.6, 241.1, 21.9, 79), (828.5, 232.6, 13.2, 109), (519.0, 226.9, 85.0, 20),
    (365.4, 203.5, 38.7, 6), (812.3, 192.1, 13.3, 110), (798.5, 189.6, 16.7, 95), (779.3, 186.9, 21.8, 80),
    (707.1, 183.5, 26.5, 50), (750.9, 184.4, 29.7, 65), (632.6, 192.1, 62.4, 35), (792.8, 154.3, 13.0, 111),
    (775.5, 147.1, 16.1, 96), (751.6, 138.5, 12.7, 81), (360.1, 142.3, 27.0, 7), (478.7, 143.6, 60.5, 21),
    (716.6, 129.1, 26.9, 66), (664.6, 120.7, 36.4, 51), (586.2, 120.1, 49.0, 36), (750.3, 110.4, 15.0, 97),
    (722.0, 98.7, 11.5, 82), (457.0, 94.2, 26.3, 22), (724.9, 80.1, 8.3, 98), (682.3, 86.7, 23.4, 67), (627.4,
    76.4, 18.3, 52), (551.5, 75.1, 22.9, 37), (693.3, 67.7, 10.2, 83), (700.4, 55.9, 7.5, 99), (651.2, 56.1,
    19.8, 68), (596.1, 47.8, 23.7, 53), (526.2, 48.7, 27.6, 38), (624.5, 34.2, 10.5, 69), (571.6, 28.3, 11.9,
    54), (853.4, 349.7, 12.2, 106), (771.3, 120.6, 13.3, 112), (643.5, 26.7, 8.6, 85), (601.8, 18.6, 9.5, 70),
    (855.3, 382.3, 11.9, 105), (748.8, 91.7, 13.3, 113), (666.8, 44.4, 16.1, 84), (677.6, 36.9, 8.6, 100),
    (657.2, 22.1, 8.0, 101), (623.1, 13.5, 8.5, 86), (638.6, 10.4, 7.3, 102)]
)


def _own(name, s, dl, ds):
    code = codes.own_code(name)
    return CodedDotBoard(code.shape[0], code.shape[1], float(s), float(dl), float(ds), code)


def test_a_thin_island_is_not_read_through_a_skewed_grid():
    """45 deg tilt, 30 dots with no 4 x 4 block: read straight they fit the code with no misread but hold no
    block; skewed they hold one and fit somewhere else with 3 misreads. Nothing is reported."""
    b = _own("15x8", 165, 108, 68)
    grid = {g: p for p, g in enumerate(THIN)}
    assert b._identify(grid, {g: bit for g, (_, bit) in THIN.items()}) is None


def test_an_island_linked_two_columns_per_row_off_is_read():
    """The linked grid is skewed by two columns per row: the true reading needs that skew, and wins."""
    b = _own("10x6", 240, 158, 98)
    true = [t for t, _ in SHEAR2.values()]
    ids = b._identify({g: p for p, g in enumerate(SHEAR2)}, {g: bit for g, (_, bit) in SHEAR2.items()})
    assert ids and len(ids) > 25 and all(true[p] == i for p, i in ids.items())


def test_links_the_finished_grid_would_not_make_are_dropped():
    """Dots at a fisheye's rim, where rows squeeze together and a first link went to the diagonal neighbour."""
    b = _own("15x8", 165, 108, 68)
    uv, diam = np.array([d[:2] for d in RIM]), np.array([d[2] for d in RIM])
    white = np.full((800, 1280), 255, np.uint8)
    read = 0
    for grid in b._link(uv, diam, white, np.zeros(white.shape, np.float32)):
        ids = b._identify(grid, b._island_bits(grid, uv, diam)) or {}
        assert all(RIM[p][3] == i for p, i in ids.items())
        read += len(ids)
    assert read > 40


def test_a_thin_island_that_fits_as_well_as_a_skewed_reading_is_not_read():
    """A staircase of 18 dots: skewed it holds a 4 x 4 block and fits the code somewhere with few misreads, and
    read straight (no block) it fits with none. The straight reading cannot win, and it stops the skewed one."""
    b = _own("12x7", 205, 136, 84)
    stairs = {(2, 6): (74, 1), (3, 6): (75, 0), (4, 5): (64, 1), (4, 6): (76, 0), (5, 5): (65, 1), (5, 6): (77, 0),
              (6, 4): (54, 0), (6, 5): (66, 1), (7, 4): (55, 1), (7, 5): (67, 1), (8, 3): (44, 1), (8, 4): (56, 0),
              (9, 3): (45, -1), (9, 4): (57, 1), (10, 2): (34, 1), (10, 3): (46, 1), (11, 2): (35, 0), (11, 3): (47, 1)}
    assert b._identify({g: p for p, g in enumerate(stairs)}, {g: bit for g, (_, bit) in stairs.items()}) is None


def test_an_island_with_too_many_misread_dots_is_not_read():
    b = _own("12x7", 205, 136, 84)
    code = codes.own_code("12x7")
    cells = [(c, r) for r in range(5) for c in range(6)]                     # rows 2..6, columns 4..9
    grid = {g: k for k, g in enumerate(cells)}

    def read(flipped):
        return b._identify(grid, {(c, r): int(code[2 + r, 4 + c]) ^ ((c, r) in flipped) for c, r in cells})

    assert read({(1, 4), (2, 0), (3, 3), (5, 1)}) is None                    # 4 of 30: more than a tenth
    assert read({(1, 4), (2, 0)}) == {k: (2 + r) * 12 + 4 + c for k, (c, r) in enumerate(cells)}


def test_a_dot_that_is_not_where_its_neighbours_put_it_is_dropped():
    b, _, info, code = _board()
    uv = _truth(info, code).copy()
    uv[30] += (0.5 * S, 0)                                                    # half a step along its row
    assert sorted(b._verified({i: i for i in range(code.size)}, uv)) == [i for i in range(code.size) if i != 30]


def test_detect_reports_only_what_the_neighbour_check_keeps(monkeypatch):
    b, img, _, code = _board()
    monkeypatch.setattr(CodedDotBoard, "_verified", lambda self, found, uv: {i: p for i, p in found.items() if i != 30})
    assert [o.point_id for o in b.detect(img)] == [i for i in range(code.size) if i != 30]


def test_a_blob_too_large_to_be_one_dot_is_left_out():
    b, _, info, code = _board()
    C = code.shape[1]
    uv, diam = _truth(info, code), np.where(code.ravel() == 1, float(DL), float(DS))
    diam[2 * C + 3] = 2.0 * DL                                               # two blurred dots merged into one
    grid = {(i % C, i // C): i for i in range(code.size)}
    bits = b._island_bits(grid, uv, diam)
    assert bits[(3, 2)] == -2 and sorted(set(bits.values())) == [-2, 0, 1]
    assert all(bits[(c, r)] == code[r, c] for r in range(code.shape[0]) for c in range(C) if (c, r) != (3, 2))


def test_no_link_across_a_dot_merged_into_its_neighbours_blurred_edge():
    """A small dot just past a large dot's edge, blurred into it: the dark run past the large dot dips there."""
    def view(hidden):
        img = np.full((120, 300), 255, np.uint8)
        label = np.zeros(img.shape, np.float32)
        for k, x in enumerate((80, 220)):
            cv2.circle(img, (x, 60), 20, 0, -1)
            cv2.circle(label, (x, 60), 22, k + 1, -1)
        if hidden:
            cv2.circle(img, (108, 60), 5, 0, -1)
        return cv2.GaussianBlur(img, (0, 0), 2.5), label, np.array([[80.0, 60.0], [220.0, 60.0]])

    assert CodedDotBoard._clear_between(*view(False), 0, 1)
    assert not CodedDotBoard._clear_between(*view(True), 0, 1)


def test_too_small_a_piece_and_a_blank_image_give_nothing():
    b, img, info, code = _board()
    x0, y0 = int(info["first_centre"][0] - S / 2), int(info["first_centre"][1] - S / 2)
    assert b.detect(np.ascontiguousarray(img[y0:y0 + 3 * S, x0:x0 + 3 * S])) == []   # 3 x 3 dots
    assert b.detect(np.full((480, 640), 255, np.uint8)) == []


def test_factory_builds_the_board_from_a_config_and_a_preset():
    code = codes.own_code("10x6")
    b = create_board(BoardConfig(board_type="coded_dotboard", rows=6, cols=10, square_size=0.065205,
                                 dot_diameter=0.0429267, dot_diameter_small=0.0266254, code=codes.code_to_str(code)))
    assert isinstance(b, CodedDotBoard) and b.num_points() == 60 and b._min_block == 4
    assert np.allclose(b.point_3d(13), (3 * 0.065205, 1 * 0.065205, 0))
    p = create_board(BoardConfig(board_type="coded_dotboard", calibu_preset="small"))
    assert (p.num_points(), p._min_block) == (190, 6)


def test_the_code_and_sizes_are_in_the_cache_key_and_the_board_pickles():
    import pickle
    from mvis.io.capture_key import board_fingerprint
    b, _, _, code = _board()
    other = code.copy()
    other[2, 2] ^= 1
    fp = board_fingerprint(b)
    assert fp != board_fingerprint(CodedDotBoard(code.shape[0], code.shape[1], float(S), float(DL), float(DS), other))
    assert fp != board_fingerprint(CodedDotBoard(code.shape[0], code.shape[1], float(S), float(DL), float(DS + 2), code))
    assert fp == board_fingerprint(CodedDotBoard(code.shape[0], code.shape[1], float(S), float(DL), float(DS),
                                                 "\n".join(" ".join(r) for r in codes.code_to_str(code).split("\n"))))
    assert board_fingerprint(pickle.loads(pickle.dumps(b))) == fp


def test_the_board_is_one_point_per_dot_to_the_rest_of_mvis():
    """Focal-length start values, sub-sampling and the result database group points by board type."""
    from mvis.calibration.initializer import _is_tag_grid
    from mvis.detection.corner_subsample import single_point_board_type
    from mvis.mvisdb.bridge import board_from_geometry
    b, _, _, code = _board()
    assert not _is_tag_grid(b)                              # ids are row * cols + col, not tag * 4 + corner
    assert single_point_board_type("coded_dotboard") == single_point_board_type("dotboard")
    assert board_from_geometry(b).corners_per_tag == 1


@pytest.mark.parametrize("rows, cols", [(3, 3), (2, 8)])   # 9 dots; no dot with neighbours on both sides both ways
def test_a_board_too_small_to_detect_is_refused(rows, cols):
    code = "\n".join("10" * (cols // 2) + "1" * (cols % 2) for _ in range(rows))
    with pytest.raises(ValueError, match="at least 3 rows"):
        create_board(BoardConfig(board_type="coded_dotboard", rows=rows, cols=cols, square_size=0.06, dot_diameter=0.04,
                                 dot_diameter_small=0.025, code=code))


def test_a_bad_code_is_reported_by_the_config_check():
    from mvis.core.config import CalibrationConfig
    from mvis.core.config_validator import validate_config
    cfg = CalibrationConfig()
    cfg.board = BoardConfig(board_type="coded_dotboard", rows=6, cols=10, square_size=0.065, dot_diameter=0.043,
                            dot_diameter_small=0.027, code="10\n01")
    assert any("Coded dot board" in e for e in validate_config(cfg))


def test_a_partial_view_passes_the_pose_filter():
    """The pooled-pose filter asks for a fifth of the points a view is expected to show: for this board that is
    `expected_points_per_view`, not the whole board (120 dots here, a fifth of which is 24)."""
    from mvis.core.types import FrameObservations, Observation
    from mvis.detection.quality_gate import QualityGateConfig, apply_quality_gates
    b = _own("15x8", 165, 108, 68)
    obs = [Observation(point_id=i, pixel=np.array([float(i), 0.0])) for i in range(14)]
    frames = {0: [FrameObservations(camera_id=0, timestamp=0.0, observations=obs, image_size=(640, 480))]}
    out = apply_quality_gates(frames, b, {}, {}, {}, QualityGateConfig(enable_pooled_pose_filter=True, reinit_board_poses=False))
    assert len(out[0][0]) == 1
