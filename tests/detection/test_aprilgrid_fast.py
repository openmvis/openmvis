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
"""The aprilgrid fast paths (detection/aprilgrid_fast.py) are bit-identical to aprilgrid:
threshold, quad search, decode, and detect with a shared blur across large-image thresholds;
AprilTagBoard uses them by default and gives the same observations either way.
The opt-in `split_merged` path (not bit-identical) is tested at the end."""
import numpy as np
import pytest

aprilgrid = pytest.importorskip("aprilgrid")
cv2 = pytest.importorskip("cv2")

from mvis.detection import aprilgrid_fast as F  # noqa: E402

AD = aprilgrid.detector


@pytest.mark.parametrize("shape", [(64, 64), (1397, 1401), (701, 699), (1000, 750), (13, 9), (6, 5)])
def test_threshold_bit_identical(shape):
    ref, fast = AD.Detector("t36h11"), F.FastDetector("t36h11")
    rng = np.random.default_rng(shape[0])
    noise = (rng.random(shape) * 255).astype(np.uint8)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    smooth = ((np.sin(xx / 7.0) * np.cos(yy / 5.0) + 1) * 120).astype(np.uint8)
    flat = np.full(shape, 77, np.uint8)
    for im in (noise, smooth, flat, np.where(noise > 128, 255, 0).astype(np.uint8)):
        assert np.array_equal(ref.threshold(im.copy()), fast.threshold(im.copy()))


def _board_images():
    from tests.detection.fisheye_edge.synth import board_texture
    tex, _ = board_texture()
    rng = np.random.default_rng(3)
    out = []
    for ang, sc in [(0, 1.0), (17, 0.6), (40, 0.35), (-25, 0.8)]:
        M = cv2.getRotationMatrix2D((tex.shape[1] / 2, tex.shape[0] / 2), ang, sc)
        img = cv2.warpAffine(tex, M, (tex.shape[1], tex.shape[0]), borderValue=90)
        noisy = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        out += [img, noisy]
    return out


def _same_dets(a, b):
    return ([x.tag_id for x in a] == [x.tag_id for x in b]
            and all(np.array_equal(p.corners, q.corners) for p, q in zip(a, b)))


def test_quad_thresh_and_detect_bit_identical():
    ref, fast = AD.Detector("t36h11"), F.FastDetector("t36h11")
    n = 0
    for img in _board_images():
        q0, q1 = ref.apriltag_quad_thresh(img), fast.apriltag_quad_thresh(img)
        assert len(q0) == len(q1) and all(np.array_equal(a, b) for a, b in zip(q0, q1))
        d0, d1 = ref.detect(img), fast.detect(img)
        assert _same_dets(d0, d1)
        n += len(d0)
    assert n > 0


def test_decode_random_codes():
    fam = AD.TAG_FAMILY_DICT["t36h11"]
    fast = F.fast_family("t36h11")
    rng = np.random.default_rng(0)
    quad = np.arange(8, dtype=np.float32).reshape(4, 1, 2)
    for k in range(300):
        code = fam.tag_bit_list[rng.integers(len(fam.tag_bit_list))].reshape(6, 6).copy()
        for _ in range(rng.integers(0, 4)):
            i, j = rng.integers(0, 6, 2)
            code[i, j] = ~code[i, j]
        code = np.rot90(code, rng.integers(0, 4))
        if k % 7 == 0:
            code = rng.random((6, 6)) > 0.5
        a, b = [], []
        fam.decode(code, quad, a)
        fast.decode(code, quad, b)
        assert len(a) == len(b)
        if a:
            assert a[0].tag_id == b[0].tag_id and np.array_equal(a[0].corners, b[0].corners)


def test_shared_blur_detect_bit_identical():
    """Three LIT passes on one frame inside share_blur() == aprilgrid's own detect per LIT."""
    big = cv2.resize(_board_images()[1], None, fx=2.5, fy=2.5, interpolation=cv2.INTER_LINEAR)
    ref = {lit: F.make_detector("t36h11", lit, fast=False).detect(big) for lit in (2000.0, 1000.0, 800.0)}
    with F.share_blur():
        for lit in (2000.0, 1000.0, 800.0):
            got = F.make_detector("t36h11", lit).detect(big)
            assert _same_dets(got, ref[lit])
            assert F._blur.src is big
        assert len(got) > 0
    assert F._blur.src is None                      # cache released on exit


def test_board_same_observations_with_and_without_fast_paths():
    from mvis.detection.apriltag_board import AprilTagBoard
    from mvis.io.capture_key import board_signature
    kw = dict(rows=6, cols=6, tag_size=0.06, tag_spacing=0.3)
    a, b = AprilTagBoard(**kw), AprilTagBoard(**kw, fast_paths=False)
    assert type(a._get_detector()) is F.FastDetector
    assert type(b._get_detector()) is AD.Detector
    for img in _board_images()[:4]:
        oa, ob = a.detect(img), b.detect(img)
        assert [o.point_id for o in oa] == [o.point_id for o in ob]
        assert all(np.array_equal(p.pixel, q.pixel) for p, q in zip(oa, ob))
    assert board_signature(a) == board_signature(b)          # not part of the cache key


def test_board_large_image_threshold():
    from mvis.detection.apriltag_board import AprilTagBoard
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.06, tag_spacing=0.3, large_image_threshold=1500)
    assert b._get_detector().large_image_threshold == 1500.0
    assert b._get_detector(800).large_image_threshold == 800.0
    assert b._get_detector(800) is b._get_detector(800.0)
    assert AprilTagBoard(rows=6, cols=6, tag_size=0.06, tag_spacing=0.3)._get_detector() \
        .large_image_threshold == 1000.0                     # aprilgrid's default


def test_board_pickles_without_detectors():
    import pickle
    from mvis.detection.apriltag_board import AprilTagBoard
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.06, tag_spacing=0.3)
    b._get_detector()
    b._get_detector(700)
    c = pickle.loads(pickle.dumps(b))
    assert c._detector is None and c._detectors == {}
    assert c._get_detector().large_image_threshold == 1000.0


# --- split_merged: a tag merged with a separator square ---------------------------------
def _merged_tag(side, ang, tilt=0.0, neck=3, tid=7, ratio=0.3):
    """One tag (`side` px, rotated `ang` deg, perspective `tilt`) with the `ratio` x side black
    separator square at one corner and a black junction `neck` texture px in radius, the
    way a blurred rim view thresholds. Returns the image and the tag's true corners."""
    fam = AD.TAG_FAMILY_DICT["t36h11"]
    cell = 8
    n = 10 * cell
    tex = np.full((4 * n, 4 * n), 235, np.uint8)
    tag = np.full((10, 10), 20, np.uint8)
    tag[2:8, 2:8] = np.where(fam.tag_bit_list[tid].reshape(6, 6), 235, 20)
    tex[n:2 * n, n:2 * n] = np.kron(tag, np.ones((cell, cell), np.uint8))
    s = int(ratio * n)
    tex[2 * n:2 * n + s, 2 * n:2 * n + s] = 20
    cv2.circle(tex, (2 * n, 2 * n), neck, 20, -1)
    truth = np.array([[n, n], [2 * n, n], [2 * n, 2 * n], [n, 2 * n]], float) - 0.5
    H = np.vstack([cv2.getRotationMatrix2D((2 * n, 2 * n), ang, side / n), [0, 0, 1]]) \
        @ np.array([[1, 0, 0], [0, 1, 0], [tilt / (4 * n), 0, 1.0]])
    img = cv2.warpPerspective(tex, H, tex.shape[::-1], flags=cv2.INTER_AREA, borderValue=235)
    img = np.clip(img + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img, cv2.perspectiveTransform(truth[None], H)[0]


def _corner_errors(img, truth, split, tid=7, ratio=0.3):
    """Sorted distance of each detected corner of tag `tid` to its nearest true corner."""
    d = [x for x in F.make_detector("t36h11", split_merged=split, spacing_ratio=ratio).detect(img) if x.tag_id == tid]
    if not d:
        return None
    q = np.asarray(d[0].corners).reshape(4, 2)
    return np.sort(np.linalg.norm(q[:, None] - truth[None], axis=2).min(1))


def test_split_merged_moves_the_corner_off_the_separator_square():
    """The CyperStereo edge-view outlier: without split_merged the quad's fourth corner sits
    on the far corner of the separator square (0.3 x 90 x sqrt(2) = 38 px along the diagonal,
    21.7 px after the refinement); with it all four corners are the tag's."""
    img, truth = _merged_tag(90, 0, tilt=0.6)
    off = _corner_errors(img, truth, False)
    assert off[2] < 0.5 and off[3] > 15          # three corners right, one on the square
    assert _corner_errors(img, truth, True)[3] < 0.5


@pytest.mark.parametrize("side,ang,tilt", [(50, 40, 0.0), (70, -30, 0.3), (80, 20, 0.6),
                                             (100, 45, 0.0)])
def test_split_merged_recovers_a_dropped_tag(side, ang, tilt):
    """The usual fate of a merged contour is contour area / hull area <= 0.8: no detection."""
    img, truth = _merged_tag(side, ang, tilt)
    assert _corner_errors(img, truth, False) is None
    assert _corner_errors(img, truth, True)[3] < 1.0


@pytest.mark.parametrize("ratio", [0.15, 0.2, 0.4])
def test_split_merged_follows_the_board_spacing(ratio):
    """Boards with a smaller or larger separator square: the limits come from the ratio."""
    fill, depth, reach = F.merged_limits(ratio)
    assert (1 + ratio ** 2) / (1 + ratio) < fill <= 0.95       # between merged and plain tags
    assert depth < ratio / (1 + ratio ** 2) ** 0.5 and ratio * 2 ** 0.5 < reach < 1.0
    for side, ang, tilt in [(70, -30, 0.3), (90, 0, 0.6), (100, 45, 0.0)]:
        img, truth = _merged_tag(side, ang, tilt, ratio=ratio)
        off = _corner_errors(img, truth, False, ratio=ratio)
        assert off is None or off[3] > 5                         # dropped, or one corner on the square
        assert _corner_errors(img, truth, True, ratio=ratio)[3] < 1.0


def test_merged_limits_at_the_measured_board():
    assert np.allclose(F.merged_limits(0.3), (0.92, 0.08, 0.60), atol=0.005)


def test_split_merged_leaves_separate_tags_alone():
    plain, split = F.FastDetector("t36h11"), F.make_detector("t36h11", split_merged=True)
    assert plain.split_merged is False and split.split_merged is True
    n = 0
    for img in _board_images():
        d = plain.detect(img)
        assert _same_dets(d, split.detect(img))
        n += len(d)
    assert n > 0


def test_board_split_merged_only_for_edge_passes():
    from mvis.detection.apriltag_board import AprilTagBoard
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.06, tag_spacing=0.06 * 0.2)
    assert b._get_detector().split_merged is False and b._get_detector(800).split_merged is False
    d = b._get_detector(800, split_merged=True)
    assert d.split_merged is True and d.large_image_threshold == 800.0
    assert d.merged == F.merged_limits(0.2)                    # the board's own spacing ratio
    assert d is b._get_detector(800.0, True) and d is not b._get_detector(800)
    assert b._get_detector(split_merged=True) is not b._get_detector()
    img, truth = _merged_tag(90, 0, tilt=0.6, ratio=0.2)

    def worst(obs):
        return max(np.linalg.norm(truth - o.pixel, axis=1).min() for o in obs)
    off, on = b.detect(img), b.detect(img, split_merged=True)
    assert len(off) == len(on) == 4
    assert worst(off) > 10 and worst(on) < 0.5                 # plain detect keeps today's quad


def test_detect_camera_uses_split_merged_per_camera(monkeypatch):
    """An edge-view camera detects with split_merged unless its block turns it off."""
    from mvis.detection.apriltag_board import AprilTagBoard
    from mvis.detection.fisheye_edge.runtime import CameraProbe
    kb4 = {"type": "kb4", "params": [300.0, 300.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0]}
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.06, tag_spacing=0.018, workers=0,
                      edge_views={"enabled": True, "cameras": {1: {"split_merged": False}}})
    b.prepare_edge_views([CameraProbe("/cam0", 640, 480), CameraProbe("/cam1", 640, 480)],
                         [kb4, kb4])
    used = []
    monkeypatch.setattr(b.edge_views, "detect",
                        lambda cid, gray, fn, board_xy=None: (used.append(fn.__name__), ({}, {}))[1])
    img = np.zeros((480, 640), np.uint8)
    b.detect_camera(img, 0)
    b.detect_camera(img, 1)
    assert used == ["_edge_detect_split_fn", "_edge_detect_fn"]
