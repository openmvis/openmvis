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
AprilTagBoard uses them by default and gives the same observations either way."""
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
