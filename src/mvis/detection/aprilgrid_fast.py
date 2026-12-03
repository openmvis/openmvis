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
"""Exact (bit-identical) fast paths for the aprilgrid detector.

`FastDetector` is an ``aprilgrid.Detector`` with four of its hot Python paths replaced by
code that gives the same output bit for bit (tests/detection/test_aprilgrid_fast.py):

* ``threshold``: OpenCV instead of numpy block min/max (~5x faster). aprilgrid builds 4x4
  block min/max with numpy reshape+reduce and expands them with np.repeat/np.pad. Here:
  dilate/erode with a 4x4 kernel anchored top-left, subsampled at stride 4 (= the block
  max/min), the same 3x3 dilate/erode, and cv2 compare. The remainder rows/cols are clamped
  to the last block, as np.pad(mode="edge") does.
* ``apriltag_quad_thresh``: the per-contour ``cv2.contourArea`` Python loop (thousands of
  noise contours per image) replaced by one integer shoelace in numpy; contour coordinates
  are integers, so the areas are exactly cv2's.
* tag decoding (`FastTagFamily.decode`): the per-rotation numpy hamming against all codes
  replaced by packed codes and a 16-bit popcount table (same scores, same argmin).
* ``detect``: the same body, but inside `share_blur()` the 3x3 Gaussian blur of an input is
  computed once per input array and reused by later calls on the same object (the edge-view
  native stage runs one pass per large-image threshold on the same frame). It also skips the
  copy before the resize, which never writes it.

Together they save about 0.5 s per 4000x3000 frame. `AprilTagBoard` builds a FastDetector
unless ``board.detection.fast_paths`` is false.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np

try:
    import aprilgrid
    from aprilgrid.tag_family import TAG_FAMILY_DICT, TagFamily
except ImportError:          # optional dependency: AprilTagBoard reports it on first use
    aprilgrid = None
    TagFamily = object
    TAG_FAMILY_DICT = {}

_K3 = np.ones((3, 3), np.uint8)
_K4 = np.ones((4, 4), np.uint8)
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)
_blur = threading.local()


@contextmanager
def share_blur():
    """Within this block, `FastDetector.detect` reuses the blur of an input it has already
    blurred (keyed by object identity; the cache holds the input, so its memory cannot be
    reused, and no caller writes into the frame). Per thread; cleared on exit."""
    old = getattr(_blur, "on", False)
    _blur.on = True
    try:
        yield
    finally:
        _blur.on = old
        if not old:
            _blur.src = _blur.out = None


def _gauss(img):
    import cv2
    if getattr(_blur, "on", False):
        if getattr(_blur, "src", None) is img:
            return _blur.out
        out = cv2.GaussianBlur(img, (3, 3), 1)
        if getattr(_blur, "src", None) is None:   # keep the full frame, not later rescales
            _blur.src, _blur.out = img, out
        return out
    return cv2.GaussianBlur(img, (3, 3), 1)


def _code(m: np.ndarray) -> int:
    b = np.packbits(m.ravel())
    return int.from_bytes(b.tobytes(), "big") >> (b.size * 8 - m.size)


class FastTagFamily(TagFamily):
    """A TagFamily whose `decode` scores all four rotations at once:
    hamming = popcount(code_r XOR tag code)."""

    def _packed_codes(self) -> np.ndarray:
        c = self.__dict__.get("_packed")
        if c is None:
            bits = np.asarray(self.tag_bit_list, bool)
            packed = np.packbits(bits, axis=1)                    # MSB first, zero padded
            pad = packed.shape[1] * 8 - bits.shape[1]
            c = np.array([int.from_bytes(r.tobytes(), "big") >> pad for r in packed], np.uint64)
            self._packed = c
        return c

    def decode(self, detect_code: np.ndarray, quad, detections):
        from aprilgrid.detection import Detection
        codes = self._packed_codes()
        m = detect_code
        rots = [m, np.rot90(m), np.rot90(m, 2), np.rot90(m, 3)]
        v = np.array([_code(r) for r in rots], np.uint64)
        x = np.bitwise_xor(codes[None, :], v[:, None])            # (4, N)
        scores = _POP16[x.view(np.uint16)].reshape(4, len(codes), 4).sum(2, dtype=np.uint8)
        best = scores.argmin(1)
        for r in range(4):
            idx = best[r]
            if scores[r, idx] < self._hamming_thres:
                new_quad = np.flip(np.roll(quad, -r, axis=0), axis=0)
                detections.append(Detection(idx, new_quad))
                return


_FAMILIES: dict = {}


def fast_family(name: str) -> FastTagFamily:
    """The FastTagFamily copy of aprilgrid's family `name` (one per process)."""
    fam = _FAMILIES.get(name)
    if fam is None:
        src = TAG_FAMILY_DICT[name]
        if src.tag_bit_list.shape[1] > 64:
            raise ValueError(f"{name}: codes longer than 64 bits")
        fam = FastTagFamily.__new__(FastTagFamily)
        fam.__dict__.update(src.__dict__)
        _FAMILIES[name] = fam
    return fam


if aprilgrid is not None:
    class FastDetector(aprilgrid.Detector):
        """aprilgrid.Detector with the exact fast paths (same detections, bit for bit)."""

        def __post_init__(self):
            super().__post_init__()
            self.tag_family = fast_family(self.tag_family_name)

        def threshold(self, im: np.ndarray) -> np.ndarray:
            import cv2
            h, w = im.shape
            hs, ws = h // 4, w // 4
            if hs < 1 or ws < 1:
                return aprilgrid.Detector.threshold(self, im)
            a = np.ascontiguousarray(im[:hs * 4, :ws * 4])
            mx = cv2.dilate(a, _K4, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)[::4, ::4]
            mn = cv2.erode(a, _K4, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)[::4, ::4]
            mx = cv2.dilate(np.ascontiguousarray(mx), _K3)
            mn = cv2.erode(np.ascontiguousarray(mn), _K3)
            diff = cv2.subtract(mx, mn)
            thr = cv2.add(mn, diff >> 1)
            thr[diff < self.min_white_black_diff] = 255   # im > 255 is never true -> 0
            thr = np.repeat(np.repeat(thr, 4, 0), 4, 1)
            if thr.shape != (h, w):
                thr = cv2.copyMakeBorder(thr, 0, h - thr.shape[0], 0, w - thr.shape[1],
                                         cv2.BORDER_REPLICATE)
            t = cv2.compare(im, thr, cv2.CMP_GT)
            return cv2.dilate(t, _K3)

        def apriltag_quad_thresh(self, im: np.ndarray):
            import cv2
            if self.debug_level > 0:
                return aprilgrid.Detector.apriltag_quad_thresh(self, im)
            threshim = self.threshold(im)              # neither threshold writes its input
            cnts, _ = cv2.findContours(threshim, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return []
            lens = np.array(list(map(len, cnts)), np.int64)
            pts = np.concatenate(cnts).reshape(-1, 2).astype(np.int64)
            starts = np.zeros(len(cnts), np.int64)
            starts[1:] = np.cumsum(lens)[:-1]
            prev = np.arange(len(pts)) - 1                   # cv2: prev of point 0 is the last
            prev[starts] = starts + lens - 1
            x, y = pts[:, 0], pts[:, 1]
            cross = x[prev] * y - y[prev] * x
            areas = np.abs(np.add.reduceat(cross, starts)) * 0.5
            keep = (lens >= 4) & (areas > self.min_cluster_pixels)   # aprilgrid's loop order
            quads = []
            for i in np.nonzero(keep)[0]:
                c = cnts[i]
                area = float(areas[i])
                hull = cv2.convexHull(c)
                areahull = cv2.contourArea(hull)
                if area / areahull > 0.8:
                    quad = cv2.approxPolyDP(hull, 8, True)
                    if len(quad) == 4:
                        areaqued = cv2.contourArea(quad)
                        if areaqued / areahull > 0.8 and areahull >= areaqued:
                            quads.append(quad)
            return quads

        def detect(self, img: np.ndarray):
            import cv2
            from aprilgrid.detector import filter_duplicate_detections
            max_size = np.max(img.shape)
            im_blur = _gauss(img)
            new_size_ratio = 1
            if max_size > self.large_image_threshold:
                new_size_ratio = self.large_image_threshold / max_size
                im_blur_resize = cv2.resize(im_blur, None, None, new_size_ratio, new_size_ratio)
            else:
                im_blur_resize = im_blur.copy()      # a shared blur must stay untouched
            quads = self.apriltag_quad_thresh(im_blur_resize)
            win, zero = (5, 5), (-1, -1)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TermCriteria_COUNT, 40, 0.001)
            if new_size_ratio < 1:
                quads = [cv2.cornerSubPix(im_blur_resize, q.astype(np.float32), win, zero, criteria)
                         for q in quads]
                quads = [q / new_size_ratio for q in quads]
            quads = [cv2.cornerSubPix(img, q.astype(np.float32), win, zero, criteria) for q in quads]
            detections = self.tag_family.decodeQuad(quads, img)
            return filter_duplicate_detections(detections)
else:                                            # pragma: no cover
    FastDetector = None


def make_detector(tag_family: str, large_image_threshold: float | None = None,
                  fast: bool = True):
    """An aprilgrid detector (FastDetector unless `fast` is false) with the given large-image
    threshold (None keeps aprilgrid's default, 1000)."""
    cls = FastDetector if fast else aprilgrid.Detector
    d = cls(tag_family)
    if large_image_threshold is not None:
        d.large_image_threshold = float(large_image_threshold)
    return d
