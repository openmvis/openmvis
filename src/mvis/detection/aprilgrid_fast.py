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

Two paths are NOT bit-identical and are off by default: ``FastDetector.split_merged`` (the
edge-view passes turn it on, see `split_merged_quad`) and the tag-decode options
(``board.detection.tag_decode``, see `TAG_DECODE_DEFAULTS`).
"""
from __future__ import annotations

import functools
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


@functools.lru_cache(maxsize=None)
def _rot_index(k: int) -> np.ndarray:
    """Flat indices (4, k*k) that read a k x k matrix rotated by np.rot90(m, r), r = 0..3."""
    a = np.arange(k * k).reshape(k, k)
    return np.stack([np.rot90(a, r).ravel() for r in range(4)])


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

    def match(self, bits: np.ndarray):
        """Best code index and its Hamming distance per rotation of each bit matrix:
        bits (M, k, k) bool -> (idx, score), both (M, 4); rotation r = np.rot90(m, r)."""
        codes = self._packed_codes()
        m, k = len(bits), bits.shape[-1]
        rot = _rot_index(k)                                       # (4, k*k)
        packed = np.packbits(bits.reshape(m, -1)[:, rot], axis=2)  # MSB first, zero padded
        nb = packed.shape[2]
        b8 = np.zeros((m, 4, 8), np.uint8)
        b8[..., 8 - nb:] = packed
        v = b8.view(">u8")[..., 0].astype(np.uint64) >> np.uint64(nb * 8 - k * k)
        x = np.bitwise_xor(codes[None, None, :], v[..., None])    # (M, 4, N)
        scores = _POP16[x.view(np.uint16)].reshape(m, 4, len(codes), 4).sum(3, dtype=np.uint8)
        idx = scores.argmin(2)
        return idx, np.take_along_axis(scores, idx[..., None], 2)[..., 0]

    def decode(self, detect_code: np.ndarray, quad, detections):
        from aprilgrid.detection import Detection
        idx, score = self.match(np.asarray(detect_code)[None])
        for r in range(4):
            if score[0, r] < self._hamming_thres:
                new_quad = np.flip(np.roll(quad, -r, axis=0), axis=0)
                detections.append(Detection(idx[0, r], new_quad))
                return


# split_merged. With r = separator square side / tag side (the board's spacing ratio):
# a tag plus one square has area 1 + r^2, and the 4-point quad through the square's far
# corner 1 + r, so the merged contour fills (1 + r^2) / (1 + r) of that quad (0.84 at
# r = 0.3; measured 0.85-0.90, plain tags >= 0.985). A merged contour also fills at least
# 2/3 of its hull, for any r; most noise contours fill less and skip the neck search.
_MERGED_HULL_FILL = 0.6
# The neck: the contour's two deepest dents, whose deepest points lie closer together than
# _NECK_WIDTH x side.
_NECK_WIDTH = 0.2


def merged_limits(ratio: float) -> tuple[float, float, float]:
    """(fill, depth, reach) for a board with spacing ratio `ratio`, in units of the tag side:
    a 4-point quad filled less than `fill` by its contour is a merged one (half way between
    a merged and a plain tag); the two dents at the junction are deeper than `depth` (the
    ideal depth is r / sqrt(1 + r^2)); hull vertices within `reach` of the neck belong to
    the square (its diagonal r * sqrt(2), plus a margin, and short of the tag's next
    corners at 1). At 0.3 this gives 0.92, 0.08, 0.60: the values found on CyperStereo."""
    r = min(max(float(ratio), 0.05), 0.5)
    # fill is capped at 0.95 so a plain tag (>= 0.985 measured) is never taken for a merged
    # one; below a ratio of about 0.1 a merged quad then passes as it does without the split
    fill = min(1.0 - 0.5 * r * (1.0 - r) / (1.0 + r), 0.95)
    return fill, 0.27 * r, min(r * 2 ** 0.5 + 0.18, 0.8)


def split_merged_quad(c: np.ndarray, area: float, hull: np.ndarray,
                      depth: float = 0.08, reach: float = 0.6):
    """The tag quad of a contour that is a tag plus the black separator square touching one
    of its corners, or None when the contour does not have that shape.

    On an AprilGrid the separator square meets each tag corner in a point. Where the local
    threshold leaves that junction black (blurred rim views), tag and square become one
    contour. aprilgrid then either drops it (contour area / hull area <= 0.8) or, right at
    that limit, fits a 4-point polygon to the hull that runs through the FAR corner of the
    square: three corners right, one 12-24 px off. Here the junction is found as the neck
    between the contour's two deep dents; the hull polygon's vertices on the square are
    replaced by the neck midpoint, and the detector's cornerSubPix then refines it like any
    other corner. `depth` and `reach` come from `merged_limits`. Limit: one merged square
    per tag.
    """
    import cv2
    try:
        d = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
    except cv2.error:                       # self-intersecting contour
        return None
    if d is None or len(d) < 2:
        return None
    d = d.reshape(-1, 4)
    d = d[np.argsort(-d[:, 3])]
    side = np.sqrt(area)
    deep = depth * side * 256.0       # cv2 gives the depth in 1/256 px
    if d[1, 3] < deep or (len(d) > 2 and d[2, 3] >= deep):
        return None
    a, b = c[d[0, 2], 0].astype(np.float32), c[d[1, 2], 0].astype(np.float32)
    if np.hypot(*(a - b)) > _NECK_WIDTH * side:
        return None
    neck = (a + b) * 0.5
    poly = cv2.approxPolyDP(hull, 8, True).reshape(-1, 2).astype(np.float32)
    far = poly[np.hypot(*(poly - neck).T) > reach * side]
    if len(far) != 3:
        return None
    quad = cv2.convexHull(np.vstack([far, neck]))      # hull order, like every other quad
    return quad if len(quad) == 4 else None


# Tag-decode options (board.detection.tag_decode). Defaults since 2026-12-08: threshold auto and
# segments auto (mira fisheye-main-eval Track B): both act only in the edge-view pass of a camera
# whose model projects past 90 deg (SEGMENT_MODELS); plain detection is aprilgrid's, unchanged.
#   threshold: auto  (default) mid in that edge pass, mean20 everywhere else.
#   threshold: mid   per-tag bit threshold halfway between the black border ring's median and the
#                    inner bits' 90th percentile, in place of aprilgrid's mean + 20. mean + 20 reads
#                    every bit as black once black and white lie closer than ~20 grey levels (dark,
#                    shaded or blurred tags, e.g. at a fisheye rim or on a dim GoPro frame).
#   segments: true   a second quad source from gradient line segments (detection.segment_quads),
#                    run by AprilTagBoard once per frame after the other passes; it adds only ids
#                    none of them found. The detector itself ignores this option.
#   segments: auto   (default) on only in the edge-view pass of a camera whose model projects past
#                    90 deg (SEGMENT_MODELS); off in plain detection and for equidistant / radtan /
#                    pinhole models, which cannot use the rim corners it finds.
TAG_DECODE_DEFAULTS = {"threshold": "auto", "segments": "auto"}
_TAG_DECODE_CHOICES = {"threshold": ("auto", "mean20", "mid")}
SEGMENT_MODELS = ("kb4", "ucm", "eucm", "double_sphere")


def tag_decode_options(opts: dict | None) -> dict:
    """The non-default tag-decode options of `opts` (checked); {} = the defaults."""
    out = {}
    for k, v in (opts or {}).items():
        if k not in TAG_DECODE_DEFAULTS:
            raise ValueError(f"board.detection.tag_decode: unknown option {k!r} "
                             f"(known: {sorted(TAG_DECODE_DEFAULTS)})")
        choices = _TAG_DECODE_CHOICES.get(k)
        if choices is None:
            if type(v) is not bool and v != "auto":   # a quoted "false" would read as True
                raise ValueError(f"board.detection.tag_decode.{k}: {v!r} is not true, false or auto")
        elif v not in choices:
            raise ValueError(f"board.detection.tag_decode.{k}: {v!r} not in {choices}")
        if v != TAG_DECODE_DEFAULTS[k]:
            out[k] = v
    return out


def tag_bits(family, quad, gray: np.ndarray, mode: str):
    """The tag's inner bit matrix (bool) sampled like aprilgrid's decodeQuad, thresholded by
    `mode` (mean20 = aprilgrid's mean + 20, mid = see TAG_DECODE_DEFAULTS); None if the quad
    has no homography."""
    import cv2
    H, _ = cv2.findHomography(np.asarray(quad, np.float32).reshape(-1, 2), family.tag_corners.reshape(-1, 2))
    if H is None:
        return None
    n, b = family.marker_edge_bit, family.border_bit
    t = cv2.warpPerspective(gray, H, (n, n))
    if mode == "mean20":
        return t[b:-b, b:-b] > np.average(t) + 20
    return mid_bits(t, b)


def mid_bits(t: np.ndarray, b: int) -> np.ndarray:
    """Inner bits of sampled tags t (..., n, n) with border width b, thresholded halfway between
    the black border ring's median and the inner bits' 90th percentile (tag_bits' `mid`)."""
    n = t.shape[-1]
    ring = np.ones((n, n), bool)
    ring[b:-b, b:-b] = False                       # the black border ring
    inner = t[..., b:-b, b:-b]
    thr = 0.5 * (np.median(t[..., ring], -1) + np.percentile(inner.reshape(*inner.shape[:-2], -1), 90, -1))
    return inner > np.asarray(thr)[..., None, None]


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
        """aprilgrid.Detector with the exact fast paths (same detections, bit for bit).

        ``split_merged`` (off by default; not bit-identical when on): a contour that is a
        tag merged with a separator square gives the tag's own quad (`split_merged_quad`)
        instead of nothing or a quad with one corner on the square."""

        split_merged = False
        merged = merged_limits(0.3)          # (fill, depth, reach), see merged_limits
        td: dict = {}                        # non-default tag-decode options (tag_decode_options)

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
            split = self.split_merged
            fill, depth, reach = self.merged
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
                        if areaqued / areahull > 0.8 and areahull >= areaqued and not (
                                split and area < fill * areaqued):
                            quads.append(quad)
                            continue
                if split and area > _MERGED_HULL_FILL * areahull:
                    quad = split_merged_quad(c, area, hull, depth, reach)
                    if quad is not None:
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
            if self.td:
                detections = []
                for q in quads:
                    bits = tag_bits(self.tag_family, q, img, self.td.get("threshold", "mean20"))
                    if bits is not None:
                        self.tag_family.decode(bits, q, detections)
            else:
                detections = self.tag_family.decodeQuad(quads, img)
            return filter_duplicate_detections(detections)
else:                                            # pragma: no cover
    FastDetector = None


def make_detector(tag_family: str, large_image_threshold: float | None = None,
                  fast: bool = True, split_merged: bool = False,
                  spacing_ratio: float = 0.3, tag_decode: dict | None = None):
    """An aprilgrid detector (FastDetector unless `fast` is false) with the given large-image
    threshold (None keeps aprilgrid's default, 1000). `split_merged` needs the FastDetector
    and gets it whatever `fast` says; `spacing_ratio` (separator square side / tag side)
    sets its limits. `tag_decode`: the tag-decode options (TAG_DECODE_DEFAULTS); any set one
    but `segments` (a board-level option, ignored here) needs the FastDetector too."""
    # auto resolves to mean20 here: the board picks mid for the edge pass (AprilTagBoard._get_detector)
    td = {"threshold": "mid"} if tag_decode_options(tag_decode).get("threshold") == "mid" else {}   # segments: board-level
    cls = FastDetector if fast or split_merged or td else aprilgrid.Detector
    d = cls(tag_family)
    if td:
        d.td = td
    d.split_merged = bool(split_merged)
    if split_merged:
        d.merged = merged_limits(spacing_ratio)
    if large_image_threshold is not None:
        d.large_image_threshold = float(large_image_threshold)
    return d
