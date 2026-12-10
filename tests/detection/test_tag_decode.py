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
"""board.detection.tag_decode: option checks, cache key, the options in every detector of a board,
threshold: mid and the segment quad source (segments: true) on a synthetic board."""
import numpy as np
import pytest

aprilgrid = pytest.importorskip("aprilgrid")
cv2 = pytest.importorskip("cv2")

from mvis.detection import aprilgrid_fast as F  # noqa: E402
from mvis.detection.apriltag_board import AprilTagBoard  # noqa: E402
from mvis.io.capture_key import board_fingerprint  # noqa: E402
from tests.detection.fisheye_edge import synth  # noqa: E402


def board(**td):
    return AprilTagBoard(6, 6, 0.088, 0.0264, tag_decode=td or None)


def test_options_checked_and_defaults_dropped():
    assert F.tag_decode_options(None) == {}
    assert F.tag_decode_options({"threshold": "auto", "segments": "auto"}) == {}   # the defaults
    assert F.tag_decode_options({"threshold": "mean20"}) == {"threshold": "mean20"}
    assert F.tag_decode_options({"threshold": "mid"}) == {"threshold": "mid"}
    assert F.tag_decode_options({"segments": False}) == {"segments": False}
    assert F.tag_decode_options({"segments": True}) == {"segments": True}
    with pytest.raises(ValueError, match="not true, false or auto"):
        F.tag_decode_options({"segments": "false"})
    with pytest.raises(ValueError, match="unknown option"):
        F.tag_decode_options({"hamming": 1})
    with pytest.raises(ValueError, match="not in"):
        F.tag_decode_options({"threshold": "otsu"})


def test_cache_key_unchanged_by_default_and_changed_by_an_option():
    base = board_fingerprint(board())
    assert base == board_fingerprint(AprilTagBoard(6, 6, 0.088, 0.0264))
    assert not any(k.startswith("_tag_decode") for k in base)
    on = board_fingerprint(board(threshold="mid"))
    assert on != base and on["_tag_decode_threshold"] == "mid"
    seg = board_fingerprint(board(segments=True))
    assert seg != base and seg["_tag_decode_segments"] is True


def test_options_reach_every_detector_of_a_pickled_board():
    """The edge-view passes build their own detectors (split_merged, other image-size thresholds),
    and worker processes get the board pickled: every one must carry the options."""
    import pickle
    b = pickle.loads(pickle.dumps(board(threshold="mid")))
    assert b._get_detector().td == {"threshold": "mid"}
    assert b._get_detector(1000.0, split_merged=True).td == {"threshold": "mid"}
    assert board()._get_detector(1000.0, split_merged=True).td == {}


def test_config_reaches_the_board():
    """board.detection.tag_decode in a config reaches the board's detectors (create_board)."""
    from mvis.core.config import BoardConfig, DetectionConfig
    from mvis.detection.board_factory import create_board
    cfg = BoardConfig(board_type="apriltag", rows=6, cols=6, tag_size=0.088, tag_spacing=0.3,
                      detection=DetectionConfig(tag_decode={"threshold": "mid"}))
    assert create_board(cfg)._get_detector().td == {"threshold": "mid"}
    cfg.detection = DetectionConfig(tag_decode={"threshold": "mid", "segments": True})
    b = create_board(cfg)
    assert b._tag_decode == {"threshold": "mid", "segments": True}
    assert b._get_detector().td == {"threshold": "mid"}          # segments is the board's, not the detector's


def test_segment_tags_off_by_default(flat_board):
    img, _ = flat_board
    assert board()._segment_tags(img, {}) == {}
    assert board(threshold="mid")._segment_tags(img, {}) == {}


def test_default_detector_has_no_options():
    d = F.make_detector("t36h11")
    assert d.td == {} and type(d).__name__ == "FastDetector"
    assert F.make_detector("t36h11", fast=False, tag_decode={"threshold": "mid"}).td == {"threshold": "mid"}


@pytest.fixture(scope="module")
def flat_board():
    """The board texture, mildly blurred, with true tag corners."""
    tex, corners = synth.board_texture()
    img = cv2.GaussianBlur(tex, (0, 0), 0.8)
    return img, corners


@pytest.mark.parametrize("td", [{}, {"threshold": "mid"}])
def test_mid_finds_every_tag_on_a_clean_board(flat_board, td):
    img, corners = flat_board
    dets = F.make_detector("t36h11", tag_decode=td).detect(img)
    assert sorted(int(d.tag_id) for d in dets) == list(range(36))
    for d in dets:                                   # corners on the truth (any order)
        c = np.asarray(d.corners, float).reshape(4, 2)
        dist = np.linalg.norm(c[:, None] - corners[int(d.tag_id)][None], axis=2).min(1)
        assert dist.max() < 1.0


def test_mid_threshold_reads_a_dark_low_contrast_tag(flat_board):
    """A tag squeezed into grey levels 40-58 (dark and flat, as at a shaded rim): black and
    white lie closer than 20 levels, so mean + 20 reads every bit as black; mid reads it."""
    img, corners = flat_board
    dark = (40 + (img.astype(float) - 20) / 215 * 18).astype(np.uint8)
    fam = F.fast_family("t36h11")
    q = corners[7].astype(np.float32)                  # TL TR BR BL, as tag_corners
    got = {}
    for mode in ("mean20", "mid"):
        out = []
        fam.decode(F.tag_bits(fam, q, dark, mode), q, out)
        got[mode] = [int(d.tag_id) for d in out]
    assert got["mid"] == [7] and got["mean20"] != [7]


def test_segments_add_missing_tags_with_aprilgrid_corner_order(flat_board):
    """The line-segment source finds the clean board's tags with the same ids and corner order as
    aprilgrid (point id = tag * 4 + corner), and the board adds only ids the detector missed."""
    from mvis.detection import segment_quads as SQ
    img, corners = flat_board
    fam = F.fast_family("t36h11")
    ref = {int(d.tag_id): np.asarray(d.corners, float).reshape(4, 2) for d in F.make_detector("t36h11").detect(img)}
    quads = SQ.find_quads(img)
    seg = {t: np.asarray(c, float) for t, c in SQ.decode_quads(quads, img, fam)}
    assert set(seg) == set(range(36))
    # find_quads loops all wind one way; the other direction reads the mirror image: no tags
    assert SQ.decode_quads(quads[:, ::-1], img, fam) == []
    for t, c in seg.items():
        assert np.linalg.norm(c - ref[t], axis=1).max() < 1.5      # same corners, same order
    b = board(segments=True)
    assert F.make_detector("t36h11", tag_decode={"segments": True}).td == {}   # the detector ignores it
    have = {t: c for t, c in ref.items() if t not in (5, 17)}
    added = b._segment_tags(img, have)
    assert set(added) == {5, 17}
    for t in (5, 17):                                           # same order as aprilgrid's corners
        assert np.linalg.norm(added[t] - ref[t], axis=1).max() < 1.0
    assert b._segment_tags(img, ref) == {}                       # nothing missing: nothing to search
    few = {t: ref[t] for t in (1, 2)}                           # too few tags for a box: whole frame
    assert set(b._segment_tags(img, few)) == set(range(36)) - {1, 2}


def test_mid_bits_batch_matches_one_tag_at_a_time():
    """mid_bits on a stack of sampled tags gives each tag's own ring-median / 90th-percentile cut."""
    rng = np.random.default_rng(1)
    t = rng.integers(0, 256, (5, 10, 10)).astype(np.uint8)
    got = F.mid_bits(t, 2)
    for k in range(5):
        ring = np.ones((10, 10), bool)
        ring[2:-2, 2:-2] = False
        thr = 0.5 * (np.median(t[k][ring]) + np.percentile(t[k, 2:-2, 2:-2], 90))
        assert np.array_equal(got[k], t[k, 2:-2, 2:-2] > thr)
        assert np.array_equal(F.mid_bits(t[k], 2), got[k])


def test_children_link_the_next_side_of_a_dark_square():
    """A dark square's sides, each with the dark side on its left (counter-clockwise on screen, y
    down), link end -> next start; a side that turns the wrong way or starts too far does not."""
    from mvis.detection import segment_quads as SQ
    c = np.array([[0, 0], [0, 20], [20, 20], [20, 0]], float)      # loop order, dark on the left
    starts = c + 0.03 * (np.roll(c, -1, 0) - c)                     # small gaps at the corners
    ends = np.roll(c, -1, 0) - 0.03 * (np.roll(c, -1, 0) - c)
    assert SQ._children(starts, ends) == [[1], [2], [3], [0]]
    rev = SQ._children(ends[::-1].copy(), starts[::-1].copy())      # dark on the right: no links
    assert rev == [[], [], [], []]
    far = starts.copy()
    far[2] += 30                                                    # side 2 starts out of reach
    assert SQ._children(far, ends)[1] == []


def test_refine_corners_batch_and_failures(flat_board):
    """refine_corners pulls offset seeds onto the true corners, gives each quad of a batch the
    result it gets alone, and marks a quad too small to refit with a NaN row."""
    from mvis.detection import segment_quads as SQ
    img, corners = flat_board
    corners = {t: c - 0.5 for t, c in corners.items()}             # pixel edges -> pixel-centre coordinates
    rng = np.random.default_rng(2)
    seeds = np.array([corners[t] + rng.uniform(-0.6, 0.6, (4, 2)) for t in (3, 14, 30)])
    tiny = seeds[0].mean(0) + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    ref = SQ.refine_corners(img, np.vstack([seeds, tiny[None]]))
    assert np.isnan(ref[3]).all() and np.isfinite(ref[:3]).all()
    for k, t in enumerate((3, 14, 30)):
        assert np.linalg.norm(ref[k] - corners[t], axis=1).max() < 0.1
        assert np.allclose(SQ.refine_corners(img, seeds[k:k + 1])[0], ref[k], atol=1e-9)


def test_missing_box_covers_missing_tags_and_ignores_a_wrong_tag(flat_board):
    """The search box holds every missing tag of a clean board; one wrong tag from another pass
    does not move it (RANSAC); fewer than 3 found tags searches the whole frame."""
    img, corners = flat_board
    b = board(segments=True)
    found = {t: corners[t] for t in range(36) if t not in (0, 5, 35)}
    box = b._missing_box(found, img.shape)
    assert box is not None
    x0, y0, x1, y1 = box
    for t in (0, 5, 35):
        q = corners[t]
        assert (q[:, 0] >= x0).all() and (q[:, 0] <= x1).all() and (q[:, 1] >= y0).all() and (q[:, 1] <= y1).all()
    bad = dict(found)
    bad[7] = corners[7] + 150.0                                # one tag 150 px off
    assert b._missing_box(bad, img.shape) == box
    assert b._missing_box({t: corners[t] for t in (1, 2)}, img.shape) is None
    added = b._segment_tags(img, found)                        # dict path: only the box is searched
    assert set(added) == {0, 5, 35}


def test_window_polish_keeps_the_refit_where_the_window_jumps(flat_board):
    """window_polish takes the windowed corner where it agrees with the refit, else the refit."""
    from mvis.detection import segment_quads as SQ
    img, corners = flat_board
    q = corners[7].astype(np.float64)
    side = float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).mean())
    seed = q + 0.4                                              # seed 0.4 px off on both axes
    out = SQ.window_polish(img, seed, q, side)
    assert np.linalg.norm(out - q, axis=1).max() < 0.75        # converged near the true corner
    far = q + np.array([[5.0, 0], [0, 0], [0, 0], [0, 0]])     # a refit far from where the window lands
    out2 = SQ.window_polish(img, seed, far, side)
    assert np.allclose(out2[0], far[0])                         # kept the refit for that corner


def test_segment_tags_join_plain_and_edge_detection(flat_board, monkeypatch):
    """detect() and the edge-view path of detect_camera add the segment source's tags; the edge
    passes' own detect calls do not run it (it runs once per frame on the full frame)."""
    from mvis.detection.fisheye_edge.runtime import CameraProbe
    img, corners = flat_board
    kb4 = {"type": "kb4", "params": [300.0, 300.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0]}
    b = AprilTagBoard(6, 6, 0.088, 0.0264, tag_decode={"segments": True}, workers=0,
                      edge_views={"enabled": True})
    b.prepare_edge_views([CameraProbe("/cam0", img.shape[1], img.shape[0])], [kb4])
    calls = []
    fake = np.array([[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]])

    def seg(gray, have, unproject=None, model_type=None):
        calls.append((sorted(have), unproject is not None))
        return {35: fake}                     # the hook takes what _segment_tags returns
    monkeypatch.setattr(b, "_segment_tags", seg)
    plain = {o.point_id: o.pixel for o in b.detect(img)}
    assert np.array_equal(plain[35 * 4 + 2], fake[2]) and len(calls) == 1
    assert calls[0][1] is False               # plain detection: no camera model, no board check

    calls.clear()
    readers = []
    monkeypatch.setattr(b.edge_views, "detect", lambda cid, gray, fn, board_xy=None: (
        fn(gray, 1000.0, None), readers.append(b._get_detector(1000.0).td),
        ({t: corners[t] for t in range(35)}, {"views": 1}))[2])
    edge = {o.point_id: o.pixel for o in b.detect_camera(img, 0)}
    assert np.array_equal(edge[35 * 4], fake[0]) and calls == [(list(range(35)), True)]   # edge pass: model passed
    assert b._last_edge_stats == {"views": 1, "segments": 1}
    assert readers == [{"threshold": "mid"}]          # threshold auto: mid inside the kb4 edge pass
    assert b._get_detector(1000.0).td == {} and not b._runtime["edge_mid"]   # and only there


def test_board_check_drops_a_misread_id_and_keeps_a_true_tag():
    """B2's board check (edge pass, camera model known): a tag whose corners fit its board
    neighbours is kept; the same corners under another id (a misread) are dropped; a tag with
    fewer than three neighbours is dropped."""
    from scipy.spatial.transform import Rotation
    from mvis.detection.fisheye_edge.model import FisheyeModel
    b = board(segments=True)
    m = FisheyeModel("kb4", [380.0, 380.0, 640.0, 512.0, 0.0, 0.0, 0.0, 0.0])
    pts = np.array([b._points_3d[i] for i in range(144)])
    X = Rotation.from_rotvec([0.3, -0.5, 0.1]).apply(pts) + [-0.1, -0.2, 0.45]
    uv, ok = m.project(X)
    assert ok.all()
    corners = {t: uv[4 * t:4 * t + 4] for t in range(36)}
    have = {t: corners[t] for t in range(36) if t not in (7, 20)}
    kept = b._board_check({7: corners[7], 20: corners[22]}, have, m.unproject)
    assert set(kept) == {7}                                  # 20 carries tag 22's corners
    few = {t: corners[t] for t in (0, 1)}
    assert b._board_check({7: corners[7]}, few, m.unproject) == {}


def test_auto_reads_mid_and_adds_segments_only_in_the_edge_pass(flat_board):
    """threshold / segments auto (the defaults, 2026-12-08): plain detection keeps aprilgrid's
    mean + 20 and no segment quads; the edge pass of a camera whose model projects past 90 deg
    (SEGMENT_MODELS) reads with mid and adds segment quads; equidistant gets neither."""
    img, corners = flat_board
    b = board()
    assert b._get_detector().td == {}                                    # plain: today's reader
    b._runtime["edge_mid"] = True                                        # what detect_camera sets
    assert b._get_detector().td == {"threshold": "mid"}
    assert b._get_detector(1000.0, split_merged=True).td == {"threshold": "mid"}
    b._runtime["edge_mid"] = False
    assert b._get_detector().td == {} and b._get_detector(1000.0, split_merged=True).td == {}
    assert board(threshold="mean20")._get_detector().td == {}
    have = {t: corners[t] for t in range(36) if t not in (5, 17)}
    assert b._segment_tags(img, have) == {}                              # plain: no model type
    assert b._segment_tags(img, have, None, "equidistant") == {}
    assert set(b._segment_tags(img, have, None, "kb4")) == {5, 17}
    assert board(segments=False)._segment_tags(img, have, None, "kb4") == {}
