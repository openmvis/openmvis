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
"""Process-pool detection (io/detect_pool.py) gives exactly the serial frames, with edge
views off and on, for the EuRoC loader and the camera-only DetectionPipeline; thumbnails
match; and the detection-cache key / file name is unchanged by default (existing caches
stay valid), unchanged by the knobs that never change detections (fast_paths, workers), and
changed by the ones that do (large_image_threshold, edge views)."""
import os

import cv2
import numpy as np
import pytest

pytest.importorskip("aprilgrid")

from mvis.detection.apriltag_board import AprilTagBoard  # noqa: E402
from mvis.io import cam_imu_loader as L  # noqa: E402
from mvis.io.capture_key import board_fingerprint, board_signature  # noqa: E402
from tests.detection.fisheye_edge.synth import edge_block, scene  # noqa: E402

W, H = 1280, 1024
BOARD = dict(rows=6, cols=6, tag_size=0.0554, tag_spacing=0.3)
# AprilTagBoard(rows=6, cols=6, tag_size=0.065, tag_spacing=0.3 * 0.065) on main (d453fcb7)
MAIN_SIG = ("AprilTagBoard([('_cols', 6), ('_min_detection_rate', 0.85), ('_min_tag_px', 20.0), "
            "('_num_tags', 36), ('_rows', 6), ('_start_id', 0), ('_tag_family', 't36h11'), "
            "('_tag_size', 0.065), ('_tag_spacing', 0.0195)])")


@pytest.fixture(scope="module")
def mav0(tmp_path_factory):
    """A 2-camera EuRoC mav0 of synthetic rim scenes (3 frames each) plus an IMU csv."""
    root = tmp_path_factory.mktemp("synth") / "mav0"
    shots = {0: [(85, 20, 35), (60, 300, 10), (92, 200, 20)],
             1: [(78, 110, 45), (40, 0, 0), (88, 250, 30)]}
    for cid, ss in shots.items():
        d = root / f"cam{cid}" / "data"
        d.mkdir(parents=True)
        rows = []
        for k, (th, az, tilt) in enumerate(ss):
            img, *_ = scene(W, H, th, az, tilt, 0.45)
            t = 1_000_000_000 + k * 100_000_000
            cv2.imwrite(str(d / f"{t}.png"), img)
            rows.append(f"{t},{t}.png\n")
        (root / f"cam{cid}" / "data.csv").write_text("#timestamp [ns],filename\n" + "".join(rows), encoding="utf-8")
    imu = root / "imu0"
    imu.mkdir()
    lines = [f"{1_000_000_000 + k * 5_000_000},0,0,0,0,0,9.81\n" for k in range(80)]
    (imu / "data.csv").write_text("#t,wx,wy,wz,ax,ay,az\n" + "".join(lines), encoding="utf-8")
    return str(root)


def _frames(cams):
    return [[(f.timestamp, f.image_size, [(o.point_id, o.pixel.tolist(), o.row) for o in f.observations])
             for f in c["frames"]] for c in cams]


def _load(mav0, board, **kw):
    return L.load_euroc(mav0, ["cam0", "cam1"], ["imu0"], board, **kw)[0]


def test_resolve_workers(monkeypatch):
    from mvis.io.detect_pool import WORKERS_ENV, physical_cores, resolve_workers
    assert resolve_workers(AprilTagBoard(**BOARD)) == 0                      # the suite's env: 0
    monkeypatch.delenv(WORKERS_ENV)
    assert 1 <= resolve_workers(AprilTagBoard(**BOARD)) <= physical_cores()  # unset: auto
    monkeypatch.setenv(WORKERS_ENV, "2")
    assert resolve_workers(AprilTagBoard(**BOARD)) == 2                      # a runner's share
    assert resolve_workers(AprilTagBoard(**BOARD, workers=3)) == 3           # the config wins
    assert 1 <= resolve_workers(AprilTagBoard(**BOARD, workers="auto")) <= physical_cores()
    with pytest.raises(ValueError):
        resolve_workers(AprilTagBoard(**BOARD, workers="many"))


def test_pool_equals_serial_edge_off(mav0, tmp_path):
    serial = _load(mav0, AprilTagBoard(**BOARD), cache_dir=str(tmp_path / "a"))
    pooled = _load(mav0, AprilTagBoard(**BOARD, workers=2), cache_dir=str(tmp_path / "b"))
    assert _frames(serial) == _frames(pooled) and sum(len(c["frames"]) for c in serial) >= 4
    a, b = serial[0]["cache_path"], pooled[0]["cache_path"]
    assert os.path.basename(a) == os.path.basename(b)        # same key, same file name
    for cid in (0, 1):                                       # same thumbnails and index
        da, db = f"{a}.thumbs/cam{cid}", f"{b}.thumbs/cam{cid}"
        assert sorted(os.listdir(da)) == sorted(os.listdir(db))
        assert open(f"{da}/index.csv", encoding="utf-8").read() == open(f"{db}/index.csv", encoding="utf-8").read()
    again = _load(mav0, AprilTagBoard(**BOARD, workers=2), cache_dir=str(tmp_path / "b"))
    assert _frames(again) == _frames(serial)                 # cache hit


def test_pool_equals_serial_edge_on(mav0, tmp_path):
    blk = edge_block(W, H, runtime={"map_cache_dir": str(tmp_path / "maps")})
    serial = _load(mav0, AprilTagBoard(**BOARD, edge_views=blk, workers=0))
    pool_board = AprilTagBoard(**BOARD, edge_views=blk, workers="auto")
    pooled = _load(mav0, pool_board, cache_dir=str(tmp_path / "c"))
    plain = _load(mav0, AprilTagBoard(**BOARD))
    assert _frames(serial) == _frames(pooled)
    assert _frames(pooled) != _frames(plain)
    assert len(pool_board._edge_sig) == 12 and os.listdir(tmp_path / "maps")


def test_default_cache_key_unchanged():
    b = AprilTagBoard(rows=6, cols=6, tag_size=0.065, tag_spacing=0.0195)
    assert board_signature(b) == MAIN_SIG
    same = [AprilTagBoard(rows=6, cols=6, tag_size=0.065, tag_spacing=0.0195, **kw)
            for kw in ({"fast_paths": False}, {"workers": 4}, {"workers": "auto"},
                       {"edge_views": {"enabled": False, "preset": "l2pro"}}, {"edge_views": {}})]
    for x in same:
        assert board_signature(x) == MAIN_SIG and board_fingerprint(x) == board_fingerprint(b)
    x = same[0]
    x._get_detector()
    x.detect(np.zeros((64, 64), np.uint8))
    assert board_signature(x) == MAIN_SIG                      # detecting adds no key fields


def test_cache_file_name_follows_detection_settings(tmp_path):
    def name(board):
        sig = L._sig("/data/mav0", ["cam0", "cam1"], board, 0.0, 1e9, 1)
        return os.path.basename(L._cache(str(tmp_path), "mav0", sig)._path)
    base = name(AprilTagBoard(**BOARD))
    assert name(AprilTagBoard(**BOARD, fast_paths=False, workers=8)) == base
    lit = name(AprilTagBoard(**BOARD, large_image_threshold=2000))
    edge = AprilTagBoard(**BOARD, edge_views={"enabled": True, "preset": "l2pro"})
    prov = name(edge)
    from mvis.detection.fisheye_edge.runtime import CameraProbe
    edge.prepare_edge_views([CameraProbe("cam0", 4000, 3000), CameraProbe("cam1", 4000, 3000)])
    resolved = name(edge)
    assert len({base, lit, prov, resolved}) == 4
    off = AprilTagBoard(**BOARD, edge_views={"enabled": True, "preset": "l2pro",
                                             "defaults": {"enabled": False}})
    off.prepare_edge_views([CameraProbe("cam0", 4000, 3000)])
    assert name(off) == base                                   # every camera off: plain key


class _Loader:
    """The DataLoader surface DetectionPipeline uses, over image folders."""

    def __init__(self, cams):
        self._config = type("Cfg", (), {"cameras": cams})()

    def cam_names(self):
        return {c.camera_id: f"cam{c.camera_id}" for c in self._config.cameras}

    def stream(self):
        from mvis.io.data_source import stream_cameras
        yield from stream_cameras(self._config.cameras)


def _run_pipeline(board, mav0, tmp, tag):
    from mvis.core.config import CameraConfig
    from mvis.io.detection_pipeline import DetectionPipeline
    cams = [CameraConfig(camera_id=c, source_type="images", source_path=f"{mav0}/cam{c}/data",
                         distortion_model="kb4") for c in (0, 1)]
    pipe = DetectionPipeline(board, thumb_dir=tmp / tag / "thumbs", cache_path=str(tmp / tag / "det"))
    res = pipe.run_streaming(_Loader(cams), cache_key="k", target_hz=1e6)
    return {cid: [(f.timestamp, [(o.point_id, o.pixel.tolist()) for o in f.observations])
                  for f in fr] for cid, fr in sorted(res.all_frames_full_rate.items())}


def test_camera_only_pipeline_pool_equals_serial(mav0, tmp_path):
    a = _run_pipeline(AprilTagBoard(**BOARD), mav0, tmp_path, "serial")
    b = _run_pipeline(AprilTagBoard(**BOARD, workers=2), mav0, tmp_path, "pool")
    assert a == b and sum(map(len, a.values())) >= 4
    for cid in (0, 1):
        ia = (tmp_path / "serial" / "thumbs" / f"cam{cid}" / "index.csv").read_text(encoding="utf-8")
        ib = (tmp_path / "pool" / "thumbs" / f"cam{cid}" / "index.csv").read_text(encoding="utf-8")
        assert ia == ib


def test_camera_only_pipeline_edge_views(mav0, tmp_path):
    blk = edge_block(W, H, runtime={"map_cache_dir": str(tmp_path / "maps")})
    a = _run_pipeline(AprilTagBoard(**BOARD, edge_views=blk, workers=0), mav0, tmp_path, "s")
    b = _run_pipeline(AprilTagBoard(**BOARD, edge_views=blk, workers=2), mav0, tmp_path, "p")
    plain = _run_pipeline(AprilTagBoard(**BOARD), mav0, tmp_path, "plain")
    assert a == b and a != plain


class _Conn:
    def __init__(self, topic, msgtype):
        self.topic, self.msgtype = topic, msgtype


class _FakeBag:
    """open_bag stand-in: messages are dicts, in time order."""

    def __init__(self, msgs):
        self.msgs = msgs
        self.connections = [_Conn(t, "img" if t.startswith("/cam") else "imu")
                            for t in dict.fromkeys(m["topic"] for m in msgs)]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def messages(self, connections):
        want = {c.topic: c for c in connections}
        for m in self.msgs:
            if m["topic"] in want:
                yield want[m["topic"]], m["t"], m


def test_ros1_pool_equals_serial(mav0, monkeypatch):
    """load_ros1's pool path (parent decodes, workers detect) gives the serial frames.
    The bag reader is faked; the detection and windowing code are the real ones."""
    msgs = []
    for cid in (0, 1):
        d = os.path.join(mav0, f"cam{cid}", "data")
        for name in sorted(os.listdir(d)):
            t = int(name[:-4]) * 1e-9
            msgs.append({"topic": f"/cam{cid}/image_raw", "t": t + 1e-4 * cid,
                         "img": cv2.imread(os.path.join(d, name), cv2.IMREAD_GRAYSCALE)})
    msgs += [{"topic": "/imu0", "t": 1.0 + 0.005 * k, "w": [0, 0, 0], "a": [0, 0, 9.81]} for k in range(80)]
    msgs.sort(key=lambda m: m["t"])
    monkeypatch.setattr(L, "open_bag", lambda p: (_FakeBag(msgs), lambda raw, mt: raw))
    monkeypatch.setattr(L, "header_stamp_s", lambda raw, bt: raw["t"])
    monkeypatch.setattr(L, "ros_image_to_gray", lambda m, topic, warned: m["img"])
    monkeypatch.setattr(L, "ros1_imu_sample", lambda m: (m["w"], m["a"]))
    topics = ["/cam0/image_raw", "/cam1/image_raw"]
    blk = edge_block(W, H)
    serial = L.load_ros1("fake.bag", topics, ["/imu0"], AprilTagBoard(**BOARD, edge_views=blk, workers=0))[0]
    pooled = L.load_ros1("fake.bag", topics, ["/imu0"], AprilTagBoard(**BOARD, edge_views=blk, workers=2))[0]
    assert _frames(serial) == _frames(pooled) and sum(len(c["frames"]) for c in serial) >= 4
    plain_s = L.load_ros1("fake.bag", topics, ["/imu0"], AprilTagBoard(**BOARD))[0]
    plain_p = L.load_ros1("fake.bag", topics, ["/imu0"], AprilTagBoard(**BOARD, workers=2))[0]
    assert _frames(plain_s) == _frames(plain_p) != _frames(serial)


def test_worker_error_raises_and_cancels(mav0, tmp_path):
    """An unreadable frame stops the pooled run with its error (the queued jobs cancelled)."""
    import shutil
    import time
    bad = tmp_path / "mav0"
    shutil.copytree(mav0, bad)
    first = sorted((bad / "cam0" / "data").iterdir())[0]
    first.write_bytes(b"not an image")
    t = time.time()
    with pytest.raises(ValueError, match="unreadable"):
        _load(str(bad), AprilTagBoard(**BOARD, workers=2), cache_dir=str(tmp_path / "c"))
    assert time.time() - t < 60


def test_edge_probe_empty_camera_message(mav0, tmp_path):
    import shutil
    empty = tmp_path / "mav0"
    shutil.copytree(mav0, empty)
    (empty / "cam1" / "data.csv").write_text("#timestamp [ns],filename\n", encoding="utf-8")
    blk = edge_block(W, H, runtime={"map_cache_dir": str(tmp_path / "maps")})
    with pytest.raises(ValueError, match="no frames in cam1"):
        _load(str(empty), AprilTagBoard(**BOARD, edge_views=blk, workers=2),
              cache_dir=str(tmp_path / "c"))


def _synth_model():
    from tests.detection.fisheye_edge.synth import lens
    f, cx, cy = lens(W, H)
    return {"type": "kb4", "params": [f, f, cx, cy, 0, 0, 0, 0]}


def test_cam_imu_edge_models_count_as_calibrated(mav0):
    """camera_input.path models are solved: board_fit auto resolves on; false stays off."""
    for bf, on in (("auto", True), (False, False)):
        board = AprilTagBoard(**BOARD, edge_views={"enabled": True, "defaults": {
            "views": {"theta_max_deg": 100.0}, "choose": {"board_fit": bf}}})
        L._prepare_edge_euroc(board, mav0, ["cam0", "cam1"], [_synth_model()] * 2)
        assert [board.edge_views.cams[c].choose.board_fit for c in (0, 1)] == [on, on]


def test_camera_only_edge_pass_models(mav0, tmp_path):
    """DetectionPipeline(edge_models): only the cameras named get edge views, from the given
    (solved) model with board_fit auto on and no initial_intrinsics; None = the camera's
    explicit model, uncalibrated."""
    from mvis.core.config import CameraConfig
    from mvis.io.detection_pipeline import DetectionPipeline
    cams = [CameraConfig(camera_id=c, source_type="images", source_path=f"{mav0}/cam{c}/data",
                         distortion_model="kb4") for c in (0, 1)]
    plain_fp = board_fingerprint(AprilTagBoard(**BOARD))
    board = AprilTagBoard(**BOARD, edge_views={"enabled": True,
                                               "defaults": {"views": {"theta_max_deg": 100.0}}})
    DetectionPipeline(board, edge_models={0: _synth_model()})._prepare_edge_views(_Loader(cams))
    ev = board.edge_views
    assert set(ev.cams) == {0} and ev.camera(0).choose.board_fit and ev.camera(1) is None
    assert board_fingerprint(board) != plain_fp
    explicit = AprilTagBoard(**BOARD, edge_views=edge_block(W, H))
    DetectionPipeline(explicit, edge_models={0: None})._prepare_edge_views(_Loader(cams))
    assert set(explicit.edge_views.cams) == {0}
    assert not explicit.edge_views.camera(0).choose.board_fit


def test_pool_equals_serial_other_boards(tmp_path):
    """The pool detects any board with a fixed geometry, with the serial detections."""
    from mvis.boards import render_png as RP
    from mvis.detection.chessboard import Chessboard
    from mvis.detection.dot_board import DotBoard
    from tests.detection.fisheye_edge.test_all_boards import _scene
    for name, (tex, _), board_kw in (
            ("chess", RP.render_chessboard(10, 7, 480, 360, square_px=40), lambda m: Chessboard(6, 9, 40 * m)),
            ("dots", RP.render_dotboard(5, 7, 600, 440, spacing_px=50, dot_px=26, marks=False),
             lambda m: DotBoard(7, 5, 50 * m, 26 * m))):
        root = tmp_path / name / "mav0"
        for cid, shots in {0: [(20, 0, 10), (35, 90, 20)], 1: [(30, 200, 15), (10, 45, 0)]}.items():
            d = root / f"cam{cid}" / "data"
            d.mkdir(parents=True)
            rows = []
            for k, sc in enumerate(shots):
                t = 1_000_000_000 + k * 100_000_000
                cv2.imwrite(str(d / f"{t}.png"), _scene(tex, *sc, 0.45)[0])
                rows.append(f"{t},{t}.png\n")
            (root / f"cam{cid}" / "data.csv").write_text("#timestamp [ns],filename\n" + "".join(rows), encoding="utf-8")
        (root / "imu0").mkdir()
        (root / "imu0" / "data.csv").write_text(
            "#t,wx,wy,wz,ax,ay,az\n" + "".join(f"{1_000_000_000 + k * 5_000_000},0,0,0,0,0,9.81\n" for k in range(60)), encoding="utf-8")
        m = 0.40 / tex.shape[1]
        serial = _load(str(root), board_kw(m), cache_dir=str(tmp_path / name / "s"))
        pb = board_kw(m)
        pb._init_edge_views(None, workers=2)
        pooled = _load(str(root), pb, cache_dir=str(tmp_path / name / "p"))
        assert _frames(serial) == _frames(pooled), name
        assert sum(len(f[2]) > 0 for c in _frames(serial) for f in c) >= 3, name
