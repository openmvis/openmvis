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
"""Synchronized rigs whose cameras rarely, or never, see the board together with the reference.

CO-Calib comparison, 2026-12-23: on Monado MGC camera 3 shares 43-74 views with camera 1 and 0-1 with the
reference, and on Hilti's back-to-back pair 65 of 490 views are shared. MVIS read "few shared views" as "not
synchronized", interpolated the board pose between far-apart reference poses, and wrote a result with one camera
100-400 px off and exit code 0. The stamps match exactly, so every instant gets its own pose, and a camera is
started from the one it does share views with.
"""
import cv2
import numpy as np
import pytest

import mvis.calibration.pipeline_cam as pc
from mvis.calibration.rig_links import cut_off, joint_solve_report, link_parents
from mvis.core.types import FrameObservations, Observation
from mvis.detection.chessboard import Chessboard
from mvis.io.frame_selector import co_observed_selection, streams_synced

IMG = (640, 480)
K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.]])
D = np.array([-0.05, 0.005, 0.001, -0.001, 0.0])
PERIOD = 0.25


def _T(rotvec, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rotvec, float))[0]
    T[:3, 3] = t
    return T


T_C0 = {0: np.eye(4), 1: _T([0, 0.1, 0], [0.1, 0, 0]), 2: _T([0.05, -0.1, 0], [0.2, 0.02, 0])}   # T_cam_cam0


def _rig(board, seen, seed=3):
    """One frame per entry of `seen` (the cameras that see the board at that instant)."""
    rng = np.random.RandomState(seed)
    P = board.all_points_3d().astype(np.float64)
    flip = np.diag([1.0, -1.0, -1.0])
    cams = sorted({c for s in seen for c in s})
    frames = {c: [] for c in cams}
    for k, who in enumerate(seen):
        while True:
            # the board pose is drawn in the first seeing camera, so the others need not see it
            T0 = np.eye(4)
            T0[:3, :3] = cv2.Rodrigues(rng.uniform(-0.4, 0.4, 3))[0] @ flip
            T0[:3, 3] = [rng.uniform(-0.25, 0.05), rng.uniform(-0.05, 0.25), rng.uniform(0.5, 0.9)]
            T0 = np.linalg.inv(T_C0[who[0]]) @ T0
            uv = {c: cv2.projectPoints(P, cv2.Rodrigues((T_C0[c] @ T0)[:3, :3])[0], (T_C0[c] @ T0)[:3, 3],
                                       K, D)[0].reshape(-1, 2) for c in who}
            if all(np.all((p > 15) & (p < np.array(IMG) - 15)) for p in uv.values()):
                break
        t = PERIOD * k
        for c in who:
            px = uv[c] + rng.randn(*uv[c].shape) * 0.05
            frames[c].append(FrameObservations(
                c, t, [Observation(j, px[j], timestamp=t) for j in range(len(P))], image_size=IMG))
    return frames


def _solve(frames, pipes=None):
    board = Chessboard(rows=8, cols=6, square_size=0.045)
    cfg = pc.PipelineConfig(
        optimize_time_offset=False, reference_camera=0, rerun_after_outlier_rejection=True,
        distortion_models={c: "radtan" for c in frames}, max_iterations=20, max_iterations_single=20,
        corner_subsample="all", verbose=False)
    pipe = pc.CalibrationPipeline(board, cfg)
    if pipes is not None:
        pipes.append(pipe)
    return pipe.run(frames, {c: IMG for c in frames})


def _assert_extrinsic(result, cam):
    ext = next(e for e in result.extrinsics if e.from_camera == cam)
    dT = ext.T_to_from @ T_C0[cam]                    # T_ref_cam * T_cam_ref
    assert np.linalg.norm(dT[:3, 3]) < 3e-3 and np.linalg.norm(cv2.Rodrigues(dT[:3, :3])[0]) < 5e-3, dT


def test_camera_is_linked_through_another_one():
    board = Chessboard(rows=8, cols=6, square_size=0.045)
    seen = [(0, 1)] * 25 + [(1, 2)] * 25 + [(0,)] * 10 + [(2,)] * 10     # camera 2 never with camera 0
    result = _solve(_rig(board, seen))
    assert not (result.joint_solve or {}).get("failed")
    assert all(e.median < 0.5 for e in result.reprojection_errors), result.reprojection_errors
    _assert_extrinsic(result, 1)
    _assert_extrinsic(result, 2)


def test_pair_that_rarely_shares_a_view():
    board = Chessboard(rows=8, cols=6, square_size=0.045)
    seen = ([(0,)] * 3 + [(1,)] * 4 + [(0, 1)]) * 12                     # 12 of 60 camera-1 frames shared
    result = _solve(_rig(board, seen))
    assert not (result.joint_solve or {}).get("failed")
    assert all(e.median < 0.5 for e in result.reprojection_errors), result.reprojection_errors
    _assert_extrinsic(result, 1)


def test_small_shared_views_survive_the_outlier_rerun():
    board = Chessboard(rows=8, cols=6, square_size=0.045)
    frames = _rig(board, ([(0,)] * 3 + [(1,)] * 4 + [(0, 1)]) * 12)
    shared = {f.timestamp for f in frames[0]} & {f.timestamp for f in frames[1]}
    for c in frames:                                    # a shared view shows only 12 of the 48 corners
        for f in frames[c]:
            if f.timestamp in shared:
                f.observations = f.observations[::4]
    pipes = []
    assert _solve(frames, pipes) is not None
    left = [{f.timestamp for f in pipes[0].second_pass_frames[c]} for c in (0, 1)]
    assert len(left[0] & left[1]) >= len(shared) - 2         # 0 with the 16-point gate


def test_result_file_carries_the_failure(tmp_path):
    from mvis.analysis.verdict import assess_cam
    from mvis.core.types import CalibrationResult
    from mvis.io.output_writer import OutputWriter
    bad = CalibrationResult(cameras=[], joint_solve={"failed": True, "cameras": [1], "reasons": ["cam1 is off"]})
    OutputWriter.write(bad, str(tmp_path / "calibration.yaml"))
    assert any(c.id == "solve.joint" for c in assess_cam(str(tmp_path / "calibration.yaml")).checks)


def test_camera_tied_to_nothing_is_an_error(caplog):
    board = Chessboard(rows=8, cols=6, square_size=0.045)
    seen = [(0, 1)] * 25 + [(2,)] * 25
    assert _solve(_rig(board, seen)) is None
    assert "Cameras [2] never see the board" in caplog.text


def test_cut_off():
    t = {0: np.arange(5.), 1: np.arange(3, 9.), 2: np.arange(8, 12.), 3: np.arange(50, 60.)}
    assert cut_off(t, 0) == [3]                          # 2 is tied through 1
    assert cut_off({1: t[1], 3: t[3]}, 0) == []          # no reference camera: not this check's business


def test_too_few_links_are_reported():
    from types import SimpleNamespace as NS
    pipe = pc.CalibrationPipeline(None, pc.PipelineConfig(optimize_time_offset=False, reference_camera=0))
    pipe._own_instants = True
    ts = {0: {0., 1., 2., 3., 4., 5.}, 1: {0., 1., 2., 3., 4., 9.}, 2: {9., 10., 11.}}
    assert pipe._unlinked(NS(factor_frames=ts, reference_camera=0)) == {2: 1}
    assert joint_solve_report(NS(reprojection_errors=[]), {}, {2: 1})["cameras"] == [2]


def test_link_parents_takes_the_strongest_chain():
    t = {0: np.arange(0, 100.), 1: np.arange(50, 150.), 2: np.r_[99., np.arange(120, 160.)]}
    assert link_parents(t, 0, 0.008) == {1: 0, 2: 1}     # camera 2 shares 1 instant with 0, 30 with 1


def test_streams_synced():
    t = np.arange(200) / 30
    assert streams_synced(t[::3], t[::2], 1 / 30)
    assert not streams_synced(t, t + 0.012, 1 / 30)
    assert not streams_synced(t[:50], t[46:], 1 / 30)    # four shared instants prove nothing


def test_selection_keeps_the_frames_that_link_a_starved_camera():
    t = {0: np.arange(0, 40), 1: np.arange(20, 80), 2: np.arange(50, 90)}
    frames = {c: [FrameObservations(c, 0.2 * k, []) for k in ks] for c, ks in t.items()}
    sel = co_observed_selection(frames, {c: list(range(len(f))) for c, f in frames.items()}, 0,
                                {c: 0.2 for c in frames}, min_keep_frac=0.3)
    kept = {round(frames[1][i].timestamp / 0.2) for i in sel[1]}
    assert kept == set(range(20, 40)) | set(range(50, 80))


@pytest.mark.parametrize("joint, single, failed", [(100.0, 0.3, True), (0.5, 0.05, False), (4.0, 2.0, False)])
def test_joint_solve_report(joint, single, failed):
    from types import SimpleNamespace as NS
    res = lambda m: NS(reprojection_errors=[NS(camera_id=1, median=m)])          # noqa: E731
    report = joint_solve_report(res(joint), {1: res(single)}, {})
    assert bool(report) == failed and (not failed or report["cameras"] == [1])
