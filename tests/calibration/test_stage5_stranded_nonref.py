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
"""Stage 5 must not keep non-ref frames whose ref frame it removed.

Regression (D3 metal headset, cam_only_pair12_kb4, 2026-11-19): 25 of 64 cam1
(ref) frames were blanked before Stage 5 as "diverged", which stranded 21 of
39 cam2 frames. The stage5_gate pairing step read "more than half unpaired"
as an unsynchronized rig and kept them ("rig not synchronized? keeping
them"), so the rebuild interpolated their board pose across 6.6-8 s gaps:
LM stuck at 2.17e6, cam2 median 0.25 -> 64.9 px, pass 2 reverted. The rig is
synchronized (paired at Stage 4 entry), so the stranded frames must go.
"""
import cv2
import numpy as np
import pytest

import mvis.calibration.outlier_rejection as orj
import mvis.calibration.pipeline_cam as pc
from mvis.core.types import (CalibrationResult, CameraParams, FrameObservations,
                             Observation, ReprojectionErrorStats)
from mvis.detection.chessboard import Chessboard

IMG = (640, 480)
K = {0: np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.]]),
     1: np.array([[480, 0, 310], [0, 480, 235], [0, 0, 1.]])}
D = {0: np.array([-0.05, 0.005, 0.001, -0.001, 0.0]),
     1: np.array([-0.08, 0.01, 0.0, 0.0, 0.0])}
T_10 = np.eye(4)
T_10[0, 3] = 0.1                                  # cam1 10 cm right of cam0
N, PERIOD = 30, 0.1
BLOCK = set(range(8, 26))                          # 18/30 ref frames removed


def _rig(board, seed=3):
    """Synchronized stereo: same stamps, every corner seen by both cameras."""
    rng = np.random.RandomState(seed)
    P = board.all_points_3d().astype(np.float64)
    flip = np.diag([1.0, -1.0, -1.0])           # board +z faces the camera
    frames = {0: [], 1: []}
    while len(frames[0]) < N:
        T0 = np.eye(4)
        T0[:3, :3] = cv2.Rodrigues(rng.uniform(-0.4, 0.4, 3))[0] @ flip
        T0[:3, 3] = [rng.uniform(-0.1, 0.0), rng.uniform(0.0, 0.1),
                     rng.uniform(0.45, 0.8)]
        uv = {}
        for c, T in ((0, T0), (1, T_10 @ T0)):
            uv[c] = cv2.projectPoints(P, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3],
                                      K[c], D[c])[0].reshape(-1, 2)
        if not all(np.all((p > 20) & (p < np.array(IMG) - 20)) for p in uv.values()):
            continue
        t = PERIOD * len(frames[0])
        for c in (0, 1):
            px = uv[c] + rng.randn(*uv[c].shape) * 0.2
            frames[c].append(FrameObservations(
                c, t, [Observation(j, px[j], timestamp=t) for j in range(len(P))],
                image_size=IMG))
    return frames


def _run(monkeypatch, removed_ref_idx):
    """Run the camera-only pipeline; Stage 5's outlier filter additionally
    removes the ref frames at ``removed_ref_idx`` (as the diverged-pose blank
    or the frame-median rejection does), keeping their co-frames."""
    board = Chessboard(rows=7, cols=5, square_size=0.03)
    frames = _rig(board)
    gone = {round(PERIOD * k, 6) for k in removed_ref_idx}
    real = orj.filter_outliers

    def filter_outliers(all_frames, *a, **kw):
        kept, stats = real(all_frames, *a, **kw)
        kept = dict(kept)
        kept[0] = [f for f in kept[0] if round(f.timestamp, 6) not in gone]
        return kept, stats

    monkeypatch.setattr(orj, "filter_outliers", filter_outliers)
    calls = []
    real_s4 = pc.CalibrationPipeline._stage4_joint_optimize

    def s4(self, fr, image_sizes, active, ref_cam, state, **kw):
        calls.append(({c: list(v) for c, v in fr.items()},
                      {c: list(v) for c, v in state.board_poses.items()}))
        return real_s4(self, fr, image_sizes, active, ref_cam, state, **kw)

    monkeypatch.setattr(pc.CalibrationPipeline, "_stage4_joint_optimize", s4)
    cfg = pc.PipelineConfig(
        optimize_time_offset=False, reference_camera=0,
        rerun_after_outlier_rejection=True,
        distortion_models={0: "radtan", 1: "radtan"},
        max_iterations=20, max_iterations_single=20, corner_subsample="all",
        verbose=False)
    pipe = pc.CalibrationPipeline(board, cfg)
    result = pipe.run(frames, {0: IMG, 1: IMG})
    return pipe, result, calls


def test_stage5_drops_nonref_frames_whose_ref_was_removed(monkeypatch):
    pipe, result, calls = _run(monkeypatch, BLOCK)
    assert result is not None and len(calls) == 2
    s5_frames, s5_poses = calls[1]
    ref_ts = {round(f.timestamp, 6) for f in s5_frames[0]}
    assert ref_ts and not ref_ts & {round(PERIOD * k, 6) for k in BLOCK}
    # every cam1 frame in the rebuild has its same-instant ref pose node
    assert {round(f.timestamp, 6) for f in s5_frames[1]} == ref_ts
    # pass 2 is sane, so it is kept rather than reverted
    assert result is not pipe.first_pass_result
    for e in result.reprojection_errors:
        assert e.median < 1.0 and e.p95 < 2.0, e
    # warm start: Stage 4's poses are the ref camera's (T_board_ref); cam1
    # keeps its own PnP pose instead of being handed the ref camera's
    ref_pose = {round(f.timestamp, 6): p for f, p in zip(s5_frames[0], s5_poses[0])}
    for f, p in zip(s5_frames[1], s5_poses[1]):
        assert not np.allclose(p.matrix(), ref_pose[round(f.timestamp, 6)].matrix())


def test_stage5_without_any_ref_frame_keeps_pass1(monkeypatch):
    pipe, result, calls = _run(monkeypatch, range(N))
    assert len(calls) == 1                        # no rebuild was attempted
    assert result is pipe.first_pass_result


# ---- _drop_unpaired_nonref: the sync verdict is taken at stage4_entry ----

def _pipe():
    cfg = pc.PipelineConfig(optimize_time_offset=False, reference_camera=2)
    return pc.CalibrationPipeline(board=None, config=cfg)


def _frames(ref_idx, other_idx, dt=0.0):
    mk = lambda c, t: FrameObservations(c, t, [], image_size=IMG)
    ref = [mk(2, 0.2 * k) for k in ref_idx]
    other = [mk(3, 0.2 * k + dt) for k in other_idx]
    return {2: ref, 3: other}, {2: [object() for _ in ref],
                                3: [object() for _ in other]}


def test_stranded_majority_is_dropped_after_a_paired_stage4_entry():
    p = _pipe()
    p._drop_unpaired_nonref(*_frames(range(20), range(20)), 2, "stage4_entry")
    fr, poses = _frames(range(8), range(20))      # 12/20 lost their ref
    f2, p2 = p._drop_unpaired_nonref(fr, poses, 2, "stage5_gate")
    assert [f.timestamp for f in f2[3]] == [f.timestamp for f in fr[2]]
    assert len(p2[3]) == 8


def test_unsynchronized_rig_keeps_its_frames_at_every_stage(caplog):
    p = _pipe()
    fr, poses = _frames(range(20), range(20), dt=0.1)   # half a period off
    f2, _ = p._drop_unpaired_nonref(fr, poses, 2, "stage4_entry")
    assert len(f2[3]) == 20 and "not synchronized" in caplog.text
    fr, poses = _frames(range(8), range(20), dt=0.1)
    f2, p2 = p._drop_unpaired_nonref(fr, poses, 2, "stage5_gate")
    assert f2 is fr and p2 is poses


def test_without_a_stage4_verdict_the_half_rule_applies():
    fr, poses = _frames(range(8), range(20))
    f2, _ = _pipe()._drop_unpaired_nonref(fr, poses, 2, "stage5_gate")
    assert len(f2[3]) == 20


# ---- pass-2 guard ----

def _res(n_obs):
    cams = [CameraParams(c, np.array([500.0, 500.0, 320.0, 240.0]),
                         np.zeros(4), "radtan", IMG) for c in (0, 1)]
    errs = [ReprojectionErrorStats(c, 0.3, 0.2, 0.2, p95=0.5,
                                   num_observations=n)
            for c, n in zip((0, 1), n_obs) if n is not None]
    return CalibrationResult(cameras=cams, reprojection_errors=errs,
                             reference_camera=0)


@pytest.mark.parametrize("n_obs2", [(900, None), (900, 0)])
def test_pass2_that_lost_a_camera_is_pathological(n_obs2):
    assert pc._pass2_is_pathological(_res((1000, 800)), _res(n_obs2))
    assert not pc._pass2_is_pathological(_res((1000, 800)), _res((900, 700)))
