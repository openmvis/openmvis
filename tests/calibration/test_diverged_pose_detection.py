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
"""Tests for diverged board pose detection after GTSAM optimization.

A pose is judged on the corners its frame saw (range from the camera, the model's
valid projection, reprojection error), never on the board origin's camera-frame z:
a fisheye past 90 deg sees valid poses with the origin behind the camera's z = 0 plane.
"""

import math

import numpy as np
import gtsam
import pytest

from mvis.calibration.pipeline_cam import (
    _detect_diverged_poses_from_state, _diverged_pose_flags)
from mvis.camera.camera_model import build_camera_model
from mvis.core.types import CalibrationResult, CameraParams, FrameObservations, Observation

_IMG = (640, 480)
# A D3-headset OV7251 kb4 fit (~195 deg FOV, first fold at ~97 deg).
_KB4 = np.array([237.93, 238.10, 313.92, 237.08, 0.03857, -0.04643, 0.01768, -0.003795])
_PINHOLE = np.array([500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0])


class _GridBoard:
    """A 30 x 30 point grid, 30 mm pitch, point (i, j) at pitch * (j, i, 0)."""

    def __init__(self, n=30, pitch=0.03):
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self._pts = np.column_stack([jj.ravel() * pitch, ii.ravel() * pitch, np.zeros(n * n)])

    def all_points_3d(self):
        return self._pts.copy()


_BOARD = _GridBoard()


def _rot(axis, deg):
    return gtsam.Rot3.Rodrigues(*(np.asarray(axis, float) * math.radians(deg))).matrix()


def _T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _frame(cam, T_cam_board, seed=0, sigma=0.1, t=0.0):
    """The corners `cam` sees from T_cam_board (valid projection, inside the image),
    with pixel noise."""
    rng = np.random.RandomState(seed)
    P = _BOARD.all_points_3d() @ T_cam_board[:3, :3].T + T_cam_board[:3, 3]
    obs = []
    for pid, p in enumerate(P):
        uv = np.asarray(cam.project(p), float)
        if np.isfinite(uv).all() and 2 <= uv[0] < _IMG[0] - 2 and 2 <= uv[1] < _IMG[1] - 2:
            obs.append(Observation(point_id=pid, pixel=uv + rng.standard_normal(2) * sigma))
    return FrameObservations(camera_id=0, timestamp=t, observations=obs, image_size=_IMG)


def _side_pose(az_deg, x=0.25):
    """T_cam_board of a board beside a fisheye, facing it from x = 0.25 m and spanning
    camera z in [-0.2, 0.67] m, turned az_deg about the optical axis (37 deg aims it at
    an image corner). Its origin is BEHIND the camera's z = 0 plane."""
    R0 = np.column_stack([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).astype(float)
    T = _T(R0, [x, -0.435, -0.2])
    return _T(_rot([0, 0, 1], az_deg), [0, 0, 0]) @ T


def _frontal_pose(z=0.6):
    """T_cam_board of a board centred on the optical axis at depth z, facing the camera."""
    R = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).astype(float)
    return _T(R, [-0.435, 0.435, z])


def _track(cam, poses_cam_board):
    """(poses as T_board_cam Pose3, frames) for the views `poses_cam_board`."""
    frames = [_frame(cam, T, seed=k, t=float(k)) for k, T in enumerate(poses_cam_board)]
    return [gtsam.Pose3(np.linalg.inv(T)) for T in poses_cam_board], frames


class TestFisheyePastNinety:
    """kb4: valid poses whose board origin is behind the camera's z plane."""

    def setup_method(self):
        self.cam = build_camera_model("kb4", _KB4)
        good = [_side_pose(a) for a in (37, 143, -37, -143)] + [_frontal_pose(0.4),
                                                               _frontal_pose(0.7)]
        self.poses, self.frames = _track(self.cam, good)

    def test_origin_behind_z_plane_not_flagged(self):
        T_cam_board = _side_pose(37)
        assert T_cam_board[2, 3] < 0                  # the old z test flagged this
        frame = self.frames[0]
        assert len(frame.observations) > 50
        P = _BOARD.all_points_3d()[frame.point_ids] @ T_cam_board[:3, :3].T + T_cam_board[:3, 3]
        theta = np.degrees(np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2]))
        assert theta.max() > 90                       # corners seen past 90 deg
        assert _detect_diverged_poses_from_state(
            self.poses, self.frames, _BOARD, self.cam) == set()

    def test_identity_flagged(self):
        poses = self.poses + [gtsam.Pose3()]
        frames = self.frames + [self.frames[0]]
        assert _detect_diverged_poses_from_state(poses, frames, _BOARD, self.cam) == {6}

    def test_pushed_far_flagged(self):
        """The board pushed to 30 m along the axis: every corner out of range."""
        T = _frontal_pose(30.0)
        poses = self.poses + [gtsam.Pose3(np.linalg.inv(T))]
        frames = self.frames + [self.frames[4]]
        assert _detect_diverged_poses_from_state(poses, frames, _BOARD, self.cam) == {6}

    def test_behind_camera_flagged(self):
        """The same view turned 180 deg about the camera's y axis: the observed corners
        land past the kb4 fold."""
        T = _T(_rot([0, 1, 0], 180), [0, 0, 0]) @ _side_pose(37)
        poses = self.poses + [gtsam.Pose3(np.linalg.inv(T))]
        frames = self.frames + [self.frames[0]]
        assert _detect_diverged_poses_from_state(poses, frames, _BOARD, self.cam) == {6}

    def test_flipped_board_flagged(self):
        """The board flipped about its own centre line: every corner still projects, but
        far from where it was seen."""
        flip = _T(_rot([1, 0, 0], 180), [0, 0.87, 0])
        T = _frontal_pose(0.4) @ flip
        poses = self.poses + [gtsam.Pose3(np.linalg.inv(T))]
        frames = self.frames + [self.frames[4]]
        assert _detect_diverged_poses_from_state(poses, frames, _BOARD, self.cam) == {6}

    def test_final_cleanup_keeps_past_ninety_poses(self):
        """_diverged_pose_flags (final cleanup) applies the same rule on the ref frames."""
        result = CalibrationResult(
            cameras=[CameraParams(0, _KB4[:4], _KB4[4:], "kb4", _IMG)],
            reference_camera=0,
            board_poses=[p.matrix() for p in self.poses] + [np.eye(4)],
            board_pose_times=[f.timestamp for f in self.frames] + [99.0])
        flagged = _diverged_pose_flags(result, {0: self.frames}, _BOARD)
        assert flagged == [False] * 6 + [True]


class TestPinhole:
    """Pinhole: the projection test is the old z > 0 one, per observed corner."""

    def setup_method(self):
        self.cam = build_camera_model("radtan", _PINHOLE)
        self.good = [_frontal_pose(z) for z in (0.5, 0.8, 1.0, 1.5, 2.0)]
        self.poses, self.frames = _track(self.cam, self.good)

    def test_normal_poses_not_flagged(self):
        assert _detect_diverged_poses_from_state(
            self.poses, self.frames, _BOARD, self.cam) == set()

    def test_behind_camera_flagged(self):
        """The view turned 180 deg about the camera's x axis: the board behind it."""
        T = _T(_rot([1, 0, 0], 180), [0, 0, 0]) @ _frontal_pose(1.0)
        poses = self.poses + [gtsam.Pose3(np.linalg.inv(T))]
        frames = self.frames + [self.frames[2]]
        assert _detect_diverged_poses_from_state(poses, frames, _BOARD, self.cam) == {5}

    def test_multiple_diverged(self):
        poses = list(self.poses)
        poses[1] = gtsam.Pose3()                                       # identity
        poses[3] = gtsam.Pose3(np.linalg.inv(_frontal_pose(100.0)))    # too far
        assert _detect_diverged_poses_from_state(
            poses, self.frames, _BOARD, self.cam) == {1, 3}

    def test_custom_range(self):
        """`rng` bounds the range of every observed corner."""
        assert _detect_diverged_poses_from_state(
            self.poses, self.frames, _BOARD, self.cam, rng=(0.05, 1.2)) == {3, 4}

    def test_none_poses_skipped(self):
        poses = [self.poses[0], None, self.poses[2]]
        assert _detect_diverged_poses_from_state(poses, self.frames[:3], _BOARD, self.cam) == set()


class TestPoseOnly:
    """Without frames only the pose itself is judged: identity, non-finite, infinity."""

    def test_identity_and_infinity_flagged(self):
        far = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(0, 0, 1e10))
        poses = [gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(0, 0, -1.0)), gtsam.Pose3(), far]
        assert _detect_diverged_poses_from_state(poses) == {1, 2}

    def test_board_origin_behind_not_flagged(self):
        """No camera-frame z test: the origin behind the camera says nothing on its own."""
        poses = [gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(0, 0, 0.5))]
        assert _detect_diverged_poses_from_state(poses) == set()

    def test_empty_and_all_none(self):
        assert _detect_diverged_poses_from_state([]) == set()
        assert _detect_diverged_poses_from_state([None, None, None]) == set()


@pytest.mark.parametrize("model,cal", [("kb4", _KB4), ("radtan", _PINHOLE)])
def test_frames_without_observations_judged_on_pose(model, cal):
    """A frame with no corners (e.g. blanked before Stage 5) is not flagged for that."""
    cam = build_camera_model(model, cal)
    T = gtsam.Pose3(np.linalg.inv(_frontal_pose(1.0)))
    empty = FrameObservations(camera_id=0, timestamp=0.0, observations=[], image_size=_IMG)
    assert _detect_diverged_poses_from_state([T], [empty], _BOARD, cam) == set()


class TestReviewFollowUps:
    """The kb fold margin, the pinhole fallback without a camera model, the
    pose -> ref-frame map."""

    def _wide_frame(self, cam, lo=80.0, hi=92.0):
        """The 37 deg side view keeping only its corners seen lo..hi deg off-axis."""
        T = _side_pose(37)
        f = _frame(cam, T)
        P = _BOARD.all_points_3d()[f.point_ids] @ T[:3, :3].T + T[:3, 3]
        th = np.degrees(np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2]))
        keep = (th >= lo) & (th <= hi)
        obs = [o for o, k in zip(f.observations, keep) if k]
        return T, FrameObservations(camera_id=0, timestamp=0.0, observations=obs,
                                    image_size=_IMG)

    def test_corners_just_past_an_early_fold_do_not_flag(self, monkeypatch):
        """A fit folding at ~83 deg (an intermediate Stage-2 fit can) leaves the frame's
        80-92 deg corners unprojectable; within the margin that is the fit's limit, not
        a diverged pose. With no margin the same frame would be flagged."""
        import mvis.calibration.pipeline_cam as pc
        true_cam = build_camera_model("kb4", _KB4)
        early = build_camera_model("kb4", np.r_[_KB4[:7], -0.008])
        T, frame = self._wide_frame(true_cam)
        assert len(frame.observations) >= 15
        pose = [gtsam.Pose3(np.linalg.inv(T))]
        assert _detect_diverged_poses_from_state(pose, [frame], _BOARD, early) == set()
        monkeypatch.setattr(pc, "_DIVERGED_FOLD_MARGIN", 0.0)
        assert _detect_diverged_poses_from_state(pose, [frame], _BOARD, early) == {0}

    def test_pinhole_without_a_model_keeps_the_behind_camera_test(self):
        cam = build_camera_model("radtan", _PINHOLE)
        poses, frames = _track(cam, [_frontal_pose(1.0)])
        behind = gtsam.Pose3(np.linalg.inv(_T(_rot([1, 0, 0], 180), [0, 0, 0])
                                          @ _frontal_pose(1.0)))
        args = ([poses[0], behind], frames * 2, _BOARD, None)
        assert _detect_diverged_poses_from_state(*args, pinhole=True) == {1}
        assert _detect_diverged_poses_from_state(*args) == set()   # wide-FOV: no z test

    def test_unbuildable_model_warns(self, caplog):
        from mvis.calibration.pipeline_cam import _camera_model_or_none
        with caplog.at_level("WARNING"):
            assert _camera_model_or_none("radtan", _PINHOLE[:4], [0.1, 0.01, 0, 0, 0.001]) is None
        assert "no radtan camera model" in caplog.text
        # kb4 in its zero-padded storage form still builds
        assert _camera_model_or_none("kb4", _KB4[:4], np.r_[_KB4[4:], 0, 0, 0, 0]) is not None

    def test_ref_frames_by_pose_maps_by_stamp_and_warns_on_a_miss(self, caplog):
        from mvis.calibration.pipeline_cam import _ref_frames_by_pose
        cam = build_camera_model("kb4", _KB4)
        poses, frames = _track(cam, [_frontal_pose(0.5), _frontal_pose(0.7)])
        result = CalibrationResult(
            cameras=[CameraParams(0, _KB4[:4], _KB4[4:], "kb4", _IMG)], reference_camera=0,
            board_poses=[p.matrix() for p in poses] + [np.eye(4)],
            board_pose_times=[1.0, 0.0])                    # shorter than board_poses
        with caplog.at_level("WARNING"):
            got = _ref_frames_by_pose(result, {0: frames})
        assert got[0] is frames[1] and got[1] is frames[0] and got[2] is None
        assert "1 board poses have no ref frame" in caplog.text
