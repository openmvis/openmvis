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
"""double_sphere / omni_radtan started from a kb4 fit (omni_schedule.solve_phased).

Before, double_sphere started on the xi < 0 side only and omni_radtan kept the xi of a lens
without k1, k2: on a 240 deg f-theta lens both missed the true curve by 2 px or more.
"""
import dataclasses
import logging
from types import SimpleNamespace

import gtsam
import numpy as np
import pytest

from mvis.calibration import omni_schedule
from mvis.calibration.initializer import Initializer
from mvis.calibration.optimizer import Optimizer, OptimizerOptions
from mvis.core.camera_models import OMNI_XI_RANGE
from mvis.core.types import FrameObservations, Observation
from mvis.detection.chessboard import Chessboard

SIZE = (1280, 720)
HALF_FOV = np.radians(120.0)
F = SIZE[0] / 2 / HALF_FOV
BOARD = Chessboard(5, 6, 0.06)


def _frames(n=24, k1=0.0, dist=(0.3, 0.6), seed=0, sigma=0.1):
    """Views of BOARD over the whole field of a 240 deg lens, radius F x angle x (1 + k1 angle^2)
    (f-theta at k1 = 0), `dist` m away, and the true T_board_cam of each."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(BOARD.all_points_3d(), float)
    frames, poses = [], []
    while len(frames) < n:
        th, ph = HALF_FOV * rng.uniform(0, 1), rng.uniform(-np.pi, np.pi)
        ray = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        z = -ray
        x = np.cross([0.3, 1.0, 0.2], z)
        x /= np.linalg.norm(x)
        R = gtsam.Rot3(np.column_stack([x, np.cross(z, x), z])).compose(
            gtsam.Rot3.Rodrigues(*rng.uniform(-0.5, 0.5, 3))).matrix()
        t = ray * rng.uniform(*dist) - R @ pts.mean(0)
        P = pts @ R.T + t
        rho, ang = np.hypot(P[:, 0], P[:, 1]), np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2])
        uv = (F * ang * (1 + k1 * ang ** 2) / rho)[:, None] * P[:, :2] + [(SIZE[0] - 1) / 2, (SIZE[1] - 1) / 2]
        ok = (ang < HALF_FOV) & (uv > 2).all(1) & (uv < np.array(SIZE) - 3).all(1)
        if ok.sum() < 20:
            continue
        uv += rng.normal(0, sigma, uv.shape)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        poses.append(gtsam.Pose3(np.linalg.inv(T)))
        frames.append(FrameObservations(
            camera_id=0, timestamp=0.2 * len(frames), image_size=SIZE,
            observations=[Observation(point_id=int(i), pixel=uv[i]) for i in np.flatnonzero(ok)]))
    return frames, poses


def _solve(model, frames, poses=None, **kw):
    init = Initializer(BOARD)
    K, d = init.init_intrinsics_opencv(frames, SIZE, model)
    return omni_schedule.solve_phased(
        Optimizer(BOARD, OptimizerOptions(max_iterations=50)), frames, K, d,
        init.init_board_poses(frames, K, d, model) if poses is None else poses, model, SIZE, 0, **kw)


def _curve_error(cam):
    """RMS px between the lens curve of a fit and F x angle, 2 to 118 deg."""
    from mvis.camera.camera_model import build_camera_model
    from mvis.core.camera_models import n_dist
    lens = build_camera_model(cam.distortion_model, np.r_[
        cam.intrinsics, cam.distortion[:n_dist(cam.distortion_model)]])
    t = np.radians(np.arange(2, 119, 4))
    u = [lens.project(np.array([np.sin(a), 0.0, np.cos(a)]))[0] - cam.cx for a in t]
    return float(np.sqrt(np.mean((np.array(u) - F * t) ** 2)))


def _spy(monkeypatch):
    """(model, distortion frozen) of every single-camera solve."""
    calls, real = [], Optimizer.solve_single_camera

    def spy(self, frames, K, d, poses, model, *a, **k):
        calls.append((model, k.get("frozen_distortion", False)))
        return real(self, frames, K, d, poses, model, *a, **k)
    monkeypatch.setattr(Optimizer, "solve_single_camera", spy)
    return calls


def test_double_sphere_240_deg_lands_on_the_good_side(caplog):
    with caplog.at_level(logging.INFO, logger="mvis.calibration.omni_schedule"):
        cam = _solve("double_sphere", _frames()[0]).cameras[0]
    assert cam.distortion[0] > 0.5
    assert _curve_error(cam) < 0.2
    assert "curve misfit" in caplog.text and "px from xi > 0)" in caplog.text


def test_omni_radtan_240_deg_recovers_the_curve():
    assert _curve_error(_solve("omni_radtan", _frames()[0]).cameras[0]) < 0.5


def _radius(model, dist, theta, f=800.0):
    """Lens curve (px) at `theta` of a lens with focal length `f`."""
    from mvis.camera.camera_model import build_camera_model
    lens = build_camera_model(model, np.r_[f, f, 0, 0, dist])
    return np.array([lens.project(np.array([np.sin(a), 0.0, np.cos(a)]))[0] for a in theta])


@pytest.mark.parametrize("model,dist", [
    ("omni_radtan", [1.5, -0.3, 0.2, 0, 0]), ("omni_radtan", [2.2, -0.1, -0.8, 0, 0]),
    ("double_sphere", [-0.2, 0.6]), ("double_sphere", [0.75, 0.72])])
def test_curve_conversion_gives_the_lens_back(model, dist):
    theta = np.radians(np.linspace(1, 100, 200))
    convert = (omni_schedule._omni_from_curve if model == "omni_radtan"
               else omni_schedule._ds_from_curve)
    f, got, misfit, _ = convert(theta, _radius(model, dist, theta))
    assert misfit < 0.01 and abs(f - 800) < 4
    assert np.allclose(got[:len(dist)], dist, atol=0.01)


def test_curve_conversion_settles_ties():
    """omni_radtan seen near the axis only: xi goes to the usual value. double_sphere: the xi > 0
    side of a 200 deg f-theta lens is 0.3 px better and is taken; a lens both sides fit stays on
    the xi < 0 side."""
    near = np.radians(np.linspace(1, 15, 200))
    _, d, misfit, _ = omni_schedule._omni_from_curve(
        near, _radius("omni_radtan", [1.0, 0, 0, 0, 0], near))
    assert abs(d[0] - 1.8) < 0.03 and misfit < 0.01
    for half, side in ((100, 1), (60, -1)):
        theta = np.radians(np.linspace(1, half, 200))
        assert side * omni_schedule._ds_from_curve(theta, 640 / theta[-1] * theta)[1][0] > 0.1


def _start(monkeypatch, model, kb4_dist, deg):
    """(K, dist) the last solve starts from, for a lens `kb4_dist` with corners at `deg` degrees."""
    from mvis.camera.camera_model import build_camera_model
    K, got = np.array([270.0, 270, 320, 240]), []
    lens = build_camera_model("kb4", np.r_[K, kb4_dist])
    px = np.array([lens.project(np.array([np.sin(a), 0.0, np.cos(a)])) for a in np.radians(deg)])
    monkeypatch.setattr(omni_schedule, "_fit_kb4", lambda *a: (K.copy(), np.array(kb4_dist), [True], 0.1))

    monkeypatch.setattr(Initializer, "init_board_poses", lambda *a, **k: [None])

    class Last:
        board = BOARD

        def solve_single_camera(self, frames, K, dist, *a, **k):
            got.append((K, dist))
            raise StopIteration
    with pytest.raises(StopIteration):
        omni_schedule._kb4_first(Last(), [SimpleNamespace(pixels=px)], K, np.zeros(5), [True],
                                 model, (640, 480), 0)
    return got[0]


# Two headset lenses (Samsung Odyssey+, HP Reverb G2), barrel near the axis and not at the edge.
# Nearly all corners are within 58 deg and three lie further out, as in the Monado recordings.
ODYSSEY, REVERB = [0.066, -0.012, 0.195, -0.116], [0.082, -0.045, 0.237, -0.134]


@pytest.mark.parametrize("dist,widest", [(ODYSSEY, 68.0), (REVERB, 61.0)])
def test_double_sphere_start_follows_the_corners(dist, widest, monkeypatch):
    """With every angle counted alike, the three outer corners put the start at xi = 0 (Odyssey+).
    A fit free to cross xi = 0 slides to the worse solution at +0.4 (Reverb). The solution of
    the corners is at xi = -0.44."""
    deg = np.r_[np.linspace(1, 58, 600), np.linspace(58, widest, 3)]
    _, d = _start(monkeypatch, "double_sphere", dist, deg)
    assert d[0] == pytest.approx(-0.44, abs=0.05)


def test_omni_radtan_start_stays_inside_the_xi_search(monkeypatch):
    """omni_radtan compares the curve evenly over the angles: by corner count its start lands on
    the top of the xi search (4.98), and the last solve then passes xi = 5 and is rejected."""
    deg = np.r_[np.linspace(1, 58, 600), np.linspace(58, 68, 3)]
    xi = _start(monkeypatch, "omni_radtan", ODYSSEY, deg)[1][0]
    assert xi < OMNI_XI_RANGE[1] - 0.5


@pytest.mark.parametrize("gain,side", [(0.03, "pos"), (0.02, "neg")])
def test_double_sphere_side_margin(gain, side, monkeypatch):
    """xi > 0 is taken when its curve misfit is lower by more than 0.025 px (0.05 lost a good
    headset start)."""
    import scipy.optimize
    fits = iter([0.10, 0.10 - gain])            # misfit from xi < 0, then from xi > 0
    monkeypatch.setattr(scipy.optimize, "least_squares", lambda fun, x0, **k: SimpleNamespace(
        fun=np.full(4, next(fits)), x=np.array(x0, float)))
    theta = np.radians(np.linspace(1, 100, 12))
    xi = omni_schedule._ds_from_curve(theta, 300 * theta)[1][0]
    assert (xi > 0) == (side == "pos")


def test_user_start_seeds_the_kb4_start(monkeypatch):
    """Stage 2 of the pipeline: kb4 first also when the config gives initial_intrinsics; they seed
    the board poses (one test lens: 1.41 px from the config start in two phases, 0.11 via kb4)."""
    from mvis.calibration.pipeline_cam import CalibrationPipeline, PipelineConfig
    frames = _frames(12)[0]
    calls = _spy(monkeypatch)
    K = [300.0, 300.0, 639.5, 359.5]
    for start, dist in ((None, None), (K, [9.0, 0.55]), (K, [-0.1, 0.55])):
        cam = SimpleNamespace(camera_id=0, initial_intrinsics=start, initial_distortion=dist)
        CalibrationPipeline(BOARD, PipelineConfig(
            max_iterations=5, max_iterations_single=5, distortion_models={0: "double_sphere"},
            camera_configs=[cam], verbose=False)).run({0: frames}, {0: SIZE})
        assert calls[0] == ("kb4", False) and ("double_sphere", True) not in calls
        calls.clear()


@pytest.mark.parametrize("final_rms,fy_scale,two_phases",
                         [(0.3, 1.0, False), (5.0, 1.0, True), (0.3, 1.04, False), (0.3, 1.8, True)])
def test_a_fit_far_worse_than_kb4_also_runs_the_two_phases(final_rms, fy_scale, two_phases,
                                                           monkeypatch, caplog):
    """A wrong kb4 step can send the last solve far off (a 200 deg edge-only case: 3.5 -> 327 px
    curve error, fx 256 against fy 457, and kb4 itself as bad, so the RMS looks fine next to it).
    Over 3 x kb4's RMS and 0.5 px above it, or fx and fy over 5 % apart, the two phases run too;
    the lower RMS is kept."""
    frames, poses = _frames(10)
    calls, real = [], Optimizer.solve_single_camera

    def spoil(self, frames, K, d, poses, dm, *a, **k):
        r = real(self, frames, K, d, poses, dm, *a, **k)
        frozen = k.get("frozen_distortion", False)
        if dm != "kb4" and not frozen and not any(c[0] != "kb4" for c in calls):
            r.overall_rms = final_rms    # the first all-free solve: the one started from kb4
            r.cameras[0].intrinsics[1] = r.cameras[0].intrinsics[0] * fy_scale
        calls.append((dm, frozen))
        return r
    monkeypatch.setattr(Optimizer, "solve_single_camera", spoil)
    r = _solve("double_sphere", frames, poses)
    assert (("double_sphere", True) in calls) == two_phases
    assert r.overall_rms < 1.0
    assert ("trying the two-phase solve too" in caplog.text) == two_phases


@pytest.mark.parametrize("model", ["double_sphere", "omni_radtan"])
def test_a_failure_falls_back_to_the_two_phases(model, monkeypatch, caplog):
    """And kb4 starts with the slope f / (1 + xi) an omni_radtan start has on the axis."""
    frames, poses = _frames(10)
    calls, starts, real = [], [], Optimizer.solve_single_camera

    def fail_kb4(self, frames, K, d, poses, dm, *a, **k):
        calls.append((dm, k.get("frozen_distortion", False)))
        starts.append((K[0], d[0]))
        if dm == "kb4":
            raise RuntimeError("no kb4 today")
        return real(self, frames, K, d, poses, dm, *a, **k)
    monkeypatch.setattr(Optimizer, "solve_single_camera", fail_kb4)
    r = _solve(model, frames, poses)
    assert calls == [("kb4", False), (model, True), (model, False)]
    assert r.cameras[0].distortion_model == model
    (f4, _), (f, xi) = starts[:2]
    assert f4 == pytest.approx(f / (1 + xi) if model == "omni_radtan" else f)
    assert "no kb4 today" in caplog.text and "two-phase" in caplog.text


@pytest.mark.parametrize("bad", [
    dict(distortion=np.array([7.9, 7.9, 499.0, 0, 0])), dict(distortion=np.full(5, np.nan)),
    dict(intrinsics=np.array([-400.0, 400, 640, 360]))])
def test_an_unusable_fit_falls_back_to_the_two_phases(bad, monkeypatch, caplog):
    calls, real = [], Optimizer.solve_single_camera

    def spoil(self, frames, K, d, poses, dm, *a, **k):
        r = real(self, frames, K, d, poses, dm, *a, **k)
        calls.append((dm, k.get("frozen_distortion", False)))
        if [c[0] for c in calls].count("omni_radtan") == 1 and dm == "omni_radtan":   # the one started from kb4
            r.cameras[0] = dataclasses.replace(r.cameras[0], **bad)
        return r
    monkeypatch.setattr(Optimizer, "solve_single_camera", spoil)
    _solve("omni_radtan", *_frames(10))
    assert calls[0] == ("kb4", False) and [c for c in calls if c[0] != "kb4"] == [
        ("omni_radtan", False), ("omni_radtan", True), ("omni_radtan", False)]
    assert "unusable fit" in caplog.text


def test_too_few_frames_run_the_two_phases(monkeypatch):
    calls = _spy(monkeypatch)
    _solve("double_sphere", *_frames(omni_schedule.MIN_FRAMES - 1))
    assert calls == [("double_sphere", True), ("double_sphere", False)]
    calls.clear()
    _solve("double_sphere", *_frames(omni_schedule.MIN_FRAMES))
    assert calls[0] == ("kb4", False)


def _flip(pose):
    """The other planar solution of a small, far board: its tilt mirrored about the ray to it."""
    T = pose.inverse()
    R, mid = T.rotation().matrix(), np.asarray(BOARD.all_points_3d(), float).mean(0)
    c = R @ mid + T.translation()
    R = (gtsam.Rot3.Rodrigues(*(np.pi * c / np.linalg.norm(c))).matrix() @ R
         @ np.diag([-1.0, -1.0, 1.0]))
    return gtsam.Pose3(gtsam.Rot3(R), c - R @ mid).inverse()


def test_flipped_and_missing_poses_are_replaced(monkeypatch):
    """The solve itself does not turn every flipped board back (frame 19 stays about 60 deg off).
    kb4 is solved again with the new poses."""
    calls = _spy(monkeypatch)
    frames, true = _frames(dist=(1.0, 1.6))
    given = list(true)
    for i in (1, 7, 13, 19):
        given[i] = _flip(true[i])
    given[5] = None
    got = omni_schedule.poses_by_frame(
        _solve("double_sphere", frames, given), len(frames), given)
    for i in (1, 5, 7, 13, 19):
        turn = np.linalg.norm(gtsam.Rot3.Logmap(got[i].rotation().between(true[i].rotation())))
        assert turn < 0.05, (i, turn)
    assert [m for m, _ in calls] == ["kb4", "kb4", "double_sphere"]


def test_a_pose_two_to_three_times_worse_is_replaced():
    """A pose turned until its frame fits 2.5 x worse than the median frame gets a new one; the
    good poses stay as they are."""
    frames, true = _frames()
    fit = Optimizer(BOARD, OptimizerOptions(max_iterations=50)).solve_single_camera(
        frames, [F, F, (SIZE[0] - 1) / 2, (SIZE[1] - 1) / 2], [0.0] * 4, list(true), "kb4", SIZE,
        camera_id=0)
    good = omni_schedule.poses_by_frame(fit, len(frames), true)

    def errors(poses):
        return omni_schedule._frame_errors(fit, frames, poses, BOARD, SIZE, 0)

    def turned(a):
        return [p.compose(gtsam.Pose3(gtsam.Rot3.Rodrigues(a, 0, 0), np.zeros(3))) if i == 7 else p
                for i, p in enumerate(good)]
    given = next(g for g in map(turned, np.arange(0, 0.1, 1e-5))
                 if errors(g)[7] > 2.5 * np.median(errors(g)))
    assert errors(given)[7] < 3 * np.median(errors(given))
    got, n = omni_schedule._repair_poses(
        dataclasses.replace(fit, board_poses_gtsam=given), frames, given, BOARD, SIZE, 0, set())
    assert n == 1 and errors(got)[7] < 1.5 * np.median(errors(got))
    assert all(got[i] is given[i] for i in range(len(frames)) if i != 7)


def test_frames_no_pose_fits_are_left_out(monkeypatch):
    """Two frames with scrambled corner ids lose their pose and stay out of the last solve; one
    blurred frame, whose new pose is no better, keeps its own and costs no extra solve."""
    frames, true = _frames(seed=2)
    rng = np.random.default_rng(1)

    def spoil(i, change):
        px = change(np.array([o.pixel for o in frames[i].observations]))
        frames[i] = dataclasses.replace(frames[i], observations=[
            Observation(point_id=o.point_id, pixel=p) for o, p in zip(frames[i].observations, px)])
    spoil(10, lambda px: px + rng.normal(0, 1.0, px.shape))
    calls = _spy(monkeypatch)
    r = _solve("double_sphere", frames, list(true))
    assert [m for m, _ in calls] == ["kb4", "double_sphere"]
    assert omni_schedule.poses_by_frame(r, len(frames), true)[10] is not None
    for i in (3, 15):
        spoil(i, rng.permutation)
    calls.clear()
    r = _solve("double_sphere", frames, list(true))
    assert [m for m, _ in calls] == ["kb4", "kb4", "double_sphere"]
    got = omni_schedule.poses_by_frame(r, len(frames), true)
    assert [i for i, p in enumerate(got) if p is None] == [3, 15]
    assert r.cameras[0].distortion[0] > 0.5 and _curve_error(r.cameras[0]) < 0.2


def test_double_sphere_warns_when_the_lens_does_not_suit_it(caplog):
    _solve("double_sphere", _frames(10, k1=0.1)[0])
    assert "does not suit this model" in caplog.text
    caplog.clear()
    _solve("double_sphere", _frames(10)[0])
    assert "does not suit" not in caplog.text


def test_second_pass_rule_gets_the_seen_angles(monkeypatch):
    """In a two-camera run the result given to the check carries the angles its corners reach."""
    from mvis.calibration import pipeline_cam as P
    seen = []
    monkeypatch.setattr(P, "_pass2_is_pathological", lambda pass1, pass2: seen.append(
        (pass2.corner_accounting or {}).get(0, {}).get("max_theta_used_deg")))
    frames = _frames(12)[0]
    P.CalibrationPipeline(BOARD, P.PipelineConfig(
        max_iterations=20, max_iterations_single=20, corner_subsample="all", verbose=False,
        distortion_models={0: "omni_radtan", 1: "omni_radtan"}, rerun_after_outlier_rejection=True,
    )).run({c: [dataclasses.replace(f, camera_id=c) for f in frames] for c in (0, 1)},
           {0: SIZE, 1: SIZE})
    assert len(seen) == 1 and 100 < seen[0] < 125


def test_second_pass_rule_judges_the_omni_curve():
    """|k2| > 2 is fine while the curve rises over the seen angles; a curve that folds there is
    not, however small its coefficients."""
    from mvis.calibration.pipeline_cam import _pass2_is_pathological
    from mvis.core.camera_models import dist_sanity_issue, omni_fold_deg
    from mvis.core.types import CalibrationResult, CameraParams
    good, folds = [1.8, -0.4, 4.66, 0.0, 0.0], [1.4, -0.9, 0.1, 0.0, 0.0]

    def res(dist, seen):
        return CalibrationResult(cameras=[CameraParams(
            0, np.array([800.0, 800, 640, 360]), np.array(dist), "omni_radtan", SIZE)],
            corner_accounting={0: {"max_theta_used_deg": seen}})
    assert omni_fold_deg(*good[:3]) > 90 > omni_fold_deg(*folds[:3]) > 60
    assert omni_fold_deg(1.8, 0, 0) == pytest.approx(np.degrees(np.arccos(-1 / 1.8)), abs=0.1)
    # k2 alone: 1 + 5 k2 u^4 = 0 at u = 1 for k2 = -0.2, that is 2 atan(1) at xi = 1
    assert omni_fold_deg(1.0, 0, -0.2) == pytest.approx(90.0, abs=0.1)
    assert not _pass2_is_pathological(res(good, 60.0), res(good, 60.0))
    assert _pass2_is_pathological(res(good, 90.0), res(folds, 90.0))
    assert not _pass2_is_pathological(res(good, 50.0), res(folds, 50.0))
    # without the seen angle (older results) the bound stays
    assert dist_sanity_issue("omni_radtan", good) == (2, None)
    assert dist_sanity_issue("omni_radtan", [1.8, np.nan, 0, 0, 0], seen_deg=60.0) is not None


@pytest.mark.parametrize("posed,warned", [(2, True), (9, False)])
def test_few_board_views_warn(posed, warned, monkeypatch, caplog):
    """A lens from one or two board views is reported with a warning, not as a plain success
    (simulated 240 deg edge-only cases solved from one image ended 50-60 px off)."""
    from mvis.calibration import pipeline_cam as P
    real = P.Initializer.init_board_poses

    def keep(self, frames, *a, **k):                 # the first `posed` poses only
        poses = real(self, frames, *a, **k)
        ok = [i for i, p in enumerate(poses) if p is not None][:posed]
        return [p if i in ok else None for i, p in enumerate(poses)]
    monkeypatch.setattr(P.Initializer, "init_board_poses", keep)
    P.CalibrationPipeline(BOARD, P.PipelineConfig(
        max_iterations=5, max_iterations_single=5, distortion_models={0: "kb4"}, verbose=False,
    )).run({0: _frames(12)[0]}, {0: SIZE})
    assert ("with a board pose (of" in caplog.text) == warned


def test_omni_radtan_fits_kb4_from_poses_made_under_kb4(monkeypatch):
    """The poses at hand come from omni's rough first lens and can be tens of degrees off at the
    edge: kb4 starts from new ones, made under its own start lens. A view without one keeps the
    pose it had."""
    frames, true = _frames()
    turned = [p.compose(gtsam.Pose3(gtsam.Rot3.Ry(0.7), np.zeros(3))) for p in true]
    start = []
    monkeypatch.setattr(Optimizer, "solve_single_camera", lambda self, frames, K, d, poses, model, *a, **k:
                        start.append((model, list(poses))) or (_ for _ in ()).throw(RuntimeError))
    real = Initializer.init_board_poses

    def but_the_first(self, *a, **k):
        assert a[3] == "kb4" and np.isclose(a[1][0], F)      # omni's fx over 1 + xi
        return [None] + real(self, *a, **k)[1:]
    monkeypatch.setattr(Initializer, "init_board_poses", but_the_first)
    with pytest.raises(RuntimeError):
        omni_schedule._kb4_first(Optimizer(BOARD, OptimizerOptions()), frames, [2.5 * F, 2.5 * F, 639.5, 359.5],
                                 np.array([1.5, 0, 0, 0, 0]), turned, "omni_radtan", SIZE, 0)
    model, poses = start[0]
    assert model == "kb4" and poses[0] is turned[0]
    assert max(np.linalg.norm(gtsam.Rot3.Logmap(p.rotation().between(q.rotation())))
               for p, q in zip(poses[1:], true[1:])) < 0.05
