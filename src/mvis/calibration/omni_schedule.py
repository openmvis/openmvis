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
"""Camera-only solve of one double_sphere or omni_radtan camera (`solve_phased`).

Both models have more than one solution, and a downhill solve ends in the one its
start belongs to. kb4 has no such choice, so it goes first:
  1. solve kb4 from the poses at hand;
  2. give frames without a pose, or with a wrong one (a flipped board), a new PnP pose under
     that lens, leave out frames no pose fits, and solve kb4 again if anything changed;
  3. convert the kb4 curve to the target model: double_sphere at the angles of the corners
     (where there are more corners it counts more), omni_radtan evenly over the angles they cover;
  4. solve the target model once from there, every parameter free;
  5. if that ends far worse than the kb4 fit, or with fx and fy over 5 % apart (the kb4 step
     went wrong; a bad kb4 fit can end as bad as kb4 itself), run the two phases
     below as well and keep the better.
double_sphere: one solution on each side of xi = 0 and a ridge between them; the xi > 0
side is used only when its curve is clearly better (f-theta lenses past about 180 deg).
omni_radtan: the best xi with k1, k2 fitted, and not the best xi of a lens without them;
where the curve cannot tell (a board near the axis), the tie goes to the usual xi.

A start given in the config only seeds the board poses and the kb4 fit. The older two phases
run with too few frames, or when a step above fails:
  P1  double_sphere: xi, alpha held at the seed; omni_radtan: k1, k2, p1, p2 held at the
      seed, xi under a sigma 1.0 prior; fx, fy, cx, cy and the board poses free;
  P2  double_sphere: everything free; omni_radtan: xi held at the P1 value, the rest free.
They start double_sphere on the xi < 0 side only, and keep the xi of a lens without k1, k2.
What that costs, why xi was held, and what its value means on a lens whose corners do not
pin it: doc/investigation_omni_radtan.md.

Used by pipeline Stage 2 (so `mvis cam` / `mvis run`) and by `mvis calibrate`.
"""
from __future__ import annotations

import dataclasses
import logging

import numpy as np

from mvis.core.camera_models import OMNI_XI_RANGE, default_dist, dist_sanity_issue

logger = logging.getLogger("mvis.calibration.omni_schedule")

PHASED_MODELS = frozenset({"double_sphere", "omni_radtan"})

MIN_FRAMES = 8               # below it kb4 is not a safe first fit
KB4_SOLVES = 3               # at most; a new round runs only when a pose was repaired
CURVE_SAMPLES = 200
WRONG_POSE_FACTOR = 2.0      # x the median frame's error under the kb4 fit: that pose is wrong
NEW_POSE_GAIN = 0.5          # x the old error: a new pose must fit that much better
BAD_FRAME_PX = 8.0           # above it no pose fits the frame (the RANSAC limit of the PnP code)
DS_POSITIVE_START = (0.8, 0.72)     # xi, alpha that copy an f-theta lens
DS_POSITIVE_GAIN_PX = 0.025  # curve misfit gain that puts double_sphere on the xi > 0 side
OMNI_XI_USUAL = 1.8          # where real omni_radtan fits sit; only settles ties
OMNI_XI_TIE_PX = 0.02        # px per unit of xi away from it, far below corner noise
MISFIT_WARN_PX = 0.5         # double_sphere: a warning only, changes no result
KB4_RMS_FACTOR = 3.0         # final RMS over this x kb4's ...
KB4_RMS_MARGIN_PX = 0.5      # ... and this much above it: also run the two phases, keep the better
FX_FY_MAX_ASYM = 0.05        # |fx - fy| / max(fx, fy) over this: the kb4 step itself went wrong, same


def poses_by_frame(result, n_frames, fallback):
    """Board poses of `result` re-indexed to the frame list (None where the
    solve had no pose variable)."""
    poses = [None] * n_frames
    vfi = result.valid_frame_indices
    if not vfi:
        vfi = [i for i, p in enumerate(fallback) if p is not None]
    if result.board_poses_gtsam:
        for fi, pose in zip(vfi, result.board_poses_gtsam):
            if fi < n_frames:
                poses[fi] = pose
    return poses


def phase2_options(options, distortion_model, camera_id):
    """P2 options: `options` (the P1 optimizer's) with, for omni_radtan,
    `camera_id` added to `frozen_xi_cameras`; double_sphere returns `options`
    itself (P2 only lifts frozen_distortion)."""
    if distortion_model == "omni_radtan":
        frozen = set(options.frozen_xi_cameras or ()) | {camera_id}
        return dataclasses.replace(options, frozen_xi_cameras=frozen)
    if distortion_model == "double_sphere":
        return options
    raise ValueError(f"no two-phase schedule for {distortion_model!r}")


def _two_phases(optimizer, frames, intrinsics, dist_coeffs, init_poses,
                distortion_model, image_size, camera_id):
    """P1 -> P2 for one double_sphere or omni_radtan camera; returns the P2
    result. P1 runs on `optimizer` with frozen_distortion; P2 on an optimizer
    of the same board and `phase2_options(optimizer.options, ...)`."""
    cid, dm = camera_id, distortion_model
    tag = "DS" if dm == "double_sphere" else "omni"
    opts2 = phase2_options(optimizer.options, dm, cid)
    optimizer2 = (optimizer if opts2 is optimizer.options
                  else type(optimizer)(optimizer.board, opts2))
    if dm == "double_sphere":
        logger.info(f"  Camera {cid}: DS phase 1 (distortion frozen at "
                    f"xi={dist_coeffs[0]:.3f}, alpha={dist_coeffs[1]:.3f})")
    else:
        logger.info(f"  Camera {cid}: omni phase 1 (distortion frozen)...")
    r1 = optimizer.solve_single_camera(
        frames, intrinsics, dist_coeffs, init_poses, dm, image_size,
        camera_id=cid, frozen_distortion=True)
    c1 = r1.cameras[0]
    logger.info(f"  Camera {cid}: {tag} phase 1 → fx={c1.fx:.2f} "
                f"xi={c1.distortion[0]:.4f} "
                + (f"alpha={c1.distortion[1]:.4f}" if dm == "double_sphere" else ""))
    logger.info(f"  Camera {cid}: {tag} phase 2 ("
                + ("all params free)" if dm == "double_sphere"
                   else "xi frozen, k1/k2/p1/p2 free)..."))
    p1_poses = poses_by_frame(r1, len(frames), init_poses)
    r2 = optimizer2.solve_single_camera(
        frames, c1.intrinsics, c1.distortion, p1_poses, dm, image_size,
        camera_id=cid)
    c2 = r2.cameras[0]
    logger.info(f"  Camera {cid}: {tag} phase 2 → fx={c2.fx:.2f} "
                + " ".join(f"{n}={v:.4f}" for n, v in zip(
                    ("xi", "alpha") if dm == "double_sphere"
                    else ("xi", "k1", "k2"), c2.distortion)))
    return r2


def _frame_errors(result, frames, poses, board, image_size, camera_id):
    """Median corner error (px) of every frame at `poses`, under the lens, readout and board of
    `result`; inf without a pose."""
    from mvis.calibration.outlier_rejection import compute_per_observation_residuals
    posed = [(f.timestamp, p.matrix()) for f, p in zip(frames, poses) if p is not None]
    rows = compute_per_observation_residuals(
        dataclasses.replace(result, board_pose_times=[t for t, _ in posed],
                            board_poses=[T for _, T in posed]),
        {camera_id: frames}, board, {camera_id: image_size})[camera_id]
    return np.array([np.inf if p is None else np.median([np.inf if e is None else e for e in row])
                     for p, row in zip(poses, rows)])


def _repair_poses(result, frames, poses, board, image_size, camera_id, bad):
    """`poses` after the kb4 fit `result`. A frame that has none, or is far worse than the rest (a
    flipped board), gets a new PnP pose if that fits clearly better; if not, a frame no pose fits
    (wrong corner ids) loses its pose and joins `bad`, the frames left out for good. Returns
    (poses, number changed)."""
    from mvis.calibration.initializer import Initializer
    poses = poses_by_frame(result, len(frames), poses)
    err = _frame_errors(result, frames, poses, board, image_size, camera_id)
    redo = [i for i in np.flatnonzero(
        ~(err <= WRONG_POSE_FACTOR * np.median(err[np.isfinite(err)]))) if i not in bad]
    cam = result.cameras[0]
    new = Initializer(board).init_board_poses(
        [frames[i] for i in redo], cam.intrinsics, cam.distortion, "kb4")
    trial = list(poses)
    for i, p in zip(redo, new):
        trial[i] = p if p is not None else poses[i]
    new_err = _frame_errors(result, frames, trial, board, image_size, camera_id)
    n = 0
    for i in redo:
        if new_err[i] < NEW_POSE_GAIN * err[i]:
            poses[i] = trial[i]
        elif poses[i] is not None and err[i] > BAD_FRAME_PX:
            poses[i] = None
            bad.add(i)
        else:
            continue
        n += 1
    return poses, n


def _rms(e):
    return float(np.sqrt(np.mean(np.square(e))))


def _ds_from_curve(theta, radius):
    """double_sphere lens closest to a lens curve (rad, px): (f, dist, misfit px, log text). Each
    side of xi = 0 has its own best fit and is searched on its own: a fit free to cross can miss
    the better one. The two end points are left out: the model cannot bend to every lens, and
    would give up the many corners for the few at the widest angles."""
    from scipy.optimize import least_squares
    theta, radius = theta[1:-1], radius[1:-1]

    def curve(p):
        f, xi, alpha = p
        s, z = np.sin(theta), np.cos(theta) + xi
        w = alpha * np.hypot(s, z) + (1 - alpha) * z
        return np.where(w > 1e-6, f * s / np.maximum(w, 1e-6), 1e4)
    f0, fits = radius[-1] / theta[-1], []
    for (xi, alpha), lo, hi in ((default_dist("double_sphere"), -1, 0), (DS_POSITIVE_START, 0, 1)):
        fit = least_squares(lambda p: curve(p) - radius, (f0 * (1 + xi), xi, alpha),
                            x_scale=(f0, 1, 1), bounds=((0, lo, 0), (np.inf, hi, 1)))
        fits.append((_rms(fit.fun), fit.x))
    neg, pos = fits
    misfit, (f, xi, alpha) = pos if pos[0] < neg[0] - DS_POSITIVE_GAIN_PX else neg
    return f, np.array([xi, alpha, 0, 0]), misfit, (
        f"xi {xi:.2f} (misfit {neg[0]:.3f} px from xi < 0, {pos[0]:.3f} px from xi > 0)")


def _omni_from_curve(theta, radius):
    """omni_radtan lens closest to a lens curve, as `_ds_from_curve`. For a given xi, f, k1 and k2
    are a linear fit, so only xi is searched: from 0.3 (below any real fit), with cos t + xi > 0 at
    the widest angle, in steps the last solve refines."""
    best = None
    for xi in np.arange(max(0.3, 0.05 - np.cos(theta[-1])), OMNI_XI_RANGE[1], 0.02):
        u = np.sin(theta) / (np.cos(theta) + xi)
        A = np.stack([u, u ** 3, u ** 5], 1)
        c = np.linalg.lstsq(A, radius, rcond=None)[0]
        misfit = _rms(A @ c - radius)
        score = misfit + OMNI_XI_TIE_PX * abs(xi - OMNI_XI_USUAL)
        if best is None or score < best[0]:
            best = score, xi, c, misfit
    _, xi, c, misfit = best
    return c[0], np.array([xi, c[1] / c[0], c[2] / c[0], 0, 0]), misfit, f"xi {xi:.2f}"


def _fit_kb4(optimizer, frames, K, poses, image_size, camera_id):
    """kb4 solve with pose repair: (K, dist, poses, RMS px of the last kb4 solve)."""
    d, bad = np.zeros(4), set()
    for _ in range(KB4_SOLVES):
        r = optimizer.solve_single_camera(frames, K, d, poses, "kb4", image_size,
                                          camera_id=camera_id)
        K, d = np.array(r.cameras[0].intrinsics, float), np.array(r.cameras[0].distortion, float)
        poses, n = _repair_poses(r, frames, poses, optimizer.board, image_size, camera_id, bad)
        if not n:
            break
        logger.info(f"  Camera {camera_id}: {n} board poses replaced or dropped under the kb4 fit")
    return K, d, poses, r.overall_rms


def _kb4_first(optimizer, frames, intrinsics, dist_coeffs, poses, distortion_model,
               image_size, camera_id):
    """kb4 fit, curve conversion, one solve with everything free: (result, kb4 RMS px)."""
    from mvis.calibration.factors.custom_projections import _kb_poly
    from mvis.camera.batch import bearings_many
    from mvis.camera.camera_model import build_camera_model
    K = np.array(intrinsics, float)[:4]
    if distortion_model == "omni_radtan":
        K[:2] /= 1 + dist_coeffs[0]          # keep the slope on the axis
        # the poses at hand were made with omni's rough first lens; far off axis they are off by
        # tens of degrees under this one and can send the kb4 fit to a wrong lens
        from mvis.calibration.initializer import Initializer
        new = Initializer(optimizer.board).init_board_poses(frames, K, np.zeros(4), "kb4")
        poses = [p if q is None else q for p, q in zip(poses, new)]
    K, d, poses, kb4_rms = _fit_kb4(optimizer, frames, K, poses, image_size, camera_id)

    # the kb4 curve where the corners are; pixels past its fold have no ray (nan). double_sphere:
    # at quantiles of the corner angles, so the many corners near the axis outweigh the few far
    # out, as in the solve. omni_radtan: evenly, as quantiles often put its start at the top of
    # the xi search, past which the last solve is rejected.
    rays = bearings_many(build_camera_model("kb4", np.r_[K, d]), np.concatenate(
        [f.pixels for f, p in zip(frames, poses) if p is not None]))
    seen = np.arctan2(np.hypot(rays[:, 0], rays[:, 1]), rays[:, 2])
    theta = (np.nanquantile(seen, np.linspace(0, 1, CURVE_SAMPLES))
             if distortion_model == "double_sphere"
             else np.linspace(np.nanmin(seen), np.nanmax(seen), CURVE_SAMPLES))
    f4 = K[:2].mean()
    f, dist, misfit, text = (_ds_from_curve if distortion_model == "double_sphere"
                             else _omni_from_curve)(theta, f4 * theta * _kb_poly(theta, d)[0])
    logger.info(f"  Camera {camera_id}: {distortion_model} started from a kb4 fit over "
                f"{np.degrees(theta[0]):.1f}-{np.degrees(theta[-1]):.1f} deg, "
                f"curve misfit {misfit:.3f} px, {text}")
    if distortion_model == "double_sphere" and misfit > MISFIT_WARN_PX:
        logger.warning(f"  Camera {camera_id}: double_sphere misses the kb4 curve of this lens by "
                       f"{misfit:.2f} px RMS: the lens does not suit this model, use kb4")
    K[:2] *= f / f4
    r = optimizer.solve_single_camera(frames, K, dist, poses, distortion_model, image_size,
                                      camera_id=camera_id)
    c = r.cameras[0]
    issue = dist_sanity_issue(distortion_model, c.distortion, seen_deg=np.degrees(theta[-1]))
    if issue or not (np.isfinite(np.r_[c.intrinsics, c.distortion]).all()
                     and min(c.intrinsics[:2]) > 0):
        raise ValueError(f"unusable fit {c.intrinsics} {c.distortion} {issue or ''}")
    return r, kb4_rms


def solve_phased(optimizer, frames, intrinsics, dist_coeffs, init_poses,
                 distortion_model, image_size, camera_id):
    """Solve one double_sphere or omni_radtan camera (see the module docstring)."""
    args = (optimizer, frames, intrinsics, dist_coeffs, init_poses, distortion_model,
            image_size, camera_id)
    if len(frames) < MIN_FRAMES:
        logger.info(f"  Camera {camera_id}: two-phase solve (only {len(frames)} frames)")
        return _two_phases(*args)
    try:
        r, kb4_rms = _kb4_first(*args)
    except Exception as e:
        logger.warning(f"  Camera {camera_id}: start from a kb4 fit failed ({e!r}); "
                       "falling back to the two-phase solve")
        return _two_phases(*args)
    fx, fy = (float(v) for v in r.cameras[0].intrinsics[:2])
    asym = abs(fx - fy) / max(fx, fy)
    far = r.overall_rms > max(KB4_RMS_FACTOR * kb4_rms, kb4_rms + KB4_RMS_MARGIN_PX)
    if not far and asym <= FX_FY_MAX_ASYM:
        return r
    why = (f"ends at {r.overall_rms:.2f} px RMS against kb4's {kb4_rms:.2f} px" if far
           else f"ends with fx {fx:.1f} and fy {fy:.1f}, {asym:.0%} apart")
    logger.warning(f"  Camera {camera_id}: {distortion_model} from the kb4 fit {why}; "
                   "trying the two-phase solve too")
    try:
        r2 = _two_phases(*args)
    except Exception as e:
        logger.warning(f"  Camera {camera_id}: two-phase solve failed ({e!r}); keeping the first")
        return r
    keep = r2 if r2.overall_rms < r.overall_rms else r
    logger.info(f"  Camera {camera_id}: two-phase solve {r2.overall_rms:.2f} px RMS; keeping the "
                + ("two-phase" if keep is r2 else "kb4-started") + " result")
    return keep
