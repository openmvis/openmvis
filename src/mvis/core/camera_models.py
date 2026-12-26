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
"""Camera-model registry: the single source of truth for model names, their
distortion-coefficient counts, parameter names and defaults.

Pure python (no numpy / gtsam / cv2) so core, io and mvisdb can import it
cheaply; the per-model math lives in `mvis.camera` / `custom_projections`.
cal_vec layout everywhere is [fx, fy, cx, cy, dist...] with len(dist) = n_dist.
"""

import math
import re
import warnings
import numpy as np

MODELS = ("radtan", "equidistant", "fov", "double_sphere", "eucm", "ucm",
          "omni_radtan", "kb4")

N_DIST = {
    "radtan": 4, "equidistant": 4, "fov": 1, "double_sphere": 2, "eucm": 2,
    "ucm": 1, "omni_radtan": 5, "kb4": 4,
}

DIST_NAMES = {
    "radtan": ("k1", "k2", "p1", "p2"),
    "equidistant": ("k1", "k2", "k3", "k4"),
    "fov": ("omega",),
    "double_sphere": ("xi", "alpha"),
    "eucm": ("alpha", "beta"),
    "ucm": ("alpha",),                              # alpha form (Basalt); EUCM beta=1
    "omni_radtan": ("xi", "k1", "k2", "p1", "p2"),  # Kalibr omni-radtan
    "kb4": ("k1", "k2", "k3", "k4"),
}

# Models whose reports label each coefficient by its DIST_NAMES name (omni's first coefficient
# is xi); the others keep their historical unnamed layout.
NAMED_DIST_MODELS = ("omni_radtan", "kb4", "ucm")


def dist_names(model):
    """The coefficient names a report prints for ``model``, or None for an unnamed model."""
    return DIST_NAMES.get(model) if model in NAMED_DIST_MODELS else None

_DEFAULT_DIST = {
    "radtan": (0.0, 0.0, 0.0, 0.0),
    "equidistant": (0.0, 0.0, 0.0, 0.0),
    "fov": (1.0,),                                  # omega
    "double_sphere": (-0.2, 0.6),                   # Usenko 2018 / Basalt
    "eucm": (0.6, 1.0),
    "ucm": (0.6,),
    "omni_radtan": (1.0, 0.0, 0.0, 0.0, 0.0),       # xi=1 per Kalibr
    "kb4": (0.0,) * 4,
}

# Accepted input spellings of kb4. Name parsers must match these BEFORE the
# equidistant aliases ('kannala_brandt4' embeds 'kannala_brandt').
KB4_ALIASES = ("kb4", "kb_4", "kannala_brandt4", "kannala-brandt4",
               "kannala_brandt_4", "kannala-brandt-4")
# Generic fisheye names: they mean kb4, the polynomial with no 90 deg limit. Below 90 deg
# it gives the same pixels as equidistant, which only its own name (or a Kalibr
# pinhole + equidistant camchain) selects.
FISHEYE_ALIASES = ("fisheye", "kannala_brandt", "kannala-brandt")

# Spellings of the removed KB8 model (Kannala-Brandt with 8 radial terms, e.g.
# kb8, kb_8, kannala_brandt8, kannala-brandt-8). They are refused with
# `removed_model_message`, never treated as a typo: name parsers must match this
# BEFORE the equidistant aliases ('kannala_brandt8' embeds 'kannala_brandt', and
# would otherwise silently become equidistant). tests/camera/test_removed_kb8.py
# holds the spellings as its test vector.
_REMOVED_KB8 = re.compile(r"kb[-_ ]?8|kannala[-_ ]?brandt[-_ ]?8")

# Accepted input spellings of ucm. Never 'omni' / 'mei': those mean omni_radtan.
UCM_ALIASES = ("ucm", "unified", "omni_none", "omni-none")

GTSAM = frozenset({"radtan", "equidistant"})        # gtsam Cal3DS2 / Cal3Fisheye
CUSTOM = frozenset(m for m in MODELS if m not in GTSAM)   # custom_projections kernels
# theta from atan2, valid past 90 deg up to the first fold (`camera.kb_domain`)
KB_THETA_MODELS = frozenset({"kb4"})
# Every model has a Kalibr camchain form. kb4 is written as pinhole-equi with the same k1..k4: the
# same polynomial, exact for points in front of the camera; pinhole-equi divides by z, so Kalibr
# cannot project the rays at or past 90 deg (`kb4_kalibr_warning`)
KALIBR_EXPORTABLE = frozenset(MODELS)


def is_removed_model(name) -> bool:
    """True when `name` spells a model MVIS no longer has (case-insensitive, with any
    separator, also inside a longer name such as 'pinhole_kb8')."""
    return isinstance(name, str) and _REMOVED_KB8.search(name.lower()) is not None


def removed_model_message(name) -> str:
    """The error text for a removed model: what happened and what to use."""
    return (f"camera model {name!r} (Kannala-Brandt with 8 radial coefficients) "
            f"was removed from MVIS; use 'kb4' past 90 degrees, 'equidistant' below")


def check_model(model: str) -> str:
    """Return `model` if registered, else raise ValueError."""
    if is_removed_model(model):
        raise ValueError(removed_model_message(model))
    if model not in N_DIST:
        raise ValueError(f"Unknown distortion model: {model!r} "
                         f"(supported: {', '.join(MODELS)})")
    return model


def resolve_model_alias(name):
    """Canonical id for an accepted kb4 / ucm spelling, a generic fisheye name
    included (`FISHEYE_ALIASES`, kb4), case-insensitive; any
    other name is returned unchanged, so validation still sees (and rejects) typos.
    A spelling of a removed model raises ValueError with what to use instead."""
    if is_removed_model(name):
        raise ValueError(removed_model_message(name.strip()))
    if isinstance(name, str) and name.strip().lower() in KB4_ALIASES + FISHEYE_ALIASES:
        return "kb4"
    if isinstance(name, str) and name.strip().lower() in UCM_ALIASES:
        return "ucm"
    return name


def legacy_model(is_fisheye, cal_vec=None) -> str:
    """Model of a spec that gives only the legacy `is_fisheye` flag:
    equidistant / radtan. Both are 8-long, so a cal_vec of any other length is
    a custom model that must be named explicitly — raise, never guess radtan.
    kb4 is 8-long too: length cannot catch an unnamed one, so every path carrying
    a kb4 cal_vec must also carry its name (tests/camera/test_kb4.py)."""
    if cal_vec is not None and len(cal_vec) != 8:
        raise ValueError(f"{len(cal_vec)}-long cal_vec with no distortion model; "
                         f"only radtan/equidistant (8) may omit it")
    return "equidistant" if is_fisheye else "radtan"


def n_dist(model: str) -> int:
    """Number of distortion coefficients of `model` (n_intr = 4 + n_dist)."""
    return N_DIST[check_model(model)]


def is_custom(model: str) -> bool:
    """True for models projected by a custom_projections kernel (not gtsam)."""
    return check_model(model) in CUSTOM


def default_dist(model: str) -> list:
    """Default distortion coefficients of `model` (length n_dist)."""
    return list(_DEFAULT_DIST[check_model(model)])


def canonical_dist(model: str, coeffs) -> list:
    """Coefficients of exactly n_dist(model): short lists are zero-padded
    (legacy files), longer ones trimmed only when the extras are all zero
    (e.g. ds/eucm/fov zero-padded to 4); otherwise raise."""
    n = n_dist(model)
    c = [float(x) for x in (coeffs if coeffs is not None else [])]
    if len(c) > n:
        if any(x != 0.0 for x in c[n:]):
            raise ValueError(f"{model}: expected {n} distortion coefficients, "
                             f"got {len(c)} with non-zero extras {c[n:]}")
        return c[:n]
    return c + [0.0] * (n - len(c))


def fit_dist(model: str, coeffs) -> list:
    """`canonical_dist`, except a radtan list longer than 4 (OpenCV's
    k1,k2,p1,p2,k3[,...] tail) is cut to 4 with a warning instead of raising —
    the radtan model has no k3. A non-zero k3 is not just dropped: k1, k2 are
    refit to the 3-term radial curve (`refit_k3`). Every other model is strict."""
    c = [float(x) for x in coeffs] if coeffs is not None else []
    if check_model(model) == "radtan" and len(c) > 4:
        extra = c[4:]
        c = c[:4]
        if any(x != 0.0 for x in extra):
            if not any(extra[1:]):                 # k3 only (OpenCV 5 or 8 with zero tail)
                c[0], c[1] = refit_k3(c[0], c[1], extra[0])
                warnings.warn(f"radtan: k3={extra[0]} not modelled; k1, k2 refit to "
                              f"{c[0]:.6g}, {c[1]:.6g} (was {coeffs[0]}, {coeffs[1]})",
                              stacklevel=2)
            else:
                warnings.warn(f"radtan: dropping non-zero extra coefficients {extra} "
                              f"(only k1, k2, p1, p2 are modelled)", stacklevel=2)
    return canonical_dist(model, c)


def refit_k3(k1: float, k2: float, k3: float, r_max: float = 1.0) -> tuple:
    """k1', k2' whose radial shift r(k1' r^2 + k2' r^4) best matches
    r(k1 r^2 + k2 r^4 + k3 r^6) for normalized radius r in [0, r_max]
    (least squares on the shift, r_max 1.0 = 45 deg off axis)."""
    r = np.linspace(0.0, r_max, 200)
    a = np.stack([r**3, r**5], axis=1)
    sol, *_ = np.linalg.lstsq(a, k1 * r**3 + k2 * r**5 + k3 * r**7, rcond=None)
    return float(sol[0]), float(sol[1])


def held_dist(model: str, distortion) -> list[int]:
    """Indices of the distortion coefficients held at their seed, from an
    `estimate.camera.distortion` value: None / True = none held, False = all,
    a list of coefficient names (DIST_NAMES) = every coefficient NOT in it
    (``[k1]`` on radtan estimates k1 and holds k2, p1, p2)."""
    names = DIST_NAMES[check_model(model)]
    if distortion is None or distortion is True:
        return []
    if distortion is False:
        return list(range(len(names)))
    if isinstance(distortion, str):
        distortion = [distortion]
    bad = [n for n in distortion if n not in names]
    if bad:
        raise ValueError(f"estimate.camera.distortion: {bad} not coefficients of {model} "
                         f"({', '.join(names)})")
    return [i for i, n in enumerate(names) if n not in distortion]


def canonical_cal_vec(model: str, cal_vec) -> list:
    """[fx, fy, cx, cy] + canonical_dist(model, cal_vec[4:])."""
    v = [float(x) for x in cal_vec]
    if len(v) < 4:
        raise ValueError(f"cal_vec needs at least fx, fy, cx, cy; got {len(v)}")
    return v[:4] + canonical_dist(model, v[4:])


# Distortion sanity rule shared by the cam-only pass-2 guardrail
# (`pipeline_cam._pass2_is_pathological`) and the regression health check
# (`mvis.regression.cam_stats`), so the two stay aligned.
OMNI_XI_RANGE = (0.0, 5.0)   # omni_radtan: accepted xi (wide lenses fit xi > 2)
UCM_ALPHA_RANGE = (0.0, 1.0)  # ucm: alpha in [0, 1); 1 is xi = inf (no Kalibr camchain)


def omni_fold_deg(xi, k1, k2) -> float:
    """Angle from the axis (deg, in steps of 0.1) where the radius of an omni_radtan lens stops
    rising, 180 if it never does. Radius: u (1 + k1 u^2 + k2 u^4), u = sin t / (cos t + xi)."""
    for i in range(1, 1800):
        c = math.cos(math.radians(i / 10))
        if c + xi <= 0 or 1 + xi * c <= 0:          # u ends, or falls
            return i / 10
        u2 = (1 - c * c) / (c + xi) ** 2
        if 1 + 3 * k1 * u2 + 5 * k2 * u2 * u2 <= 0:
            return i / 10
    return 180.0


def dist_sanity_issue(model, coeffs, max_abs: float = 2.0, seen_deg=None):
    """First pathology of a distortion vector, or None.

    Returns (i, reason): `reason` is None for the plain |coeffs[i]| > max_abs
    bound (callers keep their historical message), else a description.
    Rules, per model:
      * default (radtan / equidistant / fov / ds / eucm / unknown): every
        |c| <= max_abs.
      * ucm: alpha in UCM_ALPHA_RANGE, [0, 1) (alpha = 1 is xi = infinity; a
        negative alpha is not a unified-model fit).
      * omni_radtan: xi in OMNI_XI_RANGE ([0, 5]: very wide lenses fit xi
        above 2, and a negative xi is not a valid unified-model fit); p1, p2
        keep |c| <= max_abs. `seen_deg`, the largest angle from the axis of a
        used corner, judges k1, k2 by the curve: it must rise that far (a
        good fit can have |k2| > 2 when the board stays near the axis). Without it (older results) they keep the bound.
    """
    if is_removed_model(model):
        raise ValueError(removed_model_message(model))
    c = [float(x) for x in coeffs]
    for i, v in enumerate(c):
        if model == "ucm" and i == 0:
            lo, hi = UCM_ALPHA_RANGE
            if not lo <= v < hi:       # also catches nan
                return 0, f"ucm alpha={v:.3f} outside [{lo:g}, {hi:g})"
        elif model == "omni_radtan" and i == 0:
            lo, hi = OMNI_XI_RANGE
            if not lo <= v <= hi:      # also catches nan
                return 0, f"omni xi={v:.3f} outside [{lo:g}, {hi:g}]"
        elif model == "omni_radtan" and i in (1, 2) and seen_deg is not None:
            if not math.isfinite(v):
                return i, f"omni {DIST_NAMES[model][i]}={v}"
        elif abs(v) > max_abs:
            return i, None
    if model == "omni_radtan" and seen_deg is not None:
        fold = omni_fold_deg(*c[:3])
        if fold <= seen_deg:
            return 1, f"omni curve stops rising at {fold:.1f} deg, corners seen to {seen_deg:.1f} deg"
    return None
