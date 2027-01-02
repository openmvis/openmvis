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
"""Coded dot board codes: where the large/small (bit 1/0) pattern comes from, and how unique it is.

A code is an R x C array of 0/1, row 0 at the top as seen from the front, col 0 at the left;
bit 1 is the large dot. A board is read in any of 4 rotations, never mirrored.

Sources:
- our own codes, shipped as package data (`own_code("20x11")`), found by `search_code`;
- Calibu seed boards (`mt19937_bits`), the same bits as Calibu's MakePattern: std::mt19937(seed),
  rows filled in order, bit = draw % 2;
- Calibu's presets (`mvis.boards._calibu_presets`).

`code_tables` reports, for each window shape, how far each visible block of dots is from every
other block in any rotation: the smallest Hamming distance, the share of blocks with an exact
twin, and the share at distance 2 or more (one misread dot cannot then give a wrong id).
"""
from __future__ import annotations

from importlib import resources

import numpy as np

OWN_CODES = ("20x11", "15x8", "12x7", "10x6")      # cols x rows; 10x6 has no board in examples/boards (2027-01-01)


def mt19937_bits(seed: int, rows: int, cols: int) -> np.ndarray:
    """Calibu's seed board: std::mt19937(seed), rows filled in order, bit = draw % 2."""
    mt = [0] * 624
    mt[0] = seed & 0xFFFFFFFF
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    idx = 624
    out = np.empty(rows * cols, np.int8)
    for n in range(rows * cols):
        if idx >= 624:
            for i in range(624):
                y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
                mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            idx = 0
        y = mt[idx]; idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        out[n] = y & 1
    return out.reshape(rows, cols)


def parse_code(code, rows: int | None = None, cols: int | None = None) -> np.ndarray:
    """A code from a str (rows on lines; spaces, commas and CR ignored), a list of row strings, or an
    array. Raises ValueError for anything but 0/1, ragged rows, or a shape other than rows x cols."""
    if isinstance(code, np.ndarray):
        if code.size and not np.isin(code, (0, 1)).all():
            raise ValueError("code may hold only 0 and 1")
        lines = ["".join(str(int(v)) for v in row) for row in np.atleast_2d(code)]
    else:
        text = "\n".join(code) if isinstance(code, (list, tuple)) else str(code)
        lines = [ln.replace(" ", "").replace(",", "").replace("\t", "") for ln in text.replace("\r", "").split("\n")]
        lines = [ln for ln in lines if ln]
    if not lines:
        raise ValueError("code is empty")
    if len({len(ln) for ln in lines}) != 1:
        raise ValueError("code rows must all have the same length")
    if set("".join(lines)) - {"0", "1"}:
        raise ValueError("code may hold only 0 and 1")
    arr = np.array([[int(ch) for ch in ln] for ln in lines], np.int8)
    if (rows is not None and arr.shape[0] != rows) or (cols is not None and arr.shape[1] != cols):
        raise ValueError(f"code is {arr.shape[0]} x {arr.shape[1]}, expected {rows} x {cols}")
    return arr


def code_to_str(code) -> str:
    """The normalised form: rows joined by newlines, no spaces, no trailing newline."""
    return "\n".join("".join(str(int(v)) for v in row) for row in np.asarray(code))


def own_code(name: str) -> np.ndarray:
    """One of our shipped codes by board size, e.g. "20x11" (20 cols x 11 rows)."""
    if name not in OWN_CODES:
        raise ValueError(f"no shipped code {name!r}; shipped: {', '.join(OWN_CODES)}")
    return parse_code(resources.files("mvis.boards").joinpath(f"data/codes/own_{name}.txt").read_text(encoding="utf-8"))


def window_templates(code, k: int, m: int) -> np.ndarray:
    """Every k x m block of the board as it can appear in an image: the board in its 4 rotations,
    every position. One flat row per (rotation, position)."""
    code = np.asarray(code)
    out = []
    for q in range(4):
        b = np.rot90(code, q)
        out += [b[r:r + k, c:c + m].ravel() for r in range(b.shape[0] - k + 1) for c in range(b.shape[1] - m + 1)]
    return np.array(out, np.int8).reshape(len(out), k * m)


def code_tables(code, shapes=((4, 4), (4, 5), (5, 5))) -> dict:
    """Per window shape "kxm": windows, d_min (smallest distance to any other window, any rotation),
    duplicate (share of windows with an exact twin), margin2 (share at distance >= 2)."""
    out = {}
    for k, m in shapes:
        T = window_templates(code, k, m)
        if len(T) < 2:
            continue
        near = np.empty(len(T), int)
        for i in range(0, len(T), 256):              # in blocks: memory stays O(windows), not O(windows^2)
            D = (T[i:i + 256, None, :] != T[None, :, :]).sum(-1)
            D[np.arange(D.shape[0]), np.arange(i, i + D.shape[0])] = k * m + 1
            near[i:i + 256] = D.min(1)
        out[f"{k}x{m}"] = {"windows": len(T), "d_min": int(near.min()),
                           "duplicate": float((near == 0).mean()), "margin2": float((near >= 2).mean())}
    return out


MIN_MARGIN = 3       # default min_block: every block this many bits from every other (one misread dot corrected)


def default_min_block(code) -> int | None:
    """The smallest k for which every k x k block of the code is at least MIN_MARGIN bits from every other block
    in any rotation (user's rule, 2026-12-27, board-layer D9); None if no square block that fits reaches it."""
    code = np.asarray(code)
    for k in range(3, min(code.shape) + 1):
        t = code_tables(code, [(k, k)]).get(f"{k}x{k}")
        if t and t["d_min"] >= MIN_MARGIN:
            return k
    return None


def _square_score(M, k):
    if min(M.shape) < k:                             # no k x k window fits: neutral score
        return k * k, 0
    base = np.array([M[r:r + k, c:c + k].ravel() for r in range(M.shape[0] - k + 1) for c in range(M.shape[1] - k + 1)])
    rots = np.concatenate([np.array([np.rot90(w.reshape(k, k), q).ravel() for w in base]) for q in range(4)])
    D = (base[:, None, :] != rots[None, :, :]).sum(-1)
    D[np.arange(len(base)), np.arange(len(base))] = k * k + 1
    d = D.min()
    return d, int((D == d).sum())


def search_code(rows: int, cols: int, seed: int = 7, restarts: int = 6, iters: int = 4000,
                large_corners: bool = True) -> np.ndarray:
    """Our own code: annealing on (4 x 4 d_min, its pair count, 5 x 5 d_min, its pair count) over
    4 rotations. With large_corners the top-left, top-right and bottom-left dots stay 1 (ruler marks).
    Deterministic for a seed; seed 7 with the defaults gave the shipped codes."""
    rng = np.random.default_rng(seed)
    forced = {(0, 0): 1, (0, cols - 1): 1, (rows - 1, 0): 1} if large_corners else {}

    def key(M):
        a, b = _square_score(M, 4), _square_score(M, 5)
        return a[0], -a[1], b[0], -b[1]

    best = None
    for _ in range(restarts):
        M = rng.integers(0, 2, (rows, cols))
        for (r, c), v in forced.items():
            M[r, c] = v
        cur, T = key(M), 1.0
        for _ in range(iters):
            N = M.copy()
            while True:
                r, c = rng.integers(rows), rng.integers(cols)
                if (r, c) not in forced:
                    N[r, c] ^= 1
                    break
            nk = key(N)
            if nk >= cur or rng.random() < 0.02 * T:
                M, cur = N, nk
            T *= 0.999
        if best is None or cur > best[0]:
            best = (cur, M.copy())
    return best[1].astype(np.int8)
