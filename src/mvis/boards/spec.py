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
"""Board specs: what a board is, independent of any detector.

`CodedDotboardSpec` resolves a coded dot board from a run config's board block: its code from exactly one
source (inline `code`, `pattern_file`, `calibu_seed`, `calibu_preset`), its sizes in metres, the default
`min_block`, and its points. `code_kind` says how a dot carries its bit: `size` (1 = large dot, 0 = small dot)
or `hollow` (every dot the same size; 1 = ring, a dot with a round hole of `hole_diameter`, 0 = solid dot).
Conventions: point id = r * cols + c, point (c * s, r * s, 0) with s the full
centre-to-centre spacing (`square_size`), row 0 at the top as seen from the front; read in 4 rotations, never
mirrored.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mvis.boards import codes


HOLE_RATIO = (0.3, 0.7)        # hole over dot diameter the hollow reader accepts (0.4 to 0.6 advised)
HOLE_RATIO_SLACK = 0.015       # ... with room for a hole rounded to whole screen pixels of the dot's parity


@dataclass(frozen=True)
class CodedDotboardSpec:
    rows: int
    cols: int
    square_size: float            # m, full centre-to-centre spacing
    dot_diameter: float           # m, large dot (bit 1); every dot on a hollow board
    dot_diameter_small: float     # m, small dot (bit 0); 0 on a hollow board
    code_str: str                 # normalised code: rows of 0/1 joined by newlines
    min_block: int | None = None  # None: the code reaches no default block size (see codes.default_min_block)
    source: str = "code"
    default_min_block: int | None = None   # the code's own margin-3 block, kept for checks
    code_kind: str = "size"       # size | hollow
    hole_diameter: float = 0.0    # m, hole of the ring dots (bit 1) on a hollow board; 0 on a size board

    def __post_init__(self):
        code = self.code
        if code.shape != (self.rows, self.cols):
            raise ValueError(f"code is {code.shape[0]} x {code.shape[1]}, board is {self.rows} x {self.cols}")
        if min(self.rows, self.cols) < 3 or self.rows * self.cols < 12:
            raise ValueError(f"coded dot board {self.rows} x {self.cols}: the detector needs at least 3 rows, 3 columns "
                             "and 12 dots")
        if self.code_kind == "hollow":
            if self.dot_diameter_small:
                raise ValueError("a hollow coded dot board has one dot size: give hole_diameter, not dot_diameter_small")
            if not 0 < self.hole_diameter < self.dot_diameter < self.square_size:
                raise ValueError("hollow coded dot board needs 0 < hole_diameter < dot_diameter < square_size (metres; "
                                 "square_size is the full centre-to-centre spacing); got "
                                 f"{self.hole_diameter}, {self.dot_diameter}, {self.square_size}")
            ratio = self.hole_diameter / self.dot_diameter
            if not HOLE_RATIO[0] - HOLE_RATIO_SLACK <= ratio <= HOLE_RATIO[1] + HOLE_RATIO_SLACK:
                raise ValueError(f"hole_diameter is {ratio:.2f} of dot_diameter; the detector reads holes of "
                                 f"{HOLE_RATIO[0]} to {HOLE_RATIO[1]} of the dot")
        elif self.code_kind != "size":
            raise ValueError(f"code_kind {self.code_kind!r}: 'size' (large / small dots) or 'hollow' (solid / ring dots)")
        elif self.hole_diameter:
            raise ValueError("hole_diameter belongs to code_kind: hollow")
        elif not 0 < self.dot_diameter_small < self.dot_diameter < self.square_size:
            raise ValueError("coded dot board needs 0 < dot_diameter_small < dot_diameter < square_size (metres; "
                             "square_size is the full centre-to-centre spacing); got "
                             f"{self.dot_diameter_small}, {self.dot_diameter}, {self.square_size}")
        if self.min_block is not None and not 3 <= self.min_block <= min(self.rows, self.cols):
            raise ValueError(f"min_block {self.min_block} must be in 3..{min(self.rows, self.cols)}")

    @property
    def code(self) -> np.ndarray:
        return codes.parse_code(self.code_str)

    @property
    def num_points(self) -> int:
        return self.rows * self.cols

    def points_m(self) -> np.ndarray:
        """N x 3 board points in metres, row-major ids (id = r * cols + c)."""
        r, c = np.divmod(np.arange(self.num_points), self.cols)
        return np.column_stack([c * self.square_size, r * self.square_size, np.zeros(self.num_points)])

    @classmethod
    def from_board_config(cls, bc) -> "CodedDotboardSpec":
        """From a parsed BoardConfig (board_type coded_dotboard). A preset sets rows, cols and sizes itself."""
        kind = getattr(bc, "code_kind", "size")
        if kind == "hollow" and bc.calibu_preset is not None:
            raise ValueError("a calibu_preset is a size-code board; a hollow board gives its code inline, by file or by seed")
        rows, cols = bc.rows, bc.cols
        s, dl, ds = bc.square_size, bc.dot_diameter, bc.dot_diameter_small
        if bc.calibu_preset is not None:
            from mvis.boards._calibu_presets import PRESETS
            if bc.calibu_preset not in PRESETS:
                raise ValueError(f"calibu_preset {bc.calibu_preset!r}: one of {', '.join(PRESETS)}")
            p = PRESETS[bc.calibu_preset]
            # sizes always from the preset; a print at another scale gives its code inline instead
            rows, cols, s, dl, ds = p["rows"], p["cols"], p["spacing"], p["dot_diameter"], p["dot_diameter_small"]
            code, source = codes.parse_code(p["bits"]), f"calibu_preset {bc.calibu_preset}"
        elif bc.calibu_seed is not None:
            code, source = codes.mt19937_bits(int(bc.calibu_seed), rows, cols), f"calibu_seed {bc.calibu_seed}"
        elif bc.pattern_file is not None:
            code, source = codes.parse_code(Path(bc.pattern_file).read_text(encoding="utf-8"), rows, cols), "pattern_file"
        elif bc.code is not None:
            code, source = codes.parse_code(bc.code, rows, cols), "code"
        else:
            raise ValueError("coded dot board without a code source")
        default = codes.default_min_block(code)
        mb = bc.min_block if bc.min_block is not None else default
        return cls(rows, cols, s, dl, ds, codes.code_to_str(code), mb, source, default, kind,
                   getattr(bc, "hole_diameter", 0.0))
