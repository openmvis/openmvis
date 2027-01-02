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
"""What the generator writes next to a board image: the MVIS `board:` block (metres), as YAML, and Kalibr's
target file where Kalibr has one. Screen sizes in metres come from the screen's pixel pitch (mm per px)."""
from __future__ import annotations

import yaml

from mvis.boards import codes

MM_PER_PX_2560 = 0.2716875     # the 27-inch 2560 x 1440 monitor the shipped screen boards are drawn for


class _Literal(str):
    """A multi-line string YAML writes as a `|` block (one code row per line)."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(_Literal, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style="|"))


def _m(px: float, mm_per_px: float) -> float:
    return round(px * mm_per_px / 1000, 7)


def board_block(info: dict, mm_per_px: float, code=None) -> dict:
    """The MVIS board block for a rendered board (render_png info), sizes in metres."""
    bt = info["board_type"]
    if bt == "dotboard":
        return {"board_type": "dotboard", "rows": info["rows"], "cols": info["cols"],
                "square_size": _m(info["spacing_px"], mm_per_px), "dot_diameter": _m(info["dot_px"], mm_per_px)}
    if bt == "coded_dotboard":
        if code is None:
            raise ValueError("a coded dot board block needs its code")
        if info.get("code_kind") == "hollow":
            return {"board_type": "coded_dotboard", "code_kind": "hollow", "rows": info["rows"], "cols": info["cols"],
                    "square_size": _m(info["spacing_px"], mm_per_px), "dot_diameter": _m(info["large_px"], mm_per_px),
                    "hole_diameter": _m(info["hole_px"], mm_per_px), "code": _Literal(codes.code_to_str(code))}
        return {"board_type": "coded_dotboard", "rows": info["rows"], "cols": info["cols"],
                "square_size": _m(info["spacing_px"], mm_per_px), "dot_diameter": _m(info["large_px"], mm_per_px),
                "dot_diameter_small": _m(info["small_px"], mm_per_px), "code": _Literal(codes.code_to_str(code))}
    if bt == "chessboard":       # rows/cols count INNER corners
        return {"board_type": "chessboard", "rows": info["rows"], "cols": info["cols"],
                "square_size": _m(info["square_px"], mm_per_px)}
    if bt == "apriltag":
        return {"board_type": "apriltag", "rows": info["rows"], "cols": info["cols"],
                "tag_size": _m(info["tag_px"], mm_per_px), "tag_spacing": 0.3, "tag_family": "t36h11"}
    if bt == "charuco":          # rows/cols count SQUARES
        out = {"board_type": "charuco", "rows": info["rows"], "cols": info["cols"],
               "square_size": _m(info["square_px"], mm_per_px), "marker_size": _m(info["marker_px"], mm_per_px),
               "aruco_dict": info["aruco_dict"]}
        if info.get("legacy"):
            out["charuco_legacy"] = True
        return out
    if bt == "aruco":
        return {"board_type": "aruco", "rows": info["rows"], "cols": info["cols"],
                "marker_size": _m(info["marker_px"], mm_per_px),
                "marker_separation": _m(info["separation_px"], mm_per_px), "aruco_dict": info["aruco_dict"]}
    raise ValueError(f"no board block for {bt!r}")


def dump_block(block: dict, head=()) -> str:
    """A board block as YAML under `board:`, a coded board's code as a literal block, after comment lines."""
    b = dict(block)
    if b.get("code") is not None:
        b["code"] = _Literal(codes.code_to_str(codes.parse_code(b["code"])))
    body = yaml.dump({"board": b}, Dumper=_Dumper, sort_keys=False, default_flow_style=False)
    return "".join(f"# {h}\n" for h in head) + body


def kalibr_yaml(info: dict, mm_per_px: float) -> str:
    """Kalibr's target file for a rendered chessboard or AprilGrid."""
    return kalibr_block_yaml(board_block(info, mm_per_px))


def kalibr_block_yaml(b: dict) -> str:
    """Kalibr's target file for a chessboard (inner corners) or an AprilGrid block; other boards have none."""
    if b["board_type"] == "chessboard":
        return (f"target_type: 'checkerboard'\ntargetCols: {b['cols']}\ntargetRows: {b['rows']}\n"
                f"rowSpacingMeters: {b['square_size']}\ncolSpacingMeters: {b['square_size']}\n")
    if b["board_type"] == "apriltag":
        return (f"target_type: 'aprilgrid'\ntagCols: {b['cols']}\ntagRows: {b['rows']}\n"
                f"tagSize: {b['tag_size']}\ntagSpacing: {b['tag_spacing']}\n")
    raise ValueError(f"Kalibr has no target file for {b['board_type']!r}")
