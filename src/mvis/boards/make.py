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
"""Make a board: its image for a screen (PNG, whole pixels) or for print (PDF, optionally SVG, true scale), and the
MVIS board file that goes with it (plus Kalibr's target file for a chessboard or an AprilGrid).

A recipe is a dict: {"type": ..., "cols": ..., "rows": ..., and either "screen": (W, H) with sizes in px, or
"print": page with sizes in metres}. A screen image gets a small grey text line in its margin (boards/caption.py)
unless the recipe says "caption": False. chessboard and charuco count SQUARES in cols/rows (the board file's
chessboard rows/cols are inner corners). `SHIPPED` holds the recipes of examples/boards; `make_shipped` writes them.
"""
from __future__ import annotations

from pathlib import Path

from mvis.boards import render_png as rp
from mvis.boards.check import ruler_distances
from mvis.boards.emit import MM_PER_PX_2560, board_block, dump_block, kalibr_block_yaml

DEFAULT_HOLE_RATIO = 0.5               # hollow coded board: hole over dot diameter when not given
ASSUMED_MM_PER_PX = 25.4 / 96          # when the screen's pixel pitch is not given
FILE_TYPE = {"apriltag": "aprilgrid"}  # file name prefix where it differs from board_type
NOTE = {"dotboard": "square_size is OpenCV's spacing: dots in a row are 2 x square_size apart.",
        "coded_dotboard": "square_size is the full centre-to-centre spacing; code row 0 is the top row, 1 = large dot.",
        "hollow": "square_size is the full centre-to-centre spacing; code row 0 is the top row, 1 = ring, 0 = solid dot.",
        "chessboard": "rows and cols count inner corners (squares - 1).",
        "charuco": "rows and cols count squares.",
        "apriltag": "Kalibr's AprilGrid: tag 0 at the bottom left, tag_spacing = gap / tag size."}
SPDX = ("SPDX-FileCopyrightText: 2026 Yulin Yang <contact@openmvis.com>", "SPDX-License-Identifier: GPL-3.0-only")


def _even(v: float) -> int:
    return 2 * int(round(v / 2))


def _screen(r: dict):
    """(image, info, code) for a screen recipe; sizes not given are fitted to the screen."""
    t, C, R = r["type"], r["cols"], r["rows"]
    W, H = r["screen"]
    if t == "dotboard":
        s = r.get("spacing_px") or rp.fit_dotboard_spacing(C, R, W, H)
        d = r.get("dot_px") or round(rp.DOT_RATIO * s)
        mark = rp.bold_mark_px(d) if r.get("bold_marks") and d >= rp.MARK_MIN_DOT_PX else None
        img, info = rp.render_dotboard(C, R, W, H, s, d, r.get("marks", True), mark)
        return img, info, None
    if t == "coded_dotboard":
        s = r.get("spacing_px") or min(W // (C + 1), H // (R + 1))
        if r.get("code_kind") == "hollow":
            dot = r.get("dot_px") or r.get("large_px") or _even(0.64 * s)
            hole = r.get("hole_px") or rp.hole_px_for(dot, r.get("hole_ratio", DEFAULT_HOLE_RATIO))
            return (*rp.render_hollow_dotboard(r["code"], s, dot, hole, W, H, r.get("marks", True)), r["code"])
        large, small = r.get("large_px") or _even(0.64 * s), r.get("small_px") or _even(0.4 * s)
        code = r["code"]
        marks = r.get("marks", True) and bool(code[0, 0] and code[0, -1] and code[-1, 0])
        img, info = rp.render_coded_dotboard(code, s, large, small, W, H, marks)
        return img, info, code
    if t == "chessboard":
        return (*rp.render_chessboard(C, R, W, H, r.get("square_px"), r.get("allow_ambiguous", False)), None)
    if t == "apriltag":
        return (*rp.render_aprilgrid(C, R, W, H, r.get("px_per_bit")), None)
    if t == "charuco":
        sq = r.get("square_px") or min(W // (C + 2), H // (R + 1))
        return (*rp.render_charuco(C, R, sq, r.get("marker_px") or int(0.75 * sq), r.get("aruco_dict", "DICT_5X5_250"),
                                   W, H, r.get("legacy", False)), None)
    if t == "aruco":
        m = r.get("marker_px") or int(min(W / (1.25 * C + 1), H / (1.25 * R + 1)))
        return (*rp.render_aruco_grid(C, R, m, r.get("separation_px") or m // 4, r.get("aruco_dict", "DICT_6X6_250"),
                                      W, H), None)
    raise ValueError(f"no screen board for {t!r}")


def _print_block(r: dict) -> dict:
    """The board block (metres) of a print recipe."""
    from mvis.boards import codes
    t, C, R = r["type"], r["cols"], r["rows"]

    def need(k):
        if r.get(k) is None:
            raise ValueError(f"a printed {t} needs --{k.replace('_', '-')} (metres)")
        return r[k]

    if t == "dotboard":
        s = need("square_size")
        return {"board_type": t, "rows": R, "cols": C, "square_size": s, "dot_diameter": r.get("dot_diameter") or 0.5 * s}
    if t == "coded_dotboard" and r.get("code_kind") == "hollow":
        s = need("square_size")
        d = r.get("dot_diameter") or round(0.64 * s, 7)
        return {"board_type": t, "code_kind": "hollow", "rows": R, "cols": C, "square_size": s, "dot_diameter": d,
                "hole_diameter": r.get("hole_diameter") or round(r.get("hole_ratio", DEFAULT_HOLE_RATIO) * d, 7),
                "code": codes.code_to_str(r["code"])}
    if t == "coded_dotboard":
        s = need("square_size")
        return {"board_type": t, "rows": R, "cols": C, "square_size": s,
                "dot_diameter": r.get("dot_diameter") or round(0.64 * s, 7),
                "dot_diameter_small": r.get("dot_diameter_small") or round(0.4 * s, 7),
                "code": codes.code_to_str(r["code"])}
    if t == "chessboard":
        return {"board_type": t, "rows": R - 1, "cols": C - 1, "square_size": need("square_size")}
    if t == "apriltag":
        return {"board_type": t, "rows": R, "cols": C, "tag_size": need("tag_size"), "tag_spacing": 0.3,
                "tag_family": "t36h11"}
    if t == "charuco":
        s = need("square_size")
        b = {"board_type": t, "rows": R, "cols": C, "square_size": s, "marker_size": r.get("marker_size") or 0.75 * s,
             "aruco_dict": r.get("aruco_dict", "DICT_5X5_250")}
        if r.get("legacy"):
            b["charuco_legacy"] = True
        return b
    if t == "aruco":
        m = need("marker_size")
        return {"board_type": t, "rows": R, "cols": C, "marker_size": m,
                "marker_separation": r.get("marker_separation") or 0.25 * m, "aruco_dict": r.get("aruco_dict", "DICT_6X6_250")}
    raise ValueError(f"no print board for {t!r}")


def _refuse_unreadable(block: dict) -> None:
    """Before any file is written: a hollow board MVIS would refuse to load (hole too small or too large)."""
    if block.get("code_kind") == "hollow":
        from mvis.boards.spec import CodedDotboardSpec
        CodedDotboardSpec(block["rows"], block["cols"], block["square_size"], block["dot_diameter"], 0.0,
                          str(block["code"]), code_kind="hollow", hole_diameter=block["hole_diameter"])


def make_board(r: dict, out, version: str | None = None, spdx: bool = False) -> list:
    """Write the files of one recipe into `out`; returns their paths."""
    from mvis.boards.render_vector import _summary, write_pdf, write_svg
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kind = FILE_TYPE.get(r["type"], r["type"])
    head, paths = list(SPDX) if spdx else [], []
    if "screen" in r:
        import cv2
        W, H = r["screen"]
        name = r.get("name") or f"{kind}_{r['cols']}x{r['rows']}_{W}x{H}"
        img, info, code = _screen(r)
        mm = r.get("mm_per_px")
        block = board_block(info, mm or ASSUMED_MM_PER_PX, code)
        _refuse_unreadable(block)
        if r.get("caption", True):     # text in the white margin only: the pattern's pixels stay as rendered
            from mvis.boards.caption import caption_parts, draw_caption
            draw_caption(img, caption_parts(info, name))
        old = cv2.imread(str(out / f"{name}.png"), cv2.IMREAD_GRAYSCALE) if (out / f"{name}.png").exists() else None
        if old is None or old.shape != img.shape or (old != img).any():      # same pixels: keep the file's bytes
            cv2.imwrite(str(out / f"{name}.png"), img)
        paths.append(out / f"{name}.png")
        head.append(_summary(block))
        if mm:
            head.append(f"For {name}.png shown at 100 % full screen (no OS scaling) on a {W}x{H} monitor with a "
                        f"{mm} mm pixel pitch.")
        else:
            head.append(f"SIZES NOT MEASURED: they assume {ASSUMED_MM_PER_PX:.4f} mm per pixel (96 dpi). Show {name}.png "
                        "full screen, measure, then rescale as below.")
    else:
        name = r.get("name") or f"{kind}_{r['cols']}x{r['rows']}_{r['print']}"
        block = _print_block(r)
        _refuse_unreadable(block)
        write_pdf(out / f"{name}.pdf", block, r["print"], r.get("marks", True), version)
        paths.append(out / f"{name}.pdf")
        if r.get("svg"):
            write_svg(out / f"{name}.svg", block, r["print"], r.get("marks", True), version)
            paths.append(out / f"{name}.svg")
        head += [_summary(block), f"For {name}.pdf printed at 100 % (actual size, no 'fit to page')."]
    a, d, what = ruler_distances(block)
    head.append(f"Ruler check: {1000 * a:.1f} mm across, {1000 * d:.1f} mm down ({what}).")
    head.append(f"If yours differ: mvis board check {name}_mvis.yaml --measured ACROSS,DOWN  (mm) prints the rescaled block.")
    note = "hollow" if block.get("code_kind") == "hollow" else block["board_type"]
    if note in NOTE:
        head.append(NOTE[note])
    (out / f"{name}_mvis.yaml").write_text(dump_block(block, head), encoding="utf-8")
    paths.append(out / f"{name}_mvis.yaml")
    if block["board_type"] in ("chessboard", "apriltag"):
        (out / f"{name}_kalibr.yaml").write_text("".join(f"# {h}\n" for h in (SPDX if spdx else ())) + kalibr_block_yaml(block), encoding="utf-8")
        paths.append(out / f"{name}_kalibr.yaml")
    return paths


_S = {"screen": (2560, 1440), "mm_per_px": MM_PER_PX_2560}
SHIPPED = [
    {"type": "dotboard", "cols": 5, "rows": 7, **_S},
    {"type": "dotboard", "cols": 5, "rows": 7, "spacing_px": 191, "dot_px": 172, "bold_marks": True,
     "name": "dotboard_5x7_big_2560x1440", **_S},
    {"type": "chessboard", "cols": 10, "rows": 7, **_S},
    {"type": "apriltag", "cols": 6, "rows": 6, **_S},
    {"type": "charuco", "cols": 14, "rows": 9, **_S},
    {"type": "dotboard", "cols": 5, "rows": 7, "print": "A4", "square_size": 0.02, "dot_diameter": 0.01},
    {"type": "dotboard", "cols": 5, "rows": 7, "print": "A4", "square_size": 0.019, "dot_diameter": 0.017,
     "name": "dotboard_5x7_big_A4"},
    {"type": "chessboard", "cols": 10, "rows": 7, "print": "A4", "square_size": 0.018},
    {"type": "apriltag", "cols": 6, "rows": 6, "print": "A3", "tag_size": 0.025},
    {"type": "charuco", "cols": 14, "rows": 9, "print": "A3", "square_size": 0.02, "marker_size": 0.015},
    # coded dot boards: "own" names the shipped code (cols x rows); large and small dots about 0.65 and 0.41 of the spacing
    {"type": "coded_dotboard", "own": "20x11", "spacing_px": 120, "large_px": 76, "small_px": 48, **_S},
    {"type": "coded_dotboard", "own": "15x8", "spacing_px": 165, "large_px": 108, "small_px": 68, **_S},
    {"type": "coded_dotboard", "own": "12x7", "spacing_px": 205, "large_px": 136, "small_px": 84, **_S},
    # hollow coded dot board: one dot size, a white hole is the other code value
    {"type": "coded_dotboard", "own": "12x7", "code_kind": "hollow", "spacing_px": 180, "dot_px": 116, "hole_px": 58,
     "name": "coded_dotboard_hollow_12x7_2560x1440", **_S},
    {"type": "coded_dotboard", "own": "20x11", "print": "A3", "square_size": 0.018},
    {"type": "coded_dotboard", "own": "15x8", "print": "A3", "square_size": 0.024},
    {"type": "coded_dotboard", "own": "12x7", "print": "A3", "square_size": 0.03},
    {"type": "coded_dotboard", "own": "12x7", "code_kind": "hollow", "print": "A3", "square_size": 0.03,
     "name": "coded_dotboard_hollow_12x7_A3"},
    # two more sizes as hollow boards: the size boards' spacing and large dot, hole half the dot
    *({"type": "coded_dotboard", "code_kind": "hollow", "own": own, "spacing_px": s, "dot_px": d,
       "name": f"coded_dotboard_hollow_{own}_2560x1440", **_S}
      for own, s, d in (("20x11", 120, 76), ("15x8", 165, 108))),
    *({"type": "coded_dotboard", "code_kind": "hollow", "own": own, "print": "A3", "square_size": s,
       "name": f"coded_dotboard_hollow_{own}_A3"}
      for own, s in (("20x11", 0.018), ("15x8", 0.024))),
]


def make_shipped(out) -> list:
    """Every file of examples/boards except its README (PDF, YAML: the same bytes; PNG: the same pixels)."""
    from mvis.boards import codes
    paths = []
    for r in SHIPPED:
        if "own" in r:
            code = codes.own_code(r["own"])
            r = {**r, "code": code, "rows": code.shape[0], "cols": code.shape[1]}
        paths += make_board(r, out, spdx=True)
    return paths
