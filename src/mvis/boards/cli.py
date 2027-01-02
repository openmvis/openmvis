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
"""`mvis board`: make, check and import calibration boards.

    mvis board list
    mvis board make TYPE --cols C --rows R --screen WxH [--mm-per-px P] [sizes in px] [--out DIR]
    mvis board make TYPE --cols C --rows R --print A4 [sizes in metres] [--svg] [--out DIR]
    mvis board make --shipped DIR
    mvis board check BOARD.yaml [--measured ACROSS[,DOWN]] [--image FRAME.png]
    mvis board import-calibu FILE.pdf|.eps|.svg [--out DIR]
    mvis board code tables (--code own:20x11 | --code-file F | --calibu-seed N --rows R --cols C | --calibu-preset P)
    mvis board code search --rows R --cols C [--seed 7] [--out F]

TYPE is dotboard, coded_dotboard, chessboard, apriltag, charuco or aruco. chessboard and charuco count squares
in --cols/--rows. Sizes left out are fitted (screen) or derived (print: dot 0.5, marker 0.75 of the spacing).
BOARD.yaml is a file with a `board:` block (a board file or a whole run config).
"""
from __future__ import annotations

import sys
from pathlib import Path


def add_board_subparser(subparsers) -> None:
    p = subparsers.add_parser("board", help="Make, check and import calibration boards")
    sub = p.add_subparsers(dest="board_action", required=True)

    sub.add_parser("list", help="board types, shipped codes and presets")

    m = sub.add_parser("make", help="write a board image (screen PNG or print PDF) and its MVIS board file")
    m.add_argument("type", nargs="?", choices=["dotboard", "coded_dotboard", "chessboard", "apriltag", "charuco", "aruco"])
    m.add_argument("--shipped", metavar="DIR", help="write every board of examples/boards into DIR")
    m.add_argument("--screen", metavar="WxH", help="screen size in pixels, e.g. 2560x1440")
    m.add_argument("--mm-per-px", type=float, help="the screen's pixel pitch; without it the sizes are marked not measured")
    m.add_argument("--print", dest="page", metavar="PAGE", help="A4 ... A0, letter, tabloid, or WxH in mm")
    m.add_argument("--svg", action="store_true", help="print: also write an SVG")
    m.add_argument("--out", default=".")
    m.add_argument("--name", help="file name stem (default <type>_<cols>x<rows>_<screen or page>)")
    _add_code_source(m)
    for k in ("spacing-px", "dot-px", "large-px", "small-px", "hole-px", "square-px", "marker-px", "separation-px",
              "px-per-bit"):
        m.add_argument(f"--{k}", type=int)
    for k in ("square-size", "dot-diameter", "dot-diameter-small", "hole-diameter", "tag-size", "marker-size", "marker-separation"):
        m.add_argument(f"--{k}", type=float, help="metres (print)")
    m.add_argument("--code-kind", choices=["size", "hollow"], default="size",
                   help="coded_dotboard: size (large / small dots) or hollow (solid / ring dots, one size)")
    m.add_argument("--hole-ratio", type=float, help="hollow: hole over dot diameter (default 0.5)")
    m.add_argument("--aruco-dict")
    m.add_argument("--legacy", action="store_true", help="charuco: the layout of OpenCV before 4.6")
    m.add_argument("--no-marks", action="store_true", help="dot boards: no ruler marks")
    m.add_argument("--no-caption", action="store_true", help="screen: no small text line in the margin")
    m.add_argument("--bold-marks", action="store_true", help="dotboard on a screen: bolder ruler marks")
    m.add_argument("--allow-ambiguous", action="store_true", help="chessboard: allow odd x odd or even x even squares")

    c = sub.add_parser("check", help="check a board file; rescale it from a ruler measurement; try it on an image")
    c.add_argument("board", help="YAML with a `board:` block")
    c.add_argument("--measured", metavar="ACROSS[,DOWN]",
                   help="measured ruler distance(s) in mm: prints the board block with its sizes rescaled")
    c.add_argument("--image", help="a photo or the board image: report which points MVIS finds")

    i = sub.add_parser("import-calibu", help="read a Calibu-style board PDF, EPS or SVG into an MVIS board file")
    i.add_argument("file")
    i.add_argument("--out", default=".", help="folder for <name>_mvis.yaml (default: here)")

    k = sub.add_parser("code", help="coded dot board codes: uniqueness tables, search")
    k.add_argument("code_action", choices=["tables", "search"])
    _add_code_source(k)
    k.add_argument("--seed", type=int, default=7, help="search: random seed (default 7)")
    k.add_argument("--out", help="search: write the code here")

    p.set_defaults(func=run_board_command)


def _add_code_source(p) -> None:
    p.add_argument("--code", metavar="own:NAME", help="a shipped code, e.g. own:20x11")
    p.add_argument("--code-file", help="a text file of 0/1 rows")
    p.add_argument("--calibu-seed", type=int)
    p.add_argument("--calibu-preset")
    p.add_argument("--rows", type=int)
    p.add_argument("--cols", type=int)


def _code_from_args(args):
    """(code, label) from exactly one of --code, --code-file, --calibu-seed, --calibu-preset."""
    from mvis.boards import codes
    given = [k for k in ("code", "code_file", "calibu_seed", "calibu_preset") if getattr(args, k, None) is not None]
    if len(given) != 1:
        raise ValueError("give exactly one of --code, --code-file, --calibu-seed, --calibu-preset")
    if args.code is not None:
        if not args.code.startswith("own:"):
            raise ValueError("--code takes own:NAME (shipped: " + ", ".join(codes.OWN_CODES) + ")")
        return codes.own_code(args.code[4:]), args.code
    if args.code_file is not None:
        return codes.parse_code(Path(args.code_file).read_text(encoding="utf-8")), args.code_file
    if args.calibu_seed is not None:
        if not args.rows or not args.cols:
            raise ValueError("--calibu-seed needs --rows and --cols")
        return codes.mt19937_bits(args.calibu_seed, args.rows, args.cols), f"calibu_seed {args.calibu_seed}"
    from mvis.boards._calibu_presets import PRESETS
    if args.calibu_preset not in PRESETS:
        raise ValueError(f"--calibu-preset: one of {', '.join(PRESETS)}")
    return codes.parse_code(PRESETS[args.calibu_preset]["bits"]), f"calibu_preset {args.calibu_preset}"


def run_board_command(args) -> int:
    try:
        return {"list": _list, "make": _make, "check": _check, "import-calibu": _import_calibu, "code": _code}[args.board_action](args)
    except (ValueError, OSError) as e:
        print(f"mvis board {args.board_action}: {e}", file=sys.stderr)
        return 2


def _list(args) -> int:
    from mvis.boards import codes
    from mvis.boards._calibu_presets import PRESETS
    from mvis.boards.check import LENGTH_FIELDS
    print("board types (lengths in metres):")
    for bt, fields in LENGTH_FIELDS.items():
        print(f"  {bt:15s} {', '.join(fields)}")
    from mvis.boards.make import SHIPPED
    with_board = {r.get("own") for r in SHIPPED}
    print("shipped coded dot board codes (--code own:NAME):")
    for n in codes.OWN_CODES:
        c = codes.own_code(n)
        note = "" if n in with_board else " (code only, no shipped board)"
        print(f"  own:{n:6s} {c.shape[0]} rows x {c.shape[1]}, min_block {codes.default_min_block(c)}{note}")
    print("Calibu presets (calibu_preset):")
    for n, p in PRESETS.items():
        print(f"  {n:7s} {p['rows']} rows x {p['cols']}, spacing {1000 * p['spacing']:.2f} mm, "
              f"dots {1000 * p['dot_diameter']:.2f} / {1000 * p['dot_diameter_small']:.2f} mm")
    return 0


def _make(args) -> int:
    from mvis import __version__
    from mvis.boards.make import make_board, make_shipped
    if args.shipped:
        paths = make_shipped(args.shipped)
        print(f"wrote {len(paths)} files into {args.shipped}")
        return 0
    if not args.type:
        raise ValueError("give a board type, or --shipped DIR")
    if bool(args.screen) == bool(args.page):
        raise ValueError("give one of --screen WxH or --print PAGE")
    r = {"type": args.type, "marks": not args.no_marks, "caption": not args.no_caption}
    if args.type == "coded_dotboard":
        r["code"], _ = _code_from_args(args)
        r["rows"], r["cols"] = r["code"].shape
        if args.calibu_preset and args.page and args.square_size is None:
            from mvis.boards._calibu_presets import PRESETS
            p = PRESETS[args.calibu_preset]
            r.update(square_size=p["spacing"], dot_diameter=p["dot_diameter"], dot_diameter_small=p["dot_diameter_small"])
    else:
        if not args.rows or not args.cols:
            raise ValueError("give --cols and --rows")
        r["rows"], r["cols"] = args.rows, args.cols
    if args.code_kind == "hollow":
        if args.type != "coded_dotboard" or args.calibu_preset:
            raise ValueError("--code-kind hollow is for a coded_dotboard with its own code (not a Calibu preset)")
        if args.small_px is not None or args.dot_diameter_small is not None:
            raise ValueError("a hollow board has one dot size: --dot-px / --dot-diameter and a hole, no small dot")
        r["code_kind"] = "hollow"
    elif args.hole_px is not None or args.hole_diameter is not None or args.hole_ratio is not None:
        raise ValueError("a hole needs --code-kind hollow")
    for k in ("spacing_px", "dot_px", "large_px", "small_px", "hole_px", "hole_ratio", "square_px", "marker_px",
              "separation_px", "px_per_bit", "square_size", "dot_diameter", "dot_diameter_small", "hole_diameter", "tag_size", "marker_size", "marker_separation",
              "aruco_dict", "name", "mm_per_px"):
        if getattr(args, k) is not None:
            r[k] = getattr(args, k)
    for k in ("legacy", "bold_marks", "allow_ambiguous", "svg"):
        if getattr(args, k):
            r[k] = True
    if args.screen:
        try:
            r["screen"] = tuple(int(v) for v in args.screen.lower().split("x"))
            assert len(r["screen"]) == 2
        except (ValueError, AssertionError):
            raise ValueError(f"--screen {args.screen!r}: give WxH in pixels, e.g. 2560x1440") from None
    else:
        r["print"] = args.page
    for p in make_board(r, args.out, version=__version__):
        print(f"wrote {p}")
    if args.screen and args.mm_per_px is None:
        print("sizes are not measured: show the image full screen, measure, then `mvis board check ... --measured`")
    return 0


def _load_board(path: str):
    """(parsed BoardConfig, raw board block) from a YAML with a `board:` block."""
    import yaml
    from mvis.core.config import BoardConfig
    from mvis.core.config_parser import _parse_dataclass
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("board"), dict):
        raise ValueError(f"{path}: no `board:` block")
    raw = data["board"]
    return _parse_dataclass(raw, BoardConfig, "board"), raw


def _resolved_block(bc, raw: dict) -> dict:
    """The board block with what the checks and the ruler need: a coded board with its code inline and its sizes."""
    block = {k: v for k, v in raw.items() if k != "detection"}
    block.setdefault("board_type", "chessboard")
    block.setdefault("rows", bc.rows)
    block.setdefault("cols", bc.cols)
    from mvis.boards.check import LENGTH_FIELDS
    for k in LENGTH_FIELDS.get(block["board_type"], ()) + (("tag_spacing",) if block["board_type"] == "apriltag" else ()):
        block.setdefault(k, getattr(bc, k))          # a size left out: the value MVIS will use
    if block["board_type"] == "coded_dotboard":
        from mvis.boards import codes
        from mvis.boards.spec import CodedDotboardSpec
        sp = CodedDotboardSpec.from_board_config(bc)
        hollow = sp.code_kind == "hollow"
        block = {"board_type": "coded_dotboard", **({"code_kind": "hollow"} if hollow else {}), "rows": sp.rows,
                 "cols": sp.cols, "square_size": sp.square_size, "dot_diameter": sp.dot_diameter,
                 **({"hole_diameter": sp.hole_diameter} if hollow else {"dot_diameter_small": sp.dot_diameter_small}),
                 "code": codes.code_to_str(sp.code)}
    return block


def _check(args) -> int:
    from mvis.boards.check import rescale, ruler_distances, validate_board
    from mvis.boards.emit import dump_block, kalibr_block_yaml
    bc, raw = _load_board(args.board)
    findings = validate_board(bc, raw)
    for f in findings:
        print(f"[{f.status}] {f.id}: {f.message}")
    block = _resolved_block(bc, raw)
    across, down, what = ruler_distances(block)
    print(f"ruler: {1000 * across:.1f} mm across, {1000 * down:.1f} mm down ({what})")
    status = 1 if any(f.status == "fail" for f in findings) else 0
    if args.measured:
        m = tuple(float(v) for v in args.measured.split(","))
        new = rescale(block, m if len(m) > 1 else m[0])
        print(f"\nrescaled from the measured {args.measured} mm:")
        print(dump_block(new), end="")
        if new["board_type"] in ("chessboard", "apriltag"):
            print("\nKalibr target:\n" + kalibr_block_yaml(new), end="")
    if args.image:
        status = max(status, _check_image(bc, args.image))
    return status


def _check_image(bc, image: str) -> int:
    import cv2
    import numpy as np
    from mvis.detection.board_factory import create_board
    img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read image {image}")
    board = create_board(bc)                     # coded_dotboard: raises "detector not in this MVIS yet"
    obs = board.detect(img)
    n = board.num_points()
    ids = sorted(o.point_id for o in obs)
    print(f"image {image}: {len(ids)} of {n} points found")
    if len(ids) < 4:
        return 1
    missing = sorted(set(range(n)) - set(ids))
    if missing:
        print(f"  missing ids: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
    uv = np.array([o.pixel for o in obs], float)
    xy = np.array([board.point_3d(o.point_id)[:2] for o in obs], float)
    res = min(_similarity_residual(xy * sign, uv) for sign in ((1, 1), (1, -1)))    # some boards use a y-up frame
    print(f"  largest distance from a scaled, turned copy of the board: {res:.2f} px (perspective adds to this)")
    return 0 if len(ids) == n else 1


def _similarity_residual(xy, uv) -> float:
    """Largest residual (px) of the best shift + turn + scale from board points to image points."""
    import numpy as np
    z, w = xy[:, 0] + 1j * xy[:, 1], uv[:, 0] + 1j * uv[:, 1]
    zc, wc = z - z.mean(), w - w.mean()
    a = (np.conj(zc) @ wc) / (np.conj(zc) @ zc)
    return float(np.abs(wc - a * zc).max())


def _import_calibu(args) -> int:
    from mvis.boards import codes
    from mvis.boards.calibu_file import board_block, read_calibu
    from mvis.boards.emit import dump_block
    t = read_calibu(args.file)
    block = board_block(t)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(args.file).stem}_mvis.yaml"
    mb = codes.default_min_block(t.bits)
    head = [f"Read from {Path(args.file).name} ({t.fmt}): {t.rows} rows x {t.cols} dots, 1 = large dot, row 0 the top row as printed.",
            "Sizes are the file's own; measure your print and rescale: mvis board check THIS.yaml --measured ACROSS,DOWN",
            f"Smallest block that identifies safely (min_block default): {mb} x {mb}" if mb else
            "No square block of this code reaches a 3-bit margin; one misread dot can give a wrong id."]
    path.write_text(dump_block(block, head), encoding="utf-8")
    print(f"wrote {path}: {t.rows} rows x {t.cols}, spacing {1000 * t.spacing:.3f} mm, dots "
          f"{1000 * t.dot_diameter:.3f} / {1000 * t.dot_diameter_small:.3f} mm, min_block {mb}")
    return 0


def _code(args) -> int:
    from mvis.boards import codes
    if args.code_action == "search":
        if not args.rows or not args.cols:
            raise ValueError("code search needs --rows and --cols")
        code = codes.search_code(args.rows, args.cols, seed=args.seed)
        label = f"searched {args.rows} x {args.cols}, seed {args.seed}"
        if args.out:
            Path(args.out).write_text(codes.code_to_str(code) + "\n", encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            print(codes.code_to_str(code))
    else:
        code, label = _code_from_args(args)
    print(f"{label}: {code.shape[0]} rows x {code.shape[1]}, {int(code.sum())} large of {code.size}")
    print("block   windows  min distance  exact twins  distance >= 2")
    shapes = [(k, m) for k, m in ((3, 3), (3, 4), (4, 4), (4, 5), (5, 5), (6, 6)) if k <= min(code.shape) and m <= max(code.shape)]
    for name, t in codes.code_tables(code, shapes).items():
        print(f"{name:7s} {t['windows']:7d}  {t['d_min']:12d}  {100 * t['duplicate']:10.1f}%  {100 * t['margin2']:12.1f}%")
    print(f"min_block default (every block >= {codes.MIN_MARGIN} bits apart): {codes.default_min_block(code)}")
    return 0
