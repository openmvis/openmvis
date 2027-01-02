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
"""Read a Calibu-style coded dot board from its print file (PDF, EPS or SVG) and turn it into an MVIS board block.

Clean reimplementation from the file formats (no Calibu code). Reads the filled black circles only, so Calibu's
id bar (rectangles), crosshairs (strokes) and text are ignored, as are our own scale bars, ticks and ruler marks:
- EPS: Calibu's `x y r 0 360 arc closepath ... fill`, in user space (RandomGrid's `270 rotate` is not applied, so
  the board reads in its own orientation; scale never comes from Calibu's text, whose labels are off);
- SVG: `<circle cx cy r>` with black fill, in mm (or user units with a viewBox in mm);
- PDF: filled closed paths of curves (a disc as four Beziers) in the page content, with `cm` and /Rotate applied;
  Flate streams inflated; form XObjects refused ("export SVG or EPS, or give the seed").
The circles must form a full rectangular grid (x and y spacing within 0.5 %, every centre within 2 % of the
spacing from the lattice) with exactly two dot sizes (each within 2 %, ratio at least 1.2); anything else is refused.
Row 0 is the top row as printed; bit 1 = large dot.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PT_PER_M = 72 / 0.0254


@dataclass(frozen=True)
class CalibuTarget:
    rows: int
    cols: int
    bits: np.ndarray            # rows x cols, 1 = large dot
    spacing: float              # m, centre to centre
    dot_diameter: float         # m, large
    dot_diameter_small: float   # m
    fmt: str


def read_calibu(path) -> CalibuTarget:
    data = Path(path).read_bytes()
    if data.startswith(b"%PDF"):
        circles, fmt = _pdf_circles(data), "pdf"
    elif data.lstrip().startswith(b"%!PS"):
        circles, fmt = _eps_circles(data.decode("latin-1")), "eps"
    elif b"<svg" in data[:4096]:
        circles, fmt = _svg_circles(data.decode("utf-8", "replace")), "svg"
    else:
        raise ValueError(f"{path}: not a PDF, EPS or SVG file")
    return _grid(circles, fmt)


# ---- EPS ------------------------------------------------------------------------------------------------------
_ARC = re.compile(r"(-?[\d.]+(?:e-?\d+)?)\s+(-?[\d.]+(?:e-?\d+)?)\s+([\d.]+(?:e-?\d+)?)\s+0\s+360\s+arc\s+closepath\s+"
                  r"([\d.]+)\s+setgray\s+fill")


def _eps_circles(text: str) -> list:
    """(x, y_down, r) in metres from Calibu's arcs, user space."""
    if re.search(r"\b(scale|concat|setmatrix)\b", text):
        raise ValueError("EPS: scales its drawing (scale/concat/setmatrix), so sizes cannot be read as written; "
                         "re-export without transforms, or give the seed")
    out = [(float(x) / PT_PER_M, -float(y) / PT_PER_M, float(r) / PT_PER_M)
           for x, y, r, g in _ARC.findall(text) if float(g) < 0.5]
    if not out:
        raise ValueError("EPS: no filled arcs (x y r 0 360 arc closepath ... fill) found")
    return out


# ---- SVG ------------------------------------------------------------------------------------------------------
_UNIT_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4, "pt": 25.4 / 72}


def _svg_len(v: str, user_mm: float | None) -> float:
    m = re.fullmatch(r"\s*(-?[\d.]+(?:e-?\d+)?)\s*([a-z]*)\s*", v)
    if not m:
        raise ValueError(f"SVG: cannot read length {v!r}")
    num, unit = float(m.group(1)), m.group(2)
    if unit in _UNIT_MM:
        return num * _UNIT_MM[unit]
    if unit in ("", "px") and user_mm is not None and unit == "":
        return num * user_mm
    raise ValueError(f"SVG: length {v!r} has no physical unit (give mm, or a viewBox with a width in mm)")


def _svg_circles(text: str) -> list:
    if re.search(r"\btransform\s*=", text):
        raise ValueError("SVG: uses a transform, so sizes cannot be read as written; re-export without transforms, "
                         "or give the seed")
    root = re.search(r"<svg\b([^>]*)>", text)
    attrs = dict(re.findall(r'([\w:-]+)="([^"]*)"', root.group(1))) if root else {}
    user_mm = None
    if "viewBox" in attrs and attrs.get("width", "").endswith("mm"):
        user_mm = float(attrs["width"][:-2]) / float(attrs["viewBox"].split()[2])
    out = []
    for tag in re.findall(r"<circle\b([^>]*)/?>", text):
        a = dict(re.findall(r'([\w:-]+)="([^"]*)"', tag))
        if a.get("fill", "black").lower() not in ("black", "#000", "#000000"):
            continue
        out.append(tuple(_svg_len(a[k], user_mm) / 1000 for k in ("cx", "cy", "r")))
    if not out:
        raise ValueError("SVG: no black circles found")
    return out


# ---- PDF ------------------------------------------------------------------------------------------------------
def _pdf_objects(data: bytes) -> dict:
    objs = {}
    for m in re.finditer(rb"(\d+)\s+0\s+obj(.*?)endobj", data, re.S):
        objs[int(m.group(1))] = m.group(2)
    return objs


def _stream(obj: bytes) -> bytes:
    m = re.search(rb"stream\r?\n(.*?)\r?\n?endstream", obj, re.S)     # some writers put no newline before endstream
    if not m:
        return b""
    raw = m.group(1)
    if b"/FlateDecode" in obj.split(b"stream", 1)[0]:
        raw = zlib.decompressobj().decompress(raw)                     # tolerates bytes after the zlib data
    elif re.search(rb"/Filter", obj.split(b"stream", 1)[0]):
        raise ValueError("PDF: content uses a filter other than Flate; export SVG or EPS instead")
    return raw


_TOKEN = re.compile(rb"\((?:\\.|[^\\)])*\)|<<|>>|\[|\]|/[^\s/\[\]()<>]+|[-+]?(?:\d+\.?\d*|\.\d+)|[A-Za-z'\"*]+")


def _pdf_circles(data: bytes) -> list:
    objs = _pdf_objects(data)
    page = next((o for o in objs.values() if re.search(rb"/Type\s*/Page\b", o)), None)
    if page is None:
        raise ValueError("PDF: no page")
    rot = int(re.search(rb"/Rotate\s+(-?\d+)", page).group(1)) if re.search(rb"/Rotate\s+(-?\d+)", page) else 0
    c = re.search(rb"/Contents\s*(\[[^\]]*\]|\d+\s+0\s+R)", page)
    refs = [int(x) for x in re.findall(rb"(\d+)\s+0\s+R", c.group(1))] if c else []
    content = b"\n".join(_stream(objs[r]) for r in refs)
    out = []
    ctm, stack = np.eye(3), []
    gray, path, nums = 0.0, [], []
    for tok in _TOKEN.findall(content):
        if re.fullmatch(rb"[-+]?(?:\d+\.?\d*|\.\d+)", tok):
            nums.append(float(tok)); continue
        op = tok
        if op == b"q":
            stack.append((ctm.copy(), gray))
        elif op == b"Q":
            ctm, gray = stack.pop() if stack else (np.eye(3), 0.0)
        elif op == b"cm" and len(nums) >= 6:
            a, b, cc, d, e, f = nums[-6:]
            ctm = ctm @ np.array([[a, cc, e], [b, d, f], [0, 0, 1]])
        elif op in (b"g",) and nums:
            gray = nums[-1]
        elif op == b"rg" and len(nums) >= 3:
            gray = float(np.mean(nums[-3:]))
        elif op == b"k" and len(nums) >= 4:
            gray = 1 - min(1.0, nums[-1] + float(np.mean(nums[-4:-1])))
        elif op == b"m" and len(nums) >= 2:
            path.append(("m", nums[-2:]))
        elif op == b"c" and len(nums) >= 6:
            path.append(("c", nums[-6:]))
        elif op in (b"l", b"v", b"y", b"re"):
            path.append((op.decode(), nums[-2:]))
        elif op in (b"f", b"F", b"f*", b"b", b"B", b"b*", b"B*"):
            if gray < 0.5 and path and all(k in ("m", "c") for k, _ in path) and sum(k == "c" for k, _ in path) >= 4:
                pts = np.array([p for _, v in path for p in zip(v[0::2], v[1::2])])
                dev = (ctm @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :2]
                lo, hi = dev.min(0), dev.max(0)
                w, h = hi - lo
                if abs(w - h) <= 0.05 * max(w, h):
                    out.append(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (w + h) / 4))
            path = []
        elif op in (b"n", b"S", b"s", b"h"):
            if op != b"h":
                path = []
        elif op == b"Do":
            raise ValueError("PDF: the board sits in a form XObject; export SVG or EPS, or give the seed")
        if not re.fullmatch(rb"[-+]?(?:\d+\.?\d*|\.\d+)", tok):
            nums = []
    if not out:
        raise ValueError("PDF: no filled discs found")
    xy = np.array([(x, y) for x, y, _ in out])
    k = (rot // 90) % 4
    for _ in range(k):                              # /Rotate turns the page clockwise for viewing
        xy = np.column_stack([xy[:, 1], -xy[:, 0]])
    return [(x / PT_PER_M, -y / PT_PER_M, r / PT_PER_M) for (x, y), (_, _, r) in zip(xy, out)]


# ---- grid -----------------------------------------------------------------------------------------------------
def _grid(circles: list, fmt: str) -> CalibuTarget:
    c = np.array(circles, float)
    r = c[:, 2]
    order = np.sort(r)
    gap = np.argmax(np.diff(order)) if len(order) > 1 else 0
    if len(order) < 2 or order[gap + 1] / order[gap] < 1.2:
        raise ValueError("expected two dot sizes at least 1.2 apart")
    small, large = order[:gap + 1], order[gap + 1:]
    for g in (small, large):
        if g.max() / g.min() > 1.02:
            raise ValueError("dot sizes vary by more than 2 % within a size")
    xy = c[:, :2] - c[:, :2].min(0)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    s0 = float(np.median(d.min(1)))
    ij = np.round(xy / s0).astype(int)
    rows, cols = ij[:, 1].max() + 1, ij[:, 0].max() + 1
    if len(c) != rows * cols or len({tuple(v) for v in ij}) != len(c):
        raise ValueError(f"{len(c)} circles do not form a full {rows} x {cols} grid")
    sx = np.linalg.lstsq(np.column_stack([ij[:, 0], np.ones(len(c))]), xy[:, 0], rcond=None)[0][0]
    sy = np.linalg.lstsq(np.column_stack([ij[:, 1], np.ones(len(c))]), xy[:, 1], rcond=None)[0][0]
    if abs(sx / sy - 1) > 0.005:
        raise ValueError(f"x and y spacing differ by {100 * abs(sx / sy - 1):.2f} % (stretched print?)")
    s = (sx + sy) / 2
    fit = np.column_stack([ij[:, 0] * sx, ij[:, 1] * sy])
    res = np.abs(xy - fit - (xy - fit).mean(0)).max()
    if res > 0.02 * s:
        raise ValueError(f"a dot sits {res / s:.1%} of the spacing off the grid")
    bits = np.zeros((rows, cols), np.int8)
    thr = (small.max() + large.min()) / 2
    bits[ij[:, 1], ij[:, 0]] = (r > thr).astype(np.int8)
    return CalibuTarget(int(rows), int(cols), bits, float(s), float(2 * large.mean()), float(2 * small.mean()), fmt)


def board_block(t: CalibuTarget) -> dict:
    """The MVIS coded_dotboard block for a read target (code inline, board-layer D4)."""
    from mvis.boards import codes
    return {"board_type": "coded_dotboard", "rows": t.rows, "cols": t.cols, "square_size": round(t.spacing, 7),
            "dot_diameter": round(t.dot_diameter, 7), "dot_diameter_small": round(t.dot_diameter_small, 7),
            "code": codes.code_to_str(t.bits)}
