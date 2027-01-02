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
"""Print layout and writers: a board at true scale on a page, as PDF and SVG.

`print_page(block, page)` puts the board centred on the page with a white quiet zone, two 100 mm scale bars (one
across, one down), corner ticks outside the quiet zone, and a footer: what to print and what to measure. The PDF
writer is hand-written (board-layer D6 proposal): one page, uncompressed, Helvetica, no dates or ids, so the same
input gives the same bytes; discs are four Bezier curves.
"""
from __future__ import annotations

from mvis.boards.vector import board_shapes

PAGES_MM = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "A2": (420.0, 594.0), "A1": (594.0, 841.0),
            "A0": (841.0, 1189.0), "letter": (215.9, 279.4), "tabloid": (279.4, 431.8)}
EDGE_MM = 10.0          # printer margin kept free
QUIET_MM = 10.0         # white zone around the board, at least (or half the largest feature)
BAR_MM = 100.0          # scale bar length
FOOT_MM = 14.0          # footer height
KAPPA = 0.5522847498    # Bezier handle for a quarter circle


def page_size(page: str):
    if page in PAGES_MM:
        return PAGES_MM[page]
    try:
        w, h = (float(v) for v in page.lower().split("x"))
        return w, h
    except ValueError:
        raise ValueError(f"page {page!r}: one of {', '.join(PAGES_MM)} or WxH in mm") from None


def print_page(block: dict, page: str = "A4", marks: bool = True, version: str | None = None):
    """Lay a board out on a page. Returns (page_w_mm, page_h_mm, items) with items in page mm, y down:
    ("rect", x, y, w, h, gray), ("disc", cx, cy, d, gray), ("text", x, y, size_pt, string)."""
    shapes, W, H, info = board_shapes(block, marks)
    bw, bh = W * 1000, H * 1000
    feature = 1000 * max(block.get(k, 0) or 0 for k in ("dot_diameter", "square_size", "tag_size", "marker_size"))
    q = max(QUIET_MM, 0.5 * feature)
    need_w, need_h = bw + 2 * q + 2 * EDGE_MM + 8, bh + 2 * q + 2 * EDGE_MM + 8 + FOOT_MM
    pw, ph = page_size(page)
    for w, h in ((pw, ph), (ph, pw)):              # the orientation that fits, portrait first
        # the bar across needs room for its "100 mm" label; the bar down starts below the quiet zone
        if w >= max(need_w, BAR_MM + 2 * EDGE_MM + 12) and h >= max(need_h, BAR_MM + 2 * EDGE_MM + FOOT_MM + q):
            pw, ph = w, h
            break
    else:
        raise ValueError(f"a {bw:.0f} x {bh:.0f} mm board with its quiet zone, scale bars and footer does not fit "
                         f"{page}; pick a larger page or smaller sizes")
    x0 = (pw - 8 - bw) / 2                         # board top-left, centred left of the vertical bar
    y0 = EDGE_MM + q
    items = []
    for sh in shapes:
        if sh[0] == "rect":
            items.append(("rect", x0 + 1000 * sh[1], y0 + 1000 * sh[2], 1000 * sh[3], 1000 * sh[4], sh[5]))
        else:
            items.append(("disc", x0 + 1000 * sh[1], y0 + 1000 * sh[2], 1000 * sh[3], sh[4]))
    # corner ticks just outside the quiet zone
    for cx, sx in ((x0 - q, 1), (x0 + bw + q, -1)):
        for cy, sy in ((y0 - q, 1), (y0 + bh + q, -1)):
            items.append(("rect", min(cx, cx + 5 * sx), cy - 0.15, 5, 0.3, 0.0))
            items.append(("rect", cx - 0.15, min(cy, cy + 5 * sy), 0.3, 5, 0.0))
    # scale bars: across under the board, down on the right
    by = y0 + bh + q + 3
    bx = max(EDGE_MM, x0)
    items += [("rect", bx, by, BAR_MM, 1.2, 0.0), ("rect", bx, by - 1.5, 0.3, 4.2, 0.0),
              ("rect", bx + BAR_MM - 0.3, by - 1.5, 0.3, 4.2, 0.0), ("text", bx + BAR_MM + 2, by + 1.2, 7, "100 mm")]
    vx = pw - EDGE_MM - 2
    vy = max(EDGE_MM, y0)
    items += [("rect", vx, vy, 1.2, BAR_MM, 0.0), ("rect", vx - 1.5, vy, 4.2, 0.3, 0.0),
              ("rect", vx - 1.5, vy + BAR_MM - 0.3, 4.2, 0.3, 0.0)]
    # footer
    lines = [_summary(block),
             "Print at 100 % (actual size, no 'fit to page'). Check both scale bars measure 100 mm."]
    if info["ruler_m"]:
        a, b = (round(1000 * v, 1) for v in info["ruler_m"])
        lines.append(f"Ruler marks: top-left to top-right {a} mm, top-left to bottom-left {b} mm.")
    lines[-1] += f"  MVIS {version}" if version else ""
    fy = ph - EDGE_MM - FOOT_MM + 4
    for i, t in enumerate(lines):
        items.append(("text", EDGE_MM, fy + 4.2 * i, 7, t))
    return pw, ph, items


def _summary(b: dict) -> str:
    bt = b["board_type"]
    mm = lambda k: f"{1000 * b[k]:.2f} mm"
    if bt == "dotboard":
        return f"Circle grid (dotboard) {b['rows']} rows x {b['cols']} dots, spacing {mm('square_size')}, dot {mm('dot_diameter')}"
    if bt == "coded_dotboard":
        from mvis.boards import codes
        import hashlib
        h = hashlib.sha256(codes.code_to_str(codes.parse_code(b["code"])).encode()).hexdigest()[:8]
        if b.get("code_kind") == "hollow":
            return (f"Hollow coded dot board {b['rows']} x {b['cols']}, spacing {mm('square_size')}, dot "
                    f"{mm('dot_diameter')}, hole {mm('hole_diameter')}, code {h}")
        return (f"Coded dot board {b['rows']} x {b['cols']}, spacing {mm('square_size')}, dots {mm('dot_diameter')} / "
                f"{mm('dot_diameter_small')}, code {h}")
    if bt == "chessboard":
        return f"Chessboard {b['cols'] + 1} x {b['rows'] + 1} squares ({b['cols']} x {b['rows']} inner corners), square {mm('square_size')}"
    if bt == "apriltag":
        return f"AprilGrid {b['cols']} x {b['rows']} tags (t36h11, Kalibr layout), tag {mm('tag_size')}, spacing 0.3"
    if bt == "charuco":
        return (f"ChArUco {b['cols']} x {b['rows']} squares ({b['aruco_dict']}{', legacy layout' if b.get('charuco_legacy') else ''}), "
                f"square {mm('square_size')}, marker {mm('marker_size')}")
    if bt == "aruco":
        return f"ArUco grid {b['cols']} x {b['rows']} markers ({b['aruco_dict']}), marker {mm('marker_size')}, gap {mm('marker_separation')}"
    return bt


def _num(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def write_svg(path, block: dict, page: str = "A4", marks: bool = True, version: str | None = None) -> None:
    pw, ph, items = print_page(block, page, marks, version)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{_num(pw)}mm" height="{_num(ph)}mm" '
           f'viewBox="0 0 {_num(pw)} {_num(ph)}">', f'<rect width="{_num(pw)}" height="{_num(ph)}" fill="#fff"/>']
    for it in items:
        if it[0] == "rect":
            col = "#000" if it[5] == 0 else "#fff"
            out.append(f'<rect x="{_num(it[1])}" y="{_num(it[2])}" width="{_num(it[3])}" height="{_num(it[4])}" fill="{col}"/>')
        elif it[0] == "disc":
            col = "#000" if it[4] == 0 else "#fff"
            out.append(f'<circle cx="{_num(it[1])}" cy="{_num(it[2])}" r="{_num(it[3] / 2)}" fill="{col}"/>')
        else:
            size_mm = it[3] * 25.4 / 72
            txt = it[4].replace("&", "&amp;").replace("<", "&lt;")
            out.append(f'<text x="{_num(it[1])}" y="{_num(it[2])}" font-family="Helvetica" font-size="{_num(size_mm)}">{txt}</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def write_pdf(path, block: dict, page: str = "A4", marks: bool = True, version: str | None = None) -> None:
    pw, ph, items = print_page(block, page, marks, version)
    k = 72 / 25.4
    P = lambda v: _num(v * k)
    ops = []
    cur = None
    for it in items:
        g = it[5] if it[0] == "rect" else (it[4] if it[0] == "disc" else 0.0)
        if it[0] != "text" and g != cur:
            ops.append(f"{_num(g)} g")
            cur = g
        if it[0] == "rect":
            ops.append(f"{P(it[1])} {P(ph - it[2] - it[4])} {P(it[3])} {P(it[4])} re f")
        elif it[0] == "disc":
            cx, cy, r = it[1], ph - it[2], it[3] / 2
            c = KAPPA * r
            ops.append(f"{P(cx + r)} {P(cy)} m "
                       f"{P(cx + r)} {P(cy + c)} {P(cx + c)} {P(cy + r)} {P(cx)} {P(cy + r)} c "
                       f"{P(cx - c)} {P(cy + r)} {P(cx - r)} {P(cy + c)} {P(cx - r)} {P(cy)} c "
                       f"{P(cx - r)} {P(cy - c)} {P(cx - c)} {P(cy - r)} {P(cx)} {P(cy - r)} c "
                       f"{P(cx + c)} {P(cy - r)} {P(cx + r)} {P(cy - c)} {P(cx + r)} {P(cy)} c f")
        else:
            if cur != 0.0:
                ops.append("0 g")
                cur = 0.0
            txt = it[4].replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 {_num(it[3])} Tf {P(it[1])} {P(ph - it[2])} Td ({txt}) Tj ET")
    stream = "\n".join(ops).encode("latin-1", "replace")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {P(pw)} {P(ph)}] /Contents 4 0 R "
            f"/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as f:
        f.write(bytes(out))
