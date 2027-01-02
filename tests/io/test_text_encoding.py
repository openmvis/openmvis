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
"""Text-mode file I/O in src/, tests/ and tools/ must name its encoding.

Without ``encoding=``, Python uses the locale code page: UTF-8 on Linux/macOS,
but e.g. GBK (cp936) on a Chinese Windows, where reading the UTF-8 configs,
templates, and reports fails. This guard keeps the Windows port from regressing
on CI machines that never see a non-UTF-8 locale.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCANNED = ("src", "tests", "tools")

# .open() owners that are not text files (images, video, bags, os-level fds).
_NON_TEXT_OPEN = {"os", "Image", "PILImage", "av", "reader", "writer", "gzip",
                  "tarfile", "zipfile", "h5py", "_T"}


def _mode(call: ast.Call, pos: int):
    for k in call.keywords:
        if k.arg == "mode":
            return k.value
    return call.args[pos] if len(call.args) > pos else None


def _missing_encoding(call: ast.Call) -> bool:
    if any(k.arg in ("encoding", None) for k in call.keywords):
        return False
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
        return True
    if isinstance(f, ast.Attribute) and f.attr == "NamedTemporaryFile":
        mode = _mode(call, 0)               # default "w+b": binary
        return (isinstance(mode, ast.Constant) and isinstance(mode.value, str)
                and "b" not in mode.value)
    if isinstance(f, ast.Name) and f.id == "open":
        pos = 1
    elif isinstance(f, ast.Attribute) and f.attr == "open":
        owner = f.value
        while isinstance(owner, ast.Attribute):
            if owner.attr in _NON_TEXT_OPEN:
                return False
            owner = owner.value
        if isinstance(owner, ast.Name) and owner.id in _NON_TEXT_OPEN:
            return False
        pos = 0
    else:
        return False
    mode = _mode(call, pos)
    if mode is None:
        return True
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return "b" not in mode.value
    return False                       # dynamic mode: binary downloads etc.


def _text_subprocess_without_encoding(call: ast.Call) -> bool:
    """subprocess.run(..., text=True) decodes the child's output with the locale
    code page too; MVIS children write UTF-8 (cli.main._utf8_stdio)."""
    f = call.func
    if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
            and f.value.id == "subprocess"
            and f.attr in ("run", "check_output", "Popen", "check_call")):
        return False
    kw = {k.arg: k.value for k in call.keywords}
    text = any(isinstance(kw.get(k), ast.Constant) and kw[k].value
               for k in ("text", "universal_newlines"))
    return text and "encoding" not in kw


def test_text_io_names_encoding():
    offenders = []
    for path in sorted(p for d in SCANNED for p in (ROOT / d).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                    _missing_encoding(node) or _text_subprocess_without_encoding(node)):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert not offenders, (
        "text-mode file I/O without encoding= (breaks non-UTF-8 Windows "
        "locales):\n  " + "\n  ".join(offenders))
