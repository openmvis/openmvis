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
#
# The bit matrices and sizes below come from Calibu (https://github.com/arpg/Calibu),
# include/calibu/target/GridDefinitions.h (GoogleLargeGrid, MediumGrid, LetterGrid, GWUSmallGrid) and
# LoadGridFromPreset. Calibu: Copyright (C) 2013 George Washington University, Steven Lovegrove,
# Gabe Sibley; source files licensed under the Apache License, Version 2.0. Shipped with credit by the
# user's decision of 2026-12-27 (board-layer plan D7).
"""Calibu's four board presets: bits (1 = large dot), grid spacing and dot diameters in metres.

`tiny` is left out: Calibu gives it dot radii larger than its spacing (0.075 / 0.05 m at 0.02 m).
Calibu's command line names these boards by "grid-rows / grid-cols" swapped; rows and cols here are
the matrix rows (top to bottom) and columns, as printed.
"""
from __future__ import annotations

PRESETS = {
    "small": {
        "rows": 10, "cols": 19, "spacing": 0.254 / 18,                # 10 in / 18
        "dot_diameter": 0.00846, "dot_diameter_small": 0.00566,
        "bits": (
            "0100110011101010100",
            "1011000110110001111",
            "0000001101111000010",
            "1110100110011000100",
            "0101101101111010001",
            "0100011100000101100",
            "1101110010000000101",
            "0000000101010011110",
            "0101001011111000110",
            "0001010101101111010",
        ),
    },
    "letter": {
        "rows": 10, "cols": 14, "spacing": 8.5 * 0.0254 / 20,    # letter width / (cols + 6)
        "dot_diameter": 2 / 3 * (8.5 * 0.0254 / 20), "dot_diameter_small": 0.7 * 2 / 3 * (8.5 * 0.0254 / 20),
        "bits": (
            "01001100111010",
            "01011000110110",
            "11000000110111",
            "01011101001100",
            "01000101101101",
            "10001010001110",
            "10110011011100",
            "00001010000000",
            "10011110010100",
            "11100011000010",
        ),
    },
    "medium": {
        "rows": 25, "cols": 18, "spacing": 0.03156,
        "dot_diameter": 0.01778, "dot_diameter_small": 0.0127,
        "bits": (
            "010011001110101010",
            "010110001101100011",
            "110000001101111000",
            "010111010011001100",
            "010001011011011110",
            "100010100011100000",
            "101100110111001000",
            "000010100000001010",
            "100111100101001011",
            "111000110000101010",
            "110111101010101111",
            "001111011010011010",
            "001101010110000110",
            "100010011110110100",
            "001011001100011110",
            "011011000000011001",
            "001101000001010010",
            "110110001101100110",
            "010011111000111111",
            "010111000011111010",
            "100011001101111111",
            "010101110010100001",
            "010011100011000101",
            "110011000111010101",
            "101001001110001111",
        ),
    },
    "large": {
        "rows": 36, "cols": 25, "spacing": 0.03156,
        "dot_diameter": 0.01778, "dot_diameter_small": 0.0127,
        "bits": (
            "0100110011101010100101100",
            "0110110001111000000110111",
            "1000010111010011001100010",
            "0010110110111101000101000",
            "1110000010110011011100100",
            "0000010100000001010100111",
            "1001010010111110001100001",
            "0101011011110101010111100",
            "1111011010011010001101010",
            "1100001101000100111101101",
            "0000101100110001111001101",
            "1000000011001001101000001",
            "0100101101100011011001100",
            "1001111100011111101011100",
            "0011111010100011001101111",
            "1110101011100101000010100",
            "1110001100010111001100011",
            "1010101101001001110001111",
            "0010101010101100010000001",
            "1011001111111001000001111",
            "0000010111101101111100010",
            "0100001101011111001100011",
            "0010010111101101010101001",
            "1101011001110110001000101",
            "1000100000100001100010101",
            "0110111101110100011010110",
            "1110001111100110110000010",
            "1101111100011000111111110",
            "0001000011011100100101011",
            "1111011100110110110011110",
            "1010000111000011110010100",
            "0111010001110101111001101",
            "1110100001010110011010001",
            "1101011110000110001101110",
            "0000010100111000101110000",
            "0011001010110111001111000",
        ),
    },
}
