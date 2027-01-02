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
"""CLI for the dataset catalog: ``mvis datasets <action>``.

Thin by design — all logic lives in catalog.py / download.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .catalog import DatasetCatalog


def _window(text):
    if text == "auto":
        return text
    try:
        t0, t1 = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected auto or T0,T1") from None
    return t0, t1


def _topic_rate(text):
    topic, _, hz = text.rpartition("=")
    try:
        if not topic:
            raise ValueError(text)
        return topic, float(hz)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected TOPIC=HZ") from None


def add_datasets_subparser(subparsers) -> None:
    p = subparsers.add_parser(
        "datasets", help="Download / verify the calibration dataset catalog")
    p.add_argument("action", choices=["list", "download", "verify", "convert",
                                      "upload", "export-recipes", "shrink"])
    p.add_argument("--mcap", action="store_true",
                   help="also emit a ROS2/mcap twin per produced bag; with --in BAG: write "
                        "one verified BAG-stem.mcap file (or --out) for that bag only")
    p.add_argument("--dry-run", action="store_true",
                   help="upload: print the plan without pushing anything")
    p.add_argument("--allow-unverified", action="store_true",
                   help="download: also fetch sources the catalog has no "
                        "sha256 for (no integrity check; skipped otherwise)")
    p.add_argument("--out",
                   help="export-recipes: output directory (default: recipes); "
                        "shrink: the new bag (never overwritten); "
                        "convert --mcap --in: the .mcap file (never overwritten)")
    p.add_argument("--in", dest="src", metavar="BAG",
                   help="shrink: the ROS1 bag to make a smaller copy of; "
                        "convert --mcap: the ROS1 bag to write one .mcap file for")
    p.add_argument("--window", type=_window, metavar="auto|T0,T1",
                   help="shrink: keep images inside this window only (absolute "
                        "seconds); auto = the motion window MVIS picks from the "
                        "IMU data (default: whole recording)")
    p.add_argument("--segment-length", type=float, default=80.0, metavar="SECONDS",
                   help="shrink: length of the auto window (default 80)")
    p.add_argument("--margin", type=float, default=0.0, metavar="SECONDS",
                   help="shrink: extra image time kept on each side of the window")
    p.add_argument("--rate", type=float, metavar="HZ",
                   help="shrink: rate cap for every image topic (default: all frames)")
    p.add_argument("--topic-rate", action="append", default=[], type=_topic_rate,
                   metavar="TOPIC=HZ", help="shrink: rate cap for one image topic, "
                                            "repeatable; overrides --rate")
    p.add_argument("--codec", choices=["raw", "png", "jpeg"], default="raw",
                   help="shrink: raw keeps the image messages' bytes; png (lossless) and "
                        "jpeg write sensor_msgs/CompressedImage on the same topic. "
                        "Compressed input: jpeg re-encodes 8-bit grey PNG frames; "
                        "frames that are already JPEG need raw")
    p.add_argument("--jpeg-quality", type=int, default=95, choices=range(1, 101), metavar="1-100",
                   help="shrink: JPEG quality (default 95)")
    p.add_argument("--png-level", type=int, default=3, choices=range(0, 10), metavar="0-9",
                   help="shrink: PNG compression level (default 3)")
    p.add_argument("--no-hash", action="store_true",
                   help="shrink: leave the source sha256 out of the sidecar")
    p.add_argument("--suite", choices=["camera-only", "camera-imu"],
                   help="restrict to one test-suite's sequences")
    p.add_argument("--dataset", help="one dataset key")
    p.add_argument("--select", action="append", default=[],
                   metavar="DATASET[/SEQUENCE]",
                   help="repeatable sequence-level selection")
    p.add_argument("--selection",
                   help="built-in selection name (e.g. 'smoke') or a JSON file "
                        "mapping dataset -> [sequences]")
    p.set_defaults(func=run_datasets_command)


def _resolve_selection(catalog, args):
    """Return list[(dataset, sequences|None)] from the CLI arguments."""
    if args.selection:
        spec = (args.selection if args.selection in
                DatasetCatalog.BUILTIN_SELECTIONS
                else json.loads(Path(args.selection).read_text(encoding="utf-8")))
        return [(catalog.get(i.dataset_key), list(i.sequences) or None)
                for i in catalog.select(spec)]
    if args.select:
        return [(catalog.get(i.dataset_key), list(i.sequences) or None)
                for i in catalog.select(args.select)]
    suite = args.suite.replace("-", "_") if args.suite else None
    datasets = catalog.filter(suite=suite) if suite else list(catalog)
    if args.dataset:
        datasets = [catalog.get(args.dataset)]
    return [(d, None) for d in datasets]


def run_datasets_command(args) -> int:
    catalog = DatasetCatalog.load()
    suite = args.suite.replace("-", "_") if args.suite else None
    if args.action == "export-recipes":
        from .recipe_export import export_standalone_recipes
        for path in export_standalone_recipes(args.out or "recipes"):
            print(f"wrote {path}")
        return 0
    if args.action == "convert" and args.src:
        if not args.mcap:
            raise SystemExit("mvis datasets convert --in BAG: only --mcap is supported")
        from rosbags.convert import ConverterError
        from rosbags.highlevel import AnyReaderError
        from .converters.rosbag_to_mcap import write_mcap_file
        try:
            out = write_mcap_file(args.src, args.out)
        except (ValueError, OSError, RuntimeError, ConverterError, AnyReaderError) as e:
            raise SystemExit(f"mvis datasets convert --mcap: {e}") from None
        print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB), verified against {args.src}; "
              f"details in {out}.json")
        return 0
    if args.action == "shrink":
        if not args.src or not args.out:
            raise SystemExit("mvis datasets shrink: --in SRC.bag and --out DST.bag are required")
        from rosbags.rosbag1 import ReaderError, WriterError
        from .converters.rosbag_shrink import shrink_rosbag
        try:
            info = shrink_rosbag(
                args.src, args.out, window=args.window, margin=args.margin, rate=args.rate,
                topic_rates=dict(args.topic_rate), codec=args.codec,
                jpeg_quality=args.jpeg_quality, png_level=args.png_level,
                segment_length=args.segment_length, hash_source=not args.no_hash)
        except (ValueError, OSError, ReaderError, WriterError) as e:
            raise SystemExit(f"mvis datasets shrink: {e}") from None
        if info["window"]:
            print("window [{:.4f}, {:.4f}] s".format(*info["window"]))
        for topic, t in info["topics"].items():
            print(f"{topic}: kept {t['frames_kept']} of {t['frames_in']} frames")
            if t.get("rethin_keeps", t["frames_kept"]) < t["frames_kept"]:
                print(f"warning: {topic}: a solve that thins to {t['rate_hz']:g} Hz again keeps only "
                      f"{t['rethin_keeps']} of them (frames paired with {t['paired_with']})")
        print(f"wrote {args.out}: {info['output']['size_bytes'] / 1e9:.2f} GB "
              f"(source {info['source']['size_bytes'] / 1e9:.2f} GB), "
              f"{info['other_messages']} other messages copied unchanged")
        return 0
    failed = 0
    uploaded = 0
    for dataset, sequences in _resolve_selection(catalog, args):
        chosen = sequences or [s.sequence
                               for s in dataset.sequences(suite=suite)]
        if args.action == "list":
            print(f"{dataset.key}  [{dataset.license_bucket}] {dataset.title}"
                  f"  — {dataset.license}")
            for s in dataset.sequences(suite=suite):
                if sequences and s.sequence not in sequences:
                    continue
                gb = f"{s.size_bytes/1e9:6.2f} GB" if s.size_bytes else "   ?    "
                url = "no public url" if s.url is None else s.url
                print(f"    {s.sequence:24s} {gb}  {url}")
            continue
        if args.action == "verify":
            report = dataset.verify_local_files(sequences=chosen)
        elif args.action == "convert":
            report = dataset.convert_to_rosbag(sequences=chosen,
                                               also_mcap=args.mcap)
        elif args.action == "upload":
            from .huggingface import upload_dataset_to_huggingface
            report = upload_dataset_to_huggingface(
                dataset, sequences=chosen, dry_run=args.dry_run,
                with_sources=False)       # SOURCES.md once, after the loop
            uploaded += sum(v == "ok" for v in report.values())
        else:
            report = dataset.download(sequences=chosen,
                                      allow_unverified=args.allow_unverified)
        bad = {k: v for k, v in report.items()
               if v in ("missing", "size_mismatch", "checksum_mismatch",
                        "size_mismatch_partial", "not_converted",
                        "unverified_skipped")}
        failed += len(bad)
        status = "OK" if not bad else f"{len(bad)} problem(s): {bad}"
        print(f"{dataset.key}: {len(report)} sequence(s) — {status}")
    if args.action == "upload" and uploaded and not args.dry_run:
        from .huggingface import upload_sources_markdown
        print(f"refreshed {upload_sources_markdown()}")
    return 1 if failed else 0
