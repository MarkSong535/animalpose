"""``animalpose assay``: the experiment rules on finished analysis folders. Needs no network beyond
an optional arena detector and no GPU: it reads the saved tracks, so a changed threshold reruns in
seconds. Port of the Rust CLI's ``assay`` (``rust/src/cli/assay_cmd.rs``)."""

from __future__ import annotations

import sys
from pathlib import Path


def add_subparser(sub) -> None:
    p = sub.add_parser("assay", help="score an experiment (zones, contact, grooming, ...) on analysis folders")
    p.add_argument("--config", required=True, help="pipeline config with an `assay:` section")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key, key=value")
    p.add_argument("--analysis", required=True, nargs="+", help="analysis folders (tracks.npz, or a multiview folder)")
    p.add_argument("--video", help="the top view's video, for single-view folders")
    p.add_argument("--zones", help="where arena layouts are cached [default: next to each folder, zones/]")
    p.add_argument("--force", action="store_true", help="redo folders whose results are current")
    p.set_defaults(run=_run)


def _run(args) -> None:
    from animalpose.assay.output import run_config

    failed = []
    for d in args.analysis:
        folder = Path(d)
        zones = Path(args.zones) if args.zones else folder.parent / "zones"
        try:
            report = run_config(folder, Path(args.config), list(args.set), args.video, zones, args.force)
        except Exception as exc:  # noqa: BLE001 - one folder failing must not stop the others
            print(f"{folder}: failed: {exc}", file=sys.stderr)
            failed.append(str(folder))
            continue
        if report is None:
            raise ValueError(f"{args.config} sets no assay.experiment")
        print(f"{folder}: {'scored' if report.ran else 'current, skipped'} -> {report.dir}")
        for note in report.notes:
            print(f"  {note}")
    if failed:
        raise ValueError(f"{len(failed)} folder(s) failed: {', '.join(failed)}")
