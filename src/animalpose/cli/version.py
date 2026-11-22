"""``animalpose version``: print the version and exit (as the Rust CLI's ``version`` verb)."""

from __future__ import annotations


def add_subparser(sub) -> None:
    p = sub.add_parser("version", help="print the version and exit")
    p.set_defaults(run=_run)


def _run(args) -> None:
    from animalpose import __version__

    print(f"animalpose {__version__}")
