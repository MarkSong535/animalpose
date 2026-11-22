"""Train arena detectors from the hand-labelled frames of scripts/label_arena.py.

A thin wrapper around `animalpose train arena` (the recipe lives in src/animalpose/train/arena.py;
the Rust CLI has the same command). Every flag of that command works here:

    python scripts/train_arena.py --labels ~/upload/arena_labels --out ~/upload/arena [--type all]
        [--steps 3000] [--run heldout|loeo|loeo:<e>|final|all] [--device auto]

Writes <out>/runs/arena_<type>.pt, <out>/report_<type>.json and <out>/report.txt. Frames are read
from the videos once and cached in <out>/frames/<type>/.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from animalpose.cli import main as cli  # noqa: E402


def main(argv=None) -> int:
    return cli(["train", "arena", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
