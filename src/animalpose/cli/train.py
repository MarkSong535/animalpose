"""``animalpose train`` / ``animalpose finetune``: fit one network from a YAML config, or the arena
detectors from hand-labelled frames (``animalpose train arena``)."""

from __future__ import annotations

from pathlib import Path

from animalpose.api import MODELS, finetune, train


def add_subparser(sub) -> None:
    t = sub.add_parser("train", help="train one network from a YAML config, or the arena detectors")
    models = t.add_subparsers(dest="model", required=True, metavar="MODEL")
    for name in MODELS:
        m = models.add_parser(name, help=f"the {name} network from a YAML config")
        m.add_argument("config", help=f"e.g. configs/{name}.yaml")
        m.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.steps=200 device=cpu")
        m.set_defaults(run=_run_train)
    add_arena_arguments(models.add_parser(
        "arena", help="arena detectors from scripts/label_arena.py labels (one network per arena type)",
        description="Train arena detectors: the pose network over the whole top-view frame, one point "
                    "per arena landmark. Writes <out>/runs/arena_<type>.pt, <out>/report_<type>.json "
                    "and <out>/report.txt."))

    f = sub.add_parser("finetune", help="train from an existing checkpoint (config key `init`)")
    f.add_argument("model", choices=MODELS)
    f.add_argument("config")
    f.add_argument("init", metavar="INIT", help="the checkpoint to start from, e.g. runs/pose_real.pt")
    f.add_argument("overrides", nargs="*", help="dotted overrides, on top of `init`")
    f.set_defaults(run=_run_finetune)


def add_arena_arguments(a) -> None:
    """The flags of ``animalpose train arena`` (the Rust CLI takes the same ones)."""
    home = Path.home()
    a.add_argument("--labels", type=Path, default=home / "upload/arena_labels",
                   help="folder of <type>.json label files (default: ~/upload/arena_labels)")
    a.add_argument("--out", type=Path, default=home / "upload/arena",
                   help="output folder: runs/, frames/ cache, reports (default: ~/upload/arena)")
    a.add_argument("--definitions", type=Path, default=None,
                   help="folder of arena definitions (default: configs/arenas)")
    a.add_argument("--type", default="all", help="an arena type, or all (default)")
    a.add_argument("--steps", type=int, default=3000, help="training steps per run (default 3000)")
    a.add_argument("--run", dest="runs", default="all",
                   help="heldout, loeo, loeo:<experiment>, final or all (default); a comma list is fine")
    a.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cuda, mps or cpu")
    a.add_argument("--videos", type=Path, default=None,
                   help="where the labelled videos are: <videos>/<experiment>/<stem>.mp4 or <videos>/<stem>.mp4 "
                        "(default: the definition's sources.folder, else paths3d)")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--workers", type=int, default=8, help="data loader workers")
    a.add_argument("--input-size", type=int, nargs=2, default=(384, 288), metavar=("W", "H"),
                   help="network input, multiples of 32 (default 384 288)")
    a.add_argument("--backbone", choices=("resnet18", "tiny"), default="resnet18")
    a.add_argument("--no-pretrained", action="store_true", help="start resnet18 from random weights, not ImageNet")
    a.add_argument("--init", type=Path, default=None,
                   help="copy every tensor of matching name and shape from this checkpoint (.pt or .safetensors)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--log-every", type=int, default=500)
    a.set_defaults(run=_run_arena)


def _run_train(args) -> None:
    train(args.model, args.config, args.overrides)


def _run_finetune(args) -> None:
    finetune(args.model, args.config, args.init, args.overrides)


def _run_arena(args) -> None:
    from animalpose.train.arena import ArenaOptions, parse_runs, train_arenas

    opts = ArenaOptions(labels=args.labels, out=args.out, type=args.type, steps=args.steps,
                        runs=parse_runs(args.runs), device=args.device, videos=args.videos,
                        batch_size=args.batch_size, workers=args.workers, input_size=tuple(args.input_size),
                        backbone=args.backbone, pretrained=not args.no_pretrained, init=args.init,
                        seed=args.seed, log_every=max(1, args.log_every))
    if args.definitions is not None:
        opts.definitions = args.definitions
    train_arenas(opts)
