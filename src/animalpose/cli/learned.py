"""``animalpose learned train``: fit the assay's learned behavior classifier on labelled frames
(the same command as the Rust CLI's)."""

from __future__ import annotations


def add_subparser(sub) -> None:
    p = sub.add_parser("learned", help="train the assay's learned behavior classifier")
    s = p.add_subparsers(dest="learned_cmd", required=True)
    t = s.add_parser("train", help="fit the classifier on labelled frames; save the model JSON")
    t.add_argument("--labels", required=True,
                   help="JSON list of {analysis | features, frame, label, group?}: an analysis folder run with "
                        "assay.learned.export: true (or its learned_features.csv), a frame, a class")
    t.add_argument("--out", required=True, help="model JSON to write")
    t.add_argument("--classes", default="nothing,social,grooming", help="the classes, in order")
    t.add_argument("--offsets", default="-4,-2,0,2,4", help="frames around each label that share it")
    t.add_argument("--iters", type=int, default=300)
    t.add_argument("--lr", type=float, default=0.03)
    t.add_argument("--depth", type=int, default=4)
    t.add_argument("--min-leaf", type=int, default=15)
    t.add_argument("--l2", type=float, default=2.0)
    t.add_argument("--window-s", type=float, default=3.0, help="the window the features were computed over (s)")
    t.add_argument("--balanced", action="store_true", help="weight the classes equally")
    t.add_argument("--cv", action="store_true", help="also report leave-one-group-out accuracy")
    p.set_defaults(run=_run)


def _run(args) -> None:
    from animalpose.assay.train_learned import train

    train(args.labels, args.out, classes=[c.strip() for c in args.classes.split(",")],
          offsets=[int(v) for v in args.offsets.split(",")], window_s=args.window_s, balanced=args.balanced,
          cv=args.cv, iters=args.iters, lr=args.lr, depth=args.depth, min_leaf=args.min_leaf, l2=args.l2)
