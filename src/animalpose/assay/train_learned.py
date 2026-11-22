"""Training the assay's learned classifier from labelled frames (``animalpose learned train``).

The same command exists in Rust (``rust/src/assay/learned_train.rs``, ``animalpose learned train``)
and both write the model JSON the assay loads (``assay.learned.model``; the format of
``rust/src/assay/learned_three_chamber.json``): per class a baseline and a list of trees whose
nodes split one window feature at a threshold, with a side for missing values.

The features are the window features the assay exports (``assay.learned.export: true`` writes
``assay/learned_features.csv``): the ``m_*`` (the assay's pose) and ``t_*`` (top view) columns.
Each label names an analysis folder (or a features file), a frame and a class; frames a few steps
either side are added with the same label. The model is scikit-learn's
``HistGradientBoostingClassifier`` with the Rust trainer's defaults.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULTS = dict(iters=300, lr=0.03, depth=4, min_leaf=15, l2=2.0)


def _source(label: dict, base: Path) -> Path:
    if label.get("features"):
        return base / label["features"]
    if label.get("analysis"):
        return base / label["analysis"] / "assay" / "learned_features.csv"
    raise ValueError(f"a label needs `analysis` or `features` (frame {label.get('frame')})")


def _read(path: Path) -> tuple[list[str], np.ndarray]:
    """``learned_features.csv``: the column names and ``[frame, column]``, NaN where empty."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} (run the assay with assay.learned.export: true)")
    lines = path.read_text().splitlines()
    names = lines[0].split(",")[1:]
    rows = [[float(v) if v.strip() else np.nan for v in line.split(",")[1:]] for line in lines[1:]]
    return names, np.array(rows, float).reshape(len(rows), len(names))


def table(labels: list[dict], classes: list[str], offsets: list[int], base: Path = Path(".")):
    """``(names, X, y, groups)``: one row per labelled frame and offset (``learned_train.rs:table``)."""
    files = {}
    for lab in labels:
        p = _source(lab, base)
        if p not in files:
            files[p] = _read(p)
    header0 = files[_source(labels[0], base)][0]
    names = [n for n in header0 if n.startswith(("m_", "t_"))]
    if not names:
        raise ValueError("no window features (m_*, t_*) in the features files")
    X, y, groups = [], [], []
    for lab in labels:
        if lab["label"] not in classes:
            continue
        p = _source(lab, base)
        header, rows = files[p]
        cols = [header.index(n) for n in names]
        for d in offsets:
            f = min(max(int(lab["frame"]) + d, 0), len(rows) - 1)
            X.append(rows[f, cols])
            y.append(classes.index(lab["label"]))
            groups.append(lab.get("group") or str(p))
    if not y:
        raise ValueError(f"no label is one of the classes {classes}")
    return names, np.array(X), np.array(y), np.array(groups)


def _classifier(iters, lr, depth, min_leaf, l2, balanced=False):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=lr, max_depth=depth, min_samples_leaf=min_leaf,
                                          l2_regularization=l2, class_weight="balanced" if balanced else None,
                                          random_state=0)


def to_model(clf, names: list[str], classes: list[str], window_s: float, trained_on: str) -> dict:
    """The fitted trees in the assay's model format; checked against scikit-learn's own scores."""
    base = np.asarray(clf._baseline_prediction).reshape(-1)
    trees = [[] for _ in range(clf.n_trees_per_iteration_)]
    for it in clf._predictors:
        for k, pred in enumerate(it):
            nodes = []
            for nd in pred.nodes:
                if nd["is_leaf"]:
                    nodes.append({"value": float(nd["value"])})
                else:
                    # Infinite thresholds (a split on missing values only) are clamped: JSON has no infinity.
                    nodes.append({"feature": int(nd["feature_idx"]),
                                  "threshold": float(np.clip(nd["num_threshold"], -1e300, 1e300)),
                                  "left": int(nd["left"]), "right": int(nd["right"]),
                                  "missing_left": bool(nd["missing_go_to_left"])})
            trees[k].append({"nodes": nodes})
    if clf.n_trees_per_iteration_ == 1:
        # Two classes: scikit-learn fits one log-odds sum for the second class, a softmax over (0, sum).
        base, trees = np.array([0.0, base[0]]), [[], trees[0]]
    return {"features": names, "classes": [classes[i] for i in clf.classes_], "window_s": window_s,
            "baseline": base.tolist(), "trees": trees, "trained_on": trained_on}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    """Class probabilities of one row, as ``learned.rs:Model::predict`` computes them."""
    raw = []
    for b, trees in zip(model["baseline"], model["trees"]):
        s = b
        for t in trees:
            i = 0
            nodes = t["nodes"]
            while "feature" in nodes[i]:
                n = nodes[i]
                v = x[n["feature"]]
                i = n["left"] if (n.get("missing_left", False) if np.isnan(v) else v <= n["threshold"]) else n["right"]
            s += nodes[i].get("value", 0.0)
        raw.append(s)
    raw = np.array(raw)
    e = np.exp(raw - raw.max())
    return e / e.sum()


def cross_validate(names, X, y, groups, classes, offsets, params) -> list[tuple[int, int]]:
    """Leave-one-group-out on the labelled frames (offset 0): ``(truth, predicted)`` per label."""
    centre = offsets.index(0) if 0 in offsets else 0
    rows = np.arange(len(y))
    out = []
    for g in sorted(set(groups)):
        tr, te = groups != g, (groups == g) & (rows % len(offsets) == centre)
        if not tr.any() or not te.any():
            continue
        clf = _classifier(**params).fit(X[tr], y[tr])
        out += list(zip(y[te].tolist(), clf.predict(X[te]).tolist()))
    return out


def report(pairs, classes) -> list[str]:
    ok = sum(a == b for a, b in pairs)
    lines = [f"held-out accuracy {100 * ok / max(len(pairs), 1):.1f}% ({ok}/{len(pairs)})"]
    for k, c in enumerate(classes):
        tp = sum(a == k and b == k for a, b in pairs)
        lines.append(f"  {c}: precision {tp}/{sum(b == k for _, b in pairs)}, recall {tp}/{sum(a == k for a, _ in pairs)}")
    return lines


def train(labels_path, out, classes=("nothing", "social", "grooming"), offsets=(-4, -2, 0, 2, 4), window_s=3.0,
          balanced=False, cv=False, **params) -> dict:
    """Reads the labels, optionally reports leave-one-group-out accuracy, fits on everything and
    writes the model JSON. Returns the model."""
    labels_path = Path(labels_path)
    labels = json.loads(labels_path.read_text())
    classes, offsets = list(classes), list(offsets)
    params = {**DEFAULTS, **{k: v for k, v in params.items() if v is not None}, "balanced": balanced}
    names, X, y, groups = table(labels, classes, offsets, labels_path.parent)
    n_labels = len(y) // len(offsets)
    print(f"{n_labels} labelled frames ({len(y)} rows with offsets), {len(set(groups))} groups, {len(names)} features")
    trained_on = f"{n_labels} labelled frames, {len(set(groups))} groups"
    if cv:
        lines = report(cross_validate(names, X, y, groups, classes, offsets, params), classes)
        print("\n".join(lines))
        trained_on += "; leave-one-group-out " + lines[0].removeprefix("held-out ")
    clf = _classifier(**params).fit(X, y)
    model = to_model(clf, names, classes, window_s, trained_on)
    centre = offsets.index(0) if 0 in offsets else 0
    check = X[centre::len(offsets)][:50]
    mine = np.array([predict(model, x) for x in check])
    assert np.allclose(mine, clf.predict_proba(check), atol=1e-6), "the exported trees disagree with scikit-learn"
    Path(out).write_text(json.dumps(model, separators=(",", ":"), allow_nan=False))
    print(f"wrote {out}")
    return model


__all__ = ["train", "table", "to_model", "predict", "cross_validate", "report"]
