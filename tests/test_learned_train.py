"""`animalpose learned train` (Python side): labelled frames of an exported features file in, a
model JSON the assay can load out (the same format and settings as the Rust trainer)."""

import json

import numpy as np

from animalpose.assay.train_learned import predict, train


def _features(path, n=400):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(n):
        c = t // 100 % 3
        gap = {0: 2.0, 1: 0.05, 2: 1.0}[c] + rng.normal(0, 0.05)
        speed = {0: 0.8, 1: 0.2, 2: 0.05}[c] + rng.normal(0, 0.02)
        rows.append((t, gap, speed, "" if t % 17 == 0 else f"{speed:.4f}", 1.0))
    lines = ["frame,m_med_gap_occ,m_med_speed,t_med_speed,m_known"] + [",".join(str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")
    return [t // 100 % 3 for t in range(n)]


def test_training_writes_a_model_that_separates_the_classes(tmp_path):
    truth = _features(tmp_path / "a.csv")
    names = ["nothing", "social", "grooming"]
    labels = [{"features": "a.csv", "frame": t, "label": names[truth[t]], "group": f"g{t % 4}"} for t in range(5, 400, 10)]
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    model = train(tmp_path / "labels.json", tmp_path / "model.json", cv=True, iters=40, lr=0.2, min_leaf=3)
    saved = json.loads((tmp_path / "model.json").read_text())
    assert saved["classes"] == names and saved["features"] == ["m_med_gap_occ", "m_med_speed", "t_med_speed", "m_known"]
    assert "leave-one-group-out" in saved["trained_on"]
    right = sum(int(np.argmax(predict(model, np.array([g, s, s, 1.0])))) == c
                for g, s, c in ((2.0, 0.8, 0), (0.05, 0.2, 1), (1.0, 0.05, 2)))
    assert right == 3
    # A missing value still gets a call.
    assert np.isclose(predict(model, np.array([0.05, 0.2, np.nan, 1.0])).sum(), 1.0)


def test_labels_of_two_classes_make_a_model_the_assay_loads(tmp_path):
    """scikit-learn fits a single log-odds sum for two classes; the model still has one tree set per
    class (the first empty), so the assay's softmax gives scikit-learn's probabilities."""
    from animalpose.assay.learned import Model

    truth = _features(tmp_path / "a.csv", n=200)
    names = ["nothing", "social", "grooming"]
    labels = [{"features": "a.csv", "frame": t, "label": names[truth[t]]} for t in range(5, 200, 5)]
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    model = train(tmp_path / "labels.json", tmp_path / "model.json", iters=30, lr=0.2, min_leaf=3)
    assert model["classes"] == ["nothing", "social"] and model["baseline"][0] == 0.0 and model["trees"][0] == []
    loaded = Model.load(tmp_path / "model.json")
    rows = np.array([[2.0, 0.8, 0.8, 1.0], [0.05, 0.2, 0.2, 1.0]])
    p = loaded.predict(rows)
    assert np.allclose(p, [predict(model, r) for r in rows]) and p[0].argmax() == 0 and p[1].argmax() == 1
