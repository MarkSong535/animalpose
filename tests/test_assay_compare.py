"""Comparing two ``assay/`` folders cell by cell (used by the parity tests and the real-data check;
this module holds no tests itself)."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path


def _num(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def same_cell(a: str, b: str, rel: float = 1e-6, abs_: float = 1e-9) -> bool:
    """Equal text, or numbers within ``rel`` (relative) — a printed ``{:.4}`` value may differ by one
    unit in the last place when the two engines round a value that sits on a tie differently."""
    if a == b:
        return True
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    return abs(x - y) <= max(abs_, rel * max(abs(x), abs(y)))


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    rows = list(csv.reader(io.StringIO(path.read_text())))
    return rows[0], rows[1:]


def read_summary(path: Path) -> tuple[str, dict[str, str]]:
    lines = path.read_text().splitlines()
    rows = list(csv.reader(io.StringIO("\n".join(lines[1:]))))
    return lines[0], dict(zip(rows[0], rows[1]))


def compare(a: Path, b: Path, rel: float = 1e-6, last_digit: float = 1.5e-4) -> dict:
    """Differences between two ``assay`` folders: header, per-column mismatching frames (numbers
    printed to four decimals agree within ``last_digit``), summary keys and values, manifest."""
    ha, ra = read_table(a / "behavior_v3.csv")
    hb, rb = read_table(b / "behavior_v3.csv")
    out = {"header_equal": ha == hb, "header_a": ha, "header_b": hb, "rows": (len(ra), len(rb)), "columns": {}}
    for j, name in enumerate(ha):
        if name not in hb:
            continue
        jb = hb.index(name)
        bad = [t for t in range(min(len(ra), len(rb)))
               if not same_cell(ra[t][j], rb[t][jb], rel=rel, abs_=last_digit)]
        if bad:
            out["columns"][name] = {"frames": len(bad), "first": bad[:5],
                                    "examples": [(ra[t][j], rb[t][jb]) for t in bad[:5]]}
    fa, sa = read_summary(a / "behavior_summary_v3.csv")
    fb, sb = read_summary(b / "behavior_summary_v3.csv")
    out["summary_keys_equal"] = list(sa) == list(sb)
    out["summary"] = {k: (sa.get(k), sb.get(k)) for k in sorted(set(sa) | set(sb))
                      if k != "folder" and not same_cell(sa.get(k, "<none>"), sb.get(k, "<none>"), rel=rel,
                                                         abs_=last_digit)}
    ma = json.loads((a / "run_manifest.json").read_text())
    mb = json.loads((b / "run_manifest.json").read_text())
    out["notes"] = (ma["notes"], mb["notes"])
    out["parameters_equal"] = ma["parameters"] == mb["parameters"]
    out["key_equal"] = {k: ma["key"][k] == mb["key"][k] for k in ma["key"]}
    return out


def agreement(a: Path, b: Path, column: str) -> float:
    """The share of frames whose ``column`` is identical."""
    ha, ra = read_table(a / "behavior_v3.csv")
    hb, rb = read_table(b / "behavior_v3.csv")
    if column not in ha or column not in hb:
        return math.nan
    ja, jb = ha.index(column), hb.index(column)
    n = min(len(ra), len(rb))
    return sum(ra[t][ja] == rb[t][jb] for t in range(n)) / max(n, 1)
