"""The Rust engine's numeric conventions, so the port computes the same numbers.

* ``f64::round`` rounds half away from zero (Python's ``round`` rounds half to even), and
  ``as usize`` saturates (a negative value or NaN becomes 0).
* ``Iterator::sum`` adds left to right; NumPy's ``sum`` adds pairwise and Python 3.12's ``sum``
  compensates, so a sequential sum is ``np.cumsum(x)[-1]``.
* ``f64::min`` / ``f64::max`` ignore NaN (``np.fmin`` / ``np.fmax``).
* ``Iterator::max_by`` returns the *last* of equal maxima, ``min_by`` the *first* minimum.
* ``to_degrees`` / ``to_radians`` multiply by ``180 / π`` and ``π / 180``.
* ``{x:.4}`` prints NaN as ``NaN``; ``{x}`` (``Display``) never uses an exponent.
* ``serde_json`` writes floats with ``ryu``: ``1e-5`` is ``0.00001`` and ``1e20`` is ``1e20``.
"""

from __future__ import annotations

import json
import math

import numpy as np

TAU = 2.0 * math.pi
_DEG = 180.0 / math.pi
_RAD = math.pi / 180.0


def rround(x: float) -> float:
    """``f64::round``: half away from zero."""
    if not math.isfinite(x):
        return x
    a = abs(x)
    r = math.floor(a)
    if a - r >= 0.5:
        r += 1.0
    return math.copysign(r, x)


def rround_arr(x: np.ndarray) -> np.ndarray:
    """``f64::round`` over an array."""
    x = np.asarray(x, np.float64)
    a = np.abs(x)
    r = np.floor(a)
    r = r + (a - r >= 0.5)
    return np.copysign(r, x)


def as_usize(x: float) -> int:
    """``x as usize``: truncation toward zero, saturating at 0 (NaN is 0)."""
    if x != x or x <= 0:
        return 0
    if x == math.inf:
        return 2**64 - 1
    return int(x)


def frames_of(seconds: float, fps: float) -> int:
    """``((seconds * fps).round() as usize).max(1)``."""
    return max(as_usize(rround(seconds * fps)), 1)


def odd_window(seconds: float, fps: float) -> int:
    """``((seconds * fps).round() as usize).max(3) | 1``."""
    return max(as_usize(rround(seconds * fps)), 3) | 1


def seqsum(x) -> float:
    """``Iterator::sum`` of f64: left to right."""
    x = np.asarray(x, np.float64).ravel()
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


def deg(x):
    """``f64::to_degrees``."""
    return x * _DEG


def rad(x):
    """``f64::to_radians``."""
    return x * _RAD


def rem_euclid(a, b: float):
    """``f64::rem_euclid`` (``b > 0``)."""
    r = np.fmod(a, b)
    return np.where(r < 0, r + abs(b), r) if isinstance(r, np.ndarray) else (r + abs(b) if r < 0 else float(r))


def fmin_fold(values, start: float = math.inf) -> float:
    """``fold(start, f64::min)``."""
    out = start
    for v in values:
        out = v if out != out else (out if v != v else min(out, v))
    return out


def fmax_fold(values, start: float = -math.inf) -> float:
    """``fold(start, f64::max)``."""
    out = start
    for v in values:
        out = v if out != out else (out if v != v else max(out, v))
    return out


def last_argmax(values) -> int:
    """``(0..n).max_by(|a, b| v[a].total_cmp(&v[b]))``: the last of equal maxima."""
    best = 0
    for i, v in enumerate(values):
        if _total_key(v) >= _total_key(values[best]):
            best = i
    return best


def first_argmin(values) -> int:
    """``min_by(total_cmp)``: the first minimum."""
    best = 0
    for i, v in enumerate(values):
        if _total_key(v) < _total_key(values[best]):
            best = i
    return best


def _total_key(v: float) -> float:
    """An order like ``f64::total_cmp`` for the values that occur here (NaN above +inf)."""
    return math.inf if v != v else v


def fmt4(x: float) -> str:
    """``format!("{x:.4}")``."""
    return "NaN" if x != x else f"{x:.4f}"


def fmt_fixed(x: float, digits: int) -> str:
    """``format!("{x:.N}")``."""
    return "NaN" if x != x else f"{x:.{digits}f}"


def display(x: float) -> str:
    """``format!("{x}")`` of an f64: the shortest digits that read back, never an exponent."""
    if x != x:
        return "NaN"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return np.format_float_positional(x, trim="-")


def ryu(x: float) -> str:
    """A finite f64 as ``serde_json`` writes it."""
    r = repr(float(x))
    if "e" not in r:
        return r
    mant, exp = r.split("e")
    e = int(exp)
    if e == -5:  # ryu writes 0.0000ddd down to 1e-5; Python switches to an exponent below 1e-4
        digits = mant.replace(".", "").lstrip("-")
        return ("-" if mant.startswith("-") else "") + "0.0000" + digits
    return f"{mant}e{e}"


def json_compact(value) -> str:
    """``serde_json::to_vec`` of a ``Value``: sorted keys, no spaces, ryu floats, NaN as null."""
    if value is None or value is True or value is False:
        return json.dumps(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return ryu(float(value)) if math.isfinite(value) else "null"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        items = sorted((str(k), v) for k, v in value.items())
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{json_compact(v)}" for k, v in items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(json_compact(v) for v in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)


def jsonable(value):
    """``json!``: NaN and infinities become null, tuples lists, NumPy scalars plain."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def ascii_lower(s: str) -> str:
    """For ``eq_ignore_ascii_case``."""
    return "".join(c.lower() if c.isascii() else c for c in s)
