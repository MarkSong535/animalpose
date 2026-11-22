"""States over time (port of ``rust/src/assay/temporal.rs``). A per-frame state is on, off or
unknown (the inputs the rule needs are missing); here an ``int8`` array of ``1``, ``0`` and
``-1`` (:data:`UNKNOWN`). Unknown frames are never guessed; they keep their value through every
step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from animalpose.assay._compat import as_usize, frames_of, rround

UNKNOWN = -1


def frames(seconds: float, fps: float) -> int:
    """``frames``: frames covering ``seconds``, at least one."""
    return frames_of(seconds, fps)


def state(values) -> np.ndarray:
    """A tri-state array from booleans / ``None``."""
    return np.array([UNKNOWN if v is None else int(bool(v)) for v in values], np.int8)


def from_mask(on: np.ndarray, known: np.ndarray | None = None) -> np.ndarray:
    """``on`` where ``known`` (all frames by default), unknown elsewhere."""
    out = np.asarray(on, bool).astype(np.int8)
    if known is not None:
        out[~np.asarray(known, bool)] = UNKNOWN
    return out


def compare(values: np.ndarray, test) -> np.ndarray:
    """``v.map(test)`` over a float array whose NaN means ``None``."""
    v = np.asarray(values, np.float64)
    with np.errstate(invalid="ignore"):
        return from_mask(test(v), ~np.isnan(v))


def and_(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Off when either is off, on when both are on, unknown otherwise."""
    out = np.full(len(a), UNKNOWN, np.int8)
    out[(a == 1) & (b == 1)] = 1
    out[(a == 0) | (b == 0)] = 0
    return out


def or_(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """On when either is on, off when both are off, unknown otherwise."""
    out = np.full(len(a), UNKNOWN, np.int8)
    out[(a == 0) & (b == 0)] = 0
    out[(a == 1) | (b == 1)] = 1
    return out


def not_(a: np.ndarray) -> np.ndarray:
    return np.where(a == UNKNOWN, UNKNOWN, 1 - a).astype(np.int8)


def hysteresis(values: np.ndarray, enter: float, exit: float) -> np.ndarray:
    """``hysteresis``: on at ``value <= enter``, off again only at ``value > exit``; NaN is unknown."""
    out = np.full(len(values), UNKNOWN, np.int8)
    on = False
    for t, v in enumerate(np.asarray(values, np.float64).tolist()):
        if v != v:
            continue
        on = v <= exit if on else v <= enter
        out[t] = int(on)
    return out


def dwell(raw: np.ndarray, dwell: int) -> np.ndarray:
    """``dwell``: the state changes only after the opposite value has held for ``dwell`` frames."""
    out = np.full(len(raw), UNKNOWN, np.int8)
    st = None
    run = 0
    pending = None
    for t, r in enumerate(np.asarray(raw).tolist()):
        if r == UNKNOWN:
            continue
        if st is None:
            st = r
        elif st == r:
            run = 0
            pending = None
        else:
            if pending == r:
                run += 1
            else:
                pending = r
                run = 1
            if run >= dwell:
                st = r
                run = 0
                pending = None
        out[t] = st
    return out


def dwell_label(raw: list, dwell: int) -> list:
    """``dwell_label``: the label changes after ``dwell`` frames of another label."""
    out = []
    st = None
    pending = None
    for r in raw:
        if r is None:
            out.append(None)
            continue
        if st is None:
            st = r
        elif st == r:
            pending = None
        else:
            count = pending[1] + 1 if pending is not None and pending[0] == r else 1
            if count >= dwell:
                st = r
                pending = None
            else:
                pending = (r, count)
        out.append(st)
    return out


def bouts(states: np.ndarray) -> list[tuple[int, int]]:
    """``bouts``: runs of on, as ``[start, end)`` frame ranges."""
    on = np.concatenate([[False], np.asarray(states) == 1, [False]]).astype(np.int8)
    d = np.diff(on)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_gaps(states: np.ndarray, max_gap: int) -> None:
    """``merge_gaps``: fills gaps of at most ``max_gap`` frames between two bouts, unknown ones too."""
    found = bouts(states)
    for (_, gap_start), (gap_end, _) in zip(found[:-1], found[1:]):
        if gap_end - gap_start <= max_gap:
            states[gap_start:gap_end] = 1


def drop_short(states: np.ndarray, min_len: int) -> None:
    """``drop_short``: turns bouts shorter than ``min_len`` frames off."""
    for start, end in bouts(states):
        if end - start < min_len:
            states[start:end] = 0


def clean(states: np.ndarray, fps: float, merge_gap_s: float, min_bout_s: float) -> np.ndarray:
    """``clean``: merge short gaps, then drop short bouts."""
    states = np.array(states, np.int8)
    merge_gaps(states, as_usize(rround(merge_gap_s * fps)))
    drop_short(states, frames(min_bout_s, fps))
    return states


def resolve(states: list[tuple[str, np.ndarray]], n: int) -> list[str]:
    """``resolve``: the first state in priority order that is on; ``unknown`` when none is on but
    one is unknown; ``other`` otherwise."""
    out = np.full(n, "other", dtype=object)
    unknown = np.zeros(n, bool)
    for _, s in states:
        s = np.asarray(s)
        col = np.full(n, UNKNOWN, np.int8)
        col[: min(n, len(s))] = s[:n]
        unknown |= col == UNKNOWN
    out[unknown] = "unknown"
    for name, s in reversed(states):
        s = np.asarray(s)
        on = np.zeros(n, bool)
        on[: min(n, len(s))] = s[:n] == 1
        out[on] = name
    return out.tolist()


@dataclass
class Totals:
    """Seconds, bouts and the latency (s) to the first bout of a state."""

    seconds: float
    bouts: int
    latency: float | None


def totals(states: np.ndarray, fps: float) -> Totals:
    found = bouts(states)
    return Totals(
        seconds=int((np.asarray(states) == 1).sum()) / fps,
        bouts=len(found),
        latency=found[0][0] / fps if found else None,
    )
