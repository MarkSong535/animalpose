"""Motion inside the animal's outline, for grooming (port of ``rust/src/assay/motion.rs``): the share
of outline pixels whose grey level changed by more than ``motion.frame_diff`` over ``motion.lag_s``.
The outline is where the frame differs from the median background by more than ``motion.bg_diff``,
inside the pose box. The video is streamed; memory holds the sampled background frames and ``lag``
frames, never the whole video.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

from animalpose.assay import video as vid
from animalpose.assay._compat import as_usize, rround
from animalpose.assay.arena import median_u8
from animalpose.assay.config import Motion


def sample(video: Path, n: int) -> list[np.ndarray]:
    """``sample``: ``n`` grey frames sampled evenly across the video."""
    return [f for _, f in vid.frames_evenly(video, n)]


def background(video: Path, n: int) -> np.ndarray:
    """``background``: the median of ``n`` frames sampled evenly across the video."""
    bg = median_u8(sample(video, n))
    if bg is None:
        raise ValueError(f"{video} has no frames")
    return bg


def measure(video: Path, track, frames: int, fps: float, cfg: Motion) -> list[float | None]:
    """``measure``: per-frame motion of ``track`` (top view), ``None`` where it cannot be measured."""
    bg = background(video, cfg.bg_frames).astype(np.int16)
    lag = max(as_usize(rround(cfg.lag_s * fps)), 1)
    h, w = bg.shape
    out: list[float | None] = [None] * frames
    past: deque = deque()
    for t, now in enumerate(vid.read(video, frames)):
        now = now.astype(np.int16)
        if len(past) == lag:
            b = track.bbox(t)
            if b is not None:
                before = past[0]
                x0, y0 = max(math.floor(b[0]), 0), max(math.floor(b[1]), 0)
                x1, y1 = min(math.ceil(b[2]), w), min(math.ceil(b[3]), h)
                if x1 > x0 and y1 > y0:
                    v = now[y0:y1, x0:x1]
                    outline = np.abs(v - bg[y0:y1, x0:x1]) > cfg.bg_diff
                    moving = outline & (np.abs(v - before[y0:y1, x0:x1]) > cfg.frame_diff)
                    n_out = int(outline.sum())
                    if n_out > 0:
                        out[t] = int(moving.sum()) / n_out
            past.popleft()
        past.append(now)
    return out
