"""Grey video frames read the way the Rust engine reads them (``rust/src/data/video.rs``): ``ffmpeg``
decodes to ``bgr24`` and the frames turn grey with OpenCV's fixed-point weights, so both engines see
the same pixels. Without ``ffmpeg`` (``ANIMALPOSE_FFMPEG`` / ``ANIMALPOSE_FFPROBE`` or on ``PATH``),
OpenCV decodes instead; its colour conversion can differ from ffmpeg's by a grey level.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def _tool(env: str, name: str) -> str | None:
    exe = os.environ.get(env) or shutil.which(name)
    if exe is None:
        for d in ("/opt/homebrew/bin", "/usr/local/bin"):
            if (Path(d) / name).is_file():
                return str(Path(d) / name)
    return exe


def ffmpeg() -> str | None:
    return _tool("ANIMALPOSE_FFMPEG", "ffmpeg")


def ffprobe() -> str | None:
    return _tool("ANIMALPOSE_FFPROBE", "ffprobe")


def grey(bgr: np.ndarray) -> np.ndarray:
    """``cv2.cvtColor(BGR2GRAY)`` with OpenCV's fixed-point weights (``ToGray for Bgr``)."""
    b = bgr[..., 0].astype(np.uint32)
    g = bgr[..., 1].astype(np.uint32)
    r = bgr[..., 2].astype(np.uint32)
    return ((b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14).astype(np.uint8)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float | None
    frames: int


def probe(path: Path) -> VideoInfo:
    """``probe``: size, rate and frame count from ``ffprobe`` (counting packets when the header has none)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"no video file at {path}")
    exe = ffprobe()
    if exe is None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"cannot read {path}")
        info = VideoInfo(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         cap.get(cv2.CAP_PROP_FPS) or None, max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0))
        cap.release()
        return info
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_packets", "-of", "json", str(path)],
        capture_output=True, stdin=subprocess.DEVNULL, check=False)
    if out.returncode != 0:
        raise ValueError(f"ffprobe cannot read {path}: {out.stderr.decode(errors='replace').strip()}")
    streams = json.loads(out.stdout or b"{}").get("streams") or []
    if not streams:
        raise ValueError(f"{path} has no video stream")
    s = streams[0]

    def integer(key):
        v = s.get(key)
        if isinstance(v, int):
            return v
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    def rate(key):
        v = s.get(key)
        if not isinstance(v, str):
            return None
        n, _, d = v.partition("/")
        try:
            n, d = float(n), float(d or "1")
        except ValueError:
            return None
        return n / d if n > 0 and d > 0 else None

    frames = integer("nb_frames")
    if not frames or frames <= 0:
        frames = integer("nb_read_packets") or 0
    width, height = integer("width"), integer("height")
    if width is None or height is None:
        raise ValueError("ffprobe reported no size")
    return VideoInfo(width, height, rate("avg_frame_rate") or rate("r_frame_rate"), frames)


@functools.lru_cache(maxsize=4)
def _passthrough(exe: str) -> list[str]:
    """``-fps_mode passthrough`` on new ffmpeg, ``-vsync 0`` on old."""
    try:
        out = subprocess.run([exe, "-hide_banner", "-h", "full"], capture_output=True, check=False).stdout
    except OSError:
        return ["-vsync", "0"]
    lines = out.decode(errors="replace").splitlines()
    return ["-fps_mode", "passthrough"] if any(line.startswith("-fps_mode") for line in lines) else ["-vsync", "0"]


def _ffmpeg_frames(path: Path, info: VideoInfo, max_frames: int | None, vf: str | None) -> Iterator[np.ndarray]:
    exe = ffmpeg()
    cmd = [exe, "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", *_passthrough(exe)]
    if vf:
        cmd += ["-vf", vf]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    n = info.width * info.height * 3
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        got = 0
        while max_frames is None or got < max_frames:
            buf = proc.stdout.read(n)
            if not buf:
                break
            if len(buf) < n:
                raise ValueError("ffmpeg ended in the middle of a frame")
            got += 1
            yield np.frombuffer(buf, np.uint8).reshape(info.height, info.width, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        _, err = proc.communicate()
    if proc.returncode not in (0, -9) and got == 0:
        raise ValueError(f"ffmpeg could not decode {path}: {err.decode(errors='replace').strip()}")


def _cv2_frames(path: Path, max_frames: int | None, keep=None) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot read {path}")
    t = got = 0
    try:
        while max_frames is None or got < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            if keep is None or keep(t):
                got += 1
                yield f if f.ndim == 3 else cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
            t += 1
    finally:
        cap.release()


def read(path: Path, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """``VideoReader::open``: the grey frames in order, at most ``max_frames``."""
    path = Path(path)
    info = probe(path)
    frames = _ffmpeg_frames(path, info, max_frames, None) if ffmpeg() else _cv2_frames(path, max_frames)
    for f in frames:
        yield grey(f)


def frames_evenly(path: Path, n: int) -> list[tuple[int, np.ndarray]]:
    """``frames_evenly``: ``n`` grey frames evenly spaced across the video (``step / 2 + k · step``)."""
    path = Path(path)
    info = probe(path)
    total = max(info.frames, 1)
    n = min(max(n, 1), total)
    step = total // n
    offset = step // 2
    if ffmpeg():
        frames = _ffmpeg_frames(path, info, n, f"select=eq(mod(n\\,{step})\\,{offset})")
    else:
        frames = _cv2_frames(path, n, lambda t: t % step == offset)
    return [(offset + k * step, grey(f)) for k, f in enumerate(frames)]
