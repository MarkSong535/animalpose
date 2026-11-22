"""Arena detectors: train them from the hand-labelled frames of ``scripts/label_arena.py``, and run them.

One network per arena definition (``configs/arenas/<type>.yaml``): the animalpose pose network
(ResNet-18 + FPN, ImageNet start) over the whole top-view frame at 384x288, one heatmap and offset
per arena point, trained with the pose loss. It is saved as an ``arena`` checkpoint whose
``model_cfg["arena"]`` carries the definition (point names, floor, zones, input size), so the apps
build the layout from the predicted points without knowing the arena type. Weights are stored in
half precision (inference is unaffected; the file is half the size).

Augmentation: rotations up to 12°, scale 0.8-1.2, shifts up to 10%, horizontal and vertical flips
(the points are put back into the definition's order afterwards; transforms that push a point out
of the frame are redrawn), brightness, contrast, gamma, blur, noise, and dark blobs for a mouse or
a hand.

Runs per type and what they measure:

``heldout``    a fifth of each experiment's videos left out: error on new recordings of a known setup
``loeo:<e>``   experiment <e> left out (types with several setups): error on a setup never seen
``final``      every labelled frame: the network that ships

Writes ``<out>/runs/arena_<type>.pt``, ``<out>/report_<type>.json`` and ``<out>/report.txt``. Frames
are read from the videos once and cached in ``<out>/frames/<type>/`` (the Rust trainer reads and
writes the same cache).

    animalpose train arena --labels ~/upload/arena_labels --out ~/upload/arena [--type all]
"""

from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from animalpose import arena as arenas
from animalpose.pose.model import PoseNet, build_targets, decode, pose_loss

IN_W, IN_H = 384, 288
STRIDE = 4
BACKBONE = {"name": "resnet18", "out_channels": 64, "pretrained": True}
LARCC_FOLDERS = Path.home() / "upload/pose_3d"  # paths3d.src(experiment) -> the videos
RUNS = ("heldout", "loeo", "final")


@dataclass
class ArenaOptions:
    """Everything ``animalpose train arena`` takes; the defaults are the shipped recipe."""

    labels: Path
    out: Path
    definitions: Path = arenas.DEFINITIONS
    type: str = "all"
    steps: int = 3000
    runs: tuple[str, ...] = RUNS  # heldout, loeo (every loeo:<e>), loeo:<e>, final
    device: str = "auto"
    videos: Path | None = None  # <videos>/<experiment>/<stem>.mp4 or <videos>/<stem>.mp4
    batch_size: int = 16
    workers: int = 8
    input_size: tuple[int, int] = (IN_W, IN_H)  # (width, height), multiples of 32
    backbone: str = "resnet18"
    pretrained: bool = True  # ImageNet start for resnet18
    init: Path | None = None  # copy every tensor of matching name and shape from this checkpoint
    lr: float = 5e-4
    seed: int = 0
    log_every: int = 500
    extra: dict = field(default_factory=dict)


def parse_runs(text: str) -> tuple[str, ...]:
    """``--run``: ``heldout``, ``loeo``, ``loeo:<experiment>``, ``final``, ``all``, or a comma list."""
    out: list[str] = []
    for part in (p.strip() for p in text.split(",")):
        if part == "all":
            out += list(RUNS)
        elif part in RUNS or part.startswith("loeo:"):
            out.append(part)
        else:
            raise ValueError(f"--run {part!r}: choose heldout, loeo, loeo:<experiment>, final or all")
    return tuple(dict.fromkeys(out))


# ---------------------------------------------------------------- labelled frames


def video_path(defn, exp, stem, videos: Path | None = None) -> Path:
    if videos is not None:
        for p in (Path(videos) / exp / f"{stem}.mp4", Path(videos) / f"{stem}.mp4"):
            if p.exists():
                return p
        return Path(videos) / exp / f"{stem}.mp4"
    if defn.sources.get("folder"):
        return Path(defn.sources["folder"]) / f"{stem}.mp4"
    sys.path.insert(0, str(LARCC_FOLDERS))
    from paths3d import src

    return src(exp) / f"{stem}.mp4"


def cache_name(exp: str, stem: str, frame: str) -> str:
    return f"{exp}__{stem}__{frame}.png"


def load_samples(defn, labels_dir: Path, cache: Path, videos: Path | None = None) -> list[dict]:
    """Every labelled frame (grey image cached as PNG) with its points in saved order."""
    data = json.loads((Path(labels_dir) / f"{defn.name}.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    samples = []
    for key, video in sorted(data["videos"].items()):
        exp, stem = key.split("/", 1)
        missing = [f for f in video["frames"] if not (cache / cache_name(exp, stem, f)).exists()]
        if missing:
            cap = cv2.VideoCapture(str(video_path(defn, exp, stem, videos)))
            for f in sorted(missing, key=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, frame = cap.read()
                if ok:
                    cv2.imwrite(str(cache / cache_name(exp, stem, f)), cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            cap.release()
        for f, pts in video["frames"].items():
            path = cache / cache_name(exp, stem, f)
            if path.exists():
                ordered = np.asarray(defn.ordered(pts), np.float32)
                samples.append({"exp": exp, "video": key, "frame": f, "path": path, "pts": ordered})
    return samples


def splits(samples: list[dict], wanted: tuple[str, ...]) -> list[tuple[str, list, list]]:
    """``(run, train, test)`` for the runs asked for, in the order heldout, loeo:<e>..., final."""
    exps = sorted({s["exp"] for s in samples})
    held: set[str] = set()
    for e in exps:
        vids = sorted({s["video"] for s in samples if s["exp"] == e})
        held |= set(vids[2::5] or vids[:1])
    runs = []
    if "heldout" in wanted:
        runs.append(("heldout", [s for s in samples if s["video"] not in held],
                     [s for s in samples if s["video"] in held]))
    if len(exps) > 1:
        for e in exps:
            if "loeo" in wanted or f"loeo:{e}" in wanted:
                runs.append((f"loeo:{e}", [s for s in samples if s["exp"] != e], [s for s in samples if s["exp"] == e]))
    if "final" in wanted:
        runs.append(("final", samples, []))
    return runs


# ---------------------------------------------------------------- data


class Frames(torch.utils.data.Dataset):
    """Whole frames scaled to the input size, as the RGB [0, 1] tensor the pose network takes; with
    ``train``, augmented and drawn so every experiment is seen equally often."""

    def __init__(self, samples, defn, train, length=None, size=(IN_W, IN_H)):
        self.samples, self.defn, self.train = samples, defn, train
        self.size = tuple(size)
        self.length = length or len(samples)
        self.images = {s["path"]: cv2.imread(str(s["path"]), cv2.IMREAD_GRAYSCALE) for s in samples}
        self.by_exp = {}
        for s in samples:
            self.by_exp.setdefault(s["exp"], []).append(s)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        s = random.choice(self.by_exp[random.choice(list(self.by_exp))]) if self.train else self.samples[i]
        in_w, in_h = self.size
        img = self.images[s["path"]].astype(np.float32)
        h, w = img.shape
        m = np.array([[in_w / w, 0, 0], [0, in_h / h, 0], [0, 0, 1]], np.float64)
        if self.train:
            m = geometric(s["pts"], m, self.size)
        img = cv2.warpAffine(img, m[:2], (in_w, in_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pts = (np.c_[s["pts"], np.ones(len(s["pts"]))] @ m[:2].T).astype(np.float32)
        if self.train:
            pts = np.asarray(self.defn.ordered(pts.tolist()), np.float32)
            img = photometric(img)
        x = torch.from_numpy(np.repeat((img / 255.0)[None], 3, 0).astype(np.float32))
        return x, torch.from_numpy(pts), torch.from_numpy(m.astype(np.float32))


def geometric(pts, base, size=(IN_W, IN_H)):
    """A random affine (on top of ``base``) that keeps every point inside the frame."""
    in_w, in_h = size
    for _ in range(20):
        a = cv2.getRotationMatrix2D((in_w / 2, in_h / 2), random.uniform(-12, 12), random.uniform(0.8, 1.2))
        a = np.vstack([a, [0, 0, 1]])
        a[:2, 2] += (random.uniform(-0.1, 0.1) * in_w, random.uniform(-0.1, 0.1) * in_h)
        if random.random() < 0.5:
            a = np.array([[-1, 0, in_w], [0, 1, 0], [0, 0, 1]], np.float64) @ a
        if random.random() < 0.5:
            a = np.array([[1, 0, 0], [0, -1, in_h], [0, 0, 1]], np.float64) @ a
        m = a @ base
        p = np.c_[pts, np.ones(len(pts))] @ m[:2].T
        if (p >= 2).all() and (p[:, 0] < in_w - 2).all() and (p[:, 1] < in_h - 2).all():
            return m
    return base


def photometric(img):
    h, w = img.shape
    img = img * random.uniform(0.6, 1.4) + random.uniform(-40, 40)
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** random.uniform(0.7, 1.4)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 2.0))
    for _ in range(random.randint(0, 3)):  # a mouse, a hand, a cable
        centre = (int(random.uniform(0, w)), int(random.uniform(0, h)))
        axes = (int(random.uniform(5, 30)), int(random.uniform(3, 15)))
        cv2.ellipse(img, centre, axes, random.uniform(0, 180), 0, 360, random.uniform(0, 80), -1)
    img = img + np.random.normal(0, random.uniform(0, 8), img.shape)
    return np.clip(img, 0, 255).astype(np.float32)


def _seed_worker(_):
    np.random.seed(torch.initial_seed() % 2**32)  # torch seeds `random` per worker, not numpy


# ---------------------------------------------------------------- train / evaluate


def backbone_cfg(opts: ArenaOptions) -> dict:
    return {**BACKBONE, "name": opts.backbone, "pretrained": opts.pretrained and opts.backbone != "tiny"}


def init_from(net: torch.nn.Module, path: Path, log=print) -> None:
    """Copy every tensor of ``path`` (``.pt`` or ``.safetensors``) whose name and shape match."""
    ckpt = read_checkpoint(path)
    own = net.state_dict()
    keep = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()
            if k in own and own[k].shape == v.shape}
    net.load_state_dict(keep, strict=False)
    log(f"    initialised {len(keep)} of {len(own)} tensors from {path}")


def train(defn, samples, steps, device, log, opts: ArenaOptions | None = None):
    opts = opts or ArenaOptions(labels=Path("."), out=Path("."), steps=steps)
    net = PoseNet(len(defn.points), backbone_cfg(opts))
    if opts.init:
        init_from(net, opts.init, log)
    net = net.to(device)
    workers = max(0, opts.workers)
    loader = torch.utils.data.DataLoader(
        Frames(samples, defn, train=True, length=steps * opts.batch_size, size=opts.input_size),
        batch_size=opts.batch_size, num_workers=workers, persistent_workers=workers > 0,
        worker_init_fn=_seed_worker if workers > 0 else None,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=opts.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opts.lr, total_steps=steps, pct_start=0.1)
    out_hw = (opts.input_size[1] // STRIDE, opts.input_size[0] // STRIDE)
    net.train()
    t0 = time.time()
    for step, (x, pts, _) in enumerate(loader):
        state = torch.full(pts.shape[:2], 2)
        tgt = build_targets(pts, state, out_hw, STRIDE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = net(x.to(device, non_blocking=True))
        loss = pose_loss({k: v.float() for k, v in out.items()}, tgt)["total"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % opts.log_every == 0 or step == steps - 1:
            log(f"    step {step:5d}  loss {loss.item():.4f}  {time.time() - t0:.0f}s")
    return net.eval()


@torch.no_grad()
def evaluate(net, defn, samples, device, size=(IN_W, IN_H)):
    """Error per point in original frame pixels, decoded as the apps decode (peak + offset)."""
    data = Frames(samples, defn, train=False, size=size)
    errs, per_frame = [], []
    for i in range(len(data)):
        x, _, m = data[i]
        out = net(x[None].to(device))
        pred, conf = decode(out["heat"].float(), out["offset"].float(), STRIDE)
        pred = pred[0].cpu().numpy()
        back = np.linalg.inv(m.numpy().astype(np.float64))
        pred = np.c_[pred, np.ones(len(pred))] @ back[:2].T
        e = np.linalg.norm(pred - samples[i]["pts"], axis=1)
        errs.append(e)
        per_frame.append(
            {
                "video": samples[i]["video"],
                "frame": samples[i]["frame"],
                "max_px": float(e.max()),
                "min_conf": float(conf.min()),
            }
        )
    e = np.concatenate(errs)
    return {
        "frames": len(samples),
        "median_px": float(np.median(e)),
        "p90_px": float(np.percentile(e, 90)),
        "max_px": float(e.max()),
        "within_5px": float((e <= 5).mean()),
        "worst": sorted(per_frame, key=lambda f: -f["max_px"])[:5],
    }


def model_cfg_for(defn, opts: ArenaOptions) -> dict:
    return {
        "backbone": {**backbone_cfg(opts), "pretrained": False},
        "num_keypoints": len(defn.points),
        "embed_dim": 64,
        "arena": defn.as_model_cfg(tuple(opts.input_size)),
    }


def save(net, defn, path, frames, opts: ArenaOptions | None = None):
    opts = opts or ArenaOptions(labels=Path("."), out=Path("."))
    state = {k: (v.half() if v.is_floating_point() else v).detach().cpu() for k, v in net.state_dict().items()}
    torch.save({"kind": "arena", "model_cfg": model_cfg_for(defn, opts), "state_dict": state,
                "trained_on_frames": frames}, path)


def report_table(rows) -> str:
    lines = [f"{'type':14s} {'test':26s} {'frames':>6s} {'median':>7s} {'90%':>6s} {'max':>6s} {'<=5px':>6s}"]
    for name, run, st in rows:
        lines.append(
            f"{name:14s} {run:26s} {st['frames']:6d} {st['median_px']:6.1f}  {st['p90_px']:5.1f}  "
            f"{st['max_px']:5.1f}  {100 * st['within_5px']:5.0f}%"
        )
    return "Arena detector (pose network), error per point in frame pixels\n" + "\n".join(lines) + "\n"


def train_arenas(opts: ArenaOptions, log=None) -> dict[str, dict]:
    """Every run of every type asked for; returns ``{type: report}``."""
    from animalpose.device import select_device

    def default_log(text):
        print(text, flush=True)

    log = log or default_log
    w, h = opts.input_size
    if w % 32 or h % 32 or w <= 0 or h <= 0:
        raise ValueError(f"--input-size {w} {h}: both must be positive multiples of 32")
    torch.manual_seed(opts.seed)
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    device = select_device(opts.device)
    out = Path(opts.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    names = arenas.available(Path(opts.definitions)) if opts.type == "all" else [opts.type]
    rows, reports = [], {}
    for name in names:
        if not (Path(opts.labels) / f"{name}.json").exists():
            log(f"{name}: no labels")
            continue
        defn = arenas.load(name, Path(opts.definitions))
        samples = load_samples(defn, Path(opts.labels), out / "frames" / name, opts.videos)
        if not samples:
            log(f"{name}: no labelled frame could be read")
            continue
        exps = sorted({s["exp"] for s in samples})
        log(f"== {name}: {len(samples)} frames, {len({s['video'] for s in samples})} videos, experiments {exps}")
        report = {"type": name, "points": defn.points, "frames": len(samples), "runs": {}}
        for run, train_set, test_set in splits(samples, tuple(opts.runs)):
            log(f"  -- {run}: train {len(train_set)} frames, test {len(test_set)}")
            if not train_set:
                log("     nothing to train on")
                continue
            net = train(defn, train_set, opts.steps, device, log, opts)
            if test_set:
                stats = evaluate(net, defn, test_set, device, opts.input_size)
                report["runs"][run] = stats
                rows.append((name, run, stats))
                log(
                    f"     {run}: median {stats['median_px']:.1f} px, 90% {stats['p90_px']:.1f} px, "
                    f"max {stats['max_px']:.1f} px, {100 * stats['within_5px']:.0f}% within 5 px"
                )
            else:
                path = out / "runs" / f"arena_{name}.pt"
                save(net, defn, path, len(samples), opts)
                log(f"     saved {path}")
        (out / f"report_{name}.json").write_text(json.dumps(report, indent=2))
        reports[name] = report
    text = report_table(rows)
    (out / "report.txt").write_text(text)
    log(text)
    return reports


# ---------------------------------------------------------------- inference


def read_checkpoint(path: str | Path) -> dict:
    """A checkpoint dict from a ``.pt`` (this trainer) or a ``.safetensors`` (the Rust trainer)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"no checkpoint at {path}")
    with path.open("rb") as fh:
        head = fh.read(2)
    if head == b"PK":  # torch.save's zip archive
        return torch.load(path, map_location="cpu", weights_only=False)
    from animalpose.export.safetensors import checkpoint_from_safetensors

    return checkpoint_from_safetensors(path)


class ArenaDetector:
    """An arena checkpoint ready to find its points in a grey frame, as the Rust ``ArenaModel`` does:
    the frame scaled to the input size (``cv2.warpAffine`` with a pure scale), peak + offset decoding,
    points back in frame pixels."""

    def __init__(self, path: str | Path, device: str = "cpu"):
        ckpt = read_checkpoint(path)
        if ckpt.get("kind") != "arena":
            raise ValueError(f"{path} holds a {ckpt.get('kind')} network, not an arena detector")
        cfg = ckpt["model_cfg"]
        self.arena = cfg["arena"]
        self.input_size = tuple(self.arena["input_size"])
        self.net = PoseNet(cfg.get("num_keypoints", len(self.arena["points"])),
                           {**cfg.get("backbone", {}), "pretrained": False}, cfg.get("embed_dim", 64),
                           cfg.get("context", False))
        state = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        # The Rust trainer does not write BatchNorm's num_batches_tracked counters (unused in eval).
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise ValueError(f"{path}: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.device = torch.device(device)
        self.net = self.net.to(self.device).eval()
        self.trained_on_frames = ckpt.get("trained_on_frames")

    @property
    def points(self) -> list[str]:
        return list(self.arena["points"])

    @torch.no_grad()
    def locate(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(points (K, 2) in frame pixels, confidences (K,))`` of one grey (or BGR) frame."""
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape
        in_w, in_h = self.input_size
        m = np.array([[in_w / w, 0, 0], [0, in_h / h, 0]], np.float64)
        img = cv2.warpAffine(frame.astype(np.float32), m, (in_w, in_h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        x = torch.from_numpy(np.repeat((img / 255.0)[None, None], 3, 1).astype(np.float32)).to(self.device)
        out = self.net(x)
        pred, conf = decode(out["heat"].float(), out["offset"].float(), STRIDE)
        pred = pred[0].cpu().numpy().astype(np.float64)
        pred[:, 0] *= w / in_w
        pred[:, 1] *= h / in_h
        return pred, conf[0].cpu().numpy()

    def layout(self, pts) -> dict:
        """Floor and zones from points in saved order (``animalpose.arena.Arena.layout``)."""
        defn = arenas.Arena(name=self.arena["name"], points=self.points, order="polygon",
                            floor=self.arena.get("floor", []), zones=self.arena.get("zones", []))
        return defn.layout([tuple(p) for p in pts])
