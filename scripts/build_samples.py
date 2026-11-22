"""Build `samples/` (the profiles the desktop apps ship) and `profile-pack/` (every rig's profile).

The apps ship Default (the general pipeline) and one test profile per experiment: `TESTS` names
which rig's profile becomes "3 Chamber Test", "Open Field Test", "Plus Maze Test" and "Grooming
Test", and `samples/` carries every network they use. `profile-pack/` holds every rig's profile,
config, camera model and reference pictures, but no networks: its manifest `requires` the ones
the apps ship. A person installs it from the apps (Settings > Library > Import > Profile Pack);
releases also carry it as `animalpose-profiles-v<version>.zip`.

Each rig profile is one experiment setup from the lab's recordings: a standalone pipeline config (the
repository's `configs/pipeline.yaml` plus the setup's `assay:` section), the fine-tuned networks,
the setup's arena detector (scripts/train_arena.py) and, where it has one, its calibrated camera
pair. `manifest.json` lists every file with its SHA-256; the apps and `animalpose samples check`
refuse a file whose hash differs (for example a git-lfs pointer).

    python scripts/build_samples.py --models <dir with detector_ft.pt, pose_*.pt, temporal_real.pt> \\
        --calibration <dir with <rig>_cams.json and <rig>_calib.json> --arena <dir with arena_<type>.pt>

A calibration's reference pictures (`<rig>_cams.references/<camera>.png`, for drift correction)
are bundled beside it when present.

Run it again when new networks, detectors or calibrations arrive: a setup missing its calibration
(or, without one, its arena detector) is skipped and listed. The output replaces `samples/` and
`profile-pack/`.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
PACK = ROOT / "profile-pack"

# The rig profile behind each test profile the apps ship.
TESTS = {
    "Three Chamber (Pre-Cd F2)": "3 Chamber Test",
    "Open Field (Pre-Cd F2 Video)": "Open Field Test",
    "Plus Maze": "Plus Maze Test",
    "Grooming": "Grooming Test",
}
DEFAULT = {"name": "Default", "config": None, "models": {}, "classify_behavior": True, "camera_model": None, "views": {}}

# (profile name, rig, assay experiment = arena type, folder on larcc, has a calibrated camera pair).
# Setups of one experiment were filmed with the cameras placed differently (each has its own
# calibration), so each is its own profile, named after its recording batch.
SETUPS = [
    ("Three Chamber (Pre-Cd F2)", "3_Chamber", "three_chamber", "~/upload/Pre-Cd F2 13wks/3 Chamber", True),
    (
        "Three Chamber (Pre-Cd F2 Video)",
        "3_Chambers_Video",
        "three_chamber",
        "~/upload/Pre-Cd F2 13wks/3 Chambers Video",
        True,
    ),
    ("Open Field (Pre-Cd F2 Video)", "Open_Field_Video", "open_field", "~/upload/Pre-Cd F2 13wks/Open Field Video", True),
    ("Three Chamber (Batch 2)", "Three_Chamber", "three_chamber", "~/upload2/Three Chamber", True),
    ("Grooming", "grooming", "grooming", "~/upload2/grooming", True),
    ("Open Field (Batch 2)", "opf", "open_field", "~/upload2/opf", True),
    ("Plus Maze", "plus_maze", "plus_maze", "~/upload3/plus maze", False),
]

# The networks, newest first: the first file found for each kind is bundled, under the second name.
NETWORKS = {
    "detector": [("detector_ft.pt", "detector-ft")],
    "pose": [("pose_mv2.pt", "pose-mv2"), ("pose_mv.pt", "pose-mv"), ("pose_ft.pt", "pose-ft")],
    "temporal": [("temporal_real.pt", "temporal-real")],
    "behavior": [("behavior_cai3d.pt", "behavior-3d"), ("behavior_cai.pt", "behavior-2d")],
}

# Every bundled file name starts with this, so samples never collide with a user's own files.
PREFIX = "sample-"

# The default cup radius when a calibration has none (box units).
CUP_RADIUS = 0.08

# samples/ is stored in plain git, not git-lfs (.gitattributes); GitHub warns above 50 MB a file.
MAX_BYTES = 50_000_000


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_lfs_pointer(path):
    with path.open("rb") as f:
        return f.read(64).startswith(b"version https://git-lfs")


def bundle(source, dest):
    """Copies a checkpoint, saved again so its archive is named after the bundled file rather than
    the training run (torch names the archive's folder after the file it was saved as)."""
    import torch

    torch.save(torch.load(source, map_location="cpu", weights_only=False), dest)


def config_for(base, rig, experiment, calib):
    config = {key: value for key, value in base.items() if key not in ("checkpoints", "extends")}
    config["checkpoints"] = {kind: None for kind in ("detector", "pose", "temporal", "behavior", "arena")}
    tracker = dict(config.get("tracker", {}))
    # Three-chamber side views also see the caged mice; the assay picks the test mouse.
    tracker["max_animals"] = 3 if experiment == "three_chamber" else 1
    if tracker["max_animals"] == 1:
        # One free animal, fixed cameras: a detection on part of the scene (a table leg, a wall
        # bracket) differs nowhere from the median background and is dropped. Without this the
        # lost animal is re-identified with that detection and stays on it. Not with caged mice,
        # which sit in one place all session and so belong to the median background.
        config["pipeline"] = {**config.get("pipeline", {}), "background_filter": True}
    config["tracker"] = tracker
    assay = {
        "experiment": experiment,
        "arena": {
            "rig": rig,
            "width": round(float(calib["box_width"]) / float(calib.get("box_length", 1.0)), 4) if calib else 1.0,
            "top_view": "top",
            "side_view": "side",
        },
    }
    cups = (calib or {}).get("cups_xy") or {}
    if experiment == "three_chamber" and cups:
        assay["cups"] = [
            {
                "name": name,
                "center": [round(float(x), 4), round(float(y), 4)],
                "radius": CUP_RADIUS,
                "height": round(float(calib.get("cup_height", 0.15)), 4),
            }
            for name, (x, y) in sorted(cups.items())
        ]
    config["assay"] = assay
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--arena", type=Path, help="trained arena detectors, arena_<type>.pt (scripts/train_arena.py)")
    parser.add_argument("--out", type=Path, default=SAMPLES, help="the apps' bundle")
    parser.add_argument("--pack", type=Path, default=PACK, help="the profile pack")
    args = parser.parse_args()

    networks, bundled = {}, {}
    for kind, names in NETWORKS.items():
        found = next(((args.models / n, b) for n, b in names if (args.models / n).is_file()), None)
        if found is None:
            if kind in ("detector", "pose"):
                looked = ", ".join(n for n, _ in names)
                parser.error(f"no {kind} network in {args.models} (looked for {looked})")
            continue
        found, bundled[kind] = found
        if is_lfs_pointer(found):
            parser.error(f"{found} is a git-lfs pointer, not the network")
        if found.stat().st_size > MAX_BYTES:
            size = found.stat().st_size / 1e6
            parser.error(f"{found} is {size:.0f} MB; samples are stored in plain git, keep each under 50 MB")
        networks[kind] = found

    base = yaml.safe_load((ROOT / "configs/pipeline.yaml").read_text())
    # Every rig's profile is built here first, then split into the bundle and the pack.
    out = args.out.with_name(args.out.name + ".all")
    if out.exists():
        shutil.rmtree(out)
    files = []

    def add(rel, write):
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path)
        files.append({"path": rel, "sha256": sha256(path), "bytes": path.stat().st_size})

    model_names = {}
    for kind, source in networks.items():
        name = f"{PREFIX}{bundled[kind]}.pt"
        model_names[kind] = name
        add(f"models/{kind}/{name}", lambda p, s=source: bundle(s, p))
    arena_names = {}  # arena type -> bundled detector
    for _, _, experiment, _, _ in SETUPS:
        source = args.arena / f"arena_{experiment}.pt" if args.arena else None
        if source is None or experiment in arena_names or not source.is_file():
            continue
        if source.stat().st_size > MAX_BYTES or is_lfs_pointer(source):
            parser.error(f"{source} is not a network under 50 MB")
        arena_names[experiment] = f"{PREFIX}arena-{experiment.replace('_', '-')}.pt"
        add(f"models/arena/{arena_names[experiment]}", lambda p, s=source: bundle(s, p))

    profiles, skipped = [], []
    for profile_name, rig, experiment, folder, calibrated in SETUPS:
        cams = args.calibration / f"{rig}_cams.json"
        calib = args.calibration / f"{rig}_calib.json"
        if calibrated and not (cams.is_file() and calib.is_file()):
            skipped.append(f"{profile_name}: no {cams.name} / {calib.name} yet")
            continue
        if not calibrated and experiment not in arena_names:
            skipped.append(f"{profile_name}: no calibration and no arena detector")
            continue
        slug = PREFIX + rig.lower().replace("_", "-")
        calib_data = json.loads(calib.read_text()) if calibrated else None
        if calibrated:
            names = [c.get("name") for c in json.loads(cams.read_text())]
            if names != ["top", "side"]:
                parser.error(f"{cams} cameras are {names}, expected [top, side]")
        config = config_for(base, slug, experiment, calib_data)
        header = (
            f"# {profile_name}: {folder} (larcc). Standalone: no `extends`, the networks come from the profile.\n"
            f"# Multiview: put each top/side pair in its own folder as top.mp4 and side.mp4.\n"
        )
        add(f"configs/{slug}.yaml", lambda p, c=config: p.write_text(header + yaml.safe_dump(c, sort_keys=False)))
        if calibrated:
            add(f"cameras/{slug}.json", lambda p, s=cams: shutil.copy2(s, p))
            # The pictures the cameras were calibrated against (<rig>_cams.references/<camera>.png):
            # with them the app corrects a camera that has turned since (multiview drift).
            refs = cams.with_suffix(".references")
            for pic in sorted(refs.glob("*.png")) if refs.is_dir() else []:
                add(f"cameras/{slug}.references/{pic.name}", lambda p, s=pic: shutil.copy2(s, p))
        models = dict(model_names)
        if experiment in arena_names:
            models["arena"] = arena_names[experiment]
        profile = {
            "name": profile_name,
            "config": f"{slug}.yaml",
            "models": models,
            "classify_behavior": "behavior" in model_names,
            "camera_model": f"{slug}.json" if calibrated else None,
            "views": {},
        }
        file_name = profile_name.replace(" ", "-")
        add(f"profiles/{file_name}.json", lambda p, d=profile: p.write_text(json.dumps(d, indent=2) + "\n"))
        profiles.append(profile_name)

    manifest = {
        "version": 1,
        "about": "Sample profiles from the lab's recordings (larcc). Built by scripts/build_samples.py.",
        "networks": model_names,
        "arena_detectors": arena_names,
        "profiles": profiles,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    split(out, args.out, args.pack)
    shutil.rmtree(out)
    rows = "\n".join(f"| {name} | {folder} | {exp} |" for name, _, exp, folder, _ in SETUPS if name in profiles)
    networks_text = ", ".join(f"{kind}: {name}" for kind, name in model_names.items())
    networks_text += "; arena detectors: " + (", ".join(arena_names.values()) or "none")
    pending = "".join(f"\n- {line}" for line in skipped) or "\n- none"
    tests = "\n".join(f"| {test} | {rig} |" for rig, test in TESTS.items() if rig in profiles)
    (args.out / "README.md").write_text(
        "# Sample profiles\n\n"
        "Installed into `~/AnimalPose` by the desktop apps on launch (see the root `README.md`): Default (the general\n"
        "pipeline) and one test profile per experiment. Every rig's profile is in the profile pack (`../profile-pack/`).\n"
        "Generated by `scripts/build_samples.py`; do not edit by hand. `manifest.json` lists every file and its SHA-256.\n\n"
        "| Test profile | Made from |\n| --- | --- |\n"
        f"{tests}\n\nNetworks: {networks_text}.\n"
    )
    (args.pack / "README.md").write_text(
        "# Profile pack: every rig\n\n"
        "One profile per lab rig (its config, camera model and reference pictures). The apps ship only Default and one\n"
        "test per experiment; install this pack for the rest: in AnimalPose, Settings > Library > Import > Profile Pack…\n"
        "(this folder) or Profile Pack (.zip)… (`animalpose-profiles-v<version>.zip` from a release). Profiles you edited\n"
        "are kept. The networks it uses come with the app (`requires` in `manifest.json`).\n\n"
        "Check it with `animalpose samples check profile-pack`.\n"
        "Generated by `scripts/build_samples.py`; do not edit by hand.\n\n"
        "| Profile | Recordings | Experiment |\n| --- | --- | --- |\n"
        f"{rows}\n\nNot included yet:{pending}\n"
    )
    print(f"{len(profiles)} rig profiles in {args.pack}; Default and {len(TESTS)} tests in {args.out}")
    for line in skipped:
        print(f"skipped {line}")


def split(full, bundle, pack):
    """`full` (every rig's profile and every network) into the apps' `bundle` (Default and the
    `TESTS`, with every network) and the profile `pack` (every rig's profile, no networks)."""
    manifest = json.loads((full / "manifest.json").read_text())
    entries = manifest["files"]
    profile_files = [e["path"] for e in entries if e["path"].startswith("profiles/")]
    by_name = {json.loads((full / rel).read_text())["name"]: rel for rel in profile_files}
    models = [e for e in entries if e["path"].startswith("models/")]
    for out in (bundle, pack):
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)

    def put(out, rel, write, listing):
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path)
        listing.append({"path": rel, "sha256": sha256(path), "bytes": path.stat().st_size})

    pack_files = []
    for e in entries:
        if e["path"].split("/")[0] in ("profiles", "configs", "cameras"):
            put(pack, e["path"], lambda p, s=full / e["path"]: shutil.copy2(s, p), pack_files)
    (pack / "manifest.json").write_text(json.dumps({
        "version": 1,
        "name": "AnimalPose rig profiles",
        "about": "Every lab rig's profile (config, camera model, reference pictures). Install from AnimalPose: "
                 "Settings > Library > Import > Profile Pack. The networks it names come with the app. "
                 "Built by scripts/build_samples.py.",
        "profiles": manifest["profiles"],
        "files": pack_files,
        "requires": [{"path": e["path"], "sha256": e["sha256"]} for e in models],
    }, indent=2) + "\n")

    bundle_files, names = [], ["Default"]
    for e in models:
        put(bundle, e["path"], lambda p, s=full / e["path"]: shutil.copy2(s, p), bundle_files)
    put(bundle, "profiles/Default.json", lambda p: p.write_text(json.dumps(DEFAULT, indent=2) + "\n"), bundle_files)
    needed = set()
    for rig, test in TESTS.items():
        if rig not in by_name:
            continue
        profile = json.loads((full / by_name[rig]).read_text())
        profile["name"] = test
        put(bundle, f"profiles/{test.replace(' ', '-')}.json",
            lambda p, d=profile: p.write_text(json.dumps(d, indent=2) + "\n"), bundle_files)
        needed.add(f"configs/{profile['config']}")
        if profile.get("camera_model"):
            needed.add(f"cameras/{profile['camera_model']}")
            refs = full / "cameras" / Path(profile["camera_model"]).with_suffix(".references")
            needed |= {f"cameras/{refs.name}/{pic.name}" for pic in refs.glob("*.png")} if refs.is_dir() else set()
        names.append(test)
    for rel in sorted(needed):
        put(bundle, rel, lambda p, s=full / rel: shutil.copy2(s, p), bundle_files)
    about = ("The apps' sample profiles: Default and one test per experiment. Every rig's profile is in the profile pack "
             "(profile-pack/, or animalpose-profiles-<version>.zip). Built by scripts/build_samples.py.")
    (bundle / "manifest.json").write_text(json.dumps({
        "version": 1, "about": about, "networks": manifest["networks"], "arena_detectors": manifest["arena_detectors"],
        "profiles": names, "files": bundle_files}, indent=2) + "\n")


if __name__ == "__main__":
    main()
