"""Package the native binaries built on this host, or the shared model bundle."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
LICENSE = ROOT / "LICENSE"
# The desktop app's icon (docs/icons/minimal.svg, rendered by scripts/make_icons.sh).
ICON = ROOT / "rust/assets/icon.png"
ICON_PATH = Path("usr/share/icons/hicolor/256x256/apps/animalpose-gui.png")
BINARIES = ("animalpose", "animalpose-gui")
RUST_PACKAGE = tomllib.loads((ROOT / "rust/Cargo.toml").read_text())["package"]
VERSION = RUST_PACKAGE["version"]
PACKAGE_LICENSE = RUST_PACKAGE["license"]


# The general models: the configs `animalpose predict` reads by default and the checkpoints they name.
CONFIGS = [
    ROOT / f"configs/{name}.yaml"
    for name in ("pipeline", "detector", "pose", "temporal", "temporal3d", "behavior", "behavior3d")
]
CHECKPOINTS = [ROOT / f"weights/{model}_general.pt" for model in ("detector", "pose", "temporal", "behavior")]


def run(*args):
    subprocess.run(args, check=True)


def host():
    """`(system, label, arch)` of this machine, e.g. `("darwin", "macos", "aarch64")`."""
    system = platform.system().lower()
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    label = {"linux": "linux", "darwin": "macos", "windows": "windows"}[system]
    return system, label, arch


def exe(name):
    return name + (".exe" if platform.system() == "Windows" else "")


def checkpoints():
    for path in CHECKPOINTS:
        if not zipfile.is_zipfile(path):
            raise ValueError(f"{path} is missing or invalid. Run `git lfs pull`.")
    return CHECKPOINTS


def app_data(root):
    """What the desktop app reads, laid out as it looks for it: the sample profiles (`samples/`) and
    the general models (`configs/` beside `weights/`)."""
    shutil.copytree(check_samples(), root / "samples")
    (root / "configs").mkdir(parents=True)
    for path in CONFIGS:
        shutil.copy2(path, root / "configs")
    (root / "weights").mkdir()
    for path in checkpoints():
        shutil.copy2(path, root / "weights")


def smoke(exe_dir, cli):
    """The CLI put beside the desktop app predicts with the general models the package ships
    (FFmpeg from PATH). Removed again before the package is made."""
    # Its own name: `animalpose` is the macOS app's `AnimalPose` on a case-insensitive disk.
    probe = exe_dir / exe("animalpose-package-check")
    if probe.exists():
        raise ValueError(f"{probe} already exists")
    shutil.copy2(cli, probe)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            env = {key: value for key, value in os.environ.items() if not key.startswith("ANIMALPOSE_")}
            run_args = [probe, "predict", "--synthetic", "--max-frames", "2", "--out", "result"]
            subprocess.run(run_args, cwd=tmp, env=env, check=True)
            for name in ("tracks.csv", "overlay.mp4"):
                if not (Path(tmp) / "result" / name).stat().st_size:
                    raise ValueError(f"the packaged app wrote an empty {name}")
    finally:
        probe.unlink()


SAMPLES = ROOT / "samples"
PROFILE_PACK = ROOT / "profile-pack"


def check_samples(folder=SAMPLES):
    """A sample bundle (`samples/` or the profile pack `profile-pack/`, built by
    scripts/build_samples.py): every file present, real (not a git-lfs pointer) and with the SHA-256
    its manifest lists. The GUI binaries then load and run each profile (`--check-samples`) before
    it ships."""
    manifest = json.loads((folder / "manifest.json").read_text())
    for entry in manifest["files"]:
        path = folder / entry["path"]
        with path.open("rb") as f:
            if f.read(24).startswith(b"version https://git-lfs"):
                raise ValueError(f"{path} is a git-lfs pointer. Run `git lfs pull`.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"{path} has SHA-256 {digest}, {folder.name}/manifest.json lists {entry['sha256']}")
    return folder


def gui_folder(binary, root, cli):
    """The desktop app in one folder: the executable beside the sample profiles and the general
    models. Checked by running the CLI from inside it."""
    root.mkdir(parents=True)
    shutil.copy2(binary, root)
    shutil.copy2(LICENSE, root)
    app_data(root)
    smoke(root, cli)
    return root


def portable(binary, dest, name, cli):
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(dest / f"{name}.tar.gz", "w:gz") as archive:
        if binary.name.startswith("animalpose-gui"):
            archive.add(gui_folder(binary, Path(tmp) / name, cli), arcname=name)
        else:
            archive.add(binary, arcname=f"{name}/{binary.name}")
            archive.add(LICENSE, arcname=f"{name}/LICENSE")


def linux_packages(binary, dest, arch):
    name = binary.name
    gui = name.endswith("-gui")
    description = "AnimalPose desktop app" if gui else "AnimalPose command-line tools"
    deb_arch = {"x86_64": "amd64", "aarch64": "arm64"}[arch]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root = work / "package"
        (root / "usr/bin").mkdir(parents=True)
        shutil.copy2(binary, root / "usr/bin")
        license_path = Path(f"usr/share/doc/{name}/copyright")
        (root / license_path.parent).mkdir(parents=True)
        shutil.copy2(LICENSE, root / license_path)
        if gui:
            # The sample profiles and the general models, found from /usr/bin as ../share/animalpose.
            app_data(root / "usr/share/animalpose")

        deb_deps = ["libc6 (>= 2.35)", "libgcc-s1"]
        deb_recommends = ["ffmpeg", "curl"]
        rpm_deps = []
        if gui:
            deb_recommends.append("xdg-desktop-portal")
            desktop = root / "usr/share/applications/animalpose-gui.desktop"
            desktop.parent.mkdir(parents=True)
            desktop.write_text(
                "[Desktop Entry]\nType=Application\nName=AnimalPose\nExec=animalpose-gui\n"
                "Icon=animalpose-gui\nStartupWMClass=animalpose-gui\nTerminal=false\nCategories=Science;Video;\n"
            )
            icon = root / ICON_PATH
            icon.parent.mkdir(parents=True)
            shutil.copy2(ICON, icon)
            deb_deps.extend(
                [
                    "libgl1",
                    "libegl1",
                    "libx11-6",
                    "libxcursor1",
                    "libxi6",
                    "libxrandr2",
                    "libxkbcommon0",
                    "libxkbcommon-x11-0",
                    "libwayland-client0",
                    "libwayland-egl1",
                ]
            )
            # OpenGL and window-system libraries can be loaded at runtime by the GUI.
            rpm_deps = [
                f"Requires: {lib}()(64bit)"
                for lib in (
                    "libGL.so.1",
                    "libEGL.so.1",
                    "libX11.so.6",
                    "libXcursor.so.1",
                    "libXi.so.6",
                    "libXrandr.so.2",
                    "libxkbcommon.so.0",
                    "libxkbcommon-x11.so.0",
                    "libwayland-client.so.0",
                    "libwayland-egl.so.1",
                )
            ]
            rpm_deps.append("Recommends: xdg-desktop-portal")

        (root / "DEBIAN").mkdir()
        (root / "DEBIAN/control").write_text(
            f"Package: {name}\nVersion: {VERSION}\nSection: science\nPriority: optional\n"
            f"Architecture: {deb_arch}\nMaintainer: AnimalPose contributors\n"
            f"Depends: {', '.join(deb_deps)}\nRecommends: {', '.join(deb_recommends)}\nDescription: {description}\n"
        )
        deb = dest / f"{name}_{VERSION}_{deb_arch}.deb"
        run("dpkg-deb", "--root-owner-group", "--build", root, deb)
        run("dpkg-deb", "--info", deb)

        spec = work / f"{name}.spec"
        spec.write_text(
            "\n".join(
                [
                    f"Name: {name}",
                    f"Version: {VERSION}",
                    "Release: 1",
                    f"Summary: {description}",
                    f"License: {PACKAGE_LICENSE}",
                    *rpm_deps,
                    "",
                    "%description",
                    description,
                    "",
                    "%install",
                    'mkdir -p "%{buildroot}"',
                    f'cp -a "{root}/usr" "%{{buildroot}}/"',
                    "",
                    "%files",
                    f"%license /{license_path}",
                    f"/usr/bin/{name}",
                    *(
                        [
                            "/usr/share/applications/animalpose-gui.desktop",
                            f"/{ICON_PATH}",
                            "/usr/share/animalpose",
                        ]
                        if gui
                        else []
                    ),
                    "",
                ]
            )
        )
        run("rpmbuild", "--define", f"_topdir {work}", "--define", "_build_id_links none", "--target", arch, "-bb", spec)
        rpm = work / f"RPMS/{arch}/{name}-{VERSION}-1.{arch}.rpm"
        run("rpm", "-qpl", rpm)
        shutil.copy2(rpm, dest)


def macos_app(dest, name, cli):
    """The native SwiftUI app (`macos/`), built and bundled by `macos/build-app.sh` with the sample
    profiles and the general models, on a disk image."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = {**os.environ, "ANIMALPOSE_VERSION": VERSION}
        subprocess.run([ROOT / "macos/build-app.sh", root], check=True, env=env)
        app = root / "AnimalPose.app"
        smoke(app / "Contents/MacOS", cli)
        run("codesign", "--verify", "--strict", "--deep", app)
        (root / "Applications").symlink_to("/Applications")
        shutil.copy2(LICENSE, root)
        image = dest / f"{name}.dmg"
        run(
            "hdiutil", "create", "-ov", "-format", "UDZO", "-fs", "HFS+", "-volname", "AnimalPose", "-srcfolder", root, image
        )
        run("hdiutil", "verify", image)


def windows_exe(binary, dest, name, gui, cli=None):
    """The CLI as a lone `.exe`; the desktop app as a `.zip` of its folder (see `gui_folder`)."""
    # PE has distinct subsystem values for a desktop app (2) and a console app (3).
    with binary.open("rb") as exe:
        exe.seek(0x3C)
        pe_offset = struct.unpack("<I", exe.read(4))[0]
        exe.seek(pe_offset)
        if exe.read(4) != b"PE\0\0":
            raise ValueError(f"{binary} is not a Windows executable")
        exe.seek(pe_offset + 4 + 20 + 68)
        subsystem = struct.unpack("<H", exe.read(2))[0]
    if subsystem != (2 if gui else 3):
        raise ValueError(f"{binary} has the wrong Windows subsystem ({subsystem})")
    if not gui:
        shutil.copy2(binary, dest / f"{name}.exe")
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = gui_folder(binary, Path(tmp) / name, cli)
        with zipfile.ZipFile(dest / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.rglob("*")):
                archive.write(path, path.relative_to(folder.parent))


def native(binaries, dest):
    system, label, arch = host()
    if system == "darwin" and arch != "aarch64":
        raise ValueError(f"macOS packages are for Apple Silicon only, not {arch}")
    suffix = ".exe" if system == "windows" else ""
    cli = binaries / f"animalpose{suffix}"
    version = subprocess.check_output([cli, "--version"], text=True).strip()
    if version != f"animalpose {VERSION}":
        raise ValueError(f"{cli} reports {version!r}, expected animalpose {VERSION}")
    # The sample profiles load and run in the GUI build before they ship with it.
    run(binaries / f"animalpose-gui{suffix}", "--check-samples", check_samples())
    # Every rig's profile, installed over them as a person would from the Import menu.
    run(binaries / f"animalpose-gui{suffix}", "--check-samples", check_samples(PROFILE_PACK))
    for program in BINARIES:
        binary = binaries / f"{program}{suffix}"
        name = f"{program}-v{VERSION}-{label}-{arch}"
        if system == "windows":
            windows_exe(binary, dest, name, gui=program == "animalpose-gui", cli=cli)
        elif system == "darwin" and program == "animalpose-gui":
            macos_app(dest, name, cli)
        else:
            portable(binary, dest, name, cli)
            if system == "linux":
                linux_packages(binary, dest, arch)


def models(dest):
    samples = [path for path in sorted(check_samples().rglob("*")) if path.is_file()]
    with zipfile.ZipFile(dest / f"animalpose-models-v{VERSION}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        # Unzipped into ~/.animalpose, for the CLI; the desktop packages ship the same files.
        for path in [*CONFIGS, *checkpoints(), *samples, LICENSE]:
            archive.write(path, path.relative_to(ROOT))
    profiles(dest)


def profiles(dest):
    """Every rig's profile (`profile-pack/`) as a download the apps install from Import > Profile
    Pack (.zip)…: one folder, `animalpose-profiles-v<version>/`, inside the zip."""
    pack = check_samples(PROFILE_PACK)
    name = f"animalpose-profiles-v{VERSION}"
    with zipfile.ZipFile(dest / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(pack.rglob("*")):
            if path.is_file():
                archive.write(path, f"{name}/{path.relative_to(pack).as_posix()}")
    return dest / f"{name}.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("version", "native", "models", "profiles"))
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--binaries", type=Path, default=ROOT / "rust/target/release")
    args = parser.parse_args()
    python_package = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for field in ("version", "license"):
        if RUST_PACKAGE[field] != python_package[field]:
            parser.error(f"Rust and Python disagree on {field}: {RUST_PACKAGE[field]!r} and {python_package[field]!r}")
    gpl_text = LICENSE.read_text().lstrip().startswith("GNU GENERAL PUBLIC LICENSE")
    if gpl_text != PACKAGE_LICENSE.startswith("GPL-"):
        parser.error(f"LICENSE and the package license {PACKAGE_LICENSE!r} disagree")
    if args.kind == "version":
        print(VERSION)
        return
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if args.kind == "native":
        native(args.binaries.resolve(), dest)
    elif args.kind == "profiles":
        print(profiles(dest))
    else:
        models(dest)


if __name__ == "__main__":
    main()
