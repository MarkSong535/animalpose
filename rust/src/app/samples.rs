//! Sample profiles shipped with the apps: experiment setups (config, networks, camera pair) that
//! are installed into the library on launch. The apps ship a few test profiles (`samples/`); every
//! rig's profile comes as a separate profile pack (`profile-pack/`, or its `.zip`) that a person
//! installs from the Import menu ([`install_pack`]). A pack holds profiles, configs and camera
//! models only; the networks it names (`requires` in its manifest) come with the apps.
//!
//! The bundle is `samples/` in the repository (built by `scripts/build_samples.py`), copied into
//! `AnimalPose.app/Contents/Resources/samples` by `macos/build-app.sh` and next to the binaries by
//! `scripts/package_release.py`. `manifest.json` lists every file with its SHA-256.
//!
//! Installing never loses a person's work. Each installed file's hash is remembered in the
//! settings (`samples`), and so is the manifest's: a launch with the same bundle does nothing.
//!
//! | In the library | Installed |
//! | --- | --- |
//! | missing, never installed | copied |
//! | missing, installed before | left out (it was deleted on purpose) |
//! | the sample's current contents | nothing to do |
//! | what was installed last time | replaced by the newer sample |
//! | anything else (edited, or a person's own file of that name) | kept |
//!
//! A file an earlier bundle installed that the current one no longer lists is removed when it is
//! still exactly as installed and no profile pack installed it too ([`Installed::retired`]).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use tempfile::NamedTempFile;

use super::library::{Library, Profile, Settings, MODEL_KINDS};
use crate::assay::output::sha256_cached;
use crate::models::{self, ModelKind};

#[derive(Debug, Deserialize)]
pub(crate) struct Manifest {
    pub(crate) version: u32,
    /// A profile pack's name (empty for the apps' own bundle).
    #[serde(default)]
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) profiles: Vec<String>,
    pub(crate) files: Vec<Entry>,
    /// Library files a profile pack needs but does not carry: the apps' sample networks.
    #[serde(default)]
    pub(crate) requires: Vec<Entry>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Entry {
    /// Relative to the bundle: `models/<kind>/…`, `configs/…`, `cameras/…` (a camera model, or
    /// its `<model>.references/<camera>.png`) or `profiles/…`.
    pub(crate) path: String,
    pub(crate) sha256: String,
}

/// What an install did.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Installed {
    pub(crate) added: Vec<String>,
    pub(crate) updated: Vec<String>,
    /// Edited or deleted in the library since the last install, so left alone.
    pub(crate) kept: Vec<String>,
    /// Installed by an earlier bundle, no longer shipped, unchanged: removed.
    pub(crate) retired: Vec<String>,
}

/// The bundle shipped with this binary: `ANIMALPOSE_SAMPLES`, the macOS app's resources, next to
/// the executable, a Linux package's `share/`, the checkout's `samples/`, or the model bundle
/// unzipped into `~/.animalpose`.
pub(crate) fn locate() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("ANIMALPOSE_SAMPLES") {
        candidates.push(dir.into());
    }
    if let Some(exe) = &exe_dir {
        candidates.push(exe.join("../Resources/samples"));
        candidates.push(exe.join("samples"));
        candidates.push(exe.join("../share/animalpose/samples"));
    }
    if let Some(root) = crate::data::repo_root() {
        candidates.push(root.join("samples"));
    }
    // The model bundle (`animalpose-models-*.zip`) unzipped into ~/.animalpose.
    if let Some(home) = std::env::home_dir() {
        candidates.push(home.join(".animalpose/samples"));
    }
    candidates
        .into_iter()
        .find(|dir| dir.join("manifest.json").is_file())
}

pub(crate) fn read_manifest(dir: &Path) -> Result<Manifest> {
    let path = dir.join("manifest.json");
    let bytes = fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let manifest: Manifest = serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is not valid", path.display()))?;
    ensure!(
        manifest.version == 1,
        "sample bundle version {} is not supported",
        manifest.version
    );
    Ok(manifest)
}

/// Every file of the bundle is present, is not a git-lfs pointer, and has its listed SHA-256.
pub(crate) fn verify(dir: &Path) -> Result<Manifest> {
    let manifest = read_manifest(dir)?;
    for entry in &manifest.files {
        let path = dir.join(&entry.path);
        ensure!(path.is_file(), "{} is missing", path.display());
        let mut head = [0u8; 24];
        let n = std::io::Read::read(&mut fs::File::open(&path)?, &mut head)?;
        ensure!(
            !head[..n].starts_with(b"version https://git-lfs"),
            "{} is a git-lfs pointer; run `git lfs pull`",
            path.display()
        );
        let actual = sha256_cached(&path)?;
        ensure!(
            actual.eq_ignore_ascii_case(&entry.sha256),
            "{} has SHA-256 {actual}, the manifest lists {}",
            path.display(),
            entry.sha256
        );
    }
    Ok(manifest)
}

/// Where a bundle file other than a profile goes in the library.
fn destination(library: &Library, rel: &str) -> Result<Option<PathBuf>> {
    let parts: Vec<&str> = rel.split('/').collect();
    Ok(match parts.as_slice() {
        ["models", kind, name] => {
            let kind: ModelKind = kind.parse()?;
            ensure!(MODEL_KINDS.contains(&kind), "{rel}: unknown model kind");
            Some(library.root.join("models").join(kind.as_str()).join(name))
        }
        ["configs", name] => Some(library.root.join("configs").join(name)),
        ["cameras", name] => Some(library.root.join("cameras").join(name)),
        // A camera model's reference pictures, for drift correction ([`crate::multiview::drift`]).
        ["cameras", folder, name] if folder.ends_with(".references") && name.ends_with(".png") => {
            Some(library.root.join("cameras").join(folder).join(name))
        }
        _ => None,
    })
}

/// Where a bundle file goes in the library, and the profile it holds (for `profiles/…`).
fn target(library: &Library, dir: &Path, rel: &str) -> Result<(PathBuf, Option<Profile>)> {
    if let Some(path) = destination(library, rel)? {
        return Ok((path, None));
    }
    let parts: Vec<&str> = rel.split('/').collect();
    match parts.as_slice() {
        ["profiles", _] => {
            let profile: Profile = serde_json::from_slice(&fs::read(dir.join(rel))?)
                .with_context(|| format!("{rel} is not a profile"))?;
            ensure!(
                !profile.name.trim().is_empty(),
                "{rel}: the profile has no name"
            );
            Ok((library.profile_file(&profile.name), Some(profile)))
        }
        _ => bail!("{rel}: not a sample file"),
    }
}

/// Copies the bundle in `dir` into `library` by the rules in the module docs, recording what was
/// installed in `settings.samples`, then removes what earlier bundles installed and this one no
/// longer ships. The bundle is verified first; nothing is copied if it fails.
pub(crate) fn install(library: &Library, dir: &Path, settings: &mut Settings) -> Result<Installed> {
    // The bundle installed last time, unchanged: nothing to copy (edits and deletions are kept
    // anyway), and nothing to hash beyond the manifest.
    let manifest_sha = crate::cli::download::sha256_file(&dir.join("manifest.json"))?;
    if settings.samples.get(MANIFEST) == Some(&manifest_sha) {
        return Ok(Installed::default());
    }
    let manifest = verify(dir)?;
    let mut report = copy_files(library, dir, &manifest, &mut settings.samples)?;
    retire(library, &manifest, settings, &mut report)?;
    settings.samples.insert(MANIFEST.to_owned(), manifest_sha);
    Ok(report)
}

/// Copies every file of a verified bundle by the rules in the module docs, recording each in
/// `record` (bundle path → SHA-256).
fn copy_files(
    library: &Library,
    dir: &Path,
    manifest: &Manifest,
    record: &mut std::collections::BTreeMap<String, String>,
) -> Result<Installed> {
    let mut report = Installed::default();
    for entry in &manifest.files {
        let (path, _) = target(library, dir, &entry.path)?;
        let key = entry.path.clone();
        let previous = record.get(&key).cloned();
        let current = if path.is_file() {
            Some(sha256_cached(&path)?)
        } else {
            None
        };
        let replace = match (&current, &previous) {
            (Some(now), _) if now.eq_ignore_ascii_case(&entry.sha256) => {
                record.insert(key, entry.sha256.clone());
                continue;
            }
            (None, None) => false,
            (None, Some(_)) => {
                report.kept.push(entry.path.clone());
                continue;
            }
            (Some(now), Some(before)) if now.eq_ignore_ascii_case(before) => true,
            (Some(_), _) => {
                report.kept.push(entry.path.clone());
                continue;
            }
        };
        let parent = path.parent().context("a library file has a folder")?;
        fs::create_dir_all(parent)?;
        let mut tmp = NamedTempFile::new_in(parent)?;
        std::io::copy(
            &mut fs::File::open(dir.join(&entry.path))?,
            tmp.as_file_mut(),
        )?;
        tmp.as_file_mut().sync_all()?;
        tmp.persist(&path)?;
        record.insert(key, entry.sha256.clone());
        if replace {
            report.updated.push(entry.path.clone());
        } else {
            report.added.push(entry.path.clone());
        }
    }
    Ok(report)
}

/// Removes the files earlier bundles installed that `manifest` no longer lists, when they are
/// exactly as installed and no profile pack installed them too; edited files stay.
fn retire(
    library: &Library,
    manifest: &Manifest,
    settings: &mut Settings,
    report: &mut Installed,
) -> Result<()> {
    let shipped: std::collections::BTreeSet<&str> =
        manifest.files.iter().map(|e| e.path.as_str()).collect();
    let stale: Vec<(String, String)> = settings
        .samples
        .iter()
        .filter(|(k, _)| k.as_str() != MANIFEST && !shipped.contains(k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (key, sha) in stale {
        settings.samples.remove(&key);
        if settings.profile_packs.contains_key(&key) {
            continue;
        }
        let path = if key.starts_with("profiles/") {
            // A profile is saved under its name; find the file still holding what was installed.
            list_files(&library.root.join("profiles"))
                .into_iter()
                .find(|p| sha256_cached(p).is_ok_and(|h| h.eq_ignore_ascii_case(&sha)))
        } else {
            destination(library, &key)?
        };
        let Some(path) = path.filter(|p| p.is_file()) else {
            continue;
        };
        if sha256_cached(&path)?.eq_ignore_ascii_case(&sha) {
            fs::remove_file(&path)?;
            if let Some(parent) = path
                .parent()
                .filter(|p| p.extension().is_some_and(|e| e == "references"))
            {
                let _ = fs::remove_dir(parent);
            }
            report.retired.push(key);
        }
    }
    Ok(())
}

fn list_files(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .collect()
        })
        .unwrap_or_default()
}

/// What installing a profile pack did.
#[derive(Debug, Default)]
pub(crate) struct PackInstall {
    pub(crate) name: String,
    pub(crate) profiles: Vec<String>,
    pub(crate) files: Installed,
}

/// Installs a profile pack (a folder with `manifest.json`, or a `.zip` of one) into `library`,
/// recording its files in `packs` (bundle path → SHA-256) so the apps' bundle never retires them.
/// Edits are kept as for the samples. The networks the pack names must already be in the library
/// (they come with the apps).
pub(crate) fn install_pack(
    library: &Library,
    path: &Path,
    packs: &mut std::collections::BTreeMap<String, String>,
) -> Result<PackInstall> {
    let unzipped;
    let dir = if path.is_file() {
        ensure!(
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("zip")),
            "Choose a profile pack: a folder with manifest.json, or its .zip."
        );
        unzipped = tempfile::tempdir()?;
        let mut archive = zip::ZipArchive::new(fs::File::open(path)?)
            .with_context(|| format!("{} is not a zip archive", path.display()))?;
        archive
            .extract(unzipped.path())
            .with_context(|| format!("cannot unzip {}", path.display()))?;
        find_manifest(unzipped.path())?
    } else {
        find_manifest(path)?
    };
    let manifest = verify(&dir)?;
    ensure!(
        !manifest.name.trim().is_empty(),
        "{} is the apps' own sample bundle, not a profile pack",
        dir.display()
    );
    let mut missing = Vec::new();
    for need in &manifest.requires {
        let ok = destination(library, &need.path)?
            .filter(|p| p.is_file())
            .is_some_and(|p| sha256_cached(&p).is_ok_and(|h| h.eq_ignore_ascii_case(&need.sha256)));
        if !ok {
            missing.push(need.path.clone());
        }
    }
    ensure!(
        missing.is_empty(),
        "this profile pack needs networks that come with AnimalPose ({}); update the app, or import them first",
        missing.join(", ")
    );
    let files = copy_files(library, &dir, &manifest, packs)?;
    packs.insert(
        format!("pack:{}", manifest.name),
        crate::cli::download::sha256_file(&dir.join("manifest.json"))?,
    );
    Ok(PackInstall {
        name: manifest.name.clone(),
        profiles: manifest.profiles.clone(),
        files,
    })
}

/// `dir` itself, or its single subfolder, holding `manifest.json` (a zip may wrap its folder).
fn find_manifest(dir: &Path) -> Result<PathBuf> {
    if dir.join("manifest.json").is_file() {
        return Ok(dir.to_path_buf());
    }
    let subdirs: Vec<PathBuf> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("manifest.json").is_file())
        .collect();
    match subdirs.as_slice() {
        [one] => Ok(one.clone()),
        _ => bail!("{} holds no profile pack (manifest.json)", dir.display()),
    }
}

/// The key under which [`Settings::samples`] remembers the manifest of the last bundle installed.
const MANIFEST: &str = "manifest.json";

/// Installs the bundle into a fresh library under `scratch` and checks each profile end to end:
/// its config loads, every network loads as its kind and runs on a few frames, the camera model
/// reads and names a top and a side camera, and the assay section parses. Returns one line per
/// profile.
pub(crate) fn check(dir: &Path, scratch: &Path) -> Result<Vec<String>> {
    let manifest = verify(dir)?;
    let library = Library::open(scratch.to_path_buf());
    let mut settings = Settings::default();
    if manifest.name.trim().is_empty() {
        install(&library, dir, &mut settings)?;
    } else {
        // A profile pack: the apps' bundle brings the networks it names.
        let base = locate().context("a profile pack is checked with the apps' sample bundle")?;
        install(&library, &base, &mut settings)?;
        install_pack(&library, dir, &mut settings.profile_packs)?;
    }
    for entry in manifest
        .files
        .iter()
        .filter(|e| e.path.starts_with("models/"))
    {
        let (path, _) = target(&library, dir, &entry.path)?;
        let (_, kind, _) =
            models::load(&path).with_context(|| format!("{} does not load", entry.path))?;
        let folder = entry.path.split('/').nth(1).unwrap_or_default();
        ensure!(
            kind.as_str() == folder,
            "{} is a {kind} network but sits in models/{folder}",
            entry.path
        );
    }
    let mut lines = Vec::new();
    let profiles = library.profiles();
    for name in &manifest.profiles {
        let profile = profiles
            .iter()
            .find(|p| &p.name == name)
            .with_context(|| format!("the profile {name} was not installed"))?;
        for kind in MODEL_KINDS {
            if let Some(model) = profile.models.get(kind.as_str()) {
                ensure!(
                    library.models(kind).contains(model),
                    "{name}: its {kind} network {model} is not in the bundle"
                );
            }
        }
        let mut settings = Settings::default();
        profile.apply(&mut settings);
        let files = library.pipeline(&settings)?;
        let config = crate::data::config::Config::load(&files.config, &files.overrides)
            .with_context(|| format!("{name}: the config does not load"))?;
        let pipeline = crate::cli::predict::Pipeline::from_config(&config)
            .with_context(|| format!("{name}: the networks do not load"))?;
        let frames = test_frames();
        let out = pipeline
            .run(&frames, None, 30.0)
            .with_context(|| format!("{name}: the networks do not run"))?;
        ensure!(
            out.n_frames == frames.len(),
            "{name}: {} of {} frames",
            out.n_frames,
            frames.len()
        );
        // The Default profile runs the general pipeline, with no experiment.
        let Some(assay) = crate::assay::AssayConfig::from_config(&config) else {
            lines.push(format!(
                "{name}: general pipeline, no experiment — loaded and ran on {} frames",
                out.n_frames
            ));
            continue;
        };
        let arena = match &assay.arena.model {
            Some(path) => {
                let net = crate::assay::arena_model::ArenaModel::load(path)
                    .with_context(|| format!("{name}: the arena detector does not load"))?;
                let grey: Vec<crate::algos::image::Image> =
                    frames.iter().map(crate::assay::arena::to_u8).collect();
                net.detect(&grey)
                    .with_context(|| format!("{name}: the arena detector does not run"))?;
                ensure!(
                    net.def.experiment.is_empty() || net.def.experiment == assay.experiment,
                    "{name}: the arena detector is for {}, the config runs {}",
                    net.def.experiment,
                    assay.experiment
                );
                format!(", arena {}", net.def.name)
            }
            None => String::new(),
        };
        let cameras = match &profile.camera_model {
            Some(model) => {
                let cameras = library
                    .camera_model(model)
                    .with_context(|| format!("{name}: the camera model does not read"))?;
                for view in [&assay.arena.top_view, &assay.arena.side_view] {
                    ensure!(
                        view.is_empty() || cameras.iter().any(|c| &c.name == view),
                        "{name}: the config names camera {view}, the camera model has {:?}",
                        cameras.iter().map(|c| c.name.as_str()).collect::<Vec<_>>()
                    );
                }
                cameras.len()
            }
            None => 0,
        };
        lines.push(format!(
            "{name}: {}{arena} ({} cameras), networks {} — loaded and ran on {} frames",
            assay.experiment,
            cameras,
            MODEL_KINDS
                .iter()
                .filter_map(|k| profile.models.get(k.as_str()).cloned())
                .collect::<Vec<_>>()
                .join(", "),
            out.n_frames
        ));
    }
    Ok(lines)
}

/// A few 640×480 frames with a dark, mouse-sized blob moving across a light floor.
fn test_frames() -> Vec<crate::algos::image::GrayF> {
    (0..4)
        .map(|t| {
            let (w, h) = (640u32, 480u32);
            let (cx, cy) = (280.0 + 6.0 * t as f32, 240.0);
            let pixels = (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    let d = ((x - cx) / 22.0).powi(2) + ((y - cy) / 11.0).powi(2);
                    if d < 1.0 {
                        30.0
                    } else {
                        220.0
                    }
                })
                .collect();
            crate::algos::image::GrayF {
                width: w,
                height: h,
                pixels,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bundle with one config, written by hand.
    fn bundle(dir: &Path, config: &str) {
        fs::create_dir_all(dir.join("configs")).unwrap();
        fs::write(dir.join("configs/a.yaml"), config).unwrap();
        let sha = crate::cli::download::sha256_file(&dir.join("configs/a.yaml")).unwrap();
        fs::write(
            dir.join("manifest.json"),
            format!(
                r#"{{"version": 1, "files": [{{"path": "configs/a.yaml", "sha256": "{sha}"}}]}}"#
            ),
        )
        .unwrap();
    }

    #[test]
    fn installs_once_updates_untouched_files_and_keeps_edits_and_deletions() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, lib) = (
            tmp.path().join("bundle"),
            Library::open(tmp.path().join("lib")),
        );
        let mut settings = Settings::default();
        let file = lib.root.join("configs/a.yaml");

        bundle(&dir, "device: auto\n");
        let first = install(&lib, &dir, &mut settings).unwrap();
        assert_eq!(first.added, ["configs/a.yaml"]);
        assert_eq!(
            install(&lib, &dir, &mut settings).unwrap(),
            Installed::default()
        );

        // A newer sample replaces a file nobody edited.
        bundle(&dir, "device: cpu\n");
        let second = install(&lib, &dir, &mut settings).unwrap();
        assert_eq!(second.updated, ["configs/a.yaml"]);
        assert_eq!(fs::read_to_string(&file).unwrap(), "device: cpu\n");

        // An edited file is kept…
        fs::write(&file, "device: gpu\n").unwrap();
        bundle(&dir, "device: auto\n");
        assert_eq!(
            install(&lib, &dir, &mut settings).unwrap().kept,
            ["configs/a.yaml"]
        );
        assert_eq!(fs::read_to_string(&file).unwrap(), "device: gpu\n");

        // …and a deleted one stays deleted: the same bundle is not even looked at again, and a
        // newer one does not bring it back.
        fs::remove_file(&file).unwrap();
        assert_eq!(
            install(&lib, &dir, &mut settings).unwrap(),
            Installed::default()
        );
        bundle(&dir, "device: mps\n");
        assert_eq!(
            install(&lib, &dir, &mut settings).unwrap().kept,
            ["configs/a.yaml"]
        );
        assert!(!file.exists());
    }

    #[test]
    fn a_damaged_bundle_installs_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, lib) = (
            tmp.path().join("bundle"),
            Library::open(tmp.path().join("lib")),
        );
        bundle(&dir, "device: auto\n");
        fs::write(
            dir.join("configs/a.yaml"),
            "version https://git-lfs.github.com/spec/v1\n",
        )
        .unwrap();
        let err = install(&lib, &dir, &mut Settings::default()).unwrap_err();
        assert!(format!("{err:#}").contains("git-lfs"), "{err:#}");
        assert!(!lib.root.join("configs").exists());
    }

    /// A bundle of `files` (path → contents) with an optional pack name and required files.
    fn write_bundle(dir: &Path, name: &str, files: &[(&str, &str)], requires: &[(&str, &str)]) {
        let _ = fs::remove_dir_all(dir);
        let mut entries = Vec::new();
        for (path, text) in files {
            let file = dir.join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, text).unwrap();
            let sha = crate::cli::download::sha256_file(&file).unwrap();
            entries.push(serde_json::json!({"path": path, "sha256": sha}));
        }
        let requires: Vec<_> = requires
            .iter()
            .map(|(path, sha)| serde_json::json!({"path": path, "sha256": sha}))
            .collect();
        let profiles: Vec<_> = files
            .iter()
            .filter(|(p, _)| p.starts_with("profiles/"))
            .map(|(_, t)| serde_json::from_str::<serde_json::Value>(t).unwrap()["name"].clone())
            .collect();
        fs::write(
            dir.join("manifest.json"),
            serde_json::json!({"version": 1, "name": name, "profiles": profiles,
                               "files": entries, "requires": requires})
            .to_string(),
        )
        .unwrap();
    }

    fn profile(name: &str, config: &str) -> String {
        serde_json::json!({"name": name, "config": config, "models": {}, "camera_model": null, "views": {}})
            .to_string()
    }

    /// Profiles an earlier bundle installed and the current one dropped are removed when nobody
    /// changed them and no profile pack installed them; edited ones stay.
    #[test]
    fn a_newer_bundle_retires_the_unchanged_profiles_it_no_longer_ships() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, lib) = (
            tmp.path().join("bundle"),
            Library::open(tmp.path().join("lib")),
        );
        let mut settings = Settings::default();
        let (rig_a, rig_b) = (profile("Rig A", "a.yaml"), profile("Rig B", "b.yaml"));
        write_bundle(
            &dir,
            "",
            &[
                ("profiles/Rig-A.json", &rig_a),
                ("profiles/Rig-B.json", &rig_b),
                ("configs/a.yaml", "device: auto\n"),
                ("configs/b.yaml", "device: cpu\n"),
                ("profiles/Test.json", &profile("Test", "t.yaml")),
                ("configs/t.yaml", "device: auto\n"),
            ],
            &[],
        );
        install(&lib, &dir, &mut settings).unwrap();
        assert_eq!(lib.profiles().len(), 3);
        // Someone edits Rig B's config.
        fs::write(lib.root.join("configs/b.yaml"), "device: mps\n").unwrap();
        write_bundle(
            &dir,
            "",
            &[
                ("profiles/Test.json", &profile("Test", "t.yaml")),
                ("configs/t.yaml", "device: auto\n"),
            ],
            &[],
        );
        let done = install(&lib, &dir, &mut settings).unwrap();
        let names: Vec<String> = lib.profiles().into_iter().map(|p| p.name).collect();
        assert_eq!(names, ["Test"]);
        assert!(!lib.root.join("configs/a.yaml").exists());
        assert_eq!(
            fs::read_to_string(lib.root.join("configs/b.yaml")).unwrap(),
            "device: mps\n"
        );
        assert_eq!(done.retired.len(), 3, "{:?}", done.retired);
    }

    /// A profile pack installs from a folder or a `.zip`, needs the networks it names, and the
    /// apps' bundle never retires what it installed.
    #[test]
    fn a_profile_pack_installs_from_a_folder_or_zip_and_outlives_bundle_updates() {
        let tmp = tempfile::tempdir().unwrap();
        let (bundle_dir, pack_dir) = (tmp.path().join("bundle"), tmp.path().join("pack"));
        let lib = Library::open(tmp.path().join("lib"));
        let mut settings = Settings::default();
        let rig = profile("Rig A", "a.yaml");
        // The apps' bundle once shipped Rig A, and brings the network.
        write_bundle(
            &bundle_dir,
            "",
            &[
                ("models/arena/net.pt", "weights"),
                ("profiles/Rig-A.json", &rig),
                ("configs/a.yaml", "device: auto\n"),
            ],
            &[],
        );
        install(&lib, &bundle_dir, &mut settings).unwrap();
        let net = crate::cli::download::sha256_file(&lib.root.join("models/arena/net.pt")).unwrap();
        // The pack needs the network; without it, nothing installs.
        write_bundle(
            &pack_dir,
            "Rigs",
            &[
                ("profiles/Rig-A.json", &rig),
                ("configs/a.yaml", "device: auto\n"),
            ],
            &[("models/arena/net.pt", &net)],
        );
        let other = Library::open(tmp.path().join("empty"));
        let err = install_pack(&other, &pack_dir, &mut Default::default()).unwrap_err();
        assert!(
            format!("{err:#}").contains("models/arena/net.pt"),
            "{err:#}"
        );
        // From a zip of its folder.
        let zip_path = tmp.path().join("rigs.zip");
        {
            let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            for rel in ["manifest.json", "profiles/Rig-A.json", "configs/a.yaml"] {
                zip.start_file(format!("pack/{rel}"), opts).unwrap();
                std::io::Write::write_all(&mut zip, &fs::read(pack_dir.join(rel)).unwrap())
                    .unwrap();
            }
            zip.finish().unwrap();
        }
        let done = install_pack(&lib, &zip_path, &mut settings.profile_packs).unwrap();
        assert_eq!(done.name, "Rigs");
        assert_eq!(done.profiles, ["Rig A"]);
        // A newer bundle without Rig A leaves the pack's copy alone.
        write_bundle(&bundle_dir, "", &[("models/arena/net.pt", "weights")], &[]);
        let update = install(&lib, &bundle_dir, &mut settings).unwrap();
        assert!(update.retired.is_empty(), "{:?}", update.retired);
        assert_eq!(lib.profiles().len(), 1);
        // The folder form works the same, and the apps' own bundle is refused as a pack.
        install_pack(&lib, &pack_dir, &mut settings.profile_packs).unwrap();
        assert!(install_pack(&lib, &bundle_dir, &mut settings.profile_packs).is_err());
    }

    /// The bundle in the repository: every profile installs, loads and runs.
    #[test]
    fn the_shipped_samples_install_load_and_run() {
        let dir = crate::data::repo_root().unwrap().join("samples");
        if !dir.join("manifest.json").is_file() {
            return;
        }
        let scratch = tempfile::tempdir().unwrap();
        let lines = check(&dir, scratch.path()).unwrap();
        let manifest = read_manifest(&dir).unwrap();
        assert_eq!(lines.len(), manifest.profiles.len());
        assert_eq!(
            manifest.profiles,
            [
                "Default",
                "3 Chamber Test",
                "Open Field Test",
                "Plus Maze Test",
                "Grooming Test"
            ]
        );
    }

    /// The profile pack in the repository: every rig's profile installs over the apps' bundle,
    /// loads and runs.
    #[test]
    fn the_profile_pack_installs_over_the_samples_loads_and_runs() {
        let dir = crate::data::repo_root().unwrap().join("profile-pack");
        if !dir.join("manifest.json").is_file() || locate().is_none() {
            return;
        }
        let scratch = tempfile::tempdir().unwrap();
        let lines = check(&dir, scratch.path()).unwrap();
        assert_eq!(lines.len(), read_manifest(&dir).unwrap().profiles.len());
        assert!(lines.len() >= 7, "{lines:?}");
    }
}
