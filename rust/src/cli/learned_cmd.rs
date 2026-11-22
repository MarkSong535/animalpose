//! `animalpose learned train`: fits the assay's learned classifier ([`crate::assay::learned`]) on
//! labelled frames and saves the model JSON that `assay.learned.model` loads. The same command
//! exists in Python (`animalpose learned train`, `assay/train_learned.py`).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Arg, ArgAction, ArgMatches, Command};

use crate::assay::learned_train::{self, Label, Params};

pub fn command() -> Command {
    Command::new("learned")
        .about("train the assay's learned behavior classifier")
        .subcommand_required(true)
        .subcommand(
            Command::new("train")
                .about("fit the classifier on labelled frames; save the model JSON")
                .arg(Arg::new("labels").long("labels").required(true).help(
                    "JSON list of {analysis | features, frame, label, group?}: an analysis folder run \
                     with assay.learned.export: true (or its learned_features.csv), a frame, a class",
                ))
                .arg(Arg::new("out").long("out").required(true).help("model JSON to write"))
                .arg(
                    Arg::new("classes")
                        .long("classes")
                        .default_value("nothing,social,grooming")
                        .help("the classes, in order; other labels are left out"),
                )
                .arg(
                    Arg::new("offsets")
                        .long("offsets")
                        .default_value("-4,-2,0,2,4")
                        .allow_hyphen_values(true)
                        .help("frames around each label that share it"),
                )
                .arg(Arg::new("iters").long("iters").default_value("300"))
                .arg(Arg::new("lr").long("lr").default_value("0.03"))
                .arg(Arg::new("depth").long("depth").default_value("4"))
                .arg(Arg::new("min-leaf").long("min-leaf").default_value("15"))
                .arg(Arg::new("l2").long("l2").default_value("2.0"))
                .arg(
                    Arg::new("window-s")
                        .long("window-s")
                        .default_value("3.0")
                        .help("the window the features were computed over (s)"),
                )
                .arg(
                    Arg::new("balanced")
                        .long("balanced")
                        .action(ArgAction::SetTrue)
                        .help("weight the classes equally"),
                )
                .arg(
                    Arg::new("cv")
                        .long("cv")
                        .action(ArgAction::SetTrue)
                        .help("also report leave-one-group-out accuracy"),
                ),
        )
}

pub fn run(m: &ArgMatches) -> Result<()> {
    let Some(("train", m)) = m.subcommand() else {
        unreachable!("subcommand_required");
    };
    let get = |k: &str| m.get_one::<String>(k).expect("has a default").clone();
    let num = |k: &str| -> Result<f64> { get(k).parse().with_context(|| format!("--{k}")) };
    let labels_path = PathBuf::from(get("labels"));
    let labels: Vec<Label> = serde_json::from_slice(
        &std::fs::read(&labels_path)
            .with_context(|| format!("reading {}", labels_path.display()))?,
    )
    .with_context(|| format!("{} is not a list of labels", labels_path.display()))?;
    // Paths in the labels file are relative to it.
    let base = labels_path.parent().map(PathBuf::from).unwrap_or_default();
    let labels: Vec<Label> = labels
        .into_iter()
        .map(|mut l| {
            l.analysis = l.analysis.map(|p| base.join(p));
            l.features = l.features.map(|p| base.join(p));
            l
        })
        .collect();
    let classes: Vec<String> = get("classes")
        .split(',')
        .map(|s| s.trim().to_owned())
        .collect();
    let offsets: Vec<i64> = get("offsets")
        .split(',')
        .map(|s| s.trim().parse().context("--offsets"))
        .collect::<Result<_>>()?;
    let p = Params {
        iters: num("iters")? as usize,
        lr: num("lr")?,
        depth: num("depth")? as usize,
        min_leaf: num("min-leaf")? as usize,
        l2: num("l2")?,
        balanced: m.get_flag("balanced"),
        ..Params::default()
    };
    let t = learned_train::table(&labels, &classes, &offsets)?;
    let n_labels = t.y.len() / offsets.len().max(1);
    let groups: std::collections::BTreeSet<&String> = t.groups.iter().collect();
    println!(
        "{} labelled frames ({} rows with offsets), {} groups, {} features",
        n_labels,
        t.y.len(),
        groups.len(),
        t.names.len()
    );
    let mut trained_on = format!("{n_labels} labelled frames, {} groups", groups.len());
    if m.get_flag("cv") {
        let centre = offsets.iter().position(|d| *d == 0).unwrap_or(0);
        let pairs = learned_train::cross_validate(&t, &classes, &p, centre, offsets.len().max(1));
        let lines = learned_train::report(&pairs, &classes);
        for l in &lines {
            println!("{l}");
        }
        trained_on += &format!(
            "; leave-one-group-out {}",
            lines[0].trim_start_matches("held-out ")
        );
    }
    let model = learned_train::model(&t, &classes, &p, num("window-s")?, trained_on);
    let out = PathBuf::from(get("out"));
    std::fs::write(&out, serde_json::to_vec(&model)?)?;
    println!("wrote {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::assay::learned::Model;

    /// Two analysis folders' exported features and labels in, a model the assay loads out, with
    /// the leave-one-group-out score in its notes; bad labels are refused with a reason.
    #[test]
    fn learned_train_writes_a_model_the_assay_loads() {
        let dir =
            std::env::temp_dir().join(format!("animalpose-learned-cli-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut labels = Vec::new();
        for (a, folder) in ["a", "b"].iter().enumerate() {
            let assay = dir.join(folder).join("assay");
            std::fs::create_dir_all(&assay).unwrap();
            let mut csv = String::from("frame,m_med_gap_occ,m_med_speed,t_med_speed,sig_m_speed\n");
            for t in 0..120 {
                let class = t / 40;
                let gap = [2.0, 0.05, 1.0][class] + 0.01 * ((t * 7 + a) % 5) as f64;
                let speed = [0.8, 0.2, 0.05][class];
                csv.push_str(&format!(
                    "{t},{gap},{speed},{},{speed}\n",
                    if t % 13 == 0 {
                        String::new()
                    } else {
                        speed.to_string()
                    }
                ));
            }
            std::fs::write(assay.join("learned_features.csv"), csv).unwrap();
            for t in (5..120).step_by(6) {
                let label = ["nothing", "social", "grooming"][t / 40];
                labels.push(serde_json::json!({"analysis": folder, "frame": t, "label": label}));
            }
        }
        // A label outside the classes is left out; one by features file names its group.
        labels.push(serde_json::json!({"analysis": "a", "frame": 3, "label": "rearing"}));
        labels.push(serde_json::json!({"features": "b/assay/learned_features.csv", "frame": 90, "label": "grooming", "group": "b"}));
        std::fs::write(
            dir.join("labels.json"),
            serde_json::to_vec(&labels).unwrap(),
        )
        .unwrap();
        let out = dir.join("model.json");
        let args = |extra: &[&str]| -> Vec<String> {
            let mut v: Vec<String> = ["learned", "train", "--labels"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            v.push(dir.join("labels.json").to_string_lossy().into_owned());
            v.push("--out".into());
            v.push(out.to_string_lossy().into_owned());
            v.extend(extra.iter().map(|s| (*s).to_owned()));
            v
        };
        crate::cli::run(&args(&[
            "--cv",
            "--iters",
            "30",
            "--lr",
            "0.2",
            "--min-leaf",
            "3",
            "--offsets",
            "-1,0,1",
            "--balanced",
        ]))
        .unwrap();
        let model = Model::load(Some(&out)).unwrap();
        assert_eq!(model.classes, ["nothing", "social", "grooming"]);
        assert_eq!(
            model.features,
            ["m_med_gap_occ", "m_med_speed", "t_med_speed"]
        );
        assert!(
            model.trained_on.contains("leave-one-group-out"),
            "{}",
            model.trained_on
        );
        let p = model.predict(&[0.05, 0.2, f64::NAN]);
        assert!(p[1] > 0.5, "{p:?}");

        // A label naming neither a folder nor a features file, and a folder never exported.
        std::fs::write(
            dir.join("labels.json"),
            r#"[{"frame": 1, "label": "social"}]"#,
        )
        .unwrap();
        let err = crate::cli::run(&args(&[])).unwrap_err();
        assert!(
            format!("{err:#}").contains("needs `analysis` or `features`"),
            "{err:#}"
        );
        std::fs::write(
            dir.join("labels.json"),
            r#"[{"analysis": "missing", "frame": 1, "label": "social"}]"#,
        )
        .unwrap();
        let err = crate::cli::run(&args(&[])).unwrap_err();
        assert!(
            format!("{err:#}").contains("assay.learned.export"),
            "{err:#}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
