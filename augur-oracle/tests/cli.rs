// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use serde_json::Value;
use std::{
    fs,
    os::unix::fs::{MetadataExt, PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::Command,
};

struct Local(PathBuf);
impl Local {
    fn new() -> Self {
        let mut id = [0; 16];
        getrandom::getrandom(&mut id).unwrap();
        let dir = std::env::temp_dir().join(format!("oracle-{:x}", u128::from_le_bytes(id)));
        fs::create_dir(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Self(dir)
    }
    fn run(&self, args: &[&str], gate: &str, rc: i32) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_augur-oracle"))
            .current_dir(&self.0)
            .env("AUG_READONLY_GATE", gate)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(rc),
            "{args:?} {}",
            String::from_utf8_lossy(&output.stderr)
        );
        if rc != 0 {
            assert!(output.stdout.is_empty());
            return Value::Null;
        }
        serde_json::from_slice(&output.stdout).unwrap()
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(Path::new(name))
    }
}
impl Drop for Local {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
#[test]
fn reference() {
    let lab = Local::new();
    let mut actual = lab.run(&["--eval-stdout"], "1", 0);
    for field in ["x86_64_rss_mib", "x86_64_tok_s"] {
        let metric = &mut actual["positive"]["gate2_cpu_floor"][field];
        assert!(metric.as_f64().unwrap() > 0.0);
        *metric = Value::Null;
    }
    assert_eq!(
        actual,
        serde_json::from_str::<Value>(include_str!("control.json")).unwrap()
    );
    assert_eq!(
        lab.run(&["--check", "--mode", "negative"], "1", 0)["negative"],
        actual["negative"]
    );
    assert_eq!(fs::read_dir(&lab.0).unwrap().count(), 0);
}
#[test]
fn bootstrap() {
    let lab = Local::new();
    assert_eq!(
        lab.run(&["--stats"], "1", 0),
        serde_json::from_str::<Value>(include_str!("stats.json")).unwrap()
    );
}
#[test]
fn readonly() {
    let lab = Local::new();
    for flag in ["--out-dir", "--output", "--out"] {
        lab.run(&[flag, "gone.json"], "1", 64);
        lab.run(&["--check", flag, "gone.json"], "0", 65);
    }
    lab.run(&["--mode", "invalid"], "0", 65);
    assert_eq!(fs::read_dir(&lab.0).unwrap().count(), 0);
}
#[test]
fn output() {
    let lab = Local::new();
    let actual = lab.run(&["--out-dir", "results"], "0", 0);
    for mode in ["positive", "negative"] {
        let path = lab.path(&format!("results/stage0_{mode}_receipt.json"));
        let metadata = fs::metadata(&path).unwrap();
        assert_eq!(metadata.mode() & 0o777, 0o600);
        assert_eq!(metadata.nlink(), 1);
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap(),
            actual[mode]
        );
    }
    let args = ["--mode", "negative", "--output", "result.json"];
    lab.run(&args, "0", 0);
    let path = lab.path("result.json");
    let bytes = fs::read(&path).unwrap();
    lab.run(&args, "0", 65);
    assert_eq!(fs::read(path).unwrap(), bytes);
}
#[test]
fn containment() {
    let lab = Local::new();
    fs::create_dir(lab.path("real")).unwrap();
    symlink("real", lab.path("alias")).unwrap();
    symlink("real/missing", lab.path("link.json")).unwrap();
    for path in [
        "alias/nested/t.json",
        "real/../t.json",
        "new/../t.json",
        "link.json",
    ] {
        lab.run(&["--mode", "negative", "--output", path], "0", 65);
    }
    assert_eq!(fs::read_dir(lab.path("real")).unwrap().count(), 0);
    assert!(!lab.path("new").exists());
    let file = lab.path("real/stage0_positive_receipt.json");
    fs::write(&file, b"local edit").unwrap();
    lab.run(&["--out-dir", "real"], "0", 65);
    assert_eq!(fs::read(file).unwrap(), b"local edit");
    assert_eq!(fs::read_dir(lab.path("real")).unwrap().count(), 1);
}
