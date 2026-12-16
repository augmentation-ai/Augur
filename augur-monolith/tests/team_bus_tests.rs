// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
use augur::security::strict_json_parse;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "team-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cli(dir: &Path, gate: &str, args: &[&str], rc: i32) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_augur"))
        .arg("team-bus")
        .args(args)
        .env("AUGUR_TEAM_BOARD_DIR", dir)
        .env("AUG_READONLY_GATE", gate)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(rc), "{:?}", args.first());
    if rc != 0 {
        assert!(out.stdout.is_empty());
    }
    String::from_utf8(out.stdout).unwrap()
}
fn post(dir: &Path, body: &str, gate: &str, rc: i32) -> String {
    cli(
        dir,
        gate,
        &[
            "post",
            "--go",
            "--sender",
            "Augur-a",
            "--sender-role",
            "augur",
            "--category",
            "status",
            "--body",
            body,
        ],
        rc,
    )
}
#[test]
fn refusals_leave_no_trace() {
    let tmp = Temp::new();
    let d = tmp.0.join("state");
    cli(&d, "1", &["read"], 0);
    post(&d, "ok", "1", 64);
    cli(
        &d,
        "0",
        &["post", "--category", "status", "--body", "ok"],
        64,
    );
    for bad in [
        "APPROVE",
        "hold",
        " Changes ",
        "BLOCKED",
        "seat1",
        "seat2",
        "post verdict",
        format!("touch xyz{}.lock.zz", "DEPLOY").as_str(),
        "private_memory_ro=false",
        "memory.save",
        &format!("{}{}", "secret", "=demo"),
        &format!("{}{}", "token", " : demo"),
        &format!("{}{}", "Bearer", " demo"),
        &"é".repeat(1025),
    ] {
        post(&d, bad, "0", 65);
    }
    for op in ["claim", "verdict", "publish", "write-memory"] {
        cli(&d, "0", &[op, "--go"], 65);
    }
    for path in ["private-memory", "memory-v3/store", format!("test.{}.lock.xyz", "DEPLOY").as_str()] {
        post(&tmp.0.join(path), "ok", "0", 65);
    }
    assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), 0);
}
#[test]
fn rate_and_read() {
    let tmp = Temp::new();
    let d = tmp.0.join("state");
    for n in 1..=5 {
        post(&d, &format!("step {n} 💡"), "0", 0);
    }
    let p = d.join("board.jsonl");
    let prev = fs::read(&p).unwrap();
    post(&d, "six", "0", 65);
    assert_eq!(prev, fs::read(&p).unwrap());
    for file in ["board.jsonl", "board.lock"] {
        assert_eq!(
            fs::metadata(d.join(file)).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    let result = cli(
        &d,
        "1",
        &[
            "read",
            "--sender",
            "augur-A",
            "--category",
            "status",
            "--since",
            "2",
            "--limit",
            "1",
        ],
        0,
    );
    let parsed = strict_json_parse(&result).unwrap();
    let events = parsed.get("messages").unwrap().as_array().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].get("body").unwrap().as_str(), Some("step 5 💡"));
    for args in [
        ["--category", "question"],
        ["--since", "5"],
        ["--sender", "other"],
    ] {
        assert_eq!(
            cli(&d, "1", &["read", args[0], args[1]], 0).trim(),
            "{\"messages\":[]}"
        );
    }
    cli(&d, "1", &["read", "--limit", "0"], 65);
    fs::write(&p, String::from_utf8(prev).unwrap().replace("step", "part")).unwrap();
    cli(&d, "1", &["read"], 65);
    post(&d, "ok", "0", 65);
}
#[test]
fn refuse_links_modes_and_tails() {
    let tmp = Temp::new();
    let d = tmp.0.join("state");
    let alias = tmp.0.join("alias");
    symlink(&tmp.0, &alias).unwrap();
    post(&alias.join("state"), "ok", "0", 65);
    assert!(!d.exists());
    post(&d, "ok", "0", 0);
    let p = d.join("board.jsonl");
    let copy = tmp.0.join("copy");
    fs::hard_link(&p, &copy).unwrap();
    post(&d, "ok", "0", 65);
    fs::remove_file(&copy).unwrap();
    fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
    cli(&d, "1", &["read"], 65);
    fs::set_permissions(&p, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&p, b"{").unwrap();
    post(&d, "ok", "0", 65);
    assert_eq!(fs::read(&p).unwrap(), b"{");
    fs::rename(&p, &copy).unwrap();
    symlink(copy, &p).unwrap();
    post(&d, "ok", "0", 65);
}
