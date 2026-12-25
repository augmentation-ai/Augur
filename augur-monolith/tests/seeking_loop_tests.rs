// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::security::{is_readonly_gated, strict_json_parse, JsonValue as J, Sha256};
use augur::seeking_loop::*;
use augur::{MonolithError, Result};
use std::fs::{self, OpenOptions};
use std::os::unix::fs::{symlink, DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
const WAIT: Duration = Duration::from_secs(31);
const INPUT: &str = "data.numbers";
const BOARD: &str = "board.jsonl";
const LEDGER: &str = "progression_ledger.jsonl";
struct Lab {
    base: PathBuf,
    root: PathBuf,
    source: PathBuf,
}
impl Lab {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir().join(format!(
            "seek-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        let root = base.join("seeking");
        let sandbox = root.join("sandbox");
        for p in [&base, &root, &sandbox] {
            fs::DirBuilder::new().mode(0o700).create(p).unwrap();
        }
        let source = sandbox.join(INPUT);
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&source)
            .unwrap();
        fs::write(&source, b"8 1 4 2 4").unwrap();
        Self { base, root, source }
    }
    fn run(&self, c: &SeekingLoopController, t: Task) -> Result<Tick> {
        c.tick_if_idle(&self.root, WAIT, t, INPUT)
    }
    fn none(&self) {
        for name in [BOARD, LEDGER] {
            assert!(!self.root.join(name).exists());
        }
    }
    fn rows(&self, name: &str) -> Vec<J> {
        let path = self.root.join(name);
        let meta = fs::symlink_metadata(&path).unwrap();
        assert!(meta.is_file() && meta.mode() & 0o7777 == 0o600 && meta.nlink() == 1);
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| strict_json_parse(l).unwrap())
            .collect()
    }
}
impl Drop for Lab {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.base).unwrap();
    }
}
fn blocked<T>(v: Result<T>) {
    assert_eq!(v.err().map(|e: MonolithError| e.exit_code), Some(65));
}
fn controller() -> SeekingLoopController {
    SeekingLoopController::new(Default::default()).unwrap()
}
fn sha(s: &str) -> String {
    Sha256::digest_hex(s.as_bytes())
}
fn value<'a>(v: &'a J, key: &str) -> &'a str {
    v.get(key).unwrap().as_str().unwrap()
}

#[test]
fn receipts() {
    let l = Lab::new();
    let c = controller();
    if is_readonly_gated() {
        assert_eq!(l.run(&c, Task::Code).unwrap_err().exit_code, 64);
        l.none();
        assert!(!l.root.join("board.lock").exists());
        return;
    }
    for kind in [Task::Code, Task::Test, Task::Research] {
        assert!(matches!(l.run(&c, kind).unwrap(), Tick::Verified { .. }));
    }
    let board = l.rows(BOARD);
    let ledger = l.rows(LEDGER);
    assert_eq!((ledger.len(), board.len()), (3, 3));
    let mut prev = "0".repeat(64);
    for (i, (row, event)) in ledger.iter().zip(&board).enumerate() {
        assert_eq!(row.as_obj().unwrap().len(), 11);
        assert_eq!(value(row, "schema_version"), "augur.progression/1");
        assert_eq!(value(row, "event_type"), "task_confirmed");
        assert!(value(row, "verifier_id").starts_with("local:"));
        assert_eq!(row.get("xp_awarded"), Some(&J::Int(25)));
        assert_eq!(row.get("seq"), Some(&J::Int(i as i64 + 1)));
        assert_eq!(value(row, "prev_hash"), prev);
        let mut m = row.as_obj().unwrap().clone();
        m.remove("entry_hash");
        prev = sha(&J::Object(m).to_json_string());
        assert_eq!(value(row, "entry_hash"), prev);
        let d = row.get("details").unwrap();
        let rec = d.get("receipt").unwrap();
        assert_eq!(rec.get("exit_code"), Some(&J::Int(0)));
        assert_eq!(rec.get("check_exit_code"), Some(&J::Int(0)));
        assert_eq!(value(rec, "artifact_sha256"), sha(value(rec, "artifact")));
        assert_eq!(value(rec, "stdout_sha256").len(), 64);
        assert_eq!(value(row, "evidence_sha256"), sha(&rec.to_json_string()));
        assert_eq!(value(event, "kind"), "team_message");
        assert_eq!(value(event, "category"), "proposal");
        assert!(value(event, "body").contains(value(d, "lesson")));
        assert!(value(event, "body").ends_with(value(row, "evidence_sha256")));
        validate_proposal(event).unwrap();
    }
    let sorted = ledger[2].get("details").unwrap().get("receipt").unwrap();
    assert_eq!(value(sorted, "stdout_sha256"), sha("1\n2\n4\n8\n"));
    assert_eq!(value(sorted, "artifact"), "1\n2\n4\n8\n");
    fs::write(&l.source, b"4 4 8 2 1").unwrap();
    let other = controller();
    assert_eq!(l.run(&other, Task::Code).unwrap(), Tick::Duplicate);
    fs::remove_file(l.root.join(BOARD)).unwrap();
    assert_eq!(l.run(&other, Task::Test).unwrap(), Tick::Duplicate);
    assert_eq!(l.rows(BOARD), board);
    assert_eq!(l.rows(LEDGER), ledger);
}

#[test]
fn preempt_live_group() {
    let c = controller();
    let l = Lab::new();
    assert_eq!(
        c.tick_if_idle(&l.root, Duration::ZERO, Task::Code, INPUT)
            .unwrap(),
        Tick::Busy
    );
    c.preempt_now();
    assert_eq!(l.run(&c, Task::Test).unwrap(), Tick::Preempted);
    assert!(!c.resume_idle(Duration::ZERO));
    assert!(c.resume_idle(WAIT));
    if is_readonly_gated() {
        assert_eq!(l.run(&c, Task::Test).unwrap_err().exit_code, 64);
        return;
    }
    for trial in 0..3 {
        assert!(c.resume_idle(WAIT));
        std::thread::scope(|s| {
            let job = s.spawn(|| l.run(&c, Task::Test));
            let limit = Instant::now() + Duration::from_secs(3);
            let pg = loop {
                if let Some(pg) = c.active_group() {
                    break pg;
                }
                assert!(!job.is_finished() && Instant::now() < limit);
                std::thread::yield_now()
            };
            let proc = PathBuf::from(format!("/proc/{pg}"));
            let limits = fs::read_to_string(proc.join("limits")).unwrap();
            let cpu = limits
                .lines()
                .find(|line| line.starts_with("Max cpu time"))
                .unwrap();
            assert_eq!(cpu.split_whitespace().nth(3), Some("1"));
            let status = fs::read_to_string(proc.join("status")).unwrap();
            assert!(status.lines().any(|line| line == "NoNewPrivs:\t1"));
            assert!(!c.resume_idle(WAIT));
            assert_eq!(l.run(&c, Task::Code).unwrap(), Tick::Busy);
            std::thread::park_timeout(Duration::from_millis(trial * 5));
            assert_eq!(c.active_group(), Some(pg));
            let start = Instant::now();
            c.preempt_now();
            assert_eq!(job.join().unwrap().unwrap(), Tick::Preempted);
            let elapsed = start.elapsed();
            assert!(elapsed < Duration::from_millis(50), "{elapsed:?}");
            assert!(!proc.exists());
            // Signal zero verifies that no peer, including a zombie verifier, remains.
            unsafe extern "C" {
                fn killpg(group: i32, signal: i32) -> i32;
            }
            assert_eq!(unsafe { killpg(pg as i32, 0) }, -1);
            assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(3));
            println!(
                "wake trial {trial} group reaped in {} us",
                elapsed.as_micros()
            );
        });
        assert!(c.active_group().is_none());
        l.none();
        assert_eq!(fs::read_dir(l.root.join("sandbox")).unwrap().count(), 1);
    }
}

#[test]
fn policy() {
    let p = SeekingPolicy::default();
    for bad in [
        SeekingPolicy {
            allow_paid_api: true,
            ..p.clone()
        },
        SeekingPolicy {
            owner_context_ro: false,
            ..p.clone()
        },
        SeekingPolicy {
            endpoint: Some("https://example.invalid".into()),
            ..p.clone()
        },
        SeekingPolicy {
            credential: Some(String::new()),
            ..p.clone()
        },
        SeekingPolicy {
            wall_ms: 0,
            ..p.clone()
        },
        SeekingPolicy {
            max_steps: 3,
            ..p.clone()
        },
        SeekingPolicy {
            output_bytes: 65537,
            ..p.clone()
        },
    ] {
        blocked(SeekingLoopController::new(bad));
    }
    if std::env::var_os("SEEK_TEST_POSITIVE").is_some() {
        assert!(SeekingLoopController::new(p).is_ok());
        return;
    }
    if std::env::var_os("SEEK_TEST_DENY").is_some() {
        blocked(SeekingLoopController::new(p));
        return;
    }
    assert!(std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "policy"])
        .env("SEEK_TEST_POSITIVE", "1")
        .env("AUGUR_STARTUP_MAX_TOKENS", "768")
        .env("AUGUR_ALLOW_PAID_API", "false")
        .env("AUGUR_OWNER_CONTEXT_RO", "true")
        .output()
        .unwrap()
        .status
        .success());
    for key in [
        "PROVIDER_ENDPOINT",
        "AUGUR_PROVIDER_CREDENTIAL",
        "AUGUR_ALLOW_PAID_API",
        "AUGUR_OWNER_CONTEXT_RO",
        "REMOTE_API_KEY",
    ] {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "policy"])
            .env("SEEK_TEST_DENY", "1")
            .env(key, "invalid")
            .output()
            .unwrap();
        assert!(child.status.success(), "{key}");
    }
}

#[test]
fn bounded() {
    if is_readonly_gated() {
        let l = Lab::new();
        assert_eq!(
            l.run(&controller(), Task::Research).unwrap_err().exit_code,
            64
        );
        l.none();
        return;
    }
    let l = Lab::new();
    let custom = |p| l.run(&SeekingLoopController::new(p).unwrap(), Task::Test);
    blocked(custom(SeekingPolicy {
        max_steps: 1,
        ..Default::default()
    }));
    blocked(custom(SeekingPolicy {
        output_bytes: 12,
        ..Default::default()
    }));
    assert_eq!(
        custom(SeekingPolicy {
            wall_ms: 1,
            ..Default::default()
        })
        .unwrap(),
        Tick::TimedOut
    );
    l.none();
}
#[test]
fn containment() {
    if is_readonly_gated() {
        let l = Lab::new();
        assert_eq!(
            l.run(&controller(), Task::Research).unwrap_err().exit_code,
            64
        );
        l.none();
        return;
    }
    let l = Lab::new();
    let c = controller();
    let external = l.base.join("outside.numbers");
    fs::write(&external, b"1 1").unwrap();
    fs::set_permissions(&external, fs::Permissions::from_mode(0o600)).unwrap();
    for name in [
        "../outside.numbers",
        "/bad.numbers",
        "x/../../a.numbers",
        "DEPLOY.lock",
        "owner_context.numbers",
        "the protected store.numbers",
        "x\\y.numbers",
        "seat2.numbers",
        "memory_write.numbers",
    ] {
        blocked(c.tick_if_idle(&l.root, WAIT, Task::Research, name));
    }
    for name in [
        "reserved-live-store",
        "owner-context",
        "xDEPLOY.lock.tmp",
        "OWNER_STORE_RO",
        "memoryWrite",
    ] {
        let d = l.base.join(name).join("seeking");
        fs::create_dir_all(d.join("sandbox")).unwrap();
        for path in [&d, d.join("sandbox").as_path()] {
            fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        }
        fs::copy(&l.source, d.join("sandbox").join(INPUT)).unwrap();
        blocked(c.tick_if_idle(&d, WAIT, Task::Research, INPUT));
        assert!(!d.join("board.lock").exists());
    }
    let alias = l.base.join("alias");
    symlink(&l.base, &alias).unwrap();
    blocked(c.tick_if_idle(&alias.join("seeking"), WAIT, Task::Research, INPUT));
    for name in ["augur.lock", "board.lock", BOARD, LEDGER] {
        let dst = l.root.join(name);
        symlink(&external, &dst).unwrap();
        blocked(l.run(&c, Task::Research));
        fs::remove_file(dst).unwrap();
    }
    fs::remove_file(&l.source).unwrap();
    fs::hard_link(&external, &l.source).unwrap();
    blocked(l.run(&c, Task::Research));
    fs::remove_file(&l.source).unwrap();
    symlink(&external, &l.source).unwrap();
    blocked(l.run(&c, Task::Research));
    assert_eq!(fs::read(&external).unwrap(), b"1 1");
    l.none();
}
#[test]
fn private_paths() {
    if is_readonly_gated() {
        let l = Lab::new();
        assert_eq!(
            l.run(&controller(), Task::Research).unwrap_err().exit_code,
            64
        );
        l.none();
        return;
    }
    let l = Lab::new();
    let c = controller();
    for (path, bad, good) in [(&l.source, 0o644, 0o600), (&l.root, 0o755, 0o700)] {
        fs::set_permissions(path, fs::Permissions::from_mode(bad)).unwrap();
        blocked(l.run(&c, Task::Code));
        fs::set_permissions(path, fs::Permissions::from_mode(good)).unwrap();
    }
    for bad in ["echo 1 1", "1 2 256", "file://input", "20", "2 3 4"] {
        fs::write(&l.source, bad).unwrap();
        blocked(l.run(&c, Task::Research));
    }
    l.none();
}

fn resign(v: &J, key: &str, replacement: J) -> J {
    let mut m = v.as_obj().unwrap().clone();
    m.insert(key.into(), replacement);
    m.remove("event_id");
    let id = sha(&J::Object(m.clone()).to_json_string());
    m.insert("event_id".into(), J::Str(id[..16].into()));
    J::Object(m)
}
#[test]
fn governance() {
    let j=strict_json_parse(r#"{"kind":"team_message","category":"proposal","sender":"augur-seeking","sender_role":"augur","seq":1,"ts_unix":0,"ts_utc":"1970-01-01T00:00:00Z"}"#).unwrap();
    let body = |word: &str| {
        J::Str(format!(
            "Use the binary search for {word}. Evidence {}",
            "a".repeat(64)
        ))
    };
    let good = resign(
        &j,
        "body",
        body("4 distinct values after checking all 256 byte inputs"),
    );
    validate_proposal(&good).unwrap();
    for word in [
        "verdict",
        "APPROVE",
        "ChAnGeS",
        "claim",
        "seat1",
        "seat2",
        "SeAt 1",
        "BLOCKED",
        "HOLD",
        "DEPLOY.lock",
        "owner memory",
        "reserved-live-store",
        "write memory",
        "memory save",
        "credential",
        "api key",
    ] {
        for key in ["kind", "category", "sender", "sender_role"] {
            blocked(validate_proposal(&resign(&good, key, J::Str(word.into()))));
        }
        blocked(validate_proposal(&resign(&good, "body", body(word))));
    }
    blocked(validate_proposal(&resign(&good, "xp", J::Int(25))));
    blocked(validate_proposal(&resign(&good, "seq", J::Int(0))));
    blocked(validate_proposal(&resign(&good, "ts_utc", J::Null)));
    blocked(validate_proposal(&resign(
        &good,
        "body",
        body(&"a".repeat(2100)),
    )));
}
#[test]
fn persistent_quota() {
    if is_readonly_gated() {
        let l = Lab::new();
        assert_eq!(
            l.run(&controller(), Task::Research).unwrap_err().exit_code,
            64
        );
        l.none();
        return;
    }
    let l = Lab::new();
    for n in 2..=6 {
        fs::write(&l.source, "5 ".repeat(n)).unwrap();
        assert!(matches!(
            l.run(&controller(), Task::Research).unwrap(),
            Tick::Verified { .. }
        ));
    }
    assert_eq!(
        l.run(&controller(), Task::Research).unwrap(),
        Tick::Duplicate
    );
    fs::write(&l.source, "5 ".repeat(7)).unwrap();
    blocked(l.run(&controller(), Task::Research));
    assert_eq!(l.rows(LEDGER).len(), 5);
    assert_eq!(l.rows(BOARD).len(), 5);
}
#[test]
fn tamper() {
    if is_readonly_gated() {
        let l = Lab::new();
        assert_eq!(
            l.run(&controller(), Task::Research).unwrap_err().exit_code,
            64
        );
        l.none();
        return;
    }
    let l = Lab::new();
    let c = controller();
    l.run(&c, Task::Research).unwrap();
    for (name, key, bad) in [
        (LEDGER, "local:sort-unique+sha256", "self"),
        (LEDGER, "task_confirmed", "verdict"),
        (LEDGER, "\"xp_awarded\":25", "\"xp_awarded\":90"),
        (BOARD, "proposal", "claim"),
        (BOARD, "proposal", "feedback"),
    ] {
        let path = l.root.join(name);
        let data = fs::read_to_string(&path).unwrap();
        assert!(data.contains(key));
        let changed = data.replace(key, bad);
        fs::write(&path, &changed).unwrap();
        blocked(l.run(&c, Task::Research));
        assert_eq!(fs::read_to_string(&path).unwrap(), changed);
        fs::write(&path, data).unwrap();
    }
}
