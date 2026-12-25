// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::security::{strict_json_parse, JsonValue as J, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::{
        fs::{symlink, PermissionsExt},
        net::UnixStream,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
const CLI: &str = env!("CARGO_BIN_EXE_augur");
const PAIR: &str = r#"{"query":"what is vector routing","answer":"Vector routing compares a query with known patterns."}"#;
const HIT: &str = "liquid-reflex-system1";
const Q: &str = "what is vector routing";
struct Lab {
    dir: PathBuf,
    key: PathBuf,
    state: PathBuf,
    model: TcpListener,
    child: Option<Child>,
}
impl Drop for Lab {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}
fn write(path: &Path, data: impl AsRef<[u8]>, mode: u32) {
    fs::write(path, data).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}
fn turn(prompt: &str, extra: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":9,"method":"turn/run","params":{{"threadId":"lab","prompt":"{prompt}","stream_events":false{extra}}}}}"#
    )
}
impl Lab {
    fn new() -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rw{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let state = dir.join("state");
        fs::create_dir_all(&state).unwrap();
        fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();
        let key = dir.join("key");
        write(&key, [43; 32], 0o600);
        let model = TcpListener::bind("127.0.0.1:0").unwrap();
        model.set_nonblocking(true).unwrap();
        Self {
            dir,
            key,
            state,
            model,
            child: None,
        }
    }
    fn store(&self) -> PathBuf {
        self.state.join("liquid_attractors.json")
    }
    fn base(&self) -> Command {
        let mut cmd = Command::new(CLI);
        cmd.env_clear()
            .env("HOME", &self.dir)
            .env("AUG_READONLY_GATE", "0");
        cmd
    }
    fn distill(&self, flags: &[&str], gate: &str, body: &str) -> i32 {
        let mut c = self
            .base()
            .arg("reflex-distill")
            .arg("--state-dir")
            .arg(&self.state)
            .arg("--reflex-key-path")
            .arg(&self.key)
            .args(flags)
            .env("AUG_READONLY_GATE", gate)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let _ = c.stdin.take().unwrap().write_all(body.as_bytes());
        let r = c.wait_with_output().unwrap();
        assert!(!String::from_utf8_lossy(&r.stderr).contains("query"));
        r.status.code().unwrap()
    }
    fn train(&self) {
        assert_eq!(self.distill(&["--verified-receipt"], "0", PAIR), 0);
    }
    fn start(&mut self, on: bool) {
        let voice = self.dir.join("voice");
        write(
            &voice,
            format!(
                r#"{{"url":"http://{}","owner_context_ro":true,"allow_paid_api":false,"max_steps":5}}"#,
                self.model.local_addr().unwrap()
            ),
            0o600,
        );
        let mut cmd = self.base();
        cmd.args(["daemon", "start", "--tick-ms", "15000", "--state-dir"])
            .arg(&self.state)
            .arg("--sock-path")
            .arg(self.dir.join("s"))
            .arg("--startup-voice")
            .arg(voice);
        if on {
            cmd.arg("--reflex-key-path").arg(&self.key);
        }
        self.child = Some(cmd.spawn().unwrap());
        let start = Instant::now();
        while !self.state.join("daemon_state.json").exists() {
            assert!(
                start.elapsed() < Duration::from_secs(5)
                    && self.child.as_mut().unwrap().try_wait().unwrap().is_none()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    fn rpc(&self, line: &str) -> BufReader<UnixStream> {
        let mut c = UnixStream::connect(self.dir.join("s")).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        writeln!(c, "{line}").unwrap();
        BufReader::new(c)
    }
    fn slow(&self, line: &str) {
        let mut rpc = self.rpc(line);
        let t = Instant::now();
        let mut c = loop {
            if let Ok((c, _)) = self.model.accept() {
                break c;
            }
            assert!(t.elapsed() < Duration::from_secs(3), "no inference request");
            std::thread::sleep(Duration::from_millis(1));
        };
        c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut req = BufReader::new(&c);
        let mut len = None;
        loop {
            let mut l = String::new();
            assert!(req.read_line(&mut l).unwrap() > 0);
            if l.trim().is_empty() {
                break;
            }
            if let Some(n) = l.to_ascii_lowercase().strip_prefix("content-length:") {
                len = Some(n.trim().parse::<usize>().unwrap());
            }
        }
        let mut buf = vec![0; len.unwrap()];
        req.read_exact(&mut buf).unwrap();
        if line.contains("image_rgb") {
            assert!(String::from_utf8_lossy(&buf).contains("image_rgb"));
        }
        let body = r#"{"image_processed":true,"choices":[{"message":{"content":"Local inference result."}}]}"#;
        write!(c,"HTTP/1.1 200 OK\r\nX-Augur-Image: processed\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
        drop(c);
        let mut reply = String::new();
        rpc.read_line(&mut reply).unwrap();
        assert!(
            (reply.contains("Local inference result.")
                || (line.contains("max_steps") && reply.contains("step_limit")))
                && !reply.contains(HIT),
            "{reply}"
        );
    }
    fn worker(&self, extra: &str, env: &[(&str, &str)]) -> String {
        let mut cmd = self.base();
        cmd.arg("worker")
            .arg("--state-dir")
            .arg(&self.state)
            .env("AUGUR_REFLEX_KEY_PATH", &self.key)
            .env("AUG_READONLY_GATE", "1");
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut c = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(c.stdin.take().unwrap(), "{}", turn(Q, extra)).unwrap();
        let out = c.wait_with_output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    }
    fn active(&self, drive: &str, sigma: i32) {
        self.snapshot(drive, sigma, "");
    }
    fn snapshot(&self, drive: &str, sigma: i32, prefix: &str) {
        let payload = format!(
            r#"{{{prefix}"criticality":{{"branching_sigma_mle":{sigma}}},"dominant_drive":"{drive}","endocrine":{{"cortisol":0,"dopamine":1,"endorphins":0,"norepinephrine":0,"oxytocin":0,"serotonin":0}},"panksepp":{{"care":0,"fear":0,"lust":0,"panic":0,"play":0,"rage":0,"seeking":1}}}}"#
        );
        let h = Sha256::digest_hex(
            format!(r#"{{"cycle":1,"parent_hash":null,"payload":{payload}}}"#).as_bytes(),
        );
        write(
            &self.state.join("active_state.json"),
            format!(
                r#"{{"cycle":1,"parent_hash":null,"payload":{payload},"archived":false,"logical_ts":1,"block_sha256":"{h}"}}"#
            ),
            0o600,
        );
    }
}
#[test]
fn daemon_hit() {
    let mut l = Lab::new();
    l.train();
    l.start(true);
    let line = turn(
        Q,
        r#","model":"augur","provider":"augur","reasoningLevel":"medium","max_steps":5"#,
    )
    .replace("false", "true");
    let start = Instant::now();
    let mut rpc = l.rpc(&line);
    let mut frames = vec![];
    loop {
        let mut line = String::new();
        assert!(rpc.read_line(&mut line).unwrap() > 0);
        let r = strict_json_parse(&line).unwrap();
        frames.push(r);
        if frames.last().unwrap().get("id").is_some() {
            break;
        }
    }
    let elapsed = start.elapsed();
    println!("AF_UNIX verified response {elapsed:?}");
    let result = frames.pop().unwrap();
    let r = result.get("result").unwrap();
    assert_eq!(r.get("backend_used").and_then(J::as_str), Some(HIT));
    assert_eq!(r.get("agent_steps").and_then(J::as_i64), Some(0));
    assert_eq!(
        r.get("reply").and_then(J::as_str),
        Some("Vector routing compares a query with known patterns.")
    );
    assert_eq!(
        frames
            .iter()
            .map(|r| r.get("method").unwrap().as_str().unwrap())
            .collect::<Vec<_>>(),
        ["turn/checkpoint", "turn/event", "turn/delta"]
    );
    assert_eq!(
        frames[2].get("params").unwrap().get("delta"),
        r.get("reply")
    );
    assert!(l.model.accept().is_err());
    assert!(elapsed < Duration::from_millis(20));
}
#[test]
fn dormant() {
    let mut l = Lab::new();
    l.train();
    l.start(false);
    l.slow(&turn(Q, ""));
}
#[test]
fn bypass() {
    let mut l = Lab::new();
    l.train();
    l.start(true);
    for p in [
        "write python code",
        "fetch the latest news",
        "run sandbox tests",
        "unknown novel question",
    ] {
        l.slow(&turn(p, ""));
    }
    for x in [
        r#","tools":["sandbox_test"]"#,
        r#","attachments":["photo"]"#,
        r#","task_plan":{}"#,
        r#","allow_paid_api":true"#,
        r#","owner_context_ro":false"#,
    ] {
        l.slow(&turn(Q, x));
    }
    l.slow(&turn(
        Q,
        &format!(r#","image_rgb":"{}""#, "ff".repeat(110592)),
    ));
}
#[test]
fn readonly_worker() {
    let l = Lab::new();
    l.train();
    l.active("seeking", 1);
    let before = fs::read(l.store()).unwrap();
    let out = l.worker("", &[]);
    assert!(out.contains(HIT), "{out}");
    assert_eq!(l.distill(&["--verified-receipt"], "1", PAIR), 64);
    assert_eq!(fs::read(l.store()).unwrap(), before);
}

#[test]
fn wrong_key() {
    let mut l = Lab::new();
    l.train();
    let store = fs::read(l.store()).unwrap();
    write(&l.key, [58; 32], 0o600);
    l.start(true);
    l.slow(&turn(Q, ""));
    assert_eq!(l.distill(&["--verified-receipt"], "0", PAIR), 65);
    assert_eq!(fs::read(l.store()).unwrap(), store);
}
#[test]
fn tampered() {
    let mut l = Lab::new();
    l.train();
    let store = fs::read_to_string(l.store())
        .unwrap()
        .replace("known", "other");
    write(&l.store(), &store, 0o600);
    l.start(true);
    l.slow(&turn(Q, ""));
    assert_eq!(l.distill(&["--verified-receipt"], "0", PAIR), 65);
    assert_eq!(fs::read_to_string(l.store()).unwrap(), store);
}
#[test]
fn changed_after_start() {
    let mut l = Lab::new();
    l.train();
    l.start(true);
    write(&l.store(), b"invalid", 0o600);
    l.slow(&turn(Q, ""));
    assert_eq!(fs::read(l.store()).unwrap(), b"invalid");
}
#[test]
fn active_plan() {
    let mut l = Lab::new();
    l.train();
    let tasks = l.state.join("tasks");
    fs::create_dir(&tasks).unwrap();
    fs::set_permissions(&tasks, fs::Permissions::from_mode(0o700)).unwrap();
    write(
        &tasks.join("lab.json"),
        r#"{"thread_id":"lab","goal":"Finish a task","steps":[{"id":"one","title":"Do work","status":"pending"}]}"#,
        0o600,
    );
    l.start(true);
    l.slow(&turn(Q, r#","max_steps":1"#));
}
#[test]
fn cli_policy() {
    let l = Lab::new();
    for flags in [
        &[][..],
        &["--verified-receipt", "--verified-receipt"],
        &["--verified-receipt", "--other"],
    ] {
        assert_eq!(l.distill(flags, "0", PAIR), 65);
    }
    for body in [
        PAIR.replace("query", "prompt"),
        PAIR.replace("answer", "text"),
        PAIR.replace("vector routing", "today"),
        PAIR.replace("Vector routing", "Private token"),
        PAIR.replace("}", r#","extra":true}"#),
        PAIR.replace("}", r#","reward":2}"#),
        format!("{PAIR}{}", " ".repeat(4097 - PAIR.len())),
    ] {
        assert_eq!(l.distill(&["--verified-receipt"], "0", &body), 65);
    }
    assert!(!l.store().exists());
    assert_eq!(l.distill(&[], "1", ""), 64);
}
#[test]
fn key_policy() {
    let mut l = Lab::new();
    for (bytes, mode) in [(31, 0o600), (33, 0o600), (32, 0o400), (32, 0o644)] {
        fs::set_permissions(&l.key, fs::Permissions::from_mode(0o600)).unwrap();
        write(&l.key, vec![42; bytes], mode);
        assert_eq!(l.distill(&["--verified-receipt"], "0", PAIR), 65);
    }
    write(&l.key, [43; 32], 0o600);
    let alias = l.dir.join("alias");
    fs::hard_link(&l.key, &alias).unwrap();
    assert_eq!(l.distill(&["--verified-receipt"], "0", PAIR), 65);
    fs::remove_file(&l.key).unwrap();
    symlink(&alias, &l.key).unwrap();
    assert_eq!(l.distill(&["--verified-receipt"], "0", PAIR), 65);
    l.key = l.state.join("inside");
    write(&l.key, [43; 32], 0o600);
    assert_eq!(l.distill(&["--verified-receipt"], "0", PAIR), 65);
    assert!(!l.store().exists());
}
#[test]
fn snapshot_policy() {
    let l = Lab::new();
    l.train();
    assert!(!l.worker("", &[]).contains(HIT));
    l.active("invalid", 1);
    assert!(!l.worker("", &[]).contains(HIT));
    l.active("seeking", 3);
    assert!(!l.worker("", &[]).contains(HIT));
    l.active("seeking", 1);
    let p = l.state.join("active_state.json");
    let original = fs::read_to_string(&p).unwrap();
    write(&p, original.replace("seeking\",", "care\","), 0o600);
    assert!(!l.worker("", &[]).contains(HIT));
    write(
        &p,
        original.replace("\"archived\":false", "\"archived\":true"),
        0o600,
    );
    assert!(!l.worker("", &[]).contains(HIT));
}
#[test]
fn env_policy() {
    let l = Lab::new();
    l.train();
    l.active("care", 1);
    for env in [
        [("AUGUR_OWNER_CONTEXT_RO", "0")],
        [("AUGUR_ALLOW_PAID_API", "1")],
        [("AUGUR_ALLOW_PAID_API", "bad")],
    ] {
        assert!(!l.worker("", &env).contains(HIT));
    }
    assert!(l
        .worker(
            "",
            &[
                ("AUGUR_OWNER_CONTEXT_RO", "1"),
                ("AUGUR_ALLOW_PAID_API", "0")
            ]
        )
        .contains(HIT));
}
#[test]
fn request_policy() {
    let l = Lab::new();
    l.train();
    l.active("care", 1);
    for extra in [
        r#","text":"other""#,
        r#","provider":"other""#,
        r#","heavy":true"#,
        r#","persist":true"#,
        r#","reasoningLevel":"high""#,
        r#","model":"augur-sovereign-q4""#,
        r#","tool_call":{}"#,
        r#","workspace":{}"#,
        r#","docset_path":"/tmp/doc""#,
        r#","max_steps":99"#,
    ] {
        assert!(!l.worker(extra, &[]).contains(HIT), "{extra}");
    }
}
#[test]
fn worker_flag() {
    let l = Lab::new();
    l.train();
    l.active("seeking", 1);
    let mut child = l
        .base()
        .arg("worker")
        .arg("--state-dir")
        .arg(&l.state)
        .arg("--reflex-key-path")
        .arg(&l.key)
        .env("AUG_READONLY_GATE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "{}", turn(Q, "")).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains(HIT));
}
#[test]
fn state_policy() {
    let l = Lab::new();
    l.train();
    l.snapshot("care", 1, r#""allow_paid_api":true,"#);
    assert!(!l.worker("", &[]).contains(HIT));
}
#[test]
fn bad_permissions() {
    let mut l = Lab::new();
    l.train();
    fs::set_permissions(&l.key, fs::Permissions::from_mode(0o644)).unwrap();
    l.start(true);
    l.slow(&turn(Q, ""));
}
#[test]
fn receipt_required() {
    let l = Lab::new();
    assert_eq!(l.distill(&["--verified-receipt"], "true", PAIR), 64);
    assert_eq!(l.distill(&["--verified-receipt"], "strict", PAIR), 64);
    let mut cmd = l.base();
    cmd.arg("reflex-distill")
        .arg("--state-dir")
        .arg(&l.state)
        .env("AUGUR_REFLEX_KEY_PATH", &l.key)
        .arg("--verified-receipt")
        .stdin(Stdio::piped());
    let mut c = cmd.spawn().unwrap();
    writeln!(c.stdin.take().unwrap(), "{PAIR}").unwrap();
    assert!(c.wait().unwrap().success());
    assert!(l.store().is_file());
}
#[test]
fn persisted_replay() {
    let mut l = Lab::new();
    l.train();
    l.start(true);
    let line = turn(Q, r#","persist":true,"turnId":"receipt-one""#);
    for expected in [HIT, "durable-idempotent-cache"] {
        let mut r = String::new();
        l.rpc(&line).read_line(&mut r).unwrap();
        assert!(
            r.contains(expected)
                && r.contains("known patterns")
                && r.contains(r#""persisted":true"#),
            "{r}"
        );
    }
    assert!(l.model.accept().is_err());
}
#[test]
fn guarded_answer() {
    let l = Lab::new();
    let reply = "I am a large language model trained by OpenAI.";
    assert!(augur::bridge::detect_output_identity_or_ip_leak(reply).is_some());
    assert_eq!(
        l.distill(
            &["--verified-receipt"],
            "0",
            &format!(r#"{{"query":"{Q}","answer":"{reply}"}}"#)
        ),
        65
    );
}
#[test]
fn live_surprise() {
    let l = Lab::new();
    let pair = PAIR.replace("}", r#","reward":0}"#);
    assert_eq!(l.distill(&["--verified-receipt"], "0", &pair), 0);
    let run = |sigma| {
        l.active("care", sigma);
        let mut child = l
            .base()
            .arg("worker")
            .arg("--state-dir")
            .arg(&l.state)
            .env("AUGUR_REFLEX_KEY_PATH", &l.key)
            .env("AUG_READONLY_GATE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "{}",
            turn("describe vector routing", "")
        )
        .unwrap();
        String::from_utf8_lossy(&child.wait_with_output().unwrap().stdout).contains(HIT)
    };
    assert!(run(1));
    assert!(!run(2));
}
