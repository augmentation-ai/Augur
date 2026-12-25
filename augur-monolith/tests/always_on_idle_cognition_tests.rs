// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::security::{strict_json_parse as parse, JsonValue as J};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    os::unix::{
        fs::{symlink, MetadataExt, PermissionsExt},
        net::UnixStream,
    },
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
struct Lab {
    dir: PathBuf,
    http: TcpListener,
    daemon: Option<Child>,
}
impl Drop for Lab {
    fn drop(&mut self) {
        if let Some(p) = self.daemon.as_mut() {
            let _ = p.kill();
            let _ = p.wait();
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}
fn wait(ms: u64, mut ok: impl FnMut() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < Duration::from_millis(ms), "fixture deadline");
        std::thread::sleep(Duration::from_millis(5));
    }
}
impl Lab {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{}{}", name, std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("box")).unwrap();
        fs::create_dir(dir.join("s")).unwrap();
        let http = TcpListener::bind("127.0.0.1:0").unwrap();
        http.set_nonblocking(true).unwrap();
        Self {
            dir,
            http,
            daemon: None,
        }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.join("s").join(name)
    }
    fn file(&self, name: &str) -> J {
        parse(&fs::read_to_string(self.path(name)).unwrap()).unwrap()
    }
    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_augur"));
        c.env_clear()
            .env("HOME", &self.dir)
            .env("AUG_READONLY_GATE", "0")
            .env(
                "AUGUR_STARTUP_LLM_URL",
                format!("http://{}", self.http.local_addr().unwrap()),
            )
            .env("AUGUR_STARTUP_MAX_TOKENS", "2048")
            .args(["daemon", "start", "--tick-ms", "300", "--state-dir"])
            .arg(self.path(""))
            .arg("--sandbox-dir")
            .arg(self.dir.join("box"));
        c
    }
    fn start(&mut self, flags: &[&str]) {
        self.daemon = Some(
            self.cmd()
                .args(flags)
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
        wait(3000, || {
            self.path("daemon.sock").exists() && self.path("daemon_state.json").exists()
        });
    }
    fn send(&self, msg: &str) -> BufReader<UnixStream> {
        let mut stream = UnixStream::connect(self.path("daemon.sock")).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        writeln!(stream, "{msg}").unwrap();
        BufReader::new(stream)
    }
    fn rpc(&self, msg: &str) -> J {
        parse(&self.send(msg).lines().next().unwrap().unwrap()).unwrap()
    }
    fn stop(&mut self) {
        self.rpc("STOP");
        assert!(self.daemon.take().unwrap().wait().unwrap().success());
    }
    fn request(&self) -> (TcpStream, J) {
        let mut c = None;
        wait(66000, || {
            c = self.http.accept().ok();
            c.is_some()
        });
        let stream = c.unwrap().0;
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut r = BufReader::new(&stream);
        let mut n = None;
        loop {
            let mut line = String::new();
            assert_ne!(r.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some(len) = line.strip_prefix("Content-Length: ") {
                n = Some(len.trim().parse::<usize>().unwrap());
            }
        }
        let mut body = vec![0; n.unwrap()];
        r.read_exact(&mut body).unwrap();
        let json = parse(std::str::from_utf8(&body).unwrap()).unwrap();
        let m = json.get("messages").unwrap().as_array().unwrap();
        assert_eq!(
            m[0].get("content").unwrap().as_str(),
            Some(augur::STATIC_KV_SYSTEM_PREFIX)
        );
        assert!(
            m.iter()
                .map(|m| m.get("content").unwrap().as_str().unwrap().chars().count() + 22)
                .sum::<usize>()
                + 13
                <= 5200
        );
        (stream, json)
    }
}
fn respond(mut stream: TcpStream, reply: &str) {
    let body = format!(
        r#"{{"choices":[{{"message":{{"content":{}}}}}]}}"#,
        J::Str(reply.into()).to_json_string()
    );
    write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
}
const FLAGS: &[&str] = &[
    "--idle-think-interval-s",
    "60",
    "--idle-step-timeout-s",
    "10",
];
const TURN: &str = r#"{"jsonrpc":"2.0","id":9,"method":"turn/run","params":{"threadId":"user","prompt":"How are you? Recall idle engineering hypothesis coverage and baseline.","stream_events":false}}"#;
const LOG: &str = "episodes.jsonl";
fn cycle(l: &Lab) -> i64 {
    l.file("active_state.json")
        .get("cycle")
        .unwrap()
        .as_i64()
        .unwrap()
}

fn pulse() {
    let mut l = Lab::new("ia");
    let start = Instant::now();
    l.start(FLAGS);
    let (c, q) = l.request();
    assert!(start.elapsed() >= Duration::from_secs(60), "early pulse");
    let before = cycle(&l);
    let s = q.to_json_string();
    for label in [
        "Autonomous idle review",
        "hypothesis",
        "dopamine=",
        "SEEKING=",
        "Level 0",
        "idle_thoughts=0",
        "sandbox_list",
        "task_plan",
    ] {
        assert!(s.contains(label), "missing {label} {s}");
    }
    assert_eq!(q.get("max_tokens").and_then(J::as_i64), Some(512));
    respond(
        c,
        r#"<tool_call>{"tool":"sandbox_write","args":{"path":"trial","content":"private_canary"}}</tool_call>"#,
    );
    let (c, q) = l.request();
    assert!(q.to_json_string().contains("sandbox_write"));
    respond(
        c,
        r#"<tool_call>{"tool":"sandbox_read","args":{"path":"trial"}}</tool_call>"#,
    );
    let (c, q) = l.request();
    assert!(q.to_json_string().contains("private_canary"));
    respond(
        c,
        r#"{"hypothesis":"coverage","finding":"needs_check","next_plan":"compare","private":"private_canary"}"#,
    );
    wait(2800, || {
        l.file("daemon_state.json").get("idle_think_count") == Some(&J::Int(1))
    });
    assert!(cycle(&l) > before);
    let status = l.rpc("STATUS");
    assert_eq!(status.get("idle_think_count"), Some(&J::Int(1)));
    assert_eq!(status.get("idle_cognition_enabled"), Some(&J::Bool(true)));
    let state = l.file("daemon_state.json");
    assert!(state.get("last_idle_think_unix").unwrap().as_i64().unwrap() > 0);
    assert_eq!(
        state.get("last_idle_thought_summary").and_then(J::as_str),
        Some("coverage / needs_check / compare")
    );
    let meta = l.path(LOG).metadata().unwrap();
    assert_eq!(meta.mode() & 0o7777, 0o600);
    assert_eq!(meta.nlink(), 1);
    assert!(meta.len() <= 256 * 1024);
    let row = l.file(LOG);
    assert_eq!(
        row.get("actions").unwrap().to_json_string(),
        r#"["sandbox_write","sandbox_read"]"#
    );
    assert!(fs::read_to_string(l.path("state_generations.jsonl"))
        .unwrap()
        .contains("\"reason\":\"resident_idle\""));
    assert_eq!(row.get("tools_ok"), Some(&J::Int(2)));
    assert_eq!(row.get("steps"), Some(&J::Int(3)));
    assert!(!row.to_json_string().contains("private_canary"));
    assert!(!l.path("turns.jsonl").exists());
    let turn = l.send(TURN);
    let (c, q) = l.request();
    let voice = q.to_json_string();
    assert!(
        voice.contains("Idle engineering hypothesis coverage"),
        "missing episode {voice}"
    );
    assert!(
        voice.contains("idle_thoughts=1")
            && voice.contains("last plan=compare")
            && !voice.contains("private_canary"),
        "missing idle continuity {voice}"
    );
    respond(c, "Ready.");
    assert!(turn.lines().any(|v| v.unwrap().contains("\"result\"")));
    l.stop();
    l.start(&["--idle-think-interval-s", "0"]);
    let status = l.rpc("STATUS");
    assert_eq!(status.get("idle_think_count"), Some(&J::Int(1)));
    assert_eq!(status.get("idle_cognition_enabled"), Some(&J::Bool(false)));
    l.stop();
}

fn wake() {
    preempt("ib", "WAKE");
}
fn interactive() {
    preempt("ic", TURN);
}
fn preempt(name: &str, msg: &str) {
    let mut l = Lab::new(name);
    l.start(FLAGS);
    let (mut idle, _) = l.request();
    let t = Instant::now();
    let reader = l.send(msg);
    assert_eq!(idle.read(&mut [0]).unwrap(), 0);
    let ms = t.elapsed().as_millis();
    eprintln!("idle socket abort {name} {ms}ms");
    assert!(ms < 50);
    if msg == TURN {
        let (c, q) = l.request();
        assert!(q
            .to_json_string()
            .contains("How are you? Recall idle engineering hypothesis coverage and baseline."));
        respond(c, "Fine.");
    }
    assert!(reader.lines().any(|v| v.unwrap().contains(if msg == TURN {
        "\"result\""
    } else {
        "preempted"
    })));
    assert!(!l.path(LOG).exists());
    assert!(cycle(&l) > 0);
    assert_eq!(l.rpc("STATUS").get("idle_think_count"), Some(&J::Int(0)));
    l.stop();
}

#[test]
fn endpoints() {
    for url in [
        concat!("http://172.", "18", ".0.1:18440"),
        "http://127.0.0.1:80",
        "http://127.0.0.1:18440/v1/chat/completions",
    ] {
        augur::live_spine::validate_idle_url(url).expect("allowed idle origin");
    }
    for host in [
        concat!("8.8", ".8.8"),
        concat!("10.0", ".0.1"),
        concat!("192.168", ".1.1"),
        concat!("172.", "18", ".0.2"),
        "localhost",
        "local.local",
        "example.org",
        concat!("127.0.0.1@8.", "8.8.8"),
        concat!("127.0", ".0.2"),
    ] {
        let err =
            augur::live_spine::validate_idle_url(&format!("http://{host}:18440")).unwrap_err();
        assert_eq!(err.exit_code, 65);
        assert_eq!(err.code, "policy_blocked");
    }
    for url in [
        "https://127.0.0.1:18440",
        concat!("http://172.", "18", ".0.1:0"),
        "http://127.0.0.1:65536",
        concat!("http://172.", "18", ".0.1:80/other"),
        "http://127.0.0.1:80?x",
    ] {
        assert!(
            augur::live_spine::validate_idle_url(url).is_err(),
            "accepted {url}"
        );
    }
}
#[test]
fn settings() {
    use augur::daemon::{validate_idle_settings, ResidentDaemonConfig};
    let c = ResidentDaemonConfig::default();
    assert_eq!(c.idle_step_timeout_s, 120);
    assert_eq!(c.idle_think_interval_s, 300);
    for (t, i) in [(10, 60), (180, 3600), (120, 0)] {
        assert!(validate_idle_settings(t, i).is_ok());
    }
    for (t, i) in [
        (9, 60),
        (181, 60),
        (0, 60),
        (120, 59),
        (120, 1),
        (120, 3601),
    ] {
        assert_eq!(validate_idle_settings(t, i).unwrap_err().exit_code, 65);
    }
    let mut l = Lab::new("id");
    for flags in [
        &["--idle-step-timeout-s", "181"],
        &["--idle-think-interval-s", "59"],
    ] {
        let out = l.cmd().args(flags).output().unwrap();
        assert_eq!(out.status.code(), Some(65));
        assert_eq!(fs::read_dir(l.path("")).unwrap().count(), 0);
    }
    l.start(&[]);
    let status = l.rpc("STATUS");
    assert_eq!(status.get("idle_step_timeout_s"), Some(&J::Int(120)));
    assert_eq!(status.get("idle_think_interval_s"), Some(&J::Int(300)));
    assert_eq!(status.get("idle_cognition_enabled"), Some(&J::Bool(true)));
    assert_eq!(status.get("idle_think_count"), Some(&J::Int(0)));
    assert_eq!(
        l.file("daemon_state.json").get("idle_think_count"),
        Some(&J::Int(0))
    );
    l.stop();
    l.start(&[
        "--idle-think-interval-s",
        "0",
        "--idle-step-timeout-s",
        "180",
    ]);
    let status = l.rpc("STATUS");
    assert_eq!(status.get("idle_cognition_enabled"), Some(&J::Bool(false)));
    assert_eq!(status.get("idle_step_timeout_s"), Some(&J::Int(180)));
    assert!(!l.path(LOG).exists() && l.http.accept().is_err());
    l.stop();
}
#[test]
fn guard() {
    let l = Lab::new("ie");
    for (key, value, rc) in [
        ("AUG_READONLY_GATE", "1", 64),
        ("AUGUR_ALLOW_PAID_API", "1", 65),
        ("AUGUR_OWNER_CONTEXT_RO", "0", 65),
        ("AUGUR_STARTUP_LLM_URL", concat!("http://172.", "18", ".0.2:18440"), 65),
    ] {
        let out = l
            .cmd()
            .env(key, value)
            .args(["--max-ticks", "1"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(rc), "{key}");
        assert_eq!(fs::read_dir(l.path("")).unwrap().count(), 0);
    }
    for leaf in [
        LOG,
        "distill_corpus.jsonl",
        "active_state.json",
        "daemon_state.json",
        "progression_state.json",
    ] {
        let p = l.path(leaf);
        let other = l.dir.join("original");
        fs::write(&other, "{}\n").unwrap();
        fs::set_permissions(&other, fs::Permissions::from_mode(0o600)).unwrap();
        for kind in 0..3 {
            match kind {
                0 => symlink(&other, &p).unwrap(),
                1 => fs::hard_link(&other, &p).unwrap(),
                _ => {
                    fs::write(&p, "{}\n").unwrap();
                    fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
                }
            }
            let out = l.cmd().args(["--max-ticks", "1"]).output().unwrap();
            assert_eq!(out.status.code(), Some(65), "{leaf} {kind}");
            assert_eq!(fs::read_dir(l.path("")).unwrap().count(), 1);
            assert_eq!(fs::read_to_string(&p).unwrap(), "{}\n");
            fs::remove_file(p.as_path()).unwrap();
        }
        fs::remove_file(other).unwrap();
    }
}
fn milestones() {
    let mut l = Lab::new("if");
    let other = r#"{"kind":"episode_event","text":"Earlier unrelated context"}"#;
    let mut existing = format!("{other}\n");
    for n in 1..=1700 {
        existing.push_str(&format!(r#"{{"kind":"episode_event","event_ts":10,"source":"resident_idle","idle_seq":{n},"hypothesis":"stability","finding":"needs_check","next_plan":"inspect","text":"Earlier review"}}
"#));
    }
    fs::write(l.path(LOG), &existing).unwrap();
    fs::set_permissions(l.path(LOG), fs::Permissions::from_mode(0o600)).unwrap();
    l.start(FLAGS);
    let (c, _) = l.request();
    respond(
        c,
        r#"<tool_call>{"tool":"task_plan","args":{"goal":"private_canary","steps":[{"id":"a","title":"Review evidence","status":"in_progress"}]}}</tool_call>"#,
    );
    let (c, q) = l.request();
    assert!(q.to_json_string().contains("Review evidence"));
    respond(
        c,
        r#"{"hypothesis":"regression","finding":"needs_check","next_plan":"compare"}"#,
    );
    wait(2400, || {
        l.rpc("STATUS").get("idle_think_count") == Some(&J::Int(1701))
    });
    let rotated = fs::read_to_string(l.path(LOG)).unwrap();
    assert!(rotated.starts_with(other) && rotated.len() <= 256 * 1024 + other.len() + 1);
    assert!(rotated.lines().all(|line| parse(line).is_ok()));
    let p = l.file("tasks/resident_idle_engineering.json");
    assert_eq!(
        p.get("goal").and_then(J::as_str),
        Some("Review idle experiment")
    );
    assert_eq!(p.get("status").and_then(J::as_str), Some("active"));
    assert_eq!(p.get("auto_continue"), Some(&J::Bool(false)));
    assert!(!p.to_json_string().contains("private_canary"));
    let lesson = l.file("distill_corpus.jsonl");
    assert_eq!(
        lesson.get("spoken_reply").and_then(J::as_str),
        Some("Compare experiment output with baseline")
    );
    if let Some(view) = std::env::var_os("AUGUR_DASHBOARD_READER") {
        assert!(Command::new(view)
            .arg(l.dir.join("s"))
            .status()
            .unwrap()
            .success());
    }
    l.stop();
}

fn denied() {
    let mut l = Lab::new("ig");
    l.start(FLAGS);
    let (c, _) = l.request();
    respond(
        c,
        r#"<tool_call>{"tool":"memory_search","args":{"query":"nothing"}}</tool_call>"#,
    );
    wait(2500, || {
        l.file("daemon_state.json")
            .to_json_string()
            .contains("idle_error")
    });
    assert!(!l.path(LOG).exists() && !l.path("distill_corpus.jsonl").exists());
    assert!(l.http.accept().is_err());
    l.stop();
}

#[test]
fn resident() {
    std::thread::scope(|s| {
        for f in [pulse, interactive, wake, milestones, denied] {
            s.spawn(f);
        }
    });
}
