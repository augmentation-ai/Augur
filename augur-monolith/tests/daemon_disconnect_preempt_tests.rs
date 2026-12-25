// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::security::{strict_json_parse, JsonValue as J};
use std::{
    fs,
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    net::{Shutdown, TcpListener, TcpStream},
    os::unix::{
        fs::{symlink, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const PLAN: &str = r#"<tool_call>{"tool":"task_plan","args":{"goal":"original","steps":[{"id":"a","title":"test","status":"pending"}]}}</tool_call>"#;
const BAD_WRITE: &str =
    r#"<tool_call>{"tool":"sandbox_write","args":{"path":"orphan","content":"bad"}}</tool_call>"#;
struct Lab {
    dir: PathBuf,
    child: Option<Child>,
    listener: TcpListener,
}
impl Drop for Lab {
    fn drop(&mut self) {
        if let Some(c) = &mut self.child {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}
fn wait<T>(mut f: impl FnMut() -> Option<T>) -> T {
    let t = Instant::now();
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(t.elapsed() < Duration::from_secs(3), "deadline expired");
        std::thread::sleep(Duration::from_millis(3));
    }
}
fn closed(s: &mut impl Read) -> bool {
    match s.read(&mut [0]) {
        Ok(0) => true,
        Err(e) => matches!(e.kind(), ErrorKind::ConnectionReset | ErrorKind::BrokenPipe),
        _ => false,
    }
}
fn answer(mut s: TcpStream, reply: &str) {
    let body = format!(
        r#"{{"choices":[{{"message":{{"content":{}}}}}]}}"#,
        J::Str(reply.into()).to_json_string()
    );
    let _=write!(s,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len());
}
fn output(mut s: UnixStream) -> String {
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}
impl Lab {
    fn new() -> Self {
        static ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "p{}-{}",
            std::process::id(),
            ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("box")).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        Self {
            dir,
            child: None,
            listener,
        }
    }
    fn start(&mut self, unix: bool, agent: bool) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_augur"));
        c.env_clear()
            .env("AUG_READONLY_GATE", "0")
            .env("HOME", &self.dir)
            .args(["daemon", "start", "--tick-ms", "100", "--state-dir"])
            .arg(self.dir.join("s"));
        if unix {
            c.arg("--inference-socket").arg(self.dir.join("i"));
        } else {
            c.env(
                "AUGUR_STARTUP_LLM_URL",
                format!("http://{}", self.listener.local_addr().unwrap()),
            )
            .env("AUGUR_STARTUP_MAX_TOKENS", "2048")
            .env("AUGUR_STARTUP_LLM_TIMEOUT_S", "8");
        }
        if agent {
            c.arg("--sandbox-dir").arg(self.dir.join("box"));
        }
        self.child = Some(c.stdout(Stdio::null()).spawn().unwrap());
        wait(|| self.dir.join("s/daemon.sock").exists().then_some(()));
    }
    fn http() -> Self {
        let mut l = Self::new();
        l.start(false, true);
        l
    }
    fn send(&self, line: &str) -> UnixStream {
        let mut s = UnixStream::connect(self.dir.join("s/daemon.sock")).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        writeln!(s, "{line}").unwrap();
        s
    }
    fn turn(&self, key: &str, id: &str, steps: usize) -> UnixStream {
        self.send(&format!(r#"{{"method":"turn/run","id":9,"params":{{"{key}":"{id}","prompt":"Please finish the file","max_steps":{steps},"stream_events":false,"persist":false}}}}"#))
    }
    fn request(&self) -> TcpStream {
        self.request_tokens(2048)
    }
    fn request_tokens(&self, tokens: i64) -> TcpStream {
        let s = wait(|| self.listener.accept().ok()).0;
        s.set_read_timeout(Some(Duration::from_millis(450)))
            .unwrap();
        let mut r = BufReader::new(&s);
        let mut n = 0;
        loop {
            let mut line = String::new();
            assert_ne!(r.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some(v) = line.strip_prefix("Content-Length: ") {
                n = v.trim().parse().unwrap();
            }
        }
        let mut buf = vec![0; n];
        r.read_exact(&mut buf).unwrap();
        let doc = strict_json_parse(std::str::from_utf8(&buf).unwrap()).unwrap();
        assert_eq!(doc.get("max_tokens"), Some(&J::Int(tokens)));
        s
    }
    fn plan(&self) -> PathBuf {
        self.dir.join("s/tasks/lab.json")
    }
    fn seed(&self) -> (UnixStream, TcpStream) {
        let client = self.turn("thread_id", "lab", 5);
        answer(self.request(), PLAN);
        let req = self.request();
        assert!(self.plan().is_file());
        (client, req)
    }
}
#[test]
fn disconnected_collision() {
    let l = Lab::http();
    let (first, mut stale) = l.seed();
    drop(first);
    let second = l.turn("threadId", "lab", 1);
    let fresh = l.request();
    let orphan = !closed(&mut stale);
    if orphan {
        answer(stale, &PLAN.replace("original", "orphan"));
        let _next = l.request();
        assert!(fs::read_to_string(l.plan()).unwrap().contains("orphan"));
        eprintln!("ORPHAN_WROTE_AND_CONTINUED");
    }
    answer(fresh, "Working.");
    let out = output(second);
    assert!(!orphan && out.contains("\"result\""), "{out}");
    let doc = fs::read_to_string(l.plan()).unwrap();
    assert!(
        doc.contains("original") && !doc.contains("orphan") && doc.contains("step_limit"),
        "{doc}"
    );
}
#[test]
fn disconnect_alone() {
    let l = Lab::http();
    let (first, mut stale) = l.seed();
    let prior = fs::read(l.plan()).unwrap();
    drop(first);
    let stopped = closed(&mut stale);
    answer(stale, BAD_WRITE);
    assert!(stopped, "HTTP request stayed alive");
    assert!(!l.dir.join("box/orphan").exists());
    assert_eq!(fs::read(l.plan()).unwrap(), prior);
}
#[test]
fn write_failure() {
    let l = Lab::http();
    let first=l.send(r#"{"method":"turn/run","params":{"threadId":"lab","stream_events":true,"prompt":"write file","persist":false}}"#);
    let req = l.request();
    first.shutdown(Shutdown::Read).unwrap();
    answer(req, BAD_WRITE);
    std::thread::sleep(Duration::from_millis(180));
    assert!(!l.dir.join("box/orphan").exists());
    assert!(l.listener.accept().is_err());
}
#[test]
fn same_thread() {
    let l = Lab::http();
    let (first, mut stale) = l.seed();
    let second = l.turn("sessionId", " lab ", 1);
    let fresh = l.request();
    assert!(closed(&mut stale));
    assert!(!output(first).contains("\"result\""));
    answer(fresh, "Working.");
    let out = output(second);
    assert!(out.contains("\"result\""), "{out}");
}
#[test]
fn independent() {
    let l = Lab::http();
    let first = l.turn("thread_id", "lab", 2);
    let a = l.request();
    let second = l.turn("threadId", "other", 2);
    let b = l.request();
    assert!(output(l.send("WAKE")).contains("true"));
    answer(a, "First.");
    answer(b, "Second.");
    assert!(output(first).contains("First."));
    assert!(output(second).contains("Second."));
}
#[test]
fn cancel() {
    let l = Lab::http();
    let (first, mut stale) = l.seed();
    let cancel = l.send(r#"{"method":"turn/cancel","params":{"session_id":"lab"}}"#);
    assert!(output(cancel).contains("\"cancelled\":true"));
    assert!(closed(&mut stale));
    assert!(!output(first).contains("\"result\""));
}
#[test]
fn stop() {
    let mut l = Lab::http();
    let (_first, mut stale) = l.seed();
    assert!(output(l.send("STOP")).contains("stopped"));
    assert!(closed(&mut stale));
    assert!(wait(|| l.child.as_mut().unwrap().try_wait().unwrap()).success());
}
#[test]
fn plain_turn() {
    let mut l = Lab::new();
    l.start(false, false);
    let s = l.send(r#"{"method":"turn/run","params":{"prompt":"hello","stream_events":true}}"#);
    let mut req = l.request();
    drop(s);
    assert!(closed(&mut req));
}
#[test]
fn unix_turn() {
    let mut l = Lab::new();
    let server = UnixListener::bind(l.dir.join("i")).unwrap();
    fs::set_permissions(l.dir.join("i"), fs::Permissions::from_mode(0o600)).unwrap();
    server.set_nonblocking(true).unwrap();
    l.start(true, true);
    let s = l.turn("sessionId", "lab", 3);
    let mut req = wait(|| server.accept().ok()).0;
    req.set_read_timeout(Some(Duration::from_millis(450)))
        .unwrap();
    let mut line = String::new();
    BufReader::new(&req).read_line(&mut line).unwrap();
    assert!(line.contains("infer"), "{line}");
    drop(s);
    assert!(closed(&mut req));
}
#[test]
fn conflict() {
    for metadata in [true, false] {
        let l = Lab::http();
        let (client, req) = l.seed();
        let prior = fs::read_to_string(l.plan()).unwrap();
        let next = if metadata {
            prior.replace("\"step\":1", "\"step\":3")
        } else {
            prior.replace("original", "revised")
        };
        assert_ne!(prior, next);
        fs::write(l.plan(), &next).unwrap();
        answer(req, "Continuing.");
        let out = output(client);
        assert!(
            out.contains("plan_conflict") && !out.contains("store_isolation_error"),
            "{out}"
        );
        assert_eq!(fs::read_to_string(l.plan()).unwrap(), next);
    }
}
#[test]
fn isolation() {
    let l = Lab::http();
    let (client, mut req) = l.seed();
    drop(client);
    assert!(closed(&mut req));
    let path = l.plan();
    let dir = path.parent().unwrap();
    let orig = fs::read(&path).unwrap();
    let check = || {
        let out = output(l.turn("threadId", "lab", 1));
        // Reject hard links at the plan boundary, before lower-level errors expose the path.
        if l.dir.join("linked").exists() {
            assert!(
                out.contains("unsafe task plan storage") && !out.contains("lab.json"),
                "{out}"
            );
        }
        assert!(
            out.contains("store_isolation_error") && out.contains("-32065"),
            "{out}"
        );
    };
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    check();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(dir, fs::Permissions::from_mode(0o755)).unwrap();
    check();
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
    fs::hard_link(&path, l.dir.join("linked")).unwrap();
    check();
    fs::remove_file(l.dir.join("linked")).unwrap();
    let mut large = orig.clone();
    large.resize(65537, b' ');
    fs::write(&path, large).unwrap();
    check();
    fs::write(&path, &orig).unwrap();
    let target = l.dir.join("real");
    fs::rename(&path, &target).unwrap();
    symlink(&target, &path).unwrap();
    check();
    assert_eq!(fs::read(target).unwrap(), orig);
}
#[test]
fn denylist() {
    use augur::worker::{WorkerConfig, WorkerServer};
    let l = Lab::new();
    for name in ["owner-context", "deploy.lock", "messagebus", "reserved-live-store"] {
        let cfg = WorkerConfig {
            state_dir: Some(l.dir.join(name)),
            max_steps: Some(1),
            ..Default::default()
        };
        let w = WorkerServer::with_spine(cfg, None).unwrap();
        let out = w
            .handle_rpc_line(r#"{"method":"turn/run","params":{"prompt":"hello"}}"#)
            .join("");
        assert!(
            out.contains("store_isolation_error") && out.contains("-32065"),
            "{name} {out}"
        );
    }
}

#[test]
fn half_close() {
    let l = Lab::http();
    let (first, mut stale) = l.seed();
    first.shutdown(Shutdown::Write).unwrap();
    assert!(closed(&mut stale));
    assert!(!output(first).contains("\"result\""));
}
#[test]
fn busy_plan() {
    let l = Lab::http();
    let (client, req) = l.seed();
    let guard = fs::File::open(l.plan().parent().unwrap()).unwrap();
    guard.try_lock().unwrap();
    let prior = fs::read(l.plan()).unwrap();
    answer(req, "Continuing.");
    let out = output(client);
    assert!(
        out.contains("plan_conflict") && !out.contains("store_isolation_error"),
        "{out}"
    );
    assert_eq!(fs::read(l.plan()).unwrap(), prior);
}
#[test]
fn idle_conflict() {
    for reply in ["Continuing.", PLAN] {
        let l = Lab::http();
        let client = l.turn("threadId", "lab", 1);
        answer(
            l.request(),
            &PLAN.replace("\"goal\"", "\"auto_continue\":true,\"goal\""),
        );
        let out = output(client);
        assert!(out.contains("\"result\""), "{out}");
        let req = l.request_tokens(512);
        let prior = fs::read_to_string(l.plan()).unwrap();
        let updated = prior
            .replace("original", "changed")
            .replace("\"auto_continue\":true", "\"auto_continue\":false");
        assert_ne!(prior, updated);
        fs::write(l.plan(), &updated).unwrap();
        answer(req, reply);
        wait(|| {
            fs::read_to_string(l.dir.join("s/daemon_state.json"))
                .ok()
                .filter(|s| s.contains("task_checkpoint") || s.contains("task_error"))
        });
        assert_eq!(fs::read_to_string(l.plan()).unwrap(), updated);
    }
}
