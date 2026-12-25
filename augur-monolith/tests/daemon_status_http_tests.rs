// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
use augur::security::{strict_json_parse as parse, JsonValue as J};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    os::unix::net::UnixStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

struct Lab {
    dir: PathBuf,
    model: TcpListener,
    child: Option<Child>,
    addr: SocketAddr,
}

fn wait(mut ready: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(5);
    while !ready() {
        assert!(Instant::now() < end, "daemon fixture timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
}

impl Lab {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ds{name}{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let model = TcpListener::bind("127.0.0.1:0").unwrap();
        model.set_nonblocking(true).unwrap();
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        Self {
            dir,
            model,
            addr,
            child: None,
        }
    }

    fn command(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_augur"));
        c.env_clear()
            .env("HOME", &self.dir)
            .env("AUG_READONLY_GATE", "0")
            .env(
                "AUGUR_STARTUP_LLM_URL",
                format!("http://{}", self.model.local_addr().unwrap()),
            )
            .args(["daemon", "start", "--tick-ms", "100", "--state-dir"])
            .arg(&self.dir)
            .stdout(Stdio::null());
        c
    }

    fn start(&mut self, via_env: bool) {
        let mut c = self.command();
        if via_env {
            c.env("AUGUR_DAEMON_STATUS_BIND", self.addr.to_string());
        } else {
            c.args(["--status-bind", &self.addr.to_string()]);
        }
        self.child = Some(c.spawn().unwrap());
        wait(|| self.dir.join("daemon_state.json").exists());
    }
    fn rpc(&self, line: &str) -> BufReader<UnixStream> {
        let mut client = UnixStream::connect(self.dir.join("daemon.sock")).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        writeln!(client, "{line}").unwrap();
        BufReader::new(client)
    }
    fn stop(&mut self) {
        assert!(self
            .rpc("STOP")
            .lines()
            .next()
            .unwrap()
            .unwrap()
            .contains("stopped"));
        wait(|| {
            self.child
                .as_mut()
                .unwrap()
                .try_wait()
                .unwrap()
                .is_some_and(|s| s.success())
        });
        assert!(TcpStream::connect(self.addr).is_err());
    }
    fn connect(&self) -> TcpStream {
        let c = TcpStream::connect(self.addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(4))).unwrap();
        c
    }
    fn request(&self, request: &str, code: u16) -> String {
        let mut c = self.connect();
        c.write_all(request.as_bytes()).unwrap();
        reply(c, code)
    }
    fn status(&self) -> J {
        parse(&self.request("GET /status HTTP/1.1\r\nHost: local\r\n\r\n", 200)).unwrap()
    }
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
fn reply(mut c: TcpStream, code: u16) -> String {
    let mut s = String::new();
    c.read_to_string(&mut s).unwrap();
    let (header, body) = s.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with(&format!("HTTP/1.1 {code} ")), "{header}");
    assert!(header.contains(&format!("Content-Length: {}", body.len())));
    assert!(header.contains("Connection: close"));
    if code == 405 {
        assert!(header.contains("Allow: GET"));
    }
    body.to_owned()
}

#[test]
fn bind_policy_and_gate() {
    let l = Lab::new("p");
    for bad in [
        "",
        "localhost:8080",
        "0.0.0.0:80",
        concat!("172.", "18", ".0.2:1"),
        concat!("8.8", ".8.8:1"),
        "[::]:80",
        concat!("[::ff", "ff:127.0.0.1]:80"),
        concat!("127.0", ".0.2:80"),
        "127.0.0.1:+1",
        "127.0.0.1:0",
        "127.0.0.1:65536",
        "127.0.0.1:1\n",
        "127.0.0.1:",
        "127.0.0.1",
    ] {
        for via_env in [false, true] {
            let mut cmd = l.command();
            if via_env {
                cmd.env("AUGUR_DAEMON_STATUS_BIND", bad);
            } else {
                cmd.args(["--status-bind", bad]);
            }
            assert_eq!(
                cmd.args(["--max-ticks", "1"])
                    .output()
                    .unwrap()
                    .status
                    .code(),
                Some(65),
                "{bad:?}"
            );
        }
    }
    let addr = l.addr.to_string();
    for args in [
        vec!["--status-bind"],
        vec!["--status-bind", &addr, "--status-bind", &addr],
    ] {
        assert_eq!(
            l.command()
                .args(["--max-ticks", "1"])
                .args(args)
                .output()
                .unwrap()
                .status
                .code(),
            Some(65)
        );
    }
    assert_eq!(
        l.command()
            .env("AUG_READONLY_GATE", "1")
            .args(["--status-bind", &addr, "--max-ticks", "1"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(64)
    );
    let held = TcpListener::bind(l.addr).unwrap();
    assert!(!l
        .command()
        .args(["--status-bind", &addr, "--max-ticks", "1"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(l
        .command()
        .args(["--max-ticks", "1"])
        .status()
        .unwrap()
        .success());
    drop(held);
}

#[test]
fn routes_and_public_schema() {
    let mut l = Lab::new("r");
    l.start(true);
    assert_eq!(
        l.request("GET /health HTTP/1.0\r\n\r\n", 200),
        r#"{"ok":true,"service":"augur-daemon"}"#
    );
    for method in ["POST", "DELETE", "HEAD", "PUT", "OPTIONS", "STOP"] {
        l.request(&format!("{method} /status HTTP/1.1\r\n\r\n"), 405);
    }
    for path in [
        "/",
        "/status?private",
        "/STOP",
        "/turn/run",
        "/daemon_state.json",
    ] {
        l.request(&format!("GET {path} HTTP/1.1\r\n\r\n"), 404);
    }
    for h in [
        "Content-Length: 1",
        "Content-Length: 0\r\nContent-Length: 0",
        "transfer-ENCODING: chunked",
        "bad header",
        "X: a\0b",
    ] {
        l.request(&format!("GET /status HTTP/1.1\r\n{h}\r\n\r\n"), 400);
    }
    l.request(&"X".repeat(8192), 431);
    let mut c = l.connect();
    for s in [
        "GET /sta",
        "tus HTTP/1.1\r\nX: private_canary\r",
        "\n\r",
        "\n",
    ] {
        c.write_all(s.as_bytes()).unwrap();
    }
    let body = reply(c, 200);
    assert!(!body.contains("private_canary") && !body.contains(l.dir.to_str().unwrap()));
    let j = parse(&body).unwrap();
    assert_eq!(j.as_obj().unwrap().len(), 11);
    assert_eq!(
        j.get("schema_version").unwrap().as_str(),
        Some("augur.daemon_status_http/1")
    );
    for key in [
        "level",
        "ticks",
        "cycle",
        "uptime_s",
        "idle_think_count",
        "updated_at_unix",
    ] {
        assert!(j.get(key).unwrap().as_i64().unwrap() >= 0);
    }
    for (key, value) in [
        ("online", true),
        ("thinking", false),
        ("idle_cognition_enabled", true),
    ] {
        assert_eq!(j.get(key), Some(&J::Bool(value)));
    }
    assert!(matches!(
        j.get("dominant_drive").unwrap().as_str(),
        Some("seeking" | "care" | "play" | "rage" | "fear" | "panic" | "lust")
    ));
    wait(|| l.status().get("ticks").unwrap().as_i64() > j.get("ticks").unwrap().as_i64());
    l.stop();
}

#[test]
fn slow_headers_do_not_block_status_or_extend_deadline() {
    let mut l = Lab::new("s");
    l.start(false);
    let mut c = l.connect();
    let start = Instant::now();
    c.write_all(b"GET /sta").unwrap();
    assert_eq!(l.status().get("online"), Some(&J::Bool(true)));
    std::thread::sleep(Duration::from_millis(1000));
    c.write_all(b"tus").unwrap();
    reply(c, 408);
    assert!(start.elapsed() < Duration::from_millis(2800));
    l.stop();
}

#[test]
fn live_thinking_during_unix_turn() {
    let mut l = Lab::new("t");
    l.start(false);
    let turn=l.rpc(r#"{"jsonrpc":"2.0","id":9,"method":"turn/run","params":{"threadId":"user","prompt":"Tell me about private_canary","stream_events":false}}"#);
    respond_while_thinking(&l, "Ready.");
    assert!(turn.lines().any(|s| s.unwrap().contains("\"result\"")));
    wait(|| l.status().get("thinking") == Some(&J::Bool(false)));
    l.stop();
}

fn respond_while_thinking(l: &Lab, answer: &str) {
    let mut peer = None;
    let deadline = Instant::now() + Duration::from_secs(66);
    while peer.is_none() {
        peer = l.model.accept().ok();
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut model = peer.unwrap().0;
    model
        .set_read_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    let mut input = BufReader::new(&model);
    let mut len = None;
    loop {
        let mut s = String::new();
        assert_ne!(input.read_line(&mut s).unwrap(), 0);
        if s == "\r\n" {
            break;
        }
        if let Some(n) = s.strip_prefix("Content-Length: ") {
            len = Some(n.trim().parse::<usize>().unwrap());
        }
    }
    input.read_exact(&mut vec![0; len.unwrap()]).unwrap();
    let status = l.status();
    assert_eq!(status.get("thinking"), Some(&J::Bool(true)));
    assert!(!status.to_json_string().contains("private_canary"));
    let body = format!(
        r#"{{"choices":[{{"message":{{"content":{}}}}}]}}"#,
        J::Str(answer.into()).to_json_string()
    );
    write!(
        model,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
}

#[test]
fn idle_thinking_and_count_match_unix_and_disk() {
    let mut l = Lab::new("i");
    l.child = Some(
        l.command()
            .args([
                "--status-bind",
                &l.addr.to_string(),
                "--idle-think-interval-s",
                "60",
                "--tick-ms",
                "300",
            ])
            .spawn()
            .unwrap(),
    );
    wait(|| l.dir.join("daemon_state.json").exists());
    respond_while_thinking(
        &l,
        r#"{"hypothesis":"coverage","finding":"needs_check","next_plan":"compare","private":"private_canary"}"#,
    );
    let disk = || parse(&fs::read_to_string(l.dir.join("daemon_state.json")).unwrap()).unwrap();
    wait(|| disk().get("idle_think_count") == Some(&J::Int(1)));
    let public = l.status();
    let rpc = parse(&l.rpc("STATUS").lines().next().unwrap().unwrap()).unwrap();
    for state in [&public, &rpc] {
        assert_eq!(state.get("idle_think_count"), Some(&J::Int(1)));
    }
    assert_eq!(public.get("thinking"), Some(&J::Bool(false)));
    assert!(disk()
        .to_json_string()
        .contains("coverage / needs_check / compare"));
    for hidden in [
        "private_canary",
        "coverage",
        "needs_check",
        "compare",
        "last_idle_thought_summary",
    ] {
        assert!(!public.to_json_string().contains(hidden));
    }
    l.stop();
}

#[test]
fn ipv6_loopback_when_available() {
    let Ok(ipv6) = TcpListener::bind("[::1]:0") else {
        return;
    };
    let mut l = Lab::new("v");
    l.addr = ipv6.local_addr().unwrap();
    drop(ipv6);
    l.start(false);
    assert_eq!(l.status().get("online"), Some(&J::Bool(true)));
    l.stop();
}

#[test]
fn slow_pool_is_bounded_and_unix_rpc_remains_available() {
    let mut l = Lab::new("b");
    l.start(false);
    l.status();
    let tasks = || {
        fs::read_dir(format!("/proc/{}/task", l.child.as_ref().unwrap().id()))
            .unwrap()
            .count()
    };
    let before = tasks();
    let mut held = Vec::new();
    for _ in 0..16 {
        let mut c = l.connect();
        c.write_all(b"GET /status HTTP/1.1\r\n").unwrap();
        held.push(c);
    }
    std::thread::sleep(Duration::from_millis(100));
    assert!(tasks() <= before + 1);
    let status = l.rpc("STATUS").lines().next().unwrap().unwrap();
    assert_eq!(parse(&status).unwrap().get("ok"), Some(&J::Bool(true)));
    drop(held);
    assert_eq!(l.status().get("online"), Some(&J::Bool(true)));
    l.stop();
}
