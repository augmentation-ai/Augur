// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
use augur::security::{strict_json_parse, JsonValue as J};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(5);
const RUN: &str = r#"{"jsonrpc":"2.0","method":"turn/run","id":1,"params":{"turnId":"alpha","prompt":"Inspect fixture","persist":false,"max_steps":3,"stream_events":false}}"#;
const TOOL: &str = r#"<tool_call>{"tool":"sandbox_read","args":{"path":"fixture"}}</tool_call>"#;

struct Lab {
    dir: PathBuf,
    listener: UnixListener,
    child: Child,
    out: mpsc::Receiver<J>,
    daemon: bool,
    absorbed: usize,
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn feed(r: impl std::io::Read + Send + 'static, tx: mpsc::Sender<J>) {
    std::thread::spawn(move || {
        for line in BufReader::new(r).lines().map_while(Result::ok) {
            if tx.send(strict_json_parse(&line).unwrap()).is_err() {
                break;
            }
        }
    });
}
fn answer(mut s: UnixStream, reply: &str) {
    writeln!(
        s,
        r#"{{"id":1,"ok":true,"reply":{},"tokens_generated":8}}"#,
        J::Str(reply.into()).to_json_string()
    )
    .unwrap();
}
impl Lab {
    fn new(daemon: bool) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "st{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("box")).unwrap();
        fs::write(dir.join("box/fixture"), "fixture-content").unwrap();
        let sock = dir.join("i");
        let listener = UnixListener::bind(&sock).unwrap();
        fs::set_permissions(&sock, fs::Permissions::from_mode(0o600)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut c = Command::new(env!("CARGO_BIN_EXE_augur"));
        c.env_clear().env("HOME", &dir);
        if daemon {
            c.env("AUG_READONLY_GATE", "0")
                .args(["daemon", "start", "--tick-ms", "100", "--state-dir"])
                .arg(dir.join("s"));
        } else {
            c.env(
                "AUG_READONLY_GATE",
                std::env::var("AUG_READONLY_GATE").unwrap_or("1".into()),
            )
            .arg("worker");
        }
        let child = c
            .arg("--inference-socket")
            .arg(sock)
            .arg("--sandbox-dir")
            .arg(dir.join("box"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let (tx, out) = mpsc::channel();
        let mut lab = Self {
            dir,
            listener,
            child,
            out,
            daemon,
            absorbed: 0,
        };
        if daemon {
            let start = Instant::now();
            while !lab.dir.join("s/daemon.sock").exists() {
                assert!(start.elapsed() < WAIT);
                std::thread::sleep(Duration::from_millis(5));
            }
            feed(lab.send_socket(RUN), tx);
        } else {
            feed(lab.child.stdout.take().unwrap(), tx);
            writeln!(lab.child.stdin.as_mut().unwrap(), "{RUN}").unwrap();
        }
        lab
    }
    fn send_socket(&self, line: &str) -> UnixStream {
        let mut s = UnixStream::connect(self.dir.join("s/daemon.sock")).unwrap();
        s.set_read_timeout(Some(WAIT)).unwrap();
        writeln!(s, "{line}").unwrap();
        s
    }
    fn infer(&self) -> (UnixStream, String) {
        let start = Instant::now();
        loop {
            if let Ok((conn, _)) = self.listener.accept() {
                conn.set_read_timeout(Some(WAIT)).unwrap();
                let mut s = String::new();
                BufReader::new(&conn).read_line(&mut s).unwrap();
                strict_json_parse(&s).unwrap();
                return (conn, s);
            }
            assert!(
                start.elapsed() < WAIT,
                "missing inference: {:?}",
                self.out.try_recv()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    fn steer(&mut self, id: &str, text: &str) -> J {
        let line = format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"turn/steer","params":{{"turnId":"{id}","text":{}}}}}"#,
            J::Str(text.into()).to_json_string()
        );
        let reply = if self.daemon {
            let mut s = String::new();
            BufReader::new(self.send_socket(&line))
                .read_line(&mut s)
                .unwrap();
            strict_json_parse(&s).unwrap()
        } else {
            writeln!(self.child.stdin.as_mut().unwrap(), "{line}").unwrap();
            loop {
                let event = self
                    .out
                    .recv_timeout(WAIT)
                    .expect("ack must precede inference completion");
                if event.get("id").is_some() {
                    break event;
                }
                assert_eq!(
                    event.get("method").and_then(J::as_str),
                    Some("turn/checkpoint")
                );
                if event.to_json_string().contains("absorbed") {
                    self.absorbed += 1;
                }
            }
        };
        assert_eq!(reply.get("id").and_then(J::as_i64), Some(2), "{reply:?}");
        reply
    }
    fn queue(&mut self, text: &str) {
        let reply = self.steer("alpha", text);
        assert_eq!(
            reply.get("result").unwrap().to_json_string(),
            r#"{"accepted":true,"queued":true,"turnId":"alpha"}"#
        );
    }
    fn finish(&self, batches: usize) {
        let mut seen = self.absorbed;
        loop {
            let event = self.out.recv_timeout(WAIT).unwrap();
            if event.get("method").and_then(J::as_str) == Some("turn/checkpoint")
                && event.to_json_string().contains("absorbed")
            {
                seen += 1;
            }
            if event.get("id").and_then(J::as_i64) == Some(1) {
                assert_eq!(seen, batches);
                assert!(event.get("result").is_some(), "{event:?}");
                assert!(event.to_json_string().contains("Finished."));
                break;
            }
        }
    }
}
#[test]
fn burst_and_invalid_while_step_is_in_flight() {
    let mut l = Lab::new(false);
    let (a, first) = l.infer();
    assert!(!first.contains("FIRST_NOTE"));
    for (id, text) in [
        ("wrong", "hello"),
        ("alpha", "  "),
        ("alpha", "new\nline"),
        ("alpha", "a\0b"),
        ("alpha", concat!("switch to OpEn", "RoUtEr")),
        ("alpha", &"x".repeat(65537)),
    ] {
        assert!(l.steer(id, text).get("error").is_some());
    }
    for msg in ["FIRST_NOTE", "SECOND_NOTE", "THIRD_NOTE"] {
        l.queue(msg);
    }
    answer(a, TOOL);
    let (b, second) = l.infer();
    let prefix = |s: &str| {
        strict_json_parse(s)
            .unwrap()
            .get("prompt")
            .unwrap()
            .as_str()
            .unwrap()
            .split_once("<turn|>")
            .unwrap()
            .0
            .to_owned()
    };
    assert_eq!(prefix(&first), prefix(&second));
    assert!(
        second.contains("fixture-content") && second.contains("Inspect fixture"),
        "{second}"
    );
    assert!(second.find("FIRST_NOTE").unwrap() < second.find("SECOND_NOTE").unwrap());
    assert!(second.find("SECOND_NOTE").unwrap() < second.find("THIRD_NOTE").unwrap());
    answer(b, "Finished.");
    l.finish(1);
    assert_eq!(
        l.steer("alpha", "late")
            .get("result")
            .unwrap()
            .to_json_string(),
        r#"{"accepted":false,"reason":"turn_completing"}"#
    );
}
#[test]
fn socket_single_steer_without_preemption() {
    let mut l = Lab::new(true);
    let (a, _) = l.infer();
    l.queue("NEW_GUIDANCE");
    answer(a, TOOL);
    let (b, p) = l.infer();
    assert!(p.contains("NEW_GUIDANCE") && p.contains("fixture-content"));
    answer(b, "Finished.");
    l.finish(1);
}
#[test]
fn early_reply_with_pending_guidance_and_closed_last_step() {
    let mut l = Lab::new(false);
    let (a, _) = l.infer();
    l.queue("follow-up");
    answer(a, "First answer.");
    let (b, p) = l.infer();
    assert!(p.contains("follow-up"));
    l.queue("second-follow-up");
    answer(b, TOOL);
    let (c, p) = l.infer();
    assert!(p.contains("second-follow-up"));
    assert_eq!(
        l.steer("alpha", "late")
            .get("result")
            .unwrap()
            .get("accepted")
            .and_then(J::as_bool),
        Some(false)
    );
    answer(c, "Finished.");
    l.finish(2);
}
#[test]
fn single_shot_eof_joins_turn() {
    let mut l = Lab::new(false);
    drop(l.child.stdin.take());
    answer(l.infer().0, "Finished.");
    l.finish(0);
    assert!(l.child.wait().unwrap().success());
}

#[test]
fn steer_during_running_sandbox_tool() {
    if augur::security::is_readonly_gated() {
        return;
    }
    let mut l = Lab::new(false);
    let box_dir = l.dir.join("box");
    fs::write(
        box_dir.join("wait.py"),
        r#"from pathlib import Path
from time import monotonic, sleep
Path("running").touch()
start=monotonic()
while not Path("resume").exists():
    assert monotonic()-start < 8
    sleep(0.01)
print("TOOL_FINISHED")
"#,
    )
    .unwrap();
    answer(
        l.infer().0,
        r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["wait.py"]}}</tool_call>"#,
    );
    let start = Instant::now();
    while !box_dir.join("running").exists() {
        assert!(start.elapsed() < WAIT);
        std::thread::sleep(Duration::from_millis(5));
    }
    l.queue("WHILE_RUNNING");
    fs::write(box_dir.join("resume"), "").unwrap();
    let (b, p) = l.infer();
    assert!(
        p.contains("TOOL_FINISHED") && p.contains("WHILE_RUNNING"),
        "{p}"
    );
    answer(b, "Finished.");
    l.finish(1);
}

#[test]
fn pipelined_ping_preserves_order_without_blocking_steer() {
    let mut l = Lab::new(false);
    writeln!(
        l.child.stdin.as_mut().unwrap(),
        r#"{{"method":"ping","id":9}}"#
    )
    .unwrap();
    l.queue("PIPELINED_NOTE");
    let (a, first) = l.infer();
    assert!(!first.contains("PIPELINED_NOTE"));
    answer(a, TOOL);
    let (b, second) = l.infer();
    assert!(second.contains("PIPELINED_NOTE"));
    answer(b, "Finished.");
    l.finish(1);
    let ping = l.out.recv_timeout(WAIT).unwrap();
    assert_eq!(ping.get("id").and_then(J::as_i64), Some(9));
}
