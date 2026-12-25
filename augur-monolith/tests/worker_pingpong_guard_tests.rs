// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Regression tests for worker duplicate/error pingpong loop guard (pingpong-loop-guard).

use augur::security::{strict_json_parse, JsonValue as J};
use augur::worker::{WorkerConfig, WorkerServer};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const WRITE_A: &str =
    r#"<tool_call>{"tool":"sandbox_write","args":{"path":"a.py","content":"print(1)"}}</tool_call>"#;
const WRITE_B: &str =
    r#"<tool_call>{"tool":"sandbox_write","args":{"path":"b.py","content":"print(2)"}}</tool_call>"#;
const READ_MISSING: &str =
    r#"<tool_call>{"tool":"sandbox_read","args":{"path":"missing_file.py"}}</tool_call>"#;
const BAD_SYNTAX: &str = "<tool_call>{not json</tool_call>";
const DONE: &str = "Done.";

struct PingPongLab(PathBuf);

impl PingPongLab {
    fn new(tag: &str) -> Self {
        let mut b = [0u8; 6];
        fs::File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut b)
            .unwrap();
        let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let path = std::env::temp_dir().join(format!("ppg-{tag}-{hex}"));
        fs::create_dir(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        fs::create_dir(path.join("box")).unwrap();
        Self(path)
    }

    fn run_turn(&self, replies: &[&str], max_steps: usize) -> (J, usize) {
        let sock = self.0.join("m.sock");
        let _ = fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        fs::set_permissions(&sock, fs::Permissions::from_mode(0o600)).unwrap();
        listener.set_nonblocking(true).unwrap();

        let worker = WorkerServer::new(WorkerConfig {
            sandbox_dir: Some(self.0.join("box")),
            inference_socket: Some(sock),
            max_steps: Some(max_steps),
            stream_events: false,
            ..Default::default()
        })
        .unwrap();

        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut calls = 0usize;
                while !stop.load(Ordering::Acquire) {
                    if let Ok((mut conn, _)) = listener.accept() {
                        conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                        let mut line = String::new();
                        BufReader::new(&conn).read_line(&mut line).unwrap();
                        let _ = strict_json_parse(&line).unwrap();
                        let reply = replies
                            .get(calls)
                            .copied()
                            .unwrap_or("Unexpected extra step.");
                        calls += 1;
                        writeln!(
                            conn,
                            "{{\"id\":1,\"ok\":true,\"reply\":{},\"tokens_generated\":8}}",
                            J::Str(reply.into()).to_json_string()
                        )
                        .unwrap();
                    } else {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                calls
            });

            let req = r#"{"method":"turn/run","id":1,"params":{"threadId":"ppg-test","persist":false,"prompt":"Exercise pingpong guard."}}"#;
            let events: Vec<J> = worker
                .handle_rpc_line(req)
                .into_iter()
                .map(|raw| strict_json_parse(&raw).unwrap())
                .collect();
            stop.store(true, Ordering::Release);
            let calls = server.join().unwrap();
            let result = events
                .into_iter()
                .find(|ev| ev.get("result").is_some())
                .and_then(|ev| ev.get("result").cloned())
                .expect("turn/result response");
            (result, calls)
        })
    }
}

impl Drop for PingPongLab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stop_reason(res: &J) -> &str {
    res.get("stop_reason").unwrap().as_str().unwrap()
}

fn steps_taken(res: &J) -> i64 {
    res.get("agent_steps").unwrap().as_i64().unwrap()
}

fn isolated(name: &str, gate: &str) -> bool {
    if std::env::var("AUGUR_TEST_CHILD").as_deref() == Ok(name) {
        return false;
    }
    let st = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name])
        .env("AUGUR_TEST_CHILD", name)
        .env("AUG_READONLY_GATE", gate)
        .status()
        .unwrap();
    assert!(st.success(), "{name} child exited with {st:?}");
    true
}

#[test]
fn duplicate_error_pingpong_stops_early_instead_of_burning_max_steps() {
    if isolated("duplicate_error_pingpong_stops_early_instead_of_burning_max_steps", "0") {
        return;
    }
    let lab = PingPongLab::new("ded");
    // Step 1: OK write, Step 2: dup, Step 3: error, Step 4: dup -> stops at step 4 (< 24).
    let (res, calls) = lab.run_turn(
        &[
            WRITE_A,
            WRITE_A,
            READ_MISSING,
            WRITE_A,
            READ_MISSING,
            WRITE_A,
            DONE,
        ],
        24,
    );
    assert_eq!(stop_reason(&res), "duplicate_tool_call");
    assert_eq!(steps_taken(&res), 4);
    assert_eq!(calls, 4);

    // Cross-tool duplicates interleaved with an error also stop on the 2nd duplicate.
    let lab2 = PingPongLab::new("dedcross");
    let (res2, calls2) = lab2.run_turn(
        &[
            WRITE_A,
            WRITE_B,
            WRITE_A,
            READ_MISSING,
            WRITE_B,
            READ_MISSING,
            DONE,
        ],
        24,
    );
    assert_eq!(stop_reason(&res2), "duplicate_tool_call");
    assert_eq!(steps_taken(&res2), 5);
    assert_eq!(calls2, 5);
}

#[test]
fn interleaved_duplicate_does_not_reset_consecutive_error_counter() {
    if isolated("interleaved_duplicate_does_not_reset_consecutive_error_counter", "0") {
        return;
    }
    let lab = PingPongLab::new("edee");
    // Step 1: OK write, Step 2: E, Step 3: D (dupes=1, failures stays 1),
    // Step 4: E (failures=2), Step 5: E (failures=3 -> tool_error_limit).
    let (res, calls) = lab.run_turn(
        &[
            WRITE_A,
            READ_MISSING,
            WRITE_A,
            BAD_SYNTAX,
            READ_MISSING,
            DONE,
        ],
        24,
    );
    assert_eq!(stop_reason(&res), "tool_error_limit");
    assert_eq!(steps_taken(&res), 5);
    assert_eq!(calls, 5);
}

#[test]
fn real_progress_resets_both_error_and_duplicate_counters() {
    if isolated("real_progress_resets_both_error_and_duplicate_counters", "0") {
        return;
    }
    let lab_err = PingPongLab::new("rec_err");
    // E, OK, E, OK, DONE -> real progress resets error counter, no false tool_error_limit.
    let (res_err, calls_err) = lab_err.run_turn(
        &[
            READ_MISSING,
            WRITE_A,
            BAD_SYNTAX,
            READ_MISSING,
            WRITE_B,
            READ_MISSING,
            DONE,
        ],
        24,
    );
    assert_eq!(stop_reason(&res_err), "completed");
    assert_eq!(calls_err, 7);

    let lab_dup = PingPongLab::new("rec_dup");
    // WRITE_A, D(WRITE_A) [dupes=1], WRITE_B [real progress resets dupes=0], D(WRITE_B) [dupes=1], DONE.
    let (res_dup, calls_dup) = lab_dup.run_turn(
        &[WRITE_A, WRITE_A, WRITE_B, WRITE_B, DONE],
        24,
    );
    assert_eq!(stop_reason(&res_dup), "completed");
    assert_eq!(calls_dup, 5);
}
