// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::{
    sandbox::sandbox_test,
    security::{strict_json_parse, JsonValue as J},
    worker::{WorkerConfig, WorkerServer},
};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::{
        fs::{symlink, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    time::Duration,
};
struct Lab(PathBuf);
impl Lab {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "l{:x}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        fs::create_dir(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        fs::create_dir(path.join("box")).unwrap();
        fs::create_dir(path.join("state")).unwrap();
        Self(path)
    }
    fn listener(&self) -> UnixListener {
        let p = self.0.join("m.sock");
        let _ = fs::remove_file(&p);
        let l = UnixListener::bind(&p).unwrap();
        fs::set_permissions(p, fs::Permissions::from_mode(0o600)).unwrap();
        l.set_nonblocking(true).unwrap();
        l
    }
    fn turn(&self, replies: &[&str], limit: usize) -> (Vec<J>, Vec<String>) {
        let l = self.listener();
        let worker = WorkerServer::new(WorkerConfig {
            state_dir: Some(self.0.join("state")),
            sandbox_dir: Some(self.0.join("box")),
            inference_socket: Some(self.0.join("m.sock")),
            max_steps: Some(limit),
            stream_events: true,
            ..Default::default()
        })
        .unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut prompts = vec![];
                while !stop.load(std::sync::atomic::Ordering::Acquire) {
                    if let Ok((mut c, _)) = l.accept() {
                        prompts.push(request(&c));
                        respond(
                            &mut c,
                            replies
                                .get(prompts.len() - 1)
                                .copied()
                                .unwrap_or("Unexpected extra step."),
                        );
                    } else {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                prompts
            });
            let events=worker.handle_rpc_line(r#"{"method":"turn/run","id":9,"params":{"threadId":"lab","prompt":"Write and test a calculator for 2+2"}}"#);
            stop.store(true, std::sync::atomic::Ordering::Release);
            (
                events
                    .iter()
                    .map(|s| strict_json_parse(s).unwrap())
                    .collect(),
                server.join().unwrap(),
            )
        })
    }
}
fn request(c: &UnixStream) -> String {
    c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let mut line = String::new();
    BufReader::new(c).read_line(&mut line).unwrap();
    strict_json_parse(&line)
        .unwrap()
        .get("prompt")
        .unwrap()
        .as_str()
        .unwrap()
        .into()
}
fn respond(c: &mut UnixStream, s: &str) {
    writeln!(
        c,
        "{{\"id\":1,\"ok\":true,\"reply\":{},\"tokens_generated\":4}}",
        J::Str(s.into()).to_json_string()
    )
    .unwrap();
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn result(events: &[J]) -> &J {
    events
        .last()
        .unwrap()
        .get("result")
        .expect("must return a clean result")
}
const BAD: &str =
    r#"{"tool":"sandbox_test","args":{"runner":"python3","args":["-c","print(2+2)"]}}"#;
const WRITE: &str = r#"{"tool":"sandbox_write","args":{"path":"calc.py","content":"print(2+2)"}}"#;
const RUN: &str = r#"{"tool":"sandbox_test","args":{"runner":"python3","args":["calc.py"]}}"#;
#[test]
fn refusal_feedback() {
    std::env::set_var("AUG_READONLY_GATE", "0");
    let lab = Lab::new();
    let (events, p) = lab.turn(&[BAD, WRITE, RUN, "Verified 2+2 = 4."], 8);
    assert_eq!(p.len(), 4, "{:?}", events.last());
    assert!(p[1].contains("[TOOL ERROR]") && p[1].contains("sandbox_write"));
    assert!(
        p[3].contains("exit=0") && p[3].contains("stdout:\n4"),
        "{}",
        p[3]
    );
    assert_eq!(
        result(&events).get("reply").and_then(J::as_str),
        Some("Verified 2+2 = 4.")
    );
    let root = lab.0.join("box");
    assert_eq!(
        fs::read_to_string(root.join("calc.py")).unwrap(),
        "print(2+2)"
    );
    assert!(
        p[1].contains("python flag cluster: -c")
            && p[1].contains("runner=python3")
            && p[1].contains(r#"args=["<file>.py"]"#)
    );
    assert!(!p[1].contains("print(2+2)"));
    let (events, p) = lab.turn(&[BAD, BAD, BAD, WRITE], 8);
    assert_eq!(p.len(), 3);
    assert_eq!(
        result(&events).get("stop_reason").and_then(J::as_str),
        Some("tool_error_limit")
    );
    let marker = "open('unexpected','w').close()";
    for (runner, argv) in [
        ("python3", vec!["-c", marker]),
        ("python", vec!["-c", marker]),
        ("python3", vec!["-"]),
        ("python3", vec!["--invalid"]),
        ("python3", vec!["-Bc"]),
        ("python3", vec!["-W"]),
        ("python3", vec!["-m"]),
        ("python3", vec!["-m", "unknown"]),
        ("python3", vec!["-B"]),
        ("sh", vec!["-x"]),
        ("bash", vec!["-c", "true"]),
        ("cargo", vec!["build"]),
        ("cargo", vec!["test", "--unknown"]),
        ("cargo", vec!["check", "--jobs"]),
        ("cargo", vec!["test", "--", "--test-threads=0"]),
        ("cargo", vec!["test", "--", "--test-threads", "0"]),
        ("cargo", vec!["test", "--", "--bad"]),
    ] {
        let args: Vec<_> = argv.iter().map(|s| s.to_string()).collect();
        let err = sandbox_test(&root, runner, &args, None).unwrap_err();
        assert_eq!(
            (err.code, err.exit_code),
            ("tool_input", 65),
            "{runner} {args:?}"
        );
        let hint = if runner == "cargo" {
            "runner=cargo"
        } else {
            "sandbox_write"
        };
        assert!(err.detail.contains(hint));
        let call =
            format!(r#"{{"tool":"sandbox_test","args":{{"runner":"{runner}","args":{argv:?}}}}}"#);
        let (e, p) = lab.turn(&[&call, "Correcting."], 8);
        assert_eq!(p.len(), 2, "{call} {:?}", e.last());
        assert!(
            p[1].contains("[TOOL ERROR]") && p[1].contains(hint),
            "{call}"
        );
    }
    assert!(!root.join("unexpected").exists());
    symlink(lab.0.join("state"), root.join("linked")).unwrap();
    let fatal = |call: &str, code| {
        let (e, p) = lab.turn(&[call, WRITE], 8);
        assert_eq!(p.len(), 1, "{call} {:?}", e.last());
        assert_eq!(
            e.last().unwrap().get("error").unwrap().get("code"),
            Some(&J::Int(code))
        );
    };
    for path in [
        "../escape",
        "/etc/passwd",
        "linked/x",
        "owner-context",
        "DEPLOY.lock",
        "messagebus",
        "reserved-live-store",
        "https://example.com",
        "--file=/etc/passwd",
    ] {
        fatal(&RUN.replace("calc.py", path), -32065);
        fatal(&BAD.replace("print(2+2)", path), -32065);
    }
    fatal(&BAD.replace("python3", "/bin/sh"), -32065);
    fatal(&BAD.replace("sandbox_test", "unknown"), -32065);
    fatal(
        r#"{"tool":"sandbox_browser_verify","args":{"url":"https://example.com"}}"#,
        -32065,
    );
    std::env::set_var("AUG_READONLY_GATE", "1");
    fatal(BAD, -32064);
    fatal(&BAD.replace("python3", "bash"), -32064);
    assert_eq!(
        sandbox_test(&root, "python3", &["-c".into()], None)
            .unwrap_err()
            .exit_code,
        64
    );
}
