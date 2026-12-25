// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::{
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
static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());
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
const DOT: &str = r#"{"tool":"sandbox_test","args":{"runner":"python3","args":["../oops.py"]}}"#;
const WEB: &str = r#"{"tool":"sandbox_browser_verify","args":{"url":"https://example.com"}}"#;

#[test]
fn late_runner() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("AUG_READONLY_GATE", "0");
    let l = Lab::new();
    fs::write(l.0.join("oops.py"), "open('unexpected','w').close()").unwrap();
    let writes: Vec<_> = (1..=7)
        .map(|i| WRITE.replace("calc.py", &format!("job{i}.py")))
        .collect();
    let mut replies: Vec<_> = writes.iter().map(String::as_str).collect();
    replies.extend([WRITE, DOT, RUN, "Done."]);
    let (e, p) = l.turn(&replies, 12);
    eprintln!(
        "STEP9 requests={} last={:?}",
        p.len(),
        e.last().unwrap().get("error")
    );
    assert_eq!(p.len(), 11);
    assert!(
        p[9].contains("[TOOL ERROR]")
            && p[9].contains("Blocked before execution. Use plain relative filenames")
    );
    assert!(p[10].contains("stdout:\n4"));
    assert_eq!(result(&e).get("reply").and_then(J::as_str), Some("Done."));
    assert!(!l.0.join("box/unexpected").exists());
    assert_eq!(
        fs::read_to_string(l.0.join("box/job1.py")).unwrap(),
        "print(2+2)"
    );
    for call in [
        DOT.replace("sandbox_test", "sandbox_exec"),
        DOT.replace("../oops.py", ".."),
        DOT.replace("../oops.py", "test..fixture.py"),
        DOT.replace("../oops.py", "--file=../file.py"),
        DOT.replace("../oops.py", "src/../file.py"),
    ] {
        let (e, p) = l.turn(&[WRITE, &call, "Correcting."], 8);
        assert_eq!(p.len(), 3, "{:?}", e.last());
        assert!(p[2].contains("[TOOL ERROR]"));
    }
}

#[test]
fn late_browser() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("AUG_READONLY_GATE", "0");
    for url in ["https://example.com", "http://docs.rs/page"] {
        let (e, p) = Lab::new().turn(
            &[
                WRITE,
                &WEB.replace("https://example.com", url),
                "Use local files.",
            ],
            8,
        );
        eprintln!(
            "BROWSER requests={} last={:?}",
            p.len(),
            e.last().unwrap().get("error")
        );
        assert_eq!(p.len(), 3);
        assert!(
            p[2].contains("[TOOL ERROR]")
                && p[2].contains("loopback HTTP")
                && p[2].contains("use web_search first if available")
        );
        assert!(!p[2].contains(url));
        assert_eq!(
            result(&e).get("reply").and_then(J::as_str),
            Some("Use local files.")
        );
    }
}

#[test]
fn file_guidance() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("AUG_READONLY_GATE", "0");
    let l = Lab::new();
    for call in [
        WRITE.replace("calc.py", "../outside"),
        r#"{"tool":"sandbox_read","args":{"path":"../outside"}}"#.into(),
        r#"{"tool":"sandbox_list","args":{"path":"../outside"}}"#.into(),
        WEB.replace(
            "example.com\"",
            "example.com\",\"screenshot_path\":\"image.png\"",
        ),
    ] {
        let (e, p) = l.turn(&[WRITE, &call, "Trying a local file."], 8);
        assert_eq!(p.len(), 3, "{:?}", e.last());
        assert!(p[2].contains("[TOOL ERROR]"));
        assert!(!l.0.join("outside").exists());
        assert!(!l.0.join("box/image.png").exists());
    }
}

#[test]
fn limit() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("AUG_READONLY_GATE", "0");
    let (e, p) = Lab::new().turn(&[WRITE, DOT, WEB, DOT, RUN], 8);
    assert_eq!(p.len(), 4);
    let r = result(&e);
    assert_eq!(
        r.get("stop_reason").and_then(J::as_str),
        Some("tool_error_limit")
    );
    assert!(!r.get("reply").unwrap().as_str().unwrap().trim().is_empty());
}

#[test]
fn hard_errors() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("AUG_READONLY_GATE", "0");
    let l = Lab::new();
    symlink(l.0.join("state"), l.0.join("box/linked")).unwrap();
    let fatal = |seq: &[&str]| {
        let (e, p) = l.turn(seq, 8);
        assert_eq!(p.len(), seq.len(), "{seq:?} {:?}", e.last());
        assert_eq!(
            e.last().unwrap().get("error").unwrap().get("code"),
            Some(&J::Int(-32065))
        );
    };
    for path in [
        "owner-context",
        "DEPLOY.lock",
        "messagebus",
        "reserved-live-store",
        "linked/x",
    ] {
        fatal(&[WRITE, &WRITE.replace("calc.py", path)]);
        assert!(!l.0.join("box").join(path).exists());
    }
    fatal(&[DOT]);
    fatal(&[WEB]);
    fatal(&[BAD, DOT]);
    fatal(&[WRITE, &RUN.replace("sandbox_test", "unknown")]);
    fatal(&[WRITE, &RUN.replace("python3", "/bin/sh")]);
    for bad in [
        "owner-context",
        "reserved-live-store",
        "DEPLOY.lock",
        "messagebus",
        "board.jsonl",
        "/etc/passwd",
        "/bin/sh",
        "linked/x",
        "--file=linked/x",
        "https://api.openai.com",
    ] {
        fatal(&[WRITE, &RUN.replace("calc.py", bad)]);
        fatal(&[
            WRITE,
            &DOT.replace("../oops.py", &format!(r#"../oops.py","{bad}"#)),
        ]);
    }
    for bad in [
        "../owner-Memory",
        "../etc/passwd",
        "../bin/sh",
        "../DEPLOY.lock",
        "linked/../x",
        "../linked/x",
        "../api.openai.com",
    ] {
        fatal(&[WRITE, &DOT.replace("../oops.py", bad)]);
    }
    for bad in [
        "https://api.openai.com",
        "https://example.com/etc/passwd",
        concat!("http://169.254", ".169.254"),
        "https://example.com/owner-context",
        "https://example.com/bin/sh",
        "https://example.com/DEPLOY.lock",
        "https://example.com/the protected store",
        "https://example.com/messagebus",
    ] {
        fatal(&[WRITE, &WEB.replace("https://example.com", bad)]);
    }
    fatal(&[
        WRITE,
        &WEB.replace(
            "example.com\"",
            "example.com\",\"screenshot_path\":\"linked/x\"",
        ),
    ]);
    std::env::set_var("AUG_READONLY_GATE", "1");
    let (e, p) = l.turn(&[DOT], 8);
    assert_eq!(p.len(), 1);
    assert_eq!(
        e.last().unwrap().get("error").unwrap().get("code"),
        Some(&J::Int(-32064))
    );
}

#[test]
fn contract() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("AUGUR_EGRESS_BRIDGE_URL", "http://127.0.0.1:18444");
    let s = augur::sandbox::agent_tool_spec(true);
    assert!(
        s.contains("relative filenames")
            && s.contains("no '..'")
            && s.contains("no leading '/'")
            && s.contains("no URLs")
    );
    assert!(s.contains("Loopback HTTP only") && s.contains("web_search first"));
    assert!(s.chars().count() <= 1400, "{}", s.chars().count());
}
