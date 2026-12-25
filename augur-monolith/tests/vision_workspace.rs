// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::sandbox::{execute_allowlisted_tool, minds_eye::*, parse_agent_tool_call};
use augur::security::{strict_json_parse, JsonValue as J};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::process::{Command, Stdio};
const SCENE: &str = r#"{"scene_id":"demo","dimensions":2,"entities":[
{"id":"agent","kind":"agent","pose":[0,0],"velocity":[0,0]},
{"id":"target","kind":"point","pose":[4,0],"velocity":[0,0]},
{"id":"wall","kind":"occluder","pose":[2,0],"velocity":[0,0],"bounding_box":{"min":[1.5,-1],"max":[2.5,1]}},
{"id":"block","kind":"box","pose":[1,1],"velocity":[0,0],"force":[2,0],"mass":2},
{"id":"pedestal","kind":"support","pose":[0,0],"velocity":[0,0],"bounding_box":{"min":[-1,-1],"max":[1,0]}}]}"#;
fn frame(s: &str) -> Observation {
    simulate(strict_json_parse(s).unwrap().as_obj().unwrap()).unwrap()
}
#[test]
fn scene_parity() {
    let scene = frame(SCENE);
    let j = &scene.snapshot;
    assert_eq!(
        j.get("schema_version").unwrap().as_str(),
        Some("augur.minds-eye/1")
    );
    assert_eq!(j.get("counterfactual_checks").unwrap().as_i64(), Some(3));
    assert_eq!(j.get("spatial_error").unwrap().as_f64(), Some(0.333333));
    assert_eq!(scene.checks.get("occluded"), Some(&J::Bool(true)));
    assert_eq!(scene.checks.get("stable_support"), Some(&J::Bool(false)));
    assert_eq!(scene.checks.get("canvas_ok"), Some(&J::Bool(true)));
    assert_eq!(scene.pixels.unwrap()[31 * 64 + 42], 220);
    assert_eq!(scene.snapshot, frame(SCENE).snapshot);
    let no = frame(&SCENE.replacen('{', r#"{"canvas_enabled":false,"#, 1));
    assert_eq!(no.snapshot.get("canvas_buffer"), Some(&J::Null));
    assert_eq!(no.snapshot.get("spatial_error").unwrap().as_f64(), Some(1.));
    let moved = frame(&SCENE.replacen(
        '{',
        r#"{"counterfactual":{"teleport_entity":"agent","teleport_pose":[3,0]},"#,
        1,
    ));
    assert_eq!(moved.checks.get("path_collision"), Some(&J::Bool(true)));
    assert_eq!(moved.checks.get("occluded"), Some(&J::Bool(false)));
    assert!(ray_hits_aabb(
        &[0., 0., 0.],
        &[4., 0., 0.],
        &[1., -1., -1.],
        &[2., 1., 1.]
    ));
    assert!(!ray_hits_aabb(&[0., 0.], &[4., 0.], &[1., 1.], &[2., 2.]));
    let call = parse_agent_tool_call(&format!(
        r#"<tool_call>{{"tool":"minds_eye","args":{SCENE}}}</tool_call>"#
    ))
    .unwrap()
    .unwrap();
    let result = execute_allowlisted_tool(&call, None, None, None, "demo").unwrap();
    let mut fields = strict_json_parse(&result.output)
        .unwrap()
        .as_obj()
        .unwrap()
        .clone();
    assert_eq!(
        fields.remove("canvas_sha256").as_ref(),
        j.get("canvas_buffer").unwrap().get("sha256")
    );
    assert_eq!(J::Object(fields), scene.checks);
    println!("SNAPSHOT {}", j.to_json_string());
}
struct Lab(std::path::PathBuf);
impl Lab {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("am-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        Self(path)
    }
    fn worker(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur"));
        cmd.env_clear()
            .env("HOME", &self.0)
            .env("PATH", "/usr/bin:/bin")
            .env("AUG_READONLY_GATE", "1")
            .arg("worker")
            .arg("--sandbox-dir")
            .arg(&self.0)
            .arg("--stream-events")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        cmd
    }
    fn unix(&self) -> (Command, UnixListener) {
        let file = self.0.join("s");
        let sock = UnixListener::bind(&file).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
        let mut cmd = self.worker();
        cmd.arg("--inference-socket").arg(file);
        (cmd, sock)
    }
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn receive(socket: &UnixListener) -> (std::os::unix::net::UnixStream, String) {
    let conn = socket.accept().unwrap().0;
    let mut line = String::new();
    BufReader::new(&conn).read_line(&mut line).unwrap();
    (conn, line)
}
#[test]
fn visual_worker() {
    let lab = Lab::new("workspace");
    let (mut cmd, socket) = lab.unix();
    let mut child = cmd.spawn().unwrap();
    let rgb = "af".repeat(110592);
    let mut input = child.stdin.take().unwrap();
    for (n, image) in [
        (
            1,
            format!(
                ",\"image_rgb\":\"{rgb}\",\"workspace\":{}",
                SCENE.replace('\n', "")
            ),
        ),
        (2, String::new()),
        (3, format!(",\"image_rgb\":\"{rgb}\"")),
    ] {
        writeln!(
            input,
            r#"{{"id":{n},"method":"turn/run","params":{{"prompt":"observe"{image}}}}}"#
        )
        .unwrap();
        let (mut conn, line) = receive(&socket);
        assert!(line.contains("minds_eye("));
        assert_eq!(line.contains(&rgb), n != 2);
        assert_eq!(line.contains("Spatial checks"), n == 1);
        writeln!(
            conn,
            r#"{{"id":1,"ok":true,"image_processed":{},"reply":"The square is red."}}"#,
            n == 1
        )
        .unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    let out = String::from_utf8(output.stdout).unwrap();
    assert!(
        out.contains("augur.minds-eye/1")
            && out.contains("The square is red.")
            && !out.contains(&rgb)
    );
    assert!(out.contains("-32065"));
}

#[test]
fn visual_http() {
    use std::io::Read;
    use std::time::Duration;
    let lab = Lab::new("stream");
    let server = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let url = format!(
        "http://{}/v1/chat/completions",
        server.local_addr().unwrap()
    );
    let mut child = Command::new(env!("CARGO_BIN_EXE_augur"))
        .env_clear()
        .env("HOME", &lab.0)
        .env("AUG_READONLY_GATE", "1")
        .args(["worker", "--stream-events"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .env("AUGUR_STARTUP_LLM_URL", url)
        .env("AUGUR_STARTUP_MAX_TOKENS", "256")
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        r#"{{"id":5,"method":"turn/run","params":{{"prompt":"report","image_rgb":"{}"}}}}"#,
        "ff".repeat(110592)
    )
    .unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut lines = Vec::new();
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            if line.contains("turn/delta") {
                let _ = tx.send(line.clone());
            }
            lines.push(line);
        }
        lines
    });
    let (mut stream, _) = server.accept().unwrap();
    let mut req = BufReader::new(&stream);
    let mut size = 0;
    loop {
        let mut header = String::new();
        assert!(req.read_line(&mut header).unwrap() > 0);
        if header.trim().is_empty() {
            break;
        }
        if let Some(len) = header.to_lowercase().strip_prefix("content-length:") {
            size = len.trim().parse::<usize>().unwrap()
        }
    }
    let mut body = vec![0; size];
    req.read_exact(&mut body).unwrap();
    let parsed = strict_json_parse(std::str::from_utf8(&body).unwrap()).unwrap();
    assert_eq!(parsed.get("stream").and_then(J::as_bool), Some(true));
    assert_eq!(parsed.get("max_tokens").and_then(J::as_i64), Some(256));
    assert_eq!(
        parsed.get("image_rgb").unwrap().as_str().unwrap(),
        "ff".repeat(110592)
    );
    let start = "The preliminary local results are available. ".repeat(6);
    let frame = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{start}\"}}}}]}}\n\n");
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nX-Augur-Image: processed\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{frame}"
    )
    .unwrap();
    let early = rx.recv_timeout(Duration::from_secs(3));
    stream
        .write_all(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Finished.\"}}]}\n\ndata: [DONE]\n\n",
        )
        .unwrap();
    drop(stream);
    assert!(child.wait().unwrap().success());
    let lines = reader.join().unwrap();
    assert!(early.is_ok_and(|s| s.contains("preliminary")), "{lines:?}");
    assert!(lines.last().unwrap().contains("Finished."));
}

#[test]
fn canvas_validity() {
    let full = r#"{"id":"wall","kind":"occluder","pose":[0,0],"velocity":[0,0],"bounding_box":{"min":[-6,-6],"max":[6,6]}}"#;
    let marker = r#"{"id":"agent","kind":"agent","pose":[0,0],"velocity":[0,0]}"#;
    for entities in [
        String::new(),
        full.to_string(),
        format!("{},{}", full.replace("occluder", "point"), marker),
    ] {
        let scene = frame(&format!(
            r#"{{"scene_id":"test","dimensions":2,"entities":[{entities}]}}"#
        ));
        assert_eq!(scene.checks.get("canvas_ok"), Some(&J::Bool(false)));
        assert_eq!(
            scene.snapshot.get("spatial_error").unwrap().as_f64(),
            Some(1.)
        );
    }
    let scene = frame(&format!(
        r#"{{"scene_id":"test","dimensions":2,"entities":[{marker}]}}"#
    ));
    assert_eq!(scene.checks.get("canvas_ok"), Some(&J::Bool(true)));
    assert_eq!(scene.pixels.unwrap()[31 * 64 + 31], 180);
}

#[test]
fn complete_workspace_context() {
    let expected = format!("Spatial checks {}", frame(SCENE).checks.to_json_string());
    let scene = SCENE.replace('\n', "");
    for agent in [false, true] {
        let lab = Lab::new(if agent { "agent" } else { "direct" });
        let (mut cmd, socket) = lab.unix();
        if !agent {
            cmd = Command::new(env!("CARGO_BIN_EXE_augur"));
            cmd.env_clear()
                .env("HOME", &lab.0)
                .env("AUG_READONLY_GATE", "1")
                .args(["worker", "--inference-socket"])
                .arg(lab.0.join("s"))
                .stdin(Stdio::piped())
                .stdout(Stdio::piped());
        }
        for size in [3400, 3800, 5200, 6000] {
            let mut child = cmd.spawn().unwrap();
            let prompt = "é".repeat(size);
            writeln!(child.stdin.take().unwrap(),r#"{{"id":1,"method":"turn/run","params":{{"prompt":"{prompt}","workspace":{scene}}}}}"#).unwrap();
            socket.set_nonblocking(true).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
            let mut conn = loop {
                match socket.accept() {
                    Ok((c, _)) => break c,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            child.try_wait().unwrap().is_none(),
                            "worker exited before inference"
                        );
                        assert!(std::time::Instant::now() < deadline, "no request");
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(e) => panic!("{e}"),
                }
            };
            let mut line = String::new();
            BufReader::new(&conn).read_line(&mut line).unwrap();
            writeln!(conn, r#"{{"id":1,"ok":true,"reply":"Done."}}"#).unwrap();
            drop(conn);
            let out = child.wait_with_output().unwrap();
            let req = strict_json_parse(&line).unwrap();
            let wire = req.get("prompt").unwrap().as_str().unwrap();
            assert_eq!(wire.contains("minds_eye("), agent);
            assert!(
                wire.contains(&expected) && wire.contains("éé"),
                "agent={agent} size={size}"
            );
            assert!(String::from_utf8(out.stdout)
                .unwrap()
                .contains("augur.minds-eye/1"));
        }
    }
}

#[test]
fn durable_workspace_identity() {
    let lab = Lab::new("durable");
    let state = lab.0.join("state");
    fs::create_dir(&state).unwrap();
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();
    let (_, socket) = lab.unix();
    let original = r#"{"scene_id":"demo","dimensions":2,"entities":[{"id":"agent","kind":"agent","pose":[0,0],"velocity":[0,0]}]}"#;
    let reordered = r#"{"entities":[{"velocity":[0,0],"pose":[0,0],"kind":"agent","id":"agent"}],"dimensions":2,"scene_id":"demo"}"#;
    let moved = original.replace("\"pose\":[0,0]", "\"pose\":[3,0]");
    assert_eq!(frame(original).checks, frame(&moved).checks);
    assert_ne!(frame(original).snapshot, frame(&moved).snapshot);
    let digest = augur::security::Sha256::digest_hex(
        strict_json_parse(original)
            .unwrap()
            .to_json_string()
            .as_bytes(),
    );
    let records = || {
        ["worker_turns.jsonl", "turns.jsonl", "episodes.jsonl"]
            .map(|file| fs::read_to_string(state.join(file)).unwrap())
    };
    // Each run starts a fresh worker. Only the first may call the local model.
    let run = |scene: &str, first: bool| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_augur"))
            .env_clear()
            .env("HOME", &lab.0)
            .env("AUG_READONLY_GATE", "0")
            .args(["worker", "--state-dir"])
            .arg(&state)
            .arg("--inference-socket")
            .arg(lab.0.join("s"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(),r#"{{"id":1,"method":"turn/run","params":{{"threadId":"demo","turnId":"case","prompt":"Inspect.","persist":true,"workspace":{scene}}}}}"#).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut calls = 0;
        socket.set_nonblocking(true).unwrap();
        while child.try_wait().unwrap().is_none() {
            if let Ok((mut conn, _)) = socket.accept() {
                calls += 1;
                let mut wire = String::new();
                BufReader::new(&conn).read_line(&mut wire).unwrap();
                assert!(wire.contains("Spatial checks ") && !wire.contains(&digest));
                writeln!(conn, r#"{{"id":1,"ok":true,"reply":"Done."}}"#).unwrap();
            }
            assert!(std::time::Instant::now() < deadline, "worker stalled");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let out = child.wait_with_output().unwrap();
        assert_eq!(calls, usize::from(first));
        assert!(out.status.success());
        strict_json_parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap()
    };
    let initial = run(original, true);
    let saved = records();
    assert!(saved.iter().all(|body| body.lines().count() == 1));
    let expected = initial.get("result").unwrap();
    assert_eq!(
        expected.get("workspace").unwrap().to_json_string(),
        frame(original).snapshot.to_json_string()
    );
    for scene in [original, reordered] {
        let retry = run(scene, false);
        let result = retry.get("result").unwrap();
        assert_eq!(
            result.get("backend_used").unwrap().as_str(),
            Some("durable-idempotent-cache")
        );
        assert_eq!(result.get("workspace"), expected.get("workspace"));
        assert_eq!(result.get("reply"), expected.get("reply"));
    }
    let conflict = run(&moved, false);
    assert_eq!(
        conflict
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(J::as_i64),
        Some(-32065)
    );
    assert!(conflict.get("result").is_none());
    assert_eq!(records(), saved);
    for body in saved {
        let row = strict_json_parse(&body).unwrap();
        assert_eq!(
            row.get("workspace_sha256").and_then(J::as_str),
            Some(digest.as_str())
        );
        for field in ["user_prompt", "text"] {
            assert!(!row
                .get(field)
                .and_then(J::as_str)
                .unwrap_or_default()
                .contains(&digest));
        }
    }
}

#[test]
fn resident_canvas() {
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};
    let lab = Lab::new("rc");
    let (_, socket) = lab.unix();
    let state = lab.0.join("d");
    let workspace = lab.0.join("box");
    fs::create_dir(&workspace).unwrap();
    let control = state.join("daemon.sock");
    struct Resident(std::process::Child);
    impl Drop for Resident {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut daemon = Resident(
        Command::new(env!("CARGO_BIN_EXE_augur"))
            .env_clear()
            .env("HOME", &lab.0)
            .env("AUG_READONLY_GATE", "0")
            .env("AUG_MESSAGEBUS_STATE_DIR", lab.0.join("board"))
            .args(["daemon", "start", "--tick-ms", "75", "--state-dir"])
            .arg(&state)
            .arg("--inference-socket")
            .arg(lab.0.join("s"))
            .arg("--sandbox-dir")
            .arg(workspace)
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(8);
    let wait = || {
        assert!(Instant::now() < deadline, "resident timeout");
        std::thread::sleep(Duration::from_millis(5));
    };
    while !state.join("daemon_state.json").exists() {
        wait();
    }
    let scene = SCENE.replace('\n', "");
    let moved = scene.replace("\"pose\":[0,0]", "\"pose\":[3,0]");
    let active = || {
        strict_json_parse(&fs::read_to_string(state.join("active_state.json")).unwrap()).unwrap()
    };
    socket.set_nonblocking(true).unwrap();
    let model = || loop {
        if let Ok((conn, _)) = socket.accept() {
            conn.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut line = String::new();
            BufReader::new(&conn).read_line(&mut line).unwrap();
            return (conn, line);
        }
        wait();
    };
    for (n, input) in [&scene, &moved].into_iter().enumerate() {
        let mut rpc = UnixStream::connect(&control).unwrap();
        rpc.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let extra = if n == 0 {
            format!(",\"workspace\":{input}")
        } else {
            String::new()
        };
        writeln!(rpc,r#"{{"jsonrpc":"2.0","id":9,"method":"turn/run","params":{{"threadId":"lab","turnId":"case{n}","prompt":"Check geometry"{extra}}}}}"#).unwrap();
        let (mut conn, line) = model();
        assert!(line.contains("minds_eye("));
        if n == 1 {
            let call = format!(r#"<tool_call>{{"tool":"minds_eye","args":{input}}}</tool_call>"#);
            writeln!(
                conn,
                r#"{{"id":1,"ok":true,"reply":{}}}"#,
                J::Str(call).to_json_string()
            )
            .unwrap();
            drop(conn);
            let (second, line) = model();
            assert!(line.contains("spatial checks"), "{line}");
            conn = second;
        } else {
            assert!(line.contains("Spatial checks"));
        }
        writeln!(conn, r#"{{"id":1,"ok":true,"reply":"Done."}}"#).unwrap();
        drop(conn);
        assert!(BufReader::new(rpc)
            .lines()
            .any(|line| strict_json_parse(&line.unwrap())
                .unwrap()
                .get("result")
                .is_some()));
        let expected = frame(input).snapshot;
        let hash = expected
            .get("canvas_buffer")
            .unwrap()
            .get("sha256")
            .unwrap();
        let first = active();
        let cycle = first.get("cycle").unwrap().as_i64().unwrap();
        assert_eq!(
            first.get("payload").unwrap().get("canvas_sha256"),
            Some(hash)
        );
        while active().get("cycle").unwrap().as_i64().unwrap() <= cycle {
            wait();
        }
        assert_eq!(
            active().get("payload").unwrap().get("canvas_sha256"),
            Some(hash)
        );
    }
    writeln!(UnixStream::connect(control).unwrap(), "STOP").unwrap();
    while daemon.0.try_wait().unwrap().is_none() {
        wait();
    }
    assert!(daemon.0.wait().unwrap().success());
}
