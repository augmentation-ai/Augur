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
        fs::PermissionsExt,
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    time::Duration,
};

struct Lab(PathBuf);
impl Lab {
    fn new() -> Self {
        // This test binary has its own process and all state lives under Lab.
        static SETUP: std::sync::Once = std::sync::Once::new();
        SETUP.call_once(|| std::env::set_var("AUG_READONLY_GATE", "0"));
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
    fn turn(&self, prompt: &str, replies: &[&str], limit: usize) -> (Vec<J>, Vec<String>) {
        self.run(prompt, replies, limit, true)
    }
    fn run(
        &self,
        prompt: &str,
        replies: &[&str],
        limit: usize,
        persist: bool,
    ) -> (Vec<J>, Vec<String>) {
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
            let req = r#"{"method":"turn/run","id":9,"params":{"threadId":"lab","persist":PERSIST,"prompt":PROMPT}}"#
                .replace("PERSIST",&persist.to_string()).replace("PROMPT", &J::Str(prompt.into()).to_json_string());
            let events = worker.handle_rpc_line(&req);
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
const PLAN: &str = r#"{"tool":"task_plan","args":{"goal":"Verify tool capabilities and environment stability.","steps":[{"id":"1","title":"Environment Diagnostic Script","status":"in_progress"}],"auto_continue":true}}"#;
const DONE: &str = "The diagnostic script is ready. I still need to check the results.";
const WRITE: &str = r#"{"tool":"sandbox_write","args":{"path":"resumed.txt","content":"checked"}}"#;

impl Lab {
    fn plan(&self) -> Vec<u8> {
        fs::read(self.0.join("state/tasks/lab.json")).unwrap()
    }
    fn saved() -> Self {
        let lab = Self::new();
        let (events, _) = lab.turn("Start diagnostics", &[PLAN], 1);
        assert_eq!(field(result(&events), "stop_reason"), "step_limit");
        assert!(String::from_utf8(lab.plan())
            .unwrap()
            .contains("step_limit"));
        lab
    }
}
fn field<'a>(r: &'a J, k: &str) -> &'a str {
    r.get(k).and_then(J::as_str).unwrap()
}

fn direct(question: &str, tail: &[&str]) {
    let lab = Lab::saved();
    let before = lab.plan();
    let mut replies = vec![DONE];
    replies.extend_from_slice(tail);
    let (events, p) = lab.turn(question, &replies, 24);
    let r = result(&events);
    eprintln!(
        "CHECK_IN {question} requests={} reason={} reply={}",
        p.len(),
        field(r, "stop_reason"),
        field(r, "reply")
    );
    assert_eq!(p.len(), 1);
    assert_eq!(field(r, "stop_reason"), "completed");
    assert_eq!(r.get("agent_steps"), Some(&J::Int(1)));
    assert_eq!(r.get("ready_for_continuation"), Some(&J::Bool(true)));
    assert_eq!(r.get("persisted"), Some(&J::Bool(true)));
    assert_eq!(field(r, "reply"), DONE);
    assert_eq!(lab.plan(), before);
    assert!(p[0].contains("Environment Diagnostic Script"));
    assert!(p[0].contains("Answer the user directly"));
    assert!(p[0].contains("Do not resume or edit it."));
    assert!(p[0].chars().count() <= augur::MAX_STARTUP_PROMPT_CHARS);
    assert!(!p[0].contains("Execute the next step"));
    assert!(!p[0].contains("[CONTINUE]"));
    assert!(events.iter().any(|e| e
        .get("params")
        .and_then(|v| v.get("delta"))
        .and_then(J::as_str)
        == Some(DONE)));
    assert!(!events.iter().any(|e| e
        .get("params")
        .and_then(|v| v.get("status"))
        .and_then(J::as_str)
        == Some("continuing")));
}

#[test]
fn screenshot_a() {
    direct(
        "How yah making out in there bud?",
        &[PLAN, "I will work.", PLAN, PLAN],
    );
}
#[test]
fn screenshot_b() {
    direct("What else yah doing?", &["Soon.", "Later."]);
}

#[test]
fn conversational() {
    for question in [
        "How's it going",
        "How are things going today",
        "What are you doing",
        "how yah making out bud",
        "What else yah doing",
        "STATUS update",
        "where are we",
        "How are things",
        "how’s the work coming along",
        "Hey, what's up?",
        "What are you working on",
        "Any progress",
        "What's your status",
        "How do you feel?",
        "Do you have news?",
        "Did the last run finish?",
        "What time is it?  ",
    ] {
        direct(question, &["Soon.", "Later."]);
    }
}

#[test]
fn resume() {
    let lab = Lab::saved();
    let before = lab.plan();
    let (e, p) = lab.turn("How are you?", &[DONE], 1);
    assert_eq!(p.len(), 1);
    assert_eq!(field(result(&e), "reply"), DONE);
    assert_eq!(lab.plan(), before);
    let done = PLAN.replace("in_progress", "done");
    let (e, p) = lab.turn(
        "Keep working on it",
        &["Starting now.", WRITE, &done, "I ran the checks."],
        8,
    );
    assert_eq!(p.len(), 4);
    assert!(p[0].contains("Environment Diagnostic Script"));
    assert!(p[1].contains("[CONTINUE]"));
    assert_eq!(field(result(&e), "reply"), "I ran the checks.");
    assert_eq!(
        result(&e).get("ready_for_continuation"),
        Some(&J::Bool(false))
    );
    assert_eq!(
        fs::read_to_string(lab.0.join("box/resumed.txt")).unwrap(),
        "checked"
    );
}

#[test]
fn action_voice() {
    for request in [
        "Keep working",
        "Continue",
        "Finish",
        "Run",
        "Do it",
        "Continue?",
        "How are you? Continue working.",
        "Any progress, please finish this?",
        "Do?",
        "Finish?",
        "Run it?",
        "Keep working?",
        "Please run the checks?",
        "Can you finish it?",
        "Could you please keep working?",
        "Do it now?",
        "Run the test and tell me how it's going?",
        "Hey Augur, please resume?",
    ] {
        let lab = Lab::saved();
        let (e, p) = lab.turn(request, &["I will work.", "Soon.", DONE], 8);
        let r = result(&e);
        assert_eq!(p.len(), 3, "{request}");
        assert!(p[1].contains("[CONTINUE]") && p[2].contains("[CONTINUE]"));
        assert_eq!(field(r, "stop_reason"), "nudge_limit");
        assert_eq!(r.get("ready_for_continuation"), Some(&J::Bool(true)));
        assert_eq!(field(r, "reply"), DONE);
        assert_eq!(
            field(
                strict_json_parse(&String::from_utf8(lab.plan()).unwrap())
                    .unwrap()
                    .get("checkpoint")
                    .unwrap(),
                "status"
            ),
            "nudge_limit"
        );
    }
}
#[test]
fn fresh_plan_and_tool_progress() {
    for (lab, tool) in [
        (Lab::new(), PLAN),
        (Lab::saved(), PLAN),
        (Lab::saved(), WRITE),
    ] {
        let (e, p) = lab.turn("How is it going?", &[tool, "Working.", "Soon.", DONE], 8);
        assert_eq!(p.len(), 4);
        assert!(p[2].contains("[CONTINUE]"));
        assert!(p[2].contains("Execute the next step"));
        assert_eq!(field(result(&e), "stop_reason"), "nudge_limit");
        assert_eq!(field(result(&e), "reply"), DONE);
    }
}

#[test]
fn voice_guard() {
    let lab = Lab::saved();
    let token = format!("{}{}", concat!("gh", "p_"), "X".repeat(36));
    let msg = format!("I'm locked in. The script is ready and the local token was {token}.");
    for request in ["Continue", "Any news?"] {
        let (e, _) = lab.run(request, &[&msg, &msg, &msg], 8, false);
        let r = result(&e);
        assert!(field(r, "reply").contains("The script is ready"));
        assert!(field(r, "reply").contains("[REDACTED_SECRET]"));
        assert!(!field(r, "reply").contains("locked in"));
        assert!(!e
            .iter()
            .any(|event| event.to_json_string().contains(&token)));
    }
}

#[test]
fn fallback() {
    for bad in [
        "...",
        "Later.",
        "I am Gemma.",
        "{}",
        r#"{"name":"sandbox_write", "arguments":{}}"#,
        r#"A tool payload {"tool":"sandbox_write","args":{}}"#,
        r#"A tool payload {"tool_call":{}}"#,
        "~~~json\nextra data\n~~~",
        "I'm locked in.",
    ] {
        let (e, p) = Lab::saved().turn("Continue", &["I'll work.", "Soon.", bad], 8);
        assert_eq!(p.len(), 3);
        let r = result(&e);
        assert_eq!(field(r, "stop_reason"), "nudge_limit");
        assert!(
            field(r, "reply").starts_with("Progress after 3 steps (nudge_limit)"),
            "fallback assertion failed for {bad}"
        );
    }
    let (e, p) = Lab::saved().turn("How's it going?", &["...", DONE], 8);
    assert_eq!(p.len(), 2);
    assert_eq!(field(result(&e), "reply"), DONE);
    let (e, p) = Lab::saved().turn("Continue", &["Working.", DONE], 2);
    assert_eq!(p.len(), 2);
    assert_eq!(field(result(&e), "stop_reason"), "step_limit");
    assert!(field(result(&e), "reply").contains("step_limit"));
}
