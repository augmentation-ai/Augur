// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Regression tests for augur-taskplan-ergonomics-01-20261219.

use augur::sandbox::execute_allowlisted_tool;
use augur::sandbox::parse_agent_tool_call;
use augur::security::{is_readonly_gated, strict_json_parse, JsonValue as J};
use augur::worker::{WorkerConfig, WorkerServer};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::time::Duration;

struct Lab(PathBuf);

impl Lab {
    fn new(tag: &str) -> Self {
        let mut b = [0u8; 6];
        use std::io::Read as _;
        fs::File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut b)
            .unwrap();
        let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let path = std::env::temp_dir().join(format!("tp-{tag}-{hex}"));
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
                        c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                        let mut line = String::new();
                        BufReader::new(&c).read_line(&mut line).unwrap();
                        let p_txt = strict_json_parse(&line)
                            .unwrap()
                            .get("prompt")
                            .unwrap()
                            .as_str()
                            .unwrap()
                            .to_owned();
                        prompts.push(p_txt);
                        let reply = replies
                            .get(prompts.len() - 1)
                            .copied()
                            .unwrap_or("Unexpected extra step.");
                        writeln!(
                            c,
                            "{{\"id\":1,\"ok\":true,\"reply\":{},\"tokens_generated\":4}}",
                            J::Str(reply.into()).to_json_string()
                        )
                        .unwrap();
                    } else {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                prompts
            });
            let req = r#"{"method":"turn/run","id":9,"params":{"threadId":"tp","persist":true,"prompt":PROMPT}}"#
                .replace("PROMPT", &J::Str(prompt.into()).to_json_string());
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
        .expect("must return clean result")
}

#[test]
fn task_plan_ergonomic_normalization_and_canonical_storage() {
    let lab = Lab::new("norm");
    let raw = r#"<tool_call>{"tool":"task_plan","args":{"goal":"Build Rust calculator","steps":["Create src/lib.rs",{"id":2,"title":"Implement ops","status":"active","description":"add/sub/mul/div","notes":"keep safe"},{"id":"3","title":"Verify tests","status":" Completed "}],"notes":"calc plan"}}</tool_call>"#;
    let call = parse_agent_tool_call(raw).unwrap().unwrap();
    if is_readonly_gated() {
        let err = execute_allowlisted_tool(&call, Some(&lab.0.join("box")), Some(&lab.0.join("state")), None, "tp").unwrap_err();
        assert_eq!(err.exit_code, 64);
        return;
    }
    let res = execute_allowlisted_tool(
        &call,
        Some(&lab.0.join("box")),
        Some(&lab.0.join("state")),
        None,
        "tp",
    )
    .expect("ergonomic task_plan should normalize and save");
    assert!(res.ok);

    let plan_path = lab.0.join("state/tasks/tp.json");
    let meta = fs::symlink_metadata(&plan_path).unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    let saved = strict_json_parse(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    let steps = saved.get("steps").and_then(J::as_array).unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[0].get("id").and_then(J::as_str), Some("1"));
    assert_eq!(steps[0].get("status").and_then(J::as_str), Some("pending"));
    assert_eq!(steps[1].get("id").and_then(J::as_str), Some("2"));
    assert_eq!(steps[1].get("status").and_then(J::as_str), Some("in_progress"));
    assert!(steps[1].get("description").is_none(), "extra description must be stripped");
    assert!(steps[1].get("notes").is_none(), "step notes must be stripped");
    assert_eq!(steps[2].get("id").and_then(J::as_str), Some("3"));
    assert_eq!(steps[2].get("status").and_then(J::as_str), Some("done"));
}

#[test]
fn task_plan_status_synonyms_and_actionable_errors() {
    for (synonym, canonical) in [
        ("todo", "pending"),
        ("open", "pending"),
        ("not_started", "pending"),
        ("queued", "pending"),
        ("active", "in_progress"),
        ("working", "in_progress"),
        ("running", "in_progress"),
        ("started", "in_progress"),
        ("complete", "done"),
        ("completed", "done"),
        ("finished", "done"),
        ("passed", "done"),
        ("failed", "blocked"),
        ("stuck", "blocked"),
    ] {
        let raw = format!(
            r#"{{"tool":"task_plan","args":{{"goal":"Test","steps":[{{"id":1,"title":"Step","status":"{synonym}"}}]}}}}"#
        );
        let parsed = parse_agent_tool_call(&raw);
        assert!(parsed.is_ok(), "synonym {synonym} -> {canonical} failed: {parsed:?}");
    }

    // Specific field errors
    let bad_status = r#"{"tool":"task_plan","args":{"goal":"Test","steps":[{"id":"1","title":"Step","status":"foo"}]}}"#;
    let err = parse_agent_tool_call(bad_status).unwrap_err();
    assert_eq!(err.code, "tool_input");
    assert!(
        err.detail.contains("steps[0].status") && err.detail.contains("foo") && err.detail.contains("pending|in_progress|done|blocked"),
        "unexpected error detail: {}",
        err.detail
    );

    let dup_mixed = r#"{"tool":"task_plan","args":{"goal":"Test","steps":["First",{"id":1,"title":"Second","status":"pending"}]}}"#;
    let err = parse_agent_tool_call(dup_mixed).unwrap_err();
    assert!(err.detail.contains("duplicate step id '1'"), "{}", err.detail);

    let neg_id = r#"{"tool":"task_plan","args":{"goal":"Test","steps":[{"id":-1,"title":"Step","status":"pending"}]}}"#;
    let err = parse_agent_tool_call(neg_id).unwrap_err();
    assert!(err.detail.contains("steps[0].id"), "{}", err.detail);

    let bool_id = r#"{"tool":"task_plan","args":{"goal":"Test","steps":[{"id":true,"title":"Step","status":"pending"}]}}"#;
    let err = parse_agent_tool_call(bool_id).unwrap_err();
    assert!(err.detail.contains("steps[0].id"), "{}", err.detail);

    let too_many_steps: Vec<String> = (1..=33).map(|i| format!(r#""step {i}""#)).collect();
    let raw_33 = format!(
        r#"{{"tool":"task_plan","args":{{"goal":"Too many","steps":[{}]}}}}"#,
        too_many_steps.join(",")
    );
    let err = parse_agent_tool_call(&raw_33).unwrap_err();
    assert!(err.detail.contains("1..=32"), "{}", err.detail);
}

#[test]
fn worker_reports_specific_tool_error_and_allows_self_correction() {
    if is_readonly_gated() {
        return;
    }
    let lab = Lab::new("selfcorr");
    let bad_plan = r#"{"tool":"task_plan","args":{"goal":"Calc","steps":[{"id":"1","title":"Create","status":"bogus"}]}}"#;
    let good_plan = r#"{"tool":"task_plan","args":{"goal":"Calc","steps":["Create calc.txt"]}}"#;
    let write = r#"{"tool":"sandbox_write","args":{"path":"calc.txt","content":"4"}}"#;
    let finish_plan = r#"{"tool":"task_plan","args":{"goal":"Calc","steps":[{"id":1,"title":"Create calc.txt","status":"finished"}]}}"#;
    let done = "Created calc.txt cleanly.";
    let (events, prompts) = lab.turn(
        "Code calculator",
        &[bad_plan, good_plan, write, finish_plan, done],
        8,
    );
    assert_eq!(prompts.len(), 5, "{events:?}");
    assert!(
        prompts[1].contains("steps[0].status 'bogus' invalid"),
        "model prompt missing specific error: {}",
        prompts[1]
    );
    let joined_events: String = events.iter().map(|e| e.to_json_string()).collect();
    assert!(
        joined_events.contains("steps[0].status") && joined_events.contains("bogus"),
        "stream events missing specific error reason: {joined_events}"
    );
    assert_eq!(result(&events).get("stop_reason").and_then(J::as_str), Some("completed"));
}

#[test]
fn worker_tool_error_limit_includes_specific_reason_and_file_not_found_detail() {
    if is_readonly_gated() {
        return;
    }
    let lab = Lab::new("errlimit");
    let bad_plan = r#"{"tool":"task_plan","args":{"goal":"Calc","steps":[{"id":"1","title":"Create","status":"bogus"}]}}"#;
    let (events, prompts) = lab.turn("Code calculator", &[bad_plan, bad_plan, bad_plan], 8);
    assert_eq!(prompts.len(), 3);
    let res = result(&events);
    assert_eq!(res.get("stop_reason").and_then(J::as_str), Some("tool_error_limit"));
    let reply = res.get("reply").and_then(J::as_str).unwrap();
    assert!(
        reply.contains("Last tool error:") && reply.contains("steps[0].status"),
        "tool_error_limit fallback missing specific error: {reply}"
    );

    // sandbox_file_not_found should also surface its concise detail in tool.result error instead of opaque string
    let lab2 = Lab::new("fnf");
    let missing_read = r#"{"tool":"sandbox_read","args":{"path":"missing_calc.rs"}}"#;
    let (ev2, _) = lab2.turn("Read missing", &[missing_read, missing_read, missing_read], 8);
    let joined2: String = ev2.iter().map(|e| e.to_json_string()).collect();
    assert!(
        !joined2.contains("Tool execution refused or failed"),
        "must not emit opaque error for sandbox_file_not_found: {joined2}"
    );
    let r2 = result(&ev2);
    assert_eq!(r2.get("stop_reason").and_then(J::as_str), Some("tool_error_limit"));
    assert!(r2.get("reply").and_then(J::as_str).unwrap().contains("Last tool error:"));
}

#[test]
fn worker_tool_error_limit_with_new_and_resumed_plans_includes_last_error() {
    if is_readonly_gated() {
        return;
    }
    let start = r#"{"tool":"task_plan","args":{"goal":"Calculator","steps":["Write tests"]}}"#;
    let bad = r#"{"tool":"task_plan","args":{"goal":"Calculator","steps":[{"id":1,"title":"Write tests","status":"almost"}]}}"#;

    // 1. Plan created earlier in the same turn, then three consecutive invalid updates.
    let (ev_new, prompts_new) = Lab::new("planlim_new").turn(
        "Implement a calculator",
        &[start, bad, bad, bad],
        8,
    );
    assert_eq!(prompts_new.len(), 4);
    let res_new = result(&ev_new);
    assert_eq!(res_new.get("stop_reason").and_then(J::as_str), Some("tool_error_limit"));
    let reply_new = res_new.get("reply").and_then(J::as_str).unwrap();
    assert!(
        reply_new.contains("Calculator")
            && reply_new.contains("Last tool error:")
            && reply_new.contains("steps[0].status")
            && reply_new.contains("almost"),
        "newly saved plan limit missing summary or actionable error: {reply_new}"
    );

    // 2. Plan persisted in a previous turn, then resumed and hit three consecutive invalid updates.
    let lab_res = Lab::new("planlim_resumed");
    let call = parse_agent_tool_call(start).unwrap().unwrap();
    let saved = execute_allowlisted_tool(
        &call,
        Some(&lab_res.0.join("box")),
        Some(&lab_res.0.join("state")),
        None,
        "tp",
    )
    .unwrap();
    assert!(saved.ok);
    let (ev_res, prompts_res) = lab_res.turn("Continue the calculator task", &[bad, bad, bad], 8);
    assert_eq!(prompts_res.len(), 3);
    let res_res = result(&ev_res);
    assert_eq!(res_res.get("stop_reason").and_then(J::as_str), Some("tool_error_limit"));
    let reply_res = res_res.get("reply").and_then(J::as_str).unwrap();
    assert!(
        reply_res.contains("Calculator")
            && reply_res.contains("Last tool error:")
            && reply_res.contains("steps[0].status")
            && reply_res.contains("almost"),
        "resumed plan limit missing summary or actionable error: {reply_res}"
    );
}
