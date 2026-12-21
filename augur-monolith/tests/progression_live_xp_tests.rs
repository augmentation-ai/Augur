// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Integration & RED->GREEN tests for augur-progression-live-xp-01-20261220.

use augur::daemon::progression::{
    domain_min_xp, format_utc_rfc3339, level_min_xp, progress_card, record_event,
    record_verified_work_xp, verify_ledger, KNOWN_CHECKPOINTS, LEDGER_FILENAME, Object, SNAPSHOT,
};
use augur::live_spine::prepare_live_state_agent_context;
use augur::security::{strict_json_parse, JsonValue as J};
use augur::worker::{WorkerConfig, WorkerServer};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Lab(PathBuf);

impl Lab {
    fn new(tag: &str) -> Self {
        let mut b = [0u8; 6];
        fs::File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut b)
            .unwrap();
        let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let path = std::env::temp_dir().join(format!("pxp-{tag}-{hex}"));
        fs::create_dir(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        fs::create_dir(path.join("box")).unwrap();
        fs::create_dir(path.join("state")).unwrap();
        fs::set_permissions(path.join("state"), fs::Permissions::from_mode(0o700)).unwrap();
        Self(path)
    }

    fn init_daemon_state(&self) {
        let out = Command::new(env!("CARGO_BIN_EXE_augur"))
            .env_clear()
            .env("AUG_READONLY_GATE", "0")
            .env("HOME", &self.0)
            .env("AUGUR_STARTUP_LLM_URL", "http://127.0.0.1:18440")
            .args([
                "daemon",
                "start",
                "--tick-ms",
                "25",
                "--max-ticks",
                "1",
                "--state-dir",
            ])
            .arg(self.0.join("state"))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "daemon init failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn listener(&self) -> UnixListener {
        let p = self.0.join("m.sock");
        let _ = fs::remove_file(&p);
        let l = UnixListener::bind(&p).unwrap();
        fs::set_permissions(p, fs::Permissions::from_mode(0o600)).unwrap();
        l.set_nonblocking(true).unwrap();
        l
    }

    fn read_card(&self) -> J {
        strict_json_parse(&fs::read_to_string(self.0.join("state").join(SNAPSHOT)).unwrap())
            .unwrap()
    }

    fn turn(
        &self,
        prompt: &str,
        replies: &[&str],
        docset: Option<&Path>,
        persist: bool,
    ) -> (Vec<J>, Vec<String>) {
        let l = self.listener();
        let worker = WorkerServer::new(WorkerConfig {
            state_dir: Some(self.0.join("state")),
            sandbox_dir: Some(self.0.join("box")),
            inference_socket: Some(self.0.join("m.sock")),
            max_steps: Some(8),
            stream_events: true,
            ..Default::default()
        })
        .unwrap();
        let docset_field = docset.map_or_else(String::new, |p| {
            format!(",\"docsetPath\":{}", J::Str(p.to_string_lossy().into_owned()).to_json_string())
        });
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut prompts = Vec::new();
                while !stop.load(Ordering::Acquire) {
                    if let Ok((mut c, _)) = l.accept() {
                        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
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
                            .unwrap_or("Done.");
                        writeln!(
                            c,
                            "{{\"id\":1,\"ok\":true,\"reply\":{},\"tokens_generated\":8}}",
                            J::Str(reply.into()).to_json_string()
                        )
                        .unwrap();
                    } else {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                prompts
            });
            let req = format!(
                "{{\"method\":\"turn/run\",\"id\":1,\"params\":{{\"threadId\":\"xp-live\",\"persist\":{persist},\"prompt\":{}{docset_field}}}}}",
                J::Str(prompt.into()).to_json_string()
            );
            let events = worker
                .handle_rpc_line(&req)
                .into_iter()
                .map(|raw| strict_json_parse(&raw).unwrap())
                .collect();
            stop.store(true, Ordering::Release);
            let prompts = server.join().unwrap();
            (events, prompts)
        })
    }
}

impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn isolated(name: &str, gate: &str, extra_env: &[(&str, &str)]) -> bool {
    if std::env::var("AUGUR_TEST_CHILD").as_deref() == Ok(name) {
        return false;
    }
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name])
        .env("AUGUR_TEST_CHILD", name)
        .env("AUG_READONLY_GATE", gate);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    assert!(cmd.status().unwrap().success());
    true
}

fn num(j: &J, k: &str) -> i64 {
    j.get(k).unwrap().as_i64().unwrap()
}

fn mock_search_bridge() -> (u16, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let handle = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !stop_bg.load(Ordering::Acquire) && Instant::now() < deadline {
            match listener.accept() {
                Ok((mut sock, _)) => {
                    sock.set_read_timeout(Some(Duration::from_secs(3))).ok();
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                    let payload = if body.contains("empty-sentinel") {
                        if body.contains("en.wikipedia.org") {
                            r#"{"ok":true,"record":{"text":"[\"empty-sentinel\",[],[],[]]"}}"#
                        } else if body.contains("export.arxiv.org") {
                            r#"{"ok":true,"record":{"text":"<feed></feed>"}}"#
                        } else {
                            r#"{"ok":true,"record":{"text":"<html><body></body></html>"}}"#
                        }
                    } else if body.contains("en.wikipedia.org") {
                        r#"{"ok":true,"record":{"text":"[\"rust testing guide\",[\"Rust Testing Guide\"],[\"Deterministic cargo test patterns\"],[\"https://en.wikipedia.org/wiki/Rust_testing\"]]"}}"#
                    } else if body.contains("export.arxiv.org") {
                        r#"{"ok":true,"record":{"text":"<feed><entry><title>Rust Testing Guide</title><summary>Deterministic cargo test patterns</summary><id>https://arxiv.org/abs/0000.00001</id></entry></feed>"}}"#
                    } else {
                        r#"{"ok":true,"record":{"text":"<html><body><a class=\"result__a\" href=\"https://example.org/rust\">Rust Testing Guide</a><a class=\"result__snippet\">Deterministic cargo test patterns</a></body></html>"}}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = sock.write_all(resp.as_bytes());
                }
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    });
    (port, stop, handle)
}

#[test]
fn sovereign_gate_unlocks_levels_1_to_49_and_caps_at_49_until_graduated() {
    if isolated(
        "sovereign_gate_unlocks_levels_1_to_49_and_caps_at_49_until_graduated",
        "0",
        &[],
    ) {
        return;
    }
    let lab = Lab::new("sov");
    let state = lab.0.join("state");
    let ev = "b".repeat(64);
    let ts = format_utc_rfc3339(1_797_742_742);

    // Without sovereign_baseline_no_borrowed_weights (passed[0] = false),
    // real skills + XP advance cleanly all the way up to Level 49.
    for i in 0..25 {
        let mut details = Object::new();
        details.insert("domain".into(), J::Str("coding_rust".into()));
        record_event(
            &state,
            "skill_graduated",
            &format!("skill-{i}"),
            &ev,
            "runtime:tool_receipt",
            &ts,
            details,
        )
        .unwrap();
    }
    // 25 skills = 2500 XP; level_min_xp(11) = 2160, level_min_xp(12) = 2580 -> Level 11.
    let mid = progress_card(&state).unwrap();
    assert_eq!(num(&mid, "level"), 11);
    assert_eq!(num(&mid, "total_xp"), 2500);
    assert_eq!(
        mid.get("sovereign_weights_graduated").and_then(J::as_bool),
        Some(false)
    );
    assert_eq!(
        mid.get("next_checkpoint").and_then(J::as_str),
        Some("awakened")
    );

    // Add enough verified skills to exceed Level 50 XP threshold without graduating sovereign weights.
    // Need >= level_min_xp(50) = 1750 + 400*40 + 5*40*41 = 25950 XP (2500 + 235*100 = 26000 XP).
    for i in 25..260 {
        let mut details = Object::new();
        details.insert("domain".into(), J::Str("coding_rust".into()));
        record_event(
            &state,
            "skill_graduated",
            &format!("skill-{i}"),
            &ev,
            "runtime:tool_receipt",
            &ts,
            details,
        )
        .unwrap();
    }
    let capped = progress_card(&state).unwrap();
    assert!(num(&capped, "total_xp") >= level_min_xp(50));
    assert_eq!(num(&capped, "level"), 49);
    assert_eq!(
        capped.get("sovereign_weights_graduated").and_then(J::as_bool),
        Some(false)
    );

    // Graduating sovereign_baseline_no_borrowed_weights unlocks Level 50+.
    assert_eq!(KNOWN_CHECKPOINTS[0], "sovereign_baseline_no_borrowed_weights");
    record_event(
        &state,
        "checkpoint_passed",
        KNOWN_CHECKPOINTS[0],
        &ev,
        "peer:sovereign_gate",
        &ts,
        Object::new(),
    )
    .unwrap();
    let unlocked = progress_card(&state).unwrap();
    assert_eq!(num(&unlocked, "level"), 50);
    assert_eq!(
        unlocked.get("sovereign_weights_graduated").and_then(J::as_bool),
        Some(true)
    );
}

#[test]
fn work_xp_helper_dedup_checkpoints_and_readonly_gate() {
    if isolated("work_xp_helper_dedup_checkpoints_and_readonly_gate", "0", &[]) {
        return;
    }
    let lab = Lab::new("hlp");
    let state = lab.0.join("state");

    // 1. Validation rejects unknown kind, unknown domain, empty dedup_key.
    assert!(record_verified_work_xp(&state, "bogus", "coding_rust", "k", "s").is_err());
    assert!(record_verified_work_xp(&state, "task_confirmed", "bogus", "k", "s").is_err());
    assert!(record_verified_work_xp(&state, "task_confirmed", "coding_rust", "   ", "s").is_err());

    // 2. First verified research work awards +25 XP + awakened (+50 XP) = 75 XP -> Level 1.
    let o1 = record_verified_work_xp(&state, "task_confirmed", "research", "q=rust", "first").unwrap();
    assert!(!o1.deduplicated);
    assert_eq!(o1.xp_awarded, 75);
    assert_eq!(o1.total_xp, 75);
    assert_eq!(o1.level, 1);
    assert_eq!(o1.checkpoints_recorded, vec!["awakened"]);

    // 3. Replaying same (kind, domain, dedup_key) even with different summary awards 0 extra XP.
    let o1_dup =
        record_verified_work_xp(&state, "task_confirmed", "research", "q=rust", "changed summary")
            .unwrap();
    assert!(o1_dup.deduplicated);
    assert_eq!(o1_dup.event_id, o1.event_id);
    assert_eq!(o1_dup.xp_awarded, 0);
    assert_eq!(o1_dup.total_xp, 75);
    assert_eq!(o1_dup.level, 1);
    assert!(o1_dup.checkpoints_recorded.is_empty());

    // 4. First verified coding_rust task awards +25 XP + sandbox_verified (+50 XP) = 150 XP -> Level 2.
    let o2 = record_verified_work_xp(
        &state,
        "task_confirmed",
        "coding_rust",
        "cargo test lib",
        "ok",
    )
    .unwrap();
    assert!(!o2.deduplicated);
    assert_eq!(o2.xp_awarded, 75);
    assert_eq!(o2.total_xp, 150);
    assert_eq!(o2.level, 2);
    assert_eq!(o2.checkpoints_recorded, vec!["sandbox_verified"]);

    // 5. First verified memory lesson awards +15 XP + two_plane_memory (+50 XP) = 215 XP -> Level 3.
    let o3 = record_verified_work_xp(&state, "lesson_applied", "memory", "mem=1", "lesson").unwrap();
    assert!(!o3.deduplicated);
    assert_eq!(o3.xp_awarded, 65);
    assert_eq!(o3.total_xp, 215);
    assert_eq!(o3.level, 3);
    assert_eq!(o3.checkpoints_recorded, vec!["two_plane_memory"]);

    assert!(verify_ledger(&state).unwrap().len() == 6);
    assert_eq!(
        num(
            lab.read_card()
                .get("domains")
                .unwrap()
                .get("memory")
                .unwrap(),
            "xp"
        ),
        65
    );
    assert_eq!(
        num(
            lab.read_card()
                .get("domains")
                .unwrap()
                .get("coding_rust")
                .unwrap(),
            "xp"
        ),
        25
    );
    assert!(domain_min_xp(1) == 25);

    // 6. RO gate refuses writes with rc=64 and creates zero files.
    let ro_out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "ro_gate_child_check"])
        .env("AUGUR_TEST_CHILD", "ro_gate_child_check")
        .env("AUG_READONLY_GATE", "1")
        .status()
        .unwrap();
    assert!(ro_out.success());
}

#[test]
fn ro_gate_child_check() {
    if std::env::var("AUGUR_TEST_CHILD").as_deref() != Ok("ro_gate_child_check") {
        return;
    }
    let lab = Lab::new("ro");
    let state = lab.0.join("state");
    let err = record_verified_work_xp(&state, "task_confirmed", "research", "k", "s").unwrap_err();
    assert_eq!(err.exit_code, 64);
    assert!(!state.join(LEDGER_FILENAME).exists());
    assert!(!state.join(SNAPSHOT).exists());
}

#[test]
fn worker_live_tool_xp_end_to_end_and_prompt_reflection() {
    let (port, stop_bridge, bridge_handle) = mock_search_bridge();
    let bridge_url = format!("http://127.0.0.1:{port}");
    if isolated(
        "worker_live_tool_xp_end_to_end_and_prompt_reflection",
        "0",
        &[("AUGUR_EGRESS_BRIDGE_URL", &bridge_url)],
    ) {
        stop_bridge.store(true, Ordering::Release);
        bridge_handle.join().unwrap();
        return;
    }

    let lab = Lab::new("e2e");
    lab.init_daemon_state();
    // Create a minimal isolated docset with verified=true for verified memory_search hits.
    let docset = lab.0.join("docset.jsonl");
    fs::write(
        &docset,
        "{\"id\":\"m1\",\"namespace\":\"notes\",\"verified\":true,\"text\":\"Augur verifies deterministic receipts for coding progress.\"}\n",
    )
    .unwrap();
    fs::set_permissions(&docset, fs::Permissions::from_mode(0o600)).unwrap();

    // Baseline check: Lv 0, 0 XP.
    let c0 = lab.read_card();
    assert_eq!((num(&c0, "level"), num(&c0, "total_xp"), num(&c0, "ledger_seq")), (0, 0, 0));

    // Seed failing, empty, and passing unittest suites inside the sandbox.
    fs::write(
        lab.0.join("box/test_fail.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_fail(self):\n        self.assertEqual(1, 2)\n",
    )
    .unwrap();
    fs::write(
        lab.0.join("box/test_empty.py"),
        "# comment only\n",
    )
    .unwrap();
    fs::write(
        lab.0.join("box/test_ok.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(2 + 2, 4)\n",
    )
    .unwrap();

    // Turn 1: failing sandbox_test + non-test version/empty invocations + empty web_search + pending-only task_plan -> STILL Lv 0, 0 XP.
    let (ev1, _) = lab.turn(
        "Try failing and empty tools.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_fail.py"]}}</tool_call>"#,
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["--version"]}}</tool_call>"#,
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-V"]}}</tool_call>"#,
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["test_empty.py"]}}</tool_call>"#,
            r#"<tool_call>{"tool":"web_search","args":{"query":"empty-sentinel"}}</tool_call>"#,
            r#"<tool_call>{"tool":"task_plan","args":{"goal":"Verify XP","steps":[{"id":"s1","title":"Check search","status":"pending"},{"id":"s2","title":"Run tests","status":"pending"}]}}</tool_call>"#,
            "Checked.",
        ],
        Some(&docset),
        true,
    );
    assert!(ev1.iter().any(|e| e.get("result").is_some()));
    let c1 = lab.read_card();
    assert_eq!((num(&c1, "level"), num(&c1, "total_xp"), num(&c1, "ledger_seq")), (0, 0, 0));

    // Turn 2: verified web_search (+25 research + +50 awakened = 75 XP -> Lv 1).
    let (ev2, _) = lab.turn(
        "Research rust testing.",
        &[
            r#"<tool_call>{"tool":"web_search","args":{"query":"rust testing guide"}}</tool_call>"#,
            "Found rust testing guide.",
        ],
        Some(&docset),
        true,
    );
    assert!(ev2.iter().any(|e| e.get("result").is_some()));
    let c2 = lab.read_card();
    assert_eq!((num(&c2, "level"), num(&c2, "total_xp")), (1, 75));

    // Turn 3: Re-run identical web_search with altered whitespace/case/max_results -> 0 extra XP.
    // Prompt sent to inference server MUST show "Level 1, 75 XP" and domain levels!
    let (_, prompts3) = lab.turn(
        "Repeat same search.",
        &[
            r#"<tool_call>{"tool":"web_search","args":{"query":"  Rust   Testing  Guide ","max_results":3}}</tool_call>"#,
            "Repeated.",
        ],
        Some(&docset),
        true,
    );
    assert!(
        prompts3[0].contains("Level 1, 75 XP [res:1 rsn:1]"),
        "prompt missing live Level 1 state: {}",
        &prompts3[0][..prompts3[0].len().min(600)]
    );
    let c3 = lab.read_card();
    assert_eq!((num(&c3, "level"), num(&c3, "total_xp")), (1, 75));

    // Turn 4: passing sandbox_test (+25 coding_rust + +50 sandbox_verified = 150 XP -> Lv 2),
    // then identical re-run in Turn 5 earns 0 extra XP.
    let (ev4, _) = lab.turn(
        "Run passing unit test.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_ok.py"]}}</tool_call>"#,
            "Tests passed.",
        ],
        Some(&docset),
        true,
    );
    assert!(ev4.iter().any(|e| e.get("result").is_some()));
    let c4 = lab.read_card();
    assert_eq!((num(&c4, "level"), num(&c4, "total_xp")), (2, 150));

    // Turn 5: Re-run same test via both python3 AND python alias -> 0 extra XP (XP-01).
    let (_, prompts5) = lab.turn(
        "Run same passing test again.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_ok.py"]}}</tool_call>"#,
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python","args":["-m","unittest","test_ok.py"]}}</tool_call>"#,
            "Passed again.",
        ],
        Some(&docset),
        true,
    );
    assert!(
        prompts5[0].contains("Level 2, 150 XP [code:1 sec:1 res:1 rsn:1]"),
        "prompt missing live Level 2 state: {}",
        &prompts5[0][..prompts5[0].len().min(600)]
    );
    let c5 = lab.read_card();
    assert_eq!((num(&c5, "level"), num(&c5, "total_xp")), (2, 150));

    // Turn 6: verified memory_search with 2 distinct queries returning the SAME verified record -> 1 lesson (+15 + 50 two_plane_memory = 215 XP -> Lv 3, XP-02),
    // then task_plan completing s1 (+25 reasoning = 240 XP), duplicate title s2 (+0, XP-03),
    // renumbered s9 same title (+0, XP-03), then distinct s2 "Run tests" (+25 reasoning = 265 XP, Lv 3).
    let (ev6, _) = lab.turn(
        "Recall verified memory and finish plan.",
        &[
            r#"<tool_call>{"tool":"memory_search","args":{"query":"deterministic receipts"}}</tool_call>"#,
            r#"<tool_call>{"tool":"memory_search","args":{"query":"coding progress"}}</tool_call>"#,
            r#"<tool_call>{"tool":"task_plan","args":{"goal":"Verify XP","steps":[{"id":"s1","title":"Check search","status":"done"},{"id":"s2","title":"Check search","status":"done"},{"id":"s3","title":"Run tests","status":"in_progress"}]}}</tool_call>"#,
            r#"<tool_call>{"tool":"task_plan","args":{"goal":"Verify XP","steps":[{"id":"s9","title":"Check search","status":"done"},{"id":"s3","title":"Run tests","status":"done"}]}}</tool_call>"#,
            "All verified.",
        ],
        Some(&docset),
        true,
    );
    assert!(ev6.iter().any(|e| e.get("result").is_some()));
    let c6 = lab.read_card();
    assert_eq!((num(&c6, "level"), num(&c6, "total_xp")), (3, 265));
    let ctx = prepare_live_state_agent_context(Some(&docset), Some(&lab.0.join("state")), "xp-live", "Status?")
        .unwrap();
    let voice_block = &ctx.initial_cascade.built.messages[1].1;
    assert!(
        voice_block.contains("Level 3, 265 XP [code:1 mem:2 sec:1 res:1 rsn:3]"),
        "unexpected voice block: {voice_block}"
    );
    assert!(voice_block.len() <= 740);

    // Ensure non-empty memory_search under AUG_READONLY_GATE=1/unset/empty/whitespace succeeds gracefully with zero writes (XP-04).
    for g in ["1", "unset", "", " 0"] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "worker_ro_gate_no_xp_writes"])
            .env("AUGUR_TEST_CHILD", "worker_ro_gate_no_xp_writes");
        if g == "unset" {
            cmd.env_remove("AUG_READONLY_GATE");
        } else {
            cmd.env("AUG_READONLY_GATE", g);
        }
        assert!(cmd.status().unwrap().success(), "failed RO gate case {g:?}");
    }

    stop_bridge.store(true, Ordering::Release);
    bridge_handle.join().unwrap();
}

#[test]
fn first_passing_test_is_75xp_lv1_and_stale_snapshot_repairs_on_retry() {
    if isolated(
        "first_passing_test_is_75xp_lv1_and_stale_snapshot_repairs_on_retry",
        "0",
        &[],
    ) {
        return;
    }
    // XP-01: Single real passing test on a fresh state dir awards 75 XP / Lv 1 (NOT 125 XP / Lv 2).
    let lab = Lab::new("single");
    lab.init_daemon_state();
    fs::write(
        lab.0.join("box/test_ok.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n",
    )
    .unwrap();
    lab.turn(
        "Run single test.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_ok.py"]}}</tool_call>"#,
            "Passed.",
        ],
        None,
        true,
    );
    let c = lab.read_card();
    assert_eq!((num(&c, "level"), num(&c, "total_xp")), (1, 75));
    let ledger = fs::read_to_string(lab.0.join("state").join(LEDGER_FILENAME)).unwrap();
    assert!(ledger.contains("sandbox_verified"));
    assert!(!ledger.contains("awakened"));

    // XP-06: Stale valid snapshot is repaired on duplicate retry without adding receipts.
    let lab2 = Lab::new("stale");
    lab2.init_daemon_state();
    let dir = lab2.0.join("state");
    let orig_snap = fs::read(dir.join(SNAPSHOT)).unwrap();
    let o1 = record_verified_work_xp(&dir, "task_confirmed", "research", "k1", "s1").unwrap();
    assert_eq!((o1.total_xp, o1.deduplicated), (75, false));
    let seq_before = verify_ledger(&dir).unwrap().len();
    fs::write(dir.join(SNAPSHOT), orig_snap).unwrap();
    assert_eq!(num(&lab2.read_card(), "total_xp"), 0);
    let o2 = record_verified_work_xp(&dir, "task_confirmed", "research", "k1", "s1").unwrap();
    assert!(o2.deduplicated);
    assert_eq!(o2.total_xp, 75);
    assert_eq!(num(&lab2.read_card(), "total_xp"), 75);
    assert_eq!(verify_ledger(&dir).unwrap().len(), seq_before);
}

#[test]
fn worker_ro_gate_no_xp_writes() {
    if std::env::var("AUGUR_TEST_CHILD").as_deref() != Ok("worker_ro_gate_no_xp_writes") {
        return;
    }
    let lab = Lab::new("wro");
    // Initialize state using a child with gate=0 first.
    lab.init_daemon_state();
    let docset = lab.0.join("docset.jsonl");
    fs::write(
        &docset,
        "{\"id\":\"m1\",\"namespace\":\"notes\",\"verified\":true,\"text\":\"Augur readonly verification fact.\"}\n",
    )
    .unwrap();
    fs::set_permissions(&docset, fs::Permissions::from_mode(0o600)).unwrap();

    // Direct helper must refuse with rc=64 under any non-exact-"0" gate value.
    let err = record_verified_work_xp(&lab.0.join("state"), "task_confirmed", "research", "x", "y")
        .unwrap_err();
    assert_eq!(err.exit_code, 64);

    let (ev, _) = lab.turn(
        "Search memory in RO mode.",
        &[
            r#"<tool_call>{"tool":"memory_search","args":{"query":"readonly verification"}}</tool_call>"#,
            "Read only complete.",
        ],
        Some(&docset),
        false,
    );
    assert!(ev.iter().any(|e| e.get("result").is_some()));
    assert!(!lab.0.join("state").join(LEDGER_FILENAME).exists());
    let card = lab.read_card();
    assert_eq!((num(&card, "level"), num(&card, "total_xp"), num(&card, "ledger_seq")), (0, 0, 0));
}

#[test]
fn feeling_block_fits_740_bytes_at_max_levels() {
    if isolated("feeling_block_fits_740_bytes_at_max_levels", "0", &[]) {
        return;
    }
    let lab = Lab::new("max740");
    lab.init_daemon_state();
    let state = lab.0.join("state");
    let snap_path = state.join(SNAPSHOT);
    let orig = fs::read_to_string(&snap_path).unwrap();
    let max_doms = r#"{"coding_rust":{"xp":999999,"level":99,"skills":99,"tasks":99,"lessons":99,"next_level":null,"xp_to_next":0},"memory":{"xp":999999,"level":99,"skills":99,"tasks":99,"lessons":99,"next_level":null,"xp_to_next":0},"appsec_pentest":{"xp":999999,"level":99,"skills":99,"tasks":99,"lessons":99,"next_level":null,"xp_to_next":0},"systems_vpqn":{"xp":999999,"level":99,"skills":99,"tasks":99,"lessons":99,"next_level":null,"xp_to_next":0},"research":{"xp":999999,"level":99,"skills":99,"tasks":99,"lessons":99,"next_level":null,"xp_to_next":0},"reasoning":{"xp":999999,"level":99,"skills":99,"tasks":99,"lessons":99,"next_level":null,"xp_to_next":0}}"#;
    let max_snap = orig
        .replace("\"level\":0", "\"level\":99")
        .replace("\"total_xp\":0", "\"total_xp\":999999")
        .replace(
            &format!("\"domains\":{}", strict_json_parse(&orig).unwrap().get("domains").unwrap().to_json_string()),
            &format!("\"domains\":{max_doms}"),
        );
    fs::write(&snap_path, &max_snap).unwrap();
    fs::set_permissions(&snap_path, fs::Permissions::from_mode(0o600)).unwrap();

    let ctx = prepare_live_state_agent_context(None, Some(&state), "max", "Status?").unwrap();
    let voice_block = &ctx.initial_cascade.built.messages[1].1;
    assert!(voice_block.contains("Level 99, 999999 XP [code:99 mem:99 sec:99 sys:99 res:99 rsn:99]"));
    assert!(voice_block.len() <= 740, "voice block too large: {} bytes", voice_block.len());
}

#[test]
fn xp_r2_regression_skipped_flags_memory_and_verbose_suites() {
    if isolated(
        "xp_r2_regression_skipped_flags_memory_and_verbose_suites",
        "0",
        &[],
    ) {
        return;
    }

    // 1. XP-R2-02: Entirely skipped unittest awards 0 XP; mixed (1 skipped + 1 passed) awards 75 XP.
    let skip_lab = Lab::new("r2skip");
    skip_lab.init_daemon_state();
    fs::write(
        skip_lab.0.join("box/test_skip.py"),
        "import unittest\nclass T(unittest.TestCase):\n    @unittest.skip('platform')\n    def test_s(self): self.fail('boom')\n",
    )
    .unwrap();
    fs::write(
        skip_lab.0.join("box/test_mix.py"),
        "import unittest\nclass T(unittest.TestCase):\n    @unittest.skip('platform')\n    def test_s(self): self.fail('boom')\n    def test_ok(self): self.assertTrue(True)\n",
    )
    .unwrap();
    skip_lab.turn(
        "Run skipped suite.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_skip.py"]}}</tool_call>"#,
            "Skipped.",
        ],
        None,
        true,
    );
    assert_eq!(num(&skip_lab.read_card(), "total_xp"), 0);
    assert!(!skip_lab.0.join("state").join(LEDGER_FILENAME).exists());
    skip_lab.turn(
        "Run mixed suite.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_mix.py"]}}</tool_call>"#,
            "Passed one.",
        ],
        None,
        true,
    );
    assert_eq!((num(&skip_lab.read_card(), "level"), num(&skip_lab.read_card(), "total_xp")), (1, 75));

    // 2. XP-R2-03 & XP-R2-05: Verbose unittest (-v) earns 75 XP once; -q / plain / --verbose repeats earn 0 XP; distinct selector earns +50 XP.
    let flag_lab = Lab::new("r2flags");
    flag_lab.init_daemon_state();
    fs::write(
        flag_lab.0.join("box/test_ok.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
    )
    .unwrap();
    fs::write(
        flag_lab.0.join("box/test_other.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_other(self): self.assertEqual(2, 2)\n",
    )
    .unwrap();
    flag_lab.turn(
        "Run verbose.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","-v","test_ok.py"]}}</tool_call>"#,
            "Verbose ok.",
        ],
        None,
        true,
    );
    assert_eq!((num(&flag_lab.read_card(), "level"), num(&flag_lab.read_card(), "total_xp")), (1, 75));
    for args in [
        r#"["-m","unittest","-q","test_ok.py"]"#,
        r#"["-m","unittest","test_ok.py"]"#,
        r#"["-m","unittest","--verbose","test_ok.py"]"#,
    ] {
        let call = format!(r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":{args}}}}}</tool_call>"#);
        flag_lab.turn("Repeat display flag.", &[&call, "Done."], None, true);
        assert_eq!(num(&flag_lab.read_card(), "total_xp"), 75, "double-awarded for {args}");
    }
    flag_lab.turn(
        "Run different test file.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_other.py"]}}</tool_call>"#,
            "Other passed.",
        ],
        None,
        true,
    );
    assert_eq!(num(&flag_lab.read_card(), "total_xp"), 150);

    // 3. XP-R2-05: Cargo crate with empty lib unit suite + passing integration test earns 75 XP once (repeat with --nocapture earns 0).
    let cargo_lab = Lab::new("r2cargo");
    cargo_lab.init_daemon_state();
    fs::create_dir(cargo_lab.0.join("box/src")).unwrap();
    fs::create_dir(cargo_lab.0.join("box/tests")).unwrap();
    fs::write(
        cargo_lab.0.join("box/Cargo.toml"),
        "[package]\nname = \"tiny_xp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(cargo_lab.0.join("box/src/lib.rs"), "pub fn answer() -> i32 { 42 }\n").unwrap();
    fs::write(
        cargo_lab.0.join("box/tests/check.rs"),
        "#[test]\nfn check_answer() { assert_eq!(tiny_xp::answer(), 42); }\n",
    )
    .unwrap();
    cargo_lab.turn(
        "Run cargo integration.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"cargo","args":["test","--offline"]}}</tool_call>"#,
            "Cargo ok.",
        ],
        None,
        true,
    );
    assert_eq!((num(&cargo_lab.read_card(), "level"), num(&cargo_lab.read_card(), "total_xp")), (1, 75));
    cargo_lab.turn(
        "Repeat cargo with nocapture.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"cargo","args":["test","--offline","--","--nocapture"]}}</tool_call>"#,
            "Repeated.",
        ],
        None,
        true,
    );
    assert_eq!(num(&cargo_lab.read_card(), "total_xp"), 75);

    // 4. XP-R2-04: Duplicate text records & ambiguous 220-char truncated snippets mint AT MOST one lesson receipt per returned hit.
    let mem_lab = Lab::new("r2mem");
    mem_lab.init_daemon_state();
    let ds_dup = mem_lab.0.join("dup.jsonl");
    let dup_rows = (1..=3)
        .map(|i| format!(r#"{{"id":"d{i}","verified":true,"text":"Use deterministic receipts for coding progress."}}"#))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&ds_dup, dup_rows).unwrap();
    fs::set_permissions(&ds_dup, fs::Permissions::from_mode(0o600)).unwrap();
    mem_lab.turn(
        "Search duplicate docset.",
        &[
            r#"<tool_call>{"tool":"memory_search","args":{"query":"deterministic receipts","max_results":1}}</tool_call>"#,
            "Found one.",
        ],
        Some(&ds_dup),
        false,
    );
    let ledger_dup = verify_ledger(&mem_lab.0.join("state")).unwrap();
    assert_eq!(
        ledger_dup.iter().filter(|j| j.get("event_type").and_then(J::as_str) == Some("lesson_applied")).count(),
        1
    );
    assert_eq!(num(&mem_lab.read_card(), "total_xp"), 65);

    let trunc_lab = Lab::new("r2trunc");
    trunc_lab.init_daemon_state();
    let ds_trunc = trunc_lab.0.join("trunc.jsonl");
    let shared_prefix = "Deterministic verification invariant ".repeat(7);
    assert!(shared_prefix.len() > 220);
    let trunc_rows = format!(
        "{{\"id\":\"t1\",\"verified\":true,\"text\":\"{shared_prefix}alpha_unique_tail\"}}\n\
         {{\"id\":\"t2\",\"verified\":true,\"text\":\"{shared_prefix}beta_unique_tail\"}}\n"
    );
    fs::write(&ds_trunc, trunc_rows).unwrap();
    fs::set_permissions(&ds_trunc, fs::Permissions::from_mode(0o600)).unwrap();
    trunc_lab.turn(
        "Search shared prefix.",
        &[
            r#"<tool_call>{"tool":"memory_search","args":{"query":"verification invariant","max_results":1}}</tool_call>"#,
            "One bullet returned.",
        ],
        Some(&ds_trunc),
        false,
    );
    let ledger_trunc = verify_ledger(&trunc_lab.0.join("state")).unwrap();
    assert_eq!(
        ledger_trunc.iter().filter(|j| j.get("event_type").and_then(J::as_str) == Some("lesson_applied")).count(),
        1
    );
    assert_eq!(num(&trunc_lab.read_card(), "total_xp"), 65);
}

#[test]
fn xp_r3_regression_flag_canonicalization_and_long_verbose_summary() {
    if isolated(
        "xp_r3_regression_flag_canonicalization_and_long_verbose_summary",
        "0",
        &[],
    ) {
        return;
    }

    // 1. XP-R3-01: Python unittest equivalent flags/spellings/clusters must leave XP=75 and rows=2.
    let py_lab = Lab::new("r3py");
    py_lab.init_daemon_state();
    fs::write(
        py_lab.0.join("box/test_ok.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
    )
    .unwrap();
    fs::write(
        py_lab.0.join("box/test_other.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_other(self): self.assertEqual(3, 3)\n",
    )
    .unwrap();
    let py_state = py_lab.0.join("state");
    for extra in [
        "",
        r#""-q","#,
        r#""--verbose","#,
        r#""-b","#,
        r#""--buffer","#,
        r#""--locals","#,
        r#""--durations=1","#,
        r#""--durations","1","#,
        r#""-f","#,
        r#""--failfast","#,
        r#""-c","#,
        r#""--catch","#,
        r#""-qb","#,
        r#""-vfb","#,
    ] {
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{extra}"test_ok.py"]}}}}</tool_call>"#
        );
        py_lab.turn("Run python test.", &[&call, "Done."], None, true);
        assert_eq!(
            num(&py_lab.read_card(), "total_xp"),
            75,
            "python flag duplicate inflated XP for [{extra}]"
        );
        assert_eq!(
            verify_ledger(&py_state).unwrap().len(),
            2,
            "python flag duplicate added ledger row for [{extra}]"
        );
    }
    // Pre-module interpreter flags (-B, -u) also canonicalize cleanly.
    py_lab.turn(
        "Run python with -B.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-B","-m","unittest","-q","test_ok.py"]}}</tool_call>"#,
            "Done.",
        ],
        None,
        true,
    );
    assert_eq!(num(&py_lab.read_card(), "total_xp"), 75);
    assert_eq!(verify_ledger(&py_state).unwrap().len(), 2);
    // Distinct file selector STILL earns XP.
    py_lab.turn(
        "Run distinct python file.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","test_other.py"]}}</tool_call>"#,
            "Done.",
        ],
        None,
        true,
    );
    assert_eq!(num(&py_lab.read_card(), "total_xp"), 150);
    assert_eq!(verify_ledger(&py_state).unwrap().len(), 4);

    // 2. XP-R3-01: Cargo test equivalent flags/aliases/features must leave XP=75 and rows=2.
    let cargo_lab = Lab::new("r3cargo");
    cargo_lab.init_daemon_state();
    fs::create_dir(cargo_lab.0.join("box/src")).unwrap();
    fs::write(
        cargo_lab.0.join("box/Cargo.toml"),
        "[package]\nname = \"tiny_r3\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[features]\nalpha = []\nbeta = []\n",
    )
    .unwrap();
    fs::write(
        cargo_lab.0.join("box/src/lib.rs"),
        "#[test] fn check_answer() { assert_eq!(2 + 2, 4); }\n",
    )
    .unwrap();
    let cargo_state = cargo_lab.0.join("state");
    for suffix in [
        "",
        r#", "--", "--show-output""#,
        r#", "--", "--nocapture""#,
        r#", "--", "--test-threads=1""#,
        r#", "--", "--test-threads", "1""#,
        r#", "-j", "1""#,
        r#", "--jobs", "1""#,
        r#", "--no-fail-fast""#,
        r#", "--locked""#,
        r#", "-q""#,
        r#", "--verbose""#,
        r#", "--offline""#,
    ] {
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"cargo","args":["test","--offline"{suffix}]}}}}</tool_call>"#
        );
        cargo_lab.turn("Run cargo test.", &[&call, "Done."], None, true);
        assert_eq!(
            num(&cargo_lab.read_card(), "total_xp"),
            75,
            "cargo flag duplicate inflated XP for [{suffix}]"
        );
        assert_eq!(
            verify_ledger(&cargo_state).unwrap().len(),
            2,
            "cargo flag duplicate added ledger row for [{suffix}]"
        );
    }
    // Distinct feature set earns XP once; reordered comma list does NOT double-award.
    cargo_lab.turn(
        "Run cargo with features beta,alpha.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"cargo","args":["test","--offline","--features","beta,alpha"]}}</tool_call>"#,
            "Done.",
        ],
        None,
        true,
    );
    assert_eq!(num(&cargo_lab.read_card(), "total_xp"), 150);
    let cargo_rows_after_feat = verify_ledger(&cargo_state).unwrap().len();
    assert_eq!(cargo_rows_after_feat, 4);
    cargo_lab.turn(
        "Run cargo with reordered features alpha,beta.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"cargo","args":["test","--offline","--features","alpha,beta"]}}</tool_call>"#,
            "Done.",
        ],
        None,
        true,
    );
    assert_eq!(num(&cargo_lab.read_card(), "total_xp"), 150);
    assert_eq!(verify_ledger(&cargo_state).unwrap().len(), cargo_rows_after_feat);

    // 3. XP-R3-02: 96-test verbose unittest suite whose displayed output is clipped at 4096 chars
    // must STILL earn 75 XP / 2 rows on verbose-first run, 0 extra XP on quiet replay,
    // and 0 XP for all-skipped or failing 96-test verbose runs.
    let long_lab = Lab::new("r3long");
    long_lab.init_daemon_state();
    let box_dir = long_lab.0.join("box");
    let mut pass_body = String::from("import unittest\nclass Test(unittest.TestCase):\n");
    let mut skip_body = String::from("import unittest\nclass Test(unittest.TestCase):\n");
    let mut fail_body = String::from("import unittest\nclass Test(unittest.TestCase):\n");
    for i in 0..96 {
        pass_body.push_str(&format!(
            "    def test_arithmetic_{i}(self): self.assertEqual({i} + 1, {})\n",
            i + 1
        ));
        skip_body.push_str(&format!(
            "    @unittest.skip('env')\n    def test_arithmetic_{i}(self): self.fail('no')\n"
        ));
        let assertion = if i == 95 {
            "self.assertEqual(1, 2)".to_string()
        } else {
            format!("self.assertEqual({i} + 1, {})", i + 1)
        };
        fail_body.push_str(&format!("    def test_arithmetic_{i}(self): {assertion}\n"));
    }
    fs::write(box_dir.join("test_math.py"), pass_body).unwrap();
    fs::write(box_dir.join("test_skip96.py"), skip_body).unwrap();
    fs::write(box_dir.join("test_fail96.py"), fail_body).unwrap();

    // Verify prompt display output IS truncated and omits summary (confirming the exact seam).
    let raw_v_call = r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","-v","test_math.py"]}}</tool_call>"#;
    let parsed_v = augur::sandbox::parse_agent_tool_call(raw_v_call).unwrap().unwrap();
    let disp_v = augur::sandbox::execute_allowlisted_tool(&parsed_v, Some(&box_dir), None, None, "r3").unwrap();
    assert!(disp_v.ok);
    assert_eq!(disp_v.output.chars().count(), 4096);
    assert!(!disp_v.output.contains("Ran 96 tests"));

    let long_state = long_lab.0.join("state");
    // Verbose first -> earns 75 XP / Lv 1 / 2 rows.
    long_lab.turn("Run verbose math suite.", &[raw_v_call, "Passed."], None, true);
    assert_eq!((num(&long_lab.read_card(), "level"), num(&long_lab.read_card(), "total_xp")), (1, 75));
    assert_eq!(verify_ledger(&long_state).unwrap().len(), 2);
    // Quiet replay -> 0 extra XP.
    long_lab.turn(
        "Repeat quietly.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","-q","test_math.py"]}}</tool_call>"#,
            "Done.",
        ],
        None,
        true,
    );
    assert_eq!(num(&long_lab.read_card(), "total_xp"), 75);
    assert_eq!(verify_ledger(&long_state).unwrap().len(), 2);
    // All-skipped 96-test verbose suite -> 0 extra XP.
    long_lab.turn(
        "Run skipped 96 suite.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","-v","test_skip96.py"]}}</tool_call>"#,
            "Skipped.",
        ],
        None,
        true,
    );
    assert_eq!(num(&long_lab.read_card(), "total_xp"), 75);
    assert_eq!(verify_ledger(&long_state).unwrap().len(), 2);
    // Failing 96-test verbose suite -> 0 extra XP.
    long_lab.turn(
        "Run failing 96 suite.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"python3","args":["-m","unittest","-v","test_fail96.py"]}}</tool_call>"#,
            "Failed.",
        ],
        None,
        true,
    );
    assert_eq!(num(&long_lab.read_card(), "total_xp"), 75);
    assert_eq!(verify_ledger(&long_state).unwrap().len(), 2);
}

#[test]
fn xp_r4_regression_cargo_feature_union_and_python_attached_selectors() {
    if isolated(
        "xp_r4_regression_cargo_feature_union_and_python_attached_selectors",
        "0",
        &[],
    ) {
        return;
    }
    // 1. Cargo feature union across comma-separated, repeated --features, and -F invocations.
    let feat_lab = Lab::new("r4feat");
    feat_lab.init_daemon_state();
    let box_dir = feat_lab.0.join("box");
    fs::create_dir(box_dir.join("src")).unwrap();
    fs::write(
        box_dir.join("Cargo.toml"),
        "[package]\nname='tiny'\nversion='0.1.0'\nedition='2021'\n[features]\nalpha=[]\nbeta=[]\n",
    )
    .unwrap();
    fs::write(
        box_dir.join("src/lib.rs"),
        "#[test] fn alpha_case() { assert!(cfg!(feature=\"alpha\")); }\n#[cfg(feature=\"beta\")] #[test] fn beta_case() { assert_eq!(2+2, 4); }\n",
    )
    .unwrap();
    let state = feat_lab.0.join("state");
    for suffix in [
        r#""--features","alpha,beta""#,
        r#""--features","beta,alpha""#,
        r#""--features","alpha","--features","beta""#,
        r#""--features","beta","--features","alpha""#,
        r#""--features","alpha,beta","--features","alpha""#,
        r#""--features","alpha,beta","--features","beta""#,
        r#""--features","alpha,beta","--features","alpha","--features","beta""#,
        r#""--features","alpha, alpha , beta""#,
    ] {
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"cargo","args":["test","--offline",{suffix}]}}}}</tool_call>"#
        );
        let (ev, p) = feat_lab.turn("Run cargo feature series.", &[&call, "Done."], None, true);
        let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
        assert!(trace.contains("2 passed;") && trace.contains("exit=0"), "{suffix}: {trace}");
        assert_eq!(num(&feat_lab.read_card(), "total_xp"), 75, "{suffix}");
        assert_eq!(verify_ledger(&state).unwrap().len(), 2, "{suffix}");
    }
    // Distinct feature subset ("alpha" only) still earns separate credit.
    let (ev_a, p_a) = feat_lab.turn(
        "Run alpha only.",
        &[
            r#"<tool_call>{"tool":"sandbox_test","args":{"runner":"cargo","args":["test","--offline","--features","alpha"]}}</tool_call>"#,
            "Done.",
        ],
        None,
        true,
    );
    let trace_a = ev_a.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p_a.join(" ");
    assert!(trace_a.contains("1 passed;") && trace_a.contains("exit=0"), "{trace_a}");
    assert_eq!(num(&feat_lab.read_card(), "total_xp"), 150);
    assert_eq!(verify_ledger(&state).unwrap().len(), 4);

    // 2. Python attached/separated/equals selectors (-k VALUE, -kVALUE, -k=VALUE) & ./ path canonicalization.
    let py_lab = Lab::new("r4pysel");
    py_lab.init_daemon_state();
    let py_box = py_lab.0.join("box");
    fs::write(
        py_box.join("test_ok.py"),
        "import unittest\nclass Test(unittest.TestCase):\n def test_ok(self): self.assertTrue(True)\n def test_bad(self): self.fail()\n",
    )
    .unwrap();
    let py_state = py_lab.0.join("state");
    for args in [
        r#""-k","test_ok.Test.test_ok","test_ok.py""#,
        r#""-ktest_ok.Test.test_ok","test_ok.py""#,
        r#""-k=test_ok.Test.test_ok","test_ok.py""#,
        r#""-k","test_ok.Test.test_ok","./test_ok.py""#,
        r#""./test_ok.py","-k","test_ok.Test.test_ok""#,
    ] {
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{args}]}}}}</tool_call>"#
        );
        let (ev, p) = py_lab.turn("Run python selector.", &[&call, "Done."], None, true);
        let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
        assert!(trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0"), "{args}: {trace}");
        assert_eq!(num(&py_lab.read_card(), "total_xp"), 75, "{args}");
        assert_eq!(verify_ledger(&py_state).unwrap().len(), 2, "{args}");
    }
}

fn run_color_selection_series(name: &str, variants: &[&str], other: &str) {
    let lab = Lab::new(name);
    lab.init_daemon_state();
    let root = lab.0.join("box");
    fs::create_dir(root.join("tests")).unwrap();
    let suite = "import unittest,sys\nclass Test(unittest.TestCase):\n def test_green(self): print('GREEN_SELECTED',file=sys.__stdout__,flush=True)\n def test_blue(self): print('BLUE_SELECTED',file=sys.__stdout__,flush=True)\n def test_unselected(self): self.fail()\n";
    fs::write(root.join("test_colors.py"), suite).unwrap();
    fs::write(root.join("tests/test_colors.py"), suite).unwrap();
    let state = lab.0.join("state");
    for (idx, args) in variants.iter().copied().enumerate() {
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{args}]}}}}</tool_call>"#
        );
        let (ev, p) = lab.turn("Run tests.", &[&call, "Done."], None, true);
        let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
        assert!(trace.contains("GREEN_SELECTED"), "missing GREEN_SELECTED in [{idx}] {args}: {trace}");
        assert!(trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0"), "{args}: {trace}");
        assert_eq!(num(&lab.read_card(), "total_xp"), 75, "{args}");
        assert_eq!(verify_ledger(&state).unwrap().len(), 2, "{args}");
    }
    for rep in 0..2 {
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{other}]}}}}</tool_call>"#
        );
        let (ev, p) = lab.turn("Run blue.", &[&call, "Done."], None, true);
        let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
        assert!(trace.contains("BLUE_SELECTED") && trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0"), "rep={rep} {other}: {trace}");
        assert_eq!(num(&lab.read_card(), "total_xp"), 150, "rep={rep} {other}");
        assert_eq!(verify_ledger(&state).unwrap().len(), 4, "rep={rep} {other}");
    }
}

#[test]
fn xp_r5_regression_python_clusters_and_discover_positionals() {
    if isolated(
        "xp_r5_regression_python_clusters_and_discover_positionals",
        "0",
        &[],
    ) {
        return;
    }
    run_color_selection_series(
        "r5cluster",
        &[
            r#""-q","-k","test_green","test_colors.py""#,
            r#""-q","-ktest_green","test_colors.py""#,
            r#""-qk","test_green","test_colors.py""#,
            r#""-qktest_green","test_colors.py""#,
            r#""-vktest_green","test_colors.py""#,
            r#""-bktest_green","test_colors.py""#,
            r#""-fktest_green","test_colors.py""#,
        ],
        r#""-k","test_blue","test_colors.py""#,
    );
    run_color_selection_series(
        "r5discover",
        &[
            r#""discover","-s","tests","-p","test_colors.py","-k","test_green""#,
            r#""discover","--start-directory","tests","--pattern","test_colors.py","-ktest_green""#,
            r#""discover","tests","test_colors.py","-k","test_green""#,
            r#""discover","-qstests","-qptest_colors.py","-vktest_green""#,
            r#""discover","./tests/","test_colors.py","-qk","test_green""#,
        ],
        r#""discover","-s","tests","-p","test_colors.py","-k","test_blue""#,
    );
}

#[test]
fn xp_r6_regression_discover_defaults_and_mixed_slots() {
    if isolated(
        "xp_r6_regression_discover_defaults_and_mixed_slots",
        "0",
        &[],
    ) {
        return;
    }

    // 1. XP-R6-01: explicit default top-level-dir, root defaults, implicit discovery, case, abbrevs, and tests/.
    let run_series = |label: &str, subset: bool, specs: &[&str]| {
        let lab = Lab::new(label);
        lab.init_daemon_state();
        let root = lab.0.join("box");
        let file = if subset {
            fs::create_dir(root.join("tests")).unwrap();
            root.join("tests/test_colors.py")
        } else {
            root.join("test_colors.py")
        };
        fs::write(
            &file,
            "import unittest, sys\nclass T(unittest.TestCase):\n def test_green(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_blue(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_red(self): self.fail()\n",
        )
        .unwrap();
        let state = lab.0.join("state");
        for spec in specs {
            let args = spec
                .split_whitespace()
                .map(|x| J::Str(x.into()).to_json_string())
                .collect::<Vec<_>>()
                .join(",");
            let call = format!(
                r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{args}]}}}}</tool_call>"#
            );
            let (ev, p) = lab.turn("Run tests.", &[&call, "Done."], None, true);
            let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
            assert!(trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0"), "{label} {spec}: {trace}");
            assert_eq!(num(&lab.read_card(), "total_xp"), 75, "{label} {spec}: double-awarded");
            assert_eq!(verify_ledger(&state).unwrap().len(), 2, "{label} {spec}: extra ledger row");
        }
    };
    run_series(
        "r6samedir",
        true,
        &[
            "discover tests test_colors.py -k test_green",
            "discover tests test_colors.py tests -k test_green",
            "discover -s tests -p test_colors.py -t tests -k test_green",
            "discover --start-directory tests --pattern test_colors.py --top-level-directory tests -k test_green",
            "discover --start-dir tests --pat test_colors.py -k test_green",
            "DISCOVER tests/. test_colors.py ./tests/ -qktest_green",
        ],
    );
    run_series(
        "r6root",
        false,
        &[
            "-qk test_green",
            "discover -k test_green",
            "discover -s . -k test_green",
            "discover -s ./ -p test*.py -qktest_green",
            "discover . test*.py . -k test_green",
            "discover -t . -k test_green",
        ],
    );

    // 2. XP-R6-02: mixed positional + named discovery args assign left-to-right (matching Python argparse).
    let run_mixed = |label: &str, cases: &[(&str, &str)]| {
        let lab = Lab::new(label);
        lab.init_daemon_state();
        let root = lab.0.join("box");
        for dir in ["one", "two"] {
            fs::create_dir(root.join(dir)).unwrap();
            for f in ["a", "b"] {
                let code = format!(
                    "import unittest, sys\nclass Test(unittest.TestCase):\n def test_green_{dir}_{f}(self): print('OBSERVED='+self.id(), file=sys.__stdout__, flush=True)\n def test_red(self): self.fail()\n"
                );
                fs::write(root.join(dir).join(format!("test_{f}.py")), code).unwrap();
            }
        }
        let state = lab.0.join("state");
        let mut pts = Vec::new();
        for (spec, expected) in cases {
            let args = spec
                .split_whitespace()
                .map(|x| J::Str(x.into()).to_json_string())
                .collect::<Vec<_>>()
                .join(",");
            let call = format!(
                r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest","discover",{args},"-k","test_green"]}}}}</tool_call>"#
            );
            let (ev, p) = lab.turn("Run tests.", &[&call, "Done."], None, true);
            let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
            assert!(
                trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0") && trace.contains(&format!("OBSERVED={expected}")),
                "{label} {spec}: {trace}"
            );
            pts.push((num(&lab.read_card(), "total_xp"), verify_ledger(&state).unwrap().len()));
        }
        assert_eq!(pts, vec![(75, 2), (150, 4), (150, 4), (150, 4)], "{label}: {pts:?}");
    };
    run_mixed(
        "r6mix_start",
        &[
            ("-s one -p test_a.py", "test_a.Test.test_green_one_a"),
            ("-s one two -p test_a.py", "test_a.Test.test_green_two_a"),
            ("-s two -p test_a.py", "test_a.Test.test_green_two_a"),
            ("two -s one -p test_a.py", "test_a.Test.test_green_one_a"),
        ],
    );
    run_mixed(
        "r6mix_pattern",
        &[
            ("-s one -p test_a.py", "test_a.Test.test_green_one_a"),
            ("-p test_a.py one test_b.py", "test_b.Test.test_green_one_b"),
            ("-s one -p test_b.py", "test_b.Test.test_green_one_b"),
            ("one test_b.py -p test_a.py", "test_a.Test.test_green_one_a"),
        ],
    );
}

#[test]
fn xp_r7_regression_unittest_argparse_table_sep_and_k_glob() {
    if isolated(
        "xp_r7_regression_unittest_argparse_table_sep_and_k_glob",
        "0",
        &[],
    ) {
        return;
    }

    let run_alias_series = |label: &str, subset: bool, specs: &[&str]| {
        let lab = Lab::new(label);
        lab.init_daemon_state();
        let root = lab.0.join("box");
        let file = if subset {
            fs::create_dir(root.join("tests")).unwrap();
            root.join("tests/test_colors.py")
        } else {
            root.join("test_colors.py")
        };
        fs::write(
            &file,
            "import unittest, sys\nclass T(unittest.TestCase):\n def test_green(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_blue(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_red(self): self.fail()\n",
        )
        .unwrap();
        let state = lab.0.join("state");
        for spec in specs {
            let args = spec
                .split_whitespace()
                .map(|x| J::Str(x.into()).to_json_string())
                .collect::<Vec<_>>()
                .join(",");
            let call = format!(
                r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{args}]}}}}</tool_call>"#
            );
            let (ev, p) = lab.turn("Run tests.", &[&call, "Done."], None, true);
            let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
            let selected = if spec.contains("blue") { "test_blue" } else { "test_green" };
            let want_xp = if selected == "test_blue" { 150 } else { 75 };
            let want_rows = if selected == "test_blue" { 4 } else { 2 };
            assert!(
                trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0") && trace.contains(&format!("PASSED_ID=test_colors.T.{selected}")),
                "{label} {spec}: {trace}"
            );
            assert_eq!(num(&lab.read_card(), "total_xp"), want_xp, "{label} {spec}: XP mismatch");
            assert_eq!(verify_ledger(&state).unwrap().len(), want_rows, "{label} {spec}: row mismatch");
        }
    };

    // 1. Separator `--` ends options without entering extra_flags.
    run_alias_series(
        "r7sep",
        true,
        &[
            "discover -k test_green -s tests -p test_colors.py -t tests",
            "discover -k test_green tests test_colors.py tests",
            "discover -k test_green -- tests test_colors.py tests",
            "discover -k test_blue -- tests test_colors.py tests",
            "discover -k test_blue tests test_colors.py tests",
        ],
    );
    // 2. Unambiguous `--durations` abbreviations in both `=` and separate-value forms.
    run_alias_series(
        "r7dur",
        false,
        &[
            "discover -k test_green",
            "discover -k test_green --durations=1",
            "discover -k test_green --dur 1",
            "discover -k test_green --dur=1",
            "discover -k test_green --dur=2",
            "discover -k test_green --dura=1",
            "discover -k test_green --durat=1",
            "discover -k test_blue",
            "discover -k test_blue",
        ],
    );
    // 3. CPython 3.13 `_convert_select_pattern` normalization (`pat` <-> `*pat*`) and dedup.
    run_alias_series(
        "r7pat",
        false,
        &[
            "discover -k test_green",
            "discover -k *test_green*",
            "discover -k test_green -k *test_green*",
            "discover -k test_blue",
            "discover -k *test_blue*",
        ],
    );
}

#[test]
fn xp_r8_regression_unittest_exact_table_and_star_collapse() {
    if isolated(
        "xp_r8_regression_unittest_exact_table_and_star_collapse",
        "0",
        &[],
    ) {
        return;
    }

    let run_series = |label: &str, specs: &[&str]| {
        let lab = Lab::new(label);
        lab.init_daemon_state();
        let root = lab.0.join("box");
        fs::write(
            root.join("test_colors.py"),
            "import unittest, sys\nclass T(unittest.TestCase):\n def test_green(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_blue(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_red(self): self.fail()\n",
        )
        .unwrap();
        let state = lab.0.join("state");
        for spec in specs {
            let args = spec
                .split_whitespace()
                .map(|x| J::Str(x.into()).to_json_string())
                .collect::<Vec<_>>()
                .join(",");
            let call = format!(
                r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{args}]}}}}</tool_call>"#
            );
            let (ev, p) = lab.turn("Run tests.", &[&call, "Done."], None, true);
            let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
            let selected = if spec.contains("blue") { "test_blue" } else { "test_green" };
            let want_xp = if selected == "test_blue" { 150 } else { 75 };
            let want_rows = if selected == "test_blue" { 4 } else { 2 };
            assert!(
                trace.contains("Ran 1 test") && trace.contains("OK") && trace.contains("exit=0") && trace.contains(&format!("PASSED_ID=test_colors.T.{selected}")),
                "{label} {spec}: {trace}"
            );
            assert_eq!(num(&lab.read_card(), "total_xp"), want_xp, "{label} {spec}: XP mismatch");
            assert_eq!(verify_ledger(&state).unwrap().len(), want_rows, "{label} {spec}: row mismatch");
        }
    };

    // 1. Exact CPython 3.13 unittest table: `--c` resolves unambiguously to `--catch` (no pytest --color).
    run_series(
        "r8catch",
        &[
            "discover -k test_green",
            "discover -k test_green -c",
            "discover -k test_green --catch",
            "discover -k test_green --ca",
            "discover -k test_green --c",
            "discover -k test_green --v --q --b --f --l --d=0",
            "discover -k test_blue --c",
            "discover -k test_blue --catch",
        ],
    );
    // 2. Wildcard star collapse outside `[...]` brackets (matches Python fnmatch.translate).
    run_series(
        "r8stars",
        &[
            "discover -k test_green",
            "discover -k *test_green*",
            "discover -k **test_green*",
            "discover -k *test_green**",
            "discover -k **test_green**",
            "discover -k ***test_green***",
            "discover -k *test_blue*",
            "discover -k **test_blue**",
        ],
    );
}

#[test]
fn xp_r9_regression_discovery_filename_wildcards() {
    if isolated(
        "xp_r9_regression_discovery_filename_wildcards",
        "0",
        &[],
    ) {
        return;
    }
    let lab = Lab::new("r9file");
    lab.init_daemon_state();
    let root = lab.0.join("box");
    for module in ["test_colors", "other_colors"] {
        fs::write(
            root.join(format!("{module}.py")),
            "import unittest, sys\nclass T(unittest.TestCase):\n def test_green(self): print('PASSED_ID='+self.id(), file=sys.__stdout__, flush=True)\n def test_red(self): self.fail()\n",
        )
        .unwrap();
    }
    let state = lab.0.join("state");
    let mut points = Vec::new();
    for spec in [
        "discover",
        "discover -p test*.py",
        "discover -p test**.py",
        "discover --pattern=test***.py",
        "discover . test****.py",
        "discover -p test*****.py",
        "discover -p other*.py",
        "discover -p other**.py",
    ] {
        let args = spec
            .split_whitespace()
            .map(|x| J::Str(x.into()).to_json_string())
            .collect::<Vec<_>>()
            .join(",");
        let call = format!(
            r#"<tool_call>{{"tool":"sandbox_test","args":{{"runner":"python3","args":["-m","unittest",{args},"-k","test_green"]}}}}</tool_call>"#
        );
        let (ev, p) = lab.turn("Run tests.", &[&call, "Done."], None, true);
        let trace = ev.iter().map(J::to_json_string).collect::<Vec<_>>().join(" ") + &p.join(" ");
        let module = if spec.contains("other") {
            "other_colors"
        } else {
            "test_colors"
        };
        let id = format!("PASSED_ID={module}.T.test_green");
        assert!(
            trace.contains("Ran 1 test") && trace.contains(&id) && trace.contains("OK") && trace.contains("exit=0"),
            "{spec}: {trace}"
        );
        points.push((num(&lab.read_card(), "total_xp"), verify_ledger(&state).unwrap().len()));
    }
    assert_eq!(
        points,
        vec![(75, 2), (75, 2), (75, 2), (75, 2), (75, 2), (75, 2), (150, 4), (150, 4)]
    );
}
