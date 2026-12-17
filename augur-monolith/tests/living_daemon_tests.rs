// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
use augur::daemon::progression::*;
use augur::security::{strict_json_parse, JsonValue as J, Sha256};
use augur::trainer::quantize_base_groups_activation_aware;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[path = "../../tests/socket_dir.rs"]
mod socket_dir;
use socket_dir::SocketDir as Lab;
struct Guard(Child);
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn cli(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur"));
    cmd.args(["daemon", "start", "--tick-ms", "30", "--state-dir"])
        .arg(root.join("state"))
        .arg("--spine-dir")
        .arg(root.join("spine"))
        .env("AUGUR_READ_ONLY", "0");
    cmd
}
fn mode(path: &Path) {
    assert_eq!(
        fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}
fn read(path: &Path) -> J {
    mode(path);
    strict_json_parse(&fs::read_to_string(path).unwrap()).unwrap()
}
fn num(j: &J, k: &str) -> i64 {
    j.get(k).unwrap().as_i64().unwrap()
}
fn receipt(path: &Path, kind: &str, id: &str, who: &str) -> augur::Result<J> {
    record_event(
        path,
        kind,
        id,
        &"a".repeat(64),
        who,
        "2024-02-29T12:23:59Z",
        Object::new(),
    )
}
fn isolated(name: &str, gate: &str) -> bool {
    if std::env::var("AUGUR_READ_ONLY").as_deref() == Ok(gate) {
        return false;
    }
    assert!(Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name])
        .env("AUGUR_READ_ONLY", gate)
        .status()
        .unwrap()
        .success());
    true
}
#[test]
fn gate() {
    if isolated("gate", "1") {
        return;
    }
    let lab = Lab::new();
    let dir = lab.0.join("state");
    assert_eq!(
        receipt(&dir, "task_confirmed", "a", "peer")
            .unwrap_err()
            .exit_code,
        64
    );
    assert_eq!(refresh(&dir).unwrap_err().exit_code, 64);
    assert_eq!(
        cli(&lab.0)
            .env("AUGUR_READ_ONLY", "1")
            .output()
            .unwrap()
            .status
            .code(),
        Some(64)
    );
    assert!(!dir.exists());
}
#[test]
fn reject() {
    if isolated("reject", "0") {
        return;
    }
    let lab = Lab::new();
    for who in [
        "self",
        " LLM ",
        "MODEL",
        "auto",
        "unverified",
        "none",
        "SELF:test",
        "self_a",
        "self-a",
        "AUGUR:self",
        "unverified:abc",
        "",
    ] {
        assert!(receipt(&lab.0, "task_confirmed", "x", who).is_err());
    }
    assert!(receipt(&lab.0, "checkpoint_passed", "fake", "peer").is_err());
    assert!(record_event(
        &lab.0,
        "lesson_applied",
        "ok",
        &"a".repeat(64),
        "peer",
        "2025-02-29T00:00:00Z",
        Object::new()
    )
    .is_err());
    assert!(record_event(
        &lab.0,
        "lesson_applied",
        "ok",
        "abc",
        "peer",
        "2025-03-01T00:00:00Z",
        Object::new()
    )
    .is_err());
    assert!(!lab.0.join(LEDGER_FILENAME).exists());
    receipt(&lab.0, "task_confirmed", "x", "peer").unwrap();
    assert!(receipt(&lab.0, "task_confirmed", "x", "peer").is_err());
    let path = lab.0.join(LEDGER_FILENAME);
    mode(&path);
    let prior = fs::read_to_string(&path).unwrap();
    for raw in [
        prior.replace("peer", "edited"),
        prior.replace(":25}", ":99}"),
        prior.trim_end().to_owned(),
    ] {
        assert_ne!(raw, prior);
        fs::write(&path, &raw).unwrap();
        assert!(verify_ledger(&lab.0).is_err());
        assert!(receipt(&lab.0, "skill_graduated", "y", "peer").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), raw);
    }
}
#[test]
fn progression() {
    if isolated("progression", "0") {
        return;
    }
    let lab = Lab::new();
    let dir = &lab.0;
    assert_eq!(num(&refresh(dir).unwrap(), "level"), 0);
    for cp in KNOWN_CHECKPOINTS {
        receipt(dir, "checkpoint_passed", cp, "peer").unwrap();
    }
    let card = read(&dir.join(SNAPSHOT));
    assert_eq!((num(&card, "level"), num(&card, "total_xp")), (4, 350));
    assert_eq!(
        num(card.get("domains").unwrap().get("memory").unwrap(), "xp"),
        50
    );
    receipt(dir, "regression_ratchet", "r", "peer").unwrap();
    receipt(dir, "skill_graduated", "s", "peer").unwrap();
    assert_eq!(num(&progress_card(dir).unwrap(), "level"), 4);
    receipt(dir, "regression_cleared", "r", "peer").unwrap();
    assert_eq!(num(&progress_card(dir).unwrap(), "level"), 5);
    for i in 1..=99 {
        assert_eq!(domain_level_for_xp(domain_min_xp(i)), i);
        assert_eq!(domain_level_for_xp(domain_min_xp(i) - 1), i - 1);
        assert!(level_min_xp(i) > level_min_xp(i - 1));
    }
    assert_eq!(level_min_xp(11), 2160);
    assert_eq!(level_min_xp(99), 77400);
    let ledger = dir.join(LEDGER_FILENAME);
    let raw = fs::read_to_string(&ledger).unwrap();
    let truncated = raw.trim_end().rsplit_once('\n').unwrap().0.to_owned() + "\n";
    fs::write(ledger, truncated).unwrap();
    assert!(refresh(dir).is_err());
}
#[test]
fn links() {
    if isolated("links", "0") {
        return;
    }
    let lab = Lab::new();
    let d = lab.0.join("state");
    fs::create_dir(&d).unwrap();
    create_test_pass1b_bundle(&lab.0.join("spine"));
    for file in [
        LEDGER_FILENAME,
        SNAPSHOT,
        "active_state.json",
        "daemon_state.json",
        "daemon.sock",
        "state_generations.jsonl",
        "augur.lock",
        "daemon.lock",
    ] {
        let p = d.join(file);
        symlink(lab.0.join("missing"), &p).unwrap();
        assert_eq!(
            cli(&lab.0)
                .args(["--max-ticks", "1"])
                .output()
                .unwrap()
                .status
                .code(),
            Some(65)
        );
        assert!(p.is_symlink());
        fs::remove_file(p).unwrap();
    }
    symlink(&d, lab.0.join("alias")).unwrap();
    assert!(refresh(&lab.0.join("alias")).is_err());
    receipt(&d, "task_confirmed", "a", "peer").unwrap();
    fs::hard_link(d.join(LEDGER_FILENAME), d.join("hard")).unwrap();
    assert!(receipt(&d, "task_confirmed", "b", "peer").is_err());
}
fn wait(mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < Duration::from_secs(8));
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn ping(sock: &Path, msg: &str) -> J {
    let mut s = UnixStream::connect(sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    writeln!(s, "{msg}").unwrap();
    let mut line = String::new();
    BufReader::new(s).read_line(&mut line).unwrap();
    strict_json_parse(&line).unwrap()
}
#[test]
fn heartbeat() {
    let lab = Lab::new();
    let root = &lab.0;
    create_test_pass1b_bundle(&root.join("spine"));
    let dir = root.join("state");
    fs::create_dir(&dir).unwrap();
    let episodes = dir.join("episodes.jsonl");
    fs::write(&episodes, b"{\"text\":\"first\"}\n{\"text\":\"First\"}\n").unwrap();
    fs::set_permissions(&episodes, fs::Permissions::from_mode(0o600)).unwrap();
    let board = root.join("board.jsonl");
    fs::write(&board,b"{\"seq\":1,\"kind\":\"verdict\",\"order_id\":\"o-1\",\"workstream\":\"ws\",\"verdict\":\"approve\",\"summary\":\"verified isolated lesson\"}\n").unwrap();
    let prior = fs::read(&board).unwrap();
    let mut child = Guard(
        cli(root)
            .args([
                "--enable-sleep-rsi",
                "--sleep-rsi-interval-ms",
                "80",
                "--sleep-rsi-board",
            ])
            .arg(&board)
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let sock = dir.join("daemon.sock");
    let state = dir.join("daemon_state.json");
    wait(|| state.exists() && num(&read(&state), "tick_count") >= 2);
    // The idle job can legitimately defer when the host is busy. Check
    // the daemon's receipt before clients preempt that job.
    let receipt = dir.join("sleep_cycle_last.json");
    wait(|| receipt.exists());
    let cycle = read(&receipt);
    if cycle.get("sleep_status").and_then(J::as_str) == Some("shadow_deferred") {
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        assert!(cycle.get("loadavg1").and_then(J::as_f64).unwrap() > cpus.max(4) as f64);
        assert_eq!(cycle.get("evaluated"), Some(&J::Bool(true)));
        assert_eq!(num(&cycle, "lessons_tapped"), 1);
        assert_eq!(num(&cycle, "after_seq_after"), 0);
        assert_eq!(num(&cycle, "corpus_appended"), 0);
    } else {
        assert_eq!(num(&cycle, "after_seq_after"), 1);
        assert!(dir.join("distill_corpus.jsonl").exists());
    }
    mode(&sock);
    let slow = UnixStream::connect(&sock).unwrap();
    let start = Instant::now();
    let response = ping(&sock, "WAKE");
    let elapsed = start.elapsed();
    assert_eq!(response.get("preempted"), Some(&J::Bool(true)));
    eprintln!("wake latency {elapsed:?}");
    assert!(elapsed < Duration::from_millis(50));
    drop(slow);
    wait(|| num(&read(&state), "preemptions") >= 1);
    let current = read(&state);
    assert_eq!(current.get("allow_paid_api"), Some(&J::Bool(false)));
    assert!(num(&current, "last_preempt_ms") < 50);
    assert_eq!(
        current.get("schema_version").unwrap().as_str(),
        Some("augur.daemon_state/1")
    );
    assert_eq!(
        read(&dir.join("idle_consolidation.json"))
            .get("frequencies")
            .unwrap()
            .as_obj()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(fs::read(board).unwrap(), prior);
    ping(&sock, "STOP");
    assert!(child.0.wait().unwrap().success());
    assert!(!sock.exists());
    let before = read(&dir.join("active_state.json"));
    assert!(num(&before, "cycle") >= 2);
    assert_eq!(read(&state).get("online"), Some(&J::Bool(false)));
    assert!(cli(root)
        .args(["--max-ticks", "1"])
        .output()
        .unwrap()
        .status
        .success());
    let after = read(&dir.join("active_state.json"));
    assert_eq!(before.get("block_sha256"), after.get("parent_hash"));
    assert_eq!(num(&after, "cycle"), num(&before, "cycle") + 1);
    assert!(after.get("payload").unwrap().get("endocrine").is_some());
    let path = dir.join("active_state.json");
    fs::write(
        &path,
        fs::read_to_string(&path)
            .unwrap()
            .replace("resident_tick", "modified")
            .replace("dopamine", "invalid"),
    )
    .unwrap();
    assert_eq!(
        cli(root)
            .args(["--max-ticks", "1"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(65)
    );
}

// Reuse the pinned Pass 1B fixture from integration_tests.rs without changing its visibility.
fn create_test_pass1b_bundle(dir: &std::path::Path) {
    fs::create_dir_all(dir).expect("mkdir bundle");
    let rows = 2usize;
    let cols = 64usize;
    let group_size = 64usize;
    let weights = vec![0.25f32; rows * cols];
    let acts = vec![1.0f32; cols];
    let (packed, scales, _mse) =
        quantize_base_groups_activation_aware(&weights, &acts, rows, cols, group_size, 4)
            .expect("quantize base groups");
    let packed_offset = 0usize;
    let packed_bytes = packed.len();
    let scales_offset = packed_bytes;
    let scales_bytes = scales.len() * 4;
    let mut bin_buf = Vec::with_capacity(packed_bytes + scales_bytes);
    bin_buf.extend_from_slice(&packed);
    for &s in &scales {
        bin_buf.extend_from_slice(&s.to_le_bytes());
    }
    let packed_sha = Sha256::digest_hex(&packed);
    let scales_sha = Sha256::digest_hex(&bin_buf[scales_offset..]);

    fs::write(dir.join("liquid_base_groups.bin"), &bin_buf).unwrap();
    let bg_row = format!(
        "{{\"schema_version\":\"augur.liquid-ffn-base-groups/1\",\"block_id\":\"blk_0\",\"layer_index\":0,\"group_size\":64,\"base_bits\":4,\"matrices\":{{\"gate_proj\":{{\"rows\":{rows},\"cols\":{cols},\"group_size\":64,\"base_bits\":4,\"n_groups\":1,\"packed_offset\":{packed_offset},\"packed_bytes\":{packed_bytes},\"scales_offset\":{scales_offset},\"scales_bytes\":{scales_bytes},\"packed_sha256\":\"{packed_sha}\",\"scales_sha256\":\"{scales_sha}\"}}}}}}\n"
    );
    fs::write(dir.join("liquid_base_groups.jsonl"), bg_row.as_bytes()).unwrap();

    // Build complete valid liquid_blocks.bin + liquid_blocks.jsonl matching model bundle producer
    let mut lb_bin = Vec::new();
    let mut tmac_entries = Vec::new();
    let mut lora_entries = Vec::new();
    for mname in ["down", "gate", "up"] {
        let p_off = lb_bin.len();
        let p_data = vec![0x55u8; 32];
        let p_sha = Sha256::digest_hex(&p_data);
        lb_bin.extend_from_slice(&p_data);
        let a_off = lb_bin.len();
        let a_data = vec![1u8; 16];
        lb_bin.extend_from_slice(&a_data);
        let b_off = lb_bin.len();
        let b_data = vec![2u8; 16];
        lb_bin.extend_from_slice(&b_data);
        let mut lh = Sha256::new();
        lh.update(&a_data);
        lh.update(&b_data);
        let f_sha = lh.finalize_hex();
        tmac_entries.push(format!(
            "\"{mname}\":{{\"pack_bytes\":32,\"pack_offset\":{p_off},\"packed_sha256\":\"{p_sha}\"}}"
        ));
        lora_entries.push(format!(
            "\"{mname}\":{{\"a_bytes\":16,\"a_offset\":{a_off},\"b_bytes\":16,\"b_offset\":{b_off},\"factors_sha256\":\"{f_sha}\"}}"
        ));
    }
    let lb_payload_sha = Sha256::digest_hex(&lb_bin);
    fs::write(dir.join("liquid_blocks.bin"), &lb_bin).unwrap();

    // Canonical sorted key order matches json.dumps(..., sort_keys=True, separators=(",", ":"))
    let lb_no_hash = format!(
        "{{\"block_id\":\"blk_0\",\"dims\":{{\"pack_bytes\":{},\"pack_offset\":0}},\"layer_index\":0,\"payload_sha256\":\"{}\",\"provenance\":{{\"origin_kind\":\"real_hf_gpu\",\"run_id\":\"pass1b-test-r4\",\"source_model\":\"HuggingFaceTB/SmolLM2-1.7B-Instruct\"}},\"schema_version\":\"augur.liquid-ffn-block/1\",\"track_a_lora\":{{\"matrices\":{{{}}}}},\"track_c_tmac\":{{\"matrices\":{{{}}}}}}}",
        lb_bin.len(),
        lb_payload_sha,
        lora_entries.join(","),
        tmac_entries.join(",")
    );
    let block_sha = Sha256::digest_hex(lb_no_hash.as_bytes());
    let mut lb_row_map = strict_json_parse(&lb_no_hash).unwrap();
    if let augur::security::JsonValue::Object(ref mut m) = lb_row_map {
        m.insert(
            "block_sha256".to_string(),
            augur::security::JsonValue::Str(block_sha),
        );
    }
    fs::write(
        dir.join("liquid_blocks.jsonl"),
        format!("{}\n", lb_row_map.to_json_string()).as_bytes(),
    )
    .unwrap();

    // Build real SafeTensors spine_weights.safetensors header + payload
    let st_hdr = b"{\"lm_head.weight\":{\"data_offsets\":[0,16],\"dtype\":\"F32\",\"shape\":[2,2]},\"model.norm.weight\":{\"data_offsets\":[16,24],\"dtype\":\"F32\",\"shape\":[2]}}";
    let mut st_bytes = Vec::with_capacity(8 + st_hdr.len() + 24);
    st_bytes.extend_from_slice(&(st_hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(st_hdr);
    st_bytes.extend_from_slice(&[0u8; 24]);
    fs::write(dir.join("spine_weights.safetensors"), &st_bytes).unwrap();

    fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}\n").unwrap();

    let spec_rows = [
        ("eng_prefix_cache", "english", "Write a concise explanation of how a prefix cache reduces inference latency:", "[\"prefix\",\"cache\",\"key\",\"token\",\"latency\",\"reuse\"]", "Prefix caching reuses key value states across identical token prefixes so latency stays low."),
        ("eng_verification", "english", "Summarize why reproducible verification matters before deploying updates:", "[\"verify\",\"hash\",\"fail\",\"check\",\"regression\",\"rollback\"]", "Reproducible verification checks file hashes before rollout so regressions trigger safe rollback."),
        ("logic_transitivity", "logic", "Alice finishes before Bob, and Bob finishes before Carol. Who finishes last?", "[\"carol\"]", "Carol finishes last after Bob."),
        ("logic_fail_closed", "logic", "If both gate A and gate B must pass, and gate B fails, what happens to release promotion?", "[\"no\",\"block\",\"fail\",\"reject\",\"stop\",\"hold\"]", "Release promotion is blocked and rejected when gate B fails."),
        ("math_mul_add", "arithmetic", "Compute 17 * 6 + 14 step by step and give the final integer:", "[\"116\"]", "17 * 6 = 102 and 102 + 14 = 116."),
        ("math_rate_time", "arithmetic", "A server processes 45 tokens per second for 12 seconds. How many tokens total?", "[\"540\"]", "45 multiplied by 12 equals 540 tokens total."),
        ("code_python_clamp", "coding", "Write a Python function def clamp(x: int, lo: int, hi: int) -> int:", "[\"def\",\"return\",\"lo\",\"hi\"]", "def clamp(x: int, lo: int, hi: int) -> int:\n    return max(lo, min(x, hi))"),
        ("code_rust_even", "coding", "Write a Rust function fn is_even(n: u64) -> bool:", "[\"fn\",\"bool\",\"is_even\",\"0\"]", "fn is_even(n: u64) -> bool { n % 2 == 0 }"),
        ("mem_status", "memory_grounding", "Sovereign memory status:", "[\"memory\",\"verified\",\"record\",\"isolated\",\"local\",\"stored\"]", "Local isolated memory store is verified with stored records ready."),
        ("mem_abstain", "memory_grounding", "When an exact lookup finds no stored record for a query, what should the grounded reply say?", "[\"no\",\"not\",\"found\",\"missing\",\"fabricat\",\"stored\"]", "State clearly that no stored record was found without fabricating details."),
    ];
    let compute_rm = |cont: &str| -> (usize, f64, f64, f64) {
        let stripped = cont.trim();
        let mut max_run = 0usize;
        let mut prev_c: Option<char> = None;
        let mut cur = 0usize;
        for ch in cont.chars() {
            if !ch.is_whitespace() {
                cur = if prev_c == Some(ch) { cur + 1 } else { 1 };
                prev_c = Some(ch);
                max_run = max_run.max(cur);
            } else {
                prev_c = None;
                cur = 0;
            }
        }
        let non_ws: Vec<char> = stripped.chars().filter(|c| !c.is_whitespace()).collect();
        let punct_cnt = non_ws.iter().filter(|c| !c.is_alphanumeric()).count();
        let punct = if non_ws.is_empty() {
            1.0
        } else {
            let raw = (punct_cnt as f64) / (non_ws.len() as f64);
            format!("{raw:.5}").parse::<f64>().unwrap()
        };
        let words: Vec<String> = stripped
            .split_whitespace()
            .map(|w| w.to_lowercase())
            .collect();
        let mut ng = 0.0f64;
        if words.len() >= 4 {
            let mut uniq = std::collections::BTreeSet::new();
            let tot = words.len() - 2;
            for i in 0..tot {
                uniq.insert((&words[i], &words[i + 1], &words[i + 2]));
            }
            ng = 1.0 - ((uniq.len() as f64) / (tot as f64));
        } else if words.len() >= 2 {
            let mut uniq = std::collections::BTreeSet::new();
            let tot = words.len() - 1;
            for i in 0..tot {
                uniq.insert((&words[i], &words[i + 1]));
            }
            ng = (1.0 - ((uniq.len() as f64) / (tot as f64))).max(0.0);
        }
        let ng_r: f64 = format!("{ng:.5}").parse::<f64>().unwrap();
        (max_run, punct, ng_r, ng_r)
    };
    let prompts: Vec<String> = spec_rows
        .iter()
        .map(|(pid, dom, pr, anc, cont)| {
            let (max_run, punct_r, ng_r, rep_r) = compute_rm(cont);
            let cont_esc = augur::security::JsonValue::Str((*cont).to_string()).to_json_string();
            let pr_esc = augur::security::JsonValue::Str((*pr).to_string()).to_json_string();
            format!(
                "{{\"anchors\":{anc},\"continuation\":{cont_esc},\"domain\":\"{dom}\",\"generated_tokens\":10,\"id\":\"{pid}\",\"prompt\":{pr_esc},\"repetition_metrics\":{{\"collapse_detected\":false,\"max_char_run\":{max_run},\"ngram_repeat_ratio\":{ng_r},\"punct_ratio\":{punct_r},\"reason\":\"ok\",\"repetition_ratio\":{rep_r}}}}}"
            )
        })
        .collect();
    let grad_gate = format!(
        "{{\"check_factual_anchors\":true,\"enforced\":true,\"failure_reasons\":[],\"final_loss\":1.5,\"held_out_perplexity\":4.481689,\"max_final_loss\":3.5,\"max_repetition_ratio\":0.15,\"mean_repetition_ratio\":0.0,\"passed\":true,\"prompt_count\":10,\"prompt_results\":[{}]}}",
        prompts.join(",")
    );
    let ckpt_json = format!(
        "{{\"block_count\":1,\"diagnostic_only\":false,\"final_loss\":1.5,\"graduation_gate\":{grad_gate},\"heal_steps_completed\":2,\"heal_steps_requested\":2,\"held_out_perplexity\":4.481689,\"mode\":\"real_hf_gpu\",\"quantization\":{{\"base_bits\":4,\"group_size\":64,\"residual\":\"ternary_1_58\"}},\"rank\":64,\"releasable\":true,\"run_id\":\"pass1b-test-r4\",\"source_model\":\"HuggingFaceTB/SmolLM2-1.7B-Instruct\"}}"
    );
    fs::write(
        dir.join("checkpoint.json"),
        format!("{ckpt_json}\n").as_bytes(),
    )
    .unwrap();
    let grad_report = format!(
        "{{\"check_factual_anchors\":true,\"enforced\":true,\"failure_reasons\":[],\"final_loss\":1.5,\"held_out_perplexity\":4.481689,\"max_final_loss\":3.5,\"max_repetition_ratio\":0.15,\"mean_repetition_ratio\":0.0,\"passed\":true,\"prompt_count\":10,\"prompt_results\":[{}],\"releasable\":true,\"run_id\":\"pass1b-test-r4\"}}",
        prompts.join(",")
    );
    fs::write(
        dir.join("graduation_report.json"),
        format!("{grad_report}\n").as_bytes(),
    )
    .unwrap();

    fs::create_dir_all(dir.join("releases")).unwrap();
    fs::write(
        dir.join("releases/current_run.json"),
        b"{\"state\":\"RELEASED\",\"run_id\":\"pass1b-test-r4\"}\n",
    )
    .unwrap();

    let files = [
        "checkpoint.json",
        "graduation_report.json",
        "liquid_base_groups.bin",
        "liquid_base_groups.jsonl",
        "liquid_blocks.bin",
        "liquid_blocks.jsonl",
        "spine_weights.safetensors",
        "tokenizer.json",
    ];
    let mut sums = String::new();
    for name in files {
        let h = Sha256::digest_hex(&fs::read(dir.join(name)).unwrap());
        sums.push_str(&format!("{h}  {name}\n"));
    }
    fs::write(dir.join("SHA256SUMS"), sums.as_bytes()).unwrap();
}

#[test]
fn reference_fixture() {
    let Some(raw) = std::env::var_os("AUGUR_LAB_EXPORT") else {
        return;
    };
    let root = PathBuf::from(raw);
    fs::create_dir(&root).unwrap();
    create_test_pass1b_bundle(&root.join("spine"));
}
