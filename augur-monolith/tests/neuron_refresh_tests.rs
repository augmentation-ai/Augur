// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use augur::neuron_refresh::{
    build_heatmap_from_jsonl, maybe_run_idle_refresh, refresh_once, NeuronRefreshConfig,
    RefreshLimiter, RefreshStatus, MAX_EXPERTS_PER_DOMAIN, MAX_TRACE_BYTES,
};
use augur::security::{strict_json_parse, JsonValue};

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicUsize = AtomicUsize::new(1);

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("nr_{tag}_{}_{}", std::process::id(), n));
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn verify_augnidx1_format(bytes: &[u8]) {
    let text = std::str::from_utf8(bytes).expect("utf8 heatmap");
    let (body_nl, crc_part) = text.rsplit_once("\nCRC:").expect("CRC trailer");
    let body_len = body_nl.len() + 1;
    let crc_hex = crc_part.strip_suffix('\n').expect("trailing newline");
    assert_eq!(crc_hex.len(), 16);
    assert_eq!(
        format!("{:016x}", fnv1a_64(&bytes[..body_len])),
        crc_hex,
        "CRC mismatch"
    );

    let mut lines = text[..body_len].lines();
    assert_eq!(lines.next(), Some("AUGNIDX1"));
    let mut prev_dom: Option<&str> = None;
    let mut seen_domains = std::collections::BTreeSet::new();
    let mut cur_dom = "";
    let mut cur_experts = 0usize;
    let mut seen_exp = std::collections::BTreeSet::new();

    for line in lines {
        let cols: Vec<&str> = line.split('\t').collect();
        match cols.first().copied() {
            Some("D") => {
                assert_eq!(cols.len(), 5);
                let dom = cols[1];
                assert!(seen_domains.insert(dom), "duplicate domain header {dom}");
                if let Some(p) = prev_dom {
                    assert!(p < dom, "domains not ascending: {p} >= {dom}");
                }
                prev_dom = Some(dom);
                assert_eq!(cols[2], format!("AUGNIDX1:{dom}"));
                cur_dom = dom;
                cur_experts = 0;
                seen_exp.clear();
            }
            Some("E") => {
                assert_eq!(cols.len(), 5);
                assert_eq!(cols[1], cur_dom);
                let layer: u16 = cols[2].parse().unwrap();
                let exp: u32 = cols[3].parse().unwrap();
                assert!(seen_exp.insert((layer, exp)), "duplicate expert {layer}:{exp}");
                cur_experts += 1;
                assert!(cur_experts <= MAX_EXPERTS_PER_DOMAIN);
            }
            other => panic!("unexpected row kind {other:?}"),
        }
    }
}

#[test]
fn default_off_is_zero_overhead_noop() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("off");
    let out = s.path().join("heatmap_v1.dat");
    std::env::remove_var("AUGUR_NEURON_REFRESH_ENABLE");
    std::env::set_var("AUGUR_NEURON_HEATMAP_OUT", &out);
    let mut lim = RefreshLimiter::new();
    let res = maybe_run_idle_refresh(&mut lim);
    assert_eq!(res.status, RefreshStatus::Disabled);
    assert!(!out.exists());

    std::env::set_var("AUGUR_NEURON_REFRESH_ENABLE", "true");
    let res2 = maybe_run_idle_refresh(&mut lim);
    assert_eq!(res2.status, RefreshStatus::Disabled);
    assert!(!out.exists());

    std::env::remove_var("AUGUR_NEURON_REFRESH_ENABLE");
    std::env::remove_var("AUGUR_NEURON_HEATMAP_OUT");
}

#[test]
fn deterministic_jsonl_emits_byte_exact_turn_planner_heatmap() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("exact");
    let jsonl = concat!(
        r#"{"id":"rs1","experts":[[0,2],[1,3]]}"#, "\n",
        r#"{"id":"math1","domain":"code_math","experts":[[0,5],[1,7]],"cluster":"math-core"}"#, "\n",
        r#"{"id":"json1","experts":[[0,1]]}"#, "\n",
        r#"{"id":"rs2","domain":"rust_systems","experts":[[0,2],[0,9]]}"#, "\n",
        r#"{"id":"custom_abc","experts":[[2,42]]}"#, "\n"
    );
    let (bytes1, recs, doms) = build_heatmap_from_jsonl(jsonl).expect("build heatmap");
    let (bytes2, _, _) = build_heatmap_from_jsonl(jsonl).expect("deterministic repeat");
    assert_eq!(bytes1, bytes2);
    assert_eq!(recs, 5);
    assert_eq!(doms, 4);
    verify_augnidx1_format(&bytes1);

    let txt = std::str::from_utf8(&bytes1).unwrap();
    // Decay math on rust_systems (rs1 then rs2):
    // After rs1: (0,2)=32768, (1,3)=32768, hits=1
    // After rs2: (0,2)=32768*7/8 + 8192 = 28672 + 8192 = 36864; (0,9)=32768; (1,3)=28672; hits=2
    assert!(txt.contains("D\trust_systems\tAUGNIDX1:rust_systems\t~\t2\n"));
    assert!(txt.contains("E\trust_systems\t0\t2\t36864\n"));
    assert!(txt.contains("E\trust_systems\t0\t9\t32768\n"));
    assert!(txt.contains("E\trust_systems\t1\t3\t28672\n"));
    assert!(txt.contains("D\tcode_math\tAUGNIDX1:code_math\tmath-core\t1\n"));

    // Domain eviction + 64 expert cap check
    let many_experts: String = (0..80).map(|i| format!("[0,{i}]")).collect::<Vec<_>>().join(",");
    let capped_jsonl = format!(r#"{{"id":"rs1","experts":[{many_experts}]}}"#);
    let (capped, _, _) = build_heatmap_from_jsonl(&capped_jsonl).unwrap();
    verify_augnidx1_format(&capped);
    let capped_txt = std::str::from_utf8(&capped).unwrap();
    assert_eq!(capped_txt.lines().filter(|l| l.starts_with("E\t")).count(), 64);

    // Explicit refresh_once publishes atomically with mode 0600
    let trace = s.path().join("obs.jsonl");
    let out = s.path().join("sub/heatmap_v1.dat");
    fs::write(&trace, jsonl).unwrap();
    fs::set_permissions(&trace, fs::Permissions::from_mode(0o600)).unwrap();
    std::env::set_var("AUG_READONLY_GATE", "0");
    let cfg = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace,
        heatmap_out: out.clone(),
        min_interval_secs: 300,
    };
    let outcome = refresh_once(&cfg).expect("refresh_once");
    assert_eq!(outcome.status, RefreshStatus::Ok);
    assert_eq!(fs::read(&out).unwrap(), bytes1);
    assert_eq!(fs::metadata(&out).unwrap().permissions().mode() & 0o777, 0o600);
}

#[test]
fn malformed_oversized_and_unsafe_inputs_fail_closed_preserving_prior_heatmap() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("failclosed");
    let out = s.path().join("heatmap_v1.dat");
    let good = build_heatmap_from_jsonl(r#"{"id":"rs1","experts":[[0,1]]}"#).unwrap().0;
    fs::write(&out, &good).unwrap();
    fs::set_permissions(&out, fs::Permissions::from_mode(0o600)).unwrap();

    // 1. Readonly gate blocks without mutating prior file
    let trace = s.path().join("trace.jsonl");
    fs::write(&trace, r#"{"id":"math1","experts":[[0,9]]}"#).unwrap();
    fs::set_permissions(&trace, fs::Permissions::from_mode(0o600)).unwrap();
    let cfg = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace.clone(),
        heatmap_out: out.clone(),
        min_interval_secs: 60,
    };
    std::env::set_var("AUG_READONLY_GATE", "1");
    let ro = refresh_once(&cfg).expect("ro gated skips cleanly");
    assert_eq!(ro.status, RefreshStatus::ReadonlyGated);
    assert_eq!(fs::read(&out).unwrap(), good);

    // 2. Malformed / duplicate-key / bounds JSONL inputs rejected cleanly
    std::env::set_var("AUG_READONLY_GATE", "0");
    let bad_257 = (0..257).map(|i| format!("[0,{i}]")).collect::<Vec<_>>().join(",");
    let long_id = "x".repeat(20_000);
    for bad in [
        "",
        "not json",
        r#"{"id":"rs1","id":"rs2","experts":[[0,1]]}"#,
        r#"{"id":"rs1","domain":"BAD DOMAIN","experts":[[0,1]]}"#,
        r#"{"id":"rs1","experts":[]}"#,
        r#"{"id":"rs1","experts":[[70000,1]]}"#,
        r#"{"id":"rs1","experts":[[-1,1]]}"#,
        r#"{"id":"rs1","experts":[[0,true]]}"#,
        r#"{"id":"rs1","unknown":1,"experts":[[0,1]]}"#,
        &format!(r#"{{"id":"rs1","experts":[{bad_257}]}}"#),
        &format!(r#"{{"id":"{long_id}","experts":[[0,1]]}}"#),
    ] {
        fs::write(&trace, bad).unwrap();
        assert!(refresh_once(&cfg).is_err(), "expected failure for {bad:?}");
        assert_eq!(fs::read(&out).unwrap(), good);
    }

    // 3. Oversized > 4 MiB trace file refused
    {
        let f = OpenOptions::new().write(true).truncate(true).open(&trace).unwrap();
        f.set_len((MAX_TRACE_BYTES + 1) as u64).unwrap();
    }
    assert!(refresh_once(&cfg).is_err());
    assert_eq!(fs::read(&out).unwrap(), good);

    // 4. Symlink trace & symlink destination & world-writable dir refused
    let real_trace = s.path().join("real.jsonl");
    fs::write(&real_trace, r#"{"id":"math1","experts":[[0,9]]}"#).unwrap();
    fs::remove_file(&trace).unwrap();
    symlink(&real_trace, &trace).unwrap();
    assert!(refresh_once(&cfg).is_err());
    assert_eq!(fs::read(&out).unwrap(), good);

    fs::remove_file(&trace).unwrap();
    fs::write(&trace, r#"{"id":"math1","experts":[[0,9]]}"#).unwrap();
    let ww_dir = s.path().join("ww");
    fs::create_dir(&ww_dir).unwrap();
    fs::set_permissions(&ww_dir, fs::Permissions::from_mode(0o777)).unwrap();
    let ww_out = ww_dir.join("heatmap_v1.dat");
    let cfg_ww = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace,
        heatmap_out: ww_out.clone(),
        min_interval_secs: 60,
    };
    assert!(refresh_once(&cfg_ww).is_err());
    assert!(!ww_out.exists());

    // Zero leftover temp files in out parent
    let tmps: Vec<_> = fs::read_dir(s.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
        .collect();
    assert!(tmps.is_empty(), "leftover temp files: {tmps:?}");
}

#[test]
fn cooldown_rate_limit_prevents_thrashing() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("cooldown");
    let trace = s.path().join("trace.jsonl");
    let out = s.path().join("heatmap_v1.dat");
    fs::write(&trace, r#"{"id":"rs1","experts":[[0,2]]}"#).unwrap();
    fs::set_permissions(&trace, fs::Permissions::from_mode(0o600)).unwrap();

    std::env::set_var("AUG_READONLY_GATE", "0");
    std::env::set_var("AUGUR_NEURON_REFRESH_ENABLE", "1");
    std::env::set_var("AUGUR_NEURON_TRACE_PATH", &trace);
    std::env::set_var("AUGUR_NEURON_HEATMAP_OUT", &out);
    std::env::set_var("AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS", "5"); // clamps to 10s

    let mut lim = RefreshLimiter::new();
    let first = maybe_run_idle_refresh(&mut lim);
    assert_eq!(first.status, RefreshStatus::Ok);
    let m1 = fs::metadata(&out).unwrap().modified().unwrap();

    // Update trace immediately; second call within 10s cooldown is a no-op
    fs::write(&trace, r#"{"id":"math1","experts":[[1,9]]}"#).unwrap();
    let second = maybe_run_idle_refresh(&mut lim);
    assert_eq!(second.status, RefreshStatus::Cooldown);
    let m2 = fs::metadata(&out).unwrap().modified().unwrap();
    assert_eq!(m1, m2);
    let contents = fs::read_to_string(&out).unwrap();
    assert!(contents.contains("rust_systems") && !contents.contains("code_math"));

    std::env::remove_var("AUGUR_NEURON_REFRESH_ENABLE");
    std::env::remove_var("AUGUR_NEURON_TRACE_PATH");
    std::env::remove_var("AUGUR_NEURON_HEATMAP_OUT");
    std::env::remove_var("AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS");
}

#[test]
fn daemon_idle_hook_runs_opt_in_and_exposes_additive_status_without_crashing() {
    let s = Scratch::new("daemon");
    let model = TcpListener::bind("127.0.0.1:0").unwrap();
    let bin = env!("CARGO_BIN_EXE_augur");

    // 1. Default OFF: runs 0 refreshes, exposes disabled status
    let state_off = s.path().join("off_state");
    let out_off = s.path().join("off_heatmap/heatmap_v1.dat");
    let r_off = Command::new(bin)
        .env_clear()
        .env("HOME", s.path())
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_STARTUP_LLM_URL", format!("http://{}", model.local_addr().unwrap()))
        .env("AUGUR_NEURON_HEATMAP_OUT", &out_off)
        .args(["daemon", "start", "--tick-ms", "25", "--max-ticks", "1", "--state-dir"])
        .arg(&state_off)
        .output()
        .unwrap();
    assert!(r_off.status.success(), "{}", String::from_utf8_lossy(&r_off.stderr));
    let st_off = strict_json_parse(&fs::read_to_string(state_off.join("daemon_state.json")).unwrap()).unwrap();
    assert_eq!(st_off.get("neuron_refresh_runs"), Some(&JsonValue::Int(0)));
    assert_eq!(st_off.get("neuron_refresh_last_status").and_then(JsonValue::as_str), Some("disabled"));
    assert_eq!(st_off.get("neuron_refresh_last_ts"), Some(&JsonValue::Int(0)));
    assert!(!out_off.exists());

    // 2. Opt-in enabled: refreshes trace -> heatmap_v1.dat and updates daemon_state.json
    let state_on = s.path().join("on_state");
    let trace_on = s.path().join("trace_on.jsonl");
    let out_on = s.path().join("on_out/heatmap_v1.dat");
    fs::write(
        &trace_on,
        concat!(
            r#"{"id":"rs1","experts":[[0,4],[2,9]],"cluster":"rust-core"}"#, "\n",
            r#"{"id":"chat1","experts":[[0,1]]}"#, "\n"
        ),
    )
    .unwrap();
    fs::set_permissions(&trace_on, fs::Permissions::from_mode(0o600)).unwrap();

    let status_addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let r_on = Command::new(bin)
        .env_clear()
        .env("HOME", s.path())
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_STARTUP_LLM_URL", format!("http://{}", model.local_addr().unwrap()))
        .env("AUGUR_NEURON_REFRESH_ENABLE", "1")
        .env("AUGUR_NEURON_TRACE_PATH", &trace_on)
        .env("AUGUR_NEURON_HEATMAP_OUT", &out_on)
        .env("AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS", "10")
        .env("AUGUR_DAEMON_STATUS_BIND", status_addr.to_string())
        .args(["daemon", "start", "--tick-ms", "25", "--max-ticks", "1", "--state-dir"])
        .arg(&state_on)
        .output()
        .unwrap();
    assert!(r_on.status.success(), "{}", String::from_utf8_lossy(&r_on.stderr));
    let st_on = strict_json_parse(&fs::read_to_string(state_on.join("daemon_state.json")).unwrap()).unwrap();
    assert_eq!(st_on.get("neuron_refresh_runs"), Some(&JsonValue::Int(1)));
    assert_eq!(st_on.get("neuron_refresh_last_status").and_then(JsonValue::as_str), Some("ok"));
    assert!(st_on.get("neuron_refresh_last_ts").and_then(JsonValue::as_i64).unwrap_or(0) > 0);
    let written = fs::read(&out_on).unwrap();
    verify_augnidx1_format(&written);

    // 3. Corrupted trace fails cleanly inside daemon without crashing or overwriting prior heatmap
    fs::write(&trace_on, "{not json").unwrap();
    let r_bad = Command::new(bin)
        .env_clear()
        .env("HOME", s.path())
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_STARTUP_LLM_URL", format!("http://{}", model.local_addr().unwrap()))
        .env("AUGUR_NEURON_REFRESH_ENABLE", "1")
        .env("AUGUR_NEURON_TRACE_PATH", &trace_on)
        .env("AUGUR_NEURON_HEATMAP_OUT", &out_on)
        .args(["daemon", "start", "--tick-ms", "25", "--max-ticks", "1", "--state-dir"])
        .arg(&state_on)
        .output()
        .unwrap();
    assert!(r_bad.status.success(), "daemon crashed on bad trace: {}", String::from_utf8_lossy(&r_bad.stderr));
    let st_bad = strict_json_parse(&fs::read_to_string(state_on.join("daemon_state.json")).unwrap()).unwrap();
    assert_eq!(st_bad.get("neuron_refresh_last_status").and_then(JsonValue::as_str), Some("error"));
    assert_eq!(fs::read(&out_on).unwrap(), written);

    // 4. Verify UNIX STATUS exposes additive fields while HTTP /status preserves exact 11-key schema
    let status_addr2 = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let mut child = Command::new(bin)
        .env_clear()
        .env("HOME", s.path())
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_STARTUP_LLM_URL", format!("http://{}", model.local_addr().unwrap()))
        .env("AUGUR_NEURON_REFRESH_ENABLE", "1")
        .env("AUGUR_NEURON_TRACE_PATH", &trace_on)
        .env("AUGUR_NEURON_HEATMAP_OUT", &out_on)
        .env("AUGUR_DAEMON_STATUS_BIND", status_addr2.to_string())
        .args(["daemon", "start", "--tick-ms", "30", "--state-dir"])
        .arg(&state_on)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !state_on.join("daemon.sock").exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut sock = std::os::unix::net::UnixStream::connect(state_on.join("daemon.sock")).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    writeln!(sock, "STATUS").unwrap();
    let mut line = String::new();
    BufReader::new(sock).read_line(&mut line).unwrap();
    let rpc_json = strict_json_parse(&line).unwrap();
    assert!(rpc_json.get("neuron_refresh_runs").is_some());
    assert!(rpc_json.get("neuron_refresh_last_status").is_some());
    assert!(rpc_json.get("neuron_refresh_last_ts").is_some());

    let mut tcp = std::net::TcpStream::connect(status_addr2).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    tcp.write_all(b"GET /status HTTP/1.1\r\nHost: local\r\n\r\n").unwrap();
    let mut http_resp = String::new();
    tcp.read_to_string(&mut http_resp).unwrap();
    let http_body = http_resp.split_once("\r\n\r\n").unwrap().1;
    let http_json = strict_json_parse(http_body).unwrap();
    assert_eq!(http_json.as_obj().unwrap().len(), 11);

    let mut stop_sock = std::os::unix::net::UnixStream::connect(state_on.join("daemon.sock")).unwrap();
    writeln!(stop_sock, "STOP").unwrap();
    let _ = child.wait();
}

#[test]
fn rev2_regressions_alias_parent0300_strict_jsonl_and_config_cooldown() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("rev2_reg");
    std::env::set_var("AUG_READONLY_GATE", "0");

    // SNR-R1-02: exact and normalized trace/output aliasing refused in refresh_once and daemon hook
    let alias_trace = s.path().join("alias_obs.jsonl");
    let orig_obs = br#"{"id":"rs1","experts":[[2,3]]}"#;
    fs::write(&alias_trace, orig_obs).unwrap();
    fs::set_permissions(&alias_trace, fs::Permissions::from_mode(0o600)).unwrap();
    let orig_ino = fs::metadata(&alias_trace).unwrap().permissions().mode();
    let _ = orig_ino;
    for candidate in [
        alias_trace.clone(),
        s.path().join("./alias_obs.jsonl"),
        s.path().join("././alias_obs.jsonl"),
    ] {
        let cfg = NeuronRefreshConfig {
            enabled: true,
            trace_path: alias_trace.clone(),
            heatmap_out: candidate,
            min_interval_secs: 60,
        };
        assert!(refresh_once(&cfg).is_err(), "alias must be refused");
        assert_eq!(fs::read(&alias_trace).unwrap(), orig_obs);
    }

    // SNR-R1-04: mode 0300 parent fails before touching prior heatmap
    let ro_dir = s.path().join("ro0300");
    fs::create_dir(&ro_dir).unwrap();
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let prior_out = ro_dir.join("heatmap_v1.dat");
    let prior_bytes = build_heatmap_from_jsonl(r#"{"id":"math1","experts":[[1,2]]}"#).unwrap().0;
    fs::write(&prior_out, &prior_bytes).unwrap();
    fs::set_permissions(&prior_out, fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o300)).unwrap();
    let cfg_ro = NeuronRefreshConfig {
        enabled: true,
        trace_path: alias_trace.clone(),
        heatmap_out: prior_out.clone(),
        min_interval_secs: 60,
    };
    let pub_res = refresh_once(&cfg_ro);
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(pub_res.is_err(), "0300 output parent must fail before rename");
    assert_eq!(fs::read(&prior_out).unwrap(), prior_bytes);

    // SNR-R1-05: form-feed whitespace, signed \u+061 escape, and double-CR line cap bypass rejected
    let ff = format!("\x0c{}", std::str::from_utf8(orig_obs).unwrap());
    assert!(build_heatmap_from_jsonl(&ff).is_err());
    assert!(build_heatmap_from_jsonl(r#"{"id":"rs1","domain":"\u+061","experts":[[2,3]]}"#).is_err());
    let mut padded = std::str::from_utf8(orig_obs).unwrap().to_string();
    while padded.len() < 16_384 {
        padded.push(' ');
    }
    padded.push_str("\r\r\n");
    assert!(build_heatmap_from_jsonl(&padded).is_err());
    // Single CRLF terminator at exact 16,384-byte payload still accepted
    let mut exact_crlf = std::str::from_utf8(orig_obs).unwrap().to_string();
    while exact_crlf.len() < 16_384 {
        exact_crlf.push(' ');
    }
    exact_crlf.push_str("\r\n");
    assert!(build_heatmap_from_jsonl(&exact_crlf).is_ok());

    // SNR-R1-06: invalid config and symlinked trace respect cooldown instead of firing on every tick
    std::env::set_var("AUGUR_NEURON_REFRESH_ENABLE", "1");
    std::env::set_var("AUGUR_NEURON_TRACE_PATH", &alias_trace);
    std::env::set_var("AUGUR_NEURON_HEATMAP_OUT", &prior_out);
    std::env::set_var("AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS", "invalid");
    let mut lim_cfg = RefreshLimiter::new();
    assert_eq!(maybe_run_idle_refresh(&mut lim_cfg).status, RefreshStatus::Error);
    assert_eq!(maybe_run_idle_refresh(&mut lim_cfg).status, RefreshStatus::Cooldown);

    let sym_trace = s.path().join("sym_trace.jsonl");
    symlink(&alias_trace, &sym_trace).unwrap();
    std::env::set_var("AUGUR_NEURON_TRACE_PATH", &sym_trace);
    std::env::set_var("AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS", "30");
    let mut lim_sym = RefreshLimiter::new();
    assert_eq!(maybe_run_idle_refresh(&mut lim_sym).status, RefreshStatus::Error);
    assert_eq!(maybe_run_idle_refresh(&mut lim_sym).status, RefreshStatus::Cooldown);

    std::env::remove_var("AUGUR_NEURON_REFRESH_ENABLE");
    std::env::remove_var("AUGUR_NEURON_TRACE_PATH");
    std::env::remove_var("AUGUR_NEURON_HEATMAP_OUT");
    std::env::remove_var("AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS");
}

#[test]
fn rev3_bare_cr_line_cap_and_concurrent_cooperating_publishers() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("rev3_reg");
    std::env::set_var("AUG_READONLY_GATE", "0");

    // SNR-R2-03: bare trailing '\r' without '\n' counts toward MAX_TRACE_LINE_BYTES (16,384)
    let raw = r#"{"id":"rs1","experts":[[2,3]]}"#;
    let mut bare_cr = raw.to_string();
    while bare_cr.len() < 16_384 {
        bare_cr.push(' ');
    }
    bare_cr.push('\r');
    assert_eq!(bare_cr.len(), 16_385);
    assert!(build_heatmap_from_jsonl(&bare_cr).is_err(), "16384+bare CR must be rejected");

    let mut cr_inside_cap = raw.to_string();
    while cr_inside_cap.len() < 16_383 {
        cr_inside_cap.push(' ');
    }
    cr_inside_cap.push('\r');
    assert_eq!(cr_inside_cap.len(), 16_384);
    assert!(build_heatmap_from_jsonl(&cr_inside_cap).is_ok());

    // SNR-R2-01: cooperating concurrent publishers serialize cleanly without errors or lost cleanup
    let trace_a = s.path().join("trace_a.jsonl");
    let trace_b = s.path().join("trace_b.jsonl");
    let shared_out = s.path().join("heatmap_v1.dat");
    fs::write(&trace_a, br#"{"id":"rs1","experts":[[1,1]]}"#).unwrap();
    fs::write(&trace_b, br#"{"id":"math1","experts":[[2,2]]}"#).unwrap();
    fs::set_permissions(&trace_a, fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(&trace_b, fs::Permissions::from_mode(0o600)).unwrap();

    let cfg_a = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace_a,
        heatmap_out: shared_out.clone(),
        min_interval_secs: 60,
    };
    let cfg_b = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace_b,
        heatmap_out: shared_out.clone(),
        min_interval_secs: 60,
    };
    let h1 = std::thread::spawn(move || {
        for _ in 0..8 {
            assert_eq!(refresh_once(&cfg_a).unwrap().status, RefreshStatus::Ok);
        }
    });
    let h2 = std::thread::spawn(move || {
        for _ in 0..8 {
            assert_eq!(refresh_once(&cfg_b).unwrap().status, RefreshStatus::Ok);
        }
    });
    h1.join().unwrap();
    h2.join().unwrap();

    let final_bytes = fs::read(&shared_out).unwrap();
    verify_augnidx1_format(&final_bytes);
    let left: Vec<_> = fs::read_dir(s.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(left.is_empty(), "leftover temp files: {left:?}");
}

#[test]
fn rev4_persistent_flock_and_lock_collision_regressions() {
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("rev4_reg");
    std::env::set_var("AUG_READONLY_GATE", "0");

    // 1. SNR-R3-02: Trace positioned at lock path (with dead PID text) is refused without deletion
    let out = s.path().join("map");
    let lock = s.path().join(".map.publish.lock");
    fs::write(&lock, b"999999\n").unwrap();
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o600)).unwrap();
    let cfg_collide = NeuronRefreshConfig {
        enabled: true,
        trace_path: lock.clone(),
        heatmap_out: out.clone(),
        min_interval_secs: 60,
    };
    assert!(refresh_once(&cfg_collide).is_err());
    assert_eq!(fs::read(&lock).unwrap(), b"999999\n", "trace at lock path must never be deleted");
    assert!(!out.exists());

    // 2. SNR-R3-02: Symlink lock rejected without following or removing symlink
    let trace = s.path().join("valid_trace.jsonl");
    fs::write(&trace, br#"{"id":"rs1","experts":[[2,3]]}"#).unwrap();
    fs::set_permissions(&trace, fs::Permissions::from_mode(0o600)).unwrap();
    fs::remove_file(&lock).unwrap();
    let link_target = s.path().join("other");
    fs::write(&link_target, b"999999\n").unwrap();
    symlink(&link_target, &lock).unwrap();
    let cfg_valid = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace.clone(),
        heatmap_out: out.clone(),
        min_interval_secs: 60,
    };
    assert!(refresh_once(&cfg_valid).is_err());
    assert!(fs::symlink_metadata(&lock).unwrap().file_type().is_symlink());
    assert_eq!(fs::read(&link_target).unwrap(), b"999999\n");
    assert!(!out.exists());

    // 3. SNR-R3-02: FIFO lock rejected immediately via O_NONBLOCK + fstat S_ISREG without blocking
    fs::remove_file(&lock).unwrap();
    let mk = Command::new("mkfifo").arg(&lock).status().unwrap();
    assert!(mk.success());
    let t0 = Instant::now();
    assert!(refresh_once(&cfg_valid).is_err());
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "FIFO lock check blocked too long: {:?}",
        t0.elapsed()
    );
    assert!(fs::symlink_metadata(&lock).is_ok(), "FIFO must not be unlinked");
    fs::remove_file(&lock).unwrap();

    // 4. SNR-R3-01: Persistent flock ignores dead-PID text and serializes competing OS publishers safely
    let prior_raw = build_heatmap_from_jsonl(r#"{"id":"rs3","experts":[[1,2]]}"#).unwrap().0;
    fs::write(&out, &prior_raw).unwrap();
    fs::set_permissions(&out, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&lock, b"999999\n").unwrap();
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o600)).unwrap();

    // Hold kernel File::try_lock() from another open handle and verify refresh_once fails busy instead of unlinking
    let held = OpenOptions::new().read(true).open(&lock).unwrap();
    held.try_lock().unwrap();
    assert!(refresh_once(&cfg_valid).is_err(), "active kernel lock must block refresh");
    assert_eq!(fs::read(&out).unwrap(), prior_raw);
    assert_eq!(fs::read(&lock).unwrap(), b"999999\n");
    held.unlock().unwrap();
    drop(held);

    // After releasing kernel lock, refresh_once acquires lock cleanly without unlinking it
    assert_eq!(refresh_once(&cfg_valid).unwrap().status, RefreshStatus::Ok);
    assert_ne!(fs::read(&out).unwrap(), prior_raw);
    verify_augnidx1_format(&fs::read(&out).unwrap());
    assert!(lock.exists(), "persistent lock file must remain intact");
}

#[test]
fn rev5_unrelated_hardlink_refused_and_stale_backup_copy_allows_recovery() {
    use std::os::unix::fs::MetadataExt;
    let _g = ENV_LOCK.lock().unwrap();
    let s = Scratch::new("rev5_hl");
    std::env::set_var("AUG_READONLY_GATE", "0");

    let trace = s.path().join("trace.jsonl");
    let out = s.path().join("heatmap_v1.dat");
    let peer = s.path().join("unrelated_peer");
    fs::write(&trace, br#"{"id":"rs1","experts":[[2,3]]}"#).unwrap();
    fs::set_permissions(&trace, fs::Permissions::from_mode(0o600)).unwrap();
    let prior = build_heatmap_from_jsonl(r#"{"id":"math1","experts":[[0,1]]}"#).unwrap().0;
    fs::write(&out, &prior).unwrap();
    fs::set_permissions(&out, fs::Permissions::from_mode(0o600)).unwrap();

    // 1. Unrelated hard link to output must still be refused without mutating output or peer
    fs::hard_link(&out, &peer).unwrap();
    assert_eq!(fs::symlink_metadata(&out).unwrap().nlink(), 2);
    let cfg = NeuronRefreshConfig {
        enabled: true,
        trace_path: trace.clone(),
        heatmap_out: out.clone(),
        min_interval_secs: 60,
    };
    let err = refresh_once(&cfg).expect_err("unrelated hardlink must be refused");
    assert_eq!(err.code, "store_isolation_error");
    assert_eq!(fs::read(&out).unwrap(), prior);
    assert_eq!(fs::read(&peer).unwrap(), prior);
    assert_eq!(fs::symlink_metadata(&out).unwrap().nlink(), 2);

    // 2. Unrelated hard link to trace must also be refused
    fs::remove_file(&peer).unwrap();
    fs::hard_link(&trace, &peer).unwrap();
    assert!(refresh_once(&cfg).is_err());
    fs::remove_file(&peer).unwrap();

    // 3. Stale private 0600 backup copy from a killed publisher does not block fresh refresh
    let stale_bak = s.path().join(".heatmap_v1.dat.999999.1.bak.tmp");
    fs::write(&stale_bak, &prior).unwrap();
    fs::set_permissions(&stale_bak, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(fs::symlink_metadata(&out).unwrap().nlink(), 1);
    assert_eq!(refresh_once(&cfg).unwrap().status, RefreshStatus::Ok);
    let updated = fs::read(&out).unwrap();
    assert_ne!(updated, prior);
    verify_augnidx1_format(&updated);
    assert_eq!(fs::symlink_metadata(&out).unwrap().nlink(), 1);
    assert_eq!(fs::symlink_metadata(&out).unwrap().mode() & 0o777, 0o600);
}
