// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Mutex;

use augur::outreach::{
    evaluate_and_dispatch_locked, OUTREACH_LOCK_FILE,
    check_genuine_thought, is_quiet_hours_cst, strict_live_gate_open, validate_thread_id,
    ConsoleOutreachDispatcher, DispatchStatus, OutreachDelivery, OutreachPolicy, OutreachPriority,
    OutreachSignal, ProactiveOutreachGovernor, DEFAULT_OUTREACH_THREAD, OUTREACH_DISPATCH_LOG,
    OUTREACH_STATE_FILE,
};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn temp_dir(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!(
        "aug_outreach_test_{}_{}_{}",
        tag,
        std::process::id(),
        augur::security::now_unix_s()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    fs::set_permissions(&base, fs::Permissions::from_mode(0o700)).unwrap();
    base
}

fn daytime_ts() -> u64 {
    // 2026-12-19 20:00:00 UTC -> 14:00 CST (well outside quiet hours 23..07)
    1797710400
}

fn quiet_ts() -> u64 {
    // 2024-12-14 06:30:00 UTC -> 00:30 CST
    1734157800
}

#[test]
fn test_default_policy_is_human_friendly_and_dry_run() {
    let p = OutreachPolicy::default();
    assert_eq!(p.min_cooldown_s, 3600);
    assert_eq!(p.burst_cap, 2);
    assert_eq!(p.burst_window_s, 21600);
    assert_eq!(p.quiet_start_cst_hour, 23);
    assert_eq!(p.quiet_end_cst_hour, 7);
    assert!(!p.allow_paid_api);
    assert!(p.dry_run);
}

#[test]
fn test_strict_thread_id_validation() {
    assert!(validate_thread_id(&DEFAULT_OUTREACH_THREAD).is_ok());
    assert!(validate_thread_id(concat!("th", "r_abc123")).is_ok());
    for bad in [
        "",
        concat!("th", "r_short"),
        concat!("../th", "r_abcdef"),
        concat!("th", "r_abcdef;rm -rf /"),
        concat!("th", "r_ABCDEF12"),
        "thread_abcdef12",
        concat!("th", "r_abcdef12\n"),
        concat!("th", "r_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    ] {
        assert!(validate_thread_id(bad).is_err(), "should reject {bad:?}");
    }
}

#[test]
fn test_boilerplate_and_short_thoughts_suppressed_unless_urgent() {
    for bad in [
        "Sovereign monolith heartbeat",
        "heartbeat ok right now",
        "Status ok across services",
        "Finding inconclusive today",
        "nothing to report here",
        "routine check completed",
        "short note",
    ] {
        assert!(
            check_genuine_thought(bad, "discovery", OutreachPriority::Checkin).is_err(),
            "should suppress {bad:?}"
        );
    }
    assert!(check_genuine_thought(
        "Found a reproduced race in the HTTP half-close path with a clean regression test.",
        "discovery",
        OutreachPriority::Checkin
    )
    .is_ok());
    // Urgent security/host_health bypasses boilerplate/length filter
    assert!(check_genuine_thought(
        "Disk 95% full",
        "host_health",
        OutreachPriority::Urgent
    )
    .is_ok());
}

#[test]
fn test_quiet_hours_and_urgent_bypass() {
    assert!(is_quiet_hours_cst(quiet_ts(), 23, 7));
    assert!(!is_quiet_hours_cst(daytime_ts(), 23, 7));

    let gov = ProactiveOutreachGovernor::new(OutreachPolicy::default());
    let routine = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Spotted a clean speedup opportunity in the sentence chunker queue.".into(),
        fingerprint: "fp-routine".into(),
    };
    let d1 = gov.evaluate_signal(&routine, quiet_ts()).unwrap();
    assert!(!d1.allowed);
    assert_eq!(d1.reason, "quiet_hours_cst");

    let urgent = OutreachSignal {
        category: "security".into(),
        priority: OutreachPriority::Urgent,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Detected repeated failed auth checks on loopback proxy.".into(),
        fingerprint: "fp-sec".into(),
    };
    let d2 = gov.evaluate_signal(&urgent, quiet_ts()).unwrap();
    assert!(d2.allowed);
    assert_eq!(d2.reason, "urgent_quiet_hours_bypass");
}

#[test]
fn test_persistent_novelty_dedup_cooldown_and_burst_cap_across_restart() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    let dir = temp_dir("persist");
    let t0 = daytime_ts();

    let s1 = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Reproduced a timeout race in local request handling and verified a fix.".into(),
        fingerprint: "fp-1".into(),
    };
    let mut gov1 = ProactiveOutreachGovernor::load_from_state_dir(OutreachPolicy::default(), &dir).unwrap();
    let d1 = gov1.evaluate_signal(&s1, t0).unwrap();
    assert!(d1.allowed);
    gov1.record_delivered(&dir, &d1, t0).unwrap();
    assert!(dir.join(OUTREACH_STATE_FILE).is_file());

    // Simulate daemon restart by loading state fresh from disk
    let mut gov2 = ProactiveOutreachGovernor::load_from_state_dir(OutreachPolicy::default(), &dir).unwrap();
    // Same text (even with new fingerprint & different casing/spaces!) MUST be blocked forever by novelty hash
    let dup = OutreachSignal {
        category: "insight".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "  REPRODUCED a timeout race in local request handling and verified a fix.  ".into(),
        fingerprint: "fp-different".into(),
    };
    let d_dup = gov2.evaluate_signal(&dup, t0 + 7200).unwrap();
    assert!(!d_dup.allowed);
    assert_eq!(d_dup.reason, "duplicate_novelty_hash");

    // Different category, 30 min later (< 3600s cooldown) with same fp blocked
    let soon_fp = OutreachSignal {
        category: "insight".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Another completely new finding about buffer sizing during playback.".into(),
        fingerprint: "fp-1".into(),
    };
    let d_fp = gov2.evaluate_signal(&soon_fp, t0 + 1800).unwrap();
    assert!(!d_fp.allowed);
    assert_eq!(d_fp.reason, "duplicate_fingerprint_cooldown");

    // Same category 30 min later (< 3600s) blocked
    let soon_cat = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "A brand new finding in the audio ring buffer queue handling.".into(),
        fingerprint: "fp-2".into(),
    };
    let d_cat = gov2.evaluate_signal(&soon_cat, t0 + 1800).unwrap();
    assert!(!d_cat.allowed);
    assert_eq!(d_cat.reason, "category_cooldown");

    // 2nd distinct delivery 2 hours later succeeds (2/6h burst cap reached)
    let d2 = gov2.evaluate_signal(&soon_cat, t0 + 7200).unwrap();
    assert!(d2.allowed);
    gov2.record_delivered(&dir, &d2, t0 + 7200).unwrap();

    // 3rd delivery 4 hours after t0 MUST hit burst_cap_reached (2 per 21600s)
    let third = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Third distinct observation found during regression check run.".into(),
        fingerprint: "fp-3".into(),
    };
    let d3 = gov2.evaluate_signal(&third, t0 + 14400).unwrap();
    assert!(!d3.allowed);
    assert_eq!(d3.reason, "burst_cap_reached");

    // After 6h window rolls past t0, allowed again!
    let d4 = gov2.evaluate_signal(&third, t0 + 21601).unwrap();
    assert!(d4.allowed);

    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_fail_closed_readonly_gate_and_secret_redaction_and_argv_delivery() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");

    let dir = temp_dir("cmd");
    let capture = dir.join("captured_args.txt");
    let fake_bin = dir.join("fake-room-cli");
    fs::write(
        &fake_bin,
        format!(
            "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > '{}'\n",
            capture.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

    let fake_secret = ["sk", "-", "testsecretvalue1234567890abcdef"].concat();
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: format!("Found a stray token {fake_secret} while scanning offline logs."),
        fingerprint: "fp-cmd".into(),
    };
    let policy = OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    };
    let gov = ProactiveOutreachGovernor::new(policy);
    let dec = gov.evaluate_signal(&sig, daytime_ts()).unwrap();
    assert!(dec.allowed);
    assert!(!dec.scrubbed_summary.contains(&fake_secret));

    let disp = ConsoleOutreachDispatcher::with_delivery(
        OutreachDelivery::Command {
            bin: fake_bin.clone(),
            timeout_ms: 3000,
        },
        false,
        false,
    )
    .unwrap();

    // Gate=1 and gate="" MUST both fail closed!
    for val in ["1", "", " 0", "false"] {
        std::env::set_var("AUG_READONLY_GATE", val);
        assert!(!strict_live_gate_open(), "gate={val:?} must be closed");
        assert!(disp.dispatch_to_plane1(&dir, &dec).is_err());
        assert!(!capture.exists());
    }
    std::env::remove_var("AUG_READONLY_GATE");
    assert!(!strict_live_gate_open());
    assert!(disp.dispatch_to_plane1(&dir, &dec).is_err());

    // Exact "0" succeeds and passes fixed argv with redacted summary!
    std::env::set_var("AUG_READONLY_GATE", "0");
    assert!(strict_live_gate_open());
    let res = disp.dispatch_to_plane1(&dir, &dec).unwrap();
    assert_eq!(res.status, DispatchStatus::Delivered);
    assert!(res.delivered);
    assert!(res.persisted);
    let args: Vec<String> = fs::read_to_string(&capture)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(args.len(), 6);
    assert_eq!(args[0], "thread");
    assert_eq!(args[1], "tell");
    assert_eq!(args[2], *DEFAULT_OUTREACH_THREAD);
    assert_eq!(args[3], "--mode");
    assert_eq!(args[4], "queue");
    assert!(!args[5].contains(&fake_secret));
    assert!(args[5].contains("Found a stray token"));
    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_http_delivery_loopback_and_ssrf_block() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    // External URL MUST be rejected
    assert!(ConsoleOutreachDispatcher::new(
        Some("http://example.com/hook".into()),
        false,
        false
    )
    .is_err());
    assert!(ConsoleOutreachDispatcher::new(
        Some(concat!("http://169.254", ".169.254/latest/meta-data").into()),
        false,
        false
    )
    .is_err());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let n = sock.read(&mut buf).unwrap();
        let req = String::from_utf8_lossy(&buf[..n]).to_string();
        sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            .unwrap();
        req
    });

    let dir = temp_dir("http");
    let tok_file = dir.join("tok");
    let fake_tok = ["bearer", "_", "test_tok_987654"].concat();
    fs::write(&tok_file, &fake_tok).unwrap();
    fs::set_permissions(&tok_file, fs::Permissions::from_mode(0o600)).unwrap();

    let gov = ProactiveOutreachGovernor::new(OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    });
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Verified loopback HTTP outreach transport with token file auth.".into(),
        fingerprint: "fp-http".into(),
    };
    let dec = gov.evaluate_signal(&sig, daytime_ts()).unwrap();
    let disp = ConsoleOutreachDispatcher::with_delivery(
        OutreachDelivery::Http {
            url: format!("http://127.0.0.1:{}/v1/thread/tell", addr.port()),
            token_file: Some(tok_file),
            timeout_ms: 3000,
        },
        false,
        false,
    )
    .unwrap();
    let res = disp.dispatch_to_plane1(&dir, &dec).unwrap();
    assert!(res.delivered);
    assert!(dir.join(OUTREACH_DISPATCH_LOG).is_file());
    let req = handle.join().unwrap();
    assert!(req.starts_with("POST /v1/thread/tell HTTP/1.1\r\n"));
    assert!(req.contains(&format!("Authorization: Bearer {fake_tok}")));
    assert!(req.contains(&*DEFAULT_OUTREACH_THREAD));
    assert!(!res.payload.contains(&fake_tok));

    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_failed_delivery_does_not_persist_dedup_state() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    let dir = temp_dir("faildel");
    let bad_bin = dir.join("fail-room-cli");
    fs::write(&bad_bin, "#!/usr/bin/env bash\necho boom >&2\nexit 1\n").unwrap();
    fs::set_permissions(&bad_bin, fs::Permissions::from_mode(0o755)).unwrap();

    let policy = OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    };
    let gov = ProactiveOutreachGovernor::load_from_state_dir(policy, &dir).unwrap();
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Temporary delivery outage should not consume novelty hash.".into(),
        fingerprint: "fp-fail".into(),
    };
    let dec = gov.evaluate_signal(&sig, daytime_ts()).unwrap();
    let disp = ConsoleOutreachDispatcher::with_delivery(
        OutreachDelivery::Command {
            bin: bad_bin,
            timeout_ms: 3000,
        },
        false,
        false,
    )
    .unwrap();
    let res = disp.dispatch_to_plane1(&dir, &dec).unwrap();
    assert_eq!(res.status, DispatchStatus::DeliveryError);
    assert!(!res.delivered);
    assert!(res.persisted);
    assert!(!dir.join(OUTREACH_STATE_FILE).exists());

    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_po02_live_missing_adapter_returns_delivery_error_and_stays_retryable() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    let dir = temp_dir("po02");
    let policy = OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    };
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Missing transport must never report delivered in live mode.".into(),
        fingerprint: "fp-po02".into(),
    };
    let disp = ConsoleOutreachDispatcher::with_delivery(OutreachDelivery::None, false, false).unwrap();
    let (_dec, res) =
        evaluate_and_dispatch_locked(&dir, &policy, &sig, daytime_ts(), &disp, || true).unwrap();
    assert_eq!(res.status, DispatchStatus::DeliveryError);
    assert!(!res.delivered);
    assert!(!res.uncertain);
    assert_eq!(res.detail.as_deref(), Some("no_delivery_transport_configured"));
    // Retry eligibility preserved (state file not poisoned with novelty hash)
    let gov = ProactiveOutreachGovernor::load_from_state_dir(policy, &dir).unwrap();
    assert!(gov.evaluate_signal(&sig, daytime_ts() + 5).unwrap().allowed);

    // Dry-run with None remains available
    let dry_disp = ConsoleOutreachDispatcher::with_delivery(OutreachDelivery::None, false, true).unwrap();
    let dry_dec = gov.evaluate_signal(&sig, daytime_ts()).unwrap();
    assert_eq!(dry_disp.dispatch_to_plane1(&dir, &dry_dec).unwrap().status, DispatchStatus::DryRun);

    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_po03_concurrent_senders_serialized_deliver_once() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    let dir = temp_dir("po03");
    let calls = dir.join("calls.log");
    let bin = dir.join("capture-cli");
    fs::write(
        &bin,
        format!(
            "#!/usr/bin/env bash\necho hit >> '{}'\nsleep 0.15\n",
            calls.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();

    let policy = OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    };
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Concurrent outreach calls must serialize under outreach.lock.".into(),
        fingerprint: "fp-po03".into(),
    };
    let mut handles = Vec::new();
    let t0 = daytime_ts();
    for _ in 0..3 {
        let d = dir.clone();
        let b = bin.clone();
        let p = policy.clone();
        let s = sig.clone();
        handles.push(std::thread::spawn(move || {
            let disp = ConsoleOutreachDispatcher::with_delivery(
                OutreachDelivery::Command { bin: b, timeout_ms: 4000 },
                false,
                false,
            )
            .unwrap();
            evaluate_and_dispatch_locked(&d, &p, &s, t0, &disp, || true).unwrap().1
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let delivered = results.iter().filter(|r| r.delivered).count();
    let suppressed = results.iter().filter(|r| r.status == DispatchStatus::Suppressed).count();
    assert_eq!(delivered, 1, "expected exactly 1 delivered, got {delivered}");
    assert_eq!(suppressed, 2, "expected 2 suppressed, got {suppressed}");
    let hit_lines = fs::read_to_string(&calls).unwrap().lines().count();
    assert_eq!(hit_lines, 1, "adapter must run exactly once");
    assert!(dir.join(OUTREACH_LOCK_FILE).is_file());

    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_po04_audit_dir_blocks_before_send_zero_adapter_calls() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    let dir = temp_dir("po04");
    // Place a directory where outreach_dispatch.jsonl belongs (audit exact repro)
    fs::create_dir_all(dir.join(OUTREACH_DISPATCH_LOG)).unwrap();
    let calls = dir.join("calls.log");
    let bin = dir.join("capture-cli");
    fs::write(&bin, format!("#!/usr/bin/env bash\necho hit >> '{}'\n", calls.display())).unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();

    let policy = OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    };
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Unwritable audit path must refuse before invoking adapter.".into(),
        fingerprint: "fp-po04".into(),
    };
    let disp = ConsoleOutreachDispatcher::with_delivery(
        OutreachDelivery::Command { bin, timeout_ms: 3000 },
        false,
        false,
    )
    .unwrap();
    assert!(evaluate_and_dispatch_locked(&dir, &policy, &sig, daytime_ts(), &disp, || true).is_err());
    assert!(evaluate_and_dispatch_locked(&dir, &policy, &sig, daytime_ts() + 1, &disp, || true).is_err());
    assert!(!calls.exists(), "adapter must never run when audit destination is invalid");

    let _ = fs::remove_dir_all(&dir);
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}

#[test]
fn test_po06_fragmented_http_200_delivered_and_eof_is_uncertain_no_blind_retry() {
    let _guard = ENV_LOCK.lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    std::env::set_var("AUG_READONLY_GATE", "0");

    // 1. Split HTTP 200 across two TCP writes before status digits -> Delivered
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let _ = sock.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        let mut buf = [0u8; 4096];
        let n = sock.read(&mut buf).unwrap();
        assert!(n > 0);
        let req = String::from_utf8_lossy(&buf[..n]).to_string();
        assert!(req.contains("Idempotency-Key: "));
        let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        sock.write_all(&resp[..9]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(80));
        sock.write_all(&resp[9..]).unwrap();
    });
    let dir = temp_dir("po06-split");
    let policy = OutreachPolicy {
        dry_run: false,
        ..OutreachPolicy::default()
    };
    let sig = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Fragmented HTTP 200 status line must be buffered across reads.".into(),
        fingerprint: "fp-po06-ok".into(),
    };
    let disp = ConsoleOutreachDispatcher::new(
        Some(format!("http://127.0.0.1:{}/v1/thread/tell", addr.port())),
        false,
        false,
    )
    .unwrap();
    let (_dec, res) =
        evaluate_and_dispatch_locked(&dir, &policy, &sig, daytime_ts(), &disp, || true).unwrap();
    server.join().unwrap();
    assert_eq!(res.status, DispatchStatus::Delivered);
    assert!(res.delivered);
    let _ = fs::remove_dir_all(&dir);

    // 2. Partial/truncated HTTP response EOF after write -> DeliveryUncertain + pending retained (no blind retry)
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server2 = std::thread::spawn(move || {
        let (mut sock, _) = listener2.accept().unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf);
        let _ = sock.write_all(b"HTTP/1.1 ");
        // Drop immediately without completing status line
    });
    let dir2 = temp_dir("po06-eof");
    let sig2 = OutreachSignal {
        category: "discovery".into(),
        priority: OutreachPriority::Checkin,
        target_thread: DEFAULT_OUTREACH_THREAD.clone(),
        summary: "Truncated HTTP response must remain uncertain and block blind retry.".into(),
        fingerprint: "fp-po06-eof".into(),
    };
    let disp2 = ConsoleOutreachDispatcher::new(
        Some(format!("http://127.0.0.1:{}/v1/thread/tell", addr2.port())),
        false,
        false,
    )
    .unwrap();
    let (_dec2, res2) =
        evaluate_and_dispatch_locked(&dir2, &policy, &sig2, daytime_ts(), &disp2, || true).unwrap();
    server2.join().unwrap();
    assert_eq!(res2.status, DispatchStatus::DeliveryUncertain);
    assert!(!res2.delivered);
    assert!(res2.uncertain);

    // Second attempt MUST be suppressed with pending_delivery_uncertain (zero second TCP connection!)
    let (dec_retry, res_retry) =
        evaluate_and_dispatch_locked(&dir2, &policy, &sig2, daytime_ts() + 5, &disp2, || true).unwrap();
    assert!(!dec_retry.allowed);
    assert_eq!(dec_retry.reason, "pending_delivery_uncertain");
    assert_eq!(res_retry.status, DispatchStatus::Suppressed);
    let _ = fs::remove_dir_all(&dir2);

    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
}
