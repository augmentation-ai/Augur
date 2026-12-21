// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Regression tests for augur-monolith-security-hardening-01-20261219.

use augur::daemon::{serve_unix_socket_once_or_until_stop, DaemonCoordinator};
use augur::mesh::peer::{endpoint, Pool};
use augur::outreach::TurnCheckpointEmitter;
use augur::sandbox::sandbox_test;
use augur::security::{
    is_readonly_gated, read_regular_nofollow, strict_json_parse, validate_endpoint_ssrf_safe,
    JsonValue,
};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut b = [0u8; 8];
    use std::io::Read as _;
    fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut b)
        .unwrap();
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    let dir = std::env::temp_dir().join(format!("aug-sec-hard-{tag}-{hex}"));
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

#[test]
fn sec_t2_009_peer_empty_dispatch_and_cgnat_boundaries() {
    let seed = [7u8; 32];
    let seed_hex: String = seed.iter().map(|x| format!("{x:02x}")).collect();
    let cfg = format!(r#"{{"role":"contributor","seed":"{seed_hex}","peers":[]}}"#);
    let pool = Pool::parse(&cfg).expect("empty peer pool parses");
    assert!(pool.dispatch("hello").is_none(), "must not panic on empty peers");

    assert!(endpoint("127.0.0.1:8080").is_ok());
    assert!(endpoint(concat!("100.64", ".0.1:8080")).is_ok());
    assert!(endpoint(concat!("100.127", ".255.254:8080")).is_ok());
    assert!(endpoint(concat!("100.64", ".0.0:8080")).is_err(), "CGNAT network addr rejected");
    assert!(
        endpoint(concat!("100.127", ".255.255:8080")).is_err(),
        "CGNAT broadcast addr rejected"
    );
}

#[test]
fn sec_r4_strict_json_parse_linear_utf8_and_rfc8259_numbers() {
    let big_str = format!(r#"{{"s":"{}"}}"#, "a".repeat(32_768));
    let small_str = format!(r#"{{"s":"{}"}}"#, "a".repeat(4_096));

    let t0 = Instant::now();
    let v_small = strict_json_parse(&small_str).expect("small JSON parses");
    let d_small = t0.elapsed().max(Duration::from_nanos(1));

    let t1 = Instant::now();
    let v_big = strict_json_parse(&big_str).expect("32 KiB JSON parses");
    let d_big = t1.elapsed();

    assert_eq!(v_small.get("s").and_then(JsonValue::as_str).unwrap().len(), 4_096);
    assert_eq!(v_big.get("s").and_then(JsonValue::as_str).unwrap().len(), 32_768);
    assert!(
        d_big < Duration::from_millis(50),
        "32 KiB string parse took too long: {d_big:?} (small={d_small:?})"
    );

    // Invalid RFC 8259 numbers must fail closed.
    for bad in ["0001", "-01", "01.5", "1.", "1e", "1e+", "1e-", "-.5"] {
        assert!(strict_json_parse(bad).is_err(), "expected error for {bad}");
    }
    // Valid RFC 8259 numbers continue to parse cleanly.
    assert_eq!(strict_json_parse("0").unwrap(), JsonValue::Int(0));
    assert_eq!(strict_json_parse("-0").unwrap(), JsonValue::Int(0));
    assert_eq!(strict_json_parse("42").unwrap(), JsonValue::Int(42));
    assert!(matches!(strict_json_parse("0.5").unwrap(), JsonValue::Float(_)));
    assert!(matches!(
        strict_json_parse("1.25e-3").unwrap(),
        JsonValue::Float(_)
    ));
}

#[test]
fn sec_r4_read_regular_nofollow_bare_relative_not_isolation_error() {
    let err = read_regular_nofollow(Path::new("nonexistent_bare_relative_sec_test.txt"))
        .expect_err("missing bare relative file returns error");
    assert_eq!(
        err.code, "open_failed",
        "bare relative filename must not fail with store_isolation_error (got {}: {})",
        err.code, err.detail
    );
}

#[test]
fn sec_r4_ssrf_rejects_dot_local_cgnat_edges_and_ula() {
    for bad in [
        "http://metadata.local:8080",
        concat!("http://100.64", ".0.0:8080"),
        concat!("http://100.127", ".255.255:8080"),
        concat!("http://[fd", "00::1]:8080"),
    ] {
        assert!(
            validate_endpoint_ssrf_safe(bad, false).is_err(),
            "expected SSRF block (paid=false) for {bad}"
        );
        assert!(
            validate_endpoint_ssrf_safe(bad, true).is_err(),
            "expected SSRF block (paid=true) for {bad}"
        );
    }
    for ok in [
        "http://127.0.0.1:8080",
        concat!("http://100.64", ".0.1:8080"),
        "http://[::1]:8080",
    ] {
        assert!(
            validate_endpoint_ssrf_safe(ok, false).is_ok(),
            "expected loopback/usable-CGNAT allowed for {ok}"
        );
    }
}

#[test]
fn sec_r4_checkpoint_allows_prose_quoted_colon_but_rejects_json() {
    let mut emitter = TurnCheckpointEmitter::new("turn-sec", 0, 10);
    let ok = emitter
        .emit(r#"Update: user asked for "status": green today"#, 100)
        .expect("prose with quoted colon must succeed");
    assert!(ok.is_some());

    assert!(emitter.emit(r#"{"status":"green"}"#, 101).is_err());
    assert!(emitter.emit(r#"prefix {"status":"green"}"#, 102).is_err());
}

#[test]
fn sec_t2_005_sandbox_test_hardened_env_and_rlimits() {
    if is_readonly_gated() {
        let dir = temp_dir("sbx-ro");
        let err = sandbox_test(&dir, "python3", &["-V".to_string()], None)
            .expect_err("AUG_READONLY_GATE must refuse sandbox_test");
        assert_eq!(err.exit_code, 64);
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let dir = temp_dir("sbx");
    let script = dir.join("check_env.py");
    fs::write(
        &script,
        "import os, resource\n\
         print('PATH=' + os.environ.get('PATH', ''))\n\
         print('GATE=' + os.environ.get('AUG_READONLY_GATE', 'UNSET'))\n\
         print('CORE=' + str(resource.getrlimit(resource.RLIMIT_CORE)))\n\
         nnp = [l.strip() for l in open('/proc/self/status') if l.startswith('NoNewPrivs:')]\n\
         print('NNP=' + (nnp[0] if nnp else 'MISSING'))\n",
    )
    .unwrap();
    let res = sandbox_test(&dir, "python3", &["check_env.py".to_string()], Some(5_000))
        .expect("sandbox_test python3 check_env.py");
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(res.exit_code, Some(0), "stderr={}", res.stderr);
    assert!(res.stdout.contains("PATH=/usr/bin:/bin"), "stdout={}", res.stdout);
    assert!(
        res.stdout.contains("GATE=UNSET"),
        "child must not inherit forced AUG_READONLY_GATE=0: {}",
        res.stdout
    );
    assert!(
        res.stdout.contains("CORE=(0, 0)"),
        "RLIMIT_CORE must be 0: {}",
        res.stdout
    );
    assert!(
        res.stdout.contains("NoNewPrivs:\t1"),
        "PR_SET_NO_NEW_PRIVS must be 1: {}",
        res.stdout
    );
}

#[test]
fn sec_t2_006_daemon_socket_mode_and_bounded_line() {
    if is_readonly_gated() {
        let dir = temp_dir("daemon-ro");
        let coord = DaemonCoordinator::new();
        let err = serve_unix_socket_once_or_until_stop(&dir, coord, 1)
            .expect_err("AUG_READONLY_GATE must refuse socket server");
        assert_eq!(err.exit_code, 64);
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let dir = temp_dir("daemon");
    let coord = DaemonCoordinator::new();
    let server_dir = dir.clone();
    let server_coord = coord.clone();
    let handle = thread::spawn(move || serve_unix_socket_once_or_until_stop(&server_dir, server_coord, 2));

    let sock = dir.join("daemon.sock");
    let deadline = Instant::now() + Duration::from_secs(3);
    while !sock.exists() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    let mode = fs::symlink_metadata(&sock).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "daemon.sock must be 0600");

    // 1. Oversized line must be rejected cleanly (bounded at 4096 bytes).
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let big = format!("{}\n", "x".repeat(5_000));
        s.write_all(big.as_bytes()).unwrap();
        let mut line = String::new();
        BufReader::new(&s).read_line(&mut line).unwrap();
        assert!(line.contains("line_too_long"), "got: {line}");
    }

    // 2. Same-UID WAKE succeeds.
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s.write_all(b"WAKE\n").unwrap();
        let mut line = String::new();
        BufReader::new(&s).read_line(&mut line).unwrap();
        assert!(line.contains("\"preempted\":true"), "got: {line}");
    }

    handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&dir);
}
