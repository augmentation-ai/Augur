// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::io::Cursor;
const REQ: &str = r#"{"model":"auto","messages":[{"role":"user","content":"architecture"}],"temperature":0.1234567890123456789,"stream":false}"#;

#[test]
fn routes() {
    assert_eq!(plan("hello", 5), [0, 1, 2, 3]);
    assert_eq!(plan("Explain the architecture", 30), [1, 0, 2, 3]);
    assert_eq!(plan("coding", 32767), [1, 0, 2, 3]);
    assert_eq!(plan("coding", 32768), [2, 0, 1, 3]);
    assert_eq!(plan_with_reason("hello", 5, false), ([0, 1, 2, 3], "general-pack"));
    assert_eq!(plan_with_reason("hello", 5, true), ([1, 0, 2, 3], "reasoning-code-pack"));
    // 1321-char monolith/system prefix + final user turn "hi" must measure final user turn separately.
    let prefix_req = format!(
        r#"{{"model":"auto","messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"hi"}}],"stream":false}}"#,
        "rust coding architecture ".repeat(53)
    );
    let parsed_prefix = Request::new(prefix_req.as_bytes()).unwrap();
    assert_eq!(parsed_prefix.query, "hi");
    assert!(parsed_prefix.total >= 1321);
    assert_eq!(
        plan_with_reason(&parsed_prefix.query, parsed_prefix.total, parsed_prefix.has_tools),
        ([0, 1, 2, 3], "general-pack")
    );
    assert!(identity(3, &json_model("gemma-4-e4b")).is_ok());
    assert!(identity(3, &json_model("gemma4-e4b")).is_ok());
    assert!(identity(3, &json_model("google/gemma-4-e4b-it")).is_ok());
    let req = Request::new(REQ.as_bytes()).unwrap();
    assert_eq!(req.query, "architecture");
    assert!(!req.stream);
}
#[test]
fn policy() {
    for raw in [
        "0.0.0.0:0",
        "[::]:0",
        concat!("8.8", ".8.8:53"),
        "example.org:80",
        "[::ffff:808:808]:53",
    ] {
        assert!(address(raw).is_err());
    }
    assert!(address("[::1]:80").is_ok());
    assert!(endpoint("http://localhost:80/v1").is_ok());
    for name in ["other", "vendor/gpt-oss-120b", "gpt-oss-120b-extra", "qwen"] {
        assert!(Request::new(REQ.replace("auto", name).as_bytes()).is_err());
        assert!(identity(1, &json_model(name)).is_err());
    }
    for raw in [
        r#"{"status":"ok"}"#,
        r#"{"busy":true,"model":"gpt-oss-120b"}"#,
        r#"{"status":"busy","model":"gpt-oss-120b"}"#,
        r#"{"model":"gpt-oss-120b","model_id":"other"}"#,
    ] {
        assert!(identity(1, &parse(raw.as_bytes()).unwrap()).is_err());
    }
    assert!(identity(1, &json_model("openai/gpt-oss-120b")).is_ok());
    assert!(identity(
        2,
        &json_model("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4")
    )
    .is_ok());
    assert!(identity(
        0,
        &parse(br#"{"runtime":"pure-rust-gemma4-moe-26b","ok":true}"#).unwrap()
    )
    .is_ok());
}
#[test]
fn framing() {
    assert!(head(&mut Cursor::new(
        b"POST / HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n"
    ))
    .is_err());
    assert!(parse(br#"{"stream":true,"str\u0065am":false}"#).is_err());
    let mut r = Cursor::new(
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n1\r\nd\r\n0\r\n\r\n",
    );
    let h = head(&mut r).unwrap();
    let mut v = vec![];
    transfer(&mut r, &h, &mut v, 4).unwrap();
    assert_eq!(v, b"abcd");
    assert!(Request::new(REQ.replace("false", "1").as_bytes()).is_err());
    let mut req = Request::new(
        REQ.replace("architecture", r#"a\nb\ud83d\ude03"#)
            .as_bytes(),
    )
    .unwrap();
    let encoded = req.encode(NAMES[1].into());
    assert!(encoded.contains("0.1234567890123456789"));
    assert_eq!(
        Request::new(encoded.as_bytes()).unwrap().query,
        "a\nb\u{1f603}"
    );
}
#[test]
fn pages() {
    let cache = Cache::fixture().unwrap();
    let ctx = cache.stitch("sample").unwrap();
    assert_eq!(ctx.count, 2);
    assert_eq!(ctx.values[16], 115.);
    assert_ne!(ctx.keys[16], ctx.values[16]);
    assert_eq!(ctx.draft[0], 32);
    assert_eq!(cache.verify("sample", &ctx.draft, b" continuation"), 8);
    assert_eq!(cache.verify("sample", &ctx.draft, b" mismatch"), 1);
    assert!(cache.stitch("ZZZ").unwrap().draft.is_empty());
}
#[test]
fn filters() {
    let dir = std::env::temp_dir().join(format!("planes-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(
        dir.join("identity-docset.jsonl"),
        r#"{"id":"a","text":"old"}
{"id":"b","text":"current identity","supersedes_id":"a"}
{"id":"c","text":"Stage 2 online check"}
"#,
    )
    .unwrap();
    std::fs::write(dir.join("episodes.jsonl"), r#"{"text":"lemon pie"}"#).unwrap();
    std::fs::write(
        dir.join("turns.jsonl"),
        r#"{"user_prompt":"how","assistant_reply":"today"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("distill_corpus.jsonl"),
        r#"{"prompt":"pear","spoken_reply":"green"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("unified_messagebus_distill.jsonl"),
        r#"{"prompt":"example","target":"sample"}"#,
    )
    .unwrap();
    let c = Cache::load(Some(&dir)).unwrap();
    assert_eq!(c.stripped, 1);
    assert_eq!(c.len(), 5);
    assert_eq!(c.stitch("unrelated").unwrap().count, 1);
    assert_eq!(c.stitch("lemon how green example").unwrap().count, 5);
    assert!(!c.stitch("lemon").unwrap().draft.is_empty());
    let input = dir.join("episodes.jsonl");
    std::fs::hard_link(&input, dir.join("link")).unwrap();
    assert!(Cache::load(Some(&dir)).is_err());
    std::fs::remove_file(&input).unwrap();
    std::os::unix::fs::symlink(dir.join("link"), input).unwrap();
    assert!(Cache::load(Some(&dir)).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
fn receive(s: &TcpStream) -> Vec<u8> {
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let mut r = BufReader::new(s);
    let h = head(&mut r).unwrap();
    let mut body = Vec::new();
    if h.size.is_some() {
        transfer(&mut r, &h, &mut body, 1 << 20).unwrap();
    }
    body
}
fn backend(slot: usize, status: &'static str) -> SocketAddr {
    let l = bench::listen().unwrap();
    let addr = l.local_addr().unwrap();
    thread::spawn(move || {
        let mut h = l.accept().unwrap().0;
        receive(&h);
        http::reply(
            &mut h,
            "200 OK",
            &format!(r#"{{"model":"{}"}}"#, NAMES[slot]),
        )
        .unwrap();
        let mut s = l.accept().unwrap().0;
        let body = receive(&s);
        assert_eq!(parse(&body).unwrap().text("model"), Some(NAMES[slot]));
        http::reply(&mut s, status, r#"{"choices":[]}"#).unwrap();
    });
    addr
}
fn unix_call(r: Router, body: &str) -> String {
    let (a, mut b) = UnixStream::pair().unwrap();
    b.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let t = thread::spawn(move || r.handle(a).unwrap());
    write!(
        b,
        "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut data = String::new();
    b.read_to_string(&mut data).unwrap();
    t.join().unwrap();
    data
}
#[test]
fn failover() {
    let r = Router::new(
        [
            Some(backend(0, "200 OK")),
            Some(backend(1, "429 Busy")),
            None,
            None,
        ],
        Cache::fixture().unwrap(),
    );
    let data = unix_call(r, REQ);
    assert!(data.contains("X-Augur-Weight-Selected: gemma-4-26b"));
    assert!(data.contains("X-Augur-Route-Reason: reasoning-code-pack"));
    assert!(data.contains("X-Augur-Failover: true"));
    assert!(data.contains("X-Augur-Active-Bytes-Per-Token: unknown"));
    assert!(data.contains("X-Augur-O1-Parity: false"));
    assert!(data.contains("X-Augur-Kv-Pages: 2"));
    assert!(data.contains("X-Augur-Route-Us: "));
    assert!(data.ends_with(r#"{"choices":[]}"#));
    let r = Router::new([None; 4], Cache::load(None).unwrap());
    assert!(unix_call(r, REQ).contains("503 Service Unavailable"));
}
#[test]
fn stream_cancel() {
    let (_, us, _) = bench::stream([None; 4], Cache::fixture().unwrap()).unwrap();
    assert!(us < 500_000);
}
#[test]
fn silent_cancel() {
    let listener = bench::listen().unwrap();
    let r = Router::new(
        [None, Some(listener.local_addr().unwrap()), None, None],
        Cache::fixture().unwrap(),
    );
    let (a, mut b) = UnixStream::pair().unwrap();
    let t = thread::spawn(move || r.handle(a));
    write!(
        b,
        "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{REQ}",
        REQ.len()
    )
    .unwrap();
    let mut h = listener.accept().unwrap().0;
    receive(&h);
    http::reply(&mut h, "200 OK", r#"{"model":"gpt-oss-120b"}"#).unwrap();
    let mut s = listener.accept().unwrap().0;
    receive(&s);
    drop(b);
    s.set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    assert_eq!(s.read(&mut [0]).unwrap(), 0);
    t.join().unwrap().unwrap();
}

#[test]
fn rejects_wrong_health() {
    let l = bench::listen().unwrap();
    let r = Router::new(
        [None, Some(l.local_addr().unwrap()), None, None],
        Cache::fixture().unwrap(),
    );
    let t = thread::spawn(move || {
        let mut h = l.accept().unwrap().0;
        receive(&h);
        http::reply(&mut h, "200 OK", r#"{"model":"unlisted"}"#).unwrap();
    });
    let data = unix_call(r, REQ);
    assert!(data.contains("503 Service Unavailable"));
    t.join().unwrap();
}
#[test]
fn slow_preferred() {
    let l = bench::listen().unwrap();
    let r = Router::new(
        [
            Some(backend(0, "200 OK")),
            Some(l.local_addr().unwrap()),
            None,
            None,
        ],
        Cache::fixture().unwrap(),
    );
    let data = unix_call(r, REQ);
    assert!(data.contains("X-Augur-Weight-Selected: gemma-4-26b"));
}
#[test]
fn sse_complete() {
    let l = bench::listen().unwrap();
    let router = Router::new(
        [Some(l.local_addr().unwrap()), None, None, None],
        Cache::fixture().unwrap(),
    );
    let t = thread::spawn(move || {
        let mut h = l.accept().unwrap().0;
        receive(&h);
        http::reply(&mut h, "200 OK", r#"{"model":"gemma-4-26b"}"#).unwrap();
        let mut b = l.accept().unwrap().0;
        receive(&b);
        b.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\ndata: 1\n\ndata: [DONE]\n\n").unwrap();
    });
    let data = unix_call(router, &REQ.replace("false", "true"));
    assert!(data.ends_with("0\r\n\r\n"));
    let mut input = Cursor::new(data.as_bytes());
    let h = head(&mut input).unwrap();
    let mut body = Vec::new();
    transfer(&mut input, &h, &mut body, 1024).unwrap();
    assert_eq!(body, b"data: 1\n\ndata: [DONE]\n\n");
    t.join().unwrap();
}

#[test]
fn configured_bench() {
    let l = bench::listen().unwrap();
    let addr = l.local_addr().unwrap();
    let t = thread::spawn(move || bench::fixture(l));
    let (_, _, local) = bench::stream([Some(addr), None, None, None], Cache::fixture().unwrap()).unwrap();
    assert!(!local);
    t.join().unwrap().unwrap();
}

#[test]
fn malformed_status() {
    let r = Router::new(
        [
            Some(backend(0, "200 OK")),
            Some(backend(1, "NOTANUM")),
            None,
            None,
        ],
        Cache::fixture().unwrap(),
    );
    assert!(unix_call(r, REQ).contains("X-Augur-Weight-Selected: gemma-4-26b"));
}

#[test]
fn explicit_model() {
    let r = Router::new(
        [Some(backend(0, "200 OK")), Some(backend(1, "200 OK")), None, None],
        Cache::fixture().unwrap(),
    );
    let data = unix_call(
        r,
        &REQ.replace("auto", "openai/gpt-oss-120b")
            .replace("architecture", "hello"),
    );
    assert!(data.contains("X-Augur-Weight-Selected: gpt-oss-120b"));
}

#[test]
fn scoped_address() {
    assert!(address("[::1%1]:0").is_err());
    assert!(endpoint("http://[::1%1]:80").is_err());
}
#[test]
fn signed_chunk() {
    let h = http::Head {
        chunked: true,
        ..Default::default()
    };
    assert!(transfer(
        &mut Cursor::new(b"+1\r\nx\r\n0\r\n\r\n"),
        &h,
        &mut Vec::new(),
        32
    )
    .is_err());
}

// Wait for the backend to enter prefill before delivering any extra input.
fn wire(response: &[u8], trailing: bool) -> String {
    let l = bench::listen().unwrap();
    let router = Router::new(
        [None, Some(l.local_addr().unwrap()), None, None],
        Cache::fixture().unwrap(),
    );
    let (a, mut b) = UnixStream::pair().unwrap();
    b.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let t = thread::spawn(move || router.handle(a));
    write!(
        b,
        "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{REQ}",
        REQ.len()
    )
    .unwrap();
    let mut health = l.accept().unwrap().0;
    receive(&health);
    http::reply(&mut health, "200 OK", r#"{"model":"gpt-oss-120b"}"#).unwrap();
    let mut s = l.accept().unwrap().0;
    receive(&s);
    if trailing {
        b.write_all(b"x").unwrap();
        s.set_read_timeout(Some(Duration::from_millis(60))).unwrap();
        let err = s.read(&mut [0]).unwrap_err();
        assert!(matches!(
            err.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ));
    }
    s.write_all(response).unwrap();
    drop(s);
    let mut data = String::new();
    b.read_to_string(&mut data).unwrap();
    let _ = t.join().unwrap();
    data
}
#[test]
fn trailing_input() {
    assert!(wire(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}", true).ends_with("{}"));
}
#[test]
fn truncated_length() {
    let data = wire(
        b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial",
        false,
    );
    assert!(data.contains("Content-Length: 100\r\n"));
    assert!(data.ends_with("partial"));
}
#[test]
fn truncated_chunk() {
    let data = wire(
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\npartial",
        false,
    );
    assert!(data.contains("Transfer-Encoding: chunked\r\n"));
    assert!(data.contains("partial"));
    assert!(!data.ends_with("0\r\n\r\n"));
}

#[test]
fn bounded_downstream() {
    let (a, _b) = UnixStream::pair().unwrap();
    a.timeouts(None).unwrap();
    assert!(a.read_timeout().unwrap().is_none());
    assert_eq!(a.write_timeout().unwrap(), Some(Duration::from_secs(10)));
}

#[test]
fn o1_liquid_telemetry_and_optional_fast_slot() {
    fn backend_with_bytes(slot: usize, active_bytes: Option<u64>) -> SocketAddr {
        let listener = bench::listen().unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            let mut h = listener.accept().unwrap().0;
            receive(&h);
            let extra = active_bytes
                .map(|b| format!(r#","active_bytes_per_token":{b}"#))
                .unwrap_or_default();
            let body = format!(r#"{{"model":"{}"{extra}}}"#, NAMES[slot]);
            http::reply(&mut h, "200 OK", &body).unwrap();
            if let Ok((mut s, _)) = listener.accept() {
                receive(&s);
                http::reply(&mut s, "200 OK", r#"{"choices":[]}"#).unwrap();
            }
        });
        addr
    }

    let r_ok = Router::new(
        [
            Some(backend(0, "200 OK")),
            Some(backend(1, "200 OK")),
            None,
            Some(backend_with_bytes(3, Some(16_777_216))),
        ],
        Cache::fixture().unwrap(),
    );
    let data = unix_call(
        r_ok,
        &REQ.replace("auto", "gemma-4-e4b")
            .replace("architecture", "hello"),
    );
    assert!(data.contains("X-Augur-Weight-Selected: gemma-4-e4b"));
    assert!(data.contains("X-Augur-Route-Reason: explicit-model"));
    assert!(data.contains("X-Augur-Active-Bytes-Per-Token: 16777216"));
    assert!(data.contains("X-Augur-O1-Parity: true"));

    let r_over = Router::new(
        [Some(backend_with_bytes(0, Some(67_108_864))), None, None, None],
        Cache::fixture().unwrap(),
    );
    let over_data = unix_call(r_over, &REQ.replace("architecture", "hello"));
    assert!(over_data.contains("X-Augur-Active-Bytes-Per-Token: 67108864"));
    assert!(over_data.contains("X-Augur-O1-Parity: false"));

    let r_stats = Router::new([Some(backend(0, "200 OK")), None, None, None], Cache::fixture().unwrap());
    let report = r_stats.report();
    assert!(report.contains(r#""uniform_o1_liquid_state":false"#));
    assert!(report.contains(r#""active_bytes_per_token":null"#));
    assert!(report.contains(r#""fast_tier_configured":false"#));
    assert!(report.contains(r#""gemma-4-e4b":0"#));
}

#[test]
fn fast_tier_routing_and_escalation() {
    // 1. Short casual turn with large system prefix routes to E4B fast tier when configured.
    assert_eq!(
        plan_for_routes("hi", 2000, false, true),
        ([3, 0, 1, 2], "fast-tier-pack")
    );
    // 2. Coding/reasoning or tools still escalate to 120B even when fast tier is configured.
    assert_eq!(
        plan_for_routes("refactor this rust function", 200, false, true),
        ([1, 0, 2, 3], "reasoning-code-pack")
    );
    assert_eq!(
        plan_for_routes("hi", 50, true, true),
        ([1, 0, 2, 3], "reasoning-code-pack")
    );
    // 3. Long general user query (>512 bytes) escalates to 26B general-pack.
    let long_q = "hello world ".repeat(50);
    assert!(long_q.len() > FAST_QUERY_MAX_BYTES);
    assert_eq!(
        plan_for_routes(&long_q, long_q.len(), false, true),
        ([0, 1, 2, 3], "general-pack")
    );
    // 4. End-to-end Router selects E4B on short chat turn with large system prompt.
    let r = Router::new(
        [
            Some(backend(0, "200 OK")),
            Some(backend(1, "200 OK")),
            None,
            Some(backend(3, "200 OK")),
        ],
        Cache::fixture().unwrap(),
    );
    let prefix_req = format!(
        r#"{{"model":"augur-liquid-core","messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"hey there"}}],"stream":false}}"#,
        "rust coding architecture ".repeat(60)
    );
    let data = unix_call(r, &prefix_req);
    assert!(data.contains("X-Augur-Weight-Selected: gemma-4-e4b"));
    assert!(data.contains("X-Augur-Route-Reason: fast-tier-pack"));
    assert!(data.contains("X-Augur-Failover: false"));

    // 5. Failover from busy E4B falls cleanly back to 26B.
    let r_fail = Router::new(
        [
            Some(backend(0, "200 OK")),
            None,
            None,
            Some(backend(3, "429 Busy")),
        ],
        Cache::fixture().unwrap(),
    );
    let fail_data = unix_call(r_fail, &prefix_req);
    assert!(fail_data.contains("X-Augur-Weight-Selected: gemma-4-26b"));
    assert!(fail_data.contains("X-Augur-Route-Reason: fast-tier-pack"));
    assert!(fail_data.contains("X-Augur-Failover: true"));
}

#[test]
fn overlay_cgnat_and_legacy_model_aliases() {
    for ok in [
        concat!("100.64", ".0.1:18440"),
        concat!("100.92", ".138.14:18441"),
        concat!("100.127", ".255.254:18439"),
        concat!("172.", "18", ".0.1:18439"),
        "127.0.0.1:18439",
    ] {
        assert!(address(ok).is_ok(), "expected {ok} accepted");
    }
    for bad in [
        concat!("100.63", ".255.254:18440"),
        concat!("100.128", ".0.1:18440"),
        concat!("8.8", ".8.8:18440"),
        "0.0.0.0:18439",
    ] {
        assert!(address(bad).is_err(), "expected {bad} rejected");
    }
    assert!(identity(0, &json_model("augur-gemma4-26b-a4b-pure-rust")).is_ok());
    assert!(identity(3, &json_model("augur-gemma4-e4b")).is_ok());
    let req = Request::new(
        REQ.replace("auto", "augur-gemma4-26b-a4b-pure-rust")
            .as_bytes(),
    )
    .unwrap();
    assert_eq!(req.preferred, Some(0));
}

#[test]
fn stale_socket_recovery_and_active_listener_protection() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!(
        "lc-sock-rec-{}-{}",
        std::process::id(),
        STAGE_SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir(&dir).unwrap();
    let sock = dir.join("liquid.sock");

    if security::enforce_readonly_gate().is_err() {
        assert!(bind_socket(sock.clone()).is_err());
        assert!(!dir.join("liquid.sock.lock").exists());
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    }

    // 1. Bind active socket and verify duplicate bind is refused without harming the live listener.
    let first = bind_socket(sock.clone()).unwrap();
    assert_eq!(
        std::fs::symlink_metadata(&sock).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(bind_socket(sock.clone()).is_err());
    // Original listener still accepts connections after duplicate refusal.
    let s_clone = sock.clone();
    let probe = thread::spawn(move || UnixStream::connect(&s_clone).is_ok());
    assert!(first.listener.accept().is_ok());
    assert!(probe.join().unwrap());

    // 2. Drop first instance (leaving stale socket on disk) -> second bind recovers cleanly.
    drop(first);
    assert!(std::fs::symlink_metadata(&sock).is_ok());
    let second = bind_socket(sock.clone()).unwrap();
    let s_clone2 = sock.clone();
    let probe2 = thread::spawn(move || UnixStream::connect(&s_clone2).is_ok());
    assert!(second.listener.accept().is_ok());
    assert!(probe2.join().unwrap());
    drop(second);

    // 3. Regular file and symlink at socket path are refused without unlinking or creating .lock.
    let reg = dir.join("regular.sock");
    std::fs::write(&reg, b"keep").unwrap();
    assert!(bind_socket(reg.clone()).is_err());
    assert_eq!(std::fs::read(&reg).unwrap(), b"keep");
    assert!(!dir.join("regular.sock.lock").exists());

    let link = dir.join("sym.sock");
    std::os::unix::fs::symlink(&reg, &link).unwrap();
    assert!(bind_socket(link.clone()).is_err());
    assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert!(!dir.join("sym.sock.lock").exists());

    // 4. Unlocked live listener (created without our .lock) is preserved and refused.
    let foreign = dir.join("foreign.sock");
    let foreign_listener = UnixListener::bind(&foreign).unwrap();
    assert!(bind_socket(foreign.clone()).is_err());
    let f_clone = foreign.clone();
    let probe3 = thread::spawn(move || UnixStream::connect(&f_clone).is_ok());
    assert!(foreign_listener.accept().is_ok());
    assert!(probe3.join().unwrap());
    drop(foreign_listener);

    // 5. Permissive pre-existing .lock (0644) is refused fail-closed.
    let bad_lock_sock = dir.join("badlock.sock");
    let bad_lock = dir.join("badlock.sock.lock");
    std::fs::write(&bad_lock, b"").unwrap();
    std::fs::set_permissions(&bad_lock, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(bind_socket(bad_lock_sock).is_err());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn visual_image_rgb_routing_and_ack_preservation() {
    fn visual_backend(
        slot: usize,
        emit_sse_ack: bool,
        hits: Arc<AtomicU64>,
    ) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let model = match slot {
            0 => "google/gemma-4-26B-A4B-it",
            3 => "google/gemma-4-e4b-it",
            _ => "openai/gpt-oss-120b",
        };
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream);
                let h = head(&mut reader).unwrap();
                let mut body = Vec::new();
                if let Some(sz) = h.size {
                    body.resize(sz, 0);
                    let _ = reader.read_exact(&mut body);
                }
                let mut s = reader.into_inner();
                if h.line.starts_with("GET /health ") {
                    let reply = format!(r#"{{"ok":true,"model":"{model}"}}"#);
                    let _ = http::reply(&mut s, "200 OK", &reply);
                    continue;
                }
                hits.fetch_add(1, Relaxed);
                let body_str = String::from_utf8_lossy(&body);
                if body_str.contains(r#""stream":true"#) {
                    let ack_hdr = if emit_sse_ack {
                        "X-Augur-Image: processed\r\n"
                    } else {
                        ""
                    };
                    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"blue\"}}]}\n\ndata: [DONE]\n\n";
                    let _ = write!(
                        s,
                        "HTTP/1.1 200 OK\r\n{ack_hdr}Content-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                    );
                } else {
                    let reply = if slot == 0 {
                        r#"{"image_processed":true,"choices":[{"message":{"content":"blue"}}]}"#
                    } else {
                        r#"{"choices":[{"message":{"content":"text"}}]}"#
                    };
                    let _ = http::reply(&mut s, "200 OK", reply);
                }
            }
        });
        addr
    }

    let g26_hits = Arc::new(AtomicU64::new(0));
    let e4b_hits = Arc::new(AtomicU64::new(0));
    let g26 = visual_backend(0, true, Arc::clone(&g26_hits));
    let e4b = visual_backend(3, false, Arc::clone(&e4b_hits));

    // 1. Short visual JSON request routes to 26B (never E4B) and preserves image_processed.
    let img_json = r#"{"model":"augur-liquid-core","messages":[{"role":"user","content":"What color is it?"}],"image_rgb":{"width":1,"height":1,"data":"AAAA"},"stream":false}"#;
    let resp_json = unix_call(
        Router::new([Some(g26), None, None, Some(e4b)], Cache::fixture().unwrap()),
        img_json,
    );
    assert!(resp_json.contains("HTTP/1.1 200 OK"));
    assert!(resp_json.contains("X-Augur-Weight-Selected: gemma-4-26b"));
    assert!(resp_json.contains("X-Augur-Route-Reason: visual-pack"));
    assert!(resp_json.contains(r#""image_processed":true"#));
    assert_eq!(g26_hits.load(Relaxed), 1);
    assert_eq!(e4b_hits.load(Relaxed), 0);

    // 2. Short visual SSE request routes to 26B and preserves X-Augur-Image: processed header.
    let img_sse = img_json.replace(r#""stream":false"#, r#""stream":true"#);
    let resp_sse = unix_call(
        Router::new([Some(g26), None, None, Some(e4b)], Cache::fixture().unwrap()),
        &img_sse,
    );
    assert!(resp_sse.contains("HTTP/1.1 200 OK"));
    assert!(resp_sse.contains("X-Augur-Image: processed\r\n"));
    assert!(resp_sse.contains("X-Augur-Weight-Selected: gemma-4-26b"));
    assert_eq!(g26_hits.load(Relaxed), 2);
    assert_eq!(e4b_hits.load(Relaxed), 0);

    // 3. Text-only control still routes to E4B fast tier.
    let txt_req = r#"{"model":"augur-liquid-core","messages":[{"role":"user","content":"What color is it?"}],"stream":false}"#;
    let resp_txt = unix_call(
        Router::new([Some(g26), None, None, Some(e4b)], Cache::fixture().unwrap()),
        txt_req,
    );
    assert!(resp_txt.contains("X-Augur-Weight-Selected: gemma-4-e4b"));
    assert_eq!(e4b_hits.load(Relaxed), 1);

    // 4. Visual request with 26B absent does NOT fail over to E4B -> 503.
    let resp_no26 = unix_call(
        Router::new([None, None, None, Some(e4b)], Cache::fixture().unwrap()),
        img_json,
    );
    assert!(resp_no26.contains("503 Service Unavailable"));
    assert_eq!(e4b_hits.load(Relaxed), 1);

    // 5. Explicit non-visual model with image_rgb -> 400 Bad Request.
    let img_explicit_e4b = img_json.replace("augur-liquid-core", "gemma-4-e4b");
    let resp_bad_model = unix_call(
        Router::new([Some(g26), None, None, Some(e4b)], Cache::fixture().unwrap()),
        &img_explicit_e4b,
    );
    assert!(resp_bad_model.contains("400 Bad Request"));

    // 6. Visual SSE backend omitting X-Augur-Image: processed is refused (503).
    let no_ack_hits = Arc::new(AtomicU64::new(0));
    let g26_no_ack = visual_backend(0, false, no_ack_hits);
    let resp_no_ack = unix_call(
        Router::new([Some(g26_no_ack), None, None, Some(e4b)], Cache::fixture().unwrap()),
        &img_sse,
    );
    assert!(resp_no_ack.contains("503 Service Unavailable"));
}

#[test]
fn busy_legacy_socket_full_backlog_fails_fast() {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    if security::enforce_readonly_gate().is_err() {
        return;
    }
    const AF_UNIX: i32 = 1;
    const SOCK_STREAM: i32 = 1;
    const SOCK_NONBLOCK: i32 = 0o4000;
    const SOCK_CLOEXEC: i32 = 0o2000000;
    #[repr(C)]
    struct SockAddrUn {
        sun_family: u16,
        sun_path: [u8; 108],
    }
    extern "C" {
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn bind(sockfd: i32, addr: *const SockAddrUn, addrlen: u32) -> i32;
        fn listen(sockfd: i32, backlog: i32) -> i32;
        fn connect(sockfd: i32, addr: *const SockAddrUn, addrlen: u32) -> i32;
        fn close(fd: i32) -> i32;
    }

    let dir = std::env::temp_dir().join(format!(
        "lc-busy-backlog-{}-{}",
        std::process::id(),
        STAGE_SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir(&dir).unwrap();
    let sock = dir.join("busy.sock");
    let raw = CString::new(sock.as_os_str().as_bytes()).unwrap();
    let mut addr = SockAddrUn {
        sun_family: AF_UNIX as u16,
        sun_path: [0u8; 108],
    };
    addr.sun_path[..raw.as_bytes().len()].copy_from_slice(raw.as_bytes());
    let addrlen = (2 + raw.as_bytes().len() + 1) as u32;

    let srv_fd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0) };
    assert!(srv_fd >= 0);
    assert_eq!(unsafe { bind(srv_fd, &addr, addrlen) }, 0);
    assert_eq!(unsafe { listen(srv_fd, 1) }, 0);
    let orig_ino = std::fs::symlink_metadata(&sock).unwrap().ino();

    // Saturate the accept queue without accepting any connection.
    let mut clients = Vec::new();
    for _ in 0..64 {
        let cfd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
        assert!(cfd >= 0);
        let rc = unsafe { connect(cfd, &addr, addrlen) };
        if rc == 0 {
            clients.push(cfd);
        } else {
            unsafe { close(cfd); }
            break;
        }
    }
    assert!(!clients.is_empty());

    // Duplicate bind_socket MUST fail promptly (<250ms) and preserve the listener inode.
    let t0 = Instant::now();
    assert!(bind_socket(sock.clone()).is_err());
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "bind_socket hung for {:?} on busy legacy socket",
        t0.elapsed()
    );
    assert_eq!(std::fs::symlink_metadata(&sock).unwrap().ino(), orig_ino);

    for cfd in clients {
        unsafe { close(cfd); }
    }
    unsafe { close(srv_fd); }
    std::fs::remove_dir_all(&dir).unwrap();
}
