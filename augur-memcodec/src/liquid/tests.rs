// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
use super::*;
use std::io::Cursor;
const REQ: &str = r#"{"model":"auto","messages":[{"role":"user","content":"architecture"}],"temperature":0.1234567890123456789,"stream":false}"#;

#[test]
fn routes() {
    assert_eq!(plan("hello", 5), [0, 1, 2]);
    assert_eq!(plan("Explain the architecture", 30), [1, 0, 2]);
    assert_eq!(plan("coding", 32767), [1, 0, 2]);
    assert_eq!(plan("coding", 32768), [2, 0, 1]);
    let req = Request::new(REQ.as_bytes()).unwrap();
    assert_eq!(req.query, "architecture");
    assert!(!req.stream);
}
#[test]
fn policy() {
    for raw in [
        format!("{}:0", std::net::Ipv4Addr::new(0, 0, 0, 0)).as_str(),
        "[::]:0",
        format!("{}:53", std::net::Ipv4Addr::new(8, 8, 8, 8)).as_str(),
        "example.org:80",
        format!(
            "[{}]:53",
            std::net::Ipv4Addr::new(8, 8, 8, 8).to_ipv6_mapped()
        )
        .as_str(),
    ] {
        assert!(address(raw).is_err());
    }
    assert!(address(format!("[{}]:80", std::net::Ipv6Addr::from(0x1u128)).as_str()).is_ok());
    assert!(endpoint(format!("http://{}:80/v1", ["local", "host"].concat()).as_str()).is_ok());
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
        dir.join("event_corpus.jsonl"),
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
        ],
        Cache::fixture().unwrap(),
    );
    let data = unix_call(r, REQ);
    assert!(data.contains("X-Augur-Weight-Selected: gemma-4-26b"));
    assert!(data.contains("X-Augur-Kv-Pages: 2"));
    assert!(data.contains("X-Augur-Route-Us: "));
    assert!(data.ends_with(r#"{"choices":[]}"#));
    let r = Router::new([None; 3], Cache::load(None).unwrap());
    assert!(unix_call(r, REQ).contains("503 Service Unavailable"));
}
#[test]
fn stream_cancel() {
    let (_, us, _) = bench::stream([None; 3], Cache::fixture().unwrap()).unwrap();
    assert!(us < 500_000);
}
#[test]
fn silent_cancel() {
    let listener = bench::listen().unwrap();
    let r = Router::new(
        [None, Some(listener.local_addr().unwrap()), None],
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
        [None, Some(l.local_addr().unwrap()), None],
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
        [Some(l.local_addr().unwrap()), None, None],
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
    let (_, _, local) = bench::stream([Some(addr), None, None], Cache::fixture().unwrap()).unwrap();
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
        ],
        Cache::fixture().unwrap(),
    );
    assert!(unix_call(r, REQ).contains("X-Augur-Weight-Selected: gemma-4-26b"));
}

#[test]
fn explicit_model() {
    let r = Router::new(
        [Some(backend(0, "200 OK")), Some(backend(1, "200 OK")), None],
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
    assert!(address(format!("[{}%1]:0", std::net::Ipv6Addr::from(0x1u128)).as_str()).is_err());
    assert!(
        endpoint(format!("http://[{}%1]:80", std::net::Ipv6Addr::from(0x1u128)).as_str()).is_err()
    );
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
        [None, Some(l.local_addr().unwrap()), None],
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
