// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::net::Ipv4Addr;

pub fn selftest() -> Result<()> {
    let cache = Cache::fixture()?;
    let c = cache.stitch("sample")?;
    if plan("hi", 2) != [0, 1, 2, 3]
        || plan("code", 4)[0] != 1
        || plan("hi", 32768)[0] != 2
        || plan_with_reason("hi", 2, true).0[0] != 1
        || c.count != 2
        || c.keys.len() != c.values.len()
        || c.keys[16..] == c.values[16..]
        || c.draft.is_empty()
        || identity(0, &json_model(NAMES[1])).is_ok()
    {
        return Err("selftest failed".into());
    }
    println!("SELFTEST_PASS");
    Ok(())
}
pub fn listen() -> Result<TcpListener> {
    Ok(TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?)
}
fn accept(listener: &TcpListener) -> Result<TcpStream> {
    let s = listener.accept()?.0;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.set_nodelay(true)?;
    Ok(s)
}

// Block after an incomplete HTTP chunk until the router shuts down the connection.
// A buffering proxy cannot pass this handshake.
pub fn fixture(listener: TcpListener) -> Result<Instant> {
    let mut health = accept(&listener)?;
    head(&mut BufReader::new(&health))?;
    http::reply(
        &mut health,
        "200 OK",
        r#"{"status":"ok","model":"gemma-4-26b"}"#,
    )?;
    let mut backend = accept(&listener)?;
    let mut reader = BufReader::new(&backend);
    let h = head(&mut reader)?;
    let mut body = Vec::new();
    transfer(&mut reader, &h, &mut body, 1 << 20)?;
    let req = parse(&body)?;
    if req.text("model") != Some(NAMES[0]) || req.field("stream") != Some(&Json::Bool(true)) {
        return Err("bad request".into());
    }
    backend.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n80\r\ndata: {\"choices\":[]}\n\n")?;
    if backend.read(&mut [0])? != 0 {
        return Err("expected close".into());
    }
    Ok(Instant::now())
}

pub fn stream(mut routes: Routes, cache: Cache) -> Result<(u64, u64, bool)> {
    let mock = if routes.iter().all(Option::is_none) {
        let listener = listen()?;
        routes[0] = Some(listener.local_addr()?);
        Some(thread::spawn(move || fixture(listener)))
    } else {
        None
    };
    let router = Router::new(routes, cache);
    let listener = listen()?;
    let addr = listener.local_addr()?;
    let worker = thread::spawn(move || -> Result<_> {
        let s = accept(&listener)?;
        let _ = router.handle(s);
        Ok((Instant::now(), router.stats.aborts.load(Relaxed)))
    });
    let client = http::connect(addr)?;
    let start = Instant::now();
    http::post(
        &client,
        addr,
        r#"{"messages":[{"role":"user","content":"sample"}],"stream":true,"max_tokens":64}"#,
    )?;
    let mut reader = BufReader::new(client);
    let h = head(&mut reader)?;
    if h.status()? != 200 || h.mime != "text/event-stream" {
        return Err("stream unavailable".into());
    }
    if h.chunked && http::chunk_size(&mut reader)? == 0 {
        return Err("empty stream".into());
    }
    let mut byte = [0];
    reader.read_exact(&mut byte)?;
    let first = micros(start);
    let closed = Instant::now();
    reader.get_ref().shutdown(Shutdown::Both)?;
    let (finish, aborts) = worker.join().map_err(|_| "worker")??;
    if aborts != 1 {
        return Err("stream completed before cancel".into());
    }
    let offline = mock.is_some();
    let end = if let Some(mock) = mock {
        if byte[0] != b'd' {
            return Err("unexpected first event".into());
        }
        mock.join().map_err(|_| "fixture")??
    } else {
        finish
    };
    Ok((
        first,
        end.duration_since(closed).as_micros() as u64,
        offline,
    ))
}
pub fn run(routes: Routes, dir: Option<&std::path::Path>) -> Result<()> {
    let cache = if dir.is_some() {
        Cache::load(dir)?
    } else {
        Cache::fixture()?
    };
    let queries = ["sample", "architecture", "sample record", "hello"];
    let mut hits = 0;
    const N: usize = 1000;
    let start = Instant::now();
    for i in 0..N {
        std::hint::black_box(plan(
            std::hint::black_box(queries[i % 4]),
            if i % 3 == 0 { 40000 } else { 16 },
        ));
    }
    let route = start.elapsed().as_nanos() as f64 / N as f64 / 1000.;
    let start = Instant::now();
    for i in 0..N {
        let c = std::hint::black_box(cache.stitch(queries[i % 4])?);
        hits += usize::from(!c.draft.is_empty());
    }
    let stitch = start.elapsed().as_nanos() as f64 / N as f64 / 1000.;
    let mut verified = 0;
    let mut proposed = 0;
    for (q, expected) in queries
        .into_iter()
        .zip([" continuation", " review", " archive", " world"])
    {
        let ctx = cache.stitch(q)?;
        proposed += ctx.draft.len();
        verified += cache.verify(q, &ctx.draft, expected.as_bytes());
    }
    let verified_rate = verified as f64 / proposed.max(1) as f64;
    let (first, abort, fixture) = stream(routes, cache)?;
    println!(
        r#"{{"fixture":{fixture},"iterations":{N},"route_us":{route:.3},"stitch_us":{stitch:.3},"draft_hits":{hits},"draft_hit_rate":{},"verified_bytes":{verified},"proposed_bytes":{proposed},"verified_rate":{verified_rate},"sse_first_byte_us":{first},"disconnect_abort_us":{abort}}}"#,
        hits as f64 / N as f64
    );
    Ok(())
}
