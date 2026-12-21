// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::io::{BufRead, BufReader};

pub const CHAT: &str = "/v1/chat/completions";
pub const PROBE: Duration = Duration::from_millis(250);

#[derive(Default)]
pub struct Head {
    pub line: String,
    pub size: Option<usize>,
    pub chunked: bool,
    pub mime: String,
    pub image_ack: Option<String>,
}
impl Head {
    pub fn status(&self) -> Result<u16> {
        let mut parts = self.line.split_whitespace();
        if !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) {
            return Err("protocol".into());
        }
        let code = parts.next().ok_or("status")?;
        if code.len() != 3
            || !code.bytes().all(|b| b.is_ascii_digit())
            || !(b'1'..=b'5').contains(&code.as_bytes()[0])
        {
            return Err("invalid status".into());
        }
        Ok(code.parse()?)
    }
}

fn line(input: &mut impl BufRead, limit: usize) -> Result<String> {
    let mut line = String::new();
    input.take(limit as u64).read_line(&mut line)?;
    if !line.ends_with("\r\n") {
        return Err("line limit or incomplete header".into());
    }
    line.truncate(line.len() - 2);
    Ok(line)
}

pub fn head(input: &mut impl BufRead) -> Result<Head> {
    let mut h = Head {
        line: line(input, 4096)?,
        ..Default::default()
    };
    let mut left = 16384;
    loop {
        let l = line(input, left)?;
        if l.is_empty() {
            break;
        }
        left -= l.len() + 2;
        let (key, v) = l.split_once(':').ok_or("header")?;
        if key.is_empty()
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
        {
            return Err("header name".into());
        }
        match key.to_ascii_lowercase().as_str() {
            "content-length" if h.size.is_none() && !h.chunked => {
                if !v.trim().bytes().all(|b| b.is_ascii_digit()) {
                    return Err("length".into());
                }
                h.size = Some(v.trim().parse()?);
            }
            "transfer-encoding"
                if h.size.is_none() && !h.chunked && v.trim().eq_ignore_ascii_case("chunked") =>
            {
                h.chunked = true
            }
            "transfer-encoding" | "content-length" => return Err("ambiguous framing".into()),
            "content-type" => {
                h.mime = v
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase()
            }
            "content-encoding" if !v.trim().eq_ignore_ascii_case("identity") => {
                return Err("encoding".into())
            }
            "x-augur-image" => {
                let ack = v.trim();
                if !ack.is_empty()
                    && ack.len() <= 64
                    && ack.bytes().all(|b| (0x21..=0x7e).contains(&b))
                {
                    h.image_ack = Some(ack.to_owned());
                }
            }
            _ => (),
        }
    }
    Ok(h)
}

pub fn chunk_size(input: &mut impl BufRead) -> Result<usize> {
    let l = line(input, 1024)?;
    let digits = l.split(';').next().unwrap_or_default();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid chunk size".into());
    }
    Ok(usize::from_str_radix(digits, 16)?)
}

// A partial upstream read is a complete downstream chunk, even during prefill.
// The terminal chunk is sent only after the source framing validates.
struct Chunks<'a, W>(&'a mut W);
impl<W: Write> Write for Chunks<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        write!(self.0, "{:x}\r\n", buf.len())?;
        self.0.write_all(buf)?;
        self.0.write_all(b"\r\n")?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}
pub fn relay(input: &mut impl BufRead, h: &Head, out: &mut impl Write) -> Result<()> {
    if let Some(size) = h.size {
        write!(out, "Content-Length: {size}\r\n\r\n")?;
        out.flush()?;
        transfer(input, h, out, usize::MAX)
    } else {
        out.write_all(b"Transfer-Encoding: chunked\r\n\r\n")?;
        out.flush()?;
        transfer(input, h, &mut Chunks(out), usize::MAX)?;
        out.write_all(b"0\r\n\r\n")?;
        out.flush()?;
        Ok(())
    }
}

// Copy each available read directly, even a partial HTTP chunk.
pub fn transfer(
    input: &mut impl BufRead,
    h: &Head,
    out: &mut impl Write,
    mut limit: usize,
) -> Result<()> {
    let mut buf = [0; 8192];
    loop {
        let mut left = if h.chunked {
            let n = chunk_size(input)?;
            if n == 0 {
                if !line(input, 2)?.is_empty() {
                    return Err("unexpected trailers".into());
                }
                return Ok(());
            }
            n
        } else {
            h.size.unwrap_or(usize::MAX)
        };
        while left != 0 {
            let n = input.read(&mut buf[..left.min(8192)])?;
            if n == 0 {
                if h.chunked || h.size.is_some() {
                    return Err("truncated response".into());
                }
                return Ok(());
            }
            limit = limit.checked_sub(n).ok_or("body too large")?;
            out.write_all(&buf[..n])?;
            out.flush()?;
            left -= n;
        }
        if !h.chunked {
            return Ok(());
        }
        if !line(input, 2)?.is_empty() {
            return Err("chunk terminator".into());
        }
    }
}
pub fn connect(addr: SocketAddr) -> Result<TcpStream> {
    let s = TcpStream::connect_timeout(&addr, PROBE)?;
    s.set_nodelay(true)?;
    s.set_write_timeout(Some(Duration::from_secs(5)))?;
    s.set_read_timeout(Some(Duration::from_secs(180)))?;
    Ok(s)
}

// Absolute deadline covers the entire health response including slow trickles.
struct Timed(TcpStream, Instant);
impl Read for Timed {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.set_read_timeout(Some(
            self.1
                .checked_duration_since(Instant::now())
                .ok_or(std::io::ErrorKind::TimedOut)?,
        ))?;
        self.0.read(buf)
    }
}
pub struct ProbeInfo {
    pub model: String,
    pub active_bytes_per_token: Option<u64>,
    pub tok_s_milli: Option<u64>,
}

pub fn probe(slot: usize, addr: SocketAddr, deadline: Instant) -> Result<ProbeInfo> {
    let mut s = connect(addr)?;
    s.set_write_timeout(Some(PROBE))?;
    write!(
        s,
        "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
    )?;
    let mut input = BufReader::new(Timed(s, deadline));
    let h = head(&mut input)?;
    if h.status()? != 200 {
        return Err("offline".into());
    }
    let mut body = Vec::new();
    transfer(&mut input, &h, &mut body, 16384)?;
    let parsed = parse(&body)?;
    let model = identity(slot, &parsed)?;
    let active_bytes_per_token = parsed
        .field("active_bytes_per_token")
        .and_then(|v| match v {
            Json::Number(s) => s.parse::<u64>().ok().filter(|&n| n > 0),
            _ => None,
        });
    let tok_s_milli = parsed
        .field("tok_s")
        .or_else(|| parsed.field("tok_per_sec"))
        .and_then(|v| match v {
            Json::Number(s) => s
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite() && *n >= 0.0)
                .map(|n| (n * 1000.0) as u64),
            _ => None,
        });
    Ok(ProbeInfo {
        model,
        active_bytes_per_token,
        tok_s_milli,
    })
}
pub fn post(mut s: &TcpStream, addr: SocketAddr, body: &str) -> Result<()> {
    write!(s,"POST {CHAT} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len())?;
    Ok(())
}
pub fn reply(out: &mut impl Write, status: &str, body: &str) -> Result<()> {
    write!(out,"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len())?;
    Ok(())
}
