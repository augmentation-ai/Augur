// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
//! Chat ingress for loopback and private IPv4. Mesh peers require explicit selection.
use augur_moe_mmap::mesh::endpoint;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead, BufReader, ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, RwLock,
    },
    time::{Duration, Instant},
};
type Result<T> = io::Result<T>;
type Object = BTreeMap<String, JsonValue>;

#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s),
            _ => None,
        }
    }
    #[cfg(test)]
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Num(s) if !s.contains(['.', 'e', 'E']) => {
                s.parse::<i64>().ok().filter(|&v| v >= 0).map(|v| v as u64)
            }
            _ => None,
        }
    }
    #[cfg(test)]
    fn as_num_str(&self) -> Option<&str> {
        match self {
            JsonValue::Num(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Num(s) => s.parse::<f64>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Obj(o) => Some(o),
            _ => None,
        }
    }
    #[cfg(test)]
    fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_obj().and_then(|o| o.get(key))
    }
    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }
    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Num(s) => out.push_str(s),
            JsonValue::Str(s) => write_escaped_str(s, out),
            JsonValue::Arr(a) => {
                out.push('[');
                for (idx, item) in a.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Obj(o) => {
                out.push('{');
                for (idx, (k, v)) in o.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }
    fn parse_value(&mut self) -> Result<JsonValue> {
        check(self.depth <= 64)?;
        self.skip_ws();
        let first = *self.bytes.get(self.pos).ok_or_else(bad)?;
        match first {
            b'n' => {
                check(self.bytes[self.pos..].starts_with(b"null"))?;
                self.pos += 4;
                Ok(JsonValue::Null)
            }
            b't' => {
                check(self.bytes[self.pos..].starts_with(b"true"))?;
                self.pos += 4;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                check(self.bytes[self.pos..].starts_with(b"false"))?;
                self.pos += 5;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b'[' => {
                self.pos += 1;
                self.depth += 1;
                let mut arr = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Arr(arr));
                }
                loop {
                    arr.push(self.parse_value()?);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(JsonValue::Arr(arr));
                        }
                        _ => return Err(bad()),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.depth += 1;
                let mut map = BTreeMap::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Obj(map));
                }
                loop {
                    self.skip_ws();
                    check(self.bytes.get(self.pos) == Some(&b'"'))?;
                    let k = self.parse_string()?;
                    self.skip_ws();
                    check(self.bytes.get(self.pos) == Some(&b':'))?;
                    self.pos += 1;
                    let v = self.parse_value()?;
                    check(map.insert(k, v).is_none())?;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(JsonValue::Obj(map));
                        }
                        _ => return Err(bad()),
                    }
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(bad()),
        }
    }
    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            check(b >= 0x20)?;
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(bad)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let cp = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            check(
                                self.bytes.get(self.pos..).and_then(|rest| rest.get(..2))
                                    == Some(b"\\u"),
                            )?;
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            check((0xDC00..=0xDFFF).contains(&low))?;
                            let combined =
                                0x10000 + (((cp as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(bad)?;
                            out.push(ch);
                        } else {
                            check(!(0xDC00..=0xDFFF).contains(&cp))?;
                            let ch = char::from_u32(cp as u32).ok_or_else(bad)?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(bad()),
                }
            } else if b < 0x80 {
                let start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if nb < 0x20 || nb == b'"' || nb == b'\\' || nb >= 0x80 {
                        break;
                    }
                    self.pos += 1;
                }
                let ascii = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| bad())?;
                out.push_str(ascii);
            } else {
                let end = (self.pos + 4).min(self.bytes.len());
                let ch = match std::str::from_utf8(&self.bytes[self.pos..end]) {
                    Ok(s) => s.chars().next(),
                    Err(e) if e.valid_up_to() > 0 => {
                        std::str::from_utf8(&self.bytes[self.pos..self.pos + e.valid_up_to()])
                            .ok()
                            .and_then(|s| s.chars().next())
                    }
                    Err(_) => None,
                }
                .ok_or_else(bad)?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(bad())
    }
    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .bytes
            .get(self.pos..)
            .and_then(|rest| rest.get(..4))
            .ok_or_else(bad)?;
        check(slice.iter().all(u8::is_ascii_hexdigit))?;
        let s = std::str::from_utf8(slice).map_err(|_| bad())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| bad())
    }
    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                check(!matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')))?;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(bad()),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            check(matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')))?;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            check(matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')))?;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| bad())?;
        check(s.parse::<f64>().is_ok_and(f64::is_finite))?;
        Ok(JsonValue::Num(s.to_owned()))
    }
}

fn strict_json_parse(src: &str) -> Result<JsonValue> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    check(p.pos == p.bytes.len())?;
    Ok(val)
}
const CONNECT: Duration = Duration::from_millis(250);
const POLL: Duration = Duration::from_millis(40);
const COOLDOWN: Duration = Duration::from_secs(5);
const HEADER: usize = 16384;
const MAX_BODY: usize = 1 << 20;
const MAX_REPLY: usize = 16 << 20;
fn bad() -> io::Error {
    io::Error::new(ErrorKind::InvalidData, "invalid route or request")
}
fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(bad())
    }
}
fn address(raw: &str) -> Result<SocketAddr> {
    let a = endpoint(raw)?;
    check(
        a.to_string() == raw
            && !matches!(
                a.ip(),
                std::net::IpAddr::V4(ip) if matches!(
                    ip.octets(),
                    [100, 64, 0, 0] | [100, 127, 255, 255] | [100, 100, 100, 100] | [100, 100, 100, 200]
                )
            ),
    )?;
    Ok(a)
}
fn local(s: &str) -> Result<SocketAddr> {
    let a: SocketAddr = s.parse().map_err(|_| bad())?;
    check(a.port() != 0 && a.to_string() == s)?;
    let SocketAddr::V4(v4) = a else {
        return Err(bad());
    };
    let ip = v4.ip();
    // Without a subnet mask, conservatively exclude common subnet endpoints.
    check(
        *ip == std::net::Ipv4Addr::LOCALHOST
            || (ip.is_private() && !matches!(ip.octets()[3], 0 | 255)),
    )?;
    Ok(a)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Tier {
    Fast,
    General,
    Reasoning,
    Long,
}
use Tier::*;
impl Tier {
    const ALL: [Tier; 4] = [Fast, General, Reasoning, Long];
    fn idx(self) -> usize {
        match self {
            Fast => 0,
            General => 1,
            Reasoning => 2,
            Long => 3,
        }
    }
    fn telemetry_key(self) -> &'static str {
        match self {
            Fast => "fast",
            General => "gemma4",
            Reasoning => "gpt_oss",
            Long => "nemotron",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Fast => "gemma-4-e4b",
            General => "gemma-4-26b",
            Reasoning => "gpt-oss-120b",
            Long => "nemotron-3",
        }
    }
    fn model(self) -> &'static str {
        match self {
            Fast => "google/gemma-4-E4B-it",
            General => "google/gemma-4-26B-A4B-it",
            Reasoning => "openai/gpt-oss-120b",
            Long => "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        }
    }
    fn order(self) -> [Tier; 4] {
        match self {
            Fast => [Fast, General, Reasoning, Long],
            General => [General, Reasoning, Long, Fast],
            Reasoning => [Reasoning, General, Long, Fast],
            Long => [Long, Reasoning, General, Fast],
        }
    }
}

// A single background reader refreshes immutable maps. Requests never touch the file.
const REFRESH_INTERVAL: Duration = Duration::from_secs(30);
const HEATMAP_LIMIT: u64 = 1 << 20;
const DOMAINS: [&str; 7] = [
    "rust_systems",
    "code_math",
    "tool_json",
    "vision_multimodal",
    "long_doc",
    "chat_short",
    "general",
];
type Heatmap = BTreeMap<String, String>;

// The store calls its footer CRC, but covers every preceding byte, including
// the last newline, with FNV-1a 64. Never retry a failed store as legacy text.
fn checksum(body: &str) -> u64 {
    body.bytes().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

fn parse_store(raw: &str) -> Result<Heatmap> {
    fn number<T: std::str::FromStr>(field: &str) -> Result<T> {
        check(
            !field.is_empty()
                && field.bytes().all(|b| b.is_ascii_digit())
                && (field == "0" || !field.starts_with('0')),
        )?;
        field.parse().map_err(|_| bad())
    }

    let (body, footer) = raw.rsplit_once("CRC:").ok_or_else(bad)?;
    check(body.ends_with('\n') && footer == format!("{:016x}\n", checksum(body)))?;
    let records = body.strip_prefix("AUGNIDX1\n").ok_or_else(bad)?;
    let mut lines = records.split_terminator('\n').peekable();
    let mut previous = "";
    let mut count = 0;
    let mut map = Heatmap::new();
    while let Some(line) = lines.next() {
        let mut cols = line.split('\t');
        let (Some("D"), Some(domain), Some(table), Some(cluster), Some(hits), None) = (
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
        ) else {
            return Err(bad());
        };
        count += 1;
        let allowed = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
        check(
            count <= 64
                && domain > previous
                && domain.len() <= 32
                && domain.bytes().all(allowed)
                && table.strip_prefix("AUGNIDX1:") == Some(domain)
                && (cluster == "~"
                    || ((1..=48).contains(&cluster.len())
                        && cluster.bytes().all(|b| allowed(b) || b == b'-')))
                && number::<u64>(hits)? > 0,
        )?;
        previous = domain;
        let mut seen = BTreeSet::new();
        let mut last = None;
        let mut hints = Vec::new();
        while let Some(row) = lines.next_if(|row| row.starts_with("E\t")) {
            let mut fields = row.split('\t');
            let (Some("E"), Some(owner), Some(layer), Some(expert), Some(score), None) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                return Err(bad());
            };
            // The producer uses wider integers. The downstream header contract
            // only accepts byte-sized coordinates. Never truncate a value.
            let pair = (number::<u8>(layer)?, number::<u8>(expert)?);
            let rank = (std::cmp::Reverse(number::<u16>(score)?), pair);
            check(
                owner == domain
                    && seen.len() < 64
                    && seen.insert(pair)
                    && last.is_none_or(|old| old < rank),
            )?;
            last = Some(rank);
            hints.push(format!("{layer}:{expert}"));
        }
        check(!hints.is_empty())?;
        // A shared store can include domains the seven-way classifier never emits.
        if DOMAINS.contains(&domain) {
            map.insert(
                domain.to_owned(),
                format!("X-Augur-Prefetch-Experts: {}\r\n", hints.join(",")),
            );
        }
    }
    check(!map.is_empty())?;
    Ok(map)
}

fn parse_heatmap(raw: &str) -> Result<Heatmap> {
    check(raw.len() as u64 <= HEATMAP_LIMIT)?;
    if raw.starts_with("AUGNIDX1") {
        return parse_store(raw);
    }
    fn index(s: &str) -> Result<u8> {
        check(
            (1..=3).contains(&s.len())
                && s.bytes().all(|b| b.is_ascii_digit())
                && (s.len() == 1 || !s.starts_with('0')),
        )?;
        s.parse().map_err(|_| bad())
    }
    let mut map = Heatmap::new();
    let mut add = |domain: &str, hints: &str| -> Result<()> {
        check(DOMAINS.contains(&domain) && !map.contains_key(domain))?;
        let mut pairs = BTreeSet::new();
        for pair in hints.split(',') {
            let (layer, expert) = pair.split_once(':').ok_or_else(bad)?;
            check(pairs.len() < 64 && pairs.insert((index(layer)?, index(expert)?)))?;
        }
        // Every byte is now a decimal digit, colon or comma. Keep rank order.
        map.insert(
            domain.to_owned(),
            format!("X-Augur-Prefetch-Experts: {hints}\r\n"),
        );
        Ok(())
    };
    if raw.trim_start().starts_with('{') {
        let JsonValue::Obj(rows) = strict_json_parse(raw).map_err(|_| bad())? else {
            return Err(bad());
        };
        for (domain, value) in rows {
            match value {
                JsonValue::Str(hints) => add(&domain, &hints)?,
                JsonValue::Arr(pairs) if (1..=64).contains(&pairs.len()) => {
                    let hints = pairs
                        .iter()
                        .map(|p| p.as_str().filter(|s| !s.contains(',')).ok_or_else(bad))
                        .collect::<Result<Vec<_>>>()?;
                    add(&domain, &hints.join(","))?;
                }
                _ => return Err(bad()),
            }
        }
    } else {
        for row in raw.split_terminator('\n') {
            let (domain, hints) = row.split_once('=').ok_or_else(bad)?;
            add(domain, hints)?;
        }
    }
    check(!map.is_empty())?;
    Ok(map)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stamp {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

// Pin each directory component with O_NOFOLLOW. /proc/self/fd is also
// used to open the final component relative to that pinned parent.
fn parent(path: &std::path::Path) -> Result<std::fs::File> {
    use augur_gpt_oss_moe::security::O_NOFOLLOW_FLAG;
    use std::{
        fs::OpenOptions,
        os::unix::{fs::OpenOptionsExt, io::AsRawFd},
        path::{Component, PathBuf},
    };
    #[cfg(target_arch = "aarch64")]
    const O_DIRECTORY: i32 = 0o40000;
    #[cfg(not(target_arch = "aarch64"))]
    const O_DIRECTORY: i32 = 0o200000;
    const O_PATH: i32 = 0o10000000;
    let open = |p: PathBuf| {
        OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH | O_DIRECTORY | O_NOFOLLOW_FLAG)
            .open(p)
    };
    let mut dir = open(if path.is_absolute() { "/" } else { "." }.into())?;
    for part in path.parent().ok_or_else(bad)?.components() {
        match part {
            Component::RootDir | Component::CurDir => (),
            Component::Normal(name) => {
                dir = open(PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd())).join(name))?;
            }
            _ => return Err(bad()),
        }
    }
    Ok(dir)
}

fn load_heatmap(path: &str, old: Option<Stamp>) -> Result<Option<(Stamp, std::fs::File, Heatmap)>> {
    use augur_gpt_oss_moe::security::O_NOFOLLOW_FLAG;
    use std::{
        fs,
        os::unix::{
            fs::{MetadataExt, OpenOptionsExt},
            io::AsRawFd,
        },
        path::{Path, PathBuf},
    };
    const O_NONBLOCK: i32 = 0o4000;
    check(!path.ends_with('/') && !path.ends_with("/."))?;
    let path = Path::new(path);
    let leaf = path.file_name().ok_or_else(bad)?;
    let pinned =
        |dir: &fs::File| PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd())).join(leaf);
    let dir = parent(path)?;
    let name = pinned(&dir);
    let uid = fs::read_to_string("/proc/self/status")?
        .lines()
        .find_map(|s| s.strip_prefix("Uid:"))
        .and_then(|s| s.split_ascii_whitespace().nth(1)?.parse::<u32>().ok())
        .ok_or_else(bad)?;
    let stamp = |m: fs::Metadata| -> Result<Stamp> {
        check(
            m.is_file()
                && m.nlink() == 1
                && m.uid() == uid
                && m.mode() & 0o022 == 0
                && m.mode() & 0o400 != 0
                && (1..=HEATMAP_LIMIT).contains(&m.len()),
        )?;
        Ok(Stamp {
            dev: m.dev(),
            ino: m.ino(),
            size: m.len(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        })
    };
    let before = stamp(fs::symlink_metadata(&name)?)?;
    if old == Some(before) {
        return Ok(None);
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
        .open(name)?;
    check(stamp(file.metadata()?)? == before)?;
    let mut raw = String::new();
    (&file).take(HEATMAP_LIMIT + 1).read_to_string(&mut raw)?;
    check(raw.len() as u64 == before.size)?;
    let headers = parse_heatmap(&raw)?;
    let current = parent(path)?;
    check(
        stamp(file.metadata()?)? == before
            && stamp(fs::symlink_metadata(pinned(&current))?)? == before,
    )?;
    Ok(Some((before, file, headers)))
}

// Structured hints are accepted only in the opt-in mode. Never use any
// tool definitions to choose an endpoint or construct an HTTP header value.
fn structured_marker(key: &str, value: &JsonValue) -> bool {
    match key {
        "tools" | "functions" => value
            .as_arr()
            .is_some_and(|a| a.len() <= 128 && a.iter().all(|v| v.as_obj().is_some())),
        "response_format" | "json_schema" => value.as_obj().is_some(),
        "tool_choice" | "function_call" => value.as_obj().is_some() || value.as_str().is_some(),
        _ => false,
    }
}

#[derive(Default)]
struct Signals {
    tool: bool,
    rust: bool,
    code: bool,
}

impl Signals {
    fn scan(&mut self, text: &str) {
        let lower = text.to_ascii_lowercase();
        self.code |= lower.contains("\x60\x60\x60")
            || lower.contains("~~~")
            || lower.contains("=>")
            || lower.contains("==")
            || lower.contains("::")
            || (lower.bytes().any(|b| b.is_ascii_digit())
                && lower.contains(['+', '-', '*', '/', '=', '^', '%', '\u{00d7}', '\u{00f7}']));
        self.tool |= lower.contains("{\"") || lower.trim_start().starts_with(['{', '[']);
        self.code |= lower.contains('{');
        for word in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
            match word {
                "tool" | "tools" | "toolcall" | "toolcalls" | "json" | "schema" | "jsonschema"
                | "jsonl" => self.tool = true,
                "rust" | "rustc" | "cargo" | "rustup" | "rustfmt" | "clippy" | "borrowck"
                | "impl" | "crate" | "usize" | "u32" | "fn" => self.rust = true,
                "code" | "coding" | "debug" | "program" | "programming" | "python"
                | "javascript" | "typescript" | "cpp" | "java" | "sql" | "bash" | "def"
                | "function" | "algorithm" | "refactor" | "implement" | "compiler"
                | "traceback" | "patch" | "prove" | "proof" | "solve" | "calculate" | "math"
                | "maths" | "mathematics" | "equation" | "algebra" | "integral" | "derivative"
                | "sum" | "reason" | "reasoning" | "calculus" | "programmer" => self.code = true,
                _ => {}
            }
        }
    }
}

fn classify(body: &Object, user: &str, total: usize, visual: bool) -> (&'static str, &'static str) {
    let messages = body.get("messages").and_then(JsonValue::as_arr);
    // Never license early exit on an unexamined suffix, including old turns.
    if total > 2048 || messages.is_some_and(|m| m.len() > 64) {
        return (
            if visual {
                "vision_multimodal"
            } else {
                "long_doc"
            },
            "off",
        );
    }
    let mut signals = Signals {
        tool: body
            .iter()
            .any(|(key, value)| structured_marker(key, value)),
        ..Signals::default()
    };
    if let Some(messages) = messages {
        for message in messages {
            // Router::parse already validated every message in text().
            if let Some(m) = message.as_obj() {
                signals.tool |= m.get("role").and_then(JsonValue::as_str) == Some("tool");
                signals.scan(
                    m.get("content")
                        .and_then(JsonValue::as_str)
                        .unwrap_or_default(),
                );
            }
        }
    } else {
        signals.scan(user);
    }
    if visual {
        return (
            "vision_multimodal",
            if signals.tool || signals.rust || signals.code {
                "off"
            } else {
                "conservative"
            },
        );
    }
    if signals.tool {
        return ("tool_json", "off");
    }
    if signals.rust {
        return ("rust_systems", "off");
    }
    if signals.code {
        return ("code_math", "off");
    }
    if messages.is_none_or(|m| m.len() == 1)
        && user.len() <= 32
        && [
            "hi",
            "hello",
            "hey",
            "thanks",
            "thank you",
            "ok",
            "okay",
            "bye",
        ]
        .iter()
        .any(|s| {
            user.trim()
                .trim_end_matches(['!', '.'])
                .eq_ignore_ascii_case(s)
        })
    {
        return ("chat_short", "fast");
    }
    ("general", "conservative")
}

#[derive(Default)]
struct Snapshot {
    headers: Heatmap,
    stamp: Option<Stamp>,
    file: Option<std::fs::File>,
    reloads: u64,
    errors: u64,
}

#[derive(Default)]
struct Planner {
    path: Option<String>,
    snapshot: RwLock<Snapshot>,
    hits: AtomicU64,
    fallbacks: AtomicU64,
}
struct Flight {
    prefetch: String,
    domain: &'static str,
    policy: &'static str,
}
impl Planner {
    fn configured(path: String) -> Self {
        let planner = Self {
            path: Some(path),
            ..Self::default()
        };
        planner.refresh(true);
        planner
    }

    fn refresh(&self, startup: bool) {
        let Some(path) = &self.path else { return };
        let stamp = self
            .snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .stamp;
        // Parse and verify outside the lock. Only this monitor ever writes.
        let result = load_heatmap(path, stamp);
        let retired = {
            let mut state = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
            match result {
                Ok(Some((next, file, headers))) => {
                    state.stamp = Some(next);
                    let retired = state.file.replace(file);
                    state.headers = headers;
                    if !startup {
                        state.reloads = state.reloads.saturating_add(1);
                    }
                    retired
                }
                Ok(None) => None,
                Err(_) => {
                    state.errors = state.errors.saturating_add(1);
                    None
                }
            }
        };
        drop(retired);
    }

    fn monitor(&self, stop: std::sync::mpsc::Receiver<()>) {
        while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
            stop.recv_timeout(REFRESH_INTERVAL)
        {
            self.refresh(false);
        }
    }

    fn plan(&self, body: &Object, user: &str, total: usize, visual: bool) -> Flight {
        let (domain, policy) = classify(body, user, total, visual);
        // Own the selected header for all retries, even across a refresh.
        let snapshot = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
        let prefetch = match snapshot.headers.get(domain) {
            Some(header) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                header.clone()
            }
            None => {
                self.fallbacks.fetch_add(1, Ordering::Relaxed);
                String::new()
            }
        };
        Flight {
            prefetch,
            domain,
            policy,
        }
    }
}

struct Request {
    flight: Option<Flight>,
    body: JsonValue,
    peer: Option<SocketAddr>,
    tier: Tier,
    reason: &'static str,
    flexible: bool,
    stream: bool,
}
fn text(body: &Object) -> Result<(&str, usize)> {
    match (body.get("prompt"), body.get("messages")) {
        (Some(JsonValue::Str(s)), None) if !s.trim().is_empty() => Ok((s, s.len())),
        (None, Some(JsonValue::Arr(msgs))) if (1..=4096).contains(&msgs.len()) => {
            let mut last = None;
            let mut total = 0;
            for msg in msgs {
                let obj = msg.as_obj().ok_or_else(bad)?;
                check(obj.len() == 2)?;
                let role = obj
                    .get("role")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(bad)?;
                let s = obj
                    .get("content")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(bad)?;
                check(matches!(
                    role,
                    "system" | "developer" | "user" | "assistant" | "tool"
                ))?;
                if role == "user" {
                    last = Some(s);
                }
                total += s.len();
            }
            Ok((
                last.filter(|s| !s.trim().is_empty()).ok_or_else(bad)?,
                total,
            ))
        }
        _ => Err(bad()),
    }
}
fn automatic(user: &str, total: usize) -> (Tier, &'static str) {
    if total >= 32768 {
        return (Long, "long-context-pack");
    }
    let lower = user.to_ascii_lowercase();
    if lower.contains("\x60\x60\x60")
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| {
                matches!(
                    word,
                    "code"
                        | "coding"
                        | "debug"
                        | "function"
                        | "rust"
                        | "python"
                        | "javascript"
                        | "sql"
                        | "algorithm"
                        | "reason"
                        | "reasoning"
                        | "prove"
                        | "proof"
                        | "solve"
                        | "refactor"
                        | "implement"
                        | "compiler"
                        | "traceback"
                        | "patch"
                        | "math"
                        | "calculate"
                )
            })
    {
        (Reasoning, "reasoning-code-pack")
    } else if user.len() <= 512 {
        (Fast, "fast-tier-pack")
    } else {
        (General, "general-pack")
    }
}

#[derive(Default)]
struct TierMetrics {
    route_counts: AtomicU64,
    failover_counts: AtomicU64,
    ttfb_timeouts: AtomicU64,
    cooldown_until_ms: AtomicU64,
}

#[derive(Default)]
struct TierTelemetry {
    tiers: [TierMetrics; 4],
}

fn parse_upstream_ttfb_ms(raw: &str) -> Result<Duration> {
    check(!raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) && !raw.starts_with('0'))?;
    let ms = raw.parse::<u64>().map_err(|_| bad())?;
    check((100..=180_000).contains(&ms))?;
    Ok(Duration::from_millis(ms))
}

struct Router {
    planner: Option<Planner>,
    local: BTreeMap<Tier, SocketAddr>,
    peers: BTreeMap<String, SocketAddr>,
    failed: Mutex<BTreeMap<SocketAddr, Instant>>,
    upstream_ttfb: Option<Duration>,
    body_idle: Duration,
    started: Instant,
    telemetry: TierTelemetry,
}
impl Router {
    fn new(small: &str, large: &str, nodes: &str) -> Result<Self> {
        let mut peers = BTreeMap::new();
        let mut unique = BTreeSet::new();
        if !nodes.is_empty() {
            for pair in nodes.split(',') {
                let (name, addr) = pair.split_once('=').ok_or_else(bad)?;
                let addr = address(addr)?;
                check(
                    peers.len() < 16
                        && (1..=48).contains(&name.len())
                        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                        && unique.insert(addr)
                        && peers.insert(name.into(), addr).is_none(),
                )?;
            }
        }
        Ok(Self {
            local: BTreeMap::from([(General, local(small)?), (Reasoning, local(large)?)]),
            peers,
            planner: None,
            failed: Mutex::default(),
            upstream_ttfb: None,
            body_idle: Duration::from_secs(30),
            started: Instant::now(),
            telemetry: TierTelemetry::default(),
        })
    }
    fn parse(&self, raw: &[u8]) -> Result<Request> {
        let JsonValue::Obj(mut body) =
            strict_json_parse(std::str::from_utf8(raw).map_err(|_| bad())?).map_err(|_| bad())?
        else {
            return Err(bad());
        };
        let model = body.remove("model").unwrap_or_else(|| {
            JsonValue::Str(if self.local.len() == 2 { "26b" } else { "auto" }.into())
        });
        let model = model.as_str().ok_or_else(bad)?;
        let (peer, weight) = if let Some(rest) = model.strip_prefix("peer/") {
            let (name, w) = rest.split_once('/').ok_or_else(bad)?;
            (Some(*self.peers.get(name).ok_or_else(bad)?), w)
        } else {
            (None, model)
        };
        // Endpoint selection is exclusively configuration plus the model
        // selector. Never forward alternate network destinations.
        check(body.iter().all(|(k, v)| {
            matches!(
                k.as_str(),
                "prompt"
                    | "messages"
                    | "stream"
                    | "max_tokens"
                    | "temperature"
                    | "top_p"
                    | "seed"
                    | "image_rgb"
                    | "stop"
                    | "stream_options"
                    | "cache_prompt"
                    | "reasoning_budget"
                    | "chat_template_kwargs"
            ) || (self.planner.is_some() && structured_marker(k, v))
        }))?;
        if let Some(seed) = body.get("seed") {
            check(seed.as_u64().is_some())?;
        }
        let stream = match body.get("stream") {
            None => false,
            Some(JsonValue::Bool(b)) => *b,
            _ => return Err(bad()),
        };
        if let Some(n) = body.get("max_tokens") {
            check(n.as_u64().is_some_and(|v| (1..=131072).contains(&v)))?;
        }
        for (k, max) in [("temperature", 2.), ("top_p", 1.)] {
            if let Some(n) = body.get(k) {
                check(
                    n.as_f64()
                        .is_some_and(|v| v >= 0. && v <= max && (k != "top_p" || v > 0.)),
                )?;
            }
        }
        if let Some(value) = body.get("cache_prompt") {
            check(matches!(value, JsonValue::Bool(_)))?;
        }
        if let Some(value) = body.get("reasoning_budget") {
            check(value.as_u64().is_some_and(|n| n <= 131072))?;
        }
        for (field, flag) in [
            ("stream_options", "include_usage"),
            ("chat_template_kwargs", "enable_thinking"),
        ] {
            if let Some(value) = body.get(field) {
                let opts = value.as_obj().ok_or_else(bad)?;
                check(
                    (stream || field != "stream_options")
                        && opts
                            .iter()
                            .all(|(k, v)| k == flag && matches!(v, JsonValue::Bool(_))),
                )?;
            }
        }
        if let Some(value) = body.get("stop") {
            let valid = |v: &JsonValue| v.as_str().is_some_and(|s| (1..=256).contains(&s.len()));
            check(match value {
                JsonValue::Arr(a) => (1..=4).contains(&a.len()) && a.iter().all(valid),
                v => valid(v),
            })?;
        }
        let (user, total) = text(&body)?;
        let visual = match body.get("image_rgb") {
            None | Some(JsonValue::Null) => false,
            Some(JsonValue::Obj(img)) => {
                let dim = |k: &str| {
                    img.get(k)
                        .and_then(JsonValue::as_u64)
                        .filter(|x| (1..=8192).contains(x))
                        .ok_or_else(bad)
                };
                let pixels = dim("width")? * dim("height")?;
                let data = img
                    .get("data")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(bad)?;
                check(
                    img.len() == 3
                        && data.len() as u64 == pixels * 4
                        && data
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/'),
                )?;
                true
            }
            _ => return Err(bad()),
        };
        let forced = match weight {
            "auto" | "augur-liquid-core" => None,
            "fast" | "e4b" | "4b" | "gemma-4-e4b" | "google/gemma-4-E4B-it" => Some(Fast),
            "general" | "26b" | "gemma-4-26b" | "google/gemma-4-26B-A4B-it" => Some(General),
            "reasoning" | "120b" | "gpt-oss-120b" | "openai/gpt-oss-120b" => Some(Reasoning),
            "long"
            | "nemotron"
            | "nemotron-3"
            | "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4" => Some(Long),
            _ => return Err(bad()),
        };
        let (tier, reason) = if visual {
            check(forced.is_none_or(|t| t == General))?;
            (General, "visual-pack")
        } else if let Some(t) = forced {
            (t, "explicit-model")
        } else {
            automatic(user, total)
        };
        let flight = self
            .planner
            .as_ref()
            .map(|p| p.plan(&body, user, total, visual));
        Ok(Request {
            flight,
            body: JsonValue::Obj(body),
            stream,
            peer,
            tier,
            reason,
            flexible: forced.is_none() && !visual,
        })
    }

    fn targets(&self, r: &Request) -> Vec<(Tier, SocketAddr)> {
        let mut targets = Vec::new();
        if let Some(a) = r.peer {
            targets.push((r.tier, a));
        }
        for t in r.tier.order() {
            if let Some(&addr) = self.local.get(&t) {
                if Some(addr) != r.peer {
                    targets.push((t, addr));
                }
            }
            if !r.flexible {
                break;
            }
        }
        targets
    }
    fn cooling(&self, a: SocketAddr) -> bool {
        self.failed
            .lock()
            .unwrap()
            .get(&a)
            .is_some_and(|start| start.elapsed() < COOLDOWN)
    }
    fn now_ms(&self) -> u64 {
        (self.started.elapsed().as_millis().min(u64::MAX as u128 - 1) as u64).saturating_add(1)
    }
    fn record_route(&self, tier: Tier, failover: bool) {
        let m = &self.telemetry.tiers[tier.idx()];
        m.route_counts.fetch_add(1, Ordering::Relaxed);
        if failover {
            m.failover_counts.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn record_failure(&self, tier: Tier, addr: SocketAddr, is_timeout: bool) {
        self.failed.lock().unwrap().insert(addr, Instant::now());
        let m = &self.telemetry.tiers[tier.idx()];
        if is_timeout {
            m.ttfb_timeouts.fetch_add(1, Ordering::Relaxed);
        }
        if self.local.get(&tier) == Some(&addr) {
            let until = self.now_ms().saturating_add(COOLDOWN.as_millis() as u64);
            m.cooldown_until_ms.store(until, Ordering::Release);
        }
    }
    fn clear_failure(&self, tier: Tier, addr: SocketAddr) {
        self.failed.lock().unwrap().remove(&addr);
        if self.local.get(&tier) == Some(&addr) {
            self.telemetry.tiers[tier.idx()]
                .cooldown_until_ms
                .store(0, Ordering::Release);
        }
    }
    fn tier_cooldown_active(&self, tier: Tier) -> bool {
        let until = self.telemetry.tiers[tier.idx()]
            .cooldown_until_ms
            .load(Ordering::Acquire);
        until > self.now_ms()
    }
    fn health_json(&self) -> String {
        let fmt_counts = |pick: fn(&TierMetrics) -> u64| -> String {
            let mut out = String::from("{");
            for (i, tier) in Tier::ALL.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let val = pick(&self.telemetry.tiers[tier.idx()]);
                out.push_str(&format!("\"{}\":{val}", tier.telemetry_key()));
            }
            out.push('}');
            out
        };
        let mut cooldowns = String::from("{");
        for (i, tier) in Tier::ALL.iter().enumerate() {
            if i > 0 {
                cooldowns.push(',');
            }
            cooldowns.push_str(&format!(
                "\"{}\":{}",
                tier.telemetry_key(),
                self.tier_cooldown_active(*tier)
            ));
        }
        cooldowns.push('}');
        let ttfb = match self.upstream_ttfb {
            Some(d) => (d.as_millis() as u64).to_string(),
            None => "null".to_owned(),
        };
        let (enabled, hits, fallbacks, reloads, errors) =
            self.planner.as_ref().map_or((false, 0, 0, 0, 0), |p| {
                let state = p.snapshot.read().unwrap_or_else(|e| e.into_inner());
                (
                    true,
                    p.hits.load(Ordering::Relaxed),
                    p.fallbacks.load(Ordering::Relaxed),
                    state.reloads,
                    state.errors,
                )
            });
        format!(
            "{{\"status\":\"ok\",\"upstream_ttfb_ms\":{ttfb},\"route_counts\":{},\"failover_counts\":{},\"ttfb_timeouts\":{},\"cooldown_active\":{cooldowns},\"planner_enabled\":{enabled},\"planner_hits\":{hits},\"planner_fallbacks\":{fallbacks},\"planner_heatmap_reloads\":{reloads},\"planner_heatmap_reload_errors\":{errors}}}",
            fmt_counts(|m| m.route_counts.load(Ordering::Relaxed)),
            fmt_counts(|m| m.failover_counts.load(Ordering::Relaxed)),
            fmt_counts(|m| m.ttfb_timeouts.load(Ordering::Relaxed)),
        )
    }
}

fn deadline(end: Instant) -> Result<Duration> {
    end.checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| ErrorKind::TimedOut.into())
}
// A single request owns the connection. Once its body has been read,
// EOF, reset and any pipelined input all terminate the exchange.
fn connected(client: &TcpStream) -> Result<()> {
    match client.peek(&mut [0]) {
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => Ok(()),
        _ => Err(ErrorKind::ConnectionAborted.into()),
    }
}
struct Timed<'a> {
    stream: TcpStream,
    client: Option<&'a TcpStream>,
    end: Instant,
}
impl Read for Timed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        loop {
            let mut left = deadline(self.end)?;
            if let Some(client) = self.client {
                connected(client)?;
                left = left.min(POLL);
            }
            self.stream.set_read_timeout(Some(left))?;
            match self.stream.read(buf) {
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::TimedOut | ErrorKind::WouldBlock | ErrorKind::Interrupted
                    ) =>
                {
                    continue
                }
                other => return other,
            }
        }
    }
}

fn send(
    mut dst: &TcpStream,
    mut bytes: &[u8],
    client: Option<&TcpStream>,
    end: Instant,
) -> Result<()> {
    while !bytes.is_empty() {
        let left = deadline(end)?;
        if let Some(c) = client {
            connected(c)?;
            dst.set_write_timeout(Some(left.min(POLL)))?;
        }
        match dst.write(bytes) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => (),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if client.is_none() {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            Err(e) => return Err(e),
        }
    }
    dst.flush()
}
fn line(reader: &mut impl BufRead, budget: &mut usize) -> Result<String> {
    let mut s = String::new();
    reader.take((*budget).min(8192) as u64).read_line(&mut s)?;
    check(s.ends_with("\r\n"))?;
    *budget -= s.len();
    s.truncate(s.len() - 2);
    check(s.bytes().all(|b| b == b'\t' || (32..=126).contains(&b)))?;
    Ok(s)
}
fn field_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_\x60|~".contains(&b))
}

fn trailer_name(name: &str) -> bool {
    field_name(name)
        && !matches!(
            name.to_ascii_lowercase().as_str(),
            "content-length"
                | "transfer-encoding"
                | "content-type"
                | "content-encoding"
                | "content-range"
                | "connection"
                | "host"
                | "origin"
                | "trailer"
                | "upgrade"
                | "authorization"
                | "proxy-authorization"
                | "expect"
        )
}

fn trailers(reader: &mut impl BufRead, framing: &mut usize) -> Result<()> {
    let mut budget = HEADER.min(*framing);
    let initial = budget;
    for _ in 0..=64 {
        let row = line(reader, &mut budget)?;
        if row.is_empty() {
            *framing -= initial - budget;
            return Ok(());
        }
        let (name, _) = row.split_once(':').ok_or_else(bad)?;
        check(trailer_name(name))?;
    }
    Err(bad())
}

#[derive(Default)]
struct Headers {
    len: Option<usize>,
    chunked: bool,
    content_type: Option<String>,
    host: Option<String>,
    origin: Option<String>,
    declared_trailers: bool,
}
impl Headers {
    fn mime(&self) -> Option<&str> {
        self.content_type
            .as_deref()
            .map(|s| s.split(';').next().unwrap_or("").trim())
    }

    fn validate_authority(&self, bound: SocketAddr) -> Result<()> {
        // Compare only local literals. Never resolve a client-supplied name.
        let host = self.host.as_deref().ok_or_else(bad)?;
        let local = |value: &str| -> Result<String> {
            let name = match value.split_once(':') {
                Some((name, port)) => {
                    check(port == bound.port().to_string())?;
                    name
                }
                None => {
                    check(bound.port() == 80)?;
                    value
                }
            };
            check(
                name == bound.ip().to_string()
                    || (bound.ip().is_loopback() && name.eq_ignore_ascii_case("localhost")),
            )?;
            Ok(name.to_ascii_lowercase())
        };
        let expected = local(host)?;
        if let Some(origin) = &self.origin {
            let origin = origin.to_ascii_lowercase();
            let authority = origin.strip_prefix("http://").ok_or_else(bad)?;
            check(local(authority)? == expected)?;
        }
        Ok(())
    }
}
fn headers(reader: &mut impl BufRead, budget: &mut usize, reply: bool) -> Result<Headers> {
    let mut h = Headers::default();
    for _ in 0..=64 {
        let row = line(reader, budget)?;
        if row.is_empty() {
            check(!h.chunked || h.len.is_none())?;
            check(!h.declared_trailers || h.chunked)?;
            return Ok(h);
        }
        let (key, value) = row.split_once(':').ok_or_else(bad)?;
        check(field_name(key))?;
        let value = value.trim_matches([' ', '\t']);
        match key.to_ascii_lowercase().as_str() {
            "content-length" => {
                check(
                    h.len.is_none()
                        && !value.is_empty()
                        && value.bytes().all(|b| b.is_ascii_digit()),
                )?;
                h.len = Some(value.parse().map_err(|_| bad())?);
            }
            "content-type" => {
                check(!value.is_empty() && h.content_type.replace(value.into()).is_none())?;
            }
            "transfer-encoding" => {
                check(reply && !h.chunked && value.eq_ignore_ascii_case("chunked"))?;
                h.chunked = true;
            }
            "content-encoding" => check(value.eq_ignore_ascii_case("identity"))?,
            "host" => check(!value.is_empty() && h.host.replace(value.into()).is_none())?,
            "origin" => check(!value.is_empty() && h.origin.replace(value.into()).is_none())?,
            "trailer" => {
                check(reply && value.split(',').all(|name| trailer_name(name.trim())))?;
                h.declared_trailers = true;
            }
            "upgrade" | "expect" => return Err(bad()),
            _ => (),
        }
    }
    Err(bad())
}
fn request(client: &TcpStream) -> Result<Option<Vec<u8>>> {
    let mut reader = BufReader::new(Timed {
        stream: client.try_clone()?,
        client: None,
        end: Instant::now() + Duration::from_secs(5),
    });
    let mut budget = HEADER;
    let first = line(&mut reader, &mut budget)?;
    let h = headers(&mut reader, &mut budget, false)?;
    h.validate_authority(client.local_addr()?)?;
    match first.as_str() {
        "GET /health HTTP/1.1" if h.len.unwrap_or(0) == 0 && reader.buffer().is_empty() => Ok(None),
        "POST /v1/chat/completions HTTP/1.1" => {
            check(
                h.mime()
                    .is_none_or(|v| v.eq_ignore_ascii_case("application/json")),
            )?;
            let n = h
                .len
                .filter(|n| (1..=MAX_BODY).contains(n))
                .ok_or_else(bad)?;
            let mut data = vec![0; n];
            reader.read_exact(&mut data)?;
            check(reader.buffer().is_empty())?;
            Ok(Some(data))
        }
        _ => Err(bad()),
    }
}

// Forward decoded HTTP body bytes unchanged, including partial UTF-8 and
// SSE event boundaries. Never await an entire event or HTTP chunk.
struct Body<'a> {
    reader: BufReader<Timed<'a>>,
    remaining: Option<usize>,
    chunked: bool,
    delimiter: bool,
    framing: usize,
    budget: usize,
    status: u16,
    content_type: String,
    sse: bool,
}
impl Body<'_> {
    fn part(&mut self, buf: &mut [u8]) -> Result<usize> {
        if self.chunked && self.remaining == Some(0) {
            if self.delimiter {
                check(line(&mut self.reader, &mut self.framing)?.is_empty())?;
            }
            let chunk = line(&mut self.reader, &mut self.framing)?;
            let digits = chunk.split(';').next().unwrap_or("");
            check(!digits.is_empty() && digits.bytes().all(|v| v.is_ascii_hexdigit()))?;
            let n = usize::from_str_radix(digits, 16).map_err(|_| bad())?;
            check(n <= self.budget)?;
            self.remaining = Some(n);
            self.delimiter = true;
            if n == 0 {
                trailers(&mut self.reader, &mut self.framing)?;
                self.chunked = false;
                return Ok(0);
            }
        }
        let count = self.remaining.unwrap_or(buf.len()).min(buf.len());
        if count == 0 {
            return Ok(0);
        }
        let n = self.reader.read(&mut buf[..count])?;
        self.budget = self.budget.checked_sub(n).ok_or_else(bad)?;
        if let Some(left) = &mut self.remaining {
            check(n > 0)?;
            *left -= n;
        }
        Ok(n)
    }
}
fn open<'a>(
    client: &'a TcpStream,
    addr: SocketAddr,
    data: &str,
    stream: bool,
    remote: bool,
    upstream_ttfb: Option<Duration>,
    upstream_headers: &str,
) -> Result<Option<Body<'a>>> {
    connected(client)?;
    let ttfb_deadline = upstream_ttfb.map(|t| Instant::now() + t);
    let bounded_end = |fallback: Duration| -> Result<Instant> {
        match ttfb_deadline {
            Some(dl) => Ok(Instant::now() + deadline(dl)?.min(fallback)),
            None => Ok(Instant::now() + fallback),
        }
    };
    let connect_limit = match ttfb_deadline {
        Some(dl) => deadline(dl)?.min(CONNECT),
        None => CONNECT,
    };
    let socket = TcpStream::connect_timeout(&addr, connect_limit)?;
    socket.set_nodelay(true)?;
    let accept = if stream {
        "text/event-stream"
    } else {
        "application/json"
    };
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nAccept: {accept}\r\n\
         {upstream_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
        data.len()
    );
    let write_end = bounded_end(Duration::from_secs(if remote { 1 } else { 3 }))?;
    send(&socket, head.as_bytes(), Some(client), write_end)?;
    send(&socket, data.as_bytes(), Some(client), write_end)?;
    let end = match ttfb_deadline {
        Some(dl) => {
            let _ = deadline(dl)?;
            dl
        }
        None => Instant::now() + Duration::from_secs(if remote { 2 } else { 60 }),
    };
    let mut reader = BufReader::new(Timed {
        stream: socket,
        client: Some(client),
        end,
    });
    let mut budget = HEADER;
    let status_line = line(&mut reader, &mut budget)?;
    let mut words = status_line.split(' ');
    check(matches!(words.next(), Some("HTTP/1.0" | "HTTP/1.1")))?;
    let code = words.next().ok_or_else(bad)?;
    check(code.len() == 3 && code.bytes().all(|b| b.is_ascii_digit()))?;
    let status = code.parse::<u16>().map_err(|_| bad())?;
    check(status == 200 || ((400..500).contains(&status) && !matches!(status, 408 | 429)))?;
    let parsed = headers(&mut reader, &mut budget, true).and_then(|h| {
        check(
            h.len
                .is_none_or(|n| n <= MAX_REPLY && (status != 200 || n > 0)),
        )?;
        Ok(h)
    });
    let h = match parsed {
        Ok(h) => h,
        // A terminal status ends routing even when the response cannot be
        // safely forwarded. Send one gateway error, without a cooldown.
        Err(_) if status != 200 => return Ok(None),
        Err(e) => return Err(e),
    };
    let sse = stream && status == 200;
    let content_type = if status == 200 {
        check(h.mime().is_some_and(|v| v.eq_ignore_ascii_case(accept)))?;
        accept.to_owned()
    } else {
        h.content_type
            .unwrap_or_else(|| "application/octet-stream".into())
    };
    Ok(Some(Body {
        reader,
        remaining: if h.chunked { Some(0) } else { h.len },
        chunked: h.chunked,
        delimiter: false,
        framing: 1 << 20,
        budget: MAX_REPLY,
        status,
        content_type,
        sse,
    }))
}

impl Router {
    fn route(&self, client: &mut TcpStream) -> Result<()> {
        client.set_write_timeout(Some(Duration::from_secs(2)))?;
        client.set_nodelay(true)?;
        let Some(data) = request(client)? else {
            let body = self.health_json();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = send(
                client,
                resp.as_bytes(),
                None,
                Instant::now() + Duration::from_secs(2),
            );
            return Ok(());
        };
        let mut req = self.parse(&data)?;
        drop(data);
        // Rebuild these headers once from trusted planner output for every
        // attempt. Policy applies even when no prefetch row matched.
        let upstream_headers = req.flight.as_ref().map_or_else(String::new, |plan| {
            format!(
                "{}X-Augur-Early-Exit-Policy: {}\r\n",
                plan.prefetch, plan.policy
            )
        });
        let diagnostics = req.flight.as_ref().map_or_else(String::new, |plan| {
            format!(
                "X-Augur-Turn-Domain: {}\r\nX-Augur-Early-Exit-Policy: {}\r\n",
                plan.domain, plan.policy
            )
        });
        // MAX_BODY applies to client bytes only. The validated schema bounds
        // the additional bytes from the canonical model and numeric encoding.
        client.set_nonblocking(true)?;
        let mut buf = [0; 8192];
        for (tier, addr) in self.targets(&req) {
            if self.cooling(addr) {
                continue;
            }
            if connected(client).is_err() {
                return Ok(());
            }
            let remote = req.peer == Some(addr);
            let failover = req.tier != tier || (req.peer.is_some() && !remote);
            let JsonValue::Obj(fields) = &mut req.body else {
                return Err(bad());
            };
            fields.insert("model".into(), JsonValue::Str(tier.model().into()));
            let payload = req.body.to_json_string();
            let attempt = open(
                client,
                addr,
                &payload,
                req.stream,
                remote,
                self.upstream_ttfb,
                &upstream_headers,
            )
            .and_then(|response| {
                let Some(mut response) = response else {
                    return Ok(None);
                };
                // Commit valid non-retryable errors immediately, regardless
                // of their media type. A later body error cannot reroute.
                if response.sse || response.status != 200 {
                    return Ok(Some((response, 0)));
                }
                let first = response.part(&mut buf)?;
                check(first != 0)?;
                Ok(Some((response, first)))
            });
            let (mut response, first) = match attempt {
                Ok(Some(pair)) => pair,
                Ok(None) => break,
                Err(e) => {
                    if connected(client).is_err() {
                        return Ok(());
                    }
                    self.record_failure(tier, addr, e.kind() == ErrorKind::TimedOut);
                    continue;
                }
            };
            self.clear_failure(tier, addr);
            self.record_route(tier, failover);
            let status = response.status;
            let reason = if status == 200 {
                "OK"
            } else {
                "Request Refused"
            };
            let mime = &response.content_type;
            let size = if response.chunked {
                String::new()
            } else {
                response
                    .remaining
                    .map(|n| format!("Content-Length: {}\r\n", n + first))
                    .unwrap_or_default()
            };
            let header = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: {mime}\r\n\
                 Connection: close\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n\
                 X-Augur-Weight-Selected: {}\r\nX-Augur-Route-Reason: {}\r\n\
                 X-Augur-Failover: {failover}\r\n{diagnostics}{size}\r\n",
                tier.label(),
                req.reason
            );
            // Commit once. Every subsequent failure closes both sockets.
            let write =
                |bytes: &[u8]| send(client, bytes, None, Instant::now() + Duration::from_secs(5));
            if write(header.as_bytes()).is_err() || write(&buf[..first]).is_err() {
                return Ok(());
            }
            let end = Instant::now() + Duration::from_secs(180);
            loop {
                response.reader.get_mut().end = end.min(Instant::now() + self.body_idle);
                match response.part(&mut buf) {
                    Ok(0) => return Ok(()),
                    Ok(n) => {
                        if write(&buf[..n]).is_err() {
                            return Ok(());
                        }
                    }
                    Err(_) => {
                        if status == 200 && connected(client).is_ok() {
                            // Pre-commit attempt() already checked upstream_ttfb; post-commit
                            // body stalls cool the tier down without counting as ttfb_timeouts.
                            self.record_failure(tier, addr, false);
                        }
                        return Ok(());
                    }
                }
            }
        }
        let _ = send(
            client,
            format!("HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n{diagnostics}\r\n").as_bytes(),
            None,
            Instant::now() + Duration::from_secs(2),
        );
        Ok(())
    }
}

fn config(
    flags: impl Iterator<Item = String>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<(Router, SocketAddr)> {
    let mut flags = flags.peekable();
    flags.next_if(|arg| arg == "serve");
    let mut args = BTreeMap::new();
    while let Some(k) = flags.next() {
        let name = match k.as_str() {
            "--bind" | "--http-bind" => "AUGUR_LIQUID_BIND",
            // Service compatibility only. This HTTP router never opens a Unix socket.
            "--socket" => "--socket",
            "--nodes" | "--node-routes" => "AUGUR_NODE_ROUTES",
            "--small" | "--26b" | "--general" | "--general-url" | "--gemma-url"
            | "--gemma4-url" => "AUGUR_LOCAL_26B",
            "--large" | "--120b" | "--reasoning" | "--reasoning-url" | "--gpt-url"
            | "--gpt-oss-url" => "AUGUR_LOCAL_120B",
            "--fast" | "--fast-url" => "AUGUR_LOCAL_E4B",
            "--long" | "--long-url" | "--nemotron-url" => "AUGUR_LOCAL_NEMOTRON",
            "--planner-heatmap" => "AUGUR_PLANNER_HEATMAP",
            "--upstream-ttfb-ms" => "AUGUR_LIQUID_UPSTREAM_TTFB_MS",
            _ => return Err(bad()),
        };
        let value = flags.next().ok_or_else(bad)?;
        if name == "--socket" {
            check(
                !value.is_empty()
                    && value.trim() == value
                    && !value.starts_with('-')
                    && !value.chars().any(char::is_control),
            )?;
        }
        check(args.insert(name, value).is_none())?;
    }
    let get = |key: &str| args.get(key).cloned().or_else(|| env(key));
    let backend = |raw: &str| -> Result<SocketAddr> {
        let addr = if let Some(url) = raw.strip_prefix("http://") {
            url.strip_suffix("/v1/chat/completions")
                .or_else(|| url.strip_suffix('/'))
                .unwrap_or(url)
        } else {
            raw
        };
        local(addr)
    };
    let bind = local(&get("AUGUR_LIQUID_BIND").unwrap_or_else(|| "127.0.0.1:18439".into()))?;
    let small = backend(&get("AUGUR_LOCAL_26B").ok_or_else(bad)?)?;
    let large = backend(&get("AUGUR_LOCAL_120B").ok_or_else(bad)?)?;
    let mut r = Router::new(
        &small.to_string(),
        &large.to_string(),
        &get("AUGUR_NODE_ROUTES").unwrap_or_default(),
    )?;
    for (tier, key, alt) in [
        (Fast, "AUGUR_LOCAL_E4B", "AUGUR_LOCAL_FAST"),
        (Long, "AUGUR_LOCAL_NEMOTRON", "AUGUR_LOCAL_LONG"),
    ] {
        if let Some(raw) = get(key).or_else(|| env(alt)) {
            r.local.insert(tier, backend(&raw)?);
        }
    }
    let mut unique = BTreeSet::from([bind]);
    for addr in r.local.values().chain(r.peers.values()) {
        check(unique.insert(*addr))?;
    }
    if let Some(raw) = get("AUGUR_LIQUID_UPSTREAM_TTFB_MS") {
        r.upstream_ttfb = Some(parse_upstream_ttfb_ms(&raw)?);
    }
    r.planner = get("AUGUR_PLANNER_HEATMAP").map(Planner::configured);
    Ok((r, bind))
}
const WORKERS: usize = 32;
const BAD_REQUEST: &[u8] =
    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const BUSY: &[u8] = b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

impl Router {
    fn handle(&self, mut client: TcpStream) {
        if self.route(&mut client).is_err()
            && client
                .set_write_timeout(Some(Duration::from_secs(2)))
                .is_ok()
        {
            let _ = send(
                &client,
                BAD_REQUEST,
                None,
                Instant::now() + Duration::from_secs(2),
            );
        }
    }

    fn serve(
        &self,
        incoming: impl Iterator<Item = Result<TcpStream>>,
        workers: usize,
    ) -> Result<()> {
        // One mailbox per worker. Only idle workers have a token in the
        // ready queue, so no client waits behind an active stream.
        check((1..=WORKERS).contains(&workers))?;
        std::thread::scope(|scope| {
            // Dropping the sender on every return path wakes the scoped
            // monitor immediately, including when accept fails or workers stop.
            let _monitor = if let Some(planner) = self.planner.as_ref().filter(|p| p.path.is_some())
            {
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::Builder::new()
                    .name("planner-refresh".into())
                    .spawn_scoped(scope, move || planner.monitor(rx))?;
                Some(tx)
            } else {
                None
            };
            let (ready, idle) = std::sync::mpsc::sync_channel(workers);
            let mut mailboxes = Vec::with_capacity(workers);
            for id in 0..workers {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                mailboxes.push(tx);
                let ready = ready.clone();
                ready.send(id).map_err(|_| bad())?;
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    for client in rx {
                        self.handle(client);
                        if ready.send(id).is_err() {
                            break;
                        }
                    }
                })?;
            }
            drop(ready);
            let mut backoff = Duration::from_millis(5);
            for next in incoming {
                let client = match next {
                    Ok(client) => client,
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::Interrupted
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::ConnectionReset
                        ) =>
                    {
                        continue
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::InvalidInput
                                | ErrorKind::PermissionDenied
                                | ErrorKind::Unsupported
                        ) =>
                    {
                        return Err(e)
                    }
                    Err(_) => {
                        std::thread::sleep(backoff);
                        backoff = (2 * backoff).min(Duration::from_millis(500));
                        continue;
                    }
                };
                backoff = Duration::from_millis(5);
                match idle.try_recv() {
                    Ok(id) => mailboxes[id].send(client).map_err(|_| bad())?,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        if client.set_write_timeout(Some(POLL)).is_ok() {
                            let _ = send(&client, BUSY, None, Instant::now() + POLL);
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return Err(bad()),
                }
            }
            Ok(())
        })
    }
}

fn main() -> Result<()> {
    let (router, bind) = config(
        std::env::args_os()
            .skip(1)
            .map(|v| v.into_string().unwrap_or_else(|_| "\0".into())),
        |key| std::env::var_os(key).map(|v| v.to_str().unwrap_or("\0").to_owned()),
    )?;
    let listener = TcpListener::bind(bind)?;
    router.serve(listener.incoming(), WORKERS)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn listen() -> TcpListener {
        TcpListener::bind("127.0.0.1:0").unwrap()
    }
    fn addr(s: &TcpListener) -> String {
        s.local_addr().unwrap().to_string()
    }
    // Exact bytes produced by calibrate.py::heatmap for rs1, [[2,7],[0,13]].
    const CALIBRATED: &str = "AUGNIDX1\nD\trust_systems\tAUGNIDX1:rust_systems\t~\t1\nE\trust_systems\t0\t13\t32768\nE\trust_systems\t2\t7\t32768\nCRC:dcb8a2b35c9b07e9\n";

    fn sealed(body: &str) -> String {
        format!("{body}CRC:{:016x}\n", checksum(body))
    }

    #[test]
    fn planner_calibrator_bytes_and_legacy_parity() {
        let map = parse_heatmap(CALIBRATED).unwrap();
        assert_eq!(map, parse_heatmap("rust_systems=0:13,2:7\n").unwrap());
        assert_eq!(
            map,
            parse_heatmap(r#"{"rust_systems":["0:13","2:7"]}"#).unwrap()
        );
        let body="AUGNIDX1\nD\tchat_short\tAUGNIDX1:chat_short\t-\t2\nE\tchat_short\t4\t10\t65535\nE\tchat_short\t0\t0\t15\nD\ttool_json\tAUGNIDX1:tool_json\ttool_core\t1\nE\ttool_json\t2\t7\t0\n";
        let map = parse_heatmap(&sealed(body)).unwrap();
        assert_eq!(
            map,
            parse_heatmap("chat_short=4:10,0:0\ntool_json=2:7\n").unwrap()
        );
    }

    #[test]
    fn planner_checksum_and_canonical_records() {
        let (body, footer) = CALIBRATED.split_once("CRC:").unwrap();
        for n in 0..CALIBRATED.len() {
            assert!(parse_heatmap(&CALIBRATED[..n]).is_err());
        }
        for bad in [
            CALIBRATED.replace("0\t13", "0\t12"),
            CALIBRATED.replace(footer, &footer.to_uppercase()),
            CALIBRATED.replace("CRC:", "CRC:0"),
            format!("{CALIBRATED}\n"),
            format!("{CALIBRATED}rust_systems=2:7\n"),
            CALIBRATED.replace('\n', "\r\n"),
        ] {
            assert!(parse_heatmap(&bad).is_err());
        }
        // Recompute the digest so each malformed record reaches the schema checks.
        for (old, new) in [
            ("AUGNIDX1:rust_systems", "AUGNIDX1:general"),
            ("~", "a:b"),
            ("~", ""),
            ("\t~\t1\n", "\t~\t0\n"),
            ("E\trust_systems", "E\tgeneral"),
            ("2\t7\t32768", "0\t13\t30000"),
            ("2\t7\t32768", "0\t1\t32768"),
            ("2\t7\t32768", "2\t7\t32769"),
            ("2\t7\t32768", "2\t7\t65536"),
            ("2\t7\t32768", "2\t7\t+1"),
            ("2\t7\t32768", "2\t07\t1"),
            ("2\t7\t32768", "2\t256\t1"),
            ("2\t7\t32768", "256\t7\t1"),
            ("2\t7\t32768", "2\t7\t1\t1"),
            ("E\t", "E\0\t"),
        ] {
            assert!(
                parse_heatmap(&sealed(&body.replace(old, new))).is_err(),
                "{new:?}"
            );
        }
        let d = "D\trust_systems\tAUGNIDX1:rust_systems\t~\t1\n";
        let e = "E\trust_systems\t0\t1\t1\n";
        for bad in [
            format!("{body}{d}{e}"),
            format!("AUGNIDX1\n{e}{d}"),
            format!("AUGNIDX1\n{d}"),
            format!("{body}\n"),
            format!(
                "AUGNIDX1\n{d}{}",
                (0..65)
                    .map(|i| format!("E\trust_systems\t0\t{i}\t1\n"))
                    .collect::<String>()
            ),
            format!(
                "AUGNIDX1\n{}{}",
                (0..64)
                    .map(|i| format!("D\ta{i:02}\tAUGNIDX1:a{i:02}\t~\t1\nE\ta{i:02}\t1\t2\t3\n"))
                    .collect::<String>(),
                &body[9..]
            ),
        ] {
            assert!(parse_heatmap(&sealed(&bad)).is_err());
        }
    }

    #[test]
    fn planner_live_replacement_on_wire_and_last_good() {
        use std::{
            fs,
            os::unix::fs::{symlink, PermissionsExt},
        };
        let tmp = std::env::temp_dir().join(format!("heat-refresh-{}", std::process::id()));
        fs::create_dir(&tmp).unwrap();
        let path = tmp.join("heatmap_v1.dat");
        let stage = tmp.join("new");
        let backend = listen();
        let other = listen();
        let (router, _) = config(
            [
                "--small".into(),
                addr(&backend),
                "--large".into(),
                addr(&other),
            ]
            .into_iter(),
            |key| (key == "AUGUR_PLANNER_HEATMAP").then(|| path.to_str().unwrap().to_string()),
        )
        .unwrap();
        let planner = router.planner.as_ref().unwrap();
        let metrics = |reloaded, errors| {
            let h = get_health(&router);
            assert_eq!(h["planner_heatmap_reloads"].as_u64(), Some(reloaded));
            assert_eq!(h["planner_heatmap_reload_errors"].as_u64(), Some(errors));
        };
        let request = r#"{"prompt":"rust"}"#;
        let wire = |hint| {
            planner_wire(
                &router,
                &[&backend],
                request,
                hint,
                Some(("rust_systems", "off")),
            )
        };
        wire(None);
        metrics(0, 1);
        let replace = |value: &str| {
            fs::write(&stage, value).unwrap();
            fs::set_permissions(&stage, fs::Permissions::from_mode(0o600)).unwrap();
            fs::rename(&stage, &path).unwrap();
        };
        replace(CALIBRATED);
        planner.refresh(false);
        wire(Some("0:13,2:7"));
        let original = router.parse(request.as_bytes()).unwrap();
        planner.refresh(false);
        metrics(1, 1);
        let body = CALIBRATED.split_once("CRC:").unwrap().0;
        replace(&sealed(&body.replace("0\t13", "0\t14")));
        // No filesystem checks on the request path.
        wire(Some("0:13,2:7"));
        planner.refresh(false);
        metrics(2, 1);
        assert!(original.flight.unwrap().prefetch.contains("0:13,2:7"));
        wire(Some("0:14,2:7"));
        for (n, kind) in [
            "bad CRC",
            "missing",
            "symlink",
            "hardlink",
            "parent",
            "writable",
            "group",
            "unreadable",
            "large",
        ]
        .iter()
        .enumerate()
        {
            fs::remove_file(&path).unwrap();
            match *kind {
                "bad CRC" => replace(&CALIBRATED.replace("0\t13", "0\t15")),
                "missing" => (),
                "symlink" => symlink(&stage, &path).unwrap(),
                "hardlink" => {
                    replace(CALIBRATED);
                    fs::hard_link(&path, tmp.join("alias")).unwrap();
                }
                "parent" => {
                    let dir = tmp.join("elsewhere");
                    fs::create_dir(&dir).unwrap();
                    symlink(&dir, tmp.join("link")).unwrap();
                    fs::write(dir.join("valid"), CALIBRATED).unwrap();
                    assert!(load_heatmap(tmp.join("link/valid").to_str().unwrap(), None).is_err());
                }
                "large" => fs::File::create(&path)
                    .unwrap()
                    .set_len(HEATMAP_LIMIT + 1)
                    .unwrap(),
                _ => {
                    replace(CALIBRATED);
                    let mode = match *kind {
                        "group" => 0o620,
                        "writable" => 0o602,
                        _ => 0,
                    };
                    fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
                }
            }
            planner.refresh(false);
            wire(Some("0:14,2:7"));
            metrics(2, n as u64 + 2);
            replace(CALIBRATED);
        }
        replace("rust_systems=4:1\n");
        planner.refresh(false);
        metrics(3, 10);
        wire(Some("4:1"));
        fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn planner_rapid_same_size_atomic_replacements() {
        use std::{
            fs,
            os::unix::fs::{MetadataExt, PermissionsExt},
        };
        let tmp = std::env::temp_dir().join(format!("heat-inode-reuse-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir(&tmp).unwrap();
        let path = tmp.join("heatmap_v1.dat");
        let stage = tmp.join("stage");
        let publish = |expert: u8| {
            let body = format!(
                "AUGNIDX1\nD\trust_systems\tAUGNIDX1:rust_systems\t~\t1\nE\trust_systems\t0\t{expert}\t32768\n"
            );
            fs::write(&stage, sealed(&body)).unwrap();
            fs::set_permissions(&stage, fs::Permissions::from_mode(0o600)).unwrap();
            fs::rename(&stage, &path).unwrap();
        };
        let backend = listen();
        let other = listen();
        let mut saw_same_tick = false;
        let mut verified = false;
        for _ in 0..256 {
            publish(1);
            let (router, _) = config(
                [
                    "--small".into(),
                    addr(&backend),
                    "--large".into(),
                    addr(&other),
                    "--planner-heatmap".into(),
                    path.to_str().unwrap().into(),
                ]
                .into_iter(),
                |_| None,
            )
            .unwrap();
            let planner = router.planner.as_ref().unwrap();
            let initial = planner.snapshot.read().unwrap().stamp.unwrap();
            if !verified {
                let h0 = get_health(&router);
                assert_eq!(h0["planner_heatmap_reloads"].as_u64(), Some(0));
                assert_eq!(h0["planner_heatmap_reload_errors"].as_u64(), Some(0));
                planner_wire(
                    &router,
                    &[&backend],
                    r#"{"prompt":"rust"}"#,
                    Some("0:1"),
                    Some(("rust_systems", "off")),
                );
            }
            publish(2);
            publish(3);
            let meta = fs::symlink_metadata(&path).unwrap();
            let same_tick = (
                meta.dev(),
                meta.len(),
                (meta.mtime(), meta.mtime_nsec()),
                (meta.ctime(), meta.ctime_nsec()),
            ) == (initial.dev, initial.size, initial.mtime, initial.ctime);
            if !same_tick && verified {
                continue;
            }
            if same_tick {
                saw_same_tick = true;
            }
            assert_ne!(meta.ino(), initial.ino, "active snapshot inode was reused");
            planner.refresh(false);
            let h = get_health(&router);
            assert_eq!(h["planner_heatmap_reloads"].as_u64(), Some(1));
            assert_eq!(h["planner_heatmap_reload_errors"].as_u64(), Some(0));
            planner_wire(
                &router,
                &[&backend],
                r#"{"prompt":"rust"}"#,
                Some("0:3"),
                Some(("rust_systems", "off")),
            );
            planner.refresh(false);
            let h2 = get_health(&router);
            assert_eq!(h2["planner_heatmap_reloads"].as_u64(), Some(1));
            assert_eq!(h2["planner_heatmap_reload_errors"].as_u64(), Some(0));
            // Corrupt same-size replacement must retain last-good 0:3.
            let bad = sealed(
                "AUGNIDX1\nD\trust_systems\tAUGNIDX1:rust_systems\t~\t1\nE\trust_systems\t0\t4\t32768\n",
            )
            .replace("0\t4", "0\t5");
            fs::write(&stage, bad).unwrap();
            fs::set_permissions(&stage, fs::Permissions::from_mode(0o600)).unwrap();
            fs::rename(&stage, &path).unwrap();
            planner.refresh(false);
            let h3 = get_health(&router);
            assert_eq!(h3["planner_heatmap_reloads"].as_u64(), Some(1));
            assert_eq!(h3["planner_heatmap_reload_errors"].as_u64(), Some(1));
            planner_wire(
                &router,
                &[&backend],
                r#"{"prompt":"rust"}"#,
                Some("0:3"),
                Some(("rust_systems", "off")),
            );
            verified = true;
            if saw_same_tick {
                break;
            }
        }
        assert!(saw_same_tick);
        assert!(verified);
        fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn planner_watch_lifetime_and_disabled_health() {
        let mut r = setup();
        for key in ["planner_heatmap_reloads", "planner_heatmap_reload_errors"] {
            assert_eq!(get_health(&r)[key].as_u64(), Some(0));
        }
        assert_eq!(REFRESH_INTERVAL, Duration::from_secs(30));
        r.planner = Some(Planner::configured(String::new()));
        r.serve(std::iter::empty(), 1).unwrap();
        assert_eq!(
            get_health(&r)["planner_heatmap_reload_errors"].as_u64(),
            Some(1)
        );
    }

    #[test]
    fn planner_strict_syntax_and_rank_order() {
        let pairs = (0..64)
            .rev()
            .map(|n| format!("1:{n}"))
            .collect::<Vec<_>>()
            .join(",");
        let row = format!("general={pairs}");
        assert_eq!(
            parse_heatmap(&row).unwrap()["general"],
            format!("X-Augur-Prefetch-Experts: {pairs}\r\n")
        );
        let lines = parse_heatmap("rust_systems=0:8,1:7\ngeneral=2:3\n").unwrap();
        assert_eq!(
            parse_heatmap(r#"{"rust_systems":["0:8","1:7"],"general":"2:3"}"#).unwrap(),
            lines
        );
        assert_eq!(
            parse_heatmap(r#"{"general":"0:\u0031","chat_short":"2:3"}"#).unwrap(),
            parse_heatmap("general=0:1\nchat_short=2:3\n").unwrap()
        );
        for bad in [
            r#"{"general":"0:\u+031","chat_short":"2:3"}"#,
            r#"{"general":"0:\u-031","chat_short":"2:3"}"#,
            r#"{"general":"0:\uZ031","chat_short":"2:3"}"#,
            r#"{"general":"0:\u 031","chat_short":"2:3"}"#,
            r#"{"general":"0:\u031"}"#,
            r#"{"general":"1:2","general":"2:3"}"#,
            r#"{"general":["0:1,2:3"]}"#,
            r#"{"general":[]}"#,
            r#"{"chat_short":"0:3\r\nOther: x"}"#,
            r#"{"general":123}"#,
            "",
            "\n",
            "general=",
            "xx=0:0",
            "general=1:1\n\n",
            "general=1:1\nother=2:2",
            "general=1:1\ngeneral=2:2",
            "general=1:1,1:1",
            "general=1:1,",
            "general=1:2:3",
            "general=1:2\r\n",
            "general=01:2",
            "general=+1:2",
            "general=2:-1",
            "general=2:\u{ff15}",
            "general=1: 2",
            "general=1:2\0",
            "general=1:2\r\nX-Injected: 1",
            "general=256:2",
            "general=2:256",
            "general=2:999999999999999999999",
            &format!("{row},2:0"),
        ] {
            assert!(parse_heatmap(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn planner_domains_and_safety_overrides() {
        let mut r = setup();
        let tools = r#"{"prompt":"hi","tools":[{"type":"function"}]}"#;
        assert!(r.parse(tools.as_bytes()).is_err());
        r.planner = Some(Planner::default());
        let long = format!(r#"{{"prompt":"{}~~~"}}"#, "\u{6587}".repeat(4096));
        for (body, domain, policy) in [
            (r#"{"prompt":"Hello!"}"#, "chat_short", "fast"),
            (
                r#"{"prompt":"Explain the color of clouds"}"#,
                "general",
                "conservative",
            ),
            (r#"{"prompt":"Rust fn main() {}"}"#, "rust_systems", "off"),
            (
                r#"{"prompt":"fix Cargo dependencies"}"#,
                "rust_systems",
                "off",
            ),
            (r#"{"prompt":"solve 2x = 4"}"#, "code_math", "off"),
            (r#"{"prompt":"2+2"}"#, "code_math", "off"),
            (r#"{"prompt":"\u0060\u0060\u0060"}"#, "code_math", "off"),
            (r#"{"prompt":"return JSON_schema"}"#, "tool_json", "off"),
            (tools, "tool_json", "off"),
            (
                r#"{"prompt":"hello","response_format":{"type":"json_schema"}}"#,
                "tool_json",
                "off",
            ),
            (
                r#"{"messages":[{"role":"tool","content":"ok"},{"role":"user","content":"hi"}]}"#,
                "tool_json",
                "off",
            ),
            (
                r#"{"messages":[{"role":"system","content":"~~~"},{"role":"user","content":"hi"}]}"#,
                "code_math",
                "off",
            ),
            (
                r#"{"messages":[{"role":"system","content":"Hi"},{"role":"user","content":"hi"}]}"#,
                "general",
                "conservative",
            ),
            (
                r#"{"prompt":"hi","image_rgb":{"width":1,"height":1,"data":"AAAA"}}"#,
                "vision_multimodal",
                "conservative",
            ),
            (
                r#"{"prompt":"JSON","image_rgb":{"width":1,"height":1,"data":"AAAA"}}"#,
                "vision_multimodal",
                "off",
            ),
            (&long, "long_doc", "off"),
        ] {
            let req = r.parse(body.as_bytes()).unwrap();
            let flight = req.flight.unwrap();
            assert_eq!((flight.domain, flight.policy), (domain, policy));
        }
        assert!(r.parse(br#"{"prompt":"hi","url":"not allowed"}"#).is_err());
        assert!(r.parse(br#"{"prompt":"hi","tools":"bad"}"#).is_err());
    }

    // Observe the actual HTTP request after parsing the spoofed client headers.
    fn planner_wire_bodies(
        r: &Router,
        upstreams: &[&TcpListener],
        body: &str,
        hint: Option<&str>,
        diagnostics: Option<(&str, &str)>,
    ) -> Vec<Vec<u8>> {
        let front = listen();
        let (mut client, server) = pair(&front);
        let spoof = "X-Augur-Prefetch-Experts: 91:1\r\nx-AUGUR-prefetch-experts: 91:2\r\nx-augur-early-exit-policy: injected\r\nX-AUGUR-EARLY-EXIT-POLICY: fast\r\nX-Augur-Turn-Domain: injected\r\n";
        let mut bodies = Vec::with_capacity(upstreams.len());
        std::thread::scope(|s| {
            s.spawn(move || r.handle(server));
            write!(client,"POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\n{spoof}Content-Length: {}\r\n\r\n{body}", addr(&front),body.len()).unwrap();
            for (i, backend) in upstreams.iter().enumerate() {
                let mut peer = accepted(backend);
                let mut reader = BufReader::new(&peer);
                let head = take_headers(&mut reader);
                let extras = head
                    .lines()
                    .filter(|l| l.to_ascii_lowercase().starts_with("x-augur-"))
                    .collect::<Vec<_>>();
                let mut want = Vec::new();
                if let Some(h) = hint {
                    want.push(format!("X-Augur-Prefetch-Experts: {h}"));
                }
                if let Some((_, policy)) = diagnostics {
                    want.push(format!("X-Augur-Early-Exit-Policy: {policy}"));
                }
                assert_eq!(extras, want);
                let n = head
                    .lines()
                    .find_map(|l| l.strip_prefix("Content-Length: "))
                    .unwrap()
                    .parse::<usize>()
                    .unwrap();
                let mut wire = vec![0; n];
                reader.read_exact(&mut wire).unwrap();
                bodies.push(wire);
                if i + 1 < upstreams.len() {
                    peer.write_all(b"HTTP/1.1 503 Retry\r\nContent-Length: 0\r\n\r\n")
                        .unwrap();
                } else {
                    let (mime, data) = if body == STREAM {
                        ("text/event-stream", "data: [DONE]\n\n")
                    } else {
                        ("application/json", "{}")
                    };
                    write!(peer,"HTTP/1.1 200 OK\r\n{spoof}Content-Type: {mime}\r\nContent-Length: {}\r\n\r\n{data}",data.len()).unwrap();
                }
            }
            let mut out = String::new();
            client.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 200 OK\r\n"), "{out}");
            assert!(out.ends_with(if body == STREAM {
                "data: [DONE]\n\n"
            } else {
                "{}"
            }));
            assert!(!out.contains("injected") && !out.to_ascii_lowercase().contains("prefetch"));
            for (key, value) in [
                ("Turn-Domain", diagnostics.map(|p| p.0)),
                ("Early-Exit-Policy", diagnostics.map(|p| p.1)),
            ] {
                let prefix = format!("X-Augur-{key}: ");
                assert_eq!(
                    out.lines()
                        .filter_map(|l| l.strip_prefix(&prefix))
                        .collect::<Vec<_>>(),
                    value.into_iter().collect::<Vec<_>>()
                );
            }
        });
        bodies
    }

    fn planner_wire(
        r: &Router,
        upstreams: &[&TcpListener],
        body: &str,
        hint: Option<&str>,
        diagnostics: Option<(&str, &str)>,
    ) {
        let _ = planner_wire_bodies(r, upstreams, body, hint, diagnostics);
    }

    #[test]
    fn planner_preserves_nested_u64_max_across_initial_and_retry_attempts() {
        let small = listen();
        let large = listen();
        let mut r = setup();
        r.local.insert(General, small.local_addr().unwrap());
        r.local.insert(Reasoning, large.local_addr().unwrap());
        r.planner = Some(Planner {
            snapshot: RwLock::new(Snapshot {
                headers: parse_heatmap("tool_json=3:4\n").unwrap(),
                ..Snapshot::default()
            }),
            ..Planner::default()
        });
        let req = r#"{"model":"auto","prompt":"hello","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"integer","maximum":18446744073709551615,"minimum":42,"signed_max":9223372036854775807}}}}}],"json_schema":{"type":"integer","maximum":18446744073709551615}}"#;
        let bodies = planner_wire_bodies(
            &r,
            &[&small, &large],
            req,
            Some("3:4"),
            Some(("tool_json", "off")),
        );
        assert_eq!(bodies.len(), 2);
        for (idx, raw) in bodies.iter().enumerate() {
            let text = std::str::from_utf8(raw).unwrap();
            assert!(!text.contains("18446744073709552000"), "attempt {idx}: {text}");
            assert!(text.contains("18446744073709551615"), "attempt {idx}: {text}");
            let parsed = strict_json_parse(text).unwrap();
            let props = parsed
                .get("tools")
                .and_then(JsonValue::as_arr)
                .unwrap()[0]
                .get("function")
                .and_then(|v| v.get("parameters"))
                .and_then(|v| v.get("properties"))
                .and_then(|v| v.get("id"))
                .unwrap();
            assert_eq!(props.get("maximum").and_then(JsonValue::as_num_str), Some("18446744073709551615"));
            assert_eq!(props.get("minimum").and_then(JsonValue::as_u64), Some(42));
            assert_eq!(
                props.get("signed_max").and_then(JsonValue::as_u64),
                Some(9_223_372_036_854_775_807)
            );
            assert_eq!(
                parsed
                    .get("json_schema")
                    .and_then(|v| v.get("maximum"))
                    .and_then(JsonValue::as_num_str),
                Some("18446744073709551615")
            );
        }
        // Fail-closed rejection of non-finite JSON numbers before planning (counters unchanged).
        let bad_num = r#"{"model":"auto","prompt":"hello","tools":[{"type":"function","function":{"parameters":{"properties":{"id":{"maximum":1e500}}}}}]}"#;
        let front = listen();
        let (mut client, server) = pair(&front);
        write!(
            client,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n\r\n{bad_num}",
            addr(&front),
            bad_num.len()
        )
        .unwrap();
        r.handle(server);
        let mut reply = Vec::new();
        client.read_to_end(&mut reply).unwrap();
        assert_eq!(reply, BAD_REQUEST);
        let h = get_health(&r);
        assert_eq!(h["planner_hits"].as_u64(), Some(1));
        assert_eq!(h["planner_fallbacks"].as_u64(), Some(0));
    }

    #[test]
    fn planner_invalid_unicode_escape_discards_entire_heatmap_over_http() {
        use std::fs;
        let tmp = std::env::temp_dir().join(format!("turn-plan-uhex-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir(&tmp).unwrap();
        let path = tmp.join("map.json");
        let backend = listen();
        let other = listen();
        let configure = || {
            config(
                vec!["--planner-heatmap".into(), path.to_str().unwrap().into()].into_iter(),
                |key| match key {
                    "AUGUR_LOCAL_26B" => Some(addr(&backend)),
                    "AUGUR_LOCAL_120B" => Some(addr(&other)),
                    _ => None,
                },
            )
            .unwrap()
            .0
        };
        for bad_json in [
            r#"{"general":"0:\u+031","chat_short":"2:3"}"#,
            r#"{"general":"0:\uZ031","chat_short":"2:3"}"#,
        ] {
            fs::write(&path, bad_json).unwrap();
            let r = configure();
            planner_wire(&r, &[&backend], r#"{"prompt":"weather"}"#, None, Some(("general", "conservative")));
            planner_wire(&r, &[&backend], r#"{"prompt":"hello"}"#, None, Some(("chat_short", "fast")));
            let h = get_health(&r);
            assert_eq!(h["planner_enabled"].as_bool(), Some(true));
            assert_eq!(h["planner_hits"].as_u64(), Some(0), "{bad_json}");
            assert_eq!(h["planner_fallbacks"].as_u64(), Some(2), "{bad_json}");
        }
        fs::write(&path, r#"{"general":"0:\u0031","chat_short":"2:3"}"#).unwrap();
        let r = configure();
        fs::remove_dir_all(&tmp).unwrap();
        planner_wire(&r, &[&backend], r#"{"prompt":"weather"}"#, Some("0:1"), Some(("general", "conservative")));
        planner_wire(&r, &[&backend], r#"{"prompt":"hello"}"#, Some("2:3"), Some(("chat_short", "fast")));
        let h = get_health(&r);
        assert_eq!(h["planner_hits"].as_u64(), Some(2));
        assert_eq!(h["planner_fallbacks"].as_u64(), Some(0));
    }

    #[test]
    fn planner_forwards_trusted_policy_to_each_engine() {
        for tier in Tier::ALL {
            let backend = listen();
            let mut r = setup();
            r.local.insert(tier, backend.local_addr().unwrap());
            let request = |fields: &str| format!(r#"{{"model":"{}",{fields}}}"#, tier.model());
            let hello = request(r#""prompt":"hello""#);
            planner_wire(&r, &[&backend], &hello, None, None);
            r.planner = Some(Planner {
                snapshot: RwLock::new(Snapshot {
                    headers: parse_heatmap("rust_systems=0:1\nchat_short=1:3\n").unwrap(),
                    ..Snapshot::default()
                }),
                ..Planner::default()
            });
            for (fields, domain, policy, pairs) in [
                (
                    r#""prompt":"rustc lifetime""#,
                    "rust_systems",
                    "off",
                    Some("0:1"),
                ),
                (r#""prompt":"calculate 5 * 9""#, "code_math", "off", None),
                (r#""prompt":"hello","tools":[]"#, "tool_json", "off", None),
                (r#""prompt":"hello""#, "chat_short", "fast", Some("1:3")),
                (
                    r#""prompt":"Suggest a gift""#,
                    "general",
                    "conservative",
                    None,
                ),
            ] {
                planner_wire(
                    &r,
                    &[&backend],
                    &request(fields),
                    pairs,
                    Some((domain, policy)),
                );
            }
        }
    }

    #[test]
    fn planner_disabled_and_single_plan_across_retry() {
        let fast = listen();
        let general = listen();
        let mut r = setup();
        r.local.insert(Fast, fast.local_addr().unwrap());
        r.local.insert(General, general.local_addr().unwrap());
        planner_wire(&r, &[&fast], STREAM, None, None);
        let h = get_health(&r);
        assert_eq!(h["planner_enabled"].as_bool(), Some(false));
        assert_eq!(h["planner_hits"].as_u64(), Some(0));
        assert_eq!(h["planner_fallbacks"].as_u64(), Some(0));
        let pairs = (0..64)
            .map(|i| format!("0:{i}"))
            .collect::<Vec<_>>()
            .join(",");
        r.planner = Some(Planner {
            snapshot: RwLock::new(Snapshot {
                headers: parse_heatmap(&format!("chat_short={pairs}\n")).unwrap(),
                ..Snapshot::default()
            }),
            ..Planner::default()
        });
        planner_wire(
            &r,
            &[&fast, &general],
            STREAM,
            Some(&pairs),
            Some(("chat_short", "fast")),
        );
        let h = get_health(&r);
        assert_eq!(h["planner_hits"].as_u64(), Some(1));
        assert_eq!(h["planner_fallbacks"].as_u64(), Some(0));
        assert_eq!(
            h["failover_counts"].as_obj().unwrap()["gemma4"].as_u64(),
            Some(1)
        );
    }

    #[test]
    fn planner_startup_snapshot_and_fallback_over_http() {
        use std::{fs, os::unix::fs::symlink};
        let tmp = std::env::temp_dir().join(format!("turn-plan-{}", std::process::id()));
        fs::create_dir(&tmp).unwrap();
        let path = tmp.join("snapshot");
        let valid = tmp.join("valid");
        let backend = listen();
        let other = listen();
        let configure = |args: Vec<String>| {
            config(args.into_iter(), |key| match key {
                "AUGUR_LOCAL_26B" => Some(addr(&backend)),
                "AUGUR_LOCAL_120B" => Some(addr(&other)),
                "AUGUR_PLANNER_HEATMAP" => Some(path.to_str().unwrap().into()),
                _ => None,
            })
            .unwrap()
            .0
        };
        fs::write(
            &valid,
            "rust_systems=0:13,2:7\ncode_math=3:4\ntool_json=1:0\n",
        )
        .unwrap();
        let r = configure(vec![
            "--planner-heatmap".into(),
            valid.to_str().unwrap().into(),
        ]);
        let rust = r#"{"prompt":"Rust"}"#;
        planner_wire(
            &r,
            &[&backend],
            rust,
            Some("0:13,2:7"),
            Some(("rust_systems", "off")),
        );
        planner_wire(
            &r,
            &[&backend],
            r#"{"prompt":"math"}"#,
            Some("3:4"),
            Some(("code_math", "off")),
        );
        planner_wire(
            &r,
            &[&backend],
            r#"{"prompt":"hi","tools":[]}"#,
            Some("1:0"),
            Some(("tool_json", "off")),
        );
        planner_wire(
            &r,
            &[&backend],
            r#"{"prompt":"hello"}"#,
            None,
            Some(("chat_short", "fast")),
        );
        assert_eq!(get_health(&r)["planner_hits"].as_u64(), Some(3));
        assert_eq!(get_health(&r)["planner_fallbacks"].as_u64(), Some(1));
        for kind in [
            "missing",
            "symlink",
            "hardlink",
            "oversized",
            "broken",
            "binary",
            "directory",
        ] {
            match kind {
                "missing" => (),
                "symlink" => symlink(&valid, &path).unwrap(),
                "hardlink" => fs::hard_link(&valid, &path).unwrap(),
                "oversized" => fs::File::create(&path).unwrap().set_len(1_048_577).unwrap(),
                "broken" => fs::write(&path, "rust_systems=0:3\nbad").unwrap(),
                "binary" => fs::write(&path, b"rust_systems=0:3\xff").unwrap(),
                "directory" => fs::create_dir(&path).unwrap(),
                _ => unreachable!(),
            }
            let r = configure(vec![]);
            planner_wire(&r, &[&backend], rust, None, Some(("rust_systems", "off")));
            let h = get_health(&r);
            assert_eq!(h["planner_enabled"].as_bool(), Some(true));
            assert_eq!(h["planner_hits"].as_u64(), Some(0));
            assert_eq!(h["planner_fallbacks"].as_u64(), Some(1), "{kind}");
            match kind {
                "missing" => (),
                "directory" => fs::remove_dir(&path).unwrap(),
                _ => fs::remove_file(&path).unwrap(),
            }
        }
        fs::rename(&valid, &path).unwrap();
        let r = configure(vec![]);
        fs::remove_dir_all(&tmp).unwrap();
        planner_wire(
            &r,
            &[&backend],
            rust,
            Some("0:13,2:7"),
            Some(("rust_systems", "off")),
        );
    }


    #[test]
    fn planner_integer_control_bounds_match_receiver() {
        for enabled in [false, true] {
            let reasoning = listen();
            let mut r = setup();
            r.local.insert(Reasoning, reasoning.local_addr().unwrap());
            if enabled {
                r.planner = Some(Planner {
                    snapshot: RwLock::new(Snapshot {
                        headers: parse_heatmap("chat_short=2:7\ngeneral=2:7\n").unwrap(),
                        ..Snapshot::default()
                    }),
                    ..Planner::default()
                });
            }
            let cases: &[(&str, &str, bool)] = &[
                ("seed", "-0", true),
                ("seed", "0", true),
                ("seed", "9223372036854775807", true),
                ("seed", "9223372036854775808", false),
                ("seed", "18446744073709551615", false),
                ("seed", "18446744073709551616", false),
                ("seed", "-1", false),
                ("seed", "0.0", false),
                ("seed", "1e0", false),
                ("reasoning_budget", "-0", true),
                ("reasoning_budget", "0", true),
                ("reasoning_budget", "131072", true),
                ("reasoning_budget", "131073", false),
                ("reasoning_budget", "9223372036854775807", false),
                ("reasoning_budget", "9223372036854775808", false),
                ("reasoning_budget", "18446744073709551615", false),
                ("reasoning_budget", "18446744073709551616", false),
                ("reasoning_budget", "-1", false),
                ("max_tokens", "-0", false),
                ("max_tokens", "0", false),
                ("max_tokens", "1", true),
                ("max_tokens", "131072", true),
                ("max_tokens", "131073", false),
                ("max_tokens", "9223372036854775808", false),
                ("max_tokens", "18446744073709551615", false),
                ("max_tokens", "18446744073709551616", false),
            ];
            let mut want_hits = 0u64;
            for &(field, raw_num, accept) in cases {
                let req = format!(
                    r#"{{"model":"reasoning","messages":[{{"role":"user","content":"hello"}}],"{field}":{raw_num}}}"#
                );
                let front = listen();
                let (mut client, server) = pair(&front);
                write!(
                    client,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n\r\n{req}",
                    addr(&front),
                    req.len()
                )
                .unwrap();
                let (status, delivered) = if accept {
                    let up = reasoning.try_clone().unwrap();
                    up.set_nonblocking(true).unwrap();
                    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let done_bg = done.clone();
                    let jh = std::thread::spawn(move || {
                        let deadline = Instant::now() + Duration::from_secs(2);
                        let (mut peer, _) = loop {
                            match up.accept() {
                                Ok(v) => break v,
                                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                                    if done_bg.load(Ordering::Acquire) || Instant::now() >= deadline
                                    {
                                        return None;
                                    }
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                                Err(e) => panic!("accept failed: {e}"),
                            }
                        };
                        peer.set_nonblocking(false).unwrap();
                        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                        let mut reader = BufReader::new(peer.try_clone().unwrap());
                        let mut content_len = 0usize;
                        loop {
                            let mut line = String::new();
                            let n = reader.read_line(&mut line).unwrap();
                            assert!(n > 0);
                            if line == "\r\n" || line == "\n" {
                                break;
                            }
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap();
                                }
                            }
                        }
                        let mut body = vec![0u8; content_len];
                        reader.read_exact(&mut body).unwrap();
                        peer.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
                        )
                        .unwrap();
                        Some(body)
                    });
                    r.handle(server);
                    done.store(true, Ordering::Release);
                    let mut reply = Vec::new();
                    client.read_to_end(&mut reply).unwrap();
                    let forwarded = jh.join().unwrap();
                    assert!(
                        reply.starts_with(b"HTTP/1.1 200 OK\r\n"),
                        "enabled={enabled} {field}={raw_num}: {reply:?}"
                    );
                    let forwarded = forwarded.expect("upstream did not receive accepted request");
                    let parsed = strict_json_parse(std::str::from_utf8(&forwarded).unwrap()).unwrap();
                    let got = parsed.get(field).unwrap();
                    assert_eq!(
                        got.as_num_str(),
                        Some(raw_num),
                        "enabled={enabled} {field}={raw_num}"
                    );
                    let want_val = raw_num.parse::<i64>().unwrap() as u64;
                    assert_eq!(got.as_u64(), Some(want_val), "enabled={enabled} {field}={raw_num}");
                    if enabled {
                        want_hits += 1;
                    }
                    (200u16, 1usize)
                } else {
                    let up = reasoning.try_clone().unwrap();
                    up.set_nonblocking(true).unwrap();
                    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let done_bg = done.clone();
                    let jh = std::thread::spawn(move || {
                        let mut seen = false;
                        while !done_bg.load(Ordering::Acquire) {
                            match up.accept() {
                                Ok((mut peer, _)) => {
                                    seen = true;
                                    let _ = peer.write_all(
                                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
                                    );
                                }
                                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                                Err(_) => break,
                            }
                        }
                        seen
                    });
                    r.handle(server);
                    done.store(true, Ordering::Release);
                    let seen = jh.join().unwrap();
                    let mut reply = Vec::new();
                    client.read_to_end(&mut reply).unwrap();
                    assert_eq!(reply, BAD_REQUEST, "enabled={enabled} {field}={raw_num}");
                    assert!(!seen, "unexpected upstream delivery for enabled={enabled} {field}={raw_num}");
                    (400u16, 0usize)
                };
                let h = get_health(&r);
                assert_eq!(
                    h["planner_hits"].as_u64(),
                    Some(want_hits),
                    "enabled={enabled} {field}={raw_num} status={status} delivered={delivered}"
                );
                assert_eq!(
                    h["planner_fallbacks"].as_u64(),
                    Some(0),
                    "enabled={enabled} {field}={raw_num}"
                );
            }
        }
    }

    #[test]
    fn planner_latency_budget() {
        use std::hint::black_box;
        let planner = Planner {
            snapshot: RwLock::new(Snapshot {
                headers: parse_heatmap(&DOMAINS.map(|d| format!("{d}=2:7")).join("\n")).unwrap(),
                ..Snapshot::default()
            }),
            ..Planner::default()
        };
        let body = Object::new();
        let long = "x".repeat(MAX_BODY - 128);
        let boundary = "a ".repeat(1024);
        let messages = Object::from([(
            "messages".to_owned(),
            JsonValue::Arr(vec![
                JsonValue::Obj(Object::from([
                    ("role".into(), JsonValue::Str("user".into())),
                    ("content".into(), JsonValue::Str("a ".repeat(16)))
                ]));
                64
            ]),
        )]);
        for (name, obj, user, total) in [
            ("short", &body, "hello", 5),
            ("rust", &body, "cargo build", 11),
            ("boundary", &body, boundary.as_str(), boundary.len()),
            ("history", &messages, "a ", 2048),
            ("long", &body, long.as_str(), long.len()),
        ] {
            let warmup = if cfg!(debug_assertions) { 8 } else { 64 };
            let n = if cfg!(debug_assertions) { 64 } else { 1000 };
            for _ in 0..warmup {
                black_box(planner.plan(black_box(obj), black_box(user), black_box(total), false));
            }
            let mut samples = Vec::with_capacity(n as usize);
            let start = Instant::now();
            for _ in 0..n {
                let tick = Instant::now();
                black_box(planner.plan(black_box(obj), black_box(user), black_box(total), false));
                samples.push(tick.elapsed());
            }
            let avg = start.elapsed() / n;
            samples.sort_unstable();
            let median = samples[samples.len() / 2];
            let p99 = samples[(samples.len() * 99) / 100];
            let peak = *samples.last().unwrap_or(&Duration::ZERO);
            eprintln!(
                "planner {name} warmup={warmup} n={n} mean_ns={} median_ns={} p99_ns={} max_ns={}",
                avg.as_nanos(),
                median.as_nanos(),
                p99.as_nanos(),
                peak.as_nanos()
            );
            assert!(median < Duration::from_millis(1), "{name} median={median:?}");
            if !cfg!(debug_assertions) {
                assert!(p99 < Duration::from_millis(1), "{name} p99={p99:?}");
            }
        }
    }

    #[test]
    fn chat_routes() {
        let front = listen();
        let small = listen();
        let large = listen();
        let peer = listen();
        let router =
            Router::new(&addr(&small), &addr(&large), &format!("n={}", addr(&peer))).unwrap();
        assert!(Router::new(&addr(&small), &addr(&large), "n=0.0.0.0:7").is_err());
        for (model, node, expected) in [
            ("26b", &small, "google/gemma"),
            ("120b", &large, "openai/gpt"),
            ("peer/n/120b", &peer, "openai/gpt"),
        ] {
            std::thread::scope(|s| {
                s.spawn(|| {
                    let (mut con, _) = node.accept().unwrap();
                    let mut reader = BufReader::new(&mut con);
                    let mut len = 0;
                    loop {
                        let mut line = String::new();
                        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                        if line == "\r\n" {
                            break;
                        }
                        if let Some(v) = line.strip_prefix("Content-Length: ") {
                            len = v.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0; len];
                    reader.read_exact(&mut body).unwrap();
                    assert!(String::from_utf8(body).unwrap().contains(expected));
                    con.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n\n")
                        .unwrap();
                });
                s.spawn(|| router.route(&mut front.accept().unwrap().0).unwrap());
                let mut c = TcpStream::connect(addr(&front)).unwrap();
                let body = format!(r#"{{"model":"{model}","prompt":"hello","stream":true}}"#);
                write!(
                    c,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n\r\n{body}",
                    addr(&front), body.len()
                )
                .unwrap();
                let mut reply = String::new();
                c.read_to_string(&mut reply).unwrap();
                assert!(reply.ends_with("data: [DONE]\n\n"));
            });
        }
    }

    fn setup() -> Router {
        config(
            [
                "--small",
                "127.0.0.1:101",
                "--large",
                "127.0.0.1:102",
                "--fast-url",
                "http://127.0.0.1:103",
                "--long",
                "127.0.0.1:104",
                "--nodes",
                concat!("edge=100.64", ".0.1:81"),
            ]
            .into_iter()
            .map(str::to_owned),
            |_| None,
        )
        .unwrap()
        .0
    }

    #[test]
    fn selection_and_pins() {
        let r = setup();
        for (msg, want) in [
            ("hi".into(), Fast),
            ("x".repeat(512), Fast),
            ("x".repeat(513), General),
            ("debug this python function".into(), Reasoning),
            ("x".repeat(32763), General),
            ("x".repeat(32764), Long),
        ] {
            let raw = format!(
                r#"{{"model":"augur-liquid-core","messages":[{{"role":"system","content":"code"}},{{"role":"user","content":"{msg}"}}]}}"#
            );
            let req = r.parse(raw.as_bytes()).unwrap();
            assert_eq!(req.tier, want);
            assert!(r.targets(&req).iter().all(|(_, a)| a.ip().is_loopback()));
            assert_eq!(r.targets(&req).len(), 4);
        }
        for (name, tier) in [
            ("fast", Fast),
            ("general", General),
            ("reasoning", Reasoning),
            ("long", Long),
        ] {
            for id in [name, tier.model(), tier.label()] {
                let raw = format!(r#"{{"model":"peer/edge/{id}","prompt":"hi"}}"#);
                let req = r.parse(raw.as_bytes()).unwrap();
                assert_eq!(
                    r.targets(&req),
                    [(tier, r.peers["edge"]), (tier, r.local[&tier])]
                );
            }
        }
        let visual=r.parse(br#"{"model":"auto","prompt":"hi","image_rgb":{"width":1,"height":1,"data":"AAAA"}}"#).unwrap();
        assert_eq!(r.targets(&visual), [(General, r.local[&General])]);
        let (legacy, bind) = config(std::iter::empty(), |k| match k {
            "AUGUR_LOCAL_26B" => Some("127.0.0.1:11".into()),
            "AUGUR_LOCAL_120B" => Some("127.0.0.1:12".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(bind.to_string(), "127.0.0.1:18439");
        let req = legacy.parse(br#"{"prompt":"code"}"#).unwrap();
        assert_eq!(legacy.targets(&req), [(General, legacy.local[&General])]);
        let auto = legacy
            .parse(br#"{"model":"auto","prompt":"hello"}"#)
            .unwrap();
        assert_eq!(legacy.targets(&auto)[0].0, General);
    }

    #[test]
    fn bridge_local_and_peer_policies_are_distinct() {
        for raw in [
            "127.0.0.1:18439",
            concat!("172.", "18", ".0.1:18439"),
            concat!("10.0", ".0.2:18438"),
            concat!("192.168", ".1.10:18440"),
            concat!("172.16", ".0.1:1"),
            concat!("172.31", ".255.254:65535"),
        ] {
            assert_eq!(local(raw).unwrap().to_string(), raw);
        }
        for raw in [
            "0.0.0.0:18439",
            concat!("127.0", ".0.2:1"),
            concat!("169.254", ".169.254:80"),
            concat!("100.64", ".0.1:18439"),
            concat!("100.127", ".255.254:80"),
            concat!("8.8", ".8.8:18439"),
            concat!("172.15", ".255.254:80"),
            concat!("172.32", ".0.1:80"),
            concat!("10.0", ".0.0:80"),
            concat!("192.168", ".1.255:80"),
            concat!("224.0", ".0.1:80"),
            concat!("255.255", ".255.255:80"),
            "[::]:18439",
            concat!("[::ff", "ff:172", ".18.0.1]:80"),
            concat!("[fd", "00::1]:80"),
            concat!("172.", "18", ".0.1:0"),
            concat!("172.", "18", ".0.1:018439"),
            concat!("172.018", ".0.1:80"),
            concat!("172.", "18", ".0.1:80 "),
            "localhost:80",
        ] {
            assert!(local(raw).is_err(), "{raw}");
        }
        let router = |nodes| Router::new(concat!("10.0", ".0.2:18438"), concat!("172.", "18", ".0.1:18441"), nodes);
        assert!(router(concat!("edge=172.", "18", ".0.1:18440")).is_err());
        assert!(router(concat!("edge=100.64", ".0.1:18440")).is_ok());
    }

    #[test]
    fn bridge_service_argv_and_http_health() {
        let args = [
            "serve",
            "--http-bind",
            concat!("172.", "18", ".0.1:18439"),
            "--socket",
            "/tmp/augur-liquid-core.sock",
            "--fast-url",
            concat!("http://172.", "18", ".0.1:18438"),
            "--gemma4-url",
            concat!("http://172.", "18", ".0.1:18440"),
            "--gpt-oss-url",
            concat!("http://172.", "18", ".0.1:18441"),
        ];
        let (r, bind) = config(args.into_iter().map(str::to_owned), |_| None).unwrap();
        assert_eq!(bind.to_string(), concat!("172.", "18", ".0.1:18439"));
        assert_eq!(
            r.local,
            BTreeMap::from([
                (Fast, concat!("172.", "18", ".0.1:18438").parse().unwrap()),
                (General, concat!("172.", "18", ".0.1:18440").parse().unwrap()),
                (Reasoning, concat!("172.", "18", ".0.1:18441").parse().unwrap()),
            ])
        );
        let h = get_health(&r);
        assert!(matches!(h.get("status"), Some(JsonValue::Str(s)) if s == "ok"));
        assert!(!r.health_json().contains(concat!("172.", "18.")));
        let mut headers = Headers {
            host: Some(bind.to_string()),
            origin: Some(format!("http://{bind}")),
            ..Headers::default()
        };
        headers.validate_authority(bind).unwrap();
        headers.origin = Some(concat!("http://172.", "18", ".0.2:18439").into());
        assert!(headers.validate_authority(bind).is_err());
    }

    #[test]
    fn bridge_flags_are_unambiguous() {
        let parse = |extra: &[&str]| {
            config(
                ["--gemma4-url", concat!("10.0", ".0.1:1"), "--gpt-oss-url", concat!("10.0", ".0.2:2")]
                    .into_iter()
                    .chain(extra.iter().copied())
                    .map(str::to_owned),
                |_| None,
            )
        };
        assert_eq!(parse(&[]).unwrap().1.to_string(), "127.0.0.1:18439");
        for bad in [
            &["serve"][..],
            &["--socket"],
            &["--socket", ""],
            &["--socket", "   "],
            &["--socket", "--bind"],
            &["--socket", "-"],
            &["--socket", "bad\npath"],
            &["--socket", "a", "--socket", "b"],
            &["--bind", "127.0.0.1:3", "--http-bind", concat!("10.0", ".0.1:4")],
            &["--http-bind", "127.0.0.1:3", "--bind", concat!("10.0", ".0.1:4")],
            &["--general-url", "127.0.0.1:3"],
            &["--gemma-url", "127.0.0.1:3"],
            &["--reasoning-url", "127.0.0.1:3"],
            &["--gpt-url", "127.0.0.1:3"],
            &["--nodes", concat!("edge=172.", "18", ".0.1:3")],
            &["--http-bind", concat!("10.0", ".0.1:1")],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        for prefix in [&["start"][..], &["serve", "serve"]] {
            let args =
                prefix
                    .iter()
                    .copied()
                    .chain(["--26b", "127.0.0.1:1", "--120b", "127.0.0.1:2"]);
            assert!(config(args.map(str::to_owned), |_| None).is_err());
        }
    }

    #[test]
    fn private_endpoints_and_client_validation() {
        for raw in ["127.0.0.1:1", concat!("100.64", ".0.1:65535"), concat!("100.127", ".255.254:1")] {
            assert!(address(raw).is_ok());
        }
        for raw in [
            concat!("127.0", ".0.2:1"),
            concat!("100.63", ".255.255:1"),
            concat!("100.64", ".0.0:65535"),
            concat!("100.127", ".255.255:1"),
            concat!("100.128", ".0.0:1"),
            concat!("100.100", ".100.200:80"),
            concat!("100.100", ".100.100:80"),
            concat!("169.254", ".169.254:80"),
            concat!("10.0", ".0.1:80"),
            concat!("8.8", ".8.8:80"),
            "127.0.0.1:0001",
            "localhost:8",
            "[::1]:80",
            "127.0.0.1:0",
            concat!("100.64", ".0.1:80/"),
            concat!("127.0.0.1:80@8.", "8.8.8:1"),
        ] {
            assert!(address(raw).is_err(), "{raw}");
        }
        for pair in ["", "--unknown", "--nodes", "--fast-url", "--bind", "--26b"] {
            let args = [
                "--26b",
                "127.0.0.1:1",
                "--120b",
                "127.0.0.1:2",
                pair,
                concat!("100.64", ".0.1:90"),
            ];
            assert!(config(args.into_iter().map(str::to_string), |_| None).is_err());
        }
        for n in [
            concat!("n=100.64", ".0.1:1,"),
            concat!("n=100.64", ".0.1:1,n=100.64", ".0.2:1"),
            "n=127.0.0.1:1,b=127.0.0.1:1",
            "bad/name=127.0.0.1:2",
        ] {
            assert!(Router::new("127.0.0.1:11", "127.0.0.1:12", n).is_err());
        }
        let r = setup();
        for body in [
            r#"{"model":"peer/x/26b","prompt":"hi"}"#,
            r#"{"model":"peer/edge/peer/edge/26b","prompt":"hi"}"#,
            r#"{"model":"http://127.0.0.1:123","prompt":"hi"}"#,
            r#"{"prompt":"hi","url":"http://outside"}"#,
            r#"{"prompt":"hi","stream":1}"#,
            r#"{"prompt":"hi","stream":true,"stream":false}"#,
            r#"{"max_tokens":0,"prompt":"hi"}"#,
            r#"{"stop":[false],"prompt":"hi"}"#,
            r#"{"cache_prompt":0,"prompt":"hi"}"#,
            r#"{"stream_options":{"include_usage":true},"prompt":"hi"}"#,
            r#"{"chat_template_kwargs":{"url":"outside"},"prompt":"hi"}"#,
            r#"{"messages":[{"role":"user","content":"hi","url":"outside"}]}"#,
            r#"{"messages":[]}"#,
            r#"{"messages":[{"role":"user","content":{}}]}"#,
            r#"{"messages":[],"prompt":"hi"}"#,
            r#"{"max_tokens":-1,"prompt":"hi"}"#,
            r#"{"model":"fast","prompt":"hi","image_rgb":{"width":1,"height":1,"data":"AAAA"}}"#,
        ] {
            assert!(r.parse(body.as_bytes()).is_err(), "{body}");
        }
        for line in [
            "Content-Length: +1\r\n",
            "Content-Length : 1\r\n",
            "Content-Length: 1\r\ncontent-length: 1\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Content-Length: 1\r\nTransfer-Encoding: chunked\r\n",
            "Bad/Key: v\r\n",
            "Host: x\r\nHost: y\r\n",
        ] {
            let raw = format!("{line}\r\n");
            let mut budget = HEADER;
            assert!(headers(&mut raw.as_bytes(), &mut budget, false).is_err());
        }
    }

    fn call(r: &Router, body: &str, interact: impl FnOnce(&mut TcpStream)) {
        let front = listen();
        let mut c = TcpStream::connect(front.local_addr().unwrap()).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(4))).unwrap();
        let mut server = front.accept().unwrap().0;
        std::thread::scope(|s| {
            s.spawn(move || r.route(&mut server).unwrap());
            write!(
            c,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n\r\n{body}",
            addr(&front), body.len()
        )
            .unwrap();
            interact(&mut c);
            drop(c);
        });
    }
    fn accepted(l: &TcpListener) -> TcpStream {
        l.set_nonblocking(true).unwrap();
        let end = Instant::now() + Duration::from_secs(4);
        let s = loop {
            if let Ok((s, _)) = l.accept() {
                break s;
            }
            assert!(Instant::now() < end, "upstream not selected");
            std::thread::sleep(Duration::from_millis(2));
        };
        s.set_nonblocking(false).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        s
    }
    fn upstream(l: &TcpListener, tier: Tier) -> TcpStream {
        let s = accepted(l);
        let raw = request(&s).unwrap().unwrap();
        let v = strict_json_parse(std::str::from_utf8(&raw).unwrap()).unwrap();
        assert_eq!(v.as_obj().unwrap()["model"].as_str(), Some(tier.model()));
        s.set_nodelay(true).unwrap();
        s
    }
    fn take_headers(r: &mut impl BufRead) -> String {
        let mut headers = String::new();
        while !headers.ends_with("\r\n\r\n") {
            assert!(r.read_line(&mut headers).unwrap() > 0);
        }
        headers
    }
    const STREAM: &str = r#"{"model":"augur-liquid-core","prompt":"hello","stream":true}"#;
    const SSE: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n";
    #[test]
    fn live_partial_chunk_and_utf8() {
        let l = listen();
        let mut r = setup();
        r.local.insert(Fast, l.local_addr().unwrap());
        call(&r, STREAM, |client| {
            let mut peer = upstream(&l, Fast);
            write!(
                peer,
                "{SSE}Transfer-Encoding: chunked\r\nX-Augur-Weight-Selected: bogus\r\n\r\n"
            )
            .unwrap();
            let mut reader = BufReader::new(client);
            let headers = take_headers(&mut reader);
            assert!(headers.contains("X-Augur-Weight-Selected: gemma-4-e4b\r\n"));
            assert!(headers.contains("X-Augur-Route-Reason: fast-tier-pack\r\n"));
            assert!(headers.contains("X-Augur-Failover: false\r\n"));
            assert!(!headers.contains("bogus") && !headers.contains("Transfer-Encoding"));
            let data =
                "data: {\"choices\":[{\"delta\":{\"content\":\"雪!\"}}]}\n\ndata: [DONE]\n\n";
            let split = data.find('雪').unwrap() + 1;
            write!(peer, "{:x};fixture=1\r\n", data.len()).unwrap();
            peer.write_all(&data.as_bytes()[..split]).unwrap();
            // The producer waits for the client to read an incomplete HTTP
            // chunk, SSE event and UTF-8 scalar before it releases the rest.
            let mut bytes = vec![0; split];
            reader.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, &data.as_bytes()[..split]);
            peer.write_all(&data.as_bytes()[split..]).unwrap();
            peer.write_all(b"\r\n0\r\n\r\n").unwrap();
            reader.read_to_end(&mut bytes).unwrap();
            assert_eq!(bytes, data.as_bytes());
        });
    }
    #[test]
    fn cancel_during_silence_and_decode() {
        for stage in 0..3 {
            let l = listen();
            let mut r = setup();
            r.local.insert(Fast, l.local_addr().unwrap());
            call(&r, STREAM, |client| {
                let mut peer = upstream(&l, Fast);
                if stage > 0 {
                    write!(peer, "{SSE}\r\n").unwrap();
                    let mut reader = BufReader::new(&mut *client);
                    let _ = take_headers(&mut reader);
                    if stage == 2 {
                        peer.write_all(b"data: 1\n\n").unwrap();
                        let mut b = [0; 9];
                        reader.read_exact(&mut b).unwrap();
                        assert_eq!(&b, b"data: 1\n\n");
                    }
                }
                client.shutdown(std::net::Shutdown::Both).unwrap();
                assert_eq!(peer.read(&mut [0]).unwrap(), 0);
            });
            assert!(!r.cooling(l.local_addr().unwrap()));
        }
    }
    fn reply_json(peer: &mut TcpStream) {
        let body = "{ \"ok\": true }\n";
        write!(
            peer,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    }
    #[test]
    fn peer_cooldown_isolated_and_recovers() {
        let a = listen();
        let b = listen();
        let local = listen();
        let r = Router::new(
            &addr(&local),
            "127.0.0.1:2",
            &format!("a={},b={}", addr(&a), addr(&b)),
        )
        .unwrap();
        let peer_a = a.local_addr().unwrap();
        for i in 0..4 {
            if i == 3 {
                r.failed
                    .lock()
                    .unwrap()
                    .insert(peer_a, Instant::now() - COOLDOWN);
            }
            let name = if i == 2 { "b" } else { "a" };
            let data = format!(r#"{{"model":"peer/{name}/26b","prompt":"hello"}}"#);
            call(&r, &data, |client| {
                if i == 0 {
                    let mut failed = upstream(&a, General);
                    failed.write_all(b"HTTP/1.1 503 Busy\r\n\r\n").unwrap();
                }
                let mut ok = upstream(
                    if i < 2 {
                        &local
                    } else if i == 2 {
                        &b
                    } else {
                        &a
                    },
                    General,
                );
                reply_json(&mut ok);
                let mut response = String::new();
                client.read_to_string(&mut response).unwrap();
                assert!(response.contains(&format!("X-Augur-Failover: {}\r\n", i < 2)));
                assert!(response.ends_with("\r\n\r\n{ \"ok\": true }\n"));
                assert!(a.accept().is_err());
            });
            assert_eq!(r.cooling(peer_a), i < 3);
        }
    }
    #[test]
    fn stalled_peer_and_bad_frames_fall_back_once() {
        for frame in [
            "",
            "HTTP/1.1 302 Found\r\nLocation: http://outside\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n",
        ] {
            let a=listen(); let local=listen();
            let r=Router::new(&addr(&local),"127.0.0.1:2",&format!("a={}",addr(&a))).unwrap();
            call(&r,r#"{"model":"peer/a/26b","prompt":"hi"}"#,|client|{
                let mut failed=upstream(&a,General);
                failed.write_all(frame.as_bytes()).unwrap();
                let mut good=upstream(&local,General);
                reply_json(&mut good);
                let mut response=String::new();
                client.read_to_string(&mut response).unwrap();
                assert!(response.starts_with("HTTP/1.1 200 OK"));
                assert!(response.contains("X-Augur-Failover: true"));
                assert!(!response.contains("Location"));
            });
        }
    }
    #[test]
    fn no_replay_after_commit() {
        let a = listen();
        let fallback = listen();
        let mut r = Router::new(&addr(&fallback), "127.0.0.1:2", "").unwrap();
        r.local.insert(Fast, a.local_addr().unwrap());
        call(&r, STREAM, |client| {
            let mut peer = upstream(&a, Fast);
            write!(
                peer,
                "{SSE}Transfer-Encoding: chunked\r\n\r\n50\r\ndata: partial"
            )
            .unwrap();
            drop(peer);
            let mut response = String::new();
            client.read_to_string(&mut response).unwrap();
            assert!(response.ends_with("\r\n\r\ndata: partial"));
            assert_eq!(response.matches("HTTP/1.1").count(), 1);
        });
        fallback.set_nonblocking(true).unwrap();
        assert!(fallback.accept().is_err());
    }
    fn front_request(wire: &str) -> bool {
        let front = listen();
        let mut c = TcpStream::connect(addr(&front)).unwrap();
        let server = front.accept().unwrap().0;
        c.write_all(
            wire.replace("$host", &addr(&front))
                .replace("$port", &front.local_addr().unwrap().port().to_string())
                .as_bytes(),
        )
        .unwrap();
        c.shutdown(std::net::Shutdown::Write).unwrap();
        request(&server).is_ok()
    }

    #[test]
    fn rev2_authority_and_framing() {
        for fields in [
            "Host: $host",
            "Host: $host\r\nOrigin: http://$host",
            "Host: localhost:$port\r\nOrigin: http://LOCALHOST:$port",
        ] {
            assert!(front_request(&format!(
                "GET /health HTTP/1.1\r\n{fields}\r\n\r\n"
            )));
        }
        for fields in [
            "",
            "Host: localhost",
            "Host: 127.0.0.1:0",
            "Host: elsewhere.example:$port",
            "Host: $host\r\nHost: $host",
            "Host: $host\r\nOrigin: null",
            "Host: $host\r\nOrigin: http://localhost:$port",
            "Host: $host\r\nOrigin: http://$host/",
            "Host: $host\r\nOrigin: https://$host",
            "Host: $host\r\nOrigin: http://$host\r\nOrigin: http://$host",
            "Host: $host\r\nX-Note: a\rb",
            "Host: $host\r\nX-Note: a\nb",
            "Host: $host\r\nContent-Length: +0",
            "Host: $host\r\nContent-Length: 0,0",
            "Host: $host\r\nContent-Length: 0\r\nContent-Length: 0",
            "Host: $host\r\nTransfer-Encoding: identity",
            "Host: $host\r\nTransfer-Encoding: chunked\r\nContent-Length: 0",
        ] {
            assert!(
                !front_request(&format!("GET /health HTTP/1.1\r\n{fields}\r\n\r\n")),
                "{fields:?}"
            );
        }
        for len in ["+2", "2,2", "-1", "18446744073709551616", "1048577"] {
            assert!(!front_request(&format!("POST /v1/chat/completions HTTP/1.1\r\nHost: $host\r\nContent-Length: {len}\r\n\r\n{{}}")));
        }
    }

    #[test]
    fn rev2_max_wire_body_expands_and_fails_over() {
        let first = listen();
        let fallback = listen();
        // Long is absent, so auto tries reasoning, then the longer general ID.
        let r = Router::new(&addr(&fallback), &addr(&first), "").unwrap();
        let mut data = String::from(r#"{"model":"auto","prompt":""#);
        data.push_str(&"x".repeat(MAX_BODY - data.len() - 2));
        data.push_str("\"}");
        assert_eq!(data.len(), MAX_BODY);
        call(&r, &data, |client| {
            for (backend, tier) in [(&first, Reasoning), (&fallback, General)] {
                let mut peer = accepted(backend);
                let mut reader = BufReader::new(&peer);
                let h = take_headers(&mut reader);
                let len: usize = h
                    .lines()
                    .find_map(|s| s.strip_prefix("Content-Length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                assert_eq!(len, MAX_BODY - 4 + tier.model().len());
                let mut payload = vec![0; len];
                reader.read_exact(&mut payload).unwrap();
                assert!(std::str::from_utf8(&payload)
                    .unwrap()
                    .contains(tier.model()));
                if tier == Reasoning {
                    peer.write_all(b"HTTP/1.1 503 Busy\r\n\r\n").unwrap();
                } else {
                    reply_json(&mut peer);
                }
            }
            let mut out = String::new();
            client.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 200") && out.contains("X-Augur-Failover: true"));
        });
    }

    #[test]
    fn rev2_client_errors_are_terminal() {
        let primary = listen();
        let fallback = listen();
        let mut r = Router::new(&addr(&fallback), "127.0.0.1:2", "").unwrap();
        r.local.insert(Fast, primary.local_addr().unwrap());
        fallback.set_nonblocking(true).unwrap();
        for (code, mime, body) in [
            (400, "text/plain; charset=utf-8", "bad field\n"),
            (404, "application/problem+json", "{}"),
            (422, "application/json", ""),
        ] {
            call(&r, STREAM, |client| {
                let mut peer = upstream(&primary, Fast);
                write!(peer,"HTTP/1.1 {code} Refused\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
                drop(peer);
                let mut out = String::new();
                client.read_to_string(&mut out).unwrap();
                assert!(out.starts_with(&format!("HTTP/1.1 {code} ")), "{out}");
                assert!(out.contains(&format!("Content-Type: {mime}\r\n")));
                assert_eq!(out.split_once("\r\n\r\n").unwrap().1, body);
            });
            assert!(r.failed.lock().unwrap().is_empty());
            assert!(fallback.accept().is_err());
        }
    }

    #[test]
    fn rev2_chunked_trailers() {
        for declaration in ["", "Trailer: Server-Timing, X-Stats\r\n"] {
            let l = listen();
            let mut r = setup();
            r.local.clear();
            r.local.insert(Fast, l.local_addr().unwrap());
            call(&r, STREAM, |client| {
                let mut peer = upstream(&l, Fast);
                write!(peer,"{SSE}Transfer-Encoding: chunked\r\n{declaration}\r\ne\r\ndata: [DONE]\n\n\r\n0\r\nServer-Timing: app;dur=12\r\nX-Stats: a\r\n\r\n").unwrap();
                drop(peer);
                let mut reply = String::new();
                client.read_to_string(&mut reply).unwrap();
                assert_eq!(reply.split_once("\r\n\r\n").unwrap().1, "data: [DONE]\n\n");
                assert!(!reply.contains("Server-Timing"));
            });
            assert!(!r.cooling(l.local_addr().unwrap()));
        }
    }

    #[test]
    fn bounded_trailers_and_framing() {
        for fields in [
            "Content-Length: 3\r\n".to_string(),
            "Transfer-Encoding: chunked\r\n".to_string(),
            "Bad Name: value\r\n".to_string(),
            "X-Long: ".to_string() + &"a".repeat(8192) + "\r\n",
            "X-Field: value\r\n".repeat(65),
            format!("X: {}\r\n", "x".repeat(4000)).repeat(5),
            "Missing colon\r\n".to_string(),
        ] {
            let frame = format!("{fields}\r\n");
            let mut budget = 1 << 20;
            assert!(trailers(&mut frame.as_bytes(), &mut budget).is_err());
        }
        let mut budget = HEADER;
        assert!(trailers(&mut &b"X: one\r\n"[..], &mut budget).is_err());
        let mut short = 5;
        assert!(trailers(&mut &b"X: 1\r\n\r\n"[..], &mut short).is_err());
        for raw in [
            "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n",
            "Transfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n",
            "Trailer: Content-Length\r\nTransfer-Encoding: chunked\r\n\r\n",
            "Trailer: X-Info\r\nContent-Length: 1\r\n\r\n",
        ] {
            let mut budget = HEADER;
            assert!(headers(&mut raw.as_bytes(), &mut budget, true).is_err());
        }
    }

    #[test]
    fn nonretryable_status_never_replays_even_with_bad_framing() {
        let l = listen();
        let fallback = listen();
        fallback.set_nonblocking(true).unwrap();
        let mut r = Router::new(&addr(&fallback), "127.0.0.1:2", "").unwrap();
        r.local.insert(Fast, l.local_addr().unwrap());
        for (frame, status) in [
            ("HTTP/1.1 404 Missing\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n","502"),
            ("HTTP/1.1 422 Unprocessable\r\nContent-Length: 42\r\n\r\ntruncated","422"),
            ("HTTP/1.1 400 Invalid\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nbad\r\n0\r\nServer-Timing: app\r\n\r\n","400"),
        ] {
            call(&r,STREAM,|client| {
                let mut peer=upstream(&l, Fast);
                peer.write_all(frame.as_bytes()).unwrap();
                drop(peer);
                let mut out=String::new();
                client.read_to_string(&mut out).unwrap();
                assert!(out.starts_with(&format!("HTTP/1.1 {status} ")));
                if status=="400" {
                    assert!(out.ends_with("\r\n\r\nbad"));
                }
            });
            assert!(r.failed.lock().unwrap().is_empty());
            assert!(fallback.accept().is_err());
        }
    }

    fn pair(front: &TcpListener) -> (TcpStream, TcpStream) {
        let c = TcpStream::connect(addr(front)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        (c, front.accept().unwrap().0)
    }

    #[test]
    fn client_error_reply_is_complete() {
        let front = listen();
        for body in ["{", r#"{"model":"invalid","prompt":"abc"}"#] {
            let (mut client, server) = pair(&front);
            write!(client,"POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n\r\n{body}",addr(&front),body.len()).unwrap();
            let shared = server.try_clone().unwrap();
            assert!(setup().route(&mut shared.try_clone().unwrap()).is_err());
            #[cfg(target_os = "linux")]
            {
                use std::os::fd::AsRawFd;
                let info =
                    std::fs::read_to_string(format!("/proc/self/fdinfo/{}", shared.as_raw_fd()))
                        .unwrap();
                let flags = info.lines().find_map(|s| s.strip_prefix("flags:")).unwrap();
                assert_eq!(u32::from_str_radix(flags.trim(), 8).unwrap() & 0o4000, 0);
            }
            drop(shared);
            drop(server);
            let (mut client, server) = pair(&front);
            write!(client,"POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n\r\n{body}",addr(&front),body.len()).unwrap();
            setup().handle(server);
            let mut reply = Vec::new();
            client.read_to_end(&mut reply).unwrap();
            assert_eq!(reply, BAD_REQUEST);
        }
    }

    #[test]
    fn bounded_workers_and_accept_recovery() {
        let r = setup();
        let front = listen();
        let (mut a, sa) = pair(&front);
        let (mut b, sb) = pair(&front);
        let (mut busy, sc) = pair(&front);
        let incoming = [
            Err(ErrorKind::Interrupted.into()),
            Err(ErrorKind::ConnectionAborted.into()),
            Err(ErrorKind::WouldBlock.into()),
            Ok(sa),
            Ok(sb),
            Ok(sc),
        ];
        std::thread::scope(|s| {
            let worker = s.spawn(|| r.serve(incoming.into_iter(), 2));
            let mut rejected = Vec::new();
            busy.read_to_end(&mut rejected).unwrap();
            assert_eq!(rejected, BUSY);
            // The first worker is waiting for its request while the second serves health.
            for c in [&mut b, &mut a] {
                write!(c, "GET /health HTTP/1.1\r\nHost: {}\r\n\r\n", addr(&front)).unwrap();
                let mut out = String::new();
                c.read_to_string(&mut out).unwrap();
                assert!(out.starts_with("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"));
                let parsed = strict_json_parse(out.split_once("\r\n\r\n").unwrap().1).unwrap();
                let obj = parsed.as_obj().unwrap();
                assert_eq!(obj["status"].as_str(), Some("ok"));
            }
            worker.join().unwrap().unwrap();
        });
        assert_eq!(
            r.serve(std::iter::once(Err(ErrorKind::InvalidInput.into())), 1)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert!(r.serve(std::iter::empty(), WORKERS + 1).is_err());
    }

    fn get_health(r: &Router) -> BTreeMap<String, JsonValue> {
        let front = listen();
        let (mut c, mut srv) = pair(&front);
        let addr_str = addr(&front);
        let raw = std::thread::scope(|s| {
            s.spawn(move || r.route(&mut srv).unwrap());
            write!(c, "GET /health HTTP/1.1\r\nHost: {addr_str}\r\n\r\n").unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out
        });
        assert!(
            raw.starts_with("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"),
            "{raw}"
        );
        let body = raw.split_once("\r\n\r\n").unwrap().1;
        for forbidden in [
            "127.0.0.1",
            "http://",
            "https://",
            concat!("/ho", "me/"),
            "/tmp/",
            "prompt",
            "secret",
            "token",
            "password",
        ] {
            assert!(!body.contains(forbidden), "leaked {forbidden} in {body}");
        }
        let JsonValue::Obj(map) = strict_json_parse(body).unwrap() else {
            panic!("health body not an object: {body}");
        };
        map
    }

    #[test]
    fn upstream_ttfb_config_validation() {
        for bad_val in ["", "0", "99", "180001", "0100", "150ms", "-100", "+100", " 150"] {
            assert!(
                config(
                    [
                        "--26b",
                        "127.0.0.1:201",
                        "--120b",
                        "127.0.0.1:202",
                        "--upstream-ttfb-ms",
                        bad_val,
                    ]
                    .into_iter()
                    .map(str::to_owned),
                    |_| None,
                )
                .is_err(),
                "must reject --upstream-ttfb-ms={bad_val:?}"
            );
            assert!(
                config(
                    ["--26b", "127.0.0.1:201", "--120b", "127.0.0.1:202"]
                        .into_iter()
                        .map(str::to_owned),
                    |k| (k == "AUGUR_LIQUID_UPSTREAM_TTFB_MS").then(|| bad_val.to_owned()),
                )
                .is_err(),
                "must reject env AUGUR_LIQUID_UPSTREAM_TTFB_MS={bad_val:?}"
            );
        }
        // Duplicate flag refused.
        assert!(config(
            [
                "--26b",
                "127.0.0.1:201",
                "--120b",
                "127.0.0.1:202",
                "--upstream-ttfb-ms",
                "150",
                "--upstream-ttfb-ms",
                "200",
            ]
            .into_iter()
            .map(str::to_owned),
            |_| None,
        )
        .is_err());
        // Valid boundary values + CLI overriding env.
        for (raw, expected) in [("100", 100u64), ("180000", 180_000u64)] {
            let (r, _) = config(
                [
                    "--26b",
                    "127.0.0.1:201",
                    "--120b",
                    "127.0.0.1:202",
                    "--upstream-ttfb-ms",
                    raw,
                ]
                .into_iter()
                .map(str::to_owned),
                |k| (k == "AUGUR_LIQUID_UPSTREAM_TTFB_MS").then(|| "999".to_owned()),
            )
            .unwrap();
            assert_eq!(r.upstream_ttfb, Some(Duration::from_millis(expected)));
        }
        let r_env = config(
            ["--26b", "127.0.0.1:201", "--120b", "127.0.0.1:202"]
                .into_iter()
                .map(str::to_owned),
            |k| (k == "AUGUR_LIQUID_UPSTREAM_TTFB_MS").then(|| "250".to_owned()),
        )
        .unwrap()
        .0;
        assert_eq!(r_env.upstream_ttfb, Some(Duration::from_millis(250)));
    }

    #[test]
    fn fast_ttfb_failover_cooldown_and_telemetry() {
        let fast = listen();
        let general = listen();
        let reasoning = listen();
        let (mut r, _) = config(
            [
                "--fast-url",
                &format!("http://{}", addr(&fast)),
                "--general-url",
                &format!("http://{}", addr(&general)),
                "--reasoning-url",
                &format!("http://{}", addr(&reasoning)),
                "--upstream-ttfb-ms",
                "150",
            ]
            .into_iter()
            .map(str::to_owned),
            |_| None,
        )
        .unwrap();

        let h0 = get_health(&r);
        assert_eq!(h0["upstream_ttfb_ms"].as_u64(), Some(150));
        assert_eq!(h0["route_counts"].as_obj().unwrap()["fast"].as_u64(), Some(0));
        assert_eq!(
            h0["cooldown_active"].as_obj().unwrap()["fast"],
            JsonValue::Bool(false)
        );

        // 1. Stalled primary (Fast) exceeds 150ms TTFB -> fast failover to General (gemma4).
        let started = Instant::now();
        call(&r, STREAM, |client| {
            let stalled = upstream(&fast, Fast);
            let mut ok = upstream(&general, General);
            let sse_body = "data: [DONE]\n\n";
            write!(
                ok,
                "{SSE}Content-Length: {}\r\n\r\n{sse_body}",
                sse_body.len()
            )
            .unwrap();
            drop(ok);
            let mut out = String::new();
            client.read_to_string(&mut out).unwrap();
            assert!(out.contains("X-Augur-Weight-Selected: gemma-4-26b\r\n"), "{out}");
            assert!(out.contains("X-Augur-Failover: true\r\n"), "{out}");
            assert!(out.ends_with("data: [DONE]\n\n"), "{out}");
            drop(stalled);
        });
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "failover stalled: {:?}",
            started.elapsed()
        );
        assert!(r.cooling(fast.local_addr().unwrap()));

        let h1 = get_health(&r);
        assert_eq!(h1["route_counts"].as_obj().unwrap()["fast"].as_u64(), Some(0));
        assert_eq!(h1["route_counts"].as_obj().unwrap()["gemma4"].as_u64(), Some(1));
        assert_eq!(h1["failover_counts"].as_obj().unwrap()["gemma4"].as_u64(), Some(1));
        assert_eq!(h1["ttfb_timeouts"].as_obj().unwrap()["fast"].as_u64(), Some(1));
        assert_eq!(
            h1["cooldown_active"].as_obj().unwrap()["fast"],
            JsonValue::Bool(true)
        );
        assert_eq!(
            h1["cooldown_active"].as_obj().unwrap()["gemma4"],
            JsonValue::Bool(false)
        );

        // 2. Subsequent Fast request skips cooled-down Fast immediately without dialing it.
        fast.set_nonblocking(true).unwrap();
        let req2 = Instant::now();
        call(&r, STREAM, |client| {
            let mut ok = upstream(&general, General);
            let sse_body = "data: [DONE]\n\n";
            write!(
                ok,
                "{SSE}Content-Length: {}\r\n\r\n{sse_body}",
                sse_body.len()
            )
            .unwrap();
            drop(ok);
            let mut out = String::new();
            client.read_to_string(&mut out).unwrap();
            assert!(out.contains("X-Augur-Weight-Selected: gemma-4-26b\r\n"));
            assert!(out.contains("X-Augur-Failover: true\r\n"));
        });
        assert!(req2.elapsed() < Duration::from_secs(1));
        assert!(fast.accept().is_err(), "cooled-down fast tier must be skipped");

        let h2 = get_health(&r);
        assert_eq!(h2["route_counts"].as_obj().unwrap()["gemma4"].as_u64(), Some(2));
        assert_eq!(h2["failover_counts"].as_obj().unwrap()["gemma4"].as_u64(), Some(2));
        assert_eq!(h2["ttfb_timeouts"].as_obj().unwrap()["fast"].as_u64(), Some(1));

        // 3. Non-SSE pre-commit first-byte stall after headers: General stalls after 200 headers
        //    -> exceeds 150ms budget before first body byte and fails over to Reasoning (gpt_oss).
        call(&r, r#"{"model":"auto","prompt":"hello"}"#, |client| {
            let mut partial_hdr = upstream(&general, General);
            write!(
                partial_hdr,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 12\r\n\r\n"
            )
            .unwrap();
            partial_hdr.flush().unwrap();
            let mut ok = upstream(&reasoning, Reasoning);
            reply_json(&mut ok);
            let mut out = String::new();
            client.read_to_string(&mut out).unwrap();
            assert!(out.contains("X-Augur-Weight-Selected: gpt-oss-120b\r\n"), "{out}");
            assert!(out.contains("X-Augur-Failover: true\r\n"), "{out}");
            assert!(out.ends_with("{ \"ok\": true }\n"), "{out}");
            drop(partial_hdr);
        });

        let h3 = get_health(&r);
        assert_eq!(h3["ttfb_timeouts"].as_obj().unwrap()["gemma4"].as_u64(), Some(1));
        assert_eq!(h3["route_counts"].as_obj().unwrap()["gpt_oss"].as_u64(), Some(1));
        assert_eq!(h3["failover_counts"].as_obj().unwrap()["gpt_oss"].as_u64(), Some(1));
        assert_eq!(
            h3["cooldown_active"].as_obj().unwrap()["gemma4"],
            JsonValue::Bool(true)
        );
        assert_eq!(
            h3["cooldown_active"].as_obj().unwrap()["gpt_oss"],
            JsonValue::Bool(false)
        );

        // 4. Lock-free cooldown expiry clears cooldown_active in /health without taking a mutex.
        r.telemetry.tiers[Fast.idx()]
            .cooldown_until_ms
            .store(1, Ordering::Release);
        r.upstream_ttfb = None;
        let h4 = get_health(&r);
        assert_eq!(h4["upstream_ttfb_ms"], JsonValue::Null);
        assert_eq!(
            h4["cooldown_active"].as_obj().unwrap()["fast"],
            JsonValue::Bool(false)
        );
    }

    #[test]
    fn post_commit_body_stall_does_not_increment_ttfb_timeouts() {
        let fast = listen();
        let general = listen();
        let reasoning = listen();
        let (mut r, _) = config(
            [
                "--fast-url",
                &format!("http://{}", addr(&fast)),
                "--general-url",
                &format!("http://{}", addr(&general)),
                "--reasoning-url",
                &format!("http://{}", addr(&reasoning)),
                "--upstream-ttfb-ms",
                "150",
            ]
            .into_iter()
            .map(str::to_owned),
            |_| None,
        )
        .unwrap();
        r.body_idle = Duration::from_millis(80);
        // 1. SSE post-commit body stall after first event.
        call(&r, STREAM, |client| {
            let mut peer = upstream(&fast, Fast);
            write!(peer, "{SSE}Transfer-Encoding: chunked\r\n\r\na\r\ndata: hi\n\n\r\n").unwrap();
            let mut reader = BufReader::new(&mut *client);
            let h = take_headers(&mut reader);
            assert!(h.contains("X-Augur-Weight-Selected: gemma-4-e4b\r\n"));
            let mut first = [0u8; 10];
            reader.read_exact(&mut first).unwrap();
            assert_eq!(&first, b"data: hi\n\n");
            let mut rest = String::new();
            let _ = reader.read_to_string(&mut rest);
            assert!(rest.is_empty());
            drop(peer);
        });
        // 2. JSON post-commit body stall after first byte.
        call(&r, r#"{"model":"general","prompt":"hello"}"#, |client| {
            let mut peer = upstream(&general, General);
            write!(peer, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 20\r\n\r\n{{").unwrap();
            let mut reader = BufReader::new(&mut *client);
            let h = take_headers(&mut reader);
            assert!(h.contains("X-Augur-Weight-Selected: gemma-4-26b\r\n"));
            let mut b = [0u8; 1];
            reader.read_exact(&mut b).unwrap();
            assert_eq!(&b, b"{");
            let mut rest = String::new();
            let _ = reader.read_to_string(&mut rest);
            assert!(rest.is_empty());
            drop(peer);
        });
        let h = get_health(&r);
        assert_eq!(h["ttfb_timeouts"].as_obj().unwrap()["fast"].as_u64(), Some(0));
        assert_eq!(h["ttfb_timeouts"].as_obj().unwrap()["gemma4"].as_u64(), Some(0));
        assert_eq!(h["route_counts"].as_obj().unwrap()["fast"].as_u64(), Some(1));
        assert_eq!(h["route_counts"].as_obj().unwrap()["gemma4"].as_u64(), Some(1));
        assert_eq!(h["cooldown_active"].as_obj().unwrap()["fast"], JsonValue::Bool(true));
        assert_eq!(h["cooldown_active"].as_obj().unwrap()["gemma4"], JsonValue::Bool(true));
    }

    #[test]
    fn explicit_long_ttfb_exceeds_unset_default() {
        let fast = listen();
        let peer = listen();
        let body = "42";
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        // With explicit 2600ms budget on a remote peer route, a 2150ms reply (>2s unset remote cap) succeeds.
        for (limit, want_ok) in [(Some(Duration::from_millis(2600)), true), (None, false)] {
            let front = listen();
            let (client, srv) = pair(&front);
            srv.set_nonblocking(true).unwrap();
            let res = std::thread::scope(|s| {
                s.spawn(|| {
                    let mut p = accepted(&peer);
                    let _ = request(&p);
                    std::thread::sleep(Duration::from_millis(2150));
                    let _ = p.write_all(reply.as_bytes());
                });
                let res = open(
                    &srv,
                    peer.local_addr().unwrap(),
                    r#"{"model":"google/gemma-4-E4B-it","prompt":"hi"}"#,
                    false,
                    true,
                    limit,
                    "",
                );
                drop(client);
                res
            });
            assert_eq!(res.is_ok(), want_ok, "limit={limit:?}");
        }
        drop(fast);
    }

    #[test]
    fn single_ttfb_deadline_across_connect_upload_and_headers() {
        // Force real write-phase time via a tiny receiver window + large payload so
        // upload duration (~180ms) plus header delay (~180ms) > 300ms MUST fail with TimedOut.
        // Restoring Rev 1 open() resets the timer after send(), so this test fails on Rev 1.
        let fast = listen();
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn setsockopt(fd: i32, level: i32, name: i32, val: *const i32, len: u32) -> i32;
            }
            let sz = 4096i32;
            assert_eq!(unsafe { setsockopt(fast.as_raw_fd(), 1, 8, &sz, 4) }, 0);
        }
        let payload = format!(
            "{{\"model\":\"google/gemma-4-E4B-it\",\"prompt\":\"{}\"}}",
            "x".repeat(4_000_000)
        );
        let front = listen();
        let (client, srv) = pair(&front);
        srv.set_nonblocking(true).unwrap();
        let started = Instant::now();
        let res = std::thread::scope(|s| {
            s.spawn(|| {
                let mut u = accepted(&fast);
                std::thread::sleep(Duration::from_millis(180));
                let mut reader = BufReader::new(&u);
                let mut hdr_budget = HEADER;
                let _ = line(&mut reader, &mut hdr_budget);
                if let Ok(h) = headers(&mut reader, &mut hdr_budget, false) {
                    if let Some(n) = h.len {
                        let mut drain = vec![0u8; n];
                        let _ = reader.read_exact(&mut drain);
                    }
                }
                drop(reader);
                std::thread::sleep(Duration::from_millis(180));
                let _ = u.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
                );
            });
            let out = open(
                &srv,
                fast.local_addr().unwrap(),
                &payload,
                false,
                false,
                Some(Duration::from_millis(300)),
                "",
            );
            drop(client);
            out
        });
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            matches!(res, Err(ref e) if e.kind() == ErrorKind::TimedOut),
            "expected TimedOut when cumulative upload+header exceeds 300ms, got ok={}",
            res.is_ok()
        );
    }
}
