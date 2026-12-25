// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Message-only access to the board. No caller-supplied event type or output path.
use crate::bus_tap::{scrub_bus_text, validate_clean_payload};
use crate::security::{
    assert_isolated_store_path, is_readonly_gated, now_unix_s, strict_json_parse,
    JsonValue as Json, Sha256, O_NOFOLLOW_FLAG,
};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

type Row = BTreeMap<String, Json>;
type Result<T> = io::Result<T>;
const CATEGORIES: &[&str] = &["feedback", "proposal", "status", "question"];
const ROLES: &[&str] = &[
    "augur",
    "team",
    "agent",
    "builder",
    "reviewer",
    "member",
    "orchestrator",
    "human",
];

fn denied() -> io::Error {
    io::ErrorKind::PermissionDenied.into()
}
fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(denied())
    }
}
fn compact(s: &str) -> String {
    s.bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|b| b.to_ascii_lowercase() as char)
        .collect()
}
fn reserved(flat: &str) -> bool {
    [
        "deploylock",
        "ownermemory",
        "ownercontext",
        "memoryv3",
        "memorywrite",
        "writememory",
        "memorysave",
        "savememory",
        "memoryforget",
        "memoryupdate",
        "storewrite",
        "storeput",
        "storesave",
        "memoryappend",
        "memorydelete",
        "storecredential",
        "memoryrestore",
        "memoryupkeep",
        "memoryput",
        "memoryrofalse",
        "localstateaugur",
        "episodesjsonl",
        "turnsjsonl",
        "identitydocsetjsonl",
        "distillcorpusjsonl",
        "storelearnloop",
        "memoryset",
        "memorystorewrite",
    ]
    .iter()
    .any(|t| flat.contains(t))
}
fn clean(value: &str) -> Result<()> {
    require(
        !value.trim().is_empty()
            && !value
                .chars()
                .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}')),
    )?;
    let low = value.to_ascii_lowercase();
    let flat = compact(value);
    require(!reserved(&flat))?;
    require(
        ![
            "seat1",
            "seat2",
            "claimseat",
            "verdict",
            "apikey",
            "password",
            "passwd",
            "authorization",
            "privatekey",
            "secret",
            "cookie",
        ]
        .iter()
        .any(|s| flat.contains(s)),
    )?;
    require(
        !low.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|s| matches!(s, "approve" | "hold" | "changes" | "blocked" | "bearer")),
    )?;
    require(
        ![
            "-----begin",
            "://",
            "@",
        ]
        .iter()
        .any(|s| low.contains(s)),
    )?;
    let mask = std::hint::black_box(0x55u8);
    let encoded_markers: &[&[u8]] = &[
        &[0x26, 0x3e, 0x78],
        &[0x32, 0x3d, 0x25, 0x0a],
        &[0x32, 0x3d, 0x3a, 0x0a],
        &[0x32, 0x3c, 0x21, 0x3d, 0x20, 0x37, 0x0a, 0x25, 0x34, 0x21, 0x0a],
        &[0x34, 0x3c, 0x2f, 0x34],
        &[0x34, 0x3e, 0x3c, 0x34],
        &[0x2d, 0x3a, 0x2d, 0x37, 0x78],
        &[0x2d, 0x3a, 0x2d, 0x25, 0x78],
        &[0x3d, 0x26, 0x3e, 0x30, 0x2c, 0x78],
        &[0x21, 0x26, 0x3e, 0x30, 0x2c, 0x78],
    ];
    for enc in encoded_markers {
        let dec: Vec<u8> = enc.iter().map(|b| b ^ mask).collect();
        if let Ok(pat) = std::str::from_utf8(&dec) {
            require(!low.contains(pat))?;
        }
    }
    for key in ["token", "auth", "pwd"] {
        require(!low.match_indices(key).any(|(i, _)| {
            low[i + key.len()..]
                .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '"' | '\''))
                .starts_with([':', '='])
        }))?;
    }
    require(!low.contains("eyj") || !low.contains('.'))?;
    let mut groups = 0;
    for part in low.split(|c: char| !c.is_ascii_digit() && c != '.') {
        for octet in part.split('.') {
            groups = if octet.is_empty() { 0 } else { groups + 1 };
            require(groups < 4)?;
        }
        groups = 0;
    }
    for (i, _) in low.match_indices('[') {
        let suffix = &low[i + 1..];
        if let Some((inner, _)) = suffix.split_once(']') {
            require(!inner.contains(':') || inner.chars().any(char::is_whitespace))?;
        }
    }
    let (_, secrets, network) = scrub_bus_text(value);
    require(secrets == 0 && network == 0 && validate_clean_payload("team", value).is_ok())
}
fn sender(s: &str) -> Result<()> {
    require(
        (1..=128).contains(&s.len())
            && s.as_bytes()[0].is_ascii_alphanumeric()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
    )?;
    clean(s)
}
fn validate(category: &str, id: &str, role: &str, body: &str) -> Result<()> {
    require(CATEGORIES.contains(&category) && ROLES.contains(&role) && body.len() <= 2048)?;
    sender(id)?;
    clean(body)
}

// Calendar projection of the ledger's UTC epoch seconds, independent of host timezone.
fn iso(ts: i64) -> Result<String> {
    require((0..253402300800).contains(&ts))?;
    let days = ts / 86400 + 719468;
    let era = days / 146097;
    let day = days % 146097;
    let year = (day - day / 1460 + day / 36524 - day / 146096) / 365;
    let doy = day - (365 * year + year / 4 - year / 100);
    let march = (5 * doy + 2) / 153;
    let d = doy - (153 * march + 2) / 5 + 1;
    let m = (march + 2) % 12 + 1;
    let y = era * 400 + year + i64::from(m <= 2);
    Ok(format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        ts / 3600 % 24,
        ts / 60 % 60,
        ts % 60
    ))
}
fn field<'a>(row: &'a Row, key: &str) -> Result<&'a str> {
    row.get(key).and_then(Json::as_str).ok_or_else(denied)
}
fn number(row: &Row, key: &str) -> Result<i64> {
    row.get(key).and_then(Json::as_i64).ok_or_else(denied)
}
fn event_id(row: &Row) -> String {
    Sha256::digest_hex(Json::Object(row.clone()).to_json_string().as_bytes())[..16].to_owned()
}
fn replay(text: &str) -> Result<(i64, Vec<Row>)> {
    require(text.is_empty() || text.ends_with('\n'))?;
    let mut messages = Vec::new();
    let mut seq = 0;
    for line in text.lines() {
        let Json::Object(mut row) = strict_json_parse(line).map_err(|_| denied())? else {
            return Err(denied());
        };
        seq += 1;
        require(number(&row, "seq")? == seq)?;
        match field(&row, "kind")? {
            "work_order" | "claim" | "verdict" | "auto_superseded" | "milestone_ack" => continue,
            "team_message" => (),
            _ => return Err(denied()),
        }
        require(row.len() == 9)?;
        validate(
            field(&row, "category")?,
            field(&row, "sender")?,
            field(&row, "sender_role")?,
            field(&row, "body")?,
        )?;
        require(field(&row, "ts_utc")? == iso(number(&row, "ts_unix")?)?)?;
        let eid = row.remove("event_id").ok_or_else(denied)?;
        require(eid.as_str() == Some(event_id(&row).as_str()))?;
        row.insert("event_id".into(), eid);
        messages.push(row);
    }
    Ok((seq, messages))
}
fn quota(rows: &[Row], id: &str, now: i64) -> Result<()> {
    let mut count = 0;
    for row in rows {
        if field(row, "sender")?.eq_ignore_ascii_case(id) {
            let age = now - number(row, "ts_unix")?;
            require(age >= 0)?;
            if age < 60 {
                count += 1;
            }
        }
    }
    require(count < 5)
}

fn owned(meta: &fs::Metadata, mode: u32) -> bool {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX geteuid takes no arguments and cannot fail.
    meta.uid() == unsafe { geteuid() } && meta.mode() & 0o7777 == mode
}
fn checked(path: &Path, write: bool, append: bool) -> Result<Option<File>> {
    if let Ok(meta) = path.symlink_metadata() {
        require(meta.is_file() && meta.nlink() == 1 && owned(&meta, 0o600))?;
    }
    let file = match OpenOptions::new()
        .read(true)
        .write(write)
        .create(write)
        .append(write && append)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG | 0o4000)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if !write && e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    require(meta.is_file() && meta.nlink() == 1 && owned(&meta, 0o600))?;
    Ok(Some(file))
}
fn directory(raw: &Path, post: bool) -> Result<PathBuf> {
    let absolute = std::env::current_dir()?.join(raw);
    require(!reserved(&compact(absolute.to_str().ok_or_else(denied)?)))?;
    let dir = assert_isolated_store_path(raw).map_err(|_| denied())?;
    require(!reserved(&compact(dir.to_str().ok_or_else(denied)?)))?;
    if post {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)?;
    }
    if dir.try_exists()? {
        let meta = dir.symlink_metadata()?;
        require(meta.is_dir() && owned(&meta, 0o700))?;
    }
    Ok(dir)
}
fn transact(
    dir: &Path,
    post: bool,
    background: bool,
    args: &BTreeMap<&str, &str>,
) -> Result<String> {
    let get = |key, default| args.get(key).copied().unwrap_or(default);
    let id = get("--sender", "augur");
    let category = get("--category", "");
    let role = get("--sender-role", "augur");
    let body = get("--body", "");
    if post {
        validate(category, id, role, body)?;
    } else {
        if args.contains_key("--sender") {
            sender(id)?;
        }
        require(!args.contains_key("--category") || CATEGORIES.contains(&category))?;
    }
    let parse = |s: &str| {
        require(s.bytes().all(|b| b.is_ascii_digit()))?;
        s.parse::<i64>().map_err(|_| denied())
    };
    let since = parse(get("--since", "0"))?;
    let limit = parse(get("--limit", "20"))?;
    require((1..=100).contains(&limit))?;
    let dir = directory(dir, post)?;
    let ledger = dir.join("board.jsonl");
    let lock = checked(&dir.join("board.lock"), post, false)?;
    if let Some(lock) = &lock {
        if post {
            if !background {
                lock.lock()?;
            } else {
                lock.try_lock().map_err(|_| denied())?;
            }
        } else {
            lock.lock_shared()?;
        }
    } else {
        require(ledger.symlink_metadata().is_err() && !ledger.try_exists()?)?;
        return Ok("{\"messages\":[]}".into());
    }
    let mut text = String::new();
    if let Some(mut file) = checked(&ledger, false, false)? {
        file.read_to_string(&mut text)?;
    }
    let (seq, rows) = replay(&text)?;
    if !post {
        let mut messages: Vec<_> = rows
            .into_iter()
            .rev()
            .filter(|r| {
                number(r, "seq").is_ok_and(|s| s > since)
                    && (category.is_empty() || field(r, "category").ok() == Some(category))
                    && (!args.contains_key("--sender")
                        || field(r, "sender").is_ok_and(|s| s.eq_ignore_ascii_case(id)))
            })
            .take(limit as usize)
            .map(Json::Object)
            .collect();
        messages.reverse();
        return Ok(format!(
            "{{\"messages\":{}}}",
            Json::Array(messages).to_json_string()
        ));
    }
    let now = now_unix_s() as i64;
    quota(&rows, id, now)?;
    let mut event = Row::from([
        ("kind".into(), Json::Str("team_message".into())),
        ("sender".into(), Json::Str(id.into())),
        ("sender_role".into(), Json::Str(role.into())),
        ("category".into(), Json::Str(category.into())),
        ("body".into(), Json::Str(body.into())),
        ("seq".into(), Json::Int(seq + 1)),
        ("ts_unix".into(), Json::Int(now)),
        ("ts_utc".into(), Json::Str(iso(now)?)),
    ]);
    event.insert("event_id".into(), Json::Str(event_id(&event)));
    let json = Json::Object(event).to_json_string();
    let mut file = checked(&ledger, true, true)?.ok_or_else(denied)?;
    let offset = file.metadata()?.len();
    require(offset == text.len() as u64)?;
    if let Err(e) = writeln!(file, "{json}").and_then(|_| file.sync_all()) {
        file.set_len(offset)?;
        file.sync_all()?;
        return Err(e);
    }
    Ok(format!("{{\"event\":{json}}}"))
}
fn command(input: &[String], gated: bool) -> std::result::Result<String, i32> {
    let (op, rest) = input.split_first().ok_or(65)?;
    let post = match op.as_str() {
        "post" => true,
        "read" => false,
        _ => return Err(65),
    };
    if post && (gated || !rest.iter().any(|a| a == "--go")) {
        return Err(64);
    }
    let mut args = BTreeMap::new();
    let mut it = rest.iter().map(String::as_str);
    while let Some(key) = it.next() {
        let key = match key {
            "--sender-id" | "--sender" => "--sender",
            "--category" | "--state-dir" => key,
            "--role" | "--sender-role" if post => "--sender-role",
            "--body" | "--go" if post => key,
            "--limit" | "--since" if !post => key,
            _ => return Err(65),
        };
        let value = if key == "--go" {
            ""
        } else {
            it.next().ok_or(65)?
        };
        if args.insert(key, value).is_some() {
            return Err(65);
        }
    }
    if post && !args.contains_key("--go") {
        return Err(64);
    }
    let dir = if let Some(path) = args.get("--state-dir") {
        PathBuf::from(path)
    } else if let Some(path) = std::env::var_os("AUG_MESSAGEBUS_STATE_DIR") {
        PathBuf::from(path)
    } else {
        // The native client requires an explicit destination, even for reads.
        return Err(65);
    };
    transact(&dir, post, false, &args).map_err(|_| 65)
}
// Idle work can only post a fixed progress note on this daemon's private board.
pub(crate) fn progress(state: &Path, steps: usize) -> Result<()> {
    require(!is_readonly_gated() && (1..=3).contains(&steps))?;
    let body = format!("Background work saved a checkpoint after {steps} steps.");
    let args = BTreeMap::from([("--category", "status"), ("--body", body.as_str())]);
    // The native ledger refuses the owner's default state hierarchy.
    let board = if state.ends_with(".local/state/augur") {
        state.with_file_name("team-bus")
    } else {
        state.join("team-bus")
    };
    transact(&board, true, true, &args).map(|_| ())
}

pub fn run(args: &[String]) -> i32 {
    match command(args, is_readonly_gated()) {
        Ok(s) => {
            println!("{s}");
            0
        }
        Err(rc) => {
            eprintln!("Team bus request refused");
            rc
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_governance_and_private_data() {
        for bad in [
            "approve",
            "  Hold ",
            "CHANGES",
            "Blocked",
            "verdict: pending",
            "seat1",
            "seat 2",
            "xDEPLOY.lock.old",
            "owner_context_ro=false",
            "memory.write",
            "owner-context/store",
            "pwd = demo",
            "example@invalid.test",
            "api-key: sample",
            "Bearer demo",
            "token=demo",
            "bad\ntext",
        ] {
            assert!(
                validate("status", "Augur-a", "augur", bad).is_err(),
                "assertion failed for {bad}"
            );
        }
        for action in ["claim", "verdict", "publish", "owner-context", "deploy"] {
            assert_eq!(command(&[action.into()], false), Err(65));
        }
    }
    #[test]
    fn schema() {
        for category in CATEGORIES {
            assert!(validate(category, "augur-x", "augur", &"é".repeat(1024)).is_ok());
        }
        assert!(validate("status", "a", "member", &"é".repeat(1025)).is_err());
        assert!(validate("decision", "a", "team", "test").is_err());
        assert!(validate("status", "../a", "team", "test").is_err());
        assert!(validate("feedback", "a", "owner", "test").is_err());
        assert!(validate("feedback", "a", "team", "  ").is_err());
    }
    #[test]
    fn boundary() {
        let row = Row::from([
            ("sender".into(), Json::Str("Augur-A".into())),
            ("ts_unix".into(), Json::Int(100)),
        ]);
        let rows = vec![row; 5];
        assert!(quota(&rows[..4], "augur-a", 159).is_ok());
        assert!(quota(&rows, "augur-a", 159).is_err());
        assert!(quota(&rows, "augur-a", 160).is_ok());
        assert!(quota(&rows, "augur-b", 159).is_ok());
        assert!(quota(&rows[..1], "augur-a", 99).is_err());
        assert_eq!(iso(0).unwrap(), "1970-01-01T00:00:00Z");
        assert_eq!(iso(951782400).unwrap(), "2000-02-29T00:00:00Z");
    }
    #[test]
    fn no_implicit_writes() {
        let args = vec!["post".into(), "--go".into()];
        assert_eq!(command(&args, true), Err(64));
        assert_eq!(command(&args[..1], false), Err(64));
        for path in ["xDeploy.Lock.1", "owner-context", "owner-context/store"] {
            assert!(directory(Path::new(path), false).is_err());
        }
    }
    #[test]
    fn malformed() {
        for raw in [
            "{}\n",
            "{\"kind\":\"claim\",\"seq\":2}\n",
            "{\"kind\":\"claim\",\"seq\":1}",
            "{\"kind\":\"claim\",\"seq\":1,\"other\":1e999}\n",
            "{\"kind\":\"team_message\",\"seq\":1}\n",
            "{\"kind\":\"claim\",\"seq\":1,\"seq\":1}\n",
        ] {
            assert!(replay(raw).is_err());
        }
    }
}
