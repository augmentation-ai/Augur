// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Verified receipts are the only source of experience. Heartbeats only refresh the projection.
use crate::security::{
    append_line_nofollow_0600, assert_isolated_store_path, atomic_write_0600, now_unix_s,
    read_regular_nofollow, require_writable_gate, strict_json_parse, JsonValue as J, Sha256,
    SovereignFileLock,
};
use crate::{MonolithError, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub type Object = BTreeMap<String, J>;
pub const SCHEMA_VERSION: &str = "augur.progression/1";
pub const LEDGER_FILENAME: &str = "progression_ledger.jsonl";
pub const SNAPSHOT: &str = "progression_state.json";
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
pub const MAX_LEVEL: i64 = 99;
pub const KNOWN_DOMAINS: [&str; 6] = [
    "coding_rust",
    "memory",
    "appsec_pentest",
    "systems_vpqn",
    "research",
    "reasoning",
];
pub const KNOWN_CHECKPOINTS: [&str; 7] = [
    "sovereign_baseline_no_borrowed_weights",
    "awakened",
    "two_plane_memory",
    "sandbox_verified",
    "first_imprint_graduated",
    "heldout_eval_pass",
    "zero_regression_soak",
];
const CP_DOMAIN: [usize; 7] = [5, 5, 1, 2, 0, 4, 3];
const ACTIONS: [&str; 7] = [
    "Anchor affective homeostasis and pass awakened checkpoint",
    "Verify two-plane memory recall separation (self vs read-only workspace)",
    "Run isolated sandbox determinism and egress guard verification",
    "Train and graduate first liquid DeltaNet imprint block",
    "Pass held-out benchmark gate without regressions",
    "Complete sustained zero-regression soak across sessions",
    "Advance verified skills, tasks, and lessons across all 6 domains toward Lv 99",
];
fn xp(kind: &str) -> Result<i64> {
    match kind {
        "checkpoint_passed" => Ok(50),
        "skill_graduated" => Ok(100),
        "task_confirmed" => Ok(25),
        "lesson_applied" => Ok(15),
        "regression_ratchet" | "regression_cleared" => Ok(0),
        _ => Err(invalid()),
    }
}
pub(super) fn invalid() -> MonolithError {
    MonolithError::isolation_blocked("invalid state or receipt")
}
pub(super) fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
pub(super) fn guard_path(path: &Path) -> Result<()> {
    let s = path
        .to_string_lossy()
        .to_ascii_lowercase()
        .replace("_", "-");
    require(!crate::security::reserved_lock(&s) && !s.contains("private-memory") && !crate::security::restricted_fragment(&s, crate::security::PRIVATE_STORE_DENY) && !s.contains("memory-v3"))?;
    assert_isolated_store_path(path)?;
    Ok(())
}
pub(super) fn private(path: &Path) -> Result<bool> {
    guard_path(path)?;
    match path.symlink_metadata() {
        Ok(meta) => {
            require(meta.is_file() && meta.nlink() == 1 && meta.mode() & 0o7777 == 0o600)?;
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        _ => Err(invalid()),
    }
}
pub(super) fn text(s: &str) -> J {
    J::Str(s.to_owned())
}
pub(super) fn string<'a>(obj: &'a J, key: &str) -> Result<&'a str> {
    obj.get(key).and_then(J::as_str).ok_or_else(invalid)
}
pub(super) fn integer(obj: &J, key: &str) -> Result<i64> {
    obj.get(key).and_then(J::as_i64).ok_or_else(invalid)
}
pub(super) fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

// Stage 2 hashes sorted compact JSON. Generation hashes escape non-ASCII, receipts keep UTF-8.
pub(super) fn canonical(value: &J, ascii: bool) -> Result<String> {
    use std::fmt::Write;
    fn emit(out: &mut String, v: &J, ascii: bool, depth: usize) -> Result<()> {
        require(depth <= 64)?;
        match v {
            J::Object(m) => {
                out.push('{');
                for (i, (key, val)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    emit(out, &text(key), ascii, depth + 1)?;
                    out.push(':');
                    emit(out, val, ascii, depth + 1)?;
                }
                out.push('}');
            }
            J::Array(a) => {
                out.push('[');
                for (i, val) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    emit(out, val, ascii, depth + 1)?;
                }
                out.push(']');
            }
            J::Str(s) => {
                out.push('"');
                for c in s.chars() {
                    match c {
                        '\x08' => out.push_str("\\b"),
                        '\x0c' => out.push_str("\\f"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        '\\' => out.push_str("\\\\"),
                        '"' => out.push_str("\\\""),
                        c if c < ' ' || (ascii && c > '~') => {
                            for unit in c.encode_utf16(&mut [0; 2]) {
                                write!(out, "\\u{unit:04x}").unwrap();
                            }
                        }
                        _ => out.push(c),
                    }
                }
                out.push('"');
            }
            J::Float(f) => {
                require(f.is_finite())?;
                let repr = format!("{f:?}");
                if let Some((mantissa, exponent)) = repr.split_once('e') {
                    let e = exponent.parse::<i32>().map_err(|_| invalid())?;
                    write!(out, "{mantissa}e{e:+03}").unwrap();
                } else {
                    out.push_str(&repr);
                }
            }
            _ => out.push_str(&v.to_json_string()),
        }
        Ok(())
    }
    let mut out = String::new();
    emit(&mut out, value, ascii, 0)?;
    Ok(out)
}
pub(super) fn hash(value: &J, ascii: bool) -> Result<String> {
    Ok(Sha256::digest_hex(canonical(value, ascii)?.as_bytes()))
}
fn valid_time(s: &str) -> bool {
    if s.len() != 20 || !s.is_ascii() {
        return false;
    }
    if !s.bytes().zip(b"0000-00-00T00:00:00Z").all(|(c, &p)| {
        if p == b'0' {
            c.is_ascii_digit()
        } else {
            c == p
        }
    }) {
        return false;
    }
    let n = |lo, hi| {
        s.get(lo..hi)
            .and_then(|v: &str| v.parse::<usize>().ok())
            .unwrap_or(0)
    };
    let year = n(0, 4);
    let month = n(5, 7);
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = [
        0,
        31,
        28 + usize::from(leap),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    year > 0
        && month <= 12
        && (1..=days[month]).contains(&n(8, 10))
        && n(11, 13) < 24
        && n(14, 16) < 60
        && n(17, 19) < 60
}
fn validate(entry: &J) -> Result<()> {
    require(
        entry.as_obj().is_some_and(|m| m.len() == 11)
            && string(entry, "schema_version")? == SCHEMA_VERSION,
    )?;
    let id = string(entry, "event_id")?;
    let kind = string(entry, "event_type")?;
    let verifier = string(entry, "verifier_id")?;
    let v = verifier.trim().to_lowercase();
    require(
        !v.is_empty()
            && verifier.trim() == verifier
            && verifier.chars().count() <= 120
            && !matches!(
                v.as_str(),
                "self" | "llm" | "model" | "auto" | "unverified" | "none"
            )
            && !["self:", "self_", "self-", "augur:self", "unverified:"]
                .iter()
                .any(|prefix| v.starts_with(prefix)),
    )?;
    require(
        !id.is_empty()
            && id.trim() == id
            && id.chars().count() <= 160
            && digest(string(entry, "evidence_sha256")?)
            && valid_time(string(entry, "ts_utc")?)
            && integer(entry, "xp_awarded")? == xp(kind)?,
    )?;
    let details = entry
        .get("details")
        .filter(|d| d.as_obj().is_some())
        .ok_or_else(invalid)?;
    if let Some(domain) = details.get("domain").filter(|d| !matches!(d, J::Null)) {
        require(KNOWN_DOMAINS.contains(&domain.as_str().ok_or_else(invalid)?))?;
    }
    if kind == "checkpoint_passed" {
        require(KNOWN_CHECKPOINTS.contains(&string(details, "checkpoint")?))?;
    }
    Ok(())
}
fn replay(dir: &Path) -> Result<Vec<J>> {
    let rows = read_rows(dir)?;
    let snapshot = dir.join(SNAPSHOT);
    if private(&snapshot)? {
        // A crash may leave this projection behind the ledger, never ahead of it.
        let prior = super::read_value(&snapshot)?;
        let n = usize::try_from(integer(&prior, "ledger_seq")?).map_err(|_| invalid())?;
        require(n <= rows.len())?;
        let expected = if n == 0 {
            GENESIS_HASH
        } else {
            string(&rows[n - 1], "entry_hash")?
        };
        require(string(&prior, "ledger_head_hash")? == expected)?;
    }
    Ok(rows)
}
fn read_rows(dir: &Path) -> Result<Vec<J>> {
    let path = dir.join(LEDGER_FILENAME);
    if !private(&path)? {
        return Ok(Vec::new());
    }
    let raw = String::from_utf8(read_regular_nofollow(&path)?).map_err(|_| invalid())?;
    require(raw.is_empty() || raw.ends_with('\n'))?;
    let mut rows = Vec::new();
    let mut prev = GENESIS_HASH.to_string();
    let mut seen = BTreeSet::new();
    let mut checkpoints = BTreeSet::new();
    for line in raw.lines() {
        let item = strict_json_parse(line).map_err(|_| invalid())?;
        validate(&item)?;
        let kind = string(&item, "event_type")?;
        require(
            integer(&item, "seq")? == rows.len() as i64 + 1
                && string(&item, "prev_hash")? == prev
                && seen.insert((kind.to_owned(), string(&item, "event_id")?.to_owned())),
        )?;
        if kind == "checkpoint_passed" {
            require(
                checkpoints
                    .insert(string(&item.as_obj().unwrap()["details"], "checkpoint")?.to_owned()),
            )?;
        }
        let mut body = item.as_obj().unwrap().clone();
        body.remove("entry_hash");
        prev = hash(&J::Object(body), false)?;
        require(prev == string(&item, "entry_hash")?)?;
        rows.push(item);
    }
    Ok(rows)
}
pub fn verify_ledger(dir: &Path) -> Result<Vec<J>> {
    let _lock = if private(&dir.join("augur.lock"))? {
        Some(SovereignFileLock::acquire(dir, true)?)
    } else {
        None
    };
    replay(dir)
}
pub fn record_event(
    dir: &Path,
    kind: &str,
    id: &str,
    evidence: &str,
    verifier: &str,
    ts_utc: &str,
    mut details: Object,
) -> Result<J> {
    require_writable_gate("receipt")?;
    let id = id.trim();
    if kind == "checkpoint_passed"
        && details
            .get("checkpoint")
            .is_none_or(|x| matches!(x, J::Null))
    {
        details.insert("checkpoint".into(), text(id));
    }
    let mut row = Object::from([
        ("schema_version".into(), text(SCHEMA_VERSION)),
        ("event_type".into(), text(kind)),
        ("event_id".into(), text(id)),
        ("xp_awarded".into(), J::Int(xp(kind)?)),
        ("details".into(), J::Object(details)),
        ("verifier_id".into(), text(verifier.trim())),
        ("ts_utc".into(), text(ts_utc)),
        ("evidence_sha256".into(), text(evidence)),
    ]);
    private(&dir.join(SNAPSHOT))?;
    private(&dir.join(LEDGER_FILENAME))?;
    let _lock = SovereignFileLock::acquire(dir, false)?;
    let mut rows = replay(dir)?;
    for item in &rows {
        if string(item, "event_type")? == kind {
            require(string(item, "event_id")? != id)?;
            if kind == "checkpoint_passed" {
                require(
                    item.get("details").and_then(|d| d.get("checkpoint"))
                        != row["details"].get("checkpoint"),
                )?;
            }
        }
    }
    row.insert("seq".into(), J::Int(rows.len() as i64 + 1));
    row.insert(
        "prev_hash".into(),
        rows.last()
            .and_then(|v| v.get("entry_hash"))
            .cloned()
            .unwrap_or_else(|| text(GENESIS_HASH)),
    );
    row.insert(
        "entry_hash".into(),
        text(&hash(&J::Object(row.clone()), false)?),
    );
    let item = J::Object(row);
    validate(&item)?;
    let line = canonical(&item, false)?;
    strict_json_parse(&line).map_err(|_| invalid())?;
    rows.push(item.clone());
    let card = project(&rows)?;
    append_line_nofollow_0600(&dir.join(LEDGER_FILENAME), &line)?;
    save(dir, &card)?;
    Ok(item)
}

pub fn domain_min_xp(level: i64) -> i64 {
    let k = level.clamp(0, MAX_LEVEL);
    25 * k + 5 * k * (k - 1) / 2
}
pub fn domain_level_for_xp(points: i64) -> i64 {
    (0..=MAX_LEVEL)
        .rev()
        .find(|&n| points >= domain_min_xp(n))
        .unwrap_or(0)
}
pub fn level_min_xp(level: i64) -> i64 {
    let k = level.clamp(0, MAX_LEVEL);
    if k <= 10 {
        return [0, 50, 100, 175, 275, 425, 600, 800, 1050, 1350, 1750][k as usize];
    }
    let n = k - 10;
    1750 + 400 * n + 5 * n * (n + 1)
}
fn level(points: i64, passed: &[bool; 7], skills: i64) -> i64 {
    (0..=MAX_LEVEL)
        .rev()
        .find(|&lv| {
            let need = if lv <= 10 {
                (lv - 7).max(0) * 2
            } else {
                6 + (lv - 10) / 2
            };
            points >= level_min_xp(lv)
                && skills >= need
                && passed[..(lv as usize).min(7)].iter().all(|x| *x)
        })
        .unwrap_or(0)
}
fn project(rows: &[J]) -> Result<J> {
    let mut passed = [false; 7];
    let mut domains = [[0i64; 4]; 6];
    let (mut points, mut skills, mut frozen) = (0, 0, 0);
    let mut holds = BTreeSet::new();
    for item in rows {
        let kind = string(item, "event_type")?;
        let id = string(item, "event_id")?;
        let det = item.get("details").ok_or_else(invalid)?;
        let mut domain = KNOWN_DOMAINS
            .iter()
            .position(|&s| det.get("domain").and_then(J::as_str) == Some(s));
        let award = integer(item, "xp_awarded")?;
        points += award;
        match kind {
            "checkpoint_passed" => {
                let cp = string(det, "checkpoint")?;
                let i = KNOWN_CHECKPOINTS
                    .iter()
                    .position(|&s| s == cp)
                    .ok_or_else(invalid)?;
                passed[i] = true;
                domain.get_or_insert(CP_DOMAIN[i]);
            }
            "skill_graduated" => skills += 1,
            "regression_ratchet" => {
                if holds.is_empty() {
                    frozen = level(points, &passed, skills);
                }
                holds.insert(id);
            }
            "regression_cleared" => {
                holds.remove(
                    det.get("regression_id")
                        .and_then(J::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(id),
                );
            }
            _ => (),
        }
        if let Some(i) = domain {
            domains[i][0] += award;
            match kind {
                "skill_graduated" => domains[i][1] += 1,
                "task_confirmed" => domains[i][2] += 1,
                "lesson_applied" => domains[i][3] += 1,
                _ => (),
            }
        }
    }
    let lv = if holds.is_empty() {
        level(points, &passed, skills)
    } else {
        frozen
    };
    let mut view = Object::new();
    let mut weakest = (MAX_LEVEL, 0);
    for (i, [xp, skills, tasks, lessons]) in domains.into_iter().enumerate() {
        let l = domain_level_for_xp(xp);
        weakest = weakest.min((l, i));
        view.insert(
            KNOWN_DOMAINS[i].into(),
            J::Object(Object::from([
                ("xp".into(), J::Int(xp)),
                ("level".into(), J::Int(l)),
                ("skills".into(), J::Int(skills)),
                ("tasks".into(), J::Int(tasks)),
                ("lessons".into(), J::Int(lessons)),
                (
                    "next_level".into(),
                    if l < MAX_LEVEL {
                        J::Int(l + 1)
                    } else {
                        J::Null
                    },
                ),
                (
                    "xp_to_next".into(),
                    J::Int((domain_min_xp(l + 1) - xp).max(0)),
                ),
            ])),
        );
    }
    let next = passed.iter().position(|x| !*x);
    let action = if !holds.is_empty() {
        "Clear active regression ratchet before advancing level".to_owned()
    } else if let Some(i) = next {
        ACTIONS[i].to_owned()
    } else if lv == MAX_LEVEL && weakest.0 == MAX_LEVEL {
        "Maintain Lv 99 peak sovereignty and zero regressions".to_owned()
    } else {
        format!(
            "Advance domain '{}' (Lv {}/{MAX_LEVEL}) toward Lv {}",
            KNOWN_DOMAINS[weakest.1],
            weakest.0,
            (lv + 1).min(MAX_LEVEL)
        )
    };
    let threshold = level_min_xp(lv + 1);
    Ok(J::Object(Object::from([
        ("schema_version".into(), text("augur.progression_state/1")),
        ("level".into(), J::Int(lv)),
        ("total_xp".into(), J::Int(points)),
        (
            "next_level_xp".into(),
            if lv == MAX_LEVEL {
                J::Null
            } else {
                J::Int(threshold)
            },
        ),
        (
            "xp_to_next_level".into(),
            J::Int((threshold - points).max(0)),
        ),
        (
            "current_checkpoint".into(),
            passed
                .iter()
                .rposition(|v| *v)
                .map_or(J::Null, |i| text(KNOWN_CHECKPOINTS[i])),
        ),
        (
            "next_checkpoint".into(),
            next.map_or(J::Null, |i| text(KNOWN_CHECKPOINTS[i])),
        ),
        ("next_action".into(), J::Str(action)),
        ("ledger_seq".into(), J::Int(rows.len() as i64)),
        (
            "ledger_head_hash".into(),
            rows.last()
                .and_then(|r| r.get("entry_hash"))
                .cloned()
                .unwrap_or_else(|| text(GENESIS_HASH)),
        ),
        ("domains".into(), J::Object(view)),
        ("updated_at_unix".into(), J::Int(now_unix_s() as i64)),
        ("regression_hold".into(), J::Bool(!holds.is_empty())),
        (
            "checkpoints_passed".into(),
            J::Int(passed.iter().filter(|x| **x).count() as i64),
        ),
    ])))
}
pub fn progress_card(dir: &Path) -> Result<J> {
    project(&verify_ledger(dir)?)
}
fn save(dir: &Path, card: &J) -> Result<()> {
    private(&dir.join(SNAPSHOT))?;
    atomic_write_0600(&dir.join(SNAPSHOT), card.to_json_string().as_bytes())
}
pub fn refresh(dir: &Path) -> Result<J> {
    require_writable_gate("progression")?;
    private(&dir.join(SNAPSHOT))?;
    let _lock = SovereignFileLock::acquire(dir, false)?;
    let card = project(&replay(dir)?)?;
    save(dir, &card)?;
    Ok(card)
}
pub fn modulation(card: &J) -> Result<[f64; 3]> {
    if card.get("regression_hold").and_then(J::as_bool) == Some(true) {
        return Ok([0., -0.02, -0.02]);
    }
    if integer(card, "total_xp")? == 0 {
        return Ok([0.01, 0., 0.01]);
    }
    let lv = integer(card, "level")? as f64 / 99.;
    let cp = integer(card, "checkpoints_passed")? as f64 / 7.;
    let round = |n: f64| (n * 10000.).round_ties_even() / 10000.;
    let seek = round(0.015 + 0.03 * lv + 0.015 * cp);
    Ok([seek, round(0.01 + 0.025 * lv + 0.015 * cp), seek])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_profiles() {
        let v = strict_json_parse(r#"{"n":1e-6,"a":"é💡","k":1.0}"#).unwrap();
        assert_eq!(
            canonical(&v, true).unwrap(),
            r#"{"a":"\u00e9\ud83d\udca1","k":1.0,"n":1e-06}"#
        );
        assert_eq!(
            canonical(&v, false).unwrap(),
            r#"{"a":"é💡","k":1.0,"n":1e-06}"#
        );
        assert!(canonical(&J::Float(f64::NAN), false).is_err());
    }
    #[test]
    fn thresholds_require_skills_and_checkpoints() {
        for n in 1..=MAX_LEVEL {
            let points = level_min_xp(n);
            assert_eq!(level(points, &[true; 7], 100), n);
            assert_eq!(level(points - 1, &[true; 7], 100), n - 1);
        }
        assert_eq!(level(100000, &[true; 7], 0), 7);
        assert_eq!(level(100000, &[true; 7], 49), 97);
        assert_eq!(level(100000, &[false; 7], 100), 0);
    }
    #[test]
    fn no_idle_xp() {
        let card = project(&[]).unwrap();
        assert_eq!(integer(&card, "total_xp").unwrap(), 0);
        assert_eq!(modulation(&card).unwrap(), [0.01, 0.0, 0.01]);
        assert_eq!(string(&card, "ledger_head_hash").unwrap(), GENESIS_HASH);
    }
}
