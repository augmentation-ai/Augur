// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Bounded, receipt-gated reflex routing. No inference, token vocabulary or I/O on route.
//! The caller owns receipt verification and a private, persistent per-store MAC key.
use crate::security::{
    assert_isolated_store_path, redact_secrets, require_writable_gate, strict_json_parse,
    JsonValue, Sha256, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const DIM: usize = 128;
pub const CAPACITY: usize = 128;
const LIMIT: usize = 256 * 1024;
pub const STORE: &str = "liquid_attractors.json";
type Vector = [f32; DIM];
fn refused() -> MonolithError {
    MonolithError::policy_blocked("reflex input or state refused")
}

#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub sigma: f32,
    pub dominant_drive: u8,
    pub hormones: [f32; 7],
    pub owner_context_ro: bool,
    pub allow_paid_api: bool,
    pub threshold: f32,
    pub min_margin: f32,
    pub max_surprise: f32,
}
impl Default for Context {
    fn default() -> Self {
        Self {
            sigma: 1.,
            dominant_drive: 0,
            hormones: [0.; 7],
            owner_context_ro: true,
            allow_paid_api: false,
            threshold: 0.87,
            min_margin: 0.08,
            max_surprise: 0.18,
        }
    }
}
impl Context {
    fn valid(&self) -> bool {
        self.owner_context_ro
            && !self.allow_paid_api
            && (0.0..=2.).contains(&self.sigma)
            && self.dominant_drive < 7
            && self.hormones.iter().all(|v| (-1.0..=1.).contains(v))
            && (0.8..=1.).contains(&self.threshold)
            && (0.01..=1.).contains(&self.min_margin)
            && (0.0..=0.25).contains(&self.max_surprise)
    }
}
#[derive(Debug, PartialEq)]
pub enum RouteDecision {
    System1 {
        answer: String,
        matched_basin: String,
        confidence: f32,
        margin: f32,
        surprise: f32,
    },
    System2 {
        attractor_kv_key: String,
        confidence: f32,
        surprise: f32,
        matched_basin: Option<String>,
    },
}
#[derive(Clone)]
struct Basin {
    intent: String,
    answer: String,
    centroid: Vector,
    hits: u64,
    reward: f32,
    verified_receipt: bool,
}
pub struct Engine {
    basins: Vec<Basin>,
    revision: Option<String>,
    key: [u8; 32],
    dir: PathBuf,
}
fn dot(a: &Vector, b: &Vector) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn normalize(a: &mut Vector) {
    let norm = dot(a, a).sqrt().max(f32::EPSILON);
    for x in a {
        *x /= norm
    }
}
fn cosine(a: &Vector, b: &Vector) -> f32 {
    (dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(f32::EPSILON)).clamp(-1., 1.)
}
fn project(v: &mut Vector, bytes: &[u8], weight: f32) {
    let h = bytes.iter().fold(2166136261u32, |h, b| {
        (h ^ u32::from(*b)).wrapping_mul(16777619)
    });
    v[h as usize % DIM] += if h >> 31 == 0 { weight } else { -weight };
}
fn embed(text: &str, intent: &str) -> Vector {
    let mut v = [0.; DIM];
    for n in 1..=3 {
        for gram in text.as_bytes().windows(n) {
            project(&mut v, gram, n as f32);
        }
    }
    normalize(&mut v);
    let mut semantic = [0.; DIM];
    for word in intent.split_ascii_whitespace() {
        project(&mut semantic, word.as_bytes(), 1.)
    }
    project(&mut semantic, intent.as_bytes(), 2.);
    normalize(&mut semantic);
    for (x, y) in v.iter_mut().zip(semantic) {
        *x += 2.6 * y
    }
    normalize(&mut v);
    v
}
// Positive grammar: unknown modifiers, changing facts, commands and compound questions abstain.
fn intent(text: &str) -> Option<String> {
    let s = text.trim().trim_end_matches('?').trim();
    if matches!(s, "hello" | "hi" | "hey") {
        return Some("greeting".into());
    }
    if matches!(
        s,
        "are you there" | "are you responsive" | "ping" | "status" | "your status"
    ) {
        return Some("presence".into());
    }
    if matches!(
        s,
        "what can you do" | "your capabilities" | "list your capabilities"
    ) {
        return Some("capabilities".into());
    }
    let subject = [
        "what is ",
        "what are ",
        "explain ",
        "define ",
        "tell me about ",
        "describe ",
    ]
    .iter()
    .find_map(|p| s.strip_prefix(p))?;
    let subject = subject.strip_prefix("the ").unwrap_or(subject);
    let mut words = Vec::new();
    for w in subject.split_ascii_whitespace() {
        let term = match w {
            "vectors" => "vector",
            "attractors" => "attractor",
            "embeddings" => "embedding",
            "reflexes" => "reflex",
            "basins" => "basin",
            "peers" => "peer",
            "memories" => "memory",
            "augur" | "vector" | "attractor" | "embedding" | "reflex" | "basin" | "peer"
            | "memory" | "routing" | "local" | "mesh" | "liquid" | "semantic" | "cosine"
            | "similarity" | "criticality" | "sleep" | "consolidation" | "learning"
            | "verification" | "inference" | "vision" | "attention" | "reward" | "margin"
            | "surprise" | "novelty" | "context" | "distillation" | "centroid" | "cache"
            | "prefix" | "model" | "policy" | "safety" | "recall" | "pattern" | "drive"
            | "planning" | "system" | "feedback" | "offline" | "privacy" | "checkpoint"
            | "workspace" | "cognition" => w,
            _ => return None,
        };
        words.push(term);
        if words.len() > 5 {
            return None;
        }
    }
    (!words.is_empty()).then(|| words.join(" "))
}
fn safe_answer(s: &str) -> bool {
    if s.is_empty()
        || s.len() > 384
        || s.trim() != s
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b" .,!?'()-".contains(&b))
    {
        return false;
    }
    let lower = s.to_ascii_lowercase();
    !lower
        .as_bytes()
        .windows(2)
        .any(|w| w[0] == b'.' && w[1] != b' ')
        && !lower.contains("--")
        && !lower
            .split(|c: char| !c.is_ascii_alphabetic())
            .any(|w| w.len() > 22)
        && ![
            "secret",
            "password",
            "credential",
            "token",
            "api key",
            "passcode",
            "signing key",
            "accesskey",
            "recovery phrase",
            "seed phrase",
            "api-key",
            "apikey",
            "private",
            "bearer",
            "owner",
            "passphrase",
            "auth",
            "access key",
            "mnemonic",
            "cookie",
            "ssh",
            "deploy",
            "http",
            "localhost",
            "internal",
        ]
        .iter()
        .any(|w| lower.contains(w))
        && redact_secrets(s).1 == 0
}
fn answer_ok(id: &str, s: &str) -> bool {
    safe_answer(s) && (id != "presence" || matches!(s, "I am here." | "I am responsive." | "Pong."))
}
impl Engine {
    pub fn len(&self) -> usize {
        self.basins.len()
    }
    pub fn is_empty(&self) -> bool {
        self.basins.is_empty()
    }
    pub fn stats(&self, id: &str) -> Option<(u64, f32)> {
        self.basins
            .iter()
            .find(|b| b.intent == id)
            .map(|b| (b.hits, b.reward))
    }
    pub fn route(&self, query: &str, c: Context) -> RouteDecision {
        let fallback = |id: &str, confidence: f32, surprise: f32, matched_basin: Option<String>| {
            RouteDecision::System2 {
                attractor_kv_key: Sha256::digest_hex(format!("reflex/v1/{id}").as_bytes()),
                confidence,
                surprise,
                matched_basin,
            }
        };
        if !c.valid() || query.len() > 256 || query.bytes().any(|b| b.is_ascii_control()) {
            return fallback("restricted", 0., 1., None);
        }
        let text = query.trim().to_ascii_lowercase();
        let Some(id) = intent(&text) else {
            return fallback("general", 0., 1., None);
        };
        let q = embed(&text, &id);
        let (mut top, mut runner, mut best) = (0f32, 0f32, None);
        for b in &self.basins {
            let score = cosine(&q, &b.centroid);
            if score > top {
                runner = top;
                top = score;
                best = Some(b)
            } else {
                runner = runner.max(score)
            }
        }
        let Some(b) = best else {
            return fallback(&id, 0., 1., None);
        };
        let margin = top - runner;
        // Four explicit Euler steps toward the winning prototype. Raw cosine still gates every hit.
        let drive = c.dominant_drive as usize;
        let gain = 0.16
            + 0.01 * drive as f32
            + 0.04 * c.hormones[drive]
            + 0.005 * c.hormones.iter().sum::<f32>()
            - 0.05 * (c.sigma - 1.).abs();
        let mut state = q;
        for _ in 0..4 {
            for (x, y) in state.iter_mut().zip(b.centroid) {
                *x += gain * top * top * (y - *x)
            }
            normalize(&mut state);
        }
        let residual = 1. - cosine(&state, &b.centroid);
        let surprise = if b.intent != id {
            1.
        } else {
            (1. - top + 0.5 * residual + 0.1 * (1. - b.reward) + 0.05 * (c.sigma - 1.).abs())
                .clamp(0., 1.)
        };
        if b.intent == id
            && b.verified_receipt
            && top >= c.threshold
            && margin >= c.min_margin
            && surprise <= c.max_surprise
            && !self
                .basins
                .iter()
                .any(|other| other.intent == id && other.answer != b.answer)
        {
            RouteDecision::System1 {
                answer: b.answer.clone(),
                matched_basin: id,
                confidence: top,
                margin,
                surprise,
            }
        } else {
            fallback(&id, top, surprise, Some(b.intent.clone()))
        }
    }
    /// Call only after an independent verifier has bound this exact query and answer.
    pub fn distill_verified_turn(
        &mut self,
        query: &str,
        answer: &str,
        verified_receipt: bool,
        reward: f32,
        c: Context,
    ) -> Result<()> {
        require_writable_gate("reflex distill")?;
        if !verified_receipt
            || !c.valid()
            || !(0.0..=1.).contains(&reward)
            || query.len() > 256
            || query.bytes().any(|b| b.is_ascii_control())
        {
            return Err(refused());
        }
        let text = query.trim().to_ascii_lowercase();
        let id = intent(&text).ok_or_else(refused)?;
        if !answer_ok(&id, answer) {
            return Err(refused());
        }
        let q = embed(&text, &id);
        if let Some(i) = self
            .basins
            .iter()
            .position(|b| b.intent == id && b.answer == answer)
        {
            let mut b = self.basins.remove(i);
            b.hits = b.hits.saturating_add(1).min(i64::MAX as u64);
            let step = 1. / b.hits.min(32) as f32;
            for (x, y) in b.centroid.iter_mut().zip(q) {
                *x += step * (y - *x)
            }
            normalize(&mut b.centroid);
            b.reward += 0.25 * (reward - b.reward);
            self.basins.push(b);
        } else {
            if self.basins.len() == CAPACITY {
                let i = self
                    .basins
                    .iter()
                    .enumerate()
                    .min_by_key(|(i, b)| *i + (b.reward * 32.) as usize)
                    .unwrap()
                    .0;
                self.basins.remove(i);
            }
            self.basins.push(Basin {
                intent: id,
                answer: answer.to_owned(),
                centroid: q,
                hits: 1,
                reward,
                verified_receipt,
            });
        }
        Ok(())
    }
}

fn mac(key: &[u8; 32], body: &str) -> String {
    let mut ipad = [0x36; 64];
    let mut opad = [0x5c; 64];
    for i in 0..key.len() {
        ipad[i] ^= key[i];
        opad[i] ^= key[i]
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(body.as_bytes());
    let hex = inner.finalize_hex();
    let mut digest = [0; 32];
    for (i, x) in digest.iter_mut().enumerate() {
        *x = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()
    }
    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&digest);
    outer.finalize_hex()
}
fn owned(m: &fs::Metadata, mode: u32) -> bool {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX geteuid takes no arguments and cannot fail.
    m.uid() == unsafe { geteuid() } && m.mode() & 0o7777 == mode
}
fn directory(dir: &Path) -> Result<File> {
    if !dir.is_absolute() || !fs::symlink_metadata(dir)?.is_dir() {
        return Err(refused());
    }
    assert_isolated_store_path(dir)?;
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(dir)?;
    let m = f.metadata()?;
    if !m.is_dir() || !owned(&m, 0o700) {
        return Err(refused());
    }
    Ok(f)
}
fn snapshot(path: &Path) -> Result<Option<String>> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Ok(m) if m.is_file() => (),
        _ => return Err(refused()),
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)?;
    let m = file.metadata()?;
    if !m.is_file() || !owned(&m, 0o600) || m.nlink() != 1 || m.len() > LIMIT as u64 {
        return Err(refused());
    }
    let mut s = String::new();
    file.take(LIMIT as u64 + 1)
        .read_to_string(&mut s)
        .map_err(|_| refused())?;
    if s.len() > LIMIT || s.len() as u64 != m.len() {
        return Err(refused());
    }
    Ok(Some(s))
}
impl Engine {
    fn body(&self) -> String {
        let mut out = String::from("[1");
        for b in &self.basins {
            let mut hex = String::with_capacity(DIM * 8);
            for f in b.centroid {
                write!(hex, "{:08x}", f.to_bits()).unwrap()
            }
            write!(
                out,
                ",[\"{}\",\"{}\",{}, {},{},\"{}\"]",
                b.intent,
                b.answer,
                b.hits,
                b.reward.to_bits(),
                b.verified_receipt,
                hex
            )
            .unwrap();
        }
        out.push(']');
        out
    }
    /// A missing file starts cold. Refuse unauthenticated data before parsing records.
    pub fn load(dir: &Path, key: [u8; 32]) -> Result<Self> {
        if key == [0; 32] {
            return Err(refused());
        }
        let folder = directory(dir)?;
        folder.try_lock_shared().map_err(|_| refused())?;
        let mut engine = Self {
            dir: dir.to_owned(),
            key,
            revision: None,
            basins: vec![],
        };
        let Some(raw) = snapshot(&dir.join(STORE))? else {
            return Ok(engine);
        };
        let (tag, body) = raw
            .strip_prefix("[\"")
            .and_then(|s| s.strip_suffix(']'))
            .and_then(|s| s.split_once("\","))
            .ok_or_else(refused)?;
        if tag.len() != 64
            || tag
                .bytes()
                .zip(mac(&key, body).bytes())
                .fold(0u8, |d, (a, b)| d | (a ^ b))
                != 0
        {
            return Err(refused());
        }
        let parsed = strict_json_parse(body).map_err(|_| refused())?;
        let rows = parsed.as_array().ok_or_else(refused)?;
        if rows.first().and_then(JsonValue::as_i64) != Some(1) || rows.len() > CAPACITY + 1 {
            return Err(refused());
        }
        for row in &rows[1..] {
            let [name, reply, hits, bits, verified, data] = row.as_array().ok_or_else(refused)?
            else {
                return Err(refused());
            };
            let id = name.as_str().ok_or_else(refused)?;
            let answer = reply.as_str().ok_or_else(refused)?;
            let hits = hits.as_i64().ok_or_else(refused)?;
            let reward = f32::from_bits(
                u32::try_from(bits.as_i64().ok_or_else(refused)?).map_err(|_| refused())?,
            );
            let hex = data.as_str().ok_or_else(refused)?;
            if !answer_ok(id, answer)
                || hits < 1
                || !(0.0..=1.).contains(&reward)
                || verified.as_bool() != Some(true)
                || hex.len() != DIM * 8
                || !hex.is_ascii()
            {
                return Err(refused());
            }
            let mut centroid = [0.; DIM];
            for (i, x) in centroid.iter_mut().enumerate() {
                *x = f32::from_bits(
                    u32::from_str_radix(&hex[i * 8..i * 8 + 8], 16).map_err(|_| refused())?,
                )
            }
            if !(0.999..=1.001).contains(&dot(&centroid, &centroid)) {
                return Err(refused());
            }
            engine.basins.push(Basin {
                intent: id.to_owned(),
                answer: answer.to_owned(),
                hits: hits as u64,
                reward,
                verified_receipt: true,
                centroid,
            });
        }
        if engine.body() != body {
            return Err(refused());
        }
        engine.revision = Some(Sha256::digest_hex(raw.as_bytes()));
        Ok(engine)
    }
    pub fn save(&mut self) -> Result<()> {
        require_writable_gate("reflex save")?;
        let folder = directory(&self.dir)?;
        folder.try_lock().map_err(|_| refused())?;
        let path = self.dir.join(STORE);
        let check = || -> Result<()> {
            if snapshot(&path)?.map(|s| Sha256::digest_hex(s.as_bytes())) != self.revision {
                return Err(refused());
            }
            Ok(())
        };
        check()?;
        let body = self.body();
        let data = format!("[\"{}\",{}]", mac(&self.key, &body), body);
        if data.len() > LIMIT {
            return Err(refused());
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tmp = self.dir.join(format!(
            ".reflex-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&tmp)?;
        let result = (|| -> Result<()> {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            file.write_all(data.as_bytes())?;
            file.sync_all()?;
            check()?;
            let m = fs::symlink_metadata(&tmp)?;
            if !m.is_file()
                || !owned(&m, 0o600)
                || m.nlink() != 1
                || m.ino() != file.metadata()?.ino()
            {
                return Err(refused());
            }
            fs::rename(&tmp, &path)?;
            folder.sync_all()?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result?;
        self.revision = Some(Sha256::digest_hex(data.as_bytes()));
        Ok(())
    }
}
