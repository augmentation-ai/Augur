// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Only the explicit offline command can train. RPC parameters never supply a key or receipt.
use super::{plan, WorkerConfig};
use crate::liquid_reflex::{Context, Engine, RouteDecision, STORE};
use crate::security::{
    assert_isolated_store_path, require_writable_gate, strict_json_parse,
    validate_model_identifier_policy_safe, JsonValue as J, O_NOFOLLOW_FLAG,
};
use crate::{live_spine as spine, MonolithError, Result};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
const KEY: &str = "AUGUR_REFLEX_KEY_PATH";
fn refused() -> MonolithError {
    MonolithError::policy_blocked("reflex unavailable")
}
fn policy(mut c: Context) -> Context {
    c.owner_context_ro =
        std::env::var_os("AUGUR_OWNER_CONTEXT_RO").is_none_or(|v| v == "1" || v == "true");
    c.allow_paid_api =
        std::env::var_os("AUGUR_ALLOW_PAID_API").is_some_and(|v| v != "0" && v != "false");
    c
}
#[derive(PartialEq)]
struct Stamp(u64, u64, i64, i64);
fn stamp(path: &Path) -> Option<Stamp> {
    let m = fs::symlink_metadata(path).ok()?;
    Some(Stamp(m.dev(), m.ino(), m.ctime(), m.ctime_nsec()))
}
fn read_key(dir: &Path, path: &Path) -> Result<[u8; 32]> {
    if !dir.is_absolute()
        || !path.is_absolute()
        || path.starts_with(dir)
        || path.canonicalize()?.starts_with(dir.canonicalize()?)
    {
        return Err(refused());
    }
    assert_isolated_store_path(path)?;
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(refused());
    }
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file()
        || meta.mode() & 0o7777 != 0o600
        || meta.nlink() != 1
        || meta.len() != 32
        || meta.uid() != fs::metadata("/proc/self")?.uid()
    {
        return Err(refused());
    }
    let mut key = [0; 32];
    file.read_exact(&mut key)?;
    if file.read(&mut [0])? != 0 {
        return Err(refused());
    }
    Ok(key)
}
pub(super) struct Resident {
    engine: Engine,
    dir: PathBuf,
    key: PathBuf,
    files: [Stamp; 3],
}
fn stamps(dir: &Path, key: &Path) -> Option<[Stamp; 3]> {
    let d = fs::symlink_metadata(dir).ok()?;
    if !d.is_dir()
        || d.mode() & 0o7777 != 0o700
        || d.uid() != fs::metadata("/proc/self").ok()?.uid()
    {
        return None;
    }
    Some([
        Stamp(d.dev(), d.ino(), 0, 0),
        stamp(key)?,
        stamp(&dir.join(STORE))?,
    ])
}
impl Resident {
    pub(super) fn load(cfg: &WorkerConfig) -> Option<Self> {
        let key = PathBuf::from(std::env::var_os(KEY)?);
        let dir = cfg
            .state_dir
            .clone()
            .or_else(|| std::env::var_os("AUGUR_STATE_DIR").map(PathBuf::from))?;
        if let Some(root) = crate::sandbox::resolve_sandbox_root(cfg.sandbox_dir.as_deref()).ok()? {
            if key
                .canonicalize()
                .ok()?
                .starts_with(root.canonicalize().ok()?)
            {
                return None;
            }
        }
        let files = stamps(&dir, &key)?;
        let engine = Engine::load(&dir, read_key(&dir, &key).ok()?).ok()?;
        if stamps(&dir, &key)? != files {
            return None;
        }
        Some(Self {
            engine,
            dir,
            key,
            files,
        })
    }
    pub(super) fn route(
        &self,
        obj: &BTreeMap<String, J>,
        text: &str,
        thread: &str,
        verified_spine: bool,
    ) -> Option<(String, spine::HeavyOffloadDecision)> {
        if obj.contains_key("prompt") == obj.contains_key("text")
            || obj.iter().any(|(k, v)| !match k.as_str() {
                "prompt" | "text" | "turnId" | "turn_id" | "threadId" | "thread_id"
                | "sessionId" | "session_id" | "model" => v.as_str().is_some(),
                "stream_events" | "persist" => v.as_bool().is_some(),
                "max_steps" | "maxSteps" => v.as_i64().is_some(),
                "reasoningLevel" | "reasoning_level" => {
                    matches!(v.as_str(), Some("low" | "medium"))
                }
                "provider" => v.as_str() == Some("augur"),
                "heavy" | "allow_paid_api" => v.as_bool() == Some(false),
                "owner_context_ro" => v.as_bool() == Some(true),
                _ => false,
            })
        {
            return None;
        }
        if let Some(model) = obj.get("model").and_then(J::as_str) {
            validate_model_identifier_policy_safe(model).ok()?;
            if !verified_spine && matches!(model, "augur-monolith-pass1b" | "augur-sovereign-q4") {
                return None;
            }
        }
        if let Ok(model) = std::env::var(spine::ENV_STARTUP_LLM_MODEL) {
            validate_model_identifier_policy_safe(model.trim()).ok()?;
        }
        if stamps(&self.dir, &self.key)? != self.files
            || plan::load(Some(&self.dir), thread)
                .ok()?
                .as_ref()
                .is_some_and(plan::active)
        {
            return None;
        }
        let context = policy(crate::daemon::reflex_context(&self.dir).ok()?);
        let RouteDecision::System1 { answer, .. } = self.engine.route(text, context) else {
            return None;
        };
        if crate::bridge::detect_output_identity_or_ip_leak(&answer).is_some()
            || crate::bridge::natural_reply(&answer) != answer
        {
            return None;
        }
        spine::resolve_startup_max_tokens().ok()?;
        // Do not hash a configured multi-gigabyte model just to label a text-only hit.
        // Leave that configuration to its normal verified inference path.
        if std::env::var_os(spine::ENV_MOE_GGUF_PATH).is_some() {
            return None;
        }
        let mut offload = spine::evaluate_heavy_query_offload(text, "medium", false).ok()?;
        offload.offload_target = "local-reflex".into();
        if offload.is_heavy {
            return None;
        }
        Some((answer, offload))
    }
}
/// Operator-only replay, one independently verified pair per bounded stdin document.
pub fn reflex_distill(args: &[String]) -> Result<()> {
    require_writable_gate("reflex distill")?;
    let mut state = None;
    let mut key = None;
    let mut verified = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--state-dir" if state.is_none() => {
                state = Some(PathBuf::from(it.next().ok_or_else(refused)?))
            }
            "--reflex-key-path" if key.is_none() => {
                key = Some(PathBuf::from(it.next().ok_or_else(refused)?))
            }
            "--verified-receipt" if !verified => verified = true,
            _ => return Err(refused()),
        }
    }
    if !verified {
        return Err(refused());
    }
    let dir = state.ok_or_else(refused)?;
    let path = key
        .or_else(|| std::env::var_os(KEY).map(PathBuf::from))
        .ok_or_else(refused)?;
    let mut input = String::new();
    std::io::stdin()
        .take(4097)
        .read_to_string(&mut input)
        .map_err(|_| refused())?;
    if input.len() > 4096 {
        return Err(refused());
    }
    let row = strict_json_parse(&input).map_err(|_| refused())?;
    if row
        .as_obj()
        .ok_or_else(refused)?
        .keys()
        .any(|k| !matches!(k.as_str(), "query" | "answer" | "reward"))
    {
        return Err(refused());
    }
    let query = row.get("query").and_then(J::as_str).ok_or_else(refused)?;
    let answer = row.get("answer").and_then(J::as_str).ok_or_else(refused)?;
    let reward = match row.get("reward") {
        None => 1.,
        Some(v) => v
            .as_f64()
            .filter(|x| (0.0..=1.).contains(x))
            .ok_or_else(refused)? as f32,
    };
    if crate::bridge::detect_output_identity_or_ip_leak(answer).is_some()
        || crate::bridge::natural_reply(answer) != answer
    {
        return Err(refused());
    }
    let mut engine =
        Engine::load(&dir, read_key(&dir, &path).map_err(|_| refused())?).map_err(|_| refused())?;
    engine.distill_verified_turn(query, answer, verified, reward, policy(Context::default()))?;
    engine
        .save()
        .map_err(|e| if e.exit_code == 64 { e } else { refused() })
}
