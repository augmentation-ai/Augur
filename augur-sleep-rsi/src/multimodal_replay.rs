// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! MultimodalSleepReplayBridge: ingests EXIF-stripped, secret/PII-scrubbed fixed-dim
//! visual/audio percept records into bounded (<= 50) nightly cross-modal replay queues
//! with zero raw media bytes, zero PII retention, and zero LLM calls.

use crate::consolidator::{cosine_sim, normalize_vec, srs_need_score, EpisodeInput};
use crate::security::{
    append_jsonl_0600, assert_plane1_bridge_dir, check_finite_nonneg, check_hex64, check_safe_id,
    check_safe_ns, enforce_ns_cap, json_obj, require_write_allowed, sanitize_clean_text,
    sha256_hex, to_canonical_json, utc_now_iso, with_sovereign_lock, JsonVal,
};
use crate::{Result, SleepRsiError, RECALL_K, SCHEMA_MULTIMODAL_PERCEPT, SCHEMA_MULTIMODAL_QUEUE};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

pub const MULTIMODAL_QUEUE_FILENAME: &str = "multimodal_replay_queue.jsonl";

const FORBIDDEN_RAW_MEDIA_FIELDS: &[&str] = &[
    "raw_bytes",
    "raw_media",
    "image_bytes",
    "pcm_bytes",
    "audio_bytes",
    "pixels",
    "base64_data",
    "file_path",
    "source_path",
    "exif",
    "raw_exif",
];

fn round8(v: f64) -> f64 {
    (v * 1e8).round() / 1e8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerceptModality {
    Visual,
    Audio,
}

impl PerceptModality {
    pub fn as_str(self) -> &'static str {
        match self {
            PerceptModality::Visual => "visual",
            PerceptModality::Audio => "audio",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MultimodalPercept {
    pub schema_version: String,
    pub percept_id: String,
    pub modality: PerceptModality,
    pub source_sha256: String,
    pub vector_dim: usize,
    pub feature_vector: Vec<f64>,
    pub exif_stripped: bool,
    pub metadata_sanitized: bool,
    pub has_forbidden_raw_media: bool,
    pub transcript_or_caption: Option<String>,
    pub notice: Option<String>,
    pub surprise: f64,
    pub need: f64,
    pub reps: u32,
    pub stability_days: Option<f64>,
    pub last_review_ts: Option<i64>,
    pub group_id: String,
}

impl MultimodalPercept {
    pub fn from_json(val: &JsonVal) -> Result<Self> {
        let obj = val.as_obj("percept")?;
        for &bad in FORBIDDEN_RAW_MEDIA_FIELDS {
            if let Some(v) = obj.get(bad) {
                if !matches!(v, JsonVal::Null) {
                    return Err(SleepRsiError::security(
                        "raw_media_refused",
                        format!("Raw media/EXIF field refused in replay bridge: {bad}"),
                    ));
                }
            }
        }
        let schema_version = obj
            .get("schema_version")
            .ok_or_else(|| {
                SleepRsiError::validation("missing_schema", "percept missing schema_version")
            })?
            .as_str("percept.schema_version")?
            .to_string();
        let percept_id = obj
            .get("percept_id")
            .ok_or_else(|| {
                SleepRsiError::validation("missing_percept_id", "percept missing percept_id")
            })?
            .as_str("percept.percept_id")?
            .to_string();
        let mod_str = obj
            .get("modality")
            .ok_or_else(|| {
                SleepRsiError::validation("missing_modality", "percept missing modality")
            })?
            .as_str("percept.modality")?
            .to_ascii_lowercase();
        let modality = match mod_str.as_str() {
            "visual" => PerceptModality::Visual,
            "audio" => PerceptModality::Audio,
            _ => {
                return Err(SleepRsiError::validation(
                    "unsupported_modality",
                    format!("Unsupported percept modality: {mod_str:?}"),
                ));
            }
        };
        let source_sha256 = obj
            .get("source_sha256")
            .ok_or_else(|| {
                SleepRsiError::validation("missing_source_sha256", "percept missing source_sha256")
            })?
            .as_str("percept.source_sha256")?
            .to_string();
        let vector_dim = obj
            .get("vector_dim")
            .ok_or_else(|| {
                SleepRsiError::validation("missing_vector_dim", "percept missing vector_dim")
            })?
            .as_i64("percept.vector_dim")?;
        if vector_dim <= 0 {
            return Err(SleepRsiError::validation(
                "invalid_vector_dim",
                "vector_dim must be positive",
            ));
        }
        let fvec_arr = match obj.get("feature_vector") {
            Some(JsonVal::Arr(arr)) => arr,
            _ => {
                return Err(SleepRsiError::validation(
                    "missing_feature_vector",
                    "percept missing feature_vector array",
                ));
            }
        };
        let mut feature_vector = Vec::with_capacity(fvec_arr.len());
        for (i, item) in fvec_arr.iter().enumerate() {
            feature_vector.push(item.as_f64(&format!("feature_vector[{i}]"))?);
        }

        let metadata_sanitized = obj
            .get("metadata_sanitized")
            .and_then(|v| v.as_bool("metadata_sanitized").ok())
            .unwrap_or(false);

        let exif_stripped = if modality == PerceptModality::Visual {
            let vobj = obj.get("visual").and_then(|v| v.as_obj("visual").ok());
            if let Some(vm) = vobj {
                for &bad in FORBIDDEN_RAW_MEDIA_FIELDS {
                    if let Some(bv) = vm.get(bad) {
                        if !matches!(bv, JsonVal::Null) {
                            return Err(SleepRsiError::security(
                                "raw_visual_field_refused",
                                format!("Raw visual field refused: {bad}"),
                            ));
                        }
                    }
                }
                vm.get("exif_stripped")
                    .and_then(|v| v.as_bool("visual.exif_stripped").ok())
                    .unwrap_or(false)
            } else {
                false
            }
        } else {
            true
        };

        let (transcript_or_caption, notice) =
            match obj.get("bridge").and_then(|v| v.as_obj("bridge").ok()) {
                Some(bm) => {
                    let cap = bm.get("transcript_or_caption").and_then(|v| match v {
                        JsonVal::Str(s) => Some(s.clone()),
                        _ => None,
                    });
                    let not = bm.get("notice").and_then(|v| match v {
                        JsonVal::Str(s) => Some(s.clone()),
                        _ => None,
                    });
                    (cap, not)
                }
                None => (None, None),
            };

        let group_id = obj
            .get("group_id")
            .and_then(|v| match v {
                JsonVal::Str(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_else(|| format!("mm_{}", modality.as_str()));

        Ok(Self {
            schema_version,
            percept_id,
            modality,
            source_sha256,
            vector_dim: vector_dim as usize,
            feature_vector,
            exif_stripped,
            metadata_sanitized,
            has_forbidden_raw_media: false,
            transcript_or_caption,
            notice,
            surprise: 0.55,
            need: 0.6,
            reps: 0,
            stability_days: None,
            last_review_ts: None,
            group_id,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReplayQueueItem {
    pub schema_version: &'static str,
    pub percept_id: String,
    pub episode_id: String,
    pub modality: PerceptModality,
    pub source_sha256: String,
    pub vector_dim: usize,
    pub feature_vector: Vec<f64>,
    pub scrubbed_summary: String,
    pub surprise: f64,
    pub need: f64,
    pub priority: f64,
    pub cross_modal_divergence: f64,
    pub srs_retrievability: f64,
    pub exif_stripped: Option<bool>,
    pub metadata_sanitized: bool,
    pub raw_media_retained: bool,
    pub pii_retained: bool,
    pub zero_llm: bool,
    pub namespace: String,
    pub group_id: String,
}

impl ReplayQueueItem {
    pub fn to_episode_input(&self) -> EpisodeInput {
        EpisodeInput {
            event_id: self.episode_id.clone(),
            text: self.scrubbed_summary.clone(),
            surprise: self.surprise,
            need: self.need,
            reps: 0,
            stability_days: None,
            last_review_ts: None,
            group_id: self.group_id.clone(),
            priority_boost: 0.0,
            feature_vector: Some(self.feature_vector.clone()),
            is_derived: false,
            origin_kind: "multimodal_replay".to_string(),
            writes_facts: false,
        }
    }

    pub fn to_json(&self) -> JsonVal {
        json_obj(vec![
            (
                "cross_modal_divergence",
                JsonVal::Num(self.cross_modal_divergence),
            ),
            ("episode_id", JsonVal::Str(self.episode_id.clone())),
            (
                "exif_stripped",
                match self.exif_stripped {
                    Some(b) => JsonVal::Bool(b),
                    None => JsonVal::Null,
                },
            ),
            (
                "feature_vector",
                JsonVal::Arr(
                    self.feature_vector
                        .iter()
                        .map(|&v| JsonVal::Num(v))
                        .collect(),
                ),
            ),
            ("group_id", JsonVal::Str(self.group_id.clone())),
            ("is_derived", JsonVal::Bool(false)),
            ("metadata_sanitized", JsonVal::Bool(self.metadata_sanitized)),
            ("modality", JsonVal::Str(self.modality.as_str().to_string())),
            ("namespace", JsonVal::Str(self.namespace.clone())),
            ("need", JsonVal::Num(self.need)),
            ("percept_id", JsonVal::Str(self.percept_id.clone())),
            ("pii_retained", JsonVal::Bool(false)),
            ("priority", JsonVal::Num(self.priority)),
            ("raw_media_retained", JsonVal::Bool(false)),
            (
                "schema_version",
                JsonVal::Str(self.schema_version.to_string()),
            ),
            (
                "scrubbed_summary",
                JsonVal::Str(self.scrubbed_summary.clone()),
            ),
            ("source_sha256", JsonVal::Str(self.source_sha256.clone())),
            ("srs_retrievability", JsonVal::Num(self.srs_retrievability)),
            ("surprise", JsonVal::Num(self.surprise)),
            ("vector_dim", JsonVal::Int(self.vector_dim as i64)),
            ("zero_llm", JsonVal::Bool(true)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct MultimodalQueueOutcome {
    pub schema_version: &'static str,
    pub mode: &'static str,
    pub queued_count: usize,
    pub retrieval_depth_cap: usize,
    pub visual_count: usize,
    pub audio_count: usize,
    pub queue_sha256: String,
    pub raw_media_retained: bool,
    pub pii_retained: bool,
    pub zero_llm: bool,
    pub items: Vec<ReplayQueueItem>,
}

#[derive(Debug, Clone)]
pub struct MultimodalSleepReplayBridge {
    pub state_dir: PathBuf,
    pub vec_dim: usize,
    pub namespace: String,
    pub namespace_cap: usize,
}

impl MultimodalSleepReplayBridge {
    pub fn new(
        state_dir: &Path,
        vec_dim: usize,
        namespace: &str,
        namespace_cap: usize,
    ) -> Result<Self> {
        let clean_dir = assert_plane1_bridge_dir(state_dir)?;
        if !(4..=512).contains(&vec_dim) {
            return Err(SleepRsiError::validation(
                "invalid_vec_dim",
                format!("vec_dim must be in 4..=512, got {vec_dim}"),
            ));
        }
        let ns = check_safe_ns(namespace, "namespace")?;
        if namespace_cap == 0 {
            return Err(SleepRsiError::validation(
                "invalid_cap",
                "namespace_cap must be >= 1",
            ));
        }
        Ok(Self {
            state_dir: clean_dir,
            vec_dim,
            namespace: ns,
            namespace_cap,
        })
    }

    pub fn sanitize_percept(
        &self,
        percept: &MultimodalPercept,
        prior_vec: Option<&[f64]>,
        now_ts: i64,
    ) -> Result<ReplayQueueItem> {
        if percept.schema_version != SCHEMA_MULTIMODAL_PERCEPT {
            return Err(SleepRsiError::validation(
                "invalid_percept_schema",
                format!(
                    "Percept schema {:?} != {:?}",
                    percept.schema_version, SCHEMA_MULTIMODAL_PERCEPT
                ),
            ));
        }
        if percept.has_forbidden_raw_media {
            return Err(SleepRsiError::security(
                "raw_media_refused",
                "Raw media/EXIF bytes refused fail-closed in replay bridge",
            ));
        }
        if !percept.metadata_sanitized {
            return Err(SleepRsiError::security(
                "metadata_unsanitized",
                "Percept must confirm metadata_sanitized=true",
            ));
        }
        if percept.modality == PerceptModality::Visual && !percept.exif_stripped {
            return Err(SleepRsiError::security(
                "exif_not_stripped",
                "Visual percept must confirm exif_stripped=true",
            ));
        }

        let pid = check_safe_id(&percept.percept_id, "percept_id")?;
        let src_sha = check_hex64(&percept.source_sha256, "source_sha256")?;
        if percept.vector_dim != self.vec_dim {
            return Err(SleepRsiError::validation(
                "vector_dim_mismatch",
                format!(
                    "vector_dim {} != expected {}",
                    percept.vector_dim, self.vec_dim
                ),
            ));
        }
        let vec = normalize_vec(&percept.feature_vector, self.vec_dim, "feature_vector")?;

        let mut summary = format!(
            "{} percept {}",
            percept.modality.as_str(),
            &pid[..pid.len().min(12)]
        );
        if let Some(cap) = &percept.transcript_or_caption {
            if !cap.trim().is_empty() {
                summary = sanitize_clean_text(cap, "bridge.transcript_or_caption", 240)?;
            }
        }
        if let Some(notice) = &percept.notice {
            if !notice.trim().is_empty() {
                let _ = sanitize_clean_text(notice, "bridge.notice", 240)?;
            }
        }

        let surprise = match prior_vec {
            Some(pv) => {
                let norm_p = normalize_vec(pv, self.vec_dim, "prior_vec")?;
                let sim = cosine_sim(&vec, &norm_p)?;
                round8((0.5 * (1.0 - sim)).clamp(0.0, 1.0))
            }
            None => check_finite_nonneg(percept.surprise, "percept.surprise")?.min(1.0),
        };

        let srs = srs_need_score(
            percept.need,
            percept.reps,
            percept.stability_days,
            percept.last_review_ts,
            now_ts,
        )?;
        let priority = round8(surprise * srs.effective_need);

        Ok(ReplayQueueItem {
            schema_version: SCHEMA_MULTIMODAL_QUEUE,
            episode_id: format!("mm_{}_{pid}", percept.modality.as_str()),
            percept_id: pid,
            modality: percept.modality,
            source_sha256: src_sha,
            vector_dim: self.vec_dim,
            feature_vector: vec,
            scrubbed_summary: summary,
            surprise,
            need: srs.effective_need,
            priority,
            cross_modal_divergence: 0.0,
            srs_retrievability: srs.retrievability,
            exif_stripped: if percept.modality == PerceptModality::Visual {
                Some(true)
            } else {
                None
            },
            metadata_sanitized: true,
            raw_media_retained: false,
            pii_retained: false,
            zero_llm: true,
            namespace: self.namespace.clone(),
            group_id: check_safe_id(&percept.group_id, "percept.group_id")?,
        })
    }

    pub fn build_replay_queue(
        &self,
        percepts: &[MultimodalPercept],
        prior_vec: Option<&[f64]>,
        now_ts: i64,
        max_items: usize,
        go: bool,
    ) -> Result<MultimodalQueueOutcome> {
        if go {
            require_write_allowed("MultimodalSleepReplayBridge::build_replay_queue")?;
        }
        if max_items == 0 || max_items > RECALL_K {
            return Err(SleepRsiError::validation(
                "invalid_max_items",
                format!("max_items must be in 1..={RECALL_K}, got {max_items}"),
            ));
        }

        let mut items: Vec<ReplayQueueItem> = Vec::new();
        let mut seen_ids: BTreeSet<String> = BTreeSet::new();
        let mut visual_vecs: HashMap<String, Vec<f64>> = HashMap::new();
        let mut audio_vecs: HashMap<String, Vec<f64>> = HashMap::new();

        for p in percepts {
            let rec = self.sanitize_percept(p, prior_vec, now_ts)?;
            if !seen_ids.insert(rec.percept_id.clone()) {
                continue;
            }
            match rec.modality {
                PerceptModality::Visual => {
                    visual_vecs.insert(rec.group_id.clone(), rec.feature_vector.clone());
                }
                PerceptModality::Audio => {
                    audio_vecs.insert(rec.group_id.clone(), rec.feature_vector.clone());
                }
            }
            items.push(rec);
        }

        for rec in &mut items {
            if let (Some(vv), Some(av)) = (
                visual_vecs.get(&rec.group_id),
                audio_vecs.get(&rec.group_id),
            ) {
                let cm_sim = cosine_sim(vv, av)?;
                let cm_div = round8((0.5 * (1.0 - cm_sim)).max(0.0));
                rec.cross_modal_divergence = cm_div;
                rec.surprise = round8(rec.surprise.max(0.5 * (rec.surprise + cm_div)).min(1.0));
                rec.priority = round8(rec.surprise * rec.need);
            }
        }

        items.sort_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| b.surprise.total_cmp(&a.surprise))
                .then_with(|| a.percept_id.cmp(&b.percept_id))
        });
        items.truncate(max_items);

        let queue_json = JsonVal::Arr(items.iter().map(ReplayQueueItem::to_json).collect());
        let queue_sha256 = sha256_hex(to_canonical_json(&queue_json).as_bytes());
        let visual_count = items
            .iter()
            .filter(|r| r.modality == PerceptModality::Visual)
            .count();
        let audio_count = items
            .iter()
            .filter(|r| r.modality == PerceptModality::Audio)
            .count();

        if go && !items.is_empty() {
            let now_str = utc_now_iso();
            with_sovereign_lock(&self.state_dir, false, |dir| {
                enforce_ns_cap(
                    dir,
                    MULTIMODAL_QUEUE_FILENAME,
                    &self.namespace,
                    items.len(),
                    self.namespace_cap,
                )?;
                for row in &items {
                    let mut map = match row.to_json() {
                        JsonVal::Obj(m) => m,
                        _ => continue,
                    };
                    map.insert(
                        "queue_sha256".to_string(),
                        JsonVal::Str(queue_sha256.clone()),
                    );
                    map.insert("recorded_utc".to_string(), JsonVal::Str(now_str.clone()));
                    append_jsonl_0600(&dir.join(MULTIMODAL_QUEUE_FILENAME), &JsonVal::Obj(map))?;
                }
                Ok(())
            })?;
        }

        Ok(MultimodalQueueOutcome {
            schema_version: SCHEMA_MULTIMODAL_QUEUE,
            mode: if go { "committed" } else { "dry_run" },
            queued_count: items.len(),
            retrieval_depth_cap: RECALL_K,
            visual_count,
            audio_count,
            queue_sha256,
            raw_media_retained: false,
            pii_retained: false,
            zero_llm: true,
            items,
        })
    }
}
