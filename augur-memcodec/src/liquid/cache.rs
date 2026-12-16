// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
use super::{json::strict_json_parse as parse, Json, Result};
use augur_memcodec::{
    kv_store::{KvPageSpec, KvPageStore},
    rope_stitcher::{rebase_k_cache, RopeMode},
    security::{self, open_regular_nofollow_ro},
    sha256::sha256_hex,
    trie_drafter::MemoryTrieDrafter,
};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

const PLANES: [&str; 5] = [
    "identity-docset.jsonl",
    "episodes.jsonl",
    "turns.jsonl",
    "distill_corpus.jsonl",
    "event_corpus.jsonl",
];
const WIDTH: usize = 8;
const PIN_LIMIT: usize = 4;
const PAGE_LIMIT: usize = 8;

struct Page {
    keys: Vec<f32>,
    values: Vec<f32>,
}
pub struct Cache {
    pages: Vec<Page>,
    pinned: Vec<usize>,
    index: HashMap<String, Vec<usize>>,
    trie: MemoryTrieDrafter,
    pub hits: usize,
    pub stripped: usize,
}
pub struct Stitch {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub count: usize,
    pub draft: Vec<u32>,
}

fn words(text: &str) -> impl DoubleEndedIterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}

// A reversible byte codec, not a particular inference engine's hidden states.
// Keys are locally positioned. Values preserve octets with -1 for end padding.
fn tensors(text: &[u8]) -> augur_memcodec::security::Result<(Vec<f32>, Vec<f32>)> {
    let mut values: Vec<_> = text.iter().copied().map(f32::from).collect();
    values.resize(values.len().next_multiple_of(WIDTH), -1.);
    let mut keys = Vec::with_capacity(values.len());
    for (pos, row) in values.as_chunks::<WIDTH>().0.iter().enumerate() {
        let mut key = [0.; WIDTH];
        for i in 0..WIDTH / 2 {
            let angle = pos as f64 / 10000f64.powf((2 * i) as f64 / WIDTH as f64);
            let (s, c) = angle.sin_cos();
            let (x, y) = (row[i] as f64, row[i + WIDTH / 2] as f64);
            key[i] = (x * c - y * s) as f32;
            key[i + WIDTH / 2] = (x * s + y * c) as f32;
        }
        keys.extend(key);
    }
    Ok((keys, values))
}

impl Cache {
    pub fn len(&self) -> usize {
        self.pages.len()
    }
    pub fn load(dir: Option<&Path>) -> Result<Self> {
        let mut cache = Self {
            pages: vec![],
            pinned: vec![],
            index: HashMap::new(),
            trie: MemoryTrieDrafter::new(3)?,
            hits: 0,
            stripped: 0,
        };
        let Some(dir) = dir else { return Ok(cache) };
        security::validate_path_nofollow(dir)?;
        if !dir.is_dir() {
            return Err("missing state directory".into());
        }
        let mut active = Vec::new();
        for (i, name) in PLANES.iter().enumerate() {
            let path = dir.join(name);
            match fs::symlink_metadata(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Ok(m) if m.is_file() => (),
                _ => return Err("invalid plane".into()),
            }
            let data = open_regular_nofollow_ro(&path, 64 << 20)?;
            let mut rows = Vec::new();
            let mut retired = HashSet::new();
            for line in data
                .split(|b| *b == b'\n')
                .filter(|l| !l.iter().all(u8::is_ascii_whitespace))
            {
                if line.len() > 1 << 20 {
                    return Err("record too large".into());
                }
                let row = parse(line)?;
                if row.as_obj().is_none() {
                    return Err("object required".into());
                }
                if row.field("verified") == Some(&Json::Bool(false)) {
                    continue;
                }
                let body = [
                    "text",
                    "content",
                    "summary",
                    "user_prompt",
                    "user",
                    "prompt",
                    "assistant_reply",
                    "assistant",
                    "reply",
                    "spoken_reply",
                    "target",
                ]
                .iter()
                .filter_map(|f| row.text(f))
                .collect::<Vec<_>>()
                .join("\n");
                if body
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_ascii_lowercase()
                    .contains("stage 2 online check")
                {
                    cache.stripped += 1;
                    continue;
                }
                if let Some(old) = row
                    .field("supersedes_id")
                    .or_else(|| row.field("supersedes"))
                {
                    if let Some(s) = old.as_str() {
                        retired.insert(s.to_owned());
                    }
                    for s in old
                        .as_arr()
                        .unwrap_or_default()
                        .iter()
                        .filter_map(Json::as_str)
                    {
                        retired.insert(s.to_owned());
                    }
                }
                let id = row
                    .text("id")
                    .or_else(|| row.text("record_id"))
                    .or_else(|| row.text("turn_id"))
                    .map(str::to_owned);
                if !body.trim().is_empty() {
                    rows.push((id, body))
                }
            }
            let mut seen = HashSet::new();
            let mut budget = if i == 0 { 256 << 10 } else { 512 << 10 };
            let mut remaining = 2048;
            for (id, body) in rows.into_iter().rev() {
                if let Some(id) = id {
                    if retired.contains(&id) || !seen.insert(id) {
                        continue;
                    }
                }
                if body.len() > budget {
                    continue;
                }
                budget -= body.len();
                remaining -= 1;
                active.push((i, body));
                if remaining == 0 {
                    break;
                }
            }
        }
        let root = dir.join("kv-pages");
        let readonly = security::enforce_readonly_gate().is_err();
        let store = if readonly {
            KvPageStore::open_existing(root)?
        } else {
            KvPageStore::open_or_create(root)?
        };
        for (i, body) in active {
            for part in body.as_bytes().chunks(2048) {
                // Split on byte boundaries only at the tensor level.
                let spec = KvPageSpec {
                    content_sha256: sha256_hex(part),
                    model_fingerprint: "liquid-byte-rope-v1".into(),
                    num_layers: 1,
                    num_kv_heads: 1,
                    head_dim: WIDTH as u32,
                    seq_len: part.len().div_ceil(WIDTH) as u32,
                };
                let page = if readonly {
                    store.get_if_valid(&spec)?
                } else {
                    Some(store.get_or_compile(&spec, |_| tensors(part))?)
                };
                let (keys, values) = if let Some(page) = page {
                    cache.hits += usize::from(page.cache_hit);
                    (page.k_values, page.v_values)
                } else {
                    tensors(part)?
                };
                let idx = cache.len();
                if i == 0 && cache.pinned.len() < PIN_LIMIT {
                    cache.pinned.push(idx)
                }
                for word in words(&String::from_utf8_lossy(part)) {
                    let list = cache.index.entry(word).or_default();
                    if list.len() < PAGE_LIMIT && list.last() != Some(&idx) {
                        list.push(idx)
                    }
                }
                cache.pages.push(Page { keys, values });
            }
            cache.ingest(&body);
        }
        Ok(cache)
    }
    fn ingest(&mut self, body: &str) {
        self.trie
            .ingest_span(&body.bytes().map(u32::from).collect::<Vec<_>>());
    }
    pub fn fixture() -> Result<Self> {
        let mut cache = Self::load(None)?;
        for text in ["sample record", "sample continuation"] {
            let (keys, values) = tensors(text.as_bytes())?;
            cache.pinned.push(cache.len());
            cache.pages.push(Page { keys, values });
            cache.ingest(text);
        }
        Ok(cache)
    }
    pub fn verify(&self, prefix: &str, draft: &[u32], expected: &[u8]) -> usize {
        let prefix: Vec<_> = prefix.bytes().map(u32::from).collect();
        self.trie
            .verify_draft(&prefix, draft, |cur| {
                expected
                    .get(cur.len() - prefix.len())
                    .copied()
                    .map(u32::from)
                    .unwrap_or(256)
            })
            .accepted_draft_count
    }
    pub fn stitch(&self, query: &str) -> Result<Stitch> {
        let mut selected = self.pinned.clone();
        let suffix = &query[query.ceil_char_boundary(query.len().saturating_sub(2048))..];
        for w in words(suffix).rev().take(32) {
            if let Some(ids) = self.index.get(&w) {
                for id in ids {
                    if selected.len() == PAGE_LIMIT {
                        break;
                    }
                    if !selected.contains(id) {
                        selected.push(*id)
                    }
                }
            }
        }
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for &idx in &selected {
            let page = &self.pages[idx];
            let delta = (keys.len() / WIDTH) as i64;
            let (rotated, _) = rebase_k_cache(
                &page.keys,
                page.keys.len() / WIDTH,
                1,
                WIDTH,
                delta,
                RopeMode::Standard { theta_base: 10000. },
            )?;
            keys.extend(rotated);
            values.extend_from_slice(&page.values);
        }
        let tokens = suffix
            .bytes()
            .rev()
            .take(3)
            .map(u32::from)
            .collect::<Vec<_>>();
        let draft = self
            .trie
            .propose_draft(&tokens.into_iter().rev().collect::<Vec<_>>(), 8);
        Ok(Stitch {
            keys,
            values,
            count: selected.len(),
            draft,
        })
    }
}
