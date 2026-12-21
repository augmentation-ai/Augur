// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Optional GPT-OSS inference accelerators. All file and model checks happen before serving.
use super::{GptOssConfig, GptOssEngine};
use crate::security::{self, sha256_bytes, JsonValue, O_NOFOLLOW_FLAG};
use crate::{InferError, Result};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    Mutex,
};

const CAP: usize = 64 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"AUGNIDX1";
fn bad(msg: &str) -> InferError {
    InferError::policy("neuron_index", msg)
}
fn io(e: std::io::Error) -> InferError {
    bad(&e.to_string())
}
fn digest(data: &[u8]) -> [u8; 32] {
    let hex = sha256_bytes(data);
    std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("internal hex"))
}
fn crc(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1));
        }
    }
    !c
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| bad("truncated index"))?;
        self.0 = b;
        Ok(a)
    }
    fn word(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn ids(&mut self, n: usize, limit: usize) -> Result<Vec<usize>> {
        if n > limit || n > self.0.len() / 4 {
            return Err(bad("invalid index count"));
        }
        let mut ids = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.word()?;
            if id >= limit {
                return Err(bad("index out of range"));
            }
            ids.push(id);
        }
        ids.sort_unstable();
        if ids.windows(2).any(|p| p[0] == p[1]) {
            return Err(bad("duplicate index"));
        }
        Ok(ids)
    }
}

#[derive(Default)]
pub(super) struct Index {
    pub(super) rows: Vec<Vec<usize>>,
    pub(super) tokens: Vec<usize>,
}
impl Index {
    fn load(path: &Path, c: &GptOssConfig, binding: &str) -> Result<Self> {
        let path = security::resolve_nofollow_path(path)?;
        security::validate_dir_nofollow(path.parent().ok_or_else(|| bad("missing index parent"))?)?;
        let meta = fs::symlink_metadata(&path).map_err(io)?;
        if !meta.is_file() || meta.nlink() != 1 || meta.len() > CAP as u64 {
            return Err(bad("unsafe index file"));
        }
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG | 0o4000)
            .open(&path)
            .map_err(io)?;
        let before = f.metadata().map_err(io)?;
        unsafe extern "C" {
            fn geteuid() -> u32;
        }
        // SAFETY: geteuid takes no arguments and returns the effective uid.
        let uid = unsafe { geteuid() };
        let safe = |m: &fs::Metadata| {
            m.is_file()
                && m.nlink() == 1
                && m.len() <= CAP as u64
                && (m.uid() == uid || m.mode() & 0o222 == 0)
        };
        if !safe(&before) || meta.dev() != before.dev() || meta.ino() != before.ino() {
            return Err(bad("unsafe index metadata"));
        }
        let mut buf = Vec::with_capacity(before.len() as usize);
        (&f).take(CAP as u64 + 1)
            .read_to_end(&mut buf)
            .map_err(io)?;
        for m in [
            f.metadata().map_err(io)?,
            fs::symlink_metadata(&path).map_err(io)?,
        ] {
            if !safe(&m)
                || m.dev() != before.dev()
                || m.ino() != before.ino()
                || m.ctime() != before.ctime()
                || m.ctime_nsec() != before.ctime_nsec()
                || m.len() != before.len()
                || m.len() != buf.len() as u64
            {
                return Err(bad("index changed while reading"));
            }
        }
        Self::parse(&buf, c, binding)
    }
    fn parse(buf: &[u8], c: &GptOssConfig, binding: &str) -> Result<Self> {
        if !(64..=CAP).contains(&buf.len()) || !buf.starts_with(MAGIC) {
            return Err(bad("bad size or magic"));
        }
        let (body, sha) = buf.split_at(buf.len() - 32);
        if digest(body) != sha {
            return Err(bad("SHA-256 mismatch"));
        }
        let mut r = Reader(&body[8..]);
        if r.word()? != 1 {
            return Err(bad("unknown schema"));
        }
        let layers = r.word()?;
        if layers == 0 {
            return Self::bitmasks(body, c, binding);
        }
        if layers != c.num_hidden_layers
            || r.word()? != c.intermediate_size
            || r.word()? != c.vocab_size
        {
            return Err(bad("model dimensions mismatch"));
        }
        let flags = r.word()?;
        let k = r.word()?;
        if flags != usize::from(k > 0) {
            return Err(bad("inconsistent shortlist flags"));
        }
        let mut rows = Vec::new();
        for _ in 0..layers {
            let n = r.word()?;
            rows.push(r.ids(n, c.intermediate_size)?);
        }
        let tokens = r.ids(k, c.vocab_size)?;
        if !r.0.is_empty() {
            return Err(bad("trailing bytes"));
        }
        Ok(Self { rows, tokens })
    }
    // Also accept the shared augur-neuron-index v1 mask layout. The first
    // (lowest numbered) domain is used. Validate even the unused domains.
    fn bitmasks(body: &[u8], c: &GptOssConfig, binding: &str) -> Result<Self> {
        if body.len() < 96 {
            return Err(bad("short mask header"));
        }
        let mut r = Reader(&body[16..]);
        let sha = r.take(32)?;
        if !sha
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            .eq_ignore_ascii_case(binding)
        {
            return Err(bad("model binding (manifest SHA-256) mismatch"));
        }
        let (l, h, f, v) = (r.word()?, r.word()?, r.word()?, r.word()?);
        let (rank, d, k, w) = (r.word()?, r.word()?, r.word()?, r.word()?);
        if (l, h, f, v)
            != (
                c.num_hidden_layers,
                c.hidden_size,
                c.intermediate_size,
                c.vocab_size,
            )
            || l > 512
            || h > 65536
            || f > 262144
            || v > 1048576
            || !(1..=256).contains(&rank)
            || !(1..=4096).contains(&d)
            || k > 65536.min(v)
            || w != f.div_ceil(64)
            || r.word()? != 0
            || r.word()? != crc(&body[..84]) as usize
        {
            return Err(bad("invalid mask header"));
        }
        let mut rows = Vec::new();
        for _ in 0..l {
            let mut ids = Vec::new();
            for slot in 0..d {
                let bits = r.take(w * 8)?;
                if f % 64 != 0
                    && u64::from_le_bytes(bits[bits.len() - 8..].try_into().unwrap()) >> (f % 64)
                        != 0
                {
                    return Err(bad("invalid mask padding"));
                }
                if slot == 0 {
                    ids.extend((0..f).filter(|i| bits[i / 8] & (1 << (i % 8)) != 0));
                }
            }
            rows.push(ids);
        }
        for _ in 0..2 {
            for _ in 0..l {
                let scale = f32::from_bits(r.word()? as u32);
                if !scale.is_finite() || scale <= 0. {
                    return Err(bad("invalid scale"));
                }
            }
            r.take(l % 2 * 4)?;
        }
        for width in [h, f] {
            let n = l
                .checked_mul(rank)
                .and_then(|n| n.checked_mul(width))
                .filter(|&n| n <= CAP)
                .ok_or_else(|| bad("oversized predictor"))?;
            r.take(n.next_multiple_of(8))?;
        }
        let mut prev = None;
        let mut tokens = Vec::new();
        for slot in 0..d {
            let id = r.word()?;
            let n = r.word()?;
            if prev.is_some_and(|p| p >= id) || n > k {
                return Err(bad("invalid domain"));
            }
            prev = Some(id);
            let mut last = None;
            for _ in 0..n {
                let tok = r.word()?;
                if tok >= v || last.is_some_and(|p| p >= tok) {
                    return Err(bad("invalid shortlist"));
                }
                last = Some(tok);
                if slot == 0 {
                    tokens.push(tok)
                }
            }
            r.take((k.next_multiple_of(2) - n) * 4)?;
        }
        if r.0.len() != 8 || r.word()? != crc(&body[88..body.len() - 8]) as usize || r.word()? != 0
        {
            return Err(bad("invalid mask footer"));
        }
        Ok(Self { rows, tokens })
    }
}

#[derive(Default)]
pub struct Options {
    pub index: Option<PathBuf>,
    pub profile: Option<PathBuf>,
    pub margin: Option<f32>,
    pub min_layer: Option<usize>,
    pub shortlist_margin: Option<f32>,
}
impl Options {
    pub fn from_env() -> Result<Self> {
        fn number<T: std::str::FromStr>(key: &str) -> Result<Option<T>> {
            std::env::var_os(key)
                .map(|raw| {
                    raw.to_str()
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| bad("invalid numeric option"))
                })
                .transpose()
        }
        Ok(Self {
            index: std::env::var_os("AUGUR_120B_NEURON_INDEX").map(Into::into),
            margin: number("AUGUR_120B_EARLY_EXIT_MARGIN")?,
            profile: std::env::var_os("AUGUR_120B_PROFILE_NEURONS_OUT").map(Into::into),
            min_layer: number("AUGUR_120B_EARLY_EXIT_MIN_LAYER")?,
            shortlist_margin: number("AUGUR_120B_SHORTLIST_MARGIN")?,
        })
    }
}

#[derive(Default)]
pub(super) struct Fast {
    pub(super) index: Option<Index>,
    pub(super) exit: Option<(usize, f32)>,
    pub(super) threshold: f32,
    profile: Option<(PathBuf, Mutex<Vec<Vec<f32>>>)>,
    pub(super) skipped: AtomicU64,
    pub(super) hits: AtomicU64,
    pub(super) fallbacks: AtomicU64,
    pub(super) exits: AtomicU64,
    hints: AtomicU64,
}
impl Fast {
    pub(super) fn project(
        &self,
        head: &[u8],
        x: &[f32],
        threads: usize,
        early: Option<f32>,
    ) -> Result<(Vec<f32>, usize, bool)> {
        let vocab = head.len() / (4 * x.len());
        let width = x.len();
        let ids = self
            .index
            .as_ref()
            .map_or(&[][..], |index| index.tokens.as_slice());
        let mut bytes = 0;
        if !ids.is_empty() {
            let mut candidates = Vec::with_capacity(ids.len());
            for &id in ids {
                let offset = id * width * 4;
                candidates.push(super::dot_f32_bytes(&head[offset..offset + width * 4], x)?);
            }
            bytes = candidates.len() * width * 4;
            if confident(&candidates, self.threshold) && candidates.iter().any(|&v| v > f32::MIN) {
                let exit = early.is_some_and(|t| confident(&candidates, t));
                // Keep the existing finite-only greedy and sampling contracts.
                let mut logits = vec![f32::MIN; vocab];
                for (&id, value) in ids.iter().zip(candidates) {
                    logits[id] = value;
                }
                self.hits.fetch_add(1, Relaxed);
                return Ok((logits, bytes, exit));
            }
            self.fallbacks.fetch_add(1, Relaxed);
        }
        // The baseline Q8 head is itself approximate. A confidence miss must
        // evaluate every original F32 row, even on the VNNI path.
        let logits = super::matvec_f32_parallel(head, vocab, width, x, threads)?;
        let exit = early.is_some_and(|t| confident(&logits, t));
        if early.is_none() && logits.iter().any(|x| !x.is_finite()) {
            return Err(InferError::policy("nonfinite_logit", "invalid dense head"));
        }
        Ok((logits, bytes + head.len(), exit))
    }

    pub(super) fn new(o: Options, c: &GptOssConfig, dir: &Path, binding: &str) -> Result<Self> {
        let threshold = o.shortlist_margin.unwrap_or(2.0);
        let depth = o.min_layer.unwrap_or((c.num_hidden_layers * 3 / 4).max(1));
        if [threshold, o.margin.unwrap_or(0.)]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
            || depth == 0
            || depth > c.num_hidden_layers
        {
            return Err(bad("invalid finite margin or layer depth"));
        }
        let index = o
            .index
            .as_deref()
            .map(|p| Index::load(p, c, binding))
            .transpose()?;
        let profile = if let Some(path) = o.profile {
            if c.num_hidden_layers
                .checked_mul(c.intermediate_size)
                .is_none_or(|n| n > CAP / 4)
            {
                return Err(bad("profile allocation exceeds cap"));
            }
            profile_gate()?;
            if index.is_some() || o.margin.is_some() {
                return Err(bad("profile requires dense full-depth computation"));
            }
            if path.as_os_str().is_empty() {
                return Err(bad("empty profile path"));
            }
            let path = security::resolve_nofollow_path(&path)?;
            let root = fs::canonicalize(dir).map_err(io)?;
            if path.starts_with(root) {
                return Err(bad("profile cannot replace bundle files"));
            }
            let _ = parent_dir(&path)?;
            if security::path_exists_nofollow(&path)? {
                Index::load(&path, c, binding)?;
            }
            Some((
                path,
                Mutex::new(vec![vec![0.; c.intermediate_size]; c.num_hidden_layers]),
            ))
        } else {
            None
        };
        Ok(Self {
            index,
            profile,
            threshold,
            exit: o.margin.map(|m| (depth, m)),
            ..Self::default()
        })
    }
    pub(super) fn sparse(&self, l: usize, n: usize) -> Option<&[usize]> {
        let rows = self.index.as_ref()?.rows.get(l)?;
        (!rows.is_empty() && rows.len() < n).then_some(rows)
    }
    pub(super) fn local(&self, l: usize, n: usize) -> bool {
        self.profile.is_some() || self.sparse(l, n).is_some()
    }
    pub(super) fn observe(&self, l: usize, x: &[f32]) -> Result<()> {
        if let Some((_, heat)) = &self.profile {
            let mut h = heat.lock().map_err(|_| bad("profile lock poisoned"))?;
            for (peak, value) in h[l].iter_mut().zip(x) {
                if !value.is_finite() {
                    return Err(bad("nonfinite activation"));
                }
                *peak = peak.max(value.abs());
            }
        }
        Ok(())
    }
}
fn profile_gate() -> Result<()> {
    if std::env::var_os("AUG_READONLY_GATE").as_deref() != Some(std::ffi::OsStr::new("0")) {
        return Err(InferError::readonly_gated(
            "profile requires AUG_READONLY_GATE=0",
        ));
    }
    Ok(())
}
fn parent_dir(path: &Path) -> Result<File> {
    let parent = security::validate_dir_nofollow(
        path.parent()
            .ok_or_else(|| bad("invalid profile location"))?,
    )?;
    OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | 0o200000)
        .open(parent)
        .map_err(io)
}

impl GptOssEngine {
    pub(super) fn export_profile(&self) -> Result<()> {
        let Some((path, heat)) = &self.fast.profile else {
            return Ok(());
        };
        profile_gate()?;
        let dir = parent_dir(path)?;
        let heat = heat.lock().map_err(|_| bad("profile lock poisoned"))?;
        let c = &self.config;
        let mut b = MAGIC.to_vec();
        fn put(b: &mut Vec<u8>, n: usize) -> Result<()> {
            if b.len() > CAP - 36 {
                return Err(bad("profile too large"));
            }
            b.extend_from_slice(
                &u32::try_from(n)
                    .map_err(|_| bad("profile dimension"))?
                    .to_le_bytes(),
            );
            Ok(())
        }
        for n in [
            1,
            c.num_hidden_layers,
            c.intermediate_size,
            c.vocab_size,
            0,
            0,
        ] {
            put(&mut b, n)?
        }
        for peaks in heat.iter() {
            let mut rows: Vec<_> = (0..peaks.len()).filter(|&i| peaks[i] > 0.).collect();
            rows.sort_unstable_by(|&a, &b| peaks[b].total_cmp(&peaks[a]).then(a.cmp(&b)));
            rows.truncate(peaks.len().div_ceil(2));
            rows.sort_unstable();
            put(&mut b, rows.len())?;
            for i in rows {
                put(&mut b, i)?
            }
        }
        b.extend_from_slice(&digest(&b));
        security::atomic_write_nofollow(path, &b)?;
        dir.sync_all()
            .map_err(|_| bad("profile renamed but directory sync failed"))
    }
    pub fn neuron_health(&self, obj: &mut BTreeMap<String, JsonValue>) {
        let f = &self.fast;
        obj.insert(
            "neuron_index_loaded".into(),
            JsonValue::Bool(f.index.is_some()),
        );
        for (name, counter) in [
            ("sparse_ffn_rows_skipped", &f.skipped),
            ("shortlist_hits", &f.hits),
            ("shortlist_fallbacks", &f.fallbacks),
            ("early_exit_tokens", &f.exits),
            ("planner_prefetch_hints", &f.hints),
        ] {
            obj.insert(
                name.into(),
                JsonValue::Int(counter.load(Relaxed).min(i64::MAX as u64) as i64),
            );
        }
    }
    pub(crate) fn planner_prefetch(&self, pairs: &[(usize, usize)]) {
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        for &(l, e) in pairs {
            if l >= self.config.num_hidden_layers || e >= self.config.num_local_experts {
                continue;
            }
            let cell = &self.expert_cells[l * self.config.num_local_experts + e];
            if let Ok(file) = OpenOptions::new()
                .read(true)
                .custom_flags(O_NOFOLLOW_FLAG | 0o4000)
                .open(self.dir.join(&cell.rel_path))
            {
                if !file
                    .metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == cell.byte_len as u64 && m.nlink() == 1)
                {
                    continue;
                }
                // SAFETY: Linux WILLNEED is advisory. The descriptor stays open across the call.
                if unsafe { posix_fadvise(file.as_raw_fd(), 0, cell.byte_len as i64, 3) } == 0 {
                    self.fast.hints.fetch_add(1, Relaxed);
                }
            }
        }
    }
}
pub(super) fn confident(scores: &[f32], threshold: f32) -> bool {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in scores {
        if !x.is_finite() {
            return false;
        }
        if x > a {
            b = a;
            a = x;
        } else if x > b {
            b = x
        }
    }
    let margin = a - b;
    margin.is_finite() && margin >= threshold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_only_gap() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!confident(&[9., 1., x], 0.));
            assert!(!confident(&[x, 1., 9.], 0.));
        }
        assert!(!confident(&[f32::MAX, -f32::MAX], 1.));
        assert!(!confident(&[4.], 0.));
        assert!(!confident(&[4., 4.], 0.1));
        assert!(confident(&[3., 5., 4.], 1.));
        assert_eq!(crc(b"123456789"), 0xcbf43926);
    }

    fn config() -> GptOssConfig {
        let v=security::strict_json_parse(r#"{"model_id":"openai/gpt-oss-120b","license":"Apache-2.0","vocab_size":16,"hidden_size":512,"num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"intermediate_size":1024,"num_local_experts":8}"#).unwrap();
        GptOssConfig::from_json(&v).unwrap()
    }

    #[test]
    fn mask_layout_binding_and_duplicate_checks() {
        let mut b = MAGIC.to_vec();
        let push = |b: &mut Vec<u8>, n: u32| b.extend_from_slice(&n.to_le_bytes());
        push(&mut b, 1);
        push(&mut b, 0);
        b.extend_from_slice(&digest(b"manifest"));
        for x in [1, 512, 1024, 16, 1, 1, 3, 16, 0] {
            push(&mut b, x)
        }
        let header = crc(&b);
        push(&mut b, header);
        b.extend_from_slice(&[0; 128]);
        b[88] = 5;
        for _ in 0..2 {
            push(&mut b, 1f32.to_bits());
            push(&mut b, 0);
        }
        b.resize(b.len() + 512 + 1024, 0);
        let trailer = |mut b: Vec<u8>, id: u32| {
            for x in [0, 3, 1, 3, id, 0] {
                push(&mut b, x)
            }
            let body = crc(&b[88..]);
            push(&mut b, body);
            push(&mut b, 0);
            b.extend_from_slice(&digest(&b));
            b
        };
        let binding = sha256_bytes(b"manifest");
        let bytes = trailer(b.clone(), 5);
        let i = Index::parse(&bytes, &config(), &binding).unwrap();
        assert_eq!(i.rows[0], [0, 2]);
        assert_eq!(i.tokens, [1, 3, 5]);
        assert!(Index::parse(&bytes, &config(), "wrong").is_err());
        assert!(Index::parse(&trailer(b, 1), &config(), &binding).is_err());
    }

    #[test]
    fn bad_candidate_runs_full_head_and_never_exits() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let f = Fast {
                index: Some(Index {
                    rows: vec![],
                    tokens: vec![0, 2, 3],
                }),
                threshold: 1.,
                ..Default::default()
            };
            let head: Vec<_> = [9f32, 10., 2., x]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            let (scores, bytes, accepted) = f.project(&head, &[1.], 1, Some(0.)).unwrap();
            assert_eq!(scores[1], 10.);
            assert_eq!(bytes, 28);
            assert!(!accepted);
            assert!(f.project(&head, &[1.], 1, None).is_err());
            assert_eq!(f.hits.load(Relaxed), 0);
            assert_eq!(f.fallbacks.load(Relaxed), 2);
        }
    }

    #[test]
    fn sparse_kernel_reference_and_timing() {
        use crate::model::{gpt_oss_swiglu, matvec_mxfp4_parallel, sparse_mlp};
        use crate::mxfp4::encode_mxfp4_row;
        use std::{hint::black_box, time::Instant};
        let c = config();
        let (h, f) = (c.hidden_size, c.intermediate_size);
        let weights = |n: usize| {
            encode_mxfp4_row(
                &(0..n)
                    .map(|i| (i % 13) as f32 * 0.01 - 0.06)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let a = weights(h).repeat(f);
        let down = weights(f).repeat(h);
        let data = [a.as_slice(), &a, &down].concat();
        let x = vec![0.1; h];
        let rows: Vec<_> = (0..f).step_by(31).collect();
        let dense = |mask: bool| {
            let g = matvec_mxfp4_parallel(&a, f, h, &x, 1).unwrap();
            let u = matvec_mxfp4_parallel(&a, f, h, &x, 1).unwrap();
            let y: Vec<_> = (0..f)
                .map(|i| {
                    if mask && i % 31 != 0 {
                        0.
                    } else {
                        gpt_oss_swiglu(g[i], u[i], c.swiglu_alpha, c.swiglu_limit)
                    }
                })
                .collect();
            matvec_mxfp4_parallel(&down, h, f, &y, 1).unwrap()
        };
        let sparse = || sparse_mlp(&c, &rows, &x, &data).unwrap();
        let expected = dense(true);
        assert!(expected[0].abs() > 1e-8);
        for (u, v) in expected.iter().zip(sparse()) {
            assert!((u - v).abs() < 1e-6);
        }
        let measure = |op: &dyn Fn() -> Vec<f32>| {
            let mut timings = Vec::new();
            for _ in 0..if cfg!(debug_assertions) { 1 } else { 15 } {
                let t = Instant::now();
                black_box(op());
                timings.push(t.elapsed().as_nanos());
            }
            timings.sort_unstable();
            timings[timings.len() / 2]
        };
        let full = measure(&|| dense(false));
        let hot = measure(&sparse);
        println!(
            "MXFP4_SYNTHETIC median_ns dense={full} sparse={hot} rows={}/{f} ratio={:.2}",
            rows.len(),
            full as f64 / hot as f64
        );
        assert!(rows.len() * 25 < f);
        if !cfg!(debug_assertions) {
            assert!(hot < full);
        }
    }
}
