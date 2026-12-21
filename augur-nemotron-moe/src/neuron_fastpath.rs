// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! AUGNIDX1 v1, single-domain bitmasks. An empty mask means use the dense kernel.
use super::{HybridBlockKind, NemotronConfig, Nvfp4Linear};
use crate::nvfp4::{
    fp8_e4m3_to_f32_checked, nvfp4_matvec, nvfp4_row_bytes, E2M1_LUT, NVFP4_BLOCK_BYTES,
};
use crate::security::{
    enforce_readonly_gate, validate_path_nofollow, InferError, Result, O_NOFOLLOW_FLAG,
};
use crate::sha256::sha256_bytes;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    Arc,
};

const MAX_BYTES: usize = 64 << 20;
const HEADER: usize = 88;
const TRAILER: usize = 40;
const MAGIC: &[u8; 8] = b"AUGNIDX1";
pub(crate) const NONBLOCK: i32 = 0o4000;

fn invalid() -> InferError {
    InferError::policy(
        "invalid_neuron_index",
        "invalid or incompatible AUGNIDX1 index",
    )
}
fn ensure(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
fn io_error(_: io::Error) -> InferError {
    InferError::io("neuron_index_io", "neuron index I/O error")
}
fn word(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(buf[at..at + 4].try_into().expect("checked section size"))
}
fn put(buf: &mut [u8], at: usize, x: u32) {
    buf[at..at + 4].copy_from_slice(&x.to_le_bytes());
}
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

#[derive(Clone, Copy)]
struct Dims {
    layers: usize,
    hidden: usize,
    ffn: usize,
    vocab: usize,
    model: [u8; 32],
}
impl Dims {
    fn new(cfg: &NemotronConfig) -> Result<Self> {
        let d = Self {
            layers: cfg.parse_pattern()?.len(),
            hidden: cfg.hidden_size,
            ffn: cfg.moe_intermediate_size,
            vocab: cfg.vocab_size,
            model: sha256_bytes(cfg.model_name.as_bytes()),
        };
        ensure(
            (1..=512).contains(&d.layers)
                && (1..=65536).contains(&d.hidden)
                && (1..=262144).contains(&d.ffn)
                && (1..=1048576).contains(&d.vocab),
        )?;
        Ok(d)
    }
    fn words(self) -> usize {
        self.ffn.div_ceil(64)
    }
    // Sections are aligned to 8 bytes, including the two quantized predictor
    // planes. This static fast path uses the masks, not predictor estimates.
    fn layout(self, rank: usize, k: usize) -> Result<Layout> {
        ensure((1..=256).contains(&rank) && k <= 65536 && k <= self.vocab)?;
        let mut end = HEADER;
        let mut reserve = |length: usize| -> Result<usize> {
            let start = end;
            end = end
                .checked_add(length)
                .and_then(|v| v.checked_next_multiple_of(8))
                .filter(|&v| v <= MAX_BYTES - TRAILER)
                .ok_or_else(invalid)?;
            Ok(start)
        };
        reserve(self.layers * self.words() * 8)?;
        let scales = [reserve(self.layers * 4)?, reserve(self.layers * 4)?];
        for width in [self.hidden, self.ffn] {
            reserve(
                (self.layers * rank)
                    .checked_mul(width)
                    .ok_or_else(invalid)?,
            )?;
        }
        let shortlist = reserve(8 + k * 4)?;
        Ok(Layout {
            scales,
            shortlist,
            end,
        })
    }
}
struct Layout {
    scales: [usize; 2],
    shortlist: usize,
    end: usize,
}

struct Index {
    rows: Vec<Vec<u32>>,
    tokens: Vec<u32>,
}
impl Index {
    fn parse(data: &[u8], d: Dims) -> Result<Self> {
        ensure((HEADER + TRAILER..=MAX_BYTES).contains(&data.len()))?;
        ensure(
            &data[..8] == MAGIC
                && word(data, 8) == 1
                && word(data, 12) == 0
                && data[16..48] == d.model
                && word(data, 48) as usize == d.layers
                && word(data, 52) as usize == d.hidden
                && word(data, 56) as usize == d.ffn
                && word(data, 60) as usize == d.vocab
                && word(data, 68) == 1
                && word(data, 76) as usize == d.words()
                && word(data, 80) == 0
                && word(data, 84) == crc32(&data[..84]),
        )?;
        let k = word(data, 72) as usize;
        let layout = d.layout(word(data, 64) as usize, k)?;
        let end = layout.end;
        ensure(
            data.len() == end + TRAILER
                && word(data, end + 4) == 0
                && word(data, end) == crc32(&data[HEADER..end])
                && data[end + 8..] == sha256_bytes(&data[..end + 8]),
        )?;
        for scale in layout.scales {
            for layer in 0..d.layers {
                let v = f32::from_bits(word(data, scale + layer * 4));
                ensure(v.is_finite() && v > 0.)?;
            }
        }
        let mut rows = Vec::with_capacity(d.layers);
        let mut count = 0usize;
        for layer in 0..d.layers {
            let start = HEADER + layer * d.words() * 8;
            let mut active = Vec::new();
            for (w, bytes) in data[start..start + d.words() * 8]
                .as_chunks::<8>()
                .0
                .iter()
                .enumerate()
            {
                let mut bits = u64::from_le_bytes(*bytes);
                while bits != 0 {
                    let row = w * 64 + bits.trailing_zeros() as usize;
                    ensure(row < d.ffn)?;
                    count += 1;
                    ensure(count <= MAX_BYTES / 4)?;
                    active.push(row as u32);
                    bits &= bits - 1;
                }
            }
            if active.len() == d.ffn {
                active = Vec::new();
            }
            rows.push(active);
        }
        let n = word(data, layout.shortlist + 4) as usize;
        ensure(n <= k)?;
        let mut tokens = Vec::with_capacity(n);
        for i in 0..n {
            let id = word(data, layout.shortlist + 8 + i * 4);
            ensure((id as usize) < d.vocab && tokens.last().is_none_or(|&prev| prev < id))?;
            tokens.push(id);
        }
        Ok(Self { rows, tokens })
    }
    fn encode(&self, d: Dims) -> Result<Vec<u8>> {
        let k = self.tokens.len();
        let layout = d.layout(1, k)?;
        let mut buf = vec![0; layout.end + TRAILER];
        buf[..8].copy_from_slice(MAGIC);
        put(&mut buf, 8, 1);
        buf[16..48].copy_from_slice(&d.model);
        for (i, n) in [d.layers, d.hidden, d.ffn, d.vocab, 1, 1, k, d.words()]
            .into_iter()
            .enumerate()
        {
            put(&mut buf, 48 + 4 * i, n as u32);
        }
        let hdr = crc32(&buf[..84]);
        put(&mut buf, 84, hdr);
        ensure(self.rows.len() == d.layers)?;
        for (l, rows) in self.rows.iter().enumerate() {
            for off in layout.scales {
                put(&mut buf, off + l * 4, 1f32.to_bits());
            }
            for &id in rows {
                let row = id as usize;
                ensure(row < d.ffn)?;
                let byte = &mut buf[HEADER + l * d.words() * 8 + row / 8];
                ensure(*byte & (1 << (row % 8)) == 0)?;
                *byte |= 1 << (row % 8);
            }
        }
        put(&mut buf, layout.shortlist + 4, k as u32);
        for (i, &id) in self.tokens.iter().enumerate() {
            ensure((id as usize) < d.vocab && (i == 0 || id > self.tokens[i - 1]))?;
            put(&mut buf, layout.shortlist + 8 + i * 4, id);
        }
        let crc = crc32(&buf[HEADER..layout.end]);
        put(&mut buf, layout.end, crc);
        let hash = sha256_bytes(&buf[..layout.end + 8]);
        buf[layout.end + 8..].copy_from_slice(&hash);
        Ok(buf)
    }
    fn load(path: &Path, d: Dims) -> Result<Self> {
        validate_path_nofollow(path)?;
        let uid = fs::read_to_string("/proc/self/status")
            .map_err(io_error)?
            .lines()
            .find_map(|s| s.strip_prefix("Uid:"))
            .and_then(|s| s.split_ascii_whitespace().nth(1)?.parse::<u32>().ok())
            .ok_or_else(invalid)?;
        let first = fs::symlink_metadata(path).map_err(io_error)?;
        ensure(
            first.is_file()
                && first.nlink() == 1
                && first.uid() == uid
                && first.len() <= MAX_BYTES as u64,
        )?;
        let check = |m: fs::Metadata| {
            ensure(
                m.is_file()
                    && m.nlink() == 1
                    && m.uid() == uid
                    && m.dev() == first.dev()
                    && m.ino() == first.ino()
                    && m.len() == first.len()
                    && m.mtime() == first.mtime()
                    && m.mtime_nsec() == first.mtime_nsec()
                    && m.ctime() == first.ctime()
                    && m.ctime_nsec() == first.ctime_nsec(),
            )
        };
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG | NONBLOCK)
            .open(path)
            .map_err(io_error)?;
        check(file.metadata().map_err(io_error)?)?;
        let mut buf = Vec::with_capacity(first.len() as usize);
        (&file)
            .take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut buf)
            .map_err(io_error)?;
        ensure(buf.len() as u64 == first.len())?;
        let index = Self::parse(&buf, d)?;
        check(file.metadata().map_err(io_error)?)?;
        check(fs::symlink_metadata(path).map_err(io_error)?)?;
        Ok(index)
    }
}

// The serving CLI passes only its parsed flags. Library entry points use the
// same environment defaults and validate them before publishing a listener.
#[derive(Default)]
pub struct Options {
    index: Option<PathBuf>,
    profile: Option<PathBuf>,
    shortlist: Option<f32>,
    early: Option<f32>,
    minimum: Option<usize>,
}
impl Options {
    pub fn from_flags(flags: &BTreeMap<String, String>) -> Result<Self> {
        let get = |key: &str| -> Result<Option<String>> {
            let flag = format!("--{key}");
            let env = format!(
                "AUGUR_NEMOTRON_{}",
                key.to_ascii_uppercase().replace('-', "_")
            );
            let raw = flags
                .get(&flag)
                .cloned()
                .map(Into::into)
                .or_else(|| std::env::var_os(env));
            raw.map(|s| {
                s.into_string()
                    .ok()
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| InferError::usage("empty or invalid neuron setting"))
            })
            .transpose()
        };
        let margin = |key: &str| {
            get(key)?
                .map(|s| {
                    s.parse::<f32>()
                        .ok()
                        .filter(|x| x.is_finite() && *x >= 0.0)
                        .ok_or_else(|| InferError::usage("expected a finite nonnegative margin"))
                })
                .transpose()
        };
        let minimum = get("early-exit-min-layer")?
            .map(|s| {
                s.parse::<usize>()
                    .ok()
                    .filter(|v| *v > 0 && s.bytes().all(|b| b.is_ascii_digit()))
                    .ok_or_else(|| InferError::usage("invalid minimum layer"))
            })
            .transpose()?;
        Ok(Self {
            index: get("neuron-index")?.map(Into::into),
            profile: get("profile-neurons-out")?.map(Into::into),
            early: margin("early-exit-margin")?,
            shortlist: margin("shortlist-margin")?,
            minimum,
        })
    }
}

#[derive(Default)]
pub(crate) struct Metrics {
    pub loaded: bool,
    pub skipped: AtomicU64,
    pub hits: AtomicU64,
    pub fallbacks: AtomicU64,
    pub exits: AtomicU64,
    pub hints: AtomicU64,
}

struct Profile {
    output: PathBuf,
    dims: Dims,
    scores: Vec<Vec<f64>>,
    published: Option<(u64, u64)>,
}

impl Profile {
    fn new(output: PathBuf, pack: &Path, dims: Dims) -> Result<Self> {
        enforce_readonly_gate()?;
        validate_path_nofollow(&output)?;
        let output = crate::security::resolve_abs_path(&output)?;
        let parent = output
            .parent()
            .ok_or_else(invalid)?
            .canonicalize()
            .map_err(io_error)?;
        ensure(!parent.starts_with(pack.canonicalize().map_err(io_error)?))?;
        ensure(
            matches!(fs::symlink_metadata(&output),Err(e) if e.kind()==io::ErrorKind::NotFound),
        )?;
        dims.layout(1, 0)?;
        ensure(dims.layers * dims.ffn <= MAX_BYTES / 8)?;
        Ok(Self {
            output,
            dims,
            scores: vec![Vec::new(); dims.layers],
            published: None,
        })
    }
    fn observe(&mut self, layer: usize, ids: Option<&[u32]>, act: &[f32]) {
        let scores = &mut self.scores[layer];
        if scores.is_empty() {
            scores.resize(self.dims.ffn, 0.);
        }
        for (i, &v) in act.iter().enumerate() {
            let row = ids.map_or(i, |r| r[i] as usize);
            scores[row] += f64::from(v.abs());
        }
    }
    fn snapshot(&self) -> Index {
        let rows = self
            .scores
            .iter()
            .map(|scores| {
                let mut rows: Vec<u32> = (0..scores.len() as u32)
                    .filter(|&i| scores[i as usize] > 0.)
                    .collect();
                rows.sort_unstable_by(|&a, &b| {
                    scores[b as usize]
                        .total_cmp(&scores[a as usize])
                        .then(a.cmp(&b))
                });
                rows.truncate(self.dims.ffn.div_ceil(4));
                rows.sort_unstable();
                rows
            })
            .collect();
        Index {
            rows,
            tokens: Vec::new(),
        }
    }
    fn save(&mut self) -> Result<()> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        enforce_readonly_gate()?;
        validate_path_nofollow(&self.output)?;
        let data = self.snapshot().encode(self.dims)?;
        let parent = self.output.parent().ok_or_else(invalid)?;
        let dir = File::open(parent).map_err(io_error)?;
        let tmp = parent.join(format!(
            ".nidx.{}.{}",
            std::process::id(),
            SEQ.fetch_add(1, Relaxed)
        ));
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&tmp)
            .map_err(io_error)?;
        let result = (|| -> Result<()> {
            f.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(io_error)?;
            f.write_all(&data).map_err(io_error)?;
            f.sync_all().map_err(io_error)?;
            let m = f.metadata().map_err(io_error)?;
            let id = (m.dev(), m.ino());
            let check = |p: &Path, want| -> Result<()> {
                let current = fs::symlink_metadata(p).map_err(io_error)?;
                ensure(
                    current.is_file()
                        && current.nlink() == 1
                        && (current.dev(), current.ino()) == want
                        && current.mode() & 0o7777 == 0o600,
                )
            };
            check(&tmp, id)?;
            if let Some(old) = self.published {
                check(&self.output, old)?;
                fs::rename(&tmp, &self.output).map_err(io_error)?;
            } else {
                // First publication must never replace a file created since startup.
                use std::os::unix::ffi::OsStrExt;
                unsafe extern "C" {
                    fn renameat2(
                        a: i32,
                        b: *const std::ffi::c_char,
                        c: i32,
                        d: *const std::ffi::c_char,
                        flags: u32,
                    ) -> i32;
                }
                let name = |p: &Path| {
                    std::ffi::CString::new(p.as_os_str().as_bytes()).map_err(|_| invalid())
                };
                let (from, to) = (name(&tmp)?, name(&self.output)?);
                // SAFETY: both C strings outlive the syscall. AT_FDCWD, RENAME_NOREPLACE.
                if unsafe { renameat2(-100, from.as_ptr(), -100, to.as_ptr(), 1) } != 0 {
                    return Err(io_error(io::Error::last_os_error()));
                }
            }
            check(&self.output, id)?;
            dir.sync_all().map_err(io_error)?;
            self.published = Some(id);
            Ok(())
        })();
        if result.is_err() {
            if let (Ok(a), Ok(b)) = (f.metadata(), fs::symlink_metadata(&tmp)) {
                if (a.dev(), a.ino()) == (b.dev(), b.ino()) {
                    let _ = fs::remove_file(tmp);
                }
            }
        }
        result
    }
}

pub(crate) struct Runtime {
    index: Option<Index>,
    profile: Option<Profile>,
    margin: f32,
    exit: Option<(usize, f32)>,
    pub off: bool,
    pub metrics: Arc<Metrics>,
}

impl Runtime {
    pub fn configure(cfg: &NemotronConfig, pack: &Path, opts: Options) -> Result<Option<Self>> {
        if opts.shortlist.is_some() && opts.index.is_none()
            || opts.minimum.is_some() && opts.early.is_none()
        {
            return Err(InferError::usage("orphan margin or minimum layer"));
        }
        if opts.index.is_none() && opts.profile.is_none() && opts.early.is_none() {
            return Ok(None);
        }
        let d = Dims::new(cfg)?;
        let index = opts.index.map(|path| Index::load(&path, d)).transpose()?;
        let profile = opts
            .profile
            .map(|path| Profile::new(path, pack, d))
            .transpose()?;
        let minimum = opts.minimum.unwrap_or(d.layers.div_ceil(2));
        if minimum > d.layers {
            return Err(InferError::usage("minimum layer exceeds model depth"));
        }
        // Never skip an SSM transition or a KV insertion. A model without a
        // stateless suffix always takes the ordinary full-depth path.
        let last = cfg
            .parse_pattern()?
            .iter()
            .rposition(|b| *b != HybridBlockKind::Moe)
            .map_or(0, |i| i + 1);
        let exit = opts
            .early
            .map(|threshold| (minimum.max(last), threshold))
            .filter(|(at, _)| *at < d.layers);
        let metrics = Arc::new(Metrics {
            loaded: index.is_some(),
            ..Metrics::default()
        });
        Ok(Some(Self {
            index,
            profile,
            margin: opts.shortlist.unwrap_or(1.0),
            exit,
            off: false,
            metrics,
        }))
    }
    pub fn profiling(&self) -> bool {
        self.profile.is_some()
    }
    pub fn finish(&mut self) -> Result<()> {
        if let Some(p) = &mut self.profile {
            p.save()?;
        }
        Ok(())
    }
    pub fn exit_margin(&self, completed: usize) -> Option<f32> {
        self.exit
            .filter(|&(at, _)| !self.off && at == completed)
            .map(|(_, m)| m)
    }
    pub fn project(&self, head: &Nvfp4Linear, x: &[f32], threads: usize) -> Result<Vec<f32>> {
        let Some(ids) = self
            .index
            .as_ref()
            .map(|i| i.tokens.as_slice())
            .filter(|ids| !ids.is_empty())
        else {
            return head.forward(x, threads);
        };
        let scores = selected(&head.packed, head.cols, x, head.scale, threads, ids);
        self.short_or_full(ids, scores, head.rows, || head.forward(x, threads))
    }
    fn short_or_full(
        &self,
        ids: &[u32],
        scores: Result<Vec<f32>>,
        vocab: usize,
        dense: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        if let Ok(scores) = scores {
            if scores.len() == ids.len() && confident(&scores, self.margin) {
                let mut logits = vec![f32::MIN; vocab];
                for (&id, v) in ids.iter().zip(scores) {
                    logits[id as usize] = v;
                }
                self.metrics.hits.fetch_add(1, Relaxed);
                return Ok(logits);
            }
        }
        self.metrics.fallbacks.fetch_add(1, Relaxed);
        dense()
    }
    pub fn active(&self, layer: usize) -> Option<&[u32]> {
        let ids = self.index.as_ref()?.rows[layer].as_slice();
        (!ids.is_empty()).then_some(ids)
    }
    pub fn observe(&mut self, layer: usize, act: &[f32]) {
        if let Some(p) = &mut self.profile {
            p.observe(layer, None, act);
        }
    }
    pub(super) fn sparse(
        &mut self,
        layer: usize,
        weights: Expert<'_>,
        x: &[f32],
        threads: usize,
    ) -> Result<Vec<f32>> {
        let ids = &self.index.as_ref().ok_or_else(invalid)?.rows[layer];
        let (out, act) = weights.sparse(x, threads, ids)?;
        if let Some(p) = &mut self.profile {
            p.observe(layer, Some(ids), &act);
        }
        self.metrics
            .skipped
            .fetch_add((weights.inter - ids.len()) as u64, Relaxed);
        Ok(out)
    }
}

pub(super) fn confident(scores: &[f32], minimum: f32) -> bool {
    let (mut best, mut next) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in scores {
        if !v.is_finite() {
            return false;
        }
        if v > best {
            next = best;
            best = v;
        } else if v > next {
            next = v;
        }
    }
    let gap = best - next;
    gap.is_finite() && gap > 0. && gap >= minimum
}

fn selected(
    packed: &[u8],
    cols: usize,
    x: &[f32],
    scale: f32,
    threads: usize,
    ids: &[u32],
) -> Result<Vec<f32>> {
    let stride = nvfp4_row_bytes(cols)?;
    let len = stride
        .checked_mul(ids.len())
        .filter(|&n| n <= packed.len())
        .ok_or_else(invalid)?;
    let mut selected = Vec::with_capacity(len);
    for &id in ids {
        let start = (id as usize).checked_mul(stride).ok_or_else(invalid)?;
        selected.extend_from_slice(
            packed
                .get(start..)
                .and_then(|b| b.get(..stride))
                .ok_or_else(invalid)?,
        );
    }
    nvfp4_matvec(&selected, ids.len(), cols, x, scale, threads)
}

pub(super) struct Expert<'a> {
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub up_scale: f32,
    pub down_scale: f32,
    pub inter: usize,
}
impl Expert<'_> {
    fn sparse(&self, x: &[f32], threads: usize, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut act = selected(self.up, x.len(), x, self.up_scale, threads, ids)?;
        for v in &mut act {
            *v = super::silu(*v);
        }
        // Read only the down-projection nibbles paired with active up rows.
        // Each 16-column group shares an E4M3 scale.
        let stride = nvfp4_row_bytes(self.inter)?;
        // Decode each possible scale once, independent of weight contents.
        static SCALES: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
            std::array::from_fn(|b| fp8_e4m3_to_f32_checked(b as u8).unwrap_or(f32::NAN))
        });
        let scales = &*SCALES;
        let mut out = Vec::with_capacity(x.len());
        for row in self.down.chunks_exact(stride) {
            let mut acc = 0f64;
            for (&id, &a) in ids.iter().zip(&act) {
                let col = id as usize;
                let start = col / 16 * NVFP4_BLOCK_BYTES;
                let pair = row[start + col % 16 / 2];
                let nibble = (pair >> (4 * (col % 2))) & 15;
                let scale = scales[row[start + 8] as usize];
                acc += f64::from(a) * f64::from(E2M1_LUT[nibble as usize]) * f64::from(scale);
            }
            let v = (acc * f64::from(self.down_scale)) as f32;
            ensure(v.is_finite())?;
            out.push(v);
        }
        Ok((out, act))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{compute_mamba_state_digest, BlockWeights, MoeWeights, NemotronModel};

    #[test]
    fn confidence_and_fallback_require_every_finite_score_and_finite_gap() {
        let run = Runtime::configure(
            &NemotronConfig::tiny_synthetic(),
            Path::new("."),
            Options {
                early: Some(0.),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        let dense = vec![1., 2., 3., 5.];
        let bad = [
            Ok(vec![3., 1., f32::NAN]),
            Ok(vec![f32::INFINITY, 1., 2.]),
            Ok(vec![3., 1., f32::NEG_INFINITY]),
            Ok(vec![f32::MAX, -f32::MAX, -f32::MAX]),
            Ok(vec![1., 1., 0.]),
            Ok(vec![2., 1.5, 0.]),
            Err(invalid()),
        ];
        let count = bad.len();
        for scores in bad {
            assert_eq!(
                run.short_or_full(&[0, 1, 3], scores, 4, || Ok(dense.clone()))
                    .unwrap(),
                dense
            );
        }
        let got = run
            .short_or_full(&[0, 1, 3], Ok(vec![4., 3., 2.]), 4, || {
                panic!("unexpected full head")
            })
            .unwrap();
        assert_eq!(got, [4., 3., f32::MIN, 2.]);
        assert_eq!(run.metrics.hits.load(Relaxed), 1);
        assert_eq!(run.metrics.fallbacks.load(Relaxed), count as u64);
        assert!(!confident(&[1.], 0.));
        assert!(!confident(&[1., 1.], 0.));
    }

    #[test]
    fn format_and_shortlist_projection() {
        let cfg = NemotronConfig::tiny_synthetic();
        let d = Dims::new(&cfg).unwrap();
        let full = Index {
            rows: vec![(0..d.ffn as u32).collect(); d.layers],
            tokens: vec![0, 2],
        };
        let data = full.encode(d).unwrap();
        let decoded = Index::parse(&data, d).unwrap();
        assert!(decoded.rows.iter().all(Vec::is_empty));
        let mut run = Runtime::configure(
            &cfg,
            Path::new("."),
            Options {
                early: Some(0.),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        run.index = Some(decoded);
        let mut w = vec![0.; 4 * 16];
        w[..16].fill(1.);
        w[16..32].fill(2.);
        let head = Nvfp4Linear::from_f32(&w, 4, 16).unwrap();
        let x = [1.; 16];
        let all = head.forward(&x, 1).unwrap();
        let top = run.project(&head, &x, 1).unwrap();
        assert_eq!(top, [all[0], f32::MIN, all[2], f32::MIN]);
        assert_eq!(run.project(&head, &[0.; 16], 1).unwrap(), vec![0.; 4]);
        assert_eq!(
            (
                run.metrics.hits.load(Relaxed),
                run.metrics.fallbacks.load(Relaxed)
            ),
            (1, 1)
        );
        for n in 0..data.len() {
            assert!(Index::parse(&data[..n], d).is_err());
        }
        for pos in [0, 8, 16, 48, 52, 56, 60, 64, 84, 88, data.len() - 1] {
            let mut bad = data.clone();
            bad[pos] ^= 1;
            assert!(Index::parse(&bad, d).is_err());
        }
        let layout = d.layout(1, 2).unwrap();
        for (off, value) in [
            (layout.shortlist + 12, 0),
            (layout.shortlist + 12, d.vocab as u32),
            (layout.scales[0], f32::NAN.to_bits()),
            (layout.scales[1], 0),
            (48, 1),
            (64, u32::MAX),
            (72, u32::MAX),
        ] {
            let mut bad = data.clone();
            put(&mut bad, off, value);
            let hdr = crc32(&bad[..84]);
            put(&mut bad, 84, hdr);
            let body = crc32(&bad[HEADER..layout.end]);
            put(&mut bad, layout.end, body);
            let hash = sha256_bytes(&bad[..layout.end + 8]);
            bad[layout.end + 8..].copy_from_slice(&hash);
            assert!(Index::parse(&bad, d).is_err());
        }
    }

    #[test]
    fn early_exit_keeps_every_recurrent_transition_and_kv_insertion() {
        let mut base = NemotronModel::build_test_fixture_model("synthetic").unwrap();
        let mut candidate = NemotronModel::build_test_fixture_model("synthetic").unwrap();
        // An unavailable expert would make executing the trailing block fail.
        candidate.cfg.hybrid_override_pattern.push('E');
        candidate.block_kinds.push(HybridBlockKind::Moe);
        candidate
            .norm_weights
            .push(vec![1.; candidate.cfg.hidden_size]);
        candidate.blocks.push(BlockWeights::Moe(MoeWeights {
            router: vec![],
            shared_up: candidate.lm_head.clone(),
            shared_down: candidate.lm_head.clone(),
            latent_down: None,
            latent_up: None,
            routed_scaling_factor: 1.,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            e_score_correction_bias: None,
            expert_rel_paths: vec![],
        }));
        let mut run = Runtime::configure(
            &candidate.cfg,
            Path::new("."),
            Options {
                early: Some(0.),
                minimum: Some(1),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(run.exit_margin(1), None);
        let (mut a, mut b) = (base.new_state(), candidate.new_state());
        for id in [1, 2, 3, 4] {
            let expected = base.request_step(id, &mut a, 1, true, &|| Ok(())).unwrap();
            let got = candidate
                .planned_step(id, &mut b, 1, true, &|| Ok(()), &mut run)
                .unwrap();
            assert_eq!(expected, got);
            assert_eq!(a.pos, b.pos);
            assert_eq!(
                compute_mamba_state_digest(a.mamba_states[0].as_ref().unwrap()),
                compute_mamba_state_digest(b.mamba_states[0].as_ref().unwrap())
            );
            let (ak, bk) = (
                a.kv_caches[1].as_ref().unwrap(),
                b.kv_caches[1].as_ref().unwrap(),
            );
            assert_eq!(ak.k_cache, bk.k_cache);
            assert_eq!(ak.v_cache, bk.v_cache);
        }
        assert_eq!(run.metrics.exits.load(Relaxed), 4);
        run.off = true;
        assert_eq!(run.exit_margin(2), None);
        let safe = Runtime::configure(
            &base.cfg,
            Path::new("."),
            Options {
                early: Some(0.),
                minimum: Some(1),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        assert!(safe.exit.is_none());
    }

    #[test]
    fn sparse_kernel_matches_masked_dense_and_skips_rows() {
        let (cols, inter) = (512, 1024);
        let values: Vec<_> = (0..cols * inter)
            .map(|i| ((i * 37 % 113) as f32 - 56.) / 128.)
            .collect();
        let up = Nvfp4Linear::from_f32(&values, inter, cols).unwrap();
        let down = Nvfp4Linear::from_f32(&values, cols, inter).unwrap();
        let expert = Expert {
            up: &up.packed,
            down: &down.packed,
            up_scale: up.scale,
            down_scale: down.scale,
            inter,
        };
        let ids: Vec<u32> = (0..16).map(|i| i * 64 + i).collect();
        let x = &values[..cols];
        let dense = |mask: bool| {
            let mut h = up.forward(x, 1).unwrap();
            for (i, v) in h.iter_mut().enumerate() {
                *v = if mask && !ids.contains(&(i as u32)) {
                    0.
                } else {
                    super::super::silu(*v)
                };
            }
            down.forward(&h, 1).unwrap()
        };
        let sparse = || expert.sparse(x, 1, &ids).unwrap();
        let (y, act) = sparse();
        assert_eq!(act.len(), ids.len());
        for (a, b) in y.iter().zip(dense(true)) {
            assert!((a - b).abs() < 0.0001 * (1. + b.abs()), "{a} {b}");
        }
        if !cfg!(debug_assertions) {
            fn best(f: impl Fn() -> Vec<f32>) -> u128 {
                (0..3)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        for _ in 0..30 {
                            std::hint::black_box(f());
                        }
                        start.elapsed().as_nanos() / 30
                    })
                    .min()
                    .unwrap()
            }
            let d = best(|| dense(false));
            let s = best(|| sparse().0);
            eprintln!("synthetic latent=512 rows=1024 active=16 dense_ns={d} sparse_ns={s}");
            assert!(s < d);
        }
    }

    #[test]
    fn latent_experts_full_bit_parity_and_sparse_top_k_accounting() {
        use crate::mmap::ExpertMmapRegistry;
        let cfg = NemotronConfig::tiny_synthetic();
        let d = Dims::new(&cfg).unwrap();
        let dir = std::env::temp_dir().join(format!("latent-index-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let lin = |r, c| {
            Nvfp4Linear::from_f32(
                &(0..r * c)
                    .map(|i| (i % 13) as f32 / 32. - 0.2)
                    .collect::<Vec<_>>(),
                r,
                c,
            )
            .unwrap()
        };
        let up = lin(d.ffn, 16);
        let down = lin(16, d.ffn);
        let mut bytes = up.scale.to_le_bytes().to_vec();
        bytes.extend(down.scale.to_le_bytes());
        bytes.extend(up.packed);
        bytes.extend(down.packed);
        let paths: Vec<_> = (0..cfg.num_experts).map(|i| format!("e{i}.bin")).collect();
        let mut sums = String::new();
        for p in &paths {
            fs::write(dir.join(p), &bytes).unwrap();
            sums.push_str(&format!("{}  {p}\n", crate::sha256::sha256_hex(&bytes)));
        }
        fs::write(dir.join("SHA256SUMS"), sums).unwrap();
        let mut reg = ExpertMmapRegistry::open(&dir).unwrap();
        let w = MoeWeights {
            router: vec![0.1; cfg.num_experts * d.hidden],
            shared_up: lin(d.ffn, d.hidden),
            shared_down: lin(d.hidden, d.ffn),
            latent_down: Some(lin(16, d.hidden)),
            latent_up: Some(lin(d.hidden, 16)),
            routed_scaling_factor: 1.,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            e_score_correction_bias: None,
            expert_rel_paths: paths,
        };
        let x = vec![0.25; d.hidden];
        let reference =
            NemotronModel::forward_moe_block(&cfg, &w, &x, Some(&mut reg), 1, false).unwrap();
        let mut run = Runtime::configure(
            &cfg,
            &dir,
            Options {
                early: Some(0.),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        let mut index = Index {
            rows: vec![vec![], vec![], (0..d.ffn as u32).collect()],
            tokens: vec![],
        };
        run.index = Some(Index::parse(&index.encode(d).unwrap(), d).unwrap());
        let full = NemotronModel::moe_inner(&cfg, &w, &x, Some(&mut reg), 1, 2, &mut run).unwrap();
        assert!(reference
            .iter()
            .zip(full)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(run.metrics.skipped.load(Relaxed), 0);
        index.rows[2] = vec![0, 7, 10];
        run.index = Some(index);
        let sparse =
            NemotronModel::moe_inner(&cfg, &w, &x, Some(&mut reg), 1, 2, &mut run).unwrap();
        assert!(sparse.iter().all(|v| v.is_finite()));
        assert_ne!(reference, sparse);
        assert_eq!(
            run.metrics.skipped.load(Relaxed),
            ((d.ffn - 3) * cfg.num_experts_per_tok) as u64
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
