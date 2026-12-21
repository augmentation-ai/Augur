// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Optional, model-shaped AUGNIDX1 index. Rows are shared by the routed experts
//! of one layer. An empty list means no pruning, just like a complete list.
use super::{Gemma4MoeConfig, Gemma4MoeEngine};
use crate::{
    liquid::{self, LiquidLayerSpec, LiquidProjSpec, MlpBuffers},
    security::{self, JsonValue, Sha256},
    InferError, Result,
};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Mutex,
    },
};

const LIMIT: usize = 64 * 1024 * 1024;
fn bad() -> InferError {
    InferError::policy(
        "neuron_index",
        "invalid AUGNIDX1 file, dimensions or permissions",
    )
}
fn io(e: std::io::Error) -> InferError {
    InferError::new("neuron_io", e.to_string())
}
fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
}
fn word(bytes: &mut &[u8]) -> Result<usize> {
    let (n, tail) = bytes.split_at_checked(4).ok_or_else(bad)?;
    *bytes = tail;
    Ok(u32::from_le_bytes(n.try_into().unwrap()) as usize)
}
fn ids(bytes: &mut &[u8], n: usize, bound: usize) -> Result<Vec<usize>> {
    if n > bound || n > bytes.len() / 4 {
        return Err(bad());
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = word(bytes)?;
        if id >= bound || out.last().is_some_and(|&last| last >= id) {
            return Err(bad());
        }
        out.push(id)
    }
    Ok(out)
}

struct Index {
    rows: Vec<Vec<usize>>,
    short: Vec<usize>,
}
impl Index {
    fn load(path: &Path, c: &Gemma4MoeConfig) -> Result<Self> {
        let file = security::open_regular_nofollow(path)?;
        let meta = file.metadata().map_err(io)?;
        if !meta.is_file() || meta.len() > LIMIT as u64 {
            return Err(bad());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            unsafe extern "C" {
                fn geteuid() -> u32;
            }
            // SAFETY: geteuid takes no arguments and returns the effective caller UID.
            if meta.nlink() != 1
                || meta.mode() & 0o022 != 0
                || (meta.mode() & 0o222 != 0 && meta.uid() != unsafe { geteuid() })
            {
                return Err(bad());
            }
        }
        if !cfg!(unix) {
            return Err(bad());
        }
        let mut data = Vec::new();
        file.take(LIMIT as u64 + 1)
            .read_to_end(&mut data)
            .map_err(io)?;
        if data.len() as u64 != meta.len() {
            return Err(bad());
        }
        Self::parse(&data, c)
    }
    fn parse(data: &[u8], c: &Gemma4MoeConfig) -> Result<Self> {
        if !(64..=LIMIT).contains(&data.len()) || !data.starts_with(b"AUGNIDX1") {
            return Err(bad());
        }
        let (payload, hash) = data.split_at(data.len() - 32);
        if digest(payload) != hash {
            return Err(bad());
        }
        let mut bytes = &payload[8..];
        for expected in [
            1,
            c.num_hidden_layers,
            c.moe_intermediate_size,
            c.vocab_size,
        ] {
            if word(&mut bytes)? != expected {
                return Err(bad());
            }
        }
        let flags = word(&mut bytes)?;
        let k = word(&mut bytes)?;
        if flags != usize::from(k != 0) {
            return Err(bad());
        }
        let mut rows = Vec::new();
        for _ in 0..c.num_hidden_layers {
            let n = word(&mut bytes)?;
            let mut mask = ids(&mut bytes, n, c.moe_intermediate_size)?;
            if n == c.moe_intermediate_size {
                mask.clear()
            }
            rows.push(mask);
        }
        let short = ids(&mut bytes, k, c.vocab_size)?;
        if !bytes.is_empty() {
            return Err(bad());
        }
        Ok(Self { rows, short })
    }
}

#[derive(Default)]
pub struct Options {
    pub index: Option<PathBuf>,
    pub margin: f32,
    pub early: Option<f32>,
    pub min_layer: usize,
    pub profile: Option<PathBuf>,
    pub top_k: Option<usize>,
}
struct Profile {
    sums: Mutex<Vec<Vec<f64>>>,
    path: PathBuf,
    k: usize,
}
pub(super) struct State {
    index: Option<Index>,
    margin: f32,
    early: Option<f32>,
    min_layer: usize,
    profile: Option<Profile>,
    skipped: AtomicUsize,
    hits: AtomicUsize,
    fallbacks: AtomicUsize,
    exits: AtomicUsize,
}
impl Gemma4MoeEngine {
    pub fn with_neurons(mut self, opts: Options) -> Result<Self> {
        let c = &self.config;
        if !opts.margin.is_finite()
            || opts.margin < 0.
            || opts.early.is_some_and(|m| !m.is_finite() || m <= 0.)
            || opts.min_layer >= c.num_hidden_layers
            || opts
                .top_k
                .is_some_and(|k| k == 0 || k > c.moe_intermediate_size || opts.profile.is_none())
        {
            return Err(InferError::usage(
                "neuron_options",
                "invalid margin, layer or profile size",
            ));
        }
        if opts.index.is_none() && opts.early.is_none() && opts.profile.is_none() {
            return Ok(self);
        }
        if self.shortlist.is_some()
            || self.snapshot.is_some()
            || self.neurons.is_some()
            || (opts.index.is_some() && opts.profile.is_some())
        {
            return Err(InferError::usage(
                "neuron_options",
                "incompatible packed shortlist, snapshot, index or profiling options",
            ));
        }
        let index = opts
            .index
            .as_deref()
            .map(|p| Index::load(p, c))
            .transpose()?;
        let profile = if let Some(path) = opts.profile {
            security::enforce_readonly_gate()?;
            check_output(&path)?;
            let k = opts.top_k.unwrap_or(c.moe_intermediate_size.div_ceil(4));
            if c.num_hidden_layers.saturating_mul(k + 1) > (LIMIT - 64) / 4 {
                return Err(bad());
            }
            Some(Profile {
                sums: Mutex::new(vec![vec![0.; c.moe_intermediate_size]; c.num_hidden_layers]),
                path,
                k,
            })
        } else {
            None
        };
        self.clear_prefix_kv_cache();
        self.neurons = Some(Box::new(State {
            index,
            margin: opts.margin,
            early: opts.early,
            min_layer: opts.min_layer,
            profile,
            skipped: 0.into(),
            hits: 0.into(),
            fallbacks: 0.into(),
            exits: 0.into(),
        }));
        Ok(self)
    }

    pub fn export_neurons(&self) -> Result<()> {
        let Some(p) = self.neurons.as_ref().and_then(|n| n.profile.as_ref()) else {
            return Ok(());
        };
        security::enforce_readonly_gate()?;
        let mut data = b"AUGNIDX1".to_vec();
        let c = &self.config;
        for n in [
            1,
            c.num_hidden_layers,
            c.moe_intermediate_size,
            c.vocab_size,
            0,
            0,
        ] {
            data.extend((n as u32).to_le_bytes())
        }
        let sums = p.sums.lock().map_err(|_| bad())?;
        for row in sums.iter() {
            let mut hot: Vec<_> = (0..row.len()).collect();
            hot.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            hot.truncate(p.k);
            hot.sort_unstable();
            data.extend((hot.len() as u32).to_le_bytes());
            for i in hot {
                data.extend((i as u32).to_le_bytes())
            }
        }
        data.extend(digest(&data));
        publish(&p.path, &data)
    }

    pub(super) fn neuron_health(&self, obj: &mut std::collections::BTreeMap<String, JsonValue>) {
        let n = self.neurons.as_ref();
        obj.insert(
            "neuron_index_loaded".into(),
            JsonValue::Bool(n.is_some_and(|s| s.index.is_some())),
        );
        for (key, value) in [
            ("sparse_ffn_rows_skipped", n.map(|s| &s.skipped)),
            ("shortlist_hits", n.map(|s| &s.hits)),
            ("shortlist_fallbacks", n.map(|s| &s.fallbacks)),
            ("early_exit_tokens", n.map(|s| &s.exits)),
        ] {
            obj.insert(
                key.into(),
                JsonValue::Int(value.map_or(0, |v| v.load(Relaxed)) as i64),
            );
        }
    }
}
fn check_output(path: &Path) -> Result<PathBuf> {
    let parent = security::validate_dir_nofollow(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    // Never replace a model input or an older calibration.
    if security::path_exists_nofollow(path)? || !cfg!(unix) {
        return Err(bad());
    }
    Ok(parent)
}
fn publish(path: &Path, data: &[u8]) -> Result<()> {
    let parent = check_output(path)?;
    let dir = fs::File::open(&parent).map_err(io)?;
    let temp = parent.join(format!(".neuron-{}.tmp", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    security::apply_open_nofollow(&mut opts);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&temp).map_err(io)?;
    let result = (|| -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(io)?;
        }
        file.write_all(data)
            .and_then(|_| file.sync_all())
            .map_err(io)?;
        #[cfg(target_os = "linux")]
        {
            use std::{ffi::CString, os::unix::ffi::OsStrExt};
            unsafe extern "C" {
                fn renameat2(
                    old: i32,
                    a: *const std::ffi::c_char,
                    new: i32,
                    b: *const std::ffi::c_char,
                    flags: u32,
                ) -> i32;
            }
            let a = CString::new(temp.as_os_str().as_bytes()).map_err(|_| bad())?;
            let b = CString::new(path.as_os_str().as_bytes()).map_err(|_| bad())?;
            // SAFETY: both paths are live C strings. AT_FDCWD and RENAME_NOREPLACE
            // guarantee that an independently created destination remains untouched.
            if unsafe { renameat2(-100, a.as_ptr(), -100, b.as_ptr(), 1) } != 0 {
                return Err(io(std::io::Error::last_os_error()));
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            fs::hard_link(&temp, path).map_err(io)?;
            fs::remove_file(&temp).map_err(io)?;
        }
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(temp);
        return Err(e);
    }
    dir.sync_all()
        .map_err(|e| InferError::new("profile_published_unsynced", e.to_string()))
}

// Evaluate only the requested rows of a verified packed gate/up projection.
// The base is group-padded, while the residual uses unpadded ternary rows.
fn project_rows(
    p: &LiquidProjSpec,
    base: &[u8],
    block: &[u8],
    x: &[f32],
    rows: &[usize],
    out: &mut Vec<f32>,
) -> Result<()> {
    let a = &block[p.lora_a_offset..][..p.lora_a_bytes];
    let mut h = Vec::with_capacity(p.lora_rank);
    for row in a.chunks_exact(p.cols) {
        h.push(liquid::dot_i8_f32(row, x) as f32 * p.lora_a_scale)
    }
    let stride = p.group_size * p.n_groups * p.base_bits as usize / 8;
    let residual = p.cols.div_ceil(4);
    out.clear();
    for &r in rows {
        let packed = &base[p.packed_offset + r * stride..][..stride];
        let mut v = 0.;
        if stride > 0 {
            for g in 0..p.n_groups {
                let i = p.scales_offset + (r * p.n_groups + g) * 4;
                let scale = f32::from_le_bytes(base[i..i + 4].try_into().unwrap());
                let start = g * p.group_size;
                let end = (start + p.group_size).min(p.cols);
                if p.base_bits == 4 {
                    v += scale as f64 * liquid::tile_dot::<1, 4>(packed, &[x], start, end)?[0]
                } else if scale > 0. {
                    v += scale as f64 * liquid::tile_dot::<1, 2>(packed, &[x], start, end)?[0]
                }
            }
        }
        let row = &block[p.tmac_pack_offset + r * residual..][..residual];
        v += liquid::tile_dot::<1, 1>(row, &[x], 0, p.cols)?[0] * p.tmac_row_scales[r] as f64;
        if p.lora_rank > 0 {
            let b = &block[p.lora_b_offset + r * p.lora_rank..][..p.lora_rank];
            v += liquid::dot_i8_f32(b, &h) * p.lora_b_scale as f64;
        }
        out.push(v as f32)
    }
    Ok(())
}

// The down projection and its LoRA A factor gather the very same columns.
fn project_columns(
    p: &LiquidProjSpec,
    base: &[u8],
    block: &[u8],
    x: &[f32],
    cols: &[usize],
    out: &mut Vec<f32>,
) -> Result<()> {
    let mut h = Vec::with_capacity(p.lora_rank);
    for a in block[p.lora_a_offset..][..p.lora_a_bytes].chunks_exact(p.cols) {
        let dot = cols
            .iter()
            .zip(x)
            .map(|(&c, &z)| a[c] as i8 as f64 * z as f64)
            .sum::<f64>();
        h.push(dot as f32 * p.lora_a_scale);
    }
    let stride = p.group_size * p.n_groups * p.base_bits as usize / 8;
    out.clear();
    for r in 0..p.rows {
        let packed = &base[p.packed_offset + r * stride..][..stride];
        let trits = &block[p.tmac_pack_offset + r * p.cols.div_ceil(4)..];
        let mut val = 0.;
        let mut residual = 0.;
        for (&c, &z) in cols.iter().zip(x) {
            let code = (trits[c / 4] >> (2 * (c % 4))) & 3;
            if code == 3 {
                return Err(InferError::new("invalid_quant_code", "invalid residual"));
            }
            residual += (code as f64 - 1.) * z as f64;
            if stride > 0 {
                let i = p.scales_offset + 4 * (r * p.n_groups + c / p.group_size);
                let scale = f32::from_le_bytes(base[i..i + 4].try_into().unwrap());
                if p.base_bits == 4 {
                    val += (((packed[c / 2] >> (4 * (c % 2))) & 15) as f64 - 7.)
                        * scale as f64
                        * z as f64;
                } else if scale > 0. {
                    val += (((packed[c / 4] >> (2 * (c % 4))) & 3) as f64 - 1.5)
                        * scale as f64
                        * z as f64;
                }
            }
        }
        val += residual * p.tmac_row_scales[r] as f64;
        if p.lora_rank > 0 {
            let b = &block[p.lora_b_offset + r * p.lora_rank..][..p.lora_rank];
            val += liquid::dot_i8_f32(b, &h) * p.lora_b_scale as f64;
        }
        out.push(val as f32);
    }
    Ok(())
}
fn margin(values: &[f32]) -> Option<f32> {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in values {
        if !v.is_finite() {
            return None;
        }
        if v > first {
            second = first;
            first = v
        } else if v > second {
            second = v
        }
    }
    let gap = first - second;
    gap.is_finite().then_some(gap)
}
impl State {
    pub(super) fn local(&self, l: usize) -> bool {
        self.profile.is_some() || self.index.as_ref().is_some_and(|i| !i.rows[l].is_empty())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn expert(
        &self,
        engine: &Gemma4MoeEngine,
        l: usize,
        s: &LiquidLayerSpec,
        base: &[u8],
        block: &[u8],
        x: &[f32],
        buf: &mut MlpBuffers,
    ) -> Result<()> {
        let act = engine.config.hidden_activation;
        if let Some(p) = &self.profile {
            buf.run(s, base, block, x, act, &engine.worker_pool)?;
            let mut sums = p.sums.lock().map_err(|_| bad())?;
            for (sum, &v) in sums[l].iter_mut().zip(&buf.gate) {
                if !v.is_finite() {
                    return Err(InferError::new("profile_nonfinite", "invalid activation"));
                }
                *sum += v.abs() as f64;
            }
            return Ok(());
        }
        let rows = &self.index.as_ref().ok_or_else(bad)?.rows[l];
        project_rows(&s.gate_proj, base, block, x, rows, &mut buf.gate)?;
        project_rows(&s.up_proj, base, block, x, rows, &mut buf.up)?;
        for (g, &u) in buf.gate.iter_mut().zip(&buf.up) {
            *g = liquid::activate_scalar(act, *g) * u
        }
        project_columns(&s.down_proj, base, block, &buf.gate, rows, &mut buf.down)?;
        self.skipped
            .fetch_add(s.gate_proj.rows - rows.len(), Relaxed);
        Ok(())
    }
    pub(super) fn exit_threshold(&self) -> Option<(usize, f32)> {
        self.early
            .filter(|_| self.profile.is_none())
            .map(|m| (self.min_layer, m))
    }
    pub(super) fn exit_hit(&self) {
        self.exits.fetch_add(1, Relaxed);
    }
    pub(super) fn has_short(&self) -> bool {
        self.index.as_ref().is_some_and(|i| !i.short.is_empty())
    }
    // An invalid short score must never become valid through softcapping.
    fn accept(&self, values: &[f32]) -> bool {
        if margin(values).is_some_and(|gap| gap >= self.margin) {
            self.hits.fetch_add(1, Relaxed);
            true
        } else {
            self.fallbacks.fetch_add(1, Relaxed);
            false
        }
    }
}

impl Gemma4MoeEngine {
    pub(super) fn neuron_head(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let vocab = self.config.vocab_size;
        let cap = self.config.final_logit_softcapping.filter(|&c| c > 0.);
        let soften = |v: &mut f32| {
            if let Some(c) = cap {
                if v.is_finite() {
                    *v = (*v / c).tanh() * c
                }
            }
        };
        if let Some(n) = self.neurons.as_ref().filter(|n| n.has_short()) {
            if self.safetensors.meta(name)?.shape != [vocab, x.len()] {
                return Err(bad());
            }
            let short = &n.index.as_ref().unwrap().short;
            let mut scores = Vec::with_capacity(short.len());
            let mut row = Vec::new();
            for &id in short {
                self.safetensors.read_row_into(name, id, &mut row)?;
                let mut v = row.iter().zip(x).map(|(&a, &b)| a * b).sum::<f32>();
                soften(&mut v);
                scores.push(v);
            }
            if n.accept(&scores) {
                // Sampling requires finite scores. Excluded rows stay masked after softcap.
                let mut full = vec![f32::MIN; vocab];
                for (&id, v) in short.iter().zip(scores) {
                    full[id] = v
                }
                return Ok(full);
            }
        }
        let mut full = self.safetensors.matvec_checked_f32_with_pool(
            name,
            x,
            vocab,
            Some(&self.worker_pool),
            self.threads,
        )?;
        for v in &mut full {
            soften(v)
        }
        Ok(full)
    }
    pub(super) fn exit_prediction(&self, x: &[f32], threshold: f32) -> Result<Option<Vec<f32>>> {
        let norm = self.read_checked_norm(
            self.safetensors
                .resolve_name(&["model.language_model.norm.weight", "model.norm.weight"])?,
            self.config.hidden_size,
        )?;
        let x = super::rms_norm(x, &norm, self.config.rms_norm_eps)?;
        let name = if self.config.tie_word_embeddings {
            self.safetensors.resolve_name(&[
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])?
        } else {
            "lm_head.weight"
        };
        // Use the entire vocabulary at the depth checkpoint. A shortlist alone
        // cannot establish confidence in the intermediate hidden state.
        let mut values = self.safetensors.matvec_checked_f32_with_pool(
            name,
            &x,
            self.config.vocab_size,
            Some(&self.worker_pool),
            self.threads,
        )?;
        if let Some(cap) = self.config.final_logit_softcapping.filter(|&v| v > 0.) {
            for v in &mut values {
                if !v.is_finite() {
                    return Ok(None);
                }
                *v = (*v / cap).tanh() * cap
            }
        }
        if margin(&values).is_none_or(|gap| gap < threshold) {
            return Ok(None);
        }
        if self.neurons.as_ref().is_some_and(|n| n.has_short()) {
            return self.neuron_head(name, &x).map(Some);
        }
        Ok(Some(values))
    }
}

#[test]
fn confidence_must_be_finite() {
    assert_eq!(margin(&[2., 2.]), Some(0.));
    assert_eq!(margin(&[f32::MAX, f32::MIN]), None);
    assert_eq!(margin(&[1.]), None);
    for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(margin(&[2., 1., v]), None);
    }
}

#[test]
fn masked_projections_match_zeroed_dense_reference() {
    // Exercise odd row width, padded groups, ternary residuals and both adapter factors.
    for bits in [0, 2, 4] {
        let n = 69;
        let rank = 3;
        let stride = 128 * bits / 8;
        let mut base = vec![0x95; n * stride];
        for _ in 0..n * 2 {
            base.extend(0.125f32.to_le_bytes());
        }
        let residual = n * 18;
        let mut block = vec![0x24; residual];
        block.extend((0..n * rank * 2).map(|i| (i % 5) as u8));
        let p = LiquidProjSpec {
            rows: n,
            cols: n,
            group_size: 64,
            base_bits: bits as u8,
            n_groups: 2,
            packed_offset: 0,
            packed_bytes: n * stride,
            scales_offset: n * stride,
            scales_bytes: 8 * n,
            tmac_row_scales: vec![0.03125; n],
            tmac_pack_offset: 0,
            tmac_pack_bytes: residual,
            lora_rank: rank,
            lora_a_scale: 0.25,
            lora_b_scale: 0.125,
            lora_a_offset: residual,
            lora_a_bytes: rank * n,
            lora_b_offset: residual + rank * n,
            lora_b_bytes: rank * n,
        };
        let x: Vec<_> = (0..n).map(|i| (i as f32 - 30.) / 32.).collect();
        let mask = [0, 5, 23, 63, 64, 68];
        let reference = |input: &[f32]| {
            liquid::matvec_proj_from_slices_scalar(&p, &base, &block, input).unwrap()
        };
        let dense = reference(&x);
        let mut rows = Vec::new();
        project_rows(&p, &base, &block, &x, &mask, &mut rows).unwrap();
        assert_eq!(rows, mask.map(|i| dense[i]));
        let mut zeroed = vec![0.; n];
        for (&idx, &v) in mask.iter().zip(&rows) {
            zeroed[idx] = v
        }
        let mut down = Vec::new();
        project_columns(&p, &base, &block, &rows, &mask, &mut down).unwrap();
        assert_eq!(down, reference(&zeroed));
    }
}
