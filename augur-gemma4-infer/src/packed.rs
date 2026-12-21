// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
//! Packed projection tiles and bounded greedy verification.
use super::*;
use crate::neuron_fastpath::{
    top1_top2_margin, top1_top2_margin_allowing_masked, NeuronFastpathState,
};
use crate::{
    safetensors::{bf16_to_f32, f16_to_f32, matvec_rows_slice, DType, TensorMeta},
    security::{enforce_readonly_gate, open_regular_nofollow, Sha256, O_NOFOLLOW_FLAG},
    WorkerPool,
};
use std::{
    fs,
    io::{BufWriter, Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    sync::atomic::{AtomicU64, Ordering},
};
pub const LIMIT: usize = 32 * 1024 * 1024;
const FILE: &str = "dense-e4b-v1.bin";
pub(super) const LANES: usize = 9;
const ROWS: usize = 16;
const WIDTH: usize = 64;
const TILE: usize = 576;
const WIDE: usize = 1088;
pub(super) fn invalid() -> InferError {
    InferError::policy("packed_invalid", "invalid projection, cache, or budget")
}
fn io(_: std::io::Error) -> InferError {
    invalid()
}
struct Matrix {
    rows: usize,
    cols: usize,
    stride: usize,
    data: Vec<u8>,
}
#[derive(Default)]
pub(crate) struct Activation {
    blocks: Vec<Block>,
}
struct Block {
    x: [i8; WIDTH],
    bias: i32,
    scale: f32,
}
impl Activation {
    fn prepare(&mut self, x: &[f32]) -> Result<()> {
        self.blocks.clear();
        for part in x.chunks(WIDTH) {
            self.push_block(part)?;
        }
        Ok(())
    }
    fn push_block(&mut self, part: &[f32]) -> Result<()> {
        let mut max = 0f32;
        for &v in part {
            if !v.is_finite() {
                return Err(invalid());
            }
            max = max.max(v.abs());
        }
        let scale = max / 127.;
        let mut block = Block {
            x: [0; WIDTH],
            bias: 0,
            scale,
        };
        if scale > 0. {
            for (d, &v) in block.x.iter_mut().zip(part) {
                *d = (v / scale).round().clamp(-127., 127.) as i8;
                block.bias -= 8 * i32::from(*d);
            }
        }
        self.blocks.push(block);
        Ok(())
    }
}
pub(super) fn read_number(raw: &[u8], kind: DType, i: usize) -> f32 {
    match kind {
        DType::F32 => f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()),
        DType::F16 => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
        DType::BF16 => bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
    }
}
fn pack_tile(tile: &mut [u8], src: &[u8], m: &TensorMeta, index: usize) -> Result<()> {
    let cols = m.shape[1];
    let groups = cols.div_ceil(WIDTH);
    let col = index % groups * WIDTH;
    let first = index / groups * ROWS;
    let n = (cols - col).min(WIDTH);
    let wide = tile.len() == WIDE;
    let lim = if wide { 127. } else { 7. };
    tile[64..].fill(0);
    for r in 0..ROWS.min(m.shape[0] - first) {
        let mut v = [0f32; WIDTH];
        let mut step = 0f32;
        for (c, dst) in v[..n].iter_mut().enumerate() {
            let w = read_number(src, m.dtype, (first + r) * cols + col + c);
            if !w.is_finite() {
                return Err(invalid());
            }
            step = step.max(w / lim).max(-w / (lim + 1.));
            *dst = w;
        }
        tile[4 * r..4 * r + 4].copy_from_slice(&step.to_le_bytes());
        for (c, &value) in v.iter().enumerate() {
            let q = if step == 0. {
                0
            } else {
                (value / step).round().clamp(-lim - 1., lim) as i32
            };
            if wide {
                tile[64 + 64 * (c / 4) + 4 * r + c % 4] = (q + 128) as u8;
                continue;
            }
            let offset = 64 + 64 * (c / 8) + 4 * r + c % 4;
            tile[offset] |= ((q + 8) as u8) << ((c / 4 % 2) * 4);
        }
    }
    Ok(())
}
fn scalar<const N: usize>(row: &[u8], x: &[Block]) -> [f32; ROWS] {
    let mut y = [0.; ROWS];
    for (tile, block) in row.as_chunks::<N>().0.iter().zip(x) {
        for (r, out) in y.iter_mut().enumerate() {
            let mut sum = if N == WIDE {
                16 * block.bias
            } else {
                block.bias
            };
            for (j, &a) in block.x.iter().enumerate() {
                if N == WIDE {
                    sum += i32::from(tile[64 + (j / 4) * 64 + 4 * r + j % 4]) * i32::from(a);
                    continue;
                }
                let pair = tile[64 + (j / 8) * 64 + 4 * r + j % 4];
                let w = (pair >> ((j / 4 % 2) * 4)) & 15;
                sum += i32::from(a) * i32::from(w);
            }
            *out += (sum as f32 * read_number(tile, DType::F32, r)) * block.scale;
        }
    }
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni<const N: usize>(row: &[u8], x: &[Block]) -> [f32; ROWS] {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi8(15);
    let mut acc = _mm512_setzero_ps();
    assert!(N == TILE || N == WIDE);
    // SAFETY: chunks_exact gives a complete scale vector and 8 or 16 full stripes.
    // Block.x is exactly 64 bytes. All memory operations are unaligned.
    unsafe {
        for (tile, b) in row.as_chunks::<N>().0.iter().zip(x) {
            let mut lanes = _mm512_set1_epi32(if N == WIDE { 16 * b.bias } else { b.bias });
            if N == WIDE {
                for j in 0..16 {
                    let w = _mm512_loadu_si512(tile.as_ptr().add(64 + j * 64).cast());
                    let p = b.x.as_ptr().add(j * 4).cast::<i32>();
                    lanes = _mm512_dpbusd_epi32(lanes, w, _mm512_set1_epi32(p.read_unaligned()));
                }
            } else {
                for j in 0..8 {
                    let w = _mm512_loadu_si512(tile.as_ptr().add(64 + j * 64).cast());
                    let p = b.x.as_ptr().add(j * 8).cast::<i32>();
                    lanes = _mm512_dpbusd_epi32(
                        lanes,
                        _mm512_and_si512(w, mask),
                        _mm512_set1_epi32(p.read_unaligned()),
                    );
                    lanes = _mm512_dpbusd_epi32(
                        lanes,
                        _mm512_and_si512(_mm512_srli_epi16::<4>(w), mask),
                        _mm512_set1_epi32(p.add(1).read_unaligned()),
                    );
                }
            }
            let scaled = _mm512_mul_ps(
                _mm512_cvtepi32_ps(lanes),
                _mm512_loadu_ps(tile.as_ptr().cast()),
            );
            acc = _mm512_add_ps(acc, _mm512_mul_ps(scaled, _mm512_set1_ps(b.scale)));
        }
        let mut y = [0.; ROWS];
        _mm512_storeu_ps(y.as_mut_ptr(), acc);
        y
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2<const N: usize>(row: &[u8], x: &[Block]) -> [f32; ROWS] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(15);
    let mut y = [0.; ROWS];
    assert!(N == TILE || N == WIDE);
    // SAFETY: two 32-byte halves of each stripe, followed by two disjoint
    // eight-float output writes. Pair sums are bounded by 2*128*127 even for the wider codes.
    unsafe {
        for half in 0..2 {
            let mut acc = _mm256_setzero_ps();
            for (tile, b) in row.as_chunks::<N>().0.iter().zip(x) {
                let mut lanes = _mm256_set1_epi32(if N == WIDE { 0 } else { b.bias });
                let base = tile.as_ptr().add(half * 32);
                if N == WIDE {
                    for j in 0..16 {
                        let w = _mm256_xor_si256(
                            _mm256_loadu_si256(base.add(64 + j * 64).cast()),
                            _mm256_set1_epi8(-128),
                        );
                        let a = _mm256_set1_epi32(
                            b.x.as_ptr().add(j * 4).cast::<i32>().read_unaligned(),
                        );
                        let pair = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
                        lanes =
                            _mm256_add_epi32(lanes, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)));
                    }
                } else {
                    for j in 0..8 {
                        let w = _mm256_loadu_si256(base.add(64 + j * 64).cast());
                        let p = b.x.as_ptr().add(j * 8).cast::<i32>();
                        let lo = _mm256_maddubs_epi16(
                            _mm256_and_si256(w, mask),
                            _mm256_set1_epi32(p.read_unaligned()),
                        );
                        let hi = _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask),
                            _mm256_set1_epi32(p.add(1).read_unaligned()),
                        );
                        lanes = _mm256_add_epi32(
                            lanes,
                            _mm256_madd_epi16(_mm256_add_epi16(lo, hi), _mm256_set1_epi16(1)),
                        );
                    }
                }
                let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(lanes), _mm256_loadu_ps(base.cast()));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(scaled, _mm256_set1_ps(b.scale)));
            }
            _mm256_storeu_ps(y.as_mut_ptr().add(8 * half), acc);
        }
    }
    y
}

type Kernel = unsafe fn(&[u8], &[Block]) -> [f32; ROWS];
fn kernel<const N: usize>() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return vnni::<N>;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return avx2::<N>;
        }
    }
    scalar::<N>
}
// Unpack each 64-byte vector once, broadcasting each query into the
// corresponding accumulator. Reduction order matches the scalar kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn batch_vnni(
    raw: &[u8],
    acts: &[Activation],
    which: &[usize],
    out: &mut [[f32; ROWS]; LANES],
) {
    use std::arch::x86_64::*;
    let n = which.len();
    let mask = _mm512_set1_epi8(15);
    let mut acc = [_mm512_setzero_ps(); LANES];
    // SAFETY: every tile contains 64 scale bytes then eight vectors.
    // Each activation block contains 64 bytes. All loads are unaligned.
    unsafe {
        for (c, tile) in raw.as_chunks::<TILE>().0.iter().enumerate() {
            let mut sum = [_mm512_setzero_si512(); LANES];
            for i in 0..n {
                sum[i] = _mm512_set1_epi32(acts[which[i]].blocks[c].bias);
            }
            for j in 0..8 {
                let w = _mm512_loadu_si512(tile.as_ptr().add(64 + j * 64).cast());
                let lo = _mm512_and_si512(w, mask);
                let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(w), mask);
                for i in 0..n {
                    let p = acts[which[i]].blocks[c].x.as_ptr().add(j * 8).cast::<i32>();
                    let a = _mm512_dpbusd_epi32(sum[i], lo, _mm512_set1_epi32(p.read_unaligned()));
                    sum[i] =
                        _mm512_dpbusd_epi32(a, hi, _mm512_set1_epi32(p.add(1).read_unaligned()));
                }
            }
            let scales = _mm512_loadu_ps(tile.as_ptr().cast());
            for i in 0..n {
                let v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[i]), scales);
                acc[i] = _mm512_add_ps(
                    acc[i],
                    _mm512_mul_ps(v, _mm512_set1_ps(acts[which[i]].blocks[c].scale)),
                );
            }
        }
        for i in 0..n {
            _mm512_storeu_ps(out[i].as_mut_ptr(), acc[i]);
        }
    }
}
fn stripe(raw: &[u8], acts: &[Activation], which: &[usize]) -> [[f32; ROWS]; LANES] {
    let mut out = [[0.; ROWS]; LANES];
    #[cfg(target_arch = "x86_64")]
    if which.len() > 1
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: all three required extensions detected.
        unsafe {
            batch_vnni(raw, acts, which, &mut out);
        }
        return out;
    }
    let k = kernel::<TILE>();
    for (row, &i) in out.iter_mut().zip(which) {
        // SAFETY: runtime dispatch checks the ISA.
        *row = unsafe { k(raw, &acts[i].blocks) };
    }
    out
}
impl Matrix {
    fn span(&self) -> usize {
        self.cols.div_ceil(WIDTH) * self.stride
    }
    fn bytes(&self, s: usize) -> &[u8] {
        &self.data[s * self.span()..][..self.span()]
    }
    pub(super) fn unpack(&self, id: usize, out: &mut Vec<f32>) {
        out.clear();
        let lane = id % ROWS;
        for tile in self.bytes(id / ROWS).as_chunks::<TILE>().0 {
            let scale = read_number(tile, DType::F32, lane);
            for i in 0..WIDTH {
                let v = tile[64 + (i / 8) * 64 + 4 * lane + i % 4];
                let code = (v >> ((i / 4 % 2) * 4)) & 15;
                out.push((code as f32 - 8.) * scale);
            }
        }
        out.truncate(self.cols);
    }
}
// One stripe is 16 rows. The bucket directory is addressed by a fixed
// twelve-bit sign signature, independent of how many tokens are stored.
const KEYS: usize = 4096;
const STRIPES: usize = 128;

fn signature(x: &[f32]) -> usize {
    let mut sums = [0f32; 12];
    for (i, &v) in x.iter().enumerate() {
        sums[i % 12] += if i & 16 == 0 { v } else { -v };
    }
    sums.iter()
        .enumerate()
        .fold(0, |k, (i, &v)| k | (usize::from(v > 0.) << i))
}
// Second-stage filter: score at most 64K binary sketches, never a full
// vocabulary matrix. Two query bitplanes weight the most salient signs.
const CANDIDATES: usize = 4096;
type Bits = [u64; 8];
type Score = unsafe fn(&[Bits], &[Bits], &(Bits, Bits)) -> u32;
fn sketch(row: &[f32]) -> (Bits, Bits) {
    let mut v = [0.; 512];
    for (i, &w) in row.iter().enumerate() {
        v[i % 512] += w;
    }
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / row.len().min(512) as f32).sqrt();
    let mut sign = [0; 8];
    let mut heavy = [0; 8];
    for (i, &x) in v.iter().enumerate() {
        let mask = 1u64 << (i % 64);
        if x > 0. {
            sign[i / 64] |= mask;
        }
        if x.abs() > rms {
            heavy[i / 64] |= mask;
        }
    }
    (sign, heavy)
}
#[inline(always)]
fn best_match(rows: &[Bits], magnitudes: &[Bits], query: &(Bits, Bits)) -> u32 {
    let mut best = u32::MAX;
    for (row, v) in rows.iter().enumerate() {
        let mut distance = 0;
        if let Some(mag) = magnitudes.get(row) {
            // Dot product between signed two-bit approximations in {-3,-1,1,3}.
            // Each magnitude bit reverses the low bitplane of its sign.
            for j in 0..8 {
                let diff = v[j] ^ query.0[j];
                let a = !mag[j];
                let b = !query.1[j];
                distance += 4 * diff.count_ones()
                    + 2 * (diff ^ a).count_ones()
                    + 2 * (diff ^ b).count_ones()
                    + (diff ^ a ^ b).count_ones();
            }
        } else {
            for ((&w, &q), &heavy) in v.iter().zip(&query.0).zip(&query.1) {
                let diff = w ^ q;
                distance += diff.count_ones() + 2 * (diff & heavy).count_ones();
            }
        }
        best = best.min(distance);
    }
    best
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn best_hw(rows: &[Bits], magnitudes: &[Bits], query: &(Bits, Bits)) -> u32 {
    best_match(rows, magnitudes, query)
}

fn backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            return "vnni";
        }
        if std::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    "scalar"
}

fn ensure(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Tensor(&'a TensorMeta, &'a [u8]),
    Mlp(&'a LiquidProjSpec),
}
type Sources<'a> = BTreeMap<String, Source<'a>>;
type Weights = BTreeMap<String, Matrix>;
impl Source<'_> {
    fn shape(self) -> Result<(usize, usize)> {
        let (r, c) = match self {
            Self::Tensor(m, _) => {
                let [r, c] = m.shape[..] else {
                    return Err(invalid());
                };
                (r, c)
            }
            Self::Mlp(s) => (s.rows, s.cols),
        };
        ensure(r > 0 && c > 0)?;
        Ok((r, c))
    }
    fn raw_cost(self) -> usize {
        match self {
            Self::Tensor(_, v) => v.len(),
            Self::Mlp(s) => {
                s.packed_bytes
                    + s.scales_bytes
                    + s.tmac_pack_bytes
                    + s.tmac_row_scales.len() * 4
                    + s.lora_a_bytes
                    + s.lora_b_bytes
                    + 8
            }
        }
    }
}

struct Plan<'a> {
    sources: Sources<'a>,
    fixed: usize,
    head: &'a str,
}
impl Gemma4Engine {
    fn global(&self, s: &str) -> Result<&str> {
        self.safetensors.resolve_name(&[
            &format!("model.language_model.{s}.weight"),
            &format!("model.{s}.weight"),
        ])
    }
    fn plan(&self) -> Result<Plan<'_>> {
        let c = &self.config;
        let st = &self.safetensors;
        let head = if !c.tie_word_embeddings || st.has_tensor("lm_head.weight") {
            "lm_head.weight"
        } else {
            self.global("embed_tokens")?
        };
        let tensor = |name: &str| -> Result<Source<'_>> {
            Ok(Source::Tensor(st.meta(name)?, st.raw(name)?))
        };
        let row = |name: &str| -> Result<usize> {
            let m = st.meta(name)?;
            let [_, cols] = m.shape[..] else {
                return Err(invalid());
            };
            Ok(cols * m.dtype.elem_bytes())
        };
        let mut fixed = row(self.global("embed_tokens")?)? + st.raw(self.global("norm")?)?.len();
        let mut sources = Sources::new();
        sources.insert(head.into(), tensor(head)?);
        let ple = c.hidden_size_per_layer_input > 0;
        if ple {
            fixed += row(self.global("embed_tokens_per_layer")?)?
                + st.raw(self.global("per_layer_projection_norm")?)?.len();
            let name = self.global("per_layer_model_projection")?;
            sources.insert(name.into(), tensor(name)?);
        }
        for (i, s) in self.liquid.layers.iter().enumerate() {
            let mut add = |suffix: &str| -> Result<()> {
                let name = self.resolve_layer_tensor(i, suffix)?;
                sources.insert(name.into(), tensor(name)?);
                Ok(())
            };
            let mut norm = |suffix: &str| -> Result<()> {
                fixed += st.raw(self.resolve_layer_tensor(i, suffix)?)?.len();
                Ok(())
            };
            add("self_attn.q_proj.weight")?;
            add("self_attn.o_proj.weight")?;
            if !c.is_kv_shared_layer(i) {
                add("self_attn.k_proj.weight")?;
                if !c.attention_k_eq_v || c.layer_types[i] == LayerType::SlidingAttention {
                    add("self_attn.v_proj.weight")?;
                }
                norm("self_attn.k_norm.weight")?;
            }
            if ple {
                add("per_layer_input_gate.weight")?;
                add("per_layer_projection.weight")?;
                norm("post_per_layer_input_norm.weight")?;
            }
            for suffix in [
                "input_layernorm.weight",
                "self_attn.q_norm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                norm(suffix)?;
            }
            if let Ok(name) = self.resolve_layer_tensor(i, "layer_scalar") {
                fixed += st.raw(name)?.len();
            }
            for (key, spec) in [
                ("gate", &s.gate_proj),
                ("up", &s.up_proj),
                ("down", &s.down_proj),
            ] {
                sources.insert(format!("{i}/{key}"), Source::Mlp(spec));
            }
        }
        ensure(sources[head].shape()? == (c.vocab_size, c.hidden_size))?;
        Ok(Plan {
            sources,
            fixed,
            head,
        })
    }
}

fn cache_path(dir: &Path) -> Result<Option<fs::File>> {
    if !path_exists_nofollow(dir)? {
        enforce_readonly_gate()?;
        let p = dir.parent().ok_or_else(invalid)?;
        validate_dir_nofollow(if p.as_os_str().is_empty() {
            Path::new(".")
        } else {
            p
        })?;
        fs::DirBuilder::new().mode(0o700).create(dir).map_err(io)?;
    }
    validate_dir_nofollow(dir)?;
    ensure(fs::symlink_metadata(dir).map_err(io)?.mode() & 0o7777 == 0o700)?;
    let path = dir.join(FILE);
    if !path_exists_nofollow(&path)? {
        enforce_readonly_gate()?;
        return Ok(None);
    }
    let f = open_regular_nofollow(&path)?;
    let m = f.metadata().map_err(io)?;
    ensure(m.is_file() && m.nlink() == 1 && m.mode() & 0o7777 == 0o600)?;
    Ok(Some(f))
}

fn publish(dir: &Path, header: &[u8], weights: &Weights) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    enforce_readonly_gate()?;
    validate_dir_nofollow(dir)?;
    let temp = dir.join(format!(
        ".e4b.{}.{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let fd = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&temp)
        .map_err(io)?;
    let result = (|| {
        let mut out = BufWriter::new(fd);
        let mut hash = Sha256::new();
        for bytes in std::iter::once(header).chain(weights.values().map(|m| m.data.as_slice())) {
            out.write_all(bytes).map_err(io)?;
            hash.update(bytes);
        }
        out.write_all(&hash.finalize()).map_err(io)?;
        out.flush().map_err(io)?;
        let file = out.get_ref();
        file.sync_all().map_err(io)?;
        let a = file.metadata().map_err(io)?;
        let b = open_regular_nofollow(&temp)?.metadata().map_err(io)?;
        ensure(
            a.nlink() == 1
                && a.dev() == b.dev()
                && a.ino() == b.ino()
                && a.mode() & 0o7777 == 0o600,
        )?;
        fs::hard_link(&temp, dir.join(FILE)).map_err(io)
    })();
    let cleanup = fs::remove_file(&temp);
    result?;
    cleanup.map_err(io)?;
    fs::File::open(dir).and_then(|f| f.sync_all()).map_err(io)?;
    ensure(cache_path(dir)?.is_some())
}

fn compile(e: &Gemma4Engine, plan: &Plan<'_>, cache: Option<&Path>, q4: bool) -> Result<Weights> {
    let mut file = cache.map(cache_path).transpose()?.flatten();
    let mut header = Vec::from(*b"AUGE4B01");
    let mut sha = Sha256::new();
    sha.update(backend().as_bytes());
    sha.update(&[q4 as u8]);
    if cache.is_some() {
        e.safetensors.fingerprint(&mut sha);
        for raw in [
            e.liquid.base_mmap.as_slice(),
            e.liquid.blocks_mmap.as_slice(),
        ] {
            sha.update(&(raw.len() as u64).to_le_bytes());
            sha.update(raw);
        }
    }
    let mut weights = Weights::new();
    let mut total = 72usize;
    for (name, &src) in &plan.sources {
        let (rows, cols) = src.shape()?;
        let stride = if q4 || name == plan.head { TILE } else { WIDE };
        let n = rows
            .div_ceil(ROWS)
            .checked_mul(cols.div_ceil(WIDTH))
            .and_then(|v| v.checked_mul(stride))
            .ok_or_else(invalid)?;
        total = total.checked_add(n).ok_or_else(invalid)?;
        sha.update(&(name.len() as u64).to_le_bytes());
        sha.update(name.as_bytes());
        for v in [rows, cols, stride] {
            sha.update(&(v as u64).to_le_bytes());
        }
        if let Source::Mlp(spec) = src {
            for v in [
                spec.packed_offset,
                spec.scales_offset,
                spec.group_size,
                spec.base_bits as usize,
                spec.lora_rank,
                spec.tmac_pack_offset,
                spec.lora_a_offset,
                spec.lora_b_offset,
            ] {
                sha.update(&(v as u64).to_le_bytes());
            }
            for v in spec
                .tmac_row_scales
                .iter()
                .chain([&spec.lora_a_scale, &spec.lora_b_scale])
            {
                sha.update(&v.to_le_bytes());
            }
        }
        weights.insert(
            name.clone(),
            Matrix {
                rows,
                cols,
                stride,
                data: Vec::new(),
            },
        );
    }
    header.extend(sha.finalize());
    let mut check = Sha256::new();
    if let Some(f) = &mut file {
        ensure(f.metadata().map_err(io)?.len() == total as u64)?;
        let mut actual = [0; 40];
        f.read_exact(&mut actual).map_err(io)?;
        ensure(actual == header.as_slice())?;
        check.update(&header);
    }
    for (name, m) in &mut weights {
        let size = m.span() * m.rows.div_ceil(ROWS);
        m.data.try_reserve_exact(size).map_err(|_| invalid())?;
        m.data.resize(size, 0);
        if let Some(f) = &mut file {
            f.read_exact(&mut m.data).map_err(io)?;
            check.update(&m.data);
            continue;
        }
        let dense;
        let meta;
        let (info, raw) = match plan.sources[name] {
            Source::Tensor(info, raw) => (info, raw),
            Source::Mlp(spec) => {
                dense = e.liquid.dequantize_dense(spec)?;
                // SAFETY: immutable bytes of an initialized f32 slice, consumed before drop.
                let bytes = unsafe {
                    std::slice::from_raw_parts(dense.as_ptr().cast::<u8>(), dense.len() * 4)
                };
                meta = TensorMeta {
                    shard_idx: 0,
                    shape: vec![m.rows, m.cols],
                    dtype: DType::F32,
                    data_start: 0,
                    data_end: bytes.len(),
                };
                (&meta, bytes)
            }
        };
        for (i, tile) in m.data.chunks_exact_mut(m.stride).enumerate() {
            pack_tile(tile, raw, info, i)?;
        }
    }
    if let Some(mut f) = file {
        let mut trailer = [0; 32];
        f.read_exact(&mut trailer).map_err(io)?;
        ensure(
            trailer == check.finalize()
                && f.metadata().map_err(io)?.nlink() == 1
                && f.read(&mut [0]).map_err(io)? == 0,
        )?;
    } else if let Some(dir) = cache {
        publish(dir, &header, &weights)?;
    }
    Ok(weights)
}

struct Index {
    ids: Vec<u32>,
    stripe_of: Vec<u32>,
    offsets: Vec<usize>,
    hints: Vec<Bits>,
    magnitudes: Vec<Bits>,
    probes: usize,
    use_magnitudes: bool,
    mandatory: Vec<usize>,
}
impl Index {
    fn build(m: &mut Matrix, eos: &[u32]) -> Result<Self> {
        ensure(m.rows <= u32::MAX as usize && m.stride == TILE)?;
        let mut keys = Vec::with_capacity(m.rows);
        let mut row = Vec::new();
        for i in 0..m.rows {
            m.unpack(i, &mut row);
            keys.push((signature(&row), i as u32));
        }
        keys.sort_unstable();
        let mut ids = vec![u32::MAX; m.rows.next_multiple_of(ROWS)];
        let mut stripe_of = vec![0; m.rows];
        let mut offsets = vec![0usize; KEYS + 1];
        let mut hints = vec![[0u64; 8]; ids.len()];
        let mut magnitudes = vec![[0u64; 8]; ids.len()];
        let mut sorted = vec![0u8; m.data.len()];
        let mut mandatory = Vec::new();
        for (dst, (key, id)) in keys.into_iter().enumerate() {
            ids[dst] = id;
            stripe_of[id as usize] = (dst / ROWS) as u32;
            if dst % ROWS == 0 {
                offsets[key + 1] += 1;
            }
            if eos.contains(&id) {
                mandatory.push(dst / ROWS);
            }
            let src = id as usize;
            m.unpack(src, &mut row);
            (hints[dst], magnitudes[dst]) = sketch(&row);
            let i = 4 * (src % ROWS);
            let j = 4 * (dst % ROWS);
            for (from, to) in m.bytes(src / ROWS).as_chunks::<64>().0.iter().zip(
                sorted[dst / ROWS * m.span()..]
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut(),
            ) {
                to[j..j + 4].copy_from_slice(&from[i..i + 4]);
            }
        }
        mandatory.dedup();
        ensure(mandatory.len() < STRIPES)?;
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        m.data = sorted;
        Ok(Self {
            ids,
            stripe_of,
            offsets,
            hints,
            magnitudes,
            probes: m.rows.div_ceil(ROWS).min(CANDIDATES / 2),
            use_magnitudes: false,
            mandatory,
        })
    }
    fn cost(&self) -> usize {
        self.probes * ROWS * std::mem::size_of::<Bits>() * if self.use_magnitudes { 2 } else { 1 }
            + (STRIPES * ROWS + 1) * 4
            + std::mem::size_of::<usize>() * (1 + self.mandatory.len())
    }
    fn select(&self, x: &[f32], token: u32, pool: &WorkerPool) -> Result<Vec<usize>> {
        let n = self.ids.len() / ROWS;
        let count = self.probes;
        let start = (self.offsets[signature(x)] + n - count / 2) % n;
        let query = sketch(x);
        let score: Score = best_match;
        #[cfg(target_arch = "x86_64")]
        let score: Score = if std::is_x86_feature_detected!("popcnt") {
            best_hw
        } else {
            score
        };
        let mut ranks = Vec::with_capacity(count);
        let mut picked = self.mandatory.clone();
        // Preserve the copy candidate even if its sign bucket is far from the query.
        let current = self.stripe_of[token as usize] as usize;
        if !picked.contains(&current) {
            picked.push(current);
        }
        let scores = (0..count)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect::<Vec<_>>();
        crate::parallel_for_row_chunks(
            count,
            128,
            Some(pool),
            pool.effective_threads(),
            |lo, hi| {
                for (offset, slot) in scores[lo..hi].iter().enumerate() {
                    let id = (start + lo + offset) % n;
                    let mags = if self.use_magnitudes {
                        &self.magnitudes[id * ROWS..(id + 1) * ROWS]
                    } else {
                        &[][..]
                    };
                    // SAFETY: POPCNT, if selected, was detected on this host.
                    let distance =
                        unsafe { score(&self.hints[id * ROWS..(id + 1) * ROWS], mags, &query) };
                    slot.store(distance, Ordering::Relaxed);
                }
                Ok(())
            },
        )?;
        for (offset, slot) in scores.into_iter().enumerate() {
            let id = (start + offset) % n;
            if !picked.contains(&id) {
                ranks.push((slot.into_inner(), id));
            }
        }
        let need = STRIPES - picked.len();
        if ranks.len() > need {
            ranks.select_nth_unstable(need);
        }
        picked.extend(ranks[..need].iter().map(|r| r.1));
        picked.sort_unstable();
        Ok(picked)
    }
}

// A fixed number of the highest-energy input blocks per matrix. For very
// narrow budgets read only aligned eight-column segments and the scale vector.
#[derive(Clone, Copy)]
struct Slice {
    groups: usize,
    segments: usize,
}
impl Slice {
    fn new(m: &Matrix, width: usize) -> Self {
        let groups = m.cols.div_ceil(WIDTH).min((width / WIDTH).max(1));
        Self {
            groups,
            segments: if width < WIDTH { width / 8 } else { 8 },
        }
    }
    fn cost(self, m: &Matrix) -> usize {
        let bytes = if self.segments == 8 {
            m.stride
        } else {
            64 * (self.segments + 1)
        };
        self.groups * bytes * m.rows.div_ceil(ROWS)
    }
    fn select(self, x: &[f32]) -> Vec<usize> {
        let width = self.segments * 8;
        let mut scores: Vec<_> = x
            .chunks(width)
            .enumerate()
            .map(|(i, x)| (x.iter().map(|v| v * v).sum::<f32>(), i))
            .collect();
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut ids: Vec<_> = scores[..self.groups].iter().map(|r| r.1).collect();
        ids.sort_unstable();
        ids
    }
}

fn refine(raw: &[u8], kind: DType, x: &[f32], logits: &mut [f32]) -> Result<usize> {
    let mut ranks = [(f32::NEG_INFINITY, 0); 32];
    for (i, &v) in logits.iter().enumerate() {
        if v == f32::NEG_INFINITY {
            continue;
        }
        ensure(v.is_finite())?;
        if v > ranks[31].0 {
            let at = ranks.partition_point(|(s, _)| *s >= v);
            ranks.copy_within(at..31, at + 1);
            ranks[at] = (v, i);
        }
    }
    ensure(ranks[0].0.is_finite())?;
    let count = ranks.iter().take_while(|r| r.0.is_finite()).count();
    for &(_, i) in &ranks[..count] {
        matvec_rows_slice(raw, kind, x.len(), x, i, &mut logits[i..=i]);
        ensure(logits[i].is_finite())?;
    }
    Ok(count * x.len() * kind.elem_bytes())
}

// Build an immutable view of the selected lanes once, after cache loading.
// The on-disk quantization cache and dense matrices remain independent of the mask.
impl Matrix {
    fn gather(&self, rows: &[usize]) -> Result<Self> {
        ensure(!rows.is_empty() && rows.len() <= self.rows)?;
        let span = self.span();
        let mut data = vec![0; rows.len().div_ceil(ROWS) * span];
        for (dst, &src) in rows.iter().enumerate() {
            ensure(src < self.rows)?;
            let from = (src % ROWS) * 4;
            let to = (dst % ROWS) * 4;
            // Each 64-byte plane has one four-byte lane per row, scales included.
            let offset = dst / ROWS * span;
            for (a, b) in self.bytes(src / ROWS).as_chunks::<64>().0.iter().zip(
                data[offset..offset + span]
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut(),
            ) {
                b[to..to + 4].copy_from_slice(&a[from..from + 4]);
            }
        }
        Ok(Self {
            rows: rows.len(),
            cols: self.cols,
            stride: self.stride,
            data,
        })
    }
}

fn sparse_dot_scalar(chunks: &[[i8; ROWS * 4]], block: &Block) -> [i32; ROWS] {
    let mut dot = [0i32; ROWS];
    for (k, chunk) in chunks.iter().enumerate() {
        let base = k * 4;
        for c in 0..4 {
            let a = i32::from(block.x[base + c]);
            for (r, d) in dot.iter_mut().enumerate() {
                *d += i32::from(chunk[4 * r + c]) * a;
            }
        }
    }
    dot
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn sparse_dot_vnni(chunks: &[[i8; ROWS * 4]], block: &Block) -> [i32; ROWS] {
    use std::arch::x86_64::*;
    // Flip sign bit to map signed i8 [-128, 127] to u8 [0, 255] (+128 shift).
    // block.bias stores -8 * sum(a), so 16 * block.bias compensates -128 * sum(a).
    // block.x is zero-padded beyond group length so padded columns add 0.
    let sign_flip = _mm512_set1_epi8(-128);
    let mut lanes = _mm512_set1_epi32(16 * block.bias);
    // SAFETY: SparseFfn::build guarantees chunks.len() <= WIDTH / 4 (16),
    // block.x has 64 bytes, and every chunk is 64 bytes.
    unsafe {
        let a_ptr = block.x.as_ptr().cast::<i32>();
        for (k, chunk) in chunks.iter().enumerate() {
            let w = _mm512_xor_si512(_mm512_loadu_si512(chunk.as_ptr().cast()), sign_flip);
            let a = _mm512_set1_epi32(a_ptr.add(k).read_unaligned());
            lanes = _mm512_dpbusd_epi32(lanes, w, a);
        }
        let mut out = [0i32; ROWS];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), lanes);
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sparse_dot_avx2(chunks: &[[i8; ROWS * 4]], block: &Block) -> [i32; ROWS] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut out = [0i32; ROWS];
    // SAFETY: two 32-byte halves cover all 16 output lanes.
    // Pair sums are bounded by 2 * 128 * 127 = 32512 <= i16::MAX.
    unsafe {
        let a_ptr = block.x.as_ptr().cast::<i32>();
        for half in 0..2 {
            let mut lanes = _mm256_setzero_si256();
            for (k, chunk) in chunks.iter().enumerate() {
                let w = _mm256_loadu_si256(chunk.as_ptr().add(half * 32).cast());
                let a = _mm256_set1_epi32(a_ptr.add(k).read_unaligned());
                let pair = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
                lanes = _mm256_add_epi32(lanes, _mm256_madd_epi16(pair, ones));
            }
            _mm256_storeu_si256(out.as_mut_ptr().add(8 * half).cast(), lanes);
        }
    }
    out
}

type SparseDotFn = unsafe fn(&[[i8; ROWS * 4]], &Block) -> [i32; ROWS];
fn sparse_dot_kernel() -> SparseDotFn {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return sparse_dot_vnni;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return sparse_dot_avx2;
        }
    }
    sparse_dot_scalar
}

struct SparseFfn {
    rows: Vec<u32>,
    gate: Matrix,
    up: Matrix,
    // Preserve each original 64-column quantization group. Pack active signed
    // codes in 4-column blocks ([4 * r + c] for r in 0..ROWS, c in 0..4),
    // zero-padded in the final block to match zero-padded Block.x.
    groups: Vec<usize>,
    group_chunks: Vec<usize>,
    group_offsets: Vec<usize>,
    total_chunks: usize,
    codes4: Vec<[i8; ROWS * 4]>,
    scales: Vec<[f32; ROWS]>,
}

impl SparseFfn {
    fn build(gate: &Matrix, up: &Matrix, down: &Matrix, rows: &[u32]) -> Result<Self> {
        ensure(
            gate.rows == down.cols
                && up.rows == down.cols
                && gate.cols == down.rows
                && up.cols == down.rows,
        )?;
        let ids: Vec<_> = rows.iter().map(|&id| id as usize).collect();
        let gate = gate.gather(&ids)?;
        let up = up.gather(&ids)?;
        let blocks: Vec<_> = ids.chunk_by(|a, b| a / WIDTH == b / WIDTH).collect();
        let mut groups = Vec::with_capacity(blocks.len());
        let mut group_chunks = Vec::with_capacity(blocks.len());
        let mut group_offsets = Vec::with_capacity(blocks.len());
        let mut total_chunks = 0usize;
        for group in &blocks {
            ensure(group.len() <= WIDTH)?;
            let chunks = group.len().div_ceil(4);
            groups.push(group.len());
            group_chunks.push(chunks);
            group_offsets.push(total_chunks);
            total_chunks += chunks;
        }
        let stripes = down.rows.div_ceil(ROWS);
        let mut codes4 = Vec::with_capacity(stripes * total_chunks);
        let mut scales = Vec::with_capacity(stripes * blocks.len());
        for s in 0..stripes {
            for group in &blocks {
                let tile = &down.bytes(s)[group[0] / WIDTH * down.stride..];
                scales.push(std::array::from_fn(|r| read_number(tile, DType::F32, r)));
                for quad in group.chunks(4) {
                    let mut packed = [0i8; ROWS * 4];
                    for (c, &id) in quad.iter().enumerate() {
                        let col = id % WIDTH;
                        for r in 0..ROWS {
                            let j = 64 + 4 * r + col % 4;
                            packed[4 * r + c] = if down.stride == WIDE {
                                tile[j + 64 * (col / 4)].wrapping_sub(128) as i8
                            } else {
                                let pair = tile[j + 64 * (col / 8)];
                                ((pair >> (4 * (col / 4 % 2))) & 15) as i8 - 8
                            };
                        }
                    }
                    codes4.push(packed);
                }
            }
        }
        Ok(Self {
            rows: rows.to_vec(),
            gate,
            up,
            groups,
            group_chunks,
            group_offsets,
            total_chunks,
            codes4,
            scales,
        })
    }

    fn down(&self, gates: &[Vec<f32>], pool: &WorkerPool) -> Result<Vec<Vec<f32>>> {
        let n = self.gate.rows;
        let h = self.gate.cols;
        let mut out = vec![vec![0.; h]; gates.len()];
        let mut quant = Activation::default();
        let dot_fn = sparse_dot_kernel();
        let n_groups = self.groups.len();
        let total_chunks = self.total_chunks;
        for (gate, y) in gates.iter().zip(&mut out) {
            ensure(gate.len() == n)?;
            // Quantize only active entries, using the same peak as zero masking.
            let mut chunks = gate.as_slice();
            quant.blocks.clear();
            for &size in &self.groups {
                let (values, rest) = chunks.split_at(size);
                quant.push_block(values)?;
                chunks = rest;
            }
            let dst = crate::SyncMutF32Ptr::from_slice(y);
            let workers = pool.effective_threads();
            let stripes = h.div_ceil(ROWS);
            crate::parallel_for_row_chunks(
                stripes,
                stripes.div_ceil(workers * 3).clamp(2, 64),
                Some(pool),
                workers,
                |lo, hi| {
                    for s in lo..hi {
                        let stripe_base = s * total_chunks;
                        let mut accum = [0f32; ROWS];
                        for (g, block) in quant.blocks.iter().enumerate() {
                            let start = stripe_base + self.group_offsets[g];
                            let end = start + self.group_chunks[g];
                            // SAFETY: runtime dispatch checked the ISA; group lengths <= WIDTH.
                            let dot = unsafe { dot_fn(&self.codes4[start..end], block) };
                            let scale = &self.scales[s * n_groups + g];
                            for r in 0..ROWS {
                                accum[r] += (dot[r] as f32 * scale[r]) * block.scale;
                            }
                        }
                        // SAFETY: disjoint stripes of this lane, joined before advancing.
                        let slice = unsafe { dst.slice_mut(s * ROWS, ((s + 1) * ROWS).min(h)) };
                        slice.copy_from_slice(&accum[..slice.len()]);
                    }
                    Ok(())
                },
            )?;
        }
        Ok(out)
    }
}

struct Compute<'a> {
    t: &'a Turbo,
    bytes: usize,
}
impl Compute<'_> {
    fn project(&mut self, key: &str, xs: &[Vec<f32>], rows: usize) -> Result<Vec<Vec<f32>>> {
        let m = self.t.weights.get(key).ok_or_else(invalid)?;
        ensure(m.rows == rows)?;
        self.bytes += Slice::new(m, self.t.width).cost(m);
        Compute::project_matrix(&self.t.pool, m, xs, self.t.width)
    }
    fn project_matrix(
        pool: &WorkerPool,
        m: &Matrix,
        xs: &[Vec<f32>],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        ensure(xs.iter().all(|x| x.len() == m.cols))?;
        let rows = m.rows;
        let slice = Slice::new(m, width);
        let full = slice.groups == m.cols.div_ceil(WIDTH) && slice.segments == 8;
        let mut acts = Vec::new();
        let mut selected = Vec::new();
        for x in xs {
            let mut a = Activation::default();
            if full {
                a.prepare(x)?;
            } else {
                ensure(m.stride == TILE)?;
                let ids = slice.select(x);
                let mut active = Vec::with_capacity(slice.groups * 64);
                for &id in &ids {
                    let begin = id * slice.segments * 8;
                    active.extend_from_slice(&x[begin..(begin + slice.segments * 8).min(x.len())]);
                }
                a.prepare(&active)?;
                selected.push(ids);
            }
            acts.push(a);
        }
        let stripes = m.rows.div_ceil(ROWS);
        let mut ys = vec![vec![0.; rows]; xs.len()];
        let dst: Vec<_> = ys
            .iter_mut()
            .map(|v| crate::SyncMutF32Ptr::from_slice(v))
            .collect();
        let ids: [usize; LANES] = std::array::from_fn(|i| i);
        let k = if m.stride == WIDE {
            kernel::<WIDE>()
        } else {
            kernel::<TILE>()
        };
        let workers = pool.effective_threads();
        let chunks = stripes.div_ceil(workers * 3).clamp(2, 64);
        crate::parallel_for_row_chunks(stripes, chunks, Some(pool), workers, |begin, end| {
            let mut tmp = Vec::new();
            if !full {
                tmp.resize(slice.groups * TILE, 0u8);
            }
            for s in begin..end {
                let bytes = m.bytes(s);
                let mut values = [[0.; ROWS]; LANES];
                if full && m.stride == TILE {
                    values = stripe(bytes, &acts, &ids[..xs.len()]);
                } else {
                    for (i, a) in acts.iter().enumerate() {
                        let raw = if full {
                            bytes
                        } else {
                            for (tile, &id) in
                                tmp.as_chunks_mut::<TILE>().0.iter_mut().zip(&selected[i])
                            {
                                let offset = id * slice.segments;
                                let block = &bytes[offset / 8 * TILE..];
                                tile[..64].copy_from_slice(&block[..64]);
                                let start = 64 + (offset % 8) * 64;
                                let size = slice.segments * 64;
                                tile[64..64 + size].copy_from_slice(&block[start..start + size]);
                            }
                            tmp.as_slice()
                        };
                        // SAFETY: kernel dispatch checks all required extensions and tile sizes.
                        values[i] = unsafe { k(raw, &a.blocks) };
                    }
                }
                for (p, v) in dst.iter().zip(values) {
                    // SAFETY: each stripe is assigned once, with separate buffers per token.
                    let out = unsafe { p.slice_mut(s * ROWS, ((s + 1) * ROWS).min(rows)) };
                    out.copy_from_slice(&v[..out.len()]);
                }
            }
            Ok(())
        })?;
        Ok(ys)
    }
}

pub(super) struct Turbo {
    weights: Weights,
    sparse: Vec<Option<SparseFfn>>,
    candidates: Option<Matrix>,
    pool: WorkerPool,
    head: String,
    index: Option<Index>,
    width: usize,
    exact: bool,
    short: bool,
    budget: usize,
    fixed: usize,
    active: usize,
    draft: usize,
    evaluated: AtomicU64,
    accepted: AtomicU64,
    proposed: AtomicU64,
    batches: AtomicU64,
}

impl Gemma4Engine {
    pub fn with_turbo(
        self,
        cache: Option<&Path>,
        short: bool,
        budget: usize,
        exact: bool,
        draft: usize,
    ) -> Result<Self> {
        self.with_turbo_mode(cache, short || exact, short, budget, exact, draft)
    }

    pub fn with_turbo_mode(
        mut self,
        cache: Option<&Path>,
        q4_body: bool,
        short: bool,
        budget: usize,
        exact: bool,
        draft: usize,
    ) -> Result<Self> {
        ensure((1..=LIMIT).contains(&budget) && matches!(draft, 0 | 4..=8))?;
        let plan = self.plan()?;
        let mut weights = compile(&self, &plan, cache, q4_body || short || exact)?;
        let head = plan.head.to_owned();
        let m = weights.get_mut(&head).ok_or_else(invalid)?;
        let mut index = if short && !exact && m.rows > STRIPES * ROWS {
            Some(Index::build(m, &self.config.eos_token_ids)?)
        } else {
            None
        };
        let row = m.cols * self.safetensors.meta(&head)?.dtype.elem_bytes();
        let head_bytes = if exact {
            row * m.rows
        } else {
            let scores = index
                .as_ref()
                .map_or(m.data.len(), |i| i.cost() + STRIPES * m.span());
            scores + row * m.rows.min(32)
        };
        let mut width = usize::MAX;
        let mut active = loop {
            let n = weights.iter().filter(|(name, _)| **name != head).try_fold(
                plan.fixed + head_bytes,
                |n, (_, m)| {
                    n.checked_add(Slice::new(m, width).cost(m))
                        .ok_or_else(invalid)
                },
            )?;
            if !short || exact || n <= budget {
                break n;
            }
            ensure(width > 8)?;
            width = if width == usize::MAX {
                weights
                    .values()
                    .map(|m| m.cols)
                    .max()
                    .unwrap()
                    .next_power_of_two()
            } else {
                width / 2
            };
        };
        // Spend leftover budget on wider search before refining the sketches.
        if let Some(idx) = index.as_mut() {
            let previous = idx.cost();
            let plane = ROWS * std::mem::size_of::<Bits>();
            let spare = budget.saturating_sub(active);
            let available = idx.probes + spare / plane;
            idx.probes = available.min(CANDIDATES).min(idx.ids.len() / ROWS);
            idx.use_magnitudes = available >= idx.probes * 2;
            if !idx.use_magnitudes {
                idx.magnitudes = Vec::new();
            }
            active += idx.cost() - previous;
        }
        let pool = WorkerPool::new(self.threads);
        let mut t = Turbo {
            sparse: Vec::new(),
            candidates: None,
            weights,
            pool,
            head,
            index,
            width,
            exact,
            short,
            budget,
            fixed: plan.fixed,
            active,
            draft,
            evaluated: 0.into(),
            accepted: 0.into(),
            proposed: 0.into(),
            batches: 0.into(),
        };
        if let Some(fp) = &self.neuron_fastpath {
            t.prepare_neurons(&self.config, fp)?;
        }
        self.threads = t.pool.effective_threads();
        self.clear_prefix_kv_cache();
        self.turbo = Some(t);
        Ok(self)
    }
    pub fn active_bytes_per_token(&self) -> usize {
        if let Some(t) = &self.turbo {
            return t.active;
        }
        self.plan()
            .map(|p| {
                p.sources
                    .values()
                    .fold(p.fixed, |n, s| n.saturating_add(s.raw_cost()))
            })
            .unwrap_or(usize::MAX)
    }
    pub fn o1_budget_ok(&self) -> bool {
        self.neuron_fastpath.is_none()
            && self
                .turbo
                .as_ref()
                .is_some_and(|t| t.short && !t.exact && t.active <= t.budget && t.budget <= LIMIT)
    }
    pub fn metrics(&self, obj: &mut BTreeMap<String, JsonValue>) {
        if self.q8_kv {
            obj.insert("kv_quant".into(), JsonValue::Str("q8".into()));
        }
        let t = self.turbo.as_ref();
        let ok = self.o1_budget_ok();
        for name in ["uniform_o1_active_budget", "o1_budget_ok"] {
            obj.insert(name.into(), JsonValue::Bool(ok));
        }
        obj.insert("threads".into(), JsonValue::Int(self.threads as i64));
        obj.insert(
            "active_bytes_per_token".into(),
            JsonValue::Int(self.active_bytes_per_token().min(i64::MAX as usize) as i64),
        );
        obj.insert(
            "active_budget_bytes".into(),
            JsonValue::Int(t.map_or(LIMIT, |p| p.budget) as i64),
        );
        if let Some(t) = t {
            obj.insert(
                "packed_shortlist".into(),
                JsonValue::Bool(t.short && !t.exact),
            );
            obj.insert("exact_head".into(), JsonValue::Bool(t.exact));
            obj.insert("packed_backend".into(), JsonValue::Str(backend().into()));
            obj.insert(
                "sparse_columns".into(),
                JsonValue::Int(if t.width == usize::MAX {
                    0
                } else {
                    t.width as i64
                }),
            );
            for (name, counter) in [
                ("evaluated_tokens", &t.evaluated),
                ("accepted_tokens", &t.accepted),
                ("draft_tokens", &t.proposed),
                ("verification_batches", &t.batches),
            ] {
                obj.insert(
                    name.into(),
                    JsonValue::Int(counter.load(Ordering::Relaxed) as i64),
                );
            }
        }
    }
}

fn accept_shortlist(values: &mut [f32], cap: Option<f32>, threshold: f32) -> bool {
    if !values.iter().all(|v| v.is_finite()) {
        return false;
    }
    if let Some(cap) = cap.filter(|&v| v > 0.) {
        for v in values.iter_mut() {
            *v = (*v / cap).tanh() * cap;
        }
    }
    top1_top2_margin(values).is_some_and(|m| m >= threshold)
}

impl Turbo {
    pub(super) fn prepare_neurons(
        &mut self,
        config: &Gemma4Config,
        fp: &NeuronFastpathState,
    ) -> Result<()> {
        self.sparse.clear();
        self.candidates = None;
        let Some(idx) = &fp.index else { return Ok(()) };
        for l in 0..idx.num_layers {
            let width = config.layer_intermediate_size(l);
            let layer = if let Some(rows) = idx.sparse_rows_for_width(l, width) {
                let weight = |key| self.weights.get(&format!("{l}/{key}")).ok_or_else(invalid);
                Some(SparseFfn::build(
                    weight("gate")?,
                    weight("up")?,
                    weight("down")?,
                    rows,
                )?)
            } else {
                None
            };
            self.sparse.push(layer);
        }
        if !self.exact {
            if let Some(ids) = idx.shortlist().filter(|v| v.len() >= 2) {
                let rows = ids
                    .iter()
                    .map(|&id| {
                        // Legacy packed-shortlist sorts head rows by signature.
                        if let Some(index) = &self.index {
                            let start = index.stripe_of[id as usize] as usize * ROWS;
                            index.ids[start..start + ROWS]
                                .iter()
                                .position(|&i| i == id)
                                .map(|p| start + p)
                                .ok_or_else(invalid)
                        } else {
                            Ok(id as usize)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.candidates = Some(self.weights[&self.head].gather(&rows)?);
            }
        }
        Ok(())
    }

    fn try_shortlist_scores(&self, e: &Gemma4Engine, xs: &[Vec<f32>]) -> Result<Option<Vec<f32>>> {
        let fp = e.neuron_fastpath.as_ref().ok_or_else(invalid)?;
        let Some(ids) = fp
            .index
            .as_ref()
            .and_then(|i| i.shortlist())
            .filter(|v| v.len() >= 2)
        else {
            return Ok(None);
        };
        // Speculative lanes are disabled for indexed scoring. Each decision
        // belongs to exactly one actual decode token.
        let m = &self.weights[&self.head];
        ensure(xs.len() == 1 && xs[0].len() == m.cols)?;
        let mut candidates = if self.exact {
            let meta = e.safetensors.meta(&self.head)?;
            ensure(meta.shape.as_slice() == [e.config.vocab_size, m.cols])?;
            let raw = e.safetensors.raw(&self.head)?;
            let mut vals = Vec::with_capacity(ids.len());
            let mut single = [0.0f32; 1];
            for &id in ids {
                ensure((id as usize) < e.config.vocab_size)?;
                matvec_rows_slice(raw, meta.dtype, m.cols, &xs[0], id as usize, &mut single);
                vals.push(single[0]);
            }
            vals
        } else {
            let head = self.candidates.as_ref().ok_or_else(invalid)?;
            ensure(xs[0].len() == head.cols)?;
            Compute::project_matrix(&self.pool, head, xs, usize::MAX)?
                .pop()
                .ok_or_else(invalid)?
        };
        if accept_shortlist(
            &mut candidates,
            e.config.final_logit_softcapping,
            fp.shortlist_margin,
        ) {
            let mut y = vec![f32::NEG_INFINITY; e.config.vocab_size];
            for (&id, &v) in ids.iter().zip(&candidates) {
                y[id as usize] = v;
            }
            return Ok(Some(y));
        }
        Ok(None)
    }

    fn neuron_scores(
        &self,
        e: &Gemma4Engine,
        tokens: &[u32],
        xs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        let fp = e.neuron_fastpath.as_ref().ok_or_else(invalid)?;
        let has_shortlist = fp
            .index
            .as_ref()
            .and_then(|i| i.shortlist())
            .is_some_and(|v| v.len() >= 2);
        if has_shortlist {
            if let Some(y) = self.try_shortlist_scores(e, xs)? {
                fp.stats.shortlist_hits.fetch_add(1, Ordering::Relaxed);
                self.evaluated.fetch_add(1, Ordering::Relaxed);
                return Ok(vec![y]);
            }
            fp.stats.shortlist_fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        // A rejected shortlist must visit the entire vocabulary, even when
        // the older heuristic packed selector was also requested.
        self.scores::<true>(e, tokens, xs, 0)
    }

    fn scores<const FULL: bool>(
        &self,
        e: &Gemma4Engine,
        tokens: &[u32],
        xs: &[Vec<f32>],
        charged: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let m = &self.weights[&self.head];
        let raw = e.safetensors.raw(&self.head)?;
        let kind = e.safetensors.meta(&self.head)?.dtype;
        let mut ys = vec![vec![f32::NEG_INFINITY; m.rows]; xs.len()];
        let mut acts = Vec::new();
        let mut selected = BTreeMap::<usize, Vec<usize>>::new();
        for (i, x) in xs.iter().enumerate() {
            ensure(x.len() == m.cols)?;
            let mut a = Activation::default();
            if !self.exact {
                a.prepare(x)?;
            }
            acts.push(a);
            if let Some(index) = self.index.as_ref().filter(|_| !FULL) {
                for s in index.select(x, tokens[i], &self.pool)? {
                    selected.entry(s).or_default().push(i);
                }
            }
        }
        let ids: [usize; LANES] = std::array::from_fn(|i| i);
        let picks: Vec<_> = selected.into_iter().collect();
        let count = if FULL || self.index.is_none() {
            m.rows.div_ceil(ROWS)
        } else {
            picks.len()
        };
        let dst: Vec<_> = ys
            .iter_mut()
            .map(|v| crate::SyncMutF32Ptr::from_slice(v))
            .collect();
        let workers = self.pool.effective_threads();
        crate::parallel_for_row_chunks(
            count,
            count.div_ceil(workers * 4).clamp(1, 64),
            Some(&self.pool),
            workers,
            |lo, hi| {
                for pos in lo..hi {
                    let (s, lanes) = if let Some((s, v)) = picks.get(pos) {
                        (*s, v.as_slice())
                    } else {
                        (pos, &ids[..xs.len()])
                    };
                    if self.exact {
                        for (p, x) in dst.iter().zip(xs) {
                            // SAFETY: one worker per disjoint stripe of each output.
                            let out =
                                unsafe { p.slice_mut(s * ROWS, ((s + 1) * ROWS).min(m.rows)) };
                            matvec_rows_slice(raw, kind, m.cols, x, s * ROWS, out);
                        }
                    } else {
                        let scores = stripe(m.bytes(s), &acts, lanes);
                        for (&lane, values) in lanes.iter().zip(scores) {
                            for (r, value) in values.iter().enumerate() {
                                let sorted = s * ROWS + r;
                                let id = self
                                    .index
                                    .as_ref()
                                    .map_or(sorted, |index| index.ids[sorted] as usize);
                                if id < m.rows {
                                    // SAFETY: the permutation assigns each row to exactly one stripe.
                                    unsafe {
                                        dst[lane].slice_mut(id, id + 1)[0] = *value;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            },
        )?;
        for (i, (x, y)) in xs.iter().zip(&mut ys).enumerate() {
            if FULL && y.iter().any(|v| !v.is_finite()) {
                return Err(InferError::new(
                    "non_finite_logits",
                    "non-finite raw packed head projection",
                ));
            }
            let bytes = if self.exact {
                raw.len()
            } else {
                let cost = self.index.as_ref().map_or(m.data.len(), |index| {
                    index.cost()
                        + picks.iter().filter(|(_, lanes)| lanes.contains(&i)).count() * m.span()
                });
                cost + if FULL {
                    refine(raw, kind, x, y).map_err(|_| {
                        InferError::new("non_finite_logits", "non-finite refined head projection")
                    })?
                } else {
                    refine(raw, kind, x, y)?
                }
            };
            if !FULL {
                ensure(charged + bytes == self.active)?;
            }
            if let Some(cap) = e.config.final_logit_softcapping.filter(|v| *v > 0.) {
                for value in y.iter_mut().filter(|v| v.is_finite()) {
                    *value = (*value / cap).tanh() * cap;
                }
            }
        }
        self.evaluated.fetch_add(xs.len() as u64, Ordering::Relaxed);
        Ok(ys)
    }

    pub(super) fn batch(
        &self,
        e: &Gemma4Engine,
        tokens: &[u32],
        kv: &mut KvCache,
        logits: bool,
        allow_early_exit: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let start = kv.seq_len;
        ensure(
            !tokens.is_empty()
                && tokens.len() <= LANES
                && kv.k_layers.len() == e.config.num_hidden_layers
                && kv.v_layers.len() == e.config.num_hidden_layers
                && kv.layer_positions.len() == e.config.num_hidden_layers,
        )?;
        for l in 0..e.config.num_hidden_layers {
            let dim = e.config.layer_kv_heads(l) * e.config.layer_head_dim(l);
            let positions = &kv.layer_positions[l];
            let expected = if e.config.is_kv_shared_layer(l) { 0 } else { start };
            ensure(
                positions.windows(2).all(|w| w[0] < w[1])
                    && positions.last().is_none_or(|&p| p < start)
                    && (positions.len() == expected
                        || (positions.len() < expected
                            && e.neuron_fastpath
                                .as_ref()
                                .is_some_and(|fp| fp.early_exit_margin.is_some()))),
            )?;
            if let Some(layers) = &kv.q8 {
                ensure(layers[l].len == positions.len()
                    && kv.k_layers[l].is_empty() && kv.v_layers[l].is_empty())?;
            } else {
                let n = positions.len().checked_mul(dim).ok_or_else(invalid)?;
                ensure(kv.k_layers[l].len() == n && kv.v_layers[l].len() == n)?;
            }
        }
        let result = if e.neuron_fastpath.is_some() {
            self.forward::<true>(e, tokens, kv, logits, allow_early_exit)
        } else {
            self.forward::<false>(e, tokens, kv, logits, false)
        };
        if result.is_err() {
            kv.truncate_unchecked(start);
        }
        result
    }
    fn forward<const NEURONS: bool>(
        &self,
        e: &Gemma4Engine,
        tokens: &[u32],
        kv: &mut KvCache,
        logits: bool,
        allow_early_exit: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &e.config;
        let h = c.hidden_size;
        let p = c.hidden_size_per_layer_input;
        let eps = c.rms_norm_eps;
        let heads = c.num_attention_heads;
        let base = kv.seq_len;
        let mut op = Compute {
            t: self,
            bytes: self.fixed,
        };
        let act = match c.hidden_activation {
            HiddenActivation::GeluTanh => gelu_pytorch_tanh,
            HiddenActivation::Silu => silu,
        };
        let embed = |key: &str, width: usize, scale: f32| -> Result<Vec<Vec<f32>>> {
            let name = e.global(key)?;
            tokens
                .iter()
                .map(|&id| {
                    ensure((id as usize) < c.vocab_size)?;
                    let mut row = e.safetensors.read_row_f32(name, id as usize)?;
                    ensure(row.len() == width)?;
                    for v in &mut row {
                        *v *= scale;
                    }
                    Ok(row)
                })
                .collect()
        };
        let mut xs = embed("embed_tokens", h, (h as f32).sqrt())?;
        let mut ple = Vec::new();
        if p > 0 {
            ensure(
                tokens
                    .iter()
                    .all(|&id| (id as usize) < c.vocab_size_per_layer_input),
            )?;
            let size = p.checked_mul(c.num_hidden_layers).ok_or_else(invalid)?;
            ple = embed("embed_tokens_per_layer", size, (p as f32).sqrt())?;
            let proj = op.project(e.global("per_layer_model_projection")?, &xs, size)?;
            let w = e.read_checked_norm(e.global("per_layer_projection_norm")?, p)?;
            let scale = 1. / (h as f32).sqrt();
            for (row, mut v) in ple.iter_mut().zip(proj) {
                for x in &mut v {
                    *x *= scale;
                }
                for (dst, part) in row.chunks_mut(p).zip(v.chunks(p)) {
                    for (a, b) in dst.iter_mut().zip(rms_norm(part, &w, eps)?) {
                        *a = (*a + b) * std::f32::consts::FRAC_1_SQRT_2;
                    }
                }
            }
        }
        let mut sources = BTreeMap::new();
        for l in 0..c.num_hidden_layers {
            let kind = c.layer_types[l];
            let hd = c.layer_head_dim(l);
            let nk = c.layer_kv_heads(l);
            let dim = nk * hd;
            let sliding = kind == LayerType::SlidingAttention;
            let rope = c.layer_rope(l);
            let name = |suffix: &str| e.resolve_layer_tensor(l, suffix);
            let norm = |s: &str, d| e.read_checked_norm(name(s)?, d);
            let normalize = |x: &[Vec<f32>], s: &str| -> Result<Vec<Vec<f32>>> {
                let w = norm(s, h)?;
                x.iter().map(|v| rms_norm(v, &w, eps)).collect()
            };
            let residual = |x: &mut [Vec<f32>], dy: &[Vec<f32>], s: &str| -> Result<()> {
                for (dst, delta) in x.iter_mut().zip(normalize(dy, s)?) {
                    for (a, b) in dst.iter_mut().zip(delta) {
                        *a += b;
                    }
                }
                Ok(())
            };
            let input = normalize(&xs, "input_layernorm.weight")?;
            let mut qs = op.project(name("self_attn.q_proj.weight")?, &input, heads * hd)?;
            let qw = norm("self_attn.q_norm.weight", hd)?;
            for (i, q) in qs.iter_mut().enumerate() {
                for v in q.chunks_mut(hd) {
                    v.copy_from_slice(&rms_norm(v, &qw, eps)?);
                }
                apply_rope_params(q, heads, hd, base + i, rope);
            }
            let src = if c.is_kv_shared_layer(l) {
                *sources.get(&kind).ok_or_else(invalid)?
            } else {
                let mut keys = op.project(name("self_attn.k_proj.weight")?, &input, dim)?;
                let mut vals = if c.attention_k_eq_v && !sliding {
                    keys.clone()
                } else {
                    op.project(name("self_attn.v_proj.weight")?, &input, dim)?
                };
                let kw = norm("self_attn.k_norm.weight", hd)?;
                for (i, (k, v)) in keys.iter_mut().zip(&mut vals).enumerate() {
                    for a in k.chunks_mut(hd) {
                        a.copy_from_slice(&rms_norm(a, &kw, eps)?);
                    }
                    for a in v.chunks_mut(hd) {
                        a.copy_from_slice(&rms_norm_no_scale(a, eps));
                    }
                    apply_rope_params(k, nk, hd, base + i, rope);
                    kv.push(l, base + i, k, v);
                }
                sources.insert(kind, l);
                l
            };
            ensure(c.layer_head_dim(src) == hd && c.layer_kv_heads(src) == nk)?;
            let mut attention = vec![vec![0.; heads * hd]; tokens.len()];
            let mut scores = Vec::new();
            for (i, (q, out)) in qs.iter().zip(&mut attention).enumerate() {
                // Earlier decode steps may have skipped this layer. Attend
                // only to its materialized history, keeping absolute RoPE positions.
                let end = if NEURONS {
                    kv.layer_positions[src].len() - tokens.len() + i + 1
                } else {
                    base + i + 1
                };
                let begin = if sliding {
                    let sw = c.sliding_window.unwrap_or(base + i + 1);
                    let cutoff = (base + i + 1).saturating_sub(sw);
                    kv.layer_positions[src][..end].partition_point(|&p| p < cutoff)
                } else {
                    0
                };
                for (j, (query, buf)) in q.chunks(hd).zip(out.chunks_mut(hd)).enumerate() {
                    if let Some(layers) = &kv.q8 {
                        layers[src].attend(begin..end, j / (heads / nk), query, buf, &mut scores);
                        continue;
                    }
                    let offset = (j / (heads / nk)) * hd;
                    scores.clear();
                    for t in begin..end {
                        let a = t * dim + offset;
                        let key = &kv.k_layers[src][a..a + hd];
                        scores.push(query.iter().zip(key).map(|(x, y)| x * y).sum());
                    }
                    softmax_inplace(&mut scores);
                    for (t, &score) in (begin..end).zip(&scores) {
                        let a = t * dim + offset;
                        for (dst, &v) in buf.iter_mut().zip(&kv.v_layers[src][a..a + hd]) {
                            *dst += score * v;
                        }
                    }
                }
            }
            let proj = op.project(name("self_attn.o_proj.weight")?, &attention, h)?;
            residual(&mut xs, &proj, "post_attention_layernorm.weight")?;
            let inp = normalize(&xs, "pre_feedforward_layernorm.weight")?;
            let inter = c.layer_intermediate_size(l);
            let sparse = if NEURONS {
                self.sparse.get(l).and_then(Option::as_ref)
            } else {
                None
            };
            let (mut gates, ups) = if let Some(s) = sparse {
                (
                    Compute::project_matrix(&self.pool, &s.gate, &inp, usize::MAX)?,
                    Compute::project_matrix(&self.pool, &s.up, &inp, usize::MAX)?,
                )
            } else {
                (
                    op.project(&format!("{l}/gate"), &inp, inter)?,
                    op.project(&format!("{l}/up"), &inp, inter)?,
                )
            };
            for (gate, up) in gates.iter_mut().flatten().zip(ups.iter().flatten()) {
                *gate = act(*gate) * up;
            }
            if NEURONS {
                let fp = e.neuron_fastpath.as_ref().ok_or_else(invalid)?;
                if let Some(s) = sparse {
                    e.sparse_ffn_hits
                        .fetch_add(tokens.len() as u64, Ordering::Relaxed);
                    fp.stats.sparse_ffn_rows_skipped.fetch_add(
                        ((inter - s.rows.len()) * tokens.len()) as u64,
                        Ordering::Relaxed,
                    );
                }
                if let Some(prof) = &fp.profiler {
                    let mut prof = prof.lock().map_err(|_| invalid())?;
                    for gate in &gates {
                        if let Some(s) = sparse {
                            let mut masked = vec![0.; inter];
                            for (&r, &v) in s.rows.iter().zip(gate) {
                                masked[r as usize] = v;
                            }
                            prof.record_ffn(l, &masked);
                        } else {
                            prof.record_ffn(l, gate);
                        }
                    }
                }
            }
            let down = if let Some(s) = sparse {
                s.down(&gates, &self.pool)?
            } else {
                op.project(&format!("{l}/down"), &gates, h)?
            };
            residual(&mut xs, &down, "post_feedforward_layernorm.weight")?;
            if p > 0 {
                let mut g = op.project(name("per_layer_input_gate.weight")?, &xs, p)?;
                for (v, layer) in g.iter_mut().zip(&ple) {
                    for (a, b) in v.iter_mut().zip(&layer[l * p..(l + 1) * p]) {
                        *a = act(*a) * b;
                    }
                }
                let y = op.project(name("per_layer_projection.weight")?, &g, h)?;
                residual(&mut xs, &y, "post_per_layer_input_norm.weight")?;
            }
            if let Ok(key) = name("layer_scalar") {
                let k = e.read_checked_norm(key, 1)?[0];
                for v in xs.iter_mut().flatten() {
                    *v *= k;
                }
            }
            if NEURONS && logits && allow_early_exit && l + 1 < c.num_hidden_layers {
                let fp = e.neuron_fastpath.as_ref().ok_or_else(invalid)?;
                let has_shortlist = fp
                    .index
                    .as_ref()
                    .and_then(|i| i.shortlist())
                    .is_some_and(|v| v.len() >= 2);
                if let Some(thresh) = fp.early_exit_margin.filter(|_| {
                    has_shortlist && fp.profiler.is_none() && l >= fp.early_exit_min_layer
                }) {
                    ensure(xs.len() == 1)?;
                    let w = e.read_checked_norm(e.global("norm")?, h)?;
                    let x = rms_norm(&xs[0], &w, eps)?;
                    // Intermediate early-exit probes ONLY evaluate the compact shortlist;
                    // never fall back to the full vocab head or inflate shortlist_fallbacks.
                    if let Some(tentative) = self.try_shortlist_scores(e, &[x])? {
                        if top1_top2_margin_allowing_masked(&tentative)
                            .is_some_and(|v| v >= thresh)
                        {
                            fp.stats.shortlist_hits.fetch_add(1, Ordering::Relaxed);
                            fp.stats.early_exit_tokens.fetch_add(1, Ordering::Relaxed);
                            self.evaluated.fetch_add(1, Ordering::Relaxed);
                            // Only the prefill snapshot is eligible for prefix reuse.
                            kv.seq_len = base + 1;
                            return Ok(vec![tentative]);
                        }
                    }
                }
            }
        }
        kv.seq_len = base + tokens.len();
        if !logits {
            return Ok(Vec::new());
        }
        let w = e.read_checked_norm(e.global("norm")?, h)?;
        for x in &mut xs {
            *x = rms_norm(x, &w, eps)?;
        }
        if NEURONS {
            // Preserve the legacy packed selector when no neuron selection
            // or intermediate confidence probe changes the scoring policy.
            let scores = if self.index.is_some()
                && self.candidates.is_none()
                && self.sparse.iter().all(Option::is_none)
                && e.neuron_fastpath
                    .as_ref()
                    .is_some_and(|fp| fp.early_exit_margin.is_none() && fp.profiler.is_none())
            {
                self.scores::<false>(e, tokens, &xs, op.bytes)?
            } else {
                self.neuron_scores(e, tokens, &xs)?
            };
            if let Some(prof) = e
                .neuron_fastpath
                .as_ref()
                .and_then(|fp| fp.profiler.as_ref())
            {
                let mut prof = prof.lock().map_err(|_| invalid())?;
                for lane in &scores {
                    prof.record_logits(lane);
                }
            }
            Ok(scores)
        } else {
            self.scores::<false>(e, tokens, &xs, op.bytes)
        }
    }
}

pub(super) struct GenParams {
    pub allow_early_exit: bool,
    pub max: usize,
    pub temp: f32,
    pub top: f32,
    pub seed: u64,
}

impl Turbo {
    pub(super) fn generate_streaming_staged<C, F>(
        &self,
        e: &Gemma4Engine,
        prompt: &[u32],
        params: GenParams,
        mut should_continue: C,
        mut on_token: F,
    ) -> Result<(Vec<u32>, usize, Option<super::PendingPrefixKvCommit>)>
    where
        C: FnMut() -> bool,
        F: FnMut(u32) -> bool,
    {
        let GenParams {
            allow_early_exit,
            max,
            temp,
            top,
            seed,
        } = params;
        if max == 0 || !should_continue() {
            return Ok((Vec::new(), 0, None));
        }
        let (&last, prefix) = prompt.split_last().ok_or_else(invalid)?;
        let (mut kv, cache_hits, matched_tokens) = e.checkout_prefix_kv_readonly(prefix);
        for chunk in prefix[cache_hits..].chunks(8) {
            if !should_continue() {
                return Ok((Vec::new(), 0, None));
            }
            self.batch(e, chunk, &mut kv, false, false)?;
        }
        if !should_continue() {
            return Ok((Vec::new(), 0, None));
        }
        let pending = e.stage_prefix_kv_commit(matched_tokens, prefix, &kv);
        let mut rng = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        let mut out = Vec::new();
        let mut context = prompt[prompt.len().saturating_sub(2048)..].to_vec();
        let mut anchor = last;
        let mut aborted = false;
        while out.len() < max {
            if !should_continue() {
                aborted = true;
                break;
            }
            let mut inputs = vec![anchor];
            if temp == 0. && self.draft > 0 && e.neuron_fastpath.is_none() {
                inputs.extend(propose(&context, self.draft.min(max - out.len() - 1)));
            }
            let start = kv.seq_len;
            let logits = self.batch(e, &inputs, &mut kv, true, allow_early_exit)?;
            if inputs.len() > 1 {
                self.batches.fetch_add(1, Ordering::Relaxed);
                self.proposed
                    .fetch_add((inputs.len() - 1) as u64, Ordering::Relaxed);
            }
            for (i, scores) in logits.iter().enumerate() {
                if !should_continue() {
                    aborted = true;
                    break;
                }
                let token = sample_token(scores, temp, top, &mut rng)?;
                out.push(token);
                context.push(token);
                anchor = token;
                let accepted = inputs.get(i + 1) == Some(&token);
                if accepted {
                    self.accepted.fetch_add(1, Ordering::Relaxed);
                }
                let keep_going = on_token(token);
                if !should_continue() {
                    aborted = true;
                    break;
                }
                if !keep_going || e.config.eos_token_ids.contains(&token) || out.len() == max {
                    let commit = if aborted { None } else { pending };
                    return Ok((out, cache_hits, commit));
                }
                if !accepted {
                    kv.truncate_unchecked(start + i + 1);
                    break;
                }
            }
            if aborted {
                break;
            }
        }
        if !aborted && !should_continue() {
            aborted = true;
        }
        Ok((out, cache_hits, if aborted { None } else { pending }))
    }
}
fn propose(history: &[u32], limit: usize) -> Vec<u32> {
    let h = &history[history.len().saturating_sub(2048)..];
    for n in (1..=8.min(h.len().saturating_sub(1))).rev() {
        let suffix = &h[h.len() - n..];
        if let Some(i) = h[..h.len() - 1].windows(n).rposition(|w| w == suffix) {
            return h[i + n..].iter().copied().cycle().take(limit).collect();
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matrix(rows: usize, cols: usize, stride: usize, seed: usize) -> Matrix {
        let src = (0..rows * cols)
            .flat_map(|i| (((i * seed + i / 5) % 137) as f32 / 64. - 1.).to_le_bytes())
            .collect::<Vec<_>>();
        let meta = TensorMeta {
            shard_idx: 0,
            data_start: 0,
            data_end: src.len(),
            dtype: DType::F32,
            shape: vec![rows, cols],
        };
        let mut data = vec![0; rows.div_ceil(ROWS) * cols.div_ceil(WIDTH) * stride];
        for (i, tile) in data.chunks_mut(stride).enumerate() {
            pack_tile(tile, &src, &meta, i).unwrap();
        }
        Matrix {
            rows,
            cols,
            stride,
            data,
        }
    }

    #[test]
    fn packed_raw_candidates_checked_before_softcap() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!accept_shortlist(&mut [3., bad, 1.], Some(30.), 0.));
        }
        assert!(!accept_shortlist(&mut [f32::MAX, -f32::MAX], None, 0.));
        assert!(!accept_shortlist(&mut [3., 3.], Some(30.), 0.1));
        assert!(accept_shortlist(&mut [3., 1.], Some(30.), 0.1));
    }

    fn masked_reference(h: usize, inter: usize, ids: &[u32], stride: usize, measure: bool) {
        let gate = matrix(inter, h, stride, 17);
        let up = matrix(inter, h, stride, 31);
        let down = matrix(h, inter, stride, 7);
        let sparse = SparseFfn::build(&gate, &up, &down, ids).unwrap();
        let pool = WorkerPool::new(1);
        let xs: Vec<Vec<f32>> = (0..if measure { 1 } else { 3 })
            .map(|lane| {
                (0..h)
                    .map(|i| ((i * 11 + lane * 19) % 37) as f32 / 16. - 1.)
                    .collect()
            })
            .collect();
        let project =
            |m: &Matrix, x: &[Vec<f32>]| Compute::project_matrix(&pool, m, x, usize::MAX).unwrap();
        let gated = |g: &Matrix, u: &Matrix| {
            let mut y = project(g, &xs);
            for (v, w) in y
                .iter_mut()
                .flatten()
                .zip(project(u, &xs).into_iter().flatten())
            {
                *v = silu(*v) * w;
            }
            y
        };
        let mut masked = gated(&gate, &up);
        for (lane, small) in masked.iter_mut().zip(gated(&sparse.gate, &sparse.up)) {
            let picked: Vec<_> = ids.iter().map(|&i| lane[i as usize]).collect();
            assert_eq!(picked, small);
            lane.fill(0.);
            for (&i, val) in ids.iter().zip(small) {
                lane[i as usize] = val;
            }
        }
        let compact = || {
            sparse
                .down(&gated(&sparse.gate, &sparse.up), &pool)
                .unwrap()
        };
        assert_eq!(project(&down, &masked), compact());
        if measure {
            let time = |op: &dyn Fn() -> Vec<Vec<f32>>| {
                (0..5)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        for _ in 0..50 {
                            std::hint::black_box(op());
                        }
                        start.elapsed().as_nanos()
                    })
                    .min()
                    .unwrap()
            };
            let dense = time(&|| project(&down, &gated(&gate, &up)));
            let active = time(&compact);
            println!("synthetic Q4 FFN 50 calls {h}x{inter}, {} active, dense_ns={dense} sparse_ns={active} speedup={:.2}x",ids.len(),dense as f64/active as f64);
            assert!(active < dense);
        }
    }

    #[test]
    fn packed_sparse_matches_masked_reference() {
        for stride in [TILE, WIDE] {
            let ids: Vec<u32> = (0..18)
                .chain([33, 46, 63, 64, 78, 95, 126, 129, 130])
                .collect();
            masked_reference(68, 131, &ids, stride, false);
            masked_reference(32, 192, &[1, 3, 7, 128, 191], stride, false);
        }
    }

    #[test]
    fn packed_sparse_release_bench() {
        if !cfg!(debug_assertions) {
            masked_reference(
                512,
                2048,
                &(0..32).map(|i| i * 5).collect::<Vec<_>>(),
                TILE,
                true,
            );
        }
    }
    #[test]
    fn concurrent_publish() {
        let dir = std::env::temp_dir().join(format!("e4b-publish-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let file = dir.join(FILE);
        let weights = Weights::new();
        if crate::security::is_readonly_gated() {
            assert_eq!(
                publish(&dir, b"blocked", &weights).unwrap_err().exit_code,
                64
            );
            assert!(!file.exists());
        } else {
            publish(&dir, b"first", &weights).unwrap();
            let saved = fs::read(&file).unwrap();
            assert_eq!(
                publish(&dir, b"second", &weights).unwrap_err().exit_code,
                65
            );
            assert_eq!(fs::read(&file).unwrap(), saved);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
            fs::remove_file(file).unwrap();
        }
        fs::remove_dir(dir).unwrap();
    }
    #[test]
    fn exact_rerank() {
        let src: Vec<u8> = (1..=48).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut y = vec![f32::NEG_INFINITY; 48];
        assert_eq!(
            refine(&src, DType::F32, &[2.], &mut y)
                .err()
                .map(|e| e.exit_code),
            Some(65)
        );
        y[5] = 88.;
        assert_eq!(refine(&src, DType::F32, &[2.], &mut y).unwrap(), 4);
        assert!(y[0].is_infinite());
        assert_eq!(y[5], 12.);
        let mut y = (1..=48).map(|i| i as f32).collect::<Vec<_>>();
        assert_eq!(refine(&src, DType::F32, &[2.], &mut y).unwrap(), 128);
        assert_eq!((y[15], y[16], y[47]), (16., 34., 96.));
    }
    fn check<const N: usize>() {
        let cols = 137;
        let meta = TensorMeta {
            shard_idx: 0,
            data_start: 0,
            data_end: cols * 16 * 4,
            dtype: DType::F32,
            shape: vec![16, cols],
        };
        let src = (0..cols * 16)
            .flat_map(|i| ((i % 33) as f32 - 16.).to_le_bytes())
            .collect::<Vec<_>>();
        let mut tiles = vec![0u8; N * 3];
        for (i, t) in tiles.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            pack_tile(t, &src, &meta, i).unwrap();
        }
        let mut a = Activation::default();
        a.prepare(
            &(0..cols)
                .map(|i| ((i * 97 % 23) as f32 - 11.) / 27.)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let reference = scalar::<N>(&tiles, &a.blocks);
        // SAFETY: dispatch and explicit feature detection guard each kernel.
        unsafe {
            assert_eq!(reference, kernel::<N>()(&tiles, &a.blocks));
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                assert_eq!(reference, avx2::<N>(&tiles, &a.blocks));
            }
        }
        if N == TILE {
            let out = stripe(&tiles, &[a], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
            for row in out {
                assert_eq!(row, reference);
            }
        }
    }
    #[test]
    fn kernels() {
        check::<TILE>();
        check::<WIDE>();
    }
    #[test]
    fn physical_pool() {
        let pool = WorkerPool::new_with_spawn_limit(8, 2);
        assert_eq!(pool.effective_threads(), 1);
        assert!((1..=8).contains(&default_threads()));
        assert_eq!(propose(&[1, 2, 3, 1, 2], 4), [3, 1, 2, 3]);
        assert!(propose(&[1, 2, 3, 4], 8).is_empty());
    }
}

#[cfg(test)]
mod sparse_simd_tests {
    use super::*;

    #[test]
    fn sparse_dot_simd_matches_scalar_exactly() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in [1usize, 2, 3, 4, 5, 13, 31, 63, 64] {
            let n_chunks = len.div_ceil(4);
            let mut chunks = vec![[0i8; ROWS * 4]; n_chunks];
            let mut block = Block {
                x: [0i8; WIDTH],
                bias: 0,
                scale: 0.01,
            };
            for i in 0..len {
                let a = if i == 0 && len <= 4 {
                    -127i8
                } else if i == 1 && len <= 4 {
                    127i8
                } else {
                    ((next() % 255) as i32 - 127) as i8
                };
                block.x[i] = a;
                block.bias -= 8 * i32::from(a);
                let k = i / 4;
                let c = i % 4;
                for r in 0..ROWS {
                    let w = if r == 0 && i % 2 == 0 {
                        -128i8
                    } else if r == 1 && i % 2 == 1 {
                        127i8
                    } else {
                        ((next() % 256) as i32 - 128) as i8
                    };
                    chunks[k][4 * r + c] = w;
                }
            }
            let want = sparse_dot_scalar(&chunks, &block);
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: avx2 detected.
                    let got = unsafe { sparse_dot_avx2(&chunks, &block) };
                    assert_eq!(got, want, "avx2 mismatch len={len}");
                }
                if std::arch::is_x86_feature_detected!("avx512vnni")
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                {
                    // SAFETY: avx512vnni/f/bw detected.
                    let got = unsafe { sparse_dot_vnni(&chunks, &block) };
                    assert_eq!(got, want, "vnni mismatch len={len}");
                }
            }
        }
    }

    #[test]
    fn sparse_dot_simd_faster_than_scalar() {
        // E4B-shaped sparse group: 160 output stripes (2560 hidden) x 32 active groups (2048 active).
        let n_stripes = 160usize;
        let n_groups = 32usize;
        let chunks_per_group = 16usize; // 64 active cols per group
        let total = n_stripes * n_groups * chunks_per_group;
        let mut codes4 = vec![[0i8; ROWS * 4]; total];
        for (i, ch) in codes4.iter_mut().enumerate() {
            for (j, v) in ch.iter_mut().enumerate() {
                *v = (((i * 13 + j * 7) % 15) as i32 - 8) as i8;
            }
        }
        let mut block = Block {
            x: [0i8; WIDTH],
            bias: 0,
            scale: 0.01,
        };
        for i in 0..WIDTH {
            let a = (((i * 11) % 127) as i32 - 63) as i8;
            block.x[i] = a;
            block.bias -= 8 * i32::from(a);
        }
        let dot_fn = sparse_dot_kernel();
        let t0 = std::time::Instant::now();
        let mut acc_scalar = 0i64;
        for s in 0..n_stripes {
            for g in 0..n_groups {
                let start = (s * n_groups + g) * chunks_per_group;
                let d = sparse_dot_scalar(&codes4[start..start + chunks_per_group], &block);
                acc_scalar += i64::from(d[0]);
            }
        }
        let d_scalar = t0.elapsed();
        let t1 = std::time::Instant::now();
        let mut acc_simd = 0i64;
        for s in 0..n_stripes {
            for g in 0..n_groups {
                let start = (s * n_groups + g) * chunks_per_group;
                // SAFETY: runtime dispatch checked the ISA.
                let d = unsafe { dot_fn(&codes4[start..start + chunks_per_group], &block) };
                acc_simd += i64::from(d[0]);
            }
        }
        let d_simd = t1.elapsed();
        assert_eq!(acc_simd, acc_scalar);
        eprintln!(
            "sparse_dot scalar_us={} simd_us={} speedup={:.2}x",
            d_scalar.as_micros(),
            d_simd.as_micros(),
            d_scalar.as_secs_f64() / d_simd.as_secs_f64().max(1e-9)
        );
        if !cfg!(debug_assertions) {
            assert!(d_simd < d_scalar, "simd={d_simd:?} not faster than scalar={d_scalar:?}");
        }
    }
}
