// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

// Fixed local RGB input. The encoder uses the same mapped shards and thread pool as text.
use super::{rms_norm, rms_norm_no_scale, softmax_inplace, Gemma4MoeEngine};
use crate::security::JsonValue;
use crate::{InferError, Result};

type Rows = Vec<Vec<f32>>;
const SIDE: usize = 192;
fn invalid() -> InferError {
    InferError::usage(
        "invalid_vision",
        "invalid local raster, vision config or tensor",
    )
}
pub(super) struct Image {
    pub start: usize,
    pub rows: Rows,
    pub bidirectional: bool,
}
impl Image {
    pub fn end(&self) -> usize {
        self.start + self.rows.len()
    }
}
fn number(c: &JsonValue, name: &str, default: usize, max: usize) -> Result<usize> {
    let n = match c.get(name) {
        None => default,
        Some(v) => usize::try_from(v.as_u64().ok_or_else(invalid)?).map_err(|_| invalid())?,
    };
    if n == 0 || n > max {
        return Err(invalid());
    }
    Ok(n)
}
fn positive(c: &JsonValue, name: &str, default: f32) -> Result<f32> {
    let v = match c.get(name) {
        None => default,
        Some(v) => v.as_f64().ok_or_else(invalid)? as f32,
    };
    if !v.is_finite() || v <= 0. {
        return Err(invalid());
    }
    Ok(v)
}
fn flag(c: &JsonValue, name: &str) -> Result<bool> {
    c.get(name)
        .map_or(Ok(false), |v| v.as_bool().ok_or_else(invalid))
}
pub(super) fn raster(v: &JsonValue) -> Result<Vec<f32>> {
    let s = v.as_str().ok_or_else(invalid)?;
    if s.len() != SIDE * SIDE * 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| {
            let v = u8::from_str_radix(std::str::from_utf8(p).map_err(|_| invalid())?, 16)
                .map_err(|_| invalid())?;
            Ok(v as f32 * (2. / 255.) - 1.)
        })
        .collect()
}
fn rope(head: &mut [f32], x: usize, y: usize, base: f32) {
    let axis = head.len() / 2;
    for (part, pos) in head.chunks_exact_mut(axis).zip([x, y]) {
        let (a, b) = part.split_at_mut(axis / 2);
        for (i, (a, b)) in a.iter_mut().zip(b).enumerate() {
            let (s, c) = (pos as f32 * base.powf(-2. * i as f32 / axis as f32)).sin_cos();
            (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
        }
    }
}
struct Tower<'a> {
    engine: &'a Gemma4MoeEngine,
    eps: f32,
    clip: bool,
}
impl Tower<'_> {
    fn weight(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let st = &self.engine.safetensors;
        if st.meta(name)?.shape != shape {
            return Err(invalid());
        }
        st.read_f32_vec(name)
    }
    fn clip(&self, name: &str, part: &str, rows: &mut Rows) -> Result<()> {
        let scalar = |suffix: &str| -> Result<f32> {
            let st = &self.engine.safetensors;
            let key = format!("{name}.{part}_{suffix}");
            if !matches!(st.meta(&key)?.shape.as_slice(), [] | [1]) {
                return Err(invalid());
            }
            Ok(st.read_f32_vec(&key)?[0])
        };
        let (lo, hi) = (scalar("min")?, scalar("max")?);
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(invalid());
        }
        for v in rows.iter_mut().flatten() {
            *v = v.clamp(lo, hi)
        }
        Ok(())
    }
    fn linear(&self, name: &str, mut x: Rows, width: usize, layer: bool) -> Result<Rows> {
        let st = &self.engine.safetensors;
        let key =
            st.resolve_name(&[&format!("{name}.linear.weight"), &format!("{name}.weight")])?;
        if layer && self.clip {
            self.clip(name, "input", &mut x)?
        }
        let refs: Vec<_> = x.iter().map(Vec::as_slice).collect();
        let mut y = st.matvec_checked_batch_f32_with_pool(
            key,
            &refs,
            width,
            x[0].len(),
            Some(&self.engine.worker_pool),
            self.engine.threads,
        )?;
        if layer && self.clip {
            self.clip(name, "output", &mut y)?
        }
        Ok(y)
    }
    fn norm(&self, x: &Rows, name: &str) -> Result<Rows> {
        let w = self.weight(&format!("{name}.weight"), &[x[0].len()])?;
        x.iter().map(|r| rms_norm(r, &w, self.eps)).collect()
    }
    fn residual(&self, x: &mut Rows, delta: Rows, n: &str) -> Result<()> {
        for (a, b) in x
            .iter_mut()
            .flatten()
            .zip(self.norm(&delta, n)?.into_iter().flatten())
        {
            *a += b
        }
        Ok(())
    }
}
impl Gemma4MoeEngine {
    pub(super) fn prepare_image(
        &self,
        ids: &mut Vec<u32>,
        position: usize,
        pixels: &[f32],
    ) -> Result<Image> {
        self.prepare_image_controlled(ids, position, pixels, || Ok(()))
    }
    pub(super) fn prepare_image_controlled(&self, ids: &mut Vec<u32>, position: usize,
        pixels: &[f32], check: impl Fn() -> Result<()>) -> Result<Image> {
        check()?;
        let cfg = &self.visual_config;
        let c = cfg
            .get("vision_config")
            .filter(|c| c.as_obj().is_some())
            .ok_or_else(invalid)?;
        let h = number(c, "hidden_size", 768, 4096)?;
        let f = number(c, "intermediate_size", 3072, 16384)?;
        let n = number(c, "num_hidden_layers", 16, 64)?;
        let heads = number(c, "num_attention_heads", 12, 64)?;
        let groups = number(c, "num_key_value_heads", heads, heads)?;
        let d = number(c, "head_dim", 64, 256)?;
        let patch = number(c, "patch_size", 16, 64)?;
        let scale = number(c, "pooling_kernel_size", 3, 16)?;
        let grid = SIDE / patch;
        let positions = number(c, "position_embedding_size", 10240, 16384)?;
        if pixels.len() != SIDE * SIDE * 3
            || position > ids.len()
            || !SIDE.is_multiple_of(patch)
            || grid > 16
            || grid > positions
            || !grid.is_multiple_of(scale)
            || (grid / scale).pow(2) > 32
            || !d.is_multiple_of(4)
            || !heads.is_multiple_of(groups)
            || flag(c, "attention_bias")?
            || c.get("hidden_activation")
                .is_some_and(|v| v.as_str() != Some("gelu_pytorch_tanh"))
        {
            return Err(invalid());
        }
        let base = positive(c.get("rope_parameters").unwrap_or(c), "rope_theta", 100.)?;
        let t = Tower {
            engine: self,
            eps: positive(c, "rms_norm_eps", 1e-6)?,
            clip: flag(c, "use_clipped_linears")?,
        };
        let special =
            |key, def| number(cfg, key, def, self.config.vocab_size - 1).map(|x| x as u32);
        let (boi, img, eoi) = (
            special("boi_token_id", 255999)?,
            special("image_token_id", 258880)?,
            special("eoi_token_id", 258882)?,
        );
        if boi == img || img == eoi || boi == eoi {
            return Err(invalid());
        }
        let root = "model.vision_tower";
        let mut tiles = Vec::new();
        for y in 0..grid {
            for x in 0..grid {
                let mut row = Vec::with_capacity(patch * patch * 3);
                for dy in 0..patch {
                    let i = ((y * patch + dy) * SIDE + x * patch) * 3;
                    row.extend_from_slice(&pixels[i..i + patch * 3]);
                }
                tiles.push(row)
            }
        }
        let mut x = t.linear(
            &format!("{root}.patch_embedder.input_proj"),
            tiles,
            h,
            false,
        )?;
        let table = t.weight(
            &format!("{root}.patch_embedder.position_embedding_table"),
            &[2, positions, h],
        )?;
        for (i, row) in x.iter_mut().enumerate() {
            for (j, a) in row.iter_mut().enumerate() {
                *a += table[(i % grid) * h + j] + table[(positions + i / grid) * h + j];
            }
        }
        drop(table);
        for l in 0..n {
            check()?;
            let layer = format!("{root}.encoder.layers.{l}");
            let a = format!("{layer}.self_attn");
            let input = t.norm(&x, &format!("{layer}.input_layernorm"))?;
            let projected = |kind: &str, count: usize| -> Result<Rows> {
                let mut rows =
                    t.linear(&format!("{a}.{kind}_proj"), input.clone(), count * d, true)?;
                let weight = if kind == "v" {
                    None
                } else {
                    Some(t.weight(&format!("{a}.{kind}_norm.weight"), &[d])?)
                };
                for (i, row) in rows.iter_mut().enumerate() {
                    for head in row.chunks_exact_mut(d) {
                        if let Some(w) = &weight {
                            let norm = rms_norm(head, w, t.eps)?;
                            head.copy_from_slice(&norm);
                            rope(head, i % grid, i / grid, base);
                        } else {
                            let norm = rms_norm_no_scale(head, t.eps);
                            head.copy_from_slice(&norm)
                        }
                    }
                }
                Ok(rows)
            };
            let q = projected("q", heads)?;
            let k = projected("k", groups)?;
            let v = projected("v", groups)?;
            let mut out = vec![vec![0.; heads * d]; x.len()];
            let mut scores = vec![0.; x.len()];
            for (query, row) in q.iter().zip(&mut out) {
                for (idx, head) in query.chunks_exact(d).enumerate() {
                    let off = idx / (heads / groups) * d;
                    for (s, key) in scores.iter_mut().zip(&k) {
                        *s = head
                            .iter()
                            .zip(&key[off..off + d])
                            .map(|(a, b)| a * b)
                            .sum()
                    }
                    softmax_inplace(&mut scores);
                    for (prob, val) in scores.iter().zip(&v) {
                        for (dst, src) in row[idx * d..(idx + 1) * d]
                            .iter_mut()
                            .zip(&val[off..off + d])
                        {
                            *dst += prob * src
                        }
                    }
                }
            }
            t.residual(
                &mut x,
                t.linear(&format!("{a}.o_proj"), out, h, true)?,
                &format!("{layer}.post_attention_layernorm"),
            )?;
            let z = t.norm(&x, &format!("{layer}.pre_feedforward_layernorm"))?;
            let mut gate = t.linear(&format!("{layer}.mlp.gate_proj"), z.clone(), f, true)?;
            let up = t.linear(&format!("{layer}.mlp.up_proj"), z, f, true)?;
            for (g, u) in gate.iter_mut().flatten().zip(up.into_iter().flatten()) {
                *g = 0.5 * *g * (1. + (0.7978846 * (*g + 0.044715 * g.powi(3))).tanh()) * u;
            }
            t.residual(
                &mut x,
                t.linear(&format!("{layer}.mlp.down_proj"), gate, h, true)?,
                &format!("{layer}.post_feedforward_layernorm"),
            )?;
        }
        let mut pooled = vec![vec![0.; h]; (grid / scale).pow(2)];
        for (i, row) in x.iter().enumerate() {
            let p = i / grid / scale * (grid / scale) + (i % grid) / scale;
            for (a, b) in pooled[p].iter_mut().zip(row) {
                *a += b
            }
        }
        let factor = (h as f32).sqrt() / (scale * scale) as f32;
        for a in pooled.iter_mut().flatten() {
            *a *= factor
        }
        if flag(c, "standardize")? {
            let bias = t.weight(&format!("{root}.std_bias"), &[h])?;
            let std = t.weight(&format!("{root}.std_scale"), &[h])?;
            for row in &mut pooled {
                for (i, a) in row.iter_mut().enumerate() {
                    *a = (*a - bias[i]) * std[i]
                }
            }
        }
        let norm = pooled.iter().map(|r| rms_norm_no_scale(r, t.eps)).collect();
        let rows = t.linear(
            "model.embed_vision.embedding_projection",
            norm,
            self.config.hidden_size,
            false,
        )?;
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        ids.splice(
            position..position,
            std::iter::once(boi)
                .chain(std::iter::repeat_n(img, rows.len()))
                .chain([eoi]),
        );
        let bidirectional = cfg
            .get("text_config")
            .and_then(|v| v.get("use_bidirectional_attention"))
            .or_else(|| cfg.get("use_bidirectional_attention"))
            .and_then(JsonValue::as_str)
            == Some("vision");
        Ok(Image {
            start: position + 1,
            rows,
            bidirectional,
        })
    }
}
