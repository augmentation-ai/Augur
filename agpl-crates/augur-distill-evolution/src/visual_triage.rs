// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Deterministic RGBA Edge Visual-Triage Engine (generic, zero external dependencies).
//! Detects `black_frame`, `hud_clipping_or_overbright`, `luminance_spike`, and
//! `terrain_hole_or_void` anomalies and produces a normalized `48`-dim spatial embedding.

use crate::crypto::sha256_hex;

pub const MAX_FRAME_DIM: usize = 4096;
pub const MAX_RGBA_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct VisualTriageReport {
    pub width: usize,
    pub height: usize,
    pub frame_sha256: String,
    pub anomalies: Vec<&'static str>,
    pub severity: &'static str,
    pub black_ratio: f32,
    pub border_clip_ratio: f32,
    pub luma_spike_delta: f32,
    pub flat_void_ratio: f32,
    pub mean_luma: f32,
    pub embedding_48: Vec<f32>,
}

#[inline]
fn luma(r: u8, g: u8, b: u8) -> f32 {
    (0.2126 * (r as f32) + 0.7152 * (g as f32) + 0.0722 * (b as f32)) / 255.0
}

pub fn triage_rgba_frame(
    width: usize,
    height: usize,
    rgba: &[u8],
) -> Result<VisualTriageReport, &'static str> {
    if width == 0 || height == 0 || width > MAX_FRAME_DIM || height > MAX_FRAME_DIM {
        return Err("invalid frame dimensions");
    }
    let expect_len = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(4))
        .ok_or("frame dimension overflow")?;
    if expect_len > MAX_RGBA_BYTES || rgba.len() != expect_len {
        return Err("RGBA payload size mismatch or exceeds 16 MiB bound");
    }

    let n_px = width * height;
    let frame_sha256 = sha256_hex(rgba);

    let mut lumas = Vec::with_capacity(n_px);
    let mut dark_count = 0usize;
    let mut border_count = 0usize;
    let mut border_clip_count = 0usize;
    let mut luma_sum = 0.0f64;
    let mut hist16 = [0.0f32; 16];
    let mut grid4x4 = [0.0f32; 16];
    let mut grid4x4_cnt = [0usize; 16];
    let mut rgb_acc = [0.0f64; 3];

    for y in 0..height {
        for x in 0..width {
            let off = (y * width + x) * 4;
            let (r, g, b) = (rgba[off], rgba[off + 1], rgba[off + 2]);
            let y_val = luma(r, g, b);
            lumas.push(y_val);
            luma_sum += y_val as f64;
            rgb_acc[0] += (r as f64) / 255.0;
            rgb_acc[1] += (g as f64) / 255.0;
            rgb_acc[2] += (b as f64) / 255.0;

            if y_val < 0.03 {
                dark_count += 1;
            }
            let is_border = x < 2 || y < 2 || x + 2 >= width || y + 2 >= height;
            if is_border {
                border_count += 1;
                if y_val >= 0.97 {
                    border_clip_count += 1;
                }
            }

            let bin = ((y_val * 15.999) as usize).min(15);
            hist16[bin] += 1.0;

            let gx = (x * 4 / width).min(3);
            let gy = (y * 4 / height).min(3);
            let gidx = gy * 4 + gx;
            grid4x4[gidx] += y_val;
            grid4x4_cnt[gidx] += 1;
        }
    }

    let mean_luma = (luma_sum / (n_px as f64)) as f32;
    let black_ratio = (dark_count as f32) / (n_px as f32);
    let border_clip_ratio = if border_count > 0 {
        (border_clip_count as f32) / (border_count as f32)
    } else {
        0.0
    };

    let mut grid_means = [0.0f32; 16];
    for i in 0..16 {
        grid_means[i] = if grid4x4_cnt[i] > 0 {
            grid4x4[i] / (grid4x4_cnt[i] as f32)
        } else {
            mean_luma
        };
    }
    let mut sorted_gm = grid_means;
    sorted_gm.sort_by(f32::total_cmp);
    let median_gm = sorted_gm[8];
    let luma_spike_delta = grid_means
        .iter()
        .fold(0.0f32, |acc, &v| acc.max((v - median_gm).abs()));

    let mut total_tiles = 0usize;
    let mut flat_nonblack_tiles = 0usize;
    let mut edge_bins = [0.0f32; 12];
    for ty in (0..height.saturating_sub(1)).step_by(2) {
        for tx in (0..width.saturating_sub(1)).step_by(2) {
            let a = lumas[ty * width + tx];
            let b = lumas[ty * width + tx + 1];
            let c = lumas[(ty + 1) * width + tx];
            let d = lumas[(ty + 1) * width + tx + 1];
            let mu = 0.25 * (a + b + c + d);
            let var = 0.25
                * ((a - mu).powi(2) + (b - mu).powi(2) + (c - mu).powi(2) + (d - mu).powi(2));
            let grad = (a - b).abs() + (a - c).abs();
            total_tiles += 1;
            if mu >= 0.05 && var <= 0.0005 {
                flat_nonblack_tiles += 1;
            }
            let ebin = ((grad * 5.99) as usize).min(11);
            edge_bins[ebin] += 1.0;
        }
    }
    let flat_void_ratio = if total_tiles > 0 {
        (flat_nonblack_tiles as f32) / (total_tiles as f32)
    } else {
        0.0
    };

    let mut anomalies = Vec::new();
    if black_ratio >= 0.85 {
        anomalies.push("black_frame");
    }
    if border_clip_ratio >= 0.60 || (mean_luma >= 0.90 && luma_spike_delta < 0.10) {
        anomalies.push("hud_clipping_or_overbright");
    }
    if luma_spike_delta >= 0.65 {
        anomalies.push("luminance_spike");
    }
    if flat_void_ratio >= 0.75 && black_ratio < 0.85 {
        anomalies.push("terrain_hole_or_void");
    }

    let severity = if anomalies
        .iter()
        .any(|&a| a == "black_frame" || a == "terrain_hole_or_void")
    {
        "P1"
    } else if !anomalies.is_empty() {
        "P2"
    } else {
        "OK"
    };

    let mut emb = Vec::with_capacity(48);
    for h in hist16 {
        emb.push(h / (n_px as f32));
    }
    emb.extend_from_slice(&grid_means);
    emb.push((rgb_acc[0] / (n_px as f64)) as f32);
    emb.push((rgb_acc[1] / (n_px as f64)) as f32);
    emb.push((rgb_acc[2] / (n_px as f64)) as f32);
    emb.push(mean_luma);
    let tile_den = total_tiles.max(1) as f32;
    for eb in edge_bins {
        emb.push(eb / tile_den);
    }
    let norm = emb
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt()
        .max(1e-9) as f32;
    for v in &mut emb {
        *v /= norm;
    }

    Ok(VisualTriageReport {
        width,
        height,
        frame_sha256,
        anomalies,
        severity,
        black_ratio,
        border_clip_ratio,
        luma_spike_delta,
        flat_void_ratio,
        mean_luma,
        embedding_48: emb,
    })
}
