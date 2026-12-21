// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! CLI & benchmark utility for `augur-neuron-index` (`bench`, `inspect`, `verify`).

use augur_neuron_index::checksum::{hex_digest, sha256};
use augur_neuron_index::format::IndexError;
use augur_neuron_index::{
    cosine_similarity, ffn_dense_into, ffn_sparse_into, load_index_file, max_abs_diff,
    predict_active_rows, ActivationKind, FfnWeightsRef, HeatmapTrainer,
};
use std::path::Path;
use std::process;
use std::time::Instant;

struct BenchConfig {
    hidden_dim: usize,
    ffn_dim: usize,
    active_rows: usize,
    iters: usize,
}

fn parse_usize_flag(val: Option<String>, min_v: usize, max_v: usize, name: &'static str) -> augur_neuron_index::Result<usize> {
    let raw = val.ok_or(IndexError::InvalidArgs(name))?;
    let parsed: usize = raw.parse().map_err(|_| IndexError::InvalidArgs(name))?;
    if parsed < min_v || parsed > max_v {
        return Err(IndexError::InvalidArgs(name));
    }
    Ok(parsed)
}

fn parse_bench_args(args: &[String]) -> augur_neuron_index::Result<BenchConfig> {
    let mut cfg = BenchConfig {
        hidden_dim: 4096,
        ffn_dim: 14_336,
        active_rows: 2304, // ~16% sparsity (skips ~84% dead rows)
        iters: 5,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--hidden-dim" => {
                cfg.hidden_dim = parse_usize_flag(args.get(i + 1).cloned(), 16, 16_384, "invalid --hidden-dim")?;
                i += 2;
            }
            "--ffn-dim" => {
                cfg.ffn_dim = parse_usize_flag(args.get(i + 1).cloned(), 32, 65_536, "invalid --ffn-dim")?;
                i += 2;
            }
            "--active-rows" => {
                cfg.active_rows = parse_usize_flag(args.get(i + 1).cloned(), 1, 65_536, "invalid --active-rows")?;
                i += 2;
            }
            "--iters" => {
                cfg.iters = parse_usize_flag(args.get(i + 1).cloned(), 1, 200, "invalid --iters")?;
                i += 2;
            }
            _ => return Err(IndexError::InvalidArgs("unknown bench flag")),
        }
    }
    if cfg.active_rows > cfg.ffn_dim {
        return Err(IndexError::InvalidArgs("--active-rows exceeds --ffn-dim"));
    }
    Ok(cfg)
}

fn run_bench(cfg: &BenchConfig) -> augur_neuron_index::Result<()> {
    let h = cfg.hidden_dim;
    let f = cfg.ffn_dim;
    let active_k = cfg.active_rows;

    let mut w_gate = vec![0.0f32; h * f];
    let mut w_up = vec![0.0f32; h * f];
    let mut w_down_t = vec![0.0f32; h * f];
    let mut x = vec![0.0f32; h];

    for (idx, xv) in x.iter_mut().enumerate() {
        *xv = (((idx % 17) as f32) - 8.0) * 0.03;
    }

    // Construct Zipfian/power-law neuron rows where the hot rows dominate output energy.
    for row in 0..f {
        let hot = row < active_k;
        let row_scale = if hot {
            1.0 / ((row as f32) + 1.0).powf(0.45)
        } else {
            0.002 / ((row - active_k + 1) as f32).powf(0.6)
        };
        let off = row * h;
        for c in 0..h {
            let phase = ((row * 31 + c * 7) % 19) as f32 - 9.0;
            w_gate[off + c] = if hot {
                (if c % 17 >= 8 { 0.04 } else { -0.02 }) * row_scale
            } else {
                -0.05 * row_scale
            };
            w_up[off + c] = (phase * 0.01) * row_scale;
            w_down_t[off + c] = (((row * 13 + c * 5) % 23) as f32 - 11.0) * 0.004 * row_scale;
        }
    }

    let weights = FfnWeightsRef::new(h, f, &w_gate, &w_up, &w_down_t)?;
    let mut gate_acts = vec![0.0f32; f];
    for (row, ga) in gate_acts.iter_mut().enumerate() {
        *ga = if row < active_k {
            1.5 / ((row as f32) + 1.0).powf(0.4)
        } else {
            0.0
        };
    }

    let model_sha = sha256(b"augur-neuron-index-bench-v1");
    let hot_pct = ((active_k * 100) / f).clamp(1, 100) as u32;
    let mut trainer = HeatmapTrainer::new(model_sha, 1, h as u32, f as u32, 32_000, 8, 64, hot_pct, 0.05)?;
    trainer.observe_ffn(1, 0, &x, &gate_acts)?;
    let idx = trainer.build()?;
    let view = idx.view();

    let mut dense_out = vec![0.0f32; h];
    let mut sparse_out = vec![0.0f32; h];
    let mut full_sparse_out = vec![0.0f32; h];

    // Warmup + exact parity check at 100% density
    ffn_dense_into(&weights, &x, ActivationKind::SwiGlu, &mut dense_out)?;
    let full_rows = predict_active_rows(view, 0, 1, &x, f, f)?;
    ffn_sparse_into(&weights, &x, &full_rows, ActivationKind::SwiGlu, &mut full_sparse_out)?;
    let max_abs_diff_full = max_abs_diff(&dense_out, &full_sparse_out)?;

    let active = predict_active_rows(view, 0, 1, &x, active_k, active_k)?;
    ffn_sparse_into(&weights, &x, &active, ActivationKind::SwiGlu, &mut sparse_out)?;

    let t0 = Instant::now();
    for _ in 0..cfg.iters {
        ffn_dense_into(&weights, &x, ActivationKind::SwiGlu, &mut dense_out)?;
    }
    let dense_ms = t0.elapsed().as_secs_f64() * 1000.0 / (cfg.iters as f64);

    let t1 = Instant::now();
    for _ in 0..cfg.iters {
        let rows = predict_active_rows(view, 0, 1, &x, active_k, active_k)?;
        ffn_sparse_into(&weights, &x, &rows, ActivationKind::SwiGlu, &mut sparse_out)?;
    }
    let sparse_ms = t1.elapsed().as_secs_f64() * 1000.0 / (cfg.iters as f64);
    let speedup = dense_ms / sparse_ms.max(1e-9);
    let cos = cosine_similarity(&dense_out, &sparse_out)?;

    println!(
        "{{\"hidden_dim\":{},\"ffn_dim\":{},\"active_rows\":{},\"density_pct\":{:.2},\"iters\":{},\"dense_ms\":{:.3},\"sparse_ms\":{:.3},\"speedup\":{:.2},\"cosine_similarity\":{:.6},\"max_abs_diff_full\":{:.9}}}",
        h,
        f,
        active.len(),
        (active.len() as f64) * 100.0 / (f as f64),
        cfg.iters,
        dense_ms,
        sparse_ms,
        speedup,
        cos,
        max_abs_diff_full,
    );
    Ok(())
}

fn print_index_summary(path: &Path, verified_only: bool) -> augur_neuron_index::Result<()> {
    let idx = load_index_file(path, None)?;
    let view = idx.view();
    let hdr = view.header();
    let payload_sha = idx.file_sha256();
    println!(
        "{{\"status\":\"ok\",\"verified\":{},\"version\":{},\"bytes\":{},\"num_layers\":{},\"hidden_dim\":{},\"ffn_dim\":{},\"vocab_size\":{},\"rank\":{},\"num_domains\":{},\"max_shortlist_k\":{},\"model_sha256\":\"{}\",\"trailer_sha256\":\"{}\"}}",
        verified_only,
        hdr.version,
        view.total_bytes(),
        hdr.num_layers,
        hdr.hidden_dim,
        hdr.ffn_dim,
        hdr.vocab_size,
        hdr.rank,
        hdr.num_domains,
        hdr.max_shortlist_k,
        hex_digest(&hdr.model_sha256),
        hex_digest(&payload_sha),
    );
    Ok(())
}

fn dispatch() -> augur_neuron_index::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err(IndexError::InvalidArgs("usage: augur-neuron-index <bench|inspect|verify> ..."));
    }
    match args[0].as_str() {
        "bench" => {
            let cfg = parse_bench_args(&args[1..])?;
            run_bench(&cfg)
        }
        "inspect" => {
            if args.len() != 2 {
                return Err(IndexError::InvalidArgs("usage: augur-neuron-index inspect <file>"));
            }
            print_index_summary(Path::new(&args[1]), false)
        }
        "verify" => {
            if args.len() != 2 {
                return Err(IndexError::InvalidArgs("usage: augur-neuron-index verify <file>"));
            }
            print_index_summary(Path::new(&args[1]), true)
        }
        _ => Err(IndexError::InvalidArgs("unknown subcommand (expected bench, inspect, or verify)")),
    }
}

fn main() {
    if let Err(err) = dispatch() {
        eprintln!("ERROR: {err}");
        process::exit(2);
    }
}
