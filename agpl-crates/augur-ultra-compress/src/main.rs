// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

use augur_ultra_compress::awht156::{decode_expert, pack_and_verify_expert_cosine, ExpertPackSpec};
use augur_ultra_compress::kivi_kv::{kv_footprint_bytes_for_26b, KiviLayerCache, KvQuantMode};
use augur_ultra_compress::quant_moe::matvec_packed;
use augur_ultra_compress::ModelGeometry26B;
use std::process;

fn print_help() {
    println!(
        "augur-ultra-compress 0.6.0 (AGPL-3.0-only)\n\
         Usage:\n  \
           augur-ultra-compress --help\n  \
           augur-ultra-compress selftest"
    );
}

fn run_selftest() -> Result<(), String> {
    let geom = ModelGeometry26B::gemma4_26b_a4b();
    let uniform_q4 = geom.footprint_bytes_uniform_q4();
    let comp = geom.footprint_bytes_compressed(0.08, 4.5, 1.5625, 114_100_000);
    let fp16_128k = kv_footprint_bytes_for_26b(&geom, 131_072, KvQuantMode::Fp16, true);
    let k2_128k = kv_footprint_bytes_for_26b(&geom, 131_072, KvQuantMode::KiviQ2, true);

    let (hidden, moe_inter) = (704usize, 704usize);
    let g_w: Vec<f32> = (0..moe_inter * hidden)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.02)
        .collect();
    let u_w = g_w.clone();
    let d_w: Vec<f32> = (0..hidden * moe_inter)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.02)
        .collect();
    let (blob, cos) = pack_and_verify_expert_cosine(
        &ExpertPackSpec {
            layer: 0,
            expert: 7,
            hidden,
            moe_inter,
            gate: &g_w,
            up: &u_w,
            down: &d_w,
        },
        0.84,
    )
    .map_err(|e| e.to_string())?;
    let dec = decode_expert(&blob, hidden, moe_inter).map_err(|e| e.to_string())?;
    let y = matvec_packed(&dec.down, &vec![0.1f32; moe_inter]);
    if y.len() != hidden || !y.iter().all(|v| v.is_finite()) {
        return Err("non-finite matvec output".to_string());
    }

    let mut kivi = KiviLayerCache::new(64, 4, KvQuantMode::KiviQ2);
    for t in 0..140usize {
        let k: Vec<f32> = (0..64).map(|c| ((t + c) % 11) as f32 * 0.1).collect();
        let v: Vec<f32> = (0..64).map(|c| ((t * 3 + c) % 9) as f32 * 0.1).collect();
        kivi.append(&k, &v);
    }
    kivi.truncate(72);
    let (ks, vs) = kivi.unpack_range(0, 72);
    if kivi.total_tokens != 72 || ks.len() != 72 * 64 || vs.len() != 72 * 64 {
        return Err("KIVI truncate/unpack mismatch".to_string());
    }

    println!(
        "AUGUR_ULTRA_COMPRESS_SELFTEST_PASS q4_bytes={} comp_bytes={} fp16_128k={} k2_128k={} awht_blob={} worst_cos={:.4}",
        uniform_q4, comp, fp16_128k, k2_128k, blob.len(), cos
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("--help" | "-h") => print_help(),
        Some("selftest") => {
            if let Err(err) = run_selftest() {
                eprintln!("SELFTEST_FAIL: {err}");
                process::exit(1);
            }
        }
        Some(other) => {
            eprintln!("unknown argument: {other}");
            print_help();
            process::exit(2);
        }
    }
}
