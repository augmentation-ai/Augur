// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

use augur_ultra_compress::awht156::{
    cosine_similarity, decode_expert, encode_expert, pack_and_verify_expert_cosine, ExpertPackSpec,
};
use augur_ultra_compress::kivi_kv::{kv_footprint_bytes_for_26b, KiviLayerCache, KvQuantMode};
use augur_ultra_compress::quant_moe::{
    dequantize_matrix, fwht_block_32, fwht_transform_vec, matvec_packed, quantize_matrix,
    CalibStats, QuantTier,
};
use augur_ultra_compress::ModelGeometry26B;

#[test]
fn test_wht_orthogonality_superblock_704_alignment_and_26b_footprint() {
    let geom = ModelGeometry26B::gemma4_26b_a4b();
    let q4_bytes = geom.footprint_bytes_uniform_q4();
    let comp = geom.footprint_bytes_compressed(0.08, 4.5, 1.5625, 114_100_000);
    assert!(q4_bytes > 14_000_000_000 && q4_bytes < 17_000_000_000, "q4={q4_bytes}");
    assert!((6_000_000_000..=6_600_000_000).contains(&comp), "comp={comp}");

    // H_32 orthogonality preserves dot products & norms
    let a: [f32; 32] = std::array::from_fn(|i| ((i as f32) - 15.5) * 0.25);
    let b: [f32; 32] = std::array::from_fn(|i| (((i * 7) % 19) as f32 - 9.0) * 0.3);
    let raw_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    let mut wa = a;
    let mut wb = b;
    fwht_block_32(&mut wa, 0x12345);
    fwht_block_32(&mut wb, 0x12345);
    let wht_dot: f32 = wa.iter().zip(&wb).map(|(x, y)| x * y).sum();
    assert!((raw_dot - wht_dot).abs() < 1e-3, "raw={raw_dot} wht={wht_dot}");

    // Super-block (256) alignment for non-256-multiple dims (cols=704 -> padded=768)
    let cols = 704usize;
    let x_704: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let x_wht = fwht_transform_vec(&x_704, 77);
    assert_eq!(x_wht.len(), 768);
    assert!(x_wht[704..768].iter().all(|&v| v == 0.0));

    let rows = 128usize;
    let mut s = 77u64;
    let mut w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let dir_sign = if r % 2 == 0 { 1.0f32 } else { -1.0f32 };
        for c in 0..cols {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32) - 0.5;
            w[r * cols + c] = dir_sign * 0.09 * x_704[c] + u * 0.10;
        }
    }
    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        y_ref[r] = w[r * cols..(r + 1) * cols].iter().zip(&x_704).map(|(a, b)| a * b).sum();
    }

    for (tier, max_bpw, min_w_cos, min_y_cos) in [
        (QuantTier::Q4_0, 4.6, 0.99, 0.97),
        (QuantTier::WhtQ2_25, 2.5, 0.94, 0.94),
        (QuantTier::WhtQ1_75, 2.0, 0.88, 0.92),
        (QuantTier::WhtQ1_56, 1.8, 0.84, 0.88),
    ] {
        let pm = quantize_matrix(&w, rows, cols, tier, 999, None);
        assert!(pm.effective_bpw() <= max_bpw, "tier={tier:?} bpw={}", pm.effective_bpw());
        let y_q = matvec_packed(&pm, &x_704);
        assert!(cosine_similarity(&y_ref, &y_q) >= min_y_cos);
        assert!(cosine_similarity(&w, &dequantize_matrix(&pm)) >= min_w_cos);
    }

    let mut cal = CalibStats::new(2, 16, cols);
    for _ in 0..10 {
        cal.observe_trace(0, &[2, 11], &x_704);
    }
    let tiers = cal.assign_expert_tiers(0, 0.125, QuantTier::WhtQ1_56);
    assert_eq!(tiers[2], QuantTier::Q4_0);
    assert_eq!(tiers[11], QuantTier::Q4_0);
    assert_eq!(tiers[0], QuantTier::WhtQ1_56);
}

#[test]
fn test_awht156_26b_704x2816_pack_unpack_cosine_and_fail_closed_tamper() {
    let hidden = 2816usize;
    let moe_inter = 704usize;
    let g_w: Vec<f32> = (0..moe_inter * hidden)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.02)
        .collect();
    let u_w = g_w.clone();
    let d_w: Vec<f32> = (0..hidden * moe_inter)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.02)
        .collect();

    let (blob, worst_cos) = pack_and_verify_expert_cosine(
        &ExpertPackSpec {
            layer: 29,
            expert: 127,
            hidden,
            moe_inter,
            gate: &g_w,
            up: &u_w,
            down: &d_w,
        },
        0.84,
    )
    .unwrap();
    assert!(worst_cos >= 0.84, "worst_cos={worst_cos}");
    assert!(blob.len() < 1_250_000, "unexpected blob len={}", blob.len());

    let dec = decode_expert(&blob, hidden, moe_inter).unwrap();
    assert_eq!((dec.layer, dec.expert), (29, 127));
    assert_eq!(dec.down.padded_cols, 768);
    let y_down = matvec_packed(&dec.down, &vec![0.1f32; moe_inter]);
    assert_eq!(y_down.len(), hidden);
    assert!(y_down.iter().all(|v| v.is_finite()));

    let mut tampered = blob.clone();
    tampered[60] ^= 0xff;
    assert_eq!(
        decode_expert(&tampered, hidden, moe_inter).err(),
        Some("AWHT156 SHA-256 footer mismatch")
    );
    assert_eq!(
        decode_expert(&blob[..40], hidden, moe_inter).err(),
        Some("truncated AWHT156 pack")
    );
    assert_eq!(
        decode_expert(&blob, hidden + 32, moe_inter).err(),
        Some("AWHT156 model geometry mismatch")
    );
    let mut bad_magic = blob.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_expert(&bad_magic, hidden, moe_inter).err(),
        Some("invalid AWHT156 magic")
    );

    // Ensure raw encode_expert also roundtrips identically
    let re = encode_expert(29, 127, hidden as u32, moe_inter as u32, &dec.gate, &dec.up, &dec.down);
    assert_eq!(re, blob);
}

#[test]
fn test_kivi_128k_ram_budget_attention_parity_and_truncate_unpack_range() {
    let geom = ModelGeometry26B::gemma4_26b_a4b();
    let fp16_128k = kv_footprint_bytes_for_26b(&geom, 131_072, KvQuantMode::Fp16, true);
    let q4_128k = kv_footprint_bytes_for_26b(&geom, 131_072, KvQuantMode::KiviQ4, true);
    let q2_128k = kv_footprint_bytes_for_26b(&geom, 131_072, KvQuantMode::KiviQ2, true);
    assert!(fp16_128k > 2_800_000_000 && fp16_128k < 3_100_000_000);
    assert!(q4_128k < 850_000_000 && q2_128k < 420_000_000);
    assert!(fp16_128k / q2_128k >= 7);

    let dim = 64usize;
    let mut fp_asym = KiviLayerCache::new(dim, 8, KvQuantMode::Fp16);
    let mut k2_asym = KiviLayerCache::new(dim, 8, KvQuantMode::KiviQ2);
    for t in 0..72usize {
        let k: Vec<f32> = if t < 64 {
            (0..dim).map(|c| -6.0 + (((t + c) % 10) as f32) * 0.1).collect()
        } else {
            (0..dim).map(|c| (((t + c) % 5) as f32) * 0.05).collect()
        };
        let v: Vec<f32> = if t < 64 { vec![1.0; dim] } else { vec![-1.0; dim] };
        fp_asym.append(&k, &v);
        k2_asym.append(&k, &v);
    }
    let q_asym = vec![0.4f32; dim];
    assert!(cosine_similarity(&fp_asym.attention(&q_asym), &k2_asym.attention(&q_asym)) > 0.99);

    let mut kivi = KiviLayerCache::new(dim, 4, KvQuantMode::KiviQ4);
    for t in 0..145usize {
        let k: Vec<f32> = (0..dim).map(|c| (t as f32) * 0.01 + ((c % 7) as f32 - 3.0) * 0.2).collect();
        let v: Vec<f32> = (0..dim).map(|c| ((t + c) % 11) as f32 * 0.1).collect();
        kivi.append(&k, &v);
    }
    assert_eq!(kivi.total_tokens, 145);
    let before = kivi.unpack_range(0, 75);
    kivi.truncate(75);
    assert_eq!(kivi.total_tokens, 75);
    let after = kivi.unpack_range(0, 75);
    assert_eq!(before.0.len(), after.0.len());
    assert!(cosine_similarity(&before.0, &after.0) > 0.9999);
    kivi.truncate(2);
    assert_eq!(kivi.total_tokens, 2);
}
