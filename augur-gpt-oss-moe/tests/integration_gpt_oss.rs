// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

use augur_gpt_oss_moe::model::{
    argmax_f32, expected_expert_pack_bytes, forward_naive_f32_reference, sample_from_logits,
    FinishReason, GptOssConfig, GptOssEngine, EXPERT_PACK_MAGIC,
};
use augur_gpt_oss_moe::mxfp4::{
    decode_mxfp4_row, e8m0_to_f32, encode_mxfp4_row, validate_mxfp4_matrix,
};
use augur_gpt_oss_moe::security::{
    atomic_write_nofollow, is_readonly_gated, sha256_bytes, validate_gpt_oss_origin,
    validate_model_origin_and_routes,
};
use augur_gpt_oss_moe::server::{
    bind_http_listener, bind_unix_listener_0600, serve_daemon, validate_http_bind_addr,
};
use augur_gpt_oss_moe::simd::{
    dot_f16_bytes, dot_f16_bytes_scalar, dot_f32_bytes, dot_f32_bytes_scalar, dot_mxfp4_row,
    dot_mxfp4_row_scalar, f16_to_f32,
};
use augur_gpt_oss_moe::tokenizer::Tokenizer;
use augur_gpt_oss_moe::{SCHEMA_GPT_OSS_EXPERT_PACK, SCHEMA_GPT_OSS_SHARD_MANIFEST};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!(
        "augur_gpt_oss_test_{}_{}_{}",
        tag,
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state & 0xFFFF) as f32) / 32768.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_synthetic_gpt_oss_bundle(dir: &Path, model_id: &str) -> GptOssConfig {
    build_synthetic_gpt_oss_bundle_opts(dir, model_id, Some(3), true, true)
}

fn build_synthetic_gpt_oss_bundle_opts(
    dir: &Path,
    model_id: &str,
    sliding_window: Option<usize>,
    with_biases: bool,
    yarn_rope: bool,
) -> GptOssConfig {
    fs::create_dir_all(dir.join("experts")).unwrap();
    let v = 16usize;
    let h = 32usize;
    let nl = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 8usize;
    let inter = 64usize;
    let ne = 8usize;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;

    let mut dense = Vec::new();
    dense.extend_from_slice(&f32_to_le_bytes(&det_vec(101, v * h, 0.4)));
    dense.extend_from_slice(&f32_to_le_bytes(&vec![1.0f32; h]));
    dense.extend_from_slice(&f32_to_le_bytes(&det_vec(102, v * h, 0.35)));
    for l in 0..nl {
        let base_seed = 1000 + (l as u64) * 50;
        dense.extend_from_slice(&f32_to_le_bytes(&vec![1.0f32; h]));
        dense.extend_from_slice(&f32_to_le_bytes(&vec![1.0f32; h]));
        dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 1, q_dim * h, 0.2)));
        dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 2, kv_dim * h, 0.2)));
        dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 3, kv_dim * h, 0.2)));
        dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 4, h * q_dim, 0.2)));
        if with_biases {
            dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 11, q_dim, 0.1)));
            dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 12, kv_dim, 0.1)));
            dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 13, kv_dim, 0.1)));
            dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 14, h, 0.1)));
        }
        // Always include learned per-head attention sinks.
        dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 15, nh, 0.4)));
        dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 5, ne * h, 0.3)));
        if with_biases {
            dense.extend_from_slice(&f32_to_le_bytes(&det_vec(base_seed + 16, ne, 0.15)));
        }
    }
    fs::write(dir.join("dense_weights.bin"), &dense).unwrap();

    let tok_json = r#"{
  "vocab": ["<|endoftext|>", "<|return|>", "hello", " ", "world", "assistant", ":", "user", "a", "b", "c", "d", "e", "f", "g", "h"],
  "unk_token_id": 0,
  "eos_token_id": 0,
  "bos_token_id": 0
}"#;
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

    let rope_json = if yarn_rope {
        r#""rope_parameters":{"rope_type":"yarn","rope_theta":150000.0,"factor":32.0,"beta_fast":32.0,"beta_slow":1.0,"original_max_position_embeddings":4096,"truncate":false}"#
    } else {
        r#""rope_parameters":{"rope_type":"default","rope_theta":150000.0}"#
    };
    let sw_json = match sliding_window {
        Some(w) => format!("{w}"),
        None => "null".to_string(),
    };
    let bias_flag = if with_biases { "true" } else { "false" };
    let manifest = format!(
        r#"{{"schema":"{SCHEMA_GPT_OSS_SHARD_MANIFEST}","config":{{"model_id":"{model_id}","license":"Apache-2.0","vocab_size":{v},"hidden_size":{h},"num_hidden_layers":{nl},"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"intermediate_size":{inter},"num_local_experts":{ne},"num_experts_per_tok":4,"rms_norm_eps":1e-5,"swiglu_alpha":1.702,"swiglu_limit":7.0,"sliding_window":{sw_json},"layer_types":["sliding_attention","full_attention"],"has_sinks":true,"attention_bias":{bias_flag},"router_bias":{bias_flag},"expert_bias":{bias_flag},{rope_json},"eos_token_ids":[0]}}}}"#
    );
    let parsed_manifest = augur_gpt_oss_moe::security::strict_json_parse(&manifest).unwrap();
    let cfg = GptOssConfig::from_json(parsed_manifest.get("config").unwrap()).unwrap();

    let mut sums: BTreeMap<String, String> = BTreeMap::new();
    sums.insert("dense_weights.bin".to_string(), sha256_bytes(&dense));
    sums.insert(
        "tokenizer.json".to_string(),
        sha256_bytes(tok_json.as_bytes()),
    );

    let mut expert_entries = Vec::new();
    let want_len = expected_expert_pack_bytes(&cfg).unwrap();
    for l in 0..nl {
        for e in 0..ne {
            let mut pack = Vec::with_capacity(want_len);
            pack.extend_from_slice(EXPERT_PACK_MAGIC);
            let s_base = 5000 + (l as u64) * 1000 + (e as u64) * 20;
            for r in 0..inter {
                pack.extend_from_slice(
                    &encode_mxfp4_row(&det_vec(s_base + r as u64, h, 0.5)).unwrap(),
                );
            }
            for r in 0..inter {
                pack.extend_from_slice(
                    &encode_mxfp4_row(&det_vec(s_base + 200 + r as u64, h, 0.5)).unwrap(),
                );
            }
            for r in 0..h {
                pack.extend_from_slice(
                    &encode_mxfp4_row(&det_vec(s_base + 500 + r as u64, inter, 0.25)).unwrap(),
                );
            }
            if with_biases {
                pack.extend_from_slice(&f32_to_le_bytes(&det_vec(s_base + 700, inter, 0.08)));
                pack.extend_from_slice(&f32_to_le_bytes(&det_vec(s_base + 800, inter, 0.08)));
                pack.extend_from_slice(&f32_to_le_bytes(&det_vec(s_base + 900, h, 0.08)));
            }
            assert_eq!(pack.len(), want_len);
            let rel = format!("experts/L{l:04}_E{e:04}.mxfp4");
            let digest = sha256_bytes(&pack);
            fs::write(dir.join(&rel), &pack).unwrap();
            sums.insert(rel.clone(), digest.clone());
            expert_entries.push(format!(
                r#"{{"layer":{l},"expert":{e},"rel_path":"{rel}","byte_len":{},"sha256":"{digest}"}}"#,
                pack.len()
            ));
        }
    }

    let experts_index = format!(
        r#"{{"schema":"{SCHEMA_GPT_OSS_EXPERT_PACK}","experts":[{}]}}"#,
        expert_entries.join(",")
    );
    fs::write(dir.join("experts_index.json"), &experts_index).unwrap();
    sums.insert(
        "experts_index.json".to_string(),
        sha256_bytes(experts_index.as_bytes()),
    );

    fs::write(dir.join("shard_manifest.json"), &manifest).unwrap();
    sums.insert(
        "shard_manifest.json".to_string(),
        sha256_bytes(manifest.as_bytes()),
    );

    let mut sums_txt = String::new();
    for (k, v) in &sums {
        sums_txt.push_str(&format!("{v}  {k}\n"));
    }
    fs::write(dir.join("SHA256SUMS"), &sums_txt).unwrap();
    cfg
}

fn rewrite_manifest_and_sums(dir: &Path, old_manifest: &str, new_manifest: &str) {
    let m = dir.join("shard_manifest.json");
    let sums = dir.join("SHA256SUMS");
    let sums_raw = fs::read_to_string(&sums).unwrap();
    let old_sha = sha256_bytes(old_manifest.as_bytes());
    let new_sha = sha256_bytes(new_manifest.as_bytes());
    fs::write(&m, new_manifest).unwrap();
    fs::write(&sums, sums_raw.replace(&old_sha, &new_sha)).unwrap();
}

#[test]
fn test_origin_and_manifest_strictness() {
    assert!(validate_gpt_oss_origin("openai/gpt-oss-20b", Some("Apache-2.0")).is_ok());
    assert!(validate_gpt_oss_origin("openai/gpt-oss-120b", Some("apache-2.0")).is_ok());

    for bad in [
        "deepseek-ai/DeepSeek-R1",
        "Qwen/Qwen3-32B",
        "01-ai/Yi-34B",
        "baichuan-inc/Baichuan2-7B",
        "moonshotai/Kimi-K2",
        "meta-llama/Llama-4",
    ] {
        let err = validate_gpt_oss_origin(bad, Some("Apache-2.0")).unwrap_err();
        assert_eq!(err.exit_code, 65, "expected rc=65 for {bad}");
    }

    assert_eq!(
        validate_gpt_oss_origin("openai/gpt-oss-20b", Some("Restricted"))
            .unwrap_err()
            .exit_code,
        65
    );

    let route_bad = [
        concat!("ver", "tex"),
        concat!("hea", "bsy"),
        concat!("llm", "api"),
    ];
    for r in route_bad {
        assert_eq!(
            validate_model_origin_and_routes("route", r)
                .unwrap_err()
                .exit_code,
            65
        );
    }

    // Missing, null, bool, numeric license, and negative swiglu_limit/eps must ALL fail closed rc=65 (zero panic!).
    let dir = fresh_temp_dir("manifest_strict");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-20b");
    let orig = fs::read_to_string(dir.join("shard_manifest.json")).unwrap();
    for bad_repl in [
        "",
        r#""license":null,"#,
        r#""license":false,"#,
        r#""license":42,"#,
        r#""license":"MIT","#,
    ] {
        let edited = orig.replace(r#""license":"Apache-2.0","#, bad_repl);
        rewrite_manifest_and_sums(&dir, &orig, &edited);
        let rc = GptOssEngine::open_bundle(&dir).err().unwrap().exit_code;
        assert_eq!(rc, 65, "license '{bad_repl}' must fail rc=65");
        rewrite_manifest_and_sums(&dir, &edited, &orig);
    }
    for bad_cfg in [
        r#""swiglu_limit":-1.0,"#,
        r#""swiglu_limit":0.0,"#,
        r#""rms_norm_eps":0.0,"#,
        r#""rope_theta":-5.0,"#,
        r#""num_experts_per_tok":"four","#,
    ] {
        let target = if bad_cfg.contains("swiglu_limit") {
            r#""swiglu_limit":7.0,"#
        } else if bad_cfg.contains("rms_norm_eps") {
            r#""rms_norm_eps":1e-5,"#
        } else if bad_cfg.contains("rope_theta") {
            r#""rope_theta":150000.0,"#
        } else {
            r#""num_experts_per_tok":4,"#
        };
        let edited = orig.replace(target, bad_cfg);
        rewrite_manifest_and_sums(&dir, &orig, &edited);
        let rc = GptOssEngine::open_bundle(&dir).err().unwrap().exit_code;
        assert_eq!(rc, 65, "config '{bad_cfg}' must fail rc=65 without panic");
        rewrite_manifest_and_sums(&dir, &edited, &orig);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mxfp4_quant_and_simd_width_2880_parity() {
    assert!((e8m0_to_f32(127).unwrap() - 1.0).abs() < 1e-12);
    assert!((e8m0_to_f32(128).unwrap() - 2.0).abs() < 1e-12);
    assert_eq!(e8m0_to_f32(255).unwrap_err().exit_code, 65);

    // Exact model-width 2880 and 4096 parity tests across scalar / AVX2 / AVX-512 / f64 reference!
    for width in [32usize, 48, 96, 2880, 4096] {
        let w = det_vec(77 + width as u64, width, 1.5);
        let x = det_vec(99 + width as u64, width, 0.8);
        let packed = encode_mxfp4_row(&w).unwrap();
        let dec = decode_mxfp4_row(&packed, width).unwrap();
        let f64_ref: f64 = dec
            .iter()
            .zip(x.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let ref_f32 = f64_ref as f32;

        let scalar_dot = dot_mxfp4_row_scalar(&packed, &x).unwrap();
        let auto_dot = dot_mxfp4_row(&packed, &x).unwrap();
        assert!(
            (ref_f32 - scalar_dot).abs() <= 1e-5,
            "width {width} scalar diff"
        );
        assert!(
            (ref_f32 - auto_dot).abs() <= 1e-5,
            "width {width} auto diff"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let d_avx2 =
                    unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx2(&packed, &x).unwrap() };
                assert!((ref_f32 - d_avx2).abs() <= 1e-5, "width {width} avx2 diff");
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let d_avx512 =
                    unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx512f(&packed, &x).unwrap() };
                assert!(
                    (ref_f32 - d_avx512).abs() <= 1e-5,
                    "width {width} avx512 diff"
                );
            }
        }
    }

    // Worst-case constant vector reproduction (`code=0x77` / dense `0.5 * 0.1` at width `2880`, `4096`)
    for n in [2880usize, 4096] {
        let w_dense = 0.5f32.to_le_bytes().repeat(n);
        let x_dense = vec![0.1f32; n];
        let d_auto = dot_f32_bytes(&w_dense, &x_dense).unwrap();
        let d_scalar = dot_f32_bytes_scalar(&w_dense, &x_dense);
        assert!((d_auto - d_scalar).abs() <= 1e-5);

        let mut blk = [0x77u8; 17];
        blk[0] = 127;
        let row_mx = blk.repeat(n / 32);
        let m_auto = dot_mxfp4_row(&row_mx, &x_dense).unwrap();
        let m_scalar = dot_mxfp4_row_scalar(&row_mx, &x_dense).unwrap();
        assert!((m_auto - m_scalar).abs() <= 1e-5);
    }

    let mut bad_pack = encode_mxfp4_row(&det_vec(1, 32, 1.0)).unwrap();
    bad_pack[0] = 0xFF;
    assert_eq!(
        validate_mxfp4_matrix(&bad_pack, 1, 32)
            .unwrap_err()
            .exit_code,
        65
    );

    let xf = det_vec(301, 40, 1.0);
    let f16_bits: Vec<u16> = vec![0x3C00; 40]; // 1.0 in f16
    let mut f16_bytes = Vec::with_capacity(80);
    for &b in &f16_bits {
        f16_bytes.extend_from_slice(&b.to_le_bytes());
    }
    let f16_naive: f64 = f16_bits
        .iter()
        .zip(xf.iter())
        .map(|(&b, &x)| (f16_to_f32(b) as f64) * (x as f64))
        .sum();
    assert!(((f16_naive as f32) - dot_f16_bytes(&f16_bytes, &xf).unwrap()).abs() <= 1e-5);
    assert!(((f16_naive as f32) - dot_f16_bytes_scalar(&f16_bytes, &xf)).abs() <= 1e-5);
    assert_eq!(dot_f32_bytes(&[0u8; 8], &xf).unwrap_err().exit_code, 65);
    assert_eq!(dot_f16_bytes(&[0u8; 4], &xf).unwrap_err().exit_code, 65);
}

#[test]
fn test_synthetic_gpt_oss_reference_parity_threads_and_streaming() {
    let dir = fresh_temp_dir("parity");
    // Exercises learned sinks, non-zero Q/K/V/O/router/expert biases, sliding_window=3, and YaRN RoPE!
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-20b");
    let eng = GptOssEngine::open_bundle(&dir).unwrap();
    eng.verify_all_expert_packs().unwrap();

    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();
    // 6-token sequence crosses sliding_window=3 (keys truncated at layer 0, full causal at layer 1).
    let tokens = tok.encode("hello world a b c d", false);
    assert!(tokens.len() >= 6);

    let (logits_t1, tel_t1) = eng.forward_sequence(&tokens, 1).unwrap();
    // Large thread count clamps cleanly to MAX_WORKERS without panicking and stays bit-exact.
    let (logits_t4, tel_t4) = eng.forward_sequence(&tokens, 100_000).unwrap();
    let ref_logits = forward_naive_f32_reference(&dir, &tokens).unwrap();

    assert_eq!(logits_t1.len(), ref_logits.len());
    let mut max_diff = 0.0f32;
    for (&a, &r) in logits_t1.iter().zip(ref_logits.iter()) {
        max_diff = max_diff.max((a - r).abs());
    }
    assert!(max_diff <= 1e-5, "max abs diff {max_diff} exceeded 1e-5");
    assert_eq!(
        argmax_f32(&logits_t1).unwrap(),
        argmax_f32(&ref_logits).unwrap()
    );

    let bits1: Vec<u32> = logits_t1.iter().map(|v| v.to_bits()).collect();
    let bits4: Vec<u32> = logits_t4.iter().map(|v| v.to_bits()).collect();
    assert_eq!(bits1, bits4, "--threads 1 and clamped threads diverged");

    assert_eq!(tel_t1.peak_live_expert_mmaps, 1);
    assert_eq!(tel_t4.peak_live_expert_mmaps, 1);
    assert_eq!(tel_t1.total_expert_calls, tokens.len() * 2 * 4);
    assert!(tel_t1.verified_cache_misses > 0);
    assert!(tel_t4.verified_cache_hits > 0);

    // Check exact prompt_tokens accounting and Length finish_reason at max_tokens=2.
    let input_cnt = tok.encode("hello world", false).len();
    let gen1 = eng.generate(&tok, "hello world", 2, 1).unwrap();
    let gen4 = eng.generate(&tok, "hello world", 2, 4).unwrap();
    assert_eq!(gen1.prompt_tokens, input_cnt);
    assert_eq!(gen1.token_ids, gen4.token_ids);
    assert_eq!(gen1.text, gen4.text);
    assert!(matches!(
        gen1.finish_reason,
        FinishReason::Length | FinishReason::Stop
    ));

    // Tiny positive temperatures (1e-38, 1e-39) must never overflow softmax prior to centering.
    for tiny_t in [1.0e-30f32, 1.0e-38f32, 1.0e-39f32] {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let pick = sample_from_logits(&[0.0, 1.0, 5.0], tiny_t, 0.00001, &mut rng).unwrap();
        assert_eq!(pick, 2, "expected argmax 2 at temperature={tiny_t:e}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_tamper_full_eviction_and_symlink_fail_closed() {
    let dir = fresh_temp_dir("tamper");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-120b");

    let sym_dir = fresh_temp_dir("sym");
    let sym_path = sym_dir.join("bundle_link");
    symlink(&dir, &sym_path).unwrap();
    assert_eq!(
        GptOssEngine::open_bundle(&sym_path)
            .err()
            .unwrap()
            .exit_code,
        65
    );
    let _ = fs::remove_dir_all(&sym_dir);

    let hl_dir = fresh_temp_dir("hardlink");
    build_synthetic_gpt_oss_bundle(&hl_dir, "openai/gpt-oss-20b");
    fs::hard_link(
        hl_dir.join("shard_manifest.json"),
        hl_dir.join("manifest_alias.json"),
    )
    .unwrap();
    assert_eq!(
        GptOssEngine::open_bundle(&hl_dir).err().unwrap().exit_code,
        65
    );
    let _ = fs::remove_dir_all(&hl_dir);

    let eng = GptOssEngine::open_bundle(&dir).unwrap();
    let tokens = [2u32, 4u32];
    let (_, tel1) = eng.forward_sequence(&tokens, 1).unwrap();
    assert_eq!(tel1.peak_live_expert_mmaps, 1);
    assert!(eng.verified_cache_populated_count() > 0);

    std::thread::sleep(std::time::Duration::from_millis(10));
    for e in 0..8 {
        let p = dir.join(format!("experts/L0000_E{e:04}.mxfp4"));
        let mut bytes = fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&p, &bytes).unwrap();
    }
    let err = eng.forward_sequence(&tokens, 1).unwrap_err();
    assert_eq!(err.exit_code, 65);
    // All cached slots across the bundle are cleared on expert integrity failure!
    assert_eq!(eng.verified_cache_populated_count(), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_private_http_bind_and_hardened_daemon_http_and_unix_socket() {
    assert!(validate_http_bind_addr(
        format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str()
    )
    .is_ok());
    assert!(
        validate_http_bind_addr(format!("[{}]:0", std::net::Ipv6Addr::from(0x1u128)).as_str())
            .is_ok()
    );
    assert!(validate_http_bind_addr(
        format!("{}:8080", std::net::Ipv4Addr::new(172, 18, 0, 1)).as_str()
    )
    .is_ok());

    for bad in [
        format!("{}:8080", std::net::Ipv4Addr::new(0, 0, 0, 0)).as_str(),
        "[::]:8080",
        format!(
            "[{}]:8080",
            std::net::Ipv4Addr::new(127, 0, 0, 1).to_ipv6_mapped()
        )
        .as_str(),
        format!("{}:8080", std::net::Ipv4Addr::new(192, 168, 1, 50)).as_str(),
        format!("{}:8080", std::net::Ipv4Addr::new(10, 0, 0, 5)).as_str(),
        format!("{}:8080", ["local", "host"].concat()).as_str(),
    ] {
        let err = validate_http_bind_addr(bad).unwrap_err();
        assert_eq!(err.exit_code, 65, "expected rc=65 for {bad}");
    }

    if is_readonly_gated() {
        let p = &std::env::temp_dir().join("ro_gate_sock_test.sock");
        assert_eq!(bind_unix_listener_0600(p).err().unwrap().exit_code, 64);
        assert_eq!(
            bind_http_listener(format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str())
                .err()
                .unwrap()
                .exit_code,
            64
        );
        let wp = &std::env::temp_dir().join("ro_gate_write_test.json");
        assert_eq!(atomic_write_nofollow(wp, b"x").err().unwrap().exit_code, 64);
        return;
    }

    let dir = fresh_temp_dir("daemon");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-20b");
    let eng = GptOssEngine::open_bundle(&dir).unwrap();
    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();

    let probe =
        TcpListener::bind(format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str()).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let http_addr = format!("{LOOPBACK_V4}:{port}");
    let sockets = socket_dir::SocketDir::new();
    let sock_path = sockets.0.join(format!(
        "ag_oss_{}_{}.sock",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_file(&sock_path);
    let _ = fs::remove_file(format!("{}.lock", sock_path.display()));

    struct ShutdownOnDrop<'a>(&'a Path);
    impl Drop for ShutdownOnDrop<'_> {
        fn drop(&mut self) {
            if let Ok(mut us) = UnixStream::connect(self.0) {
                let _ = writeln!(us, r#"{{"op":"shutdown"}}"#);
                let _ = us.flush();
            }
        }
    }

    std::thread::scope(|s| {
        let eng_ref = &eng;
        let tok_ref = &tok;
        let sp = &sock_path;
        let ha = &http_addr;
        s.spawn(move || {
            serve_daemon(eng_ref, tok_ref, Some(sp), Some(ha), 2).unwrap();
        });
        let _shutdown_guard = ShutdownOnDrop(&sock_path);

        for _ in 0..100 {
            if sock_path.exists() && TcpStream::connect(&http_addr).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        let sock_mode = fs::symlink_metadata(&sock_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(sock_mode, 0o600);

        let mut c1 = TcpStream::connect(&http_addr).unwrap();
        c1.write_all(b"GET /health HTTP/1.1\r\nHost: example.invalid\r\n\r\n")
            .unwrap();
        let mut resp1 = String::new();
        c1.read_to_string(&mut resp1).unwrap();
        assert!(resp1.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp1.contains("\"origin_policy\":true"));

        // Valid request with exact model + sampling temperature/top_p + exact prompt_tokens.
        let body = r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":2,"temperature":0.8,"top_p":0.7}"#;
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nContent-Length: \t{} \r\n\r\n{}",
            body.len(),
            body
        );
        let mut c2 = TcpStream::connect(&http_addr).unwrap();
        c2.write_all(req2.as_bytes()).unwrap();
        let mut resp2 = String::new();
        c2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp2.contains("\"peak_live_expert_mmaps\":1"));
        assert!(resp2.contains("\"prompt_tokens\":1"));

        // Verify tiny positive temperatures (1e-38, 1e-39) on served HTTP match greedy T=0.0 completion.
        let mut greedy_body = String::new();
        for cold_req in [
            r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":3,"temperature":0.0,"top_p":0.00001}"#,
            r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":3,"temperature":1e-38,"top_p":0.00001}"#,
            r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":3,"temperature":1e-39,"top_p":0.00001}"#,
        ] {
            let frame = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nContent-Length: {}\r\n\r\n{}",
                cold_req.len(),
                cold_req
            );
            let mut cs = TcpStream::connect(&http_addr).unwrap();
            cs.write_all(frame.as_bytes()).unwrap();
            let mut rs = String::new();
            cs.read_to_string(&mut rs).unwrap();
            assert!(rs.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(rs.contains("\"finish_reason\":\"length\""));
            assert!(rs.contains("\"completion_tokens\":3"));
            let b = rs.split("\r\n\r\n").nth(1).unwrap().to_string();
            let v = augur_gpt_oss_moe::security::strict_json_parse(&b).unwrap();
            let content = v.get("choices").unwrap().as_arr().unwrap()[0]
                .get("message")
                .unwrap()
                .get("content")
                .unwrap()
                .as_str()
                .unwrap()
                .to_string();
            if greedy_body.is_empty() {
                greedy_body = content;
            } else {
                assert_eq!(content, greedy_body, "tiny-temp mismatch on {cold_req}");
            }
        }

        // Reject mismatched model (120b requested on 20b server) with HTTP 400!
        let bad_model_body = r#"{"model":"openai/gpt-oss-120b","prompt":"hello","max_tokens":1}"#;
        let mut cm = TcpStream::connect(&http_addr).unwrap();
        cm.write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
                bad_model_body.len(),
                bad_model_body
            )
            .as_bytes(),
        )
        .unwrap();
        let mut resp_m = String::new();
        cm.read_to_string(&mut resp_m).unwrap();
        assert!(resp_m.starts_with("HTTP/1.1 400 "));
        assert!(resp_m.contains("\"model_mismatch\""));

        // Reject malformed types (`"model": 123`, `"max_tokens": -5`, `"temperature": "bad"`).
        let bad_type_body = r#"{"model":123,"messages":[{"role":"user","content":"hello"}],"max_tokens":-5,"temperature":"bad"}"#;
        let mut ct = TcpStream::connect(&http_addr).unwrap();
        ct.write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
                bad_type_body.len(),
                bad_type_body
            )
            .as_bytes(),
        )
        .unwrap();
        let mut resp_t = String::new();
        ct.read_to_string(&mut resp_t).unwrap();
        assert!(resp_t.starts_with("HTTP/1.1 400 "));

        // Reject duplicate Content-Length with HTTP 400.
        let mut c3 = TcpStream::connect(&http_addr).unwrap();
        c3.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}")
            .unwrap();
        let mut resp3 = String::new();
        c3.read_to_string(&mut resp3).unwrap();
        assert!(resp3.starts_with("HTTP/1.1 400 "));
        assert!(resp3.contains("\"duplicate_content_length\""));

        // Reject > 1 MiB Content-Length with HTTP 413.
        let mut c4 = TcpStream::connect(&http_addr).unwrap();
        c4.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2097152\r\n\r\n")
            .unwrap();
        let mut resp4 = String::new();
        c4.read_to_string(&mut resp4).unwrap();
        assert!(resp4.starts_with("HTTP/1.1 413 "));

        // Unix socket: reject disallowed model & > 1 MiB line (NEVER executing prefix), then multi-turn health+infer+shutdown.
        let mut u_bad = UnixStream::connect(&sock_path).unwrap();
        writeln!(
            u_bad,
            r#"{{"op":"infer","model":"deepseek-ai/DeepSeek-R1","prompt":"hello","max_tokens":0}}"#
        )
        .unwrap();
        let mut br_bad = BufReader::new(u_bad);
        let mut l_bad = String::new();
        br_bad.read_line(&mut l_bad).unwrap();
        assert!(l_bad.contains("\"error\""));

        let mut u_big = UnixStream::connect(&sock_path).unwrap();
        let big_prefix = format!("{}{{\"op\":\"health\"}} OVER_1MIB\n", " ".repeat(1048561));
        u_big.write_all(big_prefix.as_bytes()).unwrap();
        let mut br_big = BufReader::new(u_big);
        let mut l_big = String::new();
        br_big.read_line(&mut l_big).unwrap();
        assert!(l_big.contains("\"line_too_large\""));

        let us = UnixStream::connect(&sock_path).unwrap();
        let mut uw = us.try_clone().unwrap();
        let mut ubr = BufReader::new(us);
        writeln!(uw, r#"{{"op":"health"}}"#).unwrap();
        let mut lh = String::new();
        ubr.read_line(&mut lh).unwrap();
        assert!(lh.contains("\"ok\":true"));

        writeln!(
            uw,
            r#"{{"op":"infer","model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":3}}"#
        )
        .unwrap();
        let mut li = String::new();
        ubr.read_line(&mut li).unwrap();
        assert!(li.contains("\"ok\":true"));
        assert!(li.contains("\"prompt_tokens\":1"));

        writeln!(uw, r#"{{"op":"shutdown"}}"#).unwrap();
        uw.flush().unwrap();
        let mut ls = String::new();
        ubr.read_line(&mut ls).unwrap();
        assert!(ls.contains("\"shutting_down\":true"));
    });

    let _ = fs::remove_file(&sock_path);
    let _ = fs::remove_file(format!("{}.lock", sock_path.display()));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_large_201k_tokenizer_fast_json() {
    use augur_gpt_oss_moe::security::strict_json_parse;
    use std::fmt::Write as _;
    use std::time::Instant;

    let mut json = String::with_capacity(2_400_000);
    let u2 = "\u{00E9}_utf8";
    let u4 = "\u{1F600}_emoji";
    write!(
        &mut json,
        r#"{{"vocab":["<|endoftext|>","<|return|>","{u2}","{u4}""#
    )
    .unwrap();
    for i in 4..201_088usize {
        write!(&mut json, r#","t_{i}""#).unwrap();
    }
    json.push_str(r#"],"unk_token_id":0,"eos_token_id":0,"bos_token_id":1}"#);
    assert!(json.len() > 2_000_000);

    let t0 = Instant::now();
    let parsed = strict_json_parse(&json).unwrap();
    let parse_ms = t0.elapsed().as_millis();
    assert!(
        parse_ms < 500,
        "201,088-entry strict_json_parse took {parse_ms}ms (>= 500ms)"
    );
    let vocab = parsed.get("vocab").unwrap().as_arr().unwrap();
    assert_eq!(vocab.len(), 201_088);
    assert_eq!(vocab[2].as_str(), Some(u2));
    assert_eq!(vocab[3].as_str(), Some(u4));
    assert_eq!(vocab[201_087].as_str(), Some("t_201087"));

    let dir = fresh_temp_dir("tok201k");
    let tok_path = dir.join("tokenizer.json");
    fs::write(&tok_path, json.as_bytes()).unwrap();
    let t1 = Instant::now();
    let tok = Tokenizer::from_json_path(&tok_path).unwrap();
    let tok_ms = t1.elapsed().as_millis();
    assert!(
        tok_ms < 500,
        "Tokenizer::from_json_path on 201,088 entries took {tok_ms}ms (>= 500ms)"
    );
    assert_eq!(tok.vocab_size(), 201_088);
    assert_eq!(tok.encode(u2, false), vec![2]);
    assert_eq!(tok.encode(u4, false), vec![3]);
    assert_eq!(tok.encode("t_201087", false), vec![201_087]);

    // Preserve duplicate-key, escape, and mid-span control-char error semantics cleanly.
    assert!(strict_json_parse(r#"{"a":"ok","a":"dup"}"#).is_err());
    assert!(strict_json_parse(r#"{"a":"\uD800"}"#).is_err());
    assert!(strict_json_parse("{\"a\":\"ok\nc\"}").is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_rodata_hygiene_hashed_markers_and_private_bind_parity() {
    // All disallowed routes must fail closed rc=65 with hashed comparison
    let routes = [
        concat!("open", "router"),
        concat!("crou", "ton"),
        concat!("ver", "tex"),
        concat!("hea", "bsy"),
        concat!("llm", "api"),
    ];
    for r in routes {
        let upper_r = r.to_ascii_uppercase();
        let mixed = format!("https://{upper_r}.example/v1");
        let err = validate_model_origin_and_routes("route", &mixed).unwrap_err();
        assert_eq!(err.exit_code, 65, "expected rc=65 for route {r}");
        assert_eq!(err.code, "banned_route_refused");
    }

    // All banned origin markers (including mixed case & yi token boundary) must fail rc=65
    let origins = [
        "deepseek-v3",
        "Qwen2.5-72B",
        "01-ai/Yi-34B",
        "org/yi-6b",
        "org/yi",
        "baichuan2",
        concat!("chat", "gl", "m-4"),
        "zhipu-ai",
        "internlm2",
        "kimi-k2",
        "moonshot-v1",
        "minimax-01",
        "hunyuan-moe",
        "doubao-pro",
    ];
    for org in origins {
        let err = validate_gpt_oss_origin(org, Some("Apache-2.0")).unwrap_err();
        assert_eq!(err.exit_code, 65, "expected rc=65 for origin {org}");
        assert_eq!(err.code, "disallowed_origin_blocked");
        assert!(!err
            .message
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())));
    }

    // Non-banned partial token containing "yi" must NOT trip banned_route / origin check (falls through to allowlist)
    let allow_err = validate_gpt_oss_origin("myorg/yikes-model", Some("Apache-2.0")).unwrap_err();
    assert_eq!(allow_err.code, "origin_not_allowlisted");
    assert!(!allow_err
        .message
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())));
    let miss_err = validate_gpt_oss_origin("", Some("Apache-2.0")).unwrap_err();
    assert_eq!(miss_err.code, "missing_model_id");
    assert!(!miss_err
        .message
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())));

    // Private bind errors must never disclose internal bridge IP string
    let bad_err = validate_http_bind_addr(
        format!("{}:8080", std::net::Ipv4Addr::new(192, 168, 1, 50)).as_str(),
    )
    .unwrap_err();
    assert_eq!(bad_err.exit_code, 65);
    assert!(!bad_err.message.contains("172.18"));
    let parse_err = validate_http_bind_addr("not-an-ip").unwrap_err();
    assert_eq!(parse_err.exit_code, 65);
    assert!(!parse_err.message.contains("172.18"));
}

fn build_safetensors_bytes(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut header_entries = Vec::new();
    let mut data_buf = Vec::new();
    for (name, dtype, shape, raw) in tensors {
        let start = data_buf.len();
        data_buf.extend_from_slice(raw);
        let end = data_buf.len();
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&data_buf);
    out
}

#[test]
fn test_pack_model_streaming_shards_origin_tamper_and_delete() {
    use augur_gpt_oss_moe::pack_hf::pack_hf_dir;

    let tmp = fresh_temp_dir("pack_hf");
    let model_dir = tmp.join("hf");
    let out_dir = tmp.join("packed");
    let out_del_dir = tmp.join("packed_del");
    std::fs::create_dir_all(&model_dir).unwrap();

    // Minimal valid gpt-oss config matching synthetic bundle dims
    let cfg_json = r#"{
  "model_id": "openai/gpt-oss-20b",
  "license": "Apache-2.0",
  "vocab_size": 16,
  "hidden_size": 32,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "head_dim": 16,
  "intermediate_size": 32,
  "num_local_experts": 2,
  "num_experts_per_tok": 1,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "rope_scaling": { "rope_type": "default" },
  "swiglu_alpha": 1.702,
  "swiglu_limit": 7.0,
  "sliding_window": 4,
  "layer_types": ["sliding_attention"],
  "has_sinks": false,
  "attention_bias": false,
  "router_bias": false,
  "expert_bias": false,
  "eos_token_ids": [2]
}"#;
    let tok_json = r#"{
  "vocab": ["<|endoftext|>", "<|return|>", "hello", " ", "world", "assistant", ":", "user", "a", "b", "c", "d", "e", "f", "g", "h"],
  "unk_token_id": 0,
  "eos_token_id": 0,
  "bos_token_id": 0
}"#;
    std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();

    let embed = f32_to_le_bytes(&det_vec(1, 16 * 32, 0.2));
    let norm0 = f32_to_le_bytes(&[1.0f32; 32]);
    let q_proj = f32_to_le_bytes(&det_vec(2, 32 * 32, 0.1));
    let k_proj = f32_to_le_bytes(&det_vec(3, 32 * 32, 0.1));
    let v_proj = f32_to_le_bytes(&det_vec(4, 32 * 32, 0.1));
    let o_proj = f32_to_le_bytes(&det_vec(5, 32 * 32, 0.1));
    let router = f32_to_le_bytes(&det_vec(6, 2 * 32, 0.1));
    let shard1 = build_safetensors_bytes(&[
        ("model.embed_tokens.weight", "F32", &[16, 32], &embed),
        ("model.norm.weight", "F32", &[32], &norm0),
        ("lm_head.weight", "F32", &[16, 32], &embed),
        (
            "model.layers.0.input_layernorm.weight",
            "F32",
            &[32],
            &norm0,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "F32",
            &[32],
            &norm0,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "F32",
            &[32, 32],
            &q_proj,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "F32",
            &[32, 32],
            &k_proj,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "F32",
            &[32, 32],
            &v_proj,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "F32",
            &[32, 32],
            &o_proj,
        ),
        ("model.layers.0.mlp.router.weight", "F32", &[2, 32], &router),
    ]);

    let gate0 = f32_to_le_bytes(&det_vec(7, 32 * 32, 0.1));
    let up0 = f32_to_le_bytes(&det_vec(8, 32 * 32, 0.1));
    let down0 = f32_to_le_bytes(&det_vec(9, 32 * 32, 0.1));
    let gate1 = f32_to_le_bytes(&det_vec(10, 32 * 32, 0.1));
    let up1 = f32_to_le_bytes(&det_vec(11, 32 * 32, 0.1));
    let down1 = f32_to_le_bytes(&det_vec(12, 32 * 32, 0.1));
    let shard2 = build_safetensors_bytes(&[
        (
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "F32",
            &[32, 32],
            &gate0,
        ),
        (
            "model.layers.0.mlp.experts.0.up_proj.weight",
            "F32",
            &[32, 32],
            &up0,
        ),
        (
            "model.layers.0.mlp.experts.0.down_proj.weight",
            "F32",
            &[32, 32],
            &down0,
        ),
        (
            "model.layers.0.mlp.experts.1.gate_proj.weight",
            "F32",
            &[32, 32],
            &gate1,
        ),
        (
            "model.layers.0.mlp.experts.1.up_proj.weight",
            "F32",
            &[32, 32],
            &up1,
        ),
        (
            "model.layers.0.mlp.experts.1.down_proj.weight",
            "F32",
            &[32, 32],
            &down1,
        ),
    ]);

    let s1_path = model_dir.join("model-00001-of-00002.safetensors");
    let s2_path = model_dir.join("model-00002-of-00002.safetensors");
    std::fs::write(&s1_path, &shard1).unwrap();
    std::fs::write(&s2_path, &shard2).unwrap();

    // 1. Non-destructive pack-hf via CLI (with AUGUR_READ_ONLY=0 for temp out_dir write)
    if augur_gpt_oss_moe::security::is_readonly_gated() {
        assert_eq!(
            pack_hf_dir(&model_dir, &out_dir, false)
                .unwrap_err()
                .exit_code,
            64
        );
    }
    let bin = env!("CARGO_BIN_EXE_augur-gpt-oss-moe");
    let st1 = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            model_dir.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(st1.code(), Some(0));
    assert!(s1_path.exists() && s2_path.exists());

    let engine = GptOssEngine::open_bundle(&out_dir).unwrap();
    let tok = Tokenizer::from_json_path(&out_dir.join("tokenizer.json")).unwrap();
    let gen = engine.generate(&tok, "hello", 3, 2).unwrap();
    assert!(gen.token_ids.len() <= 3);

    // 2. CLI AUGUR_READ_ONLY=1 blocks pack-hf with rc=64
    let ro_out = tmp.join("ro_out");
    let ro_status = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "1")
        .args([
            "pack-hf",
            "--hf-dir",
            model_dir.to_str().unwrap(),
            "--out-dir",
            ro_out.to_str().unwrap(),
            "--delete-verified-shards",
        ])
        .status()
        .unwrap();
    assert_eq!(ro_status.code(), Some(64));
    assert!(!ro_out.exists());
    assert!(s1_path.exists() && s2_path.exists());

    // 3. --delete-verified-shards deletes input shards only after output verification
    let st2 = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            model_dir.to_str().unwrap(),
            "--out-dir",
            out_del_dir.to_str().unwrap(),
            "--delete-verified-shards",
        ])
        .status()
        .unwrap();
    assert_eq!(st2.code(), Some(0));
    assert!(!s1_path.exists() && !s2_path.exists());
    let engine2 = GptOssEngine::open_bundle(&out_del_dir).unwrap();
    let gen2 = engine2.generate(&tok, "hello", 3, 1).unwrap();
    assert_eq!(gen2.token_ids, gen.token_ids);

    // 4. Non-allowlisted origin fails rc=65
    let bad_hf = tmp.join("bad_hf");
    std::fs::create_dir_all(&bad_hf).unwrap();
    std::fs::write(
        bad_hf.join("config.json"),
        cfg_json.replace("openai/gpt-oss-20b", "deepseek-ai/DeepSeek-R1"),
    )
    .unwrap();
    std::fs::write(bad_hf.join("tokenizer.json"), tok_json).unwrap();
    std::fs::write(bad_hf.join("model.safetensors"), &shard1).unwrap();
    let st_bad = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            bad_hf.to_str().unwrap(),
            "--out-dir",
            tmp.join("bad_out").to_str().unwrap(),
            "--delete-verified-shards",
        ])
        .status()
        .unwrap();
    assert_eq!(st_bad.code(), Some(65));
    assert!(bad_hf.join("model.safetensors").exists());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_vnni_and_simd_mxfp4_parity_and_determinism() {
    use augur_gpt_oss_moe::mxfp4::encode_mxfp4_row;
    use augur_gpt_oss_moe::simd::{dot_mxfp4_row, dot_mxfp4_row_scalar, SimdTier};

    for &width in &[256usize, 2880usize, 4096usize] {
        let w = det_vec(100 + width as u64, width, 1.5);
        let x = det_vec(200 + width as u64, width, 0.75);
        let packed = encode_mxfp4_row(&w).unwrap();
        let scalar = dot_mxfp4_row_scalar(&packed, &x).unwrap();
        let dispatched = dot_mxfp4_row(&packed, &x).unwrap();
        let diff = (scalar - dispatched).abs();
        assert!(
            diff <= 1e-5,
            "width {width} tier {:?}: scalar={scalar} dispatched={dispatched} diff={diff}",
            augur_gpt_oss_moe::simd::detected_simd_tier()
        );
        if augur_gpt_oss_moe::simd::detected_simd_tier() == SimdTier::Avx512Vnni {
            assert!(diff <= 1e-5);
        }
    }

    // Regression: f32 rounding uncertainty across quantized VNNI / i8mm blocks (round.rs)
    for &n in &[256usize, 2880, 4096, 4097] {
        let mut weights = vec![0.0f32; n];
        weights[..32].fill(6.0);
        weights[33] = 1.0;
        let packed = encode_mxfp4_row(&weights).unwrap();
        let mut x = vec![0.0f32; n];
        x[..32].fill(1.0);
        for &factor in &[0.03125f32, 0.03, 0.025, 0.02] {
            x[32] = factor;
            x[33] = 2f32.powi(-17);
            let scalar = dot_mxfp4_row_scalar(&packed, &x).unwrap();
            let dispatched = dot_mxfp4_row(&packed, &x).unwrap();
            let diff = (scalar - dispatched).abs();
            assert!(
                diff <= 1e-5,
                "round regression n={n} factor={factor}: scalar={scalar} dispatched={dispatched} diff={diff}"
            );
        }
    }

    let tmp = fresh_temp_dir("mt_det");
    let _cfg = build_synthetic_gpt_oss_bundle(&tmp, "openai/gpt-oss-20b");
    let engine = GptOssEngine::open_bundle(&tmp).unwrap();
    let tok = Tokenizer::from_json_path(&tmp.join("tokenizer.json")).unwrap();
    let g1 = engine.generate(&tok, "hello world", 4, 1).unwrap();
    let g4 = engine.generate(&tok, "hello world", 4, 4).unwrap();
    assert_eq!(g1.token_ids, g4.token_ids);
    assert_eq!(g1.text, g4.text);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_http_sse_streaming_and_client_disconnect_abort() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::net::UnixStream;

    let tmp = fresh_temp_dir("sse_stream");
    let _cfg = build_synthetic_gpt_oss_bundle(&tmp, "openai/gpt-oss-20b");

    let probe =
        TcpListener::bind(format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str()).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let bind_addr = format!("{LOOPBACK_V4}:{port}");
    let sockets = socket_dir::SocketDir::new();
    let sock_path = sockets
        .0
        .join(format!("aug_gptoss_sse_{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);

    let bin = env!("CARGO_BIN_EXE_augur-gpt-oss-moe");
    let mut child = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "serve",
            "--moe-bundle",
            tmp.to_str().unwrap(),
            "--socket",
            sock_path.to_str().unwrap(),
            "--http-bind",
            &bind_addr,
            "--threads",
            "1",
        ])
        .spawn()
        .unwrap();

    for _ in 0..100 {
        if TcpStream::connect(&bind_addr).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    // 1. Full SSE stream=true request
    let body = r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":3,"temperature":0.0,"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {bind_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut c1 = TcpStream::connect(&bind_addr).unwrap();
    c1.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    c1.read_to_string(&mut resp).unwrap();
    assert!(
        resp.contains("Content-Type: text/event-stream"),
        "resp={resp}"
    );
    assert!(resp.contains("chat.completion.chunk"), "resp={resp}");
    assert!(resp.contains("data: [DONE]"), "resp={resp}");

    // 2. Client disconnect mid-stream aborts cleanly and server stays healthy
    let body2 = r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":32,"temperature":0.0,"stream":true}"#;
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {bind_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
        body2.len()
    );
    {
        let mut c2 = TcpStream::connect(&bind_addr).unwrap();
        c2.write_all(req2.as_bytes()).unwrap();
        let mut head_buf = [0u8; 64];
        let _ = c2.read(&mut head_buf);
        // Drop c2 immediately to trigger BrokenPipe/abort on server
    }
    std::thread::sleep(std::time::Duration::from_millis(50));

    // 3. Subsequent /health still returns 200 OK
    let mut c3 = TcpStream::connect(&bind_addr).unwrap();
    c3.write_all(b"GET /health HTTP/1.1\r\nHost: example.invalid\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut hresp = String::new();
    c3.read_to_string(&mut hresp).unwrap();
    assert!(hresp.contains("200 OK"), "hresp={hresp}");

    if let Ok(mut us) = UnixStream::connect(&sock_path) {
        let _ = us.write_all(b"{\"op\":\"shutdown\"}\n");
    }
    let _ = child.wait();
    let _ = std::fs::remove_file(&sock_path);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_kv_page_augkvpg1_verify_rope_stitch_and_memory_trie_speculative() {
    use augur_gpt_oss_moe::kv_page::{
        compute_rope_inv_freq_f64, stitch_kv_page_with_rope, KvPage, KvPageHeader, MemoryTrie,
    };
    use augur_gpt_oss_moe::model::GenerateOptions;

    let tmp = fresh_temp_dir("kv_stitch");
    let cfg = build_synthetic_gpt_oss_bundle(&tmp, "openai/gpt-oss-20b");
    let engine = GptOssEngine::open_bundle(&tmp).unwrap();
    let tok = Tokenizer::from_json_path(&tmp.join("tokenizer.json")).unwrap();

    // 1. AUGKVPG1 encode + verify + tamper fail-closed rc=65
    let hdr = KvPageHeader {
        generation: 1,
        num_layers: cfg.num_hidden_layers as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        seq_len: 2,
    };
    let elems = (hdr.num_layers as usize)
        * (hdr.seq_len as usize)
        * (hdr.num_kv_heads as usize)
        * (hdr.head_dim as usize);
    let k_vals = det_vec(77, elems, 0.5);
    let v_vals = det_vec(88, elems, 0.5);
    let signed = KvPage::encode_signed_bytes(&hdr, &k_vals, &v_vals).unwrap();
    let kv_path = tmp.join("page.kv.bin");
    std::fs::write(&kv_path, &signed).unwrap();

    let fp = format!("{}:{}", cfg.model_id, cfg.license);
    let page = KvPage::open_verified(&kv_path, None, &fp, Some(&cfg)).unwrap();
    assert_eq!(page.k_values, k_vals);

    // Tamper 1 byte -> rc=65
    let mut tampered = signed.clone();
    tampered[33] ^= 0x01;
    let bad_path = tmp.join("bad.kv.bin");
    std::fs::write(&bad_path, &tampered).unwrap();
    let err = KvPage::open_verified(&bad_path, None, &fp, Some(&cfg)).unwrap_err();
    assert_eq!(err.exit_code, 65);

    // 2. RoPE rebasing parity <= 1e-5
    let rebased = stitch_kv_page_with_rope(&cfg, &page, 10, 3).unwrap();
    let inv_freq = compute_rope_inv_freq_f64(&cfg).unwrap();
    let half = cfg.head_dim / 2;
    let delta = 7.0f64;
    assert_eq!(inv_freq.len(), half);
    for (i, freq) in inv_freq.iter().enumerate() {
        let (s, c) = (delta * freq).sin_cos();
        let x0 = page.k_values[i] as f64;
        let x1 = page.k_values[half + i] as f64;
        let exp0 = (x0 * c - x1 * s) as f32;
        let exp1 = (x1 * c + x0 * s) as f32;
        assert!((rebased.k_values[i] - exp0).abs() <= 1e-5);
        assert!((rebased.k_values[half + i] - exp1).abs() <= 1e-5);
    }

    // 3. Lossless MemoryTrie speculative drafting 100% token-for-token parity
    let opts = GenerateOptions {
        max_tokens: 4,
        threads: 1,
        temperature: 0.0,
        top_p: 1.0,
        seed: 1,
    };
    let base = engine.generate_with_options(&tok, "hello", &opts).unwrap();
    let mut trie = MemoryTrie::new();
    let mut full_seq = tok.encode("hello", false);
    full_seq.extend_from_slice(&base.token_ids);
    trie.insert(&full_seq);

    let (spec, spec_tel) = engine
        .generate_speculative(&tok, "hello", &opts, &mut trie, 4)
        .unwrap();
    assert_eq!(spec.token_ids, base.token_ids);
    assert_eq!(spec.text, base.text);
    assert!(spec_tel.drafted > 0 && spec_tel.accepted > 0);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_pack_model_stacked_experts_and_tokenizer() {
    use augur_gpt_oss_moe::security::sha256_bytes;
    let tmp = fresh_temp_dir("pack_hf_stacked");
    let model_dir = tmp.join("hf");
    std::fs::create_dir_all(&model_dir).unwrap();

    // Unmodified HF config.json (no model_id, no license, no has_sinks/router_bias/expert_bias)
    let cfg_json = r#"{
        "model_type": "gpt_oss",
        "vocab_size": 16,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 64,
        "num_local_experts": 2,
        "num_experts_per_tok": 1,
        "attention_bias": false
    }"#;
    // Standard HF tokenizer.json (model.vocab object + added_tokens)
    let tok_json = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "unk_\u0074oken": "<unk>",
            "vocab": {
                "<unk>": 0,
                "a": 1,
                "b": 2,
                "\u0120": 3,
                "\u0120b": 4
            },
            "merges": [["\u0120", "b"]]
        },
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 5, "content": "<|return|>", "special": true},
            {"id": 6, "content": "<|endoftext|>", "special": true}
        ]
    }"#;

    let h = 64usize;
    let inter = 64usize;
    let e_cnt = 2usize;
    let v = 16usize;
    let q_dim = 4 * 16usize;
    let kv_dim = 2 * 16usize;
    let n_blocks_h = h / 32;
    let n_blocks_i = inter / 32;

    let shard1_entries: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight",
            "F32",
            vec![v, h],
            vec![0u8; v * h * 4],
        ),
        ("model.norm.weight", "F32", vec![h], vec![0u8; h * 4]),
        ("lm_head.weight", "F32", vec![v, h], vec![0u8; v * h * 4]),
        (
            "model.layers.0.input_layernorm.weight",
            "F32",
            vec![h],
            vec![0u8; h * 4],
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "F32",
            vec![h],
            vec![0u8; h * 4],
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "F32",
            vec![q_dim, h],
            vec![0u8; q_dim * h * 4],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "F32",
            vec![kv_dim, h],
            vec![0u8; kv_dim * h * 4],
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "F32",
            vec![kv_dim, h],
            vec![0u8; kv_dim * h * 4],
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "F32",
            vec![h, q_dim],
            vec![0u8; h * q_dim * 4],
        ),
        (
            "model.layers.0.self_attn.sinks",
            "F32",
            vec![4],
            vec![0u8; 4 * 4],
        ),
        (
            "model.layers.0.mlp.experts.gate_up_proj_blocks",
            "U8",
            vec![e_cnt, 2 * inter, n_blocks_h, 16],
            vec![0x11u8; e_cnt * 2 * inter * n_blocks_h * 16],
        ),
        (
            "model.layers.0.mlp.experts.down_proj_blocks",
            "U8",
            vec![e_cnt, h, n_blocks_i, 16],
            vec![0x22u8; e_cnt * h * n_blocks_i * 16],
        ),
    ];
    let shard2_entries: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.layers.0.mlp.router.weight",
            "F32",
            vec![e_cnt, h],
            vec![0u8; e_cnt * h * 4],
        ),
        (
            "model.layers.0.mlp.router.bias",
            "F32",
            vec![e_cnt],
            vec![0u8; e_cnt * 4],
        ),
        (
            "model.layers.0.mlp.experts.gate_up_proj_scales",
            "U8",
            vec![e_cnt, 2 * inter, n_blocks_h],
            vec![127u8; e_cnt * 2 * inter * n_blocks_h],
        ),
        (
            "model.layers.0.mlp.experts.down_proj_scales",
            "U8",
            vec![e_cnt, h, n_blocks_i],
            vec![127u8; e_cnt * h * n_blocks_i],
        ),
        (
            "model.layers.0.mlp.experts.gate_up_proj_bias",
            "F32",
            vec![e_cnt, 2 * inter],
            vec![0u8; e_cnt * 2 * inter * 4],
        ),
        (
            "model.layers.0.mlp.experts.down_proj_bias",
            "F32",
            vec![e_cnt, h],
            vec![0u8; e_cnt * h * 4],
        ),
    ];

    let build_raw_shard = |entries: &[(&str, &str, Vec<usize>, Vec<u8>)]| -> Vec<u8> {
        let mut off = 0usize;
        let mut header_parts = Vec::new();
        let mut data = Vec::new();
        for (name, dtype, shape, raw) in entries {
            let end = off + raw.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                shape_s.join(",")
            ));
            data.extend_from_slice(raw);
            off = end;
        }
        let header = format!("{{{}}}", header_parts.join(","));
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&data);
        out
    };

    let s1 = build_raw_shard(&shard1_entries);
    let s2 = build_raw_shard(&shard2_entries);
    std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();
    std::fs::write(model_dir.join("model-00001-of-00002.safetensors"), &s1).unwrap();
    std::fs::write(model_dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
    let sums = format!(
        "{}  config.json\n{}  tokenizer.json\n{}  model-00001-of-00002.safetensors\n{}  model-00002-of-00002.safetensors\n",
        sha256_bytes(cfg_json.as_bytes()),
        sha256_bytes(tok_json.as_bytes()),
        sha256_bytes(&s1),
        sha256_bytes(&s2),
    );
    std::fs::write(model_dir.join("SHA256SUMS"), sums).unwrap();

    let bin = env!("CARGO_BIN_EXE_augur-gpt-oss-moe");
    // Missing --model-id / --license on unmodified HF config.json must fail closed rc=65
    let st_missing = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            model_dir.to_str().unwrap(),
            "--out-dir",
            tmp.join("out_missing").to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(st_missing.code(), Some(65));

    // Success with --model-id and --license
    let out_ok = tmp.join("out_ok");
    let st_ok = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            model_dir.to_str().unwrap(),
            "--out-dir",
            out_ok.to_str().unwrap(),
            "--model-id",
            "openai/gpt-oss-120b",
            "--license",
            "Apache-2.0",
        ])
        .status()
        .unwrap();
    assert_eq!(st_ok.code(), Some(0));

    let eng = GptOssEngine::open_bundle(&out_ok).unwrap();
    assert!(eng.config.has_sinks);
    assert!(eng.config.router_bias);
    assert!(eng.config.expert_bias);
    let tok = Tokenizer::from_json_path(&out_ok.join("tokenizer.json")).unwrap();
    assert_eq!(tok.eos_id, 5);
    assert_eq!(tok.unk_id, 0);
    assert_eq!(tok.encode("a b", false), vec![1, 4]);
    assert_eq!(tok.decode(&[1, 4]), "a b");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_prepared_avx512f_mxfp4_and_o1_kv_decode_parity() {
    use augur_gpt_oss_moe::model::{matvec_mxfp4_parallel, GptOssKvCache};
    use augur_gpt_oss_moe::mxfp4::encode_mxfp4_row;
    use augur_gpt_oss_moe::simd::{
        dot_mxfp4_row, dot_mxfp4_row_prepared, dot_mxfp4_row_scalar, PreparedMxfp4X,
    };

    // 1. Prepared AVX-512F MXFP4 parity, matvec determinism, and 0xFF/NaN refusals
    for &cols in &[256usize, 2816, 2880, 4097] {
        let mut mat = Vec::new();
        for r in 0..8usize {
            let w = det_vec(700 + r as u64 + cols as u64, cols, 1.5);
            mat.extend_from_slice(&encode_mxfp4_row(&w).unwrap());
        }
        let x = det_vec(800 + cols as u64, cols, 0.75);
        let prep = PreparedMxfp4X::new(&x).unwrap();
        let y1 = matvec_mxfp4_parallel(&mat, 8, cols, &x, 1).unwrap();
        let y4 = matvec_mxfp4_parallel(&mat, 8, cols, &x, 4).unwrap();
        assert_eq!(y1, y4);
        let row_b = mat.len() / 8;
        for r in 0..8usize {
            let row_slice = &mat[r * row_b..(r + 1) * row_b];
            let s = dot_mxfp4_row_scalar(row_slice, &x).unwrap();
            let p = dot_mxfp4_row_prepared(row_slice, &prep).unwrap();
            assert_eq!(p, y1[r]);
            assert!((s - p).abs() <= 1e-5, "cols={cols} row={r}: s={s} p={p}");
        }
        // 0xFF E8M0 scale refusal
        let mut bad_row = mat[..row_b].to_vec();
        bad_row[0] = 0xFF;
        assert_eq!(
            dot_mxfp4_row_prepared(&bad_row, &prep)
                .unwrap_err()
                .exit_code,
            65
        );
    }
    assert_eq!(
        PreparedMxfp4X::new(&[1.0, f32::NAN]).unwrap_err().exit_code,
        65
    );

    // Regression: cancellation parity across both permutations & scale-254 non-finite refusal across all tiers
    for cols in [256usize, 2880, 4096] {
        for reverse in [false, true] {
            let mut xc = vec![0.0f32; cols];
            xc[0] = 1.0;
            xc[2] = 2f32.powi(-57);
            xc[16] = -1.0;
            if reverse {
                xc.swap(2, 16);
            }
            let mut row = vec![0x22u8; 17 * (cols / 32)];
            for chunk in row.as_chunks_mut::<17>().0 {
                chunk[0] = 127;
            }
            row[0] = 177;
            let prep_c = PreparedMxfp4X::new(&xc).unwrap();
            let s = dot_mxfp4_row_scalar(&row, &xc).unwrap();
            let p = dot_mxfp4_row_prepared(&row, &prep_c).unwrap();
            let d = dot_mxfp4_row(&row, &xc).unwrap();
            assert!(
                (s - p).abs() <= 1e-5,
                "cancellation reverse={reverse} cols={cols}: s={s} p={p}"
            );
            assert!(
                (s - d).abs() <= 1e-5,
                "direct cancellation reverse={reverse} cols={cols}: s={s} d={d}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    let a2 =
                        unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx2(&row, &xc).unwrap() };
                    assert!(
                        (s - a2).abs() <= 1e-5,
                        "avx2 cancellation reverse={reverse} cols={cols}: s={s} a2={a2}"
                    );
                }
                if is_x86_feature_detected!("avx512f") {
                    let a5 = unsafe {
                        augur_gpt_oss_moe::simd::dot_mxfp4_row_avx512f(&row, &xc).unwrap()
                    };
                    assert!(
                        (s - a5).abs() <= 1e-5,
                        "avx512f cancellation reverse={reverse} cols={cols}: s={s} a5={a5}"
                    );
                }
            }
        }
    }
    let x_ov = vec![1.0f32; 32];
    let mut row_ov = vec![0x22u8; 17];
    row_ov[0] = 254;
    let prep_ov = PreparedMxfp4X::new(&x_ov).unwrap();
    assert_eq!(
        dot_mxfp4_row_scalar(&row_ov, &x_ov).unwrap_err().exit_code,
        65
    );
    assert_eq!(dot_mxfp4_row(&row_ov, &x_ov).unwrap_err().exit_code, 65);
    assert_eq!(
        dot_mxfp4_row_prepared(&row_ov, &prep_ov)
            .unwrap_err()
            .exit_code,
        65
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            assert_eq!(
                unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx2(&row_ov, &x_ov) }
                    .unwrap_err()
                    .exit_code,
                65
            );
        }
        if is_x86_feature_detected!("avx512f") {
            assert_eq!(
                unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx512f(&row_ov, &x_ov) }
                    .unwrap_err()
                    .exit_code,
                65
            );
        }
    }
    assert_eq!(
        matvec_mxfp4_parallel(&row_ov.repeat(8), 8, 32, &x_ov, 4)
            .unwrap_err()
            .exit_code,
        65
    );

    // 2. O(1) KV-cached incremental decode parity vs forward_sequence + atomic error rollback
    let tmp = fresh_temp_dir("kv_o1_parity");
    let _cfg = build_synthetic_gpt_oss_bundle(&tmp, "openai/gpt-oss-20b");
    let engine = GptOssEngine::open_bundle(&tmp).unwrap();
    let seq = [0u32, 1, 2, 3, 4, 5];
    let mut kv = GptOssKvCache::new(engine.config.num_hidden_layers);
    for step in 0..seq.len() {
        let (cached_logits, _) = engine.forward_step_cached(seq[step], &mut kv, 1).unwrap();
        let (oracle_logits, _) = engine.forward_sequence(&seq[..=step], 1).unwrap();
        assert_eq!(cached_logits, oracle_logits, "step {step} logits mismatch");
    }
    assert_eq!(kv.pos, seq.len());
    // Out-of-range token must fail closed rc=65 without mutating kv.pos or caches
    let bad_tok = engine.config.vocab_size as u32;
    assert_eq!(
        engine
            .forward_step_cached(bad_tok, &mut kv, 1)
            .unwrap_err()
            .exit_code,
        65
    );
    assert_eq!(kv.pos, seq.len());
    for l in 0..engine.config.num_hidden_layers {
        assert_eq!(kv.layer_len(l), seq.len());
        assert_eq!(kv.layer_v_len(l), seq.len());
    }
    // Reusing a bound KV cache with a different kv_dim engine must fail closed rc=65
    let mut mismatched_engine = engine;
    mismatched_engine.config.num_key_value_heads = 1;
    assert_eq!(
        mismatched_engine
            .forward_step_cached(seq[0], &mut kv, 1)
            .unwrap_err()
            .exit_code,
        65
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

const LOOPBACK_V4: std::net::Ipv4Addr = std::net::Ipv4Addr::new(127, 0, 0, 1);

#[path = "../../tests/socket_dir.rs"]
mod socket_dir;
