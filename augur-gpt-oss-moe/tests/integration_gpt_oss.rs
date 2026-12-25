// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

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
    build_bundle_width(dir, model_id, sliding_window, with_biases, yarn_rope, 64)
}

fn build_bundle_width(
    dir: &Path,
    model_id: &str,
    sliding_window: Option<usize>,
    with_biases: bool,
    yarn_rope: bool,
    inter: usize,
) -> GptOssConfig {
    fs::create_dir_all(dir.join("experts")).unwrap();
    let v = 16usize;
    let h = 32usize;
    let nl = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 8usize;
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
                pack.extend_from_slice(&encode_mxfp4_row(&det_vec(s_base + r as u64, h, 0.5)).unwrap());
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
fn test_30579_origin_and_manifest_strictness() {
    assert!(validate_gpt_oss_origin("openai/gpt-oss-20b", Some("Apache-2.0")).is_ok());
    assert!(validate_gpt_oss_origin("openai/gpt-oss-120b", Some("apache-2.0")).is_ok());

    for bad in [
        "open-family-ai/open-family-R1",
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
        validate_gpt_oss_origin("openai/gpt-oss-20b", Some("Proprietary"))
            .unwrap_err()
            .exit_code,
        65
    );

    let route_bad = [concat!("ver", "tex"), concat!("open", "router")];
    for r in route_bad {
        assert_eq!(
            validate_model_origin_and_routes("route", r).unwrap_err().exit_code,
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
        assert!((ref_f32 - scalar_dot).abs() <= 1e-5, "width {width} scalar diff");
        assert!((ref_f32 - auto_dot).abs() <= 1e-5, "width {width} auto diff");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                let d_avx2 = unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx2(&packed, &x).unwrap() };
                assert!((ref_f32 - d_avx2).abs() <= 1e-5, "width {width} avx2 diff");
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let d_avx512 = unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx512f(&packed, &x).unwrap() };
                assert!((ref_f32 - d_avx512).abs() <= 1e-5, "width {width} avx512 diff");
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
    assert_eq!(validate_mxfp4_matrix(&bad_pack, 1, 32).unwrap_err().exit_code, 65);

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
    assert_eq!(argmax_f32(&logits_t1).unwrap(), argmax_f32(&ref_logits).unwrap());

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
    assert!(matches!(gen1.finish_reason, FinishReason::Length | FinishReason::Stop));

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
    assert_eq!(GptOssEngine::open_bundle(&sym_path).err().unwrap().exit_code, 65);
    let _ = fs::remove_dir_all(&sym_dir);

    let hl_dir = fresh_temp_dir("hardlink");
    build_synthetic_gpt_oss_bundle(&hl_dir, "openai/gpt-oss-20b");
    fs::hard_link(hl_dir.join("shard_manifest.json"), hl_dir.join("manifest_alias.json")).unwrap();
    assert_eq!(GptOssEngine::open_bundle(&hl_dir).err().unwrap().exit_code, 65);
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
    assert!(validate_http_bind_addr("127.0.0.1:0").is_ok());
    assert!(validate_http_bind_addr("[::1]:0").is_ok());
    assert!(validate_http_bind_addr(concat!("172.", "18", ".0.1:8080")).is_ok());

    for bad in [
        "0.0.0.0:8080",
        "[::]:8080",
        concat!("[::ff", "ff:127.0.0.1]:8080"),
        concat!("192.168", ".1.50:8080"),
        concat!("10.0", ".0.5:8080"),
        "localhost:8080",
    ] {
        let err = validate_http_bind_addr(bad).unwrap_err();
        assert_eq!(err.exit_code, 65, "expected rc=65 for {bad}");
    }

    if is_readonly_gated() {
        let p = &std::env::temp_dir().join("ro_gate_sock_test.sock");
        assert_eq!(bind_unix_listener_0600(p).err().unwrap().exit_code, 64);
        assert_eq!(bind_http_listener("127.0.0.1:0").err().unwrap().exit_code, 64);
        let wp = &std::env::temp_dir().join("ro_gate_write_test.json");
        assert_eq!(atomic_write_nofollow(wp, b"x").err().unwrap().exit_code, 64);
        return;
    }

    let dir = fresh_temp_dir("daemon");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-20b");
    let eng = GptOssEngine::open_bundle(&dir).unwrap();
    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let http_addr = format!("127.0.0.1:{port}");
    let sock_path = std::env::temp_dir().join(format!(
        "d{}_{}",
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

        let sock_mode = fs::symlink_metadata(&sock_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(sock_mode, 0o600);

        let mut c1 = TcpStream::connect(&http_addr).unwrap();
        c1.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let mut resp1 = String::new();
        c1.read_to_string(&mut resp1).unwrap();
        assert!(resp1.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp1.contains("\"origin_policy\":true"));

        // Valid request with exact model + sampling temperature/top_p + exact prompt_tokens.
        let body = r#"{"model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":2,"temperature":0.8,"top_p":0.7}"#;
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: \t{} \r\n\r\n{}",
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
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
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
                .get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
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

        // Unix socket: reject banned model & > 1 MiB line (NEVER executing prefix), then multi-turn health+infer+shutdown.
        let mut u_bad = UnixStream::connect(&sock_path).unwrap();
        writeln!(u_bad, r#"{{"op":"infer","model":"open-family-ai/open-family-R1","prompt":"hello","max_tokens":0}}"#).unwrap();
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

        writeln!(uw, r#"{{"op":"infer","model":"openai/gpt-oss-20b","prompt":"hello","max_tokens":3}}"#).unwrap();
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
fn test_rodata_hygiene_hashed_30579_markers_and_private_bind_parity() {
    // All the origin policy banned routes must fail closed rc=65 with hashed comparison
    let routes = [
        concat!("open", "router"),
        concat!("crou", "ton"),
        concat!("ver", "tex"),
    ];
    for r in routes {
        let upper_r = r.to_ascii_uppercase();
        let mixed = format!("https://{upper_r}.example/v1");
        let err = validate_model_origin_and_routes("route", &mixed).unwrap_err();
        assert_eq!(err.exit_code, 65, "expected rc=65 for route {r}");
        assert_eq!(err.code, "banned_route_refused");
    }

    // All the origin policy banned origin markers (including mixed case & yi token boundary) must fail rc=65
    let origins = [
        "open-family-v3",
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
        assert!(!err.message.contains("30579"));
    }

    // Non-banned partial token containing "yi" must NOT trip banned_route / origin check (falls through to allowlist)
    let allow_err = validate_gpt_oss_origin("myorg/yikes-model", Some("Apache-2.0")).unwrap_err();
    assert_eq!(allow_err.code, "origin_not_allowlisted");
    assert!(!allow_err.message.contains("30579"));
    let miss_err = validate_gpt_oss_origin("", Some("Apache-2.0")).unwrap_err();
    assert_eq!(miss_err.code, "missing_model_id");
    assert!(!miss_err.message.contains("30579"));

    // Private bind errors must never disclose internal bridge IP string
    let bad_err = validate_http_bind_addr(concat!("192.168", ".1.50:8080")).unwrap_err();
    assert_eq!(bad_err.exit_code, 65);
    assert!(!bad_err.message.contains(concat!("172.", "18")));
    let parse_err = validate_http_bind_addr("not-an-ip").unwrap_err();
    assert_eq!(parse_err.exit_code, 65);
    assert!(!parse_err.message.contains(concat!("172.", "18")));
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
fn test_pack_hf_streaming_shards_origin_tamper_and_delete() {
    use augur_gpt_oss_moe::pack_hf::pack_hf_dir;

    let tmp = fresh_temp_dir("pack_hf");
    let hf_dir = tmp.join("hf");
    let out_dir = tmp.join("packed");
    let out_del_dir = tmp.join("packed_del");
    std::fs::create_dir_all(&hf_dir).unwrap();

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
    std::fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();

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
        ("model.layers.0.input_layernorm.weight", "F32", &[32], &norm0),
        ("model.layers.0.post_attention_layernorm.weight", "F32", &[32], &norm0),
        ("model.layers.0.self_attn.q_proj.weight", "F32", &[32, 32], &q_proj),
        ("model.layers.0.self_attn.k_proj.weight", "F32", &[32, 32], &k_proj),
        ("model.layers.0.self_attn.v_proj.weight", "F32", &[32, 32], &v_proj),
        ("model.layers.0.self_attn.o_proj.weight", "F32", &[32, 32], &o_proj),
        ("model.layers.0.mlp.router.weight", "F32", &[2, 32], &router),
    ]);

    let gate0 = f32_to_le_bytes(&det_vec(7, 32 * 32, 0.1));
    let up0 = f32_to_le_bytes(&det_vec(8, 32 * 32, 0.1));
    let down0 = f32_to_le_bytes(&det_vec(9, 32 * 32, 0.1));
    let gate1 = f32_to_le_bytes(&det_vec(10, 32 * 32, 0.1));
    let up1 = f32_to_le_bytes(&det_vec(11, 32 * 32, 0.1));
    let down1 = f32_to_le_bytes(&det_vec(12, 32 * 32, 0.1));
    let shard2 = build_safetensors_bytes(&[
        ("model.layers.0.mlp.experts.0.gate_proj.weight", "F32", &[32, 32], &gate0),
        ("model.layers.0.mlp.experts.0.up_proj.weight", "F32", &[32, 32], &up0),
        ("model.layers.0.mlp.experts.0.down_proj.weight", "F32", &[32, 32], &down0),
        ("model.layers.0.mlp.experts.1.gate_proj.weight", "F32", &[32, 32], &gate1),
        ("model.layers.0.mlp.experts.1.up_proj.weight", "F32", &[32, 32], &up1),
        ("model.layers.0.mlp.experts.1.down_proj.weight", "F32", &[32, 32], &down1),
    ]);

    let s1_path = hf_dir.join("model-00001-of-00002.safetensors");
    let s2_path = hf_dir.join("model-00002-of-00002.safetensors");
    std::fs::write(&s1_path, &shard1).unwrap();
    std::fs::write(&s2_path, &shard2).unwrap();

    // 1. Non-destructive pack-hf via CLI (with AUG_READONLY_GATE=0 for temp out_dir write)
    if augur_gpt_oss_moe::security::is_readonly_gated() {
        assert_eq!(
            pack_hf_dir(&hf_dir, &out_dir, false).unwrap_err().exit_code,
            64
        );
    }
    let bin = env!("CARGO_BIN_EXE_augur-gpt-oss-moe");
    let st1 = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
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

    // 2. CLI AUG_READONLY_GATE=1 blocks pack-hf with rc=64
    let ro_out = tmp.join("ro_out");
    let ro_status = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "1")
        .args([
            "pack-hf",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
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
        .env("AUG_READONLY_GATE", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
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
        cfg_json.replace("openai/gpt-oss-20b", "open-family-ai/open-family-R1"),
    )
    .unwrap();
    std::fs::write(bad_hf.join("tokenizer.json"), tok_json).unwrap();
    std::fs::write(bad_hf.join("model.safetensors"), &shard1).unwrap();
    let st_bad = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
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

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let bind_addr = format!("127.0.0.1:{port}");
    let sock_path = std::env::temp_dir().join(format!("s{}", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);

    let bin = env!("CARGO_BIN_EXE_augur-gpt-oss-moe");
    // Accept a connection into the backlog but never send a reply.
    let stalled = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut child = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_GPT_PEERS", stalled.local_addr().unwrap().to_string())
        .env("AUGUR_MAX_RTT_MS", "20")
        .env("AUGUR_MESH_KEY", "s".repeat(32))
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
    c1.shutdown(std::net::Shutdown::Write).unwrap();
    let mut resp = String::new();
    c1.read_to_string(&mut resp).unwrap();
    assert!(resp.contains("Content-Type: text/event-stream"), "resp={resp}");
    assert!(resp.contains("chat.completion.chunk"), "resp={resp}");
    assert!(resp.contains("data: [DONE]"), "resp={resp}");

    let request = |body: &str| {
        let mut socket = TcpStream::connect(&bind_addr).unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        response
    };
    let json_response = request(&body.replace("true", "false"));
    let warm_response = request(body);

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
    c3.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut hresp = String::new();
    c3.read_to_string(&mut hresp).unwrap();
    assert!(hresp.contains("200 OK"), "hresp={hresp}");

    if let Ok(mut us) = UnixStream::connect(&sock_path) {
        let _ = us.write_all(b"{\"op\":\"shutdown\"}\n");
    }
    let _ = child.wait();
    assert!(resp.contains("\"prefix_cache_hits\":0"));
    assert!(resp.contains("\"usage\":"));
    assert!(hresp.contains("\"prefix_kv_cache_tokens\":1"), "{hresp}");
    assert!(hresp.contains("\"mesh_peers\":[{") && hresp.contains("\"cooldown\":true"));
    assert!(hresp.contains("\"misses\":4") && hresp.contains("\"latency_us\":"));
    assert!(!hresp.contains(&"s".repeat(32)));
    assert!(json_response.contains("\"prefix_cache_hits\":1"), "{json_response}");
    assert!(warm_response.contains("\"prefix_cache_hits\":1"), "{warm_response}");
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
    for (i, freq) in inv_freq[..half].iter().enumerate() {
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
fn test_pack_hf_stacked_experts_and_hf_tokenizer() {
    use augur_gpt_oss_moe::security::sha256_bytes;
    let tmp = fresh_temp_dir("pack_hf_stacked");
    let hf_dir = tmp.join("hf");
    std::fs::create_dir_all(&hf_dir).unwrap();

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
            "unk_token": "<unk>",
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
        ("model.embed_tokens.weight", "F32", vec![v, h], vec![0u8; v * h * 4]),
        ("model.norm.weight", "F32", vec![h], vec![0u8; h * 4]),
        ("lm_head.weight", "F32", vec![v, h], vec![0u8; v * h * 4]),
        ("model.layers.0.input_layernorm.weight", "F32", vec![h], vec![0u8; h * 4]),
        ("model.layers.0.post_attention_layernorm.weight", "F32", vec![h], vec![0u8; h * 4]),
        ("model.layers.0.self_attn.q_proj.weight", "F32", vec![q_dim, h], vec![0u8; q_dim * h * 4]),
        ("model.layers.0.self_attn.k_proj.weight", "F32", vec![kv_dim, h], vec![0u8; kv_dim * h * 4]),
        ("model.layers.0.self_attn.v_proj.weight", "F32", vec![kv_dim, h], vec![0u8; kv_dim * h * 4]),
        ("model.layers.0.self_attn.o_proj.weight", "F32", vec![h, q_dim], vec![0u8; h * q_dim * 4]),
        ("model.layers.0.self_attn.sinks", "F32", vec![4], vec![0u8; 4 * 4]),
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
        ("model.layers.0.mlp.router.weight", "F32", vec![e_cnt, h], vec![0u8; e_cnt * h * 4]),
        ("model.layers.0.mlp.router.bias", "F32", vec![e_cnt], vec![0u8; e_cnt * 4]),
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
    std::fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();
    std::fs::write(hf_dir.join("model-00001-of-00002.safetensors"), &s1).unwrap();
    std::fs::write(hf_dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
    let sums = format!(
        "{}  config.json\n{}  tokenizer.json\n{}  model-00001-of-00002.safetensors\n{}  model-00002-of-00002.safetensors\n",
        sha256_bytes(cfg_json.as_bytes()),
        sha256_bytes(tok_json.as_bytes()),
        sha256_bytes(&s1),
        sha256_bytes(&s2),
    );
    std::fs::write(hf_dir.join("SHA256SUMS"), sums).unwrap();

    let bin = env!("CARGO_BIN_EXE_augur-gpt-oss-moe");
    // Missing --model-id / --license on unmodified HF config.json must fail closed rc=65
    let st_missing = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--out-dir",
            tmp.join("out_missing").to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(st_missing.code(), Some(65));

    // Success with --model-id and --license
    let out_ok = tmp.join("out_ok");
    let st_ok = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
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
            dot_mxfp4_row_prepared(&bad_row, &prep).unwrap_err().exit_code,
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
            assert!((s - p).abs() <= 1e-5, "cancellation reverse={reverse} cols={cols}: s={s} p={p}");
            assert!((s - d).abs() <= 1e-5, "direct cancellation reverse={reverse} cols={cols}: s={s} d={d}");
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    let a2 = unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx2(&row, &xc).unwrap() };
                    assert!((s - a2).abs() <= 1e-5, "avx2 cancellation reverse={reverse} cols={cols}: s={s} a2={a2}");
                }
                if is_x86_feature_detected!("avx512f") {
                    let a5 = unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx512f(&row, &xc).unwrap() };
                    assert!((s - a5).abs() <= 1e-5, "avx512f cancellation reverse={reverse} cols={cols}: s={s} a5={a5}");
                }
            }
        }
    }
    let x_ov = vec![1.0f32; 32];
    let mut row_ov = vec![0x22u8; 17];
    row_ov[0] = 254;
    let prep_ov = PreparedMxfp4X::new(&x_ov).unwrap();
    assert_eq!(dot_mxfp4_row_scalar(&row_ov, &x_ov).unwrap_err().exit_code, 65);
    assert_eq!(dot_mxfp4_row(&row_ov, &x_ov).unwrap_err().exit_code, 65);
    assert_eq!(dot_mxfp4_row_prepared(&row_ov, &prep_ov).unwrap_err().exit_code, 65);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            assert_eq!(unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx2(&row_ov, &x_ov) }.unwrap_err().exit_code, 65);
        }
        if is_x86_feature_detected!("avx512f") {
            assert_eq!(unsafe { augur_gpt_oss_moe::simd::dot_mxfp4_row_avx512f(&row_ov, &x_ov) }.unwrap_err().exit_code, 65);
        }
    }
    assert_eq!(matvec_mxfp4_parallel(&row_ov.repeat(8), 8, 32, &x_ov, 4).unwrap_err().exit_code, 65);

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
        engine.forward_step_cached(bad_tok, &mut kv, 1).unwrap_err().exit_code,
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
        mismatched_engine.forward_step_cached(seq[0], &mut kv, 1).unwrap_err().exit_code,
        65
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(target_os = "linux")]
#[test]
fn mesh_native_peer() {
    use std::{io::{BufRead, BufReader, Read}, net::TcpListener, process::{Command, Stdio}};
    // Isolate environment and rlimit changes from parallel test cases.
    if std::env::var_os("AUGUR_FIXTURE_CHILD").is_none() {
        assert!(Command::new(std::env::current_exe().unwrap())
            .args(["--exact","mesh_native_peer","--nocapture"])
            .env("AUGUR_FIXTURE_CHILD","1").env("AUGUR_MESH_KEY","z".repeat(32))
            .env("AUGUR_MAX_RTT_MS","250").env_remove("AUGUR_GPT_PEERS").env_remove("AUGUR_GEMMA_PEERS")
            .status().unwrap().success());
        return;
    }
    struct Worker(std::process::Child);
    impl Drop for Worker {
        fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
    }
    let dir = fresh_temp_dir("mesh");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-120b");
    let run = || {
        let engine = GptOssEngine::open_bundle(&dir).unwrap();
        let (y,t) = engine.forward_sequence(&[1,2],1).unwrap();
        (y,t.peak_live_expert_mmaps)
    };
    let mut peers = Vec::new();
    let mut workers = Vec::new();
    for _ in 0..2 {
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut child = Worker(Command::new(env!("CARGO_BIN_EXE_augur-gpt-oss-moe"))
            .args(["peer-serve","--bind",&addr,"--bundle"]).arg(&dir)
            .args(["--max-ram-mb","128"]).stdout(Stdio::piped()).spawn().unwrap());
        let mut ready = String::new();
        BufReader::new(child.0.stdout.take().unwrap()).read_line(&mut ready).unwrap();
        assert!(ready.starts_with("peer ready"));
        let limits = std::fs::read_to_string(format!("/proc/{}/limits",child.0.id())).unwrap();
        assert!(limits.lines().any(|s| s.starts_with("Max address space") && s.contains("134217728")));
        peers.push(addr);
        workers.push(child);
    }
    let baseline = run();
    assert!(baseline.1 > 0);
    std::env::set_var("AUGUR_GPT_PEERS",peers.join(","));
    let distributed = run();
    assert_eq!(distributed.1,0);
    assert_eq!(distributed.0,baseline.0);
    drop(workers);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    std::env::set_var("AUGUR_GPT_PEERS",listener.local_addr().unwrap().to_string());
    let dropper = std::thread::spawn(move || {
        let (mut con,_) = listener.accept().unwrap();
        con.read_exact(&mut [0;16]).unwrap();
        drop(con);
    });
    let fallback = run();
    assert_eq!(fallback, baseline);
    dropper.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn prefix_reuses_longest_branch_and_evicts_lru() {
    let dir = fresh_temp_dir("prefix_lru");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-120b");
    let engine = GptOssEngine::open_bundle(&dir).unwrap();
    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();
    let run = |prompt| engine.generate(&tok, prompt, 1, 1).unwrap();
    let first = run("abc");
    for p in ["d", "e", "f"] {
        assert_eq!(run(p).telemetry.prefix_cache_hits, 0);
    }
    let warm = run("abc");
    assert_eq!(warm.telemetry.prefix_cache_hits, 3);
    assert_eq!(warm.telemetry.total_expert_calls, 0);
    assert_eq!(first.token_ids, warm.token_ids);
    run("g");
    assert_eq!(run("d").telemetry.prefix_cache_hits, 0);
    assert_eq!(run("ah").telemetry.prefix_cache_hits, 1);
    let branch = run("abd");
    assert_eq!(branch.telemetry.prefix_cache_hits, 2);
    let cold = GptOssEngine::open_bundle(&dir).unwrap().generate(&tok, "abd", 1, 1).unwrap();
    assert_eq!(branch.token_ids, cold.token_ids);
    assert_eq!(run("ab").telemetry.prefix_cache_hits, 1);
    assert_eq!(run("ab").telemetry.prefix_cache_hits, 2);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cancelled_prefill_keeps_snapshot_and_decode_checks_without_output() {
    use augur_gpt_oss_moe::model::GenerateOptions;
    let dir = fresh_temp_dir("cancel_kv");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-120b");
    let engine = GptOssEngine::open_bundle(&dir).unwrap();
    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();
    let opts = GenerateOptions {
        max_tokens: 4, threads: 1, temperature: 0.0, top_p: 1.0, seed: 1,
    };
    engine.generate(&tok, "a", 1, 1).unwrap();
    let mut checks = 0;
    let result = engine.generate_streaming_cancellable(&tok, "abcdefgh", &opts, || {
        checks += 1;
        checks < 20
    }, |_, _| panic!("cancelled prefill emitted output"));
    assert_eq!(result.unwrap_err().code, "stream_aborted");
    assert_eq!(engine.prefix_kv_cache_tokens(), 1);
    assert_eq!(engine.generate(&tok, "abcdefgh", 1, 1).unwrap().telemetry.prefix_cache_hits, 1);

    // All non-EOS vocabulary entries are hidden controls. No writer
    // callback can detect disconnection during this decode.
    let hidden = Tokenizer::from_json_bytes(br#"{"vocab":["eos","<|end|>","<|end|>","<|end|>","<|end|>","<|end|>","<|end|>","<|end|>","a","<|end|>","<|end|>","<|end|>","<|end|>","<|end|>","<|end|>","<|end|>"],"unk_token_id":0,"eos_token_id":0}"#).unwrap();
    let mut polls = 0;
    let result = engine.generate_streaming_cancellable(&hidden, "a", &opts, || {
        polls += 1;
        polls < 7
    }, |_, _| panic!("unexpected visible token"));
    assert_eq!(result.unwrap_err().code, "stream_aborted");
    assert_eq!(polls, 7);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fin_inside_prefill_and_decode() {
    use augur_gpt_oss_moe::security::parse_sha256sums_map;
    use augur_moe_mmap::mesh;
    use std::net::Shutdown;
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    // Isolate the daemon, mesh and their environment from concurrent cargo tests.
    if std::env::var_os("GPT_TEST_LOOPBACK_MESH").is_none() {
        let dir = fresh_temp_dir("fin");
        build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-120b");
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fin_inside_prefill_and_decode", "--nocapture"])
            .current_dir(&dir)
            .env("GPT_TEST_LOOPBACK_MESH", &addr)
            .env("AUG_READONLY_GATE", "0")
            .env("AUGUR_GPT_PEERS", addr)
            .env("AUGUR_MAX_RTT_MS", "250")
            .env("AUGUR_MESH_KEY", "m".repeat(32))
            .status()
            .unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert!(status.success());
        return;
    };
    let addr: std::net::SocketAddr = std::env::var("GPT_TEST_LOOPBACK_MESH")
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(addr.ip(), std::net::Ipv4Addr::LOCALHOST);
    assert_eq!(std::env::var("AUGUR_GPT_PEERS").unwrap(), addr.to_string());
    let dir = std::env::current_dir().unwrap();
    let bank = mesh::bank("GPT", &parse_sha256sums_map(&dir).unwrap());
    let peer = mesh::Server::bind(addr, bank, 32, 2, 8).unwrap();
    // Four experts per layer. Stop on the first expert of a specific token,
    // before the model can advance to layer two. No timing guesses.
    let calls = Arc::new(AtomicU64::new(0));
    let observed = calls.clone();
    let (arm, trigger) = mpsc::channel::<u64>();
    let (hit, paused) = mpsc::channel();
    let (resume, wait) = mpsc::channel();
    let bound = Duration::from_secs(3);
    std::thread::spawn(move || {
        let mut stop = None;
        peer.serve(move |layer, _, x| {
            let index = observed.fetch_add(1, Ordering::SeqCst);
            if let Ok(at) = trigger.try_recv() {
                stop = Some(at);
            }
            if stop == Some(index) {
                hit.send(layer).unwrap();
                wait.recv_timeout(bound).unwrap();
            }
            Ok(vec![0.0; x.len()])
        })
        .unwrap();
    });
    let engine = GptOssEngine::open_bundle(&dir).unwrap();
    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let http = probe.local_addr().unwrap();
    drop(probe);
    std::thread::spawn(move || {
        serve_daemon(&engine, &tok, None, Some(&http.to_string()), 1).unwrap()
    });
    let connect = || {
        let start = Instant::now();
        loop {
            if let Ok(s) = TcpStream::connect(http) {
                s.set_read_timeout(Some(bound)).unwrap();
                return s;
            }
            assert!(start.elapsed() < bound);
            std::thread::yield_now();
        }
    };
    let read = |mut s: TcpStream| {
        let mut reply = String::new();
        s.read_to_string(&mut reply).unwrap();
        reply
    };
    let request = |prompt: &str, stream: bool, max: usize| {
        let mut s = connect();
        let body = format!(
            r#"{{"prompt":"{prompt}","stream":{stream},"max_tokens":{max},"temperature":0.0}}"#
        );
        write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        s
    };
    let health = || {
        let mut s = connect();
        s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        read(s)
    };
    for p in ["a", "c", "d", "e"] {
        let response = read(request(p, false, 1));
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    }
    assert_eq!(calls.load(Ordering::SeqCst), 32);
    assert!(health().contains("\"disconnect_aborts\":0"));
    // Exercise both FIN forms on JSON prefill, then reset an SSE decode
    // with an unread response, as well as graceful disconnects in both modes.
    let trials = [
        (false, false),
        (false, true),
        (true, true),
        (true, false),
        (false, false),
        (true, true),
    ];
    for (i, (sse, decode)) in trials.into_iter().enumerate() {
        // 'a' hits the warm cache, 'b' is one new prefill token.
        let at = calls.load(Ordering::SeqCst) + if decode { 8 } else { 0 };
        arm.send(at).unwrap();
        let mut s = request(if decode { "ab" } else { "abcdefgh" }, sse, 64);
        assert_eq!(paused.recv_timeout(bound).unwrap(), 0);
        let reset = i == trials.len() - 1;
        if reset {
            assert_eq!(s.peek(&mut [0]).unwrap(), 1);
        } else if sse {
            let mut reader = BufReader::new(&mut s);
            let mut line = String::new();
            while !line.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            }
            assert!(line.starts_with("HTTP/1.1 200 OK"));
            if decode {
                line.clear();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                assert!(
                    line.starts_with("data: ") && line.contains("delta"),
                    "{line}"
                );
            }
        }
        if i == trials.len() - 1 {
            let queued = request("abcdefgh", false, 64);
            queued.shutdown(Shutdown::Write).unwrap();
            assert!(read(queued).is_empty(), "queued request ran while busy");
        }
        let start = Instant::now();
        if i == 0 {
            // Observe server EOF directly after sending FIN during generation.
            s.shutdown(Shutdown::Write).unwrap();
            resume.send(()).unwrap();
            assert!(read(s).is_empty(), "abandoned prefill produced a response");
        } else {
            if !reset {
                s.shutdown(Shutdown::Both).unwrap();
            }
            drop(s);
            resume.send(()).unwrap();
        }
        let status = loop {
            let status = health();
            if status.contains(&format!(
                "\"disconnect_aborts\":{}",
                i + 1 + usize::from(reset)
            )) {
                break status;
            }
            assert!(start.elapsed() < bound, "{status}");
        };
        assert!(start.elapsed() < bound);
        assert!(
            status.starts_with("HTTP/1.1 200 OK")
                && status.contains("\"prefix_kv_cache_tokens\":4"),
            "{status}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), at + 4, "ran another layer");
        for p in ["a", "c", "d", "e"] {
            let reply = read(request(p, sse, 1));
            assert!(
                reply.starts_with("HTTP/1.1 200 OK") && reply.contains("\"prefix_cache_hits\":1"),
                "{reply}"
            );
            assert_eq!(reply.ends_with("data: [DONE]\n\n"), sse);
        }
    }
    assert!(health().contains("\"disconnect_aborts\":7"));
}

#[test]
fn failed_delta_does_not_promote_or_evict_a_warm_prefix() {
    use augur_gpt_oss_moe::model::GenerateOptions;
    let dir = fresh_temp_dir("failed_delta");
    build_synthetic_gpt_oss_bundle(&dir, "openai/gpt-oss-120b");
    let engine = GptOssEngine::open_bundle(&dir).unwrap();
    let tok = Tokenizer::from_json_path(&dir.join("tokenizer.json")).unwrap();
    let run = |prompt| engine.generate(&tok, prompt, 1, 1).unwrap();
    for p in ["a", "c", "d", "e"] {
        run(p);
    }
    let opts = GenerateOptions {
        max_tokens: 4,
        threads: 1,
        temperature: 0.0,
        top_p: 1.0,
        seed: 1,
    };
    let failed = engine.generate_streaming(&tok, "ab", &opts, |_, _| Err(()));
    assert_eq!(failed.unwrap_err().code, "stream_aborted");
    assert_eq!(engine.prefix_kv_cache_tokens(), 4);
    run("f");
    for p in ["c", "d", "e", "f"] {
        assert_eq!(run(p).telemetry.prefix_cache_hits, 1);
    }
    assert_eq!(run("a").telemetry.prefix_cache_hits, 0);
    fs::remove_dir_all(dir).unwrap();
}
mod neurons {
    use super::*;
    use augur_gpt_oss_moe::model::neuron_fastpath::Options;
    use augur_gpt_oss_moe::security::{strict_json_parse, JsonValue};
    use std::process::Command;

    fn setup() -> (PathBuf, PathBuf) {
        let dir = fresh_temp_dir("neurons");
        let model = dir.join("model");
        build_synthetic_gpt_oss_bundle(&model, "openai/gpt-oss-120b");
        (dir, model)
    }
    fn seal(b: &mut Vec<u8>) {
        let hex = sha256_bytes(b);
        for i in (0..64).step_by(2) {
            b.push(u8::from_str_radix(&hex[i..i + 2], 16).unwrap());
        }
    }
    fn index(rows: &[u32], tokens: &[u32]) -> Vec<u8> {
        index_width(rows, tokens, 64)
    }
    fn index_width(rows: &[u32], tokens: &[u32], width: u32) -> Vec<u8> {
        let mut b = b"AUGNIDX1".to_vec();
        let mut push = |i: u32| b.extend_from_slice(&i.to_le_bytes());
        for x in [
            1,
            2,
            width,
            16,
            u32::from(!tokens.is_empty()),
            tokens.len() as u32,
        ] {
            push(x)
        }
        for _ in 0..2 {
            push(rows.len() as u32);
            for &r in rows {
                push(r);
            }
        }
        for &t in tokens {
            push(t)
        }
        seal(&mut b);
        b
    }
    fn opts(p: &Path) -> Options {
        Options {
            index: Some(p.to_owned()),
            ..Options::default()
        }
    }
    fn stat(engine: &GptOssEngine, k: &str) -> u64 {
        let mut map = BTreeMap::new();
        engine.neuron_health(&mut map);
        map[k].as_u64().unwrap()
    }
    #[test]
    fn fails_closed_at_startup() {
        let (d, m) = setup();
        let p = d.join("index");
        let refuse = || {
            let result = Command::new(env!("CARGO_BIN_EXE_augur-gpt-oss-moe"))
                .args(["infer", "--moe-bundle"])
                .arg(&m)
                .env("AUGUR_120B_NEURON_INDEX", &p)
                .output()
                .unwrap();
            assert_eq!(result.status.code(), Some(65), "{:?}", result);
            assert!(String::from_utf8_lossy(&result.stderr).contains("neuron_index"));
        };
        refuse();
        let data = index(&[0, 63], &[0, 1, 15]);
        let mut corrupt = data.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        let mut cases = vec![
            corrupt,
            data[..63].to_vec(),
            index(&[1, 3, 1], &[]),
            index(&[64], &[]),
            index(&[], &[1, 2, 1]),
            index(&[], &[16]),
        ];
        for offset in [0, 8, 12, 16, 20, 24, 28, 32] {
            let mut b = data[..data.len() - 32].to_vec();
            b[offset] ^= 0x40;
            seal(&mut b);
            cases.push(b);
        }
        for b in cases {
            fs::write(&p, b).unwrap();
            refuse();
        }
        fs::File::create(&p)
            .unwrap()
            .set_len(64 * 1024 * 1024 + 1)
            .unwrap();
        refuse();
        fs::write(&p, &data).unwrap();
        let other = d.join("copy");
        fs::hard_link(&p, &other).unwrap();
        refuse();
        fs::remove_file(&p).unwrap();
        symlink(&other, &p).unwrap();
        refuse();
        fs::remove_file(&p).unwrap();
        fs::create_dir(&p).unwrap();
        refuse();
        for x in [f32::NAN, f32::INFINITY, -1.] {
            assert!(GptOssEngine::open_with_neurons(
                &m,
                Options {
                    margin: Some(x),
                    ..Default::default()
                }
            )
            .is_err());
        }
        fs::remove_dir_all(d).unwrap()
    }
    #[test]
    fn full_density_bit_parity_and_sparse_work() {
        let (d, m) = setup();
        let p = d.join("index");
        let dense = GptOssEngine::open_bundle(&m).unwrap();
        let expected = dense.forward_sequence(&[1, 2, 4], 1).unwrap().0;
        for rows in [vec![], (0..64).collect()] {
            fs::write(&p, index(&rows, &[])).unwrap();
            let fast = GptOssEngine::open_with_neurons(&m, opts(&p)).unwrap();
            let scores = fast.forward_sequence(&[1, 2, 4], 1).unwrap().0;
            assert!(expected
                .iter()
                .zip(scores)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            let tok = Tokenizer::from_json_path(&m.join("tokenizer.json")).unwrap();
            assert_eq!(
                dense.generate(&tok, "a", 5, 1).unwrap().token_ids,
                fast.generate(&tok, "a", 5, 1).unwrap().token_ids
            );
            assert_eq!(stat(&fast, "sparse_ffn_rows_skipped"), 0);
        }
        fs::write(&p, index(&[1, 32, 63], &[])).unwrap();
        let sparse = GptOssEngine::open_with_neurons(&m, opts(&p)).unwrap();
        let (scores, t) = sparse.forward_sequence(&[1, 2, 4], 1).unwrap();
        assert_eq!(
            stat(&sparse, "sparse_ffn_rows_skipped"),
            61 * t.total_expert_calls as u64
        );
        assert!(scores.iter().all(|v| v.is_finite()));
        assert_ne!(expected, scores);
        fs::remove_dir_all(d).unwrap()
    }
    #[test]
    fn shortlist_hit_and_dense_fallback() {
        let (d, m) = setup();
        let p = d.join("index");
        fs::write(&p, index(&[], &[1, 3, 6])).unwrap();
        let dense = GptOssEngine::open_bundle(&m).unwrap();
        let expected = dense.forward_sequence(&[1], 1).unwrap().0;
        for threshold in [0., f32::MAX] {
            let fast = GptOssEngine::open_with_neurons(
                &m,
                Options {
                    shortlist_margin: Some(threshold),
                    ..opts(&p)
                },
            )
            .unwrap();
            let scores = fast.forward_sequence(&[1], 1).unwrap().0;
            if threshold == 0. {
                assert_eq!(stat(&fast, "shortlist_hits"), 1);
                for i in 0..16 {
                    assert_eq!(
                        scores[i],
                        if [1, 3, 6].contains(&i) {
                            expected[i]
                        } else {
                            f32::MIN
                        }
                    );
                }
            } else {
                assert_eq!(stat(&fast, "shortlist_fallbacks"), 1);
                assert_eq!(scores, expected);
            }
        }
        fs::remove_dir_all(d).unwrap()
    }
    #[test]
    fn profile_roundtrip_and_gate() {
        let (d, m) = setup();
        let p = d.join("hot");
        let run = |gate: &str, dst: &Path| {
            Command::new(env!("CARGO_BIN_EXE_augur-gpt-oss-moe"))
                .args(["infer", "--prompt", "a", "--threads", "1", "--moe-bundle"])
                .arg(&m)
                .env("AUGUR_120B_PROFILE_NEURONS_OUT", dst)
                .env("AUG_READONLY_GATE", gate)
                .output()
                .unwrap()
        };
        for gate in ["1", "", " 0"] {
            assert!(!run(gate, &p).status.success());
            assert!(!p.exists());
        }
        assert!(!run("0", &m.join("dense_weights.bin")).status.success());
        symlink(m.join("tokenizer.json"), &p).unwrap();
        assert!(!run("0", &p).status.success());
        fs::remove_file(&p).unwrap();
        let r = run("0", &p);
        assert!(r.status.success(), "{r:?}");
        let b = fs::read(&p).unwrap();
        assert_eq!(
            fs::metadata(&p).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(run("0", &p).status.success());
        assert_eq!(b, fs::read(&p).unwrap());
        let fast = GptOssEngine::open_with_neurons(&m, opts(&p)).unwrap();
        fast.forward_sequence(&[1], 1).unwrap();
        assert!(stat(&fast, "sparse_ffn_rows_skipped") > 0);
        fs::remove_dir_all(d).unwrap()
    }
    fn native(m: &Path, mode: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gpt-oss-moe"));
        cmd.arg(mode)
            .arg("--moe-bundle")
            .arg(m)
            .args(["--threads", "1"])
            .env("AUG_READONLY_GATE", "0");
        if mode == "infer" {
            cmd.args(["--prompt", "a", "--max-tokens", "1"]);
        }
        cmd
    }
    fn code(cmd: &mut Command, expected: i32) -> Vec<u8> {
        let out = cmd.output().unwrap();
        assert_eq!(out.status.code(), Some(expected), "{cmd:?} {out:?}");
        out.stdout
    }
    fn trace_pairs(path: &Path, id: &str) -> Vec<(u64, u64)> {
        let bytes = fs::read(path).unwrap();
        assert_eq!(bytes.last(), Some(&b'\n'));
        assert_eq!(bytes.iter().filter(|&&b| b == b'\n').count(), 1);
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let obj = strict_json_parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
        assert_eq!(obj.as_obj().unwrap().len(), 2);
        assert_eq!(obj.get("id").unwrap().as_str(), Some(id));
        let pairs = obj.get("experts").unwrap().as_arr().unwrap();
        assert!((1..=256).contains(&pairs.len()));
        let pairs: Vec<_> = pairs
            .iter()
            .map(|p| {
                let [l, e] = p.as_arr().unwrap() else {
                    panic!()
                };
                let pair = (l.as_u64().unwrap(), e.as_u64().unwrap());
                assert!(pair.0 < 2 && pair.1 < 8);
                pair
            })
            .collect();
        assert_eq!(
            pairs
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            pairs.len()
        );
        pairs
    }
    #[test]
    fn native_trace_real_routing_and_exclusive_publication() {
        let (d, m) = setup();
        // Two synthetic routers with different known top-four sets. Zero just
        // their matrix rows, then set the bias so all tokens select these sets.
        let dense = m.join("dense_weights.bin");
        let mut data = fs::read(&dense).unwrap();
        let old = sha256_bytes(&data);
        let start = 16 * 32 * 2 + 32;
        let stride = 2 * 32 + (32 + 16 + 16 + 32) * 32 + 32 + 16 + 16 + 32 + 4 + 8 * 32 + 8;
        for l in 0..2 {
            let end = 4 * (start + (l + 1) * stride);
            data[end - 4 * (8 * 32 + 8)..end].fill(0);
            for id in (4 * l)..(4 * l + 4) {
                let off = end - 32 + id * 4;
                data[off..off + 4].copy_from_slice(&3f32.to_le_bytes());
            }
        }
        fs::write(&dense, &data).unwrap();
        let sums = m.join("SHA256SUMS");
        fs::write(
            &sums,
            fs::read_to_string(&sums)
                .unwrap()
                .replace(&old, &sha256_bytes(&data)),
        )
        .unwrap();
        let out = d.join("trace");
        let baseline = code(native(&m, "infer").args(["--prompt", "abc"]), 0);
        let run = || {
            let mut cmd = native(&m, "infer");
            cmd.args(["--prompt", "abc", "--export-routing-trace"])
                .arg(&out);
            cmd
        };
        assert_eq!(code(&mut run(), 0), baseline);
        let expected = vec![
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (1, 7),
        ];
        assert_eq!(trace_pairs(&out, "turn1"), expected);
        let b = fs::read(&out).unwrap();
        code(&mut run(), 65);
        assert_eq!(fs::read(&out).unwrap(), b);
        fs::remove_file(&out).unwrap();
        let id = "r\"s\\1🧭";
        code(
            run()
                .args(["--trace-prompt-id", id])
                .env("AUGUR_120B_TRACE_PROMPT_ID", "\n")
                .env("AUGUR_120B_EXPORT_ROUTING_TRACE", ""),
            0,
        );
        assert_eq!(trace_pairs(&out, id), expected);
        assert_eq!(fs::read(dense).unwrap(), data);
        fs::remove_dir_all(d).unwrap();
    }
    #[test]
    fn trace_gate_paths_and_concurrent_writers() {
        let (d, m) = setup();
        let out = d.join("trace");
        let cmd = || {
            let mut cmd = native(&m, "infer");
            cmd.arg("--export-routing-trace").arg(&out);
            cmd
        };
        for gate in ["1", "", " 0", "0\n", "false"] {
            code(cmd().env("AUG_READONLY_GATE", gate), 64);
        }
        code(cmd().env_remove("AUG_READONLY_GATE"), 64);
        assert!(!out.exists());
        symlink("missing", &out).unwrap();
        code(&mut cmd(), 65);
        fs::remove_file(&out).unwrap();
        let link = d.join("link");
        symlink(&d, &link).unwrap();
        for p in [link.join("trace"), m.join("trace")] {
            code(native(&m, "infer").arg("--export-routing-trace").arg(p), 65);
        }
        fs::set_permissions(&d, fs::Permissions::from_mode(0o777)).unwrap();
        code(&mut cmd(), 65);
        fs::set_permissions(&d, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(!out.exists());
        let mut children: Vec<_> = (0..2)
            .map(|_| {
                cmd()
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .unwrap()
            })
            .collect();
        let mut codes: Vec<_> = children
            .iter_mut()
            .map(|c| c.wait().unwrap().code().unwrap())
            .collect();
        codes.sort_unstable();
        assert_eq!(codes, [0, 65]);
        trace_pairs(&out, "turn1");
        assert!(!fs::read_dir(&d).unwrap().any(|e| e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".augur-route-")));
        fs::remove_dir_all(d).unwrap();
    }
    #[test]
    fn native_effective_options_and_profile_limit() {
        let (d, m) = setup();
        let p = d.join("index");
        for mode in ["infer", "serve"] {
            for bad in [
                vec!["--early-exit-margin", "NaN"],
                vec!["--shortlist-margin", "inf"],
                vec!["--shortlist-margin", "-1"],
                vec!["--early-exit-min-layer", "0"],
                vec!["--early-exit-min-layer", "3"],
                vec!["--profile-top-k", "0"],
                vec![
                    "--trace-prompt-id",
                    "a\nb",
                    "--export-routing-trace",
                    "ignored",
                ],
                vec!["--trace-prompt-id", "", "--export-routing-trace", "ignored"],
                vec!["--neuron-index", ""],
                vec!["--export-routing-trace", "--bad"],
                vec!["--profile-neurons-out"],
                vec!["--early-exit-margin", "1", "--early-exit-margin", "2"],
            ] {
                code(native(&m, mode).args(bad), 2);
            }
            code(
                native(&m, mode).env("AUGUR_120B_EARLY_EXIT_MARGIN", "bad"),
                2,
            );
            code(
                native(&m, mode)
                    .args(["--profile-top-k", "65", "--profile-neurons-out"])
                    .arg(&p),
                2,
            );
            assert!(!p.exists());
        }
        let plain = code(&mut native(&m, "infer"), 0);
        let out = code(
            native(&m, "infer")
                .env("AUGUR_120B_PROFILE_NEURONS_OUT", "")
                .env("AUGUR_120B_PROFILE_TOP_K", "bad")
                .arg("--profile-neurons-out")
                .arg(&p)
                .args(["--profile-top-k", "3"]),
            0,
        );
        assert_eq!(plain, out);
        let bytes = fs::read(&p).unwrap();
        assert_eq!(&bytes[..8], b"AUGNIDX1");
        for off in [32, 48] {
            assert_eq!(&bytes[off..off + 4], &3u32.to_le_bytes());
        }
        let mut run = native(&m, "infer");
        for key in [
            "NEURON_INDEX",
            "SHORTLIST_MARGIN",
            "EARLY_EXIT_MARGIN",
            "EARLY_EXIT_MIN_LAYER",
        ] {
            run.env(format!("AUGUR_120B_{key}"), "invalid");
        }
        code(
            run.arg("--neuron-index").arg(&p).args([
                "--early-exit-margin",
                "0",
                "--early-exit-min-layer",
                "1",
                "--shortlist-margin",
                "0",
            ]),
            0,
        );
        let trace = d.join("env-trace");
        code(
            native(&m, "infer")
                .env("AUGUR_120B_EXPORT_ROUTING_TRACE", &trace)
                .env("AUGUR_120B_TRACE_PROMPT_ID", "env"),
            0,
        );
        trace_pairs(&trace, "env");
        fs::remove_dir_all(d).unwrap();
    }
    const PREFETCH_ENV: &str = "AUGUR_120B_PREFETCH_BUDGET_MB";
    const PREFETCH_FLAG: &str = "--prefetch-budget-mb";

    #[test]
    fn prefetch_budget_cli_precedence_and_invalid_bytes() {
        use std::os::unix::ffi::OsStrExt;
        let (d, m) = setup();
        let invalid = std::ffi::OsStr::from_bytes(b"1\xff");
        for mode in ["infer", "serve"] {
            for bad in [
                "",
                "+1",
                "-1",
                "1.5",
                " 1",
                "1\n",
                "18446744073709551615",
                "999999999999999999999",
            ] {
                code(native(&m, mode).args([PREFETCH_FLAG, bad]), 2);
                code(native(&m, mode).env(PREFETCH_ENV, bad), 2);
            }
            code(native(&m, mode).arg(PREFETCH_FLAG), 2);
            code(
                native(&m, mode).args([PREFETCH_FLAG, "1", PREFETCH_FLAG, "2"]),
                2,
            );
            code(native(&m, mode).arg(PREFETCH_FLAG).arg(invalid), 2);
            code(native(&m, mode).env(PREFETCH_ENV, invalid), 2);
        }
        let plain = code(native(&m, "infer").env_remove(PREFETCH_ENV), 0);
        for value in ["0", "1", "64"] {
            assert_eq!(
                code(
                    native(&m, "infer")
                        .env(PREFETCH_ENV, invalid)
                        .args([PREFETCH_FLAG, value]),
                    0
                ),
                plain
            );
            assert_eq!(code(native(&m, "infer").env(PREFETCH_ENV, value), 0), plain);
        }
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn http_early_policy_and_bounded_prefetch() {
        run_http_prefetch(None, None, true, 64);
    }

    #[test]
    fn http_prefetch_zero_and_cli_override() {
        run_http_prefetch(Some("0"), None, false, 64);
        run_http_prefetch(Some("64"), Some("0"), false, 64);
    }

    #[test]
    fn http_prefetch_one_mib_shared_across_packs() {
        run_http_prefetch(Some("bad"), Some("1"), true, 2048);
    }

    fn run_http_prefetch(env: Option<&str>, cli: Option<&str>, enabled: bool, width: usize) {
        let d = fresh_temp_dir("http_prefetch");
        let m = d.join("model");
        build_bundle_width(&m, "openai/gpt-oss-120b", Some(3), true, true, width);
        let p = d.join("index");
        fs::write(&p, index_width(&[1, 2, 3], &[1, 3, 4], width as u32)).unwrap();
        let trace=d.join("serve-trace");
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        struct Child(std::process::Child);
        impl Drop for Child {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gpt-oss-moe"));
        cmd.arg("serve").env_remove(PREFETCH_ENV);
        if let Some(value) = env {
            cmd.env(PREFETCH_ENV, value);
        }
        if let Some(value) = cli {
            cmd.args([PREFETCH_FLAG, value]);
        }
        let pack = fs::metadata(m.join("experts/L0000_E0000.mxfp4")).unwrap().len();
        let mut child = Child(
            cmd.args([
                    "--http-bind",
                    &addr.to_string(),
                    "--threads",
                    "1",
                    "--moe-bundle",
                ])
                .arg(&m)
                .env("AUG_READONLY_GATE", "0")
                .env("AUGUR_120B_EARLY_EXIT_MARGIN", "malformed")
                .env("AUGUR_120B_EARLY_EXIT_MIN_LAYER", "invalid")
                .env("AUGUR_120B_NEURON_INDEX", "missing")
                .env("AUGUR_120B_SHORTLIST_MARGIN", "bad")
                .env("AUGUR_120B_EXPORT_ROUTING_TRACE", "")
                .env("AUGUR_120B_TRACE_PROMPT_ID", "\n")
                .arg("--neuron-index").arg(&p)
                .args(["--early-exit-margin","0","--early-exit-min-layer","1","--shortlist-margin","0"])
                .args(["--trace-prompt-id","rs1","--export-routing-trace"]).arg(&trace)
                .spawn()
                .unwrap(),
        );
        let mut send = |health: bool, headers: &str, stream: bool| {
            let wait = std::time::Duration::from_secs(5);
            let start = std::time::Instant::now();
            let mut s = loop {
                if let Ok(s) = TcpStream::connect(addr) {
                    break s;
                }
                assert!(start.elapsed() < wait && child.0.try_wait().unwrap().is_none());
                std::thread::yield_now();
            };
            s.set_read_timeout(Some(wait)).unwrap();
            if health {
                write!(s, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
            } else {
                let body = format!(
                    r#"{{"prompt":"a","stream":{stream},"max_tokens":3,"temperature":0.0}}"#
                );
                write!(s,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Length: {}\r\n\r\n{body}",body.len()).unwrap();
            }
            let mut reply = String::new();
            s.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
            let body = reply.split_once("\r\n\r\n").unwrap().1;
            if stream {
                assert!(body.contains("data: [DONE]"));
                JsonValue::Bool(true)
            } else {
                strict_json_parse(body).unwrap()
            }
        };
        let count = |v: &JsonValue, k: &str| v.get(k).unwrap().as_u64().unwrap();
        let h = send(true, "", false);
        assert_eq!(h.get("neuron_index_loaded").unwrap().as_bool(), Some(true));
        for key in [
            "early_exit_tokens",
            "early_exits",
            "sparse_ffn_hits",
            "disconnect_aborts",
            "shortlist_hits",
            "shortlist_fallbacks",
            "planner_prefetch_hints",
            "planner_prefetch_spans_coalesced",
            "planner_prefetch_bytes_advised",
            "planner_prefetch_budget_capped",
            "sparse_ffn_rows_skipped",
        ] {
            assert_eq!(count(&h, key), 0);
        }
        send(false,"X-Augur-Prefetch-Experts: 0:0,1:7,+1:2,2:0,0:8,abc,0:2:1,1:999999999999999999999999999999\r\n",false);
        let h = send(true, "", false);
        assert_eq!(count(&h, "planner_prefetch_hints"), if enabled { 2 } else { 0 });
        assert_eq!(count(&h, "planner_prefetch_spans_coalesced"), if enabled { 2 } else { 0 });
        assert_eq!(count(&h, "planner_prefetch_bytes_advised"), if enabled { 2 * pack } else { 0 });
        assert_eq!(count(&h, "planner_prefetch_budget_capped"), if enabled { 0 } else { 1 });
        assert_eq!(count(&h, "early_exit_tokens"), 3);
        assert_eq!(count(&h, "shortlist_hits"), 3);
        assert_eq!(count(&h, "early_exits"), 3);
        assert_eq!(count(&h, "sparse_ffn_hits"), 12);
        let first = fs::read(&trace).unwrap();
        assert!(trace_pairs(&trace, "rs1").iter().all(|&(layer,_)|layer==0));
        assert_eq!(count(&h, "prefix_kv_cache_tokens"), 0);
        assert_eq!(count(&h, "sparse_ffn_rows_skipped"), 3 * 4 * (width as u64 - 3));
        let headers=format!("X-Augur-Early-Exit-Policy: OFF\r\nX-Augur-Early-Exit-Policy: on\r\nx-augur-prefetch-experts: {}\r\nX-Augur-Prefetch-Experts: 0:0\r\n","1:1,".repeat(65));
        send(false, &headers, true);
        let h = send(true, "", false);
        assert_eq!(count(&h, "planner_prefetch_hints"), if enabled { 66 } else { 0 });
        assert_eq!(count(&h, "planner_prefetch_spans_coalesced"), if enabled { 3 } else { 0 });
        assert_eq!(count(&h, "planner_prefetch_bytes_advised"), if enabled { 3 * pack } else { 0 });
        assert_eq!(count(&h, "planner_prefetch_budget_capped"), if enabled { 0 } else { 2 });
        assert_eq!(count(&h, "early_exit_tokens"), 3);
        assert_eq!(count(&h, "prefix_kv_cache_tokens"), 1);
        send(false, "X-Augur-Early-Exit-Policy: off\r\n", false);
        assert_eq!(count(&send(true, "", false), "early_exit_tokens"), 3);
        assert_eq!(first,fs::read(&trace).unwrap());
        if width == 2048 {
            let hints = (0..16).map(|i| format!("{}:{}", i / 8, i % 8)).collect::<Vec<_>>().join(",");
            let budget = 1024 * 1024;
            let page = augur_moe_mmap::posix_mmap::system_page_size() as u64;
            let whole = budget / pack;
            let partial = (budget % pack) / page * page;
            let expected = whole * pack + partial;
            assert!(whole > 0 && whole < 16 && expected <= budget);
            for turn in 1..=2 {
                send(false, &format!("X-Augur-Prefetch-Experts: {hints}\r\n"), false);
                let h = send(true, "", false);
                assert_eq!(count(&h, "planner_prefetch_budget_capped"), turn);
                assert_eq!(count(&h, "planner_prefetch_bytes_advised"), 3 * pack + turn * expected);
                assert_eq!(count(&h, "planner_prefetch_spans_coalesced"), 3 + turn * (whole + u64::from(partial > 0)));
            }
            println!("16 packs per turn: pack={pack} whole={whole} partial={partial} advised={expected} cap={budget}");
        }
        drop(child);
        fs::remove_dir_all(d).unwrap()
    }
    #[test]
    fn cancelled_trace_is_discarded_and_warm_prefix_is_recomputed() {
        use std::sync::{Arc, Mutex};
        let (d, m) = setup();
        let mut engine = GptOssEngine::open_with_neurons(&m, Options::default()).unwrap();
        let tok = Tokenizer::from_json_path(&m.join("tokenizer.json")).unwrap();
        let warm = engine.generate(&tok, "a", 1, 1).unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let record = events.clone();
        engine.trace_next_turn(move |pairs| {
            record.lock().unwrap().push(pairs.to_vec());
            Ok(())
        });
        let opts = augur_gpt_oss_moe::model::GenerateOptions {
            threads: 1,
            max_tokens: 2,
            temperature: 0.,
            top_p: 1.,
            seed: 1,
        };
        let mut checks = 0;
        let interrupted = engine.generate_streaming_cancellable(
            &tok,
            "abcdef",
            &opts,
            || {
                checks += 1;
                checks < 20
            },
            |_, _| Ok(()),
        );
        assert!(interrupted.is_err());
        assert!(events.lock().unwrap().is_empty());
        let captured = engine.generate(&tok, "a", 1, 1).unwrap();
        assert_eq!(warm.token_ids, captured.token_ids);
        assert_eq!(captured.telemetry.prefix_cache_hits, 0);
        assert_eq!(events.lock().unwrap()[0].len(), 8);
        assert_eq!(
            engine
                .generate(&tok, "a", 1, 1)
                .unwrap()
                .telemetry
                .prefix_cache_hits,
            1
        );
        assert_eq!(events.lock().unwrap().len(), 1);
        fs::remove_dir_all(d).unwrap();
    }
}
