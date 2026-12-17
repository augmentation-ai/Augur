// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
use std::ffi::OsString;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use augur_nemotron_moe::json::strict_json_parse;
use augur_nemotron_moe::mmap::{load_sha256sums_manifest, ExpertMmapRegistry};
use augur_nemotron_moe::model::{
    encode_f32_vec_into, encode_nvfp4_into, sample_token_centered, AttentionWeights, BlockWeights,
    HybridState, Mamba2Weights, MoeWeights, NemotronConfig, NemotronModel, Nvfp4Linear,
    RopeScaling, SimpleTokenizer,
};
use augur_nemotron_moe::nvfp4::{
    nvfp4_dot_dispatch, nvfp4_dot_scalar_f64, nvfp4_matvec, nvfp4_row_bytes, quantize_f32_to_nvfp4,
    Nvfp4SimdTier,
};
use augur_nemotron_moe::security::{
    expected_license_for_nemotron_origin, open_regular_nofollow,
    validate_nvidia_nemotron_provenance, validate_path_nofollow, InferError,
    ALLOWED_NEMOTRON_ORIGINS,
};
use augur_nemotron_moe::server::{
    bind_atomic_0600_unix_socket, handle_chat_request_with_model, parse_rfc9112_content_length,
    serve_http_once_or_loop, serve_unix_socket_requests, validate_private_http_bind,
    MAX_REQUEST_BYTES,
};
use augur_nemotron_moe::sha256::sha256_hex;

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct ReadonlyGateClearGuard {
    _lock: MutexGuard<'static, ()>,
    prev: Option<OsString>,
}

impl ReadonlyGateClearGuard {
    fn acquire_cleared() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("AUGUR_READ_ONLY");
        std::env::remove_var("AUGUR_READ_ONLY");
        Self { _lock: lock, prev }
    }
}

impl Drop for ReadonlyGateClearGuard {
    fn drop(&mut self) {
        if let Some(ref val) = self.prev {
            std::env::set_var("AUGUR_READ_ONLY", val);
        } else {
            std::env::remove_var("AUGUR_READ_ONLY");
        }
    }
}

fn temp_dir(_tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("nm{}-{seq}", std::process::id()));

    fs::create_dir(&p).unwrap();
    p
}

fn write_test_verified_pack(
    pack_dir: &std::path::Path,
    model_name: &str,
    seed: usize,
) -> (NemotronModel, SimpleTokenizer) {
    fs::create_dir_all(pack_dir).unwrap();
    let license = expected_license_for_nemotron_origin(model_name).unwrap();
    let d = 16_usize;
    let inter = 16_usize;
    let vocab_sz = 8_usize;
    let d_conv = 3_usize;
    let d_state = 4_usize;
    let num_experts = 2_usize;
    let vocab_words = [
        "<unk>", "ping", "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
    ];
    let vocab_json: Vec<String> = vocab_words.iter().map(|w| format!("\"{w}\"")).collect();
    let manifest = format!(
        r#"{{"origin":"{model_name}","license":"{license}","config":{{"hidden_size":{d},"vocab_size":{vocab_sz},"rms_norm_eps":1e-5,"hybrid_override_pattern":"MAE","mamba_d_conv":{d_conv},"mamba_d_state":{d_state},"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"max_position_embeddings":64,"num_experts":{num_experts},"num_experts_per_tok":1,"moe_intermediate_size":{inter}}},"vocab":[{}]}}"#,
        vocab_json.join(",")
    );
    fs::write(pack_dir.join("manifest.json"), &manifest).unwrap();

    let mut sha_lines = format!("{}  manifest.json\n", sha256_hex(manifest.as_bytes()));
    let mut w_bin = b"ANM1".to_vec();
    let embed = synth_weights(vocab_sz, d, seed + 1);
    encode_f32_vec_into(&mut w_bin, &embed);

    // Mamba2 (idx 0)
    encode_f32_vec_into(&mut w_bin, &vec![1.0_f32; d]);
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(2 * d, d, seed + 2), 2 * d, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d_state, d, seed + 3), d_state, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d_state, d, seed + 4), d_state, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d, d, seed + 5), d, d).unwrap(),
    );
    encode_f32_vec_into(&mut w_bin, &synth_weights(d, d_conv, seed + 6));
    encode_f32_vec_into(&mut w_bin, &vec![-0.5_f32; d]);
    encode_f32_vec_into(&mut w_bin, &vec![0.1_f32; d]);
    encode_f32_vec_into(&mut w_bin, &vec![0.25_f32; d]);
    encode_f32_vec_into(&mut w_bin, &vec![1.0_f32; d]);
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d, d, seed + 7), d, d).unwrap(),
    );

    // Attention (idx 1)
    encode_f32_vec_into(&mut w_bin, &vec![1.0_f32; d]);
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d, d, seed + 8), d, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(8, d, seed + 9), 8, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(8, d, seed + 10), 8, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d, d, seed + 11), d, d).unwrap(),
    );

    // MoE (idx 2)
    encode_f32_vec_into(&mut w_bin, &vec![1.0_f32; d]);
    encode_f32_vec_into(&mut w_bin, &synth_weights(num_experts, d, seed + 12));
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(inter, d, seed + 13), inter, d).unwrap(),
    );
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(d, inter, seed + 14), d, inter).unwrap(),
    );
    for e in 0..num_experts {
        let rel = format!("expert_2_{e}.bin");
        let (up_p, up_s) =
            quantize_f32_to_nvfp4(&synth_weights(inter, d, seed + 20 + e), inter, d).unwrap();
        let (dn_p, dn_s) =
            quantize_f32_to_nvfp4(&synth_weights(d, inter, seed + 30 + e), d, inter).unwrap();
        let mut blob = Vec::new();
        blob.extend_from_slice(&up_s.to_le_bytes());
        blob.extend_from_slice(&dn_s.to_le_bytes());
        blob.extend_from_slice(&up_p);
        blob.extend_from_slice(&dn_p);
        fs::write(pack_dir.join(&rel), &blob).unwrap();
        sha_lines.push_str(&format!("{}  {rel}\n", sha256_hex(&blob)));
    }

    encode_f32_vec_into(&mut w_bin, &vec![1.0_f32; d]);
    encode_nvfp4_into(
        &mut w_bin,
        &Nvfp4Linear::from_f32(&synth_weights(vocab_sz, d, seed + 40), vocab_sz, d).unwrap(),
    );
    fs::write(pack_dir.join("weights.bin"), &w_bin).unwrap();
    sha_lines.push_str(&format!("{}  weights.bin\n", sha256_hex(&w_bin)));
    fs::write(pack_dir.join("SHA256SUMS"), sha_lines).unwrap();

    NemotronModel::load_verified_pack(pack_dir, model_name).unwrap()
}

fn synth_weights(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| (((i * 19 + seed * 7) % 89) as f32 - 44.0) * 0.025)
        .collect()
}

fn build_synthetic_hybrid_model(expert_dir: &std::path::Path) -> NemotronModel {
    let d = 32_usize;
    let inter = 32_usize;
    let vocab = 16_usize;
    let num_experts = 4_usize;

    let cfg = NemotronConfig {
        model_type: "nemotron_h".to_string(),
        model_name: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4".to_string(),
        hidden_size: d,
        vocab_size: vocab,
        rms_norm_eps: 1e-5,
        hybrid_override_pattern: "MAE".to_string(),
        mamba_d_conv: 3,
        mamba_d_state: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        max_position_embeddings: 1024,
        rope: RopeScaling::Yarn {
            theta_base: 10_000.0,
            factor: 2.0,
            original_max_position_embeddings: 512.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        },
        num_experts,
        num_experts_per_tok: 2,
        moe_intermediate_size: inter,
    };
    let block_kinds = cfg.validate().unwrap();

    // Write 4 routed expert shards + SHA256SUMS
    let mut sha_lines = String::new();
    let mut expert_rel_paths = Vec::new();
    for e in 0..num_experts {
        let rel = format!("expert_{e}.bin");
        let up_f = synth_weights(inter, d, 10 + e);
        let down_f = synth_weights(d, inter, 20 + e);
        let (up_p, up_s) = quantize_f32_to_nvfp4(&up_f, inter, d).unwrap();
        let (down_p, down_s) = quantize_f32_to_nvfp4(&down_f, d, inter).unwrap();
        let mut blob = Vec::with_capacity(8 + up_p.len() + down_p.len());
        blob.extend_from_slice(&up_s.to_le_bytes());
        blob.extend_from_slice(&down_s.to_le_bytes());
        blob.extend_from_slice(&up_p);
        blob.extend_from_slice(&down_p);
        let full = expert_dir.join(&rel);
        fs::write(&full, &blob).unwrap();
        let hex = sha256_hex(&blob);
        sha_lines.push_str(&format!("{hex}  {rel}\n"));
        expert_rel_paths.push(rel);
    }
    fs::write(expert_dir.join("SHA256SUMS"), sha_lines.as_bytes()).unwrap();
    let expert_registry = Some(ExpertMmapRegistry::open(expert_dir).unwrap());

    let mamba_blk = BlockWeights::Mamba2(Mamba2Weights {
        in_proj: Nvfp4Linear::from_f32(&synth_weights(2 * d, d, 1), 2 * d, d).unwrap(),
        b_proj: Nvfp4Linear::from_f32(
            &synth_weights(cfg.mamba_d_state, d, 11),
            cfg.mamba_d_state,
            d,
        )
        .unwrap(),
        c_proj: Nvfp4Linear::from_f32(
            &synth_weights(cfg.mamba_d_state, d, 12),
            cfg.mamba_d_state,
            d,
        )
        .unwrap(),
        dt_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, 13), d, d).unwrap(),
        conv_weight: synth_weights(d, cfg.mamba_d_conv, 14),
        a_log: vec![-0.5_f32; d],
        dt_bias: vec![0.1_f32; d],
        d_skip: vec![0.25_f32; d],
        norm_weight: vec![1.0_f32; d],
        out_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, 2), d, d).unwrap(),
    });
    let attn_blk = BlockWeights::Attention(AttentionWeights {
        q_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, 3), d, d).unwrap(),
        k_proj: Nvfp4Linear::from_f32(&synth_weights(16, d, 4), 16, d).unwrap(),
        v_proj: Nvfp4Linear::from_f32(&synth_weights(16, d, 5), 16, d).unwrap(),
        o_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, 6), d, d).unwrap(),
    });
    let moe_blk = BlockWeights::Moe(MoeWeights {
        router: synth_weights(num_experts, d, 7),
        shared_up: Nvfp4Linear::from_f32(&synth_weights(inter, d, 8), inter, d).unwrap(),
        shared_down: Nvfp4Linear::from_f32(&synth_weights(d, inter, 9), d, inter).unwrap(),
        latent_down: None,
        latent_up: None,
        routed_scaling_factor: 1.0,
        n_group: 1,
        topk_group: 1,
        norm_topk_prob: true,
        e_score_correction_bias: None,
        expert_rel_paths,
    });

    NemotronModel {
        cfg,
        block_kinds,
        embed_tokens: synth_weights(vocab, d, 30),
        norm_weights: vec![vec![1.0_f32; d]; 3],
        blocks: vec![mamba_blk, attn_blk, moe_blk],
        final_norm: vec![1.0_f32; d],
        lm_head: Nvfp4Linear::from_f32(&synth_weights(vocab, d, 31), vocab, d).unwrap(),
        expert_registry,
    }
}

#[test]
fn hybrid_nemotron_h_reference_parity_o1_mmaps_and_tamper_wipe() {
    let dir = temp_dir("hybrid");
    let mut model = build_synthetic_hybrid_model(&dir);
    let mut fast_state = HybridState::new(&model.cfg, &model.block_kinds);
    let mut ref_state = HybridState::new(&model.cfg, &model.block_kinds);

    for tok in [1_usize, 5, 11] {
        let fast = model.forward_token(tok, &mut fast_state, 4, false).unwrap();
        let naive = model.forward_token(tok, &mut ref_state, 1, true).unwrap();
        let max_diff = fast
            .iter()
            .zip(naive.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-5, "hybrid parity max_diff={max_diff}");
    }

    // Multi-step Mamba-2 conv1d history sensitivity + distinct SSM lanes (kills shift.patch)
    let conv_buf_after_3 = &fast_state.mamba_states[0].as_ref().unwrap().conv_buf;
    let ssm_after_3 = &fast_state.mamba_states[0].as_ref().unwrap().ssm_state;
    // Slot 0 of conv_buf must hold non-zero history shifted from earlier tokens
    assert!(
        conv_buf_after_3[..model.cfg.hidden_size]
            .iter()
            .any(|&v| v.abs() > 1e-6),
        "conv1d history did not shift into slot 0"
    );
    // SSM lanes must not be identical copies
    let dup_lanes = ssm_after_3
        .chunks_exact(model.cfg.mamba_d_state)
        .filter(|lane| lane.iter().all(|&v| v == lane[0]))
        .count();
    assert_eq!(
        dup_lanes, 0,
        "Mamba2 SSM lanes collapsed into identical copies"
    );

    let reg = model.expert_registry.as_ref().unwrap();
    assert_eq!(reg.peak_live_expert_mmaps, 1);
    assert!(reg.verified_cache_len() >= 1);

    // Tamper one expert shard -> fail closed rc=65 and wipe all caches
    let exp0 = dir.join("expert_0.bin");
    let mut raw = fs::read(&exp0).unwrap();
    raw[12] ^= 0xff;
    fs::write(&exp0, &raw).unwrap();
    let err = model
        .expert_registry
        .as_mut()
        .unwrap()
        .with_verified_expert("expert_0.bin", |_| Ok(()))
        .unwrap_err();
    assert_eq!(err.exit_code, 65);
    assert_eq!(
        model.expert_registry.as_ref().unwrap().verified_cache_len(),
        0
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nvfp4_simd_parity_across_widths_and_threads_and_checked_bounds() {
    for cols in [256_usize, 2816, 4096] {
        let rows = 6_usize;
        let w = synth_weights(rows, cols, cols);
        let x = synth_weights(1, cols, cols + 1);
        let (packed, scale) = quantize_f32_to_nvfp4(&w, rows, cols).unwrap();
        let out_t1 = nvfp4_matvec(&packed, rows, cols, &x, scale, 1).unwrap();
        let out_t4 = nvfp4_matvec(&packed, rows, cols, &x, scale, 4).unwrap();
        assert_eq!(out_t1, out_t4);
        let rb = nvfp4_row_bytes(cols).unwrap();
        for (r, &v) in out_t1.iter().enumerate() {
            let scalar = nvfp4_dot_scalar_f64(&packed[r * rb..(r + 1) * rb], &x, scale);
            assert!((v - scalar).abs() <= 1e-5);
        }
    }
    // Truncated byte length rejected before dispatch
    assert_eq!(
        nvfp4_matvec(&[0_u8; 10], 2, 256, &[0.0_f32; 256], 1.0, 1)
            .unwrap_err()
            .exit_code,
        65
    );
}

#[test]
fn nvidia_origin_policy_provenance_enforced() {
    for (origin, expected_lic) in [
        (
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
            "nvidia-open-model-license",
        ),
        (
            "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            "nvidia-open-model-license",
        ),
        (
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
            "nvidia-nemotron-license",
        ),
    ] {
        assert!(ALLOWED_NEMOTRON_ORIGINS.contains(&origin));
        validate_nvidia_nemotron_provenance(origin, Some(expected_lic)).unwrap();
        let wrong_lic = if expected_lic == "nvidia-open-model-license" {
            "nvidia-nemotron-license"
        } else {
            "nvidia-open-model-license"
        };
        assert_eq!(
            validate_nvidia_nemotron_provenance(origin, Some(wrong_lic))
                .unwrap_err()
                .exit_code,
            65
        );
    }
    for (origin, lic) in [
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", None),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", Some("null")),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", Some("mit")),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", Some("")),
        ("deepseek-ai/DeepSeek-R1", Some("nvidia-open-model-license")),
        ("nvidia/unlisted-model", Some("nvidia-open-model-license")),
    ] {
        assert_eq!(
            validate_nvidia_nemotron_provenance(origin, lic)
                .unwrap_err()
                .exit_code,
            65
        );
    }
}

#[test]
fn fast_o1_json_parse_200k_entries_under_500ms_and_dup_rejected() {
    let n = 200_000_usize;
    let mut buf = String::with_capacity(n * 20 + 32);
    buf.push_str(r#"{"vocab":{"#);
    for i in 0..n {
        if i > 0 {
            buf.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(buf, "\"t{i}\":{i}");
    }
    buf.push_str("}}");

    let t0 = Instant::now();
    let val = strict_json_parse(buf.as_bytes()).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 500.0,
        "200k JSON parse took {elapsed_ms:.2}ms (>= 500ms)"
    );
    assert_eq!(
        val.as_obj()
            .unwrap()
            .get("vocab")
            .unwrap()
            .as_obj()
            .unwrap()
            .len(),
        n
    );

    assert_eq!(
        strict_json_parse(br#"{"a":1,"a":2}"#)
            .unwrap_err()
            .exit_code,
        65
    );
}

#[test]
fn private_http_unix_daemon_and_centered_f64_sampling() {
    let _gate_guard = ReadonlyGateClearGuard::acquire_cleared();
    // Private bind checks
    assert!(validate_private_http_bind(
        format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str()
    )
    .is_ok());
    assert!(validate_private_http_bind(
        format!("[{}]:0", std::net::Ipv6Addr::from(0x1u128)).as_str()
    )
    .is_ok());
    assert!(validate_private_http_bind(
        format!("{}:18440", std::net::Ipv4Addr::new(172, 18, 0, 1)).as_str()
    )
    .is_ok());
    assert_eq!(
        validate_private_http_bind(
            format!("{}:8080", std::net::Ipv4Addr::new(0, 0, 0, 0)).as_str()
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(
        validate_private_http_bind("[::]:8080")
            .unwrap_err()
            .exit_code,
        65
    );
    assert_eq!(
        validate_private_http_bind(
            format!("{}:8080", std::net::Ipv4Addr::new(8, 8, 8, 8)).as_str()
        )
        .unwrap_err()
        .exit_code,
        65
    );

    // RFC 9112 OWS Content-Length
    assert_eq!(parse_rfc9112_content_length(" \t42\t ").unwrap(), 42);
    assert_eq!(
        parse_rfc9112_content_length("2000000")
            .unwrap_err()
            .exit_code,
        65
    );

    // Centered f64 sampling at ultra-low temperatures (T=1e-38 / 1e-39)
    let logits = vec![1.0_f32, 3.5_f32, 2.0_f32];
    assert_eq!(sample_token_centered(&logits, 1e-38, 0.5).unwrap(), 1);
    assert_eq!(sample_token_centered(&logits, 1e-39, 0.5).unwrap(), 1);

    // Live private HTTP /health + /v1/chat/completions round-trip with verified pack
    let pack_dir = temp_dir("serve_pack");
    let model_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4";
    let (mut ref_model, ref_tok) = write_test_verified_pack(&pack_dir, model_name, 100);
    let expected_text = ref_model
        .generate_text("user: \"ping\"\nassistant: ", &ref_tok, 4)
        .unwrap();

    let port = {
        let probe = std::net::TcpListener::bind(
            format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str(),
        )
        .unwrap();
        probe.local_addr().unwrap().port()
    };
    let bind_str = format!("{LOOPBACK_V4}:{port}");
    let pack_srv = pack_dir.clone();
    let srv_handle = std::thread::spawn(move || {
        serve_http_once_or_loop(&bind_str, model_name, &pack_srv, Some(2)).unwrap();
    });
    std::thread::sleep(std::time::Duration::from_millis(30));

    let mut s1 = TcpStream::connect(format!("{LOOPBACK_V4}:{port}")).unwrap();
    s1.write_all(b"GET /health HTTP/1.1\r\nHost: example.invalid\r\n\r\n")
        .unwrap();
    let mut r1 = String::new();
    s1.read_to_string(&mut r1).unwrap();
    assert!(r1.contains("200 OK") && r1.contains(model_name));

    let body = format!(
        r#"{{"model":"{}","max_tokens":4,"messages":[{{"role":"user","content":"ping"}}]}}"#,
        model_name
    );
    let mut s2 = TcpStream::connect(format!("{LOOPBACK_V4}:{port}")).unwrap();
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nContent-Length:\t {} \r\n\r\n{}",
        body.len(),
        body
    );
    s2.write_all(req2.as_bytes()).unwrap();
    let mut r2 = String::new();
    s2.read_to_string(&mut r2).unwrap();
    assert!(r2.contains("200 OK") && r2.contains(&expected_text));
    srv_handle.join().unwrap();

    // Weight change in pack changes decoded output
    let pack_dir2 = temp_dir("serve_pack_alt");
    let (mut alt_model, alt_tok) = write_test_verified_pack(&pack_dir2, model_name, 777);
    let alt_text = alt_model
        .generate_text("user: \"ping\"\nassistant: ", &alt_tok, 4)
        .unwrap();
    assert_ne!(expected_text, alt_text);

    // Atomic 0600 MOVED_TO Unix socket + real pack inference + lock preserved in drop
    let sockets = socket_dir::SocketDir::new();
    let dir = sockets.0.clone();
    let sock_path = dir.join("nemotron.sock");
    let lock_path = dir.join(".nemotron.sock.lock");
    {
        let sock_srv_path = sock_path.clone();
        let pack_sock = pack_dir.clone();
        let sock_srv = std::thread::spawn(move || {
            serve_unix_socket_requests(&sock_srv_path, model_name, &pack_sock, Some(1)).unwrap();
        });
        for _ in 0..50 {
            if sock_path.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let mut c = UnixStream::connect(&sock_path).unwrap();
        writeln!(c, "{body}").unwrap();
        let mut u_resp = String::new();
        c.read_to_string(&mut u_resp).unwrap();
        assert!(u_resp.contains(&expected_text));
        sock_srv.join().unwrap();
    }
    assert!(!sock_path.exists());
    assert!(lock_path.exists()); // lock NEVER unlinked in drop
    let _ = fs::remove_dir_all(&pack_dir);
    let _ = fs::remove_dir_all(&pack_dir2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn symlink_hardlink_and_isolated_store_refusals() {
    for bad in [
        "workspace-board/x",
        "/fixture/workspace-board/events.jsonl",
        "/fixture/work/board.jsonl",
        "/fixture/memory-v3/store/db",
    ] {
        assert_eq!(
            validate_path_nofollow(&PathBuf::from(bad))
                .unwrap_err()
                .exit_code,
            65
        );
    }
    let dir = temp_dir("sec");
    let real_f = dir.join("a.bin");
    fs::write(&real_f, b"data").unwrap();
    let sym_f = dir.join("sym.bin");
    symlink(&real_f, &sym_f).unwrap();
    assert_eq!(open_regular_nofollow(&sym_f).err().unwrap().exit_code, 65);
    let hard_f = dir.join("hard.bin");
    fs::hard_link(&real_f, &hard_f).unwrap();
    assert_eq!(open_regular_nofollow(&hard_f).err().unwrap().exit_code, 65);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rodata_hygiene_protected_paths_and_private_bind_refused() {
    for bad in [
        "workspace-board/x",
        "/fixture/workspace-board/events.jsonl",
        "/fixture/work/board.jsonl",
        "/fixture/memory-v3/store/db",
    ] {
        let err = validate_path_nofollow(&PathBuf::from(bad)).unwrap_err();
        assert_eq!(err.exit_code, 65);
        assert_eq!(err.code, "isolated_store_refusal");
    }
    let bind_err = validate_private_http_bind(
        format!("{}:8080", std::net::Ipv4Addr::new(8, 8, 8, 8)).as_str(),
    )
    .unwrap_err();
    assert_eq!(bind_err.exit_code, 65);
    assert_eq!(bind_err.code, "non_private_http_bind_refused");
    assert!(!bind_err
        .message
        .contains(format!("{}", std::net::Ipv4Addr::new(172, 18, 0, 1)).as_str()));
    let prov_err = validate_nvidia_nemotron_provenance("invalid/model", Some("mit")).unwrap_err();
    assert_eq!(prov_err.exit_code, 65);
    assert!(!prov_err
        .message
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())));
}

#[test]
fn test_security_atomicity_and_http_regressions() {
    let _gate_guard = ReadonlyGateClearGuard::acquire_cleared();

    // P1-1: origin_policy provenance & missing pack enforced on serve entrypoints
    let sockets = socket_dir::SocketDir::new();
    let dir = sockets.0.clone();
    let model = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4";
    let pack_s = dir.join("pack_s");
    let (mut chat_mdl, chat_tok) = write_test_verified_pack(&pack_s, model, 55);
    assert_eq!(
        serve_http_once_or_loop(
            format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str(),
            "deepseek-ai/DeepSeek-R1",
            &pack_s,
            Some(1)
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(
        serve_unix_socket_requests(
            &dir.join("s.sock"),
            "deepseek-ai/DeepSeek-R1",
            &pack_s,
            Some(1)
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(
        serve_http_once_or_loop(
            format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str(),
            model,
            &dir.join("missing_pack"),
            Some(1)
        )
        .unwrap_err()
        .exit_code,
        65
    );
    // stale manifest.json digest, missing weights.bin, and missing SHA256SUMS -> rc=65
    let tamper_pack = dir.join("pack_tamper");
    let _ = write_test_verified_pack(&tamper_pack, model, 56);
    let orig_manifest = fs::read_to_string(tamper_pack.join("manifest.json")).unwrap();
    fs::write(
        tamper_pack.join("manifest.json"),
        orig_manifest.replace("\"beta\"", "\"blue\""),
    )
    .unwrap();
    assert_eq!(
        NemotronModel::load_verified_pack(&tamper_pack, model)
            .err()
            .unwrap()
            .exit_code,
        65
    );
    fs::write(tamper_pack.join("manifest.json"), orig_manifest).unwrap();
    // -04 inventory.py: listed in SHA256SUMS but missing on disk (selected & unselected) -> rc=65
    for missing_exp in ["expert_2_0.bin", "expert_2_1.bin"] {
        let ep = tamper_pack.join(missing_exp);
        let saved_exp = fs::read(&ep).unwrap();
        fs::remove_file(&ep).unwrap();
        assert_eq!(
            NemotronModel::load_verified_pack(&tamper_pack, model)
                .err()
                .unwrap()
                .exit_code,
            65
        );
        fs::write(&ep, saved_exp).unwrap();
    }
    let orig_w = fs::read(tamper_pack.join("weights.bin")).unwrap();
    fs::remove_file(tamper_pack.join("weights.bin")).unwrap();
    assert_eq!(
        NemotronModel::load_verified_pack(&tamper_pack, model)
            .err()
            .unwrap()
            .exit_code,
        65
    );
    fs::write(tamper_pack.join("weights.bin"), orig_w).unwrap();
    fs::remove_file(tamper_pack.join("SHA256SUMS")).unwrap();
    assert_eq!(
        NemotronModel::load_verified_pack(&tamper_pack, model)
            .err()
            .unwrap()
            .exit_code,
        65
    );

    // Extra P2-2: nvfp4_matvec rejects (fp8 * tensor_scale) overflow even for x=[0.0; 16]
    let mut ovf_blk = [0_u8; 9];
    ovf_blk[8] = 0x40;
    for xv in [[0.25_f32; 16], [0.0_f32; 16]] {
        assert_eq!(
            nvfp4_matvec(&ovf_blk, 1, 16, &xv, f32::MAX, 1)
                .unwrap_err()
                .exit_code,
            65
        );
    }

    // independent (d + 2*d_state)*d_conv conv1d channels + d_state > d
    let mut wide_cfg = NemotronConfig::tiny_synthetic();
    wide_cfg.hidden_size = 16;
    wide_cfg.num_attention_heads = 2;
    wide_cfg.head_dim = 8;
    wide_cfg.mamba_d_state = 32;
    wide_cfg.hybrid_override_pattern = "M".to_string();
    let wide_kinds = wide_cfg.validate().unwrap();
    let mut wide_st = HybridState::new(&wide_cfg, &wide_kinds);
    let mut wide_conv = vec![1.0_f32; 16 * 3];
    wide_conv.extend(vec![2.0_f32; 32 * 3]);
    wide_conv.extend(vec![0.5_f32; 32 * 3]);
    let mut wide_m = NemotronModel {
        cfg: wide_cfg.clone(),
        block_kinds: wide_kinds,
        embed_tokens: synth_weights(wide_cfg.vocab_size, 16, 1),
        blocks: vec![BlockWeights::Mamba2(Mamba2Weights {
            in_proj: Nvfp4Linear::from_f32(&synth_weights(32, 16, 2), 32, 16).unwrap(),
            b_proj: Nvfp4Linear::from_f32(&synth_weights(32, 16, 3), 32, 16).unwrap(),
            c_proj: Nvfp4Linear::from_f32(&synth_weights(32, 16, 4), 32, 16).unwrap(),
            dt_proj: Nvfp4Linear::from_f32(&synth_weights(16, 16, 5), 16, 16).unwrap(),
            conv_weight: wide_conv,
            a_log: vec![0.0_f32; 16],
            dt_bias: vec![0.0_f32; 16],
            d_skip: vec![1.0_f32; 16],
            norm_weight: vec![1.0_f32; 16],
            out_proj: Nvfp4Linear::from_f32(&synth_weights(16, 16, 6), 16, 16).unwrap(),
        })],
        norm_weights: vec![vec![1.0_f32; 16]],
        final_norm: vec![1.0_f32; 16],
        lm_head: Nvfp4Linear::from_f32(
            &synth_weights(wide_cfg.vocab_size, 16, 7),
            wide_cfg.vocab_size,
            16,
        )
        .unwrap(),
        expert_registry: None,
    };
    assert!(wide_m.forward_token(1, &mut wide_st, 1, false).is_ok());

    // P1-2 & Extra P2-1: RFC 8259 JSON escaping + strict messages validation
    for prompt in ["break\\", "a\nb", "q\"r\t\x08"] {
        let esc = prompt
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\t', "\\t")
            .replace('\x08', "\\b");
        let req =
            format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"{esc}"}}]}}"#);
        let (code, resp) =
            handle_chat_request_with_model(req.as_bytes(), model, &mut chat_mdl, &chat_tok);
        assert_eq!(code, 200);
        assert!(strict_json_parse(resp.as_bytes()).is_ok());
    }
    for bad_msg_req in [
        br#"{"model":"bad\"m"}"#.as_slice(),
        format!(r#"{{"model":"{model}"}}"#).as_bytes(),
        format!(r#"{{"model":"{model}","messages":[]}}"#).as_bytes(),
        format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":123}}]}}"#).as_bytes(),
    ] {
        let (code400, resp400) =
            handle_chat_request_with_model(bad_msg_req, model, &mut chat_mdl, &chat_tok);
        assert_eq!(code400, 400);
        assert!(strict_json_parse(resp400.as_bytes()).is_ok());
    }

    // P1-3: Atomic HybridState rollback on forward_token MoE tamper
    let mut cfg = NemotronConfig::tiny_synthetic();
    cfg.num_experts = 2;
    cfg.num_experts_per_tok = 1;
    let expert_dir = dir.join("experts");
    fs::create_dir_all(&expert_dir).unwrap();
    let d = cfg.hidden_size;
    let m_inter = cfg.moe_intermediate_size;
    let blocks_kinds = cfg.parse_pattern().unwrap();
    let (mut blocks, mut norms, mut manifest_lines) = (Vec::new(), Vec::new(), Vec::new());
    for (idx, kind) in blocks_kinds.iter().copied().enumerate() {
        norms.push(vec![1.0_f32; d]);
        match kind {
            augur_nemotron_moe::model::HybridBlockKind::Mamba2 => {
                blocks.push(BlockWeights::Mamba2(Mamba2Weights {
                    in_proj: Nvfp4Linear::from_f32(&synth_weights(2 * d, d, idx), 2 * d, d)
                        .unwrap(),
                    b_proj: Nvfp4Linear::from_f32(
                        &synth_weights(cfg.mamba_d_state, d, idx + 20),
                        cfg.mamba_d_state,
                        d,
                    )
                    .unwrap(),
                    c_proj: Nvfp4Linear::from_f32(
                        &synth_weights(cfg.mamba_d_state, d, idx + 21),
                        cfg.mamba_d_state,
                        d,
                    )
                    .unwrap(),
                    dt_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, idx + 22), d, d).unwrap(),
                    conv_weight: synth_weights(d, cfg.mamba_d_conv, idx + 23),
                    a_log: vec![-1.0_f32; d],
                    dt_bias: vec![0.1_f32; d],
                    d_skip: vec![0.25_f32; d],
                    norm_weight: vec![1.0_f32; d],
                    out_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, idx + 1), d, d).unwrap(),
                }));
            }
            augur_nemotron_moe::model::HybridBlockKind::Attention => {
                let kv_w = cfg.num_key_value_heads * cfg.head_dim;
                blocks.push(BlockWeights::Attention(AttentionWeights {
                    q_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, idx + 2), d, d).unwrap(),
                    k_proj: Nvfp4Linear::from_f32(&synth_weights(kv_w, d, idx + 3), kv_w, d)
                        .unwrap(),
                    v_proj: Nvfp4Linear::from_f32(&synth_weights(kv_w, d, idx + 4), kv_w, d)
                        .unwrap(),
                    o_proj: Nvfp4Linear::from_f32(&synth_weights(d, d, idx + 5), d, d).unwrap(),
                }));
            }
            augur_nemotron_moe::model::HybridBlockKind::Moe => {
                let mut rels = Vec::new();
                for e in 0..cfg.num_experts {
                    let rel = format!("exp_{idx}_{e}.bin");
                    let w_up = synth_weights(m_inter, d, 500 + e);
                    let w_down = synth_weights(d, m_inter, 700 + e);
                    let (p_up, s_up) = quantize_f32_to_nvfp4(&w_up, m_inter, d).unwrap();
                    let (p_down, s_down) = quantize_f32_to_nvfp4(&w_down, d, m_inter).unwrap();
                    let mut blob = Vec::new();
                    blob.extend_from_slice(&s_up.to_le_bytes());
                    blob.extend_from_slice(&s_down.to_le_bytes());
                    blob.extend_from_slice(&p_up);
                    blob.extend_from_slice(&p_down);
                    fs::write(expert_dir.join(&rel), &blob).unwrap();
                    manifest_lines.push(format!("{}  {rel}", sha256_hex(&blob)));
                    rels.push(rel);
                }
                blocks.push(BlockWeights::Moe(MoeWeights {
                    router: synth_weights(cfg.num_experts, d, 900 + idx),
                    shared_up: Nvfp4Linear::from_f32(&synth_weights(m_inter, d, 10), m_inter, d)
                        .unwrap(),
                    shared_down: Nvfp4Linear::from_f32(&synth_weights(d, m_inter, 11), d, m_inter)
                        .unwrap(),
                    latent_down: None,
                    latent_up: None,
                    routed_scaling_factor: 1.0,
                    n_group: 1,
                    topk_group: 1,
                    norm_topk_prob: true,
                    e_score_correction_bias: None,
                    expert_rel_paths: rels,
                }));
            }
        }
    }
    fs::write(
        expert_dir.join("SHA256SUMS"),
        manifest_lines.join("\n") + "\n",
    )
    .unwrap();
    let reg = ExpertMmapRegistry::open(&expert_dir).unwrap();
    let mut mdl = NemotronModel {
        cfg: cfg.clone(),
        block_kinds: blocks_kinds,
        embed_tokens: synth_weights(cfg.vocab_size, d, 3),
        blocks,
        norm_weights: norms,
        final_norm: vec![1.0_f32; d],
        lm_head: Nvfp4Linear::from_f32(&synth_weights(cfg.vocab_size, d, 99), cfg.vocab_size, d)
            .unwrap(),
        expert_registry: Some(reg),
    };
    let mut st = mdl.new_state();
    let _ = mdl.forward_token(1, &mut st, 1, false).unwrap();
    let st_ref = st.clone();
    // Tamper both experts
    let exp0 = expert_dir.join("exp_2_0.bin");
    let exp1 = expert_dir.join("exp_2_1.bin");
    let orig_exp0 = fs::read(&exp0).unwrap();
    let orig_exp1 = fs::read(&exp1).unwrap();
    let mut bad_exp0 = orig_exp0.clone();
    let mut bad_exp1 = orig_exp1.clone();
    bad_exp0[12] ^= 0xFF;
    bad_exp1[12] ^= 0xFF;
    fs::write(&exp0, &bad_exp0).unwrap();
    fs::write(&exp1, &bad_exp1).unwrap();
    let err = mdl.forward_token(5, &mut st, 1, false).unwrap_err();
    assert_eq!(err.exit_code, 65);
    assert_eq!(st.pos, st_ref.pos);
    assert_eq!(
        st.kv_caches[1].as_ref().unwrap().k_cache.len(),
        st_ref.kv_caches[1].as_ref().unwrap().k_cache.len()
    );
    assert_eq!(
        st.mamba_states[0].as_ref().unwrap().ssm_state,
        st_ref.mamba_states[0].as_ref().unwrap().ssm_state
    );
    fs::write(&exp0, &orig_exp0).unwrap();
    fs::write(&exp1, &orig_exp1).unwrap();
    let retry_logits = mdl.forward_token(5, &mut st, 1, false).unwrap();
    let mut st_clean = st_ref;
    let clean_logits = mdl.forward_token(5, &mut st_clean, 1, false).unwrap();
    assert_eq!(retry_logits, clean_logits);

    // P1-4: safe nvfp4_dot_dispatch + non-panicking scalar + Inf quantization refusal
    assert_eq!(nvfp4_dot_scalar_f64(&[0u8; 9], &[], 1.0), 0.0);
    assert_eq!(
        nvfp4_dot_dispatch(&[0u8; 9], &[], 1.0, Nvfp4SimdTier::Avx512F),
        0.0
    );
    assert_eq!(
        quantize_f32_to_nvfp4(&[f32::INFINITY; 16], 1, 16)
            .unwrap_err()
            .exit_code,
        65
    );

    // P1-5: base_dir escape refusal & callback Err cache wipe
    let esc_dir = dir.join("esc");
    fs::create_dir_all(&esc_dir).unwrap();
    let dummy_h = sha256_hex(b"x");
    fs::write(
        esc_dir.join("SHA256SUMS"),
        format!("{dummy_h}  /etc/passwd\n"),
    )
    .unwrap();
    assert_eq!(
        load_sha256sums_manifest(&esc_dir).unwrap_err().exit_code,
        65
    );
    let mut reg2 = ExpertMmapRegistry::open(&expert_dir).unwrap();
    let cb_err = reg2
        .with_verified_expert("exp_2_0.bin", |_| {
            Err::<(), InferError>(InferError::policy("expert_blob_size_mismatch", "bad"))
        })
        .unwrap_err();
    assert_eq!(cb_err.exit_code, 65);
    assert_eq!(reg2.verified_cache_len(), 0);

    // P1-6: scoped IPv6 refusal & HTTP smuggling/oversize JSON responses
    assert_eq!(
        validate_private_http_bind(
            format!("[{}%1]:8080", std::net::Ipv6Addr::from(0x1u128)).as_str()
        )
        .unwrap_err()
        .exit_code,
        65
    );
    let port = {
        let p = std::net::TcpListener::bind(
            format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str(),
        )
        .unwrap();
        p.local_addr().unwrap().port()
    };
    let bind_str = format!("{LOOPBACK_V4}:{port}");
    let pack_http = pack_s.clone();
    let srv_h = std::thread::spawn(move || {
        serve_http_once_or_loop(&bind_str, model, &pack_http, Some(4)).unwrap();
    });
    std::thread::sleep(std::time::Duration::from_millis(25));
    for bad_req in [
        "POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}".to_string(),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nContent-Length : 2\r\n\r\n{}".to_string(),
        format!("POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nContent-Length: {MAX_REQUEST_BYTES}\r\n\r\n"),
    ] {
        let mut c = TcpStream::connect(format!("{LOOPBACK_V4}:{port}")).unwrap();
        c.write_all(bad_req.as_bytes()).unwrap();
        let _ = c.shutdown(std::net::Shutdown::Write);
        let mut out = String::new();
        let _ = c.read_to_string(&mut out);
        assert!(out.contains("400 Bad Request") || out.contains("413 Payload Too Large"));
        let (_, json_body) = out.split_once("\r\n\r\n").unwrap();
        assert!(strict_json_parse(json_body.as_bytes()).is_ok());
    }
    // Wrong method on /health -> 405 Method Not Allowed JSON
    let mut c405 = TcpStream::connect(format!("{LOOPBACK_V4}:{port}")).unwrap();
    c405.write_all(b"POST /health HTTP/1.1\r\nHost: example.invalid\r\n\r\n")
        .unwrap();
    let mut out405 = String::new();
    let _ = c405.read_to_string(&mut out405);
    assert!(out405.contains("405 Method Not Allowed"));
    let (_, json405) = out405.split_once("\r\n\r\n").unwrap();
    assert!(strict_json_parse(json405.as_bytes()).is_ok());
    srv_h.join().unwrap();

    // Extra P1-3: Unix socket oversized request returns JSON payload_too_large
    let over_sock = dir.join("over.sock");
    let over_sock_srv = over_sock.clone();
    let pack_over = pack_s.clone();
    let over_h = std::thread::spawn(move || {
        serve_unix_socket_requests(&over_sock_srv, model, &pack_over, Some(1)).unwrap();
    });
    for _ in 0..50 {
        if over_sock.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let mut uc = UnixStream::connect(&over_sock).unwrap();
    let big = "a".repeat(MAX_REQUEST_BYTES + 128);
    let _ = writeln!(uc, "{big}");
    let _ = uc.shutdown(std::net::Shutdown::Write);
    let mut u_over_resp = String::new();
    let _ = uc.read_to_string(&mut u_over_resp);
    assert!(u_over_resp.contains("payload_too_large"));
    assert!(strict_json_parse(u_over_resp.trim().as_bytes()).is_ok());
    over_h.join().unwrap();

    // P1-7: Unix socket must not clobber regular file
    let sentinel = dir.join("sentinel.txt");
    fs::write(&sentinel, b"keep_me").unwrap();
    assert_eq!(
        bind_atomic_0600_unix_socket(&sentinel)
            .err()
            .unwrap()
            .exit_code,
        65
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"keep_me");

    // P2-1: Config numeric validation & sampling tie/NaN edges
    let mut bad_cfg = NemotronConfig::tiny_synthetic();
    bad_cfg.rms_norm_eps = 0.0;
    assert_eq!(bad_cfg.validate().unwrap_err().exit_code, 65);
    let mut bad_yarn = NemotronConfig::tiny_synthetic();
    bad_yarn.rope = RopeScaling::Yarn {
        theta_base: 1.0,
        factor: 0.0,
        original_max_position_embeddings: 1024.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    assert_eq!(bad_yarn.validate().unwrap_err().exit_code, 65);
    assert_eq!(sample_token_centered(&[1.0, 1.0], 1e-38, 0.9).unwrap(), 1);
    assert_eq!(sample_token_centered(&[-1000.0, 0.0], 1.0, 0.0).unwrap(), 1);
    assert_eq!(
        sample_token_centered(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 1.0, f64::NAN)
            .unwrap_err()
            .exit_code,
        65
    );

    // non-finite scales and reserved FP8 NaN byte 0x7F rejected
    for bad_scale in [f32::NAN, f32::INFINITY] {
        assert_eq!(
            nvfp4_matvec(&[0x38; 9], 1, 16, &[1.0; 16], bad_scale, 1)
                .unwrap_err()
                .exit_code,
            65
        );
    }
    let mut nan_blk = [0_u8; 9];
    nan_blk[8] = 0x7F;
    assert_eq!(
        nvfp4_matvec(&nan_blk, 1, 16, &[1.0; 16], 1.0, 1)
            .unwrap_err()
            .exit_code,
        65
    );

    // MoE normalized sigmoid weight (logits [2,0] -> 0.6378903113) + LatentMoE
    let mut m_cfg = NemotronConfig::tiny_synthetic();
    m_cfg.hidden_size = 16;
    m_cfg.num_attention_heads = 2;
    m_cfg.head_dim = 8;
    m_cfg.moe_intermediate_size = 16;
    m_cfg.num_experts = 2;
    m_cfg.num_experts_per_tok = 2;
    m_cfg.hybrid_override_pattern = "E".to_string();
    m_cfg.validate().unwrap();
    let route_dir = dir.join("route_probe");
    fs::create_dir_all(&route_dir).unwrap();
    let mut r_sha = String::new();
    for i in 0..2 {
        let mut blob = [1.0_f32.to_le_bytes(), 1.0_f32.to_le_bytes()].concat();
        for _ in 0..32 {
            blob.extend_from_slice(&[if i == 0 { 0x22 } else { 0 }; 8]);
            blob.push(0x38);
        }
        let rel = format!("e{i}.bin");
        fs::write(route_dir.join(&rel), &blob).unwrap();
        r_sha += &format!("{}  {rel}\n", sha256_hex(&blob));
    }
    fs::write(route_dir.join("SHA256SUMS"), r_sha).unwrap();
    let mut r_reg = ExpertMmapRegistry::open(&route_dir).unwrap();
    let zero = Nvfp4Linear::from_f32(&[0.0; 256], 16, 16).unwrap();
    let mut r_w = vec![0.0; 32];
    r_w[0] = 2.0;
    let mw = MoeWeights {
        router: r_w,
        shared_up: zero.clone(),
        shared_down: zero,
        latent_down: None,
        latent_up: None,
        routed_scaling_factor: 1.0,
        n_group: 1,
        topk_group: 1,
        norm_topk_prob: true,
        e_score_correction_bias: None,
        expert_rel_paths: vec!["e0.bin".into(), "e1.bin".into()],
    };
    let mut x_probe = vec![0.0; 16];
    x_probe[0] = 1.0;
    let got = NemotronModel::forward_moe_block(&m_cfg, &mw, &x_probe, Some(&mut r_reg), 1, false)
        .unwrap();
    let silu_1 = 1.0_f32 / (1.0_f32 + (-1.0_f32).exp());
    let implied = f64::from(got[0]) / (16.0 * f64::from(silu_1));
    let sig = 1.0 / (1.0 + (-2.0_f64).exp());
    let expected_w = sig / (sig + 0.5);
    assert!(
        (implied - expected_w).abs() < 1e-5,
        "implied={implied} expected={expected_w}"
    );

    // max_position_embeddings limit enforced before state mutation
    mdl.cfg.max_position_embeddings = 2;
    let mut pos_st = mdl.new_state();
    assert!(mdl.forward_token(2, &mut pos_st, 1, false).is_ok());
    assert!(mdl.forward_token(3, &mut pos_st, 1, false).is_ok());
    let pre_limit_k = pos_st.kv_caches[1].as_ref().unwrap().k_cache.len();
    assert_eq!(
        mdl.forward_token(4, &mut pos_st, 1, false)
            .unwrap_err()
            .exit_code,
        65
    );
    assert_eq!(pos_st.pos, 2);
    assert_eq!(
        pos_st.kv_caches[1].as_ref().unwrap().k_cache.len(),
        pre_limit_k
    );

    let _ = fs::remove_dir_all(&dir);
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

fn f32s_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn pack_model_streaming_shards_ro_gate_tamper_and_safe_delete() {
    use augur_nemotron_moe::pack_hf::pack_hf_dir;

    let tmp = temp_dir("pack_hf");
    let model_dir = tmp.join("hf");
    let out_dir = tmp.join("packed");
    let out_del_dir = tmp.join("packed_del");
    fs::create_dir_all(&model_dir).unwrap();

    let cfg_json = r#"{
  "origin": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
  "license": "nvidia-open-model-license",
  "hidden_size": 32,
  "vocab_size": 16,
  "rms_norm_eps": 1e-5,
  "hybrid_override_pattern": "MAE",
  "mamba_d_conv": 4,
  "mamba_d_state": 16,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 8,
  "max_position_embeddings": 64,
  "num_experts": 2,
  "num_experts_per_tok": 1,
  "moe_intermediate_size": 32
}"#;
    let tok_json = r#"{
  "vocab": ["<unk>", "<s>", "hello", "world", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]
}"#;
    fs::write(model_dir.join("config.json"), cfg_json).unwrap();
    fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();

    let embed = f32s_to_le(&synth_weights(16, 32, 1));
    let ones32 = f32s_to_le(&[1.0f32; 32]);
    let w64_32 = f32s_to_le(&synth_weights(64, 32, 2));
    let w16_32 = f32s_to_le(&synth_weights(16, 32, 3));
    let w32_32 = f32s_to_le(&synth_weights(32, 32, 4));
    let conv_w = f32s_to_le(&synth_weights(32, 4, 5));
    let router_w = f32s_to_le(&synth_weights(2, 32, 6));

    let shard1 = build_safetensors_bytes(&[
        ("model.embed_tokens.weight", "F32", &[16, 32], &embed),
        (
            "model.layers.0.input_layernorm.weight",
            "F32",
            &[32],
            &ones32,
        ),
        (
            "model.layers.0.mixer.in_proj.weight",
            "F32",
            &[64, 32],
            &w64_32,
        ),
        (
            "model.layers.0.mixer.b_proj.weight",
            "F32",
            &[16, 32],
            &w16_32,
        ),
        (
            "model.layers.0.mixer.c_proj.weight",
            "F32",
            &[16, 32],
            &w16_32,
        ),
        (
            "model.layers.0.mixer.dt_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        ("model.layers.0.mixer.conv_weight", "F32", &[32, 4], &conv_w),
        ("model.layers.0.mixer.a_log", "F32", &[32], &ones32),
        ("model.layers.0.mixer.dt_bias", "F32", &[32], &ones32),
        ("model.layers.0.mixer.d_skip", "F32", &[32], &ones32),
        ("model.layers.0.mixer.norm.weight", "F32", &[32], &ones32),
        (
            "model.layers.0.mixer.out_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.1.input_layernorm.weight",
            "F32",
            &[32],
            &ones32,
        ),
        (
            "model.layers.1.self_attn.q_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.1.self_attn.k_proj.weight",
            "F32",
            &[16, 32],
            &w16_32,
        ),
        (
            "model.layers.1.self_attn.v_proj.weight",
            "F32",
            &[16, 32],
            &w16_32,
        ),
        (
            "model.layers.1.self_attn.o_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
    ]);
    let shard2 = build_safetensors_bytes(&[
        (
            "model.layers.2.input_layernorm.weight",
            "F32",
            &[32],
            &ones32,
        ),
        (
            "model.layers.2.mlp.router.weight",
            "F32",
            &[2, 32],
            &router_w,
        ),
        (
            "model.layers.2.mlp.shared_up.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.shared_down.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.0.up_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.0.down_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.1.up_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.1.down_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        ("model.norm.weight", "F32", &[32], &ones32),
        ("lm_head.weight", "F32", &[16, 32], &embed),
    ]);

    let s1 = model_dir.join("model-00001-of-00002.safetensors");
    let s2 = model_dir.join("model-00002-of-00002.safetensors");
    fs::write(&s1, &shard1).unwrap();
    fs::write(&s2, &shard2).unwrap();

    if augur_nemotron_moe::security::enforce_readonly_gate().is_err() {
        assert_eq!(
            pack_hf_dir(&model_dir, &out_dir, false)
                .unwrap_err()
                .exit_code,
            64
        );
    }

    let bin = env!("CARGO_BIN_EXE_augur-nemotron-moe");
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
    assert!(s1.exists() && s2.exists());

    let (mut mdl, tok) =
        NemotronModel::load_verified_pack(&out_dir, "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4")
            .unwrap();
    let out_txt = mdl.generate_text("hello", &tok, 3).unwrap();
    assert!(!out_txt.is_empty());

    // RO gate rc=64
    let ro_out = tmp.join("ro_out");
    let st_ro = std::process::Command::new(bin)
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
    assert_eq!(st_ro.code(), Some(64));
    assert!(!ro_out.exists() && s1.exists() && s2.exists());

    // Late missing lm_head.weight with --delete-verified-shards must fail rc=65, NOT clobber out_dir, and NOT delete shards!
    let bad_hf = tmp.join("bad_hf");
    fs::create_dir_all(&bad_hf).unwrap();
    fs::write(bad_hf.join("config.json"), cfg_json).unwrap();
    fs::write(bad_hf.join("tokenizer.json"), tok_json).unwrap();
    let incomplete_s2 = build_safetensors_bytes(&[
        (
            "model.layers.2.input_layernorm.weight",
            "F32",
            &[32],
            &ones32,
        ),
        (
            "model.layers.2.mlp.router.weight",
            "F32",
            &[2, 32],
            &router_w,
        ),
        (
            "model.layers.2.mlp.shared_up.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.shared_down.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.0.up_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.0.down_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.1.up_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        (
            "model.layers.2.mlp.experts.1.down_proj.weight",
            "F32",
            &[32, 32],
            &w32_32,
        ),
        ("model.norm.weight", "F32", &[32], &ones32),
    ]);
    let bs1 = bad_hf.join("model-00001-of-00002.safetensors");
    let bs2 = bad_hf.join("model-00002-of-00002.safetensors");
    fs::write(&bs1, &shard1).unwrap();
    fs::write(&bs2, &incomplete_s2).unwrap();
    let st_bad = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "pack-hf",
            "--hf-dir",
            bad_hf.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--delete-verified-shards",
        ])
        .status()
        .unwrap();
    assert_eq!(st_bad.code(), Some(65));
    assert!(bs1.exists() && bs2.exists());
    assert!(NemotronModel::load_verified_pack(
        &out_dir,
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
    )
    .is_ok());

    // Valid --delete-verified-shards deletes input shards only after full verification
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
    assert!(!s1.exists() && !s2.exists());
    assert!(NemotronModel::load_verified_pack(
        &out_del_dir,
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
    )
    .is_ok());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nvfp4_vnni_and_i8mm_parity_widths_256_2816_4096() {
    use augur_nemotron_moe::nvfp4::{
        detected_nvfp4_tier, nvfp4_dot_dispatch, nvfp4_dot_scalar_f64, nvfp4_matvec,
        nvfp4_row_bytes, quantize_f32_to_nvfp4,
    };

    let tier = detected_nvfp4_tier();
    for &cols in &[256usize, 2816usize, 4096usize] {
        let w = synth_weights(1, cols, 100 + cols);
        let x = synth_weights(1, cols, 200 + cols);
        let (packed, tscale) = quantize_f32_to_nvfp4(&w, 1, cols).unwrap();
        let scalar = nvfp4_dot_scalar_f64(&packed, &x, tscale);
        let dispatched = nvfp4_dot_dispatch(&packed, &x, tscale, tier);
        let diff = (scalar - dispatched).abs();
        assert!(
            diff <= 1e-5,
            "cols={cols} tier={}: scalar={scalar} dispatched={dispatched} diff={diff}",
            tier.as_str()
        );
    }

    // Regression: paired canceling active terms + final f32 rounding uncertainty (paired.rs)
    for &n in &[256usize, 2816, 4096] {
        let mut p = vec![0u8; nvfp4_row_bytes(n).unwrap()];
        for b in p.as_chunks_mut::<9>().0 {
            b[8] = 0x38;
        }
        p[..8].fill(0x77);
        p[9..17].fill(0x77);
        p[18] = 0x22;
        p[27] = 0x02;
        let mut x = vec![0.0f32; n];
        x[..32].fill(1.0);
        for &factor in &[0.03125f32, 0.03, 0.025, 0.02] {
            x[32] = factor;
            x[48] = -factor;
            x[33] = 2f32.powi(-17);
            let scalar = nvfp4_dot_scalar_f64(&p, &x, 1.0);
            let dispatched = nvfp4_dot_dispatch(&p, &x, 1.0, tier);
            let diff = (scalar - dispatched).abs();
            assert!(diff <= 1e-5, "paired regression n={n} factor={factor}: scalar={scalar} dispatched={dispatched} diff={diff}");
        }
    }

    let w_mat = synth_weights(8, 256, 77);
    let x_vec = synth_weights(1, 256, 88);
    let (packed_m, ts_m) = quantize_f32_to_nvfp4(&w_mat, 8, 256).unwrap();
    let y1 = nvfp4_matvec(&packed_m, 8, 256, &x_vec, ts_m, 1).unwrap();
    let y4 = nvfp4_matvec(&packed_m, 8, 256, &x_vec, ts_m, 4).unwrap();
    assert_eq!(y1, y4);
}

#[test]
fn http_sse_streaming_disconnect_abort_and_state_rollback() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    let tmp = temp_dir("sse_stream");
    write_test_verified_pack(&tmp, "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", 1);

    // 1. Direct atomic HybridState rollback on mid-stream abort
    let (mut mdl, tok) =
        NemotronModel::load_verified_pack(&tmp, "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4")
            .unwrap();
    let mut state = mdl.new_state();
    let snap = state.clone();
    let mut seen = 0usize;
    let abort_err = mdl
        .generate_streaming_with_state("hello", &tok, 5, 1, &mut state, |_id, _p| {
            seen += 1;
            if seen >= 2 {
                Err(())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert_eq!(abort_err.code, "stream_aborted");
    assert_eq!(state.pos, snap.pos);
    assert_eq!(
        state.kv_caches[1].as_ref().unwrap().k_cache.len(),
        snap.kv_caches[1].as_ref().unwrap().k_cache.len()
    );

    // 2. Live HTTP SSE stream=true + client disconnect abort
    let probe =
        TcpListener::bind(format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str()).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let bind_addr = format!("{LOOPBACK_V4}:{port}");
    let bin = env!("CARGO_BIN_EXE_augur-nemotron-moe");
    let mut child = std::process::Command::new(bin)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "serve",
            "--model",
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
            "--pack-dir",
            tmp.to_str().unwrap(),
            "--http-bind",
            &bind_addr,
            "--max-requests",
            "4",
        ])
        .spawn()
        .unwrap();

    for _ in 0..80 {
        if TcpStream::connect(&bind_addr).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    let body = r#"{"model":"nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4","messages":[{"role":"user","content":"hello"}],"max_tokens":3,"stream":true}"#;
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

    let body2 = r#"{"model":"nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"stream":true}"#;
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {bind_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
        body2.len()
    );
    {
        let mut c2 = TcpStream::connect(&bind_addr).unwrap();
        c2.write_all(req2.as_bytes()).unwrap();
        let mut buf = [0u8; 64];
        let _ = c2.read(&mut buf);
    }
    std::thread::sleep(std::time::Duration::from_millis(40));

    let mut c3 = TcpStream::connect(&bind_addr).unwrap();
    c3.write_all(b"GET /health HTTP/1.1\r\nHost: example.invalid\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut hresp = String::new();
    c3.read_to_string(&mut hresp).unwrap();
    assert!(hresp.contains("200 OK"), "hresp={hresp}");

    let _ = child.wait();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn kv_page_augkvpg1_rope_stitch_and_memory_trie_speculative() {
    use augur_nemotron_moe::kv_page::{
        attach_hybrid_prefix_atomic, attach_kv_page_atomic, stitch_kv_page_with_rope, KvPage,
        KvPageHeader, MemoryTrie,
    };
    use augur_nemotron_moe::model::compute_rope_cos_sin_f64;

    let tmp = temp_dir("kv_stitch");
    write_test_verified_pack(&tmp, "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", 1);
    let (mut mdl, tok) =
        NemotronModel::load_verified_pack(&tmp, "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4")
            .unwrap();

    let hdr = KvPageHeader {
        generation: 1,
        num_layers: 1,
        num_kv_heads: mdl.cfg.num_key_value_heads as u32,
        head_dim: mdl.cfg.head_dim as u32,
        seq_len: 2,
    };
    let elems = (hdr.num_layers as usize)
        * (hdr.seq_len as usize)
        * (hdr.num_kv_heads as usize)
        * (hdr.head_dim as usize);
    let k_vals = synth_weights(1, elems, 33);
    let v_vals = synth_weights(1, elems, 44);
    let signed = KvPage::encode_signed_bytes(&hdr, &k_vals, &v_vals).unwrap();
    let kv_path = tmp.join("page.kv.bin");
    fs::write(&kv_path, &signed).unwrap();

    let page = KvPage::open_verified(
        &kv_path,
        None,
        &mdl.cfg.model_name,
        Some((&mdl.cfg, &mdl.block_kinds)),
    )
    .unwrap();
    assert_eq!(page.k_values, k_vals);

    let mut bad = signed.clone();
    bad[33] ^= 0x01;
    let bad_path = tmp.join("bad.kv.bin");
    fs::write(&bad_path, &bad).unwrap();
    assert_eq!(
        KvPage::open_verified(
            &bad_path,
            None,
            &mdl.cfg.model_name,
            Some((&mdl.cfg, &mdl.block_kinds))
        )
        .unwrap_err()
        .exit_code,
        65
    );

    let rebased = stitch_kv_page_with_rope(&mdl.cfg, &mdl.block_kinds, &page, 9, 2).unwrap();
    let (cos_d, sin_d) = compute_rope_cos_sin_f64(mdl.cfg.head_dim, 7, mdl.cfg.rope);
    let half = mdl.cfg.head_dim / 2;
    for i in 0..half {
        let x0 = f64::from(page.k_values[i]);
        let x1 = f64::from(page.k_values[half + i]);
        let exp0 = (x0 * cos_d[i] - x1 * sin_d[i]) as f32;
        let exp1 = (x0 * sin_d[i] + x1 * cos_d[i]) as f32;
        assert!((rebased.k_values[i] - exp0).abs() <= 1e-5);
        assert!((rebased.k_values[half + i] - exp1).abs() <= 1e-5);
    }

    let mut st = mdl.new_state();
    // GQA-only attach on hybrid Mamba-2 model fails closed rc=65 without mutating state
    assert_eq!(
        attach_kv_page_atomic(&mdl.cfg, &mdl.block_kinds, &mut st, &page, 0, 2)
            .unwrap_err()
            .exit_code,
        65
    );
    assert_eq!(st.pos, 0);
    // Hybrid prefix attach (GQA KV + Mamba-2 state) succeeds and advances pos cleanly
    // Genuine forward-produced prefix KV + Mamba-2 state
    let mut prefix_st = mdl.new_state();
    for id in [0usize, 1] {
        mdl.forward_token(id, &mut prefix_st, 1, false).unwrap();
    }
    let prefix_kv = prefix_st.kv_caches[1].as_ref().unwrap();
    let real_signed =
        KvPage::encode_signed_bytes(&hdr, &prefix_kv.k_cache, &prefix_kv.v_cache).unwrap();
    let real_page_path = tmp.join("real_prefix.kv.bin");
    fs::write(&real_page_path, &real_signed).unwrap();
    let real_page = KvPage::open_verified(
        &real_page_path,
        None,
        &mdl.cfg.model_name,
        Some((&mdl.cfg, &mdl.block_kinds)),
    )
    .unwrap();

    let m_states = prefix_st.mamba_states.clone();
    // Fresh / reset / short / non-finite / mismatched-prefix Mamba2State all fail closed rc=65 without mutating st
    let fresh_states = mdl.new_state().mamba_states;
    assert_eq!(
        attach_hybrid_prefix_atomic(
            &mdl.cfg,
            &mdl.block_kinds,
            &mut st,
            &real_page,
            &fresh_states,
            0,
            0
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(st.pos, 0);
    let mut reset_states = m_states.clone();
    reset_states[0].as_mut().unwrap().ssm_state.fill(0.0);
    assert_eq!(
        attach_hybrid_prefix_atomic(
            &mdl.cfg,
            &mdl.block_kinds,
            &mut st,
            &real_page,
            &reset_states,
            0,
            0
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(st.pos, 0);
    let mut bad_short = m_states.clone();
    bad_short[0].as_mut().unwrap().ssm_state.pop();
    assert_eq!(
        attach_hybrid_prefix_atomic(
            &mdl.cfg,
            &mdl.block_kinds,
            &mut st,
            &real_page,
            &bad_short,
            0,
            0
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(st.pos, 0);
    let mut bad_nan = m_states.clone();
    bad_nan[0].as_mut().unwrap().ssm_state[0] = f32::NAN;
    assert_eq!(
        attach_hybrid_prefix_atomic(
            &mdl.cfg,
            &mdl.block_kinds,
            &mut st,
            &real_page,
            &bad_nan,
            0,
            0
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(st.pos, 0);
    let mut other_st = mdl.new_state();
    for id in [5usize, 6] {
        mdl.forward_token(id, &mut other_st, 1, false).unwrap();
    }
    assert_eq!(
        attach_hybrid_prefix_atomic(
            &mdl.cfg,
            &mdl.block_kinds,
            &mut st,
            &real_page,
            &other_st.mamba_states,
            0,
            0
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(st.pos, 0);

    attach_hybrid_prefix_atomic(
        &mdl.cfg,
        &mdl.block_kinds,
        &mut st,
        &real_page,
        &m_states,
        0,
        0,
    )
    .unwrap();
    assert_eq!(st.pos, 2);
    assert_eq!(st.kv_caches[1].as_ref().unwrap().k_cache.len(), elems);
    let expected_logits = mdl.forward_token(2, &mut prefix_st, 1, false).unwrap();
    let attached_logits = mdl.forward_token(2, &mut st, 1, false).unwrap();
    assert_eq!(attached_logits, expected_logits);

    // Lossless MemoryTrie speculative drafting 100% token-for-token equivalence
    let base_text = mdl.generate_text("hello", &tok, 4).unwrap();
    let mut trie = MemoryTrie::new();
    let mut full = tok.encode("hello");
    full.extend_from_slice(&tok.encode(&base_text));
    trie.insert(&full);
    let mut spec_state = mdl.new_state();
    let (spec_text, spec_tel) = mdl
        .generate_speculative_with_state("hello", &tok, 4, 1, &mut spec_state, &mut trie, 4)
        .unwrap();
    assert_eq!(spec_text, base_text);
    assert!(spec_tel.drafted > 0 && spec_tel.accepted > 0);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn multiturn_preflight_rejects_lost_history() {
    let dir = temp_dir("history");
    let name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4";
    let (mut model, tokenizer) = write_test_verified_pack(&dir, name, 12);
    let req = format!(
        r#"{{"model":"{name}","messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"ping"}}],"max_tokens":2}}"#,
        "alpha".repeat(65)
    );
    let (status, body) =
        handle_chat_request_with_model(req.as_bytes(), name, &mut model, &tokenizer);
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(status, 400, "lost_history: {body}");
    assert!(body.contains("context_length_exceeded"));
}

#[test]
fn multiturn_state_overflow_is_atomic() {
    let dir = temp_dir("overflow");
    let name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4";
    let (mut model, tok) = write_test_verified_pack(&dir, name, 1);
    let mut state = model.new_state();
    model.forward_token(1, &mut state, 1, false).unwrap();
    let mut emitted = false;
    let result =
        model.generate_streaming_with_state(&"ping".repeat(63), &tok, 1, 1, &mut state, |_, _| {
            emitted = true;
            Ok(())
        });
    assert!(
        result.is_err() && !emitted && state.pos == 1,
        "overflow_mutated_state"
    );
    assert!(model.generate_text(&"ping".repeat(64), &tok, 1).is_err());
    assert!(model.generate_text("ping", &tok, usize::MAX).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn multiturn_http_json_and_sse() {
    use std::{
        net::TcpListener,
        process::{Child, Command},
        time::Duration,
    };
    struct Daemon(Child);
    impl Drop for Daemon {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let dir = temp_dir("turns");
    let name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4";
    drop(write_test_verified_pack(&dir, name, 55));
    let old = fs::read_to_string(dir.join("manifest.json")).unwrap();
    let new = old.replace("zeta", "\u{1f603}").replace(
        "\"max_position_embeddings\":64",
        "\"max_position_embeddings\":96",
    );
    let sums = fs::read_to_string(dir.join("SHA256SUMS"))
        .unwrap()
        .replace(&sha256_hex(old.as_bytes()), &sha256_hex(new.as_bytes()));
    fs::write(dir.join("manifest.json"), new).unwrap();
    fs::write(dir.join("SHA256SUMS"), sums).unwrap();
    let (mut reference, tok) = NemotronModel::load_verified_pack(&dir, name).unwrap();
    let prompt =
        "system: \"alpha\"\nuser: \"beta\"\nassistant: \"\u{1f603}\"\nuser: \"gamma\"\nassistant: ";
    let ids = tok.try_encode(prompt).unwrap();
    assert_eq!(
        ids.iter().copied().filter(|&i| i != 0).collect::<Vec<_>>(),
        [2, 3, 7, 4]
    );
    let expected = reference.generate_text(prompt, &tok, 7).unwrap();
    let addr = TcpListener::bind(format!("{}:0", std::net::Ipv4Addr::new(127, 0, 0, 1)).as_str())
        .unwrap()
        .local_addr()
        .unwrap();
    let mut daemon = Daemon(
        Command::new(env!("CARGO_BIN_EXE_augur-nemotron-moe"))
            .env("AUGUR_READ_ONLY", "0")
            .args([
                "serve",
                "--http-bind",
                &addr.to_string(),
                "--model",
                name,
                "--threads",
                "3",
                "--pack-dir",
            ])
            .arg(&dir)
            .args(["--max-requests", "7"])
            .spawn()
            .unwrap(),
    );
    let exchange = |req: String| {
        let start = Instant::now();
        let mut sock = loop {
            if let Ok(s) = TcpStream::connect(addr) {
                break s;
            }
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "listener did not start"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sock.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        sock.read_to_string(&mut raw).unwrap();
        raw
    };
    let health = exchange("GET /health HTTP/1.1\r\nHost: example.invalid\r\n\r\n".into());
    assert!(health.contains("\"threads\":3"), "{health}");
    let request = |stream: bool, max: usize| {
        let body = format!(
            r#"{{"model":"{name}","messages":[{{"role":"system","content":"alpha"}},{{"role":"user","content":"beta"}},{{"role":"assistant","content":"\ud83d\ude03"}},{{"role":"user","content":"gamma"}}],"stream":{stream},"max_tokens":{max}}}"#
        );
        exchange(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: example.invalid\r\nContent-Length: {}\r\n\r\n{body}",body.len()))
    };
    for stream in [false, true] {
        let raw = request(stream, 7);
        assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
        let body = raw.split_once("\r\n\r\n").unwrap().1;
        let mut content = String::new();
        let mut chunks = 0;
        for line in body.lines().filter(|s| !s.is_empty()) {
            let line = if stream {
                line.strip_prefix("data: ").unwrap()
            } else {
                line
            };
            if line == "[DONE]" {
                break;
            }
            let json = strict_json_parse(line.as_bytes()).unwrap();
            let choice = json.as_obj().unwrap()["choices"].as_arr().unwrap()[0]
                .as_obj()
                .unwrap();
            let msg = &choice[if stream { "delta" } else { "message" }];
            if let Some(piece) = msg.as_obj().unwrap().get("content") {
                content.push_str(piece.as_str().unwrap());
                chunks += 1;
            }
        }
        assert_eq!(chunks, if stream { 7 } else { 1 });
        assert_eq!(content, expected);
        assert!(body.contains("\"finish_reason\":\"length\""));
        assert_eq!(body.ends_with("data: [DONE]\n\n"), stream);
        for (budget, error) in [
            (0, "bad_max_tokens"),
            (97 - ids.len(), "context_length_exceeded"),
        ] {
            let raw = request(stream, budget);
            assert!(
                raw.starts_with("HTTP/1.1 400")
                    && raw.contains(error)
                    && !raw.contains("event-stream"),
                "{raw}"
            );
        }
    }
    let deadline = Instant::now() + Duration::from_secs(3);
    while daemon.0.try_wait().unwrap().is_none() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(daemon.0.wait().unwrap().success());
    fs::remove_dir_all(dir).unwrap();
}

const LOOPBACK_V4: std::net::Ipv4Addr = std::net::Ipv4Addr::new(127, 0, 0, 1);

#[path = "../../tests/socket_dir.rs"]
mod socket_dir;
