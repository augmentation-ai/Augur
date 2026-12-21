// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_gemma4_infer::model::{handle_http_request, Gemma4Engine, KvCache};
use augur_gemma4_infer::neuron_fastpath::{
    NeuronFastpathState, NeuronIndex, NeuronProfiler, AUGNIDX1_FLAG_HAS_SHORTLIST, AUGNIDX1_MAGIC,
    AUGNIDX1_MAX_BYTES, AUGNIDX1_VERSION,
};
use augur_gemma4_infer::security::{
    sha256_bytes, sha256_file, strict_json_parse, JsonValue, Sha256,
};
use augur_gemma4_infer::tokenizer::Tokenizer;
use augur_gemma4_infer::{SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = root.join(format!("augur-nfp-{tag}-{pid}-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let u = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((u as f64 / u64::MAX as f64) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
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

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = BTreeMap::new();
    let mut offset = 0usize;
    let mut body = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        let mut entry = BTreeMap::new();
        entry.insert("dtype".to_string(), JsonValue::Str((*dtype).to_string()));
        entry.insert(
            "shape".to_string(),
            JsonValue::Arr(shape.iter().map(|&d| JsonValue::Int(d as i64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            JsonValue::Arr(vec![JsonValue::Int(offset as i64), JsonValue::Int(end as i64)]),
        );
        header.insert((*name).to_string(), JsonValue::Obj(entry));
        body.extend_from_slice(data);
        offset = end;
    }
    let header_json = JsonValue::Obj(header).to_json_string();
    let header_bytes = header_json.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header_bytes);
    file_bytes.extend_from_slice(&body);
    fs::write(path, file_bytes).unwrap();
}

fn make_fixture(root: &Path, hidden: usize, inter: usize, layers: usize, vocab: usize) -> (PathBuf, PathBuf) {
    fixture_with_layout(root, hidden, inter, layers, vocab, false, None)
}

fn fixture_with_layout(
    root: &Path,
    hidden: usize,
    inter: usize,
    layers: usize,
    vocab: usize,
    wide: bool,
    head_rows: Option<usize>,
) -> (PathBuf, PathBuf) {
    let hf_dir = root.join("hf");
    let lb_dir = root.join("liquid");
    fs::create_dir_all(&hf_dir).unwrap();
    fs::create_dir_all(&lb_dir).unwrap();

    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / 8;
    let global_head_dim = hidden / 4;
    let ple_dim = 4usize;
    let shared = usize::from(wide);
    let layer_types: Vec<String> = (0..layers)
        .map(|l| {
            if l + 1 + shared >= layers {
                "\"full_attention\"".to_string()
            } else {
                "\"sliding_attention\"".to_string()
            }
        })
        .collect();

    let cfg = format!(
        r#"{{
  "model_type": "gemma4_text",
  "architectures": ["Gemma4ForConditionalGeneration"],
  "text_config": {{
    "hidden_size": {hidden},
    "intermediate_size": {inter},
    "num_kv_shared_layers": {shared},
    "use_double_wide_mlp": {wide},
    "num_hidden_layers": {layers},
    "num_attention_heads": {heads},
    "num_key_value_heads": {kv_heads},
    "head_dim": {head_dim},
    "global_head_dim": {global_head_dim},
    "num_global_key_value_heads": {kv_heads},
    "sliding_window": 4,
    "layer_types": [{}],
    "rope_parameters": {{
      "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
      "full_attention": {{"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0}}
    }},
    "hidden_size_per_layer_input": {ple_dim},
    "vocab_size_per_layer_input": {vocab},
    "rms_norm_eps": 1e-6,
    "vocab_size": {vocab},
    "hidden_activation": "gelu_pytorch_tanh",
    "tie_word_embeddings": true,
    "final_logit_softcapping": 30.0,
    "bos_token_id": 1,
    "eos_token_id": 2
  }}
}}"#,
        layer_types.join(", ")
    );
    fs::write(hf_dir.join("config.json"), cfg).unwrap();

    let mut vocab_entries = vec![
        "\"<unk>\": 0".to_string(),
        "\"<bos>\": 1".to_string(),
        "\"<eos>\": 2".to_string(),
    ];
    for id in 3..vocab {
        vocab_entries.push(format!("\"\u{2581}tok{id}\": {id}"));
    }
    let tok_json = format!(
        r#"{{
  "version": "1.0",
  "pre_tokenizer": {{"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true}},
  "added_tokens": [
    {{"id": 0, "content": "<unk>", "special": true}},
    {{"id": 1, "content": "<bos>", "special": true}},
    {{"id": 2, "content": "<eos>", "special": true}}
  ],
  "model": {{"type": "WordLevel", "unk_token": "<unk>", "vocab": {{{}}}}}
}}"#,
        vocab_entries.join(", ")
    );
    fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    if let Some(rows) = head_rows {
        let values: Vec<_> = (0..rows * hidden).map(|i| (i / hidden) as f32 / vocab as f32).collect();
        owned.push(("lm_head.weight".into(), "F32", vec![rows, hidden], f32_to_le_bytes(&values)));
    }
    let embed = det_vec(vocab * hidden, 101, 0.25);
    owned.push((
        "model.language_model.embed_tokens.weight".to_string(),
        "BF16",
        vec![vocab, hidden],
        f32_to_bf16_bytes(&embed),
    ));
    owned.push((
        "model.language_model.norm.weight".to_string(),
        "F32",
        vec![hidden],
        f32_to_le_bytes(&vec![1.0f32; hidden]),
    ));
    owned.push((
        "model.language_model.embed_tokens_per_layer.weight".to_string(),
        "F32",
        vec![vocab, layers * ple_dim],
        f32_to_le_bytes(&det_vec(vocab * layers * ple_dim, 202, 0.2)),
    ));
    owned.push((
        "model.language_model.per_layer_model_projection.weight".to_string(),
        "F32",
        vec![layers * ple_dim, hidden],
        f32_to_le_bytes(&det_vec(layers * ple_dim * hidden, 203, 0.1)),
    ));
    owned.push((
        "model.language_model.per_layer_projection_norm.weight".to_string(),
        "F32",
        vec![ple_dim],
        f32_to_le_bytes(&vec![1.0f32; ple_dim]),
    ));

    for l in 0..layers {
        let base_s = (l as u64 + 1) * 1000;
        let l_hd = if l + 1 + shared >= layers { global_head_dim } else { head_dim };
        let ones = vec![1.0f32; hidden];
        let qn = vec![1.0f32; l_hd];
        for norm_name in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "post_per_layer_input_norm.weight",
        ] {
            owned.push((
                format!("model.language_model.layers.{l}.{norm_name}"),
                "F32",
                vec![hidden],
                f32_to_le_bytes(&ones),
            ));
        }
        owned.push((
            format!("model.language_model.layers.{l}.self_attn.q_norm.weight"),
            "F32",
            vec![l_hd],
            f32_to_le_bytes(&qn),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.self_attn.k_norm.weight"),
            "F32",
            vec![l_hd],
            f32_to_le_bytes(&qn),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.self_attn.q_proj.weight"),
            "BF16",
            vec![heads * l_hd, hidden],
            f32_to_bf16_bytes(&det_vec(heads * l_hd * hidden, base_s + 1, 0.15)),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.self_attn.k_proj.weight"),
            "BF16",
            vec![kv_heads * l_hd, hidden],
            f32_to_bf16_bytes(&det_vec(kv_heads * l_hd * hidden, base_s + 2, 0.15)),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.self_attn.v_proj.weight"),
            "BF16",
            vec![kv_heads * l_hd, hidden],
            f32_to_bf16_bytes(&det_vec(kv_heads * l_hd * hidden, base_s + 3, 0.15)),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.self_attn.o_proj.weight"),
            "BF16",
            vec![hidden, heads * l_hd],
            f32_to_bf16_bytes(&det_vec(hidden * heads * l_hd, base_s + 4, 0.15)),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.per_layer_input_gate.weight"),
            "F32",
            vec![ple_dim, hidden],
            f32_to_le_bytes(&det_vec(ple_dim * hidden, base_s + 5, 0.1)),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.per_layer_projection.weight"),
            "F32",
            vec![hidden, ple_dim],
            f32_to_le_bytes(&det_vec(hidden * ple_dim, base_s + 6, 0.1)),
        ));
        owned.push((
            format!("model.language_model.layers.{l}.layer_scalar"),
            "F32",
            vec![1],
            f32_to_le_bytes(&[1.0f32]),
        ));
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_safetensors(&hf_dir.join("model.safetensors"), &refs);

    let mut base_bin = Vec::new();
    let mut blocks_bin = Vec::new();
    let mut base_lines = Vec::new();
    let mut block_lines = Vec::new();
    let group_size = 64usize;
    let lora_rank = 8usize;

    for l in 0..layers {
        let inter = if wide && l + 1 == layers { inter * 2 } else { inter };
        let block_start = blocks_bin.len();
        let mut bg_mats = BTreeMap::new();
        let mut tc_mats = BTreeMap::new();
        let mut ta_mats = BTreeMap::new();

        for (p_idx, (bg_name, short_name, rows, cols)) in [
            ("gate_proj", "gate", inter, hidden),
            ("up_proj", "up", inter, hidden),
            ("down_proj", "down", hidden, inter),
        ]
        .iter()
        .enumerate()
        {
            let rows = *rows;
            let cols = *cols;
            let n_groups = cols.div_ceil(group_size);
            let cols_padded = n_groups * group_size;
            let row_packed_len = cols_padded / 2;
            let mut packed = vec![0u8; rows * row_packed_len];
            let mut scales_le = Vec::with_capacity(rows * n_groups * 4);
            for r in 0..rows {
                for g in 0..n_groups {
                    let s = 0.02f32 + ((r + g + l + p_idx) % 5) as f32 * 0.003;
                    scales_le.extend_from_slice(&s.to_le_bytes());
                }
                for c in 0..cols {
                    let code = ((r * 7 + c * 3 + l + p_idx) % 15) as u8;
                    let byte_idx = r * row_packed_len + c / 2;
                    if (c & 1) == 0 {
                        packed[byte_idx] |= code & 0x0f;
                    } else {
                        packed[byte_idx] |= (code & 0x0f) << 4;
                    }
                }
            }
            let p_off = base_bin.len();
            base_bin.extend_from_slice(&packed);
            let s_off = base_bin.len();
            base_bin.extend_from_slice(&scales_le);

            let mut bg_m = BTreeMap::new();
            bg_m.insert("rows".to_string(), JsonValue::Int(rows as i64));
            bg_m.insert("cols".to_string(), JsonValue::Int(cols as i64));
            bg_m.insert("group_size".to_string(), JsonValue::Int(group_size as i64));
            bg_m.insert("base_bits".to_string(), JsonValue::Int(4));
            bg_m.insert("n_groups".to_string(), JsonValue::Int(n_groups as i64));
            bg_m.insert("packed_offset".to_string(), JsonValue::Int(p_off as i64));
            bg_m.insert("packed_bytes".to_string(), JsonValue::Int(packed.len() as i64));
            bg_m.insert("scales_offset".to_string(), JsonValue::Int(s_off as i64));
            bg_m.insert("scales_bytes".to_string(), JsonValue::Int(scales_le.len() as i64));
            bg_m.insert("packed_sha256".to_string(), JsonValue::Str(sha256_bytes(&packed)));
            bg_m.insert("scales_sha256".to_string(), JsonValue::Str(sha256_bytes(&scales_le)));
            bg_mats.insert((*bg_name).to_string(), JsonValue::Obj(bg_m));

            let tmac_groups = cols.div_ceil(4);
            let mut tmac_packed = vec![0u8; rows * tmac_groups];
            let mut row_scales = Vec::with_capacity(rows);
            for r in 0..rows {
                row_scales.push(0.01f32);
                for c in 0..cols {
                    let code = ((r + c + p_idx) % 3) as u8;
                    tmac_packed[r * tmac_groups + c / 4] |= code << (2 * (c % 4));
                }
            }
            let tc_off = blocks_bin.len();
            blocks_bin.extend_from_slice(&tmac_packed);

            let mut lora_a = Vec::with_capacity(lora_rank * cols);
            for i in 0..(lora_rank * cols) {
                lora_a.push((((i * 5 + l + p_idx) % 21) as i32 - 10) as i8 as u8);
            }
            let mut lora_b = Vec::with_capacity(rows * lora_rank);
            for i in 0..(rows * lora_rank) {
                lora_b.push((((i * 3 + l + p_idx) % 21) as i32 - 10) as i8 as u8);
            }
            let a_off = blocks_bin.len();
            blocks_bin.extend_from_slice(&lora_a);
            let b_off = blocks_bin.len();
            blocks_bin.extend_from_slice(&lora_b);

            let mut combined = Vec::with_capacity(lora_a.len() + lora_b.len());
            combined.extend_from_slice(&lora_a);
            combined.extend_from_slice(&lora_b);

            let mut tc_m = BTreeMap::new();
            tc_m.insert("rows".to_string(), JsonValue::Int(rows as i64));
            tc_m.insert("cols".to_string(), JsonValue::Int(cols as i64));
            tc_m.insert(
                "row_scales".to_string(),
                JsonValue::Arr(row_scales.into_iter().map(|v| JsonValue::Float(v as f64)).collect()),
            );
            tc_m.insert("global_scale".to_string(), JsonValue::Float(0.01));
            tc_m.insert("pack_offset".to_string(), JsonValue::Int(tc_off as i64));
            tc_m.insert("pack_bytes".to_string(), JsonValue::Int(tmac_packed.len() as i64));
            tc_m.insert("packed_sha256".to_string(), JsonValue::Str(sha256_bytes(&tmac_packed)));
            tc_mats.insert((*short_name).to_string(), JsonValue::Obj(tc_m));

            let mut ta_m = BTreeMap::new();
            ta_m.insert(
                "a_shape".to_string(),
                JsonValue::Arr(vec![JsonValue::Int(lora_rank as i64), JsonValue::Int(cols as i64)]),
            );
            ta_m.insert(
                "b_shape".to_string(),
                JsonValue::Arr(vec![JsonValue::Int(rows as i64), JsonValue::Int(lora_rank as i64)]),
            );
            ta_m.insert("a_scale".to_string(), JsonValue::Float(0.005));
            ta_m.insert("b_scale".to_string(), JsonValue::Float(0.005));
            ta_m.insert("a_offset".to_string(), JsonValue::Int(a_off as i64));
            ta_m.insert("a_bytes".to_string(), JsonValue::Int(lora_a.len() as i64));
            ta_m.insert("b_offset".to_string(), JsonValue::Int(b_off as i64));
            ta_m.insert("b_bytes".to_string(), JsonValue::Int(lora_b.len() as i64));
            ta_m.insert("factors_sha256".to_string(), JsonValue::Str(sha256_bytes(&combined)));
            ta_mats.insert((*short_name).to_string(), JsonValue::Obj(ta_m));
        }

        let block_bytes = blocks_bin.len() - block_start;
        let payload_sha = sha256_bytes(&blocks_bin[block_start..]);

        let mut dims = BTreeMap::new();
        dims.insert("d_model".to_string(), JsonValue::Int(hidden as i64));
        dims.insert("d_ff_cluster".to_string(), JsonValue::Int(inter as i64));
        dims.insert("d_ff_total".to_string(), JsonValue::Int(inter as i64));
        dims.insert("rank".to_string(), JsonValue::Int(lora_rank as i64));
        dims.insert("pack_offset".to_string(), JsonValue::Int(block_start as i64));
        dims.insert("pack_bytes".to_string(), JsonValue::Int(block_bytes as i64));

        let mut bg_row = BTreeMap::new();
        bg_row.insert("schema_version".to_string(), JsonValue::Str(SCHEMA_LIQUID_BASE_GROUPS.to_string()));
        bg_row.insert("layer_index".to_string(), JsonValue::Int(l as i64));
        bg_row.insert("group_size".to_string(), JsonValue::Int(group_size as i64));
        bg_row.insert("base_bits".to_string(), JsonValue::Int(4));
        bg_row.insert("matrices".to_string(), JsonValue::Obj(bg_mats));
        base_lines.push(JsonValue::Obj(bg_row).to_json_string());

        let mut tc_obj = BTreeMap::new();
        tc_obj.insert("matrices".to_string(), JsonValue::Obj(tc_mats));
        let mut ta_obj = BTreeMap::new();
        ta_obj.insert("matrices".to_string(), JsonValue::Obj(ta_mats));
        let mut prov = BTreeMap::new();
        prov.insert("teacher_model".to_string(), JsonValue::Str("google/gemma-4-E4B-it".to_string()));
        prov.insert("quarantined".to_string(), JsonValue::Bool(false));

        let mut bl_row = BTreeMap::new();
        bl_row.insert("schema_version".to_string(), JsonValue::Str(SCHEMA_LIQUID_BLOCK.to_string()));
        bl_row.insert("layer_index".to_string(), JsonValue::Int(l as i64));
        bl_row.insert("payload_sha256".to_string(), JsonValue::Str(payload_sha));
        bl_row.insert("dims".to_string(), JsonValue::Obj(dims));
        bl_row.insert("track_c_tmac".to_string(), JsonValue::Obj(tc_obj));
        bl_row.insert("track_a_lora".to_string(), JsonValue::Obj(ta_obj));
        bl_row.insert("provenance".to_string(), JsonValue::Obj(prov));
        block_lines.push(JsonValue::Obj(bl_row).to_json_string());
    }

    fs::write(lb_dir.join("liquid_base_groups.bin"), &base_bin).unwrap();
    fs::write(lb_dir.join("liquid_blocks.bin"), &blocks_bin).unwrap();
    fs::write(lb_dir.join("liquid_base_groups.jsonl"), format!("{}\n", base_lines.join("\n"))).unwrap();
    fs::write(lb_dir.join("liquid_blocks.jsonl"), format!("{}\n", block_lines.join("\n"))).unwrap();

    let mut sums = String::new();
    for fname in [
        "liquid_base_groups.bin",
        "liquid_base_groups.jsonl",
        "liquid_blocks.bin",
        "liquid_blocks.jsonl",
    ] {
        let h = sha256_file(&lb_dir.join(fname)).unwrap();
        sums.push_str(&format!("{h}  {fname}\n"));
    }
    fs::write(lb_dir.join("SHA256SUMS"), sums).unwrap();
    (hf_dir, lb_dir)
}

fn with_footer(mut payload: Vec<u8>) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(&payload);
    payload.extend_from_slice(&h.finalize());
    payload
}

#[test]
fn full_density_augnidx1_exact_parity_with_dense_baseline() {
    let tmp = TempDir::new("full-parity");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);

    let dense = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let idx = NeuronIndex {
        num_layers: 2,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![(0..64).collect(), (0..64).collect()],
        shortlist_tokens: Vec::new(),
    };
    let idx_path = tmp.path().join("dense.nidx");
    idx.save_atomic(&idx_path).unwrap();
    let loaded = Arc::new(NeuronIndex::load_verified(&idx_path, 2, 64, 32).unwrap());

    let state = NeuronFastpathState::new(Some(loaded), 2.0, None, usize::MAX, None).unwrap();
    let fast = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(state)
        .unwrap();

    let mut kv_d = KvCache::new_for_config(&dense.config);
    let mut kv_f = KvCache::new_for_config(&fast.config);
    let l_d = dense.forward_token(1, 0, &mut kv_d).unwrap();
    let l_f = fast.forward_token(1, 0, &mut kv_f).unwrap();
    assert_eq!(l_d.len(), l_f.len());
    for (i, (&a, &b)) in l_d.iter().zip(l_f.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "logit mismatch at {i}: {a} vs {b}");
    }

    let g_d = dense.generate(&[1, 3, 4], 5, 0.0, 0.95, 1).unwrap();
    let g_f = fast.generate(&[1, 3, 4], 5, 0.0, 0.95, 1).unwrap();
    assert_eq!(g_d, g_f);

    let mut obj = BTreeMap::new();
    fast.neuron_fastpath_metrics(&mut obj);
    assert_eq!(obj.get("neuron_index_loaded"), Some(&JsonValue::Bool(true)));
    assert_eq!(obj.get("sparse_ffn_rows_skipped"), Some(&JsonValue::Int(0)));
    assert_eq!(obj.get("early_exit_tokens"), Some(&JsonValue::Int(0)));
}

#[test]
fn sparse_ffn_20pct_skips_80pct_rows_and_speeds_up_multilayer_ffn() {
    let tmp = TempDir::new("sparse-speed");
    let hidden = 128usize;
    let inter = 512usize;
    let layers = 4usize;
    let vocab = 32usize;
    let (hf, lb) = make_fixture(tmp.path(), hidden, inter, layers, vocab);

    let keep = inter / 5; // ~20%
    let active: Vec<u32> = (0..keep).map(|i| (i * 5) as u32).collect();
    let idx = Arc::new(NeuronIndex {
        num_layers: layers,
        intermediate_size: inter,
        vocab_size: vocab,
        layer_rows: vec![active.clone(); layers],
        shortlist_tokens: Vec::new(),
    });
    let state = NeuronFastpathState::new(Some(idx), 2.0, None, usize::MAX, None).unwrap();
    let fast = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(state)
        .unwrap();

    // Verify 80% rows skipped during engine forward pass.
    let mut kv = KvCache::new_for_config(&fast.config);
    let _ = fast.forward_token(1, 0, &mut kv).unwrap();
    let mut metrics = BTreeMap::new();
    fast.neuron_fastpath_metrics(&mut metrics);
    let expected_skipped = (layers * (inter - keep)) as i64;
    assert_eq!(
        metrics.get("sparse_ffn_rows_skipped"),
        Some(&JsonValue::Int(expected_skipped))
    );

    // Measure sparse vs dense FFN wall-clock speedup on multi-layer Liquid projections.
    let x = det_vec(hidden, 42, 0.5);
    let iters = 6usize;
    let t_dense = Instant::now();
    let mut dense_sum = 0.0f32;
    for _ in 0..iters {
        for l in 0..layers {
            let spec = &fast.liquid.layers[l];
            let mut g = fast.liquid.matvec_proj_threads(&spec.gate_proj, &x, 1).unwrap();
            let u = fast.liquid.matvec_proj_threads(&spec.up_proj, &x, 1).unwrap();
            for i in 0..g.len() {
                g[i] *= u[i];
            }
            let d = fast.liquid.matvec_proj_threads(&spec.down_proj, &g, 1).unwrap();
            dense_sum += d[0];
        }
    }
    let dense_dur = t_dense.elapsed();

    let t_sparse = Instant::now();
    let mut sparse_sum = 0.0f32;
    for _ in 0..iters {
        for l in 0..layers {
            let spec = &fast.liquid.layers[l];
            let mut g = fast.liquid.matvec_proj_sparse_rows(&spec.gate_proj, &x, &active).unwrap();
            let u = fast.liquid.matvec_proj_sparse_rows(&spec.up_proj, &x, &active).unwrap();
            for i in 0..g.len() {
                g[i] *= u[i];
            }
            let d = fast.liquid.matvec_proj_sparse_cols(&spec.down_proj, &g, &active).unwrap();
            sparse_sum += d[0];
        }
    }
    let sparse_dur = t_sparse.elapsed();

    assert!(dense_sum.is_finite() && sparse_sum.is_finite());
    eprintln!(
        "sparse_ffn_bench: dense={:?} sparse={:?} speedup={:.2}x",
        dense_dur,
        sparse_dur,
        dense_dur.as_secs_f64() / sparse_dur.as_secs_f64().max(1e-9)
    );
    assert!(
        sparse_dur < dense_dur,
        "expected sparse 20% FFN ({sparse_dur:?}) faster than dense 100% FFN ({dense_dur:?})"
    );
}

#[test]
fn shortlist_hits_on_high_margin_and_falls_back_on_ambiguous_tokens() {
    let tmp = TempDir::new("shortlist");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);
    let dense = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let mut kv_d = KvCache::new_for_config(&dense.config);
    let dense_logits = dense.forward_token(1, 0, &mut kv_d).unwrap();

    // Rank tokens from dense logits so we pick top1 + a distant token for high margin, and top1 + top2 for tight margin.
    let mut ranked: Vec<(usize, f32)> = dense_logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut wide_pair = vec![ranked[0].0 as u32, ranked[ranked.len() - 1].0 as u32];
    wide_pair.sort_unstable();
    let wide_margin = ranked[0].1 - ranked[ranked.len() - 1].1;
    assert!(wide_margin > 0.05, "fixture margin too narrow: {wide_margin}");

    // Hit case: threshold well below wide_margin.
    let idx_hit = Arc::new(NeuronIndex {
        num_layers: 2,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![(0..64).collect(), (0..64).collect()],
        shortlist_tokens: wide_pair.clone(),
    });
    let eng_hit = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(idx_hit), wide_margin * 0.5, None, usize::MAX, None).unwrap(),
        )
        .unwrap();
    let mut kv_h = KvCache::new_for_config(&eng_hit.config);
    let hit_logits = eng_hit.forward_token(1, 0, &mut kv_h).unwrap();
    assert_eq!(hit_logits[ranked[0].0].to_bits(), dense_logits[ranked[0].0].to_bits());
    assert!(hit_logits[ranked[1].0].is_infinite() && hit_logits[ranked[1].0].is_sign_negative());
    let mut m_hit = BTreeMap::new();
    eng_hit.neuron_fastpath_metrics(&mut m_hit);
    assert_eq!(m_hit.get("shortlist_hits"), Some(&JsonValue::Int(1)));
    assert_eq!(m_hit.get("shortlist_fallbacks"), Some(&JsonValue::Int(0)));

    // Fallback case: threshold higher than wide_margin forces full lm_head with exact parity.
    let idx_fb = Arc::new(NeuronIndex {
        num_layers: 2,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![(0..64).collect(), (0..64).collect()],
        shortlist_tokens: wide_pair,
    });
    let eng_fb = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(idx_fb), wide_margin + 10.0, None, usize::MAX, None).unwrap(),
        )
        .unwrap();
    let mut kv_fb = KvCache::new_for_config(&eng_fb.config);
    let fb_logits = eng_fb.forward_token(1, 0, &mut kv_fb).unwrap();
    assert_eq!(fb_logits, dense_logits);
    let mut m_fb = BTreeMap::new();
    eng_fb.neuron_fastpath_metrics(&mut m_fb);
    assert_eq!(m_fb.get("shortlist_hits"), Some(&JsonValue::Int(0)));
    assert_eq!(m_fb.get("shortlist_fallbacks"), Some(&JsonValue::Int(1)));
}

#[test]
fn early_exit_respects_threshold_and_min_layer_and_stays_kv_safe() {
    let tmp = TempDir::new("early-exit");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);

    // Min layer = 2 (last layer): cannot early-exit.
    let eng_late = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(None, 2.0, Some(0.001), 2, None).unwrap(),
        )
        .unwrap();
    let _ = eng_late.generate(&[1, 3], 4, 0.0, 0.95, 1).unwrap();
    let mut m_late = BTreeMap::new();
    eng_late.neuron_fastpath_metrics(&mut m_late);
    assert_eq!(m_late.get("early_exit_tokens"), Some(&JsonValue::Int(0)));

    // Unreachable huge threshold: runs all layers.
    let eng_high = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(None, 2.0, Some(1000.0), 0, None).unwrap(),
        )
        .unwrap();
    let _ = eng_high.generate(&[1, 3], 4, 0.0, 0.95, 1).unwrap();
    let mut m_high = BTreeMap::new();
    eng_high.neuron_fastpath_metrics(&mut m_high);
    assert_eq!(m_high.get("early_exit_tokens"), Some(&JsonValue::Int(0)));

    // Reachable threshold + min_layer=0 + compact shortlist: skips tail layers cleanly across multi-token decode.
    let ee_idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 3],
        shortlist_tokens: (0..16u32).collect(),
    });
    let eng_on = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(ee_idx), 0.0, Some(0.001), 0, None).unwrap(),
        )
        .unwrap();
    let out = eng_on.generate(&[1, 3, 4], 4, 0.0, 0.95, 1).unwrap();
    assert!(!out.is_empty());
    let mut m_on = BTreeMap::new();
    eng_on.neuron_fastpath_metrics(&mut m_on);
    let exits = match m_on.get("early_exit_tokens") {
        Some(JsonValue::Int(v)) => *v,
        other => panic!("unexpected early_exit_tokens: {other:?}"),
    };
    assert!(exits > 0, "expected early_exit_tokens > 0, got {exits}");
}

#[test]
fn fail_closed_augnidx1_loader_rejects_bad_inputs() {
    let tmp = TempDir::new("fail-closed");
    let valid = NeuronIndex {
        num_layers: 2,
        intermediate_size: 16,
        vocab_size: 32,
        layer_rows: vec![vec![0, 3, 7], vec![1, 5]],
        shortlist_tokens: vec![2, 9, 14],
    };
    let good_bytes = valid.to_bytes().unwrap();
    let good_path = tmp.path().join("good.nidx");
    fs::write(&good_path, &good_bytes).unwrap();
    assert_eq!(NeuronIndex::load_verified(&good_path, 2, 16, 32).unwrap(), valid);

    // Bad magic (with valid checksum).
    let mut bad_magic = good_bytes[..good_bytes.len() - 32].to_vec();
    bad_magic[0..8].copy_from_slice(b"BADMAGIC");
    let p_magic = tmp.path().join("magic.nidx");
    fs::write(&p_magic, with_footer(bad_magic)).unwrap();
    assert_eq!(NeuronIndex::load_verified(&p_magic, 2, 16, 32).unwrap_err().code, "nidx_bad_magic");

    // Bad version.
    let mut bad_ver = good_bytes[..good_bytes.len() - 32].to_vec();
    bad_ver[8..12].copy_from_slice(&9u32.to_le_bytes());
    let p_ver = tmp.path().join("ver.nidx");
    fs::write(&p_ver, with_footer(bad_ver)).unwrap();
    assert_eq!(NeuronIndex::load_verified(&p_ver, 2, 16, 32).unwrap_err().code, "nidx_bad_version");

    // Corrupted byte / bad footer checksum.
    let mut corrupt = good_bytes.clone();
    corrupt[10] ^= 0xff;
    let p_corrupt = tmp.path().join("corrupt.nidx");
    fs::write(&p_corrupt, corrupt).unwrap();
    assert_eq!(
        NeuronIndex::load_verified(&p_corrupt, 2, 16, 32).unwrap_err().code,
        "nidx_checksum_mismatch"
    );

    // Truncated.
    let p_trunc = tmp.path().join("trunc.nidx");
    fs::write(&p_trunc, &good_bytes[..12]).unwrap();
    assert_eq!(NeuronIndex::load_verified(&p_trunc, 2, 16, 32).unwrap_err().code, "nidx_truncated");

    // Dimension mismatch.
    assert_eq!(
        NeuronIndex::load_verified(&good_path, 3, 16, 32).unwrap_err().code,
        "nidx_dim_mismatch"
    );

    // Out-of-range row index.
    let mut oob_row = Vec::new();
    oob_row.extend_from_slice(AUGNIDX1_MAGIC);
    oob_row.extend_from_slice(&AUGNIDX1_VERSION.to_le_bytes());
    oob_row.extend_from_slice(&1u32.to_le_bytes());
    oob_row.extend_from_slice(&8u32.to_le_bytes());
    oob_row.extend_from_slice(&16u32.to_le_bytes());
    oob_row.extend_from_slice(&0u32.to_le_bytes());
    oob_row.extend_from_slice(&0u32.to_le_bytes());
    oob_row.extend_from_slice(&1u32.to_le_bytes());
    oob_row.extend_from_slice(&8u32.to_le_bytes()); // OOB == inter
    let p_oob = tmp.path().join("oob.nidx");
    fs::write(&p_oob, with_footer(oob_row)).unwrap();
    assert_eq!(NeuronIndex::load_verified(&p_oob, 1, 8, 16).unwrap_err().code, "nidx_row_oob");

    // Out-of-range shortlist token + flag mismatch.
    let mut oob_tok = Vec::new();
    oob_tok.extend_from_slice(AUGNIDX1_MAGIC);
    oob_tok.extend_from_slice(&AUGNIDX1_VERSION.to_le_bytes());
    oob_tok.extend_from_slice(&1u32.to_le_bytes());
    oob_tok.extend_from_slice(&8u32.to_le_bytes());
    oob_tok.extend_from_slice(&16u32.to_le_bytes());
    oob_tok.extend_from_slice(&AUGNIDX1_FLAG_HAS_SHORTLIST.to_le_bytes());
    oob_tok.extend_from_slice(&1u32.to_le_bytes());
    oob_tok.extend_from_slice(&0u32.to_le_bytes());
    oob_tok.extend_from_slice(&16u32.to_le_bytes()); // OOB == vocab
    let p_tok = tmp.path().join("tok_oob.nidx");
    fs::write(&p_tok, with_footer(oob_tok)).unwrap();
    assert_eq!(NeuronIndex::load_verified(&p_tok, 1, 8, 16).unwrap_err().code, "nidx_token_oob");

    // Trailing bytes.
    let mut trailing = good_bytes[..good_bytes.len() - 32].to_vec();
    trailing.extend_from_slice(&[1, 2, 3, 4]);
    let p_trail = tmp.path().join("trail.nidx");
    fs::write(&p_trail, with_footer(trailing)).unwrap();
    assert_eq!(
        NeuronIndex::load_verified(&p_trail, 2, 16, 32).unwrap_err().code,
        "nidx_trailing_bytes"
    );

    // Symlink refused.
    let p_link = tmp.path().join("link.nidx");
    symlink(&good_path, &p_link).unwrap();
    assert_eq!(
        NeuronIndex::load_verified(&p_link, 2, 16, 32).unwrap_err().code,
        "symlink_or_nonregular_refused"
    );

    // Hardlink refused.
    let p_hard = tmp.path().join("hard.nidx");
    fs::hard_link(&good_path, &p_hard).unwrap();
    assert_eq!(
        NeuronIndex::load_verified(&p_hard, 2, 16, 32).unwrap_err().code,
        "hardlink_refused"
    );

    // Oversized file (> 64 MiB) refused.
    let p_big = tmp.path().join("big.nidx");
    let big_f = fs::File::create(&p_big).unwrap();
    big_f.set_len((AUGNIDX1_MAX_BYTES + 1) as u64).unwrap();
    assert_eq!(NeuronIndex::load_verified(&p_big, 2, 16, 32).unwrap_err().code, "nidx_too_large");
}

#[test]
fn profiler_deterministic_atomic_export_roundtrips_into_loader() {
    let tmp = TempDir::new("profiler");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);

    let out_a = tmp.path().join("prof_a.nidx");
    let out_b = tmp.path().join("prof_b.nidx");

    for out_path in [&out_a, &out_b] {
        let prof = Arc::new(Mutex::new(NeuronProfiler::new(2, 64, 32)));
        let eng = Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_neuron_fastpath(
                NeuronFastpathState::new(None, 2.0, None, usize::MAX, Some(prof)).unwrap(),
            )
            .unwrap();
        let _ = eng.generate(&[1, 3, 4], 4, 0.0, 0.95, 1).unwrap();
        eng.export_neuron_profile(out_path, 16, 8).unwrap();
    }

    let bytes_a = fs::read(&out_a).unwrap();
    let bytes_b = fs::read(&out_b).unwrap();
    assert_eq!(bytes_a, bytes_b, "profiler export must be deterministic");
    assert_eq!(fs::symlink_metadata(&out_a).unwrap().permissions().mode() & 0o777, 0o600);
    // No leftover temp files.
    let tmps: Vec<_> = fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(tmps.is_empty(), "leftover temp files: {tmps:?}");

    let reloaded = Arc::new(NeuronIndex::load_verified(&out_a, 2, 64, 32).unwrap());
    assert_eq!(reloaded.layer_rows[0].len(), 16);
    assert_eq!(reloaded.layer_rows[1].len(), 16);
    assert_eq!(reloaded.shortlist_tokens.len(), 8);

    // Reloaded index runs sparse inference cleanly.
    let eng2 = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(reloaded), 2.0, None, usize::MAX, None).unwrap(),
        )
        .unwrap();
    let mut kv = KvCache::new_for_config(&eng2.config);
    let _ = eng2.forward_token(1, 0, &mut kv).unwrap();
    let mut m = BTreeMap::new();
    eng2.neuron_fastpath_metrics(&mut m);
    assert_eq!(m.get("neuron_index_loaded"), Some(&JsonValue::Bool(true)));
    assert_eq!(m.get("sparse_ffn_rows_skipped"), Some(&JsonValue::Int(96)));
}

#[test]
fn health_endpoint_exposes_additive_counters_backwards_compatibly() {
    let tmp = TempDir::new("health");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);
    let tok = Tokenizer::from_file(&hf.join("tokenizer.json"), Some(1), vec![2]).unwrap();
    let seq = AtomicU64::new(1);

    // Default OFF: all existing fields intact + new fields false/0.
    let eng_off = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let (st, body, _) = handle_http_request(&eng_off, &tok, "GET", "/health", b"", None, &seq);
    assert_eq!(st, 200);
    let parsed = strict_json_parse(&body).unwrap();
    let JsonValue::Obj(obj) = parsed else { panic!("expected obj") };
    assert_eq!(obj.get("ok"), Some(&JsonValue::Bool(true)));
    assert_eq!(obj.get("ready"), Some(&JsonValue::Bool(true)));
    assert_eq!(obj.get("status"), Some(&JsonValue::Str("ok".to_string())));
    assert_eq!(obj.get("neuron_index_loaded"), Some(&JsonValue::Bool(false)));
    assert_eq!(obj.get("sparse_ffn_rows_skipped"), Some(&JsonValue::Int(0)));
    assert_eq!(obj.get("shortlist_hits"), Some(&JsonValue::Int(0)));
    assert_eq!(obj.get("shortlist_fallbacks"), Some(&JsonValue::Int(0)));
    assert_eq!(obj.get("early_exit_tokens"), Some(&JsonValue::Int(0)));

    // Enabled: counters update accurately.
    let idx = Arc::new(NeuronIndex {
        num_layers: 2,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![(0..16).collect(), (0..16).collect()],
        shortlist_tokens: vec![0, 1, 2, 3],
    });
    let eng_on = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(idx), 0.0, Some(0.001), 0, None).unwrap(),
        )
        .unwrap();
    let mut kv = KvCache::new_for_config(&eng_on.config);
    let _ = eng_on.forward_token(1, 0, &mut kv).unwrap();
    let (st2, body2, _) = handle_http_request(&eng_on, &tok, "GET", "/health", b"", None, &seq);
    assert_eq!(st2, 200);
    let JsonValue::Obj(obj2) = strict_json_parse(&body2).unwrap() else { panic!("expected obj") };
    assert_eq!(obj2.get("neuron_index_loaded"), Some(&JsonValue::Bool(true)));
    assert_eq!(obj2.get("sparse_ffn_rows_skipped"), Some(&JsonValue::Int(48)));
    assert_eq!(obj2.get("shortlist_hits"), Some(&JsonValue::Int(1)));
    assert_eq!(obj2.get("early_exit_tokens"), Some(&JsonValue::Int(1)));
}

#[test]
fn cli_rejects_bad_neuron_index_fail_closed() {
    let tmp = TempDir::new("cli-bad-nidx");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);
    let bad = tmp.path().join("bad.nidx");
    fs::write(&bad, b"NOT_AN_INDEX_FILE_AT_ALL_1234567890").unwrap();
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let out = Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .args([
            "--hf-dir",
            hf.to_str().unwrap(),
            "--liquid-bundle",
            lb.to_str().unwrap(),
            "--prompt",
            "hello",
            "--neuron-index",
            bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "expected non-zero exit for bad index");
    assert_eq!(out.status.code(), Some(65));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("nidx_truncated") || stderr.contains("nidx_"), "stderr={stderr}");
}

#[test]
fn nfp03_nonfinite_shortlist_and_early_exit_rejected() {
    use augur_gemma4_infer::neuron_fastpath::{top1_top2_margin, top1_top2_margin_allowing_masked};
    assert_eq!(top1_top2_margin(&[5.0, 1.0, f32::NAN]), None);
    assert_eq!(top1_top2_margin(&[5.0, 1.0, f32::INFINITY]), None);
    assert_eq!(top1_top2_margin(&[5.0, 1.0, f32::NEG_INFINITY]), None);
    assert_eq!(top1_top2_margin(&[f32::MAX, -f32::MAX]), None);
    assert!(top1_top2_margin(&[5.0, 1.0, 0.5]).is_some());

    assert_eq!(top1_top2_margin_allowing_masked(&[5.0, 1.0, f32::NEG_INFINITY]), Some(4.0));
    assert_eq!(top1_top2_margin_allowing_masked(&[5.0, f32::NEG_INFINITY, f32::NAN]), None);
    assert_eq!(top1_top2_margin_allowing_masked(&[5.0, 1.0, f32::INFINITY]), None);
    assert_eq!(top1_top2_margin_allowing_masked(&[5.0, f32::NEG_INFINITY]), None);

    // BF16 fixture with one NaN row inside the shortlist: must fall back and error.
    let tmp = TempDir::new("nfp03-nan");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let wt = hf.join("model.safetensors");
    let mut raw = fs::read(&wt).unwrap();
    let header = usize::from_le_bytes(raw[..8].try_into().unwrap());
    let off = 8 + header + 31 * 32 * 2;
    raw[off..off + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    fs::write(&wt, &raw).unwrap();

    let idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![Vec::new(); 3],
        shortlist_tokens: vec![1, 3, 31],
    });
    let eng = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(NeuronFastpathState::new(Some(idx), 0.0, None, 0, None).unwrap())
        .unwrap();
    let err = eng
        .forward_token(1, 0, &mut KvCache::new_for_config(&eng.config))
        .unwrap_err();
    assert_eq!(err.code, "non_finite_logits");
    let tok = Tokenizer::from_file(&hf.join("tokenizer.json"), Some(1), vec![2]).unwrap();
    let (st, body, _) = handle_http_request(&eng, &tok, "GET", "/health", b"", None, &AtomicU64::new(1));
    assert_eq!(st, 200);
    let JsonValue::Obj(obj) = strict_json_parse(&body).unwrap() else { panic!("expected obj") };
    assert_eq!(obj.get("shortlist_hits"), Some(&JsonValue::Int(0)));
    assert_eq!(obj.get("shortlist_fallbacks"), Some(&JsonValue::Int(1)));
}

#[test]
fn nfp04_packed_profile_and_cli_index_roundtrip() {
    let tmp = TempDir::new("nfp04-packed");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let out = tmp.path().join("observed.nidx");
    let cache = tmp.path().join("cache");
    let run = |flags: &[&str], env_index: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"));
        cmd.env("AUG_READONLY_GATE", "0")
            .env_remove("AUGUR_E4B_NEURON_INDEX");
        if env_index {
            cmd.env("AUGUR_E4B_NEURON_INDEX", &out);
        }
        let result = cmd
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--liquid-bundle")
            .arg(&lb)
            .args([
                "--prompt",
                "hello",
                "--threads",
                "1",
                "--max-tokens",
                "3",
                "--json",
            ])
            .args(flags)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let JsonValue::Obj(obj) =
            strict_json_parse(std::str::from_utf8(&result.stdout).unwrap()).unwrap()
        else {
            panic!()
        };
        obj
    };
    let path = cache.to_str().unwrap();
    let file = out.to_str().unwrap();
    let dense = run(&["--q4-full"], false);
    assert!(!dense.contains_key("shortlist_hits"));
    assert_eq!(
        dense,
        run(&["--q4-full", "--dense-quant-cache", path], false)
    );
    let prof = run(
        &[
            "--q4-full",
            "--dense-quant-cache",
            path,
            "--early-exit-margin",
            "0.000001",
            "--profile-neurons-out",
            file,
            "--profile-top-k",
            "8",
            "--profile-shortlist-k",
            "4",
        ],
        false,
    );
    assert_eq!(prof["early_exit_tokens"], JsonValue::Int(0));
    assert_eq!(prof["generated_tokens"], dense["generated_tokens"]);
    assert_eq!(
        fs::metadata(&out).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let idx = NeuronIndex::load_verified(&out, 3, 64, 32).unwrap();
    assert!(idx.layer_rows.iter().all(|v| v.len() == 8));
    assert!(idx.layer_rows.iter().any(|v| v[7] > 7));
    assert_eq!(idx.shortlist_tokens.len(), 4);
    let by_env = run(
        &[
            "--q4-full",
            "--dense-quant-cache",
            path,
            "--shortlist-margin",
            "0",
        ],
        true,
    );
    assert_eq!(
        by_env,
        run(
            &[
                "--q4-full",
                "--dense-quant-cache",
                path,
                "--neuron-index",
                file,
                "--shortlist-margin",
                "0"
            ],
            false
        )
    );
    assert!(matches!(by_env["shortlist_hits"], JsonValue::Int(n) if n > 0));
    let other = tmp.path().join("wide");
    for flags in [
        vec!["--quantized"],
        vec!["--dense-quant-cache", other.to_str().unwrap()],
    ] {
        assert!(matches!(run(&flags, true)["sparse_ffn_rows_skipped"], JsonValue::Int(n) if n > 0));
    }
}

#[test]
fn packed_full_empty_masks_and_fallback_are_bit_exact() {
    let tmp = TempDir::new("q4-parity");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let engine = || {
        Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_turbo_mode(None, true, false, 1 << 24, false, 0)
            .unwrap()
    };
    let logits = |e: &Gemma4Engine| {
        let mut kv = KvCache::new_for_config(&e.config);
        (0..5)
            .map(|i| {
                e.forward_token(i as u32 + 1, i, &mut kv)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let reference = logits(&engine());
    for rows in [vec![], (0..64).collect()] {
        for ids in [vec![], vec![0, 7, 23, 31]] {
            let idx = NeuronIndex {
                num_layers: 3,
                intermediate_size: 64,
                vocab_size: 32,
                layer_rows: vec![rows.clone(); 3],
                shortlist_tokens: ids.clone(),
            };
            let e = engine()
                .with_neuron_fastpath(
                    NeuronFastpathState::new(Some(Arc::new(idx)), f32::MAX, None, 0, None).unwrap(),
                )
                .unwrap();
            assert_eq!(logits(&e), reference);
            let mut stats = BTreeMap::new();
            e.neuron_fastpath_metrics(&mut stats);
            assert_eq!(stats["shortlist_hits"], JsonValue::Int(0));
            assert_eq!(
                stats["shortlist_fallbacks"],
                JsonValue::Int(if ids.is_empty() { 0 } else { 5 })
            );
            assert_eq!(stats["sparse_ffn_rows_skipped"], JsonValue::Int(0));
        }
    }
}

#[test]
fn packed_early_exit_never_caches_partial_continuations() {
    let tmp = TempDir::new("q4-prefix");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let ee_idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 3],
        shortlist_tokens: (0..16u32).collect(),
    });
    let e = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_turbo_mode(None, true, false, 1 << 24, false, 4)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(ee_idx), 0., Some(0.000001), 0, None).unwrap(),
        )
        .unwrap();
    let prompt = [1, 3, 4, 5, 6];
    let run = || {
        e.generate_streaming(&prompt, 5, 0., 1., 1, |_| true)
            .unwrap()
    };
    let (tokens, hits) = run();
    assert_eq!(hits, 0);
    assert!(tokens.len() > 1);
    assert_eq!(e.prefix_kv_cache_tokens(), prompt.len() - 1);
    assert_eq!(run(), (tokens, prompt.len() - 1));
    let mut stats = BTreeMap::new();
    e.neuron_fastpath_metrics(&mut stats);
    assert!(matches!(stats["early_exit_tokens"], JsonValue::Int(n) if n >= 2));
}

#[test]
fn nfp05_save_atomic_refuses_unopenable_parent_dir() {
    let tmp = TempDir::new("nfp05-dir");
    let sub = tmp.path().join("restricted");
    fs::create_dir(&sub).unwrap();
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o300)).unwrap();
    let target = sub.join("out.nidx");
    let idx = NeuronIndex {
        num_layers: 1,
        intermediate_size: 4,
        vocab_size: 4,
        layer_rows: vec![vec![0]],
        shortlist_tokens: vec![0, 1],
    };
    let res = idx.save_atomic(&target);
    let _ = fs::set_permissions(&sub, fs::Permissions::from_mode(0o700));
    let err = res.unwrap_err();
    assert_eq!(err.code, "nidx_dir_open_failed");
    assert!(!target.exists(), "file must not be published when parent open fails");
}

#[test]
fn nfp06_standalone_invalid_margins_and_env_refused() {
    let tmp = TempDir::new("nfp06-cli");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let base = [
        "--hf-dir",
        hf.to_str().unwrap(),
        "--liquid-bundle",
        lb.to_str().unwrap(),
        "--prompt",
        "hello",
        "--max-tokens",
        "1",
    ];
    for extra in [
        vec!["--shortlist-margin", "NaN"],
        vec!["--shortlist-margin", "-1"],
        vec!["--early-exit-min-layer", "99"],
    ] {
        let out = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env_remove("AUGUR_E4B_NEURON_INDEX")
            .env_remove("AUGUR_E4B_SHORTLIST_MARGIN")
            .env_remove("AUGUR_E4B_EARLY_EXIT_MARGIN")
            .env_remove("AUGUR_E4B_EARLY_EXIT_MIN_LAYER")
            .env_remove("AUGUR_E4B_PROFILE_NEURONS_OUT")
            .args(base)
            .args(extra)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "stderr={}", String::from_utf8_lossy(&out.stderr));
    }

    let env_bad = Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_E4B_SHORTLIST_MARGIN", "NaN")
        .env_remove("AUGUR_E4B_NEURON_INDEX")
        .args(base)
        .output()
        .unwrap();
    assert_eq!(env_bad.status.code(), Some(2));

    let cli_override = Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .env("AUGUR_E4B_SHORTLIST_MARGIN", "NaN")
        .env_remove("AUGUR_E4B_NEURON_INDEX")
        .args(base)
        .args(["--shortlist-margin", "0"])
        .output()
        .unwrap();
    assert_eq!(cli_override.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&cli_override.stderr));
}

#[test]
fn nfp07_default_oneshot_json_omits_extra_fastpath_fields() {
    let tmp = TempDir::new("nfp07-json");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 2, 32);
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let out = Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .env_remove("AUGUR_E4B_NEURON_INDEX")
        .env_remove("AUGUR_E4B_SHORTLIST_MARGIN")
        .env_remove("AUGUR_E4B_EARLY_EXIT_MARGIN")
        .env_remove("AUGUR_E4B_EARLY_EXIT_MIN_LAYER")
        .env_remove("AUGUR_E4B_PROFILE_NEURONS_OUT")
        .args([
            "--hf-dir",
            hf.to_str().unwrap(),
            "--liquid-bundle",
            lb.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let JsonValue::Obj(obj) = strict_json_parse(&String::from_utf8_lossy(&out.stdout)).unwrap() else {
        panic!("expected json object");
    };
    for key in [
        "neuron_index_loaded",
        "sparse_ffn_rows_skipped",
        "shortlist_hits",
        "shortlist_fallbacks",
        "early_exit_tokens",
    ] {
        assert!(!obj.contains_key(key), "unconfigured --json must omit {key}");
    }

    let idx_path = tmp.path().join("idx.nidx");
    NeuronIndex {
        num_layers: 2,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![0, 1]; 2],
        shortlist_tokens: vec![0, 1, 2],
    }
    .save_atomic(&idx_path)
    .unwrap();
    let out_on = Command::new(bin)
        .env("AUG_READONLY_GATE", "0")
        .args([
            "--hf-dir",
            hf.to_str().unwrap(),
            "--liquid-bundle",
            lb.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--json",
            "--neuron-index",
            idx_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out_on.status.code(), Some(0));
    let JsonValue::Obj(obj_on) = strict_json_parse(&String::from_utf8_lossy(&out_on.stdout)).unwrap() else {
        panic!("expected json object");
    };
    for key in [
        "neuron_index_loaded",
        "sparse_ffn_rows_skipped",
        "shortlist_hits",
        "shortlist_fallbacks",
        "early_exit_tokens",
    ] {
        assert!(obj_on.contains_key(key), "active --json must include {key}");
    }
}

#[test]
fn nfp_r2_01_softcap_does_not_mask_nonfinite_raw_logits() {
    let tmp = TempDir::new("nfp-r2-01-softcap");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let wt = hf.join("model.safetensors");
    let original = fs::read(&wt).unwrap();
    let header = usize::from_le_bytes(original[..8].try_into().unwrap());
    let off = 8 + header + 31 * 32 * 2;
    let tok = Tokenizer::from_file(&hf.join("tokenizer.json"), Some(1), vec![2]).unwrap();

    // Test +inf (0x7f80), -inf (0xff80), and finite BF16 overflow (0x7f7f in col 4) under default cap=30.
    for word in [0x7f80u16, 0xff80u16, 0x7f7fu16] {
        let mut raw = original.clone();
        if word == 0x7f7f {
            raw[off..off + 64].fill(0);
            raw[off + 8..off + 10].copy_from_slice(&word.to_le_bytes());
        } else {
            raw[off..off + 2].copy_from_slice(&word.to_le_bytes());
        }
        fs::write(&wt, &raw).unwrap();

        for short in [true, false] {
            let idx = Arc::new(NeuronIndex {
                num_layers: 3,
                intermediate_size: 64,
                vocab_size: 32,
                layer_rows: vec![Vec::new(); 3],
                shortlist_tokens: if short { vec![1, 3, 31] } else { Vec::new() },
            });
            // Non-finite weights are rejected during packing. A finite BF16
            // maximum still overflows the packed dot product before softcap.
            for packed in [false, true] {
                let engine = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
                let engine = if packed {
                    let result = engine.with_turbo_mode(None, true, false, 1 << 24, false, 0);
                    if word != 0x7f7f {
                        assert!(result.is_err());
                        continue;
                    }
                    result.unwrap()
                } else {
                    engine
                };
                let eng = engine
                    .with_neuron_fastpath(
                        NeuronFastpathState::new(Some(idx.clone()), 0.0, Some(0.000001), 0, None)
                            .unwrap(),
                    )
                    .unwrap();
                assert_eq!(eng.config.final_logit_softcapping, Some(30.0));
                let err = eng
                    .forward_token(1, 0, &mut KvCache::new_for_config(&eng.config))
                    .unwrap_err();
                assert_eq!(
                    err.code, "non_finite_logits",
                    "word={word:#x} short={short}"
                );
                let (st, body, _) = handle_http_request(
                    &eng,
                    &tok,
                    "GET",
                    "/health",
                    b"",
                    None,
                    &AtomicU64::new(1),
                );
                assert_eq!(st, 200);
                let JsonValue::Obj(obj) = strict_json_parse(&body).unwrap() else {
                    panic!("expected obj")
                };
                assert_eq!(obj.get("shortlist_hits"), Some(&JsonValue::Int(0)));
                assert_eq!(
                    obj.get("shortlist_fallbacks"),
                    Some(&JsonValue::Int(if short { 1 } else { 0 }))
                );
                assert_eq!(obj.get("early_exit_tokens"), Some(&JsonValue::Int(0)));
            }
        }
    }
    fs::write(&wt, &original).unwrap();
}

#[test]
fn nfp_r2_02_both_builder_orders_support_packed_fastpath() {
    let tmp = TempDir::new("nfp-r2-02-builder");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let limit = augur_gemma4_infer::model::packed::LIMIT;
    for q4 in [false, true] {
        let idx = Arc::new(NeuronIndex {
            num_layers: 3,
            intermediate_size: 64,
            vocab_size: 32,
            layer_rows: vec![vec![1, 3]; 3],
            shortlist_tokens: vec![1, 3],
        });
        let prof = Arc::new(Mutex::new(NeuronProfiler::new(3, 64, 32)));
        let mk = || {
            NeuronFastpathState::new(Some(idx.clone()), 0.0, None, 0, Some(prof.clone())).unwrap()
        };

        let load = || Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
        let a = load()
            .with_turbo_mode(None, q4, false, limit, false, 0)
            .unwrap()
            .with_neuron_fastpath(mk())
            .unwrap();
        let b = load()
            .with_neuron_fastpath(mk())
            .unwrap()
            .with_turbo_mode(None, q4, false, limit, false, 0)
            .unwrap();
        let run = |engine: &Gemma4Engine| {
            let y = engine
                .forward_token(1, 0, &mut KvCache::new_for_config(&engine.config))
                .unwrap();
            assert_eq!(y.iter().filter(|x| x.is_finite()).count(), 2);
            assert!(y[1].is_finite() && y[3].is_finite());
            let mut stats = BTreeMap::new();
            engine.neuron_fastpath_metrics(&mut stats);
            assert_eq!(stats["shortlist_hits"], JsonValue::Int(1));
            assert_eq!(stats["sparse_ffn_rows_skipped"], JsonValue::Int(186));
            y
        };
        assert_eq!(run(&a), run(&b));
    }
}

#[test]
fn nfp_r2_03_cli_overrides_malformed_env_defaults() {
    let tmp = TempDir::new("nfp-r2-03-env");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let base = [
        "--hf-dir",
        hf.to_str().unwrap(),
        "--liquid-bundle",
        lb.to_str().unwrap(),
        "--prompt",
        "hello",
        "--max-tokens",
        "1",
    ];
    for (var, flag, bad, good) in [
        ("AUGUR_E4B_SHORTLIST_MARGIN", "--shortlist-margin", "invalid", "0"),
        ("AUGUR_E4B_EARLY_EXIT_MARGIN", "--early-exit-margin", "invalid", "0.001"),
        ("AUGUR_E4B_EARLY_EXIT_MIN_LAYER", "--early-exit-min-layer", "invalid", "2"),
    ] {
        let alone = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env(var, bad)
            .args(base)
            .output()
            .unwrap();
        assert_eq!(alone.status.code(), Some(2), "var={var}");

        let overridden = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env(var, bad)
            .args(base)
            .args([flag, good])
            .output()
            .unwrap();
        assert_eq!(
            overridden.status.code(),
            Some(0),
            "var={var} flag={flag} stderr={}",
            String::from_utf8_lossy(&overridden.stderr)
        );
    }
}


#[cfg(unix)]
#[test]
fn nfp_r3_01_rejects_non_utf8_env_and_cli_numeric_inputs() {
    use std::ffi::OsStr;
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    let tmp = TempDir::new("nfp-r3-01-utf8");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let non_utf8 = OsStr::from_bytes(b"\xff");
    let base = [
        "--hf-dir",
        hf.to_str().unwrap(),
        "--liquid-bundle",
        lb.to_str().unwrap(),
        "--threads",
        "1",
        "--prompt",
        "hello",
        "--max-tokens",
        "1",
    ];

    let pick_addr = || {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        drop(l);
        addr
    };

    for (var, flag, good) in [
        ("AUGUR_E4B_SHORTLIST_MARGIN", "--shortlist-margin", "0"),
        ("AUGUR_E4B_EARLY_EXIT_MARGIN", "--early-exit-margin", "0.001"),
        ("AUGUR_E4B_EARLY_EXIT_MIN_LAYER", "--early-exit-min-layer", "2"),
    ] {
        // Effective non-UTF-8 env var must fail closed with usage exit code 2.
        let env_bad = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env(var, non_utf8)
            .args(base)
            .output()
            .unwrap();
        assert_eq!(env_bad.status.code(), Some(2), "one-shot effective non-UTF-8 {var}");

        // Valid CLI flag still overrides non-UTF-8 env var.
        let env_override = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env(var, non_utf8)
            .args(base)
            .args([flag, good])
            .output()
            .unwrap();
        assert_eq!(env_override.status.code(), Some(0), "one-shot override non-UTF-8 {var}");

        // Non-UTF-8 CLI numeric value must exit 2 cleanly instead of panicking with 101.
        let cli_bad = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .args(base)
            .arg(flag)
            .arg(non_utf8)
            .output()
            .unwrap();
        assert_eq!(cli_bad.status.code(), Some(2), "one-shot cli non-UTF-8 {flag}");
        assert!(!String::from_utf8_lossy(&cli_bad.stderr).contains("panicked"));

        // Serve mode checks: non-UTF-8 env (rc=2), non-UTF-8 CLI (rc=2), and valid override listening.
        let bind_env = pick_addr().to_string();
        let srv_env_bad = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env(var, non_utf8)
            .args(["serve", "--http-bind", &bind_env, "--hf-dir", hf.to_str().unwrap(), "--liquid-bundle", lb.to_str().unwrap(), "--threads", "1"])
            .output()
            .unwrap();
        assert_eq!(srv_env_bad.status.code(), Some(2), "serve effective non-UTF-8 {var}");

        let bind_cli = pick_addr().to_string();
        let srv_cli_bad = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .args(["serve", "--http-bind", &bind_cli, "--hf-dir", hf.to_str().unwrap(), "--liquid-bundle", lb.to_str().unwrap(), "--threads", "1"])
            .arg(flag)
            .arg(non_utf8)
            .output()
            .unwrap();
        assert_eq!(srv_cli_bad.status.code(), Some(2), "serve cli non-UTF-8 {flag}");
        assert!(!String::from_utf8_lossy(&srv_cli_bad.stderr).contains("panicked"));

        let addr_ok = pick_addr();
        let bind_ok = addr_ok.to_string();
        let mut child = Command::new(bin)
            .env("AUG_READONLY_GATE", "0")
            .env(var, non_utf8)
            .args(["serve", "--http-bind", &bind_ok, "--hf-dir", hf.to_str().unwrap(), "--liquid-bundle", lb.to_str().unwrap(), "--threads", "1", flag, good])
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut connected = false;
        while Instant::now() < deadline {
            if let Some(st) = child.try_wait().unwrap() {
                panic!("serve exited prematurely on override {var}: {st}");
            }
            if TcpStream::connect(addr_ok).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = child.kill();
        let _ = child.wait();
        assert!(connected, "serve did not listen when overriding non-UTF-8 {var}");
    }
}

#[test]
fn s2_01_shortlist_requires_exact_vocab_even_on_early_exit() {
    for rows in [32, 31, 33] {
        let tmp = TempDir::new("head");
        let (hf, lb) = fixture_with_layout(tmp.path(), 32, 64, 3, 32, false, Some(rows));
        let index = Arc::new(NeuronIndex {
            num_layers: 3,
            intermediate_size: 64,
            vocab_size: 32,
            layer_rows: vec![vec![]; 3],
            shortlist_tokens: vec![3, 7, 9, 16],
        });
        for early in [None, Some(0.001)] {
            let state = NeuronFastpathState::new(Some(index.clone()), 0.0, early, 0, None).unwrap();
            let engine = Gemma4Engine::load_with_threads(&hf, &lb, 1)
                .unwrap()
                .with_neuron_fastpath(state)
                .unwrap();
            let result = engine.forward_token(1, 0, &mut KvCache::new_for_config(&engine.config));
            let mut metrics = BTreeMap::new();
            engine.neuron_fastpath_metrics(&mut metrics);
            if rows == 32 {
                assert_eq!(result.unwrap().len(), 32);
                assert_eq!(metrics["shortlist_hits"], JsonValue::Int(1));
                assert_eq!(
                    metrics["early_exit_tokens"],
                    JsonValue::Int(i64::from(early.is_some()))
                );
            } else {
                assert_eq!(result.unwrap_err().code, "matvec_rows_mismatch");
                assert_eq!(metrics["shortlist_hits"], JsonValue::Int(0));
            }
        }
    }
}

#[test]
fn s2_02_attach_and_replace_discard_prefix_kv() {
    let tmp = TempDir::new("cache");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let load = || Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let enable = |engine: Gemma4Engine, last| {
        let index = NeuronIndex {
            num_layers: 3,
            intermediate_size: 64,
            vocab_size: 32,
            layer_rows: vec![vec![0, 7, 13, 28, last]; 3],
            shortlist_tokens: vec![],
        };
        let state = NeuronFastpathState::new(Some(Arc::new(index)), 2.0, None, 0, None).unwrap();
        engine.with_neuron_fastpath(state).unwrap()
    };
    let run = |e: &Gemma4Engine| {
        e.generate_streaming(&[1, 4, 11, 15, 7, 22, 23, 3], 5, 0.0, 1.0, 1, |_| true)
            .unwrap()
    };
    let mut engine = load();
    assert_eq!(run(&engine).1, 0);
    for last in [47, 63] {
        assert!(run(&engine).1 > 0);
        engine = enable(engine, last);
        let cold = run(&enable(load(), last));
        assert_eq!(cold.1, 0);
        assert_eq!(run(&engine), cold);
    }
}

#[test]
fn s2_03_shared_kv_profiles_and_scores_actual_widths() {
    let tmp = TempDir::new("wide");
    let (hf, lb) = fixture_with_layout(tmp.path(), 32, 64, 3, 32, true, None);
    let load = || Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let prof = Arc::new(Mutex::new(NeuronProfiler::new(3, 64, 32)));
    let attach = |idx: Option<NeuronIndex>| {
        load().with_neuron_fastpath(
            NeuronFastpathState::new(idx.map(Arc::new), 2.0, None, 0, Some(prof.clone())).unwrap(),
        )
    };
    let forward = |e: &Gemma4Engine| {
        e.forward_token(1, 0, &mut KvCache::new_for_config(&e.config))
            .unwrap()
    };
    let engine = attach(None).unwrap();
    assert_eq!(forward(&engine), forward(&load()));
    assert_eq!(prof.lock().unwrap().ffn_samples, [1, 1, 1]);
    let path = tmp.path().join("wide.idx");
    engine.export_neuron_profile(&path, 5, 0).unwrap();
    let mut index = NeuronIndex::load_verified(&path, 3, 128, 32).unwrap();
    assert_eq!(
        index.layer_rows.iter().map(Vec::len).collect::<Vec<_>>(),
        [5, 5, 5]
    );
    index.layer_rows[2] = vec![0, 64, 90, 120, 127];
    index.save_atomic(&path).unwrap();
    let sparse = attach(Some(NeuronIndex::load_verified(&path, 3, 128, 32).unwrap())).unwrap();
    forward(&sparse);
    assert_eq!(prof.lock().unwrap().ffn_samples, [2, 2, 2]);
    let mut metrics = BTreeMap::new();
    sparse.neuron_fastpath_metrics(&mut metrics);
    assert_eq!(metrics["sparse_ffn_rows_skipped"], JsonValue::Int(241));
    let full = prof.lock().unwrap().export_index(128, 0);
    assert_eq!(
        full.layer_rows.iter().map(Vec::len).collect::<Vec<_>>(),
        [64, 64, 128]
    );
    let dense = attach(Some(full)).unwrap();
    assert_eq!(forward(&dense), forward(&load()));
    index.layer_rows[0] = vec![64];
    assert_eq!(
        attach(Some(index.clone())).err().unwrap().code,
        "nidx_row_oob"
    );
    index.layer_rows[0].clear();
    index.layer_rows[2] = vec![128];
    assert_eq!(attach(Some(index)).err().unwrap().code, "nidx_row_oob");
}

#[test]
fn s2_04_http_profiling_requires_socket_before_loading_model() {
    let tmp = TempDir::new("http");
    let path = tmp.path().join("out.idx");
    for from_env in [false, true] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"));
        cmd.env("AUG_READONLY_GATE", "0")
            .args(["serve", "--http-bind", "127.0.0.1:8080", "--hf-dir"])
            .arg(tmp.path())
            .arg("--liquid-bundle")
            .arg(tmp.path());
        if from_env {
            cmd.env("AUGUR_E4B_PROFILE_NEURONS_OUT", &path);
        } else {
            cmd.arg("--profile-neurons-out").arg(&path);
        }
        let out = cmd.output().unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&out.stderr).contains("requires --socket"));
        assert!(!path.exists());
    }
}

#[test]
fn s2_03_wide_cli_roundtrip_and_legacy_index_bounds() {
    let tmp = TempDir::new("wide-cli");
    let (hf, lb) = fixture_with_layout(tmp.path(), 32, 64, 3, 32, true, None);
    let engine = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let path = tmp.path().join("cli.idx");
    let run = |flag: &str| {
        Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"))
            .env("AUG_READONLY_GATE", "0")
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--liquid-bundle")
            .arg(&lb)
            .args([
                "--threads",
                "1",
                "--prompt",
                "tok3",
                "--max-tokens",
                "1",
                "--profile-top-k",
                "80",
                flag,
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    assert!(run("--profile-neurons-out").status.success());
    let mut idx = NeuronIndex::load_for_config(&path, &engine.config).unwrap();
    assert_eq!(
        idx.layer_rows.iter().map(Vec::len).collect::<Vec<_>>(),
        [64, 64, 80]
    );
    assert!(run("--neuron-index").status.success());
    idx.layer_rows[0] = vec![64];
    idx.save_atomic(&path).unwrap();
    let out = run("--neuron-index");
    assert_eq!(out.status.code(), Some(65));
    assert!(String::from_utf8_lossy(&out.stderr).contains("nidx_row_oob"));
    idx.intermediate_size = 64;
    idx.layer_rows = vec![vec![0, 7, 13, 28, 47]; 3];
    idx.save_atomic(&path).unwrap();
    assert_eq!(
        NeuronIndex::load_for_config(&path, &engine.config).unwrap(),
        idx
    );
    assert!(run("--neuron-index").status.success());
}

#[test]
fn q4nc_r3_exact_shortlist_parity() {
    let tmp = TempDir::new("q4nc-r3-exact");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let tok = Tokenizer::from_file(&hf.join("tokenizer.json"), Some(1), vec![2]).unwrap();
    let input = tok.encode("hello", true);
    let limit = augur_gemma4_infer::model::packed::LIMIT;
    let load = |short, exact| {
        Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_turbo_mode(None, true, short, limit, exact, 0)
            .unwrap()
    };
    let run_prompt = |e: &Gemma4Engine| {
        let mut kv = KvCache::new_for_config(&e.config);
        let (&last, prefix) = input.split_last().unwrap();
        for (i, &id) in prefix.iter().enumerate() {
            e.forward_token_with_logits(id, i, &mut kv, false).unwrap();
        }
        e.forward_token(last, prefix.len(), &mut kv).unwrap()
    };

    let full = run_prompt(&load(true, true));
    let ids = vec![0u32, 13u32];
    let idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![Vec::new(); 3],
        shortlist_tokens: ids.clone(),
    });

    for short in [false, true] {
        // Both builder orders must produce bit-identical exact candidate scores and margin decisions.
        let e1 = load(short, true)
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(idx.clone()), 0.0, None, 0, None).unwrap(),
            )
            .unwrap();
        let e2 = Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(idx.clone()), 0.0, None, 0, None).unwrap(),
            )
            .unwrap()
            .with_turbo_mode(None, true, short, limit, true, 0)
            .unwrap();
        for eng in [&e1, &e2] {
            let hits = run_prompt(eng);
            let mut m = BTreeMap::new();
            eng.metrics(&mut m);
            eng.neuron_fastpath_metrics(&mut m);
            assert_eq!(m["exact_head"], JsonValue::Bool(true));
            assert_eq!(m["shortlist_hits"], JsonValue::Int(1));
            assert_eq!(m["shortlist_fallbacks"], JsonValue::Int(0));
            for &id in &ids {
                assert_eq!(
                    hits[id as usize].to_bits(),
                    full[id as usize].to_bits(),
                    "short={short} exact shortlist logit mismatch for token {id}"
                );
            }
            for (v_idx, &v) in hits.iter().enumerate() {
                if !ids.contains(&(v_idx as u32)) {
                    assert_eq!(v, f32::NEG_INFINITY);
                }
            }
        }

        // Boundary margin between quantized margin and exact margin must follow exact scores.
        let exact_margin = (full[13] - full[0]).abs();
        let approx_eng = load(short, false)
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(idx.clone()), 0.0, None, 0, None).unwrap(),
            )
            .unwrap();
        let approx_hits = run_prompt(&approx_eng);
        let approx_margin = (approx_hits[13] - approx_hits[0]).abs();
        assert!(exact_margin > approx_margin);
        let mid_margin = 0.5 * (exact_margin + approx_margin);
        let exact_mid = load(short, true)
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(idx.clone()), mid_margin, None, 0, None).unwrap(),
            )
            .unwrap();
        let exact_mid_logits = run_prompt(&exact_mid);
        assert_eq!(exact_mid_logits[13].to_bits(), full[13].to_bits());
        assert_eq!(exact_mid_logits[0].to_bits(), full[0].to_bits());
        let mut mid_m = BTreeMap::new();
        exact_mid.neuron_fastpath_metrics(&mut mid_m);
        assert_eq!(mid_m["shortlist_hits"], JsonValue::Int(1));

        // Forced fallback must match full exact projection bit-for-bit.
        let fb = load(short, true)
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(idx.clone()), f32::MAX, None, 0, None).unwrap(),
            )
            .unwrap();
        let fb_logits = run_prompt(&fb);
        assert_eq!(
            fb_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // CLI parity: --exact-head --shortlist-margin 0 must emit exact shortlist winner (13, not quantized 0).
    let idx_file = tmp.path().join("short.nidx");
    idx.save_atomic(&idx_file).unwrap();
    let expected_winner = if full[0] > full[13] { 0i64 } else { 13i64 };
    let cli = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"))
        .env("AUG_READONLY_GATE", "0")
        .arg("--hf-dir")
        .arg(&hf)
        .arg("--liquid-bundle")
        .arg(&lb)
        .arg("--neuron-index")
        .arg(&idx_file)
        .args([
            "--prompt",
            "hello",
            "--threads",
            "1",
            "--max-tokens",
            "1",
            "--json",
            "--exact-head",
            "--shortlist-margin",
            "0",
        ])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{}", String::from_utf8_lossy(&cli.stderr));
    let JsonValue::Obj(cli_obj) =
        strict_json_parse(std::str::from_utf8(&cli.stdout).unwrap()).unwrap()
    else {
        panic!("expected json obj")
    };
    assert_eq!(cli_obj.get("exact_head"), Some(&JsonValue::Bool(true)));
    assert_eq!(cli_obj.get("shortlist_hits"), Some(&JsonValue::Int(1)));
    assert_eq!(
        cli_obj.get("generated_tokens"),
        Some(&JsonValue::Arr(vec![JsonValue::Int(expected_winner)]))
    );
}

#[test]
fn q4nc_r3_early_exit_kv_rewind_parity() {
    let tmp = TempDir::new("q4nc-r3-rewind");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let limit = augur_gemma4_infer::model::packed::LIMIT;

    // 1. Fixed policy under packed Q4 (exact Seat 2 repro): pos 0 exits early (margin=0.1,
    // min_layer=1) via compact shortlist, pos 1 reaches full depth, truncate_to(1) restores layer lengths to [8, 8, 0].
    let ee_idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 3],
        shortlist_tokens: (0..16u32).collect(),
    });
    let eng_fixed = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_turbo_mode(None, true, false, limit, false, 0)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(ee_idx.clone()), 0.0, Some(0.1), 1, None).unwrap(),
        )
        .unwrap();
    let mut kv = KvCache::new_for_config(&eng_fixed.config);
    eng_fixed.forward_token(1, 0, &mut kv).unwrap();
    assert_eq!(eng_fixed.early_exit_tokens(), 1);
    assert_eq!(kv.k_layers[2].len(), 0);
    let mut saved = kv.clone();
    eng_fixed.forward_token(4, 1, &mut kv).unwrap();
    assert_eq!(eng_fixed.early_exit_tokens(), 1);
    assert!(!kv.k_layers[2].is_empty());
    kv.truncate_to(1);
    assert_eq!(kv.seq_len, 1);
    assert_eq!(kv.k_layers, saved.k_layers);
    assert_eq!(kv.v_layers, saved.v_layers);
    let expected = eng_fixed.forward_token(8, 1, &mut saved).unwrap();
    let actual = eng_fixed.forward_token(8, 1, &mut kv).unwrap();
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "packed fixed policy rewind mismatch"
    );

    for packed in [true, false] {
        let load = |margin: Option<f32>, min_layer: usize| {
            let e = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
            let e = if packed {
                e.with_turbo_mode(None, true, false, limit, false, 0)
                    .unwrap()
            } else {
                e
            };
            e.with_neuron_fastpath(
                NeuronFastpathState::new(None, 0.0, margin, min_layer, None).unwrap(),
            )
            .unwrap()
        };

        // 2. Explicit per-call policy toggle + multi-step interleaved exits/full depths/rewinds.
        let eng_pol = load(Some(0.000001), 0);
        let mut kv_pol = KvCache::new_for_config(&eng_pol.config);
        eng_pol
            .forward_token_with_logits_and_policy(1, 0, &mut kv_pol, true, true)
            .unwrap();
        let mut snap1 = kv_pol.clone();
        eng_pol
            .forward_token_with_logits_and_policy(3, 1, &mut kv_pol, true, false)
            .unwrap();
        let mut snap2 = kv_pol.clone();
        eng_pol
            .forward_token_with_logits_and_policy(5, 2, &mut kv_pol, true, true)
            .unwrap();
        eng_pol
            .forward_token_with_logits_and_policy(7, 3, &mut kv_pol, true, false)
            .unwrap();

        kv_pol.truncate_to(2);
        assert_eq!(kv_pol.seq_len, 2);
        assert_eq!(kv_pol.k_layers, snap2.k_layers);
        assert_eq!(kv_pol.v_layers, snap2.v_layers);
        let exp2 = eng_pol
            .forward_token_with_logits_and_policy(9, 2, &mut snap2, true, false)
            .unwrap();
        let mut kv_pol2 = kv_pol.clone();
        let act2 = eng_pol
            .forward_token_with_logits_and_policy(9, 2, &mut kv_pol2, true, false)
            .unwrap();
        assert_eq!(
            act2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            exp2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        kv_pol.truncate_to(1);
        assert_eq!(kv_pol.seq_len, 1);
        assert_eq!(kv_pol.k_layers, snap1.k_layers);
        assert_eq!(kv_pol.v_layers, snap1.v_layers);
        let exp1 = eng_pol
            .forward_token_with_logits_and_policy(4, 1, &mut snap1, true, false)
            .unwrap();
        let act1 = eng_pol
            .forward_token_with_logits_and_policy(4, 1, &mut kv_pol, true, false)
            .unwrap();
        assert_eq!(
            act1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            exp1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        kv_pol.truncate_to(0);
        assert_eq!(kv_pol.seq_len, 0);
        assert!(kv_pol.k_layers.iter().all(Vec::is_empty));
        assert!(kv_pol.v_layers.iter().all(Vec::is_empty));
    }
}

#[test]
fn q4nc_r3_packed_shared_double_width_profile_and_sparse() {
    let tmp = TempDir::new("q4nc-r3-wide");
    let (hf, lb) = fixture_with_layout(tmp.path(), 32, 64, 3, 32, true, None);
    let limit = augur_gemma4_infer::model::packed::LIMIT;
    let load = || {
        Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_turbo_mode(None, true, false, limit, false, 0)
            .unwrap()
    };
    let prof = Arc::new(Mutex::new(NeuronProfiler::new(3, 64, 32)));
    let attach = |idx: Option<NeuronIndex>| {
        load().with_neuron_fastpath(
            NeuronFastpathState::new(idx.map(Arc::new), 2.0, None, 0, Some(prof.clone())).unwrap(),
        )
    };
    let forward = |e: &Gemma4Engine| {
        e.forward_token(1, 0, &mut KvCache::new_for_config(&e.config))
            .unwrap()
    };
    let engine = attach(None).unwrap();
    assert_eq!(forward(&engine), forward(&load()));
    assert_eq!(prof.lock().unwrap().ffn_samples, [1, 1, 1]);
    let path = tmp.path().join("wide.idx");
    engine.export_neuron_profile(&path, 5, 0).unwrap();
    let mut index = NeuronIndex::load_for_config(&path, &engine.config).unwrap();
    assert_eq!(
        index.layer_rows.iter().map(Vec::len).collect::<Vec<_>>(),
        [5, 5, 5]
    );
    index.layer_rows[2] = vec![0, 64, 90, 120, 127];
    index.save_atomic(&path).unwrap();
    let sparse = attach(Some(
        NeuronIndex::load_for_config(&path, &engine.config).unwrap(),
    ))
    .unwrap();
    forward(&sparse);
    assert_eq!(prof.lock().unwrap().ffn_samples, [2, 2, 2]);
    let mut metrics = BTreeMap::new();
    sparse.neuron_fastpath_metrics(&mut metrics);
    assert_eq!(metrics["sparse_ffn_rows_skipped"], JsonValue::Int(241));
    assert_eq!(sparse.sparse_ffn_hits(), 3);
    let full = prof.lock().unwrap().export_index(128, 0);
    assert_eq!(
        full.layer_rows.iter().map(Vec::len).collect::<Vec<_>>(),
        [64, 64, 128]
    );
    let dense = attach(Some(full)).unwrap();
    assert_eq!(forward(&dense), forward(&load()));
    assert_eq!(dense.sparse_ffn_hits(), 0);
}

#[test]
fn q8_kv_early_exit_rewind_parity() {
    let tmp = TempDir::new("q8-rewind");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    for packed in [false, true] {
        let engine = Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_q8_kv();
        let engine = if packed {
            engine
                .with_turbo_mode(None, true, false, 1 << 24, false, 0)
                .unwrap()
        } else {
            engine
        };
        let ee_idx = Arc::new(NeuronIndex {
            num_layers: 3,
            intermediate_size: 64,
            vocab_size: 32,
            layer_rows: vec![vec![]; 3],
            shortlist_tokens: (0..16u32).collect(),
        });
        let engine = engine
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(ee_idx), 0., Some(0.000001), 0, None).unwrap(),
            )
            .unwrap();
        let mut kv = KvCache::new_for_config(&engine.config);
        let mut snapshots = Vec::new();
        // Alternate skipped and materialized rows on the deeper layers.
        for (pos, token) in [1, 3, 5, 7].into_iter().enumerate() {
            snapshots.push(kv.clone());
            engine
                .forward_token_with_logits_and_policy(token, pos, &mut kv, true, pos % 2 == 0)
                .unwrap();
        }
        assert_eq!(engine.early_exit_tokens(), 2);
        assert!(kv.dequantize_q8_head(2, 1, 0).is_some());
        assert!(kv.dequantize_q8_head(2, 2, 0).is_none());
        for (pos, mut saved) in snapshots.into_iter().enumerate().rev() {
            kv.truncate_to(pos);
            assert_eq!(kv.seq_len, pos);
            assert!(kv.k_layers.iter().chain(&kv.v_layers).all(Vec::is_empty));
            for layer in 0..3 {
                for row in 0..4 {
                    for head in 0..engine.config.layer_kv_heads(layer) {
                        assert_eq!(
                            kv.dequantize_q8_head(layer, row, head),
                            saved.dequantize_q8_head(layer, row, head),
                            "packed={packed} pos={pos} layer={layer} row={row} head={head}"
                        );
                    }
                }
            }
            let next = |cache: &mut KvCache| {
                engine
                    .forward_token_with_logits_and_policy(9, pos, cache, true, false)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(next(&mut kv.clone()), next(&mut saved));
        }
    }
}

#[test]
fn q8_kv_cli_early_exit() {
    let tmp = TempDir::new("q8-cli-exit");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let idx_path = tmp.path().join("ee.nidx");
    NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 3],
        shortlist_tokens: (0..16u32).collect(),
    }
    .save_atomic(&idx_path)
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"))
        .env("AUG_READONLY_GATE", "0")
        .arg("--hf-dir")
        .arg(hf)
        .arg("--liquid-bundle")
        .arg(lb)
        .arg("--neuron-index")
        .arg(&idx_path)
        .args([
            "--prompt",
            "hello",
            "--threads",
            "1",
            "--max-tokens",
            "5",
            "--json",
            "--kv-quant",
            "q8",
            "--q4-full",
            "--shortlist-margin",
            "0.0",
            "--early-exit-margin",
            "0.000001",
            "--early-exit-min-layer",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = strict_json_parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    assert_eq!(json.get("kv_quant").and_then(|v| v.as_str()), Some("q8"));
    assert!(matches!(json.get("early_exit_tokens"), Some(JsonValue::Int(n)) if *n > 0));
}

#[test]
fn q8_kv_fixed_policy_rewind() {
    let tmp = TempDir::new("q8-fixed-rewind");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let ee_idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 3],
        shortlist_tokens: (0..16u32).collect(),
    });
    let engine = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_turbo_mode(None, true, false, 1 << 24, false, 0)
        .unwrap()
        .with_neuron_fastpath(NeuronFastpathState::new(Some(ee_idx), 0., Some(0.1), 1, None).unwrap())
        .unwrap()
        .with_q8_kv();
    let mut kv = KvCache::new_for_config(&engine.config);
    engine.forward_token(1, 0, &mut kv).unwrap();
    assert_eq!(engine.early_exit_tokens(), 1);
    assert!(kv.dequantize_q8_head(2, 0, 0).is_none());
    let mut saved = kv.clone();
    engine.forward_token(4, 1, &mut kv).unwrap();
    assert_eq!(engine.early_exit_tokens(), 1);
    assert!(kv.dequantize_q8_head(2, 0, 0).is_some());
    kv.truncate_to(1);
    assert!(kv.dequantize_q8_head(2, 0, 0).is_none());
    let next = |cache: &mut KvCache| {
        engine
            .forward_token(8, 1, cache)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(next(&mut kv), next(&mut saved));
}


#[test]
fn fastpath_hotfix_intermediate_early_exit_never_calls_full_head() {
    let tmp = TempDir::new("fp-hotfix-ee");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 4, 32);
    let shortlist_idx = Arc::new(NeuronIndex {
        num_layers: 4,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 4],
        shortlist_tokens: (0..16u32).collect(),
    });
    for packed in [false, true] {
        let load = |state: NeuronFastpathState| {
            let e = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
            let e = if packed {
                e.with_turbo_mode(None, true, false, 1 << 24, false, 0)
                    .unwrap()
            } else {
                e
            };
            e.with_neuron_fastpath(state).unwrap()
        };

        // Case 1: No shortlist + early_exit_margin=Some(0.001) + min_layer=0.
        // Intermediate probes must NOT evaluate full vocab head or exit early.
        let eng_none = load(NeuronFastpathState::new(None, 0.0, Some(0.001), 0, None).unwrap());
        let mut kv = KvCache::new_for_config(&eng_none.config);
        eng_none.forward_token(1, 0, &mut kv).unwrap();
        let mut m = BTreeMap::new();
        eng_none.neuron_fastpath_metrics(&mut m);
        assert_eq!(m["early_exit_tokens"], JsonValue::Int(0), "packed={packed}");
        assert_eq!(m["shortlist_hits"], JsonValue::Int(0), "packed={packed}");
        assert_eq!(m["shortlist_fallbacks"], JsonValue::Int(0), "packed={packed}");
        assert_eq!(kv.seq_len, 1, "packed={packed}");

        // Case 2: Shortlist misses margin (unreachable shortlist_margin=1000.0).
        // Intermediate layers 0, 1, 2 must NOT fall back to full vocab head or inflate
        // shortlist_fallbacks; only the final layer 3 falls back (shortlist_fallbacks == 1, NOT 4).
        let eng_miss = load(
            NeuronFastpathState::new(Some(shortlist_idx.clone()), 1000.0, Some(0.001), 0, None)
                .unwrap(),
        );
        let mut kv = KvCache::new_for_config(&eng_miss.config);
        eng_miss.forward_token(1, 0, &mut kv).unwrap();
        let mut m = BTreeMap::new();
        eng_miss.neuron_fastpath_metrics(&mut m);
        assert_eq!(m["early_exit_tokens"], JsonValue::Int(0), "packed={packed}");
        assert_eq!(m["shortlist_hits"], JsonValue::Int(0), "packed={packed}");
        assert_eq!(
            m["shortlist_fallbacks"],
            JsonValue::Int(1),
            "intermediate layers must not fall back to full vocab (packed={packed})"
        );

        // Case 3: Shortlist passes shortlist_margin=0.0 AND fails unreachable early_exit_margin=1000.0.
        // Continues to final layer without double-counting shortlist_hits.
        let eng_cont = load(
            NeuronFastpathState::new(Some(shortlist_idx.clone()), 0.0, Some(1000.0), 0, None)
                .unwrap(),
        );
        let mut kv = KvCache::new_for_config(&eng_cont.config);
        eng_cont.forward_token(1, 0, &mut kv).unwrap();
        let mut m = BTreeMap::new();
        eng_cont.neuron_fastpath_metrics(&mut m);
        assert_eq!(m["early_exit_tokens"], JsonValue::Int(0), "packed={packed}");
        assert_eq!(m["shortlist_hits"], JsonValue::Int(1), "packed={packed}");
        assert_eq!(m["shortlist_fallbacks"], JsonValue::Int(0), "packed={packed}");

        // Case 4: Shortlist passes shortlist_margin=0.0 AND passes early_exit_margin=0.001.
        // Early-exits cleanly before final layer with shortlist_hits == 1, fallbacks == 0.
        let eng_hit = load(
            NeuronFastpathState::new(Some(shortlist_idx.clone()), 0.0, Some(0.001), 0, None)
                .unwrap(),
        );
        let mut kv = KvCache::new_for_config(&eng_hit.config);
        eng_hit.forward_token(1, 0, &mut kv).unwrap();
        let mut m = BTreeMap::new();
        eng_hit.neuron_fastpath_metrics(&mut m);
        assert_eq!(m["early_exit_tokens"], JsonValue::Int(1), "packed={packed}");
        assert_eq!(m["shortlist_hits"], JsonValue::Int(1), "packed={packed}");
        assert_eq!(m["shortlist_fallbacks"], JsonValue::Int(0), "packed={packed}");
        assert!(kv.k_layers[3].is_empty(), "tail layer KV must stay empty (packed={packed})");
    }
}

#[test]
fn fastpath_hotfix_default_early_exit_min_layer_two_thirds() {
    let tmp = TempDir::new("fp-hotfix-min-layer");
    // 3 layers => default min_layer = (3 * 2) / 3 = 2 (the final layer, so zero early exits).
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let idx_path = tmp.path().join("ee.nidx");
    NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![vec![]; 3],
        shortlist_tokens: (0..16u32).collect(),
    }
    .save_atomic(&idx_path)
    .unwrap();

    let run_cli = |min_layer: Option<&str>| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"));
        cmd.env("AUG_READONLY_GATE", "0")
            .env_remove("AUGUR_E4B_EARLY_EXIT_MIN_LAYER")
            .env_remove("AUGUR_E4B_EARLY_EXIT_MARGIN")
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--liquid-bundle")
            .arg(&lb)
            .arg("--neuron-index")
            .arg(&idx_path)
            .args([
                "--prompt",
                "hello",
                "--threads",
                "1",
                "--max-tokens",
                "4",
                "--json",
                "--q4-full",
                "--shortlist-margin",
                "0.0",
                "--early-exit-margin",
                "0.000001",
            ]);
        if let Some(v) = min_layer {
            cmd.args(["--early-exit-min-layer", v]);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let json = strict_json_parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
        match json.get("early_exit_tokens") {
            Some(JsonValue::Int(n)) => *n,
            other => panic!("unexpected early_exit_tokens: {other:?}"),
        }
    };

    // Omitted min_layer defaults to (3 * 2) / 3 == 2 (final layer => 0 early exits).
    assert_eq!(run_cli(None), 0);
    // Explicit min_layer=0 and min_layer=1 are still honored (> 0 early exits).
    assert!(run_cli(Some("0")) > 0);
    assert!(run_cli(Some("1")) > 0);
}
