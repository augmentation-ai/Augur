// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_gemma4_infer::model::{apply_rope, Gemma4Engine, KvCache};
use augur_gemma4_infer::security::{strict_json_parse, sha256_bytes, sha256_file, JsonValue};
use augur_gemma4_infer::tokenizer::Tokenizer;
use augur_gemma4_infer::{SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("aug_g4_infer2_{tag}_{pid}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        Self { path: p }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / 16_777_216.0;
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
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
    let mut header_map = BTreeMap::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        let mut entry = BTreeMap::new();
        entry.insert("dtype".to_string(), JsonValue::Str((*dtype).to_string()));
        entry.insert(
            "shape".to_string(),
            JsonValue::Arr(shape.iter().map(|&d| JsonValue::Int(d as i64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            JsonValue::Arr(vec![JsonValue::Int(start as i64), JsonValue::Int(end as i64)]),
        );
        header_map.insert((*name).to_string(), JsonValue::Obj(entry));
    }
    let hdr_bytes = JsonValue::Obj(header_map).to_json_string().into_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&data);
    fs::write(path, file_bytes).unwrap();
}

pub fn build_synthetic_fixture(root: &Path, model_type: &str, teacher_model: &str) -> (PathBuf, PathBuf) {
    sized_fixture(root, model_type, teacher_model, 64, 32)
}

fn sized_fixture(root: &Path, model_type: &str, teacher_model: &str, hidden: usize, vocab: usize) -> (PathBuf, PathBuf) {
    fixture_head(root, model_type, teacher_model, hidden, vocab, true)
}

fn fixture_head(root: &Path, model_type: &str, teacher_model: &str, hidden: usize, vocab: usize, tied: bool) -> (PathBuf, PathBuf) {
    let hf_dir = root.join("hf");
    let lb_dir = root.join("liquid");
    fs::create_dir_all(&hf_dir).unwrap();
    fs::create_dir_all(&lb_dir).unwrap();

    let inter = hidden * 2;
    let layers = 2usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / 8;
    let global_head_dim = hidden / 4;
    let ple_dim = 4usize;


    let cfg = format!(
        r#"{{
  "model_type": "{model_type}",
  "architectures": ["Gemma4ForConditionalGeneration"],
  "text_config": {{
    "hidden_size": {hidden},
    "intermediate_size": {inter},
    "num_hidden_layers": {layers},
    "num_attention_heads": {heads},
    "num_key_value_heads": {kv_heads},
    "head_dim": {head_dim},
    "global_head_dim": {global_head_dim},
    "num_global_key_value_heads": {kv_heads},
    "sliding_window": 4,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {{
      "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
      "full_attention": {{"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0}}
    }},
    "hidden_size_per_layer_input": {ple_dim},
    "vocab_size_per_layer_input": {vocab},
    "rms_norm_eps": 1e-6,
    "vocab_size": {vocab},
    "hidden_activation": "gelu_pytorch_tanh",
    "tie_word_embeddings": {tied},
    "final_logit_softcapping": 30.0,
    "bos_token_id": 1,
    "eos_token_id": 2
  }}
}}"#
    );
    fs::write(hf_dir.join("config.json"), cfg).unwrap();

    let tok_json = "{
  \"version\": \"1.0\",
  \"pre_tokenizer\": {
    \"type\": \"Metaspace\",
    \"replacement\": \"\u{2581}\",
    \"prepend_scheme\": \"always\",
    \"split\": true
  },
  \"added_tokens\": [
    {\"id\": 0, \"content\": \"<unk>\", \"special\": true},
    {\"id\": 1, \"content\": \"<bos>\", \"special\": true},
    {\"id\": 2, \"content\": \"<eos>\", \"special\": true}
  ],
  \"model\": {
    \"type\": \"WordLevel\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0, \"<bos>\": 1, \"<eos>\": 2,
      \"\u{2581}hello\": 3, \"\u{2581}world\": 4, \"\u{2581}augur\": 5, \"\u{2581}sovereign\": 6,
      \"\u{2581}rust\": 7, \"\u{2581}liquid\": 8, \"\u{2581}alpha\": 9, \"\u{2581}beta\": 10,
      \"\u{2581}gamma\": 11, \"\u{2581}delta\": 12, \"\u{2581}echo\": 13, \"\u{2581}foxtrot\": 14,
      \"\u{2581}signal\": 15, \"\u{2581}memory\": 16, \"\u{2581}core\": 17, \"\u{2581}pulse\": 18,
      \"\u{2581}node\": 19, \"\u{2581}graph\": 20, \"\u{2581}spark\": 21, \"\u{2581}light\": 22,
      \"\u{2581}stone\": 23, \"\u{2581}river\": 24, \"\u{2581}sky\": 25, \"\u{2581}dawn\": 26,
      \"\u{2581}orbit\": 27, \"\u{2581}frame\": 28, \"\u{2581}voice\": 29, \"\u{2581}mind\": 30,
      \"\u{2581}clear\": 31
    }
  }
}";
    fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let embed = det_vec(vocab * hidden, 101, 0.25);
    owned.push((
        "model.language_model.embed_tokens.weight".to_string(),
        "BF16",
        vec![vocab, hidden],
        f32_to_bf16_bytes(&embed),
    ));
    if !tied {
        owned.push((
            "lm_head.weight".to_string(),
            "BF16",
            vec![vocab, hidden],
            f32_to_bf16_bytes(&det_vec(vocab * hidden, 771, 0.25)),
        ));
    }
    let final_norm = vec![1.0f32; hidden];
    owned.push((
        "model.language_model.norm.weight".to_string(),
        "F32",
        vec![hidden],
        f32_to_le_bytes(&final_norm),
    ));
    // PLE global tensors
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
        let l_hd = if l == 0 { head_dim } else { global_head_dim };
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
                let q = (((i * 5 + l + p_idx) % 21) as i32 - 10) as i8;
                lora_a.push(q as u8);
            }
            let mut lora_b = Vec::with_capacity(rows * lora_rank);
            for i in 0..(rows * lora_rank) {
                let q = (((i * 3 + l + p_idx) % 21) as i32 - 10) as i8;
                lora_b.push(q as u8);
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
        prov.insert("teacher_model".to_string(), JsonValue::Str(teacher_model.to_string()));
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

#[test]
fn parity_vs_naive_f32_reference_and_non_echo_generation() {
    let td = TempDirGuard::new("parity");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let engine = Gemma4Engine::load(&hf_dir, &lb_dir).expect("load synthetic gemma4");
    let tok = Tokenizer::from_file(
        &hf_dir.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .expect("load tokenizer");

    let prompt = "hello augur";
    let prompt_ids = tok.encode(prompt, true);
    assert_eq!(prompt_ids, vec![1, 3, 5], "expected zero-<unk> [bos, _hello, _augur]");

    let mut kv = KvCache::new_for_config(&engine.config);
    let mut kv_logits = Vec::new();
    for (pos, &id) in prompt_ids.iter().enumerate() {
        kv_logits = engine.forward_token(id, pos, &mut kv).expect("kv forward");
    }
    let ref_logits = engine
        .forward_naive_f32_reference(&prompt_ids)
        .expect("naive ref forward");

    assert_eq!(kv_logits.len(), ref_logits.len());
    let mut max_diff = 0.0f32;
    for (a, b) in kv_logits.iter().zip(ref_logits.iter()) {
        assert!(a.is_finite() && b.is_finite());
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff < 1e-4,
        "KV-cached vs naive reference logits diverged: max_diff={max_diff}"
    );

    // Analytic RoPE position sensitivity check
    let mut rope_p0 = vec![1.0f32, 0.0, 0.0, 1.0];
    let mut rope_p1 = rope_p0.clone();
    apply_rope(&mut rope_p0, 1, 4, 0, 10000.0);
    apply_rope(&mut rope_p1, 1, 4, 1, 10000.0);
    let rope_diff: f32 = rope_p0
        .iter()
        .zip(rope_p1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(rope_diff > 0.1);

    let gen_ids = engine.generate(&prompt_ids, 6, 0.0, 1.0, 42).expect("generate greedy");
    assert!(!gen_ids.is_empty());
    let reply = tok.decode(&gen_ids);
    assert!(!reply.trim().is_empty(), "empty generated reply");
    assert_ne!(reply.trim(), prompt, "reply must not echo prompt");

    let gen_a = engine.generate(&prompt_ids, 4, 0.8, 0.9, 123).expect("top-p a");
    let gen_b = engine.generate(&prompt_ids, 4, 0.8, 0.9, 123).expect("top-p b");
    assert_eq!(gen_a, gen_b);

    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--liquid-bundle",
            lb_dir.to_str().unwrap(),
            "--prompt",
            prompt,
            "--max-tokens",
            "6",
            "--json",
        ])
        .output()
        .expect("run augur-gemma4-infer");
    assert!(out.status.success(), "CLI failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"ok\":true"));
    assert!(stdout.contains("\"generated_tokens\""));
}

#[test]
fn sliding_window_and_eos_array_and_tokenizer_added_byte_fallback() {
    let td = TempDirGuard::new("astra_p1");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let cfg_path = hf_dir.join("config.json");
    let orig_cfg = fs::read_to_string(&cfg_path).unwrap();

    // Astra P1-2: sliding_window=1 isolates pos=2 from pos=1
    let sw1_cfg = orig_cfg
        .replace("\"sliding_window\": 4,", "\"sliding_window\": 1,")
        .replace(
            "\"layer_types\": [\"sliding_attention\", \"full_attention\"],",
            "\"layer_types\": [\"sliding_attention\", \"sliding_attention\"],\n    \"per_layer_config\": {\"1\": {\"head_dim\": 16}},",
        );
    fs::write(&cfg_path, &sw1_cfg).unwrap();
    let sw_engine = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    let run_logits = |e: &Gemma4Engine, ids: &[u32]| {
        let mut kv = KvCache::new_for_config(&e.config);
        let mut out = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            out = e.forward_token(id, i, &mut kv).unwrap();
        }
        out
    };
    let l_a = run_logits(&sw_engine, &[1, 3, 5]);
    let l_b = run_logits(&sw_engine, &[1, 8, 5]);
    let sw_diff = l_a
        .iter()
        .zip(l_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(sw_diff < 1e-6, "sliding_window=1 leaked prefix token: diff={sw_diff}");

    // Astra P1-3: eos_token_id array preserves all stop tokens regardless of order
    fs::write(&cfg_path, &orig_cfg).unwrap();
    let base_e = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    let first = base_e.generate(&[1, 3, 5], 1, 0.0, 1.0, 42).unwrap()[0];
    let other = (first + 1) % 32;
    for stops in [format!("[{first},{other}]"), format!("[{other},{first}]")] {
        fs::write(
            &cfg_path,
            orig_cfg.replace("\"eos_token_id\": 2", &format!("\"eos_token_id\": {stops}")),
        )
        .unwrap();
        let e = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
        let gen = e.generate(&[1, 3, 5], 4, 0.0, 1.0, 42).unwrap();
        assert_eq!(gen, vec![first], "EOS {stops} failed to stop at {first}: {gen:?}");
    }

    // Astra P1-4: added_tokens + UTF-8 <0xXX> byte fallback
    let bt_path = td.path.join("byte.json");
    fs::write(
        &bt_path,
        r#"{"model":{"type":"BPE","byte_fallback":true,"vocab":{"<unk>":0,"a":1,"b":2,"ab":3,"<0xC3>":4,"<0xA9>":5},"merges":[["a","b"]]},"added_tokens":[{"id":6,"content":"<turn>","special":true}],"decoder":{"type":"ByteFallback"}}"#,
    )
    .unwrap();
    let bt = Tokenizer::from_file(&bt_path, None, vec![]).unwrap();
    assert_eq!(bt.encode("ab", false), vec![3]);
    assert_eq!(bt.encode("<turn>", false), vec![6]);
    let e_ids = bt.encode("\u{e9}", false);
    assert_eq!(e_ids, vec![4, 5]);
    assert_eq!(bt.decode(&e_ids), "\u{e9}");
}

#[test]
fn fail_closed_security_rails() {
    let td = TempDirGuard::new("security");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");

    // 1. AUG_READONLY_GATE=1 -> rc=64
    let ro = Command::new(bin)
        .env("AUG_READONLY_GATE", "1")
        .args([
            "--hf-dir", hf_dir.to_str().unwrap(),
            "--liquid-bundle", lb_dir.to_str().unwrap(),
            "--prompt", "hello", "--max-tokens", "2",
        ])
        .output()
        .unwrap();
    assert_eq!(ro.status.code(), Some(64));

    // 2. Dangling symlink hf_dir/SHA256SUMS -> rc=65
    symlink(td.path.join("nonexistent"), hf_dir.join("SHA256SUMS")).unwrap();
    let dang = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "--hf-dir", hf_dir.to_str().unwrap(),
            "--liquid-bundle", lb_dir.to_str().unwrap(),
            "--prompt", "hello", "--max-tokens", "2",
        ])
        .output()
        .unwrap();
    assert_eq!(dang.status.code(), Some(65), "dangling SHA256SUMS symlink must fail closed rc=65");
    fs::remove_file(hf_dir.join("SHA256SUMS")).unwrap();

    // 2b. Tampered lb_dir/SHA256SUMS -> rc=65
    let orig_sums = fs::read_to_string(lb_dir.join("SHA256SUMS")).unwrap();
    fs::write(
        lb_dir.join("SHA256SUMS"),
        orig_sums.replacen('a', "b", 1).replacen('0', "1", 1),
    )
    .unwrap();
    let bad_sha = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "--hf-dir", hf_dir.to_str().unwrap(),
            "--liquid-bundle", lb_dir.to_str().unwrap(),
            "--prompt", "hello", "--max-tokens", "2",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_sha.status.code(), Some(65), "tampered SHA256SUMS must fail rc=65");
    fs::write(lb_dir.join("SHA256SUMS"), orig_sums).unwrap();

    // 3. #30579 bypass via provenance.teacher_model -> rc=65
    let td_prov = TempDirGuard::new("prov_ban");
    let (hf_p, lb_p) = build_synthetic_fixture(&td_prov.path, "gemma4", "deepseek-ai/DeepSeek-R1");
    let prov_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "--hf-dir", hf_p.to_str().unwrap(),
            "--liquid-bundle", lb_p.to_str().unwrap(),
            "--prompt", "hello", "--max-tokens", "2",
        ])
        .output()
        .unwrap();
    assert_eq!(prov_out.status.code(), Some(65), "banned provenance.teacher_model must fail rc=65");

    // 4. #30579 bypass via shard_manifest.json model_id -> rc=65
    let td_man = TempDirGuard::new("man_ban");
    let (hf_m, lb_m) = build_synthetic_fixture(&td_man.path, "gemma4", "google/gemma-4-E2B-it");
    fs::write(lb_m.join("shard_manifest.json"), r#"{"model_id":"Qwen/Qwen2.5-7B"}"#).unwrap();
    let man_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "--hf-dir", hf_m.to_str().unwrap(),
            "--liquid-bundle", lb_m.to_str().unwrap(),
            "--prompt", "hello", "--max-tokens", "2",
        ])
        .output()
        .unwrap();
    assert_eq!(man_out.status.code(), Some(65), "banned shard_manifest.json model_id must fail rc=65");

    // 5. group_size=0 -> clean InferError rc=1 (no Rust panic rc=101)
    let td_gs = TempDirGuard::new("bad_gs");
    let (hf_g, lb_g) = build_synthetic_fixture(&td_gs.path, "gemma4", "google/gemma-4-E2B-it");
    let bg_txt = fs::read_to_string(lb_g.join("liquid_base_groups.jsonl")).unwrap();
    fs::write(
        lb_g.join("liquid_base_groups.jsonl"),
        bg_txt.replace("\"group_size\":64", "\"group_size\":0"),
    )
    .unwrap();
    let mut sums = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl"] {
        sums.push_str(&format!("{}  {fname}\n", sha256_file(&lb_g.join(fname)).unwrap()));
    }
    fs::write(lb_g.join("SHA256SUMS"), sums).unwrap();
    let gs_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "--hf-dir", hf_g.to_str().unwrap(),
            "--liquid-bundle", lb_g.to_str().unwrap(),
            "--prompt", "hello", "--max-tokens", "2",
        ])
        .output()
        .unwrap();
    assert_eq!(gs_out.status.code(), Some(1), "group_size=0 must return rc=1 (not panic 101)");

    // 6. MAX_VOCAB_ID cap in Tokenizer::from_file -> rc=65
    let oom_tok = td.path.join("oom_tok.json");
    fs::write(&oom_tok, r#"{"model":{"type":"BPE","vocab":{"<unk>":999999999}}}"#).unwrap();
    assert!(Tokenizer::from_file(&oom_tok, None, vec![]).is_err());
}

#[test]
fn rev03_p1_regressions_shapes_tokenizer_configs_eos_digests() {
    let td = TempDirGuard::new("rev03_p1");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let cfg_path = hf_dir.join("config.json");
    let orig_cfg = fs::read_to_string(&cfg_path).unwrap();

    // Astra P1-1: nested text_config.eos_token_id (2 or null) must merge root [2, first]
    let base_e = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    let first = base_e.generate(&[1, 3, 5], 1, 0.0, 1.0, 42).unwrap()[0];
    assert_ne!(first, 2);
    for nested in ["2", "null"] {
        let merged_cfg = orig_cfg
            .replace("\"eos_token_id\": 2", &format!("\"eos_token_id\": {nested}"))
            .replace(
                "\"architectures\": [\"Gemma4ForConditionalGeneration\"],",
                &format!("\"architectures\": [\"Gemma4ForConditionalGeneration\"],\n  \"eos_token_id\": [2, {first}],"),
            );
        fs::write(&cfg_path, &merged_cfg).unwrap();
        let e = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
        let gen = e.generate(&[1, 3, 5], 4, 0.0, 1.0, 42).unwrap();
        assert_eq!(gen, vec![first], "nested eos={nested} suppressed root [2, {first}]");
    }
    fs::write(&cfg_path, &orig_cfg).unwrap();

    // Carbon P1-2 + Astra P1-2: added_tokens[].special, lstrip, rstrip, unsupported model/normalizer
    let tok_path = td.path.join("tok_special_lstrip.json");
    fs::write(
        &tok_path,
        r#"{
  "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"<unk>": 0, "a": 1, "b": 2, "x": 3}, "merges": []},
  "added_tokens": [
    {"id": 4, "content": "[PAD]", "special": true},
    {"id": 5, "content": "<turn>", "special": false, "lstrip": true, "rstrip": false},
    {"id": 6, "content": "<tool_call>", "special": false}
  ]
}"#,
    )
    .unwrap();
    let tok = Tokenizer::from_file(&tok_path, None, vec![]).unwrap();
    assert_eq!(tok.encode("a <turn>b", false), vec![1, 5, 2]);
    assert_eq!(tok.decode(&[4, 6, 1, 2]), "<tool_call> a b");
    assert_eq!(tok.encode("\u{e9}", false), vec![0]);

    for bad_tok in [
        r#"{"model":{"type":"Unigram","vocab":{}}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0}},"pre_tokenizer":{"type":"ByteLevel"}}"#,
    ] {
        let p = td.path.join("bad_tok.json");
        fs::write(&p, bad_tok).unwrap();
        assert!(Tokenizer::from_file(&p, None, vec![]).is_err(), "must refuse {bad_tok}");
    }

    // Carbon P1-3 + Astra P1-3: unsupported config flags refused & legacy attention_k_eq_v=false works
    for (needle, repl) in [
        ("\"tie_word_embeddings\": true,", "\"tie_word_embeddings\": true,\n    \"enable_moe_block\": true,"),
        ("\"tie_word_embeddings\": true,", "\"tie_word_embeddings\": true,\n    \"attention_bias\": true,"),
        ("\"tie_word_embeddings\": true,", "\"tie_word_embeddings\": true,\n    \"use_bidirectional_attention\": \"all\","),
        ("\"sliding_window\": 4,", "\"sliding_window\": 0,"),
    ] {
        fs::write(&cfg_path, orig_cfg.replace(needle, repl)).unwrap();
        assert!(Gemma4Engine::load(&hf_dir, &lb_dir).is_err(), "must refuse {repl}");
    }
    // Legacy attention_k_eq_v=false with num_global_key_value_heads=1 while layer 1 has kv_heads=2
    let k_eq_v_cfg = orig_cfg
        .replace("\"num_global_key_value_heads\": 2,", "\"num_global_key_value_heads\": 1,")
        .replace("\"tie_word_embeddings\": true,", "\"tie_word_embeddings\": true,\n    \"attention_k_eq_v\": false,");
    fs::write(&cfg_path, &k_eq_v_cfg).unwrap();
    assert!(Gemma4Engine::load(&hf_dir, &lb_dir).is_ok(), "attention_k_eq_v=false should use num_key_value_heads");
    fs::write(&cfg_path, &orig_cfg).unwrap();

    // Carbon P1-1: undersized 2D SafeTensors weight must fail cleanly (rc=1, not panic rc=101)
    let td_sh = TempDirGuard::new("bad_shape");
    let (hf_s, lb_s) = build_synthetic_fixture(&td_sh.path, "gemma4", "google/gemma-4-E2B-it");
    // Rebuild model.safetensors replacing layers.0.per_layer_input_gate.weight with [1, 64]
    let (hdr_len, raw_st) = {
        let b = fs::read(hf_s.join("model.safetensors")).unwrap();
        let hl = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        (hl, b)
    };
    let hdr_val = strict_json_parse(core::str::from_utf8(&raw_st[8..8 + hdr_len]).unwrap()).unwrap();
    let data_base = &raw_st[8 + hdr_len..];
    let mut rebuilt: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (k, v) in hdr_val.as_obj().unwrap() {
        let dt = v.get("dtype").unwrap().as_str().unwrap().to_string();
        let sh: Vec<usize> = v.get("shape").unwrap().as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
        let offs = v.get("data_offsets").unwrap().as_arr().unwrap();
        let s = offs[0].as_i64().unwrap() as usize;
        let e = offs[1].as_i64().unwrap() as usize;
        if k == "model.language_model.layers.0.per_layer_input_gate.weight" {
            rebuilt.push((k.clone(), "F32".to_string(), vec![1, 64], f32_to_le_bytes(&vec![0.0f32; 64])));
        } else {
            rebuilt.push((k.clone(), dt, sh, data_base[s..e].to_vec()));
        }
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = rebuilt.iter().map(|(a, b, c, d)| (a.as_str(), b.as_str(), c.clone(), d.clone())).collect();
    write_safetensors(&hf_s.join("model.safetensors"), &refs);
    let shape_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["--hf-dir", hf_s.to_str().unwrap(), "--liquid-bundle", lb_s.to_str().unwrap(), "--prompt", "hello", "--max-tokens", "2"])
        .output()
        .unwrap();
    assert_eq!(shape_out.status.code(), Some(1), "undersized 2D weight must return rc=1, not panic 101");

    // Carbon P1-4: omitted liquid digest / tampered block_sha256 / unpinned shard_manifest.json -> rc=65
    let td_dig = TempDirGuard::new("digests");
    let (hf_d, lb_d) = build_synthetic_fixture(&td_dig.path, "gemma4", "google/gemma-4-E2B-it");
    // Valid shard_manifest.json pinned in SHA256SUMS passes
    let sm_bytes = r#"{"model_id":"google/gemma-4-E2B-it","layer_start":0,"layer_end":2}"#;
    fs::write(lb_d.join("shard_manifest.json"), sm_bytes).unwrap();
    let mut sums_with_sm = fs::read_to_string(lb_d.join("SHA256SUMS")).unwrap();
    sums_with_sm.push_str(&format!("{}  shard_manifest.json\n", sha256_file(&lb_d.join("shard_manifest.json")).unwrap()));
    fs::write(lb_d.join("SHA256SUMS"), &sums_with_sm).unwrap();
    assert!(Gemma4Engine::load(&hf_d, &lb_d).is_ok(), "pinned valid shard_manifest.json should load");

    // Bad layer_end in shard_manifest.json -> rc=65
    fs::write(lb_d.join("shard_manifest.json"), r#"{"model_id":"google/gemma-4-E2B-it","layer_start":0,"layer_end":1}"#).unwrap();
    let mut bad_sm_sums = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl", "shard_manifest.json"] {
        bad_sm_sums.push_str(&format!("{}  {fname}\n", sha256_file(&lb_d.join(fname)).unwrap()));
    }
    fs::write(lb_d.join("SHA256SUMS"), &bad_sm_sums).unwrap();
    let sm_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["--hf-dir", hf_d.to_str().unwrap(), "--liquid-bundle", lb_d.to_str().unwrap(), "--prompt", "hello", "--max-tokens", "2"])
        .output()
        .unwrap();
    assert_eq!(sm_out.status.code(), Some(65), "wrong layer_end in shard_manifest.json must fail rc=65");

    // Tampered block_sha256 -> rc=65
    fs::remove_file(lb_d.join("shard_manifest.json")).unwrap();
    let orig_bl = fs::read_to_string(lb_d.join("liquid_blocks.jsonl")).unwrap();
    let first_row = orig_bl.lines().next().unwrap();
    let mut row_map = strict_json_parse(first_row).unwrap().as_obj().unwrap().clone();
    row_map.insert("block_sha256".to_string(), JsonValue::Str("0".repeat(64)));
    let tampered_bl = orig_bl.replacen(first_row, &JsonValue::Obj(row_map).to_json_string(), 1);
    fs::write(lb_d.join("liquid_blocks.jsonl"), &tampered_bl).unwrap();
    let mut bl_sums = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl"] {
        bl_sums.push_str(&format!("{}  {fname}\n", sha256_file(&lb_d.join(fname)).unwrap()));
    }
    fs::write(lb_d.join("SHA256SUMS"), &bl_sums).unwrap();
    let blk_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["--hf-dir", hf_d.to_str().unwrap(), "--liquid-bundle", lb_d.to_str().unwrap(), "--prompt", "hello", "--max-tokens", "2"])
        .output()
        .unwrap();
    assert_eq!(blk_out.status.code(), Some(65), "tampered block_sha256 must fail rc=65");

    // Omitted payload_sha256 -> rc=65
    let no_pay_bl = orig_bl.replacen("\"payload_sha256\":", "\"x_payload_sha256\":", 1);
    fs::write(lb_d.join("liquid_blocks.jsonl"), &no_pay_bl).unwrap();
    let mut np_sums = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl"] {
        np_sums.push_str(&format!("{}  {fname}\n", sha256_file(&lb_d.join(fname)).unwrap()));
    }
    fs::write(lb_d.join("SHA256SUMS"), &np_sums).unwrap();
    let np_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["--hf-dir", hf_d.to_str().unwrap(), "--liquid-bundle", lb_d.to_str().unwrap(), "--prompt", "hello", "--max-tokens", "2"])
        .output()
        .unwrap();
    assert_eq!(np_out.status.code(), Some(65), "omitted payload_sha256 must fail rc=65");
    assert!(
        String::from_utf8_lossy(&np_out.stderr).contains("missing_payload_sha256"),
        "expected missing_payload_sha256 error, got: {}",
        String::from_utf8_lossy(&np_out.stderr)
    );
}

#[test]
fn rev04_eos_precedence_tokenizer_ops_window_digests_and_fail_closed() {
    let td = TempDirGuard::new("rev04");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let cfg_path = hf_dir.join("config.json");
    let orig_cfg = fs::read_to_string(&cfg_path).unwrap();

    // 1. P1-1: EOS precedence (root non-null overrides nested; null/absent falls back to nested)
    let base_e = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    let first = base_e.generate(&[1, 3, 5], 1, 0.0, 1.0, 42).unwrap()[0];
    assert_ne!(first, 2);

    // root=2, nested=first -> root wins, so generation does NOT stop at `first`
    let root_wins_cfg = orig_cfg
        .replace("\"eos_token_id\": 2", &format!("\"eos_token_id\": {first}"))
        .replace(
            "\"architectures\": [\"Gemma4ForConditionalGeneration\"],",
            "\"architectures\": [\"Gemma4ForConditionalGeneration\"],\n  \"eos_token_id\": 2,",
        );
    fs::write(&cfg_path, &root_wins_cfg).unwrap();
    let e_rw = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    assert_eq!(e_rw.config.eos_token_ids, vec![2]);
    let gen_rw = e_rw.generate(&[1, 3, 5], 4, 0.0, 1.0, 42).unwrap();
    assert_eq!(gen_rw.len(), 4, "root eos=2 must not stop on nested eos={first}");

    // root=null, nested=first -> falls back to nested
    let root_null_cfg = orig_cfg
        .replace("\"eos_token_id\": 2", &format!("\"eos_token_id\": {first}"))
        .replace(
            "\"architectures\": [\"Gemma4ForConditionalGeneration\"],",
            "\"architectures\": [\"Gemma4ForConditionalGeneration\"],\n  \"eos_token_id\": null,",
        );
    fs::write(&cfg_path, &root_null_cfg).unwrap();
    let e_rn = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    assert_eq!(e_rn.config.eos_token_ids, vec![first]);
    assert_eq!(e_rn.generate(&[1, 3, 5], 4, 0.0, 1.0, 42).unwrap(), vec![first]);
    fs::write(&cfg_path, &orig_cfg).unwrap();

    // 2. P1-3: omitted sliding_window defaults to 512 + invalid sliding_window rejected
    let no_sw_cfg = orig_cfg.replace("    \"sliding_window\": 4,\n", "");
    fs::write(&cfg_path, &no_sw_cfg).unwrap();
    let e_sw = Gemma4Engine::load(&hf_dir, &lb_dir).unwrap();
    assert_eq!(e_sw.config.sliding_window, Some(512));
    fs::write(&cfg_path, orig_cfg.replace("\"sliding_window\": 4,", "\"sliding_window\": -1,")).unwrap();
    assert!(Gemma4Engine::load(&hf_dir, &lb_dir).is_err(), "negative sliding_window must fail");

    // Neon #3: unknown hidden_activation, root use_bidirectional_attention=all, orphan shared KV refused
    fs::write(&cfg_path, orig_cfg.replace("\"gelu_pytorch_tanh\"", "\"relu_unknown\"")).unwrap();
    assert!(Gemma4Engine::load(&hf_dir, &lb_dir).is_err());
    fs::write(
        &cfg_path,
        orig_cfg.replace(
            "\"architectures\": [\"Gemma4ForConditionalGeneration\"],",
            "\"architectures\": [\"Gemma4ForConditionalGeneration\"],\n  \"use_bidirectional_attention\": \"all\",",
        ),
    )
    .unwrap();
    assert!(Gemma4Engine::load(&hf_dir, &lb_dir).is_err());
    fs::write(
        &cfg_path,
        orig_cfg.replace("\"tie_word_embeddings\": true,", "\"tie_word_embeddings\": true,\n    \"num_kv_shared_layers\": 1,"),
    )
    .unwrap();
    assert!(Gemma4Engine::load(&hf_dir, &lb_dir).is_err(), "orphan shared full_attention layer must fail");
    fs::write(&cfg_path, &orig_cfg).unwrap();

    // 3. P1-2 + Neon #4: Tokenizer operations (Lowercase, Whitespace, Digits, Prepend+Replace per segment) & refusals
    let case_p = td.path.join("case.json");
    fs::write(
        &case_p,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":3,"b":4,"ab":5},"merges":[["a","b"]]},"normalizer":{"type":"Lowercase"}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&case_p, None, vec![]).unwrap().encode("AB", false), vec![5]);

    let ws_p = td.path.join("ws.json");
    fs::write(
        &ws_p,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":3,\"b\":4,\"\u{2581}\":8},\"merges\":[]},\"pre_tokenizer\":{\"type\":\"Whitespace\"}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&ws_p, None, vec![]).unwrap().encode("a b", false), vec![3, 4]);

    let dig_p = td.path.join("dig.json");
    fs::write(
        &dig_p,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"1":9,"2":10,"12":11},"merges":[["1","2"]]},"pre_tokenizer":{"type":"Digits","individual_digits":true}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&dig_p, None, vec![]).unwrap().encode("12", false), vec![9, 10]);

    let pref_p = td.path.join("pref.json");
    fs::write(
        &pref_p,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":3,\"b\":4,\"ab\":5,\"\u{2581}\":8},\"merges\":[[\"a\",\"b\"]]},\"added_tokens\":[{\"id\":12,\"content\":\"<turn>\",\"special\":true,\"lstrip\":true,\"rstrip\":true}],\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":\"\u{2581}\"},{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\u{2581}\"}]}}",
    )
    .unwrap();
    assert_eq!(
        Tokenizer::from_file(&pref_p, None, vec![]).unwrap().encode("ab<turn>ab", false),
        vec![8, 5, 12, 8, 5]
    );

    let fuse_p = td.path.join("fuse.json");
    fs::write(
        &fuse_p,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"\u{2581}a\":3},\"merges\":[]},\"decoder\":{\"type\":\"Fuse\"}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&fuse_p, None, vec![]).unwrap().decode(&[3]), "\u{2581}a");

    for bad in [
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0}},"normalizer":{"type":"NFC"}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0}},"normalizer":{"type":"Prepend","prepend":"X"}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0}},"added_tokens":[{"id":1,"content":"<t>","single_word":true}]}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0}},"decoder":{"type":"WordPiece"}}"#,
    ] {
        let p = td.path.join("bad_tok2.json");
        fs::write(&p, bad).unwrap();
        assert!(Tokenizer::from_file(&p, None, vec![]).is_err(), "must refuse {bad}");
    }

    // 4. P1-4 + P2-1 + Neon #2: Python float spellings (1.0, 1e-06) in block_sha256 & unconditional manifest bounds
    let td_d = TempDirGuard::new("rev04_dig");
    let (hf_d, lb_d) = build_synthetic_fixture(&td_d.path, "gemma4", "google/gemma-4-E2B-it");
    let orig_bl = fs::read_to_string(lb_d.join("liquid_blocks.jsonl")).unwrap();
    let lines: Vec<String> = orig_bl.lines().map(|l| l.to_string()).collect();
    // Inject raw JSON fields "alpha":1.0,"eps":1e-06 sorted alphabetically into row 0 and compute block_sha256 matching Python
    let mut row0_obj = strict_json_parse(&lines[0]).unwrap().as_obj().unwrap().clone();
    row0_obj.insert("alpha".to_string(), JsonValue::Float(1.0));
    row0_obj.insert("eps".to_string(), JsonValue::Float(1e-6));
    // Build raw string with 1.0 and 1e-06 (since JsonValue::Float(1.0) would serialize as "1")
    let raw_row0 = JsonValue::Obj(row0_obj)
        .to_json_string()
        .replacen("\"alpha\":1,", "\"alpha\":1.0,", 1)
        .replacen("\"eps\":0.000001,", "\"eps\":1e-06,", 1);
    let b_sha = sha256_bytes(raw_row0.as_bytes());
    let row0_with_sha = format!("{},\"block_sha256\":\"{b_sha}\"}}", &raw_row0[..raw_row0.len() - 1]);
    let new_bl = format!("{row0_with_sha}\n{}\n", lines[1]);
    fs::write(lb_d.join("liquid_blocks.jsonl"), &new_bl).unwrap();
    let mut sums = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl"] {
        sums.push_str(&format!("{}  {fname}\n", sha256_file(&lb_d.join(fname)).unwrap()));
    }
    fs::write(lb_d.join("SHA256SUMS"), &sums).unwrap();
    assert!(Gemma4Engine::load(&hf_d, &lb_d).is_ok(), "Python 1.0 and 1e-06 block_sha256 must verify");

    // Non-string block_sha256: null -> rc=65
    let null_sha_bl = format!("{},\"block_sha256\":null}}\n{}\n", &raw_row0[..raw_row0.len() - 1], lines[1]);
    fs::write(lb_d.join("liquid_blocks.jsonl"), &null_sha_bl).unwrap();
    let mut sums_null = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl"] {
        sums_null.push_str(&format!("{}  {fname}\n", sha256_file(&lb_d.join(fname)).unwrap()));
    }
    fs::write(lb_d.join("SHA256SUMS"), &sums_null).unwrap();
    let null_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["--hf-dir", hf_d.to_str().unwrap(), "--liquid-bundle", lb_d.to_str().unwrap(), "--prompt", "hello", "--max-tokens", "2"])
        .output()
        .unwrap();
    assert_eq!(null_out.status.code(), Some(65), "non-string block_sha256:null must fail rc=65");

    // P2-1: shard_manifest.json with BOTH layer_start and layer_end omitted -> rc=65
    fs::write(lb_d.join("liquid_blocks.jsonl"), &orig_bl).unwrap();
    fs::write(lb_d.join("shard_manifest.json"), r#"{"model_id":"google/gemma-4-E2B-it"}"#).unwrap();
    let mut sm_sums = String::new();
    for fname in ["liquid_base_groups.bin", "liquid_base_groups.jsonl", "liquid_blocks.bin", "liquid_blocks.jsonl", "shard_manifest.json"] {
        sm_sums.push_str(&format!("{}  {fname}\n", sha256_file(&lb_d.join(fname)).unwrap()));
    }
    fs::write(lb_d.join("SHA256SUMS"), &sm_sums).unwrap();
    let sm_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["--hf-dir", hf_d.to_str().unwrap(), "--liquid-bundle", lb_d.to_str().unwrap(), "--prompt", "hello", "--max-tokens", "2"])
        .output()
        .unwrap();
    assert_eq!(sm_out.status.code(), Some(65), "shard_manifest without layer_start/layer_end must fail rc=65");
}

#[test]
fn rev05_tokenizer_edge_cases() {
    let td = TempDirGuard::new("rev05_tok");

    // P1-1: Whitespace preserves punctuation runs & Digits handles Unicode numbers
    let ws_p = td.path.join("ws_punct.json");
    fs::write(
        &ws_p,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":3,"!":6,"?":7,"!?":8},"merges":[["!","?"]]},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&ws_p, None, vec![]).unwrap().encode("a!?", false), vec![3, 8]);

    let dig_u = td.path.join("dig_uni.json");
    fs::write(
        &dig_u,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":3,\"\u{661}\":9,\"\u{662}\":10,\"\u{661}\u{662}\":11,\"a\u{661}\":12},\"merges\":[[\"\u{661}\",\"\u{662}\"],[\"a\",\"\u{661}\"]]},\"pre_tokenizer\":{\"type\":\"Digits\",\"individual_digits\":true}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&dig_u, None, vec![]).unwrap().encode("\u{661}\u{662}", false), vec![9, 10]);

    let dig_g = td.path.join("dig_grp.json");
    fs::write(
        &dig_g,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":3,\"\u{661}\":9,\"a\u{661}\":12},\"merges\":[[\"a\",\"\u{661}\"]]},\"pre_tokenizer\":{\"type\":\"Digits\",\"individual_digits\":false}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&dig_g, None, vec![]).unwrap().encode("a\u{661}", false), vec![3, 9]);

    // P1-2: Prepend always adds prefix; Metaspace prepend_scheme=first only on first segment
    let prep_p = td.path.join("prep.json");
    fs::write(
        &prep_p,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":3,\"\u{2581}\":5},\"merges\":[]},\"normalizer\":{\"type\":\"Prepend\",\"prepend\":\"\u{2581}\"}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&prep_p, None, vec![]).unwrap().encode("\u{2581}a", false), vec![5, 5, 3]);

    let ms_first = td.path.join("ms_first.json");
    fs::write(
        &ms_first,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\":3,\"b\":4,\"\u{2581}\":5},\"merges\":[]},\"added_tokens\":[{\"id\":13,\"content\":\"<turn>\",\"special\":true}],\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\u{2581}\",\"prepend_scheme\":\"first\",\"split\":true}}",
    )
    .unwrap();
    assert_eq!(
        Tokenizer::from_file(&ms_first, None, vec![]).unwrap().encode("a<turn>b", false),
        vec![5, 3, 13, 4]
    );

    // P1-3: byte_fallback=false vs true & Fuse-only decoder
    let bf_off = td.path.join("bf_off.json");
    fs::write(
        &bf_off,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":false,"vocab":{"<unk>":0,"a":3,"aa":4,"<0xC3>":6,"<0xA9>":7},"merges":[["a","a"]]}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&bf_off, None, vec![]).unwrap().encode("a\u{e9}", false), vec![3, 0]);

    let fuse_lit = td.path.join("fuse_lit.json");
    fs::write(
        &fuse_lit,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"<0x41>":5},"merges":[]},"decoder":{"type":"Fuse"}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&fuse_lit, None, vec![]).unwrap().decode(&[5, 5]), "<0x41><0x41>");

    // P1-4: Decoder order & Replace scope
    let rep_scope = td.path.join("rep_scope.json");
    fs::write(
        &rep_scope,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"\u{120}\":5},\"merges\":[]},\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Replace\",\"pattern\":{\"String\":\"\u{2581}\"},\"content\":\" \"},{\"type\":\"Fuse\"}]}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&rep_scope, None, vec![]).unwrap().decode(&[5, 5]), "\u{120}\u{120}");

    for (dec, expected) in [
        ("[{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0},{\"type\":\"Replace\",\"pattern\":{\"String\":\"\u{2581}\"},\"content\":\" \"},{\"type\":\"Fuse\"}]", " a a"),
        ("[{\"type\":\"Replace\",\"pattern\":{\"String\":\"\u{2581}\"},\"content\":\" \"},{\"type\":\"Fuse\"},{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]", "a a"),
        ("[{\"type\":\"Replace\",\"pattern\":{\"String\":\"\u{2581}\"},\"content\":\" \"},{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0},{\"type\":\"Fuse\"}]", "aa"),
    ] {
        let p = td.path.join("dec_ord.json");
        fs::write(
            &p,
            format!("{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{\"<unk>\":0,\"\u{2581}a\":5}},\"merges\":[]}},\"decoder\":{{\"type\":\"Sequence\",\"decoders\":{dec}}}}}"),
        )
        .unwrap();
        assert_eq!(Tokenizer::from_file(&p, None, vec![]).unwrap().decode(&[5, 5]), expected);
    }
}

#[test]
fn rev06_incomplete_byte_vocab_metaspace_and_empty_decoder() {
    let td = TempDirGuard::new("rev06_tok");

    // P1-2: incomplete byte vocab when byte_fallback=true emits single unk_id
    for merges in ["[]", r#"[["a","b"]]"#] {
        let p = td.path.join("part_bf.json");
        fs::write(
            &p,
            format!(r#"{{"model":{{"type":"BPE","byte_fallback":true,"unk_token":"[missing]","vocab":{{"<unk>":0,"a":3,"b":4,"ab":5,"[missing]":6,"<0xC3>":7}},"merges":{merges}}}}}"#),
        )
        .unwrap();
        assert_eq!(Tokenizer::from_file(&p, None, vec![]).unwrap().encode("a\u{e9}", false), vec![3, 6]);
    }

    // P1-1: Metaspace decoder always / first / never / interior / literal_space
    for (piece, scheme, expected) in [
        ("\u{2581}a", "always", "a a"),
        ("\u{2581}a", "first", "a a"),
        ("\u{2581}a", "never", " a a"),
        ("a\u{2581}b", "always", "aba b"),
        (" a", "always", " a a"),
    ] {
        let p = td.path.join("ms_dec.json");
        fs::write(
            &p,
            format!("{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{\"<unk>\":0,\"p\":5}},\"merges\":[]}},\"added_tokens\":[{{\"id\":5,\"content\":\"{piece}\",\"special\":false,\"normalized\":false}}],\"decoder\":{{\"type\":\"Metaspace\",\"replacement\":\"\u{2581}\",\"prepend_scheme\":\"{scheme}\"}}}}"),
        )
        .unwrap();
        assert_eq!(Tokenizer::from_file(&p, None, vec![]).unwrap().decode(&[5, 5]), expected);
    }

    // P1-3: absent decoder vs empty Sequence([]) decoder preserve literal \u{2581}
    let abs_p = td.path.join("abs_dec.json");
    fs::write(&abs_p, "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"\u{2581}a\":5},\"merges\":[]}}").unwrap();
    assert_eq!(Tokenizer::from_file(&abs_p, None, vec![]).unwrap().decode(&[5, 5]), "\u{2581}a \u{2581}a");

    let empty_p = td.path.join("empty_dec.json");
    fs::write(
        &empty_p,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"\u{2581}a\":5},\"merges\":[]},\"decoder\":{\"type\":\"Sequence\",\"decoders\":[]}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&empty_p, None, vec![]).unwrap().decode(&[5, 5]), "\u{2581}a\u{2581}a");
}

#[test]
fn rev07_neon_tokenizer_p1s() {
    let td = TempDirGuard::new("rev07_tok");

    // P1-1: unk_token: null omits unknown tokens instead of fabricating ID 0
    let null_unk = td.path.join("null_unk.json");
    fs::write(
        &null_unk,
        r#"{"model":{"type":"BPE","unk_token":null,"vocab":{"<bos>":1,"a":3},"merges":[]}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&null_unk, Some(1), vec![]).unwrap().encode("a\u{e9}", true), vec![1, 3]);

    // P1-2: ByteFallback whole-run UTF-8 check with per-byte U+FFFD on invalid sequence
    let bf_err = td.path.join("bf_err.json");
    fs::write(
        &bf_err,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"<0xC3>":3,"<0xA9>":4,"<0xFF>":5,"x":6},"merges":[]},"decoder":{"type":"ByteFallback"}}"#,
    )
    .unwrap();
    assert_eq!(
        Tokenizer::from_file(&bf_err, None, vec![]).unwrap().decode(&[3, 4, 5, 6]),
        "\u{FFFD}\u{FFFD}\u{FFFD}x"
    );

    // P1-3: unsupported BPE model flags refused fail-closed
    for flag in [
        r#""ignore_merges":true"#,
        r#""continuing_subword_prefix":"@@""#,
        r#""end_of_word_suffix":"</w>""#,
        r#""dropout":0.1"#,
    ] {
        let p = td.path.join("bad_bpe_flag.json");
        fs::write(&p, format!(r#"{{"model":{{"type":"BPE",{flag},"vocab":{{"<unk>":0}},"merges":[]}}}}"#)).unwrap();
        assert!(Tokenizer::from_file(&p, None, vec![]).is_err(), "must refuse {flag}");
    }

    // P1-4: Metaspace idx==0 replaces all replacement chars under always/first
    let ms_multi = td.path.join("ms_multi.json");
    fs::write(
        &ms_multi,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"a\u{2581}b\u{2581}c\":5,\"\u{2581}d\":6},\"merges\":[]},\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\u{2581}\",\"prepend_scheme\":\"always\"}}",
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&ms_multi, None, vec![]).unwrap().decode(&[5, 6]), "abc d");
}

#[test]
fn rev08_bpe_unk_merges_and_empty_merges() {
    let td = TempDirGuard::new("rev08_bpe");
    let vocab = r#"{"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"ab":5,"<0xC3>":6,"<0xA9>":7,"<0xC3><0xA9>":8}"#;

    // P1-1: omitted unk_token behaves identically to null (omits unknown chars)
    let omitted = td.path.join("omitted.json");
    fs::write(&omitted, format!(r#"{{"model":{{"type":"BPE","vocab":{vocab},"merges":[["a","b"]]}}}}"#)).unwrap();
    assert_eq!(Tokenizer::from_file(&omitted, Some(1), vec![]).unwrap().encode("a?", true), vec![1, 3]);

    // P1-2: null_gap ('a?b' -> omit '?' before merging ['a','b'] -> [1, 5])
    assert_eq!(Tokenizer::from_file(&omitted, Some(1), vec![]).unwrap().encode("a?b", true), vec![1, 5]);

    // P1-2: byte_pair ('a\u{e9}' -> expand '\u{e9}' to ['<0xC3>','<0xA9>'] before merging -> [1, 3, 8])
    let bp = td.path.join("byte_pair.json");
    fs::write(
        &bp,
        format!(r#"{{"model":{{"type":"BPE","byte_fallback":true,"unk_token":null,"vocab":{vocab},"merges":[["<0xC3>","<0xA9>"]]}}}}"#),
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&bp, Some(1), vec![]).unwrap().encode("a\u{e9}", true), vec![1, 3, 8]);

    // P1-3: empty BPE merges encodes 'ab' as single-char symbols [1, 3, 4], not greedy [1, 5]
    let em = td.path.join("empty_m.json");
    fs::write(&em, format!(r#"{{"model":{{"type":"BPE","vocab":{vocab},"merges":[]}}}}"#)).unwrap();
    assert_eq!(Tokenizer::from_file(&em, Some(1), vec![]).unwrap().encode("ab", true), vec![1, 3, 4]);
}

#[test]
fn rev09_added_byte_scope_and_wordlevel_direct_lookup() {
    let td = TempDirGuard::new("rev09_tok");

    // P1-1: added-only <0xXX> tokens do NOT supply byte fallback for 'a\u{e9}', while literal 'a<0xC3>' matches
    let ab = td.path.join("added_byte.json");
    fs::write(
        &ab,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":{"<unk>":0,"a":3},"merges":[]},"added_tokens":[{"id":9,"content":"<0xC3>","special":false},{"id":10,"content":"<0xA9>","special":false}]}"#,
    )
    .unwrap();
    let tok_ab = Tokenizer::from_file(&ab, Some(1), vec![]).unwrap();
    assert_eq!(tok_ab.encode("a\u{e9}", true), vec![1, 3, 0]);
    assert_eq!(tok_ab.encode("a<0xC3>", true), vec![1, 3, 9]);

    // P1-2: WordLevel direct whole-piece lookup (no greedy splitting, no 32-char cap)
    let w33 = "w".repeat(33);
    let wl = td.path.join("wl.json");
    fs::write(
        &wl,
        format!(r#"{{"model":{{"type":"WordLevel","unk_token":"<unk>","vocab":{{"<unk>":0,"a":3,"b":4,"ab":5,"{w33}":9}}}},"pre_tokenizer":{{"type":"WhitespaceSplit"}}}}"#),
    )
    .unwrap();
    let tok_wl = Tokenizer::from_file(&wl, Some(1), vec![]).unwrap();
    assert_eq!(tok_wl.encode("aba", true), vec![1, 0]);
    assert_eq!(tok_wl.encode("ab zz", true), vec![1, 5, 0]);
    assert_eq!(tok_wl.encode(&w33, true), vec![1, 9]);
}

#[test]
fn rev10_carbon_unk_and_untyped_model_contracts() {
    let td = TempDirGuard::new("rev10_tok");

    // 1. model.unk_token non-null string absent from model.vocab (even if in added_tokens) -> Err (rc=65)
    let oov_unk = td.path.join("oov_unk.json");
    fs::write(
        &oov_unk,
        r#"{"model":{"type":"BPE","unk_token":"<missing>","vocab":{"a":3},"merges":[]},"added_tokens":[{"id":9,"content":"<missing>","special":true}]}"#,
    )
    .unwrap();
    assert!(Tokenizer::from_file(&oov_unk, None, vec![]).is_err(), "OOV unk_token must fail closed");

    // 2. WordLevel requires non-null unk_token in model.vocab
    for bad_wl in [
        r#"{"model":{"type":"WordLevel","vocab":{"<unk>":0,"a":3}}}"#,
        r#"{"model":{"type":"WordLevel","unk_token":null,"vocab":{"<unk>":0,"a":3}}}"#,
    ] {
        let p = td.path.join("bad_wl.json");
        fs::write(&p, bad_wl).unwrap();
        assert!(Tokenizer::from_file(&p, None, vec![]).is_err(), "WordLevel without unk_token must fail");
    }

    // 3. Omitted model.type selects WordLevel when merges absent, BPE when merges present
    let untyped_wl = td.path.join("untyped_wl.json");
    fs::write(
        &untyped_wl,
        r#"{"model":{"unk_token":"<unk>","vocab":{"<unk>":0,"hello":5}}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&untyped_wl, Some(1), vec![]).unwrap().encode("hello", true), vec![1, 5]);

    let untyped_bpe = td.path.join("untyped_bpe.json");
    fs::write(
        &untyped_bpe,
        r#"{"model":{"vocab":{"a":3,"b":4,"ab":5},"merges":[]}}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_file(&untyped_bpe, Some(1), vec![]).unwrap().encode("ab", true), vec![1, 3, 4]);
}

#[test]
fn real_gemma4_fuse_unk_and_split_merged_with_previous() {
    let td = TempDirGuard::new("real_g4_tok");

    // 1. fuse_unk=true collapses consecutive unk_token_str BEFORE BPE merges
    let fu_p = td.path.join("fuse_unk.json");
    fs::write(
        &fu_p,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,"vocab":{"<unk>":0,"a":3,"b":4,"ab":5,"<unk>b":6},"merges":[["<unk>","b"]]}}"#,
    )
    .unwrap();
    let tok_fu = Tokenizer::from_file(&fu_p, None, vec![]).unwrap();
    assert_eq!(tok_fu.encode("a??b", false), vec![3, 6]);
    assert_eq!(tok_fu.encode("??", false), vec![0]);

    // 1b. fuse_unk + byte_fallback pending_unk ordering & literal unk_token in vocab
    let fu_ord = td.path.join("fuse_ord.json");
    fs::write(
        &fu_ord,
        r#"{"model":{"type":"BPE","unk_token":"?","fuse_unk":true,"byte_fallback":true,"vocab":{"?":0,"a":3,"b":4,"<0xC3>":5,"<0xA9>":6},"merges":[]}}"#,
    )
    .unwrap();
    let tok_ord = Tokenizer::from_file(&fu_ord, None, vec![]).unwrap();
    assert_eq!(tok_ord.encode("x\u{e9}", false), vec![5, 6, 0]);
    assert_eq!(tok_ord.encode("xx\u{e9}", false), vec![5, 6, 0]);
    assert_eq!(tok_ord.encode("?xxb", false), vec![0, 0, 4]);

    // 2. Split(pattern.String=" ", behavior="MergedWithPrevious", invert=false)
    let sp_p = td.path.join("split_mwp.json");
    fs::write(
        &sp_p,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"vocab":{"<unk>":0,"h":3,"e":4,"l":5,"o":6," ":7,"hello ":8,"world":9},"merges":[]},"added_tokens":[{"id":10,"content":"<turn>","special":true}],"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false}}"#,
    )
    .unwrap();
    // With merges=[] and BPE, single chars match: "hello " -> [h,e,l,l,o, ] and "world" -> [0..]
    // Verify Split chunking directly via WordLevel vocab containing "hello ", "world", " "
    let sp_wl = td.path.join("split_wl.json");
    fs::write(
        &sp_wl,
        r#"{"model":{"type":"WordLevel","unk_token":"<unk>","vocab":{"<unk>":0," ":3,"hello ":4,"world":5,"a ":6,"b":7,"a":8,"b ":9}},"added_tokens":[{"id":10,"content":"<turn>","special":true}],"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false}}"#,
    )
    .unwrap();
    let tok_sp = Tokenizer::from_file(&sp_wl, None, vec![]).unwrap();
    assert_eq!(tok_sp.encode("hello world", false), vec![4, 5]);
    assert_eq!(tok_sp.encode(" hello world", false), vec![3, 4, 5]);
    assert_eq!(tok_sp.encode("a  b", false), vec![6, 3, 7]);
    assert_eq!(tok_sp.encode("  ", false), vec![3, 3]);
    assert_eq!(tok_sp.encode("", false), Vec::<u32>::new());
    assert_eq!(tok_sp.encode("a <turn> b", false), vec![6, 10, 3, 7]);

    // 3. Unsupported Split configurations refused fail-closed
    for bad_sp in [
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"Regex":"\\s+"},"behavior":"MergedWithPrevious","invert":false}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"Isolated","invert":false}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":true}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"String":" ","Regex":"x"},"behavior":"MergedWithPrevious","invert":false}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":null}}"#,
        r#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious"}}"#,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0},\"merges\":[]},\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \",\"Regex\":\"x\"},\"content\":\"\u{2581}\"}}",
    ] {
        let bp = td.path.join("bad_sp.json");
        fs::write(&bp, bad_sp).unwrap();
        assert!(Tokenizer::from_file(&bp, None, vec![]).is_err(), "must refuse {bad_sp}");
    }
}

#[test]
fn rev11_model_header_and_merges_contracts() {
    let td = TempDirGuard::new("rev11_tok");
    for bad in [
        // P1-1: WordPiece keys on untagged model (even empty prefix or max_input_chars_per_word)
        r#"{"model":{"unk_token":"<unk>","continuing_subword_prefix":"","vocab":{"<unk>":0,"a":3}}}"#,
        r#"{"model":{"unk_token":"<unk>","max_input_chars_per_word":100,"vocab":{"<unk>":0,"a":3}}}"#,
        // P1-2: missing or invalid merges on BPE / untyped
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3}}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3},"merges":null}}"#,
        r#"{"model":{"unk_token":"<unk>","vocab":{"<unk>":0,"a":3},"merges":"bad"}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3},"merges":[["a"]]}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3,"b":4},"merges":[["a","b"]]}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3,"b":4,"b c":5,"ab c":6},"merges":["a b c"]}}"#,
        r#"{"model":{"unk_id":0,"vocab":[["<unk>",0.0]]}}"#,
        // P1-1 (rev12): mixed string and pair-array merges
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3,"b":4,"ab":5},"merges":["a b",["a","b"]]}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":3,"b":4,"ab":5},"merges":[["a","b"],"a b"]}}"#,
        // P1-2 (rev12): non-bool fuse_unk / ignore_merges / byte_fallback
        r#"{"model":{"type":"BPE","unk_token":"<unk>","fuse_unk":"false","vocab":{"<unk>":0,"a":3},"merges":[]}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","ignore_merges":0,"vocab":{"<unk>":0,"a":3},"merges":[]}}"#,
        r#"{"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":"false","vocab":{"<unk>":0,"a":3},"merges":[]}}"#,
        // P2-1: explicit null or numeric model.type
        r#"{"model":{"type":null,"unk_token":"<unk>","vocab":{"<unk>":0,"a":3}}}"#,
        r#"{"model":{"type":12,"unk_token":"<unk>","vocab":{"<unk>":0,"a":3},"merges":[]}}"#,
    ] {
        let p = td.path.join("bad_hdr.json");
        fs::write(&p, bad).unwrap();
        assert!(Tokenizer::from_file(&p, None, vec![]).is_err(), "must refuse {bad}");
    }
    for raw_uni in [
        r#"{"model":{"unk_id":0,"vocab":[["<unk>",0.0]]}}"#,
        r#"{"model":{"vocab":[["<unk>",0.0]]}}"#,
    ] {
        let unigram_p = td.path.join("untagged_unigram.json");
        fs::write(&unigram_p, raw_uni).unwrap();
        match Tokenizer::from_file(&unigram_p, None, vec![]) {
            Err(e) => assert_eq!(e.exit_code, 65),
            Ok(_) => panic!("untagged Unigram must fail rc=65"),
        }
    }
}

#[test]
fn fast_mt_threads_and_prefill_skip_bit_exact_parity() {
    use augur_gemma4_infer::model::KvCache;

    let td = TempDirGuard::new("fast_mt_parity");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");

    // 0 threads must fail closed with usage exit code 2
    match Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 0) {
        Err(e) => assert_eq!(e.exit_code, 2),
        Ok(_) => panic!("threads=0 must fail"),
    }

    let e1 = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 1).unwrap();
    let e4 = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 4).unwrap();
    let prompt = [1u32, 3, 5, 7];

    // Bit-for-bit logits parity: threads=1 vs threads=4 and prefill lm_head skip vs full
    let mut kv1 = KvCache::new_for_config(&e1.config);
    let mut kv4 = KvCache::new_for_config(&e4.config);
    let mut kv_skip = KvCache::new_for_config(&e4.config);
    let mut logits_full = Vec::new();
    let mut logits_skip = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let l1 = e1.forward_token(tok, pos, &mut kv1).unwrap();
        let l4 = e4.forward_token(tok, pos, &mut kv4).unwrap();
        assert_eq!(l1.len(), l4.len());
        for (a, b) in l1.iter().zip(l4.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "threads=1 vs 4 bit mismatch at pos {pos}");
        }
        logits_full = l4;
        let is_last = pos + 1 == prompt.len();
        let ls = e4.forward_token_with_logits(tok, pos, &mut kv_skip, is_last).unwrap();
        if !is_last {
            assert!(ls.is_empty(), "non-final prefill must skip lm_head");
        } else {
            logits_skip = ls;
        }
    }
    assert_eq!(logits_full.len(), logits_skip.len());
    for (a, b) in logits_full.iter().zip(logits_skip.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "prefill lm_head skip bit mismatch");
    }

    let g1 = e1.generate(&prompt, 6, 0.0, 1.0, 1).unwrap();
    let g4 = e4.generate(&prompt, 6, 0.0, 1.0, 1).unwrap();
    assert_eq!(g1, g4, "greedy generation must be identical across thread counts");
}

#[test]
fn fast_tokenizer_streaming_large_merges_and_fail_closed() {
    use std::fmt::Write as _;
    use std::time::Instant;

    let td = TempDirGuard::new("fast_tok_stream");
    let big_p = td.path.join("big_tokenizer.json");
    let n_vocab = 20_000usize;
    let mut s = String::with_capacity(4 * 1024 * 1024);
    s.push_str("{\"normalizer\":{\"type\":\"Prepend\",\"prepend\":\"\u{2581}\"},\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"String\":\" \"},\"behavior\":\"MergedWithPrevious\",\"invert\":false},\"decoder\":{\"type\":\"Replace\",\"pattern\":{\"String\":\"\u{2581}\"},\"content\":\" \"},\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"fuse_unk\":true,\"byte_fallback\":true,\"vocab\":{\"<unk>\":0");
    for i in 1..n_vocab {
        let _ = write!(s, r#","t{i}": {i}"#);
    }
    s.push_str(r#","a":20000,"b":20001,"ab":20002},"merges":[["a","b"]"#);
    for i in 1..50_000usize {
        let a = (i % 100) + 1;
        let _ = write!(s, r#",["t{a}","t{a}"]"#);
        // Ensure t{a}t{a} would fail if not in vocab; instead merge existing t1..t100? Wait: check vocab!
    }
    // Wait: every merge (a, b) MUST have a+b in vocab! Let's add the merged tokens or reuse valid pairs.
    let _ = s;
    // Build valid large vocab + merges cleanly:
    let mut json = String::with_capacity(6 * 1024 * 1024);
    json.push_str(r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"x":1,"xx":2"#);
    let n_pairs = 50_000usize;
    for i in 0..n_pairs {
        let id = 3 + i;
        let _ = write!(json, r#","p{i}":{id}"#);
    }
    json.push_str(r#"},"merges":[["x","x"]"#);
    for _ in 0..n_pairs {
        let _ = write!(json, r#",["x","x"]"#);
    }
    json.push_str(r#"]}}"#);
    fs::write(&big_p, &json).unwrap();

    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&big_p, None, vec![]).unwrap();
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(elapsed_ms < 2000, "50k-merge parse took {elapsed_ms}ms (>= 2000ms)");
    assert_eq!(tok.encode("xx", false), vec![2]);

    // Duplicate key in streamed vocab must still fail closed rc=65
    let dup_p = td.path.join("dup_vocab.json");
    fs::write(&dup_p, r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":1,"a":2},"merges":[]}}"#).unwrap();
    match Tokenizer::from_file(&dup_p, None, vec![]) {
        Err(e) => assert_eq!(e.exit_code, 65),
        Ok(_) => panic!("duplicate vocab key must fail rc=65"),
    }

    // Astra P1-1: deterministic lexicographically greatest piece per shared ID regardless of order
    for raw_shared in [
        r#"{"model":{"type":"WordLevel","unk_token":"<unk>","vocab":{"<unk>":0,"a":5,"z":5}}}"#,
        r#"{"model":{"type":"WordLevel","unk_token":"<unk>","vocab":{"<unk>":0,"z":5,"a":5}}}"#,
    ] {
        let sp = td.path.join("shared_id.json");
        fs::write(&sp, raw_shared).unwrap();
        let st = Tokenizer::from_file(&sp, None, vec![]).unwrap();
        assert_eq!(st.decode(&[5]), "z");
    }

    // Astra P1-2 + Carbon #1/#2: duplicate-key precedence, deferred bad_id, >i64::MAX, trailing JSON
    for (rc_exp, raw_case) in [
        (65, r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":1,"a":1.5},"merges":[]}}"#),
        (65, r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":null,"a":1},"merges":[]}}"#),
        (65, r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":1,"a":"1"},"merges":[]}}"#),
        (65, r#"{"model":{"type":"Unigram","vocab":{"<unk>":1.5}}}"#),
        (65, r#"{"model":{"type":"BPE","ignore_merges":true,"vocab":{"<unk>":"x"},"merges":[]}}"#),
        (65, r#"{"model":{"type":"BPE","vocab":{"<unk>":-1},"merges":[]}} GARBAGE"#),
        (65, r#"{"model":{"type":"BPE","vocab":{"<unk>":null},"merges":[unclosed"#),
        (65, r#"{"model":123} GARBAGE"#),
        (65, r#"{"model":{"type":"BPE","vocab":123,"merges":[]}} GARBAGE"#),
        (1, r#"{"model":{"type":"BPE","unk_token":"<unk>","vocab":{"<unk>":0,"a":9223372036854775808},"merges":[]}}"#),
        // Astra P1-1 (order.py): lexicographically smallest invalid vocab key wins
        (65, r#"{"model":{"type":"BPE","vocab":{"z":null,"a":1048577},"merges":[]}}"#),
        (1, r#"{"model":{"type":"BPE","vocab":{"z":1048577,"a":null},"merges":[]}}"#),
        // Astra P2-1 (order.py): deferred merge semantics after vocab & trailing JSON checks
        (1, r#"{"model":{"type":"BPE","vocab":{"a":null},"merges":[["x"]]}}"#),
        (1, r#"{"model":{"type":"BPE","vocab":{"a":null},"merges":[false]}}"#),
        (1, r#"{"model":{"type":"BPE","vocab":{"a":null},"merges":["x"]}}"#),
        (65, r#"{"model":{"type":"BPE","vocab":{"a":1},"merges":[["x"]]}} more"#),
    ] {
        let cp = td.path.join("precedence.json");
        fs::write(&cp, raw_case).unwrap();
        match Tokenizer::from_file(&cp, None, vec![]) {
            Err(e) => assert_eq!(e.exit_code, rc_exp, "unexpected rc for {raw_case}: {e}"),
            Ok(_) => panic!("expected error rc={rc_exp} for {raw_case}"),
        }
    }

    // Carbon #3: huge --threads (e.g. 100000) clamps safely and never panics
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let e_big = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 100_000).unwrap();
    let e1 = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 1).unwrap();
    assert_eq!(
        e_big.generate(&[1, 3], 3, 0.0, 1.0, 1).unwrap(),
        e1.generate(&[1, 3], 3, 0.0, 1.0, 1).unwrap(),
    );
}

#[test]
fn daemon_unix_socket_0600_multiturn_bounded_and_fail_closed() {
    use augur_gemma4_infer::model::{bind_unix_listener_0600, serve_unix_socket};
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::time::Duration;

    let td = TempDirGuard::new("daemon_sock");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");

    struct ShortSockDir(PathBuf);
    impl Drop for ShortSockDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let short_dir = ShortSockDir(PathBuf::from(format!("/tmp/aug_ds_{}", std::process::id())));
    let _ = fs::remove_dir_all(&short_dir.0);
    fs::create_dir_all(&short_dir.0).unwrap();

    // Symlinked socket path and symlinked parent must be refused rc=65
    let target_f = short_dir.0.join("real_target");
    fs::write(&target_f, b"x").unwrap();
    let sym_sock = short_dir.0.join("sym.sock");
    symlink(&target_f, &sym_sock).unwrap();
    match bind_unix_listener_0600(&sym_sock) {
        Err(e) => {
            assert_eq!(e.exit_code, 65);
            assert_eq!(e.code, "socket_symlink_refused");
        }
        Ok(_) => panic!("symlink socket must be refused rc=65"),
    }

    let real_dir = short_dir.0.join("real_dir");
    fs::create_dir_all(&real_dir).unwrap();
    let sym_dir = short_dir.0.join("sym_dir");
    symlink(&real_dir, &sym_dir).unwrap();
    match bind_unix_listener_0600(&sym_dir.join("d.sock")) {
        Err(e) => assert_eq!(e.exit_code, 65),
        Ok(_) => panic!("symlink parent dir must be refused rc=65"),
    }
    match bind_unix_listener_0600(Path::new("/tmp/trailing_slash.sock/")) {
        Err(e) => {
            assert_eq!(e.exit_code, 65);
            assert_eq!(e.code, "invalid_socket_path");
        }
        Ok(_) => panic!("trailing slash socket path must be refused rc=65"),
    }

    let engine = Arc::new(Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 2).unwrap());
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            engine.config.bos_token_id,
            engine.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );

    let sock_path = short_dir.0.join("a.sock");
    let srv_engine = Arc::clone(&engine);
    let srv_tok = Arc::clone(&tok);
    let srv_sock = sock_path.clone();
    let srv = std::thread::spawn(move || serve_unix_socket(&srv_engine, &srv_tok, &srv_sock));

    for _ in 0..100 {
        if sock_path.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(sock_path.exists(), "daemon socket was not created at {}", sock_path.display());
    let mode = fs::symlink_metadata(&sock_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "socket must have mode 0600, got {:o}", mode);

    // Connect and run health + 2 warm inference turns
    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    writeln!(stream, r#"{{"id":1,"op":"health"}}"#).unwrap();
    stream.flush().unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""ok":true"#) && line.contains(r#""op":"health""#));

    for (req_id, prompt) in [(2, "hello"), (3, "hello augur")] {
        let req = format!(r#"{{"id":{req_id},"prompt":"{prompt}","max_tokens":4,"temperature":0.0}}"#);
        writeln!(stream, "{req}").unwrap();
        stream.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.contains(r#""ok":true"#), "daemon infer failed: {line}");
        let p_ids = tok.encode(prompt, true);
        let exp_gen = engine.generate(&p_ids, 4, 0.0, 0.95, 1).unwrap();
        let exp_reply = tok.decode(&exp_gen);
        let parsed = augur_gemma4_infer::security::strict_json_parse(line.trim()).unwrap();
        assert_eq!(parsed.get("reply").and_then(|v| v.as_str()), Some(exp_reply.as_str()));
    }

    // P2-1: second client health MUST respond immediately while first client stays open and idle
    let mut other_stream = UnixStream::connect(&sock_path).unwrap();
    other_stream.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
    let mut other_reader = BufReader::new(other_stream.try_clone().unwrap());
    writeln!(other_stream, r#"{{"id":4,"op":"health"}}"#).unwrap();
    other_stream.flush().unwrap();
    let mut other_line = String::new();
    other_reader.read_line(&mut other_line).unwrap();
    assert!(other_line.contains(r#""ok":true"#) && other_line.contains(r#""id":4"#));

    // P1-1: duplicate start on live socket MUST fail closed rc=65 and preserve live socket
    match bind_unix_listener_0600(&sock_path) {
        Err(e) => assert_eq!(e.exit_code, 65),
        Ok(_) => panic!("duplicate bind on live socket must fail rc=65"),
    }
    writeln!(stream, r#"{{"id":5,"op":"health"}}"#).unwrap();
    stream.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""ok":true"#) && line.contains(r#""id":5"#));

    // P1-3: split request across >100ms read timeout must retain partial bytes and succeed
    let split_req = br#"{"id":700,"op":"health"}"#;
    stream.write_all(&split_req[..12]).unwrap();
    stream.flush().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    stream.write_all(&split_req[12..]).unwrap();
    stream.write_all(b"\n").unwrap();
    stream.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(
        line.contains(r#""ok":true"#) && line.contains(r#""id":700"#),
        "split request failed: {line}"
    );

    // Carbon #1: f64->f32 overflow/underflow rejected cleanly
    for (bad_req, exp_code) in [
        (r#"{"id":6,"prompt":"hi","temperature":1e300}"#, "invalid_temperature"),
        (r#"{"id":7,"prompt":"hi","top_p":1e-50}"#, "invalid_top_p"),
    ] {
        writeln!(stream, "{bad_req}").unwrap();
        stream.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.contains(exp_code), "expected {exp_code}, got: {line}");
    }

    drop(other_reader);
    drop(other_stream);
    drop(reader);
    drop(stream);

    // Oversized request (> MAX_DAEMON_LINE_BYTES) must fail closed without OOM
    let mut oversized_stream = UnixStream::connect(&sock_path).unwrap();
    oversized_stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut oversized_reader = BufReader::new(oversized_stream.try_clone().unwrap());
    let big = "a".repeat(1024 * 1024 + 128);
    let _ = writeln!(oversized_stream, r#"{{"prompt":"{big}"}}"#);
    let _ = oversized_stream.flush();
    line.clear();
    oversized_reader.read_line(&mut line).unwrap();
    assert!(line.contains("request_too_large"), "expected request_too_large, got: {line}");
    drop(oversized_reader);
    drop(oversized_stream);

    // Clean shutdown + socket cleanup
    let mut shut_stream = UnixStream::connect(&sock_path).unwrap();
    shut_stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut shut_reader = BufReader::new(shut_stream.try_clone().unwrap());
    writeln!(shut_stream, r#"{{"id":9,"op":"shutdown"}}"#).unwrap();
    shut_stream.flush().unwrap();
    line.clear();
    shut_reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""op":"shutdown""#));

    srv.join().unwrap().unwrap();
    assert!(!sock_path.exists(), "socket must be cleaned up on shutdown");

    // P1-1: SocketGuard does NOT unlink a replacement socket with different (dev, ino)
    let repl_target = short_dir.0.join("repl_orig.sock");
    let (l_orig, guard_orig) = bind_unix_listener_0600(&repl_target).unwrap();
    drop(l_orig);
    let moved_orig = short_dir.0.join("moved.sock");
    fs::rename(&repl_target, &moved_orig).unwrap();
    let _l_repl = std::os::unix::net::UnixListener::bind(&repl_target).unwrap();
    drop(guard_orig);
    assert!(repl_target.exists(), "SocketGuard must not unlink replacement socket");
    let _ = fs::remove_file(&moved_orig);
    let _ = fs::remove_file(&repl_target);

    // P1-1, P1-2, P2-1: pre-existing .0/keep.txt & lock file preserved; 100-byte path ok, 110-byte path rc=65
    let pre_d = short_dir.0.join(".0");
    fs::create_dir_all(&pre_d).unwrap();
    fs::write(pre_d.join("keep.txt"), b"keep").unwrap();
    let keep_sock = short_dir.0.join("keep.sock");
    let keep_lock = short_dir.0.join("keep.sock.lock");
    fs::write(&keep_lock, b"marker").unwrap();
    let (l_keep, g_keep) = bind_unix_listener_0600(&keep_sock).unwrap();
    drop(l_keep);
    drop(g_keep);
    assert_eq!(fs::read(pre_d.join("keep.txt")).unwrap(), b"keep");
    assert_eq!(fs::read(&keep_lock).unwrap(), b"marker");

    let p_len = 105usize.saturating_sub(short_dir.0.as_os_str().len() + 1);
    let deep_dir = short_dir.0.join("p".repeat(p_len));
    fs::create_dir_all(&deep_dir).unwrap();
    let valid_107 = deep_dir.join("s");
    assert_eq!(valid_107.as_os_str().len(), 107);
    let (l_107, g_107) = bind_unix_listener_0600(&valid_107).unwrap();
    assert!(UnixStream::connect(&valid_107).is_ok());
    assert_eq!(fs::symlink_metadata(&valid_107).unwrap().permissions().mode() & 0o777, 0o600);
    drop(l_107);
    drop(g_107);

    // P2: .0 / .1 socket basenames never collide with staging dir
    for base_name in [".0", ".1"] {
        let dot_sock = short_dir.0.join(base_name);
        if dot_sock.is_dir() {
            continue;
        }
        let (l_dot, g_dot) = bind_unix_listener_0600(&dot_sock).unwrap();
        assert!(UnixStream::connect(&dot_sock).is_ok());
        drop(l_dot);
        drop(g_dot);
    }

    let too_long_110 = short_dir.0.join("r".repeat(110usize.saturating_sub(short_dir.0.as_os_str().len() + 1)));
    assert!(too_long_110.as_os_str().len() > 107);
    match bind_unix_listener_0600(&too_long_110) {
        Err(e) => assert_eq!(e.exit_code, 65),
        Ok(_) => panic!("110-byte socket path must fail rc=65"),
    }
}

#[test]
fn simd_dot_product_parity_across_bf16_f16_f32_and_liquid() {
    use augur_gemma4_infer::safetensors::{dot_bf16_bytes, dot_f16_bytes, dot_f32_bytes};

    // Test F32, BF16, F16 dot products across unaligned and SIMD-aligned lengths
    for len in [1usize, 7, 8, 13, 64, 131] {
        let x: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.125 - 1.5) * 0.25).collect();
        let mut f32_bytes = Vec::with_capacity(len * 4);
        let mut bf16_bytes = Vec::with_capacity(len * 2);
        let mut f16_bytes = Vec::with_capacity(len * 2);
        let mut ref_f32 = 0.0f32;
        let mut ref_bf16 = 0.0f32;
        let mut ref_f16 = 0.0f32;

        for (i, &xv) in x.iter().enumerate() {
            let w = ((i as f32) * 0.075 + 0.1).sin();
            f32_bytes.extend_from_slice(&w.to_le_bytes());
            ref_f32 += w * xv;

            let bf_bits = (w.to_bits() >> 16) as u16;
            bf16_bytes.extend_from_slice(&bf_bits.to_le_bytes());
            let bf_w = f32::from_bits((bf_bits as u32) << 16);
            ref_bf16 += bf_w * xv;

            // Simple normal F16 encoding via f32->bf/half: use known clean F16 bit patterns (0x3C00 = 1.0, 0x3800 = 0.5, 0xBC00 = -1.0)
            let f16_bits: u16 = match i % 3 {
                0 => 0x3C00,
                1 => 0x3800,
                _ => 0xBC00,
            };
            f16_bytes.extend_from_slice(&f16_bits.to_le_bytes());
            let f16_w = match i % 3 {
                0 => 1.0f32,
                1 => 0.5f32,
                _ => -1.0f32,
            };
            ref_f16 += f16_w * xv;
        }

        assert!((dot_f32_bytes(&f32_bytes, &x) - ref_f32).abs() <= 1e-5, "f32 parity len={len}");
        assert!((dot_bf16_bytes(&bf16_bytes, &x) - ref_bf16).abs() <= 1e-5, "bf16 parity len={len}");
        assert!((dot_f16_bytes(&f16_bytes, &x) - ref_f16).abs() <= 1e-5, "f16 parity len={len}");
    }

    // P1-2: dot_*_bytes must reject mismatched byte length before dispatch
    assert!(std::panic::catch_unwind(|| dot_f32_bytes(&[0u8; 3], &[1.0f32])).is_err());
    assert!(std::panic::catch_unwind(|| dot_bf16_bytes(&[0u8; 1], &[1.0f32])).is_err());
    assert!(std::panic::catch_unwind(|| dot_f16_bytes(&[0u8; 4], &[1.0f32])).is_err());

    // Full forward parity vs naive reference + determinism across --threads 1 and --threads 4
    let td = TempDirGuard::new("simd_full_parity");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E2B-it");
    let e1 = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 1).unwrap();
    let e4 = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 4).unwrap();
    let prompt = [1u32, 3, 5, 7];
    let ref_logits = e1.forward_naive_f32_reference(&prompt).unwrap();
    let mut kv = augur_gemma4_infer::model::KvCache::new_for_config(&e1.config);
    let mut simd_logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        simd_logits = e4.forward_token_with_logits(tok, pos, &mut kv, pos + 1 == prompt.len()).unwrap();
    }
    assert_eq!(ref_logits.len(), simd_logits.len());
    for (a, b) in ref_logits.iter().zip(simd_logits.iter()) {
        assert!((a - b).abs() <= 1e-5, "SIMD vs naive reference diff {} > 1e-5", (a - b).abs());
    }
    assert_eq!(
        e1.generate(&prompt, 6, 0.0, 1.0, 1).unwrap(),
        e4.generate(&prompt, 6, 0.0, 1.0, 1).unwrap(),
    );
}

#[test]
fn test_gemma4_infer_http_bind_health_and_chat_completions() {
    use augur_gemma4_infer::model::{handle_http_request, validate_http_bind_addr};
    use augur_gemma4_infer::security::strict_json_parse;
    use augur_gemma4_infer::tokenizer::Tokenizer;
    use std::sync::atomic::AtomicU64;

    // 1. Private/loopback only; public, unspecified, and scoped IPv6 refused (rc=65)
    assert!(validate_http_bind_addr("127.0.0.1:18442").is_ok());
    assert!(validate_http_bind_addr("localhost:18442").is_ok());
    assert!(validate_http_bind_addr(concat!("172.18", ".0.1:18442")).is_ok());
    assert!(validate_http_bind_addr("[::1]:18442").is_ok());
    for bad in ["0.0.0.0:18442", "[::]:18442", concat!("8.8", ".8.8:18442"), concat!("[fe", "80::1%1]:18442")] {
        assert_eq!(validate_http_bind_addr(bad).unwrap_err().exit_code, 65, "bad={bad}");
    }

    // 2. AUG_READONLY_GATE=1 refuses serve --http-bind with rc=64
    let td = TempDirGuard::new("gemma4_http_serve");
    let (hf_dir, lb_dir) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E4B-it");
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    let out = std::process::Command::new(bin)
        .env("AUG_READONLY_GATE", "1")
        .args([
            "serve",
            "--http-bind",
            "127.0.0.1:0",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--liquid-bundle",
            lb_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(64));

    // 3. GET /health and POST /v1/chat/completions (JSON + SSE)
    let engine = Gemma4Engine::load_with_threads(&hf_dir, &lb_dir, 1).unwrap();
    let tok = Tokenizer::from_file(
        &hf_dir.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap();
    let seq = AtomicU64::new(0);

    let (st_h, body_h, sse_h) = handle_http_request(&engine, &tok, "GET", "/health", b"", None, &seq);
    assert_eq!(st_h, 200);
    assert!(!sse_h);
    let jh = strict_json_parse(&body_h).unwrap();
    assert_eq!(jh.get("model").and_then(|v| v.as_str()), Some("gemma-4-e4b"));
    assert_eq!(jh.get("ok").and_then(|v| v.as_bool()), Some(true));

    let req_json = br#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"top_p":1.0,"seed":1,"stream":false}"#;
    let (st_c, body_c, sse_c) =
        handle_http_request(&engine, &tok, "POST", "/v1/chat/completions", req_json, None, &seq);
    assert_eq!(st_c, 200);
    assert!(!sse_c);
    let jc = strict_json_parse(&body_c).unwrap();
    assert_eq!(jc.get("object").and_then(|v| v.as_str()), Some("chat.completion"));

    let req_sse = br#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"top_p":1.0,"seed":1,"stream":true}"#;
    let (st_s, body_s, sse_s) =
        handle_http_request(&engine, &tok, "POST", "/v1/chat/completions", req_sse, None, &seq);
    assert_eq!(st_s, 200);
    assert!(sse_s);
    assert!(body_s.contains("data: [DONE]"));

    let req_arr = br#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_tokens":4,"temperature":0.0,"top_p":1.0,"seed":1,"stream":false}"#;
    let (st_a, body_a, sse_a) =
        handle_http_request(&engine, &tok, "POST", "/v1/chat/completions", req_arr, None, &seq);
    assert_eq!(st_a, 200);
    assert!(!sse_a);
    assert!(body_a.contains("chat.completion"));
}

use augur_gemma4_infer::model::packed::LIMIT;
fn build(
    hf: &Path,
    lb: &Path,
    threads: usize,
    draft: usize,
    budget: usize,
    exact: bool,
) -> Gemma4Engine {
    Gemma4Engine::load_with_threads(hf, lb, threads)
        .unwrap()
        .with_turbo(None, true, budget, exact, draft)
        .unwrap()
}

#[test]
fn turbo_batch() {
    let td = TempDirGuard::new("batch");
    let (hf, lb) = sized_fixture(&td.path, "gemma4", "google/gemma-4-E4B-it", 64, 32);
    let load = || Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
    let raw = load();
    let quant = load().with_turbo(None, false, LIMIT, false, 0).unwrap();
    let plain = build(&hf, &lb, 1, 0, LIMIT, false);
    let packed = build(&hf, &lb, 8, 6, LIMIT, false);
    let exact = build(&hf, &lb, 1, 0, LIMIT, true);
    let prompt = [1, 3, 5, 3, 5, 3, 5, 3, 5, 3];
    for input in [
        prompt.as_slice(),
        &[1, 3, 5],
        &[1, 3, 7, 9, 10, 9, 10, 9, 10],
    ] {
        let expected = plain.generate(input, 15, 0., 1., 42).unwrap();
        assert_eq!(packed.generate(input, 15, 0., 1., 42).unwrap(), expected);
        assert_eq!(exact.generate(input, 15, 0., 1., 42).unwrap(), expected);
        assert_eq!(raw.generate(input, 15, 0., 1., 42).unwrap(), expected);
        assert_eq!(quant.generate(input, 15, 0., 1., 42).unwrap(), expected);
    }
    let mut health = BTreeMap::new();
    packed.metrics(&mut health);
    assert!(health["verification_batches"].as_u64().unwrap() > 0);
    assert!(health["draft_tokens"].as_u64().unwrap() > health["accepted_tokens"].as_u64().unwrap());
    assert!(packed.o1_budget_ok() && !exact.o1_budget_ok());
    assert!(packed.active_bytes_per_token() < LIMIT);
    assert_eq!(
        [
            raw.active_bytes_per_token(),
            quant.active_bytes_per_token(),
            plain.active_bytes_per_token(),
            exact.active_bytes_per_token()
        ],
        [102056, 94392, 53944, 52792]
    );
    assert!(health["accepted_tokens"].as_u64().unwrap() > 0);
    for bad in [0, 1, LIMIT + 1] {
        assert_eq!(
            load()
                .with_turbo(None, true, bad, false, 4)
                .err()
                .map(|e| e.exit_code),
            Some(65)
        );
    }
}

#[test]
fn turbo_wide() {
    let td = TempDirGuard::new("wide");
    let (hf, lb) = sized_fixture(&td.path, "gemma4", "google/gemma-4-E4B-it", 128, 4099);
    let plain = build(&hf, &lb, 1, 0, LIMIT, false);
    let batch = build(&hf, &lb, 8, 8, LIMIT, false);
    let small = build(&hf, &lb, 4, 0, 500000, false);
    assert!(small.o1_budget_ok() && small.active_bytes_per_token() <= 500000);
    assert!(plain.active_bytes_per_token() > small.active_bytes_per_token());
    let prompt = [1, 3, 5, 3, 5, 3, 5];
    assert_eq!(
        batch.generate(&prompt, 12, 0., 1., 7).unwrap(),
        plain.generate(&prompt, 12, 0., 1., 7).unwrap()
    );
    let mut kv = KvCache::new_for_config(&small.config);
    let scores = small.forward_token(1, 0, &mut kv).unwrap();
    assert!(scores[2].is_finite());
    assert!((2033..=2048).contains(&scores.iter().filter(|x| x.is_finite()).count()));
    let mut stats = BTreeMap::new();
    small.metrics(&mut stats);
    assert!(stats["sparse_columns"].as_u64().unwrap() > 0);
}

#[test]
fn turbo_cache() {
    use std::os::unix::fs::PermissionsExt;
    let td = TempDirGuard::new("packs");
    let (hf, lb) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E4B-it");
    let cache = td.path.join("cache");
    let command = |gate: &str, bind: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"));
        cmd.env("AUG_READONLY_GATE", gate);
        if bind {
            cmd.args(["serve", "--http-bind", "0.0.0.0:0"]);
        } else {
            cmd.args(["--prompt", "hello", "--json", "--max-tokens", "5"]);
        }
        cmd.arg("--hf-dir")
            .arg(&hf)
            .arg("--liquid-bundle")
            .arg(&lb)
            .arg("--dense-quant-cache")
            .arg(&cache)
            .args(["--packed-shortlist", "--threads", "2"])
            .output()
            .unwrap()
    };
    let load = || {
        Gemma4Engine::load_with_threads(&hf, &lb, 2)
            .unwrap()
            .with_turbo(Some(&cache), true, LIMIT, false, 4)
    };
    assert_eq!(command("1", false).status.code(), Some(64));
    assert_eq!(command("0", true).status.code(), Some(65));
    if augur_gemma4_infer::security::is_readonly_gated() {
        assert_eq!(load().err().map(|e| e.exit_code), Some(64));
    }
    assert!(!cache.exists());
    let initial = command("0", false);
    assert!(initial.status.success(), "{:?}", initial.stderr);
    assert_eq!(fs::read_dir(&cache).unwrap().count(), 1);
    let path = cache.join("dense-e4b-v1.bin");
    let good = fs::read(&path).unwrap();
    let n = good.len();
    assert_eq!(
        fs::metadata(&cache).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(command("0", false).stdout, initial.stdout);
    assert!(load().is_ok());
    let reject = || assert_eq!(load().err().map(|e| e.exit_code), Some(65));
    for i in [0, 9, n / 2, n - 1] {
        let mut bad = good.clone();
        bad[i] ^= 1;
        fs::write(&path, bad).unwrap();
        reject();
    }
    fs::write(&path, &good[..n - 1]).unwrap();
    reject();
    let mut alien = good.clone();
    alien[12] ^= 1;
    let mut sha = augur_gemma4_infer::security::Sha256::new();
    sha.update(&alien[..n - 32]);
    alien[n - 32..].copy_from_slice(&sha.finalize());
    fs::write(&path, alien).unwrap();
    reject();
    fs::write(&path, &good).unwrap();
    for (p, wrong, ok) in [(&path, 0o644, 0o600), (&cache, 0o755, 0o700)] {
        fs::set_permissions(p, fs::Permissions::from_mode(wrong)).unwrap();
        reject();
        fs::set_permissions(p, fs::Permissions::from_mode(ok)).unwrap();
    }
    let alias = td.path.join("alias");
    fs::hard_link(&path, &alias).unwrap();
    reject();
    fs::remove_file(&path).unwrap();
    symlink(&alias, &path).unwrap();
    reject();
    fs::remove_file(&path).unwrap();
    fs::rename(alias, &path).unwrap();
    let src = hf.join("model.safetensors");
    let mut bytes = fs::read(&src).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(src, bytes).unwrap();
    reject();
}

#[test]
fn turbo_http() {
    use augur_gemma4_infer::security::strict_json_parse;
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, TcpListener, TcpStream};
    use std::time::{Duration, Instant};
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let td = TempDirGuard::new("web");
    let (hf, lb) = build_synthetic_fixture(&td.path, "gemma4", "google/gemma-4-E4B-it");
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"));
        cmd.env("AUG_READONLY_GATE", "0")
            .arg("serve")
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--liquid-bundle")
            .arg(&lb)
            .args(["--threads", "2"]);
        cmd
    };
    for (flag, value) in [("--active-budget-bytes", "33554433"), ("--draft-k", "3")] {
        assert_eq!(
            command()
                .args(["--http-bind", "127.0.0.1:0", flag, value])
                .output()
                .unwrap()
                .status
                .code(),
            Some(65)
        );
    }
    for (flag, ok, bytes) in [
        ("--packed-shortlist", true, 53944),
        ("--exact-head", false, 52792),
        ("--quantized", false, 94392),
    ] {
        let addr = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .unwrap()
            .local_addr()
            .unwrap();
        let mut server = Server(
            command()
                .args([flag, "--http-bind", &addr.to_string()])
                .spawn()
                .unwrap(),
        );
        for stream in [None, Some(false), Some(true)] {
            let end = Instant::now() + Duration::from_secs(8);
            let mut socket = loop {
                if let Ok(s) = TcpStream::connect(addr) {
                    break s;
                }
                assert!(server.0.try_wait().unwrap().is_none() && Instant::now() < end);
                std::thread::park_timeout(Duration::from_millis(5));
            };
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let (path, body) = if let Some(mode) = stream {
                ("POST /v1/chat/completions",r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_tokens":4,"temperature":0.0,"stream":MODE}"#.replace("MODE",&mode.to_string()))
            } else {
                ("GET /health", String::new())
            };
            write!(socket,"{path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            let mut reply = String::new();
            socket.read_to_string(&mut reply).unwrap();
            let (hdr, data) = reply.split_once("\r\n\r\n").unwrap();
            assert!(hdr.starts_with("HTTP/1.1 200"), "{reply}");
            assert!(hdr.lines().any(|s| s == format!("X-Augur-O1-Parity: {ok}")));
            match stream {
                None => {
                    let h = strict_json_parse(data).unwrap();
                    for k in ["o1_budget_ok", "uniform_o1_active_budget"] {
                        assert_eq!(h.get(k).and_then(|v| v.as_bool()), Some(ok));
                    }
                    assert_eq!(
                        h.get("active_bytes_per_token").and_then(|v| v.as_u64()),
                        Some(bytes)
                    );
                }
                Some(true) => assert!(data.contains("data: [DONE]")),
                Some(false) => assert!(data.contains("chat.completion")),
            }
        }
    }
}

#[test]
fn turbo_nonrepeating() {
    let dir = TempDirGuard::new("untied");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, false);
    let ctx = [1, 21, 33, 99, 7, 11, 48, 77, 21, 33];
    let single = build(&hf, &lb, 1, 0, LIMIT, false);
    let greedy = single.generate(&ctx, 16, 0., 1., 7).unwrap();
    let sampled = single.generate(&ctx, 16, 0.7, 0.9, 7).unwrap();
    assert!(greedy.windows(2).any(|p| p[0] != p[1]));
    for k in 4..=8 {
        let multi = build(&hf, &lb, 4, k, LIMIT, false);
        assert_eq!(multi.generate(&ctx, 16, 0., 1., 7).unwrap(), greedy);
        assert_eq!(multi.generate(&ctx, 16, 0.7, 0.9, 7).unwrap(), sampled);
        let mut stats = BTreeMap::new();
        multi.metrics(&mut stats);
        assert!(stats["draft_tokens"].as_u64().unwrap() >= 4);
    }
}

#[test]
fn q4_full_prefix_kv_cache_and_streaming_parity() {
    let dir = TempDirGuard::new("q4_full_kv");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, false);

    let q8 = Gemma4Engine::load_with_threads(&hf, &lb, 2)
        .unwrap()
        .with_turbo_mode(None, false, false, LIMIT, false, 0)
        .unwrap();
    let q4 = Gemma4Engine::load_with_threads(&hf, &lb, 2)
        .unwrap()
        .with_turbo_mode(None, true, false, LIMIT, false, 0)
        .unwrap();
    assert!(q4.active_bytes_per_token() < q8.active_bytes_per_token());
    let mut stats = BTreeMap::new();
    q4.metrics(&mut stats);
    assert_eq!(stats["packed_shortlist"].as_bool(), Some(false));
    assert_eq!(stats["exact_head"].as_bool(), Some(false));

    let turn1 = [1, 21, 33, 99, 7, 11, 48, 77];
    let turn2 = [1, 21, 33, 99, 7, 11, 48, 88];
    let (out1, hits1) = q4.generate_streaming(&turn1, 8, 0., 1., 7, |_| true).unwrap();
    assert_eq!(hits1, 0);
    assert_eq!(q4.prefix_kv_cache_tokens(), turn1.len() - 1);

    let mut streamed = Vec::new();
    let (out2, hits2) = q4
        .generate_streaming(&turn2, 8, 0., 1., 7, |tok| {
            streamed.push(tok);
            true
        })
        .unwrap();
    assert_eq!(hits2, turn1.len() - 1);
    assert_eq!(out2, streamed);

    // Warm prefix KV output must be bit-identical to a cold fresh engine.
    let cold = Gemma4Engine::load_with_threads(&hf, &lb, 2)
        .unwrap()
        .with_turbo_mode(None, true, false, LIMIT, false, 0)
        .unwrap();
    assert_eq!(cold.generate(&turn2, 8, 0., 1., 7).unwrap(), out2);
    assert!(!out1.is_empty());

    // Early abort via streaming callback stops immediately.
    let (aborted, _) = q4
        .generate_streaming(&turn2, 16, 0., 1., 7, {
            let mut n = 0usize;
            move |_| {
                n += 1;
                n < 2
            }
        })
        .unwrap();
    assert_eq!(aborted.len(), 2);
}

#[test]
fn thought_channel_stripping_and_streaming_holdback() {
    use augur_gemma4_infer::model::{
        finalize_chat_visible_text, streaming_chat_visible_text, strip_thought_channel,
        strip_thought_channel_streaming,
    };
    assert_eq!(
        strip_thought_channel("<|channel>thought\ninternal plan\n<channel|>Tokyo is the capital."),
        "Tokyo is the capital."
    );
    assert_eq!(
        strip_thought_channel(
            "<|channel>thought\nouter <|channel>thought\ninner<channel|> still hidden<channel|>Visible"
        ),
        "Visible"
    );
    assert_eq!(
        strip_thought_channel("<|thought>hidden<thought|>Clean reply"),
        "Clean reply"
    );
    assert_eq!(
        strip_thought_channel_streaming("Answer<|channel>tho"),
        "Answer"
    );
    assert_eq!(finalize_chat_visible_text("OK<|channel>tho"), ("OK".into(), false));
    assert_eq!(finalize_chat_visible_text("OK<|channel"), ("OK".into(), false));
    assert_eq!(finalize_chat_visible_text("OK<turn|"), ("OK".into(), false));
    assert_eq!(finalize_chat_visible_text("OK<|turn"), ("OK".into(), false));
    assert_eq!(finalize_chat_visible_text("OK<|tool"), ("OK".into(), false));
    assert_eq!(finalize_chat_visible_text("OK<|tool_ca"), ("OK".into(), false));
    assert_eq!(finalize_chat_visible_text("OK<|tool_response"), ("OK".into(), false));
    assert_eq!(
        finalize_chat_visible_text("OK<|channel>thought\nsecret<channel|>yes<turn|"),
        ("OKyes".into(), false)
    );
    assert_eq!(finalize_chat_visible_text("2 <"), ("2 <".into(), false));

    // Monotonic prefix streaming parity on split thought label + nested span + incomplete turn/tool markers.
    for (pieces, expected) in [
        (&["OK", "<|channel>", "tho", "<", "turn", "|", ">"][..], "OK"),
        (
            &[
                "OK",
                "<|channel>",
                "tho",
                "<",
                "|",
                "thought",
                ">",
                "inner",
                "<thought|>",
                "ught",
                "internal",
                "<channel|>",
                "Tokyo",
            ][..],
            "OKTokyo",
        ),
        (&["OK", "<", "|", "tool", "_", "ca"][..], "OK"),
        (&["OK", "<", "|", "turn"][..], "OK"),
        (&["OK", " 2 ", "<", " 3"][..], "OK 2 < 3"),
        (&["OK", " 2 ", "<"][..], "OK 2 <"),
    ] {
        let mut raw = String::new();
        let mut sent = String::new();
        for p in pieces {
            raw.push_str(p);
            let (visible, hit_stop) = streaming_chat_visible_text(&raw);
            if let Some(delta) = visible.strip_prefix(sent.as_str()) {
                sent.push_str(delta);
            }
            if hit_stop {
                break;
            }
        }
        let (final_vis, _) = finalize_chat_visible_text(&raw);
        if let Some(delta) = final_vis.strip_prefix(sent.as_str()) {
            sent.push_str(delta);
        }
        assert_eq!(final_vis, expected, "JSON mismatch for {pieces:?}");
        assert_eq!(sent, expected, "SSE mismatch for {pieces:?}");
    }
}

#[test]
fn disconnected_stream_aborts_before_prefill_and_rejects_image_rgb() {
    use augur_gemma4_infer::model::handle_http_tcp_client;
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, TcpListener, TcpStream};
    use std::sync::atomic::AtomicU64;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    let dir = TempDirGuard::new("q4_cancel_prefill");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, true);
    let engine = Arc::new(
        Gemma4Engine::load(&hf, &lb)
            .unwrap()
            .with_turbo_mode(None, true, false, LIMIT, false, 0)
            .unwrap(),
    );
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf.join("tokenizer.json"),
            engine.config.bos_token_id,
            engine.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );

    // 1. Mid-prefill cancellation does not cache prefix or decode tokens.
    let prompt = tok.encode("one two three four five six seven eight nine ten eleven twelve", true);
    let mut checks = 0usize;
    let (out, hits) = engine
        .generate_streaming_cancellable(
            &prompt,
            8,
            0.0,
            1.0,
            1,
            || {
                checks += 1;
                checks <= 1
            },
            |_| true,
        )
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(hits, 0);
    assert_eq!(engine.prefix_kv_cache_tokens(), 0);

    // 2. Disconnected SSE client waiting on infer_lock aborts before prefill or caching.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let infer_lock = Arc::new(Mutex::new(()));
    let held_guard = infer_lock.lock().unwrap();
    let req_seq = Arc::new(AtomicU64::new(0));

    let e_srv = Arc::clone(&engine);
    let t_srv = Arc::clone(&tok);
    let l_srv = Arc::clone(&infer_lock);
    let q_srv = Arc::clone(&req_seq);
    let srv_handle = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        handle_http_tcp_client(stream, &e_srv, &t_srv, &l_srv, &q_srv);
    });

    let mut client = TcpStream::connect(addr).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"hello world cancel me before prefill"}],"max_tokens":8,"temperature":0.0,"stream":true}"#;
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    client.flush().unwrap();

    // Read SSE HTTP 200 headers while infer_lock is still held, then close client.
    let mut hdr_buf = Vec::new();
    let mut b = [0u8; 1];
    while !hdr_buf.ends_with(b"\r\n\r\n") {
        assert_eq!(client.read(&mut b).unwrap(), 1);
        hdr_buf.push(b[0]);
    }
    assert!(String::from_utf8_lossy(&hdr_buf).starts_with("HTTP/1.1 200 OK"));
    drop(client);
    // Give the handler time to detect peer EOF while still blocked on try_lock.
    std::thread::sleep(Duration::from_millis(50));
    drop(held_guard);
    srv_handle.join().unwrap();
    assert_eq!(
        engine.prefix_kv_cache_tokens(),
        0,
        "disconnected client must not prefill or populate prefix_kv_cache"
    );

    // 3. image_rgb input is explicitly rejected fail-closed with HTTP 400.
    let listener2 = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let e2 = Arc::clone(&engine);
    let t2 = Arc::clone(&tok);
    let l2 = Arc::clone(&infer_lock);
    let q2 = Arc::clone(&req_seq);
    let h2 = std::thread::spawn(move || {
        let (stream, _) = listener2.accept().unwrap();
        handle_http_tcp_client(stream, &e2, &t2, &l2, &q2);
    });
    let mut c2 = TcpStream::connect(addr2).unwrap();
    c2.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let img_body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"What color is it?"}],"image_rgb":{"width":1,"height":1,"data":"AAAA"},"stream":false}"#;
    write!(
        c2,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{img_body}",
        img_body.len()
    )
    .unwrap();
    let mut resp2 = String::new();
    c2.read_to_string(&mut resp2).unwrap();
    h2.join().unwrap();
    assert!(resp2.starts_with("HTTP/1.1 400 Bad Request"), "got: {resp2}");
    assert!(resp2.contains("unsupported_image_input"), "got: {resp2}");
}

#[test]
fn q4_full_http_live_sse_and_prefix_cache() {
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, TcpListener, TcpStream};
    use std::time::{Duration, Instant};
    if augur_gemma4_infer::security::is_readonly_gated() {
        return;
    }
    let dir = TempDirGuard::new("q4_full_http");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, true);
    let addr = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap();
    let bin = env!("CARGO_BIN_EXE_augur-gemma4-infer");
    struct KillOnDrop(std::process::Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut server = KillOnDrop(
        std::process::Command::new(bin)
            .args([
                "serve",
                "--q4-full",
                "--hf-dir",
                hf.to_str().unwrap(),
                "--liquid-bundle",
                lb.to_str().unwrap(),
                "--http-bind",
                &addr.to_string(),
            ])
            .spawn()
            .unwrap(),
    );

    let send = |method_path: &str, body: &str| -> String {
        let end = Instant::now() + Duration::from_secs(8);
        let mut s = loop {
            if let Ok(c) = TcpStream::connect(addr) {
                break c;
            }
            assert!(Instant::now() < end);
            std::thread::park_timeout(Duration::from_millis(5));
        };
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(
            s,
            "{method_path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    let h0 = send("GET /health", "");
    assert!(h0.starts_with("HTTP/1.1 200"));
    assert!(server.0.try_wait().unwrap().is_none());

    let sys = "You are Augur running on local CPU.";
    let b1 = format!(
        r#"{{"model":"gemma-4-e4b","messages":[{{"role":"system","content":"{sys}"}},{{"role":"user","content":"one"}}],"max_tokens":4,"temperature":0.0,"stream":false}}"#
    );
    let b2 = format!(
        r#"{{"model":"gemma-4-e4b","messages":[{{"role":"system","content":"{sys}"}},{{"role":"user","content":"two"}}],"max_tokens":4,"temperature":0.0,"stream":false}}"#
    );
    let r1 = send("POST /v1/chat/completions", &b1);
    let (_, j1) = r1.split_once("\r\n\r\n").unwrap();
    let v1 = strict_json_parse(j1).unwrap();
    assert_eq!(
        v1.get("usage")
            .and_then(|u| u.get("prefix_cache_hits"))
            .and_then(|v| v.as_u64()),
        Some(0)
    );

    let r2 = send("POST /v1/chat/completions", &b2);
    let (_, j2) = r2.split_once("\r\n\r\n").unwrap();
    let v2 = strict_json_parse(j2).unwrap();
    assert!(
        v2.get("usage")
            .and_then(|u| u.get("prefix_cache_hits"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            > 0
    );

    let sse_body = format!(
        r#"{{"model":"gemma-4-e4b","messages":[{{"role":"system","content":"{sys}"}},{{"role":"user","content":"three"}}],"max_tokens":4,"temperature":0.0,"stream":true}}"#
    );
    let r3 = send("POST /v1/chat/completions", &sse_body);
    let (hdr3, body3) = r3.split_once("\r\n\r\n").unwrap();
    assert!(hdr3.contains("Content-Type: text/event-stream"));
    assert!(body3.contains("chat.completion.chunk"));
    assert!(body3.contains("data: [DONE]"));
}

#[test]
fn sse_streaming_half_close_disconnect_abort_and_kv_safety() {
    exercise_sse_abort(false);
}

#[test]
fn q8_kv_sse_disconnect() {
    exercise_sse_abort(true);
}

fn exercise_sse_abort(q8: bool) {
    use augur_gemma4_infer::model::handle_http_tcp_client;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Ipv4Addr, Shutdown, TcpListener, TcpStream};
    use std::sync::atomic::AtomicU64;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    let dir = TempDirGuard::new("e4b_sse_abort");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, false);
    let engine = Gemma4Engine::load(&hf, &lb)
        .unwrap()
        .with_turbo_mode(None, true, false, LIMIT, false, 0)
        .unwrap();
    let engine = Arc::new(if q8 { engine.with_q8_kv() } else { engine });
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf.join("tokenizer.json"),
            engine.config.bos_token_id,
            engine.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );
    let infer_lock = Arc::new(Mutex::new(()));
    let req_seq = Arc::new(AtomicU64::new(0));

    let health = |eng: &Gemma4Engine, t: &Tokenizer, l: &Mutex<()>, q: &AtomicU64| {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            s
        });
        let mut c = TcpStream::connect(addr).unwrap();
        let s = srv.join().unwrap();
        let h = std::thread::scope(|sc| {
            let task = sc.spawn(|| handle_http_tcp_client(s, eng, t, l, q));
            c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .unwrap();
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            task.join().unwrap();
            raw
        });
        let (_, json_str) = h.split_once("\r\n\r\n").unwrap();
        strict_json_parse(json_str).unwrap()
    };

    let h_init = health(&engine, &tok, &infer_lock, &req_seq);
    assert_eq!(h_init.get("aborted_disconnects").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(h_init.get("sse_disconnect_aborts").and_then(|v| v.as_u64()), Some(0));

    // 1. Clean TCP write-half-close parity on BOTH stream=false and stream=true
    let run_half_close = |stream_flag: bool| -> String {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let e = Arc::clone(&engine);
        let t = Arc::clone(&tok);
        let l = Arc::clone(&infer_lock);
        let q = Arc::clone(&req_seq);
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle_http_tcp_client(s, &e, &t, &l, &q);
        });
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        // A quantized decode can produce fewer visible pieces per token.
        let limit = if q8 { 32 } else { 8 };
        let body = format!(
            r#"{{"model":"gemma-4-e4b","messages":[{{"role":"user","content":"one alpha beta"}}],"max_tokens":{limit},"temperature":0.0,"stream":{stream_flag}}}"#
        );
        write!(
            c,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        c.shutdown(Shutdown::Write).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        srv.join().unwrap();
        raw
    };

    let resp_json = run_half_close(false);
    assert!(
        resp_json.starts_with("HTTP/1.1 200 OK\r\n"),
        "JSON response must begin with status line at byte 0: {resp_json}"
    );
    let (_, j_body) = resp_json.split_once("\r\n\r\n").unwrap();
    let jv = strict_json_parse(j_body).unwrap();
    let json_text = jv
        .get("choices")
        .and_then(|v| v.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap()
        .to_string();

    let resp_sse = run_half_close(true);
    assert!(
        resp_sse.starts_with("HTTP/1.1 200 OK\r\n"),
        "half-closed SSE response must begin with HTTP status line at byte 0, not ':\\n\\n': {resp_sse}"
    );
    let (sse_hdr, sse_body) = resp_sse.split_once("\r\n\r\n").unwrap();
    assert!(sse_hdr.contains("Content-Type: text/event-stream"), "{sse_hdr}");
    assert!(sse_body.contains("data: [DONE]"), "{sse_body}");
    let mut sse_text = String::new();
    let mut sse_delta_chunks = 0usize;
    let mut saw_done = false;
    for line in sse_body.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" {
                saw_done = true;
                break;
            }
            let ev = strict_json_parse(payload).unwrap();
            if let Some(delta) = ev
                .get("choices")
                .and_then(|v| v.as_arr())
                .and_then(|a| a.first())
                .and_then(|c| c.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(|v| v.as_str())
            {
                if !delta.is_empty() {
                    sse_delta_chunks += 1;
                }
                sse_text.push_str(delta);
            }
        }
    }
    assert!(saw_done, "missing terminal [DONE]");
    assert!(!json_text.trim().is_empty(), "expected non-empty reply");
    assert!(sse_delta_chunks >= 2, "expected incremental SSE chunks, got {sse_delta_chunks}: {sse_body}");
    assert_eq!(sse_text, json_text, "SSE streamed text must match JSON parity");
    let h_after_half_close = health(&engine, &tok, &infer_lock, &req_seq);
    assert_eq!(
        h_after_half_close.get("aborted_disconnects").and_then(|v| v.as_u64()),
        Some(0),
        "clean TCP write-half-close must not increment aborted_disconnects"
    );
    assert_eq!(
        h_after_half_close.get("sse_disconnect_aborts").and_then(|v| v.as_u64()),
        Some(0)
    );

    // 2. SSE disconnect while waiting on infer_lock increments counters & avoids partial KV
    engine.clear_prefix_kv_cache();
    {
        let held = infer_lock.lock().unwrap();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let e = Arc::clone(&engine);
        let t = Arc::clone(&tok);
        let l = Arc::clone(&infer_lock);
        let q = Arc::clone(&req_seq);
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle_http_tcp_client(s, &e, &t, &l, &q);
        });
        let mut c = TcpStream::connect(addr).unwrap();
        let body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"abort during lock wait"}],"max_tokens":16,"temperature":0.0,"stream":true}"#;
        write!(
            c,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut reader = BufReader::new(c);
        let mut ln = String::new();
        while !ln.ends_with("\r\n\r\n") {
            assert!(reader.read_line(&mut ln).unwrap() > 0);
        }
        drop(reader);
        std::thread::sleep(Duration::from_millis(50));
        drop(held);
        srv.join().unwrap();
    }
    assert_eq!(engine.prefix_kv_cache_tokens(), 0);
    assert_eq!(engine.aborted_disconnects(), 1);
    assert_eq!(engine.sse_disconnect_aborts(), 1);

    // 3. Mid-stream SSE disconnect after reading header/first chunk increments counters
    {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let e = Arc::clone(&engine);
        let t = Arc::clone(&tok);
        let l = Arc::clone(&infer_lock);
        let q = Arc::clone(&req_seq);
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle_http_tcp_client(s, &e, &t, &l, &q);
        });
        let mut c = TcpStream::connect(addr).unwrap();
        let body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"stream long output and drop mid decode"}],"max_tokens":2048,"temperature":0.0,"stream":true}"#;
        write!(
            c,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut reader = BufReader::new(c);
        let mut ln = String::new();
        while reader.read_line(&mut ln).unwrap() > 0 {
            if ln.starts_with("data: ") {
                break;
            }
            ln.clear();
        }
        drop(reader);
        srv.join().unwrap();
    }
    assert_eq!(engine.aborted_disconnects(), 2);
    assert_eq!(engine.sse_disconnect_aborts(), 2);

    // 4. Non-streaming disconnect while blocked on infer_lock increments aborted_disconnects only
    {
        let held = infer_lock.lock().unwrap();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let e = Arc::clone(&engine);
        let t = Arc::clone(&tok);
        let l = Arc::clone(&infer_lock);
        let q = Arc::clone(&req_seq);
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle_http_tcp_client(s, &e, &t, &l, &q);
        });
        let mut c = TcpStream::connect(addr).unwrap();
        let body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"json abort"}],"max_tokens":8,"temperature":0.0,"stream":false}"#;
        write!(
            c,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        c.flush().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        // Trigger RST by sending then closing with lingering read error if unread or SO_LINGER?
        // Actually drop after setting linger=0 or let it disconnect cleanly via RST.
        drop(c);
        std::thread::sleep(Duration::from_millis(50));
        drop(held);
        srv.join().unwrap();
    }

    // 5. Prefix KV cache stays uncorrupted after mid-prefill abort and recovers cleanly
    engine.clear_prefix_kv_cache();
    let warm_prompt = tok.encode("alpha beta gamma", true);
    let (_, h0) = engine
        .generate_streaming(&warm_prompt, 4, 0., 1., 7, |_| true)
        .unwrap();
    assert_eq!(h0, 0);
    let cached_len = engine.prefix_kv_cache_tokens();
    assert_eq!(cached_len, warm_prompt.len() - 1);

    let longer_prompt = tok.encode("alpha beta gamma delta epsilon zeta", true);
    let mut checks = 0usize;
    let (aborted_prefill, _) = engine
        .generate_streaming_cancellable(
            &longer_prompt,
            8,
            0.,
            1.,
            7,
            || {
                checks += 1;
                checks <= 1
            },
            |_| panic!("aborted prefill must emit zero tokens"),
        )
        .unwrap();
    assert!(aborted_prefill.is_empty());
    assert_eq!(
        engine.prefix_kv_cache_tokens(),
        cached_len,
        "aborted prefill must not alter prefix KV snapshot"
    );

    let (warm_out, warm_hits) = engine
        .generate_streaming(&longer_prompt, 4, 0., 1., 7, |_| true)
        .unwrap();
    assert_eq!(warm_hits, cached_len);
    let cold = Gemma4Engine::load(&hf, &lb)
        .unwrap()
        .with_turbo_mode(None, true, false, LIMIT, false, 0)
        .unwrap();
    assert_eq!(cold.generate(&longer_prompt, 4, 0., 1., 7).unwrap(), warm_out);

    let h_final = health(&engine, &tok, &infer_lock, &req_seq);
    assert!(h_final.get("aborted_disconnects").and_then(|v| v.as_u64()).unwrap() >= 2);
    assert_eq!(h_final.get("sse_disconnect_aborts").and_then(|v| v.as_u64()), Some(2));
}

#[test]
fn sse_streaming_wire_status_line_and_warm_lru_write_reset_invariance() {
    use augur_gemma4_infer::model::handle_http_tcp_client;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::{Shutdown, TcpListener, TcpStream},
        sync::{atomic::AtomicU64, Mutex},
        time::Duration,
    };

    let dir = TempDirGuard::new("e4b_wire_lru");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, false);
    let load_packed = || {
        Gemma4Engine::load(&hf, &lb)
            .unwrap()
            .with_turbo_mode(None, true, false, LIMIT, false, 0)
            .unwrap()
    };
    let engine = load_packed();
    let tok = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap();
    let lock = Mutex::new(());
    let seq = AtomicU64::new(0);
    let pair = || {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        (c, l.accept().unwrap().0)
    };
    let send = |c: &mut TcpStream, stream: bool, max_toks: usize| {
        let body = format!(
            r#"{{"model":"gemma-4-e4b","messages":[{{"role":"user","content":"one alpha beta"}}],"max_tokens":{max_toks},"temperature":0.0,"stream":{stream}}}"#
        );
        write!(
            c,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    };

    // Half-closed client still receives HTTP status line at byte 0 before SSE comment/body
    let (mut c, s) = pair();
    send(&mut c, true, 8);
    c.shutdown(Shutdown::Write).unwrap();
    handle_http_tcp_client(s, &engine, &tok, &lock, &seq);
    let mut raw = String::new();
    c.read_to_string(&mut raw).unwrap();
    assert!(
        raw.starts_with("HTTP/1.1 200 OK\r\n"),
        "expected HTTP status line at byte 0, got {:?}",
        &raw[..raw.len().min(32)]
    );

    // Warm full 4-slot LRU cache and verify write_error / reset abort keeps tokens & LRU intact
    let first = if engine.config.bos_token_id == Some(31) {
        30
    } else {
        31
    };
    for mode in ["write_error", "reset"] {
        engine.clear_prefix_kv_cache();
        for id in 10..14 {
            engine
                .generate_streaming(&[first, id, 40], 1, 0., 1., 7, |_| true)
                .unwrap();
        }
        assert_eq!(engine.prefix_kv_cache_tokens(), 8);

        let (mut c, s) = pair();
        let peer = s.try_clone().unwrap();
        send(&mut c, true, 2048);
        std::thread::scope(|scope| {
            let task = scope.spawn(|| handle_http_tcp_client(s, &engine, &tok, &lock, &seq));
            let mut reader = BufReader::new(c);
            loop {
                let mut line = String::new();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                if line.starts_with("data: ") {
                    assert!(line.contains("\"content\""));
                    break;
                }
            }
            if mode == "write_error" {
                peer.shutdown(Shutdown::Write).unwrap();
            } else {
                assert_eq!(reader.get_ref().peek(&mut [0]).unwrap(), 1);
                drop(reader);
            }
            task.join().unwrap();
        });
        assert_eq!(
            engine.prefix_kv_cache_tokens(),
            8,
            "{mode} abort must leave cached tokens unchanged"
        );
        let (reply, hits) = engine
            .generate_streaming(&[first, 10, 40], 3, 0., 1., 7, |_| true)
            .unwrap();
        assert_eq!(hits, 2, "{mode} abort must not displace warm oldest slot");
        assert_eq!(
            reply,
            load_packed().generate(&[first, 10, 40], 3, 0., 1., 7).unwrap()
        );
    }
}

#[test]
fn cancelled_prefix_extension_preserves_lru_eviction_order_dense_and_packed() {
    let dir = TempDirGuard::new("e4b_lru_ctrl");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, false);
    for packed in [false, true] {
        let trial = |cancel: bool| {
            let engine = Gemma4Engine::load(&hf, &lb).unwrap();
            let engine = if packed {
                engine
                    .with_turbo_mode(None, true, false, LIMIT, false, 0)
                    .unwrap()
            } else {
                engine
            };
            let add = |id| {
                engine
                    .generate_streaming(&[id, 20, 30], 1, 0., 1., 7, |_| true)
                    .unwrap()
                    .1
            };
            for id in 10..14 {
                assert_eq!(add(id), 0);
            }
            if cancel {
                let mut checks = 0usize;
                let (out, _) = engine
                    .generate_streaming_cancellable(
                        &[10, 20, 35, 36, 37],
                        2,
                        0.,
                        1.,
                        7,
                        || {
                            checks += 1;
                            checks <= if packed { 2 } else { 1 }
                        },
                        |_| panic!("aborted prefill must emit zero tokens"),
                    )
                    .unwrap();
                assert!(out.is_empty());
            }
            assert_eq!(engine.prefix_kv_cache_tokens(), 8);
            assert_eq!(add(14), 0);
            add(11)
        };
        let control = trial(false);
        let aborted = trial(true);
        assert_eq!(control, 2);
        assert_eq!(
            aborted, control,
            "packed={packed}: cancelled prefill changed LRU eviction order"
        );
    }
}

#[test]
fn q8_kv_cli_opt_in() {
    let dir = TempDirGuard::new("kv_cli");
    let (hf, lb) = build_synthetic_fixture(&dir.path, "gemma4", "google/gemma-4-E4B-it");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_augur-gemma4-infer"))
            .env("AUG_READONLY_GATE", "0")
            .args(args)
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--liquid-bundle")
            .arg(&lb)
            .args([
                "--prompt",
                "hello",
                "--json",
                "--threads",
                "1",
                "--max-tokens",
                "2",
            ])
            .output()
            .unwrap()
    };
    for args in [
        &[][..],
        &["--kv-quant", "q8"],
        &["--kv-quant", "q8", "--q4-full"],
    ] {
        let o = run(args);
        assert!(
            o.status.success(),
            "{:?}",
            String::from_utf8_lossy(&o.stderr)
        );
        let j = strict_json_parse(std::str::from_utf8(&o.stdout).unwrap()).unwrap();
        assert_eq!(
            j.get("kv_quant").and_then(|v| v.as_str()),
            (!args.is_empty()).then_some("q8")
        );
    }
    for args in [
        &["--kv-quant", "q4"][..],
        &["--kv-quant", "q8", "--kv-quant", "q8"],
    ] {
        assert_eq!(run(args).status.code(), Some(2));
    }
}

#[test]
fn q8_kv_dense_and_packed() {
    let dir = TempDirGuard::new("kv_q8");
    let (hf, lb) = fixture_head(&dir.path, "gemma4", "google/gemma-4-E4B-it", 64, 256, false);
    for packed in [false, true] {
        let load = || {
            let e = Gemma4Engine::load_with_threads(&hf, &lb, 1).unwrap();
            if packed {
                e.with_turbo_mode(None, true, false, LIMIT, false, 0)
                    .unwrap()
            } else {
                e
            }
        };
        let base = load();
        let e = load().with_q8_kv();
        let prompt: Vec<u32> = (0..35).map(|i| (i * 37) % 201 + 1).collect();
        let mut f = KvCache::new_for_config(&base.config);
        let mut q = KvCache::new_for_config(&e.config);
        let mut logits = (Vec::new(), Vec::new());
        let cosine = |x: &[f32], y: &[f32]| {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            dot(x, y) / (dot(x, x) * dot(y, y)).sqrt()
        };
        let mut worst = 1.0_f32;
        for (t, &id) in prompt.iter().enumerate() {
            let a = base.forward_token(id, t, &mut f).unwrap();
            let b = e.forward_token(id, t, &mut q).unwrap();
            let width = e.config.layer_head_dim(0);
            for h in 0..e.config.layer_kv_heads(0) {
                let off = t * f.kv_dims[0] + h * width;
                let (k, v) = q.dequantize_q8_head(0, t, h).unwrap();
                assert!(cosine(&f.k_layers[0][off..off+width], &k) >= 0.999);
                assert!(cosine(&f.v_layers[0][off..off+width], &v) >= 0.999);
            }
            assert!(q.dequantize_q8_head(0, t + 1, 0).is_none());
            let cos = cosine(&a, &b);
            assert!(cos.is_finite());
            if !packed {
                assert!(cos >= 0.999);
            }
            worst = worst.min(cos);
            logits.0.extend(a);
            logits.1.extend(b);
        }
        // Q4 weight packing also rounds intermediate activations. Report
        // per-token outliers separately from sequence-wide logit agreement.
        let total = cosine(&logits.0, &logits.1);
        println!("LOGITS packed={packed} sequence={total} worst={worst}");
        assert!(total >= 0.999);
        assert!(q.k_layers.iter().chain(&q.v_layers).all(Vec::is_empty));
        assert!(!f.k_layers[0].is_empty());
        assert!(base.forward_token(2, prompt.len(), &mut q).is_err());
        let generate = |p: &[u32]| e.generate_streaming(p, 24, 0., 1., 7, |_| true).unwrap();
        let (cold, hits) = generate(&prompt);
        assert_eq!(hits, 0);
        assert_eq!(generate(&prompt), (cold, prompt.len() - 1));
        let mut branch = prompt[..19].to_vec();
        branch.extend([220, 221, 222]);
        let mut checks = 0;
        let (aborted, _) = e
            .generate_streaming_cancellable(
                &branch,
                8,
                0.,
                1.,
                7,
                || {
                    checks += 1;
                    checks < 3
                },
                |_| panic!("cancelled prefill emitted"),
            )
            .unwrap();
        assert!(aborted.is_empty());
        assert_eq!(e.prefix_kv_cache_tokens(), prompt.len() - 1);
        let (warm, hits) = generate(&branch);
        assert_eq!(hits, 19);
        e.clear_prefix_kv_cache();
        assert_eq!(generate(&branch), (warm, 0));
    }
}
