// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code, unused_imports)]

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
    let hf_dir = root.join("hf");
    let lb_dir = root.join("liquid");
    fs::create_dir_all(&hf_dir).unwrap();
    fs::create_dir_all(&lb_dir).unwrap();

    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = hidden / 8;
    let global_head_dim = hidden / 4;
    let ple_dim = 4usize;
    let layer_types: Vec<String> = (0..layers)
        .map(|l| {
            if l + 1 == layers {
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
        vocab_entries.push(format!("\"▁tok{id}\": {id}"));
    }
    let tok_json = format!(
        r#"{{
  "version": "1.0",
  "pre_tokenizer": {{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}},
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
        let l_hd = if l + 1 == layers { global_head_dim } else { head_dim };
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


fn http_roundtrip(addr: std::net::SocketAddr, req: &str) -> (u16, String) {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").expect("HTTP separator");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body.to_string())
}

fn get_health(addr: std::net::SocketAddr) -> std::collections::BTreeMap<String, JsonValue> {
    let (st, body) = http_roundtrip(
        addr,
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(st, 200);
    let JsonValue::Obj(obj) = strict_json_parse(&body).unwrap() else {
        panic!("expected JSON object from /health");
    };
    obj
}

fn post_chat(
    addr: std::net::SocketAddr,
    extra_headers: &str,
    stream: bool,
    max_tokens: usize,
) -> (u16, String) {
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"hello"}}],"max_tokens":{max_tokens},"temperature":0,"stream":{stream}}}"#
    );
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_roundtrip(addr, &req)
}

#[test]
fn parse_policy_header_unit_matrix() {
    use augur_gemma4_infer::model::parse_early_exit_policy_headers as parse;
    assert!(parse([]));
    assert!(parse([("Host", "127.0.0.1")]));
    assert!(parse([("X-Augur-Early-Exit-Policy", "auto")]));
    assert!(parse([("x-augur-early-exit-policy", "  AuTo\t")]));
    assert!(parse([
        ("X-Augur-Early-Exit-Policy", "auto"),
        ("x-augur-early-exit-policy", "AUTO"),
    ]));
    assert!(!parse([("X-Augur-Early-Exit-Policy", "off")]));
    assert!(!parse([("x-AuGuR-eArLy-ExIt-PoLiCy", "\tOfF  ")]));
    // Conflicting headers fail safe to off regardless of order.
    assert!(!parse([
        ("X-Augur-Early-Exit-Policy", "auto"),
        ("X-Augur-Early-Exit-Policy", "off"),
    ]));
    assert!(!parse([
        ("X-Augur-Early-Exit-Policy", "off"),
        ("X-Augur-Early-Exit-Policy", "auto"),
    ]));
    // Unrecognized / empty values fail safe to off without crashing.
    assert!(!parse([("X-Augur-Early-Exit-Policy", "")]));
    assert!(!parse([("X-Augur-Early-Exit-Policy", "unknown-value")]));
}

#[test]
fn loopback_http_policy_off_isolation_and_health_parity() {
    exercise_policy(false);
}

#[test]
fn packed_q4_http_policy_off_isolation_and_health_parity() {
    exercise_policy(true);
}

fn exercise_policy(packed: bool) {
    let tmp = TempDir::new("policy-http");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![(0..16).collect(); 3],
        shortlist_tokens: vec![0, 1, 2, 3],
    });
    let engine = Gemma4Engine::load_with_threads(&hf, &lb, 1)
        .unwrap()
        .with_neuron_fastpath(
            NeuronFastpathState::new(Some(idx), 0.0, Some(0.000001), 0, None).unwrap(),
        )
        .unwrap();
    let eng = Arc::new(if packed {
        engine.with_turbo_mode(None, true, false, 1 << 24, false, 0).unwrap()
    } else {
        engine
    });
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf.join("tokenizer.json"),
            eng.config.bos_token_id,
            eng.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let lock = Arc::new(std::sync::Mutex::new(()));
    let seq = Arc::new(AtomicU64::new(0));
    let srv = std::thread::spawn(move || {
        // Serve exactly the fixed sequence of requests for this test (no leaked daemon thread).
        for _ in 0..13 {
            let (stream, _) = listener.accept().unwrap();
            augur_gemma4_infer::model::handle_http_tcp_client(stream, &eng, &tok, &lock, &seq);
        }
    });

    // 1. Initial /health exposes all 6 parity keys + legacy keys.
    let h0 = get_health(addr);
    for key in [
        "ok",
        "ready",
        "status",
        "neuron_index_loaded",
        "sparse_ffn_hits",
        "sparse_ffn_rows_skipped",
        "shortlist_hits",
        "shortlist_fallbacks",
        "early_exit_tokens",
        "early_exits",
        "early_exit_policy_off_requests",
        "disconnect_aborts",
    ] {
        assert!(h0.contains_key(key), "missing /health key {key}");
    }
    assert_eq!(h0.get("neuron_index_loaded"), Some(&JsonValue::Bool(true)));
    assert_eq!(h0.get("early_exits"), Some(&JsonValue::Int(0)));
    assert_eq!(h0.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(0)));
    assert_eq!(h0.get("sparse_ffn_hits"), Some(&JsonValue::Int(0)));
    assert_eq!(h0.get("disconnect_aborts"), Some(&JsonValue::Int(0)));

    // 2. Non-streaming with mixed-case X-Augur-Early-Exit-Policy: off suppresses early exit.
    let (st, _) = post_chat(addr, "x-AuGuR-eArLy-ExIt-PoLiCy:  OfF \t\r\n", false, 1);
    assert_eq!(st, 200);
    let h1 = get_health(addr);
    assert_eq!(h1.get("early_exits"), Some(&JsonValue::Int(0)));
    assert_eq!(h1.get("early_exit_tokens"), Some(&JsonValue::Int(0)));
    assert_eq!(h1.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(1)));
    let JsonValue::Int(sf1) = h1["sparse_ffn_hits"] else { panic!() };
    assert!(sf1 > 0, "expected sparse_ffn_hits > 0");

    // 3. Streaming SSE with policy off also suppresses early exit and completes cleanly.
    let (st_sse, sse_body) = post_chat(addr, "X-Augur-Early-Exit-Policy: off\r\n", true, 1);
    assert_eq!(st_sse, 200);
    assert!(sse_body.ends_with("data: [DONE]\n\n"), "sse={sse_body}");
    let h2 = get_health(addr);
    assert_eq!(h2.get("early_exits"), Some(&JsonValue::Int(0)));
    assert_eq!(h2.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(2)));

    // 4. Conflicting headers (auto + off) fail safe to off.
    let (st_c, _) = post_chat(
        addr,
        "X-Augur-Early-Exit-Policy: auto\r\nx-augur-early-exit-policy: OFF\r\n",
        false,
        1,
    );
    assert_eq!(st_c, 200);
    let h3 = get_health(addr);
    assert_eq!(h3.get("early_exits"), Some(&JsonValue::Int(0)));
    assert_eq!(h3.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(3)));

    // 5. Unknown policy value fails safe to off without crashing.
    let (st_u, _) = post_chat(addr, "X-Augur-Early-Exit-Policy: invalid_mode\r\n", false, 1);
    assert_eq!(st_u, 200);
    let h4 = get_health(addr);
    assert_eq!(h4.get("early_exits"), Some(&JsonValue::Int(0)));
    assert_eq!(h4.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(4)));

    // 6. Subsequent auto request STILL allows early exit (zero cross-request mutation).
    let (st_a, _) = post_chat(addr, "X-Augur-Early-Exit-Policy: AUTO\r\n", false, 1);
    assert_eq!(st_a, 200);
    let h5 = get_health(addr);
    let JsonValue::Int(ee5) = h5["early_exits"] else { panic!() };
    assert!(ee5 > 0, "expected early_exits > 0 after auto request");
    assert_eq!(h5.get("early_exit_tokens"), Some(&JsonValue::Int(ee5)));
    assert_eq!(h5.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(4)));

    // 7. Subsequent header-absent request also allows early exit.
    let (st_abs, _) = post_chat(addr, "", false, 1);
    assert_eq!(st_abs, 200);
    let h6 = get_health(addr);
    let JsonValue::Int(ee6) = h6["early_exits"] else { panic!() };
    assert!(ee6 > ee5, "expected early_exits to advance on absent header ({ee6} > {ee5})");
    assert_eq!(h6.get("early_exit_policy_off_requests"), Some(&JsonValue::Int(4)));

    srv.join().unwrap();
}

#[test]
fn health_alias_fields_match_single_snapshot_under_concurrency() {
    let tmp = TempDir::new("policy-health-snap");
    let (hf, lb) = make_fixture(tmp.path(), 32, 64, 3, 32);
    let idx = Arc::new(NeuronIndex {
        num_layers: 3,
        intermediate_size: 64,
        vocab_size: 32,
        layer_rows: vec![(0..16).collect(); 3],
        shortlist_tokens: vec![0, 1, 2, 3],
    });
    let engine = Arc::new(
        Gemma4Engine::load_with_threads(&hf, &lb, 1)
            .unwrap()
            .with_neuron_fastpath(
                NeuronFastpathState::new(Some(idx), 0.0, Some(0.000001), 0, None).unwrap(),
            )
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
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let eng_srv = Arc::clone(&engine);
    let tok_srv = Arc::clone(&tok);
    let lock = Arc::new(std::sync::Mutex::new(()));
    let seq = Arc::new(AtomicU64::new(0));
    let srv = std::thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        while !stop_srv.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    augur_gemma4_infer::model::handle_http_tcp_client(
                        stream, &eng_srv, &tok_srv, &lock, &seq,
                    );
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(_) => break,
            }
        }
    });

    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_w = Arc::clone(&done);
    let eng_w = Arc::clone(&engine);
    let tok_w = Arc::clone(&tok);
    let writer = std::thread::spawn(move || {
        let ids = tok_w.encode("hello", true);
        let mut i = 0u64;
        while !done_w.load(std::sync::atomic::Ordering::Relaxed) {
            let _ = eng_w.generate_streaming(&ids, 2, 0.0, 0.95, i, |_| true);
            i += 1;
        }
    });

    for sample in 0..120 {
        let h = get_health(addr);
        assert_eq!(
            h.get("early_exit_tokens"),
            h.get("early_exits"),
            "sample {sample}: early-exit alias mismatch: {h:?}"
        );
        assert_eq!(
            h.get("aborted_disconnects"),
            h.get("disconnect_aborts"),
            "sample {sample}: disconnect alias mismatch: {h:?}"
        );
    }

    done.store(true, std::sync::atomic::Ordering::Relaxed);
    writer.join().unwrap();
    let final_h = get_health(addr);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    srv.join().unwrap();
    assert!(
        matches!(final_h.get("early_exit_tokens"), Some(JsonValue::Int(n)) if *n > 0),
        "expected concurrent inference to increment early_exit_tokens: {final_h:?}"
    );
    assert_eq!(final_h.get("early_exit_tokens"), final_h.get("early_exits"));
    assert_eq!(final_h.get("aborted_disconnects"), final_h.get("disconnect_aborts"));
}
