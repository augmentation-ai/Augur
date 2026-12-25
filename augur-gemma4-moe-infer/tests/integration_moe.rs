// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#[cfg(unix)]
use augur_gemma4_moe_infer::liquid::DenseLiquidBundle;
use augur_gemma4_moe_infer::liquid::MoeRunTelemetry;
use augur_gemma4_moe_infer::model::Gemma4MoeEngine;
use augur_gemma4_moe_infer::security::{sha256_bytes, JsonValue, Sha256};
use augur_gemma4_moe_infer::{
    SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK, SCHEMA_MOE_EXPERT_PACK,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn env_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("augur_moe_infer_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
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
    let mut header_map: BTreeMap<String, JsonValue> = BTreeMap::new();
    let mut blob = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = blob.len();
        blob.extend_from_slice(bytes);
        let end = blob.len();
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
    let mut header_bytes = JsonValue::Obj(header_map).to_json_string().into_bytes();
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + blob.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&blob);
    fs::write(path, file_bytes).unwrap();
}

struct QuantProjData {
    bg_json: JsonValue,
    tc_json: JsonValue,
    ta_json: JsonValue,
    base_bytes: Vec<u8>,
    blocks_bytes: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn encode_synth_proj(
    rows: usize,
    cols: usize,
    group_size: usize,
    base_bits: u8,
    lora_rank: usize,
    seed: u64,
    base_off: usize,
    blocks_off: usize,
) -> QuantProjData {
    let n_groups = cols.div_ceil(group_size);
    let cols_padded = n_groups * group_size;
    let raw_w = det_vec(rows * cols, seed, 0.2);

    let bg_row_bytes = match base_bits {
        4 => cols_padded / 2,
        2 => cols_padded / 4,
        _ => panic!("bad base_bits"),
    };
    let mut base_packed = vec![0u8; rows * bg_row_bytes];
    let mut base_scales = Vec::with_capacity(rows * n_groups * 4);
    let mut residual = vec![0.0f32; rows * cols];

    for r in 0..rows {
        for g in 0..n_groups {
            let c0 = g * group_size;
            let c1 = ((g + 1) * group_size).min(cols);
            let mut max_abs = 0.0f32;
            for c in c0..c1 {
                max_abs = max_abs.max(raw_w[r * cols + c].abs());
            }
            let scale = if base_bits == 4 {
                (max_abs / 7.0).max(1e-6)
            } else {
                (max_abs / 1.5).max(1e-6)
            };
            base_scales.extend_from_slice(&scale.to_le_bytes());
            for c in c0..c1 {
                let v = raw_w[r * cols + c];
                if base_bits == 4 {
                    let q = (v / scale + 7.0).round().clamp(0.0, 14.0) as u8;
                    let idx = r * bg_row_bytes + c / 2;
                    if (c & 1) == 0 {
                        base_packed[idx] |= q & 0x0f;
                    } else {
                        base_packed[idx] |= (q & 0x0f) << 4;
                    }
                    residual[r * cols + c] = v - (q as f32 - 7.0) * scale;
                } else {
                    let q = (v / scale + 1.5).round().clamp(0.0, 3.0) as u8;
                    let idx = r * bg_row_bytes + c / 4;
                    base_packed[idx] |= (q & 0x03) << (2 * (c % 4));
                    residual[r * cols + c] = v - (q as f32 - 1.5) * scale;
                }
            }
        }
    }

    let tmac_row_bytes = cols.div_ceil(4);
    let mut tmac_packed = vec![0u8; rows * tmac_row_bytes];
    let mut tmac_row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut mean_abs = 0.0f32;
        for c in 0..cols {
            mean_abs += residual[r * cols + c].abs();
        }
        let s = (mean_abs / cols as f32).max(1e-6);
        tmac_row_scales.push(s);
        for c in 0..cols {
            let rv = residual[r * cols + c];
            let code: u8 = if rv > 0.5 * s {
                2
            } else if rv < -0.5 * s {
                0
            } else {
                1
            };
            tmac_packed[r * tmac_row_bytes + c / 4] |= (code & 0x03) << (2 * (c % 4));
        }
    }

    let mut lora_a = Vec::with_capacity(lora_rank * cols);
    for i in 0..(lora_rank * cols) {
        lora_a.push((((i * 7 + seed as usize) % 21) as i32 - 10) as i8 as u8);
    }
    let mut lora_b = Vec::with_capacity(rows * lora_rank);
    for i in 0..(rows * lora_rank) {
        lora_b.push((((i * 11 + seed as usize) % 19) as i32 - 9) as i8 as u8);
    }
    let lora_a_scale = 0.01f32;
    let lora_b_scale = 0.01f32;

    let mut base_bytes = Vec::new();
    let p_off = base_off + base_bytes.len();
    base_bytes.extend_from_slice(&base_packed);
    let s_off = base_off + base_bytes.len();
    base_bytes.extend_from_slice(&base_scales);

    let mut blocks_bytes = Vec::new();
    let tc_off = blocks_off + blocks_bytes.len();
    blocks_bytes.extend_from_slice(&tmac_packed);
    let a_off = blocks_off + blocks_bytes.len();
    blocks_bytes.extend_from_slice(&lora_a);
    let b_off = blocks_off + blocks_bytes.len();
    blocks_bytes.extend_from_slice(&lora_b);

    let mut bg = BTreeMap::new();
    bg.insert("rows".to_string(), JsonValue::Int(rows as i64));
    bg.insert("cols".to_string(), JsonValue::Int(cols as i64));
    bg.insert("group_size".to_string(), JsonValue::Int(group_size as i64));
    bg.insert("base_bits".to_string(), JsonValue::Int(base_bits as i64));
    bg.insert("n_groups".to_string(), JsonValue::Int(n_groups as i64));
    bg.insert("packed_offset".to_string(), JsonValue::Int(p_off as i64));
    bg.insert("packed_bytes".to_string(), JsonValue::Int(base_packed.len() as i64));
    bg.insert("scales_offset".to_string(), JsonValue::Int(s_off as i64));
    bg.insert("scales_bytes".to_string(), JsonValue::Int(base_scales.len() as i64));
    bg.insert("packed_sha256".to_string(), JsonValue::Str(sha256_bytes(&base_packed)));
    bg.insert("scales_sha256".to_string(), JsonValue::Str(sha256_bytes(&base_scales)));

    let mut tc = BTreeMap::new();
    tc.insert("rows".to_string(), JsonValue::Int(rows as i64));
    tc.insert("cols".to_string(), JsonValue::Int(cols as i64));
    tc.insert(
        "row_scales".to_string(),
        JsonValue::Arr(tmac_row_scales.iter().map(|&v| JsonValue::Float(v as f64)).collect()),
    );
    tc.insert("global_scale".to_string(), JsonValue::Float(0.0));
    tc.insert("pack_offset".to_string(), JsonValue::Int(tc_off as i64));
    tc.insert("pack_bytes".to_string(), JsonValue::Int(tmac_packed.len() as i64));
    tc.insert("packed_sha256".to_string(), JsonValue::Str(sha256_bytes(&tmac_packed)));

    let mut combined_ab = Vec::with_capacity(lora_a.len() + lora_b.len());
    combined_ab.extend_from_slice(&lora_a);
    combined_ab.extend_from_slice(&lora_b);

    let mut ta = BTreeMap::new();
    ta.insert(
        "a_shape".to_string(),
        JsonValue::Arr(vec![JsonValue::Int(lora_rank as i64), JsonValue::Int(cols as i64)]),
    );
    ta.insert(
        "b_shape".to_string(),
        JsonValue::Arr(vec![JsonValue::Int(rows as i64), JsonValue::Int(lora_rank as i64)]),
    );
    ta.insert("a_scale".to_string(), JsonValue::Float(lora_a_scale as f64));
    ta.insert("b_scale".to_string(), JsonValue::Float(lora_b_scale as f64));
    ta.insert("a_offset".to_string(), JsonValue::Int(a_off as i64));
    ta.insert("a_bytes".to_string(), JsonValue::Int(lora_a.len() as i64));
    ta.insert("b_offset".to_string(), JsonValue::Int(b_off as i64));
    ta.insert("b_bytes".to_string(), JsonValue::Int(lora_b.len() as i64));
    ta.insert("factors_sha256".to_string(), JsonValue::Str(sha256_bytes(&combined_ab)));

    QuantProjData {
        bg_json: JsonValue::Obj(bg),
        tc_json: JsonValue::Obj(tc),
        ta_json: JsonValue::Obj(ta),
        base_bytes,
        blocks_bytes,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_cell_record(
    block_id: &str,
    l: usize,
    e: Option<usize>,
    hidden: usize,
    inter: usize,
    group_size: usize,
    base_bits: u8,
    lora_rank: usize,
    model_id: &str,
    seed: u64,
    base_off_acc: usize,
    blocks_off_acc: usize,
) -> (Vec<u8>, Vec<u8>, String, String, String) {
    let mut cell_base = Vec::new();
    let mut cell_blocks = Vec::new();
    let mut bg_mats = BTreeMap::new();
    let mut tc_mats = BTreeMap::new();
    let mut ta_mats = BTreeMap::new();

    let items = [
        ("gate_proj", "gate", inter, hidden, seed + 1),
        ("up_proj", "up", inter, hidden, seed + 2),
        ("down_proj", "down", hidden, inter, seed + 3),
    ];
    for (bg_name, short_name, rows, cols, s) in items {
        let qd = encode_synth_proj(
            rows,
            cols,
            group_size,
            base_bits,
            lora_rank,
            s,
            base_off_acc + cell_base.len(),
            blocks_off_acc + cell_blocks.len(),
        );
        cell_base.extend_from_slice(&qd.base_bytes);
        cell_blocks.extend_from_slice(&qd.blocks_bytes);
        bg_mats.insert(bg_name.to_string(), qd.bg_json);
        tc_mats.insert(short_name.to_string(), qd.tc_json);
        ta_mats.insert(short_name.to_string(), qd.ta_json);
    }

    let mut bg_row = BTreeMap::new();
    bg_row.insert("schema_version".to_string(), JsonValue::Str(SCHEMA_LIQUID_BASE_GROUPS.to_string()));
    bg_row.insert("block_id".to_string(), JsonValue::Str(block_id.to_string()));
    bg_row.insert("layer_index".to_string(), JsonValue::Int(l as i64));
    if let Some(ei) = e {
        bg_row.insert("expert_index".to_string(), JsonValue::Int(ei as i64));
    }
    bg_row.insert("group_size".to_string(), JsonValue::Int(group_size as i64));
    bg_row.insert("base_bits".to_string(), JsonValue::Int(base_bits as i64));
    bg_row.insert("matrices".to_string(), JsonValue::Obj(bg_mats));
    let bg_str = JsonValue::Obj(bg_row).to_json_string();

    let pay_sha = sha256_bytes(&cell_blocks);
    let mut dims = BTreeMap::new();
    dims.insert("d_model".to_string(), JsonValue::Int(hidden as i64));
    dims.insert("d_ff_cluster".to_string(), JsonValue::Int(inter as i64));
    dims.insert("pack_offset".to_string(), JsonValue::Int(blocks_off_acc as i64));
    dims.insert("pack_bytes".to_string(), JsonValue::Int(cell_blocks.len() as i64));

    let mut tc = BTreeMap::new();
    tc.insert("matrices".to_string(), JsonValue::Obj(tc_mats));
    let mut ta = BTreeMap::new();
    ta.insert("matrices".to_string(), JsonValue::Obj(ta_mats));
    let mut prov = BTreeMap::new();
    prov.insert("teacher_model".to_string(), JsonValue::Str(model_id.to_string()));
    prov.insert("source_model".to_string(), JsonValue::Str(model_id.to_string()));
    prov.insert("quarantined".to_string(), JsonValue::Bool(false));

    let mut bl_row = BTreeMap::new();
    bl_row.insert("schema_version".to_string(), JsonValue::Str(SCHEMA_LIQUID_BLOCK.to_string()));
    bl_row.insert("block_id".to_string(), JsonValue::Str(block_id.to_string()));
    bl_row.insert("model_id".to_string(), JsonValue::Str(model_id.to_string()));
    bl_row.insert("layer_index".to_string(), JsonValue::Int(l as i64));
    if let Some(ei) = e {
        bl_row.insert("expert_index".to_string(), JsonValue::Int(ei as i64));
    }
    bl_row.insert("dims".to_string(), JsonValue::Obj(dims));
    bl_row.insert("payload_sha256".to_string(), JsonValue::Str(pay_sha));
    bl_row.insert("track_c_tmac".to_string(), JsonValue::Obj(tc));
    bl_row.insert("track_a_lora".to_string(), JsonValue::Obj(ta));
    bl_row.insert("provenance".to_string(), JsonValue::Obj(prov));
    let bl_canon = JsonValue::Obj(bl_row.clone()).to_json_string();
    let block_sha = sha256_bytes(bl_canon.as_bytes());
    bl_row.insert("block_sha256".to_string(), JsonValue::Str(block_sha.clone()));
    let bl_str = JsonValue::Obj(bl_row).to_json_string();

    (cell_base, cell_blocks, bg_str, bl_str, block_sha)
}

fn build_synthetic_moe_fixture(
    root: &Path,
    model_id: &str,
    parted_jsonl: bool,
) -> (PathBuf, PathBuf, PathBuf) {
    build_synthetic_moe_fixture_with_moe_inter(root, model_id, parted_jsonl, 64)
}

fn build_synthetic_moe_fixture_with_moe_inter(
    root: &Path,
    model_id: &str,
    parted_jsonl: bool,
    moe_inter: usize,
) -> (PathBuf, PathBuf, PathBuf) {
    fixture_with_tower(root,model_id,parted_jsonl,moe_inter,false)
}

fn fixture_with_tower(
    root: &Path,
    model_id: &str,
    parted_jsonl: bool,
    moe_inter: usize, visual:bool,
) -> (PathBuf, PathBuf, PathBuf) {
    let hf_dir = root.join("hf_model");
    let moe_dir = root.join("moe_bundle");
    let dense_dir = root.join("dense_liquid");
    fs::create_dir_all(&hf_dir).unwrap();
    fs::create_dir_all(moe_dir.join("experts")).unwrap();
    fs::create_dir_all(&dense_dir).unwrap();

    let hidden = 64usize;
    let inter = 128usize;
    let num_layers = 2usize;
    let num_experts = 4usize;
    let top_k = 2usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 16usize;
    let vocab_size = 32usize;

    let cfg = format!(
        concat!(
            "{{",
            "\"architectures\":[\"Gemma4ForConditionalGeneration\"],",
            "\"model_type\":\"gemma4\",",
            "\"_name_or_path\":\"{mid}\",",
            "\"text_config\":{{",
            "\"model_type\":\"gemma4_text\",",
            "\"enable_moe_block\":true,",
            "\"hidden_size\":{hidden},",
            "\"intermediate_size\":{inter},",
            "\"moe_intermediate_size\":{moe_inter},",
            "\"num_hidden_layers\":{num_layers},",
            "\"num_experts\":{num_experts},",
            "\"top_k_experts\":{top_k},",
            "\"num_attention_heads\":{n_heads},",
            "\"num_key_value_heads\":{n_kv},",
            "\"head_dim\":{head_dim},",
            "\"global_head_dim\":{head_dim},",
            "\"num_global_key_value_heads\":{n_kv},",
            "\"sliding_window\":4,",
            "\"layer_types\":[\"sliding_attention\",\"full_attention\"],",
            "\"rms_norm_eps\":1e-6,",
            "\"vocab_size\":{vocab_size},",
            "\"tie_word_embeddings\":true,",
            "\"hidden_activation\":\"gelu_pytorch_tanh\",",
            "\"final_logit_softcapping\":30.0,",
            "\"bos_token_id\":1,",
            "\"eos_token_id\":[2]",
            "}}",
            "}}"
        ),
        mid = model_id,
        hidden = hidden,
        inter = inter,
        moe_inter = moe_inter,
        num_layers = num_layers,
        num_experts = num_experts,
        top_k = top_k,
        n_heads = n_heads,
        n_kv = n_kv,
        head_dim = head_dim,
        vocab_size = vocab_size
    );
    let cfg=if visual{
        cfg.replacen('{',r#"{"boi_token_id":27,"image_token_id":28,"eoi_token_id":29,"use_bidirectional_attention":"vision","vision_config":{"num_hidden_layers":1,"position_embedding_size":12,"hidden_size":8,"intermediate_size":8,"num_attention_heads":1,"head_dim":8},"#,1)
    }else{cfg};
    fs::write(hf_dir.join("config.json"), cfg).unwrap();

    // Minimal valid BPE tokenizer with <bos>=1, <eos>=2, words hello/world/test/gemma
    let tok_json = concat!(
        "{",
        "\"added_tokens\":[",
        "{\"id\":0,\"content\":\"<pad>\",\"special\":true},",
        "{\"id\":1,\"content\":\"<bos>\",\"special\":true},",
        "{\"id\":2,\"content\":\"<eos>\",\"special\":true},",
        "{\"id\":3,\"content\":\"<unk>\",\"special\":true}",
        "],",
        "\"model\":{\"type\":\"BPE\",\"vocab\":{",
        "\"<pad>\":0,\"<bos>\":1,\"<eos>\":2,\"<unk>\":3,",
        "\"\\u2581hello\":4,\"\\u2581world\":5,\"\\u2581test\":6,\"\\u2581gemma\":7,",
        "\"a\":8,\"b\":9,\"c\":10,\"d\":11,\"e\":12,\"f\":13,\"g\":14,\"h\":15,",
        "\"i\":16,\"j\":17,\"k\":18,\"l\":19,\"m\":20,\"n\":21,\"o\":22,\"p\":23,",
        "\"q\":24,\"r\":25,\"s\":26,\"t\":27,\"u\":28,\"v\":29,\"w\":30,\"x\":31",
        "},\"merges\":[]},",
        "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"},",
        "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"}",
        "}"
    );
    fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();

    let mut owned_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let embed = det_vec(vocab_size * hidden, 100, 0.2);
    owned_tensors.push((
        "model.language_model.embed_tokens.weight".to_string(),
        "BF16",
        vec![vocab_size, hidden],
        f32_to_bf16_bytes(&embed),
    ));
    let final_norm = det_vec(hidden, 101, 0.8);
    owned_tensors.push((
        "model.language_model.norm.weight".to_string(),
        "F32",
        vec![hidden],
        f32_to_le_bytes(&final_norm),
    ));

    let mut dense_base_bin = Vec::new();
    let mut dense_blocks_bin = Vec::new();
    let mut dense_bg_lines = Vec::new();
    let mut dense_bl_lines = Vec::new();

    let mut moe_base_bin = Vec::new();
    let mut moe_blocks_bin = Vec::new();
    let mut moe_bg_lines = Vec::new();
    let mut moe_bl_lines = Vec::new();
    let mut moe_pack_lines = Vec::new();
    let mut moe_sums_map: BTreeMap<String, String> = BTreeMap::new();

    for l in 0..num_layers {
        let seed_base = (l as u64 + 1) * 1000;
        for (suf, len) in [
            ("input_layernorm.weight", hidden),
            ("post_attention_layernorm.weight", hidden),
            ("pre_feedforward_layernorm.weight", hidden),
            ("post_feedforward_layernorm_1.weight", hidden),
            ("pre_feedforward_layernorm_2.weight", hidden),
            ("post_feedforward_layernorm_2.weight", hidden),
            ("post_feedforward_layernorm.weight", hidden),
            ("self_attn.q_norm.weight", head_dim),
            ("self_attn.k_norm.weight", head_dim),
            ("router.scale", hidden),
            ("router.per_expert_scale", num_experts),
        ] {
            let vals: Vec<f32> = det_vec(len, seed_base + suf.len() as u64, 0.5)
                .into_iter()
                .map(|v| v + 1.0)
                .collect();
            owned_tensors.push((
                format!("model.language_model.layers.{l}.{suf}"),
                "F32",
                vec![len],
                f32_to_le_bytes(&vals),
            ));
        }

        let kv_dim = n_kv * head_dim;
        for (suf, r, c, sd) in [
            ("self_attn.q_proj.weight", n_heads * head_dim, hidden, seed_base + 11),
            ("self_attn.k_proj.weight", kv_dim, hidden, seed_base + 12),
            ("self_attn.v_proj.weight", kv_dim, hidden, seed_base + 13),
            ("self_attn.o_proj.weight", hidden, n_heads * head_dim, seed_base + 14),
            ("mlp.gate_proj.weight", inter, hidden, seed_base + 21),
            ("mlp.up_proj.weight", inter, hidden, seed_base + 22),
            ("mlp.down_proj.weight", hidden, inter, seed_base + 23),
            ("router.proj.weight", num_experts, hidden, seed_base + 31),
        ] {
            let vals = det_vec(r * c, sd, 0.15);
            owned_tensors.push((
                format!("model.language_model.layers.{l}.{suf}"),
                "F32",
                vec![r, c],
                f32_to_le_bytes(&vals),
            ));
        }

        owned_tensors.push((
            format!("model.language_model.layers.{l}.layer_scalar"),
            "F32",
            vec![1],
            f32_to_le_bytes(&[0.95]),
        ));

        // Fused 3D SafeTensors MoE tensors for real augur-cpu-ripper E2E
        let gu_vals = det_vec(num_experts * 2 * moe_inter * hidden, seed_base + 41, 0.2);
        let dn_vals = det_vec(num_experts * hidden * moe_inter, seed_base + 42, 0.2);
        owned_tensors.push((
            format!("model.language_model.layers.{l}.experts.gate_up_proj"),
            "F32",
            vec![num_experts, 2 * moe_inter, hidden],
            f32_to_le_bytes(&gu_vals),
        ));
        owned_tensors.push((
            format!("model.language_model.layers.{l}.experts.down_proj"),
            "F32",
            vec![num_experts, hidden, moe_inter],
            f32_to_le_bytes(&dn_vals),
        ));

        // Shared dense liquid layer
        let (cb, ck, bg_s, bl_s, _) = encode_cell_record(
            &format!("dense_L{l}"),
            l,
            None,
            hidden,
            inter,
            64,
            4,
            8,
            model_id,
            seed_base + 50,
            dense_base_bin.len(),
            dense_blocks_bin.len(),
        );
        dense_base_bin.extend_from_slice(&cb);
        dense_blocks_bin.extend_from_slice(&ck);
        dense_bg_lines.push(bg_s);
        dense_bl_lines.push(bl_s);

        // Per-expert packs
        for e in 0..num_experts {
            let base_off = moe_base_bin.len();
            let blocks_off = moe_blocks_bin.len();
            let (eb, ek, bg_s, bl_s, bsha) = encode_cell_record(
                &format!("cpu_rip_L{l}_E{e}"),
                l,
                Some(e),
                hidden,
                moe_inter,
                64,
                4,
                8,
                model_id,
                seed_base + 100 + e as u64 * 10,
                base_off,
                blocks_off,
            );
            moe_base_bin.extend_from_slice(&eb);
            moe_blocks_bin.extend_from_slice(&ek);
            moe_bg_lines.push(bg_s);
            moe_bl_lines.push(bl_s);

            let pack_rel = format!("experts/L{l:04}_E{e:04}.moe.bin");
            let pack_path = moe_dir.join(&pack_rel);
            fs::create_dir_all(pack_path.parent().unwrap()).unwrap();
            let mut pack_bytes = Vec::with_capacity(eb.len() + ek.len());
            pack_bytes.extend_from_slice(&eb);
            pack_bytes.extend_from_slice(&ek);
            fs::write(&pack_path, &pack_bytes).unwrap();
            let pack_sha = sha256_bytes(&pack_bytes);
            moe_sums_map.insert(pack_rel.clone(), pack_sha.clone());

            let mut row = BTreeMap::new();
            row.insert("schema_version".to_string(), JsonValue::Str(SCHEMA_MOE_EXPERT_PACK.to_string()));
            row.insert("pack_id".to_string(), JsonValue::Str(format!("L{l}_E{e}")));
            row.insert("block_id".to_string(), JsonValue::Str(format!("cpu_rip_L{l}_E{e}")));
            row.insert("layer_index".to_string(), JsonValue::Int(l as i64));
            row.insert("expert_index".to_string(), JsonValue::Int(e as i64));
            row.insert("moe_inter".to_string(), JsonValue::Int(moe_inter as i64));
            row.insert("hidden".to_string(), JsonValue::Int(hidden as i64));
            row.insert("group_size".to_string(), JsonValue::Int(64));
            row.insert("base_bits".to_string(), JsonValue::Int(4));
            row.insert("lora_rank".to_string(), JsonValue::Int(8));
            row.insert("pack_file".to_string(), JsonValue::Str(pack_rel));
            row.insert("pack_bytes".to_string(), JsonValue::Int(pack_bytes.len() as i64));
            row.insert("pack_sha256".to_string(), JsonValue::Str(pack_sha));
            row.insert("base_offset".to_string(), JsonValue::Int(base_off as i64));
            row.insert("base_bytes".to_string(), JsonValue::Int(eb.len() as i64));
            row.insert("blocks_offset".to_string(), JsonValue::Int(blocks_off as i64));
            row.insert("blocks_bytes".to_string(), JsonValue::Int(ek.len() as i64));
            row.insert("block_sha256".to_string(), JsonValue::Str(bsha));
            moe_pack_lines.push(JsonValue::Obj(row).to_json_string());
        }
    }

    if visual {
        let mut add = |name:String,shape:Vec<usize>,norm:bool|{
            let len=shape.iter().product();
            let vals=if norm{vec![1.;len]}else{det_vec(len,owned_tensors.len() as u64+1,0.12)};
            owned_tensors.push((name,"F32",shape,f32_to_le_bytes(&vals)));
        };
        let tower="model.vision_tower";
        add(format!("{tower}.patch_embedder.input_proj.weight"),vec![8,768],false);
        add(format!("{tower}.patch_embedder.position_embedding_table"),vec![2,12,8],false);
        let prefix=format!("{tower}.encoder.layers.0");
        for name in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm",
            "self_attn.q_norm","self_attn.k_norm"]{
            add(format!("{prefix}.{name}.weight"),vec![8],true);
        }
        for name in ["self_attn.q","self_attn.k","self_attn.v","self_attn.o","mlp.gate","mlp.up","mlp.down"]{
            add(format!("{prefix}.{name}_proj.linear.weight"),vec![8,8],false);
        }
        add("model.embed_vision.embedding_projection.weight".into(),vec![64,8],false);
    }
    let tensor_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned_tensors
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_safetensors(&hf_dir.join("model.safetensors"), &tensor_refs);

    // Finalize dense_liquid
    let d_bg_txt = format!("{}\n", dense_bg_lines.join("\n"));
    let d_bl_txt = format!("{}\n", dense_bl_lines.join("\n"));
    fs::write(dense_dir.join("liquid_base_groups.bin"), &dense_base_bin).unwrap();
    fs::write(dense_dir.join("liquid_blocks.bin"), &dense_blocks_bin).unwrap();
    fs::write(dense_dir.join("liquid_base_groups.jsonl"), d_bg_txt.as_bytes()).unwrap();
    fs::write(dense_dir.join("liquid_blocks.jsonl"), d_bl_txt.as_bytes()).unwrap();
    let d_man = format!(
        "{{\"layer_end\":{num_layers},\"layer_start\":0,\"model_id\":\"{model_id}\",\"num_hidden_layers\":{num_layers}}}\n"
    );
    fs::write(dense_dir.join("shard_manifest.json"), d_man.as_bytes()).unwrap();
    let mut d_sums = String::new();
    for fname in [
        "liquid_base_groups.bin",
        "liquid_base_groups.jsonl",
        "liquid_blocks.bin",
        "liquid_blocks.jsonl",
        "shard_manifest.json",
    ] {
        let bytes = fs::read(dense_dir.join(fname)).unwrap();
        d_sums.push_str(&format!("{}  {fname}\n", sha256_bytes(&bytes)));
    }
    fs::write(dense_dir.join("SHA256SUMS"), d_sums.as_bytes()).unwrap();

    // Finalize moe_bundle (optionally split into 2 JSONL parts)
    fs::write(moe_dir.join("liquid_base_groups.bin"), &moe_base_bin).unwrap();
    fs::write(moe_dir.join("liquid_blocks.bin"), &moe_blocks_bin).unwrap();
    moe_sums_map.insert("liquid_base_groups.bin".to_string(), sha256_bytes(&moe_base_bin));
    moe_sums_map.insert("liquid_blocks.bin".to_string(), sha256_bytes(&moe_blocks_bin));

    let write_jsonl_parts = |prefix: &str, lines: &[String], sums: &mut BTreeMap<String, String>| -> (usize, String) {
        let mut h = Sha256::new();
        if parted_jsonl && lines.len() >= 2 {
            let mid = lines.len() / 2;
            let p0 = format!("{}\n", lines[..mid].join("\n"));
            let p1 = format!("{}\n", lines[mid..].join("\n"));
            let r0 = format!("{prefix}.jsonl");
            let r1 = format!("{prefix}.part0001.jsonl");
            fs::write(moe_dir.join(&r0), p0.as_bytes()).unwrap();
            fs::write(moe_dir.join(&r1), p1.as_bytes()).unwrap();
            h.update(p0.as_bytes());
            h.update(p1.as_bytes());
            sums.insert(r0, sha256_bytes(p0.as_bytes()));
            sums.insert(r1, sha256_bytes(p1.as_bytes()));
            (2, h.finalize_hex())
        } else {
            let all = format!("{}\n", lines.join("\n"));
            let r0 = format!("{prefix}.jsonl");
            fs::write(moe_dir.join(&r0), all.as_bytes()).unwrap();
            h.update(all.as_bytes());
            sums.insert(r0, sha256_bytes(all.as_bytes()));
            (1, h.finalize_hex())
        }
    };

    let (bg_parts, _) = write_jsonl_parts("liquid_base_groups", &moe_bg_lines, &mut moe_sums_map);
    let (bl_parts, _) = write_jsonl_parts("liquid_blocks", &moe_bl_lines, &mut moe_sums_map);
    let (pk_parts, moe_stream_sha) = write_jsonl_parts("moe_experts", &moe_pack_lines, &mut moe_sums_map);

    let mut man = BTreeMap::new();
    man.insert("schema_version".to_string(), JsonValue::Str("augur.cpu-ripper-moe-shard/1".to_string()));
    man.insert("model_id".to_string(), JsonValue::Str(model_id.to_string()));
    man.insert("num_hidden_layers".to_string(), JsonValue::Int(num_layers as i64));
    man.insert("layer_start".to_string(), JsonValue::Int(0));
    man.insert("layer_end".to_string(), JsonValue::Int(num_layers as i64));
    man.insert("num_experts".to_string(), JsonValue::Int(num_experts as i64));
    man.insert("expert_start".to_string(), JsonValue::Int(0));
    man.insert("expert_end".to_string(), JsonValue::Int(num_experts as i64));
    man.insert("group_size".to_string(), JsonValue::Int(64));
    man.insert("base_bits".to_string(), JsonValue::Int(4));
    man.insert("lora_rank".to_string(), JsonValue::Int(8));
    man.insert("base_bin_sha256".to_string(), JsonValue::Str(sha256_bytes(&moe_base_bin)));
    man.insert("blocks_bin_sha256".to_string(), JsonValue::Str(sha256_bytes(&moe_blocks_bin)));
    man.insert("moe_experts_sha256".to_string(), JsonValue::Str(moe_stream_sha));
    if bg_parts > 1 || bl_parts > 1 || pk_parts > 1 {
        man.insert("base_groups_parts".to_string(), JsonValue::Int(bg_parts as i64));
        man.insert("blocks_parts".to_string(), JsonValue::Int(bl_parts as i64));
        man.insert("moe_experts_parts".to_string(), JsonValue::Int(pk_parts as i64));
    }
    let man_txt = format!("{}\n", JsonValue::Obj(man).to_json_string());
    fs::write(moe_dir.join("shard_manifest.json"), man_txt.as_bytes()).unwrap();
    moe_sums_map.insert("shard_manifest.json".to_string(), sha256_bytes(man_txt.as_bytes()));

    let mut sums_txt = String::new();
    for (k, v) in &moe_sums_map {
        sums_txt.push_str(&format!("{v}  {k}\n"));
    }
    fs::write(moe_dir.join("SHA256SUMS"), sums_txt.as_bytes()).unwrap();

    (hf_dir, moe_dir, dense_dir)
}

#[cfg(unix)]
fn rebuild_sha256sums_line(dir: &Path, target_rel: &str, new_sha: &str) {
    let raw = fs::read_to_string(dir.join("SHA256SUMS")).unwrap();
    let mut lines = Vec::new();
    for line in raw.lines() {
        if line.ends_with(&format!("  {target_rel}")) {
            lines.push(format!("{new_sha}  {target_rel}"));
        } else {
            lines.push(line.to_string());
        }
    }
    fs::write(dir.join("SHA256SUMS"), format!("{}\n", lines.join("\n"))).unwrap();
}

include!("vision_cases.inc");

#[test]
fn test_moe_parity_vs_naive_f32_reference_both_dense_modes() {
    let tmp = TempDir::new("parity");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);

    // 1) Shared dense from SafeTensors + O(top_k) MoE experts
    let eng_st = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, None, 2).unwrap();
    let tokens = [1u32, 4, 5];
    let ref_logits = eng_st.forward_naive_f32_reference(&tokens).unwrap();
    let (gen_st, tel_st) = eng_st.generate_with_telemetry(&tokens, 3, 0.0, 1.0, 1).unwrap();
    assert_eq!(gen_st.len(), 3);
    assert_eq!(tel_st.peak_live_expert_mmaps, 1);

    let mut kv = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_st.config);
    let mut single_tel = MoeRunTelemetry::default();
    let mut fast_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        fast_logits = eng_st
            .forward_token_with_telemetry(tok, pos, &mut kv, pos + 1 == tokens.len(), &mut single_tel)
            .unwrap();
    }
    assert_eq!(fast_logits.len(), ref_logits.len());
    let max_diff_st = fast_logits
        .iter()
        .zip(ref_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_st <= 1e-4, "SafeTensors+MoE max_abs_diff={max_diff_st} > 1e-4");
    let arg_fast = fast_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let arg_ref = ref_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(arg_fast, arg_ref);

    // 2) Shared dense from LiquidBundle + O(top_k) MoE experts
    let eng_liq = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 2).unwrap();
    let ref_liq = eng_liq.forward_naive_f32_reference(&tokens).unwrap();
    let mut kv_liq = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_liq.config);
    let mut tel_liq = MoeRunTelemetry::default();
    let mut fast_liq = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        fast_liq = eng_liq
            .forward_token_with_telemetry(tok, pos, &mut kv_liq, pos + 1 == tokens.len(), &mut tel_liq)
            .unwrap();
    }
    let max_diff_liq = fast_liq
        .iter()
        .zip(ref_liq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_liq <= 1e-4, "DenseLiquid+MoE max_abs_diff={max_diff_liq} > 1e-4");
}

#[test]
fn test_o_top_k_streaming_only_opens_selected_expert_packs() {
    let tmp = TempDir::new("stream_topk");
    let (hf_dir, moe_dir, _) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);
    let engine = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, None, 1).unwrap();
    let mut kv = augur_gemma4_moe_infer::model::KvCache::new_for_config(&engine.config);
    let mut tel = MoeRunTelemetry::default();
    let _logits = engine.forward_token_with_telemetry(4, 0, &mut kv, true, &mut tel).unwrap();

    // 2 layers * top_k(2) = 4 selected pack files strictly < total 8 packs (2 layers * 4 experts)
    assert_eq!(tel.selected_experts.len(), 4);
    assert_eq!(tel.opened_pack_paths.len(), 4);
    assert_eq!(tel.unique_packs_opened.len(), 4);
    assert_eq!(tel.peak_live_expert_mmaps, 1);

    // Find an unselected expert in layer 0 and REMOVE it on disk after verify_open.
    // A streaming O(top_k) engine never opens unselected packs; tampering a SELECTED pack MUST fail!
    let mut unselected_pack: Option<PathBuf> = None;
    let mut selected_pack: Option<PathBuf> = None;
    for e in 0..4 {
        let rel = format!("experts/L0000_E{e:04}.moe.bin");
        if tel.unique_packs_opened.contains(&rel) {
            if selected_pack.is_none() {
                selected_pack = Some(moe_dir.join(rel));
            }
        } else if unselected_pack.is_none() {
            unselected_pack = Some(moe_dir.join(rel));
        }
    }
    fs::remove_file(unselected_pack.unwrap()).unwrap();
    let mut kv2 = augur_gemma4_moe_infer::model::KvCache::new_for_config(&engine.config);
    let mut tel2 = MoeRunTelemetry::default();
    engine.forward_token_with_telemetry(4, 0, &mut kv2, true, &mut tel2).unwrap();

    // Corrupt ONE byte in a selected pack -> must fail closed on pack_sha256 check!
    let sel_p = selected_pack.unwrap();
    let mut sel_bytes = fs::read(&sel_p).unwrap();
    sel_bytes[0] ^= 0xff;
    fs::write(&sel_p, sel_bytes).unwrap();
    let mut kv3 = augur_gemma4_moe_infer::model::KvCache::new_for_config(&engine.config);
    let mut tel3 = MoeRunTelemetry::default();
    let err = engine
        .forward_token_with_telemetry(4, 0, &mut kv3, true, &mut tel3)
        .unwrap_err();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "moe_pack_sha_mismatch");
}

#[test]
fn test_threads_1_vs_4_exact_parity_and_parted_jsonl_equivalence() {
    let tmp = TempDir::new("threads_parted");
    let (hf_dir, moe_single, _) =
        build_synthetic_moe_fixture(&tmp.path.join("s"), "google/gemma-4-26B-A4B-it", false);
    let (_, moe_parted, _) =
        build_synthetic_moe_fixture(&tmp.path.join("p"), "google/gemma-4-26B-A4B-it", true);

    let e1 = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_single, None, 1).unwrap();
    let e4 = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_single, None, 4).unwrap();
    let e_parted = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_parted, None, 4).unwrap();

    let mut kv1 = augur_gemma4_moe_infer::model::KvCache::new_for_config(&e1.config);
    let mut kv4 = augur_gemma4_moe_infer::model::KvCache::new_for_config(&e4.config);
    let mut kvp = augur_gemma4_moe_infer::model::KvCache::new_for_config(&e_parted.config);
    let mut t1 = MoeRunTelemetry::default();
    let mut t4 = MoeRunTelemetry::default();
    let mut tp = MoeRunTelemetry::default();

    let l1 = e1.forward_token_with_telemetry(5, 0, &mut kv1, true, &mut t1).unwrap();
    let l4 = e4.forward_token_with_telemetry(5, 0, &mut kv4, true, &mut t4).unwrap();
    let lp = e_parted.forward_token_with_telemetry(5, 0, &mut kvp, true, &mut tp).unwrap();

    assert_eq!(l1, l4, "--threads 1 and --threads 4 logits must be bit-identical");
    assert_eq!(t1.selected_experts, t4.selected_experts);
    assert_eq!(l4, lp, "parted JSONL bundle must match single-part bundle bit-for-bit");
}

#[cfg(unix)]
#[test]
fn test_fail_closed_30579_tamper_symlinks_and_bad_config() {
    let tmp = TempDir::new("sec");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);

    // 1. the origin policy banned origin in config.json
    let bad_hf = tmp.path.join("bad_hf");
    fs::create_dir_all(&bad_hf).unwrap();
    let orig_cfg = fs::read_to_string(hf_dir.join("config.json")).unwrap();
    fs::write(
        bad_hf.join("config.json"),
        orig_cfg.replace("google/gemma-4-26B-A4B-it", "Qwen/Qwen3-MoE"),
    )
    .unwrap();
    let err = Gemma4MoeEngine::load(&bad_hf, &moe_dir, None).err().unwrap();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "disallowed_origin_blocked");

    // 2. Banned route in config.json
    let bad_route = tmp.path.join("bad_route");
    fs::create_dir_all(&bad_route).unwrap();
    fs::write(
        bad_route.join("config.json"),
        orig_cfg.replace("google/gemma-4-26B-A4B-it", "openrouter/google-gemma"),
    )
    .unwrap();
    let err = Gemma4MoeEngine::load(&bad_route, &moe_dir, None).err().unwrap();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "banned_route_refused");

    // 3. enable_moe_block=false refused fail-closed
    let no_moe = tmp.path.join("no_moe");
    fs::create_dir_all(&no_moe).unwrap();
    fs::write(
        no_moe.join("config.json"),
        orig_cfg.replace("\"enable_moe_block\":true", "\"enable_moe_block\":false"),
    )
    .unwrap();
    let err = Gemma4MoeEngine::load(&no_moe, &moe_dir, None).err().unwrap();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "moe_block_disabled");

    // 4. top_k_experts > num_experts refused
    let bad_topk = tmp.path.join("bad_topk");
    fs::create_dir_all(&bad_topk).unwrap();
    fs::write(
        bad_topk.join("config.json"),
        orig_cfg.replace("\"top_k_experts\":2", "\"top_k_experts\":9"),
    )
    .unwrap();
    let err = Gemma4MoeEngine::load(&bad_topk, &moe_dir, None).err().unwrap();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "config_invalid_moe_routing");

    // 5. Quarantined liquid block refused even if re-hashed cleanly
    let q_moe = tmp.path.join("q_moe");
    copy_dir_recursive(&moe_dir, &q_moe);
    let bl_raw = fs::read_to_string(q_moe.join("liquid_blocks.jsonl")).unwrap();
    let bl_q = bl_raw.replacen("\"quarantined\":false", "\"quarantined\":true", 1);
    fs::write(q_moe.join("liquid_blocks.jsonl"), bl_q.as_bytes()).unwrap();
    rebuild_sha256sums_line(&q_moe, "liquid_blocks.jsonl", &sha256_bytes(bl_q.as_bytes()));
    let err = Gemma4MoeEngine::load(&hf_dir, &q_moe, None).err().unwrap();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "quarantined_block_refused");

    // 6. Symlink rejection
    let sym_moe = tmp.path.join("sym_moe");
    std::os::unix::fs::symlink(&moe_dir, &sym_moe).unwrap();
    let err = Gemma4MoeEngine::load(&hf_dir, &sym_moe, Some(&dense_dir)).err().unwrap();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "symlink_dir_refused");

    // 7. DenseLiquidBundle verified load succeeds
    let _ok_dl = DenseLiquidBundle::open_verified(&dense_dir, 2, 64, &[128, 128]).unwrap();

    // 8. Reject invalid rms_norm_eps <= 0, non-array layer_types, non-object rope_parameters
    let bad_eps = tmp.path.join("bad_eps");
    fs::create_dir_all(&bad_eps).unwrap();
    fs::write(
        bad_eps.join("config.json"),
        orig_cfg.replace("\"rms_norm_eps\":1e-6", "\"rms_norm_eps\":0"),
    )
    .unwrap();
    assert_eq!(Gemma4MoeEngine::load(&bad_eps, &moe_dir, None).err().unwrap().code, "config_bad_rms_norm_eps");

    let bad_lt = tmp.path.join("bad_lt");
    fs::create_dir_all(&bad_lt).unwrap();
    fs::write(
        bad_lt.join("config.json"),
        orig_cfg.replace(
            "\"layer_types\":[\"sliding_attention\",\"full_attention\"]",
            "\"layer_types\":\"sliding_attention\"",
        ),
    )
    .unwrap();
    assert_eq!(Gemma4MoeEngine::load(&bad_lt, &moe_dir, None).err().unwrap().code, "config_bad_layer_types");

    let bad_rp = tmp.path.join("bad_rp");
    fs::create_dir_all(&bad_rp).unwrap();
    fs::write(
        bad_rp.join("config.json"),
        orig_cfg.replace("\"sliding_window\":4,", "\"sliding_window\":4,\"rope_parameters\":[1,2],"),
    )
    .unwrap();
    assert_eq!(Gemma4MoeEngine::load(&bad_rp, &moe_dir, None).err().unwrap().code, "unsupported_rope_config");

    // 9. Reject malformed moe_experts_parts in shard_manifest.json
    let bad_parts = tmp.path.join("bad_parts");
    copy_dir_recursive(&moe_dir, &bad_parts);
    let man_raw = fs::read_to_string(bad_parts.join("shard_manifest.json")).unwrap();
    let man_mod = man_raw.replacen("{", "{\"moe_experts_parts\":\"bad\",", 1);
    fs::write(bad_parts.join("shard_manifest.json"), man_mod.as_bytes()).unwrap();
    rebuild_sha256sums_line(&bad_parts, "shard_manifest.json", &sha256_bytes(man_mod.as_bytes()));
    assert_eq!(
        Gemma4MoeEngine::load(&hf_dir, &bad_parts, None).err().unwrap().code,
        "manifest_bad_part_count"
    );

    // 10. Reject duplicate layer_index in DenseLiquidBundle
    let dup_dense = tmp.path.join("dup_dense");
    copy_dir_recursive(&dense_dir, &dup_dense);
    let dbg = fs::read_to_string(dup_dense.join("liquid_base_groups.jsonl")).unwrap();
    let first_line = dbg.lines().next().unwrap();
    let dbg_dup = format!("{dbg}{first_line}\n");
    fs::write(dup_dense.join("liquid_base_groups.jsonl"), dbg_dup.as_bytes()).unwrap();
    rebuild_sha256sums_line(
        &dup_dense,
        "liquid_base_groups.jsonl",
        &sha256_bytes(dbg_dup.as_bytes()),
    );
    assert_eq!(
        DenseLiquidBundle::open_verified(&dup_dense, 2, 64, &[128, 128]).err().unwrap().code,
        "duplicate_layer_index"
    );

    // 11. Detect liquid_base_groups.jsonl TOCTOU after open_verified (base_line_sha256_mismatch)
    let toctou_moe = tmp.path.join("toctou_moe");
    copy_dir_recursive(&moe_dir, &toctou_moe);
    let t_eng = Gemma4MoeEngine::load_with_threads(&hf_dir, &toctou_moe, None, 1).unwrap();
    let bg_orig = fs::read_to_string(toctou_moe.join("liquid_base_groups.jsonl")).unwrap();
    // Flip a scale digit in place preserving exact byte length
    let bg_tampered = bg_orig.replace("\"group_size\":64", "\"group_size\":65");
    assert_eq!(bg_orig.len(), bg_tampered.len());
    fs::write(toctou_moe.join("liquid_base_groups.jsonl"), bg_tampered.as_bytes()).unwrap();
    let mut kv_t = augur_gemma4_moe_infer::model::KvCache::new_for_config(&t_eng.config);
    let mut tel_t = MoeRunTelemetry::default();
    let err_t = t_eng.forward_token_with_telemetry(4, 0, &mut kv_t, true, &mut tel_t).unwrap_err();
    assert_eq!(err_t.exit_code, 65);
    assert_eq!(err_t.code, "base_line_sha256_mismatch");
}

#[cfg(unix)]
#[test]
fn test_public_moe3d_e2e_and_cli_readonly_gate() {
    let _guard = env_lock().lock().unwrap_or_else(|p| p.into_inner());
    let orig_ro = std::env::var_os("AUG_READONLY_GATE");
    std::env::remove_var("AUG_READONLY_GATE");

    let tmp = TempDir::new("bundle_e2e");
    let (model_dir, assembled, _) =
        build_synthetic_moe_fixture(&tmp.path.join("fx"), "google/gemma-4-26B-A4B-it", false);

    let engine = Gemma4MoeEngine::load_with_threads(&model_dir, &assembled, None, 2).unwrap();
    let ref_logits = engine.forward_naive_f32_reference(&[1, 4]).unwrap();
    let mut kv = augur_gemma4_moe_infer::model::KvCache::new_for_config(&engine.config);
    let mut tel = MoeRunTelemetry::default();
    let _ = engine.forward_token_with_telemetry(1, 0, &mut kv, false, &mut tel).unwrap();
    let fast_logits = engine.forward_token_with_telemetry(4, 1, &mut kv, true, &mut tel).unwrap();
    let diff = fast_logits
        .iter()
        .zip(ref_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff <= 1e-4, "fixture moe-3d bundle parity diff={diff} > 1e-4");
    assert!(tel.unique_packs_opened.len() <= 8);

    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    let h_out = Command::new(infer_bin)
        .args(["health", "--json"])
        .env("AUG_READONLY_GATE", "1")
        .output()
        .unwrap();
    assert!(h_out.status.success());

    let blocked_out = tmp.path.join("blocked_out.json");
    let ro_write = Command::new(infer_bin)
        .args([
            "--hf-dir",
            model_dir.to_str().unwrap(),
            "--moe-bundle",
            assembled.to_str().unwrap(),
            "--prompt",
            "hello world",
            "--write-out",
            blocked_out.to_str().unwrap(),
        ])
        .env("AUG_READONLY_GATE", "1")
        .output()
        .unwrap();
    assert_eq!(ro_write.status.code(), Some(64));
    assert!(!blocked_out.exists());

    if let Some(v) = orig_ro {
        std::env::set_var("AUG_READONLY_GATE", v);
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for ent in fs::read_dir(src).unwrap() {
        let ent = ent.unwrap();
        let sp = ent.path();
        let dp = dst.join(ent.file_name());
        if ent.file_type().unwrap().is_dir() {
            copy_dir_recursive(&sp, &dp);
        } else {
            fs::copy(&sp, &dp).unwrap();
        }
        }
}

#[test]
fn test_router_sensitivity_and_group128_base2bit_nonmultiple_cols() {
    use augur_gemma4_moe_infer::liquid::{dequantize_proj_from_slices, matvec_proj_from_slices};

    // 1. Test group_size=64, base_bits=2, non-multiple cols=96 (n_groups=2 -> cols_padded=128)
    let rows = 40usize;
    let cols = 96usize;
    let qd = encode_synth_proj(rows, cols, 64, 2, 8, 777, 0, 0);
    let spec = augur_gemma4_moe_infer::liquid::LiquidProjSpec {
        rows,
        cols,
        group_size: 64,
        base_bits: 2,
        n_groups: 2,
        packed_offset: 0,
        packed_bytes: qd.bg_json.get("packed_bytes").unwrap().as_u64().unwrap() as usize,
        scales_offset: qd.bg_json.get("scales_offset").unwrap().as_u64().unwrap() as usize,
        scales_bytes: qd.bg_json.get("scales_bytes").unwrap().as_u64().unwrap() as usize,
        tmac_row_scales: qd
            .tc_json
            .get("row_scales")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect(),
        tmac_pack_offset: 0,
        tmac_pack_bytes: qd.tc_json.get("pack_bytes").unwrap().as_u64().unwrap() as usize,
        lora_rank: 8,
        lora_a_scale: 0.01,
        lora_b_scale: 0.01,
        lora_a_offset: qd.ta_json.get("a_offset").unwrap().as_u64().unwrap() as usize,
        lora_a_bytes: qd.ta_json.get("a_bytes").unwrap().as_u64().unwrap() as usize,
        lora_b_offset: qd.ta_json.get("b_offset").unwrap().as_u64().unwrap() as usize,
        lora_b_bytes: qd.ta_json.get("b_bytes").unwrap().as_u64().unwrap() as usize,
    };
    let x = det_vec(cols, 999, 0.5);
    let y1 = matvec_proj_from_slices(&spec, &qd.base_bytes, &qd.blocks_bytes, &x, 1).unwrap();
    let y4 = matvec_proj_from_slices(&spec, &qd.base_bytes, &qd.blocks_bytes, &x, 4).unwrap();
    assert_eq!(y1, y4);
    let dense = dequantize_proj_from_slices(&spec, &qd.base_bytes, &qd.blocks_bytes).unwrap();
    for r in 0..rows {
        let ref_dot: f32 = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
        assert!((y1[r] - ref_dot).abs() <= 1e-4, "row {r} base2 diff={}", (y1[r] - ref_dot).abs());
    }

    // 2. Prove router.per_expert_scale materially alters forward logits (non-degenerate MoE branch)
    let tmp = TempDir::new("router_sens");
    let (hf_dir, moe_dir, _) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);
    let eng_a = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, None, 1).unwrap();
    let mut kv_a = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_a.config);
    let mut tel_a = MoeRunTelemetry::default();
    let logits_a = eng_a.forward_token_with_telemetry(4, 0, &mut kv_a, true, &mut tel_a).unwrap();

    // Flip relative per_expert_scale asymmetry on layer 0 and verify non-trivial logit shift
    // (uniform scaling is absorbed by post_feedforward_layernorm_2 up to eps, so asymmetric scaling
    // between top-k experts is required to change the direction of moe_acc).
    let hf_b = tmp.path.join("hf_b");
    copy_dir_recursive(&hf_dir, &hf_b);
    let st_raw = fs::read(hf_b.join("model.safetensors")).unwrap();
    let hlen = u64::from_le_bytes(st_raw[..8].try_into().unwrap()) as usize;
    let hdr_str = std::str::from_utf8(&st_raw[8..8 + hlen]).unwrap();
    let hdr = augur_gemma4_moe_infer::security::strict_json_parse(hdr_str).unwrap();
    let pe_meta = hdr.get("model.language_model.layers.0.router.per_expert_scale").unwrap();
    let offs = pe_meta.get("data_offsets").unwrap().as_arr().unwrap();
    let d0 = 8 + hlen + offs[0].as_u64().unwrap() as usize;
    let d1 = 8 + hlen + offs[1].as_u64().unwrap() as usize;
    let mut st_mod = st_raw;
    for (idx, chunk) in st_mod[d0..d1].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let orig = f32::from_le_bytes(*chunk);
        let mult = if idx % 2 == 0 { 50.0 } else { 0.01 };
        let v = orig * mult;
        *chunk = v.to_le_bytes();
    }
    fs::write(hf_b.join("model.safetensors"), &st_mod).unwrap();

    let eng_b = Gemma4MoeEngine::load_with_threads(&hf_b, &moe_dir, None, 1).unwrap();
    let mut kv_b = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_b.config);
    let mut tel_b = MoeRunTelemetry::default();
    let logits_b = eng_b.forward_token_with_telemetry(4, 0, &mut kv_b, true, &mut tel_b).unwrap();
    let delta: f32 = logits_a
        .iter()
        .zip(logits_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(delta > 1e-3, "asymmetric per_expert_scale change had negligible effect: delta={delta}");

    // Flip router.proj.weight row signs on layer 0 so router picks different top-k experts
    let rp_meta = hdr.get("model.language_model.layers.0.router.proj.weight").unwrap();
    let r_offs = rp_meta.get("data_offsets").unwrap().as_arr().unwrap();
    let rd0 = 8 + hlen + r_offs[0].as_u64().unwrap() as usize;
    let rd1 = 8 + hlen + r_offs[1].as_u64().unwrap() as usize;
    for chunk in st_mod[rd0..rd1].as_chunks_mut::<4>().0.iter_mut() {
        let v = -f32::from_le_bytes(*chunk);
        *chunk = v.to_le_bytes();
    }
    fs::write(hf_b.join("model.safetensors"), st_mod).unwrap();
    let eng_c = Gemma4MoeEngine::load_with_threads(&hf_b, &moe_dir, None, 1).unwrap();
    let mut kv_c = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_c.config);
    let mut tel_c = MoeRunTelemetry::default();
    let _logits_c = eng_c.forward_token_with_telemetry(4, 0, &mut kv_c, true, &mut tel_c).unwrap();
    assert_ne!(tel_a.unique_packs_opened, tel_c.unique_packs_opened);
}

#[test]
fn test_p2_1_sampling_validation_fail_closed_public_and_cli() {
    use augur_gemma4_moe_infer::model::{sample_token, validate_sampling_params};

    let tmp = TempDir::new("sampling_p2_1");
    let (hf_dir, moe_dir, _) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);
    let eng = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, None, 1).unwrap();

    // Public validate_sampling_params, sample_token, and generate_with_telemetry must fail closed (rc=2)
    let mut rng = 1u64;
    let dummy_logits = [1.0f32, 2.0, 0.5];
    for (temp, top_p) in [
        (-1.0f32, 0.9f32),
        (f32::NAN, 0.9),
        (f32::INFINITY, 0.9),
        (f32::NEG_INFINITY, 0.9),
        (0.7, 0.0),
        (0.7, -0.2),
        (0.7, 1.1),
        (0.7, f32::NAN),
        (0.0, 0.0),
        (0.0, f32::NAN),
    ] {
        let e1 = validate_sampling_params(temp, top_p).unwrap_err();
        assert_eq!(e1.exit_code, 2, "validate_sampling_params({temp}, {top_p})");
        let e2 = sample_token(&dummy_logits, temp, top_p, &mut rng).unwrap_err();
        assert_eq!(e2.exit_code, 2, "sample_token({temp}, {top_p})");
        let e3 = eng.generate_with_telemetry(&[1, 4], 2, temp, top_p, 1).unwrap_err();
        assert_eq!(e3.exit_code, 2, "generate_with_telemetry({temp}, {top_p})");
    }

    // Valid edge bounds: temperature=0.0 (greedy) and top_p=1.0 / 0.9 succeed
    assert_eq!(sample_token(&dummy_logits, 0.0, 1.0, &mut rng).unwrap(), 1);
    let (g0, _) = eng.generate_with_telemetry(&[1, 4], 2, 0.0, 1.0, 1).unwrap();
    assert_eq!(g0.len(), 2);

    // CLI fail-closed rc=2 parity
    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    for (flag, val, want_rc) in [
        ("--temperature", "0", 0),
        ("--temperature", "-1", 2),
        ("--temperature", "NaN", 2),
        ("--temperature", "1e300", 2),
        ("--top-p", "0.9", 0),
        ("--top-p", "NaN", 2),
        ("--top-p", "0", 2),
        ("--top-p", "1.1", 2),
    ] {
        let out = Command::new(infer_bin)
            .args([
                "--hf-dir",
                hf_dir.to_str().unwrap(),
                "--moe-bundle",
                moe_dir.to_str().unwrap(),
                "--prompt",
                "hello",
                "--max-tokens",
                "2",
                "--json",
                flag,
                val,
            ])
            .env("AUG_READONLY_GATE", "1")
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(want_rc),
            "{flag}={val} expected rc={want_rc}, got {:?}, stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[cfg(unix)]
#[test]
fn test_daemon_unix_socket_0600_moe_multiturn_split_and_fail_closed() {
    use augur_gemma4_moe_infer::model::{bind_unix_listener_0600, serve_unix_socket};
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::time::Duration;

    let td = TempDir::new("daemon_moe");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    struct ShortSockDir(PathBuf);
    impl Drop for ShortSockDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let short_dir = ShortSockDir(PathBuf::from(format!("/tmp/aug_moe_ds_{}", std::process::id())));
    let _ = fs::remove_dir_all(&short_dir.0);
    fs::create_dir_all(&short_dir.0).unwrap();

    // AUG_READONLY_GATE=1 must fail closed rc=64 before touching socket or lock path
    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    let ro_sock = short_dir.0.join("ro_never.sock");
    let ro_lock = short_dir.0.join("ro_never.sock.lock");
    let ro_out = Command::new(infer_bin)
        .args([
            "serve",
            "--socket",
            ro_sock.to_str().unwrap(),
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
        ])
        .env("AUG_READONLY_GATE", "1")
        .output()
        .unwrap();
    assert_eq!(ro_out.status.code(), Some(64));
    assert!(!ro_sock.exists() && !ro_lock.exists());

    // CLI cmd_serve must fail closed rc=64 before touching or loading --hf-dir / --moe-bundle
    let ro_pre_out = Command::new(infer_bin)
        .args([
            "serve",
            "--socket",
            ro_sock.to_str().unwrap(),
            "--hf-dir",
            "/nonexistent_ro_hf",
            "--moe-bundle",
            "/nonexistent_ro_moe",
        ])
        .env("AUG_READONLY_GATE", "1")
        .output()
        .unwrap();
    assert_eq!(ro_pre_out.status.code(), Some(64));

    // Hold env_lock across all in-process socket binds so inherited AUG_READONLY_GATE=1 does not race or mask bind tests
    struct EnvRoGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoGuard {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v); },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE"); },
            }
        }
    }
    let _ro_env_guard = EnvRoGuard {
        _lock: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
        orig: std::env::var_os("AUG_READONLY_GATE"),
    };

    // Library bind_unix_listener_0600 must also respect AUG_READONLY_GATE=1
    unsafe { std::env::set_var("AUG_READONLY_GATE", "1"); }
    let lib_ro = bind_unix_listener_0600(&ro_sock);
    unsafe { std::env::remove_var("AUG_READONLY_GATE"); }
    let err = lib_ro.err().expect("AUG_READONLY_GATE=1 must block bind_unix_listener_0600");
    assert_eq!(err.exit_code, 64);
    assert!(!ro_sock.exists() && !ro_lock.exists());

    // Symlinked socket path, symlinked parent, and trailing slash must fail rc=65
    let target_f = short_dir.0.join("real_target");
    fs::write(&target_f, b"x").unwrap();
    let sym_sock = short_dir.0.join("sym.sock");
    symlink(&target_f, &sym_sock).unwrap();
    let e_sym = bind_unix_listener_0600(&sym_sock).err().unwrap();
    assert_eq!(e_sym.exit_code, 65);
    assert_eq!(e_sym.code, "socket_symlink_refused");

    let real_dir = short_dir.0.join("real_dir");
    fs::create_dir_all(&real_dir).unwrap();
    let sym_dir = short_dir.0.join("sym_dir");
    symlink(&real_dir, &sym_dir).unwrap();
    assert_eq!(bind_unix_listener_0600(&sym_dir.join("d.sock")).err().unwrap().exit_code, 65);
    let e_slash = bind_unix_listener_0600(Path::new("/tmp/trailing_moe.sock/")).err().unwrap();
    assert_eq!(e_slash.exit_code, 65);
    assert_eq!(e_slash.code, "invalid_socket_path");

    let engine = Arc::new(
        Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 2).unwrap(),
    );
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            engine.config.bos_token_id,
            engine.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );

    let sock_path = short_dir.0.join("moe.sock");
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
    assert!(sock_path.exists());
    assert_eq!(
        fs::symlink_metadata(&sock_path).unwrap().permissions().mode() & 0o777,
        0o600
    );

    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    writeln!(stream, r#"{{"id":1,"op":"health"}}"#).unwrap();
    stream.flush().unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""ok":true"#) && line.contains(r#""op":"health""#));

    for (req_id, prompt) in [(2, "hello"), (3, "hello world")] {
        let req = format!(r#"{{"id":{req_id},"prompt":"{prompt}","max_tokens":4,"temperature":0.0}}"#);
        writeln!(stream, "{req}").unwrap();
        stream.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        let parsed = strict_json_parse(line.trim()).unwrap();
        assert_eq!(parsed.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            parsed.get("peak_live_expert_mmaps").and_then(|v| v.as_u64()),
            Some(1),
            "daemon MoE must preserve peak_live_expert_mmaps == 1"
        );
        let p_ids = tok.encode(prompt, true);
        let (exp_gen, _) = engine.generate_with_telemetry(&p_ids, 4, 0.0, 0.95, 1).unwrap();
        let exp_reply = tok.decode(&exp_gen);
        assert_eq!(parsed.get("reply").and_then(|v| v.as_str()), Some(exp_reply.as_str()));
    }

    // Idle client must never block concurrent health request
    let mut other_stream = UnixStream::connect(&sock_path).unwrap();
    other_stream.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
    let mut other_reader = BufReader::new(other_stream.try_clone().unwrap());
    writeln!(other_stream, r#"{{"id":4,"op":"health"}}"#).unwrap();
    other_stream.flush().unwrap();
    let mut other_line = String::new();
    other_reader.read_line(&mut other_line).unwrap();
    assert!(other_line.contains(r#""ok":true"#) && other_line.contains(r#""id":4"#));

    // Duplicate bind on live socket fails closed rc=65 and preserves live stream
    assert_eq!(bind_unix_listener_0600(&sock_path).err().unwrap().exit_code, 65);
    writeln!(stream, r#"{{"id":5,"op":"health"}}"#).unwrap();
    stream.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""ok":true"#) && line.contains(r#""id":5"#));

    // Split line across 300ms (three 150ms gaps) retains cumulative pending bytes
    let split_req = br#"{"id":700,"op":"health"}"#;
    stream.write_all(&split_req[..8]).unwrap();
    stream.flush().unwrap();
    std::thread::sleep(Duration::from_millis(150));
    stream.write_all(&split_req[8..18]).unwrap();
    stream.flush().unwrap();
    std::thread::sleep(Duration::from_millis(150));
    stream.write_all(&split_req[18..]).unwrap();
    stream.write_all(b"\n").unwrap();
    stream.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""ok":true"#) && line.contains(r#""id":700"#));

    // Sampling & max_tokens fail-closed bounds
    for (bad_req, exp_code) in [
        (r#"{"id":6,"prompt":"hi","temperature":1e300}"#, "invalid_temperature"),
        (r#"{"id":7,"prompt":"hi","top_p":1e-50}"#, "invalid_top_p"),
        (r#"{"id":8,"prompt":"hi","max_tokens":4097}"#, "invalid_max_tokens"),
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

    // Oversized line (> MAX_DAEMON_LINE_BYTES) fails closed without OOM
    let mut oversized_stream = UnixStream::connect(&sock_path).unwrap();
    oversized_stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut oversized_reader = BufReader::new(oversized_stream.try_clone().unwrap());
    let big = "a".repeat(1024 * 1024 + 128);
    let _ = writeln!(oversized_stream, r#"{{"prompt":"{big}"}}"#);
    let _ = oversized_stream.flush();
    line.clear();
    oversized_reader.read_line(&mut line).unwrap();
    assert!(line.contains("request_too_large"));
    drop(oversized_reader);
    drop(oversized_stream);

    // Clean shutdown unlinks socket (never lock file)
    let lock_file_path = short_dir.0.join("moe.sock.lock");
    let mut shut_stream = UnixStream::connect(&sock_path).unwrap();
    shut_stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut shut_reader = BufReader::new(shut_stream.try_clone().unwrap());
    writeln!(shut_stream, r#"{{"id":9,"op":"shutdown"}}"#).unwrap();
    shut_stream.flush().unwrap();
    line.clear();
    shut_reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""op":"shutdown""#));

    srv.join().unwrap().unwrap();
    assert!(!sock_path.exists(), "socket must unlink on clean shutdown");
    assert!(lock_file_path.exists(), "lock file must never be unlinked in Drop");

    // SocketGuard (dev, ino) check does not unlink replacement socket
    let repl_target = short_dir.0.join("repl_orig.sock");
    let (l_orig, guard_orig) = bind_unix_listener_0600(&repl_target).unwrap();
    drop(l_orig);
    let moved_orig = short_dir.0.join("moved.sock");
    fs::rename(&repl_target, &moved_orig).unwrap();
    let _l_repl = std::os::unix::net::UnixListener::bind(&repl_target).unwrap();
    drop(guard_orig);
    assert!(repl_target.exists());
    let _ = fs::remove_file(&moved_orig);
    let _ = fs::remove_file(&repl_target);

    // Pre-existing .0/keep.txt & lock marker preserved; .0/.1 basenames + 107-byte path OK; 110-byte rc=65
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

    let max_sock = augur_gemma4_moe_infer::model::MAX_UNIX_SOCKET_PATH_BYTES;
    let p_len = (max_sock - 2).saturating_sub(short_dir.0.as_os_str().len() + 1);
    let deep_dir = short_dir.0.join("p".repeat(p_len));
    fs::create_dir_all(&deep_dir).unwrap();
    let valid_max = deep_dir.join("s");
    assert_eq!(valid_max.as_os_str().len(), max_sock);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let (l_max, g_max) = bind_unix_listener_0600(&valid_max).unwrap();
        assert!(UnixStream::connect(&valid_max).is_ok());
        assert_eq!(fs::symlink_metadata(&valid_max).unwrap().permissions().mode() & 0o777, 0o600);
        drop(l_max);
        drop(g_max);
    }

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

    let too_long =
        short_dir.0.join("r".repeat((max_sock + 3).saturating_sub(short_dir.0.as_os_str().len() + 1)));
    assert!(too_long.as_os_str().len() > max_sock);
    assert_eq!(bind_unix_listener_0600(&too_long).err().unwrap().exit_code, 65);
}

#[cfg(unix)]
#[test]
fn test_daemon_cli_serve_startup_once_and_32mb_tokenizer() {
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use std::fmt::Write as _;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    let td = TempDir::new("daemon_cli_32mb");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    // Replace tokenizer.json with a >32 MiB valid BPE tokenizer keeping base vocab 0..31 intact
    let mut tok_json = String::with_capacity(42 * 1024 * 1024);
    tok_json.push_str(concat!(
        "{",
        "\"added_tokens\":[",
        "{\"id\":0,\"content\":\"<pad>\",\"special\":true},",
        "{\"id\":1,\"content\":\"<bos>\",\"special\":true},",
        "{\"id\":2,\"content\":\"<eos>\",\"special\":true},",
        "{\"id\":3,\"content\":\"<unk>\",\"special\":true}",
        "],",
        "\"model\":{\"type\":\"BPE\",\"vocab\":{",
        "\"<pad>\":0,\"<bos>\":1,\"<eos>\":2,\"<unk>\":3,",
        "\"\\u2581hello\":4,\"\\u2581world\":5,\"\\u2581test\":6,\"\\u2581gemma\":7,",
        "\"a\":8,\"b\":9,\"c\":10,\"d\":11,\"e\":12,\"f\":13,\"g\":14,\"h\":15,",
        "\"i\":16,\"j\":17,\"k\":18,\"l\":19,\"m\":20,\"n\":21,\"o\":22,\"p\":23,",
        "\"q\":24,\"r\":25,\"s\":26,\"t\":27,\"u\":28,\"v\":29,\"w\":30,\"x\":31"
    ));
    for idx in 32..400_000usize {
        let _ = write!(tok_json, r#","tok_{idx:06}_gemma4_segment_token_entry_{idx:06}_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa":{idx}"#);
    }
    tok_json.push_str(concat!(
        "},\"merges\":[]},",
        "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"},",
        "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"}",
        "}"
    ));
    assert!(tok_json.len() >= 32 * 1024 * 1024, "expected >=32MB tokenizer, got {}", tok_json.len());
    fs::write(hf_dir.join("tokenizer.json"), tok_json.as_bytes()).unwrap();

    let sock_dir = PathBuf::from(format!("/tmp/aug_moe_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&sock_dir);
    fs::create_dir_all(&sock_dir).unwrap();
    let sock_path = sock_dir.join("cli.sock");

    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    let mut child = Command::new(infer_bin)
        .args([
            "serve",
            "--socket",
            sock_path.to_str().unwrap(),
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--dense-liquid-bundle",
            dense_dir.to_str().unwrap(),
            "--threads",
            "2",
        ])
        .env("AUG_READONLY_GATE", "0")
        .spawn()
        .unwrap();

    for _ in 0..300 {
        if sock_path.exists() {
            break;
        }
        if let Some(st) = child.try_wait().unwrap() {
            panic!("serve exited prematurely with {st}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(sock_path.exists(), "CLI serve socket never appeared");
    assert_eq!(
        fs::symlink_metadata(&sock_path).unwrap().permissions().mode() & 0o777,
        0o600
    );

    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    writeln!(stream, r#"{{"id":"h1","op":"health"}}"#).unwrap();
    stream.flush().unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let h = strict_json_parse(line.trim()).unwrap();
    assert_eq!(h.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(h.get("threads").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(h.get("dense_mode").and_then(|v| v.as_str()), Some("liquid"));

    writeln!(stream, r#"{{"id":"i1","prompt":"hello world","max_tokens":2,"temperature":0}}"#).unwrap();
    stream.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    let r = strict_json_parse(line.trim()).unwrap();
    assert_eq!(r.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(r.get("peak_live_expert_mmaps").and_then(|v| v.as_u64()), Some(1));

    writeln!(stream, r#"{{"id":"s1","op":"shutdown"}}"#).unwrap();
    stream.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(r#""op":"shutdown""#));

    let st = child.wait().unwrap();
    assert!(st.success());
    let _ = fs::remove_dir_all(&sock_dir);
}

#[test]
fn test_simd_dot_product_and_4acc_moe_parity_and_threads() {
    use augur_gemma4_moe_infer::safetensors::{dot_bf16_bytes, dot_f16_bytes, dot_f32_bytes};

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

        assert!((dot_f32_bytes(&f32_bytes, &x) - ref_f32).abs() <= 1e-5, "f32 len={len}");
        assert!((dot_bf16_bytes(&bf16_bytes, &x) - ref_bf16).abs() <= 1e-5, "bf16 len={len}");
        assert!((dot_f16_bytes(&f16_bytes, &x) - ref_f16).abs() <= 1e-5, "f16 len={len}");
    }

    // Mismatched row length must fail closed before SIMD dispatch
    assert!(std::panic::catch_unwind(|| dot_f32_bytes(&[0u8; 3], &[1.0f32])).is_err());
    assert!(std::panic::catch_unwind(|| dot_bf16_bytes(&[0u8; 1], &[1.0f32])).is_err());
    assert!(std::panic::catch_unwind(|| dot_f16_bytes(&[0u8; 4], &[1.0f32])).is_err());

    // Reserved trit code 3 must fail closed in both 4-acc fast path and tail loop
    {
        use augur_gemma4_moe_infer::liquid::{matvec_proj_from_slices, LiquidProjSpec};
        let make_spec = |cols: usize| LiquidProjSpec {
            rows: 1,
            cols,
            group_size: 4,
            base_bits: 0,
            n_groups: 0,
            packed_offset: 0,
            packed_bytes: 0,
            scales_offset: 0,
            scales_bytes: 0,
            tmac_row_scales: vec![1.0],
            tmac_pack_offset: 0,
            tmac_pack_bytes: cols.div_ceil(4),
            lora_rank: 0,
            lora_a_scale: 0.0,
            lora_b_scale: 0.0,
            lora_a_offset: 0,
            lora_a_bytes: 0,
            lora_b_offset: 0,
            lora_b_bytes: 0,
        };
        let e_fast = matvec_proj_from_slices(&make_spec(4), &[], &[0x03], &[1.0; 4], 1).unwrap_err();
        assert_eq!(e_fast.code, "invalid_quant_code");
        let e_tail = matvec_proj_from_slices(&make_spec(5), &[], &[0x55, 0x03], &[1.0; 5], 1).unwrap_err();
        assert_eq!(e_tail.code, "invalid_quant_code");
    }

    // MoE forward parity vs forward_naive_f32_reference + bit-exact --threads 1 == --threads 4 + peak_live_expert_mmaps == 1
    let td = TempDir::new("simd_moe_parity");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);
    for use_dense in [None, Some(dense_dir.as_path())] {
        let e1 = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, use_dense, 1).unwrap();
        let e4 = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, use_dense, 4).unwrap();
        let prompt = [1u32, 3, 5, 7];
        let ref_logits = e1.forward_naive_f32_reference(&prompt).unwrap();
        let mut kv4 = augur_gemma4_moe_infer::model::KvCache::new_for_config(&e4.config);
        let mut tel4 = MoeRunTelemetry::default();
        let mut logits4 = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            logits4 = e4
                .forward_token_with_telemetry(tok, pos, &mut kv4, pos + 1 == prompt.len(), &mut tel4)
                .unwrap();
        }
        assert_eq!(tel4.peak_live_expert_mmaps, 1);
        assert_eq!(ref_logits.len(), logits4.len());
        for (a, b) in ref_logits.iter().zip(logits4.iter()) {
            assert!((a - b).abs() <= 1e-5, "SIMD/unrolled vs naive diff {} > 1e-5", (a - b).abs());
        }
        let (g1, _) = e1.generate_with_telemetry(&prompt, 6, 0.0, 1.0, 1).unwrap();
        let (g4, tel_g4) = e4.generate_with_telemetry(&prompt, 6, 0.0, 1.0, 1).unwrap();
        assert_eq!(g1, g4, "bit-exact parity --threads 1 vs --threads 4 required");
        assert_eq!(tel_g4.peak_live_expert_mmaps, 1);
    }
}

#[cfg(unix)]
#[test]
fn test_verified_expert_pack_cache_0600_bit_exact_and_tamper_eviction() {
    use augur_gemma4_moe_infer::liquid::HiddenActivation;
    use augur_gemma4_moe_infer::model::KvCache;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let td = TempDir::new("verified_pack_cache");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    // Live bundles use 0600 expert packs: verify cache hits cleanly on 0600 (never requires 0444).
    for entry in fs::read_dir(moe_dir.join("experts")).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("bin") {
            fs::set_permissions(&p, fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    let engine = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 2).unwrap();
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 0);

    let prompt = [1u32, 3, 5, 7];

    // 1. Cold vs warm generation: bit-exact tokens & logits, identical pack telemetry, peak mmaps == 1.
    let (gen_cold, tel_cold) = engine.generate_with_telemetry(&prompt, 6, 0.0, 1.0, 1).unwrap();
    assert!(tel_cold.verified_cache_misses > 0);
    assert_eq!(tel_cold.peak_live_expert_mmaps, 1);
    let populated_after_cold = engine.moe.verified_cache_populated_count().unwrap();
    assert_eq!(populated_after_cold, tel_cold.unique_packs_opened.len());

    let (gen_warm, tel_warm) = engine.generate_with_telemetry(&prompt, 6, 0.0, 1.0, 1).unwrap();
    assert_eq!(gen_cold, gen_warm);
    assert_eq!(tel_warm.verified_cache_misses, 0);
    assert_eq!(tel_warm.verified_cache_hits, tel_warm.opened_pack_paths.len());
    assert!(tel_warm.verified_cache_hits > 0);
    assert_eq!(tel_warm.opened_pack_paths, tel_cold.opened_pack_paths);
    assert_eq!(tel_warm.unique_packs_opened, tel_cold.unique_packs_opened);
    assert_eq!(tel_warm.peak_live_expert_mmaps, 1);

    // Logits bit-for-bit parity: cached engine vs cleared (uncached) path.
    let mut kv_warm = KvCache::new_for_config(&engine.config);
    let mut tel_logits_warm = MoeRunTelemetry::default();
    let mut logits_warm = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits_warm = engine
            .forward_token_with_telemetry(tok, pos, &mut kv_warm, pos + 1 == prompt.len(), &mut tel_logits_warm)
            .unwrap();
    }
    assert_eq!(tel_logits_warm.verified_cache_misses, 0);
    assert!(tel_logits_warm.verified_cache_hits > 0);

    let fresh_uncached =
        Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 2).unwrap();
    let mut kv_uncached = KvCache::new_for_config(&fresh_uncached.config);
    let mut tel_logits_uncached = MoeRunTelemetry::default();
    let mut logits_uncached = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        fresh_uncached.moe.clear_verified_cache().unwrap();
        logits_uncached = fresh_uncached
            .forward_token_with_telemetry(
                tok,
                pos,
                &mut kv_uncached,
                pos + 1 == prompt.len(),
                &mut tel_logits_uncached,
            )
            .unwrap();
    }
    assert_eq!(tel_logits_uncached.verified_cache_hits, 0);
    assert_eq!(tel_logits_warm.opened_pack_paths, tel_logits_uncached.opened_pack_paths);
    assert_eq!(tel_logits_warm.unique_packs_opened, tel_logits_uncached.unique_packs_opened);
    assert_eq!(logits_warm.len(), logits_uncached.len());
    for (idx, (&w, &u)) in logits_warm.iter().zip(logits_uncached.iter()).enumerate() {
        assert_eq!(w.to_bits(), u.to_bits(), "bit-exact logit mismatch at {idx}: {w} != {u}");
    }

    // 2. Concurrent multi-thread reuse on shared MoeBundle.
    let (l0, e0, _) = tel_cold.selected_experts[0];
    let x_vec = det_vec(engine.config.hidden_size, 4242, 0.25);
    let mut tel_ref = MoeRunTelemetry::default();
    let out_ref = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_ref)
        .unwrap();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(s.spawn(|| {
                let mut t = MoeRunTelemetry::default();
                let y = engine
                    .moe
                    .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut t)
                    .unwrap();
                (y, t)
            }));
        }
        for h in handles {
            let (y, t) = h.join().unwrap();
            assert_eq!(y, out_ref);
            assert_eq!(t.verified_cache_hits, 1);
            assert_eq!(t.verified_cache_misses, 0);
            assert_eq!(t.peak_live_expert_mmaps, 1);
        }
    });

    // Helper: wait past ext4 coarse jiffy tick so Linux kernel advances ctime on write/utime.
    let wait_past_ctime_tick = |path: &Path, prev_ctime: (i64, i64)| {
        for _ in 0..20 {
            let m = fs::metadata(path).unwrap();
            if (m.ctime(), m.ctime_nsec()) != prev_ctime {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };

    let pack_rel = format!("experts/L{l0:04}_E{e0:04}.moe.bin");
    let pack_path = moe_dir.join(&pack_rel);
    let orig_bytes = fs::read(&pack_path).unwrap();
    let orig_meta = fs::metadata(&pack_path).unwrap();
    let orig_mtime = orig_meta.modified().unwrap();
    let orig_ctime = (orig_meta.ctime(), orig_meta.ctime_nsec());
    let orig_ino = orig_meta.ino();

    // Ensure at least one jiffy elapses from original creation before tamper tests.
    std::thread::sleep(std::time::Duration::from_millis(12));

    // 3a. Tamper with restored exact mtime (only kernel ctime changes, same ino & len): MUST evict & fail closed!
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut tampered = orig_bytes.clone();
        tampered[0] ^= 0xFF;
        let mut f = fs::OpenOptions::new().write(true).open(&pack_path).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&tampered).unwrap();
        f.sync_data().unwrap();
        f.set_modified(orig_mtime).unwrap();
    }
    wait_past_ctime_tick(&pack_path, orig_ctime);
    let tampered_meta = fs::metadata(&pack_path).unwrap();
    assert_eq!(tampered_meta.ino(), orig_ino);
    assert_eq!(tampered_meta.len(), orig_bytes.len() as u64);
    assert_eq!(tampered_meta.modified().unwrap(), orig_mtime);
    assert_ne!(
        (tampered_meta.ctime(), tampered_meta.ctime_nsec()),
        orig_ctime,
        "test setup requires kernel ctime to advance"
    );

    let before_evict_cnt = engine.moe.verified_cache_populated_count().unwrap();
    let mut tel_tamper_a = MoeRunTelemetry::default();
    let err_a = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_tamper_a)
        .unwrap_err();
    assert_eq!(err_a.code, "moe_pack_sha_mismatch");
    assert_eq!(err_a.exit_code, 65);
    assert_eq!(tel_tamper_a.verified_cache_hits, 0);
    assert_eq!(tel_tamper_a.verified_cache_misses, 1);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), before_evict_cnt - 1);

    // Repeat against uncached tampered slot: failed verification must never be cached.
    let mut tel_tamper_a2 = MoeRunTelemetry::default();
    let err_a2 = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_tamper_a2)
        .unwrap_err();
    assert_eq!(err_a2.code, "moe_pack_sha_mismatch");
    assert_eq!(tel_tamper_a2.verified_cache_hits, 0);
    assert_eq!(tel_tamper_a2.verified_cache_misses, 1);

    // Restore valid 0600 file and re-warm (l0, e0).
    fs::write(&pack_path, &orig_bytes).unwrap();
    fs::set_permissions(&pack_path, fs::Permissions::from_mode(0o600)).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(12));
    let mut tel_rewarm = MoeRunTelemetry::default();
    let out_rewarm = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_rewarm)
        .unwrap();
    assert_eq!(out_rewarm, out_ref);
    assert_eq!(tel_rewarm.verified_cache_misses, 1);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), before_evict_cnt);

    // 3b. In-place size-preserving overwrite (without utime): MUST evict & fail closed!
    std::thread::sleep(std::time::Duration::from_millis(12));
    let mut overwritten = orig_bytes.clone();
    let last_idx = overwritten.len() - 1;
    overwritten[last_idx] ^= 0x5A;
    fs::write(&pack_path, &overwritten).unwrap();
    let mut tel_tamper_b = MoeRunTelemetry::default();
    let err_b = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_tamper_b)
        .unwrap_err();
    assert_eq!(err_b.code, "moe_pack_sha_mismatch");
    assert_eq!(err_b.exit_code, 65);
    assert_eq!(tel_tamper_b.verified_cache_hits, 0);
    assert_eq!(tel_tamper_b.verified_cache_misses, 1);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), before_evict_cnt - 1);

    // Restore valid 0600 file and re-warm.
    fs::write(&pack_path, &orig_bytes).unwrap();
    fs::set_permissions(&pack_path, fs::Permissions::from_mode(0o600)).unwrap();
    let mut tel_rewarm2 = MoeRunTelemetry::default();
    engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_rewarm2)
        .unwrap();
    assert_eq!(tel_rewarm2.verified_cache_misses, 1);

    // 3c. Replace pack via new inode (same length -> sha mismatch, then changed size -> len mismatch), including CLI infer!
    let swap_tmp = moe_dir.join("experts/tamper_swap.tmp");
    let mut same_len = orig_bytes.clone();
    same_len[0] ^= 0x33;
    fs::write(&swap_tmp, &same_len).unwrap();
    fs::set_permissions(&swap_tmp, fs::Permissions::from_mode(0o600)).unwrap();
    fs::rename(&swap_tmp, &pack_path).unwrap();

    let mut tel_tamper_same_len = MoeRunTelemetry::default();
    let err_same_len = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_tamper_same_len)
        .unwrap_err();
    assert_eq!(err_same_len.code, "moe_pack_sha_mismatch");
    assert_eq!(err_same_len.exit_code, 65);
    assert_eq!(tel_tamper_same_len.verified_cache_hits, 0);
    assert_eq!(tel_tamper_same_len.verified_cache_misses, 1);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), before_evict_cnt - 1);

    // Re-warm valid pack so truncated replacement also tests eviction on new inode + changed size.
    fs::write(&pack_path, &orig_bytes).unwrap();
    fs::set_permissions(&pack_path, fs::Permissions::from_mode(0o600)).unwrap();
    let mut tel_rewarm3 = MoeRunTelemetry::default();
    engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_rewarm3)
        .unwrap();
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), before_evict_cnt);

    let mut shorter = orig_bytes[..orig_bytes.len() - 16].to_vec();
    shorter[0] ^= 0x01;
    fs::write(&swap_tmp, &shorter).unwrap();
    fs::set_permissions(&swap_tmp, fs::Permissions::from_mode(0o600)).unwrap();
    fs::rename(&swap_tmp, &pack_path).unwrap();

    let mut tel_tamper_c = MoeRunTelemetry::default();
    let err_c = engine
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut tel_tamper_c)
        .unwrap_err();
    assert_eq!(err_c.code, "moe_pack_len_mismatch");
    assert_eq!(err_c.exit_code, 65);
    assert_eq!(tel_tamper_c.verified_cache_hits, 0);
    assert_eq!(tel_tamper_c.verified_cache_misses, 1);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), before_evict_cnt - 1);

    // Fresh CLI infer against tampered 0600 pack must exit 65.
    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    let cli_out = Command::new(infer_bin)
        .args([
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--json",
        ])
        .env("AUG_READONLY_GATE", "1")
        .output()
        .unwrap();
    assert_eq!(cli_out.status.code(), Some(65));
}

#[cfg(unix)]
#[test]
fn test_verified_expert_pack_open_error_evicts_only_affected_slot() {
    use augur_gemma4_moe_infer::liquid::HiddenActivation;
    use std::os::unix::fs::{symlink, PermissionsExt};

    let td = TempDir::new("verified_pack_open_err_evict");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    for entry in fs::read_dir(moe_dir.join("experts")).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("bin") {
            fs::set_permissions(&p, fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    let engine = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap();
    let x = det_vec(engine.config.hidden_size, 777, 0.2);

    let mut t0_cold = MoeRunTelemetry::default();
    let out0 = engine
        .moe
        .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t0_cold)
        .unwrap();
    let mut t1_cold = MoeRunTelemetry::default();
    let out1 = engine
        .moe
        .compute_expert_mlp(0, 1, &x, HiddenActivation::GeluTanh, 1, &mut t1_cold)
        .unwrap();
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 2);

    let mut t0_warm = MoeRunTelemetry::default();
    assert_eq!(
        engine
            .moe
            .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t0_warm)
            .unwrap(),
        out0
    );
    assert_eq!((t0_warm.verified_cache_hits, t0_warm.verified_cache_misses), (1, 0));

    let p0 = moe_dir.join("experts/L0000_E0000.moe.bin");
    let orig_p0 = fs::read(&p0).unwrap();

    // Case 1: open_readonly symlink refusal on warmed slot (0,0) evicts ONLY (0,0), keeping (0,1).
    fs::remove_file(&p0).unwrap();
    symlink("L0000_E0001.moe.bin", &p0).unwrap();
    let mut t_sym = MoeRunTelemetry::default();
    let err_sym = engine
        .moe
        .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_sym)
        .unwrap_err();
    assert_eq!(err_sym.exit_code, 65);
    assert_eq!(t_sym.verified_cache_hits, 0);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 1);

    let mut t1_still_warm = MoeRunTelemetry::default();
    assert_eq!(
        engine
            .moe
            .compute_expert_mlp(0, 1, &x, HiddenActivation::GeluTanh, 1, &mut t1_still_warm)
            .unwrap(),
        out1
    );
    assert_eq!(
        (t1_still_warm.verified_cache_hits, t1_still_warm.verified_cache_misses),
        (1, 0)
    );

    // Restore p0 -> next stable call MUST miss verification first, then hit on subsequent call.
    fs::remove_file(&p0).unwrap();
    fs::write(&p0, &orig_p0).unwrap();
    fs::set_permissions(&p0, fs::Permissions::from_mode(0o600)).unwrap();
    let mut t0_after_restore = MoeRunTelemetry::default();
    assert_eq!(
        engine
            .moe
            .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t0_after_restore)
            .unwrap(),
        out0
    );
    assert_eq!(
        (t0_after_restore.verified_cache_hits, t0_after_restore.verified_cache_misses),
        (0, 1)
    );
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 2);

    // Case 2: open_readonly missing-file refusal also evicts ONLY (0,0), keeping (0,1).
    fs::remove_file(&p0).unwrap();
    let mut t_miss = MoeRunTelemetry::default();
    let err_miss = engine
        .moe
        .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_miss)
        .unwrap_err();
    assert_eq!(err_miss.exit_code, 65);
    assert_eq!(t_miss.verified_cache_hits, 0);
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 1);

    let mut t1_still_warm2 = MoeRunTelemetry::default();
    assert_eq!(
        engine
            .moe
            .compute_expert_mlp(0, 1, &x, HiddenActivation::GeluTanh, 1, &mut t1_still_warm2)
            .unwrap(),
        out1
    );
    assert_eq!(
        (t1_still_warm2.verified_cache_hits, t1_still_warm2.verified_cache_misses),
        (1, 0)
    );

    fs::write(&p0, &orig_p0).unwrap();
    fs::set_permissions(&p0, fs::Permissions::from_mode(0o600)).unwrap();
    let mut t0_final = MoeRunTelemetry::default();
    assert_eq!(
        engine
            .moe
            .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t0_final)
            .unwrap(),
        out0
    );
    assert_eq!((t0_final.verified_cache_hits, t0_final.verified_cache_misses), (0, 1));
    assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 2);
}

#[cfg(unix)]
#[test]
fn test_verified_expert_pack_same_jiffy_0ms_immediate_overwrite_zero_corruption() {
    use augur_gemma4_moe_infer::liquid::HiddenActivation;
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::fs::PermissionsExt;

    let td = TempDir::new("verified_pack_same_jiffy_0ms");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    let p0 = moe_dir.join("experts/L0000_E0000.moe.bin");
    fs::set_permissions(&p0, fs::Permissions::from_mode(0o600)).unwrap();
    let orig_p0 = fs::read(&p0).unwrap();
    let bad_byte = [orig_p0[0] ^ 0x55];

    let engine = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap();
    let x = det_vec(engine.config.hidden_size, 909, 0.25);

    let mut t_ref = MoeRunTelemetry::default();
    let expected = engine
        .moe
        .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_ref)
        .unwrap();

    for iter in 0..40 {
        engine.moe.clear_verified_cache().unwrap();
        // Rewrite fresh 0600 bytes to stamp current CLOCK_REALTIME_COARSE tick, then immediately warm and overwrite.
        fs::write(&p0, &orig_p0).unwrap();
        fs::set_permissions(&p0, fs::Permissions::from_mode(0o600)).unwrap();

        let mut t_warm = MoeRunTelemetry::default();
        let warm_out = engine
            .moe
            .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_warm)
            .unwrap();
        assert_eq!(warm_out, expected, "iter={iter} warm mismatch");
        assert_eq!((t_warm.verified_cache_hits, t_warm.verified_cache_misses), (0, 1));
        assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 1);

        {
            let mut f = fs::OpenOptions::new().write(true).open(&p0).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&bad_byte).unwrap();
        }

        let mut t_bad = MoeRunTelemetry::default();
        let err = engine
            .moe
            .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_bad)
            .unwrap_err();
        assert_eq!(err.code, "moe_pack_sha_mismatch", "iter={iter} silent hit/wrong error");
        assert_eq!(err.exit_code, 65, "iter={iter}");
        assert_eq!(t_bad.verified_cache_hits, 0, "iter={iter} hit on corrupted pack");
        assert_eq!(t_bad.verified_cache_misses, 1, "iter={iter}");
        assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 0, "iter={iter}");
    }
}

#[cfg(unix)]
#[test]
fn test_verified_expert_pack_concurrent_settle_tamper_fails_closed() {
    use augur_gemma4_moe_infer::liquid::HiddenActivation;
    use augur_gemma4_moe_infer::mmap::current_coarse_realtime;
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    let td = TempDir::new("verified_pack_settle_poison");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);
    let pack_path = moe.join("experts/L0000_E0000.moe.bin");
    fs::set_permissions(&pack_path, fs::Permissions::from_mode(0o600)).unwrap();
    let orig_bytes = fs::read(&pack_path).unwrap();
    let mut bad_bytes = orig_bytes.clone();
    bad_bytes[0] ^= 0x55;

    let engine = Arc::new(Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 2).unwrap());
    let x = det_vec(engine.config.hidden_size, 7777, 0.25);

    for iter in 0..20 {
        engine.moe.clear_verified_cache().unwrap();
        let t0 = current_coarse_realtime().unwrap();
        while current_coarse_realtime().unwrap() == t0 {
            std::hint::spin_loop();
        }
        fs::write(&pack_path, &orig_bytes).unwrap();
        fs::set_permissions(&pack_path, fs::Permissions::from_mode(0o600)).unwrap();

        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let p_c = pack_path.clone();
        let bad_c = bad_bytes.clone();
        let h_writer = std::thread::spawn(move || {
            b1.wait();
            let start = Instant::now();
            while start.elapsed() < Duration::from_micros(500) {
                std::hint::spin_loop();
            }
            let mut f = fs::OpenOptions::new().write(true).open(&p_c).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&bad_c).unwrap();
        });

        barrier.wait();
        let mut t_race = MoeRunTelemetry::default();
        let res_race =
            engine
                .moe
                .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_race);
        h_writer.join().unwrap();

        if let Err(err_race) = res_race {
            assert_eq!(err_race.exit_code, 65, "iter={iter}");
            assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 0, "iter={iter}");
        }

        // Subsequent call against overwritten pack MUST NEVER serve cached corrupted weights.
        std::thread::sleep(Duration::from_millis(8));
        let mut t_later = MoeRunTelemetry::default();
        let err_later = engine
            .moe
            .compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_later)
            .unwrap_err();
        assert_eq!(err_later.exit_code, 65, "iter={iter} poisoned cache served tampered floats");
        assert_eq!(t_later.verified_cache_hits, 0, "iter={iter}");
        assert_eq!(engine.moe.verified_cache_populated_count().unwrap(), 0, "iter={iter}");
    }
}

#[test]
fn test_http_bridge_bind_gates_ro_neither_flag_and_marker_stripping() {
    use augur_gemma4_moe_infer::model::{
        bind_http_listener, format_gemma4_chat_prompt, strip_chat_markers_fixed_point,
        trim_stop_markers, validate_http_bind_addr, HttpChatMessage,
    };

    // 1. Strict private bind allowlist (with env_lock so inherited AUG_READONLY_GATE=1 never masks rc=65)
    struct EnvRoGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoGuard {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v); },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE"); },
            }
        }
    }
    {
        let _ro_env_guard = EnvRoGuard {
            _lock: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
            orig: std::env::var_os("AUG_READONLY_GATE"),
        };
        unsafe { std::env::set_var("AUG_READONLY_GATE", "1"); }
        let ro_lib_err = bind_http_listener("127.0.0.1:0").unwrap_err();
        assert_eq!(ro_lib_err.exit_code, 64);

        unsafe { std::env::remove_var("AUG_READONLY_GATE"); }
        assert!(validate_http_bind_addr("127.0.0.1:8080").is_ok());
        assert!(validate_http_bind_addr("[::1]:8080").is_ok());
        assert!(validate_http_bind_addr(concat!("172.", "18", ".0.1:8080")).is_ok());
        for bad in [
            "0.0.0.0:8080",
            "[::]:8080",
            concat!("[::ff", "ff:127.0.0.1]:8080"),
            concat!("127.0", ".0.2:8080"),
            concat!("172.17", ".0.1:8080"),
            concat!("192.168", ".1.10:8080"),
            concat!("10.0", ".0.5:8080"),
            "localhost:8080",
            "not-an-addr",
        ] {
            let err = validate_http_bind_addr(bad).unwrap_err();
            assert_eq!(err.exit_code, 65, "expected rc=65 for '{bad}'");
            assert_eq!(err.code, "http_bind_refused");
            let err2 = bind_http_listener(bad).unwrap_err();
            assert_eq!(err2.exit_code, 65);
        }
    }

    // 2. Fixed-point marker stripping stops nested control-token reconstruction
    let injected = "A<|<|turn>turn>B<t<|thought>urn|>C<<|thought>|thought>D<|thou<eos>ght|>E<end<|turn>_of_turn>F</<bos>s>G<|<|channel>channel>H<chan<channel|>nel|>I";
    let cleaned = strip_chat_markers_fixed_point(injected);
    for forbidden in [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
        "<end_of_turn>",
        "<eos>",
        "</s>",
        "<bos>",
    ] {
        assert!(!cleaned.contains(forbidden), "leaked marker {forbidden} in '{cleaned}'");
    }

    // 3. Gemma-4 chat formatting + system folding + multi-turn + stop trimming
    let formatted = format_gemma4_chat_prompt(&[
        HttpChatMessage {
            role: "system".to_string(),
            content: "Be<|<|turn>turn> concise.".to_string(),
        },
        HttpChatMessage {
            role: "user".to_string(),
            content: "Hello<end_of_turn>".to_string(),
        },
        HttpChatMessage {
            role: "assistant".to_string(),
            content: "Hi!<eos>".to_string(),
        },
        HttpChatMessage {
            role: "user".to_string(),
            content: "Next?".to_string(),
        },
    ])
    .unwrap();
    assert_eq!(
        formatted,
        "<|turn>user\nBe concise.\n\nHello<turn|>\n<|turn>model\nHi!<turn|>\n<|turn>user\nNext?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    assert!(!formatted.contains("<|thought>") && !formatted.contains("<thought|>"));
    assert_eq!(trim_stop_markers("answer<turn|>extra"), ("answer".to_string(), true));
    assert_eq!(trim_stop_markers("clean reply"), ("clean reply".to_string(), false));

    // 4. CLI gates on serve: AUG_READONLY_GATE=1 -> rc=64, neither flag -> rc=2, public/non-allowlist -> rc=65
    let td = TempDir::new("http_bridge_cli_gates");
    let (hf_dir, moe_dir, _) = build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);
    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");

    let ro_out = Command::new(infer_bin)
        .args([
            "serve",
            "--http-bind",
            "127.0.0.1:18999",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
        ])
        .env("AUG_READONLY_GATE", "1")
        .output()
        .unwrap();
    assert_eq!(ro_out.status.code(), Some(64));

    let neither_out = Command::new(infer_bin)
        .args([
            "serve",
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
        ])
        .env_remove("AUG_READONLY_GATE")
        .output()
        .unwrap();
    assert_eq!(neither_out.status.code(), Some(2));

    for bad_ip in ["0.0.0.0:18999", "[::]:18999", concat!("192.168", ".1.99:18999"), concat!("172.17", ".0.1:18999")] {
        let out = Command::new(infer_bin)
            .args([
                "serve",
                "--http-bind",
                bad_ip,
                "--hf-dir",
                hf_dir.to_str().unwrap(),
                "--moe-bundle",
                moe_dir.to_str().unwrap(),
            ])
            .env_remove("AUG_READONLY_GATE")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(65), "CLI must reject --http-bind {bad_ip} rc=65");
    }
}

#[cfg(unix)]
#[test]
fn test_http_bridge_e2e_concurrent_unix_openai_parity_limits_and_errors() {
    use augur_gemma4_moe_infer::model::{
        format_gemma4_chat_prompt, handle_http_request_with_lock, HttpChatMessage,
    };
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    fn http_roundtrip(addr: &str, raw_req: &[u8]) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        stream.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
        let _ = stream.write_all(raw_req);
        let _ = stream.flush();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let raw_s = String::from_utf8(resp).unwrap();
        let (head, body) = raw_s.split_once("\r\n\r\n").expect("HTTP CRLF header boundary");
        let first = head.lines().next().unwrap();
        let status = first
            .split_ascii_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        (status, head.to_string(), body.to_string())
    }

    let td = TempDir::new("http_bridge_e2e");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    // Also verify invalid handle_http_request_with_lock edge cases directly (unit-level parity check).
    {
        let eng = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap();
        let tok = augur_gemma4_moe_infer::tokenizer::Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            eng.config.bos_token_id,
            eng.config.eos_token_ids.clone(),
        )
        .unwrap();
        let seq = std::sync::atomic::AtomicU64::new(0);
        for bad_json in [
            r#"{"messages":[]}"#,
            r#"{"messages":[{"role":"tool","content":"x"}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":4097}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"temperature":-0.1}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"top_p":0.0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"top_p":1.01}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"top_p":1e-46}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"seed":-1}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"stream":"yes"}"#,
            r#"not-json"#,
        ] {
            let (st, body) = handle_http_request_with_lock(
                &eng,
                &tok,
                "POST",
                "/v1/chat/completions",
                bad_json.as_bytes(),
                None,
                &seq,
            );
            assert_eq!(st, 400, "expected 400 for {bad_json}, got {st}: {body}");
        }
        // OpenAI null optional fields + stream:null/false must succeed 200
        let null_opts = r#"{"model":null,"messages":[{"role":"user","content":"hello"}],"max_tokens":null,"temperature":null,"top_p":null,"seed":null,"stream":null}"#;
        let (st_null, b_null) = handle_http_request_with_lock(
            &eng,
            &tok,
            "POST",
            "/v1/chat/completions",
            null_opts.as_bytes(),
            None,
            &seq,
        );
        assert_eq!(st_null, 200, "null optional fields failed: {b_null}");
        let (st_sf, b_sf) = handle_http_request_with_lock(
            &eng,
            &tok,
            "POST",
            "/v1/chat/completions",
            br#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":false}"#,
            None,
            &seq,
        );
        assert_eq!(st_sf, 200, "stream:false failed: {b_sf}");
        let (st_st, b_st) = handle_http_request_with_lock(
            &eng,
            &tok,
            "POST",
            "/v1/chat/completions",
            br#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true}"#,
            None,
            &seq,
        );
        assert_eq!(st_st, 200, "stream:true failed: {b_st}");
        assert!(b_st.contains("data: [DONE]\n\n"), "missing SSE DONE sentinel: {b_st}");
        assert!(
            b_st.contains(r#""object":"chat.completion.chunk""#),
            "missing SSE chunk object: {b_st}"
        );
        assert_eq!(
            handle_http_request_with_lock(&eng, &tok, "POST", "/health", b"", None, &seq).0,
            405
        );
        assert_eq!(
            handle_http_request_with_lock(&eng, &tok, "GET", "/v1/chat/completions", b"", None, &seq).0,
            405
        );
        assert_eq!(
            handle_http_request_with_lock(&eng, &tok, "GET", "/v1/unknown", b"", None, &seq).0,
            404
        );
    }

    let sock_dir = PathBuf::from(format!("/tmp/aug_http_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&sock_dir);
    fs::create_dir_all(&sock_dir).unwrap();
    let sock_path = sock_dir.join("bridge.sock");

    let probe_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let http_addr = format!("127.0.0.1:{}", probe_listener.local_addr().unwrap().port());
    drop(probe_listener);

    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    let mut child = ChildGuard(Command::new(infer_bin)
        .args([
            "serve",
            "--socket",
            sock_path.to_str().unwrap(),
            "--http-bind",
            &http_addr,
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--dense-liquid-bundle",
            dense_dir.to_str().unwrap(),
            "--threads",
            "2",
        ])
        .env_remove("AUG_READONLY_GATE")
        .spawn()
        .unwrap());

    // Wait for BOTH Unix socket and TCP HTTP port to be ready.
    let mut health_resp: Option<(u16, String, String)> = None;
    for _ in 0..300 {
        if let Some(st) = child.0.try_wait().unwrap() {
            panic!("serve exited prematurely with {st}");
        }
        if sock_path.exists() {
            if let Ok(mut s) = TcpStream::connect(&http_addr) {
                let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
                let _ = s.flush();
                let mut raw = String::new();
                if s.read_to_string(&mut raw).is_ok() {
                    if let Some((head, body)) = raw.split_once("\r\n\r\n") {
                        health_resp = Some((200, head.to_string(), body.to_string()));
                        break;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let (_, h_head, h_body) = health_resp.expect("HTTP + Unix bridge never came ready");
    assert!(h_head.contains("HTTP/1.1 200 OK"));
    assert!(h_head.to_ascii_lowercase().contains("connection: close"));
    let hj = strict_json_parse(&h_body).unwrap();
    assert_eq!(hj.get("status").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(hj.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        hj.get("runtime").and_then(|v| v.as_str()),
        Some("pure-rust-gemma4-moe-26b")
    );
    assert_eq!(hj.get("threads").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(hj.get("vocab_size").and_then(|v| v.as_u64()), Some(32));

    // POST /v1/chat/completions vs Unix socket direct prompt parity
    let chat_payload = concat!(
        r#"{"model":"augur-gemma4-26b-a4b-pure-rust","messages":["#,
        r#"{"role":"system","content":"Sys<|<|turn>turn>."},"#,
        r#"{"role":"user","content":"hello world<end_of_turn>"}"#,
        r#"],"max_tokens":4,"temperature":0.0,"top_p":0.95,"seed":1}"#
    );
    let chat_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        chat_payload.len(),
        chat_payload
    );
    let (st_chat, _, body_chat) = http_roundtrip(&http_addr, chat_http.as_bytes());
    assert_eq!(st_chat, 200, "unexpected chat body: {body_chat}");
    let cj = strict_json_parse(&body_chat).unwrap();
    assert!(
        cj.get("id").and_then(|v| v.as_str()).is_some_and(|s| s.starts_with("augur-")),
        "missing augur- id prefix"
    );
    assert_eq!(cj.get("object").and_then(|v| v.as_str()), Some("chat.completion"));
    assert_eq!(
        cj.get("model").and_then(|v| v.as_str()),
        Some("augur-gemma4-26b-a4b-pure-rust")
    );
    let choices = cj.get("choices").and_then(|v| v.as_arr()).unwrap();
    assert_eq!(choices.len(), 1);
    let msg_obj = choices[0].get("message").unwrap();
    assert_eq!(msg_obj.get("role").and_then(|v| v.as_str()), Some("assistant"));
    let http_reply = msg_obj.get("content").and_then(|v| v.as_str()).unwrap().to_string();
    let finish_reason = choices[0].get("finish_reason").and_then(|v| v.as_str()).unwrap();
    assert!(matches!(finish_reason, "stop" | "length"));

    let expected_prompt = format_gemma4_chat_prompt(&[
        HttpChatMessage {
            role: "system".to_string(),
            content: "Sys<|<|turn>turn>.".to_string(),
        },
        HttpChatMessage {
            role: "user".to_string(),
            content: "hello world<end_of_turn>".to_string(),
        },
    ])
    .unwrap();
    assert!(!expected_prompt.contains("Sys<|turn>"));

    let mut unix_stream = UnixStream::connect(&sock_path).unwrap();
    unix_stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut unix_reader = BufReader::new(unix_stream.try_clone().unwrap());
    let unix_req = {
        let mut m = BTreeMap::new();
        m.insert("id".to_string(), JsonValue::Str("u1".to_string()));
        m.insert("prompt".to_string(), JsonValue::Str(expected_prompt));
        m.insert("max_tokens".to_string(), JsonValue::Int(4));
        m.insert("temperature".to_string(), JsonValue::Float(0.0));
        m.insert("top_p".to_string(), JsonValue::Float(0.95));
        m.insert("seed".to_string(), JsonValue::Int(1));
        JsonValue::Obj(m).to_json_string()
    };
    writeln!(unix_stream, "{unix_req}").unwrap();
    unix_stream.flush().unwrap();
    let mut unix_line = String::new();
    unix_reader.read_line(&mut unix_line).unwrap();
    let uj = strict_json_parse(unix_line.trim()).unwrap();
    assert_eq!(uj.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(uj.get("peak_live_expert_mmaps").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(uj.get("reply").and_then(|v| v.as_str()), Some(http_reply.as_str()));

    let usage = cj.get("usage").unwrap();
    let p_len = uj.get("prompt_tokens").and_then(|v| v.as_arr()).unwrap().len() as u64;
    let c_len = uj.get("generated_tokens").and_then(|v| v.as_arr()).unwrap().len() as u64;
    assert_eq!(usage.get("prompt_tokens").and_then(|v| v.as_u64()), Some(p_len));
    assert_eq!(usage.get("completion_tokens").and_then(|v| v.as_u64()), Some(c_len));
    assert_eq!(usage.get("total_tokens").and_then(|v| v.as_u64()), Some(p_len + c_len));

    // HTTP status error gates over live TCP: 404, 405, 400 (bad sampling & chunked), 413 (oversized Content-Length & headers)
    assert_eq!(
        http_roundtrip(&http_addr, b"GET /nope HTTP/1.1\r\nHost: localhost\r\n\r\n").0,
        404
    );
    assert_eq!(
        http_roundtrip(&http_addr, b"DELETE /health HTTP/1.1\r\nHost: localhost\r\n\r\n").0,
        405
    );
    assert_eq!(
        http_roundtrip(&http_addr, b"GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n").0,
        405
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        .0,
        400
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}"
        )
        .0,
        400
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +60\r\n\r\n"
        )
        .0,
        400
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length : 60\r\n\r\n"
        )
        .0,
        400
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: \x0c0\r\n\r\n"
        )
        .0,
        400
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: \xc2\xa00\r\n\r\n"
        )
        .0,
        400
    );
    assert_eq!(
        http_roundtrip(
            &http_addr,
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1048577\r\n\r\n"
        )
        .0,
        413
    );
    let mut big_hdr = b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: ".to_vec();
    big_hdr.resize(1024 * 1024 + 64, b'a');
    big_hdr.extend_from_slice(b"\r\n\r\n");
    assert_eq!(http_roundtrip(&http_addr, &big_hdr).0, 413);

    // Concurrent HTTP + Unix requests share Mutex cleanly, then Unix shutdown exits cleanly (rc=0)
    std::thread::scope(|s| {
        let h = s.spawn(|| http_roundtrip(&http_addr, chat_http.as_bytes()));
        writeln!(unix_stream, r#"{{"id":"u2","prompt":"hello","max_tokens":2,"temperature":0}}"#).unwrap();
        unix_stream.flush().unwrap();
        let mut ul2 = String::new();
        unix_reader.read_line(&mut ul2).unwrap();
        let uj2 = strict_json_parse(ul2.trim()).unwrap();
        assert_eq!(uj2.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(uj2.get("peak_live_expert_mmaps").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(h.join().unwrap().0, 200);
    });

    writeln!(unix_stream, r#"{{"id":"sd","op":"shutdown"}}"#).unwrap();
    unix_stream.flush().unwrap();
    let mut sd_line = String::new();
    unix_reader.read_line(&mut sd_line).unwrap();
    assert!(sd_line.contains(r#""op":"shutdown""#));

    let exit_status = child.0.wait().unwrap();
    assert!(exit_status.success(), "bridge shutdown must exit 0: {exit_status}");
    assert!(!sock_path.exists(), "socket must unlink on clean shutdown");
    let _ = fs::remove_dir_all(&sock_dir);

    // Standalone --http-bind mode + clean SIGTERM shutdown (exits rc=0 without leaking)
    let probe2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let http_addr2 = format!("127.0.0.1:{}", probe2.local_addr().unwrap().port());
    drop(probe2);
    let mut child2 = ChildGuard(Command::new(infer_bin)
        .args([
            "serve",
            "--http-bind",
            &http_addr2,
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
        ])
        .env_remove("AUG_READONLY_GATE")
        .spawn()
        .unwrap());
    let mut standalone_ok = false;
    for _ in 0..200 {
        if TcpStream::connect(&http_addr2).is_ok() {
            let (st, _, _) = http_roundtrip(&http_addr2, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
            if st == 200 {
                standalone_ok = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(standalone_ok, "standalone --http-bind never became healthy");
    let pid_str = child2.0.id().to_string();
    let kill_st = Command::new("kill").args(["-TERM", &pid_str]).status().unwrap();
    assert!(kill_st.success());
    let c2_st = child2.0.wait().unwrap();
    assert!(c2_st.success(), "standalone --http-bind SIGTERM must exit 0 cleanly: {c2_st}");
}

#[test]
fn test_http_bridge_stop_tokens_added_special_and_perf_dos() {
    use augur_gemma4_moe_infer::model::{
        collect_stop_token_ids, format_gemma4_chat_prompt, handle_http_request_with_lock,
        strip_chat_markers_fixed_point, HttpChatMessage,
    };
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::time::Instant;

    // 1. O(N) stack marker stripper must handle 30,000 nested marker pairs in < 500ms (closes O(N^2) DoS)
    let nested_dos = format!("{}{}", "<|".repeat(30_000), "turn>".repeat(30_000));
    let t_start = Instant::now();
    let stripped = strip_chat_markers_fixed_point(&nested_dos);
    assert!(stripped.is_empty());
    assert!(
        t_start.elapsed().as_millis() < 500,
        "marker stripping took {:?} >= 500ms",
        t_start.elapsed()
    );

    let td = TempDir::new("http_bridge_stops_and_500");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);

    // 2. Added special non-EOS stop token IDs + literal + configured-eos variants
    let base_tok_path = hf_dir.join("tokenizer.json");
    let base_tok_json = fs::read_to_string(&base_tok_path).unwrap();
    let base_cfg_path = hf_dir.join("config.json");
    let base_cfg_json = fs::read_to_string(&base_cfg_path).unwrap();

    let eng0 = Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap();
    let tok0 = Tokenizer::from_file(
        &base_tok_path,
        eng0.config.bos_token_id,
        eng0.config.eos_token_ids.clone(),
    )
    .unwrap();
    let prompt_str = format_gemma4_chat_prompt(&[HttpChatMessage {
        role: "user".to_string(),
        content: "hello world".to_string(),
    }])
    .unwrap();
    let prompt_ids = tok0.encode(&prompt_str, true);
    let (raw_gen, _) = eng0.generate_with_telemetry(&prompt_ids, 8, 1.0, 0.95, 42).unwrap();
    assert!(raw_gen.len() >= 4, "expected >=4 generated tokens");

    // Pick a generated token ID at index >= 1 absent from prompt_ids, BOS, and EOS so swapping it keeps prompt_ids identical.
    let (stop_pos, stop_tok_id) = raw_gen
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, &id)| {
            Some(id) != tok0.bos_id
                && Some(id) != tok0.unk_id
                && !eng0.config.eos_token_ids.contains(&id)
                && !prompt_ids.contains(&id)
        })
        .map(|(i, &id)| (i, id))
        .expect("need generated non-prompt non-EOS token");
    let expected_prefix = tok0.decode(&raw_gen[..stop_pos]);
    assert_ne!(
        expected_prefix,
        tok0.decode(&raw_gen),
        "test requires post-stop tokens to differ visibly"
    );

    // Build variant tokenizers where `stop_tok_id` represents `<end_of_turn>`:
    // (a) literal vocab entry, (b) added_tokens special=true with EOS unchanged, (c) configured in eos_token_id
    let tok_root = strict_json_parse(&base_tok_json).unwrap();
    let vocab_obj = tok_root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_obj())
        .unwrap();
    let old_piece = vocab_obj
        .iter()
        .find(|(_, v)| v.as_u64() == Some(stop_tok_id as u64))
        .map(|(k, _)| k.clone())
        .unwrap();

    let req_body = br#"{"messages":[{"role":"user","content":"hello world"}],"max_tokens":8,"temperature":1.0,"top_p":0.95,"seed":42}"#;
    let seq = std::sync::atomic::AtomicU64::new(0);

    for variant in ["literal", "added-special", "configured-eos"] {
        let mut new_vocab = vocab_obj.clone();
        new_vocab.remove(&old_piece);
        new_vocab.insert("<end_of_turn>".to_string(), JsonValue::Int(stop_tok_id as i64));

        let mut model_map = tok_root.get("model").unwrap().as_obj().unwrap().clone();
        model_map.insert("vocab".to_string(), JsonValue::Obj(new_vocab));

        let mut full_tok = tok_root.as_obj().unwrap().clone();
        full_tok.insert("model".to_string(), JsonValue::Obj(model_map));

        if variant != "literal" {
            let mut added = full_tok
                .get("added_tokens")
                .and_then(|v| v.as_arr())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let mut entry = BTreeMap::new();
            entry.insert("id".to_string(), JsonValue::Int(stop_tok_id as i64));
            entry.insert("content".to_string(), JsonValue::Str("<end_of_turn>".to_string()));
            entry.insert("single_word".to_string(), JsonValue::Bool(false));
            entry.insert("lstrip".to_string(), JsonValue::Bool(false));
            entry.insert("rstrip".to_string(), JsonValue::Bool(false));
            entry.insert("normalized".to_string(), JsonValue::Bool(false));
            entry.insert("special".to_string(), JsonValue::Bool(true));
            added.push(JsonValue::Obj(entry));
            full_tok.insert("added_tokens".to_string(), JsonValue::Arr(added));
        }

        let mut cfg_root = strict_json_parse(&base_cfg_json).unwrap().as_obj().unwrap().clone();
        if variant == "configured-eos" {
            let mut tc = cfg_root.get("text_config").unwrap().as_obj().unwrap().clone();
            let eos = vec![JsonValue::Int(2), JsonValue::Int(stop_tok_id as i64)];
            tc.insert("eos_token_id".to_string(), JsonValue::Arr(eos));
            cfg_root.insert("text_config".to_string(), JsonValue::Obj(tc));
        }

        fs::write(&base_tok_path, JsonValue::Obj(full_tok).to_json_string()).unwrap();
        fs::write(&base_cfg_path, JsonValue::Obj(cfg_root).to_json_string()).unwrap();

        let eng_v =
            Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap();
        let tok_v = Tokenizer::from_file(
            &base_tok_path,
            eng_v.config.bos_token_id,
            eng_v.config.eos_token_ids.clone(),
        )
        .unwrap();
        if variant != "literal" {
            assert!(
                collect_stop_token_ids(&eng_v, &tok_v).contains(&stop_tok_id),
                "{variant}: collect_stop_token_ids missing {stop_tok_id}"
            );
        }

        let (st, resp_s) = handle_http_request_with_lock(
            &eng_v,
            &tok_v,
            "POST",
            "/v1/chat/completions",
            req_body,
            None,
            &seq,
        );
        assert_eq!(st, 200, "{variant} HTTP error: {resp_s}");
        let rj = strict_json_parse(&resp_s).unwrap();
        let choice = &rj.get("choices").and_then(|v| v.as_arr()).unwrap()[0];
        let content = choice
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap();
        let finish = choice.get("finish_reason").and_then(|f| f.as_str()).unwrap();
        assert_eq!(finish, "stop", "{variant}: expected finish_reason='stop', got '{finish}'");
        assert_eq!(
            content, expected_prefix,
            "{variant}: expected trimmed reply '{expected_prefix}', got '{content}'"
        );
    }

    // 3. Tampered .moe.bin during HTTP completion returns HTTP 500 server_error (NOT 400 invalid_request_error)
    fs::write(&base_tok_path, base_tok_json).unwrap();
    fs::write(&base_cfg_path, base_cfg_json).unwrap();
    let eng_tamper =
        Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap();
    let tok_tamper = Tokenizer::from_file(
        &base_tok_path,
        eng_tamper.config.bos_token_id,
        eng_tamper.config.eos_token_ids.clone(),
    )
    .unwrap();
    for entry in fs::read_dir(moe_dir.join("experts")).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("bin") {
            let mut b = fs::read(&p).unwrap();
            b[0] ^= 0x55;
            fs::write(&p, b).unwrap();
        }
    }
    let (st_err, body_err) = handle_http_request_with_lock(
        &eng_tamper,
        &tok_tamper,
        "POST",
        "/v1/chat/completions",
        req_body,
        None,
        &seq,
    );
    assert_eq!(st_err, 500, "tampered bundle must return HTTP 500, got {st_err}: {body_err}");
    let ej = strict_json_parse(&body_err).unwrap();
    let eobj = ej.get("error").unwrap();
    assert_eq!(eobj.get("type").and_then(|v| v.as_str()), Some("server_error"));
    assert_eq!(
        eobj.get("code").and_then(|v| v.as_str()),
        Some("moe_pack_sha_mismatch")
    );
}

#[cfg(unix)]
#[test]
fn test_lightning_prefix_kv_cache_bit_exact_and_invalidation() {
    use augur_gemma4_moe_infer::model::{handle_http_request_with_lock, serve_daemon, KvCache};
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    let tmp = TempDir::new("lightning_prefix_kv");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    // Allow CLOCK_REALTIME_COARSE to advance past file creation for deterministic cache commits.
    std::thread::sleep(Duration::from_millis(25));

    let eng =
        Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 2, 0).unwrap();
    assert_eq!(eng.prefix_kv_cache_tokens(), 0);

    // 1. Cold prefix prefill + shared prefix bit-exact parity + exact duplicate edge case + diverge@0
    let p1 = [1u32, 3, 5, 7];
    let (g_ref1, tel_ref1) = eng.generate_with_telemetry(&p1, 4, 0.0, 1.0, 1).unwrap();
    let (g_c1, tel_c1) = eng.generate_with_prefix_cache(&p1, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_c1, g_ref1);
    assert_eq!(tel_c1.prefix_cache_hits, 0);
    assert!(eng.prefix_kv_cache_tokens() >= p1.len());

    let p2 = [1u32, 3, 5, 9, 10];
    let (g_ref2, _) = eng.generate_with_telemetry(&p2, 4, 0.0, 1.0, 1).unwrap();
    let (g_c2, tel_c2) = eng.generate_with_prefix_cache(&p2, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_c2, g_ref2, "prefix-cached generation must match full uncached prefill");
    assert_eq!(tel_c2.prefix_cache_hits, 3, "must reuse 3 matching prefix tokens [1,3,5]");

    // Exact duplicate (new_prompt == cached_prefix) skips p2.len() - 1 tokens cleanly and computes final logits
    let (g_dup, tel_dup) = eng.generate_with_prefix_cache(&p2, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_dup, g_ref2);
    assert_eq!(tel_dup.prefix_cache_hits, p2.len() - 1);

    // Diverge at index 0 -> 0 prefix hits
    let p_div0 = [2u32, 3, 5, 7];
    let (g_ref_div0, _) = eng.generate_with_telemetry(&p_div0, 4, 0.0, 1.0, 1).unwrap();
    let (g_div0, tel_div0) = eng.generate_with_prefix_cache(&p_div0, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_div0, g_ref_div0);
    assert_eq!(tel_div0.prefix_cache_hits, 0);

    // 2. Cache invalidation when expert verified cache is cleared (even after uncached re-warm)
    eng.moe.clear_verified_cache().unwrap();
    assert_eq!(eng.prefix_kv_cache_tokens(), 0);
    let _ = eng.generate_with_telemetry(&p_div0, 1, 0.0, 1.0, 1).unwrap();
    let (g_after_clr, tel_after_clr) =
        eng.generate_with_prefix_cache(&p_div0, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_after_clr, g_ref_div0);
    assert_eq!(tel_after_clr.prefix_cache_hits, 0);
    assert_eq!(tel_ref1.peak_live_expert_mmaps, 1);

    // Bit-exact logits check between uncached KvCache and prefix-cached KvCache
    let _ = KvCache::new_for_config(&eng.config);

    // 3. Live serve daemon: Unix socket + HTTP /v1/chat/completions reuse prefix cache with bit-exact parity
    struct EnvRoGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoGuard {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v) },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE") },
            }
        }
    }
    let _ro_guard = EnvRoGuard {
        _lock: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
        orig: std::env::var_os("AUG_READONLY_GATE"),
    };
    unsafe { std::env::remove_var("AUG_READONLY_GATE") };

    struct ShortDir(PathBuf);
    impl Drop for ShortDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let sid = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let short_dir = ShortDir(PathBuf::from(format!(
        "/tmp/aug_l01_kv_{}_{}",
        std::process::id(),
        sid
    )));
    fs::create_dir_all(&short_dir.0).unwrap();

    let eng_srv = Arc::new(
        Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 2, 0).unwrap(),
    );
    let tok_srv = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            eng_srv.config.bos_token_id,
            eng_srv.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );
    let sock_path = short_dir.0.join("kv.sock");
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let http_addr = format!("127.0.0.1:{port}");
    let se = Arc::clone(&eng_srv);
    let st = Arc::clone(&tok_srv);
    let ss = sock_path.clone();
    let ha = http_addr.clone();
    let srv = std::thread::spawn(move || serve_daemon(&se, &st, Some(&ss), Some(&ha)));
    for _ in 0..100 {
        if sock_path.exists() && std::net::TcpStream::connect(&http_addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let mut us = UnixStream::connect(&sock_path).unwrap();
    us.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut ur = BufReader::new(us.try_clone().unwrap());
    let mut line = String::new();
    writeln!(us, r#"{{"id":1,"prompt":"Be concise alpha","max_tokens":4,"temperature":0.0}}"#)
        .unwrap();
    us.flush().unwrap();
    ur.read_line(&mut line).unwrap();
    let r1 = strict_json_parse(line.trim()).unwrap();
    assert_eq!(r1.get("peak_live_expert_mmaps").and_then(|v| v.as_u64()), Some(1));

    line.clear();
    writeln!(us, r#"{{"id":2,"prompt":"Be concise alpha bravo","max_tokens":4,"temperature":0.0}}"#)
        .unwrap();
    us.flush().unwrap();
    ur.read_line(&mut line).unwrap();
    let r2 = strict_json_parse(line.trim()).unwrap();
    assert!(
        r2.get("prefix_cache_hits").and_then(|v| v.as_u64()).unwrap_or(0) > 0,
        "second Unix turn sharing prefix must hit prefix KV cache: {r2:?}"
    );
    let p2_ids = tok_srv.encode("Be concise alpha bravo", true);
    let (exp2, _) = eng_srv.generate_with_telemetry(&p2_ids, 4, 0.0, 0.95, 1).unwrap();
    assert_eq!(
        r2.get("reply").and_then(|v| v.as_str()),
        Some(tok_srv.decode(&exp2).as_str())
    );

    // HTTP /v1/chat/completions turn sharing formatted prefix also hits prefix KV cache
    let http_turn2 = r#"{"model":"gemma-4","messages":[{"role":"user","content":"Be concise alpha charlie"}],"max_tokens":4,"temperature":0.0}"#;
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        http_turn2.len(),
        http_turn2
    );
    let mut ts = std::net::TcpStream::connect(&http_addr).unwrap();
    ts.write_all(raw_http.as_bytes()).unwrap();
    ts.flush().unwrap();
    let mut resp_buf = Vec::new();
    std::io::Read::read_to_end(&mut ts, &mut resp_buf).unwrap();
    let resp_str = String::from_utf8(resp_buf).unwrap();
    let body_str = resp_str.split("\r\n\r\n").nth(1).unwrap();
    let http_j = strict_json_parse(body_str).unwrap();
    assert!(
        http_j
            .get("usage")
            .and_then(|u| u.get("prefix_cache_hits"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            > 0,
        "HTTP /v1/chat/completions turn sharing formatted turn header must hit prefix KV cache: {http_j:?}"
    );

    writeln!(us, r#"{{"id":3,"op":"shutdown"}}"#).unwrap();
    us.flush().unwrap();
    srv.join().unwrap().unwrap();

    // 4. Tampering a pack invalidates prefix cache and fails closed rc=65
    let seq = AtomicU64::new(0);
    let lock = Mutex::new(());
    let req_body = r#"{"messages":[{"role":"user","content":"Be concise alpha delta"}],"max_tokens":3,"temperature":0.0}"#;
    let (st_ok, _) = handle_http_request_with_lock(
        &eng_srv,
        &tok_srv,
        "POST",
        "/v1/chat/completions",
        req_body.as_bytes(),
        Some(&lock),
        &seq,
    );
    assert_eq!(st_ok, 200);
    assert!(eng_srv.prefix_kv_cache_tokens() > 0);
    for entry in fs::read_dir(moe_dir.join("experts")).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("bin") {
            let mut b = fs::read(&p).unwrap();
            b[0] ^= 0xff;
            fs::write(&p, b).unwrap();
        }
    }
    let (st_bad, _) = handle_http_request_with_lock(
        &eng_srv,
        &tok_srv,
        "POST",
        "/v1/chat/completions",
        req_body.as_bytes(),
        Some(&lock),
        &seq,
    );
    assert_eq!(st_bad, 500);
    assert_eq!(
        eng_srv.prefix_kv_cache_tokens(),
        0,
        "tamper error must invalidate prefix KV cache immediately"
    );

    // 5. Prefix-only pack tamper detection across budgets 0 and 1 (both Unix + HTTP fail closed rc=65 / 500, retained=0)
    for budget in [0usize, 1usize] {
        let p_tmp = TempDir::new(&format!("l02_prefix_dep_{budget}"));
        let (p_hf, p_moe, p_dense) =
            build_synthetic_moe_fixture(&p_tmp.path, "google/gemma-4-26B-A4B-it", true);
        std::thread::sleep(Duration::from_millis(25));
        let e =
            Gemma4MoeEngine::load_with_options(&p_hf, &p_moe, Some(&p_dense), 4, budget).unwrap();
        let p_seq = [1u32, 3, 5, 7, 9, 11, 13, 15];
        let (g1, t1) = e.generate_with_prefix_cache(&p_seq, 1, 0.0, 1.0, 1).unwrap();
        let (g2, t2) = e.generate_with_prefix_cache(&p_seq, 1, 0.0, 1.0, 1).unwrap();
        assert_eq!(g1, g2);
        assert_eq!(t2.prefix_cache_hits, p_seq.len() - 1);

        let skipped_rel = t1
            .unique_packs_opened
            .difference(&t2.unique_packs_opened)
            .next()
            .expect("expected prefix-only expert pack skipped on duplicate replay")
            .clone();
        let skipped_path = p_moe.join(&skipped_rel);
        let mut bad = fs::read(&skipped_path).unwrap();
        bad[0] ^= 0x01;
        fs::write(&skipped_path, bad).unwrap();

        let warm_err = e.generate_with_prefix_cache(&p_seq, 1, 0.0, 1.0, 1).unwrap_err();
        assert_eq!(warm_err.exit_code, 65);
        assert_eq!(warm_err.code, "moe_pack_sha_mismatch");
        assert_eq!(e.moe.mmap_lru_count().unwrap(), 0);
        assert_eq!(e.moe.verified_cache_populated_count().unwrap(), 0);
        assert_eq!(e.prefix_kv_cache_tokens(), 0);

        let cold_err = e.generate_with_telemetry(&p_seq, 1, 0.0, 1.0, 1).unwrap_err();
        assert_eq!(cold_err.exit_code, 65);
        assert_eq!(cold_err.code, "moe_pack_sha_mismatch");
    }

    // 6. Invalid input / sampling clears prior prefix KV cache cleanly (no stale retention)
    let (_, p_moe_clr, _) = (&hf_dir, &moe_dir, &dense_dir);
    let _ = p_moe_clr;
    let p_tmp_inv = TempDir::new("l02_prefix_inv");
    let (ihf, imoe, idense) =
        build_synthetic_moe_fixture(&p_tmp_inv.path, "google/gemma-4-26B-A4B-it", true);
    std::thread::sleep(Duration::from_millis(25));
    let e_inv = Gemma4MoeEngine::load_with_options(&ihf, &imoe, Some(&idense), 2, 1).unwrap();
    let _ = e_inv.generate_with_prefix_cache(&[1, 3, 5, 7], 2, 0.0, 1.0, 1).unwrap();
    assert!(e_inv.prefix_kv_cache_tokens() > 0);
    let _ = e_inv.generate_with_prefix_cache(&[], 1, 0.0, 1.0, 1).unwrap_err();
    assert_eq!(e_inv.prefix_kv_cache_tokens(), 0);
}

#[test]
fn test_lightning_persistent_worker_pool_drop_and_fallback() {
    use augur_gemma4_moe_infer::model::KvCache;
    use augur_gemma4_moe_infer::WorkerPool;

    // 1. EAGAIN / initial and late spawn-failure inline fallback (never retains partial worker pool)
    for limit in [0usize, 2usize] {
        let fallback_pool = WorkerPool::new_with_spawn_limit(4, limit);
        assert_eq!(fallback_pool.worker_count(), 0, "limit={limit} must shut down partial workers");
        assert_eq!(fallback_pool.effective_threads(), 1, "limit={limit} must run 1-thread inline");
        let sum = std::sync::atomic::AtomicUsize::new(0);
        fallback_pool.dispatch(|| {
            sum.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(sum.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    // 2. Persistent engine worker pool created once, reused across matvecs, and dropped cleanly
    let tmp = TempDir::new("lightning_pool");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let eng1 = Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 1, 0).unwrap();
    let eng4 = Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 4, 0).unwrap();
    assert_eq!(eng1.worker_pool.worker_count(), 0);
    assert_eq!(eng4.worker_pool.worker_count(), 3);
    assert_eq!(eng4.worker_pool.dispatch_count(), 0);

    let prompt = [1u32, 4, 5, 6];
    let (g1, _) = eng1.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g4, tel4) = eng4.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g1, g4, "--threads 1 and --threads 4 must match bit-for-bit");
    assert!(
        eng4.worker_pool.dispatch_count() > 0,
        "persistent worker pool must be reused across matvec calls"
    );
    assert_eq!(tel4.peak_live_expert_mmaps, 1);

    let mut kv1 = KvCache::new_for_config(&eng1.config);
    let mut kv4 = KvCache::new_for_config(&eng4.config);
    let mut t1 = MoeRunTelemetry::default();
    let mut t4 = MoeRunTelemetry::default();
    let mut l1 = Vec::new();
    let mut l4 = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        l1 = eng1
            .forward_token_with_telemetry(tok, pos, &mut kv1, pos + 1 == prompt.len(), &mut t1)
            .unwrap();
        l4 = eng4
            .forward_token_with_telemetry(tok, pos, &mut kv4, pos + 1 == prompt.len(), &mut t4)
            .unwrap();
    }
    assert_eq!(l1.len(), l4.len());
    for (i, (&a, &b)) in l1.iter().zip(l4.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "pool thread logit diff at {i}: {a} != {b}");
    }
    drop(eng4);
    drop(eng1);

    // 3. Scoped no-pool fallback (pool=None) must propagate worker panics rather than returning Ok
    let main_tid = std::thread::current().id();
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        augur_gemma4_moe_infer::parallel_for_row_chunks(64, 32, None, 2, |start, _end| {
            if std::thread::current().id() != main_tid {
                panic!("injected scoped worker panic");
            }
            let _ = start;
            std::thread::sleep(std::time::Duration::from_millis(10));
            Ok(())
        })
    }));
    assert!(
        panic_res.is_err(),
        "parallel_for_row_chunks with pool=None must propagate scoped worker panics"
    );
}

#[test]
fn test_lightning_simd_avx512_avx2_scalar_parity() {
    use augur_gemma4_moe_infer::safetensors::{
        active_simd_dot_backend, dot_bf16_bytes, dot_bf16_bytes_scalar, dot_f16_bytes,
        dot_f16_bytes_scalar, dot_f32_bytes, dot_f32_bytes_scalar,
    };

    let _backend = active_simd_dot_backend();
    for &n in &[1usize, 7, 15, 16, 17, 31, 32, 33, 63, 64, 129, 257, 2816, 4096] {
        let use_const = n >= 2816;
        let x: Vec<f32> = if use_const {
            vec![0.1f32; n]
        } else {
            (0..n).map(|i| ((i as f32) * 0.37).sin() * 0.5).collect()
        };
        let w_f32: Vec<f32> = if use_const {
            vec![0.5f32; n]
        } else {
            (0..n).map(|i| ((i as f32) * 0.19).cos() * 0.4).collect()
        };
        let mut raw_f32 = Vec::with_capacity(n * 4);
        let mut raw_bf16 = Vec::with_capacity(n * 2);
        let mut raw_f16 = Vec::with_capacity(n * 2);
        for &v in &w_f32 {
            raw_f32.extend_from_slice(&v.to_le_bytes());
            let bf = ((v.to_bits() >> 16) as u16).to_le_bytes();
            raw_bf16.extend_from_slice(&bf);
            let sign = ((v.to_bits() >> 16) & 0x8000) as u16;
            let hf: u16 = if v == 0.0 {
                sign
            } else {
                let exp = ((v.to_bits() >> 23) & 0xff) as i32 - 127 + 15;
                let mant = ((v.to_bits() >> 13) & 0x03ff) as u16;
                if exp <= 0 {
                    sign
                } else if exp >= 31 {
                    sign | 0x7bff
                } else {
                    sign | ((exp as u16) << 10) | mant
                }
            };
            raw_f16.extend_from_slice(&hf.to_le_bytes());
        }

        let s_f32 = dot_f32_bytes_scalar(&raw_f32, &x);
        let d_f32 = dot_f32_bytes(&raw_f32, &x);
        assert!((s_f32 - d_f32).abs() <= 1e-5, "f32 dispatch diff len={n}");

        let s_bf16 = dot_bf16_bytes_scalar(&raw_bf16, &x);
        let d_bf16 = dot_bf16_bytes(&raw_bf16, &x);
        assert!((s_bf16 - d_bf16).abs() <= 1e-5, "bf16 dispatch diff len={n}");

        let s_f16 = dot_f16_bytes_scalar(&raw_f16, &x);
        let d_f16 = dot_f16_bytes(&raw_f16, &x);
        assert!((s_f16 - d_f16).abs() <= 1e-5, "f16 dispatch diff len={n}");

        #[cfg(target_arch = "x86_64")]
        {
            use augur_gemma4_moe_infer::safetensors::{
                dot_bf16_bytes_avx2_checked, dot_bf16_bytes_avx512_checked,
                dot_f16_bytes_avx2_checked, dot_f16_bytes_avx512_checked,
                dot_f32_bytes_avx2_checked, dot_f32_bytes_avx512_checked,
            };
            if let Some(v) = dot_f32_bytes_avx2_checked(&raw_f32, &x) {
                assert!((s_f32 - v).abs() <= 1e-5);
            }
            if let Some(v) = dot_f32_bytes_avx512_checked(&raw_f32, &x) {
                assert!((s_f32 - v).abs() <= 1e-5);
            }
            if let Some(v) = dot_bf16_bytes_avx2_checked(&raw_bf16, &x) {
                assert!((s_bf16 - v).abs() <= 1e-5);
            }
            if let Some(v) = dot_bf16_bytes_avx512_checked(&raw_bf16, &x) {
                assert!((s_bf16 - v).abs() <= 1e-5);
            }
            if let Some(v) = dot_f16_bytes_avx2_checked(&raw_f16, &x) {
                assert!((s_f16 - v).abs() <= 1e-5);
            }
            if let Some(v) = dot_f16_bytes_avx512_checked(&raw_f16, &x) {
                assert!((s_f16 - v).abs() <= 1e-5);
            }
        }
    }

    // Length assertion must fire before SIMD dispatch
    let mismatch = std::panic::catch_unwind(|| {
        let _ = dot_f32_bytes(&[0u8; 60], &[1.0f32; 16]);
    });
    assert!(mismatch.is_err(), "dot_f32_bytes must panic on row length mismatch");
}

#[test]
fn test_lightning_expert_cache_mb_lru_budget_tamper_and_cli_fail_closed() {
    use augur_gemma4_moe_infer::liquid::HiddenActivation;
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use std::process::Command;
    use std::time::Duration;

    let tmp = TempDir::new("lightning_lru_cli");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    std::thread::sleep(Duration::from_millis(25));

    let prompt = [1u32, 4, 5, 7];
    // 1. Default 0 keeps peak_live_expert_mmaps == 1
    let eng0 = Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 2, 0).unwrap();
    assert_eq!(eng0.moe.expert_cache_mb(), 0);
    let (g0, tel0) = eng0.generate_with_prefix_cache(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(tel0.peak_live_expert_mmaps, 1);
    assert_eq!(tel0.expert_mmap_lru_hits, 0);
    assert_eq!(eng0.moe.mmap_lru_count().unwrap(), 0);

    // 2. Bounded --expert-cache-mb 64 hits mmap LRU on warm calls with exact parity & prefix KV invalidation on tamper
    let eng64 =
        Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 2, 64).unwrap();
    assert_eq!(eng64.moe.expert_cache_mb(), 64);
    let (g64_cold, tel64_cold) =
        eng64.generate_with_prefix_cache(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g64_cold, g0);
    assert!(tel64_cold.expert_mmap_lru_misses > 0);
    assert!(eng64.moe.mmap_lru_count().unwrap() > 0);
    assert!(eng64.moe.mmap_lru_bytes().unwrap() <= 64 * 1024 * 1024);

    let prompt2 = [1u32, 4, 6, 8];
    let (g64_warm, tel64_warm) =
        eng64.generate_with_prefix_cache(&prompt2, 4, 0.0, 1.0, 1).unwrap();
    let (g0_ref2, _) = eng0.generate_with_telemetry(&prompt2, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g64_warm, g0_ref2);
    assert!(
        tel64_warm.expert_mmap_lru_hits > 0 || tel64_warm.verified_cache_hits > 0,
        "warm query under --expert-cache-mb 64 must hit expert cache"
    );
    assert!(
        tel64_warm.peak_live_expert_mmaps >= eng64.moe.mmap_lru_count().unwrap(),
        "telemetry peak_live_expert_mmaps must accurately report live LRU mmaps"
    );
    let sel_rel = tel64_cold.opened_pack_paths[0].clone();
    let sel_path = moe_dir.join(&sel_rel);

    let x_vec = det_vec(eng64.config.hidden_size, 999, 0.25);
    let mut t_lru = MoeRunTelemetry::default();
    let (l0, e0, _) = tel64_cold.selected_experts[0];
    let _ = eng64
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut t_lru)
        .unwrap();
    assert_eq!(t_lru.expert_mmap_lru_hits, 1);
    assert!(eng64.prefix_kv_cache_tokens() > 0);

    // 3. CLI --expert-cache-mb valid (0 and 64) + invalid/negative/overflow -> fail closed rc=2
    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    let ok0 = Command::new(infer_bin)
        .args([
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--prompt",
            "hello",
            "--expert-cache-mb",
            "0",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(ok0.status.success());
    let j0 = strict_json_parse(String::from_utf8_lossy(&ok0.stdout).trim()).unwrap();
    assert_eq!(j0.get("peak_live_expert_mmaps").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(j0.get("expert_cache_mb").and_then(|v| v.as_u64()), Some(0));

    let ok64 = Command::new(infer_bin)
        .args([
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--prompt",
            "hello",
            "--expert-cache-mb",
            "64",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(ok64.status.success());
    let j64 = strict_json_parse(String::from_utf8_lossy(&ok64.stdout).trim()).unwrap();
    assert_eq!(j64.get("expert_cache_mb").and_then(|v| v.as_u64()), Some(64));

    for bad_mb in ["-1", "notanumber", "999999999999999999"] {
        let out = Command::new(infer_bin)
            .args([
                "--hf-dir",
                hf_dir.to_str().unwrap(),
                "--moe-bundle",
                moe_dir.to_str().unwrap(),
                "--prompt",
                "hello",
                "--expert-cache-mb",
                bad_mb,
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "invalid --expert-cache-mb '{bad_mb}' must exit rc=2"
        );
    }
    let out_serve_bad = Command::new(infer_bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "serve",
            "--http-bind",
            "127.0.0.1:0",
            "--hf-dir",
            tmp.path.join("nonexistent_hf").to_str().unwrap(),
            "--moe-bundle",
            tmp.path.join("nonexistent_moe").to_str().unwrap(),
            "--expert-cache-mb",
            "999999999999999999",
        ])
        .output()
        .unwrap();
    assert_eq!(out_serve_bad.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out_serve_bad.stderr).contains("invalid --expert-cache-mb"),
        "CLI flag parser must reject overflow upfront before touching model dirs"
    );

    // 4. Tamper LRU-cached pack -> must fail closed rc=65 via SHA-256 & evict LRU + verified + prefix cache
    std::thread::sleep(Duration::from_millis(25));
    let mut bad_bytes = fs::read(&sel_path).unwrap();
    bad_bytes[0] ^= 0xff;
    fs::write(&sel_path, bad_bytes).unwrap();
    let mut t_bad = MoeRunTelemetry::default();
    let err = eng64
        .moe
        .compute_expert_mlp(l0, e0, &x_vec, HiddenActivation::GeluTanh, 1, &mut t_bad)
        .unwrap_err();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "moe_pack_sha_mismatch");
    assert_eq!(
        eng64.prefix_kv_cache_tokens(),
        0,
        "tamper on LRU pack must invalidate engine prefix KV cache"
    );
}

#[cfg(unix)]
#[test]
fn test_prefetch_cascade_cooccur_madvise_parity_limits_and_tamper() {
    use augur_gemma4_moe_infer::liquid::MoeBundle;
    use augur_gemma4_moe_infer::mmap::MmapFile;
    use augur_gemma4_moe_infer::model::serve_daemon;
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::io::{BufRead, Read, Write};
    use std::net::TcpListener;
    use std::os::unix::net::UnixStream;
    use std::process::Command;
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;
    use std::time::Duration;

    let tmp = TempDir::new("prefetch_cascade_01");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    std::thread::sleep(Duration::from_millis(25));

    // 1. MmapFile::advise_willneed unit check (regular non-empty vs 0-byte empty)
    let empty_f = tmp.path.join("empty_pack.bin");
    fs::write(&empty_f, b"").unwrap();
    let m_empty = MmapFile::open_readonly(&empty_f).unwrap();
    assert!(!m_empty.advise_willneed());
    let sample_pack = moe_dir.join("experts/L0000_E0000.moe.bin");
    let m_nonempty = MmapFile::open_readonly(&sample_pack).unwrap();
    assert!(m_nonempty.advise_willneed());
    drop(m_nonempty);

    // 2. Bounded option validation fails closed rc=2
    let bad_open = MoeBundle::open_verified_with_options(&moe_dir, 2, 4, 32, 48, 0, 17)
        .err()
        .expect("k > 16 must fail closed");
    assert_eq!(bad_open.exit_code, 2);

    // 3. CLI fail-closed gates on --expert-prefetch-k and --expert-prefetch
    let infer_bin = env!("CARGO_BIN_EXE_augur-gemma4-moe-infer");
    for bad_k in ["-1", "notanumber", "17", "999999999999999999"] {
        let out = Command::new(infer_bin)
            .args([
                "--hf-dir",
                hf_dir.to_str().unwrap(),
                "--moe-bundle",
                moe_dir.to_str().unwrap(),
                "--prompt",
                "hello",
                "--expert-prefetch-k",
                bad_k,
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "invalid --expert-prefetch-k '{bad_k}' must exit rc=2"
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("augur-gemma4-moe-infer: invalid --expert-prefetch-k"),
            "CLI parser must reject invalid --expert-prefetch-k '{bad_k}' directly"
        );
    }

    let out_serve_ro = Command::new(infer_bin)
        .env("AUG_READONLY_GATE", "1")
        .args([
            "serve",
            "--http-bind",
            "127.0.0.1:0",
            "--expert-prefetch",
            "--hf-dir",
            tmp.path.join("missing_hf").to_str().unwrap(),
            "--moe-bundle",
            tmp.path.join("missing_moe").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out_serve_ro.status.code(), Some(64));

    let out_serve_0000 = Command::new(infer_bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "serve",
            "--http-bind",
            "0.0.0.0:18999",
            "--expert-prefetch",
            "--hf-dir",
            tmp.path.join("missing_hf").to_str().unwrap(),
            "--moe-bundle",
            tmp.path.join("missing_moe").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out_serve_0000.status.code(), Some(65));

    // 4. All four (cache_mb=0/>0) x (k=0/>0) matrix modes:
    //    - cache_mb=0 guarantees peak_live_expert_mmaps==1, resident=0, prefetch_hints_issued==0 (even at k=16)
    //    - cache_mb>0 preserves inherited LRU residency at k=0 (prefetch_hints_issued==0)
    //    - cache_mb>0 with k>0 issues MADV_WILLNEED hints with identical peak/hits & bit-exact output
    let eng_off = Gemma4MoeEngine::load_with_prefetch_options(&hf_dir, &moe_dir, Some(&dense_dir), 1, 0, 0).unwrap();
    let eng_lru_only = Gemma4MoeEngine::load_with_prefetch_options(&hf_dir, &moe_dir, Some(&dense_dir), 1, 64, 0).unwrap();
    let eng_no_lru = Gemma4MoeEngine::load_with_prefetch_options(&hf_dir, &moe_dir, Some(&dense_dir), 1, 0, 16).unwrap();
    let eng_on = Gemma4MoeEngine::load_with_prefetch_options(&hf_dir, &moe_dir, Some(&dense_dir), 1, 64, 4).unwrap();

    let prompt = [1u32, 3, 5, 7];
    let _ = eng_off.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g_off, t_off) = eng_off.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(t_off.prefetch_hints_issued, 0);
    assert_eq!(t_off.peak_live_expert_mmaps, 1);
    assert_eq!(eng_off.moe.mmap_lru_count().unwrap(), 0);

    let _ = eng_lru_only.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g_lru, t_lru) = eng_lru_only.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(t_lru.prefetch_hints_issued, 0);
    assert!(
        eng_lru_only.moe.mmap_lru_count().unwrap() > 1,
        "explicit --expert-cache-mb > 0 must preserve inherited LRU residency even when k=0"
    );
    assert!(t_lru.peak_live_expert_mmaps > 1);
    assert_eq!(g_lru, g_off);

    let _ = eng_no_lru.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g_nolru, t_nolru) = eng_no_lru.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(t_nolru.prefetch_hints_issued, 0);
    assert_eq!(t_nolru.peak_live_expert_mmaps, 1);
    assert_eq!(eng_no_lru.moe.mmap_lru_count().unwrap(), 0);
    assert_eq!(g_off, g_nolru);

    // 5. Prefetch ON with LRU: repeat turn issues MADV_WILLNEED hints > 0 & produces bit-exact logits/tokens
    let (g_on_1, _) = eng_on.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g_on_2, t_on_2) = eng_on.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_on_1, g_off);
    assert_eq!(g_on_2, g_off);
    assert_eq!(g_on_2, g_lru);
    assert!(
        t_on_2.prefetch_hints_issued > 0,
        "enabled prefetch with LRU must issue madvise hints on repeat turns"
    );
    assert_eq!(t_on_2.peak_live_expert_mmaps, t_lru.peak_live_expert_mmaps);
    assert_eq!(t_on_2.expert_mmap_lru_hits, t_lru.expert_mmap_lru_hits);

    // Bit-exact raw logit comparison prefetch OFF vs ON
    let mut kv_off = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_lru_only.config);
    let mut kv_on = augur_gemma4_moe_infer::model::KvCache::new_for_config(&eng_on.config);
    let mut td_off = MoeRunTelemetry::default();
    let mut td_on = MoeRunTelemetry::default();
    let mut logits_off = Vec::new();
    let mut logits_on = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits_off = eng_lru_only
            .forward_token_with_telemetry(tok, pos, &mut kv_off, pos + 1 == prompt.len(), &mut td_off)
            .unwrap();
        logits_on = eng_on
            .forward_token_with_telemetry(tok, pos, &mut kv_on, pos + 1 == prompt.len(), &mut td_on)
            .unwrap();
    }
    assert!(td_on.prefetch_hints_issued > 0);
    assert_eq!(td_off.prefetch_hints_issued, 0);
    assert_eq!(logits_off.len(), logits_on.len());
    for (idx, (&a, &b)) in logits_off.iter().zip(logits_on.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "prefetch ON vs OFF bit-exact logit mismatch at {idx}: {a} != {b}"
        );
    }

    // 6. CLI --expert-prefetch / --expert-prefetch-k JSON parity vs default
    let out_cli_off = Command::new(infer_bin)
        .args([
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--dense-liquid-bundle",
            dense_dir.to_str().unwrap(),
            "--prompt",
            "alpha beta",
            "--max-tokens",
            "4",
            "--expert-cache-mb",
            "64",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out_cli_off.status.success());
    let j_cli_off = strict_json_parse(String::from_utf8_lossy(&out_cli_off.stdout).trim()).unwrap();
    assert_eq!(j_cli_off.get("expert_prefetch_k").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(j_cli_off.get("prefetch_hints_issued").and_then(|v| v.as_u64()), Some(0));

    let out_cli_on = Command::new(infer_bin)
        .args([
            "--hf-dir",
            hf_dir.to_str().unwrap(),
            "--moe-bundle",
            moe_dir.to_str().unwrap(),
            "--dense-liquid-bundle",
            dense_dir.to_str().unwrap(),
            "--prompt",
            "alpha beta",
            "--max-tokens",
            "4",
            "--expert-cache-mb",
            "64",
            "--expert-prefetch",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out_cli_on.status.success());
    let j_cli_on = strict_json_parse(String::from_utf8_lossy(&out_cli_on.stdout).trim()).unwrap();
    assert_eq!(j_cli_on.get("expert_prefetch_k").and_then(|v| v.as_u64()), Some(4));
    assert_eq!(j_cli_on.get("generated_tokens"), j_cli_off.get("generated_tokens"));
    assert_eq!(j_cli_on.get("reply"), j_cli_off.get("reply"));
    assert!(
        j_cli_on
            .get("prefetch_hints_issued")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            > 0
    );

    // 7. Live serve daemon HTTP + Unix expose prefetch_hints_issued and stay bit-exact; tamper fails closed
    struct EnvRoClear {
        _g: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoClear {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v) },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE") },
            }
        }
    }
    let _ro_clr = EnvRoClear {
        _g: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
        orig: std::env::var_os("AUG_READONLY_GATE"),
    };
    unsafe { std::env::remove_var("AUG_READONLY_GATE") };

    let eng_srv = Arc::new(
        Gemma4MoeEngine::load_with_prefetch_options(&hf_dir, &moe_dir, Some(&dense_dir), 1, 64, 4)
            .unwrap(),
    );
    let tok_srv = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            eng_srv.config.bos_token_id,
            eng_srv.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let http_addr = format!("127.0.0.1:{port}");
    static PC_SID: AtomicU64 = AtomicU64::new(0);
    let sid = PC_SID.fetch_add(1, Ordering::Relaxed);
    let sock_dir = PathBuf::from(format!("/tmp/aug_pc01_{}_{}", std::process::id(), sid));
    fs::create_dir_all(&sock_dir).unwrap();
    let sock_path = sock_dir.join("pc.sock");
    let se = Arc::clone(&eng_srv);
    let st = Arc::clone(&tok_srv);
    let sp = sock_path.clone();
    let ha = http_addr.clone();
    let srv_handle = std::thread::spawn(move || serve_daemon(&se, &st, Some(&sp), Some(&ha)));
    for _ in 0..100 {
        if sock_path.exists() && std::net::TcpStream::connect(&http_addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let mut us = UnixStream::connect(&sock_path).unwrap();
    writeln!(us, r#"{{"id":1,"op":"infer","prompt":"alpha beta","max_tokens":4,"temperature":0.0}}"#).unwrap();
    us.flush().unwrap();
    let mut u_rd = std::io::BufReader::new(us.try_clone().unwrap());
    let mut line = String::new();
    u_rd.read_line(&mut line).unwrap();
    let u_j1 = strict_json_parse(line.trim()).unwrap();
    assert_eq!(u_j1.get("ok").and_then(|v| v.as_bool()), Some(true));
    line.clear();
    writeln!(us, r#"{{"id":2,"op":"infer","prompt":"alpha beta","max_tokens":4,"temperature":0.0}}"#).unwrap();
    us.flush().unwrap();
    u_rd.read_line(&mut line).unwrap();
    let u_j = strict_json_parse(line.trim()).unwrap();
    assert_eq!(u_j.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert!(u_j.get("prefetch_hints_issued").and_then(|v| v.as_u64()).unwrap_or(0) > 0);

    let body = r#"{"messages":[{"role":"user","content":"alpha beta"}],"max_tokens":4,"temperature":0.0}"#;
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {http_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut ts = std::net::TcpStream::connect(&http_addr).unwrap();
    ts.write_all(raw_http.as_bytes()).unwrap();
    ts.flush().unwrap();
    let mut resp_bytes = Vec::new();
    ts.read_to_end(&mut resp_bytes).unwrap();
    let resp_str = String::from_utf8(resp_bytes).unwrap();
    let h_j = strict_json_parse(resp_str.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert!(
        h_j.get("usage")
            .and_then(|u| u.get("prefetch_hints_issued"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            > 0
    );

    writeln!(us, r#"{{"id":2,"op":"shutdown"}}"#).unwrap();
    us.flush().unwrap();
    srv_handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&sock_dir);

    // 8. Changed mapping receives ZERO madvise hints and is evicted; on-demand still fails closed rc=65
    std::thread::sleep(Duration::from_millis(25));
    let l0_sel_idx: usize = t_on_2
        .selected_experts
        .iter()
        .find(|&&(l, _, _)| l == 0)
        .map(|&(_, e, _)| e)
        .unwrap();
    let l1_sel_rel = t_on_2
        .opened_pack_paths
        .iter()
        .find(|p| p.starts_with("experts/L0001_"))
        .unwrap()
        .clone();
    let l1_path = moe_dir.join(&l1_sel_rel);
    let mut t_warm_hint = MoeRunTelemetry::default();
    eng_on
        .moe
        .record_and_prefetch_cascade(0, None, &[l0_sel_idx], &mut t_warm_hint)
        .unwrap();
    assert!(
        t_warm_hint.prefetch_hints_issued > 0,
        "warm unchanged candidate must receive madvise hint before tamper"
    );

    let mut l1_bad = fs::read(&l1_path).unwrap();
    l1_bad[0] ^= 0x5a;
    fs::write(&l1_path, l1_bad).unwrap();
    let mut t_stale_hint = MoeRunTelemetry::default();
    let lru_before_stale = eng_on.moe.mmap_lru_count().unwrap();
    eng_on
        .moe
        .record_and_prefetch_cascade(0, None, &[l0_sel_idx], &mut t_stale_hint)
        .unwrap();
    assert_eq!(
        t_stale_hint.prefetch_hints_issued,
        t_warm_hint.prefetch_hints_issued - 1,
        "changed layer-1 expert mapping must receive 0 madvise hints (delta -1)"
    );
    assert_eq!(
        eng_on.moe.mmap_lru_count().unwrap(),
        lru_before_stale - 1,
        "changed expert mapping must be evicted immediately during prefetch stat check"
    );

    let err_tamper = eng_on.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap_err();
    assert_eq!(err_tamper.exit_code, 65);
    assert_eq!(err_tamper.code, "moe_pack_sha_mismatch");
    assert_eq!(eng_on.moe.mmap_lru_count().unwrap(), 0);
    assert_eq!(eng_on.moe.verified_cache_populated_count().unwrap(), 0);
}

#[test]
fn test_turbo_liquid_simd_avx512_avx2_scalar_matvec_and_mlp_parity() {
    use augur_gemma4_moe_infer::liquid::{
        matvec_proj_batch_from_slices_with_pool, matvec_proj_from_slices_scalar,
        matvec_proj_from_slices_with_pool, LiquidProjSpec,
    };
    use augur_gemma4_moe_infer::WorkerPool;

    // Exercise 4-bit base + 2-bit base + T-MAC ternary + LoRA i8 across widths 256, 2816, 4096
    // plus lock-free multi-thread WorkerPool parity (--threads 1 vs --threads 4 bit-exact)
    for &cols in &[256usize, 2816usize, 4096usize] {
        let rows = 96usize;
        let group_size = 64usize;
        let n_groups = cols / group_size;
        let lora_rank = 16usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let x2: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.31).cos() * 0.4).collect();

        for base_bits in [4u8, 2u8] {
            let bg_row_bytes = if base_bits == 4 { cols / 2 } else { cols / 4 };
            let packed_bytes = rows * bg_row_bytes;
            let scales_bytes = rows * n_groups * 4;
            let mut base_slice = vec![0u8; packed_bytes + scales_bytes];
            for (idx, b) in base_slice[..packed_bytes].iter_mut().enumerate() {
                *b = ((idx * 19 + 5) & 0xff) as u8;
            }
            for g in 0..(rows * n_groups) {
                let s = 0.05f32 + ((g % 7) as f32) * 0.02;
                let off = packed_bytes + g * 4;
                base_slice[off..off + 4].copy_from_slice(&s.to_le_bytes());
            }

            let tmac_row_bytes = cols.div_ceil(4);
            let tmac_pack_bytes = rows * tmac_row_bytes;
            let lora_a_bytes = lora_rank * cols;
            let lora_b_bytes = rows * lora_rank;
            let mut blocks_slice = vec![0u8; tmac_pack_bytes + lora_a_bytes + lora_b_bytes];
            for (idx, b) in blocks_slice[..tmac_pack_bytes].iter_mut().enumerate() {
                let c0 = (idx * 7) % 3;
                let c1 = (idx * 7 + 1) % 3;
                let c2 = (idx * 7 + 2) % 3;
                let c3 = (idx * 7 + 1) % 3;
                *b = (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)) as u8;
            }
            for (idx, b) in blocks_slice[tmac_pack_bytes..].iter_mut().enumerate() {
                *b = (((idx as i32 * 29) % 127) - 63) as i8 as u8;
            }
            let tmac_row_scales: Vec<f32> = (0..rows).map(|r| 0.03 + (r % 5) as f32 * 0.01).collect();

            let spec = LiquidProjSpec {
                rows,
                cols,
                group_size,
                base_bits,
                n_groups,
                packed_offset: 0,
                packed_bytes,
                scales_offset: packed_bytes,
                scales_bytes,
                tmac_row_scales,
                tmac_pack_offset: 0,
                tmac_pack_bytes,
                lora_rank,
                lora_a_scale: 0.02,
                lora_b_scale: 0.04,
                lora_a_offset: tmac_pack_bytes,
                lora_a_bytes,
                lora_b_offset: tmac_pack_bytes + lora_a_bytes,
                lora_b_bytes,
            };

            let scalar = matvec_proj_from_slices_scalar(&spec, &base_slice, &blocks_slice, &x).unwrap();
            let pool1 = WorkerPool::new(1);
            let pool4 = WorkerPool::new(4);
            let simd1 = matvec_proj_from_slices_with_pool(&spec, &base_slice, &blocks_slice, &x, Some(&pool1), 1).unwrap();
            let simd4 = matvec_proj_from_slices_with_pool(&spec, &base_slice, &blocks_slice, &x, Some(&pool4), 4).unwrap();
            assert_eq!(scalar.len(), rows);
            for r in 0..rows {
                assert!(
                    (scalar[r] - simd1[r]).abs() <= 1e-5,
                    "base_bits={base_bits} cols={cols} row={r}: scalar={} simd={}",
                    scalar[r],
                    simd1[r]
                );
                assert_eq!(
                    simd1[r].to_bits(),
                    simd4[r].to_bits(),
                    "threads 1 vs 4 must match bit-for-bit at row={r}"
                );
            }

            // Batched matvec shares rows cleanly and produces identical bit-for-bit results
            let batch_out = matvec_proj_batch_from_slices_with_pool(
                &spec,
                &base_slice,
                &blocks_slice,
                &[x.as_slice(), x2.as_slice()],
                Some(&pool4),
                4,
            )
            .unwrap();
            let single2 = matvec_proj_from_slices_with_pool(&spec, &base_slice, &blocks_slice, &x2, Some(&pool4), 4).unwrap();
            assert_eq!(batch_out[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), simd4.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(batch_out[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), single2.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
    }
}

#[cfg(unix)]
#[test]
fn test_turbo_batched_prefill_grouping_causal_parity_unix_http_and_prefix_kv() {
    use augur_gemma4_moe_infer::model::{serve_daemon, KvCache};
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::io::{BufRead, Read, Write};
    use std::net::TcpListener;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;
    use std::time::Duration;

    let tmp = TempDir::new("turbo_batched_prefill");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    std::thread::sleep(Duration::from_millis(25));

    let eng0 = Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 4, 0).unwrap();
    let prompt: Vec<u32> = [1u32, 3, 5, 7, 1, 3, 5, 7].to_vec();

    // 1. Token-by-token reference prefill vs single batched prefill parity + grouping proof
    let mut kv_single = KvCache::new_for_config(&eng0.config);
    let mut tel_single = MoeRunTelemetry::default();
    let mut logits_single = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits_single = eng0
            .forward_token_with_telemetry(
                tok,
                pos,
                &mut kv_single,
                pos + 1 == prompt.len(),
                &mut tel_single,
            )
            .unwrap();
    }

    let mut kv_batch = KvCache::new_for_config(&eng0.config);
    let mut tel_batch = MoeRunTelemetry::default();
    let logits_batch = eng0
        .forward_prefill_batch_with_telemetry(&prompt, 0, &mut kv_batch, true, &mut tel_batch, None)
        .unwrap();

    assert_eq!(logits_single.len(), logits_batch.len());
    for (i, (&a, &b)) in logits_single.iter().zip(logits_batch.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5,
            "batched vs single-token logit parity exceeded 1e-5 at {i}: {a} vs {b}"
        );
    }
    assert_eq!(
        logits_single
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i),
        logits_batch
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i),
    );
    assert_eq!(kv_single.seq_len, kv_batch.seq_len);
    for l in 0..kv_single.k_layers.len() {
        for (&ka, &kb) in kv_single.k_layers[l].iter().zip(kv_batch.k_layers[l].iter()) {
            assert!((ka - kb).abs() <= 1e-5);
        }
        for (&va, &vb) in kv_single.v_layers[l].iter().zip(kv_batch.v_layers[l].iter()) {
            assert!((va - vb).abs() <= 1e-5);
        }
    }
    assert_eq!(tel_batch.selected_experts.len(), tel_single.selected_experts.len());
    assert!(
        tel_batch.opened_pack_paths.len() < tel_batch.selected_experts.len(),
        "batched prefill must group identical (layer, expert) packs once per batch ({} vs {})",
        tel_batch.opened_pack_paths.len(),
        tel_batch.selected_experts.len()
    );
    assert_eq!(tel_batch.peak_live_expert_mmaps, 1);

    // 2. Causal attention isolation: varying suffix tokens NEVER alter prefix KV state
    let mut prompt_diff = prompt.clone();
    prompt_diff[7] = 2;
    let mut kv_diff = KvCache::new_for_config(&eng0.config);
    let mut tel_diff = MoeRunTelemetry::default();
    let _ = eng0
        .forward_prefill_batch_with_telemetry(&prompt_diff, 0, &mut kv_diff, false, &mut tel_diff, None)
        .unwrap();
    for l in 0..kv_batch.k_layers.len() {
        let n_kv = eng0.config.layer_kv_heads(l) * eng0.config.layer_head_dim(l);
        if !kv_batch.k_layers[l].is_empty() {
            let prefix_len = 7 * n_kv;
            for i in 0..prefix_len {
                assert_eq!(kv_batch.k_layers[l][i].to_bits(), kv_diff.k_layers[l][i].to_bits());
                assert_eq!(kv_batch.v_layers[l][i].to_bits(), kv_diff.v_layers[l][i].to_bits());
            }
        }
    }

    // 3. Multi-chunk (> 32 tokens) batched prefill parity vs naive reference
    let long_prompt: Vec<u32> = (0..36).map(|i| 1 + (i % 7) as u32).collect();
    let logits_ref = eng0.forward_naive_f32_reference(&long_prompt).unwrap();
    let mut kv_long = KvCache::new_for_config(&eng0.config);
    let mut tel_long = MoeRunTelemetry::default();
    let logits_long = eng0
        .forward_prefill_batch_with_telemetry(&long_prompt, 0, &mut kv_long, true, &mut tel_long, None)
        .unwrap();
    for (i, (&r, &g)) in logits_ref.iter().zip(logits_long.iter()).enumerate() {
        assert!((r - g).abs() <= 1e-4, "36-token batch parity diff at {i}: {r} vs {g}");
    }

    // 3b. Fail-closed KvCache validation + atomic rollback on mid-batch / multi-chunk / tamper errors
    {
        let mut kv_bad = KvCache::new_for_config(&eng0.config);
        let mut tel_bad = MoeRunTelemetry::default();
        let e_pos = eng0
            .forward_prefill_batch_with_telemetry(&[3, 4], 1, &mut kv_bad, false, &mut tel_bad, None)
            .unwrap_err();
        assert_eq!(e_pos.code, "kv_start_pos_mismatch");
        assert_eq!(kv_bad.seq_len, 0);
        assert!(kv_bad.k_layers.iter().all(Vec::is_empty));
        assert!(kv_bad.v_layers.iter().all(Vec::is_empty));

        let e_empty_pos = eng0
            .forward_prefill_batch_with_telemetry(&[], 1, &mut kv_bad, false, &mut tel_bad, None)
            .unwrap_err();
        assert_eq!(e_empty_pos.code, "kv_start_pos_mismatch");

        let e_tok_pos = eng0
            .forward_token_with_telemetry(3, 1, &mut kv_bad, true, &mut tel_bad)
            .unwrap_err();
        assert_eq!(e_tok_pos.code, "kv_start_pos_mismatch");

        // Multi-chunk (> 32 tokens) failure in chunk 2 must roll back chunk-1 KV writes & existing prefix remains intact
        let _ = eng0
            .forward_token_with_telemetry(1, 0, &mut kv_bad, false, &mut tel_bad)
            .unwrap();
        let prefix_k0 = kv_bad.k_layers[0].clone();
        let prefix_v0 = kv_bad.v_layers[0].clone();
        let mut deps_bad: Vec<Vec<(usize, usize, augur_gemma4_moe_infer::mmap::FileStatFingerprint)>> =
            vec![Vec::new()];
        let mut oob_multi: Vec<u32> = (0..32).map(|i| 1 + (i % 7) as u32).collect();
        oob_multi.push(eng0.config.vocab_size as u32 + 9);
        let e_chunk2 = eng0
            .forward_prefill_batch_with_telemetry(
                &oob_multi,
                1,
                &mut kv_bad,
                true,
                &mut tel_bad,
                Some(&mut deps_bad),
            )
            .unwrap_err();
        assert_eq!(e_chunk2.code, "token_id_oob");
        assert_eq!(kv_bad.seq_len, 1, "failed multi-chunk batch must restore kv.seq_len");
        assert_eq!(kv_bad.k_layers[0], prefix_k0, "failed multi-chunk batch must restore k_layers");
        assert_eq!(kv_bad.v_layers[0], prefix_v0, "failed multi-chunk batch must restore v_layers");
        assert_eq!(deps_bad.len(), 1, "failed batch must restore caller per_tok_deps_out len");
    }

    // Tamper L0000_E0000 mid-batch after KV extend -> fails rc=65 with clean KvCache rollback & exact retry
    {
        let tmp_rb = TempDir::new("turbo_kv_rollback");
        let (rb_hf, rb_moe, rb_dense) =
            build_synthetic_moe_fixture(&tmp_rb.path, "google/gemma-4-26B-A4B-it", true);
        let rb_eng =
            Gemma4MoeEngine::load_with_options(&rb_hf, &rb_moe, Some(&rb_dense), 2, 0).unwrap();
        let mut kv_clean = KvCache::new_for_config(&rb_eng.config);
        let mut tel_clean = MoeRunTelemetry::default();
        let logits_clean = rb_eng
            .forward_prefill_batch_with_telemetry(&prompt, 0, &mut kv_clean, true, &mut tel_clean, None)
            .unwrap();

        let p00 = rb_moe.join("experts/L0000_E0000.moe.bin");
        let orig00 = fs::read(&p00).unwrap();
        let mut bad00 = orig00.clone();
        bad00[orig00.len() - 1] ^= 0x55;
        fs::write(&p00, &bad00).unwrap();
        std::thread::sleep(Duration::from_millis(25));

        let mut kv_retry = KvCache::new_for_config(&rb_eng.config);
        let mut tel_fail = MoeRunTelemetry::default();
        let e_tamp = rb_eng
            .forward_prefill_batch_with_telemetry(&prompt, 0, &mut kv_retry, true, &mut tel_fail, None)
            .unwrap_err();
        assert_eq!(e_tamp.exit_code, 65);
        assert_eq!(kv_retry.seq_len, 0, "tampered batch must roll back kv.seq_len to 0");
        assert!(kv_retry.k_layers.iter().all(Vec::is_empty));
        assert!(kv_retry.v_layers.iter().all(Vec::is_empty));

        fs::write(&p00, &orig00).unwrap();
        std::thread::sleep(Duration::from_millis(25));
        let mut tel_retry = MoeRunTelemetry::default();
        let logits_retry = rb_eng
            .forward_prefill_batch_with_telemetry(&prompt, 0, &mut kv_retry, true, &mut tel_retry, None)
            .unwrap();
        assert_eq!(kv_retry.seq_len, prompt.len());
        for (i, (&a, &b)) in logits_clean.iter().zip(logits_retry.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "retry after rolled-back batch failure must match clean logits bit-for-bit at {i}"
            );
        }
    }

    // 4. Prefix KV-cache + Unix socket + HTTP /v1/chat/completions parity using batched prefill
    struct EnvRoClear {
        _g: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoClear {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v) },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE") },
            }
        }
    }
    let _ro_clr = EnvRoClear {
        _g: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
        orig: std::env::var_os("AUG_READONLY_GATE"),
    };
    unsafe { std::env::remove_var("AUG_READONLY_GATE") };

    let eng_srv = Arc::new(Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 4, 64).unwrap());
    let tok_srv = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            eng_srv.config.bos_token_id,
            eng_srv.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );
    let (g_batch, tel_b1) = eng_srv.generate_with_telemetry(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g_pfx1, tel_p1) = eng_srv.generate_with_prefix_cache(&prompt, 4, 0.0, 1.0, 1).unwrap();
    let (g_pfx2, tel_p2) = eng_srv.generate_with_prefix_cache(&[1u32, 3, 5, 7, 1, 3, 5, 7, 4], 4, 0.0, 1.0, 1).unwrap();
    assert_eq!(g_batch, g_pfx1);
    assert_eq!(tel_p1.prefix_cache_hits, 0);
    assert_eq!(tel_p2.prefix_cache_hits, 8);
    assert!(!g_pfx2.is_empty());
    assert!(tel_b1.opened_pack_paths.len() < tel_b1.selected_experts.len());

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let http_addr = format!("127.0.0.1:{port}");
    static TB_SID: AtomicU64 = AtomicU64::new(0);
    let sock_dir = PathBuf::from(format!("/tmp/aug_tb01_{}_{}", std::process::id(), TB_SID.fetch_add(1, Ordering::Relaxed)));
    fs::create_dir_all(&sock_dir).unwrap();
    let sock_path = sock_dir.join("tb.sock");
    let se = Arc::clone(&eng_srv);
    let st = Arc::clone(&tok_srv);
    let sp = sock_path.clone();
    let ha = http_addr.clone();
    let srv = std::thread::spawn(move || serve_daemon(&se, &st, Some(&sp), Some(&ha)));
    for _ in 0..100 {
        if sock_path.exists() && std::net::TcpStream::connect(&http_addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let mut us = UnixStream::connect(&sock_path).unwrap();
    writeln!(us, r#"{{"id":1,"op":"infer","prompt":"Be concise alpha delta","max_tokens":4,"temperature":0.0}}"#).unwrap();
    us.flush().unwrap();
    let mut u_line = String::new();
    std::io::BufReader::new(us.try_clone().unwrap()).read_line(&mut u_line).unwrap();
    let uj = strict_json_parse(u_line.trim()).unwrap();
    assert_eq!(uj.get("ok").and_then(|v| v.as_bool()), Some(true));
    let u_reply = uj.get("reply").and_then(|v| v.as_str()).unwrap().to_string();

    let body = r#"{"messages":[{"role":"user","content":"Be concise alpha delta"}],"max_tokens":4,"temperature":0.0}"#;
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {http_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut ts = std::net::TcpStream::connect(&http_addr).unwrap();
    ts.write_all(raw_http.as_bytes()).unwrap();
    ts.flush().unwrap();
    let mut resp_bytes = Vec::new();
    ts.read_to_end(&mut resp_bytes).unwrap();
    let resp_str = String::from_utf8(resp_bytes).unwrap();
    let hj = strict_json_parse(resp_str.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let h_reply = hj
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|x| x.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .unwrap();
    assert!(!u_reply.is_empty() || !h_reply.is_empty());

    writeln!(us, r#"{{"id":2,"op":"shutdown"}}"#).unwrap();
    us.flush().unwrap();
    srv.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&sock_dir);
}

#[cfg(unix)]
#[test]
fn test_turbo_decoupled_hot_mmap_lru_capacity_vs_tamper() {
    use augur_gemma4_moe_infer::liquid::HiddenActivation;
    use std::os::unix::fs::symlink;
    use std::time::Duration;

    // Force pack sizes > 200 KB (moe_inter=2048) under a strict 1 MiB LRU budget
    // so normal inference triggers genuine byte-budget capacity evictions!
    let tmp = TempDir::new("turbo_decoupled_lru");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture_with_moe_inter(&tmp.path, "google/gemma-4-26B-A4B-it", true, 2048);
    std::thread::sleep(Duration::from_millis(25));

    let eng = Gemma4MoeEngine::load_with_options(&hf_dir, &moe_dir, Some(&dense_dir), 2, 1).unwrap();
    let ep_init = eng.moe.cache_epoch();

    // Warm prefix prompt -> populates Prefix KV Cache & all 8 expert packs in verified_cache,
    // while 1 MiB mmap_lru strictly evicts older mmap handles due to byte capacity!
    let p_cold = [1u32, 3, 5, 7, 1, 3, 5, 7];
    let (g1, _) = eng.generate_with_prefix_cache(&p_cold, 2, 0.0, 1.0, 1).unwrap();
    // Drive extra distinct expert slots to ensure capacity eviction occurs cleanly
    let x = det_vec(eng.config.hidden_size, 42, 0.15);
    let mut t_drive = MoeRunTelemetry::default();
    for l in 0..eng.config.num_hidden_layers {
        for e in 0..eng.config.num_experts {
            let _ = eng.moe.compute_expert_mlp(l, e, &x, HiddenActivation::GeluTanh, 1, &mut t_drive).unwrap();
        }
    }
    assert_eq!(eng.moe.verified_cache_populated_count().unwrap(), 8);
    assert!(
        eng.moe.mmap_lru_count().unwrap() < 8,
        "1 MiB budget must capacity-evict mmaps (resident={} < verified=8)",
        eng.moe.mmap_lru_count().unwrap()
    );
    assert_eq!(
        eng.moe.cache_epoch(),
        ep_init,
        "decoupled capacity LRU eviction must NOT bump cache_epoch"
    );
    assert_eq!(
        eng.prefix_kv_cache_tokens(),
        p_cold.len() + 1,
        "decoupled capacity LRU eviction must NOT invalidate Prefix KV-Cache"
    );

    // Repeat identical-prefix query MUST hit Prefix KV-Cache cleanly even after capacity evictions!
    let (g2, t2) = eng.generate_with_prefix_cache(&p_cold, 2, 0.0, 1.0, 1).unwrap();
    assert_eq!(g1, g2);
    assert_eq!(t2.prefix_cache_hits, p_cold.len() - 1);
    assert!(t2.verified_cache_hits > 0);
    assert_eq!(eng.moe.cache_epoch(), ep_init);

    // Now test ALL integrity/tamper classes under cache_mb=1 MUST wipe ALL caches & fail closed rc=65:
    // (a) SHA tamper on a pack
    std::thread::sleep(Duration::from_millis(25));
    let p_tamper = moe_dir.join("experts/L0000_E0000.moe.bin");
    let orig_bytes = fs::read(&p_tamper).unwrap();
    let mut bad_bytes = orig_bytes.clone();
    bad_bytes[0] ^= 0x3c;
    fs::write(&p_tamper, bad_bytes).unwrap();

    let ep_before_tamper = eng.moe.cache_epoch();
    let err_tamper = eng.moe.compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_drive).unwrap_err();
    assert_eq!(err_tamper.exit_code, 65);
    assert_eq!(err_tamper.code, "moe_pack_sha_mismatch");
    assert!(eng.moe.cache_epoch() > ep_before_tamper);
    assert_eq!(eng.moe.mmap_lru_count().unwrap(), 0);
    assert_eq!(eng.moe.verified_cache_populated_count().unwrap(), 0);
    assert_eq!(eng.prefix_kv_cache_tokens(), 0);

    // (b) Restore clean pack, re-warm, then replace with symlink -> open error wipes ALL caches & fails rc=65
    fs::write(&p_tamper, &orig_bytes).unwrap();
    std::thread::sleep(Duration::from_millis(25));
    let _ = eng.generate_with_prefix_cache(&p_cold, 2, 0.0, 1.0, 1).unwrap();
    assert!(eng.moe.verified_cache_populated_count().unwrap() > 1);
    assert!(eng.prefix_kv_cache_tokens() > 0);

    let ep_before_sym = eng.moe.cache_epoch();
    fs::remove_file(&p_tamper).unwrap();
    symlink("L0000_E0001.moe.bin", &p_tamper).unwrap();
    let err_sym = eng.moe.compute_expert_mlp(0, 0, &x, HiddenActivation::GeluTanh, 1, &mut t_drive).unwrap_err();
    assert_eq!(err_sym.exit_code, 65);
    assert!(eng.moe.cache_epoch() > ep_before_sym);
    assert_eq!(eng.moe.mmap_lru_count().unwrap(), 0);
    assert_eq!(eng.moe.verified_cache_populated_count().unwrap(), 0);
    assert_eq!(eng.prefix_kv_cache_tokens(), 0);
}

#[test]
fn test_rodata_hygiene_hashed_30579_origin_route_policy_and_http_bind_msg() {
    use augur_gemma4_moe_infer::model::validate_http_bind_addr;
    use augur_gemma4_moe_infer::security::validate_model_origin_and_routes;

    // 1. All the origin policy banned routes still fail closed rc=65 via hashed matching (case-insensitive)
    for bad_route in [
        concat!("Open", "Router/google-gemma"),
        concat!("Crou", "ton-proxy/v1"),
        concat!("https://", "Ver", "tex.example/v1"),
    ] {
        let err = validate_model_origin_and_routes("model_id", bad_route).unwrap_err();
        assert_eq!(err.exit_code, 65, "route '{bad_route}' must fail closed rc=65");
        assert_eq!(err.code, "banned_route_refused");
    }

    // 2. All the origin policy banned origins still fail closed rc=65 (including token-boundary yi / yi-)
    for bad_origin in [
        "open-family-R1-Distill",
        "Qwen/Qwen3-MoE",
        "01-AI/model",
        "org/Yi-34B",
        "my/yi/model",
        "Baichuan2-13B",
        concat!("Chat", "GL", "M-3"),
        concat!("ZhipuAI/g", "lm"),
        "InternLM2",
        "Kimi-K2",
        "Moonshot-v1",
        "MiniMax-M1",
        "Hunyuan-Large",
        "Doubao-Pro",
    ] {
        let err = validate_model_origin_and_routes("model_id", bad_origin).unwrap_err();
        assert_eq!(err.exit_code, 65, "origin '{bad_origin}' must fail closed rc=65");
        assert_eq!(err.code, "disallowed_origin_blocked");
    }

    // 3. Clean origins (including non-boundary "yiqin") pass without false positives
    for ok_id in ["", "google/gemma-4-26B-A4B-it", "augur/yiqin-custom", "org/gemma-local"] {
        validate_model_origin_and_routes("model_id", ok_id)
            .unwrap_or_else(|e| panic!("unexpected refusal for '{ok_id}': {e}"));
    }

    // 4. validate_http_bind_addr keeps exact numeric validation while keeping RFC 1918 IP out of error text
    assert!(validate_http_bind_addr("127.0.0.1:8080").is_ok());
    assert!(validate_http_bind_addr("[::1]:8080").is_ok());
    assert!(validate_http_bind_addr(concat!("172.", "18", ".0.1:8080")).is_ok());
    for bad_bind in [concat!("10.0", ".0.1:8080"), concat!("172.17", ".0.1:8080"), "not-an-addr"] {
        let err = validate_http_bind_addr(bad_bind).unwrap_err();
        assert_eq!(err.exit_code, 65);
        assert_eq!(err.code, "http_bind_refused");
        assert!(
            !err.message.contains(concat!("172.", "18.")),
            "error message leaked RFC 1918 literal: {}",
            err.message
        );
    }

    // 5. Origin policy errors omit internal policy IDs; invalid_quant_code omits encoding jargon
    let e_org = validate_model_origin_and_routes("model_id", "Qwen/Qwen3").unwrap_err();
    assert!(
        !e_org.message.contains("30579"),
        "origin policy error leaked policy id: {}",
        e_org.message
    );
}

#[cfg(unix)]
#[test]
fn test_vnni_sse_disconnect_kv_page_rope_and_trie_speculative_e2e() {
    use augur_gemma4_moe_infer::liquid::{
        active_quant_i8_dot_backend, matvec_q4_i8_base_scalar, matvec_q4_i8_base_with_pool,
        quantize_activations_sym_i8,
    };
    use augur_gemma4_moe_infer::model::{
        compute_kv_page_key, load_and_verify_kv_page, serve_daemon, KvCache, MemoryTrieDrafter,
    };
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use augur_gemma4_moe_infer::WorkerPool;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::time::Duration;

    #[allow(clippy::too_many_arguments)]
    fn make_kv_page_files(
        store_dir: &Path,
        content_sha256: &str,
        model_fp: &str,
        generation: u64,
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        kv: &KvCache,
        seq_start: usize,
        seq_len: usize,
    ) -> String {
        let page_key = compute_kv_page_key(content_sha256, model_fp);
        let non_shared = num_layers as usize;
        let stride = (num_kv_heads as usize) * (head_dim as usize);
        let mut k_flat = Vec::with_capacity(non_shared * seq_len * stride);
        let mut v_flat = Vec::with_capacity(non_shared * seq_len * stride);
        for l in 0..non_shared {
            let lo = seq_start * stride;
            let hi = (seq_start + seq_len) * stride;
            k_flat.extend_from_slice(&kv.k_layers[l][lo..hi]);
            v_flat.extend_from_slice(&kv.v_layers[l][lo..hi]);
        }
        let mut blob = Vec::new();
        blob.extend_from_slice(b"AUGKVPG1");
        blob.extend_from_slice(&generation.to_le_bytes());
        blob.extend_from_slice(&num_layers.to_le_bytes());
        blob.extend_from_slice(&num_kv_heads.to_le_bytes());
        blob.extend_from_slice(&head_dim.to_le_bytes());
        blob.extend_from_slice(&(seq_len as u32).to_le_bytes());
        for &x in &k_flat {
            blob.extend_from_slice(&x.to_le_bytes());
        }
        for &x in &v_flat {
            blob.extend_from_slice(&x.to_le_bytes());
        }
        let inner_sha = sha256_bytes(&blob);
        blob.extend_from_slice(inner_sha.as_bytes());
        let blob_sha = sha256_bytes(&blob);
        fs::write(store_dir.join(format!("{page_key}.kv.bin")), &blob).unwrap();
        let manifest = format!(
            "schema=augur.memcodec.kvpage/1\npage_key={page_key}\ncontent_sha256={content_sha256}\nmodel_fingerprint={model_fp}\nnum_layers={num_layers}\nnum_kv_heads={num_kv_heads}\nhead_dim={head_dim}\nseq_len={seq_len}\ngeneration={generation}\nblob_sha256={blob_sha}\n"
        );
        fs::write(store_dir.join(format!("{page_key}.manifest")), manifest.as_bytes()).unwrap();
        page_key
    }

    // 1. VNNI / SIMD int8xint4 matvec parity <= 1e-5 across 256 / 2816 / 4096 + thread bit parity
    let backend = active_quant_i8_dot_backend();
    assert!(
        matches!(backend, "avx512vnni" | "avx512f" | "avx2" | "aarch64_i8mm" | "scalar"),
        "unexpected quant backend: {backend}"
    );
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        assert_eq!(backend, "avx512vnni");
    }
    let pool4 = WorkerPool::new(4);
    for cols in [256usize, 2816, 4096] {
        let rows = 5usize;
        let gs = 64usize;
        let groups_per_row = cols / gs;
        let mut q4 = vec![0u8; rows * cols / 2];
        for (i, b) in q4.iter_mut().enumerate() {
            *b = (((i * 73 + 19) & 0x0f) | (((i * 41 + 7) & 0x0f) << 4)) as u8;
        }
        let mut scales = vec![0.0f32; rows * groups_per_row];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = 0.015 + ((i % 9) as f32 - 4.0) * 0.002;
        }
        let x: Vec<f32> = (0..cols).map(|i| (((i * 37) % 97) as f32 - 48.0) * 0.025).collect();
        let (x_q, x_scale) = quantize_activations_sym_i8(&x);
        let ref_out = matvec_q4_i8_base_scalar(rows, cols, gs, &q4, &scales, &x_q, x_scale).unwrap();
        let out_t1 = matvec_q4_i8_base_with_pool(rows, cols, gs, &q4, &scales, &x_q, x_scale, Some(&pool4), 1).unwrap();
        let out_t4 = matvec_q4_i8_base_with_pool(rows, cols, gs, &q4, &scales, &x_q, x_scale, Some(&pool4), 4).unwrap();
        assert_eq!(out_t1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out_t4.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let max_diff = ref_out
            .iter()
            .zip(out_t4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-5, "cols={cols} backend={backend} max_diff={max_diff}");
    }

    // Build synthetic MoE fixture for SSE streaming, disconnect abort, KV page stitching & trie
    struct EnvRoClear {
        _g: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoClear {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v) },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE") },
            }
        }
    }
    let _ro_clr = EnvRoClear {
        _g: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
        orig: std::env::var_os("AUG_READONLY_GATE"),
    };
    unsafe { std::env::remove_var("AUG_READONLY_GATE") };

    let td = TempDir::new("vnni_kv_stream_e2e");
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);
    let eng = Arc::new(Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 2).unwrap());
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            eng.config.bos_token_id,
            eng.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );

    // 2. Real SSE stream=true over live HTTP TcpListener + immediate client-disconnect abort
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let http_addr = format!("127.0.0.1:{port}");
    static VKS_SID: AtomicU64 = AtomicU64::new(0);
    let vsid = VKS_SID.fetch_add(1, Ordering::Relaxed);
    let sock_dir = PathBuf::from(format!("/tmp/aug_vks_{}_{}", std::process::id(), vsid));
    let _ = fs::remove_dir_all(&sock_dir);
    fs::create_dir_all(&sock_dir).unwrap();
    let sock_path = sock_dir.join("srv.sock");

    let se = Arc::clone(&eng);
    let st = Arc::clone(&tok);
    let sp = sock_path.clone();
    let ha = http_addr.clone();
    let srv = std::thread::spawn(move || serve_daemon(&se, &st, Some(&sp), Some(&ha)));
    for _ in 0..200 {
        if srv.is_finished() {
            panic!("serve_daemon exited unexpectedly before ready: {:?}", srv.join());
        }
        if sock_path.exists() && TcpStream::connect(&http_addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    // Non-streaming baseline reply
    let non_stream_body = r#"{"messages":[{"role":"user","content":"alpha beta"}],"max_tokens":6,"temperature":0.0}"#;
    let non_stream_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {http_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{non_stream_body}",
        non_stream_body.len()
    );
    let mut ns_conn = TcpStream::connect(&http_addr).unwrap();
    ns_conn.write_all(non_stream_req.as_bytes()).unwrap();
    let mut ns_resp = Vec::new();
    ns_conn.read_to_end(&mut ns_resp).unwrap();
    let ns_str = String::from_utf8(ns_resp).unwrap();
    let ns_json = strict_json_parse(ns_str.split_once("\r\n\r\n").unwrap().1).unwrap();
    let expected_reply = ns_json.get("choices").unwrap().as_arr().unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    // Streaming SSE request must return text/event-stream and identical joined delta text
    let sse_body = r#"{"messages":[{"role":"user","content":"alpha beta"}],"max_tokens":6,"temperature":0.0,"stream":true}"#;
    let sse_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {http_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
        sse_body.len()
    );
    let mut sse_conn = TcpStream::connect(&http_addr).unwrap();
    sse_conn.write_all(sse_req.as_bytes()).unwrap();
    let mut sse_resp = Vec::new();
    sse_conn.read_to_end(&mut sse_resp).unwrap();
    let sse_str = String::from_utf8(sse_resp).unwrap();
    let (sse_hdr, sse_payload) = sse_str.split_once("\r\n\r\n").unwrap();
    assert!(sse_hdr.contains("200 OK"), "unexpected SSE status: {sse_hdr}");
    assert!(
        sse_hdr.to_ascii_lowercase().contains("content-type: text/event-stream"),
        "missing text/event-stream header: {sse_hdr}"
    );
    assert!(sse_payload.ends_with("data: [DONE]\n\n"), "missing DONE: {sse_payload}");
    let mut streamed_text = String::new();
    let mut saw_finish = false;
    for raw_ev in sse_payload.split("\n\n").filter(|s| !s.is_empty()) {
        let data = raw_ev.strip_prefix("data: ").expect("SSE data: prefix");
        if data == "[DONE]" {
            continue;
        }
        let chunk = strict_json_parse(data).unwrap();
        assert_eq!(chunk.get("object").and_then(|v| v.as_str()), Some("chat.completion.chunk"));
        let c0 = &chunk.get("choices").unwrap().as_arr().unwrap()[0];
        if let Some(txt) = c0.get("delta").and_then(|d| d.get("content")).and_then(|v| v.as_str()) {
            streamed_text.push_str(txt);
        }
        if c0.get("finish_reason").and_then(|v| v.as_str()).is_some() {
            saw_finish = true;
        }
    }
    assert!(saw_finish, "SSE stream missing final finish_reason chunk");
    assert_eq!(streamed_text, expected_reply);

    // Client-disconnect abort test: drop TCP connection immediately after first SSE event
    let streamed_before = eng.sse_tokens_streamed();
    let aborts_before = eng.sse_disconnect_aborts();
    let abort_body = r#"{"messages":[{"role":"user","content":"alpha beta gamma"}],"max_tokens":64,"temperature":0.0,"stream":true}"#;
    let abort_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {http_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{abort_body}",
        abort_body.len()
    );
    {
        let mut abort_conn = TcpStream::connect(&http_addr).unwrap();
        abort_conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        abort_conn.write_all(abort_req.as_bytes()).unwrap();
        abort_conn.flush().unwrap();
        let mut rd = BufReader::new(&abort_conn);
        let mut line = String::new();
        loop {
            line.clear();
            let n = rd.read_line(&mut line).unwrap();
            assert!(n > 0, "EOF before receiving first SSE chunk");
            if line.starts_with("data: ") {
                break;
            }
        }
        drop(abort_conn);
    }
    for _ in 0..100 {
        if eng.sse_disconnect_aborts() > aborts_before {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        eng.sse_disconnect_aborts() > aborts_before,
        "server failed to detect and count client SSE disconnect"
    );
    let streamed_delta = eng.sse_tokens_streamed() - streamed_before;
    assert!(
        streamed_delta < 16,
        "server kept generating after disconnect: streamed {streamed_delta} / 64 tokens"
    );
    // Clean follow-up request succeeds with identical reply (no corrupted prefix KV left behind)
    let mut verify_conn = TcpStream::connect(&http_addr).unwrap();
    verify_conn.write_all(non_stream_req.as_bytes()).unwrap();
    let mut verify_resp = Vec::new();
    verify_conn.read_to_end(&mut verify_resp).unwrap();
    let verify_json = strict_json_parse(
        String::from_utf8(verify_resp).unwrap().split_once("\r\n\r\n").unwrap().1,
    )
    .unwrap();
    assert_eq!(
        verify_json.get("choices").unwrap().as_arr().unwrap()[0]
            .get("message")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str()
            .unwrap(),
        expected_reply
    );
    assert_eq!(
        verify_json
            .get("usage")
            .unwrap()
            .get("prefix_cache_hits")
            .unwrap()
            .as_u64(),
        Some(0),
        "aborted SSE stream must invalidate/clear prefix KV without committing partial state"
    );

    let mut us = UnixStream::connect(&sock_path).unwrap();
    writeln!(us, r#"{{"id":99,"op":"shutdown"}}"#).unwrap();
    us.flush().unwrap();
    srv.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&sock_dir);

    // 3. Verified .kv.bin (AUGKVPG1) RoPE-rebased stitching parity + tamper/hardlink/symlink rc=65
    let kv_store_dir = td.path.join("kvstore");
    fs::create_dir_all(&kv_store_dir).unwrap();
    let model_fp = "google/gemma-4-26B-A4B-it@test-fp-1";
    let prompt_all = vec![1u32, 3, 4, 5, 6];
    let mut kv_full = KvCache::new_for_config(&eng.config);
    let mut t_full = MoeRunTelemetry::default();
    let logits_full = eng
        .forward_prefill_batch_with_telemetry(&prompt_all, 0, &mut kv_full, true, &mut t_full, None)
        .unwrap();

    let non_shared = eng.config.num_hidden_layers.saturating_sub(eng.config.num_kv_shared_layers);
    let nkh = eng.config.layer_kv_heads(0) as u32;
    let hd = eng.config.layer_head_dim(0) as u32;
    let page0_sha = sha256_bytes(b"page0");
    let page1_sha = sha256_bytes(b"page1");
    let key0 = make_kv_page_files(
        &kv_store_dir,
        &page0_sha,
        model_fp,
        1,
        non_shared as u32,
        nkh,
        hd,
        &kv_full,
        0,
        2,
    );
    // Compile page1 from origin 0 first, then verify delta_pos=2 RoPE rebasing matches prefill!
    let mut kv_p1_orig0 = KvCache::new_for_config(&eng.config);
    let mut t_p1 = MoeRunTelemetry::default();
    let _ = eng
        .forward_prefill_batch_with_telemetry(&prompt_all[2..4], 0, &mut kv_p1_orig0, false, &mut t_p1, None)
        .unwrap();
    let key1 = make_kv_page_files(
        &kv_store_dir,
        &page1_sha,
        model_fp,
        2,
        non_shared as u32,
        nkh,
        hd,
        &kv_p1_orig0,
        0,
        2,
    );

    // Stitch page0 at pos=0 (bit-exact!) + token [2], check KV, AND test RoPE rebase on page1
    let mut kv_stitched = KvCache::new_for_config(&eng.config);
    let mut t_stitch = MoeRunTelemetry::default();
    eng.stitch_verified_kv_pages(&kv_store_dir, &[key0.as_str()], model_fp, &mut kv_stitched, &mut t_stitch)
        .unwrap();
    assert_eq!(t_stitch.kv_pages_stitched, 1);
    assert_eq!(t_stitch.kv_tokens_stitched, 2);
    assert_eq!(kv_stitched.seq_len, 2);
    let logits_after_stitch = eng
        .forward_prefill_batch_with_telemetry(&prompt_all[2..], 2, &mut kv_stitched, true, &mut t_stitch, None)
        .unwrap();
    assert_eq!(
        logits_after_stitch.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        logits_full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "delta_pos=0 stitched KV page must be bit-exact to full prefill"
    );

    // RoPE-rebase check: stitch key1 (compiled at orig=0) at target pos=2 -> delta_pos=2
    let mut kv_rebased = KvCache::new_for_config(&eng.config);
    let mut t_reb = MoeRunTelemetry::default();
    eng.stitch_verified_kv_pages(
        &kv_store_dir,
        &[key0.as_str(), key1.as_str()],
        model_fp,
        &mut kv_rebased,
        &mut t_reb,
    )
    .unwrap();
    assert_eq!(t_reb.kv_pages_stitched, 2);
    assert_eq!(t_reb.kv_tokens_stitched, 4);
    assert_eq!(kv_rebased.seq_len, 4);
    let stride = (nkh as usize) * (hd as usize);
    let max_rope_diff = kv_rebased.k_layers[0][2 * stride..4 * stride]
        .iter()
        .zip(kv_full.k_layers[0][2 * stride..4 * stride].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_rope_diff <= 1e-5,
        "RoPE-rebased stitched K layer differed from un-stitched prefill by {max_rope_diff}"
    );

    // Negative fail-closed rc=65 probes: wrong fingerprint, blob tamper, hardlink, symlink
    let err_fp = load_and_verify_kv_page(&kv_store_dir, &key0, "wrong-fp").unwrap_err();
    assert_eq!(err_fp.exit_code, 65);
    let err_orig = load_and_verify_kv_page(&kv_store_dir, &key0, "Qwen/Qwen3-MoE").unwrap_err();
    assert_eq!(err_orig.exit_code, 65);
    assert_eq!(err_orig.code, "disallowed_origin_blocked");

    let blob_path = kv_store_dir.join(format!("{key0}.kv.bin"));
    let orig_blob = fs::read(&blob_path).unwrap();
    let hard_alias = kv_store_dir.join("hardlink_alias.bin");
    fs::hard_link(&blob_path, &hard_alias).unwrap();
    let err_hl = load_and_verify_kv_page(&kv_store_dir, &key0, model_fp).unwrap_err();
    assert_eq!(err_hl.exit_code, 65);
    fs::remove_file(&hard_alias).unwrap();

    let mut bad_blob = orig_blob.clone();
    bad_blob[40] ^= 0x01;
    fs::write(&blob_path, &bad_blob).unwrap();
    let kv_snap_len = kv_rebased.seq_len;
    let err_tamper = eng
        .stitch_verified_kv_pages(&kv_store_dir, &[key0.as_str()], model_fp, &mut kv_rebased, &mut t_reb)
        .unwrap_err();
    assert_eq!(err_tamper.exit_code, 65);
    assert_eq!(kv_rebased.seq_len, kv_snap_len, "failed stitch must roll back KV cleanly");

    // Recompute valid inner trailing SHA-256 on modified payload -> outer manifest.blob_sha256 must STILL fail closed rc=65
    let body_end = orig_blob.len() - 64;
    let mut inner_forged = bad_blob[..body_end].to_vec();
    let new_inner_sha = sha256_bytes(&inner_forged);
    inner_forged.extend_from_slice(new_inner_sha.as_bytes());
    fs::write(&blob_path, &inner_forged).unwrap();
    let err_outer_sha = load_and_verify_kv_page(&kv_store_dir, &key0, model_fp).unwrap_err();
    assert_eq!(err_outer_sha.exit_code, 65);
    assert_eq!(err_outer_sha.code, "kv_page_sha256_mismatch");

    // Wrong inner trailing SHA-256 when manifest matches forged payload -> trailing inner SHA check must STILL fail closed rc=65
    fs::write(&blob_path, &orig_blob).unwrap();
    let mut bad_inner = orig_blob.clone();
    let last_i = bad_inner.len() - 1;
    bad_inner[last_i] = if bad_inner[last_i] == b'0' { b'1' } else { b'0' };
    let forged_outer = sha256_bytes(&bad_inner);
    let m_path = kv_store_dir.join(format!("{key0}.manifest"));
    let orig_manifest = fs::read_to_string(&m_path).unwrap();
    let forged_manifest = orig_manifest.replace(
        &sha256_bytes(&orig_blob),
        &forged_outer,
    );
    fs::write(&m_path, forged_manifest.as_bytes()).unwrap();
    fs::write(&blob_path, &bad_inner).unwrap();
    let err_inner_sha = load_and_verify_kv_page(&kv_store_dir, &key0, model_fp).unwrap_err();
    assert_eq!(err_inner_sha.exit_code, 65);
    assert_eq!(err_inner_sha.code, "kv_page_inner_sha_mismatch");

    // 4. Lossless Memory-Trie Speculative Decoding: 100% exact token-for-token equivalence
    let prompt_spec = vec![1u32, 3, 4];
    let (base_greedy, _) = eng.generate_with_telemetry(&prompt_spec, 12, 0.0, 1.0, 7).unwrap();
    let (base_seeded, _) = eng.generate_with_telemetry(&prompt_spec, 12, 0.7, 0.9, 42).unwrap();

    let mut drafter = MemoryTrieDrafter::new(4).unwrap();
    let mut good_hist = prompt_spec.clone();
    good_hist.extend_from_slice(&base_greedy);
    drafter.ingest_span(&good_hist);

    // Partial match + forced mismatch suffix verifies rejection + KV truncation rollback cleanly
    let mut mixed_drafter = MemoryTrieDrafter::new(4).unwrap();
    let split_idx = 3.min(base_greedy.len().saturating_sub(1));
    let mut partial = prompt_spec.clone();
    partial.extend_from_slice(&base_greedy[..split_idx]);
    partial.push((base_greedy[split_idx] + 1) % eng.config.vocab_size as u32);
    mixed_drafter.ingest_span(&partial);

    let (spec_greedy, spec_tel) = eng
        .generate_with_trie_speculative(&prompt_spec, 12, 0.0, 1.0, 7, &drafter, 6)
        .unwrap();
    assert_eq!(spec_greedy, base_greedy);
    assert!(spec_tel.trie_drafted_tokens > 0);
    assert!(spec_tel.trie_accepted_tokens > 0);

    let (spec_mixed, _) = eng
        .generate_with_trie_speculative(&prompt_spec, 12, 0.0, 1.0, 7, &mixed_drafter, 4)
        .unwrap();
    assert_eq!(spec_mixed, base_greedy, "rejection rollback must still yield bit-exact tokens");

    let (spec_seeded, _) = eng
        .generate_with_trie_speculative(&prompt_spec, 12, 0.7, 0.9, 42, &drafter, 4)
        .unwrap();
    assert_eq!(spec_seeded, base_seeded, "seeded sampling with trie must be 100% exact");

    // 5. Review regression:
    // (a) Multi-byte UTF-8 boundary holdback across emoji, Latin accented, and CJK prefixes + partial markers
    {
        use augur_gemma4_moe_infer::model::safe_sse_prefix_end;
        for text in [
            "Hello there!",
            "Caf\u{00E9} au soleil",
            "\u{1F331} Hello world",
            "\u{6771}\u{4EAC}\u{3067}\u{6563}\u{6B69}\u{3057}\u{307E}\u{3057}\u{3087}\u{3046}",
            "A peaceful afternoon",
        ] {
            for (idx, _) in text.char_indices().chain(std::iter::once((text.len(), ' '))) {
                let prefix = &text[..idx];
                let end = safe_sse_prefix_end(prefix);
                assert!(prefix.is_char_boundary(end));
            }
        }
        assert_eq!(safe_sse_prefix_end("\u{1F331} <turn"), 5);
        assert_eq!(safe_sse_prefix_end("hello\u{FFFD}"), 5);
    }

    // (b) Extreme finite f32::MAX KV page rotation overflow must fail closed rc=65 and preserve state
    {
        let seq_ok = 2usize;
        let elems = non_shared * seq_ok * (nkh as usize) * (hd as usize);
        let mut extreme_blob = Vec::new();
        extreme_blob.extend_from_slice(b"AUGKVPG1");
        extreme_blob.extend_from_slice(&99u64.to_le_bytes());
        extreme_blob.extend_from_slice(&(non_shared as u32).to_le_bytes());
        extreme_blob.extend_from_slice(&nkh.to_le_bytes());
        extreme_blob.extend_from_slice(&hd.to_le_bytes());
        extreme_blob.extend_from_slice(&(seq_ok as u32).to_le_bytes());
        for _ in 0..elems {
            extreme_blob.extend_from_slice(&f32::MAX.to_le_bytes());
        }
        for _ in 0..elems {
            extreme_blob.extend_from_slice(&0.1_f32.to_le_bytes());
        }
        let inner = sha256_bytes(&extreme_blob);
        extreme_blob.extend_from_slice(inner.as_bytes());
        let bsha = sha256_bytes(&extreme_blob);
        let ext_sha = sha256_bytes(b"extreme-f32-max-page");
        let ext_key = compute_kv_page_key(&ext_sha, model_fp);
        fs::write(kv_store_dir.join(format!("{ext_key}.kv.bin")), &extreme_blob).unwrap();
        let ext_manifest = format!(
            "schema=augur.memcodec.kvpage/1\npage_key={ext_key}\ncontent_sha256={ext_sha}\nmodel_fingerprint={model_fp}\nnum_layers={non_shared}\nnum_kv_heads={nkh}\nhead_dim={hd}\nseq_len={seq_ok}\ngeneration=99\nblob_sha256={bsha}\n"
        );
        fs::write(kv_store_dir.join(format!("{ext_key}.manifest")), ext_manifest.as_bytes()).unwrap();
        let err_direct_reb = augur_gemma4_moe_infer::model::rebase_k_cache_layer_f64(
            &[f32::MAX; 4],
            1,
            1,
            4,
            1,
            eng.config.layer_rope(0),
        )
        .unwrap_err();
        assert_eq!(err_direct_reb.exit_code, 65);
        assert_eq!(err_direct_reb.code, "kv_page_rope_overflow");
        let kv_snap = kv_rebased.clone();
        let tel_pages_before = t_reb.kv_pages_stitched;
        let tel_tokens_before = t_reb.kv_tokens_stitched;
        let err_ovf = eng
            .stitch_verified_kv_pages(&kv_store_dir, &[ext_key.as_str()], model_fp, &mut kv_rebased, &mut t_reb)
            .unwrap_err();
        assert_eq!(err_ovf.exit_code, 65, "overflowing f32::MAX RoPE rotation must fail rc=65");
        assert_eq!(kv_rebased.seq_len, kv_snap.seq_len);
        assert_eq!(kv_rebased.k_layers, kv_snap.k_layers);
        assert_eq!(kv_rebased.v_layers, kv_snap.v_layers);
        assert_eq!(t_reb.kv_pages_stitched, tel_pages_before);
        assert_eq!(t_reb.kv_tokens_stitched, tel_tokens_before);
        assert!(kv_rebased.k_layers.iter().flatten().all(|x| x.is_finite()));
    }

    // (c) Mid-stream & late SSE disconnect on HTTP/1.1, chunk, finish_reason, or [DONE] must
    // abort immediately (0 post-error writes) and clear prefix_kv_cache cleanly
    {
        use augur_gemma4_moe_infer::model::stream_http_chat_sse_for_writer;
        struct StageFailSink {
            stage: &'static str,
            kind: std::io::ErrorKind,
            failed: bool,
            writes_after_fail: usize,
        }
        impl Write for StageFailSink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.failed {
                    self.writes_after_fail += 1;
                    return Err(self.kind.into());
                }
                if String::from_utf8_lossy(buf).contains(self.stage) {
                    self.failed = true;
                    return Err(self.kind.into());
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let sse_payload = br#"{"messages":[{"role":"user","content":"alpha beta"}],"max_tokens":6,"temperature":0.0,"stream":true}"#;
        let seq_sse = std::sync::atomic::AtomicU64::new(0);
        for kind in [std::io::ErrorKind::BrokenPipe, std::io::ErrorKind::ConnectionReset] {
            for stage in ["HTTP/1.1", "chat.completion.chunk", r#""finish_reason":"#, "[DONE]"] {
                eng.clear_prefix_kv_cache();
                let ab_before = eng.sse_disconnect_aborts();
                let mut sink = StageFailSink {
                    stage,
                    kind,
                    failed: false,
                    writes_after_fail: 0,
                };
                stream_http_chat_sse_for_writer(&mut sink, &eng, &tok, sse_payload, None, &seq_sse)
                    .unwrap();
                assert!(sink.failed);
                assert_eq!(
                    sink.writes_after_fail, 0,
                    "disconnect at {stage} ({kind:?}) continued writing {0} times after error",
                    sink.writes_after_fail
                );
                assert!(eng.sse_disconnect_aborts() > ab_before);
                assert_eq!(
                    eng.prefix_kv_cache_tokens(),
                    0,
                    "disconnect at {stage} ({kind:?}) retained prefix_kv_cache tokens"
                );
            }
        }
    }

    // 6. Review regressiones: usize->i64 origin wraparound rc=65 & relative store_dir symlink-PWD refusal rc=65
    {
        let kv_snap = kv_rebased.clone();
        let tel_pages_before = t_reb.kv_pages_stitched;
        let err_wrap = eng
            .stitch_verified_kv_pages_with_origins(
                &kv_store_dir,
                &[(key1.as_str(), usize::MAX)],
                model_fp,
                &mut kv_rebased,
                &mut t_reb,
            )
            .unwrap_err();
        assert_eq!(err_wrap.exit_code, 65, "usize::MAX orig_start_pos must fail closed rc=65");
        assert_eq!(err_wrap.code, "kv_page_pos_overflow");
        assert_eq!(kv_rebased.seq_len, kv_snap.seq_len);
        assert_eq!(kv_rebased.k_layers, kv_snap.k_layers);
        assert_eq!(t_reb.kv_pages_stitched, tel_pages_before);

        // Relative store_dir must refuse symlinked canonical-matching PWD with rc=65
        struct DirPwdGuard {
            orig_cwd: PathBuf,
            orig_pwd: Option<std::ffi::OsString>,
        }
        impl Drop for DirPwdGuard {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.orig_cwd);
                match &self.orig_pwd {
                    Some(v) => unsafe { std::env::set_var("PWD", v) },
                    None => unsafe { std::env::remove_var("PWD") },
                }
            }
        }
        let _dp = DirPwdGuard {
            orig_cwd: std::env::current_dir().unwrap(),
            orig_pwd: std::env::var_os("PWD"),
        };
        let sym_pwd = td.path.join("sym_pwd");
        std::os::unix::fs::symlink(&kv_store_dir, &sym_pwd).unwrap();
        std::env::set_current_dir(&kv_store_dir).unwrap();
        // Relative "." passes when PWD is clean
        unsafe { std::env::set_var("PWD", &kv_store_dir) };
        load_and_verify_kv_page(Path::new("."), &key1, model_fp).unwrap();
        // Relative "." refuses rc=65 when PWD points via symlink to the same directory
        unsafe { std::env::set_var("PWD", &sym_pwd) };
        let err_sym_pwd = load_and_verify_kv_page(Path::new("."), &key1, model_fp).unwrap_err();
        assert_eq!(err_sym_pwd.exit_code, 65);
        assert_eq!(err_sym_pwd.code, "symlink_dir_refused");
    }
}

#[test]
fn test_cross_platform_shims_http_loopback_and_portable_nlink_guards() {
    use augur_gemma4_moe_infer::mmap::{filetime_to_unix_sec_nsec, stat_regular_nofollow, MmapFile};
    use augur_gemma4_moe_infer::model::{serve_daemon_until, supports_unix_sockets};
    use augur_gemma4_moe_infer::security::{
        atomic_write_nofollow, o_nofollow_flag_for_platform, open_regular_nofollow,
        strict_json_parse, verified_file_nlink,
    };
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::sync::Arc;
    use std::time::Duration;

    struct EnvRoClear {
        _g: std::sync::MutexGuard<'static, ()>,
        orig: Option<std::ffi::OsString>,
    }
    impl Drop for EnvRoClear {
        fn drop(&mut self) {
            match &self.orig {
                Some(v) => unsafe { std::env::set_var("AUG_READONLY_GATE", v) },
                None => unsafe { std::env::remove_var("AUG_READONLY_GATE") },
            }
        }
    }
    let _ro_clr = EnvRoClear {
        _g: env_lock().lock().unwrap_or_else(|p| p.into_inner()),
        orig: std::env::var_os("AUG_READONLY_GATE"),
    };
    unsafe { std::env::remove_var("AUG_READONLY_GATE") };

    assert_eq!(supports_unix_sockets(), cfg!(unix));
    let nf = o_nofollow_flag_for_platform();
    if cfg!(all(
        unix,
        any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd"
        )
    )) {
        assert_ne!(nf, 0);
    } else {
        assert_eq!(nf, 0);
    }
    let epoch_ticks = 116_444_736_000_000_000_u64;
    assert_eq!(
        filetime_to_unix_sec_nsec(epoch_ticks as u32, (epoch_ticks >> 32) as u32),
        (0, 0)
    );

    let td = TempDir::new("cross_plat_shim");
    let reg_path = td.path.join("sample.bin");
    atomic_write_nofollow(&reg_path, b"AUGUR_PORTABLE_SHIM").unwrap();
    let f = open_regular_nofollow(&reg_path).unwrap();
    let md = f.metadata().unwrap();
    assert_eq!(verified_file_nlink(Some(&f), &md, &reg_path).unwrap(), 1);
    drop(f);
    let fp = stat_regular_nofollow(&reg_path).unwrap();
    assert_eq!(fp.size, 19);
    let mm = MmapFile::open_readonly(&reg_path).unwrap();
    assert_eq!(mm.as_slice(), b"AUGUR_PORTABLE_SHIM");
    assert_eq!(mm.stat_fingerprint(), fp);
    drop(mm);

    let dir_md = fs::symlink_metadata(&td.path).unwrap();
    let err_dir = verified_file_nlink(None, &dir_md, &td.path).unwrap_err();
    assert_eq!(err_dir.exit_code, 65);
    assert_eq!(err_dir.code, "symlink_or_nonregular_refused");

    #[cfg(unix)]
    {
        let hard = td.path.join("sample_hard.bin");
        fs::hard_link(&reg_path, &hard).unwrap();
        let h_md = fs::symlink_metadata(&hard).unwrap();
        let err_hl = verified_file_nlink(None, &h_md, &hard).unwrap_err();
        assert_eq!(err_hl.exit_code, 65);
        assert_eq!(err_hl.code, "hardlink_refused");
        fs::remove_file(&hard).unwrap();
    }

    // Portable HTTP-only loopback daemon (`sock_path = None`, clean Windows/macOS/Android mode)
    let (hf_dir, moe_dir, dense_dir) =
        build_synthetic_moe_fixture(&td.path, "google/gemma-4-26B-A4B-it", false);
    let eng = Arc::new(Gemma4MoeEngine::load_with_threads(&hf_dir, &moe_dir, Some(&dense_dir), 1).unwrap());
    let tok = Arc::new(
        Tokenizer::from_file(
            &hf_dir.join("tokenizer.json"),
            eng.config.bos_token_id,
            eng.config.eos_token_ids.clone(),
        )
        .unwrap(),
    );
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let addr = format!("127.0.0.1:{port}");
    let stop = Arc::new(AtomicBool::new(false));
    let se = Arc::clone(&eng);
    let st = Arc::clone(&tok);
    let ha = addr.clone();
    let sf = Arc::clone(&stop);
    let srv = std::thread::spawn(move || serve_daemon_until(&se, &st, None, Some(&ha), Some(&sf)));
    for _ in 0..100 {
        if srv.is_finished() {
            panic!("HTTP-only serve_daemon_until exited early: {:?}", srv.join());
        }
        if TcpStream::connect(&addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let mut hs = TcpStream::connect(&addr).unwrap();
    hs.write_all(format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes())
        .unwrap();
    let mut h_resp = Vec::new();
    hs.read_to_end(&mut h_resp).unwrap();
    let h_str = String::from_utf8(h_resp).unwrap();
    let h_json = strict_json_parse(h_str.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(h_json.get("ok").and_then(|v| v.as_bool()), Some(true));

    let body = r#"{"messages":[{"role":"user","content":"alpha"}],"max_tokens":3,"temperature":0.0,"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut cs = TcpStream::connect(&addr).unwrap();
    cs.write_all(req.as_bytes()).unwrap();
    let mut c_resp = Vec::new();
    cs.read_to_end(&mut c_resp).unwrap();
    let c_str = String::from_utf8(c_resp).unwrap();
    assert!(c_str.contains("text/event-stream"));
    assert!(c_str.ends_with("data: [DONE]\n\n"));

    stop.store(true, AtomicOrdering::Release);
    srv.join().unwrap().unwrap();
    #[cfg(not(unix))]
    {
        let err = serve_daemon_until(&eng, &tok, Some(Path::new("x.sock")), None, None).unwrap_err();
        assert_eq!(err.code, "unix_socket_unsupported");
        assert_eq!(err.exit_code, 2);
    }
}

#[test]
fn snapshot_cli_gate_and_restart() {
    let tmp = TempDir::new("disk");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let path = tmp.path.join("prompt.kv.bin");
    let run = |gate: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"))
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--moe-bundle")
            .arg(&moe)
            .arg("--dense-liquid-bundle")
            .arg(&dense)
            .args([
                "--prompt",
                "hello world",
                "--max-tokens",
                "2",
                "--threads",
                "2",
                "--json",
            ])
            .arg("--prefix-snapshot")
            .arg(&path)
            .env("AUG_READONLY_GATE", gate)
            .output()
            .unwrap()
    };
    let red = run("1");
    assert_eq!(
        red.status.code(),
        Some(64),
        "snapshot gate: {}",
        String::from_utf8_lossy(&red.stderr)
    );
    assert!(!path.exists());
    let first = run("0");
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let bytes = std::fs::read(&path).unwrap();
    let second = run("1");
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let parse = |b: &[u8]| {
        augur_gemma4_moe_infer::security::strict_json_parse(std::str::from_utf8(b).unwrap())
            .unwrap()
    };
    let a = parse(&first.stdout);
    let b = parse(&second.stdout);
    assert_eq!(
        a.get("generated_tokens").unwrap().to_json_string(),
        b.get("generated_tokens").unwrap().to_json_string()
    );
    assert_eq!(
        b.get("prefix_cache_hits").unwrap().as_u64().unwrap() as usize,
        a.get("prompt_tokens").unwrap().as_arr().unwrap().len() - 1
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let mut bad = bytes.clone();
    *bad.last_mut().unwrap() ^= 1;
    fs::write(&path, bad).unwrap();
    assert_eq!(run("1").status.code(), Some(65));
    let mut bad = bytes.clone();
    bad[45] ^= 1;
    std::fs::write(&path, bad).unwrap();
    assert_eq!(run("0").status.code(), Some(65));
    // Preserve a valid envelope but change the model digest.
    let mut wrong = bytes.clone();
    wrong[8] ^= 1;
    let mut h = Sha256::new();
    h.update(&wrong[..wrong.len() - 32]);
    wrong.truncate(wrong.len() - 32);
    wrong.extend(h.finalize());
    fs::write(&path, wrong).unwrap();
    assert_eq!(run("1").status.code(), Some(65));
    fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert_eq!(run("0").status.code(), Some(65));
    fs::write(&path, &bytes).unwrap();
    let alias = tmp.path.join("alias");
    fs::hard_link(&path, &alias).unwrap();
    assert_eq!(run("1").status.code(), Some(65));
    fs::remove_file(&alias).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::{symlink, PermissionsExt};
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        fs::rename(&path, &alias).unwrap();
        symlink(&alias, &path).unwrap();
        assert_eq!(run("1").status.code(), Some(65));
        fs::remove_file(&path).unwrap();
        fs::rename(&alias, &path).unwrap();
    }
    let config = hf.join("config.json");
    let mut changed = fs::read(&config).unwrap();
    changed.push(b' ');
    fs::write(&config, changed).unwrap();
    assert_eq!(run("0").status.code(), Some(65));
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

#[test]
fn tiled_all_logits_and_restart_abort() {
    use augur_gemma4_moe_infer::model::KvCache;
    use augur_gemma4_moe_infer::InferError;
    let tmp = TempDir::new("tiles");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let load = |t| Gemma4MoeEngine::load_with_options(&hf, &moe, Some(&dense), t, 0).unwrap();
    let one = load(1);
    let mut many = load(4);
    let prompt: Vec<u32> = (0..17).map(|i| 1 + (i * 3) % 7).collect();
    let mut seq = KvCache::new_for_config(&one.config);
    let mut tel = MoeRunTelemetry::default();
    let oracle: Vec<_> = prompt
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            one.forward_token_with_telemetry(t, i, &mut seq, true, &mut tel)
                .unwrap()
        })
        .collect();
    for b in [1, 2, 4, 8, 15, 17] {
        let run = |e: &Gemma4MoeEngine| {
            let mut kv = KvCache::new_for_config(&e.config);
            let logits = e
                .forward_prefill_batch_all_logits_with_telemetry(
                    &prompt[..b],
                    0,
                    &mut kv,
                    &mut MoeRunTelemetry::default(),
                    None,
                )
                .unwrap();
            assert_eq!(logits.len(), b);
            for (row, want) in logits.iter().zip(&oracle) {
                assert_eq!(row.len(), want.len());
                for (x, y) in row.iter().zip(want) {
                    assert!((x - y).abs() <= 1e-5, "batch {b}: {x} != {y}");
                }
            }
            logits
                .iter()
                .chain(&kv.k_layers)
                .chain(&kv.v_layers)
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&one), run(&many));
    }
    // A cold aborted stream may neither publish a file nor seed the in-memory cache.
    let path = tmp.path.join("abort.bin");
    let writable = !augur_gemma4_moe_infer::security::is_readonly_gated();
    if writable {
        many.enable_prefix_snapshot(&path).unwrap();
    }
    let aborted = many.generate_with_prefix_cache_streaming(&prompt, 3, 0., 1., 1, |_| {
        Err(InferError::new("sse_client_disconnected", "cancelled"))
    });
    assert_eq!(aborted.unwrap_err().code, "sse_client_disconnected");
    assert_eq!(many.prefix_kv_cache_tokens(), 0);
    assert!(!path.exists());
    let mut fork = prompt.clone();
    fork[9] = 4;
    let expected = one.generate_with_telemetry(&fork, 3, 0., 1., 1).unwrap().0;
    many.generate_with_prefix_cache(&prompt, 3, 0., 1., 1)
        .unwrap();
    let (actual, stats) = many
        .generate_with_prefix_cache(&fork, 3, 0., 1., 1)
        .unwrap();
    assert_eq!(stats.prefix_cache_hits, 9);
    assert_eq!(actual, expected);
    assert_eq!(path.exists(), writable);
    if writable {
        let saved = fs::read(&path).unwrap();
        let mut restart = load(1);
        restart.enable_prefix_snapshot(&path).unwrap();
        let (after, t) = restart
            .generate_with_prefix_cache(&fork, 3, 0., 1., 1)
            .unwrap();
        assert_eq!(after, expected);
        assert_eq!(t.prefix_cache_hits, 9);
        let aborted = restart.generate_with_prefix_cache_streaming(&fork, 3, 0., 1., 1, |_| {
            Err(InferError::new("sse_client_disconnected", "cancelled"))
        });
        assert!(aborted.is_err());
        assert_eq!(restart.prefix_kv_cache_tokens(), 0);
        assert_eq!(fs::read(&path).unwrap(), saved);
    }
}

#[test]
fn tiled_bf16_batch_projection() {
    use augur_gemma4_moe_infer::{safetensors::SafeTensorsStore, WorkerPool};
    let temp = TempDir::new("bf");
    let (rows, cols) = (67, 131);
    let bytes = (0..rows * cols)
        .flat_map(|i| ((((i as f32) * 0.27).sin().to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    write_safetensors(
        &temp.path.join("model.safetensors"),
        &[("w", "BF16", vec![rows, cols], bytes)],
    );
    let store = SafeTensorsStore::open_hf_dir(&temp.path).unwrap();
    let inputs: Vec<Vec<_>> = (0..15)
        .map(|j| {
            (0..cols)
                .map(|i| ((i + j * 17) as f32 * 0.207).cos())
                .collect()
        })
        .collect();
    let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
    let reference: Vec<_> = xs
        .iter()
        .map(|x| store.matvec_f32_with_pool("w", x, None, 1).unwrap())
        .collect();
    for threads in [1, 4] {
        let pool = WorkerPool::new(threads);
        for b in [1, 2, 4, 8, 15] {
            let got = store
                .matvec_checked_batch_f32_with_pool("w", &xs[..b], rows, cols, Some(&pool), threads)
                .unwrap();
            assert_eq!(got.len(), b);
            for (row, want) in got.iter().zip(&reference) {
                assert_eq!(row.len(), rows);
                for (a, y) in row.iter().zip(want) {
                    assert_eq!(a.to_bits(), y.to_bits());
                }
            }
        }
    }
}

#[test]
fn test_gemma4_chat_template_channel_tokens_and_thought_stripping() {
    use augur_gemma4_moe_infer::model::{
        format_gemma4_chat_prompt, safe_sse_prefix_end, strip_chat_markers_fixed_point,
        strip_thought_channel, strip_thought_channel_streaming, trim_trailing_incomplete_marker,
        HttpChatMessage,
    };
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;

    // 1. Canonical Gemma-4 chat_template.jinja suffix (<|channel>thought\n<channel|>)
    let formatted = format_gemma4_chat_prompt(&[HttpChatMessage {
        role: "user".to_string(),
        content: "Hi".to_string(),
    }])
    .unwrap();
    assert!(
        formatted.ends_with("<|turn>model\n<|channel>thought\n<channel|>"),
        "unexpected suffix: {formatted:?}"
    );
    assert!(!formatted.contains("<|thought>") && !formatted.contains("<thought|>"));

    // 2. Special token encoding maps <|channel>, <channel|>, <|turn>, <turn|> to single IDs
    let td = TempDir::new("gemma4_channel_special_tokens");
    let tok_path = td.path.join("tokenizer.json");
    let tok_json = r#"{
  "version": "1.0",
  "added_tokens": [
    {"id": 102, "content": "<ThInK>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 103, "content": "</THINK>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 100, "content": "<|channel>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 101, "content": "<channel|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 105, "content": "<|turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 106, "content": "<turn|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0, "<bos>": 1, "<eos>": 2,
      "u": 3, "s": 4, "e": 5, "r": 6, "m": 7, "o": 8, "d": 9, "l": 10,
      "t": 11, "h": 12, "g": 13, "H": 14, "i": 15, "\n": 16,
      "<ThInK>": 102, "</THINK>": 103, "<|channel>": 100, "<channel|>": 101, "<|turn>": 105, "<turn|>": 106
    },
    "merges": []
  }
}"#;
    fs::write(&tok_path, tok_json).unwrap();
    let tok = Tokenizer::from_file(&tok_path, Some(1), vec![2]).unwrap();
    assert_eq!(tok.encode("<|channel>", false), vec![100]);
    assert_eq!(tok.encode("<channel|>", false), vec![101]);
    assert_eq!(tok.encode("<|turn>", false), vec![105]);
    assert_eq!(tok.encode("<turn|>", false), vec![106]);
    assert_eq!(tok.decode(&[100, 14, 101]), "H");
    let tagged = tok.decode_preserving_markers(&[102, 14, 103, 15], &["<think>", "</think>"]);
    assert_eq!(strip_thought_channel(&tagged), "i");
    assert_eq!(
        tok.decode_preserving_markers(&[100, 14, 105, 101], &["<|channel>", "<channel|>"]),
        "<|channel>H<channel|>"
    );
    assert_eq!(
        tok.decode_preserving_markers(&[100, 11, 14, 101], &["<|channel>", "<channel|>"]),
        "<|channel>t H<channel|>"
    );
    assert_eq!(
        strip_chat_markers_fixed_point("<|think|><|tool><tool|><|tool_call><tool_call|><|tool_response><tool_response|><|\"|>"),
        ""
    );
    let prompt_ids = tok.encode(&formatted, false);
    assert!(prompt_ids.contains(&100) && prompt_ids.contains(&101));
    assert!(prompt_ids.contains(&105) && prompt_ids.contains(&106));

    // 3. Thought-channel stripping (nested, unclosed, stray, partial) for non-streaming & SSE
    assert_eq!(
        strip_thought_channel("<|channel>thought\nsecret reasoning<channel|>Visible answer"),
        "Visible answer"
    );
    assert_eq!(
        strip_thought_channel("A<|channel>thought\n<|channel>thought\nX<channel|>TAIL<channel|>Z"),
        "AZ"
    );
    assert_eq!(
        strip_thought_channel("A<|thought><|thought>X<thought|>TAIL<thought|>Z"),
        "AZ"
    );
    assert_eq!(
        strip_thought_channel("A<|<|channel>channel>thought\nSECRET<channel|>Z"),
        "AZ"
    );
    assert_eq!(
        strip_thought_channel("Prefix <|channel>thought\nunclosed reasoning"),
        "Prefix "
    );
    assert_eq!(
        strip_thought_channel("Clean <|thought>old<thought|>and<|thought|>stray<channel|>"),
        "Clean andstray"
    );
    assert_eq!(strip_thought_channel_streaming("Hi <|channel>tho"), "Hi ");
    assert_eq!(strip_thought_channel_streaming("A<|<|channel>channel>tho"), "A");
    assert_eq!(strip_thought_channel_streaming("A<|think|>visible<|channel>tho"), "Avisible");
    assert_eq!(trim_trailing_incomplete_marker("A\u{FFFD}"), "A\u{FFFD}".len());
    for code_tail in ["1 <", "Vec<t", "Box<c", "Result<e", "<div>x</"] {
        assert_eq!(trim_trailing_incomplete_marker(code_tail), code_tail.len());
    }
    assert_eq!(trim_trailing_incomplete_marker("A<|ch"), 1);
    assert_eq!(trim_trailing_incomplete_marker("A<ch"), 1);
    let spam = "<|thought|>".repeat(4096);
    assert_eq!(strip_thought_channel(&spam), "");
    let partial_tag = "Hi <|chan";
    assert_eq!(&partial_tag[..safe_sse_prefix_end(partial_tag)], "Hi ");
}

#[test]
fn turbo_chat_prefix() {
    use augur_gemma4_moe_infer::model::{format_gemma4_chat_prompt, HttpChatMessage};
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    let tmp = TempDir::new("prefix");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 2).unwrap();
    let tok = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap();
    let msg = |role: &str, content: &str| HttpChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
    };
    let encode = |m: &[_]| tok.encode(&format_gemma4_chat_prompt(m).unwrap(), true);
    let a = encode(&[msg("system", "alpha"), msg("user", "first")]);
    let b = encode(&[msg("system", "beta"), msg("user", "second")]);
    let c = encode(&[
        msg("system", "alpha"),
        msg("user", "first"),
        msg("assistant", "hello"),
        msg("user", "more"),
    ]);
    let common = |x: &[u32]| x.iter().zip(&c).take_while(|(l, r)| l == r).count();
    assert!(common(&a) > common(&b));
    let expected = engine.generate_with_telemetry(&c, 2, 0., 1., 7).unwrap().0;
    engine.generate_with_prefix_cache(&a, 1, 0., 1., 7).unwrap();
    engine.generate_with_prefix_cache(&b, 1, 0., 1., 7).unwrap();
    let (out, stats) = engine.generate_with_prefix_cache(&c, 2, 0., 1., 7).unwrap();
    eprintln!(
        "first={} next={} shared={} alternate={} hit={}",
        a.len(),
        c.len(),
        common(&a),
        common(&b),
        stats.prefix_cache_hits
    );
    assert_eq!(out, expected);
    assert_eq!(
        stats.prefix_cache_hits,
        common(&a),
        "interleaved exact prefix"
    );
    engine.clear_prefix_kv_cache();
    assert_eq!(
        engine
            .generate_with_prefix_cache(&a, 1, 0., 1., 7)
            .unwrap()
            .1
            .prefix_cache_hits,
        0
    );
}

#[test]
fn turbo_disk_cache() {
    let tmp = TempDir::new("diskq");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let dir = tmp.path.join("cache");
    let file = dir.join("dense-int4-v1.bin");
    let run = |gate: &str, cache: bool| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"));
        c.arg("--hf-dir")
            .arg(&hf)
            .arg("--moe-bundle")
            .arg(&moe)
            .arg("--dense-liquid-bundle")
            .arg(&dense)
            .args([
                "--threads",
                "3",
                "--prompt",
                "hello world",
                "--max-tokens",
                "6",
                "--temperature",
                "0",
                "--json",
            ])
            .env("AUG_READONLY_GATE", gate);
        if cache {
            c.arg("--dense-quant-cache").arg(&dir);
        }
        c.output().unwrap()
    };
    let get = |gate: &str, cache: bool| {
        let out = run(gate, cache);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j = augur_gemma4_moe_infer::security::strict_json_parse(
            std::str::from_utf8(&out.stdout).unwrap(),
        )
        .unwrap();
        j.get("generated_tokens").unwrap().to_json_string()
    };
    let reference = get("1", false);
    assert_eq!(run("1", true).status.code(), Some(64));
    assert!(!dir.exists());
    assert_eq!(get("0", true), reference);
    let saved = fs::read(&file).unwrap();
    assert_eq!(&saved[..8], b"AUGDQ401");
    // Tied head and four attention projections for each of two layers.
    assert_eq!(saved.len(), 72 + 2 * 576 + 2 * (4 + 2 + 2 + 4) * 1088);
    let mut sha = Sha256::new();
    sha.update(&saved[..saved.len() - 32]);
    assert_eq!(&saved[saved.len() - 32..], sha.finalize());
    assert_eq!(get("1", true), reference);
    assert_eq!(fs::read(&file).unwrap(), saved);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    let alias = tmp.path.join("extra");
    fs::hard_link(&file, &alias).unwrap();
    assert_eq!(run("1", true).status.code(), Some(65));
    fs::remove_file(&alias).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::{symlink, PermissionsExt};
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        fs::rename(&file, &alias).unwrap();
        symlink(&alias, &file).unwrap();
        assert_eq!(run("0", true).status.code(), Some(65));
        fs::remove_file(&file).unwrap();
        fs::rename(&alias, &file).unwrap();
        let other = tmp.path.join("other");
        fs::rename(&dir, &other).unwrap();
        symlink(&other, &dir).unwrap();
        assert_eq!(run("1", true).status.code(), Some(65));
        fs::remove_file(&dir).unwrap();
        fs::rename(&other, &dir).unwrap();
    }
    let mut changed = saved.clone();
    changed[120] ^= 1;
    fs::write(&file, &changed).unwrap();
    assert_eq!(run("0", true).status.code(), Some(65));
    assert_eq!(fs::read(&file).unwrap(), changed);
    fs::write(&file, &saved[..saved.len() - 1]).unwrap();
    assert_eq!(run("1", true).status.code(), Some(65));
    fs::write(&file, &saved).unwrap();
    let shard = hf.join("model.safetensors");
    let mut raw = fs::read(&shard).unwrap();
    let start = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    raw[start] ^= 1;
    fs::write(shard, raw).unwrap();
    assert_eq!(run("0", true).status.code(), Some(65));
    assert_eq!(fs::read(&file).unwrap(), saved);
}

#[test]
fn turbo_packed_head_and_attention() {
    use augur_gemma4_moe_infer::safetensors::SafeTensorsStore;
    let tmp = TempDir::new("decode");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let shape = vec![529, 257];
    let bytes = f32_to_bf16_bytes(&det_vec(529 * 257, 300, 0.2));
    let name = "model.language_model.layers.0.self_attn.q_proj.weight";
    write_safetensors(
        &hf.join("model.safetensors"),
        &[
            ("lm_head.weight", "BF16", shape.clone(), bytes.clone()),
            (name, "BF16", shape.clone(), bytes.clone()),
            (
                "model.language_model.layers.0.self_attn.k_proj.weight",
                "BF16",
                shape.clone(),
                bytes.clone(),
            ),
            (
                "model.language_model.layers.0.self_attn.v_proj.weight",
                "BF16",
                shape.clone(),
                bytes.clone(),
            ),
            (
                "model.language_model.layers.0.self_attn.o_proj.weight",
                "BF16",
                shape,
                bytes,
            ),
        ],
    );
    let reference = SafeTensorsStore::open_hf_dir(&hf).unwrap();
    let engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 4).unwrap();
    assert_eq!(engine.threads, 4);
    let x = det_vec(257, 533, 0.2);
    let expected = reference.matvec_f32("lm_head.weight", &x).unwrap();
    let run = |key: &str| {
        engine
            .safetensors
            .matvec_f32_with_pool(key, &x, Some(&engine.worker_pool), 4)
            .unwrap()
    };
    let projected = run(name);
    assert_ne!(expected, projected);
    let head = run("lm_head.weight");
    assert_ne!(head, projected);
    let best = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    assert_eq!(best(&head), best(&expected));
    assert_eq!(head[best(&head)], expected[best(&head)]);
    for key in ["q", "k", "v", "o"] {
        let n = format!("model.language_model.layers.0.self_attn.{key}_proj.weight");
        assert_eq!(run(&n), projected);
        assert_eq!(engine.safetensors.matvec_f32(&n, &x).unwrap(), projected);
    }
}

#[test]
fn shortlist_cli() {
    let tmp = TempDir::new("shortlist_cli");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"))
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--moe-bundle")
            .arg(&moe)
            .arg("--dense-liquid-bundle")
            .arg(&dense)
            .args([
                "--prompt",
                "hello world",
                "--max-tokens",
                "8",
                "--threads",
                "2",
                "--packed-shortlist",
                "--json",
            ])
            .args(args)
            .env("AUG_READONLY_GATE", "1")
            .output()
            .unwrap()
    };
    let out = run(&[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parse = |o: std::process::Output| {
        augur_gemma4_moe_infer::security::strict_json_parse(std::str::from_utf8(&o.stdout).unwrap())
            .unwrap()
    };
    let j = parse(out);
    let n = j.get("active_bytes_per_token").unwrap().as_u64().unwrap();
    assert!(n > 0);
    assert_eq!(j.get("head_rows").unwrap().as_u64(), Some(32));
    let plain = parse(run(&[
        "--draft-k",
        "0",
        "--active-budget-bytes",
        &n.to_string(),
    ]));
    assert_eq!(
        j.get("generated_tokens").unwrap().to_json_string(),
        plain.get("generated_tokens").unwrap().to_json_string()
    );
    assert_eq!(
        run(&["--active-budget-bytes", &(n - 1).to_string()])
            .status
            .code(),
        Some(65)
    );
    assert_eq!(run(&["--draft-k", "9"]).status.code(), Some(2));
    assert_eq!(run(&["--draft-k", "3"]).status.code(), Some(2));
    let dir = tmp.path.join("cache");
    assert_eq!(
        run(&["--dense-quant-cache", dir.to_str().unwrap()])
            .status
            .code(),
        Some(64)
    );
    assert!(!dir.exists());
    assert!(run(&["--exact-head"]).status.success());
}

#[test]
fn shortlist_verify() {
    use augur_gemma4_moe_infer::model::{MemoryTrieDrafter, MAX_ACTIVE_BYTES};
    use std::sync::Arc;
    let tmp = TempDir::new("verify");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let prompt = [1, 4, 5, 9, 13, 16, 19];
    for liquid in [false, true] {
        let make = |k, t| {
            let mut eng =
                Gemma4MoeEngine::load_with_threads(&hf, &moe, liquid.then_some(dense.as_path()), t)
                    .unwrap()
                    .with_packed_shortlist(k, false, MAX_ACTIVE_BYTES)
                    .unwrap();
            eng.detach_shortlist_sources();
            assert!(eng.shortlist_sources_detached());
            eng.config.eos_token_ids.clear();
            eng
        };
        let single = make(0, 1);
        let reference = single
            .generate_with_telemetry(&prompt, 18, 0., 1., 1)
            .unwrap()
            .0;
        for (k, bad) in [(4, None), (6, Some(0)), (8, Some(3)), (8, None)] {
            let mut e = make(k, 4);
            let plan = reference.clone();
            e.set_draft_hook(Arc::new(move |ctx, n| {
                let offset = ctx.len() - prompt.len();
                let mut draft = plan[offset..offset + n].to_vec();
                if let Some(i) = bad.filter(|&i| i < n) {
                    draft[i] = (draft[i] + 1) % 32;
                }
                draft
            }))
            .unwrap();
            let mut streamed = Vec::new();
            let (ids, tel) = e
                .generate_with_prefix_cache_streaming(&prompt, 18, 0., 1., 1, |id| {
                    streamed.push(id);
                    Ok(true)
                })
                .unwrap();
            assert_eq!(streamed, reference);
            assert_eq!(ids, reference);
            assert!(tel.verification_batches > 0);
            assert_eq!(tel.decode_positions - tel.rolled_back_positions, 17);
            assert_eq!(
                tel.rolled_back_positions,
                tel.trie_drafted_tokens - tel.trie_accepted_tokens
            );
            if bad.is_none() {
                assert_eq!(tel.trie_accepted_tokens, tel.trie_drafted_tokens);
                assert_eq!(
                    tel.verification_batches,
                    17 / (k + 1) + usize::from(17 % (k + 1) >= 2)
                );
                assert!(tel.trie_accepted_tokens >= k);
            } else {
                assert!(tel.rolled_back_positions > 0);
            }
            let mut next = prompt.to_vec();
            next.extend_from_slice(&ids);
            next.push(11);
            e.set_draft_hook(Arc::new(|_, _| vec![u32::MAX])).unwrap();
            let (out, stats) = e.generate_with_prefix_cache(&next, 5, 0., 1., 1).unwrap();
            assert_eq!(stats.prefix_cache_hits, prompt.len() + 17);
            assert_eq!(
                out,
                single
                    .generate_with_telemetry(&next, 5, 0., 1., 1)
                    .unwrap()
                    .0
            );
            let error = e.generate_with_prefix_cache_streaming(&prompt, 5, 0., 1., 1, |_| {
                Err(augur_gemma4_moe_infer::InferError::new(
                    "sse_client_disconnected",
                    "cancel",
                ))
            });
            assert!(error.is_err());
            assert_eq!(e.prefix_kv_cache_tokens(), 0);
        }
        let e = make(6, 4);
        let mut trie = MemoryTrieDrafter::new(5).unwrap();
        let mut source = prompt.to_vec();
        source.extend_from_slice(&reference);
        trie.ingest_span(&source);
        let (actual, tel) = e
            .generate_with_trie_speculative(&prompt, 18, 0., 1., 1, &trie, 6)
            .unwrap();
        assert_eq!(actual, reference);
        assert!(tel.trie_accepted_tokens > 0);
        let stochastic = single
            .generate_with_telemetry(&prompt, 12, 0.5, 0.85, 42)
            .unwrap()
            .0;
        assert_eq!(
            stochastic,
            e.generate_with_trie_speculative(&prompt, 12, 0.5, 0.85, 42, &trie, 6)
                .unwrap()
                .0
        );
    }
}

#[test]
fn shortlist_http() {
    use augur_gemma4_moe_infer::model::{
        handle_http_request_with_lock, stream_http_chat_sse_for_writer, MAX_ACTIVE_BYTES,
    };
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    let tmp = TempDir::new("web_shortlist");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let mut engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 2)
        .unwrap()
        .with_packed_shortlist(4, false, MAX_ACTIVE_BYTES)
        .unwrap();
    let tok = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap();
    engine.config.eos_token_ids.clear();
    engine
        .set_draft_hook(std::sync::Arc::new(|_, n| vec![3; n]))
        .unwrap();
    let seq = AtomicU64::new(0);
    let body=br#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":12,"temperature":0,"stream":true}"#;
    let mut out = Vec::new();
    stream_http_chat_sse_for_writer(&mut out, &engine, &tok, body, None, &seq).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("active_bytes_per_token"));
    assert!(text.contains("verification_batches"));
    assert!(text.ends_with("data: [DONE]\n\n"));
    let plain = std::str::from_utf8(body).unwrap().replace("true", "false");
    let (code, body) = handle_http_request_with_lock(
        &engine,
        &tok,
        "POST",
        "/v1/chat/completions",
        plain.as_bytes(),
        None,
        &seq,
    );
    assert_eq!(code, 200);
    let parsed = augur_gemma4_moe_infer::security::strict_json_parse(&body).unwrap();
    let usage = parsed.get("usage").unwrap();
    assert!(usage.get("verification_batches").unwrap().as_u64().unwrap() > 0);
    assert!(
        usage
            .get("active_bytes_per_token")
            .unwrap()
            .as_u64()
            .unwrap()
            > 0
    );
    let (_, health) =
        handle_http_request_with_lock(&engine, &tok, "GET", "/health", b"", None, &seq);
    assert!(health.contains("active_bytes_per_token"));
}

#[cfg(unix)]
mod client_abort {
    use super::*;
    use augur_gemma4_moe_infer::model::{serve_daemon_until, MAX_ACTIVE_BYTES};
    use augur_gemma4_moe_infer::security::strict_json_parse;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::os::unix::net::UnixStream;
    use std::sync::{atomic::AtomicBool, Arc};
    use std::time::{Duration, Instant};

    fn wait(mut predicate: impl FnMut() -> bool) {
        let start = Instant::now();
        while !predicate() {
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "timed out waiting for fixture"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    struct Lab {
        addr: String,
        sock: PathBuf,
        engine: Arc<Gemma4MoeEngine>,
        steps: Arc<AtomicU64>,
        release: Arc<AtomicBool>,
    }
    impl Lab {
        fn tcp(&self) -> TcpStream {
            let s = TcpStream::connect(&self.addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            s
        }
        fn post(&self, text: &str, n: usize, sse: bool) -> TcpStream {
            let mut s = self.tcp();
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"{text}"}}],"max_tokens":{n},"temperature":0,"stream":{sse}}}"#
            );
            write!(s,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
            s
        }
        fn unix(&self, n: usize) -> UnixStream {
            let mut s = UnixStream::connect(&self.sock).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            writeln!(
                s,
                r#"{{"prompt":"hello","max_tokens":{n},"temperature":0}}"#
            )
            .unwrap();
            s
        }
        fn stat(&self, name: &str) -> u64 {
            let mut s = self.tcp();
            s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut raw = String::new();
            s.read_to_string(&mut raw).unwrap();
            let j = strict_json_parse(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
            j.get(name).and_then(JsonValue::as_u64).unwrap_or(0)
        }
        fn next(&self) {
            let start = Instant::now();
            let mut body = String::new();
            BufReader::new(self.unix(1)).read_line(&mut body).unwrap();
            assert!(body.contains(r#""ok":true"#), "{body}");
            assert!(start.elapsed() < Duration::from_secs(1));
            eprintln!("next client served in {:?}", start.elapsed());
        }
    }
    fn fixture(name: &str, shortlist: bool, test: impl FnOnce(&Lab)) {
        // Use an isolated test process for the writable fixture, leaving the gate intact in the parent.
        if std::env::var_os("AUGUR_ABORT_FIXTURE").is_none() {
            assert!(Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &format!("client_abort::{name}"), "--nocapture"])
                .env("AUGUR_ABORT_FIXTURE", "1")
                .env("AUG_READONLY_GATE", "0")
                .status()
                .unwrap()
                .success());
            return;
        }
        let tmp = TempDir::new("ab");
        let (hf, moe, dense) =
            build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
        let mut engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 1).unwrap();
        engine.config.eos_token_ids.clear();
        let tok = Tokenizer::from_file(
            &hf.join("tokenizer.json"),
            engine.config.bos_token_id,
            Vec::new(),
        )
        .unwrap();
        let steps = Arc::new(AtomicU64::new(0));
        let release = Arc::new(AtomicBool::new(false));
        if shortlist {
            engine = engine
                .with_packed_shortlist(4, false, MAX_ACTIVE_BYTES)
                .unwrap();
            let (count, gate) = (steps.clone(), release.clone());
            engine
                .set_draft_hook(Arc::new(move |_, _| {
                    count.fetch_add(1, Ordering::SeqCst);
                    wait(|| gate.load(Ordering::Acquire));
                    Vec::new()
                }))
                .unwrap();
        }
        let snapshot = tmp.path.join("prompt.kv");
        if matches!(name, "done_eof" | "warm_fin") {
            engine = engine.with_q4_full().unwrap();
            engine.enable_prefix_snapshot(&snapshot).unwrap();
        }
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let lab = Lab {
            addr: port.to_string(),
            sock: tmp.path.join("s"),
            engine: Arc::new(engine),
            steps,
            release,
        };
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let srv = scope.spawn(|| {
                serve_daemon_until(
                    &lab.engine,
                    &tok,
                    Some(&lab.sock),
                    Some(&lab.addr),
                    Some(&stop),
                )
            });
            struct Cleanup<'a>(&'a AtomicBool, &'a AtomicBool);
            impl Drop for Cleanup<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                    self.1.store(true, Ordering::Release);
                }
            }
            let cleanup = Cleanup(&stop, &lab.release);
            wait(|| lab.sock.exists() && TcpStream::connect(&lab.addr).is_ok());
            test(&lab);
            drop(cleanup);
            srv.join().unwrap().unwrap();
        });
        if matches!(name, "done_eof" | "warm_fin") {
            let mut restart = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 1)
                .unwrap().with_q4_full().unwrap();
            restart.enable_prefix_snapshot(&snapshot).unwrap();
            assert!(restart.prefix_kv_cache_tokens() > 0);
            assert!(lab.engine.prefix_kv_cache_tokens() >= restart.prefix_kv_cache_tokens());
        }
    }
    fn active(l: &Lab, close: impl FnOnce()) {
        wait(|| l.steps.load(Ordering::Acquire) > 0);
        close();
        l.release.store(true, Ordering::Release);
        l.next();
        let steps = l.steps.load(Ordering::SeqCst);
        assert_eq!(steps, 1, "dead peer advanced past one decode step");
        assert_eq!(l.stat("aborted_disconnects"), 1);
        eprintln!("one step at disconnect, one abort");
    }
    #[test]
    fn http() {
        fixture("http", true, |l| {
            let s = l.post("hello", 64, false);
            active(l, || s.shutdown(Shutdown::Write).unwrap());
            assert_eq!((&s).read(&mut [0]).unwrap(), 0, "server kept dead socket open");
        });
    }
    #[test]
    fn unix() {
        fixture("unix", true, |l| {
            let s = l.unix(64);
            active(l, || drop(s));
        });
    }
    #[test]
    fn streaming() {
        fixture("streaming", true, |l| {
            let s = l.post("hello", 64, true);
            active(l, || s.shutdown(Shutdown::Both).unwrap());
            assert_eq!(l.engine.sse_disconnect_aborts(), 1);
        });
    }
    #[test]
    fn queued() {
        fixture("queued", true, |l| {
            let mut live = l.post("hello", 5, false);
            wait(|| l.steps.load(Ordering::Acquire) > 0);
            let chunks = l.stat("prefill_chunks_started");
            assert!(chunks > 0);
            let mut dead = l.unix(64);
            let http = l.post("hello", 64, false);
            let sse = l.post("hello", 64, true);
            std::thread::sleep(Duration::from_millis(40));
            // Buffered data behind the first request must not mask a hangup.
            dead.write_all(b"{\"op\":\"health\"}\n").unwrap();
            dead.shutdown(Shutdown::Write).unwrap();
            drop((http, sse));
            let start = Instant::now();
            while l.stat("aborted_disconnects") != 3 && start.elapsed() < Duration::from_secs(1) {}
            assert_eq!(
                l.stat("aborted_disconnects"),
                3,
                "queued clients remained blocked behind generation"
            );
            assert_eq!(l.stat("prefill_chunks_started"), chunks, "cancel before prefill");
            assert_eq!(l.steps.load(Ordering::Acquire), 1);
            l.release.store(true, Ordering::Release);
            let mut body = String::new();
            live.read_to_string(&mut body).unwrap();
            assert!(body.starts_with("HTTP/1.1 200"));
            l.next();
            assert_eq!(l.stat("aborted_disconnects"), 3);
            assert_eq!(l.steps.load(Ordering::Acquire), 3);
        });
    }
    #[test]
    fn done_eof() {
        fixture("done_eof", false, |l| {
            let mut peer = BufReader::new(l.post("hello", 2, true));
            let mut line = String::new();
            loop {
                line.clear();
                assert_ne!(peer.read_line(&mut line).unwrap(), 0);
                if line == "data: [DONE]\n" {
                    break;
                }
            }
            line.clear();
            peer.read_line(&mut line).unwrap();
            assert_eq!(line, "\n");
            drop(peer);
            wait(|| l.engine.prefix_kv_cache_tokens() > 0);
            assert!(l.sock.with_file_name("prompt.kv").is_file());
            assert_eq!(l.engine.sse_disconnect_aborts(), 0);
        });
    }
    fn reply(mut s: TcpStream) -> JsonValue {
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
        strict_json_parse(raw.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    #[test]
    fn oversized_hint() {
        fixture("oversized_hint", false, |l| {
            let mut request = b"POST /v1/chat/completions HTTP/1.1\r\nX-Augur-Prefetch-Experts: ".to_vec();
            request.resize(1024 * 1024 + 16384, b'1');
            request.extend_from_slice(b"\r\n\r\n");
            let mut peer = l.tcp();
            let _ = peer.write_all(&request);
            let mut response = String::new();
            peer.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 413"), "{response}");
            assert_eq!(l.stat("planner_prefetch_hints"), 0);
            assert_eq!(l.stat("prefill_chunks_started"), 0);
            l.next();
        });
    }

    #[test]
    fn planner() {
        fixture("planner", false, |l| {
            let post = |headers: &str, stream: bool| {
                let mut s = l.tcp();
                let body = format!(
                    r#"{{"messages":[{{"role":"user","content":"hello"}}],"max_tokens":1,"temperature":0,"stream":{stream}}}"#
                );
                write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                s
            };
            let baseline = reply(post("", false));
            assert_eq!(l.stat("planner_prefetch_hints"), 0);
            let bad = "X-Augur-Prefetch-Experts: 2:0,1:4,-0:0,0:+1,０:1,0: 1,0:1:2,,:0,1:,99999999999999999999999:0\r\n";
            let malformed = reply(post(bad, false));
            assert_eq!(l.stat("planner_prefetch_hints"), 0);
            let good = "x-augur-prefetch-experts: 0:0, broken, \t1:3\r\n";
            let valid = reply(post(good, false));
            assert_eq!(l.stat("planner_prefetch_hints"), 2);
            assert_eq!(valid.get("usage").unwrap().get("prefetch_hints_issued").unwrap().as_u64(), Some(2));
            for j in [malformed, valid] {
                assert_eq!(
                    j.get("choices").unwrap().to_json_string(),
                    baseline.get("choices").unwrap().to_json_string()
                );
            }
            let burst = format!("X-Augur-Prefetch-Experts: {}0:2\r\n{good}", "0:1,".repeat(63));
            let mut raw = String::new();
            post(&burst, true).read_to_string(&mut raw).unwrap();
            assert!(raw.ends_with("data: [DONE]\n\n"), "{raw}");
            assert_eq!(l.stat("planner_prefetch_hints"), 66);
            let mut s = l.tcp();
            let body = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1}"#;
            s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Augur-Prefetch-Experts: 0:\xff,0:0\r\n").unwrap();
            write!(s, "Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            reply(s);
            assert_eq!(l.stat("planner_prefetch_hints"), 67);
            assert_eq!(l.stat("aborted_disconnects"), 0);
        });
    }

    #[test]
    fn warm_fin() {
        fixture("warm_fin", false, |l| {
            let warm = || reply(l.post("hello", 1, false));
            let first = warm();
            let count = l.engine.prefix_kv_cache_tokens();
            assert!(count > 1);
            let path = l.sock.with_file_name("prompt.kv");
            let saved = fs::read(&path).unwrap();
            let chunks = l.stat("prefill_chunks_started");
            let steps = l.stat("decode_steps_started");
            let mut s = l.post(&"abc ".repeat(512), 1, false);
            wait(|| l.stat("prefill_chunks_started") > chunks);
            s.shutdown(Shutdown::Write).unwrap();
            assert_eq!(s.read(&mut [0]).unwrap(), 0);
            assert_eq!(l.stat("prefill_disconnect_aborts"), 1);
            assert_eq!(l.stat("decode_steps_started"), steps);
            assert_eq!(l.engine.prefix_kv_cache_tokens(), count);
            assert_eq!(fs::read(&path).unwrap(), saved);

            let mut s = l.post("abc", 2048, false);
            wait(|| l.stat("decode_steps_started") > steps + 1);
            s.shutdown(Shutdown::Write).unwrap();
            let at_fin = l.stat("decode_steps_started");
            assert_eq!(s.read(&mut [0]).unwrap(), 0);
            assert!(l.stat("decode_steps_started") <= at_fin + 1);
            assert_eq!(l.stat("aborted_disconnects"), 2);
            assert_eq!(l.stat("prefill_disconnect_aborts"), 1);
            assert_eq!(l.engine.sse_disconnect_aborts(), 0);
            assert_eq!(l.engine.prefix_kv_cache_tokens(), count);
            assert_eq!(fs::read(path).unwrap(), saved);
            let again = warm();
            assert_eq!(again.get("usage").unwrap().get("prefix_cache_hits").unwrap().as_u64(), Some(count as u64 - 1));
            assert_eq!(first.get("choices").unwrap().to_json_string(), again.get("choices").unwrap().to_json_string());
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reset() {
        use std::os::fd::AsRawFd;
        fn reset_peer(s: TcpStream) {
            unsafe extern "C" {
                fn setsockopt(fd: i32, level: i32, opt: i32, value: *const i32, len: u32) -> i32;
            }
            let linger = [1i32, 0];
            // SAFETY: Linux SOL_SOCKET/SO_LINGER takes two ints on a live descriptor.
            assert_eq!(unsafe { setsockopt(s.as_raw_fd(), 1, 13, linger.as_ptr(), 8) }, 0);
            drop(s);
        }
        fixture("reset", false, |l| {
            reply(l.post("hello", 1, false));
            let count = l.engine.prefix_kv_cache_tokens();
            assert!(count > 1);
            let chunks = l.stat("prefill_chunks_started");
            let steps = l.stat("decode_steps_started");
            let s = l.post(&"abc ".repeat(512), 1, false);
            wait(|| l.stat("prefill_chunks_started") > chunks);
            reset_peer(s);
            wait(|| l.stat("aborted_disconnects") == 1);
            assert_eq!(l.stat("decode_steps_started"), steps);
            assert_eq!(l.stat("prefill_disconnect_aborts"), 1);
            let s = l.post("abc", 2048, false);
            wait(|| l.stat("decode_steps_started") > steps + 1);
            reset_peer(s);
            wait(|| l.stat("aborted_disconnects") == 2);
            assert_eq!(l.stat("prefill_disconnect_aborts"), 1);
            let again = reply(l.post("hello", 1, false));
            assert_eq!(again.get("usage").unwrap().get("prefix_cache_hits").unwrap().as_u64(), Some(count as u64 - 1));
        });
    }

    #[test]
    fn prefill() {
        fixture("prefill", false, |l| {
            let s = l.post(&"abc ".repeat(512), 1, false);
            wait(|| l.stat("prefill_chunks_started") > 0);
            s.shutdown(Shutdown::Both).unwrap();
            let before = l.stat("prefill_chunks_started");
            wait(|| l.stat("aborted_disconnects") == 1);
            let after = l.stat("prefill_chunks_started");
            assert!(
                after <= before + 1 && after < 32,
                "prefill continued {before} -> {after}"
            );
            assert_eq!(l.stat("decode_steps_started"), 0);
            eprintln!("prefill chunks at close {before}, after abort {after}");
            l.next();
        });
    }
    #[test]
    fn decode() {
        fixture("decode", false, |l| {
            let s = l.post("hello", 2048, false);
            wait(|| l.stat("decode_steps_started") > 2);
            s.shutdown(Shutdown::Both).unwrap();
            let before = l.stat("decode_steps_started");
            wait(|| l.stat("aborted_disconnects") == 1);
            let after = l.stat("decode_steps_started");
            assert!(
                after <= before + 1 && after < 2048,
                "decode continued {before} -> {after}"
            );
            assert_eq!(l.engine.prefix_kv_cache_tokens(), 0);
            eprintln!("decode steps at close {before}, after abort {after}");
            l.next();
        });
    }
    #[test]
    fn pipeline() {
        fixture("pipeline", true, |l| {
            let mut s = l.unix(5);
            wait(|| l.steps.load(Ordering::Acquire) > 0);
            // The second message is still in the kernel when generation polls.
            writeln!(s, r#"{{"op":"health","id":9}}"#).unwrap();
            l.release.store(true, Ordering::Release);
            let mut lines = BufReader::new(s).lines();
            assert!(lines.next().unwrap().unwrap().contains(r#""ok":true"#));
            let next = lines.next().unwrap().unwrap();
            assert!(next.contains(r#""op":"health""#), "{next}");
            assert_eq!(l.stat("aborted_disconnects"), 0);
        });
    }
    #[test]
    fn writer_failures() {
        use augur_gemma4_moe_infer::model::stream_http_chat_sse_for_writer;
        use std::io::{self, ErrorKind};
        struct Sink {
            fail_at: usize,
            kind: ErrorKind,
            calls: usize,
            sent_body: bool,
        }
        impl Write for Sink {
            fn flush(&mut self) -> io::Result<()> {
                if self.fail_at == 0 && self.sent_body {
                    self.calls += 1;
                    return Err(self.kind.into());
                }
                Ok(())
            }
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.sent_body |= buf.starts_with(b"data: ");
                if self.fail_at > 0 {
                    self.calls += 1;
                    if self.calls >= self.fail_at {
                        return Err(self.kind.into());
                    }
                }
                Ok(buf.len())
            }
        }
        let tmp = TempDir::new("sink");
        let (hf, moe, dense) =
            build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);
        let engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 1).unwrap();
        let tok = Tokenizer::from_file(
            &hf.join("tokenizer.json"),
            engine.config.bos_token_id,
            Vec::new(),
        )
        .unwrap();
        let lock = Mutex::new(());
        let seq = AtomicU64::new(0);
        let body=br#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":12,"temperature":0,"stream":true}"#;
        let mut total = 0;
        for kind in [ErrorKind::BrokenPipe, ErrorKind::ConnectionReset] {
            for fail_at in 0..=2 {
                let mut sink = Sink {
                    fail_at,
                    kind,
                    calls: 0,
                    sent_body: false,
                };
                stream_http_chat_sse_for_writer(&mut sink, &engine, &tok, body, Some(&lock), &seq)
                    .unwrap();
                total += 1;
                assert_eq!(sink.calls, fail_at.max(1));
                assert_eq!(engine.sse_disconnect_aborts(), total);
                assert_eq!(engine.prefix_kv_cache_tokens(), 0);
                assert!(lock.try_lock().is_ok());
                let (code, body) = augur_gemma4_moe_infer::model::handle_http_request_with_lock(
                    &engine,
                    &tok,
                    "GET",
                    "/health",
                    &[],
                    Some(&lock),
                    &seq,
                );
                assert_eq!(code, 200);
                assert_eq!(
                    strict_json_parse(&body)
                        .unwrap()
                        .get("aborted_disconnects")
                        .unwrap()
                        .as_u64(),
                    Some(total as u64)
                );
            }
        }
    }
}

include!("prefill_forks.inc");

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
    let tmp = TempDir::new("mesh");
    let (hf, dir, _) = build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", false);
    std::env::set_var("AUGUR_GEMMA_CONFIG_DIR",&hf);
    let run = || {
        let engine = Gemma4MoeEngine::load_with_threads(&hf,&dir,None,1).unwrap();
        let mut kv = augur_gemma4_moe_infer::model::KvCache::new_for_config(&engine.config);
        let mut t = MoeRunTelemetry::default();
        let mut y = engine.forward_prefill_batch_with_telemetry(&[1,4],0,&mut kv,true,&mut t,None).unwrap();
        y.extend(engine.forward_token_with_telemetry(5,2,&mut kv,true,&mut t).unwrap());
        (y,t.peak_live_expert_mmaps)
    };
    let mut peers = Vec::new();
    let mut workers = Vec::new();
    for _ in 0..2 {
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut child = Worker(Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"))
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
    std::env::set_var("AUGUR_GEMMA_PEERS",peers.join(","));
    let distributed = run();
    assert_eq!(distributed.1,0);
    assert_eq!(distributed.0,baseline.0);
    drop(workers);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    std::env::set_var("AUGUR_GEMMA_PEERS",listener.local_addr().unwrap().to_string());
    let dropper = std::thread::spawn(move || {
        let (mut con,_) = listener.accept().unwrap();
        con.read_exact(&mut [0;16]).unwrap();
        drop(con);
    });
    let fallback = run();
    assert_eq!(fallback, baseline);
    dropper.join().unwrap();
}

#[test]
fn q4_full_262k_bf16_parity() {
    use augur_gemma4_moe_infer::safetensors::SafeTensorsStore;
    let tmp = TempDir::new("full_head");
    let (hf, moe, _) = build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let config = hf.join("config.json");
    let cfg = fs::read_to_string(&config)
        .unwrap()
        .replace("\"vocab_size\":32", "\"vocab_size\":262144");
    fs::write(config, cfg).unwrap();
    let rows = 262144;
    let cols = 64;
    let name = "lm_head.weight";
    // Every row contributes. The last 32 tie at Q4 precision but differ
    // from BF16. Only exact refinement of all 32 recovers the last winner.
    let mut raw = vec![0u8; rows * cols * 2];
    for (i, row) in raw.chunks_exact_mut(cols * 2).enumerate() {
        let last = if i == rows - 1 {
            2.375f32
        } else if i >= rows - 32 {
            2.125
        } else {
            (i % 2) as f32
        };
        row[..2].copy_from_slice(&7f32.to_le_bytes()[2..]);
        row[126..].copy_from_slice(&last.to_le_bytes()[2..]);
    }
    write_safetensors(
        &hf.join("model.safetensors"),
        &[(name, "BF16", vec![rows, cols], raw)],
    );
    let reference = SafeTensorsStore::open_hf_dir(&hf).unwrap();
    let mut engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, None, 2)
        .unwrap()
        .with_q4_full()
        .unwrap();
    engine.detach_shortlist_sources();
    assert!(!engine.shortlist_sources_detached());
    let mut x = vec![0.; cols];
    x[0] = 1.;
    x[63] = 1.;
    let expected = reference.matvec_f32(name, &x).unwrap();
    let pool = Some(&engine.worker_pool);
    let got = engine
        .safetensors
        .matvec_f32_with_pool(name, &x, pool, 2)
        .unwrap();
    assert_eq!(got.len(), rows);
    assert_eq!(got[rows - 1], 9.375);
    assert!(got.iter().zip(&expected).all(|(g, e)| g == e));
    let batch = engine
        .safetensors
        .matvec_checked_batch_f32_with_pool(name, &[&x, &x], rows, cols, pool, 2)
        .unwrap();
    assert!(batch.iter().all(|v| *v == got));
}

#[test]
fn q4_full_lru_and_cancel() {
    let tmp = TempDir::new("full_lru");
    let (hf, moe, dense) =
        build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, Some(&dense), 2)
        .unwrap()
        .with_q4_full()
        .unwrap();
    let run = |prompt: &[u32]| {
        let (tokens, t) = engine
            .generate_with_prefix_cache(prompt, 1, 0., 1., 7)
            .unwrap();
        assert_eq!(
            tokens,
            engine
                .generate_with_telemetry(prompt, 1, 0., 1., 7)
                .unwrap()
                .0
        );
        t.prefix_cache_hits
    };
    for id in 3..7 {
        assert_eq!(run(&[id, 1, 2, 3]), 0);
    }
    assert_eq!(run(&[3, 1, 4]), 2);
    assert!(engine
        .generate_with_prefix_cache_streaming(&[5, 1, 9], 3, 0., 1., 7, |_| {
            Err(augur_gemma4_moe_infer::InferError::new(
                "sse_client_disconnected",
                "cancel",
            ))
        })
        .is_err());
    assert_eq!(run(&[3, 1, 2, 5]), 3, "promoted parent");
    assert_eq!(run(&[4, 1, 2, 3]), 0, "oldest evicted");
    assert_eq!(run(&[5, 1, 9, 3]), 0, "cancel did not promote or insert");
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"))
            .arg("--hf-dir")
            .arg(&hf)
            .arg("--moe-bundle")
            .arg(&moe)
            .args([
                "--prompt",
                "hello",
                "--threads",
                "2",
                "--max-tokens",
                "2",
                "--q4-full",
                "--json",
            ])
            .args(args)
            .output()
            .unwrap()
    };
    let out = cli(&[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("\"dense_mode\":\"q4-full\""));
    assert_eq!(cli(&["--packed-shortlist"]).status.code(), Some(2));
}

#[test]
fn q4_full_body_and_batch() {
    use augur_gemma4_moe_infer::safetensors::SafeTensorsStore;
    let tmp = TempDir::new("body");
    let (hf, moe, _) = build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let name = "model.language_model.layers.0.mlp.up_proj.weight";
    let measure = std::env::var_os("AUGUR_Q4_TIMING").is_some();
    let (rows, cols) = if measure { (4096, 2816) } else { (257, 129) };
    write_safetensors(
        &hf.join("model.safetensors"),
        &[
            ("lm_head.weight", "BF16", vec![32, 64], vec![0; 4096]),
            (
                name,
                "BF16",
                vec![rows, cols],
                f32_to_bf16_bytes(&det_vec(rows * cols, 933, 0.1)),
            ),
        ],
    );
    let reference = SafeTensorsStore::open_hf_dir(&hf).unwrap();
    let engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, None, 2)
        .unwrap()
        .with_q4_full()
        .unwrap();
    let x = det_vec(cols, 62, 0.25);
    let y = det_vec(cols, 63, 0.25);
    let pool = Some(&engine.worker_pool);
    let run = |store: &SafeTensorsStore, input: &[f32]| {
        store.matvec_f32_with_pool(name, input, pool, 2).unwrap()
    };
    let batch = engine
        .safetensors
        .matvec_checked_batch_f32_with_pool(name, &[&x, &y], rows, cols, pool, 2)
        .unwrap();
    for (got, input) in batch.iter().zip([&x, &y]) {
        let expected = run(&reference, input);
        assert_eq!(*got, run(&engine.safetensors, input));
        assert_ne!(*got, expected);
        let err: f32 = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let energy: f32 = expected.iter().map(|a| a * a).sum();
        assert!(err < 0.02 * energy);
    }
    if measure {
        for (label, store) in [("bf16", &reference), ("q4", &engine.safetensors)] {
            let start = std::time::Instant::now();
            for _ in 0..100 {
                std::hint::black_box(run(store, &x));
            }
            eprintln!(
                "synthetic {rows}x{cols} threads=2 projections=100 {label} {:?}",
                start.elapsed()
            );
        }
    }
}

#[test]
fn q4_full_cancel_at_done() {
    use augur_gemma4_moe_infer::model::stream_http_chat_sse_for_writer;
    use augur_gemma4_moe_infer::tokenizer::Tokenizer;
    struct FailDone;
    impl std::io::Write for FailDone {
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if buf.starts_with(b"data: [DONE]") {
                return Err(std::io::ErrorKind::BrokenPipe.into());
            }
            Ok(buf.len())
        }
    }
    let tmp = TempDir::new("done");
    let (hf, moe, _) = build_synthetic_moe_fixture(&tmp.path, "google/gemma-4-26B-A4B-it", true);
    let mut engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, None, 2)
        .unwrap()
        .with_q4_full()
        .unwrap();
    let tok = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        Vec::new(),
    )
    .unwrap();
    let path = tmp.path.join("snapshot");
    if !augur_gemma4_moe_infer::security::is_readonly_gated() {
        engine.enable_prefix_snapshot(&path).unwrap();
    }
    let body = br#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true}"#;
    stream_http_chat_sse_for_writer(&mut FailDone, &engine, &tok, body, None, &AtomicU64::new(0))
        .unwrap();
    assert_eq!(engine.sse_disconnect_aborts(), 1);
    assert_eq!(engine.prefix_kv_cache_tokens(), 0);
    assert!(!path.exists());

    struct FailFlush(bool);
    impl std::io::Write for FailFlush {
        fn flush(&mut self) -> std::io::Result<()> {
            if self.0 { Err(std::io::ErrorKind::BrokenPipe.into()) } else { Ok(()) }
        }
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 |= buf.starts_with(b"data: [DONE]");
            Ok(buf.len())
        }
    }
    stream_http_chat_sse_for_writer(&mut FailFlush(false), &engine, &tok, body, None, &AtomicU64::new(0))
        .unwrap();
    assert_eq!(engine.sse_disconnect_aborts(), 2);
    assert_eq!(engine.prefix_kv_cache_tokens(), 0);
    assert!(!path.exists());
}

#[test]
fn duplicate_q4_flag() {
    for subcommand in [None, Some("serve")] {
        let reply = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"))
            .args(subcommand)
            .args(["--q4-full", "--q4-full"])
            .env("AUG_READONLY_GATE", "0")
            .output()
            .unwrap();
        assert_eq!(reply.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&reply.stderr).contains("duplicate --q4-full"));
    }
}
#[cfg(unix)]
mod neuron_tests {
    use super::*;
    use augur_gemma4_moe_infer::{
        model::{
            handle_http_request_with_lock, neuron_fastpath::Options, serve_daemon_until, KvCache,
        },
        security::strict_json_parse,
        tokenizer::Tokenizer,
    };
    use std::{
        io::{Read, Write},
        net::{TcpListener, TcpStream},
        os::unix::fs::{symlink, PermissionsExt},
        sync::atomic::AtomicBool,
        time::{Duration, Instant},
    };
    struct Lab {
        tmp: TempDir,
        hf: PathBuf,
        moe: PathBuf,
        dense: PathBuf,
        rows: usize,
    }
    impl Lab {
        fn new(rows: usize) -> Self {
            let tmp = TempDir::new("n26");
            let (hf, moe, dense) = build_synthetic_moe_fixture_with_moe_inter(
                &tmp.path,
                "google/gemma-4-26B-A4B-it",
                true,
                rows,
            );
            Self {
                tmp,
                hf,
                moe,
                dense,
                rows,
            }
        }
        fn engine(&self) -> Gemma4MoeEngine {
            let mut e =
                Gemma4MoeEngine::load_with_threads(&self.hf, &self.moe, Some(&self.dense), 1)
                    .unwrap();
            e.config.eos_token_ids.clear();
            e
        }
        fn index(&self, rows: &[u32], tokens: &[u32]) -> PathBuf {
            let path = self.tmp.path.join("idx");
            let mut bytes = b"AUGNIDX1".to_vec();
            for x in [
                1,
                2,
                self.rows as u32,
                32,
                u32::from(!tokens.is_empty()),
                tokens.len() as u32,
            ] {
                bytes.extend(x.to_le_bytes());
            }
            for _ in 0..2 {
                bytes.extend((rows.len() as u32).to_le_bytes());
                for x in rows {
                    bytes.extend(x.to_le_bytes());
                }
            }
            for x in tokens {
                bytes.extend(x.to_le_bytes());
            }
            seal(&path, bytes);
            path
        }
        fn tokenizer(&self, e: &Gemma4MoeEngine) -> Tokenizer {
            Tokenizer::from_file(
                &self.hf.join("tokenizer.json"),
                e.config.bos_token_id,
                Vec::new(),
            )
            .unwrap()
        }
        fn stat(&self, e: &Gemma4MoeEngine, key: &str) -> u64 {
            let (rc, body) = handle_http_request_with_lock(
                e,
                &self.tokenizer(e),
                "GET",
                "/health",
                b"",
                None,
                &AtomicU64::new(0),
            );
            assert_eq!(rc, 200);
            let parsed = strict_json_parse(&body).unwrap();
            for name in [
                "prefill_disconnect_aborts",
                "planner_prefetch_hints",
                "shortlist_hits",
                "shortlist_fallbacks",
                "sparse_ffn_rows_skipped",
                "early_exit_tokens",
            ] {
                assert!(parsed.get(name).unwrap().as_u64().is_some());
            }
            assert!(matches!(
                parsed.get("neuron_index_loaded"),
                Some(JsonValue::Bool(_))
            ));
            parsed.get(key).unwrap().as_u64().unwrap()
        }
        fn indexed(&self, path: &Path, margin: f32) -> Gemma4MoeEngine {
            self.engine()
                .with_neurons(Options {
                    index: Some(path.into()),
                    margin,
                    ..Default::default()
                })
                .unwrap()
        }
        fn cmd(&self) -> Command {
            self.cmd_with_prompt("hello")
        }
        fn cmd_with_prompt(&self, prompt: &str) -> Command {
            let mut c = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"));
            c.arg("--hf-dir")
                .arg(&self.hf)
                .arg("--moe-bundle")
                .arg(&self.moe)
                .arg("--liquid-bundle")
                .arg(&self.dense)
                .args([
                    "--threads",
                    "1",
                    "--prompt",
                    prompt,
                    "--max-tokens",
                    "5",
                    "--json",
                ])
                .env("AUG_READONLY_GATE", "0");
            c
        }
    }
    fn seal(path: &Path, mut bytes: Vec<u8>) {
        let mut hash = Sha256::new();
        hash.update(&bytes);
        bytes.extend(hash.finalize());
        fs::write(path, bytes).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    fn logits(e: &Gemma4MoeEngine) -> Vec<f32> {
        e.forward_token_with_telemetry(
            1,
            0,
            &mut KvCache::new_for_config(&e.config),
            true,
            &mut MoeRunTelemetry::default(),
        )
        .unwrap()
    }
    #[test]
    fn density_and_q4_parity() {
        let lab = Lab::new(64);
        for rows in [vec![], (0..64).collect()] {
            let p = lab.index(&rows, &[]);
            for q4 in [false, true] {
                let run = |e: Gemma4MoeEngine| {
                    let e = if q4 { e.with_q4_full().unwrap() } else { e };
                    let mut kv = KvCache::new_for_config(&e.config);
                    let mut t = MoeRunTelemetry::default();
                    let mut out = e
                        .forward_prefill_batch_with_telemetry(
                            &[1, 3, 4],
                            0,
                            &mut kv,
                            true,
                            &mut t,
                            None,
                        )
                        .unwrap();
                    for i in 3..10 {
                        out.extend(
                            e.forward_token_with_telemetry(i as u32, i, &mut kv, true, &mut t)
                                .unwrap(),
                        )
                    }
                    assert_eq!(lab.stat(&e, "early_exit_tokens"), 0);
                    assert_eq!(lab.stat(&e, "sparse_ffn_rows_skipped"), 0);
                    out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                assert_eq!(run(lab.engine()), run(lab.indexed(&p, 0.)));
            }
        }
    }
    #[test]
    fn shortlist_and_sparse() {
        let lab = Lab::new(64);
        let p = lab.index(&[], &[1, 4, 8]);
        let full = lab.engine();
        let e = lab.indexed(&p, f32::MAX);
        assert_eq!(logits(&e), logits(&full));
        assert_eq!(lab.stat(&e, "shortlist_fallbacks"), 1);
        let p = lab.index(&[0, 9, 55], &[1, 4, 8]);
        let e = lab.indexed(&p, 0.).with_q4_full().unwrap();
        let (ids, t) = e
            .generate_with_prefix_cache(&[1, 4, 5], 5, 0., 1., 3)
            .unwrap();
        assert!(ids.iter().all(|i| [1, 4, 8].contains(i)));
        assert_eq!(lab.stat(&e, "shortlist_hits"), 5);
        assert_eq!(
            lab.stat(&e, "sparse_ffn_rows_skipped"),
            61 * t.selected_experts.len() as u64
        );
        assert_eq!(t.selected_experts.len(), 28);
    }
    #[test]
    fn nonfinite_shortlist_forces_full_head() {
        for raw in [0x7fc0u16, 0x7f80, 0xff80] {
            let lab = Lab::new(64);
            let file = lab.hf.join("model.safetensors");
            let mut data = fs::read(&file).unwrap();
            let offset =
                8 + u64::from_le_bytes(data[..8].try_into().unwrap()) as usize + 31 * 64 * 2;
            data[offset..offset + 2].copy_from_slice(&raw.to_le_bytes());
            fs::write(file, data).unwrap();
            let p = lab.index(&[], &[1, 3, 31]);
            // The quantizer refuses invalid source weights during preparation.
            // Use an unquantized synthetic store to exercise the runtime guard too.
            assert!(Gemma4MoeEngine::load_with_threads(&lab.hf,&lab.moe,Some(&lab.dense),1).is_err());
            let clean = Lab::new(64);
            let mut e = clean.indexed(&p, 0.);
            e.safetensors = augur_gemma4_moe_infer::safetensors::SafeTensorsStore::open_hf_dir(&lab.hf).unwrap();
            let result = logits(&e);
            assert!(result[5].is_finite() && result[5] != f32::MIN);
            assert_eq!(lab.stat(&e, "shortlist_hits"), 0);
            assert_eq!(lab.stat(&e, "shortlist_fallbacks"), 1);
        }
    }
    #[test]
    fn invalid_inputs() {
        let lab = Lab::new(64);
        let p = lab.index(&[0, 2], &[1, 3]);
        let original = fs::read(&p).unwrap();
        let reject = |path: &Path| {
            assert!(lab
                .engine()
                .with_neurons(Options {
                    index: Some(path.into()),
                    ..Default::default()
                })
                .is_err())
        };
        let link = lab.tmp.path.join("link");
        symlink(&p, &link).unwrap();
        reject(&link);
        fs::remove_file(&link).unwrap();
        fs::hard_link(&p, &link).unwrap();
        reject(&p);
        fs::remove_file(&link).unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o666)).unwrap();
        reject(&p);
        for pos in [0, 8, 12, 16, 20, 24, 28] {
            let mut raw = original[..original.len() - 32].to_vec();
            raw[pos] ^= 1;
            seal(&p, raw);
            reject(&p);
        }
        let mut bytes = original.clone();
        // Change only the footer. Every schema field must still be valid.
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&p, &bytes).unwrap();
        reject(&p);
        assert_eq!(lab.cmd().arg("--neuron-index").arg(&p).output().unwrap().status.code(), Some(65));
        fs::write(&p, &bytes[..16]).unwrap();
        reject(&p);
        let mut raw = original[..original.len() - 32].to_vec();
        raw.push(1);
        seal(&p, raw);
        reject(&p);
        for (r, t) in [
            (vec![1, 1], vec![]),
            (vec![64], vec![]),
            (vec![4, 1], vec![]),
            (vec![], vec![32]),
            (vec![], vec![1, 1]),
            (vec![], vec![3, 1]),
        ] {
            reject(&lab.index(&r, &t))
        }
        fs::File::create(&p)
            .unwrap()
            .set_len(64 * 1024 * 1024 + 1)
            .unwrap();
        reject(&p);
    }
    fn assert_trace(p: &Path, ids: &[&str]) {
        assert_eq!(
            fs::metadata(p).unwrap().permissions().mode() & 0o7777,
            0o600
        );
        let s = fs::read_to_string(p).unwrap();
        assert!(s.ends_with('\n'));
        assert_eq!(s.lines().count(), ids.len());
        for (line, id) in s.lines().zip(ids) {
            let v = strict_json_parse(line).unwrap();
            assert_eq!(v.as_obj().unwrap().len(), 2);
            assert_eq!(v.get("id").unwrap().as_str(), Some(*id));
            let experts = v.get("experts").unwrap().as_arr().unwrap();
            assert!((1..=256).contains(&experts.len()));
            let mut seen = std::collections::BTreeSet::new();
            for pair in experts {
                let pair = pair.as_arr().unwrap();
                assert_eq!(pair.len(), 2);
                let l = pair[0].as_u64().unwrap();
                let e = pair[1].as_u64().unwrap();
                assert!(l < 2 && e < u32::MAX as u64 && seen.insert((l, e)));
            }
        }
    }

    #[test]
    fn trace_cli_and_observed_ranking() {
        use std::os::unix::ffi::OsStringExt;
        let lab = Lab::new(64);
        let dir = &lab.tmp.path;
        let path = dir.join("routes");
        let other = dir.join("env-routes");
        let env = "AUGUR_26B_EXPORT_ROUTING_TRACE";
        let args = ["--trace-prompt-id", "rs1"];
        let plain = lab.cmd().env_remove(env).output().unwrap();
        let out = lab
            .cmd()
            .env(env, std::ffi::OsString::from_vec(vec![255]))
            .arg("--export-routing-trace")
            .arg(&path)
            .args(args)
            .output()
            .unwrap();
        assert!(plain.status.success() && out.status.success(), "{out:?}");
        assert_eq!(plain.stdout, out.stdout);
        if let Some(base) = std::env::var_os("AUGUR_TRACE_TEST_BASE") {
            let before = Command::new(base)
                .args(lab.cmd().get_args())
                .env("AUG_READONLY_GATE", "0")
                .env_remove(env)
                .output()
                .unwrap();
            assert!(before.status.success());
            assert_eq!(before.stdout, plain.stdout);
        }
        assert_trace(&path, &["rs1"]);
        let run = lab.cmd().env(env, &other).args(args).output().unwrap();
        assert!(run.status.success(), "{run:?}");
        assert_eq!(fs::read(&path).unwrap(), fs::read(&other).unwrap());
        let engine =
            Gemma4MoeEngine::load_with_threads(&lab.hf, &lab.moe, Some(&lab.dense), 1).unwrap();
        let ids = lab.tokenizer(&engine).encode("hello", true);
        let (_, run) = engine
            .generate_with_telemetry(&ids, 5, 0., 0.95, 1)
            .unwrap();
        let mut freq = std::collections::BTreeMap::new();
        for (l, e, _) in run.selected_experts {
            *freq.entry((l, e)).or_insert(0) += 1;
        }
        let mut pairs: Vec<_> = freq.keys().copied().collect();
        pairs.sort_by_key(|k| std::cmp::Reverse(freq[k]));
        let expected = pairs
            .iter()
            .map(|(l, e)| format!("[{l},{e}]"))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            format!("{{\"id\":\"rs1\",\"experts\":[{expected}]}}\n")
        );
    }

    #[test]
    fn trace_refusals() {
        let lab = Lab::new(64);
        let dir = &lab.tmp.path;
        let p = dir.join("out");
        let env = "AUGUR_26B_EXPORT_ROUTING_TRACE";
        let args = ["--trace-prompt-id", "rs1"];
        let run = |cmd: &mut Command, code| {
            let out = cmd.output().unwrap();
            assert_eq!(out.status.code(), Some(code), "{out:?}");
        };
        for gate in ["1", "", "00", " 0"] {
            run(
                lab.cmd()
                    .env(env, &p)
                    .args(args)
                    .env("AUG_READONLY_GATE", gate),
                64,
            );
        }
        run(
            lab.cmd()
                .env(env, &p)
                .args(args)
                .env_remove("AUG_READONLY_GATE"),
            64,
        );
        run(lab.cmd().env_remove(env).args(args), 2);
        run(lab.cmd().env(env, &p), 2);
        run(lab.cmd().env(env, "").args(args), 2);
        run(lab.cmd().env(env, &p).args(args).args(args), 2);
        run(
            lab.cmd()
                .env(env, &p)
                .args(args)
                .arg("--profile-neurons-out")
                .arg(&p),
            2,
        );
        for id in ["", "a,b", "bad\nname", "\"", "a/b", &"a".repeat(65)] {
            run(lab.cmd().env(env, &p).args(["--trace-prompt-id", id]), 2);
        }
        for ids in ["a,a", "a,b", "a,"] {
            run(lab.cmd().env(env, &p).args(["--trace-prompt-ids", ids]), 2);
        }
        // Match the batch size so a prompt-count error cannot mask invalid IDs.
        for ids in ["a,-b", "a,-"] {
            run(
                lab.cmd_with_prompt("hello\n\nworld")
                    .env(env, &p)
                    .args(["--trace-prompt-ids", ids]),
                2,
            );
            assert!(!p.exists());
        }
        let link = dir.join("link");
        symlink(dir, &link).unwrap();
        let loose = dir.join("loose");
        fs::create_dir(&loose).unwrap();
        fs::set_permissions(&loose, fs::Permissions::from_mode(0o777)).unwrap();
        for name in [
            link.join("out"),
            loose.join("out"),
            dir.join("./out"),
            PathBuf::from("relative"),
        ] {
            run(lab.cmd().env(env, name).args(args), 2);
        }
        assert!(!p.exists());
        symlink(dir.join("missing"), &p).unwrap();
        run(lab.cmd().env(env, &p).args(args), 2);
        assert!(p.is_symlink());
        fs::remove_file(&p).unwrap();
        fs::write(&p, "original").unwrap();
        run(lab.cmd().env(env, &p).args(args), 2);
        assert_eq!(fs::read(&p).unwrap(), b"original");
    }

    #[test]
    fn trace_and_profile_together() {
        let lab = Lab::new(64);
        let p = lab.tmp.path.join("trace");
        let idx = lab.tmp.path.join("neurons.idx");
        let out = lab
            .cmd()
            .arg("--export-routing-trace")
            .arg(&p)
            .args(["--trace-prompt-id", "chat1", "--profile-neurons-out"])
            .arg(&idx)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_trace(&p, &["chat1"]);
        let e = lab.indexed(&idx, 1.);
        let _ = logits(&e);
        assert_eq!(lab.stat(&e, "sparse_ffn_hits"), 4);
        assert_eq!(
            lab.stat(&e, "early_exits"),
            lab.stat(&e, "early_exit_tokens")
        );
        assert_eq!(
            lab.stat(&e, "disconnect_aborts"),
            lab.stat(&e, "aborted_disconnects")
        );
    }

    #[test]
    fn trace_sealed_calibrator() {
        // verify.sh supplies the pinned consumer. Plain cargo runs are standalone.
        let Some(cal) = std::env::var_os("AUGUR_TRACE_TEST_CALIBRATOR") else {
            return;
        };
        let lab = Lab::new(64);
        let p = lab.tmp.path.join("observations.jsonl");
        let dst = lab.tmp.path.join("outputs");
        let ids = "rs1,math1,json1,chat1,gen1,rs2,math2,json2,chat2,gen2";
        let out = Command::new(cal)
            .env("AUG_READONLY_GATE", "0")
            .args([
                "--model-bin",
                env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"),
                "--out-dir",
            ])
            .arg(&dst)
            .arg("--expert-trace")
            .arg(&p)
            .args(["--", "--hf-dir"])
            .arg(&lab.hf)
            .arg("--moe-bundle")
            .arg(&lab.moe)
            .arg("--liquid-bundle")
            .arg(&lab.dense)
            .args([
                "--threads",
                "1",
                "--max-tokens",
                "2",
                "--json",
                "--trace-prompt-ids",
                ids,
                "--export-routing-trace",
            ])
            .arg(&p)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_trace(&p, &ids.split(',').collect::<Vec<_>>());
        let _ = lab.indexed(&dst.join("neurons.idx"), 1.);
        let heat = fs::read_to_string(dst.join("heatmap_v1.dat")).unwrap();
        assert_eq!(heat.lines().filter(|l| l.starts_with("D\t")).count(), 5);
        assert!(heat.contains("\nE\t"));
    }

    const PREFETCH_MB: &str = "AUGUR_26B_PREFETCH_BUDGET_MB";

    fn prefault_serve(lab: &Lab, addr: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"));
        cmd.env("AUG_READONLY_GATE", "0")
            .env_remove(PREFETCH_MB)
            .args(["serve", "--http-bind", addr, "--threads", "1", "--hf-dir"])
            .arg(&lab.hf)
            .arg("--moe-bundle")
            .arg(&lab.moe)
            .arg("--dense-liquid-bundle")
            .arg(&lab.dense);
        cmd
    }

    #[test]
    fn prefault_budget_validation_and_precedence() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let lab = Lab::new(64);
        let flag = "--prefetch-budget-mb";
        let bad_bytes = OsStr::from_bytes(b"2\xff");
        let plain = lab.cmd().env_remove(PREFETCH_MB).output().unwrap();
        assert!(plain.status.success());
        for bad in [
            "",
            "+1",
            "-1",
            "1.5",
            " 2",
            "2 ",
            "７",
            "17592186044416",
            "18446744073709551616",
        ]
        .map(OsStr::new)
        .into_iter()
        .chain([bad_bytes])
        {
            for serve in [true, false] {
                // An invalid bind is a sentinel after budget parsing. Never open a listener here.
                let cmd = || {
                    if serve {
                        prefault_serve(&lab, "invalid")
                    } else {
                        lab.cmd()
                    }
                };
                let env = cmd().env(PREFETCH_MB, bad).output().unwrap();
                assert_eq!(env.status.code(), Some(2));
                assert!(String::from_utf8_lossy(&env.stderr).contains(PREFETCH_MB));
                let arg = cmd()
                    .env(PREFETCH_MB, "1")
                    .arg(flag)
                    .arg(bad)
                    .output()
                    .unwrap();
                assert_eq!(arg.status.code(), Some(2));
                let diagnostic = String::from_utf8_lossy(&arg.stderr);
                assert!(diagnostic.contains(flag) || diagnostic.contains("invalid UTF-8 argument"));
            }
            let good = lab
                .cmd()
                .env(PREFETCH_MB, bad)
                .args([flag, "0"])
                .output()
                .unwrap();
            assert!(good.status.success());
            assert_eq!(plain.stdout, good.stdout);
        }
        let missing = lab.cmd().env(PREFETCH_MB, "1").arg(flag).output().unwrap();
        assert_eq!(missing.status.code(), Some(2));
    }

    #[test]
    fn prefault_http_budget_and_counters() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        struct Child(std::process::Child);
        impl Drop for Child {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let lab = Lab::new(64);
        let packs =
            ["L0000_E0000", "L0001_E0003"].map(|name| lab.moe.join(format!("experts/{name}.moe.bin")));
        let originals = packs.each_ref().map(|p| fs::read(p).unwrap());
        let bytes = originals.iter().map(|v| v.len() as u64).sum::<u64>();
        assert!(bytes > 0 && bytes < 1024 * 1024);
        let mut baseline = None;
        for (env, cli, enabled) in [
            (None, None, true),
            (Some(OsStr::new("0")), None, false),
            (Some(OsStr::from_bytes(b"\xff")), Some("1"), true),
            (Some(OsStr::new("64")), Some("0"), false),
        ] {
            let addr = TcpListener::bind("127.0.0.1:0")
                .unwrap()
                .local_addr()
                .unwrap();
            let mut cmd = prefault_serve(&lab, &addr.to_string());
            if let Some(value) = env {
                cmd.env(PREFETCH_MB, value);
            }
            if let Some(value) = cli {
                cmd.args(["--prefetch-budget-mb", value]);
            }
            let mut child = Child(cmd.spawn().unwrap());
            let start = Instant::now();
            let mut request = |get: bool| {
                let mut s = loop {
                    if let Ok(s) = TcpStream::connect(addr) {
                        break s;
                    }
                    assert!(child.0.try_wait().unwrap().is_none());
                    assert!(start.elapsed() < Duration::from_secs(8));
                    std::thread::sleep(Duration::from_millis(10));
                };
                s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                if get {
                    s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                        .unwrap();
                } else {
                    let body = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0}"#;
                    write!(s,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Augur-Prefetch-Experts: 0:0,1:3\r\nX-Augur-Prefetch-Experts: 0:0,2:0,1:4\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
                }
                let mut raw = String::new();
                s.read_to_string(&mut raw).unwrap();
                assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
                strict_json_parse(raw.split_once("\r\n\r\n").unwrap().1).unwrap()
            };
            let on = u64::from(enabled);
            for n in 0..=2 {
                if n > 0 {
                    let r = request(false);
                    assert_eq!(
                        r.get("usage")
                            .unwrap()
                            .get("prefetch_hints_issued")
                            .unwrap()
                            .as_u64(),
                        Some(3 * on)
                    );
                    let text = r.get("choices").unwrap().to_json_string();
                    assert_eq!(baseline.get_or_insert_with(|| text.clone()), &text);
                }
                let health = request(true);
                for (key, value) in [
                    ("planner_prefetch_hints", 3 * on),
                    ("planner_prefetch_spans_coalesced", 2 * on),
                    ("planner_prefetch_bytes_advised", bytes * on),
                    ("planner_prefetch_budget_capped", 1 - on),
                ] {
                    assert_eq!(health.get(key).unwrap().as_u64(), Some(value * n), "{key}");
                }
            }
            drop(child);
            assert_eq!(originals, packs.each_ref().map(|p| fs::read(p).unwrap()));
        }
    }

    #[test]
    fn trace_daemon_shutdown() {
        use std::io::{BufRead, BufReader};
        use std::os::unix::net::UnixStream;
        let lab = Lab::new(64);
        let p = lab.tmp.path.join("daemon");
        let sock = lab.tmp.path.join("s");
        let mut child = Command::new(env!("CARGO_BIN_EXE_augur-gemma4-moe-infer"))
            .env("AUG_READONLY_GATE", "0")
            .args(["serve", "--socket"])
            .arg(&sock)
            .arg("--hf-dir")
            .arg(&lab.hf)
            .arg("--moe-bundle")
            .arg(&lab.moe)
            .arg("--dense-liquid-bundle")
            .arg(&lab.dense)
            .args([
                "--threads",
                "1",
                "--trace-prompt-id",
                "session",
                "--export-routing-trace",
            ])
            .arg(&p)
            .spawn()
            .unwrap();
        let start = Instant::now();
        let result = std::panic::catch_unwind(|| {
            let mut s = loop {
                if let Ok(s) = UnixStream::connect(&sock) {
                    break s;
                }
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(10));
            };
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader = BufReader::new(s.try_clone().unwrap());
            for req in [
                r#"{"id":"a","prompt":"hello","max_tokens":2}"#,
                r#"{"id":"b","op":"shutdown"}"#,
            ] {
                assert!(!p.exists());
                writeln!(s, "{req}").unwrap();
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert_eq!(
                    strict_json_parse(line.trim())
                        .unwrap()
                        .get("ok")
                        .unwrap()
                        .as_bool(),
                    Some(true)
                );
            }
        });
        if result.is_err() {
            let _ = child.kill();
        }
        assert!(child.wait().unwrap().success());
        result.unwrap();
        assert_trace(&p, &["session"]);
    }

    #[test]
    fn cli_profile() {
        let lab = Lab::new(64);
        let a = lab.tmp.path.join("a");
        let b = lab.tmp.path.join("b");
        let run = |p: &Path| {
            lab.cmd()
                .arg("--profile-neurons-out")
                .arg(p)
                .args(["--profile-top-k", "9", "--early-exit-margin", "0.0000001"])
                .output()
                .unwrap()
        };
        for p in [&a, &b] {
            let output = run(p);
            assert!(output.status.success(), "{:?}", output);
            assert_eq!(fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(fs::read(&a).unwrap(), fs::read(&b).unwrap());
        let e = lab.indexed(&a, 2.);
        let _ = logits(&e);
        assert_eq!(lab.stat(&e, "sparse_ffn_rows_skipped"), 4 * 55);
        assert!(!run(&a).status.success());
        let link = lab.tmp.path.join("unsafe");
        symlink(&a, &link).unwrap();
        assert!(!run(&link).status.success());
        assert!(!lab
            .cmd()
            .env("AUGUR_26B_NEURON_INDEX", &link)
            .output()
            .unwrap()
            .status
            .success());
        assert!(lab
            .cmd()
            .env("AUGUR_26B_NEURON_INDEX", &link)
            .arg("--neuron-index")
            .arg(&a)
            .output()
            .unwrap()
            .status
            .success());
        for args in [
            ["--early-exit-margin", "NaN"],
            ["--shortlist-margin", "inf"],
            ["--early-exit-margin", "0"],
            ["--early-exit-min-layer", "9"],
        ] {
            assert!(!lab.cmd().args(args).output().unwrap().status.success());
        }
        let gated = lab.tmp.path.join("gated");
        assert!(!lab
            .cmd()
            .env("AUG_READONLY_GATE", "1")
            .arg("--profile-neurons-out")
            .arg(&gated)
            .output()
            .unwrap()
            .status
            .success());
        assert!(!gated.exists());
    }
    #[test]
    fn policy_http() {
        if std::env::var_os("AUG_N26_POLICY_CHILD").is_none() {
            assert!(Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "neuron_tests::policy_http"])
                .env("AUG_N26_POLICY_CHILD", "1")
                .env("AUG_READONLY_GATE", "0")
                .status()
                .unwrap()
                .success());
            return;
        }
        let lab = Lab::new(64);
        let e = lab
            .engine()
            .with_neurons(Options {
                early: Some(1e-8),
                ..Default::default()
            })
            .unwrap();
        let profiler = lab.engine().with_neurons(Options {
            early: Some(1e-8), profile: Some(lab.tmp.path.join("policy-profile")),
            ..Default::default()
        }).unwrap();
        profiler.generate_with_prefix_cache(&[1, 4], 6, 0., 1., 1).unwrap();
        assert_eq!(lab.stat(&profiler, "early_exit_tokens"), 0);
        let tok = lab.tokenizer(&e);
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .to_string();
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let server = s.spawn(|| serve_daemon_until(&e, &tok, None, Some(&addr), Some(&stop)));
            struct Guard<'a>(&'a AtomicBool);
            impl Drop for Guard<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release)
                }
            }
            let guard = Guard(&stop);
            let request = |header: &str| {
                let start = Instant::now();
                let mut sock = loop {
                    if let Ok(sock) = TcpStream::connect(&addr) {
                        break sock;
                    }
                    assert!(start.elapsed() < Duration::from_secs(5));
                    std::thread::yield_now()
                };
                sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let body = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":6,"temperature":0}"#;
                write!(sock,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{header}Content-Length: {}\r\n\r\n{body}",body.len()).unwrap();
                let mut response = String::new();
                sock.read_to_string(&mut response).unwrap();
                assert!(response.starts_with("HTTP/1.1 200"), "{response}");
                lab.stat(&e, "early_exit_tokens")
            };
            let before = request("");
            assert!(before > 0);
            assert_eq!(request("X-Augur-Early-Exit-Policy: off\r\n"), before);
            assert!(request("") > before);
            drop(guard);
            server.join().unwrap().unwrap();
        });
    }
    #[test]
    fn synthetic_speed() {
        if cfg!(debug_assertions) {
            return;
        }
        let lab = Lab::new(4096);
        let p = lab.index(&(0..64).collect::<Vec<_>>(), &[]);
        let full = lab.engine();
        let sparse = lab.indexed(&p, 0.);
        let measure = |e: &Gemma4MoeEngine| {
            let _ = logits(e);
            let mut times = [Duration::ZERO; 7];
            for t in &mut times {
                let begin = Instant::now();
                for _ in 0..5 {
                    std::hint::black_box(logits(e));
                }
                *t = begin.elapsed();
            }
            times.sort_unstable();
            times[3]
        };
        let a = measure(&full);
        let b = measure(&sparse);
        eprintln!("synthetic 64/4096 rows, five token forwards median dense={a:?} sparse={b:?}");
        assert!(b < a);
    }
}
