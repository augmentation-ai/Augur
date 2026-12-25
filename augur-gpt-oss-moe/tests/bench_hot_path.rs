// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_gpt_oss_moe::kv_page::MemoryTrie;
use augur_gpt_oss_moe::model::{
    default_threads, GenerateOptions, GptOssEngine, GptOssKvCache,
    UNIFORM_O1_ACTIVE_BYTES_BUDGET,
};
use augur_gpt_oss_moe::mxfp4::encode_mxfp4_row;
use augur_gpt_oss_moe::security::sha256_bytes;
use augur_gpt_oss_moe::simd::{
    Q8VnniMatrix, ShortlistVocabQ8, WorkerPoolQ8, SHORTLIST_VOCAB_BUDGET,
};
use augur_gpt_oss_moe::tokenizer::Tokenizer;
use augur_gpt_oss_moe::{SCHEMA_GPT_OSS_EXPERT_PACK, SCHEMA_GPT_OSS_SHARD_MANIFEST};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct TempGuard(PathBuf);
impl TempGuard {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("augur_o1_bench_{tag}_{}_{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn push_f32_slice(buf: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn encode_mxfp4_mat(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for r in 0..rows {
        out.extend_from_slice(&encode_mxfp4_row(&vals[r * cols..(r + 1) * cols]).unwrap());
    }
    out
}

fn build_o1_bundle(dir: &Path, model_id: &str, vocab_size: usize, hidden_size: usize, num_experts: usize) {
    let num_layers = 2usize;
    let num_heads = 2usize;
    let num_kv = 2usize;
    let head_dim = hidden_size / num_heads;
    let inter = 32usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv * head_dim;

    let mut tok_vocab = String::from("{");
    for i in 0..vocab_size {
        let sep = if i == 0 { "" } else { "," };
        let tok = match i {
            0 => "<|endoftext|>".to_string(),
            1 => "hello".to_string(),
            2 => "world".to_string(),
            3 => "liquid".to_string(),
            4 => "shard".to_string(),
            _ => format!("t{i}"),
        };
        tok_vocab.push_str(&format!("{sep}\"{tok}\":{i}"));
    }
    tok_vocab.push('}');
    let tok_json = format!(
        r#"{{"model":{{"type":"BPE","vocab":{tok_vocab},"merges":[]}},"added_tokens":[{{"id":0,"content":"<|endoftext|>","special":true}}]}}"#
    );
    fs::write(dir.join("tokenizer.json"), &tok_json).unwrap();

    let cfg = format!(
        r#"{{"schema":"{SCHEMA_GPT_OSS_SHARD_MANIFEST}","config":{{"model_id":"{model_id}","license":"Apache-2.0","vocab_size":{vocab_size},"hidden_size":{hidden_size},"num_hidden_layers":{num_layers},"num_attention_heads":{num_heads},"num_key_value_heads":{num_kv},"head_dim":{head_dim},"intermediate_size":{inter},"num_local_experts":{num_experts},"num_experts_per_tok":2,"rms_norm_eps":1e-5,"swiglu_alpha":1.702,"swiglu_limit":7.0,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"has_sinks":false,"attention_bias":false,"router_bias":false,"expert_bias":false,"rope_theta":10000.0,"eos_token_ids":[0]}}}}"#
    );
    fs::write(dir.join("shard_manifest.json"), &cfg).unwrap();

    let mut dense = Vec::new();
    push_f32_slice(&mut dense, &det_vec(1, vocab_size * hidden_size, 0.05));
    push_f32_slice(&mut dense, &vec![1.0f32; hidden_size]);
    push_f32_slice(&mut dense, &det_vec(2, vocab_size * hidden_size, 0.05));
    for l in 0..num_layers {
        push_f32_slice(&mut dense, &vec![1.0f32; hidden_size]);
        push_f32_slice(&mut dense, &vec![1.0f32; hidden_size]);
        push_f32_slice(&mut dense, &det_vec(10 + l as u64, q_dim * hidden_size, 0.05));
        push_f32_slice(&mut dense, &det_vec(20 + l as u64, kv_dim * hidden_size, 0.05));
        push_f32_slice(&mut dense, &det_vec(30 + l as u64, kv_dim * hidden_size, 0.05));
        push_f32_slice(&mut dense, &det_vec(40 + l as u64, hidden_size * q_dim, 0.05));
        push_f32_slice(&mut dense, &det_vec(50 + l as u64, num_experts * hidden_size, 0.05));
    }
    fs::write(dir.join("dense_weights.bin"), &dense).unwrap();

    fs::create_dir_all(dir.join("experts")).unwrap();
    let mut entries = Vec::new();
    let mut sums = format!("{}  shard_manifest.json\n{}  dense_weights.bin\n{}  tokenizer.json\n",
        sha256_bytes(cfg.as_bytes()),
        sha256_bytes(&dense),
        sha256_bytes(tok_json.as_bytes()),
    );
    for l in 0..num_layers {
        for e in 0..num_experts {
            let rel = format!("experts/l{l}_e{e}.agpx");
            let gate = encode_mxfp4_mat(&det_vec((l * 100 + e + 1) as u64, inter * hidden_size, 0.05), inter, hidden_size);
            let up = encode_mxfp4_mat(&det_vec((l * 100 + e + 2) as u64, inter * hidden_size, 0.05), inter, hidden_size);
            let down = encode_mxfp4_mat(&det_vec((l * 100 + e + 3) as u64, hidden_size * inter, 0.05), hidden_size, inter);
            let mut blob = Vec::new();
            blob.extend_from_slice(b"AGPXF401");
            blob.extend_from_slice(&gate);
            blob.extend_from_slice(&up);
            blob.extend_from_slice(&down);
            let sha = sha256_bytes(&blob);
            fs::write(dir.join(&rel), &blob).unwrap();
            sums.push_str(&format!("{sha}  {rel}\n"));
            entries.push(format!(r#"{{"layer":{l},"expert":{e},"rel_path":"{rel}","byte_len":{},"sha256":"{sha}"}}"#, blob.len()));
        }
    }
    let idx = format!(r#"{{"schema":"{SCHEMA_GPT_OSS_EXPERT_PACK}","experts":[{}]}}"#, entries.join(","));
    fs::write(dir.join("experts_index.json"), &idx).unwrap();
    sums.push_str(&format!("{}  experts_index.json\n", sha256_bytes(idx.as_bytes())));
    fs::write(dir.join("SHA256SUMS"), sums).unwrap();
}

#[test]
fn bench_o1_o1_vnni_slice_parity_and_cold_warm_ttft() {
    assert_eq!(default_threads(), 8.min(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)));

    // 1. Verify Q8VnniMatrix VNNI + ShortlistVocabQ8 shortlist O(1) decoupling across 4096 vs 8192 vocab.
    let h = 64usize;
    let x = det_vec(77, h, 1.0);
    let pool = WorkerPoolQ8::new(default_threads());
    let mut small_bytes = Vec::new();
    push_f32_slice(&mut small_bytes, &det_vec(88, SHORTLIST_VOCAB_BUDGET * h, 0.25));
    let mut large_bytes = Vec::new();
    push_f32_slice(&mut large_bytes, &det_vec(88, (SHORTLIST_VOCAB_BUDGET * 2) * h, 0.25));

    let vocab_small = ShortlistVocabQ8::from_f32_bytes(&small_bytes, SHORTLIST_VOCAB_BUDGET, h).unwrap();
    let vocab_large = ShortlistVocabQ8::from_f32_bytes(&large_bytes, SHORTLIST_VOCAB_BUDGET * 2, h).unwrap();
    let (logits_s, active_s) = vocab_small.shortlist_logits(&x, &[0], &pool, default_threads());
    let (logits_l, active_l) = vocab_large.shortlist_logits(&x, &[0], &pool, default_threads());
    assert_eq!(logits_s.len(), SHORTLIST_VOCAB_BUDGET);
    assert_eq!(logits_l.len(), SHORTLIST_VOCAB_BUDGET * 2);
    assert!(active_l <= active_s + vocab_large.centroids.byte_size() + 4096);

    // 1b. P1-2: Reserve EOS rows before shortlist cutoff even when final EOS cluster is lowest-ranked.
    let eos_vocab = 8192usize;
    let eos_row = eos_vocab - 1;
    let mut eos_bytes = Vec::with_capacity(eos_vocab * h * 4);
    for r in 0..eos_vocab {
        let scale = if r == eos_row {
            4.0f32
        } else if r >= eos_vocab - 64 {
            -2.0f32
        } else {
            0.5f32
        };
        for &xv in &x {
            let v = xv * scale;
            eos_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let vocab_eos = ShortlistVocabQ8::from_f32_bytes(&eos_bytes, eos_vocab, h).unwrap();
    let (eos_logits, _) = vocab_eos.shortlist_logits(&x, &[eos_row as u32], &pool, default_threads());
    assert!(
        eos_logits[eos_row] > 1.0,
        "reserved EOS row {} must be evaluated, got {}",
        eos_row,
        eos_logits[eos_row]
    );

    // 1c. P2-2: Verify persistent WorkerPoolQ8 reuses OS worker ThreadIds across consecutive calls.
    let seen_a = std::sync::Mutex::new(std::collections::HashSet::new());
    let seen_b = std::sync::Mutex::new(std::collections::HashSet::new());
    pool.parallel_for(256, 8, |_, _| {
        seen_a.lock().unwrap().insert(std::thread::current().id());
    });
    pool.parallel_for(256, 8, |_, _| {
        seen_b.lock().unwrap().insert(std::thread::current().id());
    });
    let set_a = seen_a.into_inner().unwrap();
    let set_b = seen_b.into_inner().unwrap();
    assert!(
        set_a.intersection(&set_b).count() >= 1 && set_a.len() <= 8 && set_b.len() <= 8,
        "persistent WorkerPoolQ8 must reuse worker threads"
    );

    // 1d. P1-5: Worker panic must unwind cleanly without hanging and pool must remain reusable.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.parallel_for(256, 8, |start, _| {
            if start > 0 {
                panic!("synthetic worker panic");
            }
        });
    }));
    assert!(panic_res.is_err(), "worker panic must propagate to caller");
    let sum = std::sync::atomic::AtomicUsize::new(0);
    pool.parallel_for(256, 8, |start, end| {
        sum.fetch_add(end - start, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(sum.load(std::sync::atomic::Ordering::Relaxed), 256);

    // 2. Compare smaller stored pack vs larger stored pack on full GptOssEngine O(1) O(1) VNNI slice decode.
    let td_small = TempGuard::new("small");
    let td_large = TempGuard::new("large");
    build_o1_bundle(&td_small.0, "openai/gpt-oss-20b", 4096, 64, 4);
    build_o1_bundle(&td_large.0, "openai/gpt-oss-120b", 8192, 64, 8);

    let eng_small = GptOssEngine::open_bundle(&td_small.0).unwrap();
    let eng_large = GptOssEngine::open_bundle(&td_large.0).unwrap();
    let tok = Tokenizer::from_json_path(&td_large.0.join("tokenizer.json")).unwrap();

    let mut kv_s = GptOssKvCache::new(eng_small.config.num_hidden_layers);
    let mut kv_l = GptOssKvCache::new(eng_large.config.num_hidden_layers);
    let (_, tel_s) = eng_small.forward_step_liquid_o1(1, &mut kv_s, default_threads()).unwrap();
    let (_, tel_l) = eng_large.forward_step_liquid_o1(1, &mut kv_l, default_threads()).unwrap();

    assert!(tel_s.active_bytes_per_token > 0);
    assert!(tel_l.active_bytes_per_token > 0);
    assert!(tel_l.active_bytes_per_token <= UNIFORM_O1_ACTIVE_BYTES_BUDGET);
    // Despite 2x vocab & 2x experts stored on disk, active_bytes_per_token stays O(1) constant parity.
    assert!(
        tel_l.active_bytes_per_token <= tel_s.active_bytes_per_token + 65_536,
        "small={} large={}",
        tel_s.active_bytes_per_token,
        tel_l.active_bytes_per_token
    );

    // 3. Measure 120B cold vs warm TTFT + hot-path tok/s + non-zero streamed output + speculative parity.
    let opts = GenerateOptions {
        max_tokens: 8,
        threads: default_threads(),
        temperature: 0.0,
        top_p: 1.0,
        seed: 1,
    };
    let t_small = Instant::now();
    let out_small = eng_small
        .generate_with_options(&tok, "hello world o1 vnni", &opts)
        .unwrap();
    let small_ms = t_small.elapsed().as_secs_f64() * 1000.0;
    let small_tok_s = (out_small.token_ids.len() as f64) / (small_ms / 1000.0).max(1e-6);

    let t_cold = Instant::now();
    let mut streamed_tokens = 0usize;
    let mut cold_ttft_ms = 0.0f64;
    let out_cold = eng_large
        .generate_streaming(&tok, "hello world o1 vnni", &opts, |_id, _piece| {
            if streamed_tokens == 0 {
                cold_ttft_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
            }
            streamed_tokens += 1;
            Ok(())
        })
        .unwrap();
    let cold_total_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    assert!(!out_cold.token_ids.is_empty());
    assert!(streamed_tokens > 0);
    assert!(cold_ttft_ms > 0.0 && cold_ttft_ms <= cold_total_ms + 0.01);

    let t_warm = Instant::now();
    let out_warm = eng_large
        .generate_with_options(&tok, "hello world o1 vnni", &opts)
        .unwrap();
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(out_cold.token_ids, out_warm.token_ids);
    assert!(out_warm.telemetry.prefix_cache_hits > 0, "warm call must hit prefix KV cache");

    let mut trie = MemoryTrie::new();
    let (out_spec, _spec_tel) = eng_large
        .generate_speculative(&tok, "hello world o1 vnni", &opts, &mut trie, 4)
        .unwrap();
    assert_eq!(out_spec.token_ids, out_warm.token_ids);

    let warm_tok_s = (out_warm.token_ids.len() as f64) / (warm_ms / 1000.0).max(1e-6);
    println!(
        "O1_PARITY_FIXTURE_BENCH PASS small_active_bytes={} large_active_bytes={} small_tok_s={small_tok_s:.2} cold_ttft_ms={cold_ttft_ms:.2} cold_total_ms={cold_total_ms:.2} warm_ms={warm_ms:.2} warm_tok_s={warm_tok_s:.2} prefix_hits={} streamed_tokens={streamed_tokens}",
        tel_s.active_bytes_per_token,
        tel_l.active_bytes_per_token,
        out_warm.telemetry.prefix_cache_hits
    );

    // Ensure Q8VnniMatrix direct construction is exercised too.
    let q8 = Q8VnniMatrix::from_f32_bytes(&small_bytes[..64 * h * 4], 64, h).unwrap();
    assert_eq!(q8.matvec(&x, &pool, default_threads()).len(), 64);
}
