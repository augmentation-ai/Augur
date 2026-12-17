// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! CLI entrypoint for augur-memcodec with strict single-pass flag parsing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::ExitCode;

use augur_memcodec::kv_store::{KvPageSpec, KvPageStore};
use augur_memcodec::mmu::{MemoryRecord, PageTable};
use augur_memcodec::registry::{parse_and_validate_pack_manifest, WeightPack, WeightRegistry};
use augur_memcodec::rope_stitcher::{rebase_k_cache, rebase_k_cache_scalar, RopeMode};
use augur_memcodec::security::{open_regular_nofollow_ro, MemCodecError, Result};
use augur_memcodec::sha256::sha256_hex;
use augur_memcodec::trie_drafter::MemoryTrieDrafter;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERR: {e}");
            ExitCode::from(e.exit_code as u8)
        }
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(MemCodecError::usage(
            "usage: augur-memcodec <selftest|kv-compile|kv-gc|registry-check|rope-rebase>",
        ));
    };

    match cmd {
        "selftest" => {
            if !args[1..].is_empty() {
                return Err(MemCodecError::usage("selftest takes no arguments"));
            }
            cmd_selftest()
        }
        "kv-compile" => cmd_kv_compile(&args[1..]),
        "kv-gc" => cmd_kv_gc(&args[1..]),
        "registry-check" => cmd_registry_check(&args[1..]),
        "rope-rebase" => cmd_rope_rebase(&args[1..]),
        other => Err(MemCodecError::usage(format!("unknown subcommand: {other}"))),
    }
}

fn parse_exact_flags(args: &[String], required: &[&str]) -> Result<BTreeMap<String, String>> {
    let mut parsed = BTreeMap::new();
    let mut i = 0_usize;
    while i < args.len() {
        let flag = &args[i];
        if !required.contains(&flag.as_str()) {
            return Err(MemCodecError::usage(format!(
                "unknown or unexpected argument: {flag}"
            )));
        }
        if parsed.contains_key(flag) {
            return Err(MemCodecError::usage(format!("duplicate flag: {flag}")));
        }
        let val = args
            .get(i + 1)
            .ok_or_else(|| MemCodecError::usage(format!("missing value for {flag}")))?;
        if val.starts_with("--") {
            return Err(MemCodecError::usage(format!(
                "missing value for {flag} before {val}"
            )));
        }
        parsed.insert(flag.clone(), val.clone());
        i += 2;
    }
    for &req in required {
        if !parsed.contains_key(req) {
            return Err(MemCodecError::usage(format!("missing required flag {req}")));
        }
    }
    Ok(parsed)
}

fn cmd_kv_compile(args: &[String]) -> Result<()> {
    let flags = parse_exact_flags(args, &["--store", "--content-sha256", "--model"])?;
    let store_dir = PathBuf::from(&flags["--store"]);
    let content_sha256 = flags["--content-sha256"].clone();
    let model_fingerprint = flags["--model"].clone();
    let store = KvPageStore::open_or_create(&store_dir)?;
    let spec = KvPageSpec {
        content_sha256,
        model_fingerprint,
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 8,
        seq_len: 4,
    };
    let page = store.get_or_compile(&spec, |s| {
        let len = (s.num_layers * s.seq_len * s.num_kv_heads * s.head_dim) as usize;
        let k: Vec<f32> = (0..len).map(|i| ((i as f32) + 1.0) * 0.01).collect();
        let v: Vec<f32> = (0..len).map(|i| ((i as f32) + 2.0) * 0.01).collect();
        Ok((k, v))
    })?;
    println!(
        "KV_PAGE_OK key={} cache_hit={} gen={}",
        page.manifest.page_key, page.cache_hit, page.manifest.generation
    );
    Ok(())
}

fn cmd_kv_gc(args: &[String]) -> Result<()> {
    let flags = parse_exact_flags(args, &["--store"])?;
    let store_dir = PathBuf::from(&flags["--store"]);
    let store = KvPageStore::open_existing(&store_dir)?;
    let removed = store.gc_orphans()?;
    println!("KV_GC_OK removed={removed}");
    Ok(())
}

fn cmd_registry_check(args: &[String]) -> Result<()> {
    let flags = parse_exact_flags(args, &["--manifest"])?;
    let manifest_path = PathBuf::from(&flags["--manifest"]);
    let bytes = open_regular_nofollow_ro(&manifest_path, 64 * 1024)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| MemCodecError::policy("invalid_manifest_utf8", "manifest not UTF-8"))?;
    let pack = parse_and_validate_pack_manifest(text)?;
    let mut reg = WeightRegistry::new();
    let hash = reg.register(pack.clone())?;
    println!(
        "REGISTRY_OK pack_id={} manifest_sha256={hash}",
        pack.pack_id
    );
    Ok(())
}

fn cmd_rope_rebase(args: &[String]) -> Result<()> {
    let flags = parse_exact_flags(args, &["--delta"])?;
    let delta: i64 = flags["--delta"]
        .parse()
        .map_err(|_| MemCodecError::usage("invalid --delta integer"))?;
    let seq_len = 4;
    let num_kv_heads = 2;
    let head_dim = 16;
    let len = seq_len * num_kv_heads * head_dim;
    let k: Vec<f32> = (0..len).map(|i| ((i as f32) - 32.0) * 0.025).collect();
    let mode = RopeMode::YarnProportional {
        theta_base: 1_000_000.0,
        factor: 1.0,
        partial_rotary_factor: 0.5,
    };
    let (simd_out, backend) = rebase_k_cache(&k, seq_len, num_kv_heads, head_dim, delta, mode)?;
    let scalar_out = rebase_k_cache_scalar(&k, seq_len, num_kv_heads, head_dim, delta, mode)?;
    let max_diff = simd_out
        .iter()
        .zip(scalar_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    if max_diff > 1e-6 {
        return Err(MemCodecError::io(
            "rope_parity_failed",
            format!("max_diff={max_diff} > 1e-6"),
        ));
    }
    println!("ROPE_REBASE_OK backend={backend:?} max_diff={max_diff:.9}");
    Ok(())
}

fn cmd_selftest() -> Result<()> {
    // 1. Virtual Context MMU
    let mut pt = PageTable::new(512)?;
    let mut tags = BTreeSet::new();
    tags.insert("rust".to_string());
    pt.insert(MemoryRecord {
        id: "rec_1".to_string(),
        namespace: "decisions".to_string(),
        tags,
        text: "rust pure kv page codec".to_string(),
        token_count: 128,
        supersedes: None,
        created_seq: 1,
        pinned: true,
    })?;
    let paged = pt.page_for_query("rust codec", &BTreeSet::new())?;
    assert_eq!(paged.used_slots, 128);

    // 2. RoPE Stitcher parity
    let k = vec![0.25_f32; 4 * 2 * 16];
    let mode = RopeMode::Standard {
        theta_base: 10_000.0,
    };
    let (simd, _) = rebase_k_cache(&k, 4, 2, 16, 17, mode)?;
    let scalar = rebase_k_cache_scalar(&k, 4, 2, 16, 17, mode)?;
    let max_diff = simd
        .iter()
        .zip(scalar.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    if max_diff > 1e-6 {
        return Err(MemCodecError::io("selftest_rope", "parity exceeded 1e-6"));
    }

    // 3. Memory-Trie Speculative Drafter
    let mut drafter = MemoryTrieDrafter::new(4)?;
    drafter.ingest_span(&[10, 20, 30, 40, 50]);
    let draft = drafter.propose_draft(&[10, 20], 3);
    let res = drafter.verify_draft(&[10, 20], &draft, |ctx| match ctx {
        [10, 20] => 30,
        [10, 20, 30] => 40,
        [10, 20, 30, 40] => 50,
        _ => 99,
    });
    assert_eq!(res.emitted_tokens, vec![30, 40, 50, 99]);

    // 4. Registry
    let mut reg = WeightRegistry::new();
    let _ = reg.register(WeightPack {
        pack_id: "gemma-4-e4b".to_string(),
        origin: "google/gemma-4-E4B-it".to_string(),
        license: "gemma".to_string(),
        domain: "general".to_string(),
        ram_mb: 3500,
        capability_tier: 2,
        weights_sha256: sha256_hex(b"gemma-4-e4b"),
        model_fingerprint: "gemma-4-e4b-v1".to_string(),
    })?;
    let chosen = reg.route("general", 8000)?;
    assert_eq!(chosen.pack_id, "gemma-4-e4b");

    println!("SELFTEST_PASS");
    Ok(())
}
