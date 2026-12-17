// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use augur_memcodec::kv_store::{KvPageSpec, KvPageStore};
use augur_memcodec::mmu::{MemoryRecord, PageTable, MAX_ATTENTION_SLOTS, MIN_ATTENTION_SLOTS};
use augur_memcodec::registry::{parse_and_validate_pack_manifest, WeightPack, WeightRegistry};
use augur_memcodec::rope_stitcher::{rebase_k_cache, rebase_k_cache_scalar, RopeMode};
use augur_memcodec::security::{
    check_isolated_store_path, open_regular_nofollow_ro, validate_path_nofollow,
};
use augur_memcodec::sha256::sha256_hex;
use augur_memcodec::trie_drafter::MemoryTrieDrafter;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "augur_memcodec_test_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

#[test]
fn mmu_paging_supersession_cycles_and_deterministic_ties() {
    assert_eq!(
        PageTable::new(MIN_ATTENTION_SLOTS - 1)
            .unwrap_err()
            .exit_code,
        65
    );
    assert_eq!(
        PageTable::new(MAX_ATTENTION_SLOTS + 1)
            .unwrap_err()
            .exit_code,
        65
    );

    let mut pt = PageTable::new(512).unwrap();
    let mut tags_a = BTreeSet::new();
    tags_a.insert("kv".to_string());
    pt.insert(MemoryRecord {
        id: "rec_old".to_string(),
        namespace: "mem".to_string(),
        tags: tags_a.clone(),
        text: "kv cache baseline".to_string(),
        token_count: 256,
        supersedes: None,
        created_seq: 1,
        pinned: false,
    })
    .unwrap();
    pt.insert(MemoryRecord {
        id: "rec_new".to_string(),
        namespace: "mem".to_string(),
        tags: tags_a.clone(),
        text: "kv cache optimized".to_string(),
        token_count: 256,
        supersedes: Some("rec_old".to_string()),
        created_seq: 2,
        pinned: false,
    })
    .unwrap();
    pt.insert(MemoryRecord {
        id: "rec_tie_b".to_string(),
        namespace: "mem".to_string(),
        tags: BTreeSet::new(),
        text: "neutral text".to_string(),
        token_count: 256,
        supersedes: None,
        created_seq: 5,
        pinned: false,
    })
    .unwrap();
    pt.insert(MemoryRecord {
        id: "rec_tie_a".to_string(),
        namespace: "mem".to_string(),
        tags: BTreeSet::new(),
        text: "neutral text".to_string(),
        token_count: 256,
        supersedes: None,
        created_seq: 5,
        pinned: false,
    })
    .unwrap();

    let paged = pt.page_for_query("kv", &tags_a).unwrap();
    assert!(paged.superseded_ids.contains("rec_old"));
    assert_eq!(paged.used_slots, 512);
    assert_eq!(paged.entries.len(), 2);
    assert_eq!(paged.entries[0].id, "rec_new");
    assert_eq!(paged.entries[1].id, "rec_tie_a");
    assert_eq!(paged.evicted_ids, vec!["rec_tie_b".to_string()]);

    // Cycle detection fails closed rc=65
    let mut cyc = PageTable::new(512).unwrap();
    cyc.insert(MemoryRecord {
        id: "a".to_string(),
        namespace: "mem".to_string(),
        tags: BTreeSet::new(),
        text: "alpha".to_string(),
        token_count: 64,
        supersedes: Some("b".to_string()),
        created_seq: 1,
        pinned: false,
    })
    .unwrap();
    cyc.insert(MemoryRecord {
        id: "b".to_string(),
        namespace: "mem".to_string(),
        tags: BTreeSet::new(),
        text: "beta".to_string(),
        token_count: 64,
        supersedes: Some("a".to_string()),
        created_seq: 2,
        pinned: false,
    })
    .unwrap();
    let err = cyc.page_for_query("alpha", &BTreeSet::new()).unwrap_err();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "supersession_cycle");
}

#[test]
fn kv_store_compile_once_tamper_detection_and_orphan_gc() {
    let dir = temp_dir("kv");
    let store = KvPageStore::open_or_create(&dir).unwrap();
    let spec = KvPageSpec {
        content_sha256: sha256_hex(b"doc_v1"),
        model_fingerprint: "gemma-4-26b-a4b-qat".to_string(),
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 8,
        seq_len: 4,
    };

    let mut compile_calls = 0_usize;
    let first = store
        .get_or_compile(&spec, |s| {
            compile_calls += 1;
            let len = (s.num_layers * s.seq_len * s.num_kv_heads * s.head_dim) as usize;
            Ok((vec![1.5_f32; len], vec![-0.5_f32; len]))
        })
        .unwrap();
    assert!(!first.cache_hit);
    assert_eq!(compile_calls, 1);

    let second = store
        .get_or_compile(&spec, |_| {
            compile_calls += 1;
            unreachable!("compile-once cache hit must not recompile");
        })
        .unwrap();
    assert!(second.cache_hit);
    assert_eq!(compile_calls, 1);
    assert_eq!(first.k_values, second.k_values);
    assert_eq!(first.v_values, second.v_values);

    // Write orphan blob & owned 64-hex tmp file & unrelated files (.notes.manifest.tmp.123.1, notes.tmp.txt), then GC
    let dead_blob = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef.kv.bin";
    let owned_tmp = format!(".{}.kv.bin.tmp.123.1", "c".repeat(64));
    fs::write(dir.join(dead_blob), b"garbage").unwrap();
    fs::write(dir.join(&owned_tmp), b"partial").unwrap();
    fs::write(dir.join(".notes.manifest.tmp.123.1"), b"keep me").unwrap();
    fs::write(dir.join(".lab.kv.bin.tmp.123.1"), b"keep me").unwrap();
    fs::write(dir.join("notes.tmp.txt"), b"keep me").unwrap();
    let removed = store.gc_orphans().unwrap();
    assert_eq!(removed, 2);
    assert!(!dir.join(&owned_tmp).exists());
    assert!(dir.join(".notes.manifest.tmp.123.1").exists());
    assert!(dir.join(".lab.kv.bin.tmp.123.1").exists());
    assert!(dir.join("notes.tmp.txt").exists());
    assert!(store.get_if_valid(&spec).unwrap().is_some());

    // Writer and reader caps must agree (long model_fingerprint & oversized blob fail closed before compile_fn)
    let long_spec = KvPageSpec {
        model_fingerprint: "z".repeat(65536),
        ..spec.clone()
    };
    let mut called = false;
    assert_eq!(
        store
            .get_or_compile(&long_spec, |_| {
                called = true;
                Ok((vec![], vec![]))
            })
            .unwrap_err()
            .exit_code,
        65
    );
    assert!(!called);
    let big_spec = KvPageSpec {
        num_layers: 32,
        num_kv_heads: 8,
        head_dim: 128,
        seq_len: 1024,
        ..spec.clone()
    };
    assert_eq!(
        store
            .get_or_compile(&big_spec, |_| {
                called = true;
                Ok((vec![], vec![]))
            })
            .unwrap_err()
            .exit_code,
        65
    );
    assert!(!called);

    // Dangling symlink manifest and manifest-without-blob fail closed rc=65
    let d_spec = KvPageSpec {
        model_fingerprint: "dangling-test".to_string(),
        ..spec.clone()
    };
    let d_key = KvPageStore::page_key(&d_spec.content_sha256, &d_spec.model_fingerprint);
    symlink(
        dir.join("nonexistent_target"),
        dir.join(format!("{d_key}.manifest")),
    )
    .unwrap();
    assert_eq!(store.get_if_valid(&d_spec).unwrap_err().exit_code, 65);

    let half_spec = KvPageSpec {
        model_fingerprint: "half-corrupt".to_string(),
        ..spec.clone()
    };
    let half_key = KvPageStore::page_key(&half_spec.content_sha256, &half_spec.model_fingerprint);
    fs::write(
        dir.join(format!("{half_key}.manifest")),
        b"schema=augur.memcodec.kvpage/1\n",
    )
    .unwrap();
    assert_eq!(store.get_if_valid(&half_spec).unwrap_err().exit_code, 65);

    // Uppercase hex & NaN/Inf tensors refused rc=65
    let upper_spec = KvPageSpec {
        content_sha256: "A".repeat(64),
        ..spec.clone()
    };
    assert_eq!(store.get_if_valid(&upper_spec).unwrap_err().exit_code, 65);
    let nan_spec = KvPageSpec {
        model_fingerprint: "nan-test".to_string(),
        ..spec.clone()
    };
    assert_eq!(
        store
            .get_or_compile(&nan_spec, |s| {
                let len = (s.num_layers * s.seq_len * s.num_kv_heads * s.head_dim) as usize;
                Ok((vec![f32::NAN; len], vec![0.0_f32; len]))
            })
            .unwrap_err()
            .exit_code,
        65
    );

    // Tamper blob -> fail-closed rc=65
    let blob_path = dir.join(format!("{}.kv.bin", first.manifest.page_key));
    let mut raw = fs::read(&blob_path).unwrap();
    raw[40] ^= 0xff;
    fs::write(&blob_path, &raw).unwrap();
    let tamper_err = store.get_if_valid(&spec).unwrap_err();
    assert_eq!(tamper_err.exit_code, 65);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rope_stitcher_standard_and_yarn_proportional_parity_and_reversibility() {
    let seq_len = 6;
    let num_kv_heads = 4;
    let head_dim = 32;
    let len = seq_len * num_kv_heads * head_dim;
    let k: Vec<f32> = (0..len).map(|i| ((i as f32) - 100.0) * 0.013).collect();

    for mode in [
        RopeMode::Standard {
            theta_base: 10_000.0,
        },
        RopeMode::YarnProportional {
            theta_base: 1_000_000.0,
            factor: 2.0,
            partial_rotary_factor: 0.5,
        },
    ] {
        let (rebased, _) = rebase_k_cache(&k, seq_len, num_kv_heads, head_dim, 29, mode).unwrap();
        let scalar = rebase_k_cache_scalar(&k, seq_len, num_kv_heads, head_dim, 29, mode).unwrap();
        let parity_diff = rebased
            .iter()
            .zip(scalar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(parity_diff <= 1e-6, "parity_diff={parity_diff}");

        // Rebase back by -29 recovers original within <= 1e-6
        let (restored, _) =
            rebase_k_cache(&rebased, seq_len, num_kv_heads, head_dim, -29, mode).unwrap();
        let roundtrip_diff = restored
            .iter()
            .zip(k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(roundtrip_diff <= 1e-6, "roundtrip_diff={roundtrip_diff}");
    }

    // Verify Gemma proportional partial_rotary_factor=0.5 (head_dim=32, half=16, rope_angles=8)
    // leaves lanes [8..16] and [24..32] untouched while pairing [0..8] with [16..24].
    let (gemma_out, _) = rebase_k_cache(
        &k,
        seq_len,
        num_kv_heads,
        head_dim,
        11,
        RopeMode::YarnProportional {
            theta_base: 1_000_000.0,
            factor: 1.0,
            partial_rotary_factor: 0.5,
        },
    )
    .unwrap();
    for t in 0..seq_len {
        for h in 0..num_kv_heads {
            let base = (t * num_kv_heads + h) * head_dim;
            assert_eq!(&gemma_out[base + 8..base + 16], &k[base + 8..base + 16]);
            assert_eq!(&gemma_out[base + 24..base + 32], &k[base + 24..base + 32]);
        }
    }

    // Verify YaRN mode with factor=32 matches scalar within <= 1e-6
    let yarn_mode = RopeMode::Yarn {
        theta_base: 150_000.0,
        factor: 32.0,
        original_max_position_embeddings: 4096.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        truncate: false,
    };
    let (yarn_simd, _) = rebase_k_cache(&k, seq_len, num_kv_heads, head_dim, 1, yarn_mode).unwrap();
    let yarn_scalar =
        rebase_k_cache_scalar(&k, seq_len, num_kv_heads, head_dim, 1, yarn_mode).unwrap();
    let yarn_diff = yarn_simd
        .iter()
        .zip(yarn_scalar.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(yarn_diff <= 1e-6);

    // Non-finite k_cache (even at delta_pos=0) and invalid partial_rotary_factor fail closed rc=65,
    // while partial_rotary_factor=0.01 (rotary_dim < 2) produces 0 rotated pairs without clamping 0 -> 2.
    let mut bad_k = k.clone();
    bad_k[0] = f32::NAN;
    assert_eq!(
        rebase_k_cache(
            &bad_k,
            seq_len,
            num_kv_heads,
            head_dim,
            0,
            RopeMode::Standard {
                theta_base: 10_000.0
            }
        )
        .unwrap_err()
        .exit_code,
        65
    );
    assert_eq!(
        rebase_k_cache(
            &k,
            seq_len,
            num_kv_heads,
            head_dim,
            1,
            RopeMode::YarnProportional {
                theta_base: 1_000_000.0,
                factor: 1.0,
                partial_rotary_factor: 0.0,
            }
        )
        .unwrap_err()
        .exit_code,
        65
    );
    let (zero_rot_out, _) = rebase_k_cache(
        &k,
        seq_len,
        num_kv_heads,
        head_dim,
        1,
        RopeMode::YarnProportional {
            theta_base: 1_000_000.0,
            factor: 1.0,
            partial_rotary_factor: 0.01,
        },
    )
    .unwrap();
    assert_eq!(zero_rot_out, k);
}

#[test]
fn memory_trie_drafter_is_100_percent_lossless() {
    let mut drafter = MemoryTrieDrafter::new(6).unwrap();
    drafter.ingest_span(&[1, 2, 3, 4, 5, 6, 7]);
    drafter.ingest_span(&[1, 2, 3, 9, 10]);
    drafter.ingest_span(&[1, 2, 3, 4, 5, 6, 7]);

    let prompt = vec![1, 2, 3];
    let draft = drafter.propose_draft(&prompt, 4);
    assert_eq!(draft, vec![4, 5, 6, 7]);

    // Target oracle diverges at step 3 (emits 88 instead of 6)
    let oracle = |ctx: &[u32]| -> u32 {
        match ctx {
            [1, 2, 3] => 4,
            [1, 2, 3, 4] => 5,
            [1, 2, 3, 4, 5] => 88,
            [1, 2, 3, 4, 5, 88] => 99,
            _ => 0,
        }
    };

    let res = drafter.verify_draft(&prompt, &draft, oracle);
    assert_eq!(res.accepted_draft_count, 2);
    assert_eq!(res.emitted_tokens, vec![4, 5, 88]);

    // Compare against pure autoregressive baseline
    let mut auto = Vec::new();
    let mut cur = prompt.clone();
    for _ in 0..res.emitted_tokens.len() {
        let next = oracle(&cur);
        auto.push(next);
        cur.push(next);
    }
    assert_eq!(res.emitted_tokens, auto);
}

#[test]
fn registry_enforces_30579_allowlist_and_license_and_routes_deterministically() {
    let mut reg = WeightRegistry::new();
    let packs = [
        (
            "gemma-4-e4b",
            "google/gemma-4-E4B-it",
            "gemma",
            "general",
            3500,
            2,
        ),
        (
            "gemma-4-26b",
            "google/gemma-4-26B-A4B-it-qat",
            "gemma",
            "general",
            16000,
            4,
        ),
        (
            "gpt-oss-20b",
            "openai/gpt-oss-20b",
            "apache-2.0",
            "code",
            14000,
            3,
        ),
        (
            "gpt-oss-120b",
            "openai/gpt-oss-120b",
            "apache-2.0",
            "reasoning",
            68000,
            5,
        ),
    ];
    for (id, origin, lic, domain, ram, tier) in packs {
        reg.register(WeightPack {
            pack_id: id.to_string(),
            origin: origin.to_string(),
            license: lic.to_string(),
            domain: domain.to_string(),
            ram_mb: ram,
            capability_tier: tier,
            weights_sha256: sha256_hex(id.as_bytes()),
            model_fingerprint: format!("{id}-v1"),
        })
        .unwrap();
    }

    assert_eq!(reg.route("code", 16384).unwrap().pack_id, "gpt-oss-20b");
    assert_eq!(reg.route("general", 8000).unwrap().pack_id, "gemma-4-e4b");
    assert_eq!(reg.route("general", 20000).unwrap().pack_id, "gemma-4-26b");

    // Unlisted origin, empty repo suffix, and invalid/mismatched licenses refused rc=65
    let base_pack = WeightPack {
        pack_id: "p_test".to_string(),
        origin: "openai/gpt-oss-20b".to_string(),
        license: "Apache-2.0".to_string(),
        domain: "general".to_string(),
        ram_mb: 8000,
        capability_tier: 3,
        weights_sha256: sha256_hex(b"p_test"),
        model_fingerprint: "p_test".to_string(),
    };
    let h_base = WeightRegistry::new().register(base_pack.clone()).unwrap();
    let mut diff_domain = base_pack.clone();
    diff_domain.domain = "math".to_string();
    assert_ne!(WeightRegistry::new().register(diff_domain).unwrap(), h_base);
    let mut diff_ram = base_pack.clone();
    diff_ram.ram_mb = 4096;
    assert_ne!(WeightRegistry::new().register(diff_ram).unwrap(), h_base);
    let mut diff_tier = base_pack.clone();
    diff_tier.capability_tier = 5;
    assert_ne!(WeightRegistry::new().register(diff_tier).unwrap(), h_base);

    for (field, val) in [
        ("origin", "deepseek-ai/DeepSeek-R1"),
        ("origin", "foreign-org/custom-model"),
        ("origin", "google/gemma-4-"),
        ("origin", "meta-llama/llama-30-fixture"),
        ("origin", "meta-llama/llama-3.10-fixture"),
        ("origin", "augmentation-ai/fixture-unlisted-model"),
        ("origin", "openai/fixture-unlisted-model"),
        ("origin", "meta-llama/fixture-unlisted-model"),
        ("origin", "huggingface/deepseek-r1"),
        ("origin", "google/vertex-pack"),
        ("origin", "openai/"),
        ("license", "unknown"),
        ("license", "false"),
        ("license", "123"),
        ("license", "made-up-license"),
        ("license", "MIT"),
    ] {
        let mut bad = base_pack.clone();
        if field == "origin" {
            bad.origin = val.to_string();
        } else {
            bad.license = val.to_string();
        }
        assert_eq!(
            WeightRegistry::new().register(bad).unwrap_err().exit_code,
            65,
            "expected refusal for {field}={val}"
        );
    }

    // Conflicting licenses for identical weights_sha256 refused rc=65
    let mut conflict_reg = WeightRegistry::new();
    let shared_sha = sha256_hex(b"shared_weights");
    conflict_reg
        .register(WeightPack {
            pack_id: "aug-pack-1".to_string(),
            origin: "meta-llama/llama-3-8b-instruct".to_string(),
            license: "llama3".to_string(),
            domain: "general".to_string(),
            ram_mb: 1024,
            capability_tier: 2,
            weights_sha256: shared_sha.clone(),
            model_fingerprint: "aug-1".to_string(),
        })
        .unwrap();
    assert_eq!(
        conflict_reg
            .register(WeightPack {
                pack_id: "oss-pack-2".to_string(),
                origin: "openai/gpt-oss-20b".to_string(),
                license: "Apache-2.0".to_string(),
                domain: "general".to_string(),
                ram_mb: 1024,
                capability_tier: 2,
                weights_sha256: shared_sha,
                model_fingerprint: "oss-2".to_string(),
            })
            .unwrap_err()
            .exit_code,
        65
    );

    // Missing / placeholder / non-string license refused rc=65
    let missing_lic = format!(
        "pack_id=p1\norigin=google/gemma-4-E4B-it\ndomain=general\nram_mb=3500\ncapability_tier=2\nweights_sha256={}\nmodel_fingerprint=fp1\n",
        sha256_hex(b"p1")
    );
    assert_eq!(
        parse_and_validate_pack_manifest(&missing_lic)
            .unwrap_err()
            .exit_code,
        65
    );

    let null_lic = format!(
        "pack_id=p2\norigin=google/gemma-4-E4B-it\nlicense=null\ndomain=general\nram_mb=3500\ncapability_tier=2\nweights_sha256={}\nmodel_fingerprint=fp2\n",
        sha256_hex(b"p2")
    );
    assert_eq!(
        parse_and_validate_pack_manifest(&null_lic)
            .unwrap_err()
            .exit_code,
        65
    );
}

#[test]
fn isolated_store_and_symlink_and_hardlink_guards_fail_closed() {
    for protected in [
        "workspace-board/kv",
        "/fixture/workspace-board/events.jsonl",
        "/fixture/work/board.jsonl",
        "/fixture/memory-v3/store/data.db",
    ] {
        let err = check_isolated_store_path(&PathBuf::from(protected)).unwrap_err();
        assert_eq!(err.exit_code, 65);
        assert_eq!(err.code, "isolated_store_refusal");
    }
    assert_eq!(
        KvPageStore::open_or_create("workspace-board/kv")
            .unwrap_err()
            .exit_code,
        65
    );

    let dir = temp_dir("sec");
    let real_file = dir.join("real.txt");
    fs::write(&real_file, b"hello").unwrap();

    // Symlink rejected
    let sym_file = dir.join("sym.txt");
    symlink(&real_file, &sym_file).unwrap();
    assert_eq!(validate_path_nofollow(&sym_file).unwrap_err().exit_code, 65);
    assert_eq!(
        open_regular_nofollow_ro(&sym_file, 1024)
            .unwrap_err()
            .exit_code,
        65
    );

    // Hardlink nlink != 1 rejected
    let hard_file = dir.join("hard.txt");
    fs::hard_link(&real_file, &hard_file).unwrap();
    assert_eq!(
        open_regular_nofollow_ro(&hard_file, 1024)
            .unwrap_err()
            .exit_code,
        65
    );

    // Bare single-component relative path in atomic_write_0600_nofollow & acquire_flock_exclusive works cleanly
    let prev_cwd = std::env::current_dir().unwrap();
    std::env::set_current_dir(&dir).unwrap();
    augur_memcodec::security::atomic_write_0600_nofollow(&PathBuf::from("bare_rel.txt"), b"ok")
        .unwrap();
    let guard =
        augur_memcodec::security::acquire_flock_exclusive(&PathBuf::from("bare.lock")).unwrap();
    drop(guard);
    std::env::set_current_dir(&prev_cwd).unwrap();
    assert_eq!(fs::read(dir.join("bare_rel.txt")).unwrap(), b"ok");

    let _ = fs::remove_dir_all(&dir);
}
