// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_neuron_index::checksum::sha256;
use augur_neuron_index::{
    cosine_similarity, ffn_dense_into, ffn_sparse_into, load_index_file, max_abs_diff,
    predict_active_rows, predict_vocab_with_shortlist, should_early_exit, write_index_atomic,
    ActivationKind, DomainInput, EarlyExitMode, FallbackReason, FfnWeightsRef, HeatmapTrainer,
    IndexError, IndexView, LayerPredictorInput, LmHeadWeightsRef, NeuronIndex, ShortlistOutcome,
    HEADER_BYTES, MAX_INDEX_BYTES,
};
use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir();
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("ani-test-{tag}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample_index(model_sha: [u8; 32]) -> NeuronIndex {
    let mut trainer = HeatmapTrainer::new(model_sha, 2, 16, 64, 100, 4, 8, 25, 0.05).unwrap();
    let x = [0.5f32; 16];
    let mut g0 = vec![0.0f32; 64];
    for (r, val) in g0.iter_mut().enumerate().take(16) {
        *val = 2.0 / ((r as f32) + 1.0);
    }
    let mut g1 = vec![0.0f32; 64];
    g1[16..32].fill(1.5);
    trainer.observe_ffn(10, 0, &x, &g0).unwrap();
    trainer.observe_ffn(10, 1, &x, &g1).unwrap();
    for _ in 0..5 {
        trainer.observe_token(10, 42).unwrap();
        trainer.observe_token(10, 7).unwrap();
    }
    trainer.observe_token(10, 7).unwrap();
    trainer.observe_token(20, 3).unwrap();
    trainer.build().unwrap()
}

#[test]
fn format_round_trip_and_atomic_write_permissions() {
    let tmp = TempDirGuard::new("fmt");
    let model_sha = sha256(b"frozen-model-v1");
    let idx = sample_index(model_sha);
    let path = tmp.path.join("model.nidx");

    write_index_atomic(&path, &idx).unwrap();
    let meta = fs::symlink_metadata(&path).unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);

    let loaded = load_index_file(&path, Some(model_sha)).unwrap();
    assert_eq!(loaded.as_bytes(), idx.as_bytes());
    assert_eq!(loaded.file_sha256(), idx.file_sha256());

    let view = loaded.view();
    assert_eq!(view.header().num_layers, 2);
    assert_eq!(view.header().ffn_dim, 64);
    assert_eq!(view.domain_shortlist(10).unwrap(), vec![7, 42]);
    assert!(view.is_hot_neuron(0, view.find_domain_slot(10).unwrap(), 0));
    assert!(!view.is_hot_neuron(0, view.find_domain_slot(10).unwrap(), 60));

    // Overwrite atomically cleans temporary files.
    write_index_atomic(&path, &idx).unwrap();
    let entries: Vec<_> = fs::read_dir(&tmp.path).unwrap().collect();
    assert_eq!(entries.len(), 1);
}

#[test]
fn format_rejects_corruption_truncation_binding_symlink_and_oversized() {
    let tmp = TempDirGuard::new("corrupt");
    let model_sha = sha256(b"model-a");
    let idx = sample_index(model_sha);
    let bytes = idx.as_bytes();

    // 1. Bad magic
    let mut bad_magic = bytes.to_vec();
    bad_magic[0] = b'X';
    assert!(matches!(
        IndexView::parse(&bad_magic, Some(model_sha)),
        Err(IndexError::InvalidFormat(_))
    ));

    // 2. Truncated
    assert!(matches!(
        IndexView::parse(&bytes[..bytes.len() - 1], Some(model_sha)),
        Err(IndexError::InvalidFormat(_))
    ));

    // 3. Trailing byte
    let mut with_tail = bytes.to_vec();
    with_tail.push(0);
    assert!(matches!(
        IndexView::parse(&with_tail, Some(model_sha)),
        Err(IndexError::InvalidFormat(_))
    ));

    // 4. Body bitflip caught by CRC-32/SHA-256
    let mut bad_body = bytes.to_vec();
    bad_body[HEADER_BYTES] ^= 0x01;
    assert!(matches!(
        IndexView::parse(&bad_body, Some(model_sha)),
        Err(IndexError::IntegrityMismatch(_))
    ));

    // 5. Trailer SHA-256 flip caught
    let mut bad_sha = bytes.to_vec();
    let last = bad_sha.len() - 1;
    bad_sha[last] ^= 0xff;
    assert!(matches!(
        IndexView::parse(&bad_sha, Some(model_sha)),
        Err(IndexError::IntegrityMismatch(_))
    ));

    // 6. Model binding mismatch
    let other_sha = sha256(b"model-b");
    assert!(matches!(
        IndexView::parse(bytes, Some(other_sha)),
        Err(IndexError::ModelBindingMismatch)
    ));

    // 7. Symlink rejected on read and write
    let real_path = tmp.path.join("real.nidx");
    write_index_atomic(&real_path, &idx).unwrap();
    let link_path = tmp.path.join("link.nidx");
    symlink(&real_path, &link_path).unwrap();
    assert!(matches!(
        load_index_file(&link_path, None),
        Err(IndexError::SymlinkOrLinkRejected(_))
    ));
    assert!(matches!(
        write_index_atomic(&link_path, &idx),
        Err(IndexError::SymlinkOrLinkRejected(_))
    ));

    // 8. Hardlink rejected (nlink == 2)
    let hard_path = tmp.path.join("hard.nidx");
    fs::hard_link(&real_path, &hard_path).unwrap();
    assert!(matches!(
        load_index_file(&real_path, None),
        Err(IndexError::SymlinkOrLinkRejected(_))
    ));
    fs::remove_file(&hard_path).unwrap();

    // 9. Oversized (> 64 MiB) rejected without OOM
    let big_path = tmp.path.join("oversized.nidx");
    let mut big = File::create(&big_path).unwrap();
    big.seek(SeekFrom::Start((MAX_INDEX_BYTES + 1) as u64)).unwrap();
    big.write_all(&[0]).unwrap();
    drop(big);
    assert!(matches!(
        load_index_file(&big_path, None),
        Err(IndexError::TooLarge)
    ));

    // 10. Builder rejects non-finite scale
    assert!(NeuronIndex::build(
        model_sha,
        1,
        4,
        8,
        16,
        2,
        4,
        &[LayerPredictorInput {
            down_scale: f32::NAN,
            up_scale: 1.0,
            p_down: vec![1; 8],
            p_up: vec![1; 16],
        }],
        &[DomainInput {
            domain_id: 0,
            hot_rows_per_layer: vec![vec![0]],
            shortlist_tokens: vec![1],
        }],
    )
    .is_err());
}

#[test]
fn sparse_ffn_exact_full_parity_and_zipfian_sparse_quality() {
    let h = 256usize;
    let f = 1024usize;
    let hot_k = 160usize; // 15.6% active density

    let mut w_gate = vec![0.0f32; h * f];
    let mut w_up = vec![0.0f32; h * f];
    let mut w_down_t = vec![0.0f32; h * f];
    let x: Vec<f32> = (0..h).map(|i| (((i % 13) as f32) - 6.0) * 0.04).collect();

    for row in 0..f {
        let hot = row < hot_k;
        let row_scale = if hot {
            1.0 / ((row as f32) + 1.0).powf(0.4)
        } else {
            0.002 / ((row - hot_k + 1) as f32).powf(0.6)
        };
        let off = row * h;
        for c in 0..h {
            w_gate[off + c] = if hot { 0.05 * row_scale } else { -0.04 * row_scale };
            w_up[off + c] = ((((row * 17 + c * 3) % 15) as f32) - 7.0) * 0.01 * row_scale;
            w_down_t[off + c] = ((((row * 11 + c * 5) % 19) as f32) - 9.0) * 0.008 * row_scale;
        }
    }
    let weights = FfnWeightsRef::new(h, f, &w_gate, &w_up, &w_down_t).unwrap();

    let model_sha = sha256(b"ffn-test");
    let mut trainer = HeatmapTrainer::new(model_sha, 1, h as u32, f as u32, 1000, 8, 16, 16, 0.05).unwrap();
    let gate_acts: Vec<f32> = (0..f)
        .map(|r| if r < hot_k { 2.0 / ((r as f32) + 1.0).powf(0.3) } else { 0.0 })
        .collect();
    trainer.observe_ffn(7, 0, &x, &gate_acts).unwrap();
    let idx = trainer.build().unwrap();
    let view = idx.view();

    for kind in [ActivationKind::SwiGlu, ActivationKind::GeGlu] {
        let mut dense = vec![0.0f32; h];
        let mut full_sparse = vec![0.0f32; h];
        ffn_dense_into(&weights, &x, kind, &mut dense).unwrap();
        let all_rows = predict_active_rows(view, 0, 7, &x, f, f).unwrap();
        assert_eq!(all_rows.len(), f);
        ffn_sparse_into(&weights, &x, &all_rows, kind, &mut full_sparse).unwrap();
        assert_eq!(max_abs_diff(&dense, &full_sparse).unwrap(), 0.0);

        let sparse_rows = predict_active_rows(view, 0, 7, &x, hot_k, hot_k).unwrap();
        assert_eq!(sparse_rows.len(), hot_k);
        let mut sparse = vec![0.0f32; h];
        ffn_sparse_into(&weights, &x, &sparse_rows, kind, &mut sparse).unwrap();
        let cos = cosine_similarity(&dense, &sparse).unwrap();
        assert!(cos >= 0.995, "expected cosine >= 0.995, got {cos}");
    }
}

#[test]
fn vocab_shortlist_hits_and_fail_open_fallback() {
    let vocab = 128usize;
    let hidden = 8usize;
    let model_sha = sha256(b"vocab-test");
    let idx = NeuronIndex::build(
        model_sha,
        1,
        hidden as u32,
        16,
        vocab as u32,
        2,
        4,
        &[LayerPredictorInput {
            down_scale: 1.0,
            up_scale: 1.0,
            p_down: vec![1; 2 * hidden],
            p_up: vec![1; 2 * 16],
        }],
        &[
            DomainInput {
                domain_id: 1,
                hot_rows_per_layer: vec![vec![0]],
                shortlist_tokens: vec![5, 12, 20],
            },
            DomainInput {
                domain_id: 2,
                hot_rows_per_layer: vec![vec![0]],
                shortlist_tokens: vec![5],
            },
            DomainInput {
                domain_id: 3,
                hot_rows_per_layer: vec![vec![0]],
                shortlist_tokens: vec![],
            },
        ],
    )
    .unwrap();
    let view = idx.view();

    let mut lm_w = vec![0.0f32; vocab * hidden];
    // Token 12 strong inside shortlist for domain 1; token 99 strong outside shortlist.
    lm_w[5 * hidden] = 1.0;
    lm_w[12 * hidden] = 5.0;
    lm_w[20 * hidden] = 0.5;
    lm_w[99 * hidden] = 9.0;
    let lm_head = LmHeadWeightsRef::new(vocab, hidden, &lm_w).unwrap();
    let hvec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // Confident shortlist margin (5.0 - 1.0 = 4.0 >= 2.0) -> hits shortlist without scanning full vocab.
    assert_eq!(
        predict_vocab_with_shortlist(view, 1, &lm_head, &hvec, 2.0).unwrap(),
        ShortlistOutcome::ShortlistHit {
            token_id: 12,
            score: 5.0,
            margin: 4.0,
            evaluated_rows: 3,
        }
    );

    // Tight threshold triggers fail-open full vocab fallback -> finds global token 99!
    assert_eq!(
        predict_vocab_with_shortlist(view, 1, &lm_head, &hvec, 5.0).unwrap(),
        ShortlistOutcome::FullVocabFallback {
            token_id: 99,
            score: 9.0,
            margin: 4.0,
            evaluated_rows: vocab,
            reason: FallbackReason::LowConfidenceMargin,
        }
    );

    // Single candidate, empty shortlist, and unknown domain all fall back safely.
    assert!(matches!(
        predict_vocab_with_shortlist(view, 2, &lm_head, &hvec, 1.0).unwrap(),
        ShortlistOutcome::FullVocabFallback {
            token_id: 99,
            reason: FallbackReason::InsufficientShortlistCandidates,
            ..
        }
    ));
    assert!(matches!(
        predict_vocab_with_shortlist(view, 3, &lm_head, &hvec, 1.0).unwrap(),
        ShortlistOutcome::FullVocabFallback {
            token_id: 99,
            reason: FallbackReason::EmptyShortlist,
            ..
        }
    ));
    assert!(matches!(
        predict_vocab_with_shortlist(view, 999, &lm_head, &hvec, 1.0).unwrap(),
        ShortlistOutcome::FullVocabFallback {
            token_id: 99,
            reason: FallbackReason::UnknownDomain,
            ..
        }
    ));
}

#[test]
fn early_exit_modes_and_bounds() {
    let logits = [1000.0, 995.0, 990.0, 989.0, 989.0];
    // Before min_layer -> never exits
    let early = should_early_exit(&logits, 3, 8, 2.0, EarlyExitMode::FastBoilerplate);
    assert!(!early.exit);

    // Margin is 5.0. Strict requires >= 4.0*1.5 = 6.0; Fast allows >= 4.0
    let strict = should_early_exit(&logits, 10, 8, 4.0, EarlyExitMode::StrictCodeMath);
    let fast = should_early_exit(&logits, 10, 8, 4.0, EarlyExitMode::FastBoilerplate);
    assert!(!strict.exit);
    assert!(fast.exit);
    assert_eq!(fast.top_token, 0);
    assert!(fast.normalized_entropy < 0.5);

    // High confidence low entropy satisfies StrictCodeMath
    let sharp = [20.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let strict_sharp = should_early_exit(&sharp, 12, 8, 4.0, EarlyExitMode::StrictCodeMath);
    assert!(strict_sharp.exit);
    assert!(strict_sharp.normalized_entropy < 0.05);

    // NaN fails closed
    assert!(!should_early_exit(&[f32::NAN, 1.0], 12, 0, 0.0, EarlyExitMode::FastBoilerplate).exit);
}

#[test]
fn deterministic_trainer_is_byte_reproducible() {
    let sha = sha256(b"determinism");
    let a = sample_index(sha);
    let b = sample_index(sha);
    assert_eq!(a.as_bytes(), b.as_bytes());
    assert_eq!(a.file_sha256(), b.file_sha256());
}

#[test]
fn cli_inspect_verify_and_bench_smoke() {
    let tmp = TempDirGuard::new("cli");
    let idx = sample_index(sha256(b"cli-model"));
    let idx_path = tmp.path.join("sample.nidx");
    write_index_atomic(&idx_path, &idx).unwrap();

    let bin = env!("CARGO_BIN_EXE_augur-neuron-index");
    let inspect = Command::new(bin)
        .args(["inspect", idx_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect.status.success(), "{inspect:?}");
    let out = String::from_utf8_lossy(&inspect.stdout);
    assert!(out.contains("\"status\":\"ok\""), "{out}");
    assert!(out.contains("\"verified\":false"), "{out}");

    let verify = Command::new(bin)
        .args(["verify", idx_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(verify.status.success(), "{verify:?}");
    assert!(String::from_utf8_lossy(&verify.stdout).contains("\"verified\":true"));

    // Corrupt file fails closed on verify
    let mut corrupt = idx.as_bytes().to_vec();
    corrupt[100] ^= 0x55;
    let bad_path = tmp.path.join("corrupt.nidx");
    fs::write(&bad_path, corrupt).unwrap();
    let bad_res = Command::new(bin)
        .args(["verify", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_res.status.success());
    assert!(String::from_utf8_lossy(&bad_res.stderr).contains("CRC-32 mismatch"));

    let bench = Command::new(bin)
        .args([
            "bench",
            "--hidden-dim",
            "128",
            "--ffn-dim",
            "512",
            "--active-rows",
            "80",
            "--iters",
            "2",
        ])
        .output()
        .unwrap();
    assert!(bench.status.success(), "{bench:?}");
    let bout = String::from_utf8_lossy(&bench.stdout);
    assert!(bout.contains("\"speedup\":"), "{bout}");
    assert!(bout.contains("\"max_abs_diff_full\":0.000000000"), "{bout}");
}

#[test]
fn sparse_runtime_beats_dense_in_measured_wall_clock() {
    let h = 256usize;
    let f = 2048usize;
    let active_k = 320usize; // ~15.6%
    let w_gate = vec![0.02f32; h * f];
    let w_up = vec![0.03f32; h * f];
    let w_down_t = vec![0.01f32; h * f];
    let weights = FfnWeightsRef::new(h, f, &w_gate, &w_up, &w_down_t).unwrap();
    let x = vec![0.25f32; h];
    let active: Vec<usize> = (0..active_k).collect();
    let mut dense = vec![0.0f32; h];
    let mut sparse = vec![0.0f32; h];

    let td = Instant::now();
    for _ in 0..8 {
        ffn_dense_into(&weights, &x, ActivationKind::SwiGlu, &mut dense).unwrap();
    }
    let dense_ns = td.elapsed().as_nanos();

    let ts = Instant::now();
    for _ in 0..8 {
        ffn_sparse_into(&weights, &x, &active, ActivationKind::SwiGlu, &mut sparse).unwrap();
    }
    let sparse_ns = ts.elapsed().as_nanos().max(1);
    assert!(
        dense_ns / sparse_ns >= 3,
        "expected >= 3x speedup, got {:.2}x",
        dense_ns as f64 / sparse_ns as f64
    );
}

#[test]
fn shortlist_non_ascending_and_separated_duplicates_rejected_and_trainer_sorts() {
    let sha = sha256(b"order-check");
    let lp = LayerPredictorInput {
        down_scale: 1.0,
        up_scale: 1.0,
        p_down: vec![1; 4],
        p_up: vec![1; 8],
    };
    for bad in [vec![3, 2, 1], vec![1, 3, 1], vec![2, 2]] {
        assert!(matches!(
            NeuronIndex::build(
                sha,
                1,
                2,
                4,
                8,
                2,
                4,
                std::slice::from_ref(&lp),
                &[DomainInput {
                    domain_id: 1,
                    hot_rows_per_layer: vec![vec![0]],
                    shortlist_tokens: bad.clone(),
                }],
            ),
            Err(IndexError::InvalidFormat(_))
        ));
    }

    // Trainer frequency decision picks top [5, 3, 2] then emits sorted ascending [2, 3, 5].
    let mut t = HeatmapTrainer::new(sha, 1, 2, 4, 8, 2, 3, 50, 0.05).unwrap();
    for tok in [5, 3, 2, 5, 4, 3, 5] {
        t.observe_token(1, tok).unwrap();
    }
    let idx = t.build().unwrap();
    assert_eq!(idx.view().domain_shortlist(1).unwrap(), vec![2, 3, 5]);
}

#[test]
fn vocab_shortlist_non_finite_row_falls_back_full_vocab_unless_under_two_finite() {
    let sha = sha256(b"nonfinite-fallback");
    let idx = NeuronIndex::build(
        sha,
        1,
        2,
        4,
        6,
        1,
        3,
        &[LayerPredictorInput {
            down_scale: 1.0,
            up_scale: 1.0,
            p_down: vec![1; 2],
            p_up: vec![1; 4],
        }],
        &[DomainInput {
            domain_id: 1,
            hot_rows_per_layer: vec![vec![0]],
            shortlist_tokens: vec![0, 1, 2],
        }],
    )
    .unwrap();
    let view = idx.view();
    let h = [2.0f32, 0.0];
    for bad_w in [f32::NAN, f32::INFINITY, f32::MAX] {
        let mut lm_w = vec![0.0f32; 12];
        for (row, &val) in [5.0f32, bad_w, 0.0, 11.0, -2.0, 1.0].iter().enumerate() {
            lm_w[row * 2] = val;
        }
        let head = LmHeadWeightsRef::new(6, 2, &lm_w).unwrap();
        let out = predict_vocab_with_shortlist(view, 1, &head, &h, 1.0).unwrap();
        assert_eq!(
            out,
            ShortlistOutcome::FullVocabFallback {
                token_id: 3,
                score: 22.0,
                margin: 12.0,
                evaluated_rows: 6,
                reason: FallbackReason::NonFiniteScore,
            }
        );
    }

    // Fewer than two finite candidates across full vocab returns explicit InvalidArgs.
    let mut only_one = vec![0.0f32; 12];
    for (row, &val) in [f32::NAN, f32::INFINITY, f32::NAN, 5.0, f32::MAX, f32::NEG_INFINITY]
        .iter()
        .enumerate()
    {
        only_one[row * 2] = val;
    }
    let bad_head = LmHeadWeightsRef::new(6, 2, &only_one).unwrap();
    assert!(matches!(
        predict_vocab_with_shortlist(view, 1, &bad_head, &h, 1.0),
        Err(IndexError::InvalidArgs(_))
    ));
}

#[test]
fn early_exit_and_max_abs_diff_handle_extremes_and_non_finite_strictly() {
    // 1.1 * MAX < 1.5 * MAX under StrictCodeMath must NOT overflow to inf >= inf.
    let strict = should_early_exit(
        &[f32::MAX, -0.1 * f32::MAX],
        8,
        1,
        f32::MAX,
        EarlyExitMode::StrictCodeMath,
    );
    assert!(!strict.exit);

    // Non-finite elements in max_abs_diff and cosine_similarity must error cleanly.
    assert!(matches!(
        max_abs_diff(&[f32::NAN], &[7.0]),
        Err(IndexError::InvalidArgs(_))
    ));
    assert!(matches!(
        max_abs_diff(&[1.0], &[f32::INFINITY]),
        Err(IndexError::InvalidArgs(_))
    ));
    assert!(matches!(
        cosine_similarity(&[f32::NAN, 1.0], &[1.0, 1.0]),
        Err(IndexError::InvalidArgs(_))
    ));
}

#[test]
fn sparse_ffn_predictor_avoids_intermediate_f32_overflow_and_trainer_caps_union() {
    // ANI-R2-02: [MAX, 0, 0] * [2, 0, 0] * 0.5 = MAX, then * 0.25 * [1, 2, 3] stays finite in f64 -> picks row 2.
    let sha = sha256(b"ani-r2-sparse");
    let idx = NeuronIndex::build(
        sha,
        1,
        3,
        3,
        6,
        1,
        3,
        &[LayerPredictorInput {
            down_scale: 0.5,
            up_scale: 0.25,
            p_down: vec![2, 0, 0],
            p_up: vec![1, 2, 3],
        }],
        &[DomainInput {
            domain_id: 1,
            hot_rows_per_layer: vec![vec![]],
            shortlist_tokens: vec![0, 1, 2],
        }],
    )
    .unwrap();
    let rows = predict_active_rows(idx.view(), 0, 1, &[f32::MAX, 0.0, 0.0], 1, 1).unwrap();
    assert_eq!(rows, vec![2]);

    // ANI-R2-03: Trainer enforces MAX_DOMAINS across union of observe_token + observe_ffn without mutating state on refusal.
    let max_dom = augur_neuron_index::format::MAX_DOMAINS;
    for token_first in [true, false] {
        let mut t = HeatmapTrainer::new(sha, 1, 1, 1, 6, 1, 3, 10, 0.0).unwrap();
        for dom in 0..max_dom {
            if token_first {
                t.observe_token(dom, 0).unwrap();
            } else {
                t.observe_ffn(dom, 0, &[1.0], &[1.0]).unwrap();
            }
        }
        let baseline = t.build().unwrap().as_bytes().to_vec();
        let refused = if token_first {
            t.observe_ffn(max_dom, 0, &[1.0], &[1.0])
        } else {
            t.observe_token(max_dom, 0)
        };
        assert!(matches!(refused, Err(IndexError::TooLarge)));
        assert_eq!(t.build().unwrap().as_bytes(), baseline.as_slice());
    }
}

#[test]
fn shortlist_and_early_exit_preserve_finite_margins_and_thresholds() {
    // ANI-R2-04a: Shortlist with unrepresentable f32 margin [0.75*MAX, -MAX, -MAX] routes to full vocab evaluation cleanly.
    let sha = sha256(b"ani-r2-shortlist");
    let idx = NeuronIndex::build(
        sha,
        1,
        3,
        3,
        6,
        1,
        3,
        &[LayerPredictorInput {
            down_scale: 0.5,
            up_scale: 0.25,
            p_down: vec![2, 0, 0],
            p_up: vec![1, 2, 3],
        }],
        &[DomainInput {
            domain_id: 1,
            hot_rows_per_layer: vec![vec![]],
            shortlist_tokens: vec![0, 1, 2],
        }],
    )
    .unwrap();
    let m = f32::MAX;
    let scores = [0.75 * m, -m, -m, 0.0, 1.0, m];
    let mut w = Vec::with_capacity(scores.len() * 3);
    for s in scores {
        w.extend_from_slice(&[s, 0.0, 0.0]);
    }
    let head = LmHeadWeightsRef::new(6, 3, &w).unwrap();
    let outcome = predict_vocab_with_shortlist(idx.view(), 1, &head, &[1.0, 0.0, 0.0], 1.0).unwrap();
    assert!(matches!(
        outcome,
        ShortlistOutcome::FullVocabFallback {
            token_id: 5,
            evaluated_rows: 6,
            margin,
            ..
        } if margin.is_finite()
    ));

    // ANI-R2-04b: All EarlyExitMode variants keep public f32 margins & effective thresholds finite even for [MAX, -MAX].
    for mode in [
        EarlyExitMode::StrictCodeMath,
        EarlyExitMode::Balanced,
        EarlyExitMode::FastBoilerplate,
    ] {
        let dec = should_early_exit(&[m, -m], 2, 2, m, mode);
        assert!(dec.margin.is_finite(), "{dec:?}");
        assert!(dec.effective_margin_threshold.is_finite(), "{dec:?}");
        assert!(dec.exit, "{dec:?}");

        let mid = should_early_exit(&[m, -0.2 * m], 2, 2, m, mode);
        assert!(mid.margin.is_finite(), "{mid:?}");
        assert!(mid.effective_margin_threshold.is_finite(), "{mid:?}");
        assert_eq!(mid.exit, !matches!(mode, EarlyExitMode::StrictCodeMath));
    }
}

#[test]
fn shortlist_sub_ulp_overflow_above_f32_max_triggers_fallback() {
    // ANI-R3-03: Gaps in (f32::MAX, f32::MAX + 0.5*ULP) must fall back before f64->f32 rounding hides overflow.
    let sha = sha256(b"ani-r3-shortlist-ulp");
    let layer = LayerPredictorInput {
        down_scale: 1.0,
        up_scale: 1.0,
        p_down: vec![1, 0],
        p_up: vec![1; 4],
    };
    let domain = DomainInput {
        domain_id: 7,
        shortlist_tokens: vec![0, 1, 2],
        hot_rows_per_layer: vec![vec![]],
    };
    let idx = NeuronIndex::build(sha, 1, 2, 4, 6, 1, 3, &[layer], &[domain]).unwrap();
    let m = f32::MAX;
    let first = f32::from_bits(m.to_bits() - 1);
    let ulp = m - first;

    for mul in [1.0_f32, 1.125, 1.25, 1.375, 1.5] {
        let second = -ulp * mul;
        let weights = [first, 0.0, second, 0.0, second, 0.0, 0.0, 0.0, 0.0, 0.0, m, 0.0];
        let head = LmHeadWeightsRef::new(6, 2, &weights).unwrap();
        let outcome = predict_vocab_with_shortlist(idx.view(), 7, &head, &[1.0, 0.0], 1.0).unwrap();
        if mul == 1.0 {
            assert!(
                matches!(
                    outcome,
                    ShortlistOutcome::ShortlistHit {
                        token_id: 0,
                        margin,
                        evaluated_rows: 3,
                        ..
                    } if margin == m
                ),
                "expected exact M to stay ShortlistHit, got {outcome:?}"
            );
        } else {
            assert!(
                matches!(
                    outcome,
                    ShortlistOutcome::FullVocabFallback {
                        token_id: 5,
                        reason: FallbackReason::NonFiniteScore,
                        evaluated_rows: 6,
                        margin,
                        ..
                    } if margin.is_finite()
                ),
                "expected M + {mul}*U fallback to token 5, got {outcome:?}"
            );
        }
    }
}

#[test]
fn index_view_scales_and_accessors_reject_oob_and_overflow_layers() {
    // ANI-R7-01: 1-layer index where adjacent sections hold align8 0.0 padding,
    // up_scale (0.25), and 0xff (-1i8 -> NaN f32), plus 2^64 wraparound probes.
    let model_sha = sha256(b"ani-r7-01-bounds");
    let idx = NeuronIndex::build(
        model_sha,
        1,
        4,
        8,
        16,
        2,
        4,
        &[LayerPredictorInput {
            down_scale: 0.5,
            up_scale: 0.25,
            p_down: vec![-1; 8],
            p_up: vec![-1; 16],
        }],
        &[DomainInput {
            domain_id: 1,
            hot_rows_per_layer: vec![vec![0]],
            shortlist_tokens: vec![1, 2],
        }],
    )
    .unwrap();
    let view = idx.view();
    assert_eq!(view.header().num_layers, 1);
    assert_eq!(view.down_scale(std::hint::black_box(0)), 0.5);
    assert_eq!(view.up_scale(std::hint::black_box(0)), 0.25);

    for raw_layer in [1usize, 2, 4, 1usize << 62, usize::MAX] {
        let layer = std::hint::black_box(raw_layer);
        let ds = view.down_scale(layer);
        let us = view.up_scale(layer);
        assert!(
            ds.is_finite() && ds == 1.0,
            "expected down_scale({raw_layer}) == 1.0, got {ds:?}"
        );
        assert!(
            us.is_finite() && us == 1.0,
            "expected up_scale({raw_layer}) == 1.0, got {us:?}"
        );
        assert_eq!(view.bitmask_bytes(layer, 0), None);
        assert!(!view.is_hot_neuron(layer, 0, 0));
        assert_eq!(view.p_down_row(layer, 0), None);
        assert_eq!(view.p_up_row(layer, 0), None);
    }

    for raw_idx in [1usize, 2, 4, 1usize << 62, usize::MAX] {
        let idx_val = std::hint::black_box(raw_idx);
        assert_eq!(view.domain_id_at(idx_val), None);
        assert_eq!(view.bitmask_bytes(0, idx_val), None);
        assert!(!view.is_hot_neuron(0, idx_val, 0));
    }

    for raw_r in [2usize, 4, 1usize << 62, usize::MAX] {
        let r = std::hint::black_box(raw_r);
        assert_eq!(view.p_down_row(0, r), None);
        assert_eq!(view.p_up_row(0, r), None);
    }

    for raw_row in [8usize, 64, 1usize << 62, usize::MAX] {
        let row = std::hint::black_box(raw_row);
        assert!(!view.is_hot_neuron(0, 0, row));
    }
}
