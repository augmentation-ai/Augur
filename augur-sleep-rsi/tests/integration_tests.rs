// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_sleep_rsi::consolidator::{
    compute_bounded_coherence, fsrs_retrievability, fsrs_review, srs_need_score,
    ConsolidationStatus, EpisodeInput, NightlyLiquidLoraConsolidator, ShadowEvalOutcome,
    ACTIVE_HEAD_FILENAME, LORA_CHECKPOINT_FILENAME, LORA_LEDGER_FILENAME, RATCHET_LEDGER_FILENAME,
    RED_REGRESSION_FILENAME,
};
use augur_sleep_rsi::multimodal_replay::{
    MultimodalPercept, MultimodalSleepReplayBridge, PerceptModality, MULTIMODAL_QUEUE_FILENAME,
};
use augur_sleep_rsi::rsi_ratchet::{CategoryResult, RatchetDecision, RsiBenchmarkRatchet};
use augur_sleep_rsi::security::{
    parse_json_strict, read_committed_jsonl_0600, recover_jsonl_incomplete_tail, sha256_hex,
    with_sovereign_lock,
};
use augur_sleep_rsi::{
    run_continual_sleep_bridge_cycle, ErrorKind, GENESIS_HASH, RECALL_K, SCHEMA_MULTIMODAL_PERCEPT,
    SCHEMA_SLEEP_RSI,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct ClearRoGate {
    prev: Option<std::ffi::OsString>,
}

impl ClearRoGate {
    fn acquire() -> Self {
        let prev = std::env::var_os("AUG_READONLY_GATE");
        std::env::remove_var("AUG_READONLY_GATE");
        Self { prev }
    }
}

impl Drop for ClearRoGate {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
            None => std::env::remove_var("AUG_READONLY_GATE"),
        }
    }
}

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        let dir = base.join(format!("{prefix}_{}_{}_{}", std::process::id(), seq, ns));
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self { path: dir }
    }

    fn state_dir(&self) -> PathBuf {
        self.path.join("plane1_state")
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample_episodes(count: usize) -> Vec<EpisodeInput> {
    (0..count)
        .map(|idx| EpisodeInput {
            event_id: format!("ep_{idx:03}"),
            text: format!("Replay consolidated episodic anchor item {idx}"),
            surprise: 0.4 + 0.05 * ((idx % 6) as f64),
            need: 0.5 + 0.04 * ((idx % 5) as f64),
            reps: 2,
            stability_days: Some(5.0),
            last_review_ts: Some(1_797_100_000 - ((idx as i64) * 7200)),
            group_id: format!("grp_{}", idx % 3),
            priority_boost: 0.0,
            feature_vector: None,
            is_derived: false,
            origin_kind: String::new(),
            writes_facts: false,
        })
        .collect()
}

fn sample_percept(idx: usize, modality: PerceptModality) -> MultimodalPercept {
    let mut vec = vec![0.0_f64; 32];
    vec[idx % 32] = 0.8;
    vec[(idx + 1) % 32] = 0.6;
    MultimodalPercept {
        schema_version: SCHEMA_MULTIMODAL_PERCEPT.to_string(),
        percept_id: format!("{}_{idx:04}", modality.as_str()),
        modality,
        source_sha256: format!("{idx:064x}"),
        vector_dim: 32,
        feature_vector: vec,
        exif_stripped: modality == PerceptModality::Visual,
        metadata_sanitized: true,
        has_forbidden_raw_media: false,
        transcript_or_caption: Some(format!("{} patch summary {idx}", modality.as_str())),
        notice: Some("ok".to_string()),
        surprise: 0.6,
        need: 0.7,
        reps: 0,
        stability_days: None,
        last_review_ts: None,
        group_id: format!("scene_{}", idx % 2),
    }
}

#[test]
fn t01_fsrs_read_time_bjork_monotone_and_coherence() {
    let r0 = fsrs_retrievability(0.0, 10.0).expect("r0");
    let rs = fsrs_retrievability(10.0 * 86_400.0, 10.0).expect("rs");
    let r3s = fsrs_retrievability(30.0 * 86_400.0, 10.0).expect("r3s");
    assert_eq!(r0, 1.0);
    assert!((rs - 0.9).abs() < 1e-6, "rs={rs}");
    assert!(r3s < rs);

    let rev = fsrs_review(10.0, 14.0, 5.0, 1, 20.0 * 86_400.0).expect("lapse review");
    assert!(rev.stability_days < 10.0);
    assert_eq!(rev.peak_stability_days, 14.0);

    let unrev = srs_need_score(0.7, 0, None, None, 1_797_209_000).expect("unreviewed");
    assert!(unrev.unreviewed_neutral);
    assert_eq!(unrev.effective_need, 0.7);

    let coh = compute_bounded_coherence(1000, 0.30, 8, 4, 0.0).expect("coherence");
    assert!(coh.cycle_density_honest_zero);
    assert!((coh.bounded - 0.5).abs() < 1e-3, "bounded={}", coh.bounded);
}

#[test]
fn t02_nightly_lora_excludes_derived_and_caps_recall_k() {
    let scratch = ScratchDir::new("rs_t02");
    let con = NightlyLiquidLoraConsolidator::new(&scratch.state_dir()).expect("consolidator");
    let mut raw = sample_episodes(60);
    raw.insert(
        0,
        EpisodeInput {
            event_id: "derived_bad_01".to_string(),
            text: "Derived candidate must never feed itself".to_string(),
            surprise: 1.0,
            need: 1.0,
            is_derived: true,
            ..Default::default()
        },
    );
    raw.insert(
        1,
        EpisodeInput {
            event_id: "fact_write_02".to_string(),
            text: "Fact writer row excluded".to_string(),
            surprise: 1.0,
            need: 1.0,
            writes_facts: true,
            ..Default::default()
        },
    );

    let selected = con
        .select_episodes(&raw, 1_797_209_000, RECALL_K, true)
        .expect("select");
    assert_eq!(selected.len(), RECALL_K);
    assert!(!selected.iter().any(|e| e.event_id == "derived_bad_01"));
    assert!(!selected.iter().any(|e| e.event_id == "fact_write_02"));
    assert!(selected.iter().all(|e| !e.momentum_used));
}

#[test]
fn t03_lora_manifest_chain_and_shadow_load_gate() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t03");
    let sdir = scratch.state_dir();
    let mut con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
    con.max_loadavg = 3.0;
    let eps = sample_episodes(6);

    let deferred = con
        .run_consolidation_cycle(&eps, "night_defer", 1_797_209_000, None, true, None, Some(5.5), true)
        .expect("deferred");
    assert_eq!(deferred.status, ConsolidationStatus::ShadowDeferred);
    assert!(deferred.shadow_eval.deferred_due_to_load);
    assert!(!sdir.join(LORA_LEDGER_FILENAME).exists());

    let res1 = con
        .run_consolidation_cycle(&eps, "night_ok", 1_797_209_000, None, true, None, Some(0.8), true)
        .expect("staged");
    assert_eq!(res1.status, ConsolidationStatus::Staged);
    assert!(res1.shadow_eval.shadow_passed);
    assert_eq!(res1.parent_block_sha256, GENESIS_HASH);
    assert_eq!(res1.deleted_count, 0);
    let m = res1.candidate_manifest.as_ref().expect("manifest");
    assert!(m.verify_integrity(&con.signer_seed).is_ok());

    let dir_mode = fs::symlink_metadata(&sdir).expect("dir stat").permissions().mode() & 0o777;
    let ledger_mode = fs::symlink_metadata(sdir.join(LORA_LEDGER_FILENAME))
        .expect("ledger stat")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700);
    assert_eq!(ledger_mode, 0o600);
}

#[test]
fn t04_cooperative_wake_preemption_under_25ms_and_resume() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t04");
    let sdir = scratch.state_dir();
    let con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
    let eps = sample_episodes(6);
    let wake = Arc::new(AtomicBool::new(false));
    let wake_clone = Arc::clone(&wake);
    let hook = move |step: &str| {
        if step == "synthesize_lora" {
            wake_clone.store(true, Ordering::Release);
        }
    };

    let pre = con
        .run_consolidation_cycle(
            &eps,
            "night_preempt",
            1_797_209_000,
            Some(Arc::clone(&wake)),
            true,
            Some(&hook),
            Some(0.5),
            true,
        )
        .expect("preempt");
    assert_eq!(pre.status, ConsolidationStatus::Preempted);
    assert!(pre.preemption.preempted);
    assert!(pre.preemption.checkpoint_saved);
    assert_eq!(pre.preemption.resume_step.as_deref(), Some("synthesize_lora"));
    assert!(pre.preemption.preempt_latency_ms < 25.0);
    assert!(!sdir.join(ACTIVE_HEAD_FILENAME).exists());
    assert!(sdir.join(LORA_CHECKPOINT_FILENAME).exists());

    let resumed = con
        .run_consolidation_cycle(
            &eps,
            "night_preempt",
            1_797_209_000,
            None,
            true,
            None,
            Some(0.5),
            true,
        )
        .expect("resumed");
    assert_eq!(resumed.status, ConsolidationStatus::Staged);
    assert!(resumed.shadow_eval.shadow_passed);
}

#[test]
fn t05_rsi_ratchet_promotion_auto_rollback_and_red_bank() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t05");
    let sdir = scratch.state_dir();
    let con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
    let rat = RsiBenchmarkRatchet::new(&sdir, "rsi_ratchet", 500, 0.05).expect("ratchet");
    let eps = sample_episodes(6);

    let c1 = con
        .run_consolidation_cycle(&eps, "c1", 1_797_209_000, None, true, None, Some(0.5), true)
        .expect("c1");
    let m1 = c1.candidate_manifest.as_ref().expect("m1");

    let mut cats1 = BTreeMap::new();
    cats1.insert(
        "memory".to_string(),
        CategoryResult::Counts {
            baseline_passed: 8,
            baseline_total: 10,
            candidate_passed: 9,
            candidate_total: 10,
        },
    );
    cats1.insert(
        "reasoning".to_string(),
        CategoryResult::Counts {
            baseline_passed: 9,
            baseline_total: 10,
            candidate_passed: 9,
            candidate_total: 10,
        },
    );
    cats1.insert(
        "coding".to_string(),
        CategoryResult::Counts {
            baseline_passed: 7,
            baseline_total: 10,
            candidate_passed: 8,
            candidate_total: 10,
        },
    );

    let b42_ok = vec![(
        "alpha consolidation axis".to_string(),
        "distinct heldout verification outcome".to_string(),
    )];
    let probes_ok = vec![(0.92, true), (0.88, true), (0.79, false), (0.94, true)];

    let r1 = rat
        .evaluate_and_commit(
            m1,
            &cats1,
            0.01,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&c1.shadow_eval),
            false,
            true,
        )
        .expect("r1");
    assert_eq!(r1.decision, RatchetDecision::Promoted);
    assert!(r1.passed);
    let b1_sha = c1.candidate_block_sha256.clone().expect("b1 sha");
    assert_eq!(con.active_block_sha256().expect("active"), b1_sha);

    // Cycle 2: mean increases, BUT reasoning drops 9/10 -> 8/10 => must auto-rollback & append RED row
    let c2 = con
        .run_consolidation_cycle(&eps, "c2", 1_797_209_060, None, true, None, Some(0.5), true)
        .expect("c2");
    assert_eq!(c2.parent_block_sha256, b1_sha);
    let m2 = c2.candidate_manifest.as_ref().expect("m2");

    let mut cats2 = BTreeMap::new();
    cats2.insert(
        "memory".to_string(),
        CategoryResult::Counts {
            baseline_passed: 9,
            baseline_total: 10,
            candidate_passed: 10,
            candidate_total: 10,
        },
    );
    cats2.insert(
        "reasoning".to_string(),
        CategoryResult::Counts {
            baseline_passed: 9,
            baseline_total: 10,
            candidate_passed: 8,
            candidate_total: 10,
        },
    );
    cats2.insert(
        "coding".to_string(),
        CategoryResult::Counts {
            baseline_passed: 8,
            baseline_total: 10,
            candidate_passed: 10,
            candidate_total: 10,
        },
    );

    let r2 = rat
        .evaluate_and_commit(
            m2,
            &cats2,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&c2.shadow_eval),
            false,
            true,
        )
        .expect("r2");
    assert_eq!(r2.decision, RatchetDecision::RolledBack);
    assert!(r2.rolled_back);
    assert_eq!(r2.active_block_sha256_after, b1_sha);
    assert_eq!(con.active_block_sha256().expect("restored"), b1_sha);
    assert!(r2.red_regressions_appended >= 1);

    let red_text = fs::read_to_string(sdir.join(RED_REGRESSION_FILENAME)).expect("red bank");
    assert!(red_text.contains("\"category\":\"reasoning\""));

    let replayed = con
        .select_episodes(&eps, 1_797_209_100, RECALL_K, true)
        .expect("replayed");
    assert!(replayed.iter().any(|e| e.event_id.starts_with("redreg_")));

    // Stale validly-signed candidate targeting GENESIS_HASH after b1 promoted must fail lineage check
    let r_stale = rat
        .evaluate_and_commit(
            m1,
            &cats1,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&c1.shadow_eval),
            false,
            false,
        )
        .expect("r_stale");
    assert_eq!(r_stale.decision, RatchetDecision::RolledBack);
    assert!(r_stale.failures.iter().any(|f| f.starts_with("lineage_parent_mismatch:")));

    // Tampered manifest + sham tie + same-family judge must all fail closed
    let mut tampered = m2.clone();
    tampered.rank = 16;
    let r_bad = rat
        .evaluate_and_commit(
            &tampered,
            &cats1,
            0.10,
            &probes_ok,
            &b42_ok,
            "gen_a",
            "judge_a",
            "oracle_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&c2.shadow_eval),
            false,
            false,
        )
        .expect("r_bad");
    assert_eq!(r_bad.decision, RatchetDecision::RolledBack);
    assert!(r_bad.failures.iter().any(|f| f.starts_with("manifest:")));
    assert!(r_bad.failures.iter().any(|f| f.starts_with("matched_sham_margin:")));
    assert!(r_bad.failures.iter().any(|f| f.starts_with("brief42:")));
}

#[test]
fn t06_multimodal_replay_bridge_bounds_and_scrub_refusals() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t06");
    let sdir = scratch.state_dir();
    let bridge = MultimodalSleepReplayBridge::new(&sdir, 32, "multimodal_replay", 500).expect("bridge");

    let mut p_vis = sample_percept(1, PerceptModality::Visual);
    let mut p_aud = sample_percept(2, PerceptModality::Audio);
    p_vis.group_id = "pair_01".to_string();
    p_aud.group_id = "pair_01".to_string();

    let out = bridge
        .build_replay_queue(&[p_vis, p_aud], None, 1_797_209_000, RECALL_K, true)
        .expect("queue");
    assert_eq!(out.queued_count, 2);
    assert_eq!(out.visual_count, 1);
    assert_eq!(out.audio_count, 1);
    assert!(!out.raw_media_retained);
    assert!(!out.pii_retained);
    assert!(out.zero_llm);
    let qmode = fs::symlink_metadata(sdir.join(MULTIMODAL_QUEUE_FILENAME))
        .expect("queue mode")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(qmode, 0o600);

    // Cap at RECALL_K = 50
    let many: Vec<MultimodalPercept> = (0..60)
        .map(|i| sample_percept(i, PerceptModality::Visual))
        .collect();
    let bounded = bridge
        .build_replay_queue(&many, None, 1_797_209_000, RECALL_K, false)
        .expect("bounded");
    assert_eq!(bounded.queued_count, RECALL_K);

    // Security refusals: raw media, unstripped EXIF, PII/IPv4/secrets, JSON raw_bytes key
    let mut bad_raw = sample_percept(90, PerceptModality::Visual);
    bad_raw.has_forbidden_raw_media = true;
    assert_eq!(
        bridge.sanitize_percept(&bad_raw, None, 1_797_209_000).expect_err("raw").kind,
        ErrorKind::SecurityIsolation
    );

    let mut bad_exif = sample_percept(91, PerceptModality::Visual);
    bad_exif.exif_stripped = false;
    assert_eq!(
        bridge.sanitize_percept(&bad_exif, None, 1_797_209_000).expect_err("exif").kind,
        ErrorKind::SecurityIsolation
    );

    let mut bad_pii = sample_percept(92, PerceptModality::Audio);
    bad_pii.transcript_or_caption = Some(concat!("user@example.com via 100.64", ".0.10").to_string());
    assert_eq!(
        bridge.sanitize_percept(&bad_pii, None, 1_797_209_000).expect_err("pii").kind,
        ErrorKind::SecurityIsolation
    );

    let raw_json = parse_json_strict(
        r#"{"schema_version":"augur.multimodal-percept/1","percept_id":"v1","modality":"visual","source_sha256":"0000000000000000000000000000000000000000000000000000000000000001","vector_dim":4,"feature_vector":[1,0,0,0],"metadata_sanitized":true,"raw_bytes":"deadbeef","visual":{"exif_stripped":true}}"#,
    )
    .expect("json");
    assert_eq!(
        MultimodalPercept::from_json(&raw_json).expect_err("raw_bytes json").kind,
        ErrorKind::SecurityIsolation
    );
}

#[test]
fn t07_ro_gate_plane1_isolation_symlinks_dry_run_and_integrated_cycle() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t07");
    let sdir = scratch.state_dir();
    let eps = sample_episodes(5);

    std::env::remove_var("AUG_READONLY_GATE");
    let con = NightlyLiquidLoraConsolidator::new(&sdir).expect("con");
    let dry = con
        .run_consolidation_cycle(&eps, "dry", 1_797_209_000, None, true, None, Some(0.4), false)
        .expect("dry");
    assert_eq!(dry.mode, "dry_run");
    assert!(!sdir.exists());

    // Strict AUG_READONLY_GATE rc=64 on BOTH "1" and " 0"
    for gate_val in ["1", " 0"] {
        std::env::set_var("AUG_READONLY_GATE", gate_val);
        let err = con
            .run_consolidation_cycle(&eps, "ro", 1_797_209_000, None, true, None, Some(0.4), true)
            .expect_err("ro gate");
        assert_eq!(err.kind, ErrorKind::ReadOnlyGate);
        assert_eq!(err.exit_code(), 64);

        let mut cats = BTreeMap::new();
        cats.insert(
            "memory".to_string(),
            CategoryResult::Scores {
                baseline_score: 0.7,
                candidate_score: 0.85,
            },
        );
        let err2 = run_continual_sleep_bridge_cycle(
            &sdir,
            &eps,
            &[],
            &cats,
            0.0,
            "ro_int",
            1_797_209_000,
            32,
            None,
            Some(0.4),
            true,
        )
        .expect_err("ro int");
        assert_eq!(err2.exit_code(), 64);
    }
    std::env::remove_var("AUG_READONLY_GATE");

    // Plane 1 isolation refuses the companion runtime, owner live store, workspace, .., and symlinks (rc=65)
    for bad_path in [
        Path::new("/tmp/fixture/the companion runtime"),
        Path::new("/tmp/fixture/owner_context"),
        Path::new("/tmp/workspace_memory"),
        Path::new("/tmp/shared/augur_state"),
        Path::new("/tmp/state/../escape"),
    ] {
        let err = NightlyLiquidLoraConsolidator::new(bad_path).expect_err("isolation");
        assert_eq!(err.kind, ErrorKind::SecurityIsolation);
        assert_eq!(err.exit_code(), 65);
    }

    let sym_dir = scratch.path.join("sym_parent");
    std::os::unix::fs::symlink(&scratch.path, &sym_dir).expect("symlink");
    let err_sym = NightlyLiquidLoraConsolidator::new(&sym_dir.join("plane1")).expect_err("symlink");
    assert_eq!(err_sym.exit_code(), 65);

    // Duplicate JSON keys rejected fail-closed
    let dup = parse_json_strict(r#"{"a":1,"a":2}"#).expect_err("dup key");
    assert_eq!(dup.exit_code(), 65);

    // Full end-to-end native Rust integrated cycle
    let mut cats = BTreeMap::new();
    cats.insert(
        "memory".to_string(),
        CategoryResult::Counts {
            baseline_passed: 8,
            baseline_total: 10,
            candidate_passed: 9,
            candidate_total: 10,
        },
    );
    let integ = run_continual_sleep_bridge_cycle(
        &sdir,
        &eps,
        &[sample_percept(1, PerceptModality::Visual)],
        &cats,
        0.0,
        "nightly_int",
        1_797_209_000,
        32,
        None,
        Some(0.5),
        true,
    )
    .expect("integrated cycle");
    assert_eq!(integ.schema_version, SCHEMA_SLEEP_RSI);
    assert_eq!(integ.status, "PROMOTED");
    assert_eq!(integ.deleted_count, 0);
    assert!(sdir.join(RATCHET_LEDGER_FILENAME).exists());
    assert!(sdir.join(ACTIVE_HEAD_FILENAME).exists());
    assert_ne!(sha256_hex(b"ok"), GENESIS_HASH);

    // Non-0600 file mode and hardlinked ledger files must fail closed (rc=65)
    let hl_path = sdir.join("hardlink_probe");
    fs::hard_link(sdir.join(RATCHET_LEDGER_FILENAME), &hl_path).expect("hardlink");
    let hl_err = augur_sleep_rsi::security::read_verified_0600(&hl_path).expect_err("hardlink refused");
    assert_eq!(hl_err.exit_code(), 65);
    let _ = fs::remove_file(&hl_path);

    let mode_probe = sdir.join(ACTIVE_HEAD_FILENAME);
    fs::set_permissions(&mode_probe, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    let mode_err = con.active_block_sha256().expect_err("0644 refused");
    assert_eq!(mode_err.exit_code(), 65);
}

#[test]
fn t08_resume_after_preemption_at_sign_manifest_shadow_eval_stage_and_cloud_secret_wording() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let eps = sample_episodes(6);

    for (idx, preempt_step) in ["sign_manifest", "shadow_eval", "stage_candidate"].iter().enumerate() {
        let scratch = ScratchDir::new("rs_t08");
        let sdir = scratch.state_dir();
        let con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
        let wake = Arc::new(AtomicBool::new(false));
        let wake_clone = Arc::clone(&wake);
        let hook = move |step: &str| {
            if step == *preempt_step {
                wake_clone.store(true, Ordering::Release);
            }
        };
        let sid = format!("preempt_resume_{idx}");
        let pre = con
            .run_consolidation_cycle(
                &eps,
                &sid,
                1_797_209_100,
                Some(Arc::clone(&wake)),
                true,
                Some(&hook),
                Some(0.5),
                true,
            )
            .expect("preempt");
        assert_eq!(pre.status, ConsolidationStatus::Preempted);
        assert!(pre.preemption.checkpoint_saved);
        assert!(pre.preemption.preempt_latency_ms < 25.0);
        assert_eq!(pre.preemption.resume_step.as_deref(), Some(*preempt_step));

        let resumed = con
            .run_consolidation_cycle(&eps, &sid, 1_797_209_100, None, true, None, Some(0.5), true)
            .expect("resume must reconstruct missing state cleanly");
        assert_eq!(resumed.status, ConsolidationStatus::Staged);
        assert!(resumed.shadow_eval.shadow_passed);
        assert!(resumed.candidate_manifest.is_some());
    }

    // P3-2 regression: benign prose words ("Asia", "fantasia") allowed while AWS/GCP prefixes refused
    let ok_asia = augur_sleep_rsi::security::sanitize_clean_text(
        "Cross-region travel from Asia and fantasia motif notes",
        "caption",
        256,
    );
    assert!(ok_asia.is_ok(), "benign text with Asia/fantasia must pass");
    let bad_aws = augur_sleep_rsi::security::sanitize_clean_text(
        &format!("leaked token {}1234567890ABCDEF", "AKIA"),
        "caption",
        256,
    );
    assert!(bad_aws.is_err(), "real AWS AKIA credential must be rejected");
}

#[test]
fn t09_atomic_ratchet_commit_recovery_and_incomplete_tail() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t09");
    let sdir = scratch.state_dir();
    let con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
    let rat = RsiBenchmarkRatchet::new(&sdir, "rsi_ratchet", 500, 0.05).expect("ratchet");
    let eps = sample_episodes(6);

    let mut cats_ok = BTreeMap::new();
    cats_ok.insert(
        "memory".to_string(),
        CategoryResult::Counts {
            baseline_passed: 8,
            baseline_total: 10,
            candidate_passed: 9,
            candidate_total: 10,
        },
    );
    let b42_ok = vec![(
        "alpha consolidation axis".to_string(),
        "distinct heldout verification outcome".to_string(),
    )];
    let probes_ok = vec![(0.92, true), (0.88, true), (0.79, false), (0.94, true)];

    let c1 = con
        .run_consolidation_cycle(&eps, "c1", 1_797_209_000, None, true, None, Some(0.5), true)
        .expect("c1");
    let m1 = c1.candidate_manifest.as_ref().expect("m1");
    let r1 = rat
        .evaluate_and_commit(
            m1,
            &cats_ok,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&c1.shadow_eval),
            false,
            true,
        )
        .expect("r1 promoted");
    assert_eq!(r1.decision, RatchetDecision::Promoted);
    let b1_sha = m1.block_sha256.clone();
    assert_eq!(con.active_block_sha256().unwrap(), b1_sha);

    // Stage c2 cleanly before testing failed ratchet commit
    let c2 = con
        .run_consolidation_cycle(&eps, "c2", 1_797_209_060, None, true, None, Some(0.5), true)
        .expect("c2");
    let m2 = c2.candidate_manifest.as_ref().expect("m2");

    // Simulate ledger write failure (chmod 0400 on ratchet_ledger.jsonl): candidate m2 MUST NOT activate!
    let ledger_path = sdir.join(RATCHET_LEDGER_FILENAME);
    fs::set_permissions(&ledger_path, fs::Permissions::from_mode(0o400)).unwrap();
    let fail_res = rat.evaluate_and_commit(
        m2,
        &cats_ok,
        0.0,
        &probes_ok,
        &b42_ok,
        "nightly_lora_synthesizer_v1",
        "frozen_rsi_oracle_v1",
        "synthesizer_family",
        "oracle_family",
        true,
        "heldout_rsi_v1",
        0.0,
        Some(&c2.shadow_eval),
        false,
        true,
    );
    assert!(fail_res.is_err(), "ratchet commit must fail when ledger write fails");
    fs::set_permissions(&ledger_path, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(con.active_block_sha256().unwrap(), b1_sha);

    // Inject an unterminated 500-byte interrupted ledger tail AND stale unbacked active_head pointing to m2
    let orig_ledger = fs::read_to_string(&ledger_path).unwrap();
    let partial_tail = "{\"schema_version\":\"augur.sleep-consolidation-rsi/1\",\"partial\":".repeat(9);
    let partial_500 = &partial_tail.as_bytes()[..499.min(partial_tail.len())];
    let mut interrupted = orig_ledger.into_bytes();
    interrupted.extend_from_slice(partial_500);
    fs::write(&ledger_path, &interrupted).unwrap();
    fs::set_permissions(&ledger_path, fs::Permissions::from_mode(0o600)).unwrap();

    // Unbacked head mutation without ledger commit must NOT fool fresh reader
    let head_path = sdir.join(ACTIVE_HEAD_FILENAME);
    let bogus_head = format!(
        "{{\"block_id\":\"{}\",\"block_sha256\":\"{}\",\"cycle\":99,\"parent_block_sha256\":\"{}\",\"schema_version\":\"{}\",\"updated_utc\":\"2026-12-14T00:00:00Z\"}}\n",
        m2.block_id, m2.block_sha256, b1_sha, SCHEMA_SLEEP_RSI
    );
    fs::write(&head_path, bogus_head).unwrap();
    fs::set_permissions(&head_path, fs::Permissions::from_mode(0o600)).unwrap();

    let (rows_before, had_tail) = read_committed_jsonl_0600(&ledger_path).unwrap();
    assert!(had_tail);
    assert_eq!(rows_before.len(), 1);
    assert_eq!(
        con.active_block_sha256().unwrap(),
        b1_sha,
        "fresh reader must ignore incomplete tail and derive activation from committed ledger"
    );
    assert_eq!(
        rat.recover_committed_state().unwrap(),
        b1_sha,
        "recover_committed_state must reconcile head back to committed b1_sha"
    );
    assert!(!recover_jsonl_incomplete_tail(&ledger_path).unwrap());

    // Retry cleanly after interrupted commit commits r2 cleanly!
    let r2_retry = rat
        .evaluate_and_commit(
            m2,
            &cats_ok,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&c2.shadow_eval),
            false,
            true,
        )
        .expect("retry after interrupted commit recovers tail cleanly");
    assert_eq!(r2_retry.decision, RatchetDecision::Promoted);
    assert_eq!(con.active_block_sha256().unwrap(), m2.block_sha256);
    let (_, still_has_tail) = read_committed_jsonl_0600(&ledger_path).unwrap();
    assert!(!still_has_tail);
    assert!(!recover_jsonl_incomplete_tail(&ledger_path).unwrap());
}

#[test]
fn t10_ratchet_refuses_unstaged_deferred_or_missing_shadow_evidence() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t10");
    let sdir = scratch.state_dir();
    let mut con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
    con.max_loadavg = 3.0;
    let rat = RsiBenchmarkRatchet::new(&sdir, "rsi_ratchet", 500, 0.05).expect("ratchet");
    let eps = sample_episodes(6);

    let deferred = con
        .run_consolidation_cycle(&eps, "c_def", 1_797_209_000, None, true, None, Some(6.5), true)
        .expect("deferred");
    assert_eq!(deferred.status, ConsolidationStatus::ShadowDeferred);
    let m_def = deferred.candidate_manifest.as_ref().expect("manifest exists");
    assert!(!sdir.join(LORA_LEDGER_FILENAME).exists());

    let mut cats_ok = BTreeMap::new();
    cats_ok.insert(
        "memory".to_string(),
        CategoryResult::Counts {
            baseline_passed: 8,
            baseline_total: 10,
            candidate_passed: 9,
            candidate_total: 10,
        },
    );
    let b42_ok = vec![(
        "alpha consolidation axis".to_string(),
        "distinct heldout verification outcome".to_string(),
    )];
    let probes_ok = vec![(0.92, true), (0.88, true), (0.79, false), (0.94, true)];

    // 1) shadow_eval = None MUST NOT promote unstaged candidate
    let r_none = rat
        .evaluate_and_commit(
            m_def,
            &cats_ok,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            None,
            false,
            true,
        )
        .expect("r_none");
    assert_eq!(r_none.decision, RatchetDecision::RolledBack);
    assert!(r_none.failures.iter().any(|f| f == "shadow:missing_shadow_eval"));
    assert!(r_none.failures.iter().any(|f| f == "shadow:unstaged_candidate"));
    assert_eq!(con.active_block_sha256().unwrap(), GENESIS_HASH);

    // 2) deferred shadow_eval MUST NOT promote
    let r_def = rat
        .evaluate_and_commit(
            m_def,
            &cats_ok,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&deferred.shadow_eval),
            false,
            true,
        )
        .expect("r_def");
    assert_eq!(r_def.decision, RatchetDecision::RolledBack);
    assert!(r_def.failures.iter().any(|f| f == "shadow:shadow_deferred"));
    assert!(r_def.failures.iter().any(|f| f == "shadow:unstaged_candidate"));
    assert_eq!(con.active_block_sha256().unwrap(), GENESIS_HASH);

    // 3) Synthetic passing ShadowEvalOutcome WITHOUT staged LORA_LEDGER_FILENAME row MUST NOT promote
    let fake_shadow = ShadowEvalOutcome {
        status: "shadow_passed".to_string(),
        shadow_passed: true,
        deferred_due_to_load: false,
        loadavg1: 0.4,
        max_loadavg: 3.0,
        sig_verified: true,
        runtime_hash_verified: true,
        probes_checked: 1,
        max_delta_norm: 0.5,
        min_delta_norm: 0.5,
    };
    let r_unstaged = rat
        .evaluate_and_commit(
            m_def,
            &cats_ok,
            0.0,
            &probes_ok,
            &b42_ok,
            "nightly_lora_synthesizer_v1",
            "frozen_rsi_oracle_v1",
            "synthesizer_family",
            "oracle_family",
            true,
            "heldout_rsi_v1",
            0.0,
            Some(&fake_shadow),
            false,
            false,
        )
        .expect("r_unstaged");
    assert_eq!(r_unstaged.decision, RatchetDecision::RolledBack);
    assert!(r_unstaged.failures.iter().any(|f| f == "shadow:unstaged_candidate"));
    assert_eq!(con.active_block_sha256().unwrap(), GENESIS_HASH);
}

#[test]
fn t11_wake_preemption_does_not_wait_for_busy_checkpoint() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("rs_t11");
    let sdir = scratch.state_dir();
    let con = NightlyLiquidLoraConsolidator::new(&sdir).expect("consolidator");
    let eps = sample_episodes(6);

    let wake = Arc::new(AtomicBool::new(false));
    let (start, wait_start) = std::sync::mpsc::channel();
    let (locked, wait_lock) = std::sync::mpsc::channel();
    let (release, wait_release) = std::sync::mpsc::channel();
    let timeout = std::time::Duration::from_secs(3);
    let holder = std::thread::spawn(move || {
        wait_start.recv_timeout(timeout).unwrap();
        with_sovereign_lock(&sdir, false, |_dir| {
            locked.send(()).unwrap();
            wait_release.recv_timeout(timeout).unwrap();
            Ok(())
        }).expect("bg lock hold");
    });
    let hook = |step: &str| {
        if step == "synthesize_lora" {
            start.send(()).unwrap();
            wait_lock.recv_timeout(timeout).unwrap();
            wake.store(true, Ordering::Release);
        }
    };

    let pre = con
        .run_consolidation_cycle(
            &eps,
            "night_contended",
            1_797_209_200,
            Some(Arc::clone(&wake)),
            true,
            Some(&hook),
            Some(0.5),
            true,
        )
        .expect("contended preempt");
    release.send(()).unwrap();
    holder.join().expect("holder thread");
    assert_eq!(pre.status, ConsolidationStatus::Preempted);
    assert!(pre.preemption.preempted);
    assert!(!pre.preemption.checkpoint_saved);
}

#[test]
fn direct_writers_obey_gate_and_storage_limits() {
    use augur_sleep_rsi::security::*;
    let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _env = ClearRoGate::acquire();
    let scratch = ScratchDir::new("guard");
    let dir = scratch.state_dir();
    let dst = dir.join("test.jsonl");
    std::env::set_var("AUG_READONLY_GATE", "1");
    let row = JsonVal::Obj(BTreeMap::new());
    for result in [
        ensure_safe_dir_0700(&dir, true).map(drop),
        atomic_write_bytes_0600(&dst, b"abc"),
        atomic_write_bytes_0600_nosync(&dst, b"abc"),
        append_jsonl_0600(&dst, &row),
        recover_jsonl_incomplete_tail(&dst).map(drop),
        with_sovereign_lock(&dir, false, |_| Ok(())),
    ] {
        assert_eq!(result.unwrap_err().exit_code(), 64);
    }
    assert!(!dir.exists());
    std::env::set_var("AUG_READONLY_GATE", "0");
    atomic_write_bytes_0600(&dst, b"{}\n{\xC3").unwrap();
    assert_eq!(read_committed_jsonl_0600(&dst).unwrap().0.len(), 1);
    assert!(recover_jsonl_incomplete_tail(&dst).unwrap());
    assert_eq!(fs::read(&dst).unwrap(), b"{}\n");
    let alias = dir.join("alias");
    fs::hard_link(&dst, &alias).unwrap();
    assert!(atomic_write_bytes_0600(&dst, b"").is_err());
    fs::remove_file(alias).unwrap();
    fs::File::options().write(true).open(&dst).unwrap().set_len(16 * 1024 * 1024).unwrap();
    assert!(append_jsonl_0600(&dst, &row).is_err());
    assert_eq!(fs::metadata(&dst).unwrap().len(), 16 * 1024 * 1024);
}

#[test]
fn reject_private_text_and_ambiguous_episode_ids() {
    let scratch = ScratchDir::new("text");
    let con = NightlyLiquidLoraConsolidator::new(&scratch.state_dir()).unwrap();
    let mut batch = sample_episodes(2);
    batch[1].event_id = batch[0].event_id.clone();
    assert!(con.select_episodes(&batch, 1_797_209_200, 2, false).is_err());
    for text in ["password = example", "api_key: example", "tel +1 (202) 555-0142",
        "personal 000-00-0000", concat!("see [2001:", "db8::1]"), "name@example.invalid"] {
        assert!(augur_sleep_rsi::security::sanitize_clean_text(text, "fixture", 8).is_err());
    }
}

#[test]
fn replay_is_order_independent_and_wake_skips_media() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    let scratch = ScratchDir::new("order");
    let dir = scratch.state_dir();
    let bridge = MultimodalSleepReplayBridge::new(&dir, 32, "replay", 100).unwrap();
    let mut batch = vec![sample_percept(2, PerceptModality::Visual),
        sample_percept(4, PerceptModality::Visual), sample_percept(2, PerceptModality::Audio)];
    let build = |b: &[MultimodalPercept]| bridge.build_replay_queue(b, None, 1_797_209_200, 3, false);
    let first = build(&batch).unwrap();
    batch.reverse();
    assert_eq!(first.queue_sha256, build(&batch).unwrap().queue_sha256);
    batch.push(batch[0].clone());
    assert!(build(&batch).is_err());
    let out = run_continual_sleep_bridge_cycle(&dir, &[], &batch, &BTreeMap::new(), 0.0, "awake", 1_797_209_200, 32,
        Some(Arc::new(AtomicBool::new(true))), Some(0.5), true).unwrap();
    assert_eq!(out.status, "preempted");
}

#[test]
fn w6_normalized_assignments_and_token_prefixes() {
    use augur_sleep_rsi::security::sanitize_clean_text as clean;
    let mut admitted = Vec::new();
    for field in [
        "private key", "PRIVATE_KEY", "access key", "access_key", "access-key",
        "client secret", "credential", "masterkey", "master key", "master_key",
    ] {
        for sep in [" = ", ": "] {
            if clean(&format!("field '{field}'{sep}sample"), "fixture", 256).is_ok() {
                admitted.push(field);
            }
        }
    }
    for prefix in ["sk-", "gho_", "glpat-", "hf_", "whsec_", "SG."] {
        if clean(&format!("note: {prefix}sample_value"), "fixture", 256).is_ok() {
            admitted.push(prefix);
        }
    }
    assert!(admitted.is_empty(), "{admitted:?}");
    assert!(clean("Review task-order and credential handling", "fixture", 256).is_ok());
}

#[test]
fn w6_scopes_and_addresses() {
    use augur_sleep_rsi::security::sanitize_clean_text as clean;
    for text in ["compare a::b with c::d", "use A::B;", "let c::d()"] {
        assert_eq!(clean(text, "fixture", 256).unwrap(), text);
    }
    for text in ["::1", "::", concat!("2001:", "db8::1"), concat!("fe80", "::a%eth0"), concat!("1:", ":2"), concat!("[a:", ":b]:443"),
                 "c::d/64", concat!("fd00:1:2", ":3:4:5:6:7")] {
        assert!(clean(text, "fixture", 256).is_err(), "{text}");
    }
}

#[test]
fn w6_write_gate_requires_unset_or_exact_zero() {
    use augur_sleep_rsi::security::require_write_allowed;
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _ro = ClearRoGate::acquire();
    require_write_allowed("test").unwrap();
    for gate in ["0", "", " 0", "0 ", "00", "false", "1"] {
        std::env::set_var("AUG_READONLY_GATE", gate);
        let result = require_write_allowed("test");
        if gate == "0" {
            result.unwrap();
        } else {
            assert_eq!(result.unwrap_err().exit_code(), 64);
        }
    }
}
