// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

use augur_distill_evolution::curator::{curate_speculative_kl, FrontierTraceRecord, SpeculativeKlRecord};
use augur_distill_evolution::distill::{
    run_bridge, scrub_secrets, validate_cluster_id, verify_heatmap_crc, RawDistillInput,
};
use augur_distill_evolution::mesh_card::{
    sign_request_header, validate_endpoint_ssrf_safe, validate_perf_telemetry, verify_request_header,
    MeshRegistry, MeshRole,
};
use augur_distill_evolution::visual_triage::triage_rgba_frame;

#[test]
fn test_7_domain_bridge_scrub_cluster_null_and_crc() {
    let inputs = vec![
        RawDistillInput {
            source_kind: "bus".into(),
            seq: 1,
            text: concat!(
                "hello ",
                "sk-",
                "abcdef0123456789abcdef ",
                "hf_",
                "0123456789abcdef01"
            )
            .into(),
            has_tool_metadata: false,
            experts: vec![(0, 10)],
            cluster: Some("~".into()),
        },
        // Duplicate text under same source is dropped
        RawDistillInput {
            source_kind: "bus".into(),
            seq: 2,
            text: concat!(
                "hello ",
                "sk-",
                "abcdef0123456789abcdef ",
                "hf_",
                "0123456789abcdef01"
            )
            .into(),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 3,
            text: "idle engineering proposal".into(),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 4,
            text: "cargo clippy crate::mesh check".into(),
            has_tool_metadata: false,
            experts: vec![(1, 3)],
            cluster: Some("cluster_01".into()),
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 5,
            text: "def refactor_kernel(): pass".into(),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 6,
            text: "{\"schema\":\"v1\"}".into(),
            has_tool_metadata: true,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 7,
            text: "analyze multimodal rgba stream".into(),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 8,
            text: "x".repeat(2100),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 9,
            text: "short".into(),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
        RawDistillInput {
            source_kind: "traj".into(),
            seq: 10,
            text: "general summary of balanced routing telemetry over medium prompt lengths".into(),
            has_tool_metadata: false,
            experts: vec![],
            cluster: None,
        },
    ];

    let out = run_bridge(&inputs);
    assert_eq!(out.stats.duplicates_dropped, 1);
    assert_eq!(out.stats.idle_stubs_dropped, 1);
    assert_eq!(out.stats.secrets_scrubbed, 4);
    assert_eq!(out.corpus_rows.len(), 8);
    assert_eq!(out.observation_rows.len(), 8);

    // "~" sentinel is strictly disallowed in JSONL observation cluster fields (emits null)
    let first_obs_json = out.observation_rows[0].to_json_line();
    assert!(first_obs_json.contains("\"cluster\":null"), "got {first_obs_json}");
    assert_eq!(validate_cluster_id(Some("bad/cluster!")), None);
    assert_eq!(validate_cluster_id(Some("valid_cluster-7")), Some("valid_cluster-7".into()));

    // All 7 domains signed in AUGNIDX1 heatmap with valid CRC
    assert_eq!(verify_heatmap_crc(&out.heatmap_text).unwrap(), 7);
    let mut bad = out.heatmap_text.clone();
    bad.push('0');
    assert!(verify_heatmap_crc(&bad).is_err());

    let sample_tok = concat!("Bearer abcdefghijklmnop ", "AIza", "SyD_0123456789012345");
    let (scrubbed, n) = scrub_secrets(sample_tok);
    assert_eq!(n, 2);
    assert!(!scrubbed.contains("SyD_012345"));
}

#[test]
fn test_speculative_kl_curator_outputs_dedup_and_frontier_redaction() {
    let kl = vec![
        SpeculativeKlRecord {
            id: Some("r1".into()),
            context: vec![10, 20, 30],
            accepted_token: 99,
            rejected_token: 12,
            target_dist: vec![(99, 0.85), (12, 0.15)],
            draft_dist: vec![(12, 0.80), (99, 0.20)],
        },
        // Duplicate context tail + pair should be deduplicated
        SpeculativeKlRecord {
            id: Some("r1-dup".into()),
            context: vec![10, 20, 30],
            accepted_token: 99,
            rejected_token: 12,
            target_dist: vec![(99, 0.85)],
            draft_dist: vec![(99, 0.20)],
        },
        // Invalid accepted == rejected filtered
        SpeculativeKlRecord {
            id: None,
            context: vec![5],
            accepted_token: 4,
            rejected_token: 4,
            target_dist: vec![],
            draft_dist: vec![],
        },
    ];
    let frontier = vec![FrontierTraceRecord {
        prompt: concat!("Build rust crate check ", "AKIA", "IOSFODNN7EXAMPLE cleanly").into(),
        chosen: "Clean output".into(),
        rejected: Some("Noisy output".into()),
        model: "teacher".into(),
    }];
    let res = curate_speculative_kl(&kl, &frontier, 1);
    assert_eq!(res.dedup_dropped, 1);
    assert_eq!(res.invalid_rows, 1);
    assert_eq!(res.eagle_draft_sft.len(), 1);
    assert_eq!(res.router_calib.len(), 2);
    assert_eq!(res.dpo_pairs.len(), 2);
    assert!(res.eagle_draft_sft[0].kl_surprisal > 1.0);
    assert!(!res.router_calib[1].id.is_empty());
}

#[test]
fn test_visual_triage_detects_anomalies_and_normalizes_embedding() {
    let (w, h) = (32usize, 32usize);

    let black = vec![0u8; w * h * 4];
    let r_black = triage_rgba_frame(w, h, &black).unwrap();
    assert!(r_black.anomalies.contains(&"black_frame"));
    assert_eq!(r_black.severity, "P1");

    let mut white = vec![255u8; w * h * 4];
    for p in white.as_chunks_mut::<4>().0 {
        p[0] = 250;
        p[1] = 250;
        p[2] = 250;
        p[3] = 255;
    }
    let r_hud = triage_rgba_frame(w, h, &white).unwrap();
    assert!(r_hud.anomalies.contains(&"hud_clipping_or_overbright"));

    let mut spike = vec![30u8; w * h * 4];
    for y in 0..8 {
        for x in 0..8 {
            let off = (y * w + x) * 4;
            spike[off] = 255;
            spike[off + 1] = 255;
            spike[off + 2] = 255;
            spike[off + 3] = 255;
        }
    }
    let r_spike = triage_rgba_frame(w, h, &spike).unwrap();
    assert!(r_spike.anomalies.contains(&"luminance_spike"));

    let flat_void = vec![128u8; w * h * 4];
    let r_void = triage_rgba_frame(w, h, &flat_void).unwrap();
    assert!(r_void.anomalies.contains(&"terrain_hole_or_void"));
    assert_eq!(r_void.severity, "P1");

    let mut textured = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let checker = if (x + y) % 2 == 0 { 64 } else { 192 };
            textured[off] = ((x * 7 + checker / 2) % 255) as u8;
            textured[off + 1] = ((y * 7 + checker / 3) % 255) as u8;
            textured[off + 2] = checker as u8;
            textured[off + 3] = 255;
        }
    }
    let r_ok = triage_rgba_frame(w, h, &textured).unwrap();
    assert_eq!(r_ok.severity, "OK", "anomalies={:?}", r_ok.anomalies);
    assert_eq!(r_ok.embedding_48.len(), 48);
    let norm: f32 = r_ok.embedding_48.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
}

#[test]
fn test_mesh_registry_ssrf_pinning_hmac_and_telemetry_bounds() {
    let priv_ip = format!("http://{}.{}.{}.{}:8443", 192, 168, 1, 5);
    let link_local = format!("http://{}.{}.{}.{}/latest", 169, 254, 169, 254);
    assert!(validate_endpoint_ssrf_safe(&priv_ip, true).is_err());
    assert!(validate_endpoint_ssrf_safe(&link_local, true).is_err());
    assert!(validate_endpoint_ssrf_safe("http://127.0.0.1:18440", false).is_ok());

    let mut reg = MeshRegistry::default();
    assert!(reg
        .register_edge_node(
            "edge-a",
            MeshRole::EdgeNpu,
            "http://203.0.113.99:8443",
            Some("198.51.100.10"),
            8,
            &["edge_npu"],
        )
        .is_err());
    let card = reg
        .register_edge_node(
            "edge-a",
            MeshRole::VisualRender,
            "http://198.51.100.10:8443",
            Some("198.51.100.10"),
            8,
            &["visual_triage"],
        )
        .unwrap();
    assert_eq!(card.node_id, "edge-a");
    assert_eq!(reg.len(), 1);

    let key = b"super-secret-mesh-hmac-key-01234";
    let sig = sign_request_header(key, b"triage-frame-1").unwrap();
    assert!(verify_request_header(key, b"triage-frame-1", &sig).unwrap());
    assert!(!verify_request_header(key, b"triage-frame-2", &sig).unwrap());

    assert!(validate_perf_telemetry(60.0, 12.0, 4.0).is_ok());
    assert!(validate_perf_telemetry(500.0, 12.0, 4.0).is_err());
    assert!(validate_perf_telemetry(f64::NAN, 12.0, 4.0).is_err());
}
