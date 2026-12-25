// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

use augur_distill_evolution::curator::{curate_speculative_kl, FrontierTraceRecord, SpeculativeKlRecord};
use augur_distill_evolution::distill::{run_bridge, verify_heatmap_crc, RawDistillInput, DOMAINS};
use augur_distill_evolution::mesh_card::{
    sign_request_header, validate_perf_telemetry, verify_request_header, MeshRegistry, MeshRole,
};
use augur_distill_evolution::visual_triage::triage_rgba_frame;
use std::process;

fn print_help() {
    println!(
        "augur-distill-evolution 0.6.0 (AGPL-3.0-only)\n\
         Usage:\n  \
           augur-distill-evolution --help\n  \
           augur-distill-evolution selftest"
    );
}

fn run_selftest() -> Result<(), String> {
    let inputs: Vec<RawDistillInput> = DOMAINS
        .iter()
        .enumerate()
        .map(|(i, dom)| RawDistillInput {
            source_kind: "synthetic".to_string(),
            seq: (i + 1) as u64,
            text: match *dom {
                "tool_json" => "{\"toolcall\": \"calc\"}".to_string(),
                "vision_multimodal" => "analyze multimodal rgba frame".to_string(),
                "rust_systems" => "run cargo clippy on crate::bridge".to_string(),
                "code_math" => "def refactor_kernel(): pass".to_string(),
                "long_doc" => "a".repeat(2200),
                "chat_short" => "hello".to_string(),
                _ => "summarize how sparse mixture routing chooses active experts cleanly".to_string(),
            },
            has_tool_metadata: *dom == "tool_json",
            experts: vec![(0, (i % 8) as u16)],
            cluster: None,
        })
        .collect();
    let bridge = run_bridge(&inputs);
    let domains_in_heatmap = verify_heatmap_crc(&bridge.heatmap_text).map_err(|e| e.to_string())?;
    if domains_in_heatmap != 7 {
        return Err(format!("expected 7 domains, got {domains_in_heatmap}"));
    }

    let kl_recs = vec![SpeculativeKlRecord {
        id: Some("k1".to_string()),
        context: vec![1, 2, 3],
        accepted_token: 42,
        rejected_token: 7,
        target_dist: vec![(42, 0.9)],
        draft_dist: vec![(42, 0.1)],
    }];
    let fr_recs = vec![FrontierTraceRecord {
        prompt: "Write rust patch for router calibration across long documents cleanly".repeat(3),
        chosen: "Patch applied cleanly".to_string(),
        rejected: Some("Skipped checks".to_string()),
        model: "teacher".to_string(),
    }];
    let curated = curate_speculative_kl(&kl_recs, &fr_recs, 1);
    if curated.eagle_draft_sft.len() != 1 || curated.dpo_pairs.len() != 2 {
        return Err("unexpected curated dataset sizes".to_string());
    }

    let mut rgba = vec![0u8; 32 * 32 * 4];
    for y in 0..32 {
        for x in 0..32 {
            let off = (y * 32 + x) * 4;
            let tex = if (x + y) % 2 == 0 { 64 } else { 192 };
            rgba[off] = ((x * 7 + tex / 2) % 255) as u8;
            rgba[off + 1] = ((y * 7 + tex / 3) % 255) as u8;
            rgba[off + 2] = tex as u8;
            rgba[off + 3] = 255;
        }
    }
    let triage = triage_rgba_frame(32, 32, &rgba).map_err(|e| e.to_string())?;
    if triage.embedding_48.len() != 48 {
        return Err("unexpected embedding dim".to_string());
    }

    let mut reg = MeshRegistry::default();
    let card = reg
        .register_edge_node(
            "edge-node-1",
            MeshRole::EdgeNpu,
            "http://198.51.100.10:8443",
            Some("198.51.100.10"),
            8,
            &["visual_triage", "edge_npu"],
        )
        .map_err(|e| e.to_string())?;
    let key = b"clean-room-test-hmac-key-0123456";
    let sig = sign_request_header(key, b"payload").map_err(|e| e.to_string())?;
    if !verify_request_header(key, b"payload", &sig).map_err(|e| e.to_string())? {
        return Err("HMAC verify failed".to_string());
    }
    let _perf = validate_perf_telemetry(60.0, 12.5, 4.2).map_err(|e| e.to_string())?;

    println!(
        "AUGUR_DISTILL_EVOLUTION_SELFTEST_PASS domains={} corpus={} dpo={} triage_sev={} node={}",
        domains_in_heatmap,
        bridge.corpus_rows.len(),
        curated.dpo_pairs.len(),
        triage.severity,
        card.node_id
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("--help" | "-h") => print_help(),
        Some("selftest") => {
            if let Err(err) = run_selftest() {
                eprintln!("SELFTEST_FAIL: {err}");
                process::exit(1);
            }
        }
        Some(other) => {
            eprintln!("unknown argument: {other}");
            print_help();
            process::exit(2);
        }
    }
}
