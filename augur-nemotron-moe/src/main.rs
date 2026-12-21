// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for augur-nemotron-moe.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use augur_nemotron_moe::json::strict_json_parse;
use augur_nemotron_moe::nvfp4::{
    detected_nvfp4_tier, nvfp4_dot_scalar_f64, nvfp4_matvec, quantize_f32_to_nvfp4,
};
use augur_nemotron_moe::pack_hf::pack_hf_dir;
use augur_nemotron_moe::security::{
    enforce_readonly_gate, expected_license_for_nemotron_origin, read_regular_nofollow_bounded,
    validate_nvidia_nemotron_provenance, InferError, Result,
};
use augur_nemotron_moe::server::{
    serve_http_with_trace, serve_unix_with_trace,
    validate_private_http_bind,
};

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
    let args = std::env::args_os().skip(1)
        .map(|s| s.into_string().map_err(|_| InferError::usage("expected UTF-8 argument")))
        .collect::<Result<Vec<_>>>()?;
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(InferError::usage(
            "usage: augur-nemotron-moe <selftest|nvfp4-parity|bench-json|verify-pack|pack-hf|serve>",
        ));
    };

    match cmd {
        "selftest" => {
            if !args[1..].is_empty() {
                return Err(InferError::usage("selftest takes no arguments"));
            }
            cmd_selftest()
        }
        "nvfp4-parity" => {
            if !args[1..].is_empty() {
                return Err(InferError::usage("nvfp4-parity takes no arguments"));
            }
            cmd_nvfp4_parity()
        }
        "bench-json" => cmd_bench_json(&args[1..]),
        "verify-pack" => cmd_verify_pack(&args[1..]),
        "pack-hf" => cmd_pack_hf(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        other => Err(InferError::usage(format!("unknown subcommand: {other}"))),
    }
}

fn parse_flags(args: &[String], allowed: &[&str], required: &[&str]) -> Result<BTreeMap<String, String>> {
    let mut parsed = BTreeMap::new();
    let mut i = 0_usize;
    while i < args.len() {
        let flag = &args[i];
        if !allowed.contains(&flag.as_str()) {
            return Err(InferError::usage(format!(
                "unknown or unexpected argument: {flag}"
            )));
        }
        if parsed.contains_key(flag) {
            return Err(InferError::usage(format!("duplicate flag: {flag}")));
        }
        let val = args
            .get(i + 1)
            .ok_or_else(|| InferError::usage(format!("missing value for {flag}")))?;
        if val.starts_with("--") {
            return Err(InferError::usage(format!(
                "missing value for {flag} before {val}"
            )));
        }
        parsed.insert(flag.clone(), val.clone());
        i += 2;
    }
    for &req in required {
        if !parsed.contains_key(req) {
            return Err(InferError::usage(format!("missing required flag {req}")));
        }
    }
    Ok(parsed)
}

fn cmd_nvfp4_parity() -> Result<()> {
    let tier = detected_nvfp4_tier();
    for cols in [256_usize, 2816, 4096] {
        let rows = 8_usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 13) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let (packed, scale) = quantize_f32_to_nvfp4(&w, rows, cols)?;
        let out_t1 = nvfp4_matvec(&packed, rows, cols, &x, scale, 1)?;
        let out_t4 = nvfp4_matvec(&packed, rows, cols, &x, scale, 4)?;
        if out_t1 != out_t4 {
            return Err(InferError::io("thread_parity_failed", "t1 != t4"));
        }
        let rb = packed.len() / rows;
        let mut max_diff = 0.0_f32;
        for (r, &fast) in out_t1.iter().enumerate() {
            let scalar = nvfp4_dot_scalar_f64(&packed[r * rb..(r + 1) * rb], &x, scale);
            max_diff = max_diff.max((fast - scalar).abs());
        }
        if max_diff > 1e-5 {
            return Err(InferError::io(
                "nvfp4_parity_failed",
                format!("cols={cols} max_diff={max_diff} > 1e-5"),
            ));
        }
        println!(
            "NVFP4_PARITY_OK tier={} cols={} max_diff={:.9} threads_bit_exact=true matvec=prepared-f64",
            tier.as_str(),
            cols,
            max_diff
        );
    }
    Ok(())
}

fn cmd_bench_json(args: &[String]) -> Result<()> {
    let flags = parse_flags(args, &["--entries"], &["--entries"])?;
    let n: usize = flags["--entries"]
        .parse()
        .map_err(|_| InferError::usage("invalid --entries integer"))?;
    let mut json_buf = String::with_capacity(n * 24 + 64);
    json_buf.push_str(r#"{"vocab":{"#);
    for i in 0..n {
        if i > 0 {
            json_buf.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(json_buf, "\"tok_{i}\":{i}");
    }
    json_buf.push_str("}}");
    let t0 = Instant::now();
    let val = strict_json_parse(json_buf.as_bytes())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let count = val
        .as_obj()
        .and_then(|o| o.get("vocab"))
        .and_then(|v| v.as_obj())
        .map_or(0, |m| m.len());
    println!("BENCH_JSON_OK entries={count} elapsed_ms={elapsed_ms:.2}");
    Ok(())
}

fn cmd_verify_pack(args: &[String]) -> Result<()> {
    let flags = parse_flags(args, &["--manifest"], &["--manifest"])?;
    let path = PathBuf::from(&flags["--manifest"]);
    let bytes = read_regular_nofollow_bounded(&path, 256 * 1024)?;
    let parsed = strict_json_parse(&bytes)?;
    let obj = parsed
        .as_obj()
        .ok_or_else(|| InferError::policy("invalid_manifest", "expected JSON object"))?;
    let origin = obj
        .get("origin")
        .and_then(|v| v.as_str())
        .ok_or_else(|| InferError::policy("missing_origin", "missing string origin"))?;
    let license = obj.get("license").and_then(|v| v.as_str());
    validate_nvidia_nemotron_provenance(origin, license)?;
    println!("VERIFY_PACK_OK origin={origin}");
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<()> {
    enforce_readonly_gate()?;
    let flags = parse_flags(
        args,
        &[
            "--http-bind",
            "--socket",
            "--model",
            "--pack-dir",
            "--license",
            "--max-requests",
            "--threads",
            "--export-routing-trace",
            "--trace-prompt-id",
            "--neuron-index",
            "--profile-neurons-out",
            "--shortlist-margin",
            "--early-exit-margin",
            "--early-exit-min-layer",
        ],
        &["--model"],
    )?;
    let model = &flags["--model"];
    let license = flags
        .get("--license")
        .map(String::as_str)
        .or_else(|| expected_license_for_nemotron_origin(model));
    validate_nvidia_nemotron_provenance(model, license)?;
    if let Some(http_bind) = flags.get("--http-bind") {
        if flags.contains_key("--socket") {
            return Err(InferError::usage("specify either --http-bind or --socket"));
        }
        let _ = validate_private_http_bind(http_bind)?;
    } else if !flags.contains_key("--socket") {
        return Err(InferError::usage("specify --http-bind or --socket"));
    }
    let pack_dir = flags.get("--pack-dir").ok_or_else(|| {
        InferError::policy(
            "missing_model_pack",
            "serve requires --pack-dir with verified manifest.json, SHA256SUMS, and weights.bin",
        )
    })?;
    let threads = match flags.get("--threads") {
        Some(s) => s
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=augur_nemotron_moe::nvfp4::MAX_THREADS).contains(n))
            .ok_or_else(|| InferError::usage("invalid --threads"))?,
        None => augur_nemotron_moe::nvfp4::default_threads(),
    };
    let max_reqs = match flags.get("--max-requests") {
        Some(s) => Some(
            s.parse::<usize>()
                .map_err(|_| InferError::usage("invalid --max-requests"))?,
        ),
        None => None,
    };
    let trace = augur_nemotron_moe::server::RoutingTrace::from_flags(
        &flags, std::path::Path::new(pack_dir),
    )?;
    let options = augur_nemotron_moe::model::neuron_fastpath::Options::from_flags(&flags)?;
    if let Some(http_bind) = flags.get("--http-bind") {
        serve_http_with_trace(
            http_bind,
            model,
            &PathBuf::from(pack_dir),
            max_reqs,
            threads,
            options,
            trace,
        )
    } else if let Some(sock) = flags.get("--socket") {
        serve_unix_with_trace(
            &PathBuf::from(sock),
            model,
            &PathBuf::from(pack_dir),
            max_reqs,
            threads,
            options,
            trace,
        )
    } else {
        Err(InferError::usage("specify --http-bind or --socket"))
    }
}

fn cmd_pack_hf(args: &[String]) -> Result<()> {
    enforce_readonly_gate()?;
    let mut hf_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut delete_verified_shards = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--hf-dir" => {
                if hf_dir.is_some() {
                    return Err(InferError::usage("duplicate flag: --hf-dir"));
                }
                if i + 1 >= args.len() {
                    return Err(InferError::usage("--hf-dir requires a value"));
                }
                hf_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-dir" => {
                if out_dir.is_some() {
                    return Err(InferError::usage("duplicate flag: --out-dir"));
                }
                if i + 1 >= args.len() {
                    return Err(InferError::usage("--out-dir requires a value"));
                }
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--delete-verified-shards" => {
                if delete_verified_shards {
                    return Err(InferError::usage("duplicate flag: --delete-verified-shards"));
                }
                delete_verified_shards = true;
                i += 1;
            }
            other => {
                return Err(InferError::usage(format!("unknown pack-hf flag: {other}")));
            }
        }
    }
    let hf_dir = hf_dir.ok_or_else(|| InferError::usage("--hf-dir is required"))?;
    let out_dir = out_dir.ok_or_else(|| InferError::usage("--out-dir is required"))?;
    let summary = pack_hf_dir(&hf_dir, &out_dir, delete_verified_shards)?;
    println!(
        "{{\"ok\":true,\"model_id\":\"{}\",\"shards_processed\":{},\"shards_deleted\":{},\"experts_written\":{}}}",
        summary.model_id, summary.shards_processed, summary.shards_deleted, summary.experts_written
    );
    Ok(())
}

fn cmd_selftest() -> Result<()> {
    cmd_nvfp4_parity()?;
    validate_nvidia_nemotron_provenance(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
        Some("nvidia-open-model-license"),
    )?;
    println!("SELFTEST_PASS");
    Ok(())
}
