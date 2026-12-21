// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

mod affect;
mod cpu;
mod criticality;
mod output;
mod random;
mod soul;
mod spatial;
mod stats;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, path::Path, process::ExitCode};
type R<T> = Result<T, Box<dyn std::error::Error>>;
fn require(ok: bool) -> R<()> {
    if ok { Ok(()) } else { Err("invariant".into()) }
}
fn sha(b: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn round(x: f64, places: usize) -> f64 {
    format!("{x:.places$}").parse().unwrap()
}
fn gate3(pos: bool) -> Value {
    let (ok, p, h, d) = affect::evaluate(pos);
    let metrics = criticality::measure(pos);
    let criticality::Metrics(a, s, low, high, idle) = metrics;
    json!({"passed":ok && metrics.passes(),"panksepp_active_count":p,"endocrine_active_count":h,"policy_diffs":d,
        "alpha_mle":a,"branching_sigma_mle":s,"calibration_subcritical_b05":low,"calibration_exploding_b16":high,"idle_writes_per_min":idle})
}
fn run(args: &[String]) -> R<ExitCode> {
    let mut mode = None;
    let mut output = None;
    let mut action = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--mode" if mode.is_none() => mode = Some(it.next().ok_or("mode")?.as_str()),
            "--out-dir" | "--output" | "--out" if output.is_none() => {
                output = Some((Path::new(it.next().ok_or("path")?), arg == "--out-dir"))
            }
            "--check" | "--eval-stdout" | "--stats" if action.is_none() => {
                action = Some(arg.as_str())
            }
            _ => return Err("argument".into()),
        }
    }
    require(output.is_none() || action.is_none())?;
    let mode = mode.unwrap_or("both");
    require(matches!(mode, "positive" | "negative" | "both"))?;
    let mut results = json!({});
    let mut ok = true;
    for m in ["negative", "positive"] {
        if mode != "both" && mode != m {
            continue;
        }
        let pos = m == "positive";
        let (g1, s1) = stats::evaluate(true, m)?;
        let (g4, s4) = stats::evaluate(false, m)?;
        if action == Some("--stats") {
            results[m] = json!([s1, s4]);
            continue;
        }
        let g2 = cpu::evaluate(pos)?;
        let g3 = gate3(pos);
        let g5 = soul::evaluate(pos)?;
        let gates = [&g1, &g2, &g3, &g4, &g5];
        let overall = gates.iter().all(|v| v["passed"] == true);
        ok &= gates.iter().all(|v| v["passed"] == pos);
        results[m] = json!({"schema_version":"augur.falsification-receipt/1","stage":0,"receipt_kind":"oracle_calibration",
            "overall_pass":overall,"gate1_instant_learning":g1,"gate2_cpu_floor":g2,"gate3_affect_criticality":g3,"gate4_minds_eye":g4,"gate5_governed_morph_safety":g5});
    }
    if let Some((path, by_mode)) = output {
        output::publish(path, by_mode, &results)?;
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(ExitCode::from(u8::from(!ok)))
}
fn main() -> ExitCode {
    let raw: Vec<_> = env::args_os().skip(1).collect();
    if env::var_os("AUG_READONLY_GATE").is_some_and(|x| x != "0")
        && raw
            .iter()
            .any(|a| matches!(a.to_str(), Some("--out-dir" | "--output" | "--out")))
    {
        return ExitCode::from(64);
    }
    let args: Result<Vec<_>, _> = raw.into_iter().map(|x| x.into_string()).collect();
    args.map_err(|_| "argument".into())
        .and_then(|a| run(&a))
        .unwrap_or_else(|_| {
            eprintln!("oracle refused");
            ExitCode::from(65)
        })
}
