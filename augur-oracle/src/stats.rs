// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::{R, random::Random, require, round, sha, spatial};
use serde_json::{Value, json};
use std::collections::BTreeMap;
const LEDGER: &str = include_str!("../receipts.json");
fn rows(learning: bool, positive: bool) -> (String, String) {
    let mut a = vec![];
    let mut b = vec![];
    for i in 0..if learning { 120 } else { 60 } {
        let (family, hit, treatment) = if learning {
            (
                [
                    "factual_correction",
                    "procedural_skill",
                    "constraint_update",
                ][i % 3],
                i % 20 < 7,
                i % 20 < 14,
            )
        } else {
            spatial::solve(i)
        };
        let key = format!("{family}\tg{}_{i:03}", if learning { 1 } else { 4 });
        a.push(format!("{key}\t{}\tA", u8::from(hit)));
        b.push(format!(
            "{key}\t{}\tB",
            u8::from(if positive { treatment } else { hit })
        ));
    }
    (a.join("\n"), b.join("\n"))
}
fn parse(s: &str, k: i32) -> R<BTreeMap<(&str, &str), i32>> {
    let mut m = BTreeMap::new();
    for row in s.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<_> = row.split('\t').collect();
        let [fam, id, rank, _] = parts[..] else {
            return Err("row".into());
        };
        require(
            m.insert((fam, id), i32::from((1..=k).contains(&rank.parse()?)))
                .is_none(),
        )?;
    }
    Ok(m)
}
fn mcnemar(g: usize, l: usize) -> f64 {
    // At most 120 discordant pairs. The exact integer recurrence fits u128.
    let n = g + l;
    let (mut sum, mut coeff) = (1u128, 1u128);
    for i in 1..=g.min(l) {
        coeff = coeff * (n - i + 1) as u128 / i as u128;
        sum += coeff;
    }
    (2.0 * sum as f64 / (1u128 << n) as f64).min(1.0)
}
fn paired(a: &str, b: &str, k: i32) -> R<Value> {
    let left = parse(a, k)?;
    let right = parse(b, k)?;
    let n = left.len();
    require((1..=120).contains(&n) && left.keys().eq(right.keys()))?;
    let mut counts = [0usize; 4];
    let mut diffs = vec![];
    for (&x, &y) in left.values().zip(right.values()) {
        counts[(2 * x + y) as usize] += 1;
        diffs.push(y - x);
    }
    let [neither, gained, lost, both] = counts;
    let delta = (gained as f64 - lost as f64) / n as f64;
    let mut rng = Random::new(20261213);
    let mut boot = Vec::with_capacity(10000);
    for _ in 0..10000 {
        boot.push((0..n).map(|_| diffs[rng.index(n)]).sum::<i32>());
    }
    boot.sort_unstable();
    Ok(
        json!({"n":n,"gained":gained,"lost":lost,"both":both,"neither":neither,
        "delta":delta,"delta_pp":delta*100.0,"mcnemar_p":mcnemar(gained,lost),
        "bootstrap_ci_low":boot[249] as f64/n as f64,"bootstrap_ci_high":boot[9749] as f64/n as f64,
        "local_input_sha256":sha(json!({"a_tsv":a,"b_tsv":b,"k":k}).to_string())}),
    )
}
fn bound(ledger: &str, key: &str, a: &str, b: &str) -> R<Value> {
    require(sha(ledger) == "aecf02dd03056d7f03f7a76bf4ae776e519e0edb5209f01ebc9081d03cd93bdc")?;
    let rec = serde_json::from_str::<Value>(ledger)?[key].clone();
    let input = sha(json!({"a_tsv":a,"b_tsv":b}).to_string());
    require(rec["input_bundle_sha256"] == input)?;
    Ok(rec)
}
fn passes(learning: bool, n: u64, d: f64, p: f64, ci: f64, lost: u64) -> bool {
    n >= if learning { 100 } else { 60 }
        && d > 0.0
        && (0.0..0.01).contains(&p)
        && (!learning || ci > 0.0)
        && lost == 0
}
pub fn evaluate(learning: bool, mode: &str) -> R<(Value, Value)> {
    let (a, b) = rows(learning, mode == "positive");
    let key = format!("gate{}_{mode}", if learning { 1 } else { 4 });
    let rec = bound(LEDGER, &key, &a, &b)?;
    let s = paired(&a, &b, 1)?;
    for name in ["n", "gained", "lost", "delta_pp"] {
        require(s[name] == rec[name])?;
    }
    let n = s["n"].as_u64().unwrap();
    let lost = s["lost"].as_u64().unwrap();
    let d = round(s["delta"].as_f64().unwrap(), 6);
    let p = s["mcnemar_p"].as_f64().unwrap();
    let ci = rec["ci_lo_pp"].as_f64().ok_or("interval")? / 100.0;
    let pass = passes(learning, n, d, p, ci, lost);
    require(pass == (rec["verdict"] == "KEEP"))?;
    let mut gate = json!({"passed":pass,"paired_n":n,"mcnemar_p":p,"scripted_tool_receipt_sha256":rec["scripted_tool_receipt_sha256"]});
    if learning {
        gate["arm_b_delta"] = json!(d);
        gate["bootstrap_ci_low"] = json!(ci);
        gate["retention_regressions"] = json!(lost);
    } else {
        gate["spatial_delta"] = json!(d);
    }
    Ok((gate, s))
}
#[test]
fn boundaries() {
    for (learning, n) in [(true, 100), (false, 60)] {
        assert!(passes(learning, n, 0.1, 0.009, 0.1, 0));
        assert!(!passes(learning, n - 1, 0.1, 0.009, 0.1, 0));
        assert!(!passes(learning, n, 0.0, 0.009, 0.1, 0));
        assert!(!passes(learning, n, 0.1, 0.01, 0.1, 0));
        assert!(!passes(learning, n, 0.1, 0.009, 0.1, 1));
    }
    assert!(!passes(true, 100, 0.1, 0.009, 0.0, 0));
    assert_eq!(mcnemar(7, 1), 0.0703125);
    assert_eq!(mcnemar(60, 60), 1.0);
    assert!(paired("", "", 1).is_err());
    assert!(paired("a\tb\t1\tA", "a\tc\t1\tB", 1).is_err());
}
#[test]
fn binding() {
    let (a, b) = rows(true, true);
    assert!(bound(LEDGER, "gate1_positive", &a, &b).is_ok());
    assert!(bound(LEDGER, "gate1_positive", &b, &a).is_err());
    assert!(bound(&format!("{LEDGER} "), "gate1_positive", &a, &b).is_err());
}
