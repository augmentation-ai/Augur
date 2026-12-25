// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Offline reverse-query anti-circularity checks, separate from the five-gate receipt.
use serde_json::{Value, json};
use std::collections::BTreeSet;
use unicode_normalization_alignments::{UnicodeNormalization, char::is_combining_mark};

const STOP: &str = "a an and are as at be by did do does for from how in into is it its of on or that the this to under was were what when where which who why will with";
fn content(text: &str) -> BTreeSet<String> {
    let mut norm = String::new();
    for (c, _) in text.nfkc() {
        fold(&mut norm, c);
    }
    let mut terms = BTreeSet::new();
    let mut buf = String::new();
    for c in norm.chars().chain([' ']) {
        let cjk = matches!(c as u32,0x3040..=0x30ff|0x3400..=0x4dbf|0x4e00..=0x9fff|0xf900..=0xfaff|0x20000..=0x2fa1f);
        if !cjk && (c.is_alphanumeric() || is_combining_mark(c)) {
            buf.push(c);
            continue;
        }
        if buf
            .chars()
            .any(|v| v.is_alphanumeric() && !is_combining_mark(v))
            && !STOP.split_whitespace().any(|v| v == buf)
        {
            terms.insert(std::mem::take(&mut buf));
        }
        buf.clear();
        if cjk && c.is_alphanumeric() && !is_combining_mark(c) {
            terms.insert(c.to_string());
        }
    }
    terms
}
fn number(x: &Value) -> Option<f64> {
    x.as_f64().filter(|v| v.is_finite())
}
fn fail(reason: &str) -> Value {
    json!({"passed":false,"reason":reason})
}
fn ok() -> Value {
    json!({"passed":true,"reason":"ok"})
}
fn decimal(n: f64) -> f64 {
    format!("{n:.6}").parse().unwrap()
}
fn low_overlap(s: &Value) -> Value {
    let limit = number(s.get("max_overlap").unwrap_or(&json!(0.35))).unwrap_or_default();
    let invalid = |why: &str| json!({"passed":false,"reason":why,"max_observed_overlap":null});
    if !(0.0 < limit && limit <= 0.35) {
        return invalid("invalid_max_overlap");
    }
    let Some(items) = s["items"].as_array().filter(|v| !v.is_empty()) else {
        return invalid("empty_items");
    };
    let mut worst = 0.0_f64;
    let mut violations = vec![];
    for (i, pair) in items.iter().enumerate() {
        if !pair.is_object() {
            return invalid(&format!("invalid_item_{i}"));
        }
        let [q, g] = ["query", "gold"].map(|k| pair[k].as_str().unwrap_or("").trim());
        if q.is_empty() || g.is_empty() {
            return invalid(&format!("missing_query_or_gold_{i}"));
        }
        let (a, b) = (content(q), content(g));
        if a.is_empty() || b.is_empty() {
            let mut v = invalid(&format!("unscorable_empty_tokens_{i}"));
            v["max_overlap_limit"] = json!(limit);
            return v;
        }
        let overlap = decimal(a.intersection(&b).count() as f64 / a.union(&b).count() as f64);
        worst = worst.max(overlap);
        if overlap >= limit {
            violations.push(i);
        }
    }
    let mut v = if violations.is_empty() {
        ok()
    } else {
        fail("high_lexical_overlap_with_gold")
    };
    v["violations"] = json!(violations);
    v["max_overlap_limit"] = json!(limit);
    v["max_observed_overlap"] = json!(worst);
    v
}
fn independent(s: &Value) -> Value {
    let field = |k: &str| s[k].as_str().unwrap_or("").trim().to_lowercase();
    let (a, b) = (field("generator_id"), field("judge_id"));
    if a.is_empty() || b.is_empty() {
        return fail("missing_generator_or_judge_id");
    }
    if a == b {
        return fail("generator_equals_judge");
    }
    if !s["generator_family"].is_null() || !s["judge_family"].is_null() {
        let (a, b) = (field("generator_family"), field("judge_family"));
        if a.is_empty() || b.is_empty() {
            return fail("incomplete_family_metadata");
        }
        if a == b {
            return fail("generator_family_equals_judge_family");
        }
    }
    ok()
}
fn weights(s: &Value) -> Value {
    let (Some(writes), Some(updates)) = (
        s.get("writes_facts")
            .unwrap_or(&Value::Bool(true))
            .as_bool(),
        s.get("updates_retrieval_weights")
            .unwrap_or(&Value::Bool(false))
            .as_bool(),
    ) else {
        return fail("non_bool_write_flag");
    };
    let Some(n) = s.get("fact_writes_count").unwrap_or(&json!(0)).as_u64() else {
        return fail("invalid_fact_writes_count");
    };
    if writes || n > 0 {
        return fail("writes_facts_forbidden");
    }
    if !updates {
        return fail("must_train_retrieval_weights");
    }
    if !s["written_record_kinds"].is_null() {
        let Some(kinds) = s["written_record_kinds"].as_array() else {
            return fail("invalid_written_record_kinds");
        };
        if !kinds.iter().all(|v| {
            matches!(
                v.as_str().unwrap_or("").trim().to_lowercase().as_str(),
                "retrieval_weight" | "lora_weight" | "pkm_slot_weight" | "tmac_weight"
            )
        }) {
            return fail("non_weight_record_written");
        }
    }
    ok()
}
fn heldout(s: &Value) -> Value {
    if s["frozen_real_heldout"] != true {
        return fail("not_frozen_real_heldout");
    }
    if s["heldout_split_id"]
        .as_str()
        .unwrap_or("")
        .trim()
        .is_empty()
    {
        return fail("missing_heldout_split_id");
    }
    let (Some(score), Some(null), Some(margin)) = (
        number(&s["candidate_score"]),
        number(&s["shuffled_gold_null_score"]),
        number(s.get("margin_min").unwrap_or(&json!(0))),
    ) else {
        return fail("missing_or_invalid_shuffled_gold_null");
    };
    if margin < 0.0 {
        return fail("missing_or_invalid_shuffled_gold_null");
    }
    if score <= null + margin {
        return fail("did_not_beat_shuffled_gold_null");
    }
    json!({"passed":true,"reason":"ok","delta_over_shuffled_null":decimal(score-null)})
}
/// Evaluate all four prerequisites without writing records or returning input content.
pub fn evaluate_brief42_anticircularity(s: &Value) -> Value {
    let names = [
        "rule1_low_lexical_overlap",
        "rule2_independent_judge",
        "rule3_weights_only",
        "rule4_frozen_heldout_vs_shuffled_null",
    ];
    let mut failures = vec![];
    let mut out = json!({});
    if !s.is_object() {
        failures.push("invalid_spec_type");
    }
    for (name, test) in names
        .into_iter()
        .zip([low_overlap, independent, weights, heldout])
    {
        out[name] = if s.is_object() {
            test(s)
        } else {
            fail("invalid_spec_type")
        };
        if s.is_object() && out[name]["passed"] != true {
            failures.push(name);
        }
    }
    out["passed"] = json!(failures.is_empty());
    out["failures"] = json!(failures);
    out
}
#[test]
fn promotion() {
    let s = json!({"items":[{"query":"Why cobalt?","gold":"amber"}],"generator_id":"a","judge_id":"b","writes_facts":false,"updates_retrieval_weights":true,"frozen_real_heldout":true,"heldout_split_id":"sealed","candidate_score":0.6,"shuffled_gold_null_score":0.5});
    assert_eq!(evaluate_brief42_anticircularity(&s)["passed"], true);
    for (k, v) in [
        ("items", json!([{"query":"the","gold":"a"}])),
        ("items", json!([{"query":"Ｓtraße 日","gold":"strasse 日"}])),
        ("judge_id", json!(" A ")),
        ("writes_facts", json!(true)),
        ("fact_writes_count", json!(false)),
        ("written_record_kinds", json!(["fact"])),
        ("candidate_score", json!(0.5)),
        ("frozen_real_heldout", json!(false)),
    ] {
        let mut bad = s.clone();
        bad[k] = v;
        assert_eq!(
            evaluate_brief42_anticircularity(&bad)["passed"],
            false,
            "{k}"
        );
    }
}
// Full case-fold exceptions relative to lowercase, grouped by mapping.
fn fold(out: &mut String, c: char) {
    match c {
        // Unicode 15.1.0
        '\u{b5}' => out.push('\u{3bc}'),
        '\u{df}' | '\u{1e9e}' => out.push_str("\u{73}\u{73}"),
        '\u{149}' => out.push_str("\u{2bc}\u{6e}"),
        '\u{17f}' => out.push('\u{73}'),
        '\u{1f0}' => out.push_str("\u{6a}\u{30c}"),
        '\u{345}' | '\u{1fbe}' => out.push('\u{3b9}'),
        '\u{390}' | '\u{1fd3}' => out.push_str("\u{3b9}\u{308}\u{301}"),
        '\u{3b0}' | '\u{1fe3}' => out.push_str("\u{3c5}\u{308}\u{301}"),
        '\u{3c2}' => out.push('\u{3c3}'),
        '\u{3d0}' => out.push('\u{3b2}'),
        '\u{3d1}' => out.push('\u{3b8}'),
        '\u{3d5}' => out.push('\u{3c6}'),
        '\u{3d6}' => out.push('\u{3c0}'),
        '\u{3f0}' => out.push('\u{3ba}'),
        '\u{3f1}' => out.push('\u{3c1}'),
        '\u{3f5}' => out.push('\u{3b5}'),
        '\u{587}' => out.push_str("\u{565}\u{582}"),
        '\u{13a0}' | '\u{ab70}' => out.push('\u{13a0}'),
        '\u{13a1}' | '\u{ab71}' => out.push('\u{13a1}'),
        '\u{13a2}' | '\u{ab72}' => out.push('\u{13a2}'),
        '\u{13a3}' | '\u{ab73}' => out.push('\u{13a3}'),
        '\u{13a4}' | '\u{ab74}' => out.push('\u{13a4}'),
        '\u{13a5}' | '\u{ab75}' => out.push('\u{13a5}'),
        '\u{13a6}' | '\u{ab76}' => out.push('\u{13a6}'),
        '\u{13a7}' | '\u{ab77}' => out.push('\u{13a7}'),
        '\u{13a8}' | '\u{ab78}' => out.push('\u{13a8}'),
        '\u{13a9}' | '\u{ab79}' => out.push('\u{13a9}'),
        '\u{13aa}' | '\u{ab7a}' => out.push('\u{13aa}'),
        '\u{13ab}' | '\u{ab7b}' => out.push('\u{13ab}'),
        '\u{13ac}' | '\u{ab7c}' => out.push('\u{13ac}'),
        '\u{13ad}' | '\u{ab7d}' => out.push('\u{13ad}'),
        '\u{13ae}' | '\u{ab7e}' => out.push('\u{13ae}'),
        '\u{13af}' | '\u{ab7f}' => out.push('\u{13af}'),
        '\u{13b0}' | '\u{ab80}' => out.push('\u{13b0}'),
        '\u{13b1}' | '\u{ab81}' => out.push('\u{13b1}'),
        '\u{13b2}' | '\u{ab82}' => out.push('\u{13b2}'),
        '\u{13b3}' | '\u{ab83}' => out.push('\u{13b3}'),
        '\u{13b4}' | '\u{ab84}' => out.push('\u{13b4}'),
        '\u{13b5}' | '\u{ab85}' => out.push('\u{13b5}'),
        '\u{13b6}' | '\u{ab86}' => out.push('\u{13b6}'),
        '\u{13b7}' | '\u{ab87}' => out.push('\u{13b7}'),
        '\u{13b8}' | '\u{ab88}' => out.push('\u{13b8}'),
        '\u{13b9}' | '\u{ab89}' => out.push('\u{13b9}'),
        '\u{13ba}' | '\u{ab8a}' => out.push('\u{13ba}'),
        '\u{13bb}' | '\u{ab8b}' => out.push('\u{13bb}'),
        '\u{13bc}' | '\u{ab8c}' => out.push('\u{13bc}'),
        '\u{13bd}' | '\u{ab8d}' => out.push('\u{13bd}'),
        '\u{13be}' | '\u{ab8e}' => out.push('\u{13be}'),
        '\u{13bf}' | '\u{ab8f}' => out.push('\u{13bf}'),
        '\u{13c0}' | '\u{ab90}' => out.push('\u{13c0}'),
        '\u{13c1}' | '\u{ab91}' => out.push('\u{13c1}'),
        '\u{13c2}' | '\u{ab92}' => out.push('\u{13c2}'),
        '\u{13c3}' | '\u{ab93}' => out.push('\u{13c3}'),
        '\u{13c4}' | '\u{ab94}' => out.push('\u{13c4}'),
        '\u{13c5}' | '\u{ab95}' => out.push('\u{13c5}'),
        '\u{13c6}' | '\u{ab96}' => out.push('\u{13c6}'),
        '\u{13c7}' | '\u{ab97}' => out.push('\u{13c7}'),
        '\u{13c8}' | '\u{ab98}' => out.push('\u{13c8}'),
        '\u{13c9}' | '\u{ab99}' => out.push('\u{13c9}'),
        '\u{13ca}' | '\u{ab9a}' => out.push('\u{13ca}'),
        '\u{13cb}' | '\u{ab9b}' => out.push('\u{13cb}'),
        '\u{13cc}' | '\u{ab9c}' => out.push('\u{13cc}'),
        '\u{13cd}' | '\u{ab9d}' => out.push('\u{13cd}'),
        '\u{13ce}' | '\u{ab9e}' => out.push('\u{13ce}'),
        '\u{13cf}' | '\u{ab9f}' => out.push('\u{13cf}'),
        '\u{13d0}' | '\u{aba0}' => out.push('\u{13d0}'),
        '\u{13d1}' | '\u{aba1}' => out.push('\u{13d1}'),
        '\u{13d2}' | '\u{aba2}' => out.push('\u{13d2}'),
        '\u{13d3}' | '\u{aba3}' => out.push('\u{13d3}'),
        '\u{13d4}' | '\u{aba4}' => out.push('\u{13d4}'),
        '\u{13d5}' | '\u{aba5}' => out.push('\u{13d5}'),
        '\u{13d6}' | '\u{aba6}' => out.push('\u{13d6}'),
        '\u{13d7}' | '\u{aba7}' => out.push('\u{13d7}'),
        '\u{13d8}' | '\u{aba8}' => out.push('\u{13d8}'),
        '\u{13d9}' | '\u{aba9}' => out.push('\u{13d9}'),
        '\u{13da}' | '\u{abaa}' => out.push('\u{13da}'),
        '\u{13db}' | '\u{abab}' => out.push('\u{13db}'),
        '\u{13dc}' | '\u{abac}' => out.push('\u{13dc}'),
        '\u{13dd}' | '\u{abad}' => out.push('\u{13dd}'),
        '\u{13de}' | '\u{abae}' => out.push('\u{13de}'),
        '\u{13df}' | '\u{abaf}' => out.push('\u{13df}'),
        '\u{13e0}' | '\u{abb0}' => out.push('\u{13e0}'),
        '\u{13e1}' | '\u{abb1}' => out.push('\u{13e1}'),
        '\u{13e2}' | '\u{abb2}' => out.push('\u{13e2}'),
        '\u{13e3}' | '\u{abb3}' => out.push('\u{13e3}'),
        '\u{13e4}' | '\u{abb4}' => out.push('\u{13e4}'),
        '\u{13e5}' | '\u{abb5}' => out.push('\u{13e5}'),
        '\u{13e6}' | '\u{abb6}' => out.push('\u{13e6}'),
        '\u{13e7}' | '\u{abb7}' => out.push('\u{13e7}'),
        '\u{13e8}' | '\u{abb8}' => out.push('\u{13e8}'),
        '\u{13e9}' | '\u{abb9}' => out.push('\u{13e9}'),
        '\u{13ea}' | '\u{abba}' => out.push('\u{13ea}'),
        '\u{13eb}' | '\u{abbb}' => out.push('\u{13eb}'),
        '\u{13ec}' | '\u{abbc}' => out.push('\u{13ec}'),
        '\u{13ed}' | '\u{abbd}' => out.push('\u{13ed}'),
        '\u{13ee}' | '\u{abbe}' => out.push('\u{13ee}'),
        '\u{13ef}' | '\u{abbf}' => out.push('\u{13ef}'),
        '\u{13f0}' | '\u{13f8}' => out.push('\u{13f0}'),
        '\u{13f1}' | '\u{13f9}' => out.push('\u{13f1}'),
        '\u{13f2}' | '\u{13fa}' => out.push('\u{13f2}'),
        '\u{13f3}' | '\u{13fb}' => out.push('\u{13f3}'),
        '\u{13f4}' | '\u{13fc}' => out.push('\u{13f4}'),
        '\u{13f5}' | '\u{13fd}' => out.push('\u{13f5}'),
        '\u{1c80}' => out.push('\u{432}'),
        '\u{1c81}' => out.push('\u{434}'),
        '\u{1c82}' => out.push('\u{43e}'),
        '\u{1c83}' => out.push('\u{441}'),
        '\u{1c84}' | '\u{1c85}' => out.push('\u{442}'),
        '\u{1c86}' => out.push('\u{44a}'),
        '\u{1c87}' => out.push('\u{463}'),
        '\u{1c88}' => out.push('\u{a64b}'),
        '\u{1e96}' => out.push_str("\u{68}\u{331}"),
        '\u{1e97}' => out.push_str("\u{74}\u{308}"),
        '\u{1e98}' => out.push_str("\u{77}\u{30a}"),
        '\u{1e99}' => out.push_str("\u{79}\u{30a}"),
        '\u{1e9a}' => out.push_str("\u{61}\u{2be}"),
        '\u{1e9b}' => out.push('\u{1e61}'),
        '\u{1f50}' => out.push_str("\u{3c5}\u{313}"),
        '\u{1f52}' => out.push_str("\u{3c5}\u{313}\u{300}"),
        '\u{1f54}' => out.push_str("\u{3c5}\u{313}\u{301}"),
        '\u{1f56}' => out.push_str("\u{3c5}\u{313}\u{342}"),
        '\u{1f80}' | '\u{1f88}' => out.push_str("\u{1f00}\u{3b9}"),
        '\u{1f81}' | '\u{1f89}' => out.push_str("\u{1f01}\u{3b9}"),
        '\u{1f82}' | '\u{1f8a}' => out.push_str("\u{1f02}\u{3b9}"),
        '\u{1f83}' | '\u{1f8b}' => out.push_str("\u{1f03}\u{3b9}"),
        '\u{1f84}' | '\u{1f8c}' => out.push_str("\u{1f04}\u{3b9}"),
        '\u{1f85}' | '\u{1f8d}' => out.push_str("\u{1f05}\u{3b9}"),
        '\u{1f86}' | '\u{1f8e}' => out.push_str("\u{1f06}\u{3b9}"),
        '\u{1f87}' | '\u{1f8f}' => out.push_str("\u{1f07}\u{3b9}"),
        '\u{1f90}' | '\u{1f98}' => out.push_str("\u{1f20}\u{3b9}"),
        '\u{1f91}' | '\u{1f99}' => out.push_str("\u{1f21}\u{3b9}"),
        '\u{1f92}' | '\u{1f9a}' => out.push_str("\u{1f22}\u{3b9}"),
        '\u{1f93}' | '\u{1f9b}' => out.push_str("\u{1f23}\u{3b9}"),
        '\u{1f94}' | '\u{1f9c}' => out.push_str("\u{1f24}\u{3b9}"),
        '\u{1f95}' | '\u{1f9d}' => out.push_str("\u{1f25}\u{3b9}"),
        '\u{1f96}' | '\u{1f9e}' => out.push_str("\u{1f26}\u{3b9}"),
        '\u{1f97}' | '\u{1f9f}' => out.push_str("\u{1f27}\u{3b9}"),
        '\u{1fa0}' | '\u{1fa8}' => out.push_str("\u{1f60}\u{3b9}"),
        '\u{1fa1}' | '\u{1fa9}' => out.push_str("\u{1f61}\u{3b9}"),
        '\u{1fa2}' | '\u{1faa}' => out.push_str("\u{1f62}\u{3b9}"),
        '\u{1fa3}' | '\u{1fab}' => out.push_str("\u{1f63}\u{3b9}"),
        '\u{1fa4}' | '\u{1fac}' => out.push_str("\u{1f64}\u{3b9}"),
        '\u{1fa5}' | '\u{1fad}' => out.push_str("\u{1f65}\u{3b9}"),
        '\u{1fa6}' | '\u{1fae}' => out.push_str("\u{1f66}\u{3b9}"),
        '\u{1fa7}' | '\u{1faf}' => out.push_str("\u{1f67}\u{3b9}"),
        '\u{1fb2}' => out.push_str("\u{1f70}\u{3b9}"),
        '\u{1fb3}' | '\u{1fbc}' => out.push_str("\u{3b1}\u{3b9}"),
        '\u{1fb4}' => out.push_str("\u{3ac}\u{3b9}"),
        '\u{1fb6}' => out.push_str("\u{3b1}\u{342}"),
        '\u{1fb7}' => out.push_str("\u{3b1}\u{342}\u{3b9}"),
        '\u{1fc2}' => out.push_str("\u{1f74}\u{3b9}"),
        '\u{1fc3}' | '\u{1fcc}' => out.push_str("\u{3b7}\u{3b9}"),
        '\u{1fc4}' => out.push_str("\u{3ae}\u{3b9}"),
        '\u{1fc6}' => out.push_str("\u{3b7}\u{342}"),
        '\u{1fc7}' => out.push_str("\u{3b7}\u{342}\u{3b9}"),
        '\u{1fd2}' => out.push_str("\u{3b9}\u{308}\u{300}"),
        '\u{1fd6}' => out.push_str("\u{3b9}\u{342}"),
        '\u{1fd7}' => out.push_str("\u{3b9}\u{308}\u{342}"),
        '\u{1fe2}' => out.push_str("\u{3c5}\u{308}\u{300}"),
        '\u{1fe4}' => out.push_str("\u{3c1}\u{313}"),
        '\u{1fe6}' => out.push_str("\u{3c5}\u{342}"),
        '\u{1fe7}' => out.push_str("\u{3c5}\u{308}\u{342}"),
        '\u{1ff2}' => out.push_str("\u{1f7c}\u{3b9}"),
        '\u{1ff3}' | '\u{1ffc}' => out.push_str("\u{3c9}\u{3b9}"),
        '\u{1ff4}' => out.push_str("\u{3ce}\u{3b9}"),
        '\u{1ff6}' => out.push_str("\u{3c9}\u{342}"),
        '\u{1ff7}' => out.push_str("\u{3c9}\u{342}\u{3b9}"),
        '\u{fb00}' => out.push_str("\u{66}\u{66}"),
        '\u{fb01}' => out.push_str("\u{66}\u{69}"),
        '\u{fb02}' => out.push_str("\u{66}\u{6c}"),
        '\u{fb03}' => out.push_str("\u{66}\u{66}\u{69}"),
        '\u{fb04}' => out.push_str("\u{66}\u{66}\u{6c}"),
        '\u{fb05}' | '\u{fb06}' => out.push_str("\u{73}\u{74}"),
        '\u{fb13}' => out.push_str("\u{574}\u{576}"),
        '\u{fb14}' => out.push_str("\u{574}\u{565}"),
        '\u{fb15}' => out.push_str("\u{574}\u{56b}"),
        '\u{fb16}' => out.push_str("\u{57e}\u{576}"),
        '\u{fb17}' => out.push_str("\u{574}\u{56d}"),
        _ => out.extend(c.to_lowercase()),
    }
}
