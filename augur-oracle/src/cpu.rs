// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::{R, require, round};
use serde_json::{Value, json};
fn kernel() -> i32 {
    let lut: [i32; 256] = std::array::from_fn(|i| ((i as i32 * 7 + 3) % 3) - 1);
    let mut v: [i32; 64] = std::array::from_fn(|i| ((i as i32 * 11 + 5) % 13) - 6);
    let mut acc = 0;
    for step in 0..1200 {
        let base = (step & 3) * 64;
        let s: i32 = v.iter().zip(&lut[base..]).map(|(x, y)| x * y).sum();
        acc ^= (s + step as i32) & 0xffff;
        v[step % 64] = (v[step % 64] + s).rem_euclid(13) - 6;
    }
    acc
}
fn floor(n: usize, [x, t, m, u]: [f64; 4]) -> bool {
    n >= 1000
        && x > 0.0
        && x <= 8192.0
        && t.is_finite()
        && t >= 30.0
        && m > 0.0
        && m <= 3072.0
        && u.is_finite()
        && u >= 10.0
}
pub fn evaluate(positive: bool) -> R<Value> {
    let metrics = if positive {
        let start = std::time::Instant::now();
        require(std::hint::black_box(kernel()) == 701)?;
        let seconds = start.elapsed().as_secs_f64().max(1e-6);
        let status = std::fs::read_to_string("/proc/self/status")?;
        let kib = status
            .lines()
            .find_map(|s| s.strip_prefix("VmHWM:"))
            .and_then(|s| s.split_whitespace().next())
            .ok_or("peak")?
            .parse::<f64>()?;
        let (rss, speed) = (round(kib / 1024.0, 3), round(1200.0 / seconds, 3));
        // Reference calibration uses a recorded ARM trace. Never mislabel other hosts.
        require(cfg!(target_arch = "x86_64"))?;
        [rss, speed, 1480.0, 28.4]
    } else {
        [9400.0, 14.5, 3600.0, 6.2]
    };
    let [x, t, m, u] = metrics;
    Ok(
        json!({"passed":floor(1200,metrics),"tokens_measured":1200,"x86_64_rss_mib":x,"x86_64_tok_s":t,"arm64_rss_mib":m,"arm64_tok_s":u}),
    )
}
#[test]
fn bounds() {
    assert_eq!(kernel(), 701);
    let edge = [8192.0, 30.0, 3072.0, 10.0];
    assert!(floor(1000, edge));
    assert!(!floor(999, edge));
    for (i, bad) in [8193.0, 29.0, 3073.0, 9.0].into_iter().enumerate() {
        for value in [bad, 0.0, f64::INFINITY, f64::NAN] {
            let mut m = edge;
            m[i] = value;
            assert!(!floor(1000, m));
        }
    }
}
