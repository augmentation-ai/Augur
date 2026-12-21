// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::{random::Random, round};
type Trial = Vec<f64>;
fn trajectories(b: f64, steps: usize, seed: u32, drive: f64, initial: f64) -> Vec<Trial> {
    let mut rng = Random::new(seed);
    (0..16)
        .map(|_| {
            let mut a = initial;
            let mut tr = vec![a];
            for _ in 0..steps {
                let lambda = (b * a + drive).max(0.0);
                a = if lambda < 30.0 {
                    let limit = (-lambda).exp();
                    let (mut k, mut p) = (-1, 1.0);
                    while p > limit {
                        k += 1;
                        p *= rng.draw();
                    }
                    f64::from(k)
                } else {
                    (lambda + lambda.sqrt() * rng.normal())
                        .round_ties_even()
                        .max(1.0)
                };
                tr.push(a);
            }
            tr
        })
        .collect()
}
fn alpha(sizes: &[u64], min: u64) -> Option<f64> {
    let mut n = 0;
    let mut denom = 0.0;
    for &s in sizes {
        if s >= min {
            n += 1;
            denom += (s as f64 / (min as f64 - 0.5)).ln();
        }
    }
    (n >= 64 && denom > 0.0).then(|| round(1.0 + f64::from(n) / denom, 4))
}
fn slope(pairs: &[(f64, f64)]) -> Option<f64> {
    let n = pairs.len() as f64;
    let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let var = pairs.iter().map(|(x, _)| (x - mx).powi(2)).sum::<f64>();
    (var > 0.0).then(|| pairs.iter().map(|(x, y)| (x - mx) * (y - my)).sum::<f64>() / var)
}
fn multilag(ts: &[Trial]) -> f64 {
    let mut logs = vec![];
    for lag in 1..=3 {
        let pairs: Vec<_> = ts
            .iter()
            .flat_map(|t| t.iter().copied().zip(t.iter().skip(lag).copied()))
            .collect();
        if pairs.len() >= 16
            && let Some(s) = slope(&pairs)
            && s > 1e-6
        {
            logs.push((lag as f64, s.ln()));
        }
    }
    match logs.as_slice() {
        [] => 0.0,
        [(k, y)] => round((y / k).exp(), 4),
        _ => round(slope(&logs).unwrap().exp(), 4),
    }
}
// Deliberately broken estimator for the negative control only.
fn telescoping(ts: &[Trial]) -> f64 {
    let mut n = 0;
    let mut sum = 0.0;
    for t in ts {
        if t[0] > 0.0 && t[t.len() - 1] > 0.0 {
            for p in t.windows(2) {
                if p[0] > 0.0 && p[1] > 0.0 {
                    n += 1;
                    sum += (p[1] / p[0]).ln();
                }
            }
        }
    }
    round((sum / f64::from(n.max(1))).exp(), 4)
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metrics(pub f64, pub f64, pub f64, pub f64, pub f64);
impl Metrics {
    pub fn passes(self) -> bool {
        let Self(a, s, low, high, idle) = self;
        (1.3..=1.7).contains(&a)
            && (0.85..=1.15).contains(&s)
            && (0.0..0.7).contains(&low)
            && high.is_finite()
            && high > 1.3
            && (0.0..=0.1).contains(&idle)
    }
}
pub fn measure(positive: bool) -> Metrics {
    let central = trajectories(0.98, 12, 51, 1.0, 4.0);
    if positive {
        let mut rng = Random::new(7);
        let sizes: Vec<_> = (0..256)
            .map(|_| (1.0 - rng.draw()).powf(-2.0).round_ties_even() as u64)
            .collect();
        Metrics(
            alpha(&sizes, 1).unwrap(),
            multilag(&central),
            multilag(&trajectories(0.5, 12, 47, 1.0, 4.0)),
            multilag(&trajectories(1.6, 12, 58, 1.0, 4.0)),
            0.05,
        )
    } else {
        let mut capped = trajectories(1.6, 12, 58, 0.0, 32.0);
        for x in capped.iter_mut().flatten() {
            *x = x.min(32.0);
        }
        Metrics(
            alpha(&[1; 256], 1).unwrap(),
            telescoping(&central),
            telescoping(&trajectories(0.5, 24, 47, 2.0, 4.0)),
            telescoping(&capped),
            94.0,
        )
    }
}
#[test]
fn fitted() {
    assert_eq!(measure(true), Metrics(1.3877, 1.058, 0.5529, 1.5964, 0.05));
    assert_eq!(measure(false), Metrics(2.4427, 1.0806, 0.9832, 1.0, 94.0));
    assert!(alpha(&[1; 63], 1).is_none());
    assert!(alpha(&[1; 64], 1).is_some());
    assert_eq!(multilag(&[vec![1.0; 64]]), 0.0);
}
#[test]
fn windows() {
    assert!(Metrics(1.3, 0.85, 0.5, 1.6, 0.1).passes());
    assert!(Metrics(1.7, 1.15, 0.5, 1.6, 0.0).passes());
    for x in [
        Metrics(1.29, 1.0, 0.5, 1.6, 0.0),
        Metrics(1.5, 1.16, 0.5, 1.6, 0.0),
        Metrics(1.5, 1.0, 1.0, 1.0, 0.0),
        Metrics(1.5, 1.0, 0.7, 1.6, 0.0),
        Metrics(1.5, 1.0, 0.5, 1.3, 0.0),
        Metrics(1.5, 1.0, 0.5, 1.6, 94.0),
        Metrics(1.5, 1.0, 0.5, 1.6, 0.101),
    ] {
        assert!(!x.passes());
    }
}
