// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Entropy and top-1/top-2 logit margin early-exit gating across transformer layers.

use std::cmp::Ordering;

/// Quality/latency policy mode controlling early-exit strictness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EarlyExitMode {
    /// Strict confidence and low entropy required for precision-sensitive workloads (code/math).
    StrictCodeMath,
    /// Standard margin and entropy balance.
    Balanced,
    /// Aggressive early-exit threshold for boilerplate/repetitive continuation tokens.
    FastBoilerplate,
}

/// Output decision from [`should_early_exit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarlyExitDecision {
    pub exit: bool,
    pub top_token: usize,
    pub margin: f32,
    pub normalized_entropy: f32,
    pub effective_margin_threshold: f32,
}

struct ModeSpec {
    margin_scale: f32,
    max_normalized_entropy: f32,
}

fn mode_spec(mode: EarlyExitMode) -> ModeSpec {
    match mode {
        EarlyExitMode::StrictCodeMath => ModeSpec {
            margin_scale: 1.5,
            max_normalized_entropy: 0.35,
        },
        EarlyExitMode::Balanced => ModeSpec {
            margin_scale: 1.15,
            max_normalized_entropy: 0.60,
        },
        EarlyExitMode::FastBoilerplate => ModeSpec {
            margin_scale: 1.0,
            max_normalized_entropy: 0.85,
        },
    }
}

/// Evaluates whether token inference can safely exit early after `layer` given draft `logits`.
pub fn should_early_exit(
    logits: &[f32],
    layer: usize,
    min_layer: usize,
    margin_threshold: f32,
    mode: EarlyExitMode,
) -> EarlyExitDecision {
    let spec = mode_spec(mode);
    let effective_f64 = if margin_threshold.is_finite() && margin_threshold >= 0.0 {
        f64::from(margin_threshold) * f64::from(spec.margin_scale)
    } else {
        f64::INFINITY
    };
    let effective_margin_threshold = if effective_f64.is_finite() {
        effective_f64.clamp(0.0, f64::from(f32::MAX)) as f32
    } else {
        f32::MAX
    };

    if logits.len() < 2
        || !margin_threshold.is_finite()
        || margin_threshold < 0.0
        || logits.iter().any(|v| !v.is_finite())
    {
        return EarlyExitDecision {
            exit: false,
            top_token: 0,
            margin: 0.0,
            normalized_entropy: 1.0,
            effective_margin_threshold,
        };
    }

    let mut max1: Option<(usize, f32)> = None;
    let mut max2: Option<(usize, f32)> = None;
    for (idx, &val) in logits.iter().enumerate() {
        let is_top1 = match max1 {
            None => true,
            Some((bi, bv)) => {
                val.total_cmp(&bv) == Ordering::Greater
                    || (val.total_cmp(&bv) == Ordering::Equal && idx < bi)
            }
        };
        if is_top1 {
            max2 = max1;
            max1 = Some((idx, val));
        } else {
            let is_top2 = match max2 {
                None => true,
                Some((bi2, bv2)) => {
                    val.total_cmp(&bv2) == Ordering::Greater
                        || (val.total_cmp(&bv2) == Ordering::Equal && idx < bi2)
                }
            };
            if is_top2 {
                max2 = Some((idx, val));
            }
        }
    }

    let (top_token, top1_val) = max1.expect("logits len >= 2");
    let (_, top2_val) = max2.expect("logits len >= 2");
    // Evaluate gap and scaled threshold in f64 to avoid finite-logit overflow to infinity,
    // while keeping returned f32 confidence margins finite.
    let margin_f64 = f64::from(top1_val) - f64::from(top2_val);
    let margin = margin_f64.clamp(0.0, f64::from(f32::MAX)) as f32;

    // Stabilized log-sum-exp normalized entropy in [0, 1].
    let m = f64::from(top1_val);
    let mut sum_exp = 0.0f64;
    let mut weighted_diff = 0.0f64;
    for &v in logits {
        let shifted = f64::from(v) - m;
        let e = shifted.exp();
        sum_exp += e;
        weighted_diff += e * shifted;
    }
    let ln_z = sum_exp.ln();
    let entropy = ln_z - weighted_diff / sum_exp;
    let max_entropy = (logits.len() as f64).ln();
    let normalized_entropy = if max_entropy > 0.0 {
        (entropy / max_entropy).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    let exit = layer >= min_layer
        && margin_f64.is_finite()
        && effective_f64.is_finite()
        && margin_f64 >= effective_f64
        && normalized_entropy <= spec.max_normalized_entropy;

    EarlyExitDecision {
        exit,
        top_token,
        margin,
        normalized_entropy,
        effective_margin_threshold,
    }
}
