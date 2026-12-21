// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Domain-clustered `lm_head` vocabulary shortlist lookup with automatic full-vocab fallback.

use crate::format::{IndexError, IndexView, Result};
use std::cmp::Ordering;

/// Reason full vocabulary evaluation was triggered instead of accepting the domain shortlist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    UnknownDomain,
    EmptyShortlist,
    InsufficientShortlistCandidates,
    NonFiniteScore,
    LowConfidenceMargin,
}

/// Result of shortlist-first token prediction with guaranteed fail-open full-vocab fallback.
#[derive(Clone, Debug, PartialEq)]
pub enum ShortlistOutcome {
    ShortlistHit {
        token_id: u32,
        score: f32,
        margin: f32,
        evaluated_rows: usize,
    },
    FullVocabFallback {
        token_id: u32,
        score: f32,
        margin: f32,
        evaluated_rows: usize,
        reason: FallbackReason,
    },
}

/// Row-major `lm_head` embedding projection shaped `[vocab_size][hidden_dim]`.
#[derive(Clone, Copy, Debug)]
pub struct LmHeadWeightsRef<'a> {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub weights: &'a [f32],
}

impl<'a> LmHeadWeightsRef<'a> {
    pub fn new(vocab_size: usize, hidden_dim: usize, weights: &'a [f32]) -> Result<Self> {
        let expected = vocab_size
            .checked_mul(hidden_dim)
            .ok_or(IndexError::TooLarge)?;
        if vocab_size < 2 || hidden_dim == 0 || weights.len() != expected {
            return Err(IndexError::InvalidFormat("lm_head dimensions mismatch"));
        }
        Ok(Self {
            vocab_size,
            hidden_dim,
            weights,
        })
    }

    #[inline]
    fn score_row(&self, token_id: usize, x: &[f32]) -> f32 {
        let off = token_id * self.hidden_dim;
        self.weights[off..off + self.hidden_dim]
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| w * xv)
            .sum()
    }
}

/// Scans all `(tok, score)` pairs, ignoring non-finite rows while tracking if any occurred.
fn pick_top2_finite<I: Iterator<Item = (u32, f32)>>(iter: I) -> (Option<(u32, f32, f64)>, bool) {
    let mut best1: Option<(u32, f32)> = None;
    let mut best2: Option<(u32, f32)> = None;
    let mut saw_non_finite = false;
    for (tok, sc) in iter {
        if !sc.is_finite() {
            saw_non_finite = true;
            continue;
        }
        let better_than_1 = match best1 {
            None => true,
            Some((b_tok, b_sc)) => {
                sc.total_cmp(&b_sc) == Ordering::Greater
                    || (sc.total_cmp(&b_sc) == Ordering::Equal && tok < b_tok)
            }
        };
        if better_than_1 {
            best2 = best1;
            best1 = Some((tok, sc));
        } else {
            let better_than_2 = match best2 {
                None => true,
                Some((b2_tok, b2_sc)) => {
                    sc.total_cmp(&b2_sc) == Ordering::Greater
                        || (sc.total_cmp(&b2_sc) == Ordering::Equal && tok < b2_tok)
                }
            };
            if better_than_2 {
                best2 = Some((tok, sc));
            }
        }
    }
    let top2 = match (best1, best2) {
        (Some((tok1, s1)), Some((_, s2))) => Some((tok1, s1, f64::from(s1) - f64::from(s2))),
        _ => None,
    };
    (top2, saw_non_finite)
}

#[inline]
fn finite_margin_f32(gap_f64: f64) -> f32 {
    gap_f64.clamp(0.0, f64::from(f32::MAX)) as f32
}

fn fallback_full(
    lm_head: &LmHeadWeightsRef<'_>,
    hidden: &[f32],
    reason: FallbackReason,
) -> Result<ShortlistOutcome> {
    let (top2, _) = pick_top2_finite(
        (0..lm_head.vocab_size).map(|t| (t as u32, lm_head.score_row(t, hidden))),
    );
    let (tok, score, gap_f64) = top2.ok_or(IndexError::InvalidArgs(
        "fewer than two usable finite lm_head candidates",
    ))?;
    Ok(ShortlistOutcome::FullVocabFallback {
        token_id: tok,
        score,
        margin: finite_margin_f32(gap_f64),
        evaluated_rows: lm_head.vocab_size,
        reason,
    })
}

/// Evaluates `lm_head` only over domain shortlist tokens; falls back to full vocab when uncertain or unknown.
pub fn predict_vocab_with_shortlist(
    view: IndexView<'_>,
    domain_id: u32,
    lm_head: &LmHeadWeightsRef<'_>,
    hidden: &[f32],
    margin_threshold: f32,
) -> Result<ShortlistOutcome> {
    if lm_head.hidden_dim != view.header().hidden_dim as usize
        || lm_head.vocab_size != view.header().vocab_size as usize
    {
        return Err(IndexError::InvalidArgs("lm_head shape disagrees with index header"));
    }
    if hidden.len() != lm_head.hidden_dim || hidden.iter().any(|v| !v.is_finite()) {
        return Err(IndexError::InvalidArgs("invalid hidden vector"));
    }
    if !margin_threshold.is_finite() || margin_threshold < 0.0 {
        return Err(IndexError::InvalidArgs("margin_threshold must be non-negative and finite"));
    }

    let Some(slot) = view.find_domain_slot(domain_id) else {
        return fallback_full(lm_head, hidden, FallbackReason::UnknownDomain);
    };
    let Some((count, raw)) = view.domain_id_at(slot).and_then(|id| view.shortlist_raw(id)) else {
        return fallback_full(lm_head, hidden, FallbackReason::EmptyShortlist);
    };
    if count == 0 {
        return fallback_full(lm_head, hidden, FallbackReason::EmptyShortlist);
    }
    if count < 2 {
        return fallback_full(
            lm_head,
            hidden,
            FallbackReason::InsufficientShortlistCandidates,
        );
    }

    let (top2, saw_non_finite) = pick_top2_finite(raw.as_chunks::<4>().0.iter().map(|&chunk| {
        let tok = u32::from_le_bytes(chunk);
        (tok, lm_head.score_row(tok as usize, hidden))
    }));
    if saw_non_finite {
        return fallback_full(lm_head, hidden, FallbackReason::NonFiniteScore);
    }
    let Some((tok, score, gap_f64)) = top2 else {
        return fallback_full(
            lm_head,
            hidden,
            FallbackReason::InsufficientShortlistCandidates,
        );
    };
    if !gap_f64.is_finite() || gap_f64 > f64::from(f32::MAX) {
        return fallback_full(lm_head, hidden, FallbackReason::NonFiniteScore);
    }
    let margin = gap_f64 as f32;
    if margin < margin_threshold {
        return fallback_full(lm_head, hidden, FallbackReason::LowConfidenceMargin);
    }

    Ok(ShortlistOutcome::ShortlistHit {
        token_id: tok,
        score,
        margin,
        evaluated_rows: count,
    })
}
