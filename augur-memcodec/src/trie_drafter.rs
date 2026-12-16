// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! Memory-Trie Speculative Drafter: deterministic zero-retrain N-gram / token-span trie
//! built over paged memories, libraries, and active prompt, with 100% lossless verification.

use std::collections::BTreeMap;

use crate::security::{MemCodecError, Result};

#[derive(Debug, Clone, Default)]
struct TrieNode {
    children: BTreeMap<u32, TrieNode>,
    next_counts: BTreeMap<u32, u64>,
    last_seq: BTreeMap<u32, u64>,
}

#[derive(Debug, Clone)]
pub struct MemoryTrieDrafter {
    max_order: usize,
    root: TrieNode,
    ingest_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeVerifyResult {
    pub emitted_tokens: Vec<u32>,
    pub accepted_draft_count: usize,
    pub total_draft_count: usize,
}

impl MemoryTrieDrafter {
    pub fn new(max_order: usize) -> Result<Self> {
        if max_order == 0 || max_order > 32 {
            return Err(MemCodecError::policy(
                "invalid_trie_order",
                format!("max_order={max_order} must be in [1, 32]"),
            ));
        }
        Ok(Self {
            max_order,
            root: TrieNode::default(),
            ingest_seq: 0,
        })
    }

    pub fn ingest_span(&mut self, tokens: &[u32]) {
        if tokens.len() < 2 {
            return;
        }
        self.ingest_seq = self.ingest_seq.saturating_add(1);
        let seq = self.ingest_seq;

        for pos in 0..tokens.len().saturating_sub(1) {
            let next_tok = tokens[pos + 1];
            // Record 0-gram fallback + 1..=max_order context suffixes
            let max_ctx = (pos + 1).min(self.max_order);
            for ctx_len in 1..=max_ctx {
                let start = pos + 1 - ctx_len;
                let ctx = &tokens[start..=pos];
                let mut node = &mut self.root;
                for &tok in ctx {
                    node = node.children.entry(tok).or_default();
                }
                *node.next_counts.entry(next_tok).or_insert(0) += 1;
                node.last_seq.insert(next_tok, seq);
            }
        }
    }

    fn predict_next(&self, context: &[u32]) -> Option<u32> {
        let max_ctx = context.len().min(self.max_order);
        for ctx_len in (1..=max_ctx).rev() {
            let ctx = &context[context.len() - ctx_len..];
            let mut node = &self.root;
            let mut found = true;
            for &tok in ctx {
                if let Some(child) = node.children.get(&tok) {
                    node = child;
                } else {
                    found = false;
                    break;
                }
            }
            if found && !node.next_counts.is_empty() {
                // Deterministic tie-break: count desc, last_seq desc, token_id asc
                let mut best: Option<(u64, u64, u32)> = None;
                for (&tok, &cnt) in &node.next_counts {
                    let seq = *node.last_seq.get(&tok).unwrap_or(&0);
                    let cand = (cnt, seq, tok);
                    let replace = match best {
                        None => true,
                        Some((bc, bs, bt)) => {
                            cand.0 > bc
                                || (cand.0 == bc && cand.1 > bs)
                                || (cand.0 == bc && cand.1 == bs && cand.2 < bt)
                        }
                    };
                    if replace {
                        best = Some(cand);
                    }
                }
                if let Some((_, _, tok)) = best {
                    return Some(tok);
                }
            }
        }
        None
    }

    pub fn propose_draft(&self, context_tokens: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || context_tokens.is_empty() {
            return Vec::new();
        }
        let mut rolling = context_tokens.to_vec();
        let mut draft = Vec::with_capacity(k);
        for _ in 0..k {
            if let Some(next_tok) = self.predict_next(&rolling) {
                draft.push(next_tok);
                rolling.push(next_tok);
            } else {
                break;
            }
        }
        draft
    }

    /// Exact verification hook: guarantees emitted tokens are 100% identical to
    /// calling `target_next_id` autoregressively step-by-step.
    pub fn verify_draft<F>(
        &self,
        prefix: &[u32],
        draft: &[u32],
        mut target_next_id: F,
    ) -> SpeculativeVerifyResult
    where
        F: FnMut(&[u32]) -> u32,
    {
        let mut cur = prefix.to_vec();
        let mut emitted = Vec::with_capacity(draft.len() + 1);
        let mut accepted = 0_usize;

        for &d_tok in draft {
            let exact = target_next_id(&cur);
            emitted.push(exact);
            cur.push(exact);
            if exact == d_tok {
                accepted += 1;
            } else {
                return SpeculativeVerifyResult {
                    emitted_tokens: emitted,
                    accepted_draft_count: accepted,
                    total_draft_count: draft.len(),
                };
            }
        }

        // Bonus token after all K draft tokens were accepted
        let bonus = target_next_id(&cur);
        emitted.push(bonus);
        SpeculativeVerifyResult {
            emitted_tokens: emitted,
            accepted_draft_count: accepted,
            total_draft_count: draft.len(),
        }
    }
}
