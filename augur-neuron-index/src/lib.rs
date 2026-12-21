// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! In-RAM zero-copy sparse neuron index, predictor-guided SwiGLU/GeGLU FFN execution,
//! domain vocabulary shortlists, early-exit confidence gating, and deterministic heatmap trainer.

pub mod checksum;
pub mod early_exit;
pub mod format;
pub mod sparse_ffn;
pub mod trainer;
pub mod vocab_shortlist;

pub use early_exit::{should_early_exit, EarlyExitDecision, EarlyExitMode};
pub use format::{
    load_index_file, write_index_atomic, DomainInput, IndexError, IndexHeader, IndexView,
    LayerPredictorInput, NeuronIndex, Result, HEADER_BYTES, MAGIC, MAX_INDEX_BYTES,
    SCHEMA_VERSION,
};
pub use sparse_ffn::{
    cosine_similarity, ffn_dense_into, ffn_sparse_into, max_abs_diff, predict_active_rows,
    ActivationKind, FfnWeightsRef,
};
pub use trainer::HeatmapTrainer;
pub use vocab_shortlist::{
    predict_vocab_with_shortlist, FallbackReason, LmHeadWeightsRef, ShortlistOutcome,
};
