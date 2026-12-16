// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! augur-memcodec: Pure-Rust Virtual Context MMU, Compile-Once KV-Page Store,
//! RoPE-Rebased KV-Page Stitcher, Memory-Trie Speculative Drafter, and #30579 Weight Registry.

pub mod kv_store;
pub mod mmu;
pub mod registry;
pub mod rope_stitcher;
pub mod security;
pub mod sha256;
pub mod trie_drafter;
