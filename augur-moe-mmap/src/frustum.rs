// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! MoE Expert Frustum Streamer: pins small shared spine/attention/router tensors in RAM,
//! routes top-k experts per layer, streams active expert spans via POSIX mmap + MADV_WILLNEED,
//! and enforces strict Android Pixel 7 (2.5 GiB) / S25 Ultra (4.5 GiB) / server RAM ceilings
//! via LRU eviction with page-aligned MADV_DONTNEED.

use crate::gguf::{eval_tensor_matvec, GgmlType, GgufModelFile, TensorRole};
use crate::lora_kv::LoraOverlaySet;
use crate::posix_mmap::MadviseTelemetry;
use crate::{check_finite_f32, DeviceRamProfile, MoeMmapError, Result, RECALL_K};
use std::collections::{BTreeMap, HashSet, VecDeque};

#[derive(Debug, Clone)]
pub struct PinnedTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub abs_offset: usize,
    pub byte_size: usize,
}

#[derive(Debug, Clone)]
pub struct ExpertSliceSpec {
    pub tensor_name: String,
    pub abs_offset: usize,
    pub byte_size: usize,
    pub ggml_type: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone)]
pub struct ExpertSlotGroup {
    pub layer: usize,
    pub expert_id: usize,
    pub total_bytes: usize,
    pub slices: Vec<ExpertSliceSpec>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertRoute {
    pub layer: usize,
    pub expert_id: usize,
    pub score: f32,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamerTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub resident_experts: usize,
    pub resident_expert_bytes: usize,
    pub pinned_spine_bytes: usize,
    pub estimated_rss_bytes: usize,
    pub max_expert_bytes: usize,
    pub madvise: MadviseTelemetry,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeStepOutcome {
    pub layer: usize,
    pub output: Vec<f32>,
    pub selected: Vec<ExpertRoute>,
    pub prefetched_next_experts: Vec<(usize, usize)>,
    pub evicted_experts: Vec<(usize, usize)>,
    pub lora_deltas_applied: usize,
    pub telemetry: StreamerTelemetry,
}

pub struct MoeExpertFrustumStreamer {
    pub model: GgufModelFile,
    pub profile: DeviceRamProfile,
    pub pinned_spine: BTreeMap<String, PinnedTensor>,
    pub pinned_spine_bytes: usize,
    pub expert_catalog: BTreeMap<(usize, usize), ExpertSlotGroup>,
    lru_queue: VecDeque<(usize, usize)>,
    resident_set: HashSet<(usize, usize)>,
    resident_expert_bytes: usize,
    prev_hidden: Option<Vec<f32>>,
    cache_hits: u64,
    cache_misses: u64,
    evictions: u64,
}

impl MoeExpertFrustumStreamer {
    pub fn new(model: GgufModelFile, profile: DeviceRamProfile) -> Result<Self> {
        profile.validate()?;
        let max_pinned = profile.max_pinned_bytes();
        let max_expert = profile.max_expert_bytes();

        let mut pinned_spine = BTreeMap::new();
        let mut pinned_spine_bytes: usize = 0;
        let mut expert_catalog: BTreeMap<(usize, usize), ExpertSlotGroup> = BTreeMap::new();

        for t in &model.tensors {
            match t.role {
                TensorRole::PinnedSpine => {
                    let next_pinned =
                        pinned_spine_bytes.checked_add(t.byte_size).ok_or_else(|| {
                            MoeMmapError::budget(
                                "pinned_bytes_overflow",
                                "Pinned spine bytes overflow",
                            )
                        })?;
                    if next_pinned > max_pinned {
                        return Err(MoeMmapError::budget(
                            "pinned_spine_exceeds_budget",
                            format!(
                                "Pinned spine {}B exceeds profile {} ceiling {}B",
                                next_pinned,
                                profile.name(),
                                max_pinned
                            ),
                        ));
                    }
                    // Zero-copy: advise MADV_WILLNEED against mmap without duplicating bytes on the heap.
                    model.mmap.advise_willneed(t.abs_offset, t.byte_size)?;
                    pinned_spine.insert(
                        t.name.clone(),
                        PinnedTensor {
                            name: t.name.clone(),
                            dims: t.dims.clone(),
                            ggml_type: t.ggml_type,
                            abs_offset: t.abs_offset,
                            byte_size: t.byte_size,
                        },
                    );
                    pinned_spine_bytes = next_pinned;
                }
                TensorRole::RoutedExpert { layer, expert_id } => {
                    let cols = t.dims[0] as usize;
                    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
                    let entry = expert_catalog.entry((layer, expert_id)).or_insert_with(|| {
                        ExpertSlotGroup {
                            layer,
                            expert_id,
                            total_bytes: 0,
                            slices: Vec::new(),
                        }
                    });
                    entry.total_bytes =
                        entry.total_bytes.checked_add(t.byte_size).ok_or_else(|| {
                            MoeMmapError::budget("expert_bytes_overflow", "Expert bytes overflow")
                        })?;
                    entry.slices.push(ExpertSliceSpec {
                        tensor_name: t.name.clone(),
                        abs_offset: t.abs_offset,
                        byte_size: t.byte_size,
                        ggml_type: t.ggml_type,
                        rows,
                        cols,
                    });
                }
                TensorRole::PackedExperts {
                    layer,
                    expert_count,
                } => {
                    if !t.byte_size.is_multiple_of(expert_count) {
                        return Err(MoeMmapError::format(
                            "packed_expert_stride_unaligned",
                            format!("Packed tensor {} size {} not divisible by expert_count={expert_count}", t.name, t.byte_size),
                        ));
                    }
                    let stride = t.byte_size / expert_count;
                    let cols = t.dims[0] as usize;
                    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
                    for eid in 0..expert_count {
                        let byte_off = eid.checked_mul(stride).ok_or_else(|| {
                            MoeMmapError::format(
                                "packed_expert_off_overflow",
                                "Packed expert stride multiply overflow",
                            )
                        })?;
                        let sub_off = t.abs_offset.checked_add(byte_off).ok_or_else(|| {
                            MoeMmapError::format(
                                "packed_expert_off_overflow",
                                "Packed expert offset overflow",
                            )
                        })?;
                        let entry =
                            expert_catalog
                                .entry((layer, eid))
                                .or_insert_with(|| ExpertSlotGroup {
                                    layer,
                                    expert_id: eid,
                                    total_bytes: 0,
                                    slices: Vec::new(),
                                });
                        entry.total_bytes =
                            entry.total_bytes.checked_add(stride).ok_or_else(|| {
                                MoeMmapError::budget(
                                    "expert_bytes_overflow",
                                    "Expert bytes overflow",
                                )
                            })?;
                        entry.slices.push(ExpertSliceSpec {
                            tensor_name: format!("{}[expert={eid}]", t.name),
                            abs_offset: sub_off,
                            byte_size: stride,
                            ggml_type: t.ggml_type,
                            rows,
                            cols,
                        });
                    }
                }
            }
        }

        // Verify at least single smallest expert fits when experts exist.
        for (&(layer, eid), grp) in &expert_catalog {
            if grp.total_bytes > max_expert {
                return Err(MoeMmapError::budget(
                    "single_expert_exceeds_budget",
                    format!(
                        "Expert ({layer},{eid}) size {}B exceeds profile {} ceiling {}B",
                        grp.total_bytes,
                        profile.name(),
                        max_expert
                    ),
                ));
            }
        }

        Ok(Self {
            model,
            profile,
            pinned_spine,
            pinned_spine_bytes,
            expert_catalog,
            lru_queue: VecDeque::new(),
            resident_set: HashSet::new(),
            resident_expert_bytes: 0,
            prev_hidden: None,
            cache_hits: 0,
            cache_misses: 0,
            evictions: 0,
        })
    }

    pub fn telemetry(&self) -> StreamerTelemetry {
        StreamerTelemetry {
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            evictions: self.evictions,
            resident_experts: self.resident_set.len(),
            resident_expert_bytes: self.resident_expert_bytes,
            pinned_spine_bytes: self.pinned_spine_bytes,
            estimated_rss_bytes: self.pinned_spine_bytes + self.resident_expert_bytes,
            max_expert_bytes: self.profile.max_expert_bytes(),
            madvise: self.model.mmap.telemetry(),
        }
    }

    pub fn is_expert_resident(&self, layer: usize, expert_id: usize) -> bool {
        self.resident_set.contains(&(layer, expert_id))
    }

    pub fn resident_expert_bytes(&self) -> usize {
        self.resident_expert_bytes
    }

    pub fn resident_keys(&self) -> Vec<(usize, usize)> {
        self.lru_queue.iter().copied().collect()
    }

    pub fn expert_bytes(&self, layer: usize, expert_id: usize) -> Option<usize> {
        self.expert_catalog
            .get(&(layer, expert_id))
            .map(|g| g.total_bytes)
    }

    pub fn evict_expert(&mut self, layer: usize, expert_id: usize) -> Result<usize> {
        let key = (layer, expert_id);
        if !self.resident_set.remove(&key) {
            return Ok(0);
        }
        self.lru_queue.retain(|&k| k != key);
        let mut freed = 0usize;
        if let Some(grp) = self.expert_catalog.get(&key) {
            for sl in &grp.slices {
                self.model
                    .mmap
                    .advise_dontneed(sl.abs_offset, sl.byte_size)?;
            }
            freed = grp.total_bytes;
            self.resident_expert_bytes = self.resident_expert_bytes.saturating_sub(freed);
        }
        self.evictions += 1;
        Ok(freed)
    }

    pub fn evict_all_experts(&mut self) -> Result<usize> {
        let keys: Vec<(usize, usize)> = self.lru_queue.iter().copied().collect();
        let mut freed = 0usize;
        for (l, e) in keys {
            freed += self.evict_expert(l, e)?;
        }
        Ok(freed)
    }

    pub fn route_top_k(
        &self,
        layer: usize,
        hidden: &[f32],
        top_k: usize,
    ) -> Result<Vec<ExpertRoute>> {
        check_finite_f32(hidden, "moe.hidden")?;
        if hidden.is_empty() {
            return Err(MoeMmapError::format(
                "empty_hidden",
                "Hidden vector cannot be empty",
            ));
        }
        if top_k == 0 || top_k > RECALL_K {
            return Err(MoeMmapError::format(
                "invalid_top_k",
                format!("top_k={top_k} must be in 1..={RECALL_K}"),
            ));
        }

        let avail_eids: Vec<usize> = self
            .expert_catalog
            .keys()
            .filter_map(|&(l, e)| if l == layer { Some(e) } else { None })
            .collect();
        if avail_eids.is_empty() {
            return Err(MoeMmapError::format(
                "no_experts_for_layer",
                format!("No routed experts indexed for layer {layer}"),
            ));
        }

        let gate_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let raw_logits: Vec<(usize, f32)> = if let Some(gate) = self.pinned_spine.get(&gate_name) {
            let cols = gate.dims[0] as usize;
            let rows = gate.dims.get(1).copied().unwrap_or(1) as usize;
            if cols == hidden.len() && rows >= avail_eids.len() {
                let gate_bytes = self.model.mmap.slice(gate.abs_offset, gate.byte_size)?;
                let all_scores =
                    eval_tensor_matvec(gate.ggml_type, gate_bytes, rows, cols, hidden)?;
                avail_eids
                    .iter()
                    .map(|&eid| (eid, *all_scores.get(eid).unwrap_or(&0.0)))
                    .collect()
            } else {
                deterministic_fallback_router(&avail_eids, layer, hidden)
            }
        } else {
            deterministic_fallback_router(&avail_eids, layer, hidden)
        };

        Ok(compute_top_k_routes(raw_logits, layer, top_k))
    }

    fn admit_expert(
        &mut self,
        layer: usize,
        expert_id: usize,
        protected: &[(usize, usize)],
    ) -> Result<Vec<(usize, usize)>> {
        let key = (layer, expert_id);
        let mut evicted = Vec::new();
        if self.resident_set.contains(&key) {
            self.cache_hits += 1;
            self.lru_queue.retain(|&k| k != key);
            self.lru_queue.push_back(key);
            return Ok(evicted);
        }

        self.cache_misses += 1;
        let grp = self.expert_catalog.get(&key).ok_or_else(|| {
            MoeMmapError::format(
                "missing_expert",
                format!("Unknown expert ({layer},{expert_id})"),
            )
        })?;
        let need_bytes = grp.total_bytes;
        let budget = self.profile.max_expert_bytes();
        if need_bytes > budget {
            return Err(MoeMmapError::budget(
                "expert_exceeds_budget",
                format!("Expert ({layer},{expert_id}) needs {need_bytes}B > budget {budget}B"),
            ));
        }

        // Strict LRU eviction issuing page-aligned MADV_DONTNEED before exceeding RAM ceiling,
        // never evicting active experts pinned for the current step.
        while self
            .resident_expert_bytes
            .checked_add(need_bytes)
            .ok_or_else(|| {
                MoeMmapError::budget("expert_bytes_overflow", "Resident expert bytes overflow")
            })?
            > budget
        {
            let pos = self.lru_queue.iter().position(|k| !protected.contains(k));
            let Some(victim_idx) = pos else {
                return Err(MoeMmapError::budget(
                    "eviction_exhausted",
                    "Unable to free sufficient non-active expert cache bytes",
                ));
            };
            let old_key = self.lru_queue.remove(victim_idx).expect("valid idx");
            self.resident_set.remove(&old_key);
            if let Some(old_grp) = self.expert_catalog.get(&old_key) {
                for sl in &old_grp.slices {
                    self.model
                        .mmap
                        .advise_dontneed(sl.abs_offset, sl.byte_size)?;
                }
                self.resident_expert_bytes = self
                    .resident_expert_bytes
                    .saturating_sub(old_grp.total_bytes);
            }
            self.evictions += 1;
            evicted.push(old_key);
        }

        // Advise MADV_WILLNEED for each slice of the newly admitted expert.
        for sl in &grp.slices {
            self.model
                .mmap
                .advise_willneed(sl.abs_offset, sl.byte_size)?;
        }
        self.resident_set.insert(key);
        self.lru_queue.push_back(key);
        self.resident_expert_bytes = self
            .resident_expert_bytes
            .checked_add(need_bytes)
            .ok_or_else(|| {
                MoeMmapError::budget("expert_bytes_overflow", "Resident expert sum overflow")
            })?;
        Ok(evicted)
    }

    fn is_scale_slice(name: &str) -> bool {
        name.contains(".scale")
    }

    fn read_expert_scale(&self, sl_opt: Option<&ExpertSliceSpec>) -> Result<f32> {
        let Some(sl) = sl_opt else {
            return Ok(1.0);
        };
        if sl.ggml_type != GgmlType::F32 || sl.byte_size != 4 {
            return Err(MoeMmapError::format(
                "unsupported_scale_tensor",
                format!(
                    "Unsupported scale tensor {} (type={:?}, byte_size={}); expected scalar F32",
                    sl.tensor_name, sl.ggml_type, sl.byte_size
                ),
            ));
        }
        let raw = self.model.mmap.slice(sl.abs_offset, 4)?;
        let val = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        check_finite_f32(&[val], "expert.scale")?;
        Ok(val)
    }

    fn resolve_expert_eval_mode(
        &self,
        grp: &ExpertSlotGroup,
        in_len: usize,
        out_dim: usize,
    ) -> Result<()> {
        for sl in &grp.slices {
            if Self::is_scale_slice(&sl.tensor_name) {
                let _ = self.read_expert_scale(Some(sl))?;
            }
        }
        let down_sl = grp
            .slices
            .iter()
            .find(|s| s.tensor_name.contains("ffn_down") && !Self::is_scale_slice(&s.tensor_name));
        let gate_up_sl = grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_gate_up") && !Self::is_scale_slice(&s.tensor_name)
        });
        if let (Some(gu), Some(dn)) = (gate_up_sl, down_sl) {
            if gu.cols == in_len && gu.rows >= 2 && gu.rows.is_multiple_of(2) {
                let d_ff = gu.rows / 2;
                if dn.cols == d_ff && dn.rows == out_dim {
                    return Ok(());
                }
            }
        }
        let gate_sl = grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_gate")
                && !s.tensor_name.contains("ffn_gate_up")
                && !Self::is_scale_slice(&s.tensor_name)
        });
        let up_sl = grp
            .slices
            .iter()
            .find(|s| s.tensor_name.contains("ffn_up") && !Self::is_scale_slice(&s.tensor_name));
        if let (Some(gt), Some(up), Some(dn)) = (gate_sl, up_sl, down_sl) {
            if gt.cols == in_len
                && up.cols == in_len
                && gt.rows == up.rows
                && dn.cols == gt.rows
                && dn.rows == out_dim
            {
                return Ok(());
            }
        }
        if grp
            .slices
            .iter()
            .any(|s| !Self::is_scale_slice(&s.tensor_name) && s.cols == in_len && s.rows == out_dim)
        {
            return Ok(());
        }
        Err(MoeMmapError::format(
            "expert_shape_unsupported",
            format!(
                "No compatible projection shape for expert ({},{}) with hidden_len={}",
                grp.layer, grp.expert_id, in_len
            ),
        ))
    }

    fn eval_expert_group(
        &self,
        grp: &ExpertSlotGroup,
        hidden: &[f32],
        out_dim: usize,
    ) -> Result<Vec<f32>> {
        // Pre-validate every scale slice inside the group (fail closed on unsupported shapes).
        for sl in &grp.slices {
            if Self::is_scale_slice(&sl.tensor_name) {
                let _ = self.read_expert_scale(Some(sl))?;
            }
        }
        let gu_scale = self.read_expert_scale(grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_gate_up") && Self::is_scale_slice(&s.tensor_name)
        }))?;
        let gt_scale = self.read_expert_scale(grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_gate")
                && !s.tensor_name.contains("ffn_gate_up")
                && Self::is_scale_slice(&s.tensor_name)
        }))?;
        let up_scale =
            self.read_expert_scale(grp.slices.iter().find(|s| {
                s.tensor_name.contains("ffn_up") && Self::is_scale_slice(&s.tensor_name)
            }))?;
        let dn_scale = self.read_expert_scale(grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_down") && Self::is_scale_slice(&s.tensor_name)
        }))?;

        // 1) Fused two-stage non-square MoE FFN: `ffn_gate_up` (cols=H, rows=2*D) -> SwiGLU -> `ffn_down` (cols=D, rows=H)
        let gate_up_sl = grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_gate_up") && !Self::is_scale_slice(&s.tensor_name)
        });
        let down_sl = grp
            .slices
            .iter()
            .find(|s| s.tensor_name.contains("ffn_down") && !Self::is_scale_slice(&s.tensor_name));

        if let (Some(gu), Some(dn)) = (gate_up_sl, down_sl) {
            if gu.cols == hidden.len() && gu.rows >= 2 && gu.rows.is_multiple_of(2) {
                let d_ff = gu.rows / 2;
                if dn.cols == d_ff && dn.rows == out_dim {
                    let gu_raw = self.model.mmap.slice(gu.abs_offset, gu.byte_size)?;
                    let gu_vec =
                        eval_tensor_matvec(gu.ggml_type, gu_raw, gu.rows, gu.cols, hidden)?;
                    let mut mid = Vec::with_capacity(d_ff);
                    for i in 0..d_ff {
                        let g = gu_vec[i] * gu_scale;
                        let u = gu_vec[d_ff + i] * gu_scale;
                        let silu = g / (1.0 + (-g).exp());
                        mid.push(silu * u);
                    }
                    let dn_raw = self.model.mmap.slice(dn.abs_offset, dn.byte_size)?;
                    let mut out = eval_tensor_matvec(dn.ggml_type, dn_raw, dn.rows, dn.cols, &mid)?;
                    for v in &mut out {
                        *v *= dn_scale;
                    }
                    return Ok(out);
                }
            }
        }

        // 2) Split two-stage non-square MoE FFN: `ffn_gate` + `ffn_up` (cols=H, rows=D) -> SwiGLU -> `ffn_down` (cols=D, rows=H)
        let gate_sl = grp.slices.iter().find(|s| {
            s.tensor_name.contains("ffn_gate")
                && !s.tensor_name.contains("ffn_gate_up")
                && !Self::is_scale_slice(&s.tensor_name)
        });
        let up_sl = grp
            .slices
            .iter()
            .find(|s| s.tensor_name.contains("ffn_up") && !Self::is_scale_slice(&s.tensor_name));
        if let (Some(gt), Some(up), Some(dn)) = (gate_sl, up_sl, down_sl) {
            if gt.cols == hidden.len()
                && up.cols == hidden.len()
                && gt.rows == up.rows
                && dn.cols == gt.rows
                && dn.rows == out_dim
            {
                let gt_raw = self.model.mmap.slice(gt.abs_offset, gt.byte_size)?;
                let up_raw = self.model.mmap.slice(up.abs_offset, up.byte_size)?;
                let gt_vec = eval_tensor_matvec(gt.ggml_type, gt_raw, gt.rows, gt.cols, hidden)?;
                let up_vec = eval_tensor_matvec(up.ggml_type, up_raw, up.rows, up.cols, hidden)?;
                let mut mid = Vec::with_capacity(gt.rows);
                for (g_raw, u_raw) in gt_vec.into_iter().zip(up_vec) {
                    let g = g_raw * gt_scale;
                    let u = u_raw * up_scale;
                    let silu = g / (1.0 + (-g).exp());
                    mid.push(silu * u);
                }
                let dn_raw = self.model.mmap.slice(dn.abs_offset, dn.byte_size)?;
                let mut out = eval_tensor_matvec(dn.ggml_type, dn_raw, dn.rows, dn.cols, &mid)?;
                for v in &mut out {
                    *v *= dn_scale;
                }
                return Ok(out);
            }
        }

        // 3) Direct matching square/packed projection slice (`cols == H && rows == out_dim`)
        for sl in &grp.slices {
            if !Self::is_scale_slice(&sl.tensor_name)
                && sl.cols == hidden.len()
                && sl.rows == out_dim
            {
                let raw = self.model.mmap.slice(sl.abs_offset, sl.byte_size)?;
                let mut out = eval_tensor_matvec(sl.ggml_type, raw, sl.rows, sl.cols, hidden)?;
                for v in &mut out {
                    *v *= dn_scale;
                }
                return Ok(out);
            }
        }

        Err(MoeMmapError::format(
            "expert_shape_unsupported",
            format!(
                "No compatible projection shape for expert ({},{}) with hidden_len={}",
                grp.layer,
                grp.expert_id,
                hidden.len()
            ),
        ))
    }

    pub fn step_layer(
        &mut self,
        layer: usize,
        hidden: &[f32],
        top_k: usize,
        overlay: Option<&LoraOverlaySet>,
    ) -> Result<MoeStepOutcome> {
        let selected = self.route_top_k(layer, hidden, top_k)?;
        let out_dim = hidden.len();

        // Pre-validate every selected expert's shapes and scale tensors BEFORE mutating
        // residency, so invalid shapes never strand cache bytes.
        for rt in &selected {
            let grp = self
                .expert_catalog
                .get(&(rt.layer, rt.expert_id))
                .ok_or_else(|| {
                    MoeMmapError::format(
                        "missing_expert",
                        format!("Unknown expert ({},{})", rt.layer, rt.expert_id),
                    )
                })?;
            self.resolve_expert_eval_mode(grp, hidden.len(), out_dim)?;
        }

        let active_keys: Vec<(usize, usize)> =
            selected.iter().map(|rt| (rt.layer, rt.expert_id)).collect();
        let mut evicted_experts = Vec::new();
        let mut newly_admitted = Vec::new();
        for rt in &selected {
            let was_res = self.is_expert_resident(rt.layer, rt.expert_id);
            match self.admit_expert(rt.layer, rt.expert_id, &active_keys) {
                Ok(mut ev) => {
                    if !was_res {
                        newly_admitted.push((rt.layer, rt.expert_id));
                    }
                    evicted_experts.append(&mut ev);
                }
                Err(e) => {
                    for (al, ae) in newly_admitted {
                        let _ = self.evict_expert(al, ae);
                    }
                    return Err(e);
                }
            }
        }

        // Evaluate mapped slices for each selected expert & accumulate weighted output.
        let mut out = vec![0.0_f32; out_dim];
        let mut lora_deltas_applied = 0usize;

        for rt in &selected {
            let grp = &self.expert_catalog[&(rt.layer, rt.expert_id)];
            let mut expert_vec = match self.eval_expert_group(grp, hidden, out_dim) {
                Ok(v) => v,
                Err(e) => {
                    for (al, ae) in newly_admitted {
                        let _ = self.evict_expert(al, ae);
                    }
                    return Err(e);
                }
            };

            if let Some(ov) = overlay {
                match ov.apply_matching_deltas(
                    rt.layer,
                    Some(rt.expert_id),
                    hidden,
                    &mut expert_vec,
                ) {
                    Ok(cnt) => lora_deltas_applied += cnt,
                    Err(e) => {
                        for (al, ae) in newly_admitted {
                            let _ = self.evict_expert(al, ae);
                        }
                        return Err(e);
                    }
                }
            }

            for (dst, &src) in out.iter_mut().zip(expert_vec.iter()) {
                *dst += rt.weight * src;
            }
        }

        // Trajectory-predictive frustum prefetch for next layer bounded by remaining RAM ceiling
        let mut prefetched_next_experts = Vec::new();
        let next_layer = layer + 1;
        if self.expert_catalog.keys().any(|&(l, _)| l == next_layer) {
            let h_pred: Vec<f32> = match &self.prev_hidden {
                Some(prev) if prev.len() == hidden.len() => hidden
                    .iter()
                    .zip(prev.iter())
                    .map(|(&cur, &p)| cur + 0.5 * (cur - p))
                    .collect(),
                _ => hidden.to_vec(),
            };
            let pref_k = top_k.min(self.profile.prefetch_top_k());
            if let Ok(next_routes) = self.route_top_k(next_layer, &h_pred, pref_k) {
                let budget = self.profile.max_expert_bytes();
                let mut proj_bytes = self.resident_expert_bytes;
                for nrt in next_routes {
                    if let Some(grp) = self.expert_catalog.get(&(nrt.layer, nrt.expert_id)) {
                        let already = self.resident_set.contains(&(nrt.layer, nrt.expert_id));
                        let next_proj = if already {
                            Some(proj_bytes)
                        } else {
                            proj_bytes
                                .checked_add(grp.total_bytes)
                                .filter(|&v| v <= budget)
                        };
                        if let Some(np) = next_proj {
                            for sl in &grp.slices {
                                self.model
                                    .mmap
                                    .advise_willneed(sl.abs_offset, sl.byte_size)?;
                            }
                            proj_bytes = np;
                            prefetched_next_experts.push((nrt.layer, nrt.expert_id));
                        }
                    }
                }
            }
        }
        self.prev_hidden = Some(hidden.to_vec());

        Ok(MoeStepOutcome {
            layer,
            output: out,
            selected,
            prefetched_next_experts,
            evicted_experts,
            lora_deltas_applied,
            telemetry: self.telemetry(),
        })
    }
}

pub fn deterministic_fallback_router(
    avail: &[usize],
    layer: usize,
    hidden: &[f32],
) -> Vec<(usize, f32)> {
    avail
        .iter()
        .map(|&eid| {
            let phase = (layer * 31 + eid * 17) % hidden.len();
            let val = hidden[phase] - 0.1 * ((eid % 5) as f32);
            (eid, val)
        })
        .collect()
}

pub fn compute_top_k_routes(
    mut scored: Vec<(usize, f32)>,
    layer: usize,
    top_k: usize,
) -> Vec<ExpertRoute> {
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let k = top_k.min(scored.len());
    let top = &scored[..k];

    let max_s = top.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = top.iter().map(|x| (x.1 - max_s).exp()).collect();
    let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);

    top.iter()
        .zip(exps.iter())
        .map(|(&(eid, sc), &ew)| ExpertRoute {
            layer,
            expert_id: eid,
            score: sc,
            weight: ew / sum_e,
        })
        .collect()
}
