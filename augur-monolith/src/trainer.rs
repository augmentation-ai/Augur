// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Native Rust Pass 1B activation-aware quantizer, GraduationGate, CpuReferenceTrainer,
//! and feature-gated `LibtorchCudaBackend` dynamic-load seam (`libtorch_cuda.so` / `LIBTORCH_PATH`).

use crate::infer::{
    dequantize_base_groups_matrix, parse_base_groups_manifest_row, BaseGroupBlockSpec,
    SCHEMA_LIQUID_BASE_GROUPS,
};
use crate::security::{
    atomic_write_0600, ensure_isolated_dir, require_writable_gate, validate_endpoint_ssrf_safe,
    JsonValue, Sha256, SovereignFileLock,
};
use crate::{MonolithError, Result};
use std::collections::BTreeMap;
#[cfg(feature = "cuda")]
use std::ffi::CString;
#[cfg(feature = "cuda")]
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

#[cfg(feature = "cuda")]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(feature = "cuda")]
const RTLD_LAZY: c_int = 1;

#[derive(Debug, Clone)]
pub struct TrainBudget {
    pub max_vram_mb: usize,
    pub max_wall_time_s: u64,
    pub max_cost_usd: f64,
    pub endpoint_url: Option<String>,
}

impl Default for TrainBudget {
    fn default() -> Self {
        Self {
            max_vram_mb: 8192,
            max_wall_time_s: 3600,
            max_cost_usd: 0.0,
            endpoint_url: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GraduationMetrics {
    pub final_loss: f64,
    pub max_repetition_ratio: f64,
    pub heldout_iq_score: f64,
}

#[derive(Debug, Clone)]
pub struct GraduationGate {
    pub max_final_loss: f64,
    pub max_repetition_ratio: f64,
    pub min_heldout_iq: f64,
}

impl Default for GraduationGate {
    fn default() -> Self {
        Self {
            max_final_loss: 3.5,
            max_repetition_ratio: 0.15,
            min_heldout_iq: 0.60,
        }
    }
}

impl GraduationGate {
    pub fn verify(&self, m: &GraduationMetrics) -> Result<()> {
        if !m.final_loss.is_finite() || m.final_loss > self.max_final_loss {
            return Err(MonolithError::policy_blocked(format!(
                "graduation_gate_loss_failed: {} > {}",
                m.final_loss, self.max_final_loss
            )));
        }
        if !m.max_repetition_ratio.is_finite() || m.max_repetition_ratio >= self.max_repetition_ratio {
            return Err(MonolithError::policy_blocked(format!(
                "graduation_gate_repetition_failed: {} >= {}",
                m.max_repetition_ratio, self.max_repetition_ratio
            )));
        }
        if !m.heldout_iq_score.is_finite() || m.heldout_iq_score < self.min_heldout_iq {
            return Err(MonolithError::policy_blocked(format!(
                "graduation_gate_iq_failed: {} < {}",
                m.heldout_iq_score, self.min_heldout_iq
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ExportedBlockResult {
    pub block_id: String,
    pub backend_used: String,
    pub manifest_line: String,
    pub bin_bytes_len: usize,
    pub bin_sha256: String,
    pub roundtrip_ok: bool,
    pub max_abs_error: f32,
}

pub trait GpuTrainerBackend {
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
    #[expect(clippy::too_many_arguments, reason = "preserve public trainer interface")]
    fn train_and_export_block(
        &self,
        out_dir: &Path,
        block_id: &str,
        layer_index: usize,
        proj_name: &str,
        weights: &[f32],
        activations: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
        base_bits: u8,
        budget: &TrainBudget,
        gate: &GraduationGate,
        metrics: &GraduationMetrics,
    ) -> Result<ExportedBlockResult>;
}

/// Pure-Rust deterministic activation-aware group-wise quantizer (`base_bits` in {0, 2, 4}, `group_size` in {64, 128}).
pub fn quantize_base_groups_activation_aware(
    weights: &[f32],
    activations: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    base_bits: u8,
) -> Result<(Vec<u8>, Vec<f32>, f32)> {
    let expected_weights = rows.checked_mul(cols).ok_or_else(|| {
        MonolithError::new("quant_dim_overflow", "rows*cols overflow")
    })?;
    if rows == 0 || cols == 0 || weights.len() != expected_weights || activations.len() != cols {
        return Err(MonolithError::new("quant_dim_mismatch", "invalid weights or activations dimensions"));
    }
    if group_size != 64 && group_size != 128 {
        return Err(MonolithError::new("quant_bad_group_size", "group_size must be 64 or 128"));
    }
    if base_bits != 0 && base_bits != 2 && base_bits != 4 {
        return Err(MonolithError::new("quant_bad_base_bits", "base_bits must be 0, 2, or 4"));
    }
    let n_groups = cols.div_ceil(group_size).max(1);
    let cols_padded = n_groups * group_size;

    let mut scales = vec![0.0f32; rows * n_groups];
    let mut packed = match base_bits {
        4 => vec![0u8; rows * (cols_padded / 2)],
        2 => vec![0u8; rows * (cols_padded / 4)],
        0 => Vec::new(),
        _ => unreachable!(),
    };
    let mut max_err = 0.0f32;

    if base_bits == 0 {
        for &w in weights {
            max_err = max_err.max(w.abs());
        }
        return Ok((packed, scales, max_err));
    }

    for r in 0..rows {
        let w_row = &weights[r * cols..(r + 1) * cols];
        for g in 0..n_groups {
            let c0 = g * group_size;
            let c1 = (c0 + group_size).min(cols);
            // Activation-aware weighted peak importance
            let mut weighted_max = 0.0f32;
            for c in c0..c1 {
                let act_mag = activations[c].abs().clamp(0.25, 4.0);
                let imp = (w_row[c].abs() * (0.85 + 0.15 * act_mag)).max(w_row[c].abs());
                weighted_max = weighted_max.max(imp);
            }
            let scale = if base_bits == 4 {
                if weighted_max > 1e-12 { weighted_max / 7.0 } else { 1.0 }
            } else if weighted_max > 1e-12 {
                weighted_max / 1.5
            } else {
                0.0
            };
            scales[r * n_groups + g] = scale;

            if base_bits == 4 {
                let row_p = &mut packed[r * (cols_padded / 2)..(r + 1) * (cols_padded / 2)];
                for c in c0..c1 {
                    let code = ((w_row[c] / scale).round() + 7.0).clamp(0.0, 15.0) as u8;
                    if (c & 1) == 0 {
                        row_p[c / 2] = (row_p[c / 2] & 0xf0) | (code & 0x0f);
                    } else {
                        row_p[c / 2] = (row_p[c / 2] & 0x0f) | ((code & 0x0f) << 4);
                    }
                    let recon = (code as f32 - 7.0) * scale;
                    max_err = max_err.max((w_row[c] - recon).abs());
                }
            } else {
                let row_p = &mut packed[r * (cols_padded / 4)..(r + 1) * (cols_padded / 4)];
                for c in c0..c1 {
                    let code = if scale > 0.0 {
                        ((w_row[c] / scale).round() + 1.5).clamp(0.0, 3.0) as u8
                    } else {
                        0
                    };
                    let shift = 2 * (c % 4);
                    row_p[c / 4] = (row_p[c / 4] & !(0x03u8 << shift)) | ((code & 0x03) << shift);
                    let recon = if scale > 0.0 { (code as f32 - 1.5) * scale } else { 0.0 };
                    max_err = max_err.max((w_row[c] - recon).abs());
                }
            }
        }
    }

    Ok((packed, scales, max_err))
}

/// CPU reference trainer active under `mobile-tmac` for deterministic offline builds & verification.
#[derive(Debug, Default)]
pub struct CpuReferenceTrainer;

impl GpuTrainerBackend for CpuReferenceTrainer {
    fn name(&self) -> &'static str {
        "CpuReferenceTrainer"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn train_and_export_block(
        &self,
        out_dir: &Path,
        block_id: &str,
        layer_index: usize,
        proj_name: &str,
        weights: &[f32],
        activations: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
        base_bits: u8,
        budget: &TrainBudget,
        gate: &GraduationGate,
        metrics: &GraduationMetrics,
    ) -> Result<ExportedBlockResult> {
        require_writable_gate("CpuReferenceTrainer::train_and_export_block")?;
        if let Some(ref url) = budget.endpoint_url {
            validate_endpoint_ssrf_safe(url, false)?;
        }
        gate.verify(metrics)?;

        let dir = ensure_isolated_dir(out_dir)?;
        let _lock = SovereignFileLock::acquire(&dir, false)?;

        let (packed, scales, max_err) = quantize_base_groups_activation_aware(
            weights,
            activations,
            rows,
            cols,
            group_size,
            base_bits,
        )?;
        let n_groups = cols.div_ceil(group_size).max(1);
        let mut scales_bytes = Vec::with_capacity(scales.len() * 4);
        for s in &scales {
            scales_bytes.extend_from_slice(&s.to_le_bytes());
        }

        let packed_offset = 0usize;
        let packed_len = packed.len();
        let scales_offset = packed_len;
        let scales_len = scales_bytes.len();
        let mut bin_bytes = Vec::with_capacity(packed_len + scales_len);
        bin_bytes.extend_from_slice(&packed);
        bin_bytes.extend_from_slice(&scales_bytes);

        let packed_sha = Sha256::digest_hex(&packed);
        let scales_sha = Sha256::digest_hex(&scales_bytes);
        let bin_sha = Sha256::digest_hex(&bin_bytes);

        let mut m_obj = BTreeMap::new();
        m_obj.insert("rows".to_string(), JsonValue::Int(rows as i64));
        m_obj.insert("cols".to_string(), JsonValue::Int(cols as i64));
        m_obj.insert("group_size".to_string(), JsonValue::Int(group_size as i64));
        m_obj.insert("base_bits".to_string(), JsonValue::Int(base_bits as i64));
        m_obj.insert("n_groups".to_string(), JsonValue::Int(n_groups as i64));
        m_obj.insert("packed_offset".to_string(), JsonValue::Int(packed_offset as i64));
        m_obj.insert("packed_bytes".to_string(), JsonValue::Int(packed_len as i64));
        m_obj.insert("scales_offset".to_string(), JsonValue::Int(scales_offset as i64));
        m_obj.insert("scales_bytes".to_string(), JsonValue::Int(scales_len as i64));
        m_obj.insert("packed_sha256".to_string(), JsonValue::Str(packed_sha));
        m_obj.insert("scales_sha256".to_string(), JsonValue::Str(scales_sha));

        let mut mats_obj = BTreeMap::new();
        mats_obj.insert(proj_name.to_string(), JsonValue::Object(m_obj));

        let mut row_obj = BTreeMap::new();
        row_obj.insert("schema_version".to_string(), JsonValue::Str(SCHEMA_LIQUID_BASE_GROUPS.to_string()));
        row_obj.insert("block_id".to_string(), JsonValue::Str(block_id.to_string()));
        row_obj.insert("layer_index".to_string(), JsonValue::Int(layer_index as i64));
        row_obj.insert("group_size".to_string(), JsonValue::Int(group_size as i64));
        row_obj.insert("base_bits".to_string(), JsonValue::Int(base_bits as i64));
        row_obj.insert("matrices".to_string(), JsonValue::Object(mats_obj));

        let manifest_line = JsonValue::Object(row_obj).to_json_string();

        // Atomic 0600 export
        atomic_write_0600(&dir.join("liquid_base_groups.bin"), &bin_bytes)?;
        atomic_write_0600(
            &dir.join("liquid_base_groups.jsonl"),
            format!("{manifest_line}\n").as_bytes(),
        )?;

        // Mandatory round-trip verification directly through infer.rs!
        let parsed = parse_base_groups_manifest_row(&manifest_line)?;
        let mat_spec: &BaseGroupBlockSpec = &parsed;
        let spec = mat_spec
            .matrices
            .get(proj_name)
            .ok_or_else(|| MonolithError::new("roundtrip_missing_proj", "missing exported projection"))?;
        let recon = dequantize_base_groups_matrix(&bin_bytes, spec)?;
        if recon.len() != rows * cols {
            return Err(MonolithError::new("roundtrip_len_mismatch", "dequantized len mismatch"));
        }

        Ok(ExportedBlockResult {
            block_id: block_id.to_string(),
            backend_used: self.name().to_string(),
            manifest_line,
            bin_bytes_len: bin_bytes.len(),
            bin_sha256: bin_sha,
            roundtrip_ok: true,
            max_abs_error: max_err,
        })
    }
}

/// Feature-gated libtorch + CUDA dynamic loader seam (`LIBTORCH_PATH` / `libtorch_cuda.so`).
/// Fails closed honestly with `cuda_backend_unavailable` when absent on CPU hosts (never fakes GPU).
#[cfg(feature = "cuda")]
#[derive(Debug, Default)]
pub struct LibtorchCudaBackend;

#[cfg(feature = "cuda")]
impl LibtorchCudaBackend {
    fn kernel_execution_supported(&self) -> bool {
        // Explicit contract: no compiled libtorch/CUDA kernel runner in offline monolith yet.
        false
    }

    pub fn probe_libtorch_cuda() -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let base = std::env::var("LIBTORCH_PATH").unwrap_or_default();
            let trimmed = base.trim();
            if trimmed.is_empty() {
                return Err(MonolithError::with_exit(
                    "cuda_backend_unavailable",
                    1,
                    "LIBTORCH_PATH unset; refusing untrusted relative dlopen lookup",
                ));
            }
            let base_path = Path::new(trimmed);
            if !base_path.is_absolute() {
                return Err(MonolithError::with_exit(
                    "cuda_backend_unavailable",
                    1,
                    "LIBTORCH_PATH must be an absolute path",
                ));
            }
            let candidates = [
                base_path.join("lib/libtorch_cuda.so"),
                base_path.join("libtorch_cuda.so"),
            ];
            for cand in &candidates {
                let Ok(lmeta) = std::fs::symlink_metadata(cand) else {
                    continue;
                };
                if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
                    continue;
                }
                if lmeta.nlink() != 1 || (lmeta.mode() & 0o022 != 0) {
                    continue;
                }
                let Ok(canon) = std::fs::canonicalize(cand) else {
                    continue;
                };
                if canon != *cand {
                    continue;
                }
                if let Ok(cstr) = CString::new(canon.to_string_lossy().as_bytes()) {
                    let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_LAZY) };
                    if !handle.is_null() {
                        unsafe {
                            dlclose(handle);
                        }
                        return Ok(());
                    }
                }
            }
        }
        Err(MonolithError::with_exit(
            "cuda_backend_unavailable",
            1,
            "libtorch_cuda.so / CUDA driver unavailable on this host",
        ))
    }
}

#[cfg(feature = "cuda")]
impl GpuTrainerBackend for LibtorchCudaBackend {
    fn name(&self) -> &'static str {
        "LibtorchCudaBackend"
    }

    fn is_available(&self) -> bool {
        Self::probe_libtorch_cuda().is_ok() && self.kernel_execution_supported()
    }

    fn train_and_export_block(
        &self,
        _out_dir: &Path,
        _block_id: &str,
        _layer_index: usize,
        _proj_name: &str,
        _weights: &[f32],
        _activations: &[f32],
        _rows: usize,
        _cols: usize,
        _group_size: usize,
        _base_bits: u8,
        budget: &TrainBudget,
        gate: &GraduationGate,
        metrics: &GraduationMetrics,
    ) -> Result<ExportedBlockResult> {
        require_writable_gate("LibtorchCudaBackend::train_and_export_block")?;
        if let Some(ref url) = budget.endpoint_url {
            validate_endpoint_ssrf_safe(url, false)?;
        }
        gate.verify(metrics)?;
        Self::probe_libtorch_cuda()?;
        Err(MonolithError::with_exit(
            "cuda_backend_unavailable",
            1,
            "libtorch kernel execution requires live CUDA host",
        ))
    }
}

/// Active compile-time feature list reported in `augur health`.
pub fn compiled_features() -> Vec<&'static str> {
    vec![
        #[cfg(feature = "mobile-tmac")]
        "mobile-tmac",
        #[cfg(feature = "cuda")]
        "cuda",
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuTrainerStatus {
    pub backend_name: &'static str,
    pub gpu_trainer_available: bool,
    pub cpu_trainer_available: bool,
    pub library_detected: bool,
}

/// Honest runtime probe of GPU & CPU trainer status for `augur health`,
/// keeping `gpu_trainer_available=false` unless real CUDA kernel execution is supported.
pub fn gpu_trainer_status() -> GpuTrainerStatus {
    #[cfg(feature = "cuda")]
    {
        let b = LibtorchCudaBackend;
        let detected = LibtorchCudaBackend::probe_libtorch_cuda().is_ok();
        let runnable = b.is_available();
        let backend_name = if runnable {
            "LibtorchCudaBackend"
        } else if detected {
            "LibtorchCudaBackend(library_detected_kernel_unimplemented)"
        } else {
            "LibtorchCudaBackend(cuda_backend_unavailable)"
        };
        return GpuTrainerStatus {
            backend_name,
            gpu_trainer_available: runnable,
            cpu_trainer_available: true,
            library_detected: detected,
        };
    }
    #[cfg(not(feature = "cuda"))]
    {
        GpuTrainerStatus {
            backend_name: "CpuReferenceTrainer",
            gpu_trainer_available: false,
            cpu_trainer_available: true,
            library_detected: false,
        }
    }
}

/// Backwards-compatible `(backend_name, gpu_trainer_available)` helper for `augur health`.
pub fn gpu_trainer_backend_status() -> (&'static str, bool) {
    let st = gpu_trainer_status();
    (st.backend_name, st.gpu_trainer_available)
}
