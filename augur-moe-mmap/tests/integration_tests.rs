// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_moe_mmap::frustum::{ExpertRoute, MoeExpertFrustumStreamer};
use augur_moe_mmap::gguf::{eval_tensor_matvec, GgmlType, GgufModelFile, TensorRole, GGUF_MAGIC};
use augur_moe_mmap::lora_kv::{
    save_kv_snapshot, KvSnapshotMmap, LoraDeltaAdapter, LoraOverlaySet,
};
use augur_moe_mmap::posix_mmap::{
    is_readonly_gated, open_verified_readonly, system_page_size, validate_page_size, SC_PAGE_SIZE,
};
use augur_moe_mmap::multi_moe::{
    HotExpertRegistry, HybridRouteOutcome, MoeModelFamily, PeerDeviceEndpoint, PeerNodeKind,
    PinnedRouterGate, RemoteExpertRequest, RemoteExpertResponse, RemoteLayerRequest,
    RemoteLayerResponse, RemoteMeshExpertClient, RemoteRoutingPolicy, SignedMoeBankManifest,
};
use std::collections::BTreeMap;
use augur_moe_mmap::{sha256_bytes, sha256_hex, DeviceRamProfile, ErrorKind, MoeMmapError};
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct EnvGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, val: Option<&str>) -> Self {
        let prev = std::env::var(key).ok();
        match val {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        let p = base.join(format!("augur_moe_mmap_{prefix}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&p).expect("create temp dir");
        Self { path: p }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Synthetic GGUF v3 binary builder for offline verification
// ---------------------------------------------------------------------------
struct SyntheticTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
    explicit_rel_offset: Option<u64>,
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_gguf_bytes(
    version: u32,
    alignment: u64,
    metadata: Vec<(&str, u32, Vec<u8>)>,
    tensors: Vec<SyntheticTensor>,
) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(GGUF_MAGIC);
    hdr.extend_from_slice(&version.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (k, tid, val_bytes) in metadata {
        push_gguf_str(&mut hdr, k);
        hdr.extend_from_slice(&tid.to_le_bytes());
        hdr.extend_from_slice(&val_bytes);
    }

    let mut cur_rel: u64 = 0;
    let align = alignment.max(1);
    let mut tensor_blobs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut max_end: u64 = 0;

    for t in tensors {
        push_gguf_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
        let rel = match t.explicit_rel_offset {
            Some(r) => r,
            None => {
                let rem = cur_rel % align;
                if rem == 0 {
                    cur_rel
                } else {
                    cur_rel + (align - rem)
                }
            }
        };
        hdr.extend_from_slice(&rel.to_le_bytes());
        let end = rel + t.data.len() as u64;
        if end > max_end {
            max_end = end;
        }
        if t.explicit_rel_offset.is_none() {
            cur_rel = end;
        }
        tensor_blobs.push((rel, t.data));
    }

    let hdr_len = hdr.len() as u64;
    let pad = if hdr_len.is_multiple_of(align) {
        0
    } else {
        align - (hdr_len % align)
    };
    let data_start = hdr_len + pad;
    let mut full = vec![0u8; (data_start + max_end) as usize];
    full[..hdr.len()].copy_from_slice(&hdr);
    for (rel, bytes) in tensor_blobs {
        let off = (data_start + rel) as usize;
        full[off..off + bytes.len()].copy_from_slice(&bytes);
    }
    full
}

fn u32_meta(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn str_meta(s: &str) -> Vec<u8> {
    let mut b = Vec::new();
    push_gguf_str(&mut b, s);
    b
}

fn f32_tensor_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn q4_0_block_bytes(d_f16_bits: u16, nibble_byte: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&d_f16_bits.to_le_bytes());
    out.extend_from_slice(&[nibble_byte; 16]);
    out
}

fn q4_k_block_bytes(d_f16_bits: u16, dmin_f16_bits: u16, scales: [u8; 12], qs: [u8; 128]) -> Vec<u8> {
    let mut out = Vec::with_capacity(144);
    out.extend_from_slice(&d_f16_bits.to_le_bytes());
    out.extend_from_slice(&dmin_f16_bits.to_le_bytes());
    out.extend_from_slice(&scales);
    out.extend_from_slice(&qs);
    out
}

fn write_file_bytes(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, data).expect("write test file");
    p
}

fn make_moe_gguf_model_arch(
    dir: &Path,
    filename: &str,
    arch_name: &str,
    n_layers: usize,
    n_experts: usize,
    hidden_dim: usize,
    expert_extra_bytes: usize,
) -> PathBuf {
    let mut tensors = Vec::new();
    // Pinned spine embedding tensor
    let emb_vals = vec![0.25_f32; hidden_dim * 4];
    tensors.push(SyntheticTensor {
        name: "token_embd.weight".to_string(),
        dims: vec![hidden_dim as u64, 4],
        ggml_type: GgmlType::F32,
        data: f32_tensor_bytes(&emb_vals),
        explicit_rel_offset: None,
    });

    for l in 0..n_layers {
        // Pinned attention & router gate
        let mut gate_vals = vec![0.0_f32; n_experts * hidden_dim];
        for e in 0..n_experts {
            for c in 0..hidden_dim {
                gate_vals[e * hidden_dim + c] = if c == (e % hidden_dim) { 1.5 } else { 0.05 };
            }
        }
        tensors.push(SyntheticTensor {
            name: format!("blk.{l}.attn_q.weight"),
            dims: vec![hidden_dim as u64, hidden_dim as u64],
            ggml_type: GgmlType::F32,
            data: f32_tensor_bytes(&vec![0.1_f32; hidden_dim * hidden_dim]),
            explicit_rel_offset: None,
        });
        tensors.push(SyntheticTensor {
            name: format!("blk.{l}.ffn_gate_inp.weight"),
            dims: vec![hidden_dim as u64, n_experts as u64],
            ggml_type: GgmlType::F32,
            data: f32_tensor_bytes(&gate_vals),
            explicit_rel_offset: None,
        });

        for e in 0..n_experts {
            let mut down_vals = vec![0.0_f32; hidden_dim * hidden_dim];
            for r in 0..hidden_dim {
                for c in 0..hidden_dim {
                    down_vals[r * hidden_dim + c] =
                        if r == c { 1.0 + (e as f32) * 0.1 + (l as f32) * 0.01 } else { 0.0 };
                }
            }
            tensors.push(SyntheticTensor {
                name: format!("blk.{l}.ffn_down.{e}.weight"),
                dims: vec![hidden_dim as u64, hidden_dim as u64],
                ggml_type: GgmlType::F32,
                data: f32_tensor_bytes(&down_vals),
                explicit_rel_offset: None,
            });
            if expert_extra_bytes > 0 {
                let extra_f32 = expert_extra_bytes.div_ceil(4);
                tensors.push(SyntheticTensor {
                    name: format!("blk.{l}.ffn_up.{e}.weight"),
                    dims: vec![extra_f32 as u64],
                    ggml_type: GgmlType::F32,
                    data: vec![0x2a; extra_f32 * 4],
                    explicit_rel_offset: None,
                });
            }
        }
    }

    let k_blk = format!("{arch_name}.block_count");
    let k_emb = format!("{arch_name}.embedding_length");
    let k_exp = format!("{arch_name}.expert_count");
    let k_used = format!("{arch_name}.expert_used_count");
    let bytes = build_gguf_bytes(
        3,
        64,
        vec![
            ("general.architecture", 8, str_meta(arch_name)),
            ("general.alignment", 4, u32_meta(64)),
            (k_blk.as_str(), 4, u32_meta(n_layers as u32)),
            (k_emb.as_str(), 4, u32_meta(hidden_dim as u32)),
            (k_exp.as_str(), 4, u32_meta(n_experts as u32)),
            (k_used.as_str(), 4, u32_meta(2)),
        ],
        tensors,
    );
    write_file_bytes(dir, filename, &bytes)
}

fn make_moe_gguf_model(
    dir: &Path,
    filename: &str,
    n_layers: usize,
    n_experts: usize,
    hidden_dim: usize,
    expert_extra_bytes: usize,
) -> PathBuf {
    make_moe_gguf_model_arch(
        dir,
        filename,
        "gemma4",
        n_layers,
        n_experts,
        hidden_dim,
        expert_extra_bytes,
    )
}

#[test]
fn t01_gguf_parser_validates_q4_quant_and_rejects_corruption() {
    let tmp = TempDir::new("gguf");
    let model_path = make_moe_gguf_model(&tmp.path, "gemma4-mini.gguf", 2, 4, 8, 256);
    let parsed = GgufModelFile::open(&model_path).expect("valid gguf parses");
    assert_eq!(parsed.version, 3);
    assert_eq!(parsed.arch.architecture, "gemma4");
    assert_eq!(parsed.arch.block_count, 2);
    assert_eq!(parsed.arch.expert_count, 4);

    let spine = parsed.tensor_by_name("token_embd.weight").expect("spine present");
    assert_eq!(spine.role, TensorRole::PinnedSpine);
    let exp = parsed.tensor_by_name("blk.1.ffn_down.2.weight").expect("expert present");
    assert_eq!(exp.role, TensorRole::RoutedExpert { layer: 1, expert_id: 2 });

    // Q4_0 and Q4_K matvec kernel verification
    let q4_0_bytes = q4_0_block_bytes(0x3c00, 0x99); // d=1.0, nibbles=9 -> q-8=+1.0
    let q4_0_res = eval_tensor_matvec(GgmlType::Q4_0, &q4_0_bytes, 1, 32, &[1.0_f32; 32])
        .expect("q4_0 matvec");
    assert!((q4_0_res[0] - 32.0).abs() < 1e-4, "got {}", q4_0_res[0]);

    let scales = [1u8; 12];
    let qs = [0x11u8; 128]; // nibbles=1
    let q4_k_bytes = q4_k_block_bytes(0x3c00, 0x0000, scales, qs);
    let q4_k_res = eval_tensor_matvec(GgmlType::Q4K, &q4_k_bytes, 1, 256, &[1.0_f32; 256])
        .expect("q4_k matvec");
    assert!((q4_k_res[0] - 256.0).abs() < 1e-3, "got {}", q4_k_res[0]);

    // P1-2 regression: non-uniform 6-bit scales[12] with d=0.5, dmin=1.0, j=0..7, non-uniform input
    let nonunif_scales: [u8; 12] = [0x82, 0x45, 0xc3, 0x87, 0x41, 0x82, 0xc4, 0x43, 0x35, 0x72, 0x54, 0x61];
    let mut nonunif_qs = [0u8; 128];
    for (idx, b) in nonunif_qs.iter_mut().enumerate() {
        *b = (((idx * 3 + 2) & 0x0f) as u8) | ((((idx * 5 + 1) & 0x0f) as u8) << 4);
    }
    let nonunif_in: Vec<f32> = (0..256).map(|i| 0.5 + (i as f32) * 0.01 - ((i % 7) as f32) * 0.1).collect();
    let q4k_nu_bytes = q4_k_block_bytes(0x3800, 0x3c00, nonunif_scales, nonunif_qs); // d=0.5, dmin=1.0
    let q4k_nu_res = eval_tensor_matvec(GgmlType::Q4K, &q4k_nu_bytes, 1, 256, &nonunif_in).unwrap();
    let mut expected_nu = 0.0_f32;
    for sb in 0..4 {
        let j0 = sb * 2;
        let j1 = sb * 2 + 1;
        let sc0 = if j0 < 4 { nonunif_scales[j0] & 63 } else { (nonunif_scales[j0 + 4] & 0x0f) | ((nonunif_scales[j0 - 4] >> 6) << 4) };
        let mn0 = if j0 < 4 { nonunif_scales[j0 + 4] & 63 } else { (nonunif_scales[j0 + 4] >> 4) | ((nonunif_scales[j0] >> 6) << 4) };
        let sc1 = if j1 < 4 { nonunif_scales[j1] & 63 } else { (nonunif_scales[j1 + 4] & 0x0f) | ((nonunif_scales[j1 - 4] >> 6) << 4) };
        let mn1 = if j1 < 4 { nonunif_scales[j1 + 4] & 63 } else { (nonunif_scales[j1 + 4] >> 4) | ((nonunif_scales[j1] >> 6) << 4) };
        for l in 0..32 {
            let qb = nonunif_qs[sb * 32 + l];
            let w0 = (sc0 as f32) * 0.5 * ((qb & 0x0f) as f32) - (mn0 as f32) * 1.0;
            let w1 = (sc1 as f32) * 0.5 * (((qb >> 4) & 0x0f) as f32) - (mn1 as f32) * 1.0;
            expected_nu += w0 * nonunif_in[sb * 64 + l] + w1 * nonunif_in[sb * 64 + 32 + l];
        }
    }
    assert!(
        (q4k_nu_res[0] - expected_nu).abs() < 1e-3,
        "Q4_K mismatch: got {}, expected {}",
        q4k_nu_res[0],
        expected_nu
    );

    // Reject corrupt magic
    let mut bad_magic = fs::read(&model_path).unwrap();
    bad_magic[0] = b'X';
    let p_bad_magic = write_file_bytes(&tmp.path, "bad_magic.gguf", &bad_magic);
    assert_eq!(GgufModelFile::open(&p_bad_magic).err().unwrap().code, "invalid_gguf_magic");

    // Reject wrong version
    let mut bad_ver = fs::read(&model_path).unwrap();
    bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
    let p_bad_ver = write_file_bytes(&tmp.path, "bad_ver.gguf", &bad_ver);
    assert_eq!(GgufModelFile::open(&p_bad_ver).err().unwrap().code, "unsupported_gguf_version");

    // Reject overlapping tensor offsets
    let overlap_bytes = build_gguf_bytes(
        3,
        64,
        vec![("general.alignment", 4, u32_meta(64))],
        vec![
            SyntheticTensor {
                name: "blk.0.ffn_down.0.weight".to_string(),
                dims: vec![32],
                ggml_type: GgmlType::F32,
                data: vec![0u8; 128],
                explicit_rel_offset: Some(0),
            },
            SyntheticTensor {
                name: "blk.0.ffn_down.1.weight".to_string(),
                dims: vec![16],
                ggml_type: GgmlType::F32,
                data: vec![0u8; 64],
                explicit_rel_offset: Some(64), // overlaps [0..128)
            },
        ],
    );
    let p_overlap = write_file_bytes(&tmp.path, "overlap.gguf", &overlap_bytes);
    assert_eq!(GgufModelFile::open(&p_overlap).err().unwrap().code, "overlapping_tensor_spans");

    // Reject unaligned tensor offset
    let unaligned_bytes = build_gguf_bytes(
        3,
        64,
        vec![("general.alignment", 4, u32_meta(64))],
        vec![SyntheticTensor {
            name: "blk.0.ffn_down.0.weight".to_string(),
            dims: vec![16],
            ggml_type: GgmlType::F32,
            data: vec![0u8; 64],
            explicit_rel_offset: Some(32),
        }],
    );
    let p_unaligned = write_file_bytes(&tmp.path, "unaligned.gguf", &unaligned_bytes);
    assert_eq!(GgufModelFile::open(&p_unaligned).err().unwrap().code, "unaligned_tensor_offset");

    // Reject out-of-bounds truncated EOF
    let mut trunc = fs::read(&model_path).unwrap();
    trunc.truncate(trunc.len() - 16);
    let p_trunc = write_file_bytes(&tmp.path, "trunc.gguf", &trunc);
    assert_eq!(GgufModelFile::open(&p_trunc).err().unwrap().code, "tensor_out_of_bounds");
}

#[test]
fn t02_packed_moe_tensor_support_and_budget_profiles() {
    assert_eq!(DeviceRamProfile::MidRangeMobile.name(), "midrange_8gb");
    assert_eq!(DeviceRamProfile::MidRangeMobile.max_expert_bytes(), 2_684_354_560);
    assert_eq!(DeviceRamProfile::HighMemoryMobile.max_expert_bytes(), 4_831_838_208);
    assert_eq!(DeviceRamProfile::Server8G.max_expert_bytes(), 8_589_934_592);
    assert!(validate_page_size(system_page_size() as i64) >= 4096);
    assert_eq!(validate_page_size(4096), 4096);
    assert_eq!(validate_page_size(16384), 16384);
    assert_eq!(validate_page_size(0), 4096);
    assert_eq!(validate_page_size(4095), 4096);
    assert_eq!(validate_page_size(6000), 4096);
    const { assert!(SC_PAGE_SIZE == 30 || SC_PAGE_SIZE == 39) };

    let tmp = TempDir::new("packed");
    // P1-1 + P2-3 + Finding 3 regression: fused Gemma 4 `ffn_gate_up_exps.weight` (32x16x2 -> inter=8) + non-square `ffn_down_exps.weight` (8x32x2) + `.scale`
    let mut scale_outputs = Vec::new();
    for factor in [1.0_f32, 2.5_f32] {
        let gu_data = f32_tensor_bytes(&vec![0.125_f32; 32 * 16 * 2]);
        let dn_data = f32_tensor_bytes(&vec![0.25_f32; 8 * 32 * 2]);
        let sc_data = f32_tensor_bytes(&[factor; 2]);
        let packed_bytes = build_gguf_bytes(
            3,
            64,
            vec![
                ("general.architecture", 8, str_meta("gemma4")),
                ("general.alignment", 4, u32_meta(64)),
                ("gemma4.block_count", 4, u32_meta(1)),
                ("gemma4.expert_count", 4, u32_meta(2)),
            ],
            vec![
                SyntheticTensor {
                    name: "blk.0.ffn_gate_up_exps.weight".to_string(),
                    dims: vec![32, 16, 2],
                    ggml_type: GgmlType::F32,
                    data: gu_data,
                    explicit_rel_offset: None,
                },
                SyntheticTensor {
                    name: "blk.0.ffn_down_exps.weight".to_string(),
                    dims: vec![8, 32, 2],
                    ggml_type: GgmlType::F32,
                    data: dn_data,
                    explicit_rel_offset: None,
                },
                SyntheticTensor {
                    name: "blk.0.ffn_down_exps.scale".to_string(),
                    dims: vec![2],
                    ggml_type: GgmlType::F32,
                    data: sc_data,
                    explicit_rel_offset: None,
                },
                SyntheticTensor {
                    name: "blk.1.ffn_gate_up.0.weight".to_string(),
                    dims: vec![32, 16],
                    ggml_type: GgmlType::F32,
                    data: vec![0u8; 32 * 16 * 4],
                    explicit_rel_offset: None,
                },
            ],
        );
        let p_packed = write_file_bytes(&tmp.path, &format!("packed_{factor}.gguf"), &packed_bytes);
        let model = GgufModelFile::open(&p_packed).unwrap();
        for i in 0..3 {
            assert_eq!(
                model.tensors[i].role,
                TensorRole::PackedExperts { layer: 0, expert_count: 2 },
                "tensor {} must be PackedExperts, not PinnedSpine",
                model.tensors[i].name
            );
        }
        assert_eq!(
            model.tensors[3].role,
            TensorRole::RoutedExpert { layer: 1, expert_id: 0 }
        );
        let mut streamer = MoeExpertFrustumStreamer::new(model, DeviceRamProfile::MidRangeMobile).unwrap();
        assert_eq!(streamer.pinned_spine_bytes, 0);
        let hidden32 = vec![1.0_f32; 32];
        let step_res = streamer.step_layer(0, &hidden32, 2, None).unwrap();
        assert!(step_res.output.iter().all(|&v| v.is_finite() && v > 1.0));
        scale_outputs.push(step_res.output[0]);
    }
    assert!(
        (scale_outputs[1] - scale_outputs[0] * 2.5).abs() < 1e-4,
        "non-unit ffn_down_exps.scale must scale output accurately: s1={} s2.5={}",
        scale_outputs[0],
        scale_outputs[1]
    );

    // Non-scalar unsupported scale tensor must fail closed before mutating cache
    let bad_sc_bytes = build_gguf_bytes(
        3,
        64,
        vec![
            ("general.architecture", 8, str_meta("gemma4")),
            ("general.alignment", 4, u32_meta(64)),
            ("gemma4.block_count", 4, u32_meta(1)),
            ("gemma4.expert_count", 4, u32_meta(2)),
        ],
        vec![
            SyntheticTensor {
                name: "blk.0.ffn_down_exps.weight".to_string(),
                dims: vec![32, 32, 2],
                ggml_type: GgmlType::F32,
                data: vec![0u8; 32 * 32 * 2 * 4],
                explicit_rel_offset: None,
            },
            SyntheticTensor {
                name: "blk.0.ffn_down_exps.scale".to_string(),
                dims: vec![4, 2],
                ggml_type: GgmlType::F32,
                data: vec![0u8; 4 * 2 * 4],
                explicit_rel_offset: None,
            },
        ],
    );
    let p_bad_sc = write_file_bytes(&tmp.path, "bad_scale.gguf", &bad_sc_bytes);
    let bad_sc_model = GgufModelFile::open(&p_bad_sc).unwrap();
    let mut bad_sc_streamer = MoeExpertFrustumStreamer::new(bad_sc_model, DeviceRamProfile::MidRangeMobile).unwrap();
    let sc_err = bad_sc_streamer.step_layer(0, &[1.0_f32; 32], 2, None).unwrap_err();
    assert_eq!(sc_err.code, "unsupported_scale_tensor");
    assert_eq!(bad_sc_streamer.resident_expert_bytes(), 0);
}

#[test]
fn t03_frustum_streamer_enforces_ram_ceiling_lru_eviction_and_prefetch() {
    let tmp = TempDir::new("frustum");
    // 2 layers * 4 experts, each expert ~ 256B matrix + 256B extra = 512B
    let model_path = make_moe_gguf_model(&tmp.path, "moe.gguf", 2, 4, 8, 256);
    let model = GgufModelFile::open(&model_path).unwrap();

    // Tight ceiling: fits only 2 experts at 512B each -> 1024B expert budget.
    let profile = DeviceRamProfile::Custom {
        max_expert_bytes: 1024,
        max_pinned_bytes: 64 * 1024,
        prefetch_top_k: 2,
    };
    let mut streamer = MoeExpertFrustumStreamer::new(model, profile).unwrap();
    assert!(streamer.pinned_spine_bytes > 0);
    assert!(streamer.pinned_spine.contains_key("blk.0.ffn_gate_inp.weight"));

    let base_wn = streamer.telemetry().madvise.willneed_calls;

    // Step layer 0 top_k=1 (512B): admits 1 expert + leaves 512B headroom for 1 bounded layer-1 prefetch
    let h0 = vec![2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let out0 = streamer.step_layer(0, &h0, 1, None).unwrap();
    assert_eq!(out0.selected.len(), 1);
    assert_eq!(out0.selected[0].layer, 0);
    assert_eq!(out0.prefetched_next_experts.len(), 1, "expected bounded layer 1 MADV_WILLNEED prefetch");
    assert!(out0.telemetry.madvise.willneed_calls - base_wn >= 4);
    assert_eq!(out0.telemetry.resident_expert_bytes, 512);

    // Step layer 1 top_k=2 -> must evict layer 0 expert via LRU + MADV_DONTNEED while protecting both active experts <= 1024B!
    let h1 = vec![0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0];
    let out1 = streamer.step_layer(1, &h1, 2, None).unwrap();
    assert_eq!(out1.evicted_experts.len(), 1, "must evict older layer-0 expert");
    assert!(out1.telemetry.evictions >= 1);
    assert!(out1.telemetry.madvise.dontneed_calls >= 2);
    assert!(out1.telemetry.resident_expert_bytes <= 1024);
    assert!(out1.prefetched_next_experts.is_empty());
    assert!(
        !streamer.is_expert_resident(0, out0.selected[0].expert_id),
        "LRU victim must be marked non-resident"
    );
    assert!(streamer.is_expert_resident(1, out1.selected[0].expert_id));

    // Step layer 1 again with same experts -> pure cache hit
    let out1_hit = streamer.step_layer(1, &h1, 2, None).unwrap();
    assert!(out1_hit.telemetry.cache_hits > out1.telemetry.cache_hits);

    // Verify single expert larger than ceiling is rejected fail-closed!
    let model_big = GgufModelFile::open(&model_path).unwrap();
    let too_tight = DeviceRamProfile::Custom {
        max_expert_bytes: 128,
        max_pinned_bytes: 64 * 1024,
        prefetch_top_k: 1,
    };
    let err = match MoeExpertFrustumStreamer::new(model_big, too_tight) {
        Err(e) => e,
        Ok(_) => panic!("expected constructor budget rejection"),
    };
    assert_eq!(err.kind, ErrorKind::MemoryBudget);
    assert_eq!(err.code, "single_expert_exceeds_budget");
}

#[test]
fn t04_lora_overlay_toggle_does_not_mutate_base_weights() {
    let tmp = TempDir::new("lora");
    let model_path = make_moe_gguf_model(&tmp.path, "moe_lora.gguf", 1, 2, 8, 0);
    let bytes_before = sha256_bytes(&fs::read(&model_path).unwrap());

    let model = GgufModelFile::open(&model_path).unwrap();
    let mut streamer = MoeExpertFrustumStreamer::new(model, DeviceRamProfile::HighMemoryMobile).unwrap();

    let h = vec![3.0, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
    let base_out = streamer.step_layer(0, &h, 2, None).unwrap();

    // Rank-4 additive LoRA targeting layer 0, expert 0
    let a_mat = vec![vec![0.5_f32; 4]; 8];
    let b_mat = vec![vec![0.25_f32; 8]; 4];
    let mut adapter = LoraDeltaAdapter::new("skill_lora_v1", 0, Some(0), 4, 4.0, a_mat, b_mat).unwrap();
    let overlay_on = LoraOverlaySet {
        adapters: vec![adapter.clone()],
    };
    let with_lora = streamer.step_layer(0, &h, 2, Some(&overlay_on)).unwrap();
    assert_eq!(with_lora.lora_deltas_applied, 1);
    assert!(
        with_lora.output.iter().zip(base_out.output.iter()).any(|(a, b)| (a - b).abs() > 1e-3),
        "LoRA delta must perturb MoE expert output"
    );

    // Toggle active=false -> exact bit-for-bit parity with base_out
    adapter.active = false;
    let overlay_off = LoraOverlaySet {
        adapters: vec![adapter],
    };
    let toggled_off = streamer.step_layer(0, &h, 2, Some(&overlay_off)).unwrap();
    assert_eq!(toggled_off.lora_deltas_applied, 0);
    assert_eq!(toggled_off.output, base_out.output);

    let bytes_after = sha256_bytes(&fs::read(&model_path).unwrap());
    assert_eq!(bytes_before, bytes_after, "Base GGUF file must remain byte-identical");
}

#[test]
fn t05_kv_snapshot_atomic_0600_mmap_roundtrip_and_readonly_gate() {
    let _guard = ENV_LOCK.lock().unwrap();
    let tmp = TempDir::new("kvsnap");
    let snap_path = tmp.path.join("memory_ctx.kv");
    let kv_data: Vec<f32> = (0..(2 * 2 * 2 * 4 * 3)).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let prefix = sha256_bytes(b"gemma4-sovereign-prompt-prefix-v1");

    {
        let _e = EnvGuard::set("AUG_READONLY_GATE", None);
        // Dry-run go=false leaves 0 files written even with clean env
        let dry = save_kv_snapshot(&snap_path, 2, 2, 4, 3, prefix, &kv_data, false).unwrap();
        assert_eq!(dry.mode, "dry_run");
        assert!(!snap_path.exists());

        // Strict AUG_READONLY_GATE="0" allows explicit --go
        let _e0 = EnvGuard::set("AUG_READONLY_GATE", Some("0"));
        assert!(!is_readonly_gated());
        let saved = save_kv_snapshot(&snap_path, 2, 2, 4, 3, prefix, &kv_data, true).unwrap();
        assert_eq!(saved.mode, "committed");
        let perm = fs::metadata(&snap_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(perm, 0o600);
    }

    // P1-3 regression: strict AUG_READONLY_GATE=1 and whitespace " 0" BOTH fail closed with rc=64
    for ro_val in ["1", " 0"] {
        let _e1 = EnvGuard::set("AUG_READONLY_GATE", Some(ro_val));
        assert!(is_readonly_gated(), "expected gate active for {:?}", ro_val);
        let err = save_kv_snapshot(&snap_path, 2, 2, 4, 3, prefix, &kv_data, true).unwrap_err();
        assert_eq!(err.exit_code(), 64);
        assert_eq!(err.code, "aug_readonly_gate");
    }

    // Load zero-copy KV snapshot mmap & verify per-layer f32 restoration
    let loaded = KvSnapshotMmap::open(&snap_path).unwrap();
    assert_eq!(loaded.header.n_layers, 2);
    assert_eq!(loaded.header.prefix_sha256, prefix);
    let l1 = loaded.layer_kv_f32(1).unwrap();
    assert_eq!(l1, &kv_data[48..96]);
    loaded.evict_pages().unwrap();
    assert!(loaded.telemetry().dontneed_calls >= 1);

    // Tampered KV byte must fail SHA-256 verification fail-closed
    let mut tampered = fs::read(&snap_path).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xff;
    let p_bad = write_file_bytes(&tmp.path, "bad_kv.kv", &tampered);
    assert_eq!(KvSnapshotMmap::open(&p_bad).err().unwrap().code, "kv_payload_sha256_mismatch");
}

#[test]
fn t06_symlink_hardlink_and_traversal_refusals_return_rc65() {
    let tmp = TempDir::new("sec");
    let real_file = write_file_bytes(&tmp.path, "real.bin", b"hello");

    // Hardlink refusal (nlink > 1)
    let hard = tmp.path.join("hard.bin");
    fs::hard_link(&real_file, &hard).unwrap();
    let err_h = open_verified_readonly(&hard, true).unwrap_err();
    assert_eq!(err_h.exit_code(), 65);
    assert_eq!(err_h.code, "hardlink_refused");

    // Leaf symlink refusal (O_NOFOLLOW)
    let leaf_link = tmp.path.join("leaf.bin");
    symlink(&real_file, &leaf_link).unwrap();
    let err_s = open_verified_readonly(&leaf_link, true).unwrap_err();
    assert_eq!(err_s.exit_code(), 65);
    assert_eq!(err_s.code, "symlink_refused");

    // Ancestor symlink refusal
    let real_sub = tmp.path.join("real_sub");
    fs::create_dir_all(&real_sub).unwrap();
    let inside = write_file_bytes(&real_sub, "inside.bin", b"ok");
    let sym_sub = tmp.path.join("sym_sub");
    symlink(&real_sub, &sym_sub).unwrap();
    let err_a = open_verified_readonly(&sym_sub.join("inside.bin"), true).unwrap_err();
    assert_eq!(err_a.exit_code(), 65);
    assert_eq!(err_a.code, "symlink_refused");

    // ParentDir .. traversal refusal
    let trav = tmp.path.join("real_sub/../real_sub/inside.bin");
    let err_t: MoeMmapError = open_verified_readonly(&trav, true).unwrap_err();
    assert_eq!(err_t.exit_code(), 65);
    assert_eq!(err_t.code, "parent_traversal_refused");
    assert!(open_verified_readonly(&inside, true).is_ok());
}

#[test]
fn t07_hot_expert_registry_multi_moe_global_ram_ceiling_and_unmount() {
    let tmp = TempDir::new("multi_moe");
    // Build 3 signed MoE banks: Gemma-4-26B-A4B, Mixtral, and OLMoE (each expert ~512B).
    let gemma_p = make_moe_gguf_model_arch(&tmp.path, "gemma4_26b_a4b.gguf", "gemma4", 1, 4, 8, 256);
    let mixtral_p = make_moe_gguf_model_arch(&tmp.path, "mixtral_8x7b.gguf", "mixtral", 1, 4, 8, 256);
    let olmoe_p = make_moe_gguf_model_arch(&tmp.path, "olmoe_1b_7b.gguf", "olmoe", 1, 4, 8, 256);

    let key_id = "fleet-signer-v1";
    let key_bytes = b"0123456789abcdef_signing_secret_v1".to_vec();

    let gemma_sha = sha256_hex(&fs::read(&gemma_p).unwrap());
    let mixtral_sha = sha256_hex(&fs::read(&mixtral_p).unwrap());
    let olmoe_sha = sha256_hex(&fs::read(&olmoe_p).unwrap());

    let gemma_m = SignedMoeBankManifest::sign_with_key(
        "gemma4_main",
        MoeModelFamily::Gemma4_26bA4b,
        gemma_p.clone(),
        &gemma_sha,
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();
    let mixtral_m = SignedMoeBankManifest::sign_with_key(
        "mixtral_code",
        MoeModelFamily::Mixtral,
        mixtral_p,
        &mixtral_sha,
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();
    let olmoe_m = SignedMoeBankManifest::sign_with_key(
        "olmoe_spec",
        MoeModelFamily::OLMoE,
        olmoe_p,
        &olmoe_sha,
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();

    // Tight global ceiling: each bank pins 512B spine; max_pinned_bytes=1024 fits 2 banks, refuses 3rd until unmount;
    // expert ceiling = 1024B shared ACROSS all concurrently mounted MoE banks combined.
    let profile = DeviceRamProfile::Custom {
        max_expert_bytes: 1024,
        max_pinned_bytes: 1024,
        prefetch_top_k: 2,
    };
    let mut reg = HotExpertRegistry::new(profile).unwrap();
    reg.add_trusted_key(key_id, key_bytes.clone()).unwrap();

    // Fail-closed on bad signature & bad SHA-256
    let mut bad_sig_m = gemma_m.clone();
    bad_sig_m.hmac_sha256_hex = "0".repeat(64);
    assert_eq!(reg.hot_mount_bank(bad_sig_m).err().unwrap().code, "invalid_bank_signature");

    let mut bad_sha_m = SignedMoeBankManifest::sign_with_key(
        "tampered_bank",
        MoeModelFamily::CustomSpecialistLoraMoe,
        gemma_p.clone(),
        &"a".repeat(64),
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();
    bad_sha_m.bank_id = "tampered_bank".to_string();
    assert_eq!(reg.hot_mount_bank(bad_sha_m).err().unwrap().code, "bank_sha256_mismatch");

    // P2-1 regression: fail-closed on manifest vs parsed GGUF arch/layer mismatch
    let bad_arch_m = SignedMoeBankManifest::sign_with_key(
        "wrong_arch",
        MoeModelFamily::OLMoE,
        gemma_p,
        &gemma_sha,
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();
    assert_eq!(reg.hot_mount_bank(bad_arch_m).err().unwrap().code, "bank_arch_mismatch");

    // Hot-mount Gemma4 + Mixtral concurrently with zero restart
    reg.hot_mount_bank(gemma_m).unwrap();
    reg.hot_mount_bank(mixtral_m).unwrap();
    assert_eq!(reg.mounted_bank_ids(), vec!["gemma4_main", "mixtral_code"]);

    // 3rd bank exceeds global pinned budget while Gemma4+Mixtral mounted
    let pinned_err = match reg.hot_mount_bank(olmoe_m.clone()) {
        Err(e) => e,
        Ok(()) => panic!("expected global pinned budget exceeded"),
    };
    assert_eq!(pinned_err.code, "global_pinned_budget_exceeded");

    // Finding 2 regression: failed width-7 step must NOT strand 1024B outside global LRU or break mixtral_code
    let shape_err = reg
        .step_local_bank("gemma4_main", 0, &[1.0; 7], 2, None)
        .unwrap_err();
    assert_eq!(shape_err.code, "expert_shape_unsupported");
    assert_eq!(reg.total_expert_bytes(), 0, "failed step must not strand cache bytes");

    // Healthy width-8 mixtral call succeeds, then fill gemma4_main -> fail width-7 on gemma4_main -> healthy mixtral call still succeeds
    reg.step_local_bank("mixtral_code", 0, &[2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, None)
        .unwrap();
    assert_eq!(reg.total_expert_bytes(), 1024);

    // Step Gemma4 (admits 2 experts = 1024B -> fills global ceiling), verify failed width-7 doesn't wedge mixtral_code!
    let h = vec![2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    reg.step_local_bank("gemma4_main", 0, &h, 2, None).unwrap();
    assert_eq!(reg.total_expert_bytes(), 1024);
    assert_eq!(
        reg.step_local_bank("gemma4_main", 0, &[1.0; 7], 2, None).unwrap_err().code,
        "expert_shape_unsupported"
    );

    reg.step_local_bank("mixtral_code", 0, &h, 2, None).unwrap();
    assert!(
        reg.total_expert_bytes() <= 1024,
        "global expert RAM {} > 1024",
        reg.total_expert_bytes()
    );
    assert!(reg.telemetry().global_evictions >= 2);

    // Hot-unmount Mixtral at runtime -> frees pinned + expert RAM so OLMoE hot-mounts cleanly
    let freed = reg.hot_unmount_bank("mixtral_code").unwrap();
    assert!(freed > 0);
    reg.hot_mount_bank(olmoe_m).unwrap();
    assert_eq!(reg.mounted_bank_ids(), vec!["gemma4_main", "olmoe_spec"]);
}

struct MockMeshClient {
    key_bytes: Vec<u8>,
    mode: &'static str,
}

impl RemoteMeshExpertClient for MockMeshClient {
    fn dispatch_expert(
        &self,
        peer: &PeerDeviceEndpoint,
        req: &RemoteExpertRequest,
    ) -> augur_moe_mmap::Result<RemoteExpertResponse> {
        let scale = 1.0 + (req.expert_id as f32) * 0.5;
        let mut out: Vec<f32> = req.hidden.iter().map(|v| v * scale).collect();
        let sha_override = if self.mode == "bad_sha" {
            "f".repeat(64)
        } else {
            peer.pinned_bank_sha256_hex.clone()
        };
        let layer = if self.mode == "bad_layer" { req.layer + 9 } else { req.layer };
        let rtt_ms = if self.mode == "slow_rtt" { peer.max_rtt_ms + 50 } else { 14 };
        let mut resp = RemoteExpertResponse::sign_for_peer(
            &req.request_id,
            &peer.peer_id,
            &req.bank_id,
            &sha_override,
            layer,
            req.expert_id,
            req.top_k,
            req.weight,
            &req.input_sha256_hex,
            &peer.expected_signer_key_id,
            &self.key_bytes,
            out.clone(),
            rtt_ms,
        );
        if self.mode == "bad_sig" {
            out[0] = 999.0;
            resp.output = out; // mutate output without re-signing -> HMAC failure
        }
        Ok(resp)
    }
}

struct ParityPeerClient {
    peer_model: std::cell::RefCell<MoeExpertFrustumStreamer>,
    key_bytes: Vec<u8>,
}

impl RemoteMeshExpertClient for ParityPeerClient {
    fn dispatch_expert(
        &self,
        peer: &PeerDeviceEndpoint,
        req: &RemoteExpertRequest,
    ) -> augur_moe_mmap::Result<RemoteExpertResponse> {
        let mut st = self.peer_model.borrow_mut();
        let sl = &st.model.tensors;
        let tgt_name = format!("blk.{}.ffn_down.{}.weight", req.layer, req.expert_id);
        let t_info = sl
            .iter()
            .find(|t| t.name == tgt_name)
            .expect("expert tensor present")
            .clone();
        let raw = st.model.tensor_slice(&t_info)?;
        let out = eval_tensor_matvec(
            t_info.ggml_type,
            raw,
            t_info.dims[1] as usize,
            t_info.dims[0] as usize,
            &req.hidden,
        )?;
        let _ = &mut st;
        Ok(RemoteExpertResponse::sign_for_peer(
            &req.request_id,
            &peer.peer_id,
            &req.bank_id,
            &peer.pinned_bank_sha256_hex,
            req.layer,
            req.expert_id,
            req.top_k,
            req.weight,
            &req.input_sha256_hex,
            &peer.expected_signer_key_id,
            &self.key_bytes,
            out,
            8,
        ))
    }

    fn dispatch_layer(
        &self,
        peer: &PeerDeviceEndpoint,
        req: &RemoteLayerRequest,
    ) -> augur_moe_mmap::Result<RemoteLayerResponse> {
        let mut st = self.peer_model.borrow_mut();
        let step = st.step_layer(req.layer, &req.hidden, req.top_k, None)?;
        Ok(RemoteLayerResponse::sign_for_peer(
            &req.request_id,
            &peer.peer_id,
            &req.bank_id,
            &peer.pinned_bank_sha256_hex,
            req.layer,
            req.top_k,
            &req.input_sha256_hex,
            step.selected,
            step.output,
            &peer.expected_signer_key_id,
            &self.key_bytes,
            8,
        ))
    }
}

struct MockLayerRouteClient {
    key_bytes: Vec<u8>,
    mode: &'static str,
}

impl RemoteMeshExpertClient for MockLayerRouteClient {
    fn dispatch_expert(
        &self,
        _peer: &PeerDeviceEndpoint,
        _req: &RemoteExpertRequest,
    ) -> augur_moe_mmap::Result<RemoteExpertResponse> {
        unreachable!("unexpected per-expert call")
    }

    fn dispatch_layer(
        &self,
        peer: &PeerDeviceEndpoint,
        req: &RemoteLayerRequest,
    ) -> augur_moe_mmap::Result<RemoteLayerResponse> {
        let selected = match self.mode {
            "empty_route" => Vec::new(),
            "wrong_route_count" => vec![ExpertRoute {
                layer: req.layer,
                expert_id: 2,
                score: 1.0,
                weight: 1.0,
            }],
            "bad_weight_sum" => vec![
                ExpertRoute {
                    layer: req.layer,
                    expert_id: 2,
                    score: 1.0,
                    weight: 0.9,
                },
                ExpertRoute {
                    layer: req.layer,
                    expert_id: 3,
                    score: 0.5,
                    weight: 0.9,
                },
            ],
            _ => vec![
                ExpertRoute {
                    layer: req.layer,
                    expert_id: 2,
                    score: 1.0,
                    weight: 0.5,
                },
                ExpertRoute {
                    layer: req.layer,
                    expert_id: 3,
                    score: 0.5,
                    weight: 0.5,
                },
            ],
        };
        let mut resp = RemoteLayerResponse::sign_for_peer(
            &req.request_id,
            &peer.peer_id,
            &req.bank_id,
            &peer.pinned_bank_sha256_hex,
            req.layer,
            req.top_k,
            &req.input_sha256_hex,
            selected,
            req.hidden.clone(),
            &peer.expected_signer_key_id,
            &self.key_bytes,
            9,
        );
        if self.mode == "bad_sig" {
            resp.output[0] += 1.0;
        }
        Ok(resp)
    }
}

#[test]
fn t08_remote_mesh_expert_routing_hook_and_fail_closed_digests() {
    let key_id = "mesh-key-v1";
    let key_bytes = b"vpqn_mesh_shared_key_0123456789ab".to_vec();
    let pinned_sha = sha256_hex(b"remote-edge-mixtral-specialist-pack");

    let mut reg = HotExpertRegistry::new(DeviceRamProfile::MidRangeMobile).unwrap();
    reg.add_trusted_key(key_id, key_bytes.clone()).unwrap();

    // P2-2 regression: reject non-VPQN public IPs / scheme URLs (SSRF fail-closed)
    for bad_addr in [concat!("8.8", ".8.8:8443"), concat!("192.168", ".1.50:8443"), "http://127.0.0.1:8443", "evil.example.com:443"] {
        let ssrf = reg
            .register_mesh_peer(PeerDeviceEndpoint {
                peer_id: "ssrf-peer".to_string(),
                node_kind: PeerNodeKind::ServerHost,
                mesh_addr: bad_addr.to_string(),
                bank_id: "ssrf_bank".to_string(),
                family: MoeModelFamily::Mixtral,
                pinned_bank_sha256_hex: pinned_sha.clone(),
                expected_signer_key_id: key_id.to_string(),
                max_rtt_ms: 80,
                layer_count: 1,
                expert_count: 4,
                routing_policy: RemoteRoutingPolicy::DeterministicFallback,
            })
            .unwrap_err();
        assert_eq!(ssrf.code, "untrusted_mesh_addr", "must reject {bad_addr}");
    }

    // Register peer a high-memory mobile handset holding mixtral_remote over VPQN mesh endpoint
    reg.register_mesh_peer(PeerDeviceEndpoint {
        peer_id: "edge-mobile-01".to_string(),
        node_kind: PeerNodeKind::HighMemoryMobile,
        mesh_addr: concat!("100.64", ".0.12:8443").to_string(),
        bank_id: "mixtral_remote".to_string(),
        family: MoeModelFamily::Mixtral,
        pinned_bank_sha256_hex: pinned_sha.clone(),
        expected_signer_key_id: key_id.to_string(),
        max_rtt_ms: 80,
        layer_count: 1,
        expert_count: 4,
        routing_policy: RemoteRoutingPolicy::DeterministicFallback,
    })
    .unwrap();

    let h = vec![1.0, 2.0, -1.0, 0.5];
    let ok_client = MockMeshClient {
        key_bytes: key_bytes.clone(),
        mode: "ok",
    };

    // Finding 1 regression: top_k=1 vs top_k=2 must dispatch 1 vs 2 weighted expert calls & fail closed on overlays
    let res1 = reg
        .route_with_mesh_fallback("mixtral_remote", 0, &h, 1, None, &ok_client)
        .unwrap();
    let out1 = match res1 {
        HybridRouteOutcome::Remote { selected, output, .. } => {
            assert_eq!(selected.len(), 1);
            output
        }
        HybridRouteOutcome::Local(_) => panic!("expected remote mesh dispatch"),
    };
    assert_eq!(reg.telemetry().remote_dispatches, 1);

    let res2 = reg
        .route_with_mesh_fallback("mixtral_remote", 0, &h, 2, None, &ok_client)
        .unwrap();
    let out2 = match res2 {
        HybridRouteOutcome::Remote {
            peer_id,
            node_kind,
            selected,
            output,
            rtt_ms,
            ..
        } => {
            assert_eq!(peer_id, "edge-mobile-01");
            assert_eq!(node_kind, PeerNodeKind::HighMemoryMobile);
            assert_eq!(selected.len(), 2);
            assert_ne!(selected[0].expert_id, selected[1].expert_id);
            assert_eq!(rtt_ms, 14);
            output
        }
        HybridRouteOutcome::Local(_) => panic!("expected remote mesh dispatch"),
    };
    assert_eq!(reg.telemetry().remote_dispatches, 3);
    assert_ne!(out1, out2, "top_k=1 vs top_k=2 with distinct experts must produce distinct weighted outputs");

    // Refuse unsupported overlays on remote dispatch
    let ov = LoraOverlaySet {
        adapters: vec![LoraDeltaAdapter::new(
            "ov1",
            0,
            None,
            4,
            1.0,
            vec![vec![0.1; 4]; 4],
            vec![vec![0.1; 4]; 4],
        )
        .unwrap()],
    };
    assert_eq!(
        reg.route_with_mesh_fallback("mixtral_remote", 0, &h, 2, Some(&ov), &ok_client)
            .unwrap_err()
            .code,
        "remote_overlay_unsupported"
    );

    // Local-vs-peer mathematical parity on an actual GGUF with distinct expert weights (no router tensor -> same deterministic router)
    let tmp_par = TempDir::new("mesh_parity");
    let mut par_tensors = Vec::new();
    let hdim = 4usize;
    for eid in 0..4usize {
        let mut mat = vec![0.0_f32; hdim * hdim];
        for i in 0..hdim {
            mat[i * hdim + i] = 1.0 + (eid as f32) * 0.75;
        }
        par_tensors.push(SyntheticTensor {
            name: format!("blk.0.ffn_down.{eid}.weight"),
            dims: vec![hdim as u64, hdim as u64],
            ggml_type: GgmlType::F32,
            data: f32_tensor_bytes(&mat),
            explicit_rel_offset: None,
        });
    }
    let par_bytes = build_gguf_bytes(
        3,
        64,
        vec![
            ("general.architecture", 8, str_meta("mixtral")),
            ("general.alignment", 4, u32_meta(64)),
            ("mixtral.block_count", 4, u32_meta(1)),
            ("mixtral.expert_count", 4, u32_meta(4)),
        ],
        par_tensors,
    );
    let par_path = write_file_bytes(&tmp_par.path, "parity.gguf", &par_bytes);
    let par_sha = sha256_hex(&par_bytes);
    let mut reg_local = HotExpertRegistry::new(DeviceRamProfile::MidRangeMobile).unwrap();
    reg_local.add_trusted_key(key_id, key_bytes.clone()).unwrap();
    let par_manifest = SignedMoeBankManifest::sign_with_key(
        "parity_bank",
        MoeModelFamily::Mixtral,
        par_path.clone(),
        &par_sha,
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();
    reg_local.hot_mount_bank(par_manifest).unwrap();
    let local_out = reg_local.step_local_bank("parity_bank", 0, &h, 2, None).unwrap();

    reg.register_mesh_peer(PeerDeviceEndpoint {
        peer_id: "peer-parity".to_string(),
        node_kind: PeerNodeKind::WorkstationHost,
        mesh_addr: "127.0.0.1:8443".to_string(),
        bank_id: "parity_bank".to_string(),
        family: MoeModelFamily::Mixtral,
        pinned_bank_sha256_hex: par_sha,
        expected_signer_key_id: key_id.to_string(),
        max_rtt_ms: 80,
        layer_count: 1,
        expert_count: 4,
        routing_policy: RemoteRoutingPolicy::DeterministicFallback,
    })
    .unwrap();
    let peer_client = ParityPeerClient {
        peer_model: std::cell::RefCell::new(
            MoeExpertFrustumStreamer::new(GgufModelFile::open(&par_path).unwrap(), DeviceRamProfile::MidRangeMobile).unwrap(),
        ),
        key_bytes: key_bytes.clone(),
    };
    let remote_res = reg
        .route_with_mesh_fallback("parity_bank", 0, &h, 2, None, &peer_client)
        .unwrap();
    let (remote_sel, remote_out) = match remote_res {
        HybridRouteOutcome::Remote { selected, output, .. } => (selected, output),
        HybridRouteOutcome::Local(_) => panic!("expected remote"),
    };
    assert_eq!(remote_sel, local_out.selected);
    for (a, b) in remote_out.iter().zip(local_out.output.iter()) {
        assert!((a - b).abs() < 1e-5, "local vs peer mismatch: {a} != {b}");
    }

    // Fail-closed on exceeded max_rtt_ms
    let slow_client = MockMeshClient {
        key_bytes: key_bytes.clone(),
        mode: "slow_rtt",
    };
    assert_eq!(
        reg.route_with_mesh_fallback("mixtral_remote", 0, &h, 2, None, &slow_client)
            .unwrap_err()
            .code,
        "remote_rtt_exceeded"
    );

    // Fail-closed on bound layer mismatch
    let bad_layer_client = MockMeshClient {
        key_bytes: key_bytes.clone(),
        mode: "bad_layer",
    };
    assert_eq!(
        reg.route_with_mesh_fallback("mixtral_remote", 0, &h, 2, None, &bad_layer_client)
            .unwrap_err()
            .code,
        "untrusted_peer_digest"
    );

    // Fail-closed on unpinned/wrong peer digest
    let bad_sha_client = MockMeshClient {
        key_bytes: key_bytes.clone(),
        mode: "bad_sha",
    };
    let err_sha = reg
        .route_with_mesh_fallback("mixtral_remote", 0, &h, 2, None, &bad_sha_client)
        .unwrap_err();
    assert_eq!(err_sha.code, "untrusted_peer_digest");

    // Fail-closed on tampered remote output HMAC
    let bad_sig_client = MockMeshClient {
        key_bytes: key_bytes.clone(),
        mode: "bad_sig",
    };
    let err_sig = reg
        .route_with_mesh_fallback("mixtral_remote", 0, &h, 2, None, &bad_sig_client)
        .unwrap_err();
    assert_eq!(err_sig.code, "invalid_remote_expert_sig");

    // Fail-closed on unregistered mesh bank
    let err_unreg = reg
        .route_with_mesh_fallback("unknown_bank", 0, &h, 2, None, &ok_client)
        .unwrap_err();
    assert_eq!(err_unreg.code, "unregistered_mesh_bank");
    assert_eq!(reg.telemetry().remote_rejections, 6);

    // Learned-gate local-vs-peer mathematical parity (independent review parity closure):
    // blk.0.ffn_gate_inp.weight permutation maps hidden [1.0, 2.0, -1.0, 0.5] to experts [2, 3].
    let mut gated_tensors = Vec::new();
    for eid in 0..4usize {
        let mut mat = vec![0.0_f32; hdim * hdim];
        for i in 0..hdim {
            mat[i * hdim + i] = 1.0 + (eid as f32) * 0.75;
        }
        gated_tensors.push(SyntheticTensor {
            name: format!("blk.0.ffn_down.{eid}.weight"),
            dims: vec![hdim as u64, hdim as u64],
            ggml_type: GgmlType::F32,
            data: f32_tensor_bytes(&mat),
            explicit_rel_offset: None,
        });
    }
    let perm_gate: [f32; 16] = [
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
    ];
    gated_tensors.push(SyntheticTensor {
        name: "blk.0.ffn_gate_inp.weight".to_string(),
        dims: vec![hdim as u64, hdim as u64],
        ggml_type: GgmlType::F32,
        data: f32_tensor_bytes(&perm_gate),
        explicit_rel_offset: None,
    });
    let gated_bytes = build_gguf_bytes(
        3,
        64,
        vec![
            ("general.architecture", 8, str_meta("mixtral")),
            ("general.alignment", 4, u32_meta(64)),
            ("mixtral.block_count", 4, u32_meta(1)),
            ("mixtral.expert_count", 4, u32_meta(4)),
        ],
        gated_tensors,
    );
    let gated_path = write_file_bytes(&tmp_par.path, "gated_parity.gguf", &gated_bytes);
    let gated_sha = sha256_hex(&gated_bytes);
    let mut reg_gated_local = HotExpertRegistry::new(DeviceRamProfile::MidRangeMobile).unwrap();
    reg_gated_local.add_trusted_key(key_id, key_bytes.clone()).unwrap();
    let gated_manifest = SignedMoeBankManifest::sign_with_key(
        "gated_bank",
        MoeModelFamily::Mixtral,
        gated_path.clone(),
        &gated_sha,
        key_id,
        &key_bytes,
        1,
        4,
    )
    .unwrap();
    reg_gated_local.hot_mount_bank(gated_manifest).unwrap();
    let local_gated = reg_gated_local.step_local_bank("gated_bank", 0, &h, 2, None).unwrap();
    let local_gated_eids: Vec<usize> = local_gated.selected.iter().map(|r| r.expert_id).collect();
    assert_eq!(local_gated_eids, vec![2, 3], "learned gate must select experts [2, 3]");
    assert!(
        (local_gated.output[0] - 2.7017062).abs() < 1e-4,
        "unexpected learned-gate output[0]={}",
        local_gated.output[0]
    );

    let mut reg_gated = HotExpertRegistry::new(DeviceRamProfile::MidRangeMobile).unwrap();
    reg_gated.add_trusted_key(key_id, key_bytes.clone()).unwrap();

    // Path A: PinnedLearnedGates extracted directly from the pinned bank GGUF
    let pinned_policy = RemoteRoutingPolicy::from_pinned_gguf(&gated_path, &gated_sha).unwrap();
    reg_gated
        .register_mesh_peer(PeerDeviceEndpoint {
            peer_id: "peer-gated-pinned".to_string(),
            node_kind: PeerNodeKind::WorkstationHost,
            mesh_addr: "127.0.0.1:8443".to_string(),
            bank_id: "gated_pinned_bank".to_string(),
            family: MoeModelFamily::Mixtral,
            pinned_bank_sha256_hex: gated_sha.clone(),
            expected_signer_key_id: key_id.to_string(),
            max_rtt_ms: 80,
            layer_count: 1,
            expert_count: 4,
            routing_policy: pinned_policy,
        })
        .unwrap();
    let gated_client = ParityPeerClient {
        peer_model: std::cell::RefCell::new(
            MoeExpertFrustumStreamer::new(GgufModelFile::open(&gated_path).unwrap(), DeviceRamProfile::MidRangeMobile).unwrap(),
        ),
        key_bytes: key_bytes.clone(),
    };
    let pinned_res = reg_gated
        .route_with_mesh_fallback("gated_pinned_bank", 0, &h, 2, None, &gated_client)
        .unwrap();
    let (pinned_sel, pinned_out) = match pinned_res {
        HybridRouteOutcome::Remote { selected, output, .. } => (selected, output),
        HybridRouteOutcome::Local(_) => panic!("expected remote"),
    };
    assert_eq!(pinned_sel, local_gated.selected, "PinnedLearnedGates must match local gate selection");
    for (a, b) in pinned_out.iter().zip(local_gated.output.iter()) {
        assert!((a - b).abs() < 1e-5, "PinnedLearnedGates local vs peer mismatch: {a} != {b}");
    }

    // Path B: PeerDelegatedLayer evaluates full layer + learned gate on peer and signs (selected, output)
    reg_gated
        .register_mesh_peer(PeerDeviceEndpoint {
            peer_id: "peer-gated-delegated".to_string(),
            node_kind: PeerNodeKind::WorkstationHost,
            mesh_addr: "127.0.0.1:8444".to_string(),
            bank_id: "gated_delegated_bank".to_string(),
            family: MoeModelFamily::Mixtral,
            pinned_bank_sha256_hex: gated_sha.clone(),
            expected_signer_key_id: key_id.to_string(),
            max_rtt_ms: 80,
            layer_count: 1,
            expert_count: 4,
            routing_policy: RemoteRoutingPolicy::PeerDelegatedLayer,
        })
        .unwrap();
    let deleg_res = reg_gated
        .route_with_mesh_fallback("gated_delegated_bank", 0, &h, 2, None, &gated_client)
        .unwrap();
    let (deleg_sel, deleg_out) = match deleg_res {
        HybridRouteOutcome::Remote { selected, output, .. } => (selected, output),
        HybridRouteOutcome::Local(_) => panic!("expected remote"),
    };
    assert_eq!(deleg_sel, local_gated.selected, "PeerDelegatedLayer must match local gate selection");
    for (a, b) in deleg_out.iter().zip(local_gated.output.iter()) {
        assert!((a - b).abs() < 1e-5, "PeerDelegatedLayer local vs peer mismatch: {a} != {b}");
    }

    // Fail-closed & policy verification cases
    assert_eq!(
        RemoteRoutingPolicy::from_pinned_gguf(&gated_path, &"0".repeat(64)).unwrap_err().code,
        "bank_sha256_mismatch"
    );
    assert_eq!(
        RemoteRoutingPolicy::from_pinned_gguf(&par_path, &sha256_hex(&par_bytes)).unwrap(),
        RemoteRoutingPolicy::DeterministicFallback
    );
    let mut bad_gate_sha = PinnedRouterGate::from_raw(0, GgmlType::F32, hdim, hdim, f32_tensor_bytes(&perm_gate));
    bad_gate_sha.tensor_sha256_hex = "0".repeat(64);
    let mut bad_sha_gates = BTreeMap::new();
    bad_sha_gates.insert(0, bad_gate_sha);
    assert_eq!(
        reg_gated
            .register_mesh_peer(PeerDeviceEndpoint {
                peer_id: "peer-bad-gate-sha".to_string(),
                node_kind: PeerNodeKind::WorkstationHost,
                mesh_addr: "127.0.0.1:8445".to_string(),
                bank_id: "bad_gate_sha_bank".to_string(),
                family: MoeModelFamily::Mixtral,
                pinned_bank_sha256_hex: gated_sha.clone(),
                expected_signer_key_id: key_id.to_string(),
                max_rtt_ms: 80,
                layer_count: 1,
                expert_count: 4,
                routing_policy: RemoteRoutingPolicy::PinnedLearnedGates(bad_sha_gates),
            })
            .unwrap_err()
            .code,
        "untrusted_router_gate"
    );
    let mut empty_gates = BTreeMap::new();
    assert_eq!(
        reg_gated
            .register_mesh_peer(PeerDeviceEndpoint {
                peer_id: "peer-empty-gates".to_string(),
                node_kind: PeerNodeKind::WorkstationHost,
                mesh_addr: "127.0.0.1:8445".to_string(),
                bank_id: "empty_gates_bank".to_string(),
                family: MoeModelFamily::Mixtral,
                pinned_bank_sha256_hex: gated_sha.clone(),
                expected_signer_key_id: key_id.to_string(),
                max_rtt_ms: 80,
                layer_count: 1,
                expert_count: 4,
                routing_policy: RemoteRoutingPolicy::PinnedLearnedGates(empty_gates.clone()),
            })
            .unwrap_err()
            .code,
        "unsupported_routing_policy"
    );
    let gate_only_l0 = PinnedRouterGate::from_raw(0, GgmlType::F32, hdim, hdim, f32_tensor_bytes(&perm_gate));
    empty_gates.insert(0, gate_only_l0);
    reg_gated
        .register_mesh_peer(PeerDeviceEndpoint {
            peer_id: "peer-missing-l1".to_string(),
            node_kind: PeerNodeKind::WorkstationHost,
            mesh_addr: "127.0.0.1:8446".to_string(),
            bank_id: "missing_l1_bank".to_string(),
            family: MoeModelFamily::Mixtral,
            pinned_bank_sha256_hex: gated_sha,
            expected_signer_key_id: key_id.to_string(),
            max_rtt_ms: 80,
            layer_count: 2,
            expert_count: 4,
            routing_policy: RemoteRoutingPolicy::PinnedLearnedGates(empty_gates),
        })
        .unwrap();
    assert_eq!(
        reg_gated
            .route_with_mesh_fallback("missing_l1_bank", 1, &h, 2, None, &gated_client)
            .unwrap_err()
            .code,
        "unsupported_routing_policy"
    );
    assert_eq!(
        reg_gated
            .route_with_mesh_fallback("gated_pinned_bank", 0, &[1.0, 2.0], 2, None, &gated_client)
            .unwrap_err()
            .code,
        "unsupported_routing_policy"
    );

    let bad_route_empty = MockLayerRouteClient {
        key_bytes: key_bytes.clone(),
        mode: "empty_route",
    };
    assert_eq!(
        reg_gated
            .route_with_mesh_fallback("gated_delegated_bank", 0, &h, 2, None, &bad_route_empty)
            .unwrap_err()
            .code,
        "invalid_remote_route"
    );
    let bad_route_count = MockLayerRouteClient {
        key_bytes: key_bytes.clone(),
        mode: "wrong_route_count",
    };
    assert_eq!(
        reg_gated
            .route_with_mesh_fallback("gated_delegated_bank", 0, &h, 2, None, &bad_route_count)
            .unwrap_err()
            .code,
        "invalid_remote_route"
    );
    let bad_route_wsum = MockLayerRouteClient {
        key_bytes: key_bytes.clone(),
        mode: "bad_weight_sum",
    };
    assert_eq!(
        reg_gated
            .route_with_mesh_fallback("gated_delegated_bank", 0, &h, 2, None, &bad_route_wsum)
            .unwrap_err()
            .code,
        "invalid_remote_route"
    );
    let bad_layer_sig = MockLayerRouteClient {
        key_bytes,
        mode: "bad_sig",
    };
    assert_eq!(
        reg_gated
            .route_with_mesh_fallback("gated_delegated_bank", 0, &h, 2, None, &bad_layer_sig)
            .unwrap_err()
            .code,
        "invalid_remote_layer_sig"
    );
}

#[test]
fn prefault_reduces_64_calls_to_one() {
    use augur_moe_mmap::posix_mmap::{MadviseTelemetry, MmapRegion};
    use augur_moe_mmap::PrefaultTelemetry;

    let tmp = TempDir::new("batch");
    let page = system_page_size();
    let path = write_file_bytes(&tmp.path, "weights", &vec![7; page * 64]);
    let map = MmapRegion::open_readonly(&path).unwrap();
    let spans: Vec<_> = (0..64).rev().map(|i| (page * i + 13, 17)).collect();
    for &(offset, size) in &spans {
        map.advise_willneed(offset, size).unwrap();
    }
    let before = map.telemetry();
    assert_eq!(before.willneed_calls, 64);
    assert_eq!(map.prefault_telemetry(), PrefaultTelemetry::default());

    let report = map.advise_willneed_batch(&spans, map.len(), 0).unwrap();
    assert_eq!(report.input_spans, 64);
    assert_eq!(report.coalesced_spans, 1);
    assert_eq!(report.advised_spans, 1);
    assert_eq!(report.advised_bytes, map.len());
    assert_eq!(report.skipped_bytes, 0);
    assert!(!report.budget_capped);
    let after = map.telemetry();
    assert_eq!(after.willneed_calls - before.willneed_calls, 1);
    assert_eq!(
        after.willneed_bytes - before.willneed_bytes,
        before.willneed_bytes
    );
    // Downstream users can still construct the original four-field telemetry.
    assert_eq!(
        after,
        MadviseTelemetry {
            willneed_calls: 65,
            willneed_bytes: 2 * map.len() as u64,
            dontneed_calls: 0,
            dontneed_bytes: 0,
        }
    );
    println!(
        "64 expert spans: single={} batch={} bytes={}",
        before.willneed_calls,
        after.willneed_calls - before.willneed_calls,
        report.advised_bytes
    );
}

#[test]
fn prefault_validation_noops_and_accounting() {
    use augur_moe_mmap::posix_mmap::MmapRegion;
    use augur_moe_mmap::{PrefaultBatchReport, PrefaultTelemetry};

    let tmp = TempDir::new("batch_cap");
    let p = system_page_size();
    let path = write_file_bytes(&tmp.path, "weights", &vec![42; 5 * p + 7]);
    let map = MmapRegion::open_readonly(&path).unwrap();
    let spans = [(5 * p, 1), (2, p + 2), (3 * p, 1)];
    for bad in [(0, 0), (map.len(), 1), (usize::MAX, 1)] {
        assert!(map.advise_willneed_batch(&[(0, 1), bad], p, 0).is_err());
    }
    assert_eq!(map.prefault_telemetry(), PrefaultTelemetry::default());
    assert_eq!(
        map.advise_willneed_batch(&[], p, p).unwrap(),
        PrefaultBatchReport::default()
    );
    let zero = map.advise_willneed_batch(&spans, 0, 0).unwrap();
    assert_eq!(zero.skipped_bytes, 3 * p + 7);
    assert!(zero.budget_capped);
    assert_eq!(map.telemetry(), Default::default());
    let capped = map.advise_willneed_batch(&spans, p + 7, 0).unwrap();
    assert_eq!((capped.advised_spans, capped.advised_bytes), (1, p));
    assert_eq!(capped.skipped_bytes, 2 * p + 7);
    let full = map.advise_willneed_batch(&spans, map.len(), 0).unwrap();
    assert_eq!((full.advised_spans, full.advised_bytes), (3, 3 * p + 7));
    let merged = map.advise_willneed_batch(&spans, map.len(), p).unwrap();
    assert_eq!((merged.advised_spans, merged.advised_bytes), (1, map.len()));
    assert_eq!(map.telemetry().willneed_calls, 5);
    assert_eq!(
        map.prefault_telemetry(),
        PrefaultTelemetry {
            prefault_batches: 4,
            prefault_spans_coalesced: 10,
            prefault_bytes_advised: (9 * p + 14) as u64,
            prefault_bytes_capped: (5 * p + 14) as u64,
        }
    );
    assert_eq!(map.as_slice(), fs::read(path).unwrap());
}
