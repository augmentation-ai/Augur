// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

use augur_public_cli::ed25519::{decode_ed25519_public_key_bytes, verify_ed25519};
use augur_public_cli::license::{format_version_banner, APACHE_LICENSE_TEXT, PUBLIC_LICENSE_ID};
use augur_public_cli::pack::{
    infer_pack, verify_and_load_pack, verify_and_load_pack_with_roots, SCHEMA_LIQUID_BASE_GROUPS,
};
use augur_public_cli::security::{
    decode_hex, sha256_hex, sha512_bytes, strict_json_parse, validate_path_no_symlinks,
};
use augur_public_cli::PublicRuntimeError;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::PathBuf;
use std::process::Command;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "augur_pub_cli_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn sha256_and_sha512_kats() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let sha512_abc = augur_public_cli::security::encode_hex(&sha512_bytes(b"abc"));
    assert_eq!(
        sha512_abc,
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
    );
}

#[test]
fn rfc8032_section_7_1_vectors_pass_and_reject_malleable_or_tampered() {
    // Test 1: empty message
    let pk1 =
        decode_hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a").unwrap();
    let sig1 = decode_hex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
         5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    )
    .unwrap();
    verify_ed25519(&pk1, b"", &sig1).expect("RFC 8032 vector 1 must verify");

    // Test 2: single byte 0x72
    let pk2 =
        decode_hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c").unwrap();
    let sig2 = decode_hex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
         085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    )
    .unwrap();
    verify_ed25519(&pk2, &[0x72], &sig2).expect("RFC 8032 vector 2 must verify");

    // Test 3: two bytes 0xaf, 0x82
    let pk3 =
        decode_hex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025").unwrap();
    let sig3 = decode_hex(
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
         18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    )
    .unwrap();
    verify_ed25519(&pk3, &[0xaf, 0x82], &sig3).expect("RFC 8032 vector 3 must verify");

    // SPKI DER wrapper support
    let mut spki = decode_hex("302a300506032b6570032100").unwrap();
    spki.extend_from_slice(&pk3);
    assert_eq!(
        decode_ed25519_public_key_bytes(&spki).unwrap(),
        pk3.as_slice()
    );
    verify_ed25519(&spki, &[0xaf, 0x82], &sig3).expect("SPKI pubkey must verify");

    // Tampered message must fail
    assert!(matches!(
        verify_ed25519(&pk1, b"x", &sig1),
        Err(PublicRuntimeError::SignatureInvalid(_))
    ));

    // Forged trivial small-order identity pubkey (A = I, R = I, S = 0) passes curve equation unless rejected by is_small_order()
    let mut identity_pk = [0u8; 32];
    identity_pk[0] = 1;
    let mut forged_id_sig = [0u8; 64];
    forged_id_sig[0] = 1; // R = I, S = 0
    assert!(matches!(
        verify_ed25519(&identity_pk, b"anything", &forged_id_sig),
        Err(PublicRuntimeError::SignatureInvalid(_))
    ));

    // Malleable scalar S' = S1 + L passes [S']B == R + [k]A unless canonical S < L is enforced
    let mut malleable = sig1.clone();
    let s_plus_l =
        decode_hex("4c8c7872aa064e049dbb3013fbf29380d25bf5f0595bbe24655141438e7a101b").unwrap();
    malleable[32..64].copy_from_slice(&s_plus_l);
    assert!(matches!(
        verify_ed25519(&pk1, b"", &malleable),
        Err(PublicRuntimeError::SignatureInvalid(_))
    ));
}

#[test]
fn license_and_strict_json_guards() {
    assert_eq!(PUBLIC_LICENSE_ID, "Apache-2.0");
    assert!(format_version_banner().contains("Copyright 2026 Augmentation AI"));
    assert!(APACHE_LICENSE_TEXT.contains("Apache License"));
    assert!(APACHE_LICENSE_TEXT.contains("Version 2.0, January 2004"));
    assert!(format_version_banner().contains(PUBLIC_LICENSE_ID));
    assert!(strict_json_parse("{\"a\":1,\"a\":2}").is_err());
    assert!(validate_path_no_symlinks(&std::env::temp_dir().join("../etc/passwd")).is_err());
}

#[test]
fn signed_pack_verify_infer_tamper_symlink_and_readonly_gate() {
    let dir = temp_dir("pack");
    // Row 0: codes [9, 8], scale 0.5 -> weights [(9-7)*0.5, (8-7)*0.5] = [1.0, 0.5]
    // Row 1: codes [7, 5], scale 1.0 -> weights [(7-7)*1.0, (5-7)*1.0] = [0.0, -2.0]
    let mut bin2 = Vec::new();
    bin2.extend_from_slice(&[0x89, 0x57]);
    bin2.extend_from_slice(&0.5f32.to_le_bytes());
    bin2.extend_from_slice(&1.0f32.to_le_bytes());

    let p_sha = sha256_hex(&bin2[0..2]);
    let s_sha = sha256_hex(&bin2[2..10]);
    let bin_sha = sha256_hex(&bin2);
    let jsonl = format!(
        "{{\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"layer_index\":0,\"matrix_name\":\"w_proj\",\"bits\":4,\"group_size\":2,\"rows\":2,\"cols\":2,\"packed_offset\":0,\"packed_bytes\":2,\"scales_offset\":2,\"scales_bytes\":8,\"packed_sha256\":\"{p_sha}\",\"scales_sha256\":\"{s_sha}\"}}\n"
    );
    let j_sha = sha256_hex(jsonl.as_bytes());
    assert_eq!(
        bin_sha,
        "29f8c5e7b02dc32e127bc1b704879d4d62b7ec3d1bb0fa981ec4d41f63c9d433"
    );
    assert_eq!(
        j_sha,
        "4206216380872e71bca99edeaee99c5325141b02c70e3bc30adac723f372955b"
    );

    fs::write(dir.join("liquid_base_groups.jsonl"), &jsonl).unwrap();
    fs::write(dir.join("liquid_base_groups.bin"), &bin2).unwrap();

    // Missing signature fails closed
    fs::write(
        dir.join("manifest.json"),
        format!(
            "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"pack_id\":\"demo-signed-pack\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"version\":\"0.1.0\"}}"
        ),
    )
    .unwrap();
    assert!(matches!(
        verify_and_load_pack(&dir, None),
        Err(PublicRuntimeError::SignatureInvalid(_))
    ));

    // Write valid RFC 8032 vector-1 signed manifest
    let pk_hex = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    let sig_hex = "164c045d9cc0903c3cd35346174552d76972613c1f2f8737a74e09a8aaa16da38ab270533e94563aee41d7669f9d997d4ee71272838bb77fb1ef85f113dbea0c";
    let signed_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"ed25519_sig_hex\":\"{sig_hex}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\",\"liquid_base_groups.jsonl\":\"{j_sha}\"}},\"pack_id\":\"demo-signed-pack\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &signed_manifest).unwrap();

    let loaded = verify_and_load_pack(&dir, Some(pk_hex)).expect("signed pack must load");
    assert_eq!(loaded.summary.pack_id, "demo-signed-pack");
    assert_eq!(loaded.summary.slice_count, 1);
    assert!(loaded.summary.signature_verified);

    // Inference math check: input [2.0, 4.0] => row0 = 1.0*2 + 0.5*4 = 4.0, row1 = 0.0*2 + (-2.0)*4 = -8.0
    let y = infer_pack(&loaded, &[2.0, 4.0], Some(0), Some("w_proj")).unwrap();
    assert!((y[0] - 4.0).abs() < 1e-9);
    assert!((y[1] + 8.0).abs() < 1e-9);

    // CLI binary checks
    let bin_exe = env!("CARGO_BIN_EXE_augur-public-cli");
    let v_out = Command::new(bin_exe).arg("--version").output().unwrap();
    assert!(v_out.status.success());
    assert!(String::from_utf8_lossy(&v_out.stdout).contains("augur-public-cli 0.2.0"));

    let l_out = Command::new(bin_exe).arg("--license").output().unwrap();
    assert!(l_out.status.success());
    assert!(String::from_utf8_lossy(&l_out.stdout).contains("Version 2.0, January 2004"));
    assert_eq!(l_out.stdout, APACHE_LICENSE_TEXT.as_bytes());

    let verify_out = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert!(verify_out.status.success());
    assert!(String::from_utf8_lossy(&verify_out.stdout).contains("\"signature_verified\":true"));

    // --pubkey-file (hex and raw binary) works, and conflicting --pubkey-hex + --pubkey-file fails closed
    let pk_hex_file = dir.join("release.pub.hex");
    fs::write(&pk_hex_file, format!("{pk_hex}\n")).unwrap();
    let verify_pf_out = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-file",
            pk_hex_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(verify_pf_out.status.success());

    let pk_bin_file = dir.join("release.pub.bin");
    fs::write(&pk_bin_file, decode_hex(pk_hex).unwrap()).unwrap();
    let verify_pfb_out = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-file",
            pk_bin_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(verify_pfb_out.status.success());

    let conflict_flags_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
            "--pubkey-file",
            pk_hex_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(conflict_flags_res.status.code(), Some(2));

    // P1-1: Omitting --pubkey-hex / --pubkey-file MUST fail closed even with self-signed embedded signer_pubkey_hex
    let omit_key_res = Command::new(bin_exe)
        .args(["--verify-pack", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(omit_key_res.status.code(), Some(66));

    let pk2_hex = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c";
    let sig_self_pk2 = "e4a306b0174e9afe114ecc32818a12eb561ba31a9870597958a4e3c997071c010dd148d67215560ae2c0254e211512195aa41dc4ed3a9ff4e2d10abbd5e30f0f";
    let self_signed_pk2_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"ed25519_sig_hex\":\"{sig_self_pk2}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\",\"liquid_base_groups.jsonl\":\"{j_sha}\"}},\"pack_id\":\"self-signed-pk2\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk2_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &self_signed_pk2_manifest).unwrap();
    assert_eq!(
        Command::new(bin_exe)
            .args(["--verify-pack", dir.to_str().unwrap()])
            .output()
            .unwrap()
            .status
            .code(),
        Some(66)
    );
    assert!(Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk2_hex
        ])
        .output()
        .unwrap()
        .status
        .success());

    // P1-1: Conflicting embedded signer_pubkey_hex MUST fail closed even if signature matches --pubkey-hex
    let sig_mismatch_emb = "6d2b7605f0cbc83513aa9b1b4a56305a22ca1bea69fa9be943f691d39de5853db1a10ebfb0bbdfec0171452e58d1327518632bd3e900d6558fbd93d0eab3e304";
    let mismatch_emb_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"ed25519_sig_hex\":\"{sig_mismatch_emb}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\",\"liquid_base_groups.jsonl\":\"{j_sha}\"}},\"pack_id\":\"mismatch-emb\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk2_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &mismatch_emb_manifest).unwrap();
    assert_eq!(
        Command::new(bin_exe)
            .args([
                "--verify-pack",
                dir.to_str().unwrap(),
                "--pubkey-hex",
                pk_hex
            ])
            .output()
            .unwrap()
            .status
            .code(),
        Some(66)
    );

    // P1-1: Pinned roots allow omitting external --pubkey-hex when embedded key matches or is absent
    let sig_no_emb = "f0cbd03abedd47c54231bdf92e8afec6c725de3e8cee9d7aee9af16671592f86dbdac49d1e72e840d4e6417aabd0d9c8d9e22de612076469815520d7cf86440b";
    let no_emb_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"ed25519_sig_hex\":\"{sig_no_emb}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\",\"liquid_base_groups.jsonl\":\"{j_sha}\"}},\"pack_id\":\"demo-no-emb\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &no_emb_manifest).unwrap();
    assert!(matches!(
        verify_and_load_pack_with_roots(&dir, None, &[]),
        Err(PublicRuntimeError::SignatureInvalid(_))
    ));
    let pinned_loaded = verify_and_load_pack_with_roots(&dir, None, &[pk_hex])
        .expect("pinned root key must verify manifest without embedded key");
    assert_eq!(pinned_loaded.summary.pack_id, "demo-no-emb");

    // Restore valid signed manifest for subsequent CLI & write checks
    fs::write(dir.join("manifest.json"), &signed_manifest).unwrap();

    let infer_out = Command::new(bin_exe)
        .args([
            "--infer",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
            "--input",
            "2.0,4.0",
        ])
        .output()
        .unwrap();
    assert!(infer_out.status.success());
    assert!(String::from_utf8_lossy(&infer_out.stdout).contains("[4.0,-8.0]"));

    // P2-2: --out writes file with mode 0o600 under umask 022 (and umask 077) across repeated atomic overwrites
    let out_file = dir.join("infer_result.json");
    for mask in ["022", "077"] {
        for _ in 0..2 {
            let cmd_str = format!("umask {mask} && exec \"$@\"");
            let out_res = Command::new("sh")
                .env_remove("AUGUR_READ_ONLY")
                .args([
                    "-c",
                    &cmd_str,
                    "sh",
                    bin_exe,
                    "--infer",
                    dir.to_str().unwrap(),
                    "--pubkey-hex",
                    pk_hex,
                    "--input",
                    "2.0,4.0",
                    "--out",
                    out_file.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(out_res.status.success());
            let mode = fs::metadata(&out_file).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode, 0o600,
                "output file must have 0o600 permissions under umask {mask}"
            );
        }
    }

    // P2: finite input overflowing to non-finite output (1,1e308) fails closed rc=2 and preserves existing good JSON
    let large_ok_res = Command::new(bin_exe)
        .env_remove("AUGUR_READ_ONLY")
        .args([
            "--infer",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
            "--input",
            "1,1e307",
            "--out",
            out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(large_ok_res.status.success());
    let preserved_good = fs::read(&out_file).unwrap();
    assert!(strict_json_parse(std::str::from_utf8(&preserved_good).unwrap()).is_ok());

    let overflow_res = Command::new(bin_exe)
        .env_remove("AUGUR_READ_ONLY")
        .args([
            "--infer",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
            "--input",
            "1,1e308",
            "--out",
            out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(overflow_res.status.code(), Some(2));
    let overflow_stdout = String::from_utf8_lossy(&overflow_res.stdout);
    assert!(!overflow_stdout.contains("\"status\":\"OK\""));
    assert!(!overflow_stdout.contains("inf"));
    assert_eq!(
        fs::read(&out_file).unwrap(),
        preserved_good,
        "non-finite inference failure must preserve previous good --out file"
    );

    // P2-1: Non-zero AUGUR_READ_ONLY values ("1", "2", "strict", " 0") block --out with rc=64
    let ro_out_path = dir.join("blocked_out.json");
    for bad_gate in ["1", "2", "strict", " 0"] {
        let ro_res = Command::new(bin_exe)
            .env("AUGUR_READ_ONLY", bad_gate)
            .args([
                "--infer",
                dir.to_str().unwrap(),
                "--pubkey-hex",
                pk_hex,
                "--input",
                "2.0,4.0",
                "--out",
                ro_out_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(ro_res.status.code(), Some(64));
        assert!(!ro_out_path.exists());
    }
    // Exact "0" permits --out write
    let allowed_out = dir.join("allowed_zero.json");
    let allow_res = Command::new(bin_exe)
        .env("AUGUR_READ_ONLY", "0")
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
            "--out",
            allowed_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(allow_res.status.success());
    assert!(allowed_out.exists());

    // Symlink pack directory fails closed rc=65
    let link_pack = temp_dir("link_parent").join("sym_pack");
    symlink(&dir, &link_pack).unwrap();
    let sym_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            link_pack.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(sym_res.status.code(), Some(65));

    // Hardlinked bin fails closed rc=65
    let hl_dir = temp_dir("hardlink_pack");
    fs::write(hl_dir.join("manifest.json"), &signed_manifest).unwrap();
    fs::write(hl_dir.join("liquid_base_groups.jsonl"), &jsonl).unwrap();
    fs::hard_link(
        dir.join("liquid_base_groups.bin"),
        hl_dir.join("liquid_base_groups.bin"),
    )
    .unwrap();
    let hl_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            hl_dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(hl_res.status.code(), Some(65));
    let _ = fs::remove_dir_all(&hl_dir);

    // P1-2: Orphaned single-file presence fails closed (rc=3 on missing files_sha256 target, rc=2 on orphan guard)
    let sig_meta_only = "5404bc10d716c675837cb13757c97be66b172c9489a18d9f38e9f006776ce9c92540c66a2a7d4e5b1aa03409be6df9a819a528e76b5c5368ed71d7a175ac6609";
    let meta_only_manifest = format!(
        "{{\"ed25519_sig_hex\":\"{sig_meta_only}\",\"pack_id\":\"meta-only-pack\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk_hex}\",\"version\":\"0.1.0\"}}"
    );
    let orphan_dir = temp_dir("orphan_pack");
    fs::write(orphan_dir.join("manifest.json"), &signed_manifest).unwrap();
    fs::write(orphan_dir.join("liquid_base_groups.jsonl"), &jsonl).unwrap();
    let orphan_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            orphan_dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(orphan_res.status.code(), Some(3));

    fs::write(orphan_dir.join("manifest.json"), &meta_only_manifest).unwrap();
    let orphan_jsonl_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            orphan_dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(orphan_jsonl_res.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&orphan_jsonl_res.stderr).contains("orphaned base-group file"));

    let _ = fs::remove_file(orphan_dir.join("liquid_base_groups.jsonl"));
    fs::write(orphan_dir.join("liquid_base_groups.bin"), &bin2).unwrap();
    let orphan_bin_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            orphan_dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(orphan_bin_res.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&orphan_bin_res.stderr).contains("orphaned base-group file"));
    let _ = fs::remove_dir_all(&orphan_dir);

    // Tampered bin fails closed rc=2
    let mut bad_bin = bin2.clone();
    bad_bin[0] ^= 0x01;
    fs::write(dir.join("liquid_base_groups.bin"), &bad_bin).unwrap();
    let tamper_bin_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(tamper_bin_res.status.code(), Some(2));

    // P1-2: Unbound slice-only manifest (omitting files_sha256) MUST fail closed rc=2
    let sig_hex2 = "7c23671188d1f239ef8831656222c2a6f049c1fb8829c2b2c4a4937646b82acdc4590ed8f56d8e1ec41114a502e4b1d868284b7baa773a95be425d85b36eaa0a";
    let slice_only_manifest = format!(
        "{{\"ed25519_sig_hex\":\"{sig_hex2}\",\"pack_id\":\"slice-only-pack\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &slice_only_manifest).unwrap();
    let slice_unbound_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(slice_unbound_res.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&slice_unbound_res.stderr)
        .contains("missing required liquid_base_groups.jsonl binding"));

    // P1-2: Partial files_sha256 omitting liquid_base_groups.jsonl MUST fail closed rc=2
    fs::write(dir.join("liquid_base_groups.bin"), &bin2).unwrap();
    let sig_partial_files = "9ea34483430ace9404dd3337f3bad0d209ceb60c33a0389610f1fe4234ba14a9d7ac8161bb48603ec57520863e1508189a8974fc7408058c8c671792ddae960e";
    let partial_files_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"ed25519_sig_hex\":\"{sig_partial_files}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\"}},\"pack_id\":\"partial-files-map\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &partial_files_manifest).unwrap();
    assert_eq!(
        Command::new(bin_exe)
            .args([
                "--verify-pack",
                dir.to_str().unwrap(),
                "--pubkey-hex",
                pk_hex
            ])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );

    // P1-2: Conflicting base_groups_bin_sha256 vs files_sha256 MUST fail closed rc=2
    let f_hex_64 = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
    let sig_conflict_bin = "6148f643eca6d446e453ad68a31c7f6abb98f96fd08c905cc7f8643b781e81068b9e575869e61071e3063d541ce2003cc2f00706152abf3c829b9f5ad6b97e00";
    let conflict_bin_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{f_hex_64}\",\"ed25519_sig_hex\":\"{sig_conflict_bin}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\",\"liquid_base_groups.jsonl\":\"{j_sha}\"}},\"pack_id\":\"conflict-bin-sha\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &conflict_bin_manifest).unwrap();
    assert_eq!(
        Command::new(bin_exe)
            .args([
                "--verify-pack",
                dir.to_str().unwrap(),
                "--pubkey-hex",
                pk_hex
            ])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );

    // Signed pack with matching files_sha256 still enforces slice packed_sha256
    let bad_p_sha = "0000000000000000000000000000000000000000000000000000000000000000";
    let bad_jsonl = format!(
        "{{\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"layer_index\":0,\"matrix_name\":\"w_proj\",\"bits\":4,\"group_size\":2,\"rows\":2,\"cols\":2,\"packed_offset\":0,\"packed_bytes\":2,\"scales_offset\":2,\"scales_bytes\":8,\"packed_sha256\":\"{bad_p_sha}\",\"scales_sha256\":\"{s_sha}\"}}\n"
    );
    let j_bad_sha = "434ad4530f993a4c0e3bdc35ef3b21f6c61f6a5b5316c633b907bd97941fa4d6";
    assert_eq!(sha256_hex(bad_jsonl.as_bytes()), j_bad_sha);
    fs::write(dir.join("liquid_base_groups.jsonl"), &bad_jsonl).unwrap();
    let sig_bad_slice = "946cb5fba2e5b74f5a6660f15cad31b8bd2cce39d8d11667769e29a0b3f0f2d5362943f619918f4dcf38273e2d2799c564c2c985962599089b6fd83410d24f0a";
    let bad_slice_manifest = format!(
        "{{\"base_groups_bin_sha256\":\"{bin_sha}\",\"ed25519_sig_hex\":\"{sig_bad_slice}\",\"files_sha256\":{{\"liquid_base_groups.bin\":\"{bin_sha}\",\"liquid_base_groups.jsonl\":\"{j_bad_sha}\"}},\"pack_id\":\"bad-slice-packed\",\"schema\":\"{SCHEMA_LIQUID_BASE_GROUPS}\",\"signer_pubkey_hex\":\"{pk_hex}\",\"version\":\"0.1.0\"}}"
    );
    fs::write(dir.join("manifest.json"), &bad_slice_manifest).unwrap();
    let slice_tamper_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(slice_tamper_res.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&slice_tamper_res.stderr).contains("packed_sha256 mismatch"));

    // Metadata-only pack without slices verifies but --infer rejects 0 slices
    let meta_only_dir = temp_dir("meta_only_pack");
    fs::write(meta_only_dir.join("manifest.json"), &meta_only_manifest).unwrap();
    assert!(Command::new(bin_exe)
        .args([
            "--verify-pack",
            meta_only_dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(
        Command::new(bin_exe)
            .args([
                "--infer",
                meta_only_dir.to_str().unwrap(),
                "--pubkey-hex",
                pk_hex,
                "--input",
                "1.0,2.0",
            ])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );
    let _ = fs::remove_dir_all(&meta_only_dir);

    // Tampered signature fails closed rc=66
    let bad_manifest = signed_manifest.replacen(sig_hex, &format!("{}00", &sig_hex[..126]), 1);
    fs::write(dir.join("manifest.json"), &bad_manifest).unwrap();
    let bad_sig_res = Command::new(bin_exe)
        .args([
            "--verify-pack",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            pk_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(bad_sig_res.status.code(), Some(66));

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(link_pack.parent().unwrap());
}
