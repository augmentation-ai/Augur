// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_mesh_bus::crypto::{
    decode_ed25519_public_key_bytes, ed25519_public_key_from_seed, sha256_bytes, sign_ed25519,
    verify_ed25519, ED25519_L_LE,
};
use augur_mesh_bus::kv_store::{
    compute_prefix_sha, decode_kv_blob, encode_kv_blob, init_store, load_store_index, put_kv,
    verify_and_read_kv,
};
use augur_mesh_bus::peer_log::{
    append_signed_event, load_and_verify_log, register_peer, verify_kv_snapshot_payload,
    EventKind, SignedPeerEvent,
};
use augur_mesh_bus::security::{
    decode_hex, encode_hex, is_readonly_gate, read_regular_nofollow, strict_json_parse,
    write_atomic_0600_nofollow, JsonValue,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn env_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn with_ro_gate<F, R>(enabled: bool, f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = env_lock().lock().unwrap();
    let prev = std::env::var_os("AUG_READONLY_GATE");
    if enabled {
        std::env::set_var("AUG_READONLY_GATE", "1");
    } else {
        std::env::remove_var("AUG_READONLY_GATE");
    }
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    match prev {
        Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
        None => std::env::remove_var("AUG_READONLY_GATE"),
    }
    res.unwrap()
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("augur_mesh_bus_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn add_scalar_l(s: &[u8; 32]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut carry: u16 = 0;
    for i in 0..32 {
        let sum = u16::from(s[i]) + u16::from(ED25519_L_LE[i]) + carry;
        out[i] = (sum & 0xff) as u8;
        carry = sum >> 8;
    }
    out
}

#[test]
fn test_rfc8032_kats_malleability_and_small_order_rejection() {
    // RFC 8032 Section 7.1 TEST 1 (empty message)
    let sk1 = decode_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        .unwrap();
    let pk1_exp =
        decode_hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
            .unwrap();
    let sig1_exp = decode_hex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
         5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    )
    .unwrap();
    let sk1_arr: [u8; 32] = sk1.try_into().unwrap();
    assert_eq!(ed25519_public_key_from_seed(&sk1_arr).as_slice(), pk1_exp.as_slice());
    let sig1 = sign_ed25519(&sk1_arr, b"");
    assert_eq!(sig1.as_slice(), sig1_exp.as_slice());
    verify_ed25519(&pk1_exp, b"", &sig1).unwrap();

    // RFC 8032 Section 7.1 TEST 2 (1-byte 0x72)
    let sk2: [u8; 32] =
        decode_hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
            .unwrap()
            .try_into()
            .unwrap();
    let pk2_exp =
        decode_hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
            .unwrap();
    let sig2_exp = decode_hex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
         085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    )
    .unwrap();
    assert_eq!(ed25519_public_key_from_seed(&sk2).as_slice(), pk2_exp.as_slice());
    let sig2 = sign_ed25519(&sk2, &[0x72]);
    assert_eq!(sig2.as_slice(), sig2_exp.as_slice());
    verify_ed25519(&pk2_exp, &[0x72], &sig2).unwrap();

    // RFC 8032 Section 7.1 TEST 3 (2-byte 0xaf82)
    let sk3: [u8; 32] =
        decode_hex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
            .unwrap()
            .try_into()
            .unwrap();
    let pk3_exp =
        decode_hex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
            .unwrap();
    let sig3_exp = decode_hex(
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
         18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    )
    .unwrap();
    assert_eq!(ed25519_public_key_from_seed(&sk3).as_slice(), pk3_exp.as_slice());
    let sig3 = sign_ed25519(&sk3, &[0xaf, 0x82]);
    assert_eq!(sig3.as_slice(), sig3_exp.as_slice());
    verify_ed25519(&pk3_exp, &[0xaf, 0x82], &sig3).unwrap();

    // Tampered message & signature fail closed rc=65
    let err_msg = verify_ed25519(&pk3_exp, &[0xaf, 0x83], &sig3).unwrap_err();
    assert_eq!(err_msg.exit_code(), 65);
    let mut flipped_sig = sig3;
    flipped_sig[0] ^= 0x01;
    assert_eq!(
        verify_ed25519(&pk3_exp, &[0xaf, 0x82], &flipped_sig)
            .unwrap_err()
            .exit_code(),
        65
    );

    // Malleable scalar S + L must fail closed rc=65 even though it doesn't wrap p
    // Choose message/key where S < 2^255 - L, or verify S + L >= L check explicitly:
    let mut s_raw = [0u8; 32];
    s_raw.copy_from_slice(&sig1[32..64]);
    let s_plus_l = add_scalar_l(&s_raw);
    let mut sig1_mall = sig1;
    sig1_mall[32..64].copy_from_slice(&s_plus_l);
    assert_eq!(
        verify_ed25519(&pk1_exp, b"", &sig1_mall)
            .unwrap_err()
            .exit_code(),
        65
    );

    // Identity / small-order public keys rejected fail-closed rc=65
    let mut id_pk = [0u8; 32];
    id_pk[0] = 1;
    assert_eq!(
        decode_ed25519_public_key_bytes(&id_pk)
            .unwrap_err()
            .exit_code(),
        65
    );
}

#[test]
fn test_kv_store_roundtrip_lru_budget_and_tamper_refusals() {
    let tmp = TempDir::new("kv");
    let store = tmp.path.join("kv_store");
    let model_a = "a".repeat(64);
    let model_b = "b".repeat(64);
    let model_bytes_a: [u8; 32] = decode_hex(&model_a).unwrap().try_into().unwrap();

    with_ro_gate(false, || {
        // 3 tokens = 12 bytes + 60 hdr + 32 trailer + payload(16) = 120 bytes per blob
        // Budget 260 fits 2 blobs (240 bytes) cleanly, forces eviction on 3rd.
        init_store(&store, 260).unwrap();

        let p1 = b"0123456789abcdef";
        let p2 = b"fedcba9876543210";
        let p3 = b"aaaaaaaaaaaaaaaa";

        let r1 = put_kv(&store, None, &model_a, &[1, 2, 3], p1).unwrap();
        assert_eq!(r1.blob_bytes, 120);
        assert_eq!(r1.total_bytes_used, 120);
        assert!(r1.evicted_prefixes.is_empty());

        let r2 = put_kv(&store, None, &model_a, &[4, 5, 6], p2).unwrap();
        assert_eq!(r2.total_bytes_used, 240);
        assert!(r2.evicted_prefixes.is_empty());

        // Touch r1 via writable get so r2 becomes the LRU victim!
        let got1 = verify_and_read_kv(&store, &r1.prefix_sha, &model_a, &[1, 2, 3], true).unwrap();
        assert_eq!(got1.payload, p1);

        // Insert r3 -> must evict r2 (oldest LRU), keeping total_bytes <= 260
        let r3 = put_kv(&store, None, &model_a, &[7, 8, 9], p3).unwrap();
        assert_eq!(r3.evicted_prefixes, vec![r2.prefix_sha.clone()]);
        assert_eq!(r3.total_bytes_used, 240);
        assert!(load_store_index(&store).unwrap().total_bytes() <= 260);
        assert!(!store.join("blobs").join(&r2.blob_file).exists());

        // Single oversized blob (> max_bytes) refuses rc=65 WITHOUT evicting r1 or r3
        let big = vec![0x55u8; 200];
        let err_big = put_kv(&store, None, &model_a, &[10], &big).unwrap_err();
        assert_eq!(err_big.exit_code(), 65);
        assert_eq!(load_store_index(&store).unwrap().entries.len(), 2);

        // Model mismatch & token mismatch refuse rc=65
        assert_eq!(
            verify_and_read_kv(&store, &r1.prefix_sha, &model_b, &[1, 2, 3], false)
                .unwrap_err()
                .exit_code(),
            65
        );
        assert_eq!(
            verify_and_read_kv(&store, &r1.prefix_sha, &model_a, &[1, 2, 99], false)
                .unwrap_err()
                .exit_code(),
            65
        );

        // Verify exact prefix_sha formula matches
        assert_eq!(
            compute_prefix_sha(&model_bytes_a, &[1, 2, 3]).unwrap(),
            r1.prefix_sha
        );

        // Permissions on index & blobs must be 0600 even under permissive umask
        let idx_mode = fs::metadata(store.join("index.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(idx_mode, 0o600);
        let blob_mode = fs::metadata(store.join("blobs").join(&r1.blob_file))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(blob_mode, 0o600);

        // Standalone blob SHA-256 trailer check catches payload & trailer bitflips (kills M03)
        let mut raw_standalone = encode_kv_blob(&model_bytes_a, &[1, 2, 3], b"standalone-test").unwrap();
        assert!(decode_kv_blob(&raw_standalone).is_ok());
        let last = raw_standalone.len() - 1;
        raw_standalone[last] ^= 0x01;
        assert_eq!(decode_kv_blob(&raw_standalone).unwrap_err().exit_code(), 65);

        // Corrupt a byte in r3 blob on disk -> fail closed rc=65
        let r3_path = store.join("blobs").join(&r3.blob_file);
        let mut raw = fs::read(&r3_path).unwrap();
        raw[75] ^= 0xff;
        fs::write(&r3_path, raw).unwrap();
        assert_eq!(
            verify_and_read_kv(&store, &r3.prefix_sha, &model_a, &[7, 8, 9], false)
                .unwrap_err()
                .exit_code(),
            65
        );
    });

    // Under AUG_READONLY_GATE=1: verified read of untouched r1 works, while put_kv fails rc=64
    with_ro_gate(true, || {
        assert!(is_readonly_gate());
        assert_eq!(verify_and_read_kv(&store, "", "", &[], true).unwrap_err().exit_code(), 64);
        let got_ro = verify_and_read_kv(
            &store,
            &compute_prefix_sha(&model_bytes_a, &[1, 2, 3]).unwrap(),
            &model_a,
            &[1, 2, 3],
            false,
        )
        .unwrap();
        assert_eq!(got_ro.payload, b"0123456789abcdef");

        let e_put = put_kv(&store, None, &model_a, &[99], b"blocked").unwrap_err();
        assert_eq!(e_put.exit_code(), 64);
    });
}

#[test]
fn test_peer_events_all_kinds_replay_tamper_and_hash_chain() {
    let tmp = TempDir::new("bus");
    let bus = tmp.path.join("mesh_bus");
    let store = tmp.path.join("kv_store");
    let seed_a: [u8; 32] =
        decode_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            .unwrap()
            .try_into()
            .unwrap();
    let seed_b: [u8; 32] =
        decode_hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
            .unwrap()
            .try_into()
            .unwrap();
    let pub_a_hex = encode_hex(&ed25519_public_key_from_seed(&seed_a));
    let model_a = "c".repeat(64);

    let (ev1, ev2, ev3, ev4) = with_ro_gate(false, || {
        register_peer(&bus, "peer-alpha", &pub_a_hex).unwrap();
        init_store(&store, 4096).unwrap();
        let put = put_kv(&store, None, &model_a, &[10, 20], b"kv-state-v1").unwrap();

        let mut p_kv = BTreeMap::new();
        p_kv.insert("prefix_sha".to_string(), JsonValue::Str(put.prefix_sha));
        p_kv.insert("model_sha256".to_string(), JsonValue::Str(model_a.clone()));
        p_kv.insert(
            "token_ids".to_string(),
            JsonValue::Array(vec![JsonValue::Int(10), JsonValue::Int(20)]),
        );
        p_kv.insert(
            "blob_payload_sha256".to_string(),
            JsonValue::Str(put.payload_sha256),
        );
        let ev1 = SignedPeerEvent::sign_new(
            &seed_a,
            "peer-alpha",
            1,
            EventKind::KvSnapshot,
            now_ns(),
            p_kv,
        )
        .unwrap();
        append_signed_event(&bus, &ev1).unwrap();
        verify_kv_snapshot_payload(&store, &ev1).unwrap();

        let mut p_sk = BTreeMap::new();
        p_sk.insert("skill_id".to_string(), JsonValue::Str("rust-kv".to_string()));
        let ev2 = SignedPeerEvent::sign_new(
            &seed_a,
            "peer-alpha",
            2,
            EventKind::SkillDelta,
            now_ns(),
            p_sk,
        )
        .unwrap();
        append_signed_event(&bus, &ev2).unwrap();

        let mut p_doc = BTreeMap::new();
        p_doc.insert("docset".to_string(), JsonValue::Str("ds-01".to_string()));
        let ev3 = SignedPeerEvent::sign_new(
            &seed_a,
            "peer-alpha",
            3,
            EventKind::DocsetAttach,
            now_ns(),
            p_doc,
        )
        .unwrap();
        append_signed_event(&bus, &ev3).unwrap();

        let mut p_shard = BTreeMap::new();
        p_shard.insert("shard_id".to_string(), JsonValue::Int(7));
        let ev4 = SignedPeerEvent::sign_new(
            &seed_a,
            "peer-alpha",
            4,
            EventKind::ComputeShardReady,
            now_ns(),
            p_shard,
        )
        .unwrap();
        append_signed_event(&bus, &ev4).unwrap();

        // Unknown peer must fail closed rc=65
        let ev_unknown = SignedPeerEvent::sign_new(
            &seed_b,
            "rogue-peer",
            1,
            EventKind::SkillDelta,
            now_ns(),
            BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(append_signed_event(&bus, &ev_unknown).unwrap_err().exit_code(), 65);

        // Key mismatch (peer-alpha signed with seed_b) fails closed rc=65
        let ev_impostor = SignedPeerEvent::sign_new(
            &seed_b,
            "peer-alpha",
            5,
            EventKind::SkillDelta,
            now_ns(),
            BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(append_signed_event(&bus, &ev_impostor).unwrap_err().exit_code(), 65);

        // Replay seq=4 and stale seq=2 fail closed rc=65
        assert_eq!(append_signed_event(&bus, &ev4).unwrap_err().exit_code(), 65);
        assert_eq!(append_signed_event(&bus, &ev2).unwrap_err().exit_code(), 65);

        // Tampered event payload_sha256 / signature fails closed rc=65
        let mut ev_tamper = SignedPeerEvent::sign_new(
            &seed_a,
            "peer-alpha",
            5,
            EventKind::SkillDelta,
            now_ns(),
            BTreeMap::new(),
        )
        .unwrap();
        ev_tamper.timestamp_ns += 1;
        assert_eq!(append_signed_event(&bus, &ev_tamper).unwrap_err().exit_code(), 65);

        // Malleable S + L fails closed rc=65
        let ev_mall_src = SignedPeerEvent::sign_new(
            &seed_a,
            "peer-alpha",
            5,
            EventKind::SkillDelta,
            now_ns(),
            BTreeMap::new(),
        )
        .unwrap();
        let sig_bytes = decode_hex(&ev_mall_src.signature_hex).unwrap();
        let s_arr: [u8; 32] = sig_bytes[32..64].try_into().unwrap();
        let mut mall_sig = sig_bytes.clone();
        mall_sig[32..64].copy_from_slice(&add_scalar_l(&s_arr));
        let mut ev_mall = ev_mall_src;
        ev_mall.signature_hex = encode_hex(&mall_sig);
        assert_eq!(append_signed_event(&bus, &ev_mall).unwrap_err().exit_code(), 65);

        // Unknown event kind fails closed rc=65
        assert_eq!(
            EventKind::parse("memory_organize").unwrap_err().exit_code(),
            65
        );

        (ev1, ev2, ev3, ev4)
    });
    let _ = (ev2, ev3, ev4);

    // Read-only full log + kv_snapshot verification passes under AUG_READONLY_GATE=1
    with_ro_gate(true, || {
        let (_, entries, state) = load_and_verify_log(&bus).unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(state.entry_count, 4);
        verify_kv_snapshot_payload(&store, &ev1).unwrap();
    });

    // Tampering a line in events.jsonl fails closed rc=65
    let log_path = bus.join("events.jsonl");
    let orig_log = fs::read_to_string(&log_path).unwrap();
    let tampered_log = orig_log.replacen("\"skill_id\":\"rust-kv\"", "\"skill_id\":\"evil-kv\"", 1);
    fs::write(&log_path, tampered_log).unwrap();
    assert_eq!(load_and_verify_log(&bus).unwrap_err().exit_code(), 65);

    // Restoring and flipping log_state.head_entry_sha256 also fails closed rc=65
    fs::write(&log_path, orig_log).unwrap();
    let st_path = bus.join("log_state.json");
    let orig_st = fs::read_to_string(&st_path).unwrap();
    let bad_st = orig_st.replacen("1", "9", 1);
    fs::write(&st_path, bad_st).unwrap();
    assert_eq!(load_and_verify_log(&bus).unwrap_err().exit_code(), 65);
    fs::write(&st_path, orig_st).unwrap();
    assert_eq!(load_and_verify_log(&bus).unwrap().2.entry_count, 4);
}

#[test]
fn test_security_symlinks_traversal_hardlink_and_isolation_boundaries() {
    let tmp = TempDir::new("sec");
    let real_file = tmp.path.join("real.txt");
    let link_file = tmp.path.join("link.txt");
    let hard_file = tmp.path.join("hard.txt");
    let link_dir = tmp.path.join("link_dir");
    fs::write(&real_file, b"hello").unwrap();
    symlink(&real_file, &link_file).unwrap();
    fs::hard_link(&real_file, &hard_file).unwrap();
    symlink(&tmp.path, &link_dir).unwrap();

    // Symlink file & ancestor dir & hardlink & '..' traversal must refuse rc=65
    assert_eq!(
        read_regular_nofollow(&link_file, 1024)
            .unwrap_err()
            .exit_code(),
        65
    );
    assert_eq!(
        read_regular_nofollow(&hard_file, 1024)
            .unwrap_err()
            .exit_code(),
        65
    );
    assert_eq!(
        read_regular_nofollow(&link_dir.join("real.txt"), 1024)
            .unwrap_err()
            .exit_code(),
        65
    );
    assert_eq!(
        read_regular_nofollow(&tmp.path.join("../sec_other/x"), 1024)
            .unwrap_err()
            .exit_code(),
        65
    );

    with_ro_gate(false, || {
        // Forbidden factory board.jsonl and live memory store paths refuse rc=65
        assert_eq!(
            write_atomic_0600_nofollow(Path::new("/tmp/fake/aug-bus/board.jsonl"), b"x")
                .unwrap_err()
                .exit_code(),
            65
        );
        assert_eq!(
            write_atomic_0600_nofollow(Path::new("/tmp/other/board.jsonl"), b"x")
                .unwrap_err()
                .exit_code(),
            65
        );
        assert_eq!(
            write_atomic_0600_nofollow(
                Path::new("/tmp/aug-bus/live-store/evil"),
                b"x"
            )
            .unwrap_err()
            .exit_code(),
            65
        );
        assert_eq!(
            write_atomic_0600_nofollow(&link_dir.join("escaped.txt"), b"x")
                .unwrap_err()
                .exit_code(),
            65
        );
    });
}

#[test]
fn test_cli_end_to_end_and_readonly_gate_64() {
    let bin = env!("CARGO_BIN_EXE_augur-mesh-bus");
    let tmp = TempDir::new("cli");
    let seed_p = tmp.path.join("peer.seed");
    let pub_p = tmp.path.join("peer.pub");
    let store = tmp.path.join("kv");
    let bus = tmp.path.join("bus");
    let in_blob = tmp.path.join("blob.bin");
    let out_blob = tmp.path.join("out.bin");
    let ev_file = tmp.path.join("ev1.json");
    let model = "d".repeat(64);
    fs::write(&in_blob, b"kv-prefix-binary-payload-xyz").unwrap();

    let run = |args: &[&str], ro: bool| {
        let mut cmd = Command::new(bin);
        cmd.args(args);
        if ro {
            cmd.env("AUG_READONLY_GATE", "1");
        } else {
            cmd.env_remove("AUG_READONLY_GATE");
        }
        cmd.output().unwrap()
    };

    // health works under AUG_READONLY_GATE=1
    let h = run(&["health", "--json"], true);
    assert_eq!(h.status.code(), Some(0));
    let hv = strict_json_parse(std::str::from_utf8(&h.stdout).unwrap()).unwrap();
    assert_eq!(
        hv.as_object()
            .unwrap()
            .get("external_crates")
            .and_then(JsonValue::as_u64),
        Some(0)
    );

    // ALL write ops fail closed with rc=64 under AUG_READONLY_GATE=1
    assert_eq!(
        run(
            &[
                "keygen",
                "--out-seed-hex",
                seed_p.to_str().unwrap(),
                "--out-pub-hex",
                pub_p.to_str().unwrap()
            ],
            true
        )
        .status
        .code(),
        Some(64)
    );
    assert_eq!(
        run(
            &["kv", "init", "--store-dir", store.to_str().unwrap(), "--max-bytes", "1024"],
            true
        )
        .status
        .code(),
        Some(64)
    );
    assert_eq!(
        run(
            &[
                "kv",
                "put",
                "--store-dir",
                store.to_str().unwrap(),
                "--model-sha256",
                &model,
                "--tokens",
                "1,2,3",
                "--in-file",
                in_blob.to_str().unwrap()
            ],
            true
        )
        .status
        .code(),
        Some(64)
    );
    assert_eq!(
        run(
            &[
                "peer",
                "register",
                "--bus-dir",
                bus.to_str().unwrap(),
                "--peer-id",
                "node-1",
                "--pubkey-hex",
                &"e".repeat(64)
            ],
            true
        )
        .status
        .code(),
        Some(64)
    );

    // Writable CLI E2E flow
    assert_eq!(
        run(
            &[
                "keygen",
                "--out-seed-hex",
                seed_p.to_str().unwrap(),
                "--out-pub-hex",
                pub_p.to_str().unwrap(),
            ],
            false
        )
        .status
        .code(),
        Some(0)
    );
    let pub_hex = fs::read_to_string(&pub_p).unwrap().trim().to_string();

    assert_eq!(
        run(
            &[
                "kv",
                "init",
                "--store-dir",
                store.to_str().unwrap(),
                "--max-bytes",
                "1024"
            ],
            false
        )
        .status
        .code(),
        Some(0)
    );
    let put_out = run(
        &[
            "kv",
            "put",
            "--store-dir",
            store.to_str().unwrap(),
            "--model-sha256",
            &model,
            "--tokens",
            "11,22,33",
            "--in-file",
            in_blob.to_str().unwrap(),
            "--json",
        ],
        false,
    );
    assert_eq!(put_out.status.code(), Some(0));
    let put_v = strict_json_parse(std::str::from_utf8(&put_out.stdout).unwrap()).unwrap();
    let prefix_sha = put_v
        .as_object()
        .unwrap()
        .get("prefix_sha")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_string();
    let payload_sha = encode_hex(&sha256_bytes(b"kv-prefix-binary-payload-xyz"));

    // Read-only kv verify & get (no --out-file) work under AUG_READONLY_GATE=1
    assert_eq!(
        run(
            &[
                "kv",
                "verify",
                "--store-dir",
                store.to_str().unwrap(),
                "--prefix-sha",
                &prefix_sha,
                "--model-sha256",
                &model,
                "--tokens",
                "11,22,33"
            ],
            true
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run(
            &[
                "kv",
                "get",
                "--store-dir",
                store.to_str().unwrap(),
                "--prefix-sha",
                &prefix_sha,
                "--model-sha256",
                &model,
                "--tokens",
                "11,22,33",
                "--out-file",
                out_blob.to_str().unwrap()
            ],
            true
        )
        .status
        .code(),
        Some(64)
    );
    assert_eq!(
        run(
            &[
                "kv",
                "get",
                "--store-dir",
                store.to_str().unwrap(),
                "--prefix-sha",
                &prefix_sha,
                "--model-sha256",
                &model,
                "--tokens",
                "11,22,33",
                "--out-file",
                out_blob.to_str().unwrap()
            ],
            false
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(fs::read(&out_blob).unwrap(), b"kv-prefix-binary-payload-xyz");

    assert_eq!(
        run(
            &[
                "peer",
                "register",
                "--bus-dir",
                bus.to_str().unwrap(),
                "--peer-id",
                "node-1",
                "--pubkey-hex",
                &pub_hex
            ],
            false
        )
        .status
        .code(),
        Some(0)
    );

    let payload_str = format!(
        "{{\"prefix_sha\":\"{prefix_sha}\",\"model_sha256\":\"{model}\",\"token_ids\":[11,22,33],\"blob_payload_sha256\":\"{payload_sha}\"}}"
    );
    assert_eq!(
        run(
            &[
                "event",
                "sign",
                "--peer-id",
                "node-1",
                "--seq",
                "1",
                "--kind",
                "kv_snapshot",
                "--seed-hex-file",
                seed_p.to_str().unwrap(),
                "--payload-json",
                &payload_str,
                "--out-file",
                ev_file.to_str().unwrap()
            ],
            true
        )
        .status
        .code(),
        Some(64)
    );
    assert_eq!(
        run(
            &[
                "event",
                "sign",
                "--peer-id",
                "node-1",
                "--seq",
                "1",
                "--kind",
                "kv_snapshot",
                "--seed-hex-file",
                seed_p.to_str().unwrap(),
                "--payload-json",
                &payload_str,
                "--out-file",
                ev_file.to_str().unwrap()
            ],
            false
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run(
            &[
                "event",
                "append",
                "--bus-dir",
                bus.to_str().unwrap(),
                "--event-file",
                ev_file.to_str().unwrap()
            ],
            true
        )
        .status
        .code(),
        Some(64)
    );
    assert_eq!(
        run(
            &[
                "event",
                "append",
                "--bus-dir",
                bus.to_str().unwrap(),
                "--event-file",
                ev_file.to_str().unwrap()
            ],
            false
        )
        .status
        .code(),
        Some(0)
    );
    // Replay blocked rc=65
    assert_eq!(
        run(
            &[
                "event",
                "append",
                "--bus-dir",
                bus.to_str().unwrap(),
                "--event-file",
                ev_file.to_str().unwrap()
            ],
            false
        )
        .status
        .code(),
        Some(65)
    );
    // Read-only event verify against kv store passes under AUG_READONLY_GATE=1
    assert_eq!(
        run(
            &[
                "event",
                "verify",
                "--bus-dir",
                bus.to_str().unwrap(),
                "--store-dir",
                store.to_str().unwrap()
            ],
            true
        )
        .status
        .code(),
        Some(0)
    );
}

#[test]
fn test_review_01_fixes_isolation_locking_rollback_rereg_and_snapshot_schema() {
    let bin = env!("CARGO_BIN_EXE_augur-mesh-bus");
    let tmp = TempDir::new("rev01");

    // 1. Carbon P1-1: bare relative output filenames work; relative paths in forbidden dirs & symlink PWD fail rc=65
    let cwd_bare = tmp.path.join("cwd_bare");
    fs::create_dir_all(&cwd_bare).unwrap();
    let k_bare = Command::new(bin)
        .current_dir(&cwd_bare)
        .env("PWD", &cwd_bare)
        .env_remove("AUG_READONLY_GATE")
        .args(["keygen", "--out-seed-hex", "peer.seed", "--out-pub-hex", "peer.pub"])
        .output()
        .unwrap();
    assert_eq!(k_bare.status.code(), Some(0));
    assert!(cwd_bare.join("peer.seed").is_file());
    assert!(cwd_bare.join("peer.pub").is_file());

    let pub_a = fs::read_to_string(cwd_bare.join("peer.pub")).unwrap().trim().to_string();

    let fake_aug_bus = tmp.path.join("custom/aug-bus");
    fs::create_dir_all(&fake_aug_bus).unwrap();
    let r_augbus = Command::new(bin)
        .current_dir(&fake_aug_bus)
        .env("PWD", &fake_aug_bus)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "peer",
            "register",
            "--bus-dir",
            ".",
            "--peer-id",
            "rogue",
            "--pubkey-hex",
            &pub_a,
        ])
        .output()
        .unwrap();
    assert_eq!(r_augbus.status.code(), Some(65));

    let fake_mem = tmp.path.join("mn/custom-protected-store/db");
    fs::create_dir_all(&fake_mem).unwrap();
    let r_mem = Command::new(bin)
        .current_dir(&fake_mem)
        .env("PWD", &fake_mem)
        .env("AUGUR_EXTRA_FORBIDDEN_STORE_FRAGMENTS", "custom-protected-store")
        .env_remove("AUG_READONLY_GATE")
        .args(["kv", "init", "--store-dir", ".", "--max-bytes", "1024"])
        .output()
        .unwrap();
    assert_eq!(r_mem.status.code(), Some(65));

    let real_t = tmp.path.join("real_target");
    let sym_pwd = tmp.path.join("sym_pwd");
    fs::create_dir_all(&real_t).unwrap();
    symlink(&real_t, &sym_pwd).unwrap();
    let r_sym = Command::new(bin)
        .current_dir(&real_t)
        .env("PWD", &sym_pwd)
        .env_remove("AUG_READONLY_GATE")
        .args(["kv", "init", "--store-dir", "./kv", "--max-bytes", "1024"])
        .output()
        .unwrap();
    assert_eq!(r_sym.status.code(), Some(65));

    // 2. Carbon P1-2 + Astra P1-3: Failed index.json commit does NOT delete victim blob
    let store_b = tmp.path.join("kv_torn");
    let model = "a".repeat(64);
    let payload_file = tmp.path.join("p16.bin");
    fs::write(&payload_file, b"0123456789abcdef").unwrap();
    assert_eq!(
        Command::new(bin)
            .env_remove("AUG_READONLY_GATE")
            .args(["kv", "init", "--store-dir", store_b.to_str().unwrap(), "--max-bytes", "260"])
            .status()
            .unwrap()
            .code(),
        Some(0)
    );
    let p1_out = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "kv",
            "put",
            "--store-dir",
            store_b.to_str().unwrap(),
            "--model-sha256",
            &model,
            "--tokens",
            "1,2,3",
            "--in-file",
            payload_file.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(p1_out.status.code(), Some(0));
    let p1_sha = strict_json_parse(std::str::from_utf8(&p1_out.stdout).unwrap())
        .unwrap()
        .as_object()
        .unwrap()
        .get("prefix_sha")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_string();
    assert_eq!(
        Command::new(bin)
            .env_remove("AUG_READONLY_GATE")
            .args([
                "kv",
                "put",
                "--store-dir",
                store_b.to_str().unwrap(),
                "--model-sha256",
                &model,
                "--tokens",
                "4,5,6",
                "--in-file",
                payload_file.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .code(),
        Some(0)
    );
    fs::set_permissions(&store_b, fs::Permissions::from_mode(0o555)).unwrap();
    let fail_put = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "kv",
            "put",
            "--store-dir",
            store_b.to_str().unwrap(),
            "--model-sha256",
            &model,
            "--tokens",
            "7,8,9",
            "--in-file",
            payload_file.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    fs::set_permissions(&store_b, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(!fail_put.success());
    // Victim p1_sha must still be present & verified, and no orphan files left
    assert_eq!(
        Command::new(bin)
            .env("AUG_READONLY_GATE", "1")
            .args([
                "kv",
                "verify",
                "--store-dir",
                store_b.to_str().unwrap(),
                "--prefix-sha",
                &p1_sha,
                "--model-sha256",
                &model,
                "--tokens",
                "1,2,3",
            ])
            .status()
            .unwrap()
            .code(),
        Some(0)
    );
    assert_eq!(fs::read_dir(store_b.join("blobs")).unwrap().count(), 2);

    // 3. Astra P1-1 & P1-2: Concurrent KV puts never exceed budget, concurrent peer appends never drop events
    let conc_store = tmp.path.join("conc_store");
    let big_file = tmp.path.join("big.bin");
    fs::write(&big_file, vec![0x42u8; 65536]).unwrap();
    assert_eq!(
        Command::new(bin)
            .env_remove("AUG_READONLY_GATE")
            .args([
                "kv",
                "init",
                "--store-dir",
                conc_store.to_str().unwrap(),
                "--max-bytes",
                "65700",
            ])
            .status()
            .unwrap()
            .code(),
        Some(0)
    );
    let c1 = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "kv",
            "put",
            "--store-dir",
            conc_store.to_str().unwrap(),
            "--model-sha256",
            &model,
            "--tokens",
            "1",
            "--in-file",
            big_file.to_str().unwrap(),
        ])
        .spawn()
        .unwrap();
    let c2 = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args([
            "kv",
            "put",
            "--store-dir",
            conc_store.to_str().unwrap(),
            "--model-sha256",
            &model,
            "--tokens",
            "2",
            "--in-file",
            big_file.to_str().unwrap(),
        ])
        .spawn()
        .unwrap();
    assert!(c1.wait_with_output().unwrap().status.success());
    assert!(c2.wait_with_output().unwrap().status.success());
    let conc_idx = load_store_index(&conc_store).unwrap();
    assert_eq!(conc_idx.entries.len(), 1);
    assert!(conc_idx.total_bytes() <= 65700);
    assert_eq!(fs::read_dir(conc_store.join("blobs")).unwrap().count(), 1);

    // 4. Astra P2-1 & P1-1: Conflicting peer re-registration refused rc=65; concurrent appends preserved
    let conc_bus = tmp.path.join("conc_bus");
    let seed_a: [u8; 32] =
        decode_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            .unwrap()
            .try_into()
            .unwrap();
    let seed_b: [u8; 32] =
        decode_hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
            .unwrap()
            .try_into()
            .unwrap();
    let pk_a = encode_hex(&ed25519_public_key_from_seed(&seed_a));
    let pk_b = encode_hex(&ed25519_public_key_from_seed(&seed_b));
    with_ro_gate(false, || {
        // Idempotent same-key re-registration allowed, conflicting pubkey rejected rc=65
        register_peer(&conc_bus, "alpha", &pk_a).unwrap();
        register_peer(&conc_bus, "alpha", &pk_a).unwrap();
        assert_eq!(register_peer(&conc_bus, "alpha", &pk_b).unwrap_err().exit_code(), 65);
        register_peer(&conc_bus, "beta", &pk_b).unwrap();

        // 5. Carbon P2-1: Invalid kv_snapshot schemas rejected rc=65
        assert_eq!(
            SignedPeerEvent::sign_new(&seed_a, "alpha", 1, EventKind::KvSnapshot, 100, BTreeMap::new())
                .unwrap_err()
                .exit_code(),
            65
        );
        let mut bad_snap = BTreeMap::new();
        bad_snap.insert("prefix_sha".to_string(), JsonValue::Str(p1_sha.clone()));
        bad_snap.insert("model_sha256".to_string(), JsonValue::Str(model.clone()));
        bad_snap.insert("token_ids".to_string(), JsonValue::Array(vec![JsonValue::Int(1)]));
        bad_snap.insert("blob_payload_sha256".to_string(), JsonValue::Int(12345));
        assert_eq!(
            SignedPeerEvent::sign_new(&seed_a, "alpha", 1, EventKind::KvSnapshot, 100, bad_snap)
                .unwrap_err()
                .exit_code(),
            65
        );
    });

    let ev_a_path = tmp.path.join("ev_a.json");
    let ev_b_path = tmp.path.join("ev_b.json");
    let ev_a = SignedPeerEvent::sign_new(&seed_a, "alpha", 1, EventKind::SkillDelta, now_ns(), BTreeMap::new()).unwrap();
    let ev_b = SignedPeerEvent::sign_new(&seed_b, "beta", 1, EventKind::DocsetAttach, now_ns(), BTreeMap::new()).unwrap();
    fs::write(&ev_a_path, format!("{}\n", ev_a.to_json().to_canonical_json())).unwrap();
    fs::write(&ev_b_path, format!("{}\n", ev_b.to_json().to_canonical_json())).unwrap();
    let b1 = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["event", "append", "--bus-dir", conc_bus.to_str().unwrap(), "--event-file", ev_a_path.to_str().unwrap()])
        .spawn()
        .unwrap();
    let b2 = Command::new(bin)
        .env_remove("AUG_READONLY_GATE")
        .args(["event", "append", "--bus-dir", conc_bus.to_str().unwrap(), "--event-file", ev_b_path.to_str().unwrap()])
        .spawn()
        .unwrap();
    assert!(b1.wait_with_output().unwrap().status.success());
    assert!(b2.wait_with_output().unwrap().status.success());
    let (_, entries, state) = load_and_verify_log(&conc_bus).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(state.entry_count, 2);
}

#[test]
fn test_crash_restart_recovery_03() {
    let tmp = TempDir::new("crash03");
    let bus = tmp.path.join("bus");
    let seed: [u8; 32] =
        decode_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            .unwrap()
            .try_into()
            .unwrap();
    let pk = encode_hex(&ed25519_public_key_from_seed(&seed));

    with_ro_gate(false, || {
        register_peer(&bus, "alpha", &pk).unwrap();
        let ev1 = SignedPeerEvent::sign_new(&seed, "alpha", 1, EventKind::SkillDelta, now_ns(), BTreeMap::new()).unwrap();
        let ev2 = SignedPeerEvent::sign_new(&seed, "alpha", 2, EventKind::SkillDelta, now_ns(), BTreeMap::new()).unwrap();
        let ev3 = SignedPeerEvent::sign_new(&seed, "alpha", 3, EventKind::SkillDelta, now_ns(), BTreeMap::new()).unwrap();
        append_signed_event(&bus, &ev1).unwrap();
        // Save committed log_state.json at entry 1, append entry 2 cleanly, then restore log_state.json to 1 (simulating stop after events.jsonl rename)
        let st_1 = fs::read(bus.join("log_state.json")).unwrap();
        append_signed_event(&bus, &ev2).unwrap();
        fs::write(bus.join("log_state.json"), &st_1).unwrap();

        // P1-1: verify recovers valid lagging chain read-only, retry of seq=2 refuses rc=65 after reconciling, seq=3 succeeds
        let (_, entries_ro, state_ro) = load_and_verify_log(&bus).unwrap();
        assert_eq!(entries_ro.len(), 2);
        assert_eq!(state_ro.entry_count, 2);
        assert_eq!(append_signed_event(&bus, &ev2).unwrap_err().exit_code(), 65);
        append_signed_event(&bus, &ev3).unwrap();
        assert_eq!(load_and_verify_log(&bus).unwrap().1.len(), 3);

        // Stale log_state lagging by >=2 entries must fail closed rc=65
        let st_3 = fs::read(bus.join("log_state.json")).unwrap();
        fs::write(bus.join("log_state.json"), &st_1).unwrap();
        assert_eq!(load_and_verify_log(&bus).unwrap_err().exit_code(), 65);
        fs::write(bus.join("log_state.json"), &st_3).unwrap();
        assert_eq!(load_and_verify_log(&bus).unwrap().1.len(), 3);
    });

    // P1-2 & P2-1: Versioned generation preserves old payload if uncommitted; init_store GCs orphans
    let store = tmp.path.join("store");
    let model = "e".repeat(64);
    let model_bytes: [u8; 32] = decode_hex(&model).unwrap().try_into().unwrap();
    with_ro_gate(false, || {
        init_store(&store, 260).unwrap();
        let r1 = put_kv(&store, None, &model, &[1], b"OLD_PAYLOAD_1111").unwrap();
        assert!(r1.blob_file.contains(".g1."));
        // Simulate interrupted replacement leaving unreferenced newer generation on disk
        let ghost = store.join("blobs").join(format!("{}.g99.kv.bin", r1.prefix_sha));
        let bad_blob = encode_kv_blob(&model_bytes, &[1], b"NEW_PAYLOAD_2222").unwrap();
        fs::write(&ghost, &bad_blob).unwrap();
        // Old payload stays readable read-only!
        let got = verify_and_read_kv(&store, &r1.prefix_sha, &model, &[1], false).unwrap();
        assert_eq!(got.payload, b"OLD_PAYLOAD_1111");
        // Put new payload for SAME prefix writes .g2., keeps .g1. until index commits, then removes .g1. + ghost
        let r2 = put_kv(&store, None, &model, &[1], b"FINAL_PAYLOAD_33").unwrap();
        assert_ne!(r2.blob_file, r1.blob_file);
        assert!(!store.join("blobs").join(&r1.blob_file).exists());
        assert!(!ghost.exists());
        // Simulate interrupted victim unlink leaving over-budget physical orphan -> init_store GCs it
        let victim_orphan = store.join("blobs").join(format!("{}.g88.kv.bin", "f".repeat(64)));
        fs::write(&victim_orphan, vec![0x11u8; 200]).unwrap();
        init_store(&store, 260).unwrap();
        assert!(!victim_orphan.exists());
        assert_eq!(fs::read_dir(store.join("blobs")).unwrap().count(), 1);
    });
}

fn now_ns() -> u64 {
    std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64
}

#[test]
fn live_admission_requires_fresh_signed_events_and_unique_sequence() {
    with_ro_gate(false, || {
        let tmp = TempDir::new("fresh");
        let bus = tmp.path.join("events");
        let seed = [7; 32];
        register_peer(&bus, "local", &encode_hex(&ed25519_public_key_from_seed(&seed))).unwrap();
        let event = |ts| SignedPeerEvent::sign_new(
            &seed, "local", 1, EventKind::SkillDelta, ts, BTreeMap::new(),
        ).unwrap();
        let skew = 301_000_000_000;
        for ts in [0, now_ns() - skew, now_ns() + skew] {
            assert_eq!(append_signed_event(&bus, &event(ts)).unwrap_err().exit_code(), 65);
        }
        let fresh = event(now_ns());
        append_signed_event(&bus, &fresh).unwrap();
        assert_eq!(append_signed_event(&bus, &fresh).unwrap_err().exit_code(), 65);
        assert_eq!(load_and_verify_log(&bus).unwrap().1.len(), 1);
    });
}

#[test]
fn refusing_linked_outputs_and_gated_writes_preserves_data() {
    let tmp = TempDir::new("private");
    let file = tmp.path.join("output");
    let other = tmp.path.join("linked");
    fs::write(&file, b"prior").unwrap();
    fs::hard_link(&file, &other).unwrap();
    with_ro_gate(true, || {
        assert_eq!(write_atomic_0600_nofollow(&file, b"next").unwrap_err().exit_code(), 64);
        assert_eq!(augur_mesh_bus::security::remove_file_nofollow(&file).unwrap_err().exit_code(), 64);
    });
    with_ro_gate(false, || {
        assert_eq!(write_atomic_0600_nofollow(&file, b"next").unwrap_err().exit_code(), 65);
        assert_eq!(augur_mesh_bus::security::remove_file_nofollow(&file).unwrap_err().exit_code(), 65);
    });
    assert_eq!(fs::read(file).unwrap(), b"prior");
}

#[test]
fn sync_returns_while_publisher_still_holds_the_lock() {
    use augur_mesh_bus::peer_log::MESH_LOCK_NAME;
    use augur_mesh_bus::security::acquire_dir_lock_exclusive;
    with_ro_gate(false, || {
        let tmp = TempDir::new("deadline");
        let held = acquire_dir_lock_exclusive(&tmp.path, MESH_LOCK_NAME).unwrap();
        let dir = tmp.path.clone();
        let (send, receive) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            send.send(load_and_verify_log(&dir).err()).unwrap();
        });
        let result = receive.recv_timeout(std::time::Duration::from_secs(3));
        drop(held);
        reader.join().unwrap();
        assert!(result.unwrap().unwrap().to_string().contains("deadline"));
        assert!(load_and_verify_log(&tmp.path).is_ok());
    });
}

#[test]
fn w6_mesh_gate_requires_unset_or_exact_zero() {
    for gate in [None, Some("0"), Some(""), Some(" 0"), Some("0 "), Some("00"), Some("false"), Some("1")] {
        let tmp = TempDir::new("write-gate");
        let store = tmp.path.join("kv");
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur-mesh-bus"));
        cmd.env_remove("AUG_READONLY_GATE");
        if let Some(value) = gate {
            cmd.env("AUG_READONLY_GATE", value);
        }
        let status = cmd.args(["kv", "init", "--store-dir"]).arg(&store)
            .args(["--max-bytes", "1024"]).output().unwrap().status;
        let allowed = matches!(gate, None | Some("0"));
        assert_eq!(status.code(), Some(if allowed { 0 } else { 64 }), "{gate:?}");
        assert_eq!(store.exists(), allowed);
    }
}
