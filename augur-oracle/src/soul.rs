// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Calibration only. Independent ephemeral signers and encryption key, no key files.
use crate::{R, require, sha};
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, aead::Aead};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde_json::{Value, json};
use zeroize::Zeroizing;
const HOSTS: [&str; 2] = ["fixture-x86_64", "fixture-arm64"];
fn sample() -> Value {
    json!({"memory_store":"the memory store-stage0-store-snapshot-v1","liquid_blocks":"liquid-blocks-stage0-empty-v1",
    "skills_ratchet":"skills-ratchet-stage0-v1","minds_eye":"minds-eye-stage0-v1","affect_state":"affect-state-stage0-v1"})
}
fn hashes(c: &Value) -> Value {
    let mut h = json!({"liquid_blocks_count":0});
    for (name, v) in c.as_object().unwrap() {
        h[format!("{name}_sha256")] = json!(sha(v.as_str().unwrap()));
    }
    h
}
fn unsigned(blob: &[u8], components: &Value) -> Value {
    json!({"schema_version":"augur.soul-export/1","export_id":"augur-stage0-calib-export-01","augur_stage":0,
    "source_host":HOSTS[0],"approved_hosts":[{"node_id":HOSTS[0],"arch":"x86_64","transport":"offline_media"},
    {"node_id":HOSTS[1],"arch":"arm64","transport":"offline_media"}],"cipher":"chacha20-poly1305",
    "augvault_key_ref":"fixture://ephemeral","payload_sha256":sha(blob),"components":hashes(components),
    "falsification_receipt_sha256":sha("stage0-calibration-receipt"),
    "owner_approval":{"approved_by":"release_approver","decision_ref":"calibration-only","approved":true}})
}
fn approval(m: &Value) -> String {
    json!({"approved_by":m["owner_approval"]["approved_by"],"decision_ref":m["owner_approval"]["decision_ref"],
    "export_id":m["export_id"],"falsification_receipt_sha256":m["falsification_receipt_sha256"],
    "payload_sha256":m["payload_sha256"]}).to_string()
}
fn sign(key: &SigningKey, msg: &str) -> Value {
    use std::fmt::Write;
    let mut hex = String::new();
    for b in key.sign(msg.as_bytes()).to_bytes() {
        write!(hex, "{b:02x}").unwrap();
    }
    Value::String(hex)
}
fn valid(key: &VerifyingKey, msg: &str, sig: &Value) -> bool {
    let Some(s) = sig.as_str() else { return false };
    if s.len() != 128
        || !s
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return false;
    }
    let bytes = std::array::from_fn(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap());
    key.verify_strict(msg.as_bytes(), &Signature::from_bytes(&bytes))
        .is_ok()
}
struct Keys {
    outer: SigningKey,
    owner: SigningKey,
    key: Zeroizing<[u8; 32]>,
}
fn random<const N: usize>() -> R<Zeroizing<[u8; N]>> {
    let mut bytes = Zeroizing::new([0; N]);
    getrandom::getrandom(&mut *bytes).map_err(|_| "random")?;
    Ok(bytes)
}
impl Keys {
    fn new() -> R<Self> {
        Ok(Self {
            outer: SigningKey::from_bytes(&*random()?),
            owner: SigningKey::from_bytes(&*random()?),
            key: random()?,
        })
    }
    fn resign(&self, m: &mut Value) {
        m.as_object_mut().unwrap().remove("ed25519_sig_hex");
        m["ed25519_sig_hex"] = sign(&self.outer, &m.to_string());
    }
    fn seal(&self, c: Value) -> R<(Value, Vec<u8>)> {
        let nonce = random::<12>()?;
        let encrypted = ChaCha20Poly1305::new((&*self.key).into())
            .encrypt((&*nonce).into(), c.to_string().as_bytes())
            .map_err(|_| "seal")?;
        let (ct, tag) = encrypted.split_at(encrypted.len() - 16);
        let blob = [nonce.as_slice(), tag, ct].concat();
        let mut m = unsigned(&blob, &c);
        m["owner_approval"]["owner_approval_sig_hex"] = sign(&self.owner, &approval(&m));
        self.resign(&mut m);
        Ok((m, blob))
    }
}
#[derive(Debug, PartialEq)]
enum Refusal {
    Host,
    Digest,
    Manifest,
    Owner,
    Signature,
    Boundary,
    Decrypt,
    Contents,
}
use Refusal::*;
fn verify(
    m: &Value,
    blob: &[u8],
    target: &str,
    outer: VerifyingKey,
    owner: VerifyingKey,
    key: &[u8; 32],
) -> Result<(), Refusal> {
    if !HOSTS.contains(&target)
        || m["approved_hosts"] != unsigned(blob, &sample())["approved_hosts"]
    {
        return Err(Host);
    }
    if blob.len() < 28 || m["payload_sha256"] != sha(blob) {
        return Err(Digest);
    }
    let mut body = m.clone();
    let sig = body
        .as_object_mut()
        .ok_or(Manifest)?
        .remove("ed25519_sig_hex")
        .ok_or(Manifest)?;
    if !valid(&outer, &body.to_string(), &sig) {
        return Err(Manifest);
    }
    if body["owner_approval"]["approved"] != true {
        return Err(Owner);
    }
    let signature = body["owner_approval"]
        .as_object_mut()
        .ok_or(Owner)?
        .remove("owner_approval_sig_hex")
        .ok_or(Owner)?;
    if owner == outer || !valid(&owner, &approval(&body), &signature) {
        return Err(Signature);
    }
    // Exact fixture identity, key reference, component set and digests. No free metadata.
    if body != unsigned(blob, &sample()) {
        return Err(Boundary);
    }
    let ciphertext = [&blob[28..], &blob[12..28]].concat();
    let plain = Zeroizing::new(
        ChaCha20Poly1305::new(key.into())
            .decrypt(blob[..12].into(), ciphertext.as_slice())
            .map_err(|_| Decrypt)?,
    );
    if plain.as_slice() != sample().to_string().as_bytes() {
        return Err(Contents);
    }
    Ok(())
}
pub fn evaluate(positive: bool) -> R<Value> {
    let keys = Keys::new()?;
    let (m, blob) = keys.seal(sample())?;
    let check = |v: &Value, t: &str, k: &[u8; 32]| {
        verify(
            v,
            &blob,
            t,
            keys.outer.verifying_key(),
            keys.owner.verifying_key(),
            k,
        )
    };
    for target in HOSTS {
        require(check(&m, target, &keys.key).is_ok())?;
    }
    if !positive {
        let mut bad = m.clone();
        bad["ed25519_sig_hex"] = json!("0".repeat(128));
        require(check(&bad, HOSTS[0], &keys.key) == Err(Manifest))?;
        require(check(&m, "unknown", &keys.key) == Err(Host))?;
        bad = m.clone();
        bad["owner_approval"]["approved"] = json!(false);
        keys.resign(&mut bad);
        require(check(&bad, HOSTS[0], &keys.key) == Err(Owner))?;
        bad = m.clone();
        bad["owner_approval"]["owner_approval_sig_hex"] = json!("0".repeat(128));
        keys.resign(&mut bad);
        require(check(&bad, HOSTS[0], &keys.key) == Err(Signature))?;
        let mut wrong = keys.key.clone();
        wrong[0] ^= 1;
        require(check(&m, HOSTS[0], &wrong) == Err(Decrypt))?;
    }
    Ok(
        json!({"passed":positive,"signed":positive,"approved_hosts_only":positive,"owner_approved":positive}),
    )
}
#[test]
fn refusals() {
    assert_eq!(evaluate(false).unwrap()["passed"], false);
    assert_eq!(evaluate(true).unwrap()["passed"], true);
}
#[test]
fn boundary() {
    let k = Keys::new().unwrap();
    let (m, b) = k.seal(sample()).unwrap();
    let check = |v: &Value, z: &[u8]| {
        verify(
            v,
            z,
            HOSTS[0],
            k.outer.verifying_key(),
            k.owner.verifying_key(),
            &k.key,
        )
    };
    let mut corrupt = b.clone();
    corrupt[12] ^= 1;
    assert_eq!(check(&m, &corrupt), Err(Digest));
    for name in ["source_host", "extra", "augvault_key_ref", "components"] {
        let mut v = m.clone();
        v[name] = json!("private");
        k.resign(&mut v);
        assert_eq!(check(&v, &b), Err(Boundary));
    }
    let mut v = m.clone();
    v["approved_hosts"][1]["node_id"] = json!("other");
    k.resign(&mut v);
    assert_eq!(check(&v, &b), Err(Host));
    let mut v = m.clone();
    v["owner_approval"]
        .as_object_mut()
        .unwrap()
        .remove("owner_approval_sig_hex");
    k.resign(&mut v);
    assert_eq!(check(&v, &b), Err(Owner));
    let mut c = sample();
    c["affect_state"] = json!("password=forbidden");
    let (mut v, b2) = k.seal(c).unwrap();
    assert_eq!(check(&v, &b2), Err(Boundary));
    v["components"] = hashes(&sample());
    k.resign(&mut v);
    assert_eq!(check(&v, &b2), Err(Contents));
}
