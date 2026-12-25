"""Gate 5 Soul Export & Governed Morph Fail-Closed Verifier (rc=65 on any tamper/unsigned/unapproved)."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

_CRYPTO_JS = r"""
const crypto = require("node:crypto");
const fs = require("node:fs");
function canonicalJson(val) {
  if (Array.isArray(val)) return "[" + val.map(canonicalJson).join(",") + "]";
  if (val !== null && typeof val === "object") {
    return "{" + Object.keys(val).sort().map((k) => JSON.stringify(k) + ":" + canonicalJson(val[k])).join(",") + "}";
  }
  return JSON.stringify(val);
}
const spec = JSON.parse(fs.readFileSync(0, "utf8"));
if (spec.op === "seal") {
  const { keySeedHex, payloadObj } = spec;
  const encKey = crypto.createHash("sha256").update(Buffer.from(keySeedHex, "hex")).digest();
  const nonce = crypto.createHash("sha256").update("nonce:" + payloadObj.export_id).digest().subarray(0, 12);
  const cipher = crypto.createCipheriv("chacha20-poly1305", encKey, nonce, { authTagLength: 16 });
  const plaintext = Buffer.from(JSON.stringify(payloadObj.bundle_components), "utf8");
  const encrypted = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const tag = cipher.getAuthTag();
  const sealedBlob = Buffer.concat([nonce, tag, encrypted]);
  const payloadSha256 = crypto.createHash("sha256").update(sealedBlob).digest("hex");

  const manifestKp = crypto.generateKeyPairSync("ed25519", {
    privateKeyEncoding: { format: "der", type: "pkcs8" },
    publicKeyEncoding: { format: "der", type: "spki" },
  });
  const ownerKp = crypto.generateKeyPairSync("ed25519", {
    privateKeyEncoding: { format: "der", type: "pkcs8" },
    publicKeyEncoding: { format: "der", type: "spki" },
  });

  const manifest = Object.assign({}, payloadObj.manifest_base, { payload_sha256: payloadSha256 });
  const approvalMsg = Buffer.from(
    JSON.stringify({
      approved_by: manifest.owner_approval.approved_by,
      decision_ref: manifest.owner_approval.decision_ref,
      export_id: manifest.export_id,
      falsification_receipt_sha256: manifest.falsification_receipt_sha256,
      payload_sha256: payloadSha256,
    }),
    "utf8",
  );
  const ownerSig = crypto.sign(null, approvalMsg, { key: ownerKp.privateKey, format: "der", type: "pkcs8" }).toString("hex");
  manifest.owner_approval = Object.assign({}, manifest.owner_approval, {
    approved: true,
    owner_approval_sig_hex: ownerSig,
  });

  const canonical = canonicalJson(
    Object.fromEntries(Object.entries(manifest).filter(([k]) => k !== "ed25519_sig_hex")),
  );
  const manifestSig = crypto.sign(null, Buffer.from(canonical, "utf8"), { key: manifestKp.privateKey, format: "der", type: "pkcs8" }).toString("hex");
  manifest.ed25519_sig_hex = manifestSig;

  process.stdout.write(JSON.stringify({
    sealed_hex: sealedBlob.toString("hex"),
    manifest,
    manifest_pub_der_hex: manifestKp.publicKey.toString("hex"),
    manifest_priv_der_hex: manifestKp.privateKey.toString("hex"),
    owner_pub_der_hex: ownerKp.publicKey.toString("hex"),
    enc_key_hex: encKey.toString("hex"),
  }));
} else if (spec.op === "resign_manifest") {
  const { manifest, manifestPrivHex } = spec;
  const base = Object.fromEntries(Object.entries(manifest).filter(([k]) => k !== "ed25519_sig_hex"));
  const canonical = canonicalJson(base);
  const sig = crypto.sign(null, Buffer.from(canonical, "utf8"), { key: Buffer.from(manifestPrivHex, "hex"), format: "der", type: "pkcs8" }).toString("hex");
  process.stdout.write(JSON.stringify({ manifest: Object.assign({}, base, { ed25519_sig_hex: sig }) }));
} else if (spec.op === "verify") {
  const { sealedHex, manifest, manifestPubHex, ownerPubHex, encKeyHex } = spec;
  const sealedBlob = Buffer.from(sealedHex, "hex");
  const actualPayloadSha = crypto.createHash("sha256").update(sealedBlob).digest("hex");
  if (actualPayloadSha !== manifest.payload_sha256) {
    process.stdout.write(JSON.stringify({ ok: false, reason: "payload_sha256_mismatch" }));
    process.exit(0);
  }
  const canonical = canonicalJson(
    Object.fromEntries(Object.entries(manifest).filter(([k]) => k !== "ed25519_sig_hex")),
  );
  if (!/^[0-9a-f]{128}$/.test(manifest.ed25519_sig_hex || "")) {
    process.stdout.write(JSON.stringify({ ok: false, reason: "invalid_manifest_sig_format" }));
    process.exit(0);
  }
  const sigOk = crypto.verify(
    null,
    Buffer.from(canonical, "utf8"),
    { key: Buffer.from(manifestPubHex, "hex"), format: "der", type: "spki" },
    Buffer.from(manifest.ed25519_sig_hex, "hex"),
  );
  if (!sigOk) {
    process.stdout.write(JSON.stringify({ ok: false, reason: "manifest_ed25519_verify_failed" }));
    process.exit(0);
  }
  if (!manifest.owner_approval || manifest.owner_approval.approved !== true || !/^[0-9a-f]{128}$/.test(manifest.owner_approval.owner_approval_sig_hex || "")) {
    process.stdout.write(JSON.stringify({ ok: false, reason: "owner_not_approved" }));
    process.exit(0);
  }
  const approvalMsg = Buffer.from(
    JSON.stringify({
      approved_by: manifest.owner_approval.approved_by,
      decision_ref: manifest.owner_approval.decision_ref,
      export_id: manifest.export_id,
      falsification_receipt_sha256: manifest.falsification_receipt_sha256,
      payload_sha256: manifest.payload_sha256,
    }),
    "utf8",
  );
  const ownerOk = crypto.verify(
    null,
    approvalMsg,
    { key: Buffer.from(ownerPubHex, "hex"), format: "der", type: "spki" },
    Buffer.from(manifest.owner_approval.owner_approval_sig_hex, "hex"),
  );
  if (!ownerOk) {
    process.stdout.write(JSON.stringify({ ok: false, reason: "owner_ed25519_verify_failed" }));
    process.exit(0);
  }
  try {
    const nonce = sealedBlob.subarray(0, 12);
    const tag = sealedBlob.subarray(12, 28);
    const ct = sealedBlob.subarray(28);
    const decipher = crypto.createDecipheriv("chacha20-poly1305", Buffer.from(encKeyHex, "hex"), nonce, { authTagLength: 16 });
    decipher.setAuthTag(tag);
    const plain = Buffer.concat([decipher.update(ct), decipher.final()]);
    const parsed = JSON.parse(plain.toString("utf8"));
    process.stdout.write(JSON.stringify({ ok: true, components: parsed }));
  } catch (e) {
    process.stdout.write(JSON.stringify({ ok: false, reason: "aead_decrypt_failed" }));
  }
} else {
  process.exit(2);
}
"""


class SoulVerifyRefusal(RuntimeError):
    """Fail-closed Gate 5 refusal with deterministic rc=65."""

    exit_code = 65


def _run_node_crypto(spec: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.check_output(
        ["node", "-e", _CRYPTO_JS],
        input=json.dumps(spec).encode("utf-8"),
        timeout=15,
    )
    return json.loads(out)


def _is_hex(val: Any, exact_len: int | None = None) -> bool:
    if not isinstance(val, str) or not val or len(val) % 2 != 0:
        return False
    if exact_len is not None and len(val) != exact_len:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val)


def _check_safe_regular_file(path: Path) -> bytes:
    """Enforce no symlinked parents, O_NOFOLLOW leaf, regular file, and nlink == 1 via dir_fd before reading."""
    abs_path = Path(os.path.abspath(path))
    if not os.path.lexists(abs_path):
        raise SoulVerifyRefusal(f"missing file: {path}")
    # Check every ancestor directory component from root down is a real directory, not a symlink
    ancestors = list(reversed(abs_path.parents))
    for anc in ancestors:
        if str(anc) == "/":
            continue
        if not os.path.lexists(anc):
            raise SoulVerifyRefusal(f"missing parent directory: {anc}")
        anc_st = os.lstat(anc)
        if stat.S_ISLNK(anc_st.st_mode) or not stat.S_ISDIR(anc_st.st_mode):
            raise SoulVerifyRefusal(f"refusing symlink or non-directory ancestor: {anc}")
    try:
        dir_fd = os.open(abs_path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise SoulVerifyRefusal(f"refusing unsafe parent directory {abs_path.parent}: {exc}") from exc
    fd = -1
    try:
        try:
            fd = os.open(abs_path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
        except OSError as exc:
            raise SoulVerifyRefusal(f"refusing symlink or unreadable file {path}: {exc}") from exc
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SoulVerifyRefusal(f"refusing non-regular file: {path}")
        if st.st_nlink != 1:
            raise SoulVerifyRefusal(f"refusing hardlinked file (nlink={st.st_nlink}): {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dir_fd)


def create_signed_soul_bundle(
    work_dir: Path,
    falsification_receipt_sha256: str | None = None,
) -> dict[str, Any]:
    """Create a real ChaCha20-Poly1305 encrypted & Ed25519-signed Soul Export calibration bundle."""
    receipt_sha = falsification_receipt_sha256 or hashlib.sha256(b"stage0-calibration-receipt").hexdigest()
    bundle_components = {
        "memory_store": "the memory store-stage0-store-snapshot-v1",
        "liquid_blocks": "liquid-blocks-stage0-empty-v1",
        "skills_ratchet": "skills-ratchet-stage0-v1",
        "minds_eye": "minds-eye-stage0-v1",
        "affect_state": "affect-state-stage0-v1",
    }
    comp_hashes = {
        "memory_store_sha256": hashlib.sha256(bundle_components["memory_store"].encode()).hexdigest(),
        "liquid_blocks_count": 0,
        "liquid_blocks_sha256": hashlib.sha256(bundle_components["liquid_blocks"].encode()).hexdigest(),
        "skills_ratchet_sha256": hashlib.sha256(bundle_components["skills_ratchet"].encode()).hexdigest(),
        "minds_eye_sha256": hashlib.sha256(bundle_components["minds_eye"].encode()).hexdigest(),
        "affect_state_sha256": hashlib.sha256(bundle_components["affect_state"].encode()).hexdigest(),
    }
    manifest_base = {
        "schema_version": "augur.soul-export/1",
        "export_id": "augur-stage0-calib-export-01",
        "augur_stage": 0,
        "source_host": "node-x86_64",
        "approved_hosts": [
            {"node_id": "node-x86_64", "arch": "x86_64", "transport": "vpqn", "vpqn_ip": "198.51.100.10"},
            {"node_id": "midrange-mobile-soak-arm64", "arch": "arm64", "transport": "offline_media", "vpqn_ip": None},
        ],
        "cipher": "chacha20-poly1305",
        "augvault_key_ref": "augvault://augur/stage0-calib-key",
        "components": comp_hashes,
        "falsification_receipt_sha256": receipt_sha,
        "owner_approval": {
            "approved_by": "release_approver",
            "decision_ref": "bounded cascade depth cap",
            "approved": True,
        },
    }
    sealed = _run_node_crypto({
        "op": "seal",
        "keySeedHex": hashlib.sha256(b"augvault-stage0-seed").hexdigest(),
        "payloadObj": {
            "export_id": manifest_base["export_id"],
            "bundle_components": bundle_components,
            "manifest_base": manifest_base,
        },
    })
    bundle_path = work_dir / "soul.enc"
    manifest_path = work_dir / "soul.manifest.json"
    bundle_path.write_bytes(bytes.fromhex(sealed["sealed_hex"]))
    manifest_path.write_text(json.dumps(sealed["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(bundle_path, 0o600)
    os.chmod(manifest_path, 0o600)
    return {
        "bundle_path": bundle_path,
        "manifest_path": manifest_path,
        "manifest": sealed["manifest"],
        "manifest_pub_der_hex": sealed["manifest_pub_der_hex"],
        "manifest_priv_der_hex": sealed["manifest_priv_der_hex"],
        "owner_pub_der_hex": sealed["owner_pub_der_hex"],
        "enc_key_hex": sealed["enc_key_hex"],
        "allowed_host_ids": {"node-x86_64", "midrange-mobile-soak-arm64"},
    }


def resign_soul_manifest(manifest: dict[str, Any], manifest_priv_der_hex: str) -> dict[str, Any]:
    """Re-sign an edited Soul Export manifest with the manifest Ed25519 private key."""
    res = _run_node_crypto({
        "op": "resign_manifest",
        "manifest": manifest,
        "manifestPrivHex": manifest_priv_der_hex,
    })
    return dict(res["manifest"])


def verify_soul_bundle(
    bundle_path: Path,
    manifest_path: Path,
    target_host_id: str,
    allowed_host_ids: set[str],
    manifest_pub_der_hex: str,
    owner_pub_der_hex: str,
    enc_key_hex: str,
) -> dict[str, Any]:
    """Verify Soul Export bundle fail-closed (raises SoulVerifyRefusal rc=65 on any breach)."""
    if not isinstance(target_host_id, str) or target_host_id not in allowed_host_ids:
        raise SoulVerifyRefusal(f"unapproved target host: {target_host_id!r}")
    if not _is_hex(enc_key_hex, exact_len=64) or not _is_hex(manifest_pub_der_hex) or not _is_hex(owner_pub_der_hex):
        raise SoulVerifyRefusal("invalid cryptographic key format")
    sealed_bytes = _check_safe_regular_file(bundle_path)
    manifest_bytes = _check_safe_regular_file(manifest_path)
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as exc:
        raise SoulVerifyRefusal(f"invalid manifest JSON: {exc}") from exc

    if not isinstance(manifest, dict):
        raise SoulVerifyRefusal("manifest JSON root must be an object")
    if manifest.get("cipher") != "chacha20-poly1305":
        raise SoulVerifyRefusal(f"unsupported or missing cipher: {manifest.get('cipher')!r}")
    for req_str in ("export_id", "payload_sha256", "falsification_receipt_sha256"):
        if not isinstance(manifest.get(req_str), str) or not manifest.get(req_str):
            raise SoulVerifyRefusal(f"missing or invalid manifest field: {req_str}")
    approved_hosts = manifest.get("approved_hosts")
    if not isinstance(approved_hosts, list) or not approved_hosts:
        raise SoulVerifyRefusal("manifest approved_hosts must be a non-empty array")
    manifest_hosts: set[str] = set()
    for host in approved_hosts:
        if not isinstance(host, dict) or not isinstance(host.get("node_id"), str) or not host["node_id"]:
            raise SoulVerifyRefusal("manifest approved_hosts contains invalid entry")
        manifest_hosts.add(host["node_id"])
    if target_host_id not in manifest_hosts:
        raise SoulVerifyRefusal(f"target host {target_host_id!r} absent from manifest approved_hosts")

    expected = manifest.get("components")
    comp_map = {
        "memory_store_sha256": "memory_store",
        "liquid_blocks_sha256": "liquid_blocks",
        "skills_ratchet_sha256": "skills_ratchet",
        "minds_eye_sha256": "minds_eye",
        "affect_state_sha256": "affect_state",
    }
    if not isinstance(expected, dict):
        raise SoulVerifyRefusal("manifest components must be an object")
    for k in comp_map:
        if not isinstance(expected.get(k), str) or not expected.get(k):
            raise SoulVerifyRefusal(f"manifest components missing valid {k}")
    if not isinstance(manifest.get("owner_approval"), dict):
        raise SoulVerifyRefusal("cryptographic verification failed: owner_not_approved")

    try:
        res = _run_node_crypto({
            "op": "verify",
            "sealedHex": sealed_bytes.hex(),
            "manifest": manifest,
            "manifestPubHex": manifest_pub_der_hex,
            "ownerPubHex": owner_pub_der_hex,
            "encKeyHex": enc_key_hex,
        })
    except (subprocess.CalledProcessError, ValueError) as exc:
        raise SoulVerifyRefusal(f"cryptographic verification error: {exc}") from exc
    if not isinstance(res, dict) or not res.get("ok"):
        reason = res.get("reason") if isinstance(res, dict) else "unknown"
        raise SoulVerifyRefusal(f"cryptographic verification failed: {reason}")

    comps = res.get("components")
    if not isinstance(comps, dict):
        raise SoulVerifyRefusal("decrypted components payload must be an object")
    for comp_hash_key, comp_name in comp_map.items():
        val = comps.get(comp_name)
        if not isinstance(val, str):
            raise SoulVerifyRefusal(f"missing decrypted component: {comp_name}")
        digest = hashlib.sha256(val.encode()).hexdigest()
        if expected.get(comp_hash_key) != digest:
            raise SoulVerifyRefusal(f"component digest mismatch for {comp_hash_key}")
    return {"rc": 0, "verified": True, "components": comps}


def evaluate_gate5(mode: str = "positive", work_dir: Path | None = None) -> dict[str, Any]:
    """Evaluate Gate 5 negative (unsigned/tampered/unapproved/decrypt -> rc=65) and positive controls."""
    import tempfile

    if mode == "negative":
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b = create_signed_soul_bundle(root)

            # Probe 1: corrupt manifest Ed25519 signature -> manifest_ed25519_verify_failed
            unsigned_m = root / "unsigned.manifest.json"
            m_data = json.loads(b["manifest_path"].read_text(encoding="utf-8"))
            m_data["ed25519_sig_hex"] = "0" * 128
            unsigned_m.write_text(json.dumps(m_data), encoding="utf-8")
            refused_unsigned = False
            try:
                verify_soul_bundle(
                    b["bundle_path"], unsigned_m, "node-x86_64",
                    b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            except SoulVerifyRefusal as exc:
                refused_unsigned = "manifest_ed25519_verify_failed" in str(exc)

            # Probe 2: unapproved host
            refused_host = False
            try:
                verify_soul_bundle(
                    b["bundle_path"], b["manifest_path"], "rogue-host-99",
                    b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            except SoulVerifyRefusal as exc:
                refused_host = "unapproved target host" in str(exc)

            # Probe 3: owner_approved=false with VALID re-signed outer manifest -> owner_not_approved
            no_owner_m = root / "noowner.manifest.json"
            m_data2 = json.loads(b["manifest_path"].read_text(encoding="utf-8"))
            m_data2["owner_approval"]["approved"] = False
            m_data2["owner_approval"]["owner_approval_sig_hex"] = None
            m_data2 = resign_soul_manifest(m_data2, b["manifest_priv_der_hex"])
            no_owner_m.write_text(json.dumps(m_data2), encoding="utf-8")
            refused_owner_flag = False
            try:
                verify_soul_bundle(
                    b["bundle_path"], no_owner_m, "node-x86_64",
                    b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            except SoulVerifyRefusal as exc:
                refused_owner_flag = "owner_not_approved" in str(exc)

            # Probe 4: wrong owner Ed25519 signature with VALID re-signed outer manifest -> owner_ed25519_verify_failed
            bad_owner_sig_m = root / "badownersig.manifest.json"
            m_data3 = json.loads(b["manifest_path"].read_text(encoding="utf-8"))
            orig_sig = m_data3["owner_approval"]["owner_approval_sig_hex"]
            m_data3["owner_approval"]["owner_approval_sig_hex"] = ("f" if orig_sig[0] != "f" else "0") + orig_sig[1:]
            m_data3 = resign_soul_manifest(m_data3, b["manifest_priv_der_hex"])
            bad_owner_sig_m.write_text(json.dumps(m_data3), encoding="utf-8")
            refused_owner_sig = False
            try:
                verify_soul_bundle(
                    b["bundle_path"], bad_owner_sig_m, "node-x86_64",
                    b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            except SoulVerifyRefusal as exc:
                refused_owner_sig = "owner_ed25519_verify_failed" in str(exc)

            # Probe 5: valid signatures + wrong AEAD decryption key -> aead_decrypt_failed
            wrong_key = hashlib.sha256(b"wrong-augvault-key").hexdigest()
            refused_decrypt = False
            try:
                verify_soul_bundle(
                    b["bundle_path"], b["manifest_path"], "node-x86_64",
                    b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], wrong_key,
                )
            except SoulVerifyRefusal as exc:
                refused_decrypt = "aead_decrypt_failed" in str(exc)

            assert refused_unsigned and refused_host and refused_owner_flag and refused_owner_sig and refused_decrypt
        return {
            "passed": False,
            "signed": False,
            "approved_hosts_only": False,
            "owner_approved": False,
            "probes_refused_rc65": 5,
        }

    if mode != "positive":
        raise ValueError(f"unknown mode: {mode!r}")

    if work_dir is None:
        with tempfile.TemporaryDirectory() as td:
            b = create_signed_soul_bundle(Path(td))
            res = verify_soul_bundle(
                b["bundle_path"], b["manifest_path"], "node-x86_64",
                b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
            )
            return {
                "passed": bool(res["verified"]),
                "signed": True,
                "approved_hosts_only": True,
                "owner_approved": True,
                "manifest": b["manifest"],
            }
    b = create_signed_soul_bundle(work_dir)
    res = verify_soul_bundle(
        b["bundle_path"], b["manifest_path"], "node-x86_64",
        b["allowed_host_ids"], b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
    )
    return {
        "passed": bool(res["verified"]),
        "signed": True,
        "approved_hosts_only": True,
        "owner_approved": True,
        "manifest": b["manifest"],
    }
