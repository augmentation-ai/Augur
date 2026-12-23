#!/usr/bin/env python3
"""Apache-2.0 release audit for Augur.

Read-only verification tool enforcing:
  1. Official Apache-2.0 LICENSE (exact SHA-256) and zero proprietary license markers.
  2. Mandatory Augmentation AI NOTICE attribution under Apache-2.0 with zero
     personal names (company-only attribution).
  3. Clean Cargo.toml license metadata ("Apache-2.0") across all crates.
  4. Zero internal hostnames, private/overlay domains, hardcoded non-loopback IPs,
     internal filesystem paths, thread/project IDs, personal names, secrets, or
     disallowed internal terminology (public docs must use "scripted tools").
  5. Safe tree layout (no symlinks, hardlinks, NUL bytes in text, or unstripped ELFs).

Strictly read-only; never echoes matched secret values.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tomllib
import unicodedata
from typing import Any

APACHE2_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
MAX_TEXT_BYTES = 8 * 1024 * 1024
MAX_BIN_BYTES = 128 * 1024 * 1024

# Keep the scanner from matching its own patterns.
_FORBIDDEN_WORDS = (
    ("forbidden_wording_v", r"\b" + "ve" + r"rbs?\b"),
    ("forbidden_wording_toksav", r"\b" + "token" + r"s?[-_\s]+sav(?:ed|ings?)\b"),
)

# Match known labels without embedding names in release files or diagnostics.
# These fingerprints are comparison values, not a way to protect secrets.
_WORDING_PINS = {
    "9e66a118b9a0fb8cada5eb0f357806a21cc067fa4b9d9f76eb9773a24e022438": "forbidden_wording_j",
    "73e71343348496f08845be330087e596de48fb66548b326a2c699b9bae9ee5c4": "forbidden_wording_ms",
    "df5e69a6000eaee68a8f7f7baa620ac6401fef79ba563ff7acec9d4ecef7888b": "forbidden_wording_sub",
    "713824a0429ee5517687e87f591c58253dc5ca78236aabe0f6c9e2da7c27786b": "forbidden_wording_zit",
    "2bf548d8056029c73e6e28132d19a3a277a49daf32b1c1ba7b0b7fc7e78bf5cd": "forbidden_wording_glm",
}
_HOST_PINS = {
    "f91abf75a508c911230ef5223cf5176d6c62168242448004e677d76eb59c6540",
    "6a06691c61e69c68ecd1ab4465751c6a48d2c1382d5a2861ceaf326cfcb9233b",
    "743d1cf155480cc63088836cdeb87157778858406194206f30b50e9045e0e95c",
    "66ad4a312e2ed4a2104ebcdfefdc3537078f16f6cb0c4940b24dade751e5928e",
    "fe07ac540eefe6b314033fa2b6313f55ce535baad7118fb13c1d3ba7dcab71ce",
    "9cad66723ea7e3c9af89c0664e03c40fcfee95014fef070c8461751006cb75bd",
    "382a803dcc0de9618b141c904dde30f933985956df74ce7fd9886494c7a35a60",
    "add43a9c8c736b50c110e712fb54331421e0bd545d55a131996b0378670a4bf6",
    "795b104abe3e4134960ca245ded0e617f162c751209347b7f003bc35e062f43e",
}
_PERSON_PINS = {
    "a5256addfe4166ba20fbe81274accafcee24b0107ccaf84e64590acdc9e8e0c1",
    "20c356ce2998c3afcb135ef6d8de07ca01c1b4cf6a05936a063798203e529d34",
    "07bbe39e1cb0b8f541a0a08eefe70454a51ad8ff0565cfb9bc1167fc70504eee",
    "af7f608c52e6025003b1de6269e06352bd5ba83bd94e464fece9cc5ba084b1d1",
    "8dc9a080927e6f58498db8630c475d1bc04bbfa5f509c409adcfef80de8a20b9",
    "bb37067afeb4ee16d668eef073ca6eea4f3b4a1fc6c68e3c0b1fd01a5fb7f5ad",
}
_LABELS = re.compile(r"(?=(\b[a-z]{3,7}-[a-z]{2}-[0-9]\b|\b[a-z0-9_]{3,13}\b))")
_FULL_NAME = re.compile(r"(?=\b([a-z]{4,8})[\s_.-]+([a-z]{5,13})\b)")


# Also check fragments in concatenated literals and chunked stream fixtures.
_LITERAL_JOIN = re.compile(r"""["']\s*[+,]\s*["']""")


def _known_labels(text: str) -> tuple[bool, bool, set[str]]:
    low = text.lower()
    wording: set[str] = set()
    host = personal = False
    for match in _LABELS.finditer(low):
        pin = hashlib.sha256(match[1].encode()).hexdigest()
        if pin in _WORDING_PINS:
            wording.add(_WORDING_PINS[pin])
        host |= pin in _HOST_PINS
        personal |= pin in _PERSON_PINS
    for first, last in _FULL_NAME.findall(low):
        if hashlib.sha256(f"{first} {last}".encode()).hexdigest() in _PERSON_PINS:
            personal = True
    return host, personal, wording


def _private_directory(line: str) -> bool:
    return any(
        hashlib.sha256(m[1].encode()).hexdigest() == "d7c36c4752b77318019b98feed67f0461007a159f59e4275109ac3d59c1d3c2b"
        for m in re.finditer(r"(?=([a-z]{5}-[a-z]{6}))", line.lower())
    )


_SECRET_PREFIXES = (
    "sk-" + "ant-",
    "sk-" + "proj-",
    "sk-" + "or-" + "v1-",
    "sk-" + "live-",
    "gh" + "p_",
    "gh" + "o_",
    "github_" + "pat_",
    "glpat" + "-",
    "AK" + "IA",
    "AS" + "IA",
    "AI" + "za",
    "whsec" + "_",
    "SG" + ".",
    "xox" + "b-",
    "xox" + "p-",
    "npm" + "_",
    "pypi" + "-",
)

_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "secret",
        "private_key_header",
        re.compile(r"-----BEGIN(?:\s+[A-Z0-9]+)*\s+" + r"PRIVATE\s+KEY-----"),
    ),
    (
        "secret",
        "key_prefix",
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + "|".join(re.escape(p) for p in _SECRET_PREFIXES)
            + r")[A-Za-z0-9_./+=-]{12,}"
        ),
    ),
    (
        "secret",
        "hf_token",
        re.compile(r"(?<![A-Za-z0-9_])hf" + r"_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    ),
    (
        "secret",
        "jwt_token",
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    (
        "secret",
        "bearer_token",
        re.compile(r"\bBearer\s+(?=[A-Za-z0-9._~+/=-]{20,}\b)(?=.*\d)[A-Za-z0-9._~+/=-]{20,}"),
    ),
    (
        "secret",
        "credential_assignment",
        re.compile(
            r"(?i)(?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token|private[_-]?key|password|passwd)"
            r"""\s*[:=]\s*["'](?![\s"'$<{])[A-Za-z0-9_./+=-]{8,}["']"""
        ),
    ),
    (
        "secret",
        "url_userinfo",
        re.compile(r"://[^\s/:@]+:[^\s/@]+@"),
    ),
    (
        "internal_host",
        "host_or_overlay",
        re.compile(r"(?i)\.(?:ts\." + r"net|tail" + r"net|internal|lan|home\.arpa|localdomain)\b"),
    ),
    (
        "internal_path",
        "host_filesystem_path",
        re.compile(
            r"(?i)(?:(?<![A-Za-z0-9_])"
            + "/"
            + r"(?:srv|home|Users|root|var/lib|opt/aug)/"
            + r"|~"
            + r"/(?:\.ssh|\.cargo|\.rustup|augur)"
            + r"|\.b"
            + r"b/"
            + r"|[A-Za-z]:\\Users\\)"
        ),
    ),
    (
        "internal_id",
        "thread_or_project_id",
        re.compile(r"\b(?:thr|proj)_[a-z0-9]{6,}\b"),
    ),
    (
        "internal_id",
        "numeric_reference",
        re.compile(r"(?<!&)#[1-9][0-9]{1,6}\b"),
    ),
    (
        "proprietary_license",
        "proprietary_marker",
        re.compile(
            r"(?i)(?:CONFIDENTIAL"
            + r" AND PROPRIETARY"
            + r"|LicenseRef-(?:AugmentationAI-)?"
            + r"Proprietary"
            + r"|NOT open-"
            + r"source software"
            + r"|All Rights "
            + r"Reserved\."
            + r"|Unauthorized copying,\s*redistribution,\s*or public licensing prohibited)"
        ),
    ),
    *[("public_wording", rid, re.compile(pat, re.IGNORECASE)) for rid, pat in _FORBIDDEN_WORDS],
]

_IPV4_RE = re.compile(r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])")
_IPV6_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_:])((?:(?:[0-9a-f]{1,4}:){2,}[0-9a-f:]*"
    r"|::ffff:[0-9.]+"
    r"|(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f])::[0-9a-f:]*))(?![A-Za-z0-9_:])"
)
_ALLOWED_DOC_IPS = frozenset({"127.0.0.1", "0.0.0.0", "::1", "::"})


def _is_rfc5737_doc_ipv4(ip: ipaddress.IPv4Address) -> bool:
    val = int(ip) & 0xFFFFFF00
    return val in (0xC0000200, 0xC6336400, 0xCB007100)


def _is_rfc1918_or_cgnat_ipv4(ip: ipaddress.IPv4Address) -> bool:
    v = int(ip)
    return (
        (v & 0xFF000000) == 0x0A000000
        or (v & 0xFFF00000) == 0xAC100000
        or (v & 0xFFFF0000) == 0xC0A80000
        or (v & 0xFFC00000) == 0x64400000
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resolve_safe_dir(raw: str) -> Path:
    if any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError("control character in path")
    p = Path(raw)
    if not p.is_absolute():
        p = Path.cwd() / p
    # Walk every component to reject symlinks anywhere in the target path.
    cur = Path("/")
    for part in p.parts[1:]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink component refused: {cur}")
    if not p.is_dir():
        raise ValueError(f"directory does not exist: {p}")
    return p


def _iter_targets(root: Path, use_git: bool, findings: list[dict[str, Any]]) -> list[str]:
    if use_git and (root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
            env={"PATH": "/usr/bin:/bin", "GIT_OPTIONAL_LOCKS": "0"},
        )
        items = [x.decode("utf-8", errors="strict") for x in proc.stdout.split(b"\0") if x]
        return sorted(items)
    rels: list[str] = []

    def _on_walk_err(err: OSError) -> None:
        bad = getattr(err, "filename", None) or str(root)
        try:
            rel_bad = Path(bad).relative_to(root).as_posix()
        except ValueError:
            rel_bad = str(bad)
        findings.append({"file": rel_bad, "line": 0, "category": "tree", "rule": "unreadable_directory"})

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_err):
        dirnames[:] = sorted(d for d in dirnames if d not in {".git", "target", "__pycache__"})
        for dn in dirnames:
            dp = Path(dirpath) / dn
            if dp.is_symlink():
                rels.append(dp.relative_to(root).as_posix())
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rels.append(fp.relative_to(root).as_posix())
    return sorted(rels)


def _scan_text_lines(rel: str, text: str, findings: list[dict[str, Any]]) -> None:
    norm = unicodedata.normalize("NFKC", text)
    for lineno, line in enumerate(norm.splitlines(), 1):
        host, personal, wording = _known_labels(line)
        if '"' in line or "'" in line:
            joined = _LITERAL_JOIN.sub("", line)
            if joined != line:
                split_host, split_name, _ = _known_labels(joined)
                host |= split_host
                personal |= split_name
        for word_rule in sorted(wording):
            findings.append({"file": rel, "line": lineno, "category": "public_wording", "rule": word_rule})
        if _private_directory(line):
            findings.append({"file": rel, "line": lineno, "category": "internal_path", "rule": "host_filesystem_path"})
        if host:
            findings.append({"file": rel, "line": lineno, "category": "internal_host", "rule": "host_or_overlay"})
        if personal:
            findings.append({"file": rel, "line": lineno, "category": "personal_name", "rule": "personal_name"})
        for category, rule_id, pat in _RULES:
            if pat.search(line):
                findings.append(
                    {"file": rel, "line": lineno, "category": category, "rule": rule_id}
                )
        for m in _IPV4_RE.finditer(line):
            cand = m.group(1)
            try:
                ip = ipaddress.ip_address(cand)
            except ValueError:
                continue
            if cand in _ALLOWED_DOC_IPS:
                continue
            if isinstance(ip, ipaddress.IPv4Address) and (
                _is_rfc1918_or_cgnat_ipv4(ip) or not _is_rfc5737_doc_ipv4(ip)
            ):
                # Allow RFC 5737 TEST-NET documentation ranges only
                findings.append(
                    {"file": rel, "line": lineno, "category": "internal_ip", "rule": "non_doc_ipv4"}
                )
        for m in _IPV6_RE.finditer(line):
            cand = m.group(1).strip(".")
            if cand.count(":") < 2 or cand in _ALLOWED_DOC_IPS:
                continue
            try:
                ip = ipaddress.ip_address(cand)
            except ValueError:
                continue
            if isinstance(ip, ipaddress.IPv6Address) and str(ip) not in _ALLOWED_DOC_IPS:
                findings.append(
                    {"file": rel, "line": lineno, "category": "internal_ip", "rule": "non_loopback_ipv6"}
                )


_VALID_NOTICE_COPYRIGHT_RE = re.compile(
    r"^\s*(?:augur\s*(?:--|\u2014|-)\s*)?copyright(?:\s+\(c\)|\s+\u00a9)?\s+"
    r"(?:20\d{2}(?:\s*-\s*20\d{2})?\s+)?augmentation ai\.?\s*$",
    re.IGNORECASE,
)
_VALID_NOTICE_DEVELOPED_RE = re.compile(
    r"^\s*this\s+(?:distribution|software|product)\s+includes\s+software\s+developed\s+by\s+augmentation\s+ai\.?\s*$",
    re.IGNORECASE,
)
_VALID_NOTICE_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"\s*(?:licensed\s+under\s+)?(?:the\s+)?apache(?:\s+license)?,?\s*(?:version\s+)?2\.0\.?\s*"
    r"|\s*apache-2\.0\.?\s*"
    r"|\s*retain\s+applicable\s+attribution\s+notices\s+under\s+section\s+4\s+of\s*"
    r"|\s*https?://www\.apache\.org/licenses/LICENSE-2\.0\s*"
    r"|\s*spdx-license-identifier:\s*apache-2\.0\s*"
    r")$",
    re.IGNORECASE,
)


def _check_license_and_notice(root: Path, findings: list[dict[str, Any]]) -> dict[str, Any]:
    lic_path = root / "LICENSE"
    lic_ok = False
    lic_sha = None
    if not lic_path.exists() or lic_path.is_symlink() or not lic_path.is_file():
        findings.append({"file": "LICENSE", "line": 0, "category": "license", "rule": "missing_license"})
    else:
        data = lic_path.read_bytes()
        lic_sha = _sha256_bytes(data)
        if lic_sha == APACHE2_LICENSE_SHA256:
            lic_ok = True
        else:
            findings.append(
                {"file": "LICENSE", "line": 1, "category": "license", "rule": "not_official_apache2"}
            )

    notice_path = root / "NOTICE"
    notice_ok = False
    if not notice_path.exists() or notice_path.is_symlink() or not notice_path.is_file():
        findings.append({"file": "NOTICE", "line": 0, "category": "notice", "rule": "missing_notice"})
    else:
        notice_txt = notice_path.read_text(encoding="utf-8", errors="replace")
        has_apache = any(
            tok in notice_txt.lower()
            for tok in ("apache license, version 2.0", "apache license 2.0", "apache-2.0")
        )
        _, has_personal, _ = _known_labels(notice_txt)
        has_company_copyright = False
        unexpected_holder = False
        for lineno, line in enumerate(notice_txt.splitlines(), 1):
            if not line.strip():
                continue
            if _VALID_NOTICE_COPYRIGHT_RE.match(line):
                has_company_copyright = True
                continue
            if _VALID_NOTICE_DEVELOPED_RE.match(line) or _VALID_NOTICE_BOILERPLATE_RE.match(line):
                continue
            unexpected_holder = True
            findings.append(
                {"file": "NOTICE", "line": lineno, "category": "notice", "rule": "unexpected_holder"}
            )
        if not has_company_copyright:
            findings.append({"file": "NOTICE", "line": 1, "category": "notice", "rule": "missing_company_attribution"})
        if not has_apache:
            findings.append({"file": "NOTICE", "line": 1, "category": "notice", "rule": "missing_apache2_reference"})
        if has_personal:
            findings.append({"file": "NOTICE", "line": 1, "category": "notice", "rule": "personal_name_disallowed"})
        notice_ok = has_company_copyright and has_apache and not has_personal and not unexpected_holder

    return {
        "license_apache2_sha256_ok": lic_ok,
        "license_sha256": lic_sha,
        "notice_company_only_ok": notice_ok,
    }


def _check_cargo_manifest(rel: str, data: bytes, findings: list[dict[str, Any]]) -> None:
    try:
        doc = tomllib.loads(data.decode("utf-8"))
    except Exception:
        findings.append({"file": rel, "line": 1, "category": "manifest", "rule": "invalid_toml"})
        return
    pkg = doc.get("package")
    if isinstance(pkg, dict):
        if pkg.get("license") != "Apache-2.0":
            findings.append({"file": rel, "line": 1, "category": "manifest", "rule": "package_license_not_apache2"})
        if "license-file" in pkg:
            findings.append({"file": rel, "line": 1, "category": "manifest", "rule": "license_file_disallowed"})


def _check_elf(path: Path, rel: str, data: bytes, findings: list[dict[str, Any]]) -> None:
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return
    proc = subprocess.run(
        ["readelf", "-W", "-S", "-d", str(path)],
        capture_output=True,
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        findings.append({"file": rel, "line": 0, "category": "binary", "rule": "readelf_failed"})
        return
    report = proc.stdout.decode("ascii", errors="replace")
    if re.search(r"RPATH|RUNPATH|\.symtab|\.debug|\.zdebug", report):
        findings.append({"file": rel, "line": 0, "category": "binary", "rule": "unstripped_or_rpath"})
    if b"libpython" in data.lower():
        findings.append({"file": rel, "line": 0, "category": "binary", "rule": "libpython_linkage"})
    ascii_strings = "\n".join(m.decode("ascii", errors="ignore") for m in re.findall(rb"[\x20-\x7e]{5,}", data))
    _scan_text_lines(rel, ascii_strings, findings)


def audit_tree(root: Path, use_git: bool = True) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    meta = _check_license_and_notice(root, findings)
    files = _iter_targets(root, use_git=use_git, findings=findings)
    scanned_files = 0

    for rel in files:
        if any(ord(c) < 32 or ord(c) == 127 for c in rel):
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "control_char_name"})
            continue
        p = root / rel
        try:
            st = p.lstat()
        except OSError:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "unreadable_lstat"})
            continue
        if stat.S_ISLNK(st.st_mode):
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "symlink_disallowed"})
            continue
        if not stat.S_ISREG(st.st_mode):
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "non_regular_file"})
            continue
        if st.st_nlink != 1:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "hardlink_disallowed"})
            continue
        if st.st_size > MAX_BIN_BYTES:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "oversized_file"})
            continue

        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            with os.fdopen(fd, "rb") as fh:
                data = fh.read(MAX_BIN_BYTES + 1)
        except OSError:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "read_failed"})
            continue

        scanned_files += 1
        if data.startswith(b"\x7fELF"):
            _check_elf(p, rel, data, findings)
            continue
        if b"\x00" in data:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "unexpected_binary_nul"})
            continue
        if len(data) > MAX_TEXT_BYTES:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "oversized_text"})
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            findings.append({"file": rel, "line": 0, "category": "tree", "rule": "non_utf8_text"})
            continue

        if Path(rel).name == "Cargo.toml":
            _check_cargo_manifest(rel, data, findings)
        _scan_text_lines(rel, text, findings)

    counts = dict(sorted(Counter(f["category"] for f in findings).items()))
    return {
        "schema_version": "augur.preship_audit/1",
        "root": root.name,
        "files_scanned": scanned_files,
        "license_apache2_sha256_ok": meta["license_apache2_sha256_ok"],
        "notice_company_only_ok": meta["notice_company_only_ok"],
        "finding_count": len(findings),
        "counts_by_category": counts,
        "passed": len(findings) == 0,
        "findings": findings[:500],
        "findings_truncated": len(findings) > 500,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Augur Apache-2.0 clean-room preship gate", allow_abbrev=False)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--repo", help="Git repo root to audit (uses git ls-files)")
    grp.add_argument("--tree", help="Exported/plain directory tree to audit (walks filesystem)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = ap.parse_args(argv)

    default_root = str(Path(__file__).resolve().parents[1])
    raw_target = args.repo or args.tree or default_root
    use_git = args.tree is None
    try:
        target = _resolve_safe_dir(raw_target)
    except ValueError as exc:
        print(f"PRESHIP_REFUSED: {exc}", file=sys.stderr)
        return 65

    report = audit_tree(target, use_git=use_git)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"PRESHIP_AUGUR: {status} files={report['files_scanned']} "
            f"findings={report['finding_count']} categories={json.dumps(report['counts_by_category'], sort_keys=True)}"
        )
        for item in report["findings"][:40]:
            print(f"  BLOCK [{item['category']}:{item['rule']}] {item['file']}:{item['line']}")
        if report["findings_truncated"]:
            print(f"  ... ({report['finding_count'] - len(report['findings'])} more findings omitted)")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
