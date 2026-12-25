#!/usr/bin/env bash
set -euo pipefail

case "${BASH_SOURCE[0]}" in
  */*) SCRIPT_DIR="${BASH_SOURCE[0]%/*}" ;;
  *) SCRIPT_DIR="." ;;
esac
REPO_ROOT="$(cd -- "${SCRIPT_DIR:-/}/../.." && pwd -P)"
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/augur-stage0-mutants-XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

cp -a "$REPO_ROOT/." "$WORK_TMP/repo"
R="$WORK_TMP/repo"
chmod -R u+w "$R"

killed=0
total=0

run_mutant() {
  local name="$1"
  local relfile="$2"
  local pat="$3"
  local rep="$4"
  local cmd="$5"

  total=$((total + 1))
  cp "$REPO_ROOT/$relfile" "$R/$relfile"
  chmod u+w "$R/$relfile"
  python3 - "$R/$relfile" "$pat" "$rep" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
old, new = sys.argv[2], sys.argv[3]
src = p.read_text(encoding="utf-8")
if old not in src:
    raise SystemExit(f"pattern not found in {p}: {old!r}")
p.write_text(src.replace(old, new, 1), encoding="utf-8")
PY
  if (cd "$R" && TMPDIR="$WORK_TMP" eval "$cmd" >/dev/null 2>&1); then
    echo "SURVIVED: $name" >&2
    cp "$REPO_ROOT/$relfile" "$R/$relfile"
    exit 1
  else
    echo "KILLED: $name"
    killed=$((killed + 1))
    cp "$REPO_ROOT/$relfile" "$R/$relfile"
  fi
}

run_mutant \
  "M1_gate1_ignores_mcnemar_threshold" \
  "stage0/oracle.py" \
  "and mcnemar_p < 0.01" \
  "and mcnemar_p <= 1.0" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M2_gate2_ignores_arm64_rss_limit" \
  "stage0/cpu_floor.py" \
  "and 0.0 < metrics[\"arm64_rss_mib\"] <= 3072.0" \
  "and True" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M3_gate3_accepts_telescoping_b05_failure" \
  "stage0/criticality.py" \
  "and b05 < 0.7" \
  "and b05 < 1.5" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M4_gate3_drops_panic_affect_movement" \
  "stage0/affect.py" \
  "\"panic\": 0.25," \
  "\"panic\": 0.0," \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M5_gate3_drops_lust_affect_movement" \
  "stage0/affect.py" \
  "\"lust\": 0.22," \
  "\"lust\": 0.0," \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M6_gate4_returns_zero_delta_for_positive" \
  "stage0/minds_eye.py" \
  "if mode == \"positive\":" \
  "if False:" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M7_gate5_skips_ed25519_verification" \
  "stage0/soul_guard.py" \
  "if (!sigOk) {" \
  "if (false) {" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M8_gate5_allows_hardlinked_manifest" \
  "stage0/soul_guard.py" \
  "if st.st_nlink != 1:" \
  "if False:" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M9_oracle_forces_overall_pass_true" \
  "stage0/oracle.py" \
  "overall = all(g[\"passed\"] for g in (g1, g2, g3, g4, g5))" \
  "overall = True" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M10_p3_r2_1_tier_independent_next_turn_active_removed" \
  "spec/schemas/liquid-block.schema.json" \
  "\"properties\": { \"next_turn_active\": { \"const\": true } }" \
  "\"properties\": { \"next_turn_active\": { \"const\": \"disabled\" } }" \
  "node stage0/schema_validate.mjs"

run_mutant \
  "M11_p3_r2_2_gate2_zero_rss_exclusive_min_removed" \
  "spec/schemas/falsification-receipt.schema.json" \
  "\"x86_64_rss_mib\": { \"type\": \"number\", \"exclusiveMinimum\": 0.0, \"maximum\": 8192.0 }," \
  "\"x86_64_rss_mib\": { \"type\": \"number\", \"maximum\": 8192.0 }," \
  "node stage0/schema_validate.mjs"

run_mutant \
  "M12_p2_1_gate3_inverted_panic_sign" \
  "stage0/affect.py" \
  "\"panic\": 0.25," \
  "\"panic\": -0.25," \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M13_p2_1_gate3_intercept_mismatch_045" \
  "stage0/affect.py" \
  "abstain_threshold = _clamp(0.50 + 0.35" \
  "abstain_threshold = _clamp(0.45 + 0.35" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M14_p2_2_gate4_broken_ray_aabb_solver" \
  "stage0/minds_eye.py" \
  "return 0.0 < tmin <= 1.0" \
  "return False" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M15_p2_3_gate5_skips_owner_ed25519" \
  "stage0/soul_guard.py" \
  "if (!ownerOk) {" \
  "if (false) {" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M16_p2_3_gate5_ignores_cipher_check" \
  "stage0/soul_guard.py" \
  "if manifest.get(\"cipher\") != \"chacha20-poly1305\":" \
  "if False:" \
  "python3 -IB stage0/tests/test_stage0.py"

run_mutant \
  "M17_p2_4_scripted_tool_silent_hash_mismatch_fallback" \
  "stage0/deterministic_stats.py" \
  "raise StatsReceiptError(f\"scripted-tool input bundle hash mismatch" \
  "pass  # fallback disabled mutant:" \
  "python3 -IB stage0/tests/test_stage0.py"

echo "MUTANTS: $killed/$total KILLED"
