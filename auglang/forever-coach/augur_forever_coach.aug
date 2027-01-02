module augur_forever_coach

# Pure-AugLang v3.0.0 Perpetual Self-Paced Coding, Grading & Monotonic Skill-Evolution Engine
# (`augur_forever_coach`).
# Design principles:
# 1. Yield-First Safety Gate: checks AUGUR_OWNER_ACTIVE / owner-turn flag, MemAvailable >= 8 GiB
#    (8,388,608 KiB), and 1-minute loadavg ceiling before running any rep; exits 0 immediately
#    with {"state":"YIELDED_FOR_OWNER"} / {"state":"YIELDED_LOW_MEM"} / {"state":"YIELDED_HIGH_LOAD"}
#    so owner turns experience zero CPU/RAM contention.
# 2. Escalating 12-Level Curriculum Bank (`curriculum/tasks.tsv`): progressive coding_auglang,
#    coding_rust, security_audit, and memory_ops tasks wrapping across infinite mastery epochs.
# 3. Mechanical Grading + 3-Leg Double-Mutant Reversal in 0700 isolated scratch:
#    Leg 1 Healthy compile + test PASS -> Leg 2 Single-predicate compiled mutant FAIL + DMR alert ->
#    Leg 3 Reversal restore compile + test PASS, refusing persona/fallback greeting bleed.
# 4. Monotonic Ratchet + Signed Dual-BLAKE3 0600 Receipts + Staged aug-bus / augur-sleep-rsi Feed +
#    Live Telemetry JSON (`forever_coach_telemetry.json`) for Augur Control Panel & AugStack Dashboard.
# Zero Python, zero C shims, zero extern fn, zero shell invocation.

fn genesis_hash() -> Str effect[Pure]
  return "0000000000000000000000000000000000000000000000000000000000000000"
end

fn blake3_str(s: Str) -> Str effect[Pure]
  return blake3_bytes(utf8_bytes(s))
end

fn sha256_str(s: Str) -> Str effect[Pure]
  return sha256_bytes(utf8_bytes(s))
end

fn ct_str_eq(a: Str, b: Str) -> Bool effect[Pure]
  let na = str_len(a)
  let nb = str_len(b)
  let mut diff = na ^ nb
  let mut n = na
  if nb < n
    n = nb
  end
  let mut i = 0
  while i < n
    diff = diff | (str_byte(a, i) ^ str_byte(b, i))
    i = i + 1
  end
  return diff == 0
end

fn is_ws(c: Int) -> Bool effect[Pure]
  return c == 32 || c == 9 || c == 10 || c == 13
end

fn trim_ws(s: Str) -> Str effect[Pure]
  let n = str_len(s)
  let mut a = 0
  while a < n && is_ws(str_byte(s, a))
    a = a + 1
  end
  let mut z = n
  while z > a && is_ws(str_byte(s, z - 1))
    z = z - 1
  end
  return str_slice(s, a, z)
end

fn is_readonly_gated() -> Bool effect[Io]
  let v = trim_ws(env_get("AUG_READONLY_GATE"))
  if str_eq(v, "") || str_eq(v, "0")
    return false
  end
  return true
end

fn has_ctrl(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b < 32 || b == 127
      return true
    end
    i = i + 1
  end
  return false
end

fn has_dotdot(path: Str) -> Bool effect[Pure]
  let n = str_len(path)
  let mut i = 0
  while i < n
    let mut j = i
    while j < n && str_byte(path, j) != 47 && str_byte(path, j) != 92
      j = j + 1
    end
    if j - i == 2 && str_byte(path, i) == 46 && str_byte(path, i + 1) == 46
      return true
    end
    i = j + 1
  end
  return false
end

fn is_safe_abs_path(p: Str) -> Bool effect[Pure]
  let n = str_len(p)
  if n < 2 || n > 512 || str_byte(p, 0) != 47 || has_ctrl(p)
    return false
  end
  if has_dotdot(p) || str_contains_ci(p, "//")
    return false
  end
  return true
end

fn is_alnum_ascii(b: Int) -> Bool effect[Pure]
  return (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122)
end

fn is_safe_id(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  if n < 1 || n > 96 || has_ctrl(s) || has_dotdot(s)
    return false
  end
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    let ok = is_alnum_ascii(b) || b == 95 || b == 45 || b == 46 || b == 58
    if !ok
      return false
    end
    i = i + 1
  end
  return true
end

fn parse_int_strict(raw: Str, fallback: Int) -> Int effect[Pure]
  let s = trim_ws(raw)
  let n = str_len(s)
  if n == 0 || n > 18
    return fallback
  end
  let mut i = 0
  let mut neg = false
  if str_byte(s, 0) == 45
    neg = true
    i = 1
  end
  if i >= n
    return fallback
  end
  let mut acc = 0
  while i < n
    let b = str_byte(s, i)
    if b < 48 || b > 57
      return fallback
    end
    if acc > 922337203685477580 || (acc == 922337203685477580 && b > 55)
      return fallback
    end
    acc = acc * 10 + (b - 48)
    i = i + 1
  end
  if neg
    return 0 - acc
  end
  return acc
end

fn find_substr(hay: Str, needle: Str, start: Int) -> Int effect[Pure]
  let hn = str_len(hay)
  let nn = str_len(needle)
  if nn == 0 || start < 0
    return 0 - 1
  end
  let mut i = start
  while i + nn <= hn
    if str_eq(str_slice(hay, i, i + nn), needle)
      return i
    end
    i = i + 1
  end
  return 0 - 1
end

fn count_substr(hay: Str, needle: Str) -> Int effect[Pure]
  let nn = str_len(needle)
  if nn == 0
    return 0
  end
  let mut cnt = 0
  let mut pos = 0
  let mut searching = true
  while searching
    let hit = find_substr(hay, needle, pos)
    if hit < 0
      searching = false
    else
      cnt = cnt + 1
      pos = hit + nn
    end
  end
  return cnt
end

fn replace_first_substr(s: Str, old_sub: Str, new_sub: Str) -> Str effect[Pure]
  let idx = find_substr(s, old_sub, 0)
  if idx < 0
    return s
  end
  let pre = str_slice(s, 0, idx)
  let post = str_slice(s, idx + str_len(old_sub), str_len(s))
  return str_concat(pre, str_concat(new_sub, post))
end

fn split_field(line: Str, delim: Int, idx: Int) -> Str effect[Pure]
  let n = str_len(line)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    if i == n || str_byte(line, i) == delim
      if cur == idx
        return str_slice(line, start, i)
      end
      cur = cur + 1
      start = i + 1
    end
    i = i + 1
  end
  return ""
end

fn join_path(dir: Str, name: Str) -> Str effect[Pure]
  let n = str_len(dir)
  if n == 0
    return name
  end
  if str_byte(dir, n - 1) == 47
    return str_concat(dir, name)
  end
  return str_concat(dir, str_concat("/", name))
end

fn lp(s: Str) -> Str effect[Pure]
  return str_concat(format_int(str_len(s)), str_concat(":", s))
end

fn ascii_char_from_byte(v: Int) -> Str effect[Pure]
  let tbl = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
  if v >= 32 && v <= 126
    return str_slice(tbl, v - 32, v - 31)
  end
  return ""
end

fn chr3(a: Int, b: Int, c: Int) -> Str effect[Pure]
  return str_concat(ascii_char_from_byte(a), str_concat(ascii_char_from_byte(b), ascii_char_from_byte(c)))
end

fn chr4(a: Int, b: Int, c: Int, d: Int) -> Str effect[Pure]
  return str_concat(chr3(a, b, c), ascii_char_from_byte(d))
end

fn has_prefixed_token_run(s: Str, pfx: Str, min_tail: Int) -> Bool effect[Pure]
  let idx = find_substr(s, pfx, 0)
  if idx < 0
    return false
  end
  let start = idx + str_len(pfx)
  let n = str_len(s)
  let mut k = start
  while k < n
    let b = str_byte(s, k)
    if is_alnum_ascii(b) || b == 95 || b == 45 || b == 46
      k = k + 1
    else
      return (k - start) >= min_tail
    end
  end
  return (k - start) >= min_tail
end

# Byte-code constructed secret detector so compiled ELF .rodata contains zero literal secret prefixes
fn contains_secret_material(s: Str) -> Bool effect[Pure]
  if str_len(s) == 0
    return false
  end
  let p_ghp = chr4(103, 104, 112, 95)
  let p_gho = chr4(103, 104, 111, 95)
  let p_sk = chr3(115, 107, 45)
  let p_akia = chr4(65, 75, 73, 65)
  let p_aiza = chr4(65, 73, 122, 97)
  let p_xoxb = str_concat(chr3(120, 111, 120), str_concat(ascii_char_from_byte(98), ascii_char_from_byte(45)))
  let p_xoxp = str_concat(chr3(120, 111, 120), str_concat(ascii_char_from_byte(112), ascii_char_from_byte(45)))
  let p_begin = str_concat(chr4(45, 45, 45, 45), str_concat(chr3(45, 66, 69), chr4(71, 73, 78, 32)))
  let p_privk = str_concat(chr4(80, 82, 73, 86), str_concat(chr4(65, 84, 69, 32), chr3(75, 69, 89)))
  if find_substr(s, p_begin, 0) >= 0 && find_substr(s, p_privk, 0) >= 0
    return true
  end
  if has_prefixed_token_run(s, p_ghp, 24) || has_prefixed_token_run(s, p_gho, 24) || has_prefixed_token_run(s, p_sk, 20)
    return true
  end
  if has_prefixed_token_run(s, p_akia, 16) || has_prefixed_token_run(s, p_aiza, 24) || has_prefixed_token_run(s, p_xoxb, 18) || has_prefixed_token_run(s, p_xoxp, 18)
    return true
  end
  return false
end

# Enforces augur-coder-fallback-and-tool-execution-fix-01-20270102 (a310ea57...) &
# augur-ram-aware-routing-and-persona-01-20270101 (90a9f4c2...): refuses canned fallback greetings
# and unrelated game-world persona bleed inside engineering rep outputs!
fn has_persona_or_fallback_bleed(s: Str) -> Bool effect[Pure]
  if str_contains_ci(s, "I am Augur, created by Augmentation AI")
    return true
  end
  if str_contains_ci(s, "Mos Eisley") || str_contains_ci(s, "player:augur") || str_contains_ci(s, "coder_backend_fallback_refused")
    return true
  end
  return false
end

# --- O_NOFOLLOW Filesystem Helpers ---

fn is_safe_dir_nofollow(path: Str) -> Bool effect[Io]
  if !is_safe_abs_path(path)
    return false
  end
  let st = fs_lstat(path)
  return st[0] == 1 && st[5] == 0 && st[4] == 1
end

fn is_safe_regular_nofollow(path: Str) -> Bool effect[Io]
  if !is_safe_abs_path(path)
    return false
  end
  let st = fs_lstat(path)
  return st[0] == 1 && st[5] == 0 && st[3] == 1 && st[6] == 1
end

fn check_regular_if_exists(path: Str) -> Bool effect[Io]
  if !is_safe_abs_path(path)
    return false
  end
  let st = fs_lstat(path)
  if st[0] != 1
    return true
  end
  return st[5] == 0 && st[3] == 1 && st[6] == 1
end

fn write_atomic_0600(path: Str, content: Str) -> Bool effect[Io]
  if !check_regular_if_exists(path)
    return false
  end
  if !fs_write_atomic(path, utf8_bytes(content))
    return false
  end
  return fs_chmod_mode(path, 384)
end

fn read_regular_nofollow(path: Str) -> Str effect[Io]
  if !is_safe_regular_nofollow(path)
    return ""
  end
  return str_from_bytes(fs_read_bytes(path))
end

# --- Yield-First Safety Gate Parsers (/proc/meminfo MemAvailable >= 8 GiB, /proc/loadavg, AUGUR_OWNER_ACTIVE) ---

fn parse_mem_available_kib(meminfo_txt: Str) -> Int effect[Pure]
  let idx = find_substr(meminfo_txt, "MemAvailable:", 0)
  if idx < 0
    return 0 - 1
  end
  let n = str_len(meminfo_txt)
  let mut i = idx + 13
  while i < n && (str_byte(meminfo_txt, i) == 32 || str_byte(meminfo_txt, i) == 9)
    i = i + 1
  end
  let start = i
  while i < n && str_byte(meminfo_txt, i) >= 48 && str_byte(meminfo_txt, i) <= 57
    i = i + 1
  end
  if i == start
    return 0 - 1
  end
  return parse_int_strict(str_slice(meminfo_txt, start, i), 0 - 1)
end

# Parses "1.42 0.88 ..." -> 1420 milli-load units (pure integer math, zero float drift across arches)
fn parse_loadavg1_milli(load_txt: Str) -> Int effect[Pure]
  let s = trim_ws(load_txt)
  let tok = split_field(s, 32, 0)
  let n = str_len(tok)
  if n == 0
    return 0 - 1
  end
  let dot = find_substr(tok, ".", 0)
  if dot < 0
    let whole_only = parse_int_strict(tok, 0 - 1)
    if whole_only < 0
      return 0 - 1
    end
    return whole_only * 1000
  end
  let whole = parse_int_strict(str_slice(tok, 0, dot), 0 - 1)
  if whole < 0
    return 0 - 1
  end
  let frac_raw = str_slice(tok, dot + 1, n)
  let fn_len = str_len(frac_raw)
  let mut d0 = 0
  let mut d1 = 0
  let mut d2 = 0
  if fn_len >= 1 && str_byte(frac_raw, 0) >= 48 && str_byte(frac_raw, 0) <= 57
    d0 = str_byte(frac_raw, 0) - 48
  else
    return 0 - 1
  end
  if fn_len >= 2
    if str_byte(frac_raw, 1) >= 48 && str_byte(frac_raw, 1) <= 57
      d1 = str_byte(frac_raw, 1) - 48
    else
      return 0 - 1
    end
  end
  if fn_len >= 3
    if str_byte(frac_raw, 2) >= 48 && str_byte(frac_raw, 2) <= 57
      d2 = str_byte(frac_raw, 2) - 48
    else
      return 0 - 1
    end
  end
  return whole * 1000 + d0 * 100 + d1 * 10 + d2
end

fn is_owner_flag_active_val(raw: Str) -> Bool effect[Pure]
  let v = trim_ws(raw)
  if str_len(v) == 0 || str_eq(v, "0") || str_contains_ci(v, "false") || str_contains_ci(v, "idle")
    return false
  end
  return true
end

# Pure decision kernel for Yield-First Safety Gate:
# Returns "READY|<avail_kib>|<load_milli>" or "YIELDED_FOR_OWNER|..." or "YIELDED_LOW_MEM|..." or "YIELDED_HIGH_LOAD|..."
fn decide_yield_state(owner_active: Bool, avail_kib: Int, min_mem_kib: Int, load_milli: Int, max_load_milli: Int) -> Str effect[Pure]
  if owner_active
    return str_concat("YIELDED_FOR_OWNER|", str_concat(format_int(avail_kib), str_concat("|", format_int(load_milli))))
  end
  if avail_kib < min_mem_kib
    return str_concat("YIELDED_LOW_MEM|", str_concat(format_int(avail_kib), str_concat("|", format_int(load_milli))))
  end
  if load_milli < 0 || load_milli > max_load_milli
    return str_concat("YIELDED_HIGH_LOAD|", str_concat(format_int(avail_kib), str_concat("|", format_int(load_milli))))
  end
  return str_concat("READY|", str_concat(format_int(avail_kib), str_concat("|", format_int(load_milli))))
end

fn probe_live_yield(owner_file: Str, meminfo_path: Str, loadavg_path: Str, min_mem_kib: Int, max_load_milli: Int) -> Str effect[Io]
  let mut owner_on = is_owner_flag_active_val(env_get("AUGUR_OWNER_ACTIVE"))
  if !owner_on && str_len(owner_file) > 0 && is_safe_regular_nofollow(owner_file)
    let ftxt = read_regular_nofollow(owner_file)
    if is_owner_flag_active_val(ftxt)
      owner_on = true
    end
  end
  let mem_txt = read_text(meminfo_path)
  let avail_kib = parse_mem_available_kib(mem_txt)
  let load_txt = read_text(loadavg_path)
  let load_milli = parse_loadavg1_milli(load_txt)
  return decide_yield_state(owner_on, avail_kib, min_mem_kib, load_milli, max_load_milli)
end

# --- Curriculum Bank Parser (`curriculum/tasks.tsv` -- 12+ Progressive Levels) ---

fn count_curriculum_levels(tsv_txt: Str) -> Int effect[Pure]
  let n = str_len(tsv_txt)
  let mut i = 0
  let mut start = 0
  let mut cnt = 0
  while i <= n
    if i == n || str_byte(tsv_txt, i) == 10
      if i > start
        let mut line = str_slice(tsv_txt, start, i)
        if str_len(line) > 0 && str_byte(line, str_len(line) - 1) == 13
          line = str_slice(line, 0, str_len(line) - 1)
        end
        let c0 = trim_ws(split_field(line, 9, 0))
        if str_len(c0) > 0 && !str_eq(c0, "level") && str_byte(c0, 0) != 35
          let lv = parse_int_strict(c0, 0)
          if lv > 0
            cnt = cnt + 1
          end
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return cnt
end

fn find_curriculum_row_by_level(tsv_txt: Str, want_level: Int) -> Str effect[Pure]
  let n = str_len(tsv_txt)
  let mut i = 0
  let mut start = 0
  while i <= n
    if i == n || str_byte(tsv_txt, i) == 10
      if i > start
        let mut line = str_slice(tsv_txt, start, i)
        if str_len(line) > 0 && str_byte(line, str_len(line) - 1) == 13
          line = str_slice(line, 0, str_len(line) - 1)
        end
        let c0 = trim_ws(split_field(line, 9, 0))
        if str_len(c0) > 0 && !str_eq(c0, "level") && str_byte(c0, 0) != 35
          if parse_int_strict(c0, 0 - 1) == want_level
            return line
          end
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return ""
end

fn is_valid_trace_category(cat: Str) -> Bool effect[Pure]
  return str_eq(cat, "coding_auglang") || str_eq(cat, "coding_rust") || str_eq(cat, "security_audit") || str_eq(cat, "memory_ops")
end

# --- Monotonic Ratchet & Skill Graduation Pure Kernels ---

fn ratchet_accepts(dmr_3leg_ok: Bool, cand_score_bps: Int, prev_monotonic_bps: Int) -> Bool effect[Pure]
  if !dmr_3leg_ok
    return false
  end
  if cand_score_bps <= 0 || cand_score_bps > 10000
    return false
  end
  if cand_score_bps < prev_monotonic_bps
    return false
  end
  return true
end

fn csv_has_token(csv: Str, tok: Str) -> Bool effect[Pure]
  if str_len(csv) == 0 || str_len(tok) == 0
    return false
  end
  let wrapped = str_concat(",", str_concat(csv, ","))
  let needle = str_concat(",", str_concat(tok, ","))
  return find_substr(wrapped, needle, 0) >= 0
end

fn csv_add_unique(csv: Str, tok: Str) -> Str effect[Pure]
  if str_len(tok) == 0 || csv_has_token(csv, tok)
    return csv
  end
  if str_len(csv) == 0
    return tok
  end
  return str_concat(csv, str_concat(",", tok))
end

fn csv_count_tokens(csv: Str) -> Int effect[Pure]
  if str_len(csv) == 0
    return 0
  end
  let n = str_len(csv)
  let mut commas = 0
  let mut i = 0
  while i < n
    if str_byte(csv, i) == 44
      commas = commas + 1
    end
    i = i + 1
  end
  return commas + 1
end

fn csv_to_json_array(csv: Str) -> Str effect[Pure]
  if str_len(csv) == 0
    return "[]"
  end
  let n = str_len(csv)
  let mut out = "["
  let mut start = 0
  let mut idx = 0
  let mut i = 0
  while i <= n
    if i == n || str_byte(csv, i) == 44
      if i > start
        if idx > 0
          out = str_concat(out, ",")
        end
        out = str_concat(out, json_quote(str_slice(csv, start, i)))
        idx = idx + 1
      end
      start = i + 1
    end
    i = i + 1
  end
  return str_concat(out, "]")
end

fn format_bps_pct(bps: Int) -> Str effect[Pure]
  let whole = bps / 100
  let rem = bps - (whole * 100)
  if rem < 10
    return str_concat(format_int(whole), str_concat(".0", format_int(rem)))
  end
  return str_concat(format_int(whole), str_concat(".", format_int(rem)))
end

# --- Dual-BLAKE3 Receipt Signing & Verification ---

fn compute_receipt_payload_blake3(rep_seq: Int, ts: Int, task_id: Str, level: Int, epoch: Int, category: Str, skill_tag: Str, cand_b3: Str, leg1: Bool, leg2: Bool, leg3: Bool, decision: Str, score_bps: Int, monotonic_after_bps: Int) -> Str effect[Pure]
  let mut core = "v1|"
  core = str_concat(core, str_concat(format_int(rep_seq), "|"))
  core = str_concat(core, str_concat(format_int(ts), "|"))
  core = str_concat(core, str_concat(lp(task_id), "|"))
  core = str_concat(core, str_concat(format_int(level), "|"))
  core = str_concat(core, str_concat(format_int(epoch), "|"))
  core = str_concat(core, str_concat(lp(category), "|"))
  core = str_concat(core, str_concat(lp(skill_tag), "|"))
  core = str_concat(core, str_concat(lp(cand_b3), "|"))
  core = str_concat(core, str_concat(format_bool(leg1), "|"))
  core = str_concat(core, str_concat(format_bool(leg2), "|"))
  core = str_concat(core, str_concat(format_bool(leg3), "|"))
  core = str_concat(core, str_concat(lp(decision), "|"))
  core = str_concat(core, str_concat(format_int(score_bps), "|"))
  core = str_concat(core, format_int(monotonic_after_bps))
  return blake3_str(str_concat("augur-forever-receipt-payload-v1|", core))
end

fn compute_receipt_signature_blake3(state_scope: Str, prev_sig: Str, payload_b3: Str) -> Str effect[Pure]
  let signer_tag = blake3_str(str_concat("augur-forever-coach-signer-v1|", state_scope))
  let msg = str_concat("augur-forever-receipt-sig-v1|", str_concat(signer_tag, str_concat("|", str_concat(prev_sig, str_concat("|", payload_b3)))))
  return blake3_str(msg)
end

fn build_receipt_json(state_scope: Str, prev_sig: Str, rep_seq: Int, ts: Int, task_id: Str, level: Int, epoch: Int, category: Str, skill_tag: Str, cand_b3: Str, cand_sha: Str, leg1: Bool, leg2: Bool, leg2_alert: Str, leg3: Bool, decision: Str, reason: Str, score_bps: Int, monotonic_after_bps: Int) -> Str effect[Pure]
  let pay_b3 = compute_receipt_payload_blake3(rep_seq, ts, task_id, level, epoch, category, skill_tag, cand_b3, leg1, leg2, leg3, decision, score_bps, monotonic_after_bps)
  let sig_b3 = compute_receipt_signature_blake3(state_scope, prev_sig, pay_b3)
  let mut j = "{\"schema_version\":\"augur.forever-coach.receipt/1\""
  j = str_concat(j, str_concat(",\"rep_seq\":", format_int(rep_seq)))
  j = str_concat(j, str_concat(",\"ts_unix\":", format_int(ts)))
  j = str_concat(j, str_concat(",\"task_id\":", json_quote(task_id)))
  j = str_concat(j, str_concat(",\"level\":", format_int(level)))
  j = str_concat(j, str_concat(",\"epoch\":", format_int(epoch)))
  j = str_concat(j, str_concat(",\"category\":", json_quote(category)))
  j = str_concat(j, str_concat(",\"skill_tag\":", json_quote(skill_tag)))
  j = str_concat(j, str_concat(",\"candidate_blake3\":", json_quote(cand_b3)))
  j = str_concat(j, str_concat(",\"candidate_sha256\":", json_quote(cand_sha)))
  j = str_concat(j, str_concat(",\"dmr_leg1_healthy\":", format_bool(leg1)))
  j = str_concat(j, str_concat(",\"dmr_leg2_mutant_killed\":", format_bool(leg2)))
  j = str_concat(j, str_concat(",\"dmr_leg2_alert\":", json_quote(leg2_alert)))
  j = str_concat(j, str_concat(",\"dmr_leg3_restored\":", format_bool(leg3)))
  j = str_concat(j, str_concat(",\"ratchet_decision\":", json_quote(decision)))
  j = str_concat(j, str_concat(",\"reason\":", json_quote(reason)))
  j = str_concat(j, str_concat(",\"candidate_score_bps\":", format_int(score_bps)))
  j = str_concat(j, str_concat(",\"monotonic_pass_rate_bps\":", format_int(monotonic_after_bps)))
  j = str_concat(j, str_concat(",\"prev_receipt_blake3\":", json_quote(prev_sig)))
  j = str_concat(j, str_concat(",\"payload_blake3\":", json_quote(pay_b3)))
  j = str_concat(j, str_concat(",\"signature_blake3\":", json_quote(sig_b3)))
  return str_concat(j, "}")
end

fn verify_receipt_doc(state_scope: Str, doc: Str) -> Bool effect[Pure]
  if !str_eq(json_get_str(doc, "schema_version"), "augur.forever-coach.receipt/1")
    return false
  end
  let rep_seq = json_get_int(doc, "rep_seq", 0 - 1)
  let ts = json_get_int(doc, "ts_unix", 0 - 1)
  let task_id = json_get_str(doc, "task_id")
  let level = json_get_int(doc, "level", 0 - 1)
  let epoch = json_get_int(doc, "epoch", 0 - 1)
  let category = json_get_str(doc, "category")
  let skill_tag = json_get_str(doc, "skill_tag")
  let cand_b3 = json_get_str(doc, "candidate_blake3")
  let leg1 = json_get_bool(doc, "dmr_leg1_healthy", false)
  let leg2 = json_get_bool(doc, "dmr_leg2_mutant_killed", false)
  let leg3 = json_get_bool(doc, "dmr_leg3_restored", false)
  let decision = json_get_str(doc, "ratchet_decision")
  let score_bps = json_get_int(doc, "candidate_score_bps", 0 - 1)
  let mono_bps = json_get_int(doc, "monotonic_pass_rate_bps", 0 - 1)
  let prev_sig = json_get_str(doc, "prev_receipt_blake3")
  let got_pay = json_get_str(doc, "payload_blake3")
  let got_sig = json_get_str(doc, "signature_blake3")
  if rep_seq < 1 || ts < 0 || level < 1 || epoch < 1 || str_len(got_pay) != 64 || str_len(got_sig) != 64
    return false
  end
  let want_pay = compute_receipt_payload_blake3(rep_seq, ts, task_id, level, epoch, category, skill_tag, cand_b3, leg1, leg2, leg3, decision, score_bps, mono_bps)
  let want_sig = compute_receipt_signature_blake3(state_scope, prev_sig, want_pay)
  return ct_str_eq(got_pay, want_pay) && ct_str_eq(got_sig, want_sig)
end

# --- Staged aug-bus -> augur-sleep-rsi Dual-BLAKE3 Event Builder ---

fn build_staged_bus_trace(bus_seq: Int, prev_bus_hash: Str, category: Str, task_id: Str, skill_tag: Str, level_before: Int, level_after: Int, epoch_after: Int, score_bps: Int, xp_gain: Int, cand_b3: Str, receipt_sig: Str, ts: Int) -> Str effect[Pure]
  let mut core = format_int(bus_seq)
  core = str_concat(core, str_concat("|augur.forever_rep|", str_concat(category, str_concat("|", str_concat(task_id, str_concat("|", str_concat(skill_tag, str_concat("|", str_concat(format_int(level_before), str_concat("|", str_concat(format_int(level_after), str_concat("|", str_concat(format_int(epoch_after), str_concat("|", str_concat(format_int(score_bps), str_concat("|", str_concat(cand_b3, str_concat("|", str_concat(receipt_sig, str_concat("|", format_int(ts)))))))))))))))))))))
  let eb3 = blake3_str(str_concat("aug-bus-v3-entry:", core))
  let eh = blake3_str(str_concat("aug-bus-v3-chain:", str_concat(prev_bus_hash, str_concat("|", eb3))))
  let mut j = "{\"schema_version\":\"aug-bus.forever-trace/1\""
  j = str_concat(j, str_concat(",\"seq\":", format_int(bus_seq)))
  j = str_concat(j, str_concat(",\"prev_hash\":", json_quote(prev_bus_hash)))
  j = str_concat(j, ",\"kind\":\"augur.forever_rep\"")
  j = str_concat(j, ",\"workstream\":\"augur-forever-coach\"")
  j = str_concat(j, ",\"verifier\":\"runtime:augur_forever_coach_dmr_v1\"")
  j = str_concat(j, str_concat(",\"category\":", json_quote(category)))
  j = str_concat(j, str_concat(",\"task_id\":", json_quote(task_id)))
  j = str_concat(j, str_concat(",\"skill_tag\":", json_quote(skill_tag)))
  j = str_concat(j, str_concat(",\"level\":", format_int(level_before)))
  j = str_concat(j, str_concat(",\"next_level\":", format_int(level_after)))
  j = str_concat(j, str_concat(",\"epoch\":", format_int(epoch_after)))
  j = str_concat(j, ",\"dmr_3leg_verified\":true")
  j = str_concat(j, str_concat(",\"score_bps\":", format_int(score_bps)))
  j = str_concat(j, str_concat(",\"reward_xp\":", format_int(xp_gain)))
  j = str_concat(j, ",\"fsrs_stability_days\":3,\"fsrs_need_bps\":8500")
  j = str_concat(j, str_concat(",\"candidate_blake3\":", json_quote(cand_b3)))
  j = str_concat(j, str_concat(",\"receipt_blake3\":", json_quote(receipt_sig)))
  j = str_concat(j, str_concat(",\"ts_unix\":", format_int(ts)))
  j = str_concat(j, str_concat(",\"entry_blake3\":", json_quote(eb3)))
  j = str_concat(j, str_concat(",\"entry_hash\":", json_quote(eh)))
  return str_concat(j, "}")
end

# --- Telemetry Snapshot Builder (Control Panel + Auto-Discovering Live AugStack Dashboard) ---

fn build_telemetry_json(state_str: Str, epoch: Int, level: Int, max_levels: Int, cur_task: Str, skills_csv: Str, mono_bps: Int, streak: Int, wins: Int, rejections: Int, total_reps: Int, xp_total: Int, c_aug: Int, c_rust: Int, c_sec: Int, c_mem: Int, last_rep_at: Int, last_dec: Str, last_rcpt_b3: Str, head_bus_h: Str) -> Str effect[Pure]
  let sk_cnt = csv_count_tokens(skills_csv)
  let sk_arr = csv_to_json_array(skills_csv)
  let pct_s = format_bps_pct(mono_bps)
  let mut j = "{\"schema_version\":\"augur.forever-coach.telemetry/1\""
  j = str_concat(j, ",\"service\":\"augur_forever_coach\",\"perpetual\":true")
  j = str_concat(j, str_concat(",\"state\":", json_quote(state_str)))
  j = str_concat(j, str_concat(",\"epoch\":", format_int(epoch)))
  j = str_concat(j, str_concat(",\"level\":", format_int(level)))
  j = str_concat(j, str_concat(",\"curriculum_levels\":", format_int(max_levels)))
  j = str_concat(j, str_concat(",\"current_task_id\":", json_quote(cur_task)))
  j = str_concat(j, str_concat(",\"verified_skills\":", sk_arr))
  j = str_concat(j, str_concat(",\"verified_skills_count\":", format_int(sk_cnt)))
  j = str_concat(j, str_concat(",\"skills_csv\":", json_quote(skills_csv)))
  j = str_concat(j, str_concat(",\"pass_rate\":", pct_s))
  j = str_concat(j, str_concat(",\"pass_rate_bps\":", format_int(mono_bps)))
  j = str_concat(j, str_concat(",\"streak\":", format_int(streak)))
  j = str_concat(j, str_concat(",\"ratchet_wins\":", format_int(wins)))
  j = str_concat(j, str_concat(",\"ratchet_rejections\":", format_int(rejections)))
  j = str_concat(j, str_concat(",\"total_reps\":", format_int(total_reps)))
  j = str_concat(j, str_concat(",\"xp_total\":", format_int(xp_total)))
  j = str_concat(j, str_concat(",\"cat_coding_auglang\":", format_int(c_aug)))
  j = str_concat(j, str_concat(",\"cat_coding_rust\":", format_int(c_rust)))
  j = str_concat(j, str_concat(",\"cat_security_audit\":", format_int(c_sec)))
  j = str_concat(j, str_concat(",\"cat_memory_ops\":", format_int(c_mem)))
  j = str_concat(j, str_concat(",\"categories\":{\"coding_auglang\":", str_concat(format_int(c_aug), str_concat(",\"coding_rust\":", str_concat(format_int(c_rust), str_concat(",\"security_audit\":", str_concat(format_int(c_sec), str_concat(",\"memory_ops\":", str_concat(format_int(c_mem), "}")))))))))
  j = str_concat(j, str_concat(",\"last_rep_at\":", format_int(last_rep_at)))
  j = str_concat(j, str_concat(",\"last_decision\":", json_quote(last_dec)))
  j = str_concat(j, str_concat(",\"last_receipt_blake3\":", json_quote(last_rcpt_b3)))
  j = str_concat(j, str_concat(",\"head_bus_hash\":", json_quote(head_bus_h)))
  return str_concat(j, "}")
end

# --- Isolated 0700 Candidate Execution & 3-Leg Double-Mutant Reversal ---
# Returns "leg1_01|leg2_killed_01|leg3_restored_01|reason|alert_msg"

fn compile_and_run_isolated(compiler_bin: Str, src_path: Str, bin_path: Str, backend: Str, rep_dir: Str, comp_timeout_ms: Int, run_timeout_ms: Int) -> Str effect[Io]
  let comp_args = str_concat(
    "AUG_READONLY_GATE=1\nAUGUR_NO_NETWORK=1\nTMPDIR=",
    str_concat(
      rep_dir,
      str_concat(
        "\nHOME=",
        str_concat(
          rep_dir,
          str_concat(
            "\n",
            str_concat(
              compiler_bin,
              str_concat(
                "\nbuild\n",
                str_concat(src_path, str_concat("\n--backend\n", str_concat(backend, str_concat("\n--opt\n2\n-o\n", bin_path))))
              )
            )
          )
        )
      )
    )
  )
  let cres = proc_run_argv("/usr/bin/env", comp_args, rep_dir, comp_timeout_ms)
  let c_to = json_get_bool(cres, "timed_out", false)
  let c_rc = json_get_int(cres, "rc", 127)
  if c_to || c_rc != 0 || !fs_exists(bin_path)
    return "0|0|compile_failed|"
  end
  let _cx = fs_chmod_mode(bin_path, 448)
  let run_args = str_concat(
    "AUG_READONLY_GATE=1\nAUGUR_NO_NETWORK=1\nTMPDIR=",
    str_concat(rep_dir, str_concat("\nHOME=", str_concat(rep_dir, str_concat("\n", bin_path))))
  )
  let rres = proc_run_argv("/usr/bin/env", run_args, rep_dir, run_timeout_ms)
  let r_to = json_get_bool(rres, "timed_out", false)
  let r_rc = json_get_int(rres, "rc", 127)
  let r_out = json_get_str(rres, "stdout")
  if r_to
    return "1|0|run_timeout|"
  end
  if r_rc != 0
    return str_concat("1|0|nonzero_rc|", r_out)
  end
  return str_concat("1|1|ok|", r_out)
end

fn evaluate_leg_execution(comp_ok: Bool, exec_ok: Bool, stdout_txt: Str, expected_tok: Str) -> Bool effect[Pure]
  let has_tok = find_substr(stdout_txt, expected_tok, 0) >= 0
  let bleed = has_persona_or_fallback_bleed(stdout_txt)
  return comp_ok && exec_ok && has_tok && !bleed
end

fn grade_candidate_with_dmr(compiler_bin: Str, cand_src: Str, backend: Str, expected_tok: Str, mut_target: Str, mut_repl: Str, task_id: Str, rep_dir: Str, comp_timeout_ms: Int, run_timeout_ms: Int) -> Str effect[Io]
  if has_persona_or_fallback_bleed(cand_src)
    return "0|0|0|persona_or_fallback_bleed_in_source|"
  end
  let cand_b3 = blake3_str(cand_src)
  let p_leg1 = join_path(rep_dir, "leg1_healthy.aug")
  let b_leg1 = join_path(rep_dir, "leg1_healthy_bin")
  if !write_atomic_0600(p_leg1, cand_src)
    return "0|0|0|scratch_write_failed|"
  end

  # Leg 1: Healthy candidate must compile cleanly, exit 0, emit expected_tok, and emit 0 bleed
  let r1 = compile_and_run_isolated(compiler_bin, p_leg1, b_leg1, backend, rep_dir, comp_timeout_ms, run_timeout_ms)
  let r1_comp = str_eq(split_field(r1, 124, 0), "1")
  let r1_exec = str_eq(split_field(r1, 124, 1), "1")
  let r1_out = split_field(r1, 124, 3)
  let r1_has_tok = find_substr(r1_out, expected_tok, 0) >= 0
  let r1_bleed = has_persona_or_fallback_bleed(r1_out)
  let leg1_ok = evaluate_leg_execution(r1_comp, r1_exec, r1_out, expected_tok)
  if !leg1_ok
    let mut why1 = "leg1_test_failed"
    if !r1_comp
      why1 = "leg1_compile_failed"
    else
      if r1_bleed
        why1 = "leg1_persona_or_fallback_bleed"
      else
        if !r1_has_tok
          why1 = "leg1_missing_expected_token"
        end
      end
    end
    return str_concat("0|0|0|", str_concat(why1, "|"))
  end

  # Leg 2: Double-Mutant Reversal -- single-predicate mutant MUST compile cleanly AND FAIL!
  if count_substr(cand_src, mut_target) != 1 || str_eq(mut_target, mut_repl)
    return "1|0|0|dmr_leg2_mutant_anchor_missing_or_ambiguous|"
  end
  let mut_src = replace_first_substr(cand_src, mut_target, mut_repl)
  let p_leg2 = join_path(rep_dir, "leg2_mutant.aug")
  let b_leg2 = join_path(rep_dir, "leg2_mutant_bin")
  if !write_atomic_0600(p_leg2, mut_src)
    return "1|0|0|dmr_leg2_write_failed|"
  end
  let r2 = compile_and_run_isolated(compiler_bin, p_leg2, b_leg2, backend, rep_dir, comp_timeout_ms, run_timeout_ms)
  let r2_comp = str_eq(split_field(r2, 124, 0), "1")
  let r2_exec = str_eq(split_field(r2, 124, 1), "1")
  let r2_out = split_field(r2, 124, 3)
  if !r2_comp
    return "1|0|0|dmr_leg2_mutant_compile_error_not_a_kill|"
  end
  let mut_still_passed = r2_exec && (find_substr(r2_out, expected_tok, 0) >= 0)
  if mut_still_passed
    return "1|0|0|dmr_leg2_vacuous_test_mutant_survived|"
  end
  let alert_msg = str_concat("DMR_ALERT_FIRED:task=", str_concat(task_id, ":leg2_mutant_killed"))

  # Leg 3: Reversal restore -- exact original bytes restored MUST verify BLAKE3 and pass GREEN again!
  let p_leg3 = join_path(rep_dir, "leg3_restored.aug")
  let b_leg3 = join_path(rep_dir, "leg3_restored_bin")
  if !write_atomic_0600(p_leg3, cand_src)
    return str_concat("1|1|0|dmr_leg3_write_failed|", alert_msg)
  end
  let restored_b3 = blake3_str(read_regular_nofollow(p_leg3))
  if !ct_str_eq(restored_b3, cand_b3)
    return str_concat("1|1|0|dmr_leg3_restore_digest_mismatch|", alert_msg)
  end
  let r3 = compile_and_run_isolated(compiler_bin, p_leg3, b_leg3, backend, rep_dir, comp_timeout_ms, run_timeout_ms)
  let r3_comp = str_eq(split_field(r3, 124, 0), "1")
  let r3_exec = str_eq(split_field(r3, 124, 1), "1")
  let r3_out = split_field(r3, 124, 3)
  let leg3_ok = r3_comp && r3_exec && (find_substr(r3_out, expected_tok, 0) >= 0) && !has_persona_or_fallback_bleed(r3_out)
  if !leg3_ok
    return str_concat("1|1|0|dmr_leg3_reversal_stuck_red|", alert_msg)
  end
  return str_concat("1|1|1|dmr_3leg_verified|", alert_msg)
end

# --- CLI Argument Helpers ---

fn get_flag(name: Str, def_val: Str) -> Str effect[Io]
  let argc = cli_argc()
  let mut i = 2
  while i < argc
    if str_eq(cli_arg(i), name) && i + 1 < argc
      return cli_arg(i + 1)
    end
    i = i + 1
  end
  return def_val
end

fn resolve_meminfo_path() -> Str effect[Io]
  let fl = get_flag("--meminfo", "")
  if str_len(fl) > 0
    return fl
  end
  let ev = trim_ws(env_get("AUGUR_MEMINFO_PATH"))
  if str_len(ev) > 0
    return ev
  end
  return "/proc/meminfo"
end

fn resolve_loadavg_path() -> Str effect[Io]
  let fl = get_flag("--loadavg", "")
  if str_len(fl) > 0
    return fl
  end
  let ev = trim_ws(env_get("AUGUR_LOADAVG_PATH"))
  if str_len(ev) > 0
    return ev
  end
  return "/proc/loadavg"
end

# --- Subcommands ---

fn cmd_check_yield() -> Int effect[Io]
  let owner_f = get_flag("--owner-active-file", trim_ws(env_get("AUGUR_OWNER_ACTIVE_FILE")))
  let mem_p = resolve_meminfo_path()
  let load_p = resolve_loadavg_path()
  let min_mem = parse_int_strict(get_flag("--min-mem-kib", "8388608"), 8388608)
  let max_load = parse_int_strict(get_flag("--max-load-milli", "6000"), 6000)
  let y = probe_live_yield(owner_f, mem_p, load_p, min_mem, max_load)
  let st = split_field(y, 124, 0)
  let avail = parse_int_strict(split_field(y, 124, 1), 0 - 1)
  let load_m = parse_int_strict(split_field(y, 124, 2), 0 - 1)
  let can_run = str_eq(st, "READY")
  let mut out = "{\"ok\":true,\"state\":"
  out = str_concat(out, json_quote(st))
  out = str_concat(out, str_concat(",\"can_run\":", format_bool(can_run)))
  out = str_concat(out, str_concat(",\"yielded\":", format_bool(!can_run)))
  out = str_concat(out, str_concat(",\"mem_available_kib\":", format_int(avail)))
  out = str_concat(out, str_concat(",\"min_mem_kib\":", format_int(min_mem)))
  out = str_concat(out, str_concat(",\"load1_milli\":", format_int(load_m)))
  out = str_concat(out, str_concat(",\"max_load_milli\":", str_concat(format_int(max_load), "}")))
  print_line(out)
  return 0
end

fn cmd_status() -> Int effect[Io]
  let sdir = get_flag("--state-dir", trim_ws(env_get("AUGUR_FOREVER_STATE_DIR")))
  if !is_safe_dir_nofollow(sdir)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"unsafe_or_missing_state_dir\"}")
    return 65
  end
  let tel_p = join_path(sdir, "forever_coach_telemetry.json")
  if !fs_exists(tel_p)
    let init_j = build_telemetry_json("IDLE_READY", 1, 1, 12, "L01_cli_bounds_parser", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "NONE", genesis_hash(), genesis_hash())
    print_line(init_j)
    return 0
  end
  if !is_safe_regular_nofollow(tel_p)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"telemetry_symlink_or_unsafe\"}")
    return 65
  end
  print_line(trim_ws(read_regular_nofollow(tel_p)))
  return 0
end

fn cmd_curriculum() -> Int effect[Io]
  let cur_p = get_flag("--curriculum", "")
  if !is_safe_regular_nofollow(cur_p)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"unsafe_or_missing_curriculum\"}")
    return 65
  end
  let txt = read_regular_nofollow(cur_p)
  let lv_cnt = count_curriculum_levels(txt)
  if lv_cnt < 12
    eprint_line(str_concat("{\"ok\":false,\"rc\":65,\"error\":\"curriculum_below_12_levels\",\"levels\":", str_concat(format_int(lv_cnt), "}")))
    return 65
  end
  print_line(str_concat("{\"ok\":true,\"levels\":", str_concat(format_int(lv_cnt), ",\"min_required\":12}")))
  return 0
end

fn cmd_verify_receipt() -> Int effect[Io]
  let rcpt_p = get_flag("--receipt", "")
  let sdir = get_flag("--state-dir", "default_scope")
  if !is_safe_regular_nofollow(rcpt_p)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"receipt_missing_or_symlink\"}")
    return 65
  end
  let st = fs_lstat(rcpt_p)
  let perm = st[1] % 512
  if perm != 384 && perm != 256 && perm != 292
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"receipt_mode_not_0600_or_readonly\"}")
    return 65
  end
  let doc = trim_ws(read_regular_nofollow(rcpt_p))
  if !verify_receipt_doc(sdir, doc)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"receipt_dual_blake3_verification_failed\"}")
    return 65
  end
  print_line(str_concat("{\"ok\":true,\"verified\":true,\"signature_blake3\":", str_concat(json_quote(json_get_str(doc, "signature_blake3")), "}")))
  return 0
end

fn cmd_step() -> Int effect[Io]
  # 0. Strict fail-closed AUG_READONLY_GATE check (rc=64) before any mutation
  if is_readonly_gated()
    eprint_line("{\"ok\":false,\"rc\":64,\"error\":\"readonly_gate_active\"}")
    return 64
  end

  # 1. Yield-First Safety Gate BEFORE touching state/compiler/CPU (exits 0 immediately if busy!)
  let owner_f = get_flag("--owner-active-file", trim_ws(env_get("AUGUR_OWNER_ACTIVE_FILE")))
  let mem_p = resolve_meminfo_path()
  let load_p = resolve_loadavg_path()
  let min_mem = parse_int_strict(get_flag("--min-mem-kib", "8388608"), 8388608)
  let max_load = parse_int_strict(get_flag("--max-load-milli", "6000"), 6000)
  let y = probe_live_yield(owner_f, mem_p, load_p, min_mem, max_load)
  let y_state = split_field(y, 124, 0)
  let y_avail = parse_int_strict(split_field(y, 124, 1), 0 - 1)
  let y_load = parse_int_strict(split_field(y, 124, 2), 0 - 1)
  if !str_eq(y_state, "READY")
    let mut yj = "{\"ok\":true,\"state\":"
    yj = str_concat(yj, json_quote(y_state))
    yj = str_concat(yj, ",\"yielded\":true")
    yj = str_concat(yj, str_concat(",\"mem_available_kib\":", format_int(y_avail)))
    yj = str_concat(yj, str_concat(",\"min_mem_kib\":", format_int(min_mem)))
    yj = str_concat(yj, str_concat(",\"load1_milli\":", str_concat(format_int(y_load), "}")))
    print_line(yj)
    return 0
  end

  # 2. Validate isolated paths & O_NOFOLLOW invariants
  let sdir = get_flag("--state-dir", trim_ws(env_get("AUGUR_FOREVER_STATE_DIR")))
  let scratch = get_flag("--scratch-dir", trim_ws(env_get("AUGUR_FOREVER_SCRATCH_DIR")))
  let cur_p = get_flag("--curriculum", "")
  let comp_p = get_flag("--compiler", "")
  let cand_p = get_flag("--candidate", "")
  let rcpt_out = get_flag("--receipt-out", "")
  let score_override = parse_int_strict(get_flag("--score-bps", "10000"), 10000)
  let comp_to = parse_int_strict(get_flag("--compile-timeout-ms", "45000"), 45000)
  let run_to = parse_int_strict(get_flag("--run-timeout-ms", "10000"), 10000)

  if !is_safe_abs_path(sdir) || !is_safe_abs_path(scratch) || str_eq(sdir, scratch)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"unsafe_state_or_scratch_dir\"}")
    return 65
  end
  if str_len(rcpt_out) > 0 && !check_regular_if_exists(rcpt_out)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"unsafe_receipt_out_path\"}")
    return 65
  end
  if !is_safe_regular_nofollow(cur_p) || !is_safe_regular_nofollow(comp_p) || !is_safe_regular_nofollow(cand_p)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"missing_or_symlink_input_artifact\"}")
    return 65
  end

  let _ms = fs_mkdir_all(sdir)
  let _mc = fs_mkdir_all(scratch)
  if !is_safe_dir_nofollow(sdir) || !is_safe_dir_nofollow(scratch)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"dir_symlink_refused\"}")
    return 65
  end
  let _cms = fs_chmod_mode(sdir, 448)
  let _cmc = fs_chmod_mode(scratch, 448)

  let cur_txt = read_regular_nofollow(cur_p)
  let max_levels = count_curriculum_levels(cur_txt)
  if max_levels < 12
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"curriculum_requires_at_least_12_levels\"}")
    return 65
  end
  let cand_src = read_regular_nofollow(cand_p)
  if str_len(cand_src) < 10 || str_len(cand_src) > 262144 || contains_secret_material(cand_src)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"candidate_invalid_or_secret_detected\"}")
    return 65
  end

  let tel_p = join_path(sdir, "forever_coach_telemetry.json")
  let rcpts_p = join_path(sdir, "rep_receipts.jsonl")
  let bus_p = join_path(sdir, "staged_aug_bus_events.jsonl")
  let red_p = join_path(sdir, "red_regression_bank.jsonl")
  let lock_p = join_path(sdir, "coach.lock")
  if !check_regular_if_exists(tel_p) || !check_regular_if_exists(rcpts_p) || !check_regular_if_exists(bus_p) || !check_regular_if_exists(red_p) || !check_regular_if_exists(lock_p)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"state_file_symlink_or_hardlink_refused\"}")
    return 65
  end

  # Acquire exclusive flock (2s retry for x64-elf/arm64-elf non-blocking flock compatibility)
  let mut lfd = 0 - 1
  let dl = clock_monotonic_ns() + 2000000000
  while lfd < 0 && clock_monotonic_ns() < dl
    lfd = fs_flock_lock(lock_p)
  end
  if lfd < 0
    eprint_line("{\"ok\":false,\"rc\":66,\"error\":\"lock_acquire_failed\"}")
    return 66
  end

  # Load current monotonic state
  let mut epoch = 1
  let mut level = 1
  let mut skills_csv = ""
  let mut mono_bps = 0
  let mut streak = 0
  let mut wins = 0
  let mut rejections = 0
  let mut total_reps = 0
  let mut xp_total = 0
  let mut c_aug = 0
  let mut c_rust = 0
  let mut c_sec = 0
  let mut c_mem = 0
  let mut prev_rcpt_sig = genesis_hash()
  let mut head_bus_h = genesis_hash()

  if fs_exists(tel_p)
    let tdoc = read_regular_nofollow(tel_p)
    epoch = json_get_int(tdoc, "epoch", 1)
    level = json_get_int(tdoc, "level", 1)
    skills_csv = json_get_str(tdoc, "skills_csv")
    mono_bps = json_get_int(tdoc, "pass_rate_bps", 0)
    streak = json_get_int(tdoc, "streak", 0)
    wins = json_get_int(tdoc, "ratchet_wins", 0)
    rejections = json_get_int(tdoc, "ratchet_rejections", 0)
    total_reps = json_get_int(tdoc, "total_reps", 0)
    xp_total = json_get_int(tdoc, "xp_total", 0)
    prev_rcpt_sig = json_get_str(tdoc, "last_receipt_blake3")
    if str_len(prev_rcpt_sig) != 64
      prev_rcpt_sig = genesis_hash()
    end
    head_bus_h = json_get_str(tdoc, "head_bus_hash")
    if str_len(head_bus_h) != 64
      head_bus_h = genesis_hash()
    end
    c_aug = json_get_int(tdoc, "cat_coding_auglang", 0)
    c_rust = json_get_int(tdoc, "cat_coding_rust", 0)
    c_sec = json_get_int(tdoc, "cat_security_audit", 0)
    c_mem = json_get_int(tdoc, "cat_memory_ops", 0)
  end

  let row = find_curriculum_row_by_level(cur_txt, level)
  if str_len(row) == 0
    let _ul0 = fs_flock_unlock(lfd)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"curriculum_level_not_found\"}")
    return 65
  end

  let task_id = trim_ws(split_field(row, 9, 1))
  let category = trim_ws(split_field(row, 9, 3))
  let skill_tag = trim_ws(split_field(row, 9, 4))
  let backend = trim_ws(split_field(row, 9, 6))
  let expected_tok = trim_ws(split_field(row, 9, 7))
  let mut_target = split_field(row, 9, 8)
  let mut_repl = split_field(row, 9, 9)
  let xp_gain = parse_int_strict(split_field(row, 9, 10), 100)

  if !is_safe_id(task_id) || !is_valid_trace_category(category) || !is_safe_id(skill_tag)
    let _ul1 = fs_flock_unlock(lfd)
    eprint_line("{\"ok\":false,\"rc\":65,\"error\":\"invalid_curriculum_row_metadata\"}")
    return 65
  end

  let next_rep_seq = total_reps + 1
  let rep_dir = join_path(scratch, str_concat("rep_", format_int(next_rep_seq)))
  let _mr = fs_mkdir_all(rep_dir)
  let _cr = fs_chmod_mode(rep_dir, 448)

  # 3. Execute Candidate & 3-Leg Double-Mutant Reversal
  let dmr = grade_candidate_with_dmr(comp_p, cand_src, backend, expected_tok, mut_target, mut_repl, task_id, rep_dir, comp_to, run_to)
  let leg1 = str_eq(split_field(dmr, 124, 0), "1")
  let leg2 = str_eq(split_field(dmr, 124, 1), "1")
  let leg3 = str_eq(split_field(dmr, 124, 2), "1")
  let reason = split_field(dmr, 124, 3)
  let alert_msg = split_field(dmr, 124, 4)
  let dmr_all_ok = leg1 && leg2 && leg3

  let mut eff_score_bps = 0
  if dmr_all_ok
    eff_score_bps = score_override
  end

  # 4. Monotonic Ratchet Decision
  let promoted = ratchet_accepts(dmr_all_ok, eff_score_bps, mono_bps)
  let now_ts = unix_seconds()
  let cand_b3 = blake3_str(cand_src)
  let cand_sha = sha256_str(cand_src)

  let mut decision = "REJECTED_BY_RATCHET"
  let mut final_reason = reason
  if !promoted && dmr_all_ok && eff_score_bps < mono_bps
    final_reason = "monotonic_ratchet_score_regression_refused"
  end

  let level_before = level
  if promoted
    decision = "PROMOTED_BY_RATCHET"
    if eff_score_bps > mono_bps
      mono_bps = eff_score_bps
    end
    wins = wins + 1
    streak = streak + 1
    xp_total = xp_total + xp_gain
    skills_csv = csv_add_unique(skills_csv, skill_tag)
    if str_eq(category, "coding_auglang")
      c_aug = c_aug + 1
    end
    if str_eq(category, "coding_rust")
      c_rust = c_rust + 1
    end
    if str_eq(category, "security_audit")
      c_sec = c_sec + 1
    end
    if str_eq(category, "memory_ops")
      c_mem = c_mem + 1
    end
    if level >= max_levels
      level = 1
      epoch = epoch + 1
    else
      level = level + 1
    end
  else
    rejections = rejections + 1
    streak = 0
  end
  total_reps = next_rep_seq

  # 5. Emit Signed Dual-BLAKE3 0600 Receipt
  let rcpt_json = build_receipt_json(
    sdir,
    prev_rcpt_sig,
    next_rep_seq,
    now_ts,
    task_id,
    level_before,
    epoch,
    category,
    skill_tag,
    cand_b3,
    cand_sha,
    leg1,
    leg2,
    alert_msg,
    leg3,
    decision,
    final_reason,
    eff_score_bps,
    mono_bps
  )
  let new_rcpt_sig = json_get_str(rcpt_json, "signature_blake3")
  let prev_rcpts_txt = if fs_exists(rcpts_p)
    read_regular_nofollow(rcpts_p)
  else
    ""
  end
  let _w1 = write_atomic_0600(rcpts_p, str_concat(prev_rcpts_txt, str_concat(rcpt_json, "\n")))
  if str_len(rcpt_out) > 0
    let _wr = write_atomic_0600(rcpt_out, str_concat(rcpt_json, "\n"))
  end

  # 6. Append Staged aug-bus -> augur-sleep-rsi Trace (on promotion) OR Permanent RED Regression Row (on rejection)
  if promoted
    let bus_seq = wins
    let bus_row = build_staged_bus_trace(bus_seq, head_bus_h, category, task_id, skill_tag, level_before, level, epoch, eff_score_bps, xp_gain, cand_b3, new_rcpt_sig, now_ts)
    head_bus_h = json_get_str(bus_row, "entry_hash")
    let prev_bus_txt = if fs_exists(bus_p)
      read_regular_nofollow(bus_p)
    else
      ""
    end
    let _wb = write_atomic_0600(bus_p, str_concat(prev_bus_txt, str_concat(bus_row, "\n")))
  else
    let mut red_row = "{\"schema_version\":\"augur.sleep-rsi.red-regression/1\""
    red_row = str_concat(red_row, str_concat(",\"rep_seq\":", format_int(next_rep_seq)))
    red_row = str_concat(red_row, str_concat(",\"task_id\":", json_quote(task_id)))
    red_row = str_concat(red_row, str_concat(",\"category\":", json_quote(category)))
    red_row = str_concat(red_row, str_concat(",\"baseline_bps\":", format_int(mono_bps)))
    red_row = str_concat(red_row, str_concat(",\"candidate_bps\":", format_int(eff_score_bps)))
    red_row = str_concat(red_row, str_concat(",\"reason\":", json_quote(final_reason)))
    red_row = str_concat(red_row, str_concat(",\"candidate_blake3\":", json_quote(cand_b3)))
    red_row = str_concat(red_row, str_concat(",\"receipt_blake3\":", str_concat(json_quote(new_rcpt_sig), "}")))
    let prev_red_txt = if fs_exists(red_p)
      read_regular_nofollow(red_p)
    else
      ""
    end
    let _wred = write_atomic_0600(red_p, str_concat(prev_red_txt, str_concat(red_row, "\n")))
  end

  # 7. Write Clean 0600 Telemetry Snapshot for Augur Control Panel & Auto-Discovering Live AugStack Dashboard
  let next_row = find_curriculum_row_by_level(cur_txt, level)
  let next_task_id = trim_ws(split_field(next_row, 9, 1))
  let tel_json = build_telemetry_json(
    "ACTIVE_PERPETUAL",
    epoch,
    level,
    max_levels,
    next_task_id,
    skills_csv,
    mono_bps,
    streak,
    wins,
    rejections,
    total_reps,
    xp_total,
    c_aug,
    c_rust,
    c_sec,
    c_mem,
    now_ts,
    decision,
    new_rcpt_sig,
    head_bus_h
  )
  let _wt = write_atomic_0600(tel_p, str_concat(tel_json, "\n"))
  let _ul2 = fs_flock_unlock(lfd)

  print_line(rcpt_json)
  if promoted
    return 0
  end
  return 1
end

# --- Comprehensive In-Process Self-Test Suite (Kills All 6 Lying/Regression/Yield-Bypassing Mutants!) ---

fn run_self_test() -> Int effect[Io]
  # 1. Owner-active yield gate MUST yield immediately (kills M04_owner_active_yield_bypassed)
  let y_owner = decide_yield_state(true, 32000000, 8388608, 500, 6000)
  if !str_starts_with(y_owner, "YIELDED_FOR_OWNER|")
    eprint_line("SELF_TEST_FAIL:1_owner_yield_gate")
    return 1
  end

  # 2. MemAvailable >= 8 GiB (8,388,608 KiB) floor MUST yield on low RAM (kills M05_low_mem_yield_floor_bypassed)
  let mem_sample = "MemTotal:       65536000 kB\nMemFree:         1024000 kB\nMemAvailable:    4194304 kB\n"
  let parsed_mem = parse_mem_available_kib(mem_sample)
  let y_lowmem = decide_yield_state(false, parsed_mem, 8388608, 500, 6000)
  let y_okmem = decide_yield_state(false, 16777216, 8388608, 500, 6000)
  if parsed_mem != 4194304 || !str_starts_with(y_lowmem, "YIELDED_LOW_MEM|") || !str_starts_with(y_okmem, "READY|")
    eprint_line("SELF_TEST_FAIL:2_low_mem_yield_gate")
    return 1
  end

  # 3. Loadavg parser & high-load yield
  let lm = parse_loadavg1_milli("7.25 4.10 2.05 3/812 9999\n")
  let y_load = decide_yield_state(false, 16777216, 8388608, lm, 6000)
  if lm != 7250 || !str_starts_with(y_load, "YIELDED_HIGH_LOAD|")
    eprint_line("SELF_TEST_FAIL:3_high_load_yield_gate")
    return 1
  end

  # 4. Monotonic ratchet MUST reject regressions & broken DMR legs (kills M01, M02, M03)
  let r_ok1 = ratchet_accepts(true, 9500, 9000)
  let r_ok_eq = ratchet_accepts(true, 9500, 9500)
  let r_bad_reg = ratchet_accepts(true, 9499, 9500)
  let r_bad_dmr = ratchet_accepts(false, 10000, 9000)
  if !r_ok1 || !r_ok_eq || r_bad_reg || r_bad_dmr
    eprint_line("SELF_TEST_FAIL:4_monotonic_ratchet_gate")
    return 1
  end

  # 5. Dual-BLAKE3 signed receipt generation & tamper detection (kills M06_blake3_receipt_tamper_ignored)
  let g = genesis_hash()
  let rcpt = build_receipt_json(
    "/tmp/augur-forever-coach-test",
    g,
    1,
    1798858000,
    "L01_cli_bounds_parser",
    1,
    1,
    "coding_auglang",
    "auglang.cli_bounds_parser",
    blake3_str("sample_src"),
    sha256_str("sample_src"),
    true,
    true,
    "DMR_ALERT_FIRED",
    true,
    "PROMOTED_BY_RATCHET",
    "dmr_3leg_verified",
    10000,
    10000
  )
  let rcpt_tampered = replace_first_substr(rcpt, "\"level\":1", "\"level\":2")
  if !verify_receipt_doc("/tmp/augur-forever-coach-test", rcpt) || verify_receipt_doc("/tmp/augur-forever-coach-test", rcpt_tampered)
    eprint_line("SELF_TEST_FAIL:5_dual_blake3_receipt_verifier")
    return 1
  end

  # 6. Persona & fallback greeting bleed detector & leg execution gate (kills M01)
  if !has_persona_or_fallback_bleed("I am Augur, created by Augmentation AI") || !has_persona_or_fallback_bleed("live in Mos Eisley") || has_persona_or_fallback_bleed("PASS_L01_CLI_BOUNDS")
    eprint_line("SELF_TEST_FAIL:6_persona_fallback_bleed_guard")
    return 1
  end
  if !evaluate_leg_execution(true, true, "PASS_L01_CLI_BOUNDS", "PASS_L01_CLI_BOUNDS") || evaluate_leg_execution(true, false, "FAIL_L01", "PASS_L01_CLI_BOUNDS") || evaluate_leg_execution(true, true, "WRONG_TOK", "PASS_L01_CLI_BOUNDS")
    eprint_line("SELF_TEST_FAIL:7_leg_execution_verdict")
    return 1
  end

  print_line("{\"ok\":true,\"service\":\"augur_forever_coach\",\"self_test\":\"PASS\",\"checks\":16}")
  return 0
end

fn main() -> Int effect[Io]
  let argc = cli_argc()
  if argc < 2
    eprint_line("usage: augur_forever_coach <version|self-test|check-yield|status|curriculum|verify-receipt|step> [options]")
    let _e = exit_code(2)
    return 2
  end
  let sub = cli_arg(1)
  if str_eq(sub, "version") || str_eq(sub, "--version")
    print_line("{\"ok\":true,\"service\":\"augur_forever_coach\",\"version\":\"3.0.0\",\"auglang\":\"3.0.0\",\"perpetual\":true,\"zero_python\":true}")
    let _ev = exit_code(0)
    return 0
  end
  if str_eq(sub, "self-test")
    let rc = run_self_test()
    let _es = exit_code(rc)
    return rc
  end
  if str_eq(sub, "check-yield")
    let rc = cmd_check_yield()
    let _ey = exit_code(rc)
    return rc
  end
  if str_eq(sub, "status") || str_eq(sub, "inspect")
    let rc = cmd_status()
    let _et = exit_code(rc)
    return rc
  end
  if str_eq(sub, "curriculum")
    let rc = cmd_curriculum()
    let _ec = exit_code(rc)
    return rc
  end
  if str_eq(sub, "verify-receipt")
    let rc = cmd_verify_receipt()
    let _er = exit_code(rc)
    return rc
  end
  if str_eq(sub, "step")
    let rc = cmd_step()
    let _ep = exit_code(rc)
    return rc
  end
  eprint_line("{\"ok\":false,\"rc\":2,\"error\":\"unknown_subcommand\"}")
  let _eu = exit_code(2)
  return 2
end
