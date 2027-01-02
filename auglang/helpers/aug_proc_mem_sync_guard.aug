module aug_proc_mem_sync_guard

import std.fs
import std.os

# Pure-AugLang v3.0.0 deterministic procedural-memory shrink-guard and manifest diff verifier.
# Zero Python, zero Go, zero Node, zero Rust, zero Bash shims; zero extern fn.
# Exit codes: 0=PASS, 64=AUG_READONLY_GATE/usage, 65=DATAERR/regression/path, 66=raw secret.

fn itoa_pos(n: Int) -> Str effect[Pure]
  if n == 0
    return "0"
  end
  let digits = "0123456789"
  let mut v = n
  let mut out = ""
  while v > 0
    let d = v - ((v / 10) * 10)
    out = str_concat(str_slice(digits, d, d + 1), out)
    v = v / 10
  end
  return out
end

fn is_ws_trim(b: Int) -> Bool effect[Pure]
  return b == 32 || b == 9
end

fn is_disallowed_ctrl_byte(b: Int) -> Bool effect[Pure]
  if b == 9
    return false
  end
  return b < 32 || b == 127
end

fn has_disallowed_ctrl(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  let mut i = 0
  while i < n
    if is_disallowed_ctrl_byte(str_byte(s, i))
      return true
    end
    i = i + 1
  end
  return false
end

fn trim_spaces_tabs(s: Str) -> Str effect[Pure]
  let n = str_len(s)
  let mut a = 0
  while a < n && is_ws_trim(str_byte(s, a))
    a = a + 1
  end
  let mut b = n
  while b > a && is_ws_trim(str_byte(s, b - 1))
    b = b - 1
  end
  return str_slice(s, a, b)
end

fn to_lower(s: Str) -> Str effect[Pure]
  let lo = "abcdefghijklmnopqrstuvwxyz"
  let n = str_len(s)
  let mut out = ""
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b >= 65 && b <= 90
      let idx = b - 65
      out = str_concat(out, str_slice(lo, idx, idx + 1))
    else
      out = str_concat(out, str_slice(s, i, i + 1))
    end
    i = i + 1
  end
  return out
end

fn has_prefix(s: Str, pref: Str) -> Bool effect[Pure]
  let pn = str_len(pref)
  if str_len(s) < pn
    return false
  end
  return str_eq(str_slice(s, 0, pn), pref)
end

fn ro_gate_allowed() -> Bool effect[Io]
  let raw = env_get("AUG_READONLY_GATE")
  # Reject raw control bytes (< 32 except TAB, or DEL) BEFORE space/tab trim.
  if has_disallowed_ctrl(raw)
    return false
  end
  let norm = to_lower(trim_spaces_tabs(raw))
  return str_eq(norm, "") || str_eq(norm, "0") || str_eq(norm, "false") || str_eq(norm, "no") || str_eq(norm, "off")
end

fn is_safe_abs_path(p: Str) -> Bool effect[Pure]
  let n = str_len(p)
  if n < 2 || n > 512 || !has_prefix(p, "/")
    return false
  end
  if has_disallowed_ctrl(p) || str_contains(p, "//")
    return false
  end
  let padded = str_concat(p, "/")
  if str_contains(padded, "/../") || str_contains(padded, "/./")
    return false
  end
  let live_pref = "/etc/augur/protected-live-store"
  if str_eq(p, live_pref) || has_prefix(p, str_concat(live_pref, "/"))
    return false
  end
  return true
end

fn has_ancestor_symlink(path: Str) -> Bool effect[Io]
  if !is_safe_abs_path(path)
    return true
  end
  let n = str_len(path)
  let mut i = 1
  while i <= n
    let at_end = i == n
    let is_sep = !at_end && str_byte(path, i) == 47
    if at_end || is_sep
      let pref = str_slice(path, 0, i)
      if str_len(pref) > 0 && !str_eq(pref, "/")
        let st = fs_stat_nofollow(pref)
        if len(st) >= 6 && st[0] == 1 && st[5] != 0
          return true
        end
      end
    end
    i = i + 1
  end
  return false
end

fn guard_regular_file(path: Str) -> Int effect[Io]
  if !is_safe_abs_path(path)
    return 4
  end
  if has_ancestor_symlink(path)
    return 2
  end
  let st = fs_stat_nofollow(path)
  if len(st) < 7 || st[0] != 1
    return 1
  end
  if st[5] != 0
    return 2
  end
  if st[3] != 1
    return 1
  end
  if st[6] != 1
    return 3
  end
  return 0
end

fn guard_write_target(path: Str) -> Int effect[Io]
  if !is_safe_abs_path(path)
    return 4
  end
  if has_ancestor_symlink(path)
    return 2
  end
  let st = fs_stat_nofollow(path)
  if len(st) >= 7 && st[0] == 1
    if st[5] != 0
      return 2
    end
    if st[3] != 1
      return 4
    end
    if st[6] != 1
      return 3
    end
  end
  return 0
end

fn str_find_pos(hay: Str, needle: Str) -> Int effect[Pure]
  let hn = str_len(hay)
  let nn = str_len(needle)
  if nn == 0
    return 0
  end
  if nn > hn
    return -1
  end
  let mut i = 0
  while i + nn <= hn
    if str_eq(str_slice(hay, i, i + nn), needle)
      return i
    end
    i = i + 1
  end
  return -1
end

fn is_boundary_char(b: Int) -> Bool effect[Pure]
  let alnum = (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b == 95
  return !alnum
end

fn match_token_family(s: Str, pref: Str, min_tail: Int, allow_dash: Bool) -> Bool effect[Pure]
  let n = str_len(s)
  let pn = str_len(pref)
  let mut start = 0
  while start + pn + min_tail <= n
    let rem = str_slice(s, start, n)
    let pos = str_find_pos(rem, pref)
    if pos < 0
      return false
    end
    let idx = start + pos
    let mut prev_ok = idx == 0
    if !prev_ok
      prev_ok = is_boundary_char(str_byte(s, idx - 1))
    end
    if prev_ok
      let mut j = idx + pn
      let mut cnt = 0
      let mut go = true
      while j < n && go
        let c = str_byte(s, j)
        let ok = (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 95 || (allow_dash && c == 45)
        if !ok
          go = false
        else
          cnt = cnt + 1
          j = j + 1
        end
      end
      if cnt >= min_tail
        return true
      end
    end
    start = idx + 1
  end
  return false
end

fn has_jwt_shape(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  let pref = str_concat("ey", "J")
  let mut start = 0
  while start + 36 <= n
    let rem = str_slice(s, start, n)
    let pos = str_find_pos(rem, pref)
    if pos < 0
      return false
    end
    let idx = start + pos
    let mut prev_ok = idx == 0
    if !prev_ok
      prev_ok = is_boundary_char(str_byte(s, idx - 1))
    end
    if prev_ok
      let mut j = idx
      let mut dots = 0
      let mut seg1 = 0
      let mut seg2 = 0
      let mut seg3 = 0
      let mut go = true
      while j < n && go
        let c = str_byte(s, j)
        if c == 46
          dots = dots + 1
          if dots > 2
            go = false
          else
            j = j + 1
          end
        else
          let ok = (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 95 || c == 45
          if !ok
            go = false
          else
            if dots == 0
              seg1 = seg1 + 1
            else if dots == 1
              seg2 = seg2 + 1
            else
              seg3 = seg3 + 1
            end
            j = j + 1
          end
        end
      end
      if dots == 2 && seg1 >= 10 && seg2 >= 10 && seg3 >= 10
        return true
      end
    end
    start = idx + 1
  end
  return false
end

fn has_raw_secret(s: Str) -> Bool effect[Pure]
  # Runtime-assembled prefixes across 11+ secret families (zero literal secrets in source).
  if match_token_family(s, str_concat("sk", "-"), 14, true)
    return true
  end
  if match_token_family(s, str_concat("AI", "za"), 18, true)
    return true
  end
  if match_token_family(s, str_concat("gh", "p_"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("gh", "o_"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("gh", "u_"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("gh", "s_"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("gh", "r_"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("github", "_pat_"), 18, false)
    return true
  end
  if match_token_family(s, str_concat("hf", "_"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("AK", "IA"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("AS", "IA"), 16, false)
    return true
  end
  if match_token_family(s, str_concat("xox", "b-"), 12, true)
    return true
  end
  if match_token_family(s, str_concat("xox", "p-"), 12, true)
    return true
  end
  if match_token_family(s, str_concat("wh", "sec_"), 18, false)
    return true
  end
  if match_token_family(s, str_concat("ts", "key-"), 16, true)
    return true
  end
  if match_token_family(s, str_concat("hs", "key-"), 16, true)
    return true
  end
  if match_token_family(s, str_concat("au", "g_"), 16, false)
    return true
  end
  if has_jwt_shape(s)
    return true
  end
  let pem_b = str_concat("PRIVATE", " KEY")
  if str_contains(s, pem_b)
    let mut k = 0
    let sn = str_len(s)
    while k + 11 <= sn
      if str_byte(s, k) == 45 && str_byte(s, k + 1) == 45 && str_byte(s, k + 2) == 45 && str_byte(s, k + 3) == 45 && str_byte(s, k + 4) == 45 && str_byte(s, k + 5) == 66 && str_byte(s, k + 6) == 69 && str_byte(s, k + 7) == 71 && str_byte(s, k + 8) == 73 && str_byte(s, k + 9) == 78 && str_byte(s, k + 10) == 32
        return true
      end
      k = k + 1
    end
  end
  return false
end

fn is_hex64(s: Str) -> Bool effect[Pure]
  if str_len(s) != 64
    return false
  end
  let mut i = 0
  while i < 64
    let b = str_byte(s, i)
    let ok = (b >= 48 && b <= 57) || (b >= 97 && b <= 102)
    if !ok
      return false
    end
    i = i + 1
  end
  return true
end

fn is_pos_int(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  if n == 0 || n > 12
    return false
  end
  let mut nonzero = false
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b < 48 || b > 57
      return false
    end
    if b > 48
      nonzero = true
    end
    i = i + 1
  end
  return nonzero
end

fn is_valid_slug(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  if n == 0 || n > 81
    return false
  end
  if str_eq(s, ".") || str_eq(s, "..") || str_contains(s, "..")
    return false
  end
  let f = str_byte(s, 0)
  if !((f >= 97 && f <= 122) || (f >= 48 && f <= 57))
    return false
  end
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    let ok = (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95 || b == 46
    if !ok
      return false
    end
    i = i + 1
  end
  return true
end

fn is_valid_root_label(s: Str) -> Bool effect[Pure]
  return str_eq(s, "agents_skills") || str_eq(s, "cloudroom_skills") || str_eq(s, "memory_skills")
end

fn is_valid_review_id(s: Str, allow_pending: Bool) -> Bool effect[Pure]
  let n = str_len(s)
  if n < 2 || n > 64
    return false
  end
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    let ok = (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b == 45 || b == 95 || b == 35 || b == 46
    if !ok
      return false
    end
    i = i + 1
  end
  if !allow_pending && has_prefix(to_lower(s), "pending")
    return false
  end
  return true
end

fn count_tabs(line: Str) -> Int effect[Pure]
  let n = str_len(line)
  let mut cnt = 0
  let mut i = 0
  while i < n
    if str_byte(line, i) == 9
      cnt = cnt + 1
    end
    i = i + 1
  end
  return cnt
end

fn split_tab(line: Str, idx: Int) -> Str effect[Pure]
  let n = str_len(line)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_sep = !at_end && str_byte(line, i) == 9
    if at_end || is_sep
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

fn nl_has(hay_nl: Str, item: Str) -> Bool effect[Pure]
  if str_len(hay_nl) == 0
    return false
  end
  let h = str_concat("\n", str_concat(hay_nl, "\n"))
  let q = str_concat("\n", str_concat(item, "\n"))
  return str_contains(h, q)
end

fn nl_add_unique(hay_nl: Str, item: Str) -> Str effect[Pure]
  if nl_has(hay_nl, item)
    return hay_nl
  end
  if str_len(hay_nl) == 0
    return item
  end
  return str_concat(hay_nl, str_concat("\n", item))
end

fn nl_count(hay_nl: Str) -> Int effect[Pure]
  let n = str_len(hay_nl)
  if n == 0
    return 0
  end
  let mut cnt = 1
  let mut i = 0
  while i < n
    if str_byte(hay_nl, i) == 10
      cnt = cnt + 1
    end
    i = i + 1
  end
  return cnt
end

fn nl_subtract(a_nl: Str, b_nl: Str) -> Str effect[Pure]
  let n = str_len(a_nl)
  if n == 0
    return ""
  end
  let mut out = ""
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(a_nl, i) == 10
    if at_end || is_nl
      if i > start
        let item = str_slice(a_nl, start, i)
        if !nl_has(b_nl, item)
          out = nl_add_unique(out, item)
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return out
end

fn nl_intersect(a_nl: Str, b_nl: Str) -> Str effect[Pure]
  let n = str_len(a_nl)
  if n == 0
    return ""
  end
  let mut out = ""
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(a_nl, i) == 10
    if at_end || is_nl
      if i > start
        let item = str_slice(a_nl, start, i)
        if nl_has(b_nl, item)
          out = nl_add_unique(out, item)
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return out
end

fn json_escape(s: Str) -> Str effect[Pure]
  let n = str_len(s)
  let mut out = ""
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b == 34
      out = str_concat(out, "\\\"")
    else if b == 92
      out = str_concat(out, "\\\\")
    else if b >= 32 && b < 127
      out = str_concat(out, str_slice(s, i, i + 1))
    end
    i = i + 1
  end
  return out
end

fn nl_to_json_array(hay_nl: Str) -> Str effect[Pure]
  let n = str_len(hay_nl)
  if n == 0
    return "[]"
  end
  let mut out = "["
  let mut first = true
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(hay_nl, i) == 10
    if at_end || is_nl
      if i > start
        let item = str_slice(hay_nl, start, i)
        if !first
          out = str_concat(out, ",")
        end
        out = str_concat(out, str_concat("\"", str_concat(json_escape(item), "\"")))
        first = false
      end
      start = i + 1
    end
    i = i + 1
  end
  return str_concat(out, "]")
end

fn validate_manifest_text(raw: Str) -> Str effect[Pure]
  if has_raw_secret(raw)
    return "ERR:66:ERR_RAW_SECRET_DETECTED"
  end
  let n = str_len(raw)
  let mut keys_nl = ""
  let mut rows = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(raw, i) == 10
    if at_end || is_nl
      let mut end_i = i
      if end_i > start && str_byte(raw, end_i - 1) == 13
        end_i = end_i - 1
      end
      if end_i > start
        let line = str_slice(raw, start, end_i)
        let tline = trim_spaces_tabs(line)
        if str_len(tline) > 0 && !has_prefix(tline, "#")
          if has_disallowed_ctrl(line)
            return "ERR:65:ERR_CTRL_BYTE"
          end
          if count_tabs(line) != 3
            return "ERR:65:ERR_BAD_MANIFEST_COLS"
          end
          let nm = split_tab(line, 0)
          let rl = split_tab(line, 1)
          let sh = split_tab(line, 2)
          let by = split_tab(line, 3)
          if !is_valid_slug(nm)
            return str_concat("ERR:65:ERR_BAD_SKILL_SLUG:", nm)
          end
          if !is_valid_root_label(rl)
            return str_concat("ERR:65:ERR_BAD_ROOT_LABEL:", rl)
          end
          if !is_hex64(sh)
            return str_concat("ERR:65:ERR_BAD_SHA256:", nm)
          end
          if !is_pos_int(by)
            return str_concat("ERR:65:ERR_EMPTY_SKILL:", nm)
          end
          let key = str_concat(nm, str_concat("/", rl))
          if nl_has(keys_nl, key)
            return str_concat("ERR:65:ERR_DUPLICATE_SKILL:", key)
          end
          keys_nl = nl_add_unique(keys_nl, key)
          rows = rows + 1
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  if rows == 0
    return "ERR:65:ERR_EMPTY_MANIFEST"
  end
  return "OK"
end

fn load_retired_names(raw: Str, allow_pending: Bool) -> Str effect[Pure]
  if has_raw_secret(raw)
    return "ERR:66:ERR_RAW_SECRET_DETECTED"
  end
  let n = str_len(raw)
  let mut names_nl = ""
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(raw, i) == 10
    if at_end || is_nl
      let mut end_i = i
      if end_i > start && str_byte(raw, end_i - 1) == 13
        end_i = end_i - 1
      end
      if end_i > start
        let line = str_slice(raw, start, end_i)
        let tline = trim_spaces_tabs(line)
        if str_len(tline) > 0 && !has_prefix(tline, "#")
          if has_disallowed_ctrl(line)
            return "ERR:65:ERR_CTRL_BYTE"
          end
          if count_tabs(line) != 4
            return "ERR:65:ERR_BAD_RETIRED_COLS"
          end
          let nm = split_tab(line, 0)
          let reason = trim_spaces_tabs(split_tab(line, 1))
          let rev_by = trim_spaces_tabs(split_tab(line, 2))
          let rev_id = trim_spaces_tabs(split_tab(line, 3))
          let repl = trim_spaces_tabs(split_tab(line, 4))
          if !is_valid_slug(nm)
            return str_concat("ERR:65:ERR_BAD_RETIRED_SLUG:", nm)
          end
          if str_len(reason) < 4 || str_eq(reason, "-")
            return str_concat("ERR:65:ERR_RETIRED_MISSING_REASON:", nm)
          end
          if str_len(rev_by) < 2 || str_eq(rev_by, "-")
            return str_concat("ERR:65:ERR_RETIRED_MISSING_REVIEWER:", nm)
          end
          if !is_valid_review_id(rev_id, allow_pending)
            return str_concat("ERR:65:ERR_UNAPPROVED_RETIREMENT:", nm)
          end
          if str_len(repl) == 0
            return str_concat("ERR:65:ERR_RETIRED_MISSING_REPLACEMENT:", nm)
          end
          if nl_has(names_nl, nm)
            return str_concat("ERR:65:ERR_DUPLICATE_RETIRED:", nm)
          end
          names_nl = nl_add_unique(names_nl, nm)
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return str_concat("OK\n", names_nl)
end

fn extract_distinct_names(raw: Str, only_root: Str) -> Str effect[Pure]
  let n = str_len(raw)
  let mut out = ""
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(raw, i) == 10
    if at_end || is_nl
      let mut end_i = i
      if end_i > start && str_byte(raw, end_i - 1) == 13
        end_i = end_i - 1
      end
      if end_i > start
        let line = str_slice(raw, start, end_i)
        let tline = trim_spaces_tabs(line)
        if str_len(tline) > 0 && !has_prefix(tline, "#")
          let nm = split_tab(line, 0)
          let rl = split_tab(line, 1)
          if str_len(only_root) == 0 || str_eq(rl, only_root)
            out = nl_add_unique(out, nm)
          end
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return out
end

fn extract_key_shas(raw: Str) -> Str effect[Pure]
  let n = str_len(raw)
  let mut out = ""
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(raw, i) == 10
    if at_end || is_nl
      let mut end_i = i
      if end_i > start && str_byte(raw, end_i - 1) == 13
        end_i = end_i - 1
      end
      if end_i > start
        let line = str_slice(raw, start, end_i)
        let tline = trim_spaces_tabs(line)
        if str_len(tline) > 0 && !has_prefix(tline, "#")
          let nm = split_tab(line, 0)
          let rl = split_tab(line, 1)
          let sh = split_tab(line, 2)
          let entry = str_concat(nm, str_concat("/", str_concat(rl, str_concat(":", sh))))
          out = nl_add_unique(out, entry)
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return out
end

fn count_changed_keys(prior_ks: Str, cur_ks: Str) -> Int effect[Pure]
  let n = str_len(prior_ks)
  if n == 0
    return 0
  end
  let cur_pad = str_concat("\n", cur_ks)
  let mut cnt = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(prior_ks, i) == 10
    if at_end || is_nl
      if i > start
        let entry = str_slice(prior_ks, start, i)
        let col = str_find_pos(entry, ":")
        if col > 0
          let key_pref = str_concat("\n", str_slice(entry, 0, col + 1))
          if str_contains(cur_pad, key_pref) && !nl_has(cur_ks, entry)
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

fn get_flag(name: Str) -> Str effect[Io]
  let argc = cli_argc()
  let mut i = 2
  while i < argc
    if str_eq(cli_arg(i), name) && i + 1 < argc
      return cli_arg(i + 1)
    end
    i = i + 1
  end
  return ""
end

fn has_flag(name: Str) -> Bool effect[Io]
  let argc = cli_argc()
  let mut i = 2
  while i < argc
    if str_eq(cli_arg(i), name)
      return true
    end
    i = i + 1
  end
  return false
end

fn run_compare(mode: Str) -> Int effect[Io]
  if str_eq(mode, "reconcile") && !ro_gate_allowed()
    print_line("{\"ok\":false,\"code\":\"ERR_READONLY_GATE\",\"reason\":\"aug_readonly_gate_active\"}")
    return 64
  end
  let prior_p = get_flag("--prior")
  let cur_p = get_flag("--current")
  let ret_p = get_flag("--retired")
  let out_p = get_flag("--out")
  let allow_pending = has_flag("--allow-pending")

  if str_len(prior_p) == 0 || str_len(cur_p) == 0
    print_line("{\"ok\":false,\"code\":\"ERR_USAGE\",\"reason\":\"prior_and_current_required\"}")
    return 64
  end
  if str_eq(mode, "reconcile") && str_len(out_p) == 0
    print_line("{\"ok\":false,\"code\":\"ERR_USAGE\",\"reason\":\"out_required\"}")
    return 64
  end

  if guard_regular_file(prior_p) != 0 || guard_regular_file(cur_p) != 0
    print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_PATH\",\"reason\":\"input_path_unsafe\"}")
    return 65
  end

  let mut ret_names = ""
  if str_len(ret_p) > 0
    if guard_regular_file(ret_p) != 0
      print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_PATH\",\"reason\":\"retired_path_unsafe\"}")
      return 65
    end
    let ret_raw = read_text(ret_p)
    let rres = load_retired_names(ret_raw, allow_pending)
    if has_prefix(rres, "ERR:66:")
      print_line(str_concat("{\"ok\":false,\"code\":\"ERR_RAW_SECRET_DETECTED\",\"reason\":\"", str_concat(json_escape(rres), "\"}")))
      return 66
    end
    if has_prefix(rres, "ERR:65:")
      print_line(str_concat("{\"ok\":false,\"code\":\"ERR_BAD_RETIRED\",\"reason\":\"", str_concat(json_escape(rres), "\"}")))
      return 65
    end
    if str_len(rres) > 3
      ret_names = str_slice(rres, 3, str_len(rres))
    end
  end

  if str_eq(mode, "reconcile") && guard_write_target(out_p) != 0
    print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_PATH\",\"reason\":\"out_path_unsafe\"}")
    return 65
  end

  let prior_raw = read_text(prior_p)
  let pv = validate_manifest_text(prior_raw)
  if !str_eq(pv, "OK")
    if has_prefix(pv, "ERR:66:")
      print_line("{\"ok\":false,\"code\":\"ERR_RAW_SECRET_DETECTED\",\"reason\":\"secret_in_prior\"}")
      return 66
    end
    print_line(str_concat("{\"ok\":false,\"code\":\"ERR_BAD_MANIFEST\",\"reason\":\"", str_concat(json_escape(pv), "\"}")))
    return 65
  end

  let cur_raw = read_text(cur_p)
  let cv = validate_manifest_text(cur_raw)
  if !str_eq(cv, "OK")
    if has_prefix(cv, "ERR:66:")
      print_line("{\"ok\":false,\"code\":\"ERR_RAW_SECRET_DETECTED\",\"reason\":\"secret_in_current\"}")
      return 66
    end
    print_line(str_concat("{\"ok\":false,\"code\":\"ERR_BAD_MANIFEST\",\"reason\":\"", str_concat(json_escape(cv), "\"}")))
    return 65
  end

  let prior_all = extract_distinct_names(prior_raw, "")
  let cur_all = extract_distinct_names(cur_raw, "")
  let prior_mem = extract_distinct_names(prior_raw, "memory_skills")
  let cur_mem = extract_distinct_names(cur_raw, "memory_skills")

  let removed_all = nl_subtract(prior_all, cur_all)
  let removed_unrev = nl_subtract(removed_all, ret_names)
  let removed_ret = nl_intersect(removed_all, ret_names)
  let mem_removed_all = nl_subtract(prior_mem, cur_mem)
  let mem_removed_unrev = nl_subtract(mem_removed_all, ret_names)
  let added = nl_subtract(cur_all, prior_all)
  let stale_ret = nl_intersect(cur_all, ret_names)
  let changed_cnt = count_changed_keys(extract_key_shas(prior_raw), extract_key_shas(cur_raw))

  let unrev_cnt = nl_count(removed_unrev)
  let mem_unrev_cnt = nl_count(mem_removed_unrev)
  let ret_cnt = nl_count(removed_ret)

  let mut ok_flag = "true"
  let mut status = "ok"
  if unrev_cnt > 0 || mem_unrev_cnt > 0
    if !str_eq(mode, "diff-skills")
      ok_flag = "false"
    end
    status = "regression_refused"
  else if ret_cnt > 0
    status = "ok_with_reviewed_retirement"
  end

  let mut j = str_concat("{\"schema\":\"augur.proc_mem_sync_guard/1\",\"ok\":", ok_flag)
  j = str_concat(j, str_concat(",\"status\":\"", str_concat(status, "\"")))
  j = str_concat(j, str_concat(",\"prior_distinct\":", itoa_pos(nl_count(prior_all))))
  j = str_concat(j, str_concat(",\"current_distinct\":", itoa_pos(nl_count(cur_all))))
  j = str_concat(j, str_concat(",\"prior_mem\":", itoa_pos(nl_count(prior_mem))))
  j = str_concat(j, str_concat(",\"current_mem\":", itoa_pos(nl_count(cur_mem))))
  j = str_concat(j, str_concat(",\"added_count\":", itoa_pos(nl_count(added))))
  j = str_concat(j, str_concat(",\"removed_retired_count\":", itoa_pos(ret_cnt)))
  j = str_concat(j, str_concat(",\"removed_unreviewed_count\":", itoa_pos(unrev_cnt)))
  j = str_concat(j, str_concat(",\"mem_removed_unreviewed_count\":", itoa_pos(mem_unrev_cnt)))
  j = str_concat(j, str_concat(",\"changed_count\":", itoa_pos(changed_cnt)))
  j = str_concat(j, str_concat(",\"stale_retired_count\":", itoa_pos(nl_count(stale_ret))))
  j = str_concat(j, str_concat(",\"removed_unreviewed\":", nl_to_json_array(removed_unrev)))
  j = str_concat(j, str_concat(",\"mem_removed_unreviewed\":", nl_to_json_array(mem_removed_unrev)))
  j = str_concat(j, str_concat(",\"removed_retired\":", nl_to_json_array(removed_ret)))
  j = str_concat(j, str_concat(",\"added\":", nl_to_json_array(added)))
  j = str_concat(j, str_concat(",\"stale_retired\":", nl_to_json_array(stale_ret)))
  j = str_concat(j, "}")

  if !str_eq(mode, "diff-skills") && (unrev_cnt > 0 || mem_unrev_cnt > 0)
    print_line(j)
    return 65
  end

  if str_eq(mode, "reconcile")
    let hdr = str_concat("# augur.proc_mem_sync_guard/1 reconciled prior_distinct=",
      str_concat(itoa_pos(nl_count(prior_all)),
      str_concat(" current_distinct=",
      str_concat(itoa_pos(nl_count(cur_all)),
      str_concat(" removed_retired=", str_concat(itoa_pos(ret_cnt), "\n"))))))
    if !fs_write_atomic(out_p, utf8_bytes(str_concat(hdr, cur_raw)))
      print_line("{\"ok\":false,\"code\":\"ERR_WRITE_FAILED\",\"reason\":\"atomic_write_failed\"}")
      return 65
    end
  end

  print_line(j)
  return 0
end

fn cmd_audit_secret() -> Int effect[Io]
  let fp = get_flag("--file")
  if str_len(fp) == 0
    print_line("{\"ok\":false,\"code\":\"ERR_USAGE\",\"reason\":\"file_required\"}")
    return 64
  end
  if guard_regular_file(fp) != 0
    print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_PATH\",\"reason\":\"file_path_unsafe\"}")
    return 65
  end
  if has_raw_secret(read_text(fp))
    print_line("{\"ok\":false,\"code\":\"ERR_RAW_SECRET_DETECTED\",\"reason\":\"secret_found\"}")
    return 66
  end
  print_line("{\"ok\":true,\"status\":\"clean\"}")
  return 0
end

fn main() -> Int effect[Io]
  let argc = cli_argc()
  if argc < 2
    print_line("{\"ok\":false,\"code\":\"ERR_USAGE\",\"reason\":\"check-self|check-manifest|diff-skills|reconcile|audit-secret\"}")
    let _ = os_exit(64)
    return 64
  end
  let cmd = cli_arg(1)
  if str_eq(cmd, "check-self")
    print_line("{\"schema\":\"augur.proc_mem_sync_guard/1\",\"ok\":true,\"status\":\"ok\",\"pure_auglang\":true}")
    let _ = os_exit(0)
    return 0
  end
  if str_eq(cmd, "audit-secret")
    let rc = cmd_audit_secret()
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "check-manifest") || str_eq(cmd, "diff-skills") || str_eq(cmd, "reconcile")
    let rc = run_compare(cmd)
    let _ = os_exit(rc)
    return rc
  end
  print_line("{\"ok\":false,\"code\":\"ERR_UNKNOWN_CMD\",\"reason\":\"unknown_subcommand\"}")
  let _ = os_exit(64)
  return 64
end
