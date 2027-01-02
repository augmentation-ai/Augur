module aug_export_memory_skills

import std.fs
import std.os
import std.crypto

# Pure-AugLang v3.0.0 port of augur-export-memory-skills.py (offline JSONL mode).
# Zero Python, zero C shims, zero extern fn.
# Explicit boundary: live room-cli subprocess invocation is excluded in zero-libc native binaries;
# callers feed exported rows via --input-jsonl <path>.

fn itoa(n: Int) -> Str effect[Pure]
  if n == 0
    return "0"
  end
  let mut v = n
  let mut out = ""
  let digits = "0123456789"
  while v > 0
    let d = v - ((v / 10) * 10)
    out = str_concat(str_slice(digits, d, d + 1), out)
    v = v / 10
  end
  return out
end

fn is_ws(b: Int) -> Bool effect[Pure]
  return b == 32 || b == 9 || b == 10 || b == 13
end

fn trim_ws(s: Str) -> Str effect[Pure]
  let n = str_len(s)
  let mut a = 0
  while a < n && is_ws(str_byte(s, a))
    a = a + 1
  end
  let mut b = n
  while b > a && is_ws(str_byte(s, b - 1))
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

fn index_of(hay: Str, needle: Str, start: Int) -> Int effect[Pure]
  let hn = str_len(hay)
  let nn = str_len(needle)
  if nn == 0
    return start
  end
  if start < 0 || start + nn > hn
    return -1
  end
  let mut i = start
  while i + nn <= hn
    if str_eq(str_slice(hay, i, i + nn), needle)
      return i
    end
    i = i + 1
  end
  return -1
end

fn has_sub(hay: Str, needle: Str) -> Bool effect[Pure]
  return index_of(hay, needle, 0) >= 0
end

fn is_digit(b: Int) -> Bool effect[Pure]
  return b >= 48 && b <= 57
end

fn is_alnum(b: Int) -> Bool effect[Pure]
  return (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || is_digit(b)
end

fn is_tok_char(b: Int, kind: Int) -> Bool effect[Pure]
  if kind == 1
    return is_alnum(b) || b == 95 || b == 45
  end
  if kind == 2
    return is_alnum(b) || b == 95
  end
  if kind == 3
    return is_alnum(b)
  end
  return (b >= 65 && b <= 90) || is_digit(b)
end

fn scrub_prefix(s: Str, pfx: Str, min_len: Int, kind: Int, repl: Str) -> Str effect[Pure]
  let n = str_len(s)
  let plen = str_len(pfx)
  let mut out = ""
  let mut i = 0
  while i < n
    if i + plen <= n && str_eq(str_slice(s, i, i + plen), pfx)
      let prev_ok = i == 0 || !is_tok_char(str_byte(s, i - 1), kind)
      if prev_ok
        let mut j = i + plen
        while j < n && is_tok_char(str_byte(s, j), kind)
          j = j + 1
        end
        let next_ok = j == n || !is_tok_char(str_byte(s, j), kind)
        if next_ok && (j - (i + plen)) >= min_len
          out = str_concat(out, repl)
          i = j
        else
          out = str_concat(out, str_slice(s, i, i + 1))
          i = i + 1
        end
      else
        out = str_concat(out, str_slice(s, i, i + 1))
        i = i + 1
      end
    else
      out = str_concat(out, str_slice(s, i, i + 1))
      i = i + 1
    end
  end
  return out
end

fn scrub_secrets(s: Str) -> Str effect[Pure]
  # MUTANT_ANCHOR_M2_SCRUB
  let mut o = s
  o = scrub_prefix(o, str_concat("s", "k-"), 14, 1, "[REDACTED_KEY]")
  o = scrub_prefix(o, str_concat("AI", "za"), 18, 1, "[REDACTED_KEY]")
  o = scrub_prefix(o, str_concat("gh", "p_"), 16, 2, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("gh", "o_"), 16, 2, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("gh", "u_"), 16, 2, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("gh", "s_"), 16, 2, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("gh", "r_"), 16, 2, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("github_", "pat_"), 18, 2, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("h", "f_"), 16, 3, "[REDACTED_TOKEN]")
  o = scrub_prefix(o, str_concat("AK", "IA"), 16, 4, "[REDACTED_KEY]")
  o = scrub_prefix(o, str_concat("AS", "IA"), 16, 4, "[REDACTED_KEY]")
  o = scrub_prefix(o, str_concat("ts", "key-"), 16, 1, "[REDACTED_KEY]")
  o = scrub_prefix(o, str_concat("hs", "key-"), 16, 1, "[REDACTED_KEY]")
  o = scrub_prefix(o, str_concat("wh", "sec_"), 18, 3, "[REDACTED_SECRET]")
  return o
end

fn ro_gate_allowed() -> Bool effect[Io]
  let raw = env_get("AUG_READONLY_GATE")
  let n = str_len(raw)
  let mut i = 0
  while i < n
    let b = str_byte(raw, i)
    if b == 10 || b == 13
      return false
    end
    i = i + 1
  end
  let norm = to_lower(trim_ws(raw))
  return str_eq(norm, "") || str_eq(norm, "0") || str_eq(norm, "false") || str_eq(norm, "no") || str_eq(norm, "off")
end

fn is_live_store_path(p: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M3_LIVE_STORE
  let pref = "/etc/augur/protected-live-store"
  return str_eq(p, pref) || has_sub(p, str_concat(pref, "/"))
end

fn has_ancestor_symlink(path: Str) -> Bool effect[Io]
  let n = str_len(path)
  if n == 0
    return true
  end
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

fn safe_path_for_read(path: Str) -> Bool effect[Io]
  if str_len(path) == 0 || has_sub(path, "..") || is_live_store_path(path)
    return false
  end
  if has_ancestor_symlink(path)
    return false
  end
  let st = fs_stat_nofollow(path)
  if len(st) < 7 || st[0] != 1 || st[5] != 0 || st[3] != 1 || st[6] != 1
    return false
  end
  return true
end

fn hex_digit(v: Int) -> Str effect[Pure]
  let h = "0123456789abcdef"
  return str_slice(h, v, v + 1)
end

fn json_q(s: Str) -> Str effect[Pure]
  let n = str_len(s)
  let mut out = "\""
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b == 34
      out = str_concat(out, "\\\"")
    else
      if b == 92
        out = str_concat(out, "\\\\")
      else
        if b == 10
          out = str_concat(out, "\\n")
        else
          if b == 13
            out = str_concat(out, "\\r")
          else
            if b == 9
              out = str_concat(out, "\\t")
            else
              if b < 32
                let hi = b / 16
                let lo = b - (hi * 16)
                out = str_concat(out, str_concat("\\u00", str_concat(hex_digit(hi), hex_digit(lo))))
              else
                out = str_concat(out, str_slice(s, i, i + 1))
              end
            end
          end
        end
      end
    end
    i = i + 1
  end
  return str_concat(out, "\"")
end

fn json_unescape(raw: Str) -> Str effect[Pure]
  let n = str_len(raw)
  let mut out = ""
  let mut i = 0
  while i < n
    let b = str_byte(raw, i)
    if b == 92 && i + 1 < n
      let nxt = str_byte(raw, i + 1)
      if nxt == 34
        out = str_concat(out, "\"")
      else
        if nxt == 92
          out = str_concat(out, "\\")
        else
          if nxt == 110
            out = str_concat(out, "\n")
          else
            if nxt == 114
              out = str_concat(out, "\r")
            else
              if nxt == 116
                out = str_concat(out, "\t")
              else
                out = str_concat(out, str_slice(raw, i + 1, i + 2))
              end
            end
          end
        end
      end
      i = i + 2
    else
      out = str_concat(out, str_slice(raw, i, i + 1))
      i = i + 1
    end
  end
  return out
end

fn has_dup_top_keys(txt: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M4_DUP_KEYS
  let n = str_len(txt)
  let mut seen = "\n"
  let mut i = 0
  let mut depth = 0
  let mut in_str = false
  while i < n
    let b = str_byte(txt, i)
    if in_str
      if b == 92
        i = i + 2
      else
        if b == 34
          in_str = false
        end
        i = i + 1
      end
    else
      if b == 123 || b == 91
        depth = depth + 1
        i = i + 1
      else
        if b == 125 || b == 93
          depth = depth - 1
          i = i + 1
        else
          if b == 34
            if depth == 1
              let mut j = i + 1
              while j < n
                let bj = str_byte(txt, j)
                if bj == 92
                  j = j + 2
                else
                  if bj == 34
                    let k = str_slice(txt, i + 1, j)
                    let mut p = j + 1
                    while p < n && is_ws(str_byte(txt, p))
                      p = p + 1
                    end
                    if p < n && str_byte(txt, p) == 58
                      let tok = str_concat("\n", str_concat(k, "\n"))
                      if has_sub(seen, tok)
                        return true
                      end
                      seen = str_concat(seen, str_concat(k, "\n"))
                    end
                    i = j + 1
                    j = n + 1
                  else
                    j = j + 1
                  end
                end
              end
              if j == n
                i = n
              end
            else
              in_str = true
              i = i + 1
            end
          else
            i = i + 1
          end
        end
      end
    end
  end
  return false
end

fn find_top_value_pos(txt: Str, key: Str) -> Int effect[Pure]
  let n = str_len(txt)
  let pat = str_concat("\"", str_concat(key, "\""))
  let mut i = 0
  let mut depth = 0
  let mut in_str = false
  while i < n
    let b = str_byte(txt, i)
    if in_str
      if b == 92
        i = i + 2
      else
        if b == 34
          in_str = false
        end
        i = i + 1
      end
    else
      if b == 123 || b == 91
        depth = depth + 1
        i = i + 1
      else
        if b == 125 || b == 93
          depth = depth - 1
          i = i + 1
        else
          if b == 34
            if depth == 1 && i + str_len(pat) <= n && str_eq(str_slice(txt, i, i + str_len(pat)), pat)
              let mut j = i + str_len(pat)
              while j < n && is_ws(str_byte(txt, j))
                j = j + 1
              end
              if j < n && str_byte(txt, j) == 58
                j = j + 1
                while j < n && is_ws(str_byte(txt, j))
                  j = j + 1
                end
                return j
              end
            end
            in_str = true
            i = i + 1
          else
            i = i + 1
          end
        end
      end
    end
  end
  return -1
end

fn j_str(txt: Str, key: Str) -> Str effect[Pure]
  let pos = find_top_value_pos(txt, key)
  let n = str_len(txt)
  if pos < 0 || pos >= n || str_byte(txt, pos) != 34
    return ""
  end
  let mut j = pos + 1
  while j < n
    let b = str_byte(txt, j)
    if b == 92
      j = j + 2
    else
      if b == 34
        return json_unescape(str_slice(txt, pos + 1, j))
      end
      j = j + 1
    end
  end
  return ""
end

fn j_raw_or_null(txt: Str, key: Str) -> Str effect[Pure]
  let pos = find_top_value_pos(txt, key)
  if pos < 0
    return "null"
  end
  if str_byte(txt, pos) == 34
    return json_q(j_str(txt, key))
  end
  let n = str_len(txt)
  let mut j = pos
  while j < n && str_byte(txt, j) != 44 && str_byte(txt, j) != 125 && !is_ws(str_byte(txt, j))
    j = j + 1
  end
  let v = str_slice(txt, pos, j)
  if str_len(v) == 0
    return "null"
  end
  return v
end

fn is_avoid_word(w: Str) -> Bool effect[Pure]
  let wl = to_lower(trim_ws(w))
  return str_eq(wl, "avoid") || str_eq(wl, "negative") || str_eq(wl, "reject") || str_eq(wl, "rejected") || str_eq(wl, "changes") || str_eq(wl, "blocked") || str_eq(wl, "fail") || str_eq(wl, "hold")
end

fn is_inactive_status(st: Str) -> Bool effect[Pure]
  let sl = to_lower(trim_ws(st))
  return str_eq(sl, "deleted") || str_eq(sl, "forgotten") || str_eq(sl, "archived") || str_eq(sl, "superseded") || str_eq(sl, "inactive")
end

fn has_avoid_polarity(txt: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M1_AVOID_FILTER
  let low = to_lower(txt)
  let mut pos = 0
  while true
    let idx = index_of(low, "\"polarity\"", pos)
    if idx < 0
      return false
    end
    let mut j = idx + 10
    while j < str_len(low) && (is_ws(str_byte(low, j)) || str_byte(low, j) == 58)
      j = j + 1
    end
    if j < str_len(low) && str_byte(low, j) == 34
      let mut e = j + 1
      while e < str_len(low) && str_byte(low, e) != 34
        e = e + 1
      end
      if is_avoid_word(str_slice(low, j + 1, e))
        return true
      end
      pos = e + 1
    else
      pos = idx + 10
    end
  end
  return false
end

fn str_lt(a: Str, b: Str) -> Bool effect[Pure]
  let na = str_len(a)
  let nb = str_len(b)
  let mut mn = na
  if nb < mn
    mn = nb
  end
  let mut i = 0
  while i < mn
    let ba = str_byte(a, i)
    let bb = str_byte(b, i)
    if ba < bb
      return true
    end
    if ba > bb
      return false
    end
    i = i + 1
  end
  return na < nb
end

fn count_lines(buf: Str) -> Int effect[Pure]
  let n = str_len(buf)
  let mut c = 0
  let mut i = 0
  let mut start = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(buf, i) == 10
    if at_end || is_nl
      if i > start
        c = c + 1
      end
      start = i + 1
    end
    i = i + 1
  end
  return c
end

fn get_line_at(buf: Str, want: Int) -> Str effect[Pure]
  let n = str_len(buf)
  let mut c = 0
  let mut i = 0
  let mut start = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(buf, i) == 10
    if at_end || is_nl
      if i > start
        if c == want
          return str_slice(buf, start, i)
        end
        c = c + 1
      end
      start = i + 1
    end
    i = i + 1
  end
  return ""
end

fn split_tab(line: Str, idx: Int) -> Str effect[Pure]
  let n = str_len(line)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_tab = !at_end && str_byte(line, i) == 9
    if at_end || is_tab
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

fn format_skipped(s_avoid: Int, s_dup: Int, s_empty: Int, s_inact: Int, s_noid: Int, s_nonskill: Int) -> Str effect[Pure]
  let mut o = "{"
  let mut first = true
  if s_avoid > 0
    o = str_concat(o, str_concat("\"avoid_quarantined\": ", itoa(s_avoid)))
    first = false
  end
  if s_dup > 0
    if !first
      o = str_concat(o, ", ")
    end
    o = str_concat(o, str_concat("\"duplicate_id\": ", itoa(s_dup)))
    first = false
  end
  if s_empty > 0
    if !first
      o = str_concat(o, ", ")
    end
    o = str_concat(o, str_concat("\"empty_content\": ", itoa(s_empty)))
    first = false
  end
  if s_inact > 0
    if !first
      o = str_concat(o, ", ")
    end
    o = str_concat(o, str_concat("\"inactive_status\": ", itoa(s_inact)))
    first = false
  end
  if s_noid > 0
    if !first
      o = str_concat(o, ", ")
    end
    o = str_concat(o, str_concat("\"missing_id\": ", itoa(s_noid)))
    first = false
  end
  if s_nonskill > 0
    if !first
      o = str_concat(o, ", ")
    end
    o = str_concat(o, str_concat("\"non_skill_namespace\": ", itoa(s_nonskill)))
  end
  return str_concat(o, "}")
end

fn main() -> Int effect[Io]
  let argc = cli_argc()
  let mut in_jsonl = ""
  let mut out_path = ""
  let mut dry_run = false
  let mut i = 1
  while i < argc
    let a = cli_arg(i)
    if str_eq(a, "--input-jsonl") && i + 1 < argc
      in_jsonl = cli_arg(i + 1)
      i = i + 2
    else
      if str_eq(a, "--out") && i + 1 < argc
        out_path = cli_arg(i + 1)
        i = i + 2
      else
        if str_eq(a, "--dry-run")
          dry_run = true
          i = i + 1
        else
          print_line("{\"ok\":false,\"code\":\"ERR_USAGE\"}")
          let _ = os_exit(64)
          return 64
        end
      end
    end
  end
  if str_len(in_jsonl) == 0
    print_line("{\"ok\":false,\"code\":\"ERR_INPUT_JSONL_REQUIRED\"}")
    let _ = os_exit(64)
    return 64
  end
  if !dry_run && !ro_gate_allowed()
    print_line("{\"ok\":false,\"code\":\"ERR_READONLY_GATE\"}")
    let _ = os_exit(64)
    return 64
  end
  if !safe_path_for_read(in_jsonl)
    print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_INPUT_PATH\"}")
    let _ = os_exit(65)
    return 65
  end
  if str_len(out_path) > 0 && (has_sub(out_path, "..") || is_live_store_path(out_path) || has_ancestor_symlink(out_path))
    print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_OUTPUT_PATH\"}")
    let _ = os_exit(65)
    return 65
  end

  let raw = read_text(in_jsonl)
  let rn = str_len(raw)
  let mut seen_ids = "\n"
  let mut records_buf = ""
  let mut seen_count = 0
  let mut exp_count = 0
  let mut s_avoid = 0
  let mut s_dup = 0
  let mut s_empty = 0
  let mut s_inact = 0
  let mut s_noid = 0
  let mut s_nonskill = 0
  let mut p = 0
  let mut start = 0
  while p <= rn
    let at_end = p == rn
    let is_nl = !at_end && str_byte(raw, p) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(raw, start, p))
      if str_len(line) > 0
        if has_dup_top_keys(line)
          print_line("{\"ok\":false,\"code\":\"ERR_DUPLICATE_JSON_KEY\"}")
          let _ = os_exit(65)
          return 65
        end
        seen_count = seen_count + 1
        let ns = trim_ws(j_str(line, "namespace"))
        let is_skill = str_eq(ns, "skills") || (str_len(ns) > 7 && str_eq(str_slice(ns, 0, 7), "skills/"))
        if !is_skill
          s_nonskill = s_nonskill + 1
        else
          let mut st = trim_ws(j_str(line, "status"))
          if str_len(st) == 0
            st = "live"
          end
          if is_inactive_status(st)
            s_inact = s_inact + 1
          else
            if has_avoid_polarity(line)
              s_avoid = s_avoid + 1
            else
              let content = j_str(line, "content")
              if str_len(trim_ws(content)) == 0
                s_empty = s_empty + 1
              else
                let rec_id = trim_ws(j_str(line, "id"))
                if str_len(rec_id) == 0
                  s_noid = s_noid + 1
                else
                  let id_tok = str_concat("\n", str_concat(rec_id, "\n"))
                  if has_sub(seen_ids, id_tok)
                    s_dup = s_dup + 1
                  else
                    seen_ids = str_concat(seen_ids, str_concat(rec_id, "\n"))
                    let clean_c = scrub_secrets(content)
                    let dig = sha256_bytes(utf8_bytes(clean_c))
                    let title = scrub_secrets(j_str(line, "title"))
                    let cat = j_raw_or_null(line, "created_at")
                    let mut uat = j_raw_or_null(line, "updated_at")
                    if str_eq(uat, "null")
                      uat = cat
                    end
                    let nm = trim_ws(j_str(line, "name"))
                    # Sorted keys matching Python json.dumps(norm, sort_keys=True, ensure_ascii=True)
                    let mut row = "{\"content\": "
                    row = str_concat(row, json_q(clean_c))
                    row = str_concat(row, ", \"created_at\": ")
                    row = str_concat(row, cat)
                    row = str_concat(row, ", \"id\": ")
                    row = str_concat(row, json_q(rec_id))
                    if str_len(nm) > 0
                      row = str_concat(row, ", \"name\": ")
                      row = str_concat(row, json_q(nm))
                    end
                    row = str_concat(row, ", \"namespace\": ")
                    row = str_concat(row, json_q(ns))
                    row = str_concat(row, ", \"sha256\": ")
                    row = str_concat(row, json_q(dig))
                    row = str_concat(row, ", \"source_provenance\": {}, \"status\": \"live\", \"title\": ")
                    row = str_concat(row, json_q(title))
                    row = str_concat(row, ", \"updated_at\": ")
                    row = str_concat(row, uat)
                    row = str_concat(row, "}")
                    let sort_key = str_concat(ns, str_concat("|", str_concat(rec_id, str_concat("|", dig))))
                    records_buf = str_concat(records_buf, str_concat(sort_key, str_concat("\t", str_concat(row, "\n"))))
                    exp_count = exp_count + 1
                  end
                end
              end
            end
          end
        end
      end
      start = p + 1
    end
    p = p + 1
  end

  # Sort records by (namespace, id, sha256)
  let mut used = ""
  let mut payload = ""
  let mut s = 0
  while s < exp_count
    let mut best_k = ""
    let mut best_i = -1
    let mut j = 0
    while j < exp_count
      let tag = str_concat("|", str_concat(itoa(j), "|"))
      if !has_sub(used, tag)
        let k = split_tab(get_line_at(records_buf, j), 0)
        if best_i < 0 || str_lt(k, best_k)
          best_k = k
          best_i = j
        end
      end
      j = j + 1
    end
    used = str_concat(used, str_concat("|", str_concat(itoa(best_i), "|")))
    payload = str_concat(payload, str_concat(split_tab(get_line_at(records_buf, best_i), 1), "\n"))
    s = s + 1
  end

  let payload_sha = sha256_bytes(utf8_bytes(payload))
  let mut file_sha_json = "null"
  if !dry_run
    if str_len(out_path) == 0
      print_line("{\"ok\":false,\"code\":\"ERR_OUT_REQUIRED\"}")
      let _ = os_exit(64)
      return 64
    end
    if !fs_write_atomic(out_path, utf8_bytes(payload))
      print_line("{\"ok\":false,\"code\":\"ERR_WRITE_FAILED\"}")
      let _ = os_exit(65)
      return 65
    end
    let _cm = fs_chmod_mode(out_path, 384)
    file_sha_json = json_q(payload_sha)
  end

  let skipped_json = format_skipped(s_avoid, s_dup, s_empty, s_inact, s_noid, s_nonskill)
  let mut dry_s = "false"
  if dry_run
    dry_s = "true"
  end
  print_line(str_concat("{\"dry_run\": ", str_concat(dry_s, str_concat(", \"file_sha256\": ", str_concat(file_sha_json, str_concat(", \"payload_sha256\": ", str_concat(json_q(payload_sha), str_concat(", \"records_exported\": ", str_concat(itoa(exp_count), str_concat(", \"records_seen\": ", str_concat(itoa(seen_count), str_concat(", \"schema_version\": \"augur.memory_skills_snapshot/1\", \"skipped\": ", str_concat(skipped_json, "}")))))))))))))
  let _ = os_exit(0)
  return 0
end