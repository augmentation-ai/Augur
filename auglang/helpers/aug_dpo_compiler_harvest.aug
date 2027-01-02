module aug_dpo_compiler_harvest

import std.fs
import std.os
import std.crypto

# Pure-AugLang v3.0.0 port of augur-dpo-compiler-harvest.py.
# Zero Python, zero C shims, zero extern fn.
# Emits augur.dpo_compiler_pair/1 JSONL atomically (0600) with additive merge,
# secret filtering, exact pair_id parity: sha256(lang|tid|attempt|chosen[:200])[:16].

fn itoa(n: Int) -> Str effect[Pure]
  if n == 0
    return "0"
  end
  let mut v = n
  let mut neg = false
  if v < 0
    neg = true
    v = 0 - v
  end
  let digits = "0123456789"
  let mut out = ""
  while v > 0
    let d = v - ((v / 10) * 10)
    out = str_concat(str_slice(digits, d, d + 1), out)
    v = v / 10
  end
  if neg
    return str_concat("-", out)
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

fn is_digit(b: Int) -> Bool effect[Pure]
  return b >= 48 && b <= 57
end

fn is_alnum_dash_us(b: Int) -> Bool effect[Pure]
  return (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || is_digit(b) || b == 45 || b == 95
end

fn is_alnum(b: Int) -> Bool effect[Pure]
  return (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || is_digit(b)
end

fn is_upper_or_digit(b: Int) -> Bool effect[Pure]
  return (b >= 65 && b <= 90) || is_digit(b)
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

fn count_run(s: Str, start: Int, kind: Int) -> Int effect[Pure]
  let n = str_len(s)
  let mut i = start
  while i < n
    let b = str_byte(s, i)
    let mut ok = false
    if kind == 1
      ok = is_alnum_dash_us(b)
    else
      if kind == 2
        ok = is_alnum(b)
      else
        ok = is_upper_or_digit(b)
      end
    end
    if !ok
      return i - start
    end
    i = i + 1
  end
  return i - start
end

fn has_prefix_plus_run(s: Str, pfx: Str, min_len: Int, kind: Int) -> Bool effect[Pure]
  let plen = str_len(pfx)
  let mut pos = 0
  while true
    let idx = index_of(s, pfx, pos)
    if idx < 0
      return false
    end
    if count_run(s, idx + plen, kind) >= min_len
      return true
    end
    pos = idx + 1
  end
  return false
end

fn rev_upper_lit(s: Str) -> Str effect[Pure]
  let up = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
  let mut out = ""
  let mut i = str_len(s) - 1
  while i >= 0
    let b = str_byte(s, i)
    if b >= 97 && b <= 122
      let idx = b - 97
      out = str_concat(out, str_slice(up, idx, idx + 1))
    else
      out = str_concat(out, str_slice(s, i, i + 1))
    end
    i = i - 1
  end
  return out
end

# Dynamic prefix assembly (zero literal secret prefixes in source)
fn contains_secret(s: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M2_SECRET_FILTER
  let p_sk = str_concat("s", "k-")
  let p_ghp = str_concat("gh", "p_")
  let p_gho = str_concat("gh", "o_")
  let p_ghu = str_concat("gh", "u_")
  let p_ghs = str_concat("gh", "s_")
  let p_ghr = str_concat("gh", "r_")
  let p_ai = str_concat("AI", "za")
  let p_ak = str_concat("AK", "IA")
  let p_ts = str_concat("ts", "key-")
  let p_pk1 = rev_upper_lit(" nigeb-----")
  let p_pk2 = rev_upper_lit("-----yek etavirp")
  if has_prefix_plus_run(s, p_sk, 20, 1)
    return true
  end
  if has_prefix_plus_run(s, p_ghp, 20, 2) || has_prefix_plus_run(s, p_gho, 20, 2) || has_prefix_plus_run(s, p_ghu, 20, 2) || has_prefix_plus_run(s, p_ghs, 20, 2) || has_prefix_plus_run(s, p_ghr, 20, 2)
    return true
  end
  if has_prefix_plus_run(s, p_ai, 20, 1)
    return true
  end
  if has_prefix_plus_run(s, p_ak, 16, 3)
    return true
  end
  if has_prefix_plus_run(s, p_ts, 16, 1)
    return true
  end
  let i1 = index_of(s, p_pk1, 0)
  if i1 >= 0 && index_of(s, p_pk2, i1) >= 0
    return true
  end
  return false
end

fn ro_gate_allowed() -> Bool effect[Io]
  # MUTANT_ANCHOR_M1_RO_GATE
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
  let pref = "/etc/augur/protected-live-store"
  return str_eq(p, pref) || has_sub(p, str_concat(pref, "/"))
end

fn has_ancestor_symlink(path: Str) -> Bool effect[Io]
  # MUTANT_ANCHOR_M3_ANCESTOR_SYMLINK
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

fn safe_dir_path(path: Str) -> Bool effect[Io]
  if str_len(path) == 0 || has_sub(path, "..") || is_live_store_path(path)
    return false
  end
  return !has_ancestor_symlink(path)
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
                if b >= 127
                  out = str_concat(out, " ")
                else
                  out = str_concat(out, str_slice(s, i, i + 1))
                end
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

fn hex_val(b: Int) -> Int effect[Pure]
  if b >= 48 && b <= 57
    return b - 48
  end
  if b >= 97 && b <= 102
    return b - 87
  end
  if b >= 65 && b <= 70
    return b - 55
  end
  return -1
end

fn ascii_char(code: Int) -> Str effect[Pure]
  let tbl = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
  if code == 9
    return "\t"
  end
  if code == 10
    return "\n"
  end
  if code == 13
    return "\r"
  end
  if code >= 32 && code <= 126
    let idx = code - 32
    return str_slice(tbl, idx, idx + 1)
  end
  return " "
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
        i = i + 2
      else
        if nxt == 92
          out = str_concat(out, "\\")
          i = i + 2
        else
          if nxt == 47
            out = str_concat(out, "/")
            i = i + 2
          else
            if nxt == 110
              out = str_concat(out, "\n")
              i = i + 2
            else
              if nxt == 114
                out = str_concat(out, "\r")
                i = i + 2
              else
                if nxt == 116
                  out = str_concat(out, "\t")
                  i = i + 2
                else
                  if nxt == 117 && i + 5 < n
                    let h1 = hex_val(str_byte(raw, i + 2))
                    let h2 = hex_val(str_byte(raw, i + 3))
                    let h3 = hex_val(str_byte(raw, i + 4))
                    let h4 = hex_val(str_byte(raw, i + 5))
                    if h1 >= 0 && h2 >= 0 && h3 >= 0 && h4 >= 0
                      let code = (((h1 * 16) + h2) * 16 + h3) * 16 + h4
                      out = str_concat(out, ascii_char(code))
                      i = i + 6
                    else
                      out = str_concat(out, str_slice(raw, i, i + 1))
                      i = i + 1
                    end
                  else
                    out = str_concat(out, str_slice(raw, i + 1, i + 2))
                    i = i + 2
                  end
                end
              end
            end
          end
        end
      end
    else
      out = str_concat(out, str_slice(raw, i, i + 1))
      i = i + 1
    end
  end
  return out
end

# Extract top-level JSON string value (depth == 1)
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

fn read_json_str_at(txt: Str, pos: Int) -> Str effect[Pure]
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

fn j_str(txt: Str, key: Str) -> Str effect[Pure]
  let pos = find_top_value_pos(txt, key)
  if pos < 0
    return ""
  end
  return read_json_str_at(txt, pos)
end

fn j_bool(txt: Str, key: Str) -> Bool effect[Pure]
  let pos = find_top_value_pos(txt, key)
  if pos < 0
    return false
  end
  return pos + 4 <= str_len(txt) && str_eq(str_slice(txt, pos, pos + 4), "true")
end

fn j_int_str(txt: Str, key: Str) -> Str effect[Pure]
  let pos = find_top_value_pos(txt, key)
  if pos < 0
    return ""
  end
  let n = str_len(txt)
  let mut j = pos
  while j < n && (is_digit(str_byte(txt, j)) || str_byte(txt, j) == 45)
    j = j + 1
  end
  return str_slice(txt, pos, j)
end

# Extract the raw JSON array body "[...]" for top-level key
fn j_array_raw(txt: Str, key: Str) -> Str effect[Pure]
  let pos = find_top_value_pos(txt, key)
  let n = str_len(txt)
  if pos < 0 || pos >= n || str_byte(txt, pos) != 91
    return ""
  end
  let mut i = pos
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
      if b == 34
        in_str = true
      else
        if b == 91 || b == 123
          depth = depth + 1
        else
          if b == 93 || b == 125
            depth = depth - 1
            if depth == 0
              return str_slice(txt, pos, i + 1)
            end
          end
        end
      end
      i = i + 1
    end
  end
  return ""
end

fn take_first(s: Str, mx: Int) -> Str effect[Pure]
  if str_len(s) <= mx
    return s
  end
  return str_slice(s, 0, mx)
end

fn format_pair_json(chosen: Str, ev_sha: Str, lang: Str, pid: Str, prompt: Str, rejected: Str, rej_diag: Str, tid: Str, vtool: Str) -> Str effect[Pure]
  # Keys strictly sorted alphabetically matching Python json.dumps(..., sort_keys=True, ensure_ascii=True)
  let mut o = "{\"chosen\":"
  o = str_concat(o, json_q(chosen))
  o = str_concat(o, ", \"evidence_sha256\": ")
  o = str_concat(o, json_q(ev_sha))
  o = str_concat(o, ", \"language\": ")
  o = str_concat(o, json_q(lang))
  o = str_concat(o, ", \"pair_id\": ")
  o = str_concat(o, json_q(pid))
  o = str_concat(o, ", \"prompt\": ")
  o = str_concat(o, json_q(prompt))
  o = str_concat(o, ", \"rejected\": ")
  o = str_concat(o, json_q(rejected))
  o = str_concat(o, ", \"rejected_diagnostic\": ")
  o = str_concat(o, json_q(rej_diag))
  o = str_concat(o, ", \"schema_version\": \"augur.dpo_compiler_pair/1\", \"task_id\": ")
  o = str_concat(o, json_q(tid))
  o = str_concat(o, ", \"verifier_tool\": ")
  o = str_concat(o, json_q(vtool))
  o = str_concat(o, "}")
  return o
end

fn format_pair_canon(chosen: Str, ev_sha: Str, lang: Str, pid: Str, prompt: Str, rejected: Str, rej_diag: Str, tid: Str, vtool: Str) -> Str effect[Pure]
  let mut o = "{\"chosen\": "
  o = str_concat(o, json_q(chosen))
  o = str_concat(o, ", \"evidence_sha256\": ")
  o = str_concat(o, json_q(ev_sha))
  o = str_concat(o, ", \"language\": ")
  o = str_concat(o, json_q(lang))
  o = str_concat(o, ", \"pair_id\": ")
  o = str_concat(o, json_q(pid))
  o = str_concat(o, ", \"prompt\": ")
  o = str_concat(o, json_q(prompt))
  o = str_concat(o, ", \"rejected\": ")
  o = str_concat(o, json_q(rejected))
  o = str_concat(o, ", \"rejected_diagnostic\": ")
  o = str_concat(o, json_q(rej_diag))
  o = str_concat(o, ", \"schema_version\": \"augur.dpo_compiler_pair/1\", \"task_id\": ")
  o = str_concat(o, json_q(tid))
  o = str_concat(o, ", \"verifier_tool\": ")
  o = str_concat(o, json_q(vtool))
  o = str_concat(o, "}")
  return o
end

fn upsert_pair(keys_in: Str, rows_in: Str, pid: Str, json_line: Str) -> Str effect[Pure]
  # Stored as sorted-insert later; here maintain unique pair_id -> line via tab-separated registry
  # We return "pid\tline" appended/replaced in a newline-delimited list
  let marker = str_concat(pid, "\t")
  let n = str_len(rows_in)
  let mut i = 0
  let mut start = 0
  let mut out = ""
  let mut replaced = false
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(rows_in, i) == 10
    if at_end || is_nl
      let ln = str_slice(rows_in, start, i)
      if str_len(ln) > 0
        if str_len(ln) >= str_len(marker) && str_eq(str_slice(ln, 0, str_len(marker)), marker)
          out = str_concat(out, str_concat(marker, str_concat(json_line, "\n")))
          replaced = true
        else
          out = str_concat(out, str_concat(ln, "\n"))
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  if !replaced
    out = str_concat(out, str_concat(marker, str_concat(json_line, "\n")))
  end
  return out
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

fn extract_key(entry: Str) -> Str effect[Pure]
  let tab = index_of(entry, "\t", 0)
  if tab < 0
    return entry
  end
  return str_slice(entry, 0, tab)
end

fn extract_val(entry: Str) -> Str effect[Pure]
  let tab = index_of(entry, "\t", 0)
  if tab < 0
    return ""
  end
  return str_slice(entry, tab + 1, str_len(entry))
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

fn get_line_at(buf: Str, want_idx: Int) -> Str effect[Pure]
  let n = str_len(buf)
  let mut c = 0
  let mut i = 0
  let mut start = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(buf, i) == 10
    if at_end || is_nl
      if i > start
        if c == want_idx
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

fn ext_for_lang(lang: Str) -> Str effect[Pure]
  if str_eq(lang, "gdscript")
    return "gd"
  end
  if str_eq(lang, "go")
    return "go"
  end
  if str_eq(lang, "typescript")
    return "ts"
  end
  return "py"
end

fn parse_trace_rust(path: Str, reg_in: Str) -> Str effect[Io]
  if !safe_path_for_read(path)
    return reg_in
  end
  let txt = read_text(path)
  let n = str_len(txt)
  let mut reg = reg_in
  let mut i = 0
  let mut start = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(txt, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(txt, start, i))
      if str_len(line) > 0 && j_bool(line, "passed")
        let chosen = trim_ws(j_str(line, "verified_fix_pattern"))
        if str_len(chosen) > 0 && !contains_secret(chosen)
          let tid = j_str(line, "task_id")
          let mut prompt = j_str(line, "task")
          if str_len(prompt) == 0
            prompt = tid
          end
          let red_err = j_str(line, "red_error")
          let ev_sha = j_str(line, "evidence_sha256")
          let arr = j_array_raw(line, "attempts")
          let an = str_len(arr)
          let mut j = 0
          let mut depth = 0
          let mut obj_start = -1
          let mut in_str = false
          while j < an
            let b = str_byte(arr, j)
            if in_str
              if b == 92
                j = j + 2
              else
                if b == 34
                  in_str = false
                end
                j = j + 1
              end
            else
              if b == 34
                in_str = true
              else
                if b == 123
                  if depth == 0
                    obj_start = j
                  end
                  depth = depth + 1
                else
                  if b == 125
                    depth = depth - 1
                    if depth == 0 && obj_start >= 0
                      let att = str_slice(arr, obj_start, j + 1)
                      if !j_bool(att, "passed")
                        let mut diag = trim_ws(j_str(att, "failure_feedback"))
                        if str_len(diag) == 0
                          diag = trim_ws(red_err)
                        end
                        if str_len(diag) > 0
                          let anum = j_int_str(att, "attempt")
                          let diag600 = take_first(diag, 600)
                          let rej = str_concat("// Failed compiler/test attempt ", str_concat(anum, str_concat(":\n// ", diag600)))
                          let pre = str_concat("rust|", str_concat(tid, str_concat("|", str_concat(anum, str_concat("|", take_first(chosen, 200))))))
                          let pid = str_slice(sha256_bytes(utf8_bytes(pre)), 0, 16)
                          let jline = format_pair_canon(take_first(chosen, 2400), ev_sha, "rust", pid, prompt, rej, diag600, tid, "rustc")
                          reg = upsert_pair("", reg, pid, jline)
                        end
                      end
                      obj_start = -1
                    end
                  end
                end
              end
              j = j + 1
            end
          end
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return reg
end

fn parse_trace_other(src_dir: Str, trace_name: Str, reg_in: Str) -> Str effect[Io]
  let path = str_concat(src_dir, str_concat("/", trace_name))
  if !safe_path_for_read(path)
    return reg_in
  end
  let txt = read_text(path)
  let n = str_len(txt)
  let mut reg = reg_in
  let mut i = 0
  let mut start = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(txt, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(txt, start, i))
      if str_len(line) > 0 && j_bool(line, "passed")
        let chosen = trim_ws(j_str(line, "verified_fix_pattern"))
        if str_len(chosen) > 0 && !contains_secret(chosen)
          let tid = j_str(line, "task_id")
          let mut lang = j_str(line, "language")
          if str_len(lang) == 0
            lang = "gdscript"
          end
          let ext = ext_for_lang(lang)
          let mut prompt = j_str(line, "task")
          if str_len(prompt) == 0
            prompt = j_str(line, "title")
          end
          if str_len(prompt) == 0
            prompt = tid
          end
          let mut vtool = j_str(line, "verifier_tool")
          if str_len(vtool) == 0
            vtool = "compiler"
          end
          let red_err = j_str(line, "red_error")
          let ev_sha = j_str(line, "evidence_sha256")
          let arr = j_array_raw(line, "attempts")
          let an = str_len(arr)
          let mut j = 0
          let mut depth = 0
          let mut obj_start = -1
          let mut in_str = false
          while j < an
            let b = str_byte(arr, j)
            if in_str
              if b == 92
                j = j + 2
              else
                if b == 34
                  in_str = false
                end
                j = j + 1
              end
            else
              if b == 34
                in_str = true
              else
                if b == 123
                  if depth == 0
                    obj_start = j
                  end
                  depth = depth + 1
                else
                  if b == 125
                    depth = depth - 1
                    if depth == 0 && obj_start >= 0
                      let att = str_slice(arr, obj_start, j + 1)
                      if !j_bool(att, "ok")
                        let anum = j_int_str(att, "attempt")
                        let att_file = str_concat(src_dir, str_concat("/attempts/", str_concat(tid, str_concat("_a", str_concat(anum, str_concat(".", ext))))))
                        let mut rej_code = ""
                        if safe_path_for_read(att_file)
                          rej_code = trim_ws(read_text(att_file))
                        end
                        let mut diag = trim_ws(j_str(att, "detail"))
                        if str_len(diag) == 0
                          diag = trim_ws(red_err)
                        end
                        if (str_len(rej_code) > 0 || str_len(diag) > 0) && !(str_len(rej_code) > 0 && contains_secret(rej_code))
                          let diag600 = take_first(diag, 600)
                          let mut rej = ""
                          if str_len(rej_code) > 0
                            rej = take_first(rej_code, 2200)
                          else
                            rej = str_concat("# Failed attempt ", str_concat(anum, str_concat(": ", take_first(diag, 500))))
                          end
                          let pre = str_concat(lang, str_concat("|", str_concat(tid, str_concat("|", str_concat(anum, str_concat("|", take_first(chosen, 200)))))))
                          let pid = str_slice(sha256_bytes(utf8_bytes(pre)), 0, 16)
                          let jline = format_pair_canon(take_first(chosen, 2400), ev_sha, lang, pid, prompt, rej, diag600, tid, vtool)
                          reg = upsert_pair("", reg, pid, jline)
                        end
                      end
                      obj_start = -1
                    end
                  end
                end
              end
              j = j + 1
            end
          end
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return reg
end

fn load_existing_pairs(out_path: Str) -> Str effect[Io]
  if !safe_path_for_read(out_path)
    return ""
  end
  let txt = read_text(out_path)
  let n = str_len(txt)
  let mut reg = ""
  let mut i = 0
  let mut start = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(txt, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(txt, start, i))
      if str_len(line) > 0
        let pid = j_str(line, "pair_id")
        if str_len(pid) > 0
          reg = upsert_pair("", reg, pid, line)
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  return reg
end

fn main() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line("{\"ok\":false,\"code\":\"ERR_READONLY_GATE\"}")
    let _ = os_exit(64)
    return 64
  end
  let argc = cli_argc()
  let mut state_dir = "/tmp/augur-state"
  let mut i = 1
  while i < argc
    if str_eq(cli_arg(i), "--state-dir") && i + 1 < argc
      state_dir = cli_arg(i + 1)
      i = i + 2
    else
      i = i + 1
    end
  end
  if !safe_dir_path(state_dir)
    print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_PATH\"}")
    let _ = os_exit(65)
    return 65
  end
  let out_path = str_concat(state_dir, "/dpo_compiler_pairs.jsonl")
  let mut reg = load_existing_pairs(out_path)
  reg = parse_trace_rust(str_concat(state_dir, "/rust-expert-train/rust_expert_traces.jsonl"), reg)
  reg = parse_trace_other(str_concat(state_dir, "/godot-game-train"), "godot_game_traces.jsonl", reg)
  reg = parse_trace_other(str_concat(state_dir, "/go-web-train"), "go_web_traces.jsonl", reg)

  # Selection-sort entries by pair_id (ascending) and build canonical JSONL + language histogram
  let total = count_lines(reg)
  let mut used = ""
  let mut final_jsonl = ""
  let mut c_rust = 0
  let mut c_gd = 0
  let mut c_go = 0
  let mut c_ts = 0
  let mut c_py = 0
  let mut c_unk = 0
  let mut step = 0
  while step < total
    let mut best_k = ""
    let mut best_idx = -1
    let mut j = 0
    while j < total
      let tag = str_concat("|", str_concat(itoa(j), "|"))
      if !has_sub(used, tag)
        let k = extract_key(get_line_at(reg, j))
        if best_idx < 0 || str_lt(k, best_k)
          best_k = k
          best_idx = j
        end
      end
      j = j + 1
    end
    used = str_concat(used, str_concat("|", str_concat(itoa(best_idx), "|")))
    let val = extract_val(get_line_at(reg, best_idx))
    final_jsonl = str_concat(final_jsonl, str_concat(val, "\n"))
    let lg = j_str(val, "language")
    if str_eq(lg, "rust")
      c_rust = c_rust + 1
    else
      if str_eq(lg, "gdscript")
        c_gd = c_gd + 1
      else
        if str_eq(lg, "go")
          c_go = c_go + 1
        else
          if str_eq(lg, "typescript")
            c_ts = c_ts + 1
          else
            if str_eq(lg, "python")
              c_py = c_py + 1
            else
              c_unk = c_unk + 1
            end
          end
        end
      end
    end
    step = step + 1
  end

  if !fs_write_atomic(out_path, utf8_bytes(final_jsonl))
    print_line("{\"ok\":false,\"code\":\"ERR_WRITE_FAILED\"}")
    let _ = os_exit(65)
    return 65
  end
  let _cm = fs_chmod_mode(out_path, 384)

  let mut lang_json = "{"
  let mut first = true
  if c_gd > 0
    if !first
      lang_json = str_concat(lang_json, ", ")
    end
    lang_json = str_concat(lang_json, str_concat("\"gdscript\": ", itoa(c_gd)))
    first = false
  end
  if c_go > 0
    if !first
      lang_json = str_concat(lang_json, ", ")
    end
    lang_json = str_concat(lang_json, str_concat("\"go\": ", itoa(c_go)))
    first = false
  end
  if c_py > 0
    if !first
      lang_json = str_concat(lang_json, ", ")
    end
    lang_json = str_concat(lang_json, str_concat("\"python\": ", itoa(c_py)))
    first = false
  end
  if c_rust > 0
    if !first
      lang_json = str_concat(lang_json, ", ")
    end
    lang_json = str_concat(lang_json, str_concat("\"rust\": ", itoa(c_rust)))
    first = false
  end
  if c_ts > 0
    if !first
      lang_json = str_concat(lang_json, ", ")
    end
    lang_json = str_concat(lang_json, str_concat("\"typescript\": ", itoa(c_ts)))
    first = false
  end
  if c_unk > 0
    if !first
      lang_json = str_concat(lang_json, ", ")
    end
    lang_json = str_concat(lang_json, str_concat("\"unknown\": ", itoa(c_unk)))
  end
  lang_json = str_concat(lang_json, "}")

  print_line(str_concat("DPO_COMPILER_HARVEST_OK {\"by_language\": ", str_concat(lang_json, str_concat(", \"out\": ", str_concat(json_q(out_path), str_concat(", \"pairs_total\": ", str_concat(itoa(total), "}")))))))
  let _ = os_exit(0)
  return 0
end