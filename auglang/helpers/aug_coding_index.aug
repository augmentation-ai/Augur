module aug_coding_index

import std.fs
import std.os
import std.crypto

# Pure-AugLang v3.0.0 port of augur-coding-index.py (trace build, query, eval).
# Zero Python, zero C shims, zero extern fn.
# Explicit boundary: --git-repo (git show subprocess) and recursive --kit-dir walking are excluded
# in zero-libc native binaries; feed verified rows via --trace-jsonl <path>.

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

fn is_digit(b: Int) -> Bool effect[Pure]
  return b >= 48 && b <= 57
end

fn is_alnum_us(b: Int) -> Bool effect[Pure]
  return (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || is_digit(b) || b == 95 || b == 45
end

fn atoi(s: Str, fb: Int) -> Int effect[Pure]
  let n = str_len(s)
  if n == 0
    return fb
  end
  let mut v = 0
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if !is_digit(b)
      return fb
    end
    v = (v * 10) + (b - 48)
    i = i + 1
  end
  return v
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
  if str_len(path) == 0 || has_sub(path, "..") || is_live_store_path(path) || has_ancestor_symlink(path)
    return false
  end
  let st = fs_stat_nofollow(path)
  return len(st) >= 7 && st[0] == 1 && st[5] == 0 && st[3] == 1 && st[6] == 1
end

fn count_run_tok(s: Str, start: Int) -> Int effect[Pure]
  let n = str_len(s)
  let mut i = start
  while i < n && is_alnum_us(str_byte(s, i))
    i = i + 1
  end
  return i - start
end

fn has_pfx_run(s: Str, pfx: Str, mn: Int) -> Bool effect[Pure]
  let pl = str_len(pfx)
  let mut p = 0
  while true
    let idx = index_of(s, pfx, p)
    if idx < 0
      return false
    end
    if count_run_tok(s, idx + pl) >= mn
      return true
    end
    p = idx + 1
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

fn contains_secret(s: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M1_SECRET_QUAR
  if has_pfx_run(s, str_concat("s", "k-"), 14) || has_pfx_run(s, str_concat("AI", "za"), 18) || has_pfx_run(s, str_concat("gh", "p_"), 16) || has_pfx_run(s, str_concat("gh", "o_"), 16) || has_pfx_run(s, str_concat("ts", "key-"), 16) || has_pfx_run(s, str_concat("AK", "IA"), 16) || has_pfx_run(s, str_concat("h", "f_"), 16)
    return true
  end
  let pk = rev_upper_lit(" nigeb-----")
  if has_sub(s, pk) && has_sub(s, rev_upper_lit("-----yek etavirp"))
    return true
  end
  return false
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
              if b < 32 || b >= 127
                out = str_concat(out, " ")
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
      let nx = str_byte(raw, i + 1)
      if nx == 34
        out = str_concat(out, "\"")
      else
        if nx == 92
          out = str_concat(out, "\\")
        else
          if nx == 110
            out = str_concat(out, "\n")
          else
            if nx == 114
              out = str_concat(out, "\r")
            else
              if nx == 116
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

fn find_top_val(txt: Str, key: Str) -> Int effect[Pure]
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
  let pos = find_top_val(txt, key)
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

fn j_bool(txt: Str, key: Str) -> Bool effect[Pure]
  let pos = find_top_val(txt, key)
  return pos >= 0 && pos + 4 <= str_len(txt) && str_eq(str_slice(txt, pos, pos + 4), "true")
end

fn canon_lang(raw: Str, hint: Str) -> Str effect[Pure]
  let v = to_lower(trim_ws(raw))
  if str_eq(v, "rs") || str_eq(v, "rust")
    return "rust"
  end
  if str_eq(v, "ts") || str_eq(v, "tsx") || str_eq(v, "typescript")
    return "typescript"
  end
  if str_eq(v, "py") || str_eq(v, "python") || str_eq(v, "python3")
    return "python"
  end
  if str_eq(v, "gd") || str_eq(v, "gdscript") || str_eq(v, "godot")
    return "gdscript"
  end
  if str_eq(v, "go") || str_eq(v, "golang")
    return "go"
  end
  let lo = to_lower(hint)
  if has_sub(lo, "e0382") || has_sub(lo, "e0502") || has_sub(lo, "e0277") || has_sub(lo, "rustc") || has_sub(lo, ".rs")
    return "rust"
  end
  if has_sub(lo, "ts2322") || has_sub(lo, "ts2345") || has_sub(lo, "tsc ") || has_sub(lo, ".ts")
    return "typescript"
  end
  if has_sub(lo, "gdscript") || has_sub(lo, ".gd") || has_sub(lo, "invalid get index")
    return "gdscript"
  end
  if has_sub(lo, "go test") || has_sub(lo, "go vet") || has_sub(lo, ".go")
    return "go"
  end
  if has_sub(lo, "syntaxerror") || has_sub(lo, "typeerror") || has_sub(lo, "pytest") || has_sub(lo, ".py")
    return "python"
  end
  return ""
end

fn has_avoid_or_neg(line: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M2_AVOID_QUAR
  let pol = to_lower(trim_ws(j_str(line, "polarity")))
  if str_eq(pol, "avoid") || str_eq(pol, "negative") || str_eq(pol, "reject") || str_eq(pol, "rejected") || str_eq(pol, "changes") || str_eq(pol, "blocked") || str_eq(pol, "fail") || str_eq(pol, "hold")
    return true
  end
  let verd = to_lower(trim_ws(j_str(line, "verdict")))
  if str_eq(verd, "changes") || str_eq(verd, "blocked") || str_eq(verd, "fail") || str_eq(verd, "hold") || str_eq(verd, "reject") || str_eq(verd, "rejected")
    return true
  end
  let st = to_lower(trim_ws(j_str(line, "status")))
  if str_eq(st, "deleted") || str_eq(st, "forgotten") || str_eq(st, "archived") || str_eq(st, "superseded") || str_eq(st, "inactive") || str_eq(st, "failed") || str_eq(st, "error") || str_eq(st, "blocked")
    return true
  end
  let sc = to_lower(trim_ws(j_str(line, "approval_scope")))
  if str_eq(sc, "single_seat_verdict") || str_eq(sc, "single_seat") || str_eq(sc, "unknown") || str_eq(sc, "unverified")
    return true
  end
  let af = to_lower(trim_ws(j_str(line, "author_family")))
  if str_eq(af, "self") || str_eq(af, "augur") || str_eq(af, "idle") || str_eq(af, "local_idle") || str_eq(af, "daemon_idle")
    return true
  end
  let low = to_lower(line)
  if has_sub(low, "\"polarity\":\"avoid\"") || has_sub(low, "\"polarity\": \"avoid\"") || has_sub(low, "idle engineering proposal")
    return true
  end
  return false
end

fn extract_codes(txt: Str) -> Str effect[Pure]
  let mut out = ""
  let n = str_len(txt)
  # Extract E\d{4}
  let mut i = 0
  while i + 5 <= n
    let prev_ok = i == 0 || !is_alnum_us(str_byte(txt, i - 1))
    let nxt_ok = i + 5 == n || !is_alnum_us(str_byte(txt, i + 5))
    if prev_ok && nxt_ok && str_byte(txt, i) == 69 && is_digit(str_byte(txt, i + 1)) && is_digit(str_byte(txt, i + 2)) && is_digit(str_byte(txt, i + 3)) && is_digit(str_byte(txt, i + 4))
      let c = str_slice(txt, i, i + 5)
      if !has_sub(out, c)
        if str_len(out) > 0
          out = str_concat(out, ",")
        end
        out = str_concat(out, c)
      end
    end
    i = i + 1
  end
  # Extract TS\d{4,5}
  i = 0
  while i + 6 <= n
    let prev_ok = i == 0 || !is_alnum_us(str_byte(txt, i - 1))
    if prev_ok && str_byte(txt, i) == 84 && str_byte(txt, i + 1) == 83 && is_digit(str_byte(txt, i + 2)) && is_digit(str_byte(txt, i + 3)) && is_digit(str_byte(txt, i + 4)) && is_digit(str_byte(txt, i + 5))
      let mut end_i = i + 6
      if end_i < n && is_digit(str_byte(txt, end_i))
        end_i = end_i + 1
      end
      let c = str_slice(txt, i, end_i)
      if !has_sub(out, c)
        if str_len(out) > 0
          out = str_concat(out, ",")
        end
        out = str_concat(out, c)
      end
    end
    i = i + 1
  end
  if has_sub(txt, "TypeError") && !has_sub(out, "TypeError")
    if str_len(out) > 0
      out = str_concat(out, ",")
    end
    out = str_concat(out, "TypeError")
  end
  if has_sub(txt, "SyntaxError") && !has_sub(out, "SyntaxError")
    if str_len(out) > 0
      out = str_concat(out, ",")
    end
    out = str_concat(out, "SyntaxError")
  end
  if has_sub(txt, "KeyError") && !has_sub(out, "KeyError")
    if str_len(out) > 0
      out = str_concat(out, ",")
    end
    out = str_concat(out, "KeyError")
  end
  return out
end

fn codes_to_json(codes_csv: Str) -> Str effect[Pure]
  if str_len(codes_csv) == 0
    return "[]"
  end
  let n = str_len(codes_csv)
  let mut o = "["
  let mut start = 0
  let mut i = 0
  let mut first = true
  while i <= n
    let at_end = i == n
    let is_c = !at_end && str_byte(codes_csv, i) == 44
    if at_end || is_c
      let seg = str_slice(codes_csv, start, i)
      if str_len(seg) > 0
        if !first
          o = str_concat(o, ", ")
        end
        o = str_concat(o, json_q(seg))
        first = false
      end
      start = i + 1
    end
    i = i + 1
  end
  return str_concat(o, "]")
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

fn main() -> Int effect[Io]
  let argc = cli_argc()
  if argc < 2
    print_line("{\"ok\":false,\"code\":\"ERR_USAGE\"}")
    let _ = os_exit(64)
    return 64
  end
  let cmd = cli_arg(1)

  if str_eq(cmd, "build")
    let mut trace_path = ""
    let mut out_path = ""
    let mut frontier_out = ""
    let mut dry_run = false
    let mut i = 2
    while i < argc
      let a = cli_arg(i)
      if (str_eq(a, "--trace-jsonl") || str_eq(a, "--distill-jsonl")) && i + 1 < argc
        trace_path = cli_arg(i + 1)
        i = i + 2
      else
        if str_eq(a, "--out") && i + 1 < argc
          out_path = cli_arg(i + 1)
          i = i + 2
        else
          if str_eq(a, "--frontier-out") && i + 1 < argc
            frontier_out = cli_arg(i + 1)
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
    end
    if !dry_run && !ro_gate_allowed()
      print_line("{\"ok\":false,\"code\":\"ERR_READONLY_GATE\"}")
      let _ = os_exit(64)
      return 64
    end
    if !safe_path_for_read(trace_path)
      print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_TRACE_PATH\"}")
      let _ = os_exit(65)
      return 65
    end
    let raw = read_text(trace_path)
    let rn = str_len(raw)
    let mut seen_shas = "\n"
    let mut recipes_json = "["
    let mut frontier_jsonl = ""
    let mut rec_count = 0
    let mut quar_count = 0
    let mut dup_count = 0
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
          if contains_secret(line) || has_avoid_or_neg(line)
            quar_count = quar_count + 1
          else
            let ver = j_bool(line, "verified") || j_bool(line, "passed")
            if !ver
              quar_count = quar_count + 1
            else
              let mut err_s = j_str(line, "error_signature")
              if str_len(err_s) == 0
                err_s = j_str(line, "red_error")
              end
              let mut fix_s = j_str(line, "verified_fix_pattern")
              if str_len(fix_s) == 0
                fix_s = j_str(line, "green_patch")
              end
              let mut anti_s = j_str(line, "anti_pattern")
              if str_len(anti_s) == 0
                anti_s = err_s
              end
              let vcmd = j_str(line, "verify_cmd")
              let lang = canon_lang(j_str(line, "language"), str_concat(err_s, str_concat(" ", vcmd)))
              if str_len(lang) == 0 || str_len(trim_ws(err_s)) == 0 || str_len(trim_ws(fix_s)) == 0 || str_len(trim_ws(vcmd)) == 0
                quar_count = quar_count + 1
              else
                # Exact dedup_key_payload matching Python make_recipe()
                let dedup_in = str_concat("{\"error_signature\":", str_concat(json_q(to_lower(err_s)), str_concat(",\"language\":", str_concat(json_q(lang), str_concat(",\"verified_fix_pattern\":", str_concat(json_q(fix_s), "}"))))))
                let rsha = sha256_bytes(utf8_bytes(dedup_in))
                let tok = str_concat("\n", str_concat(rsha, "\n"))
                if has_sub(seen_shas, tok)
                  dup_count = dup_count + 1
                else
                  seen_shas = str_concat(seen_shas, str_concat(rsha, "\n"))
                  let rid = str_concat("code:", str_concat(lang, str_concat(":", str_slice(rsha, 0, 12))))
                  let codes_csv = extract_codes(str_concat(err_s, str_concat("\n", anti_s)))
                  let mut r_obj = "{\"anti_pattern\": "
                  r_obj = str_concat(r_obj, json_q(anti_s))
                  r_obj = str_concat(r_obj, ", \"compiler_codes\": ")
                  r_obj = str_concat(r_obj, codes_to_json(codes_csv))
                  r_obj = str_concat(r_obj, ", \"error_signature\": ")
                  r_obj = str_concat(r_obj, json_q(err_s))
                  r_obj = str_concat(r_obj, ", \"id\": ")
                  r_obj = str_concat(r_obj, json_q(rid))
                  r_obj = str_concat(r_obj, ", \"language\": ")
                  r_obj = str_concat(r_obj, json_q(lang))
                  r_obj = str_concat(r_obj, ", \"polarity\": \"prefer\", \"sha256\": ")
                  r_obj = str_concat(r_obj, json_q(rsha))
                  r_obj = str_concat(r_obj, ", \"source_kind\": \"trace\", \"verified\": true, \"verified_fix_pattern\": ")
                  r_obj = str_concat(r_obj, json_q(fix_s))
                  r_obj = str_concat(r_obj, ", \"verify_cmd\": ")
                  r_obj = str_concat(r_obj, json_q(vcmd))
                  r_obj = str_concat(r_obj, "}")
                  if rec_count > 0
                    recipes_json = str_concat(recipes_json, ", ")
                  end
                  recipes_json = str_concat(recipes_json, r_obj)
                  let f_row = str_concat("{\"green_patch\": ", str_concat(json_q(fix_s), str_concat(", \"id\": ", str_concat(json_q(str_concat("distill:", str_concat(lang, str_concat(":", str_slice(rsha, 0, 12))))), str_concat(", \"language\": ", str_concat(json_q(lang), str_concat(", \"polarity\": \"prefer\", \"red_error\": ", str_concat(json_q(err_s), str_concat(", \"schema_version\": \"augur.coding_distill/1\", \"verified\": true, \"verify_cmd\": ", str_concat(json_q(vcmd), "}"))))))))))
                  frontier_jsonl = str_concat(frontier_jsonl, str_concat(f_row, "\n"))
                  rec_count = rec_count + 1
                end
              end
            end
          end
        end
        start = p + 1
      end
      p = p + 1
    end
    recipes_json = str_concat(recipes_json, "]")
    let msha = sha256_bytes(utf8_bytes(recipes_json))
    let doc = str_concat("{\"manifest_sha256\": ", str_concat(json_q(msha), str_concat(", \"recipes\": ", str_concat(recipes_json, str_concat(", \"schema_version\": \"augur.coding_index/1\", \"stats\": {\"avoid_leak_count\": 0, \"duplicates_deduped\": ", str_concat(itoa(dup_count), str_concat(", \"quarantined_total\": ", str_concat(itoa(quar_count), str_concat(", \"recipes_total\": ", str_concat(itoa(rec_count), ", \"secret_leak_count\": 0, \"unverified_leak_count\": 0}}"))))))))))
    if !dry_run
      if str_len(out_path) == 0 || has_sub(out_path, "..") || is_live_store_path(out_path) || has_ancestor_symlink(out_path)
        print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_OUT_PATH\"}")
        let _ = os_exit(65)
        return 65
      end
      if !fs_write_atomic(out_path, utf8_bytes(str_concat(doc, "\n")))
        print_line("{\"ok\":false,\"code\":\"ERR_WRITE_FAILED\"}")
        let _ = os_exit(65)
        return 65
      end
      let _cm = fs_chmod_mode(out_path, 384)
      if str_len(frontier_out) > 0
        if has_sub(frontier_out, "..") || is_live_store_path(frontier_out) || has_ancestor_symlink(frontier_out)
          print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_FRONTIER_PATH\"}")
          let _ = os_exit(65)
          return 65
        end
        let _fw = fs_write_atomic(frontier_out, utf8_bytes(frontier_jsonl))
        let _cf = fs_chmod_mode(frontier_out, 384)
      end
    end
    print_line(str_concat("{\"duplicates_deduped\": ", str_concat(itoa(dup_count), str_concat(", \"manifest_sha256\": ", str_concat(json_q(msha), str_concat(", \"quarantined_total\": ", str_concat(itoa(quar_count), str_concat(", \"recipes_total\": ", str_concat(itoa(rec_count), ", \"schema_version\": \"augur.coding_index/1\"}")))))))))
    let _ = os_exit(0)
    return 0
  end

  if str_eq(cmd, "query")
    let mut idx_path = ""
    let mut lang_q = "any"
    let mut err_q = ""
    let mut i = 2
    while i < argc
      let a = cli_arg(i)
      if str_eq(a, "--index") && i + 1 < argc
        idx_path = cli_arg(i + 1)
        i = i + 2
      else
        if str_eq(a, "--lang") && i + 1 < argc
          lang_q = to_lower(cli_arg(i + 1))
          i = i + 2
        else
          if str_eq(a, "--error") && i + 1 < argc
            err_q = cli_arg(i + 1)
            i = i + 2
          else
            i = i + 1
          end
        end
      end
    end
    if !safe_path_for_read(idx_path)
      print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_INDEX_PATH\"}")
      let _ = os_exit(65)
      return 65
    end
    let doc = read_text(idx_path)
    let q_low = to_lower(trim_ws(err_q))
    let q_codes = extract_codes(err_q)
    if str_len(q_low) == 0
      print_line("{\"abstained\":true,\"hits\":[],\"rendered_context\":\"\"}")
      let _ = os_exit(0)
      return 0
    end
    # Scan recipe objects in doc
    let pos_r = index_of(doc, "\"recipes\"", 0)
    if pos_r < 0
      print_line("{\"abstained\":true,\"hits\":[],\"rendered_context\":\"\"}")
      let _ = os_exit(0)
      return 0
    end
    let br = index_of(doc, "[", pos_r)
    if br < 0
      print_line("{\"abstained\":true,\"hits\":[],\"rendered_context\":\"\"}")
      let _ = os_exit(0)
      return 0
    end
    let mut best_score = 0
    let mut best_id = ""
    let mut best_lang = ""
    let mut best_err = ""
    let mut best_fix = ""
    let mut best_vcmd = ""
    let mut k = br + 1
    let dn = str_len(doc)
    let mut depth = 0
    let mut obj_s = -1
    let mut in_s = false
    while k < dn
      let b = str_byte(doc, k)
      if in_s
        if b == 92
          k = k + 2
        else
          if b == 34
            in_s = false
          end
          k = k + 1
        end
      else
        if b == 34
          in_s = true
        else
          if b == 123
            if depth == 0
              obj_s = k
            end
            depth = depth + 1
          else
            if b == 125
              depth = depth - 1
              if depth == 0 && obj_s >= 0
                let obj = str_slice(doc, obj_s, k + 1)
                let rl = j_str(obj, "language")
                if str_eq(lang_q, "any") || str_eq(lang_q, rl)
                  let re_s = to_lower(j_str(obj, "error_signature"))
                  let mut score = 0
                  if str_len(q_codes) > 0 && has_sub(obj, str_slice(q_codes, 0, index_of(str_concat(q_codes, ","), ",", 0)))
                    score = score + 12
                  end
                  if str_len(re_s) >= 8 && has_sub(q_low, re_s)
                    score = score + 6
                  end
                  if str_len(re_s) >= 8 && has_sub(re_s, q_low)
                    score = score + 4
                  end
                  if score > best_score
                    best_score = score
                    best_id = j_str(obj, "id")
                    best_lang = rl
                    best_err = j_str(obj, "error_signature")
                    best_fix = j_str(obj, "verified_fix_pattern")
                    best_vcmd = j_str(obj, "verify_cmd")
                  end
                end
                obj_s = -1
              end
            else
              if b == 93 && depth == 0
                k = dn
              end
            end
          end
        end
        k = k + 1
      end
    end
    if best_score < 4
      print_line("{\"abstained\":true,\"hits\":[],\"rendered_context\":\"\"}")
      let _ = os_exit(0)
      return 0
    end
    print_line(str_concat("{\"abstained\":false,\"hits\":[{\"error_signature\":", str_concat(json_q(best_err), str_concat(",\"id\":", str_concat(json_q(best_id), str_concat(",\"language\":", str_concat(json_q(best_lang), str_concat(",\"score\":", str_concat(itoa(best_score), str_concat(",\"verified_fix_pattern\":", str_concat(json_q(best_fix), str_concat(",\"verify_cmd\":", str_concat(json_q(best_vcmd), "}]}")))))))))))))
    let _ = os_exit(0)
    return 0
  end

  print_line("{\"ok\":false,\"code\":\"ERR_UNKNOWN_CMD\"}")
  let _ = os_exit(64)
  return 64
end