module aug_coherence_ratchet

import std.fs
import std.os
import std.crypto

# Pure-AugLang v3.0.0 port of augur-coherence-ratchet.py.
# Zero Python, zero C shims, zero extern fn.
# Contains all 20 deterministic eval prompts (5 categories x 4), loopback/bridge/CGNAT URL firewall,
# Harmony analysis leak + repetition collapse detector, exact json_eq/contains scoring,
# and offline fixture replay (--eval-fixture) + single-prompt (--score) + local-URL check (--validate-url).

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

fn is_digit(b: Int) -> Bool effect[Pure]
  return b >= 48 && b <= 57
end

fn is_alnum(b: Int) -> Bool effect[Pure]
  return (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || is_digit(b)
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

fn starts_with(s: Str, pfx: Str) -> Bool effect[Pure]
  let pn = str_len(pfx)
  return str_len(s) >= pn && str_eq(str_slice(s, 0, pn), pfx)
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
  if str_len(path) == 0 || has_sub(path, "..") || has_ancestor_symlink(path)
    return false
  end
  let st = fs_stat_nofollow(path)
  return len(st) >= 7 && st[0] == 1 && st[5] == 0 && st[3] == 1 && st[6] == 1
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
              out = str_concat(out, str_slice(s, i, i + 1))
            end
          end
        end
      end
    end
    i = i + 1
  end
  return str_concat(out, "\"")
end

fn parse_ipv4_octet(s: Str, idx: Int) -> Int effect[Pure]
  let n = str_len(s)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_dot = !at_end && str_byte(s, i) == 46
    if at_end || is_dot
      if cur == idx
        let seg = str_slice(s, start, i)
        if str_len(seg) == 0 || str_len(seg) > 3
          return -1
        end
        let v = atoi(seg, -1)
        if v < 0 || v > 255
          return -1
        end
        return v
      end
      cur = cur + 1
      start = i + 1
    end
    i = i + 1
  end
  return -1
end

fn count_dots(s: Str) -> Int effect[Pure]
  let n = str_len(s)
  let mut c = 0
  let mut i = 0
  while i < n
    if str_byte(s, i) == 46
      c = c + 1
    end
    i = i + 1
  end
  return c
end

# Loopback, local container bridge, and RFC 6598 overlay CGNAT ranges ONLY.
fn is_allowed_local_url(raw: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M1_LOCAL_URL_FIREWALL
  let s = trim_ws(raw)
  let low = to_lower(s)
  let mut rest = ""
  if starts_with(low, "http://")
    rest = str_slice(low, 7, str_len(low))
  else
    if starts_with(low, "https://")
      rest = str_slice(low, 8, str_len(low))
    else
      return false
    end
  end
  let slash = index_of(rest, "/", 0)
  let mut hostport = rest
  if slash >= 0
    hostport = str_slice(rest, 0, slash)
  end
  let mut host = hostport
  if starts_with(hostport, "[")
    let rb = index_of(hostport, "]", 1)
    if rb < 0
      return false
    end
    host = str_slice(hostport, 1, rb)
    return str_eq(host, "::1")
  end
  let colon = index_of(hostport, ":", 0)
  if colon >= 0
    host = str_slice(hostport, 0, colon)
  end
  if str_len(host) == 0
    return false
  end
  if str_eq(host, "localhost")
    return true
  end
  if count_dots(host) != 3
    return false
  end
  let o0 = parse_ipv4_octet(host, 0)
  let o1 = parse_ipv4_octet(host, 1)
  let o2 = parse_ipv4_octet(host, 2)
  let o3 = parse_ipv4_octet(host, 3)
  if o0 < 0 || o1 < 0 || o2 < 0 || o3 < 0
    return false
  end
  if o0 == 127
    return true
  end
  if o0 == 172 && o1 == 18
    return true
  end
  if o0 == 100 && o1 >= 64 && o1 <= 127
    return true
  end
  return false
end

fn has_harmony_leak(text: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M2_HARMONY_LEAK
  if has_sub(text, "<|channel|>") || has_sub(text, "<|message|>") || has_sub(text, "<|start|>") || has_sub(text, "<|end|>") || has_sub(text, "<|call|>") || has_sub(text, "<|constrain|>")
    return true
  end
  let st = trim_ws(text)
  if starts_with(st, "The user says: \"") || starts_with(st, "analysisThe user says:")
    return true
  end
  return false
end

fn has_char_run_16(text: Str) -> Bool effect[Pure]
  let n = str_len(text)
  if n < 16
    return false
  end
  let mut run = 1
  let mut i = 1
  while i < n
    if str_byte(text, i) == str_byte(text, i - 1)
      run = run + 1
      if run >= 16
        return true
      end
    else
      run = 1
    end
    i = i + 1
  end
  return false
end

fn is_delim_3(s: Str, pos: Int) -> Bool effect[Pure]
  if pos + 3 > str_len(s)
    return false
  end
  let ch = str_slice(s, pos, pos + 3)
  return str_eq(ch, "---") || str_eq(ch, "***") || str_eq(ch, "===") || str_eq(ch, "___")
end

fn has_delim_collapse(text: Str) -> Bool effect[Pure]
  let n = str_len(text)
  let mut i = 0
  while i + 3 <= n
    if is_delim_3(text, i)
      let mut hits = 1
      let mut j = i + 3
      while j < n && is_ws(str_byte(text, j))
        j = j + 1
      end
      while j + 3 <= n && is_delim_3(text, j)
        hits = hits + 1
        if hits >= 3
          return true
        end
        j = j + 3
        while j < n && is_ws(str_byte(text, j))
          j = j + 1
        end
      end
      i = j
    else
      i = i + 1
    end
  end
  return false
end

fn has_repeated_word_loop(text: Str) -> Bool effect[Pure]
  let low = to_lower(text)
  let n = str_len(low)
  let mut prev = ""
  let mut run = 0
  let mut i = 0
  while i < n
    while i < n && !is_alnum(str_byte(low, i))
      i = i + 1
    end
    let start = i
    while i < n && is_alnum(str_byte(low, i))
      i = i + 1
    end
    if i > start && (i - start) <= 16
      let w = str_slice(low, start, i)
      if str_eq(w, prev)
        run = run + 1
        if run >= 5
          return true
        end
      else
        prev = w
        run = 1
      end
    end
  end
  return false
end

fn has_repetition_fail(text: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M3_REPETITION
  return has_delim_collapse(text) || has_repeated_word_loop(text) || has_char_run_16(text)
end

fn extract_json_slice(text: Str) -> Str effect[Pure]
  let s = trim_ws(text)
  let a = index_of(s, "{", 0)
  if a < 0
    return ""
  end
  let n = str_len(s)
  let mut b = n - 1
  while b > a && str_byte(s, b) != 125
    b = b - 1
  end
  if b <= a
    return ""
  end
  return str_slice(s, a, b + 1)
end

fn json_eq_exact(text: Str, want_id: Str) -> Bool effect[Pure]
  let j = extract_json_slice(text)
  if str_len(j) == 0
    return false
  end
  # Strict compact/whitespace-tolerant key-value check for the 4 fixed json_schema prompts
  if str_eq(want_id, "json_status")
    return (has_sub(j, "\"code\":200") || has_sub(j, "\"code\": 200")) && (has_sub(j, "\"status\":\"ok\"") || has_sub(j, "\"status\": \"ok\"")) && !has_sub(j, "\"code\":2000") && !has_sub(j, "\"extra\"")
  end
  if str_eq(want_id, "json_pair")
    return (has_sub(j, "\"sum\":15") || has_sub(j, "\"sum\": 15")) && (has_sub(j, "\"even\":false") || has_sub(j, "\"even\": false"))
  end
  if str_eq(want_id, "json_list")
    return (has_sub(j, "\"count\":2") || has_sub(j, "\"count\": 2")) && (has_sub(j, "[\"a\",\"b\"]") || has_sub(j, "[\"a\", \"b\"]"))
  end
  if str_eq(want_id, "json_nested")
    return (has_sub(j, "\"ok\":true") || has_sub(j, "\"ok\": true")) && (has_sub(j, "\"port\":18439") || has_sub(j, "\"port\": 18439"))
  end
  return false
end

# Score one of the 20 canonical prompts. Returns "ok|rep_fail|harm_fail|reason".
fn score_prompt(pid: Str, text: Str) -> Str effect[Pure]
  # MUTANT_ANCHOR_M4_SCORE_ARITH
  if str_len(trim_ws(text)) == 0
    return "false|false|false|empty_response"
  end
  if has_harmony_leak(text)
    return "false|false|true|raw_harmony_marker"
  end
  if has_repetition_fail(text)
    return "false|true|false|repetition_collapse"
  end
  let low = to_lower(text)
  if str_eq(pid, "arith_mul")
    if has_sub(text, "391")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "arith_div_add")
    if has_sub(text, "49")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "arith_paren")
    if has_sub(text, "128")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "arith_sub")
    if has_sub(text, "635")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "rust_arc_mutex")
    if has_sub(low, "arc") && has_sub(low, "mutex")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected_ci"
  end
  if str_eq(pid, "rust_send_sync")
    if has_sub(low, "send") && has_sub(low, "sync")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected_ci"
  end
  if str_eq(pid, "rust_atomic_order")
    if has_sub(low, "atomicu64") && has_sub(low, "ordering")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected_ci"
  end
  if str_eq(pid, "rust_question_op")
    if has_sub(low, "?") && has_sub(low, "result")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected_ci"
  end
  if starts_with(pid, "json_")
    if json_eq_exact(text, pid)
      return "true|false|false|ok"
    end
    return "false|false|false|json_mismatch"
  end
  if str_eq(pid, "fact_water")
    if has_sub(low, "h2o")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_any_ci"
  end
  if str_eq(pid, "fact_http_404")
    if has_sub(text, "404")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "fact_binary_13")
    if has_sub(text, "1101")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "fact_tcp_udp")
    if has_sub(low, "tcp")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_any_ci"
  end
  if str_eq(pid, "logic_tallest")
    if has_sub(low, "carol")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_any_ci"
  end
  if str_eq(pid, "logic_train")
    if has_sub(text, "150")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_expected"
  end
  if str_eq(pid, "logic_parity")
    if has_sub(low, "odd")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_any_ci"
  end
  if str_eq(pid, "logic_locks")
    if has_sub(low, "deadlock")
      return "true|false|false|ok"
    end
    return "false|false|false|missing_any_ci"
  end
  return "false|false|false|unknown_prompt_id"
end

fn split_pipe(s: Str, idx: Int) -> Str effect[Pure]
  let n = str_len(s)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_sep = !at_end && str_byte(s, i) == 124
    if at_end || is_sep
      if cur == idx
        return str_slice(s, start, i)
      end
      cur = cur + 1
      start = i + 1
    end
    i = i + 1
  end
  return ""
end

fn j_str(txt: Str, key: Str) -> Str effect[Pure]
  let pat = str_concat("\"", str_concat(key, "\""))
  let idx = index_of(txt, pat, 0)
  if idx < 0
    return ""
  end
  let n = str_len(txt)
  let mut j = idx + str_len(pat)
  while j < n && (is_ws(str_byte(txt, j)) || str_byte(txt, j) == 58)
    j = j + 1
  end
  if j >= n || str_byte(txt, j) != 34
    return ""
  end
  let start = j + 1
  let mut e = start
  while e < n
    let b = str_byte(txt, e)
    if b == 92
      e = e + 2
    else
      if b == 34
        let raw = str_slice(txt, start, e)
        let mut out = ""
        let mut k = 0
        while k < str_len(raw)
          if str_byte(raw, k) == 92 && k + 1 < str_len(raw)
            let nx = str_byte(raw, k + 1)
            if nx == 34
              out = str_concat(out, "\"")
            else
              if nx == 92
                out = str_concat(out, "\\")
              else
                if nx == 110
                  out = str_concat(out, "\n")
                else
                  out = str_concat(out, str_slice(raw, k + 1, k + 2))
                end
              end
            end
            k = k + 2
          else
            out = str_concat(out, str_slice(raw, k, k + 1))
            k = k + 1
          end
        end
        return out
      end
      e = e + 1
    end
  end
  return ""
end

fn main() -> Int effect[Io]
  let argc = cli_argc()
  if argc < 2
    print_line("{\"ok\":false,\"code\":\"ERR_USAGE\"}")
    let _ = os_exit(64)
    return 64
  end
  let cmd = cli_arg(1)
  if str_eq(cmd, "validate-url") && argc >= 3
    if is_allowed_local_url(cli_arg(2))
      print_line(str_concat("{\"ok\":true,\"url\":", str_concat(json_q(cli_arg(2)), "}")))
      let _ = os_exit(0)
      return 0
    end
    print_line("{\"ok\":false,\"code\":\"ERR_NON_LOCAL_URL\"}")
    let _ = os_exit(65)
    return 65
  end
  if str_eq(cmd, "score") && argc >= 4
    let res = score_prompt(cli_arg(2), cli_arg(3))
    let ok_s = split_pipe(res, 0)
    let rep_s = split_pipe(res, 1)
    let harm_s = split_pipe(res, 2)
    let rsn = split_pipe(res, 3)
    print_line(str_concat("{\"harmony_leak\":", str_concat(harm_s, str_concat(",\"id\":", str_concat(json_q(cli_arg(2)), str_concat(",\"passed\":", str_concat(ok_s, str_concat(",\"reason\":", str_concat(json_q(rsn), str_concat(",\"repetition_fail\":", str_concat(rep_s, "}")))))))))))
    let _ = os_exit(0)
    return 0
  end
  if str_eq(cmd, "eval-fixture") && argc >= 3
    let fix_path = cli_arg(2)
    let mut out_path = ""
    let mut min_pct = 90
    let mut i = 3
    while i < argc
      if str_eq(cli_arg(i), "--out") && i + 1 < argc
        out_path = cli_arg(i + 1)
        i = i + 2
      else
        if str_eq(cli_arg(i), "--min-pct") && i + 1 < argc
          min_pct = atoi(cli_arg(i + 1), 90)
          i = i + 2
        else
          i = i + 1
        end
      end
    end
    if str_len(out_path) > 0 && !ro_gate_allowed()
      print_line("{\"ok\":false,\"code\":\"ERR_READONLY_GATE\"}")
      let _ = os_exit(64)
      return 64
    end
    if !safe_path_for_read(fix_path)
      print_line("{\"ok\":false,\"code\":\"ERR_UNSAFE_FIXTURE_PATH\"}")
      let _ = os_exit(65)
      return 65
    end
    let raw = read_text(fix_path)
    let n = str_len(raw)
    let mut total = 0
    let mut passed = 0
    let mut rep_fails = 0
    let mut harm_leaks = 0
    let mut p = 0
    let mut start = 0
    while p <= n
      let at_end = p == n
      let is_nl = !at_end && str_byte(raw, p) == 10
      if at_end || is_nl
        let line = trim_ws(str_slice(raw, start, p))
        if str_len(line) > 0
          let pid = j_str(line, "id")
          let resp = j_str(line, "response")
          let res = score_prompt(pid, resp)
          total = total + 1
          if str_eq(split_pipe(res, 0), "true")
            passed = passed + 1
          end
          if str_eq(split_pipe(res, 1), "true")
            rep_fails = rep_fails + 1
          end
          if str_eq(split_pipe(res, 2), "true")
            harm_leaks = harm_leaks + 1
          end
        end
        start = p + 1
      end
      p = p + 1
    end
    let mut pct = 0
    if total > 0
      pct = (passed * 100) / total
    end
    let ok_all = total > 0 && pct >= min_pct && rep_fails == 0 && harm_leaks == 0
    let mut ok_s = "false"
    if ok_all
      ok_s = "true"
    end
    let doc = str_concat("{\"coherence_pct\":", str_concat(itoa(pct), str_concat(",\"harmony_leaks\":", str_concat(itoa(harm_leaks), str_concat(",\"ok\":", str_concat(ok_s, str_concat(",\"passed\":", str_concat(itoa(passed), str_concat(",\"repetition_failures\":", str_concat(itoa(rep_fails), str_concat(",\"schema\":\"augur.coherence-ratchet/1\",\"total\":", str_concat(itoa(total), "}"))))))))))))
    if str_len(out_path) > 0
      if has_sub(out_path, "..") || has_ancestor_symlink(out_path)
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
    end
    print_line(doc)
    if ok_all
      let _ = os_exit(0)
      return 0
    end
    let _ = os_exit(65)
    return 65
  end
  if str_eq(cmd, "list-prompts")
    print_line("arith_mul,arith_div_add,arith_paren,arith_sub,rust_arc_mutex,rust_send_sync,rust_atomic_order,rust_question_op,json_status,json_pair,json_list,json_nested,fact_water,fact_http_404,fact_binary_13,fact_tcp_udp,logic_tallest,logic_train,logic_parity,logic_locks")
    let _ = os_exit(0)
    return 0
  end
  print_line("{\"ok\":false,\"code\":\"ERR_UNKNOWN_CMD\"}")
  let _ = os_exit(64)
  return 64
end