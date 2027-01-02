module augur_mesh_autodiscover

import std.fs
import std.os

# Pure-AugLang v3.0.0 Zero-Config Dynamic Node Mesh Registry & Autodiscovery CLI
# Schema: augur-dynamic-mesh/1
# Zero Python, zero Go, zero Node, zero Rust, zero C shims, zero extern fn.
# Enforces VPQN RFC 6598 overlay CGNAT allowlist (loopback opt-in for offline E2E only),
# atomic O_NOFOLLOW writes, dual-BLAKE3 signed heartbeats & Merkle state root,
# <5s DEGRADED/OFFLINE detection, instant fallback routing, and zero-config
# node rejoin/move delta sync.

fn sc(a: Str, b: Str) -> Str effect[Pure]
  return str_concat(a, b)
end

fn sc3(a: Str, b: Str, c: Str) -> Str effect[Pure]
  return str_concat(a, str_concat(b, c))
end

fn sc4(a: Str, b: Str, c: Str, d: Str) -> Str effect[Pure]
  return str_concat(sc(a, b), sc(c, d))
end

fn genesis_hash() -> Str effect[Pure]
  return "0000000000000000000000000000000000000000000000000000000000000000"
end

fn blake3_str(s: Str) -> Str effect[Pure]
  return blake3_bytes(utf8_bytes(s))
end

fn itoa_pos(n: Int) -> Str effect[Pure]
  if n == 0
    return "0"
  end
  let digits = "0123456789"
  let mut v = n
  let mut out = ""
  while v > 0
    let d = v - ((v / 10) * 10)
    out = sc(str_slice(digits, d, d + 1), out)
    v = v / 10
  end
  return out
end

fn itoa(n: Int) -> Str effect[Pure]
  if n < 0
    return sc("-", itoa_pos(0 - n))
  end
  return itoa_pos(n)
end

fn atoi(s: Str, fallback: Int) -> Int effect[Pure]
  let n = str_len(s)
  if n == 0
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
  let mut val = 0
  while i < n
    let b = str_byte(s, i)
    if b < 48 || b > 57
      return fallback
    end
    val = (val * 10) + (b - 48)
    i = i + 1
  end
  if neg
    return 0 - val
  end
  return val
end

fn is_ws(b: Int) -> Bool effect[Pure]
  return b == 32 || b == 9 || b == 10 || b == 13
end

fn is_digit(b: Int) -> Bool effect[Pure]
  return b >= 48 && b <= 57
end

fn is_lower_hex(b: Int) -> Bool effect[Pure]
  return (b >= 48 && b <= 57) || (b >= 97 && b <= 102)
end

fn is_alnum(b: Int) -> Bool effect[Pure]
  return (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122)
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
      out = sc(out, str_slice(lo, idx, idx + 1))
    else
      out = sc(out, str_slice(s, i, i + 1))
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

fn has_bad_delim(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b == 9 || b == 10 || b == 13 || b == 0
      return true
    end
    i = i + 1
  end
  return false
end

fn is_hex64(s: Str) -> Bool effect[Pure]
  if str_len(s) != 64
    return false
  end
  let mut i = 0
  while i < 64
    if !is_lower_hex(str_byte(s, i))
      return false
    end
    i = i + 1
  end
  return true
end

fn ct_eq_str(a: Str, b: Str) -> Bool effect[Pure]
  let na = str_len(a)
  let nb = str_len(b)
  if na != nb
    return false
  end
  let mut diff = 0
  let mut i = 0
  while i < na
    if str_byte(a, i) != str_byte(b, i)
      diff = diff + 1
    end
    i = i + 1
  end
  return diff == 0
end

fn hex_digit(v: Int) -> Str effect[Pure]
  let h = "0123456789abcdef"
  return str_slice(h, v, v + 1)
end

fn json_esc(s: Str) -> Str effect[Pure]
  let n = str_len(s)
  let mut out = ""
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if b == 92
      out = sc(out, "\\\\")
    else if b == 34
      out = sc(out, "\\\"")
    else if b == 10
      out = sc(out, "\\n")
    else if b == 13
      out = sc(out, "\\r")
    else if b == 9
      out = sc(out, "\\t")
    else if b < 32
      let hi = b / 16
      let lo = b - (hi * 16)
      out = sc(out, sc3("\\u00", hex_digit(hi), hex_digit(lo)))
    else
      out = sc(out, str_slice(s, i, i + 1))
    end
    i = i + 1
  end
  return out
end

fn json_q(s: Str) -> Str effect[Pure]
  return sc3("\"", json_esc(s), "\"")
end

fn bool_json(v: Bool) -> Str effect[Pure]
  if v
    return "true"
  end
  return "false"
end

fn err_json(cmd: Str, code: Str, reason: Str) -> Str effect[Pure]
  return sc3(
    "{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":false,\"cmd\":",
    json_q(cmd),
    sc4(",\"code\":", json_q(code), ",\"reason\":", sc(json_q(reason), "}"))
  )
end

# ---- Security Guards: AUG_READONLY_GATE, Ancestor Symlinks, Hardlinks, Traversal ----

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

fn has_ancestor_symlink(path: Str) -> Bool effect[Io]
  # MUTANT_ANCHOR_M2_ANCESTOR_SYMLINK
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

fn guard_regular_file(path: Str) -> Int effect[Io]
  if str_len(path) == 0 || str_byte(path, 0) != 47 || has_sub(path, "..") || has_sub(path, "//") || has_bad_delim(path)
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
  if str_len(path) == 0 || str_byte(path, 0) != 47 || has_sub(path, "..") || has_sub(path, "//") || has_bad_delim(path)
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

# ---- Address & Capability Validation ----

fn ipv4_octet(s: Str, want_idx: Int) -> Int effect[Pure]
  let n = str_len(s)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_dot = !at_end && str_byte(s, i) == 46
    if at_end || is_dot
      if cur == want_idx
        let seg = str_slice(s, start, i)
        if str_len(seg) == 0 || str_len(seg) > 3
          return -1
        end
        if str_len(seg) > 1 && str_byte(seg, 0) == 48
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

fn is_vpqn_or_loopback_ip(ip: Str, allow_loopback: Bool) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M3_VPQN_ALLOWLIST
  if count_dots(ip) != 3
    return false
  end
  let a = ipv4_octet(ip, 0)
  let b = ipv4_octet(ip, 1)
  let c = ipv4_octet(ip, 2)
  let d = ipv4_octet(ip, 3)
  if a < 0 || b < 0 || c < 0 || d < 0
    return false
  end
  # RFC 6598 overlay CGNAT (/10) -> first octet 100, second octet 64..127
  if a == 100 && b >= 64 && b <= 127
    return true
  end
  if allow_loopback && a == 127 && b == 0 && c == 0 && d == 1
    return true
  end
  return false
end

fn is_valid_port(port: Int) -> Bool effect[Pure]
  # Reject out-of-range and dead legacy listener port 18450
  # MUTANT_ANCHOR_M4_DEAD_PORT_18450
  if port < 1 || port > 65535
    return false
  end
  if port == 18450
    return false
  end
  return true
end

fn is_valid_node_id(s: Str) -> Bool effect[Pure]
  let n = str_len(s)
  if n < 2 || n > 64 || has_bad_delim(s) || has_sub(s, "..")
    return false
  end
  let mut i = 0
  while i < n
    let b = str_byte(s, i)
    if !(is_alnum(b) || b == 45 || b == 95 || b == 46)
      return false
    end
    i = i + 1
  end
  return true
end

fn is_allowed_cap(cap_lc: Str) -> Bool effect[Pure]
  return str_eq(cap_lc, "e4b") || str_eq(cap_lc, "26b") || str_eq(cap_lc, "120b") || str_eq(cap_lc, "memory") || str_eq(cap_lc, "mobile") || str_eq(cap_lc, "workstation") || str_eq(cap_lc, "tablet") || str_eq(cap_lc, "win64") || str_eq(cap_lc, "hub") || str_eq(cap_lc, "bridge") || str_eq(cap_lc, "gameserver") || str_eq(cap_lc, "client") || str_eq(cap_lc, "smoke")
end

fn caps_csv_valid(csv_raw: Str) -> Bool effect[Pure]
  let csv = to_lower(trim_ws(csv_raw))
  if str_len(csv) == 0 || has_bad_delim(csv)
    return false
  end
  let n = str_len(csv)
  let mut start = 0
  let mut i = 0
  let mut count = 0
  while i <= n
    let at_end = i == n
    let is_comma = !at_end && str_byte(csv, i) == 44
    if at_end || is_comma
      let item = trim_ws(str_slice(csv, start, i))
      if !is_allowed_cap(item)
        return false
      end
      count = count + 1
      start = i + 1
    end
    i = i + 1
  end
  return count > 0
end

fn caps_has(caps_csv: Str, want_lc: Str) -> Bool effect[Pure]
  let csv = to_lower(caps_csv)
  let n = str_len(csv)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_comma = !at_end && str_byte(csv, i) == 44
    if at_end || is_comma
      let item = trim_ws(str_slice(csv, start, i))
      if str_eq(item, want_lc)
        return true
      end
      start = i + 1
    end
    i = i + 1
  end
  return false
end

fn heartbeat_expected_sig(node_id: Str, ip: Str, port: Int, caps: Str, role: Str, now_ms: Int, seq: Int) -> Str effect[Pure]
  let body = sc4(
    sc4("aug-mesh-hb/1|", node_id, "|", ip),
    sc4("|", itoa(port), "|", to_lower(caps)),
    sc4("|", to_lower(role), "|", itoa(now_ms)),
    sc("|", itoa(seq))
  )
  let digest = blake3_str(body)
  return blake3_str(sc3(node_id, "|", digest))
end

fn verify_hb_sig(node_id: Str, ip: Str, port: Int, caps: Str, role: Str, now_ms: Int, seq: Int, sig_hex: Str) -> Bool effect[Pure]
  # MUTANT_ANCHOR_M5_HB_SIG
  let norm = to_lower(trim_ws(sig_hex))
  if !is_hex64(norm)
    return false
  end
  let expected = heartbeat_expected_sig(node_id, ip, port, caps, role, now_ms, seq)
  return ct_eq_str(norm, expected)
end

# ---- TSV Registry Schema (9 tab-separated fields) ----
# 0: node_id
# 1: ip
# 2: port
# 3: caps_csv (lowercase)
# 4: role (lowercase)
# 5: status (ONLINE | DEGRADED | OFFLINE)
# 6: last_seen_ms
# 7: state_seq
# 8: rejoin_count

fn split_tab(line: Str, want_idx: Int) -> Str effect[Pure]
  let n = str_len(line)
  let mut cur = 0
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_tab = !at_end && str_byte(line, i) == 9
    if at_end || is_tab
      if cur == want_idx
        return str_slice(line, start, i)
      end
      cur = cur + 1
      start = i + 1
    end
    i = i + 1
  end
  return ""
end

fn count_tab_fields(line: Str) -> Int effect[Pure]
  if str_len(line) == 0
    return 0
  end
  let n = str_len(line)
  let mut c = 1
  let mut i = 0
  while i < n
    if str_byte(line, i) == 9
      c = c + 1
    end
    i = i + 1
  end
  return c
end

fn format_row(node_id: Str, ip: Str, port: Int, caps: Str, role: Str, status: Str, last_ms: Int, seq: Int, rejoins: Int) -> Str effect[Pure]
  return sc4(
    sc4(node_id, "\t", ip, "\t"),
    sc4(itoa(port), "\t", to_lower(caps), "\t"),
    sc4(to_lower(role), "\t", status, "\t"),
    sc4(itoa(last_ms), "\t", itoa(seq), sc("\t", itoa(rejoins)))
  )
end

fn compute_merkle_root(tsv: Str) -> Str effect[Pure]
  let mut h = genesis_hash()
  let n = str_len(tsv)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(tsv, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(tsv, start, i))
      if str_len(line) > 0 && count_tab_fields(line) == 9
        let leaf = blake3_str(sc("aug-mesh-row/1:", line))
        h = blake3_str(sc3(h, "|", leaf))
      end
      start = i + 1
    end
    i = i + 1
  end
  return h
end

fn tcp_probe_alive(ip: Str, port: Int, tmo_ms: Int) -> Bool effect[Io]
  let h = net_tcp_connect(ip, port, tmo_ms)
  if h < 0
    return false
  end
  let _cl = net_close(h)
  return true
end

fn read_registry_or_empty(path: Str) -> Str effect[Io]
  let st = fs_stat_nofollow(path)
  if len(st) >= 7 && st[0] == 1
    return str_from_bytes(fs_read_bytes(path))
  end
  return ""
end

fn allow_loopback_env() -> Bool effect[Io]
  let v = to_lower(trim_ws(env_get("AUG_MESH_ALLOW_LOOPBACK")))
  return str_eq(v, "1") || str_eq(v, "true") || str_eq(v, "yes")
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

fn flag_val(name: Str) -> Str effect[Io]
  let argc = cli_argc()
  let mut i = 2
  while i + 1 < argc
    if str_eq(cli_arg(i), name)
      return cli_arg(i + 1)
    end
    i = i + 1
  end
  return ""
end

fn build_view_json(tsv: Str, now_ms: Int, offline_ms: Int) -> Str effect[Pure]
  let merkle = compute_merkle_root(tsv)
  let mut arr = "["
  let mut online_cnt = 0
  let mut degraded_cnt = 0
  let mut offline_cnt = 0
  let mut total_cnt = 0
  let n = str_len(tsv)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(tsv, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(tsv, start, i))
      if str_len(line) > 0 && count_tab_fields(line) == 9
        let nid = split_tab(line, 0)
        let ip = split_tab(line, 1)
        let port = atoi(split_tab(line, 2), 0)
        let caps = split_tab(line, 3)
        let role = split_tab(line, 4)
        let st = split_tab(line, 5)
        let lms = atoi(split_tab(line, 6), 0)
        let seq = atoi(split_tab(line, 7), 0)
        let rej = atoi(split_tab(line, 8), 0)
        if total_cnt > 0
          arr = sc(arr, ",")
        end
        let mut pub_state = st
        if str_eq(st, "ONLINE")
          online_cnt = online_cnt + 1
        else if str_eq(st, "DEGRADED")
          degraded_cnt = degraded_cnt + 1
        else
          offline_cnt = offline_cnt + 1
          pub_state = "STANDBY_OFFLINE"
        end
        let entry = sc4(
          sc4("{\"node_id\":", json_q(nid), ",\"addr\":", json_q(sc3(ip, ":", itoa(port)))),
          sc4(",\"caps\":", json_q(caps), ",\"role\":", json_q(role)),
          sc4(",\"status\":", json_q(pub_state), ",\"last_seen_ms\":", itoa(lms)),
          sc4(",\"state_seq\":", itoa(seq), ",\"rejoin_count\":", sc(itoa(rej), "}"))
        )
        arr = sc(arr, entry)
        total_cnt = total_cnt + 1
      end
      start = i + 1
    end
    i = i + 1
  end
  arr = sc(arr, "]")
  let mesh_ok = online_cnt > 0
  return sc4(
    sc4("{\"schema\":\"augur.mesh-peers-view/1\",\"ok\":", bool_json(mesh_ok), ",\"now_ms\":", itoa(now_ms)),
    sc4(",\"offline_threshold_ms\":", itoa(offline_ms), ",\"total_peers\":", itoa(total_cnt)),
    sc4(",\"online_peers\":", itoa(online_cnt), ",\"degraded_peers\":", sc4(itoa(degraded_cnt), ",\"standby_offline_peers\":", itoa(offline_cnt), "")),
    sc4(",\"merkle_root\":", json_q(merkle), ",\"peers\":", sc(arr, "}"))
  )
end

# ---- Subcommands ----

fn cmd_audit_self(opt_path: Str) -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("audit-self", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if str_len(opt_path) > 0
    let g = guard_regular_file(opt_path)
    if g != 0
      print_line(err_json("audit-self", "ERR_UNSAFE_PATH", "symlink_hardlink_or_traversal"))
      return 65
    end
  end
  print_line("{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":true,\"cmd\":\"audit-self\",\"version\":\"1.0.0\",\"vpqn_cidr\":\"rfc6598-cgnat-10\",\"hash\":\"blake3\",\"zero_extern\":true}")
  return 0
end

fn cmd_register() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("register", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if cli_argc() < 11
    print_line(err_json("register", "ERR_USAGE", "register <reg.tsv> <node_id> <ip> <port> <caps_csv> <role> <now_ms> <state_seq> <sig_hex>"))
    return 64
  end
  let reg_path = cli_arg(2)
  let node_id = trim_ws(cli_arg(3))
  let ip = trim_ws(cli_arg(4))
  let port = atoi(cli_arg(5), -1)
  let caps = to_lower(trim_ws(cli_arg(6)))
  let role = to_lower(trim_ws(cli_arg(7)))
  let now_ms = atoi(cli_arg(8), -1)
  let seq = atoi(cli_arg(9), -1)
  let sig = cli_arg(10)

  if guard_write_target(reg_path) != 0
    print_line(err_json("register", "ERR_UNSAFE_PATH", "unsafe_registry_path"))
    return 65
  end
  if !is_valid_node_id(node_id) || !is_valid_node_id(role) || now_ms < 0 || seq < 0 || !caps_csv_valid(caps)
    print_line(err_json("register", "ERR_INVALID_ARGS", "invalid_node_role_caps_or_ts"))
    return 64
  end
  if !is_vpqn_or_loopback_ip(ip, allow_loopback_env())
    print_line(err_json("register", "ERR_NON_VPQN_ADDR", ip))
    return 66
  end
  if !is_valid_port(port)
    print_line(err_json("register", "ERR_DEAD_OR_INVALID_PORT", itoa(port)))
    return 66
  end
  if !verify_hb_sig(node_id, ip, port, caps, role, now_ms, seq, sig)
    print_line(err_json("register", "ERR_BAD_HEARTBEAT_SIG", "blake3_heartbeat_signature_mismatch"))
    return 66
  end

  let prev = read_registry_or_empty(reg_path)
  let mut out_tsv = ""
  let mut found = false
  let mut moved = false
  let mut old_seq = seq
  let mut rejoins = 0
  let n = str_len(prev)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(prev, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(prev, start, i))
      if str_len(line) > 0 && count_tab_fields(line) == 9
        let cur_id = split_tab(line, 0)
        if str_eq(cur_id, node_id)
          found = true
          let old_ip = split_tab(line, 1)
          let old_port = atoi(split_tab(line, 2), 0)
          old_seq = atoi(split_tab(line, 7), 0)
          rejoins = atoi(split_tab(line, 8), 0) + 1
          # MUTANT_ANCHOR_M6_MOVE_DETECT
          if !str_eq(old_ip, ip) || old_port != port
            moved = true
          end
          let row = format_row(node_id, ip, port, caps, role, "ONLINE", now_ms, seq, rejoins)
          out_tsv = sc3(out_tsv, row, "\n")
        else
          out_tsv = sc3(out_tsv, line, "\n")
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  if !found
    let row = format_row(node_id, ip, port, caps, role, "ONLINE", now_ms, seq, 0)
    out_tsv = sc3(out_tsv, row, "\n")
  end
  if !fs_write_atomic(reg_path, utf8_bytes(out_tsv))
    print_line(err_json("register", "ERR_WRITE_FAILED", "atomic_write_failed"))
    return 65
  end
  let merkle = compute_merkle_root(out_tsv)
  let sync_needed = moved || (found && seq > old_seq)
  let res = sc4(
    sc4("{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":true,\"cmd\":\"register\",\"node_id\":", json_q(node_id), ",\"addr\":", json_q(sc3(ip, ":", itoa(port)))),
    sc4(",\"status\":\"ONLINE\",\"rejoined\":", bool_json(found), ",\"moved\":", bool_json(moved)),
    sc4(",\"sync_needed\":", bool_json(sync_needed), ",\"rejoin_count\":", itoa(rejoins)),
    sc4(",\"merkle_root\":", json_q(merkle), ",\"sync_delta_from_seq\":", sc(itoa(old_seq), "}"))
  )
  print_line(res)
  return 0
end

fn cmd_sweep() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("sweep", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if cli_argc() < 6
    print_line(err_json("sweep", "ERR_USAGE", "sweep <reg.tsv> <now_ms> <degrade_ms> <offline_ms> [--probe] [--tmo-ms <ms>] [--out-view <path>]"))
    return 64
  end
  let reg_path = cli_arg(2)
  let now_ms = atoi(cli_arg(3), -1)
  let deg_ms = atoi(cli_arg(4), 2000)
  let off_ms = atoi(cli_arg(5), 5000)
  let do_probe = has_flag("--probe")
  let tmo_raw = atoi(flag_val("--tmo-ms"), 400)
  let mut tmo_ms = tmo_raw
  if tmo_ms < 50 || tmo_ms > 2000
    tmo_ms = 400
  end
  let out_view = flag_val("--out-view")

  if guard_regular_file(reg_path) != 0
    print_line(err_json("sweep", "ERR_UNSAFE_PATH", "unsafe_or_missing_registry"))
    return 65
  end
  if str_len(out_view) > 0 && guard_write_target(out_view) != 0
    print_line(err_json("sweep", "ERR_UNSAFE_PATH", "unsafe_out_view_path"))
    return 65
  end
  if now_ms < 0 || deg_ms < 0 || off_ms < deg_ms
    print_line(err_json("sweep", "ERR_INVALID_ARGS", "invalid_sweep_thresholds"))
    return 64
  end

  let prev = read_registry_or_empty(reg_path)
  let mut out_tsv = ""
  let mut online_cnt = 0
  let mut degraded_cnt = 0
  let mut offline_cnt = 0
  let n = str_len(prev)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(prev, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(prev, start, i))
      if str_len(line) > 0 && count_tab_fields(line) == 9
        let nid = split_tab(line, 0)
        let ip = split_tab(line, 1)
        let port = atoi(split_tab(line, 2), 0)
        let caps = split_tab(line, 3)
        let role = split_tab(line, 4)
        let old_st = split_tab(line, 5)
        let mut lms = atoi(split_tab(line, 6), 0)
        let seq = atoi(split_tab(line, 7), 0)
        let rej = atoi(split_tab(line, 8), 0)
        let mut next_st = old_st

        if do_probe
          if tcp_probe_alive(ip, port, tmo_ms)
            next_st = "ONLINE"
            lms = now_ms
          else
            let age_p = now_ms - lms
            # MUTANT_ANCHOR_M7_OFFLINE_DETECT
            if age_p >= off_ms || str_eq(old_st, "DEGRADED") || str_eq(old_st, "OFFLINE")
              next_st = "OFFLINE"
            else
              next_st = "DEGRADED"
            end
          end
        else
          let age = now_ms - lms
          # MUTANT_ANCHOR_M8_AGE_SWEEP
          if age >= off_ms
            next_st = "OFFLINE"
          else if age >= deg_ms
            next_st = "DEGRADED"
          else
            next_st = "ONLINE"
          end
        end

        if str_eq(next_st, "ONLINE")
          online_cnt = online_cnt + 1
        else if str_eq(next_st, "DEGRADED")
          degraded_cnt = degraded_cnt + 1
        else
          offline_cnt = offline_cnt + 1
        end
        out_tsv = sc3(out_tsv, format_row(nid, ip, port, caps, role, next_st, lms, seq, rej), "\n")
      end
      start = i + 1
    end
    i = i + 1
  end

  if !fs_write_atomic(reg_path, utf8_bytes(out_tsv))
    print_line(err_json("sweep", "ERR_WRITE_FAILED", "atomic_registry_write_failed"))
    return 65
  end
  let view = build_view_json(out_tsv, now_ms, off_ms)
  if str_len(out_view) > 0
    if !fs_write_atomic(out_view, utf8_bytes(sc(view, "\n")))
      print_line(err_json("sweep", "ERR_WRITE_FAILED", "atomic_view_write_failed"))
      return 65
    end
  end
  let merkle = compute_merkle_root(out_tsv)
  print_line(sc4(
    sc4("{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":true,\"cmd\":\"sweep\",\"online\":", itoa(online_cnt), ",\"degraded\":", itoa(degraded_cnt)),
    sc4(",\"offline\":", itoa(offline_cnt), ",\"probed\":", bool_json(do_probe)),
    sc3(",\"merkle_root\":", json_q(merkle), "}"),
    ""
  ))
  return 0
end

fn cmd_route() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("route", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if cli_argc() < 6
    print_line(err_json("route", "ERR_USAGE", "route <reg.tsv> <required_cap> <now_ms> <offline_ms> [--probe] [--tmo-ms <ms>]"))
    return 64
  end
  let reg_path = cli_arg(2)
  let want_cap = to_lower(trim_ws(cli_arg(3)))
  let now_ms = atoi(cli_arg(4), -1)
  let off_ms = atoi(cli_arg(5), 5000)
  let do_probe = has_flag("--probe")
  let tmo_raw = atoi(flag_val("--tmo-ms"), 400)
  let mut tmo_ms = tmo_raw
  if tmo_ms < 50 || tmo_ms > 2000
    tmo_ms = 400
  end

  if guard_regular_file(reg_path) != 0
    print_line(err_json("route", "ERR_UNSAFE_PATH", "unsafe_or_missing_registry"))
    return 65
  end
  if !is_allowed_cap(want_cap)
    print_line(err_json("route", "ERR_INVALID_CAP", want_cap))
    return 64
  end

  let tsv = read_registry_or_empty(reg_path)
  let mut best_id = ""
  let mut best_addr = ""
  let mut best_seq = -1
  let mut skipped_offline = 0
  let n = str_len(tsv)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(tsv, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(tsv, start, i))
      if str_len(line) > 0 && count_tab_fields(line) == 9
        let nid = split_tab(line, 0)
        let ip = split_tab(line, 1)
        let port = atoi(split_tab(line, 2), 0)
        let caps = split_tab(line, 3)
        let st = split_tab(line, 5)
        let lms = atoi(split_tab(line, 6), 0)
        let seq = atoi(split_tab(line, 7), 0)
        if caps_has(caps, want_cap)
          let mut usable = str_eq(st, "ONLINE") && (now_ms - lms) < off_ms
          if usable && do_probe
            usable = tcp_probe_alive(ip, port, tmo_ms)
          end
          # MUTANT_ANCHOR_M9_ROUTE_SKIP_OFFLINE
          if usable
            if seq > best_seq
              best_seq = seq
              best_id = nid
              best_addr = sc3(ip, ":", itoa(port))
            end
          else
            skipped_offline = skipped_offline + 1
          end
        end
      end
      start = i + 1
    end
    i = i + 1
  end

  if str_len(best_id) == 0
    print_line(sc4(
      "{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":false,\"cmd\":\"route\",\"code\":\"ALL_PEERS_STANDBY\",\"cap\":",
      json_q(want_cap),
      ",\"skipped_offline\":",
      sc(itoa(skipped_offline), "}")
    ))
    return 68
  end
  print_line(sc4(
    sc4("{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":true,\"cmd\":\"route\",\"cap\":", json_q(want_cap), ",\"node_id\":", json_q(best_id)),
    sc4(",\"addr\":", json_q(best_addr), ",\"state_seq\":", itoa(best_seq)),
    sc3(",\"skipped_offline\":", itoa(skipped_offline), ",\"fallback_used\":"),
    sc(bool_json(skipped_offline > 0), "}")
  ))
  return 0
end

fn cmd_sync_delta() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("sync-delta", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if cli_argc() < 5
    print_line(err_json("sync-delta", "ERR_USAGE", "sync-delta <reg.tsv> <node_id> <from_seq>"))
    return 64
  end
  let reg_path = cli_arg(2)
  let node_id = trim_ws(cli_arg(3))
  let from_seq = atoi(cli_arg(4), -1)
  if guard_regular_file(reg_path) != 0
    print_line(err_json("sync-delta", "ERR_UNSAFE_PATH", "unsafe_or_missing_registry"))
    return 65
  end
  if !is_valid_node_id(node_id) || from_seq < 0
    print_line(err_json("sync-delta", "ERR_INVALID_ARGS", "invalid_node_or_seq"))
    return 64
  end
  let tsv = read_registry_or_empty(reg_path)
  let merkle = compute_merkle_root(tsv)
  let mut max_seq = 0
  let n = str_len(tsv)
  let mut start = 0
  let mut i = 0
  while i <= n
    let at_end = i == n
    let is_nl = !at_end && str_byte(tsv, i) == 10
    if at_end || is_nl
      let line = trim_ws(str_slice(tsv, start, i))
      if str_len(line) > 0 && count_tab_fields(line) == 9
        let seq = atoi(split_tab(line, 7), 0)
        if seq > max_seq
          max_seq = seq
        end
      end
      start = i + 1
    end
    i = i + 1
  end
  let mut behind = max_seq - from_seq
  if behind < 0
    behind = 0
  end
  let delta_h = blake3_str(sc4(node_id, "|", itoa(from_seq), sc3("|", itoa(max_seq), sc("|", merkle))))
  print_line(sc4(
    sc4("{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":true,\"cmd\":\"sync-delta\",\"node_id\":", json_q(node_id), ",\"from_seq\":", itoa(from_seq)),
    sc4(",\"target_seq\":", itoa(max_seq), ",\"entries_behind\":", itoa(behind)),
    sc3(",\"merkle_root\":", json_q(merkle), ",\"sync_delta_blake3\":"),
    sc(json_q(delta_h), "}")
  ))
  return 0
end

fn cmd_emit_view() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("emit-view", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if cli_argc() < 5
    print_line(err_json("emit-view", "ERR_USAGE", "emit-view <reg.tsv> <now_ms> <offline_ms> [--out-view <path>]"))
    return 64
  end
  let reg_path = cli_arg(2)
  let now_ms = atoi(cli_arg(3), -1)
  let off_ms = atoi(cli_arg(4), 5000)
  let out_view = flag_val("--out-view")
  if guard_regular_file(reg_path) != 0
    print_line(err_json("emit-view", "ERR_UNSAFE_PATH", "unsafe_or_missing_registry"))
    return 65
  end
  if str_len(out_view) > 0 && guard_write_target(out_view) != 0
    print_line(err_json("emit-view", "ERR_UNSAFE_PATH", "unsafe_out_view_path"))
    return 65
  end
  let tsv = read_registry_or_empty(reg_path)
  let view = build_view_json(tsv, now_ms, off_ms)
  if str_len(out_view) > 0
    if !fs_write_atomic(out_view, utf8_bytes(sc(view, "\n")))
      print_line(err_json("emit-view", "ERR_WRITE_FAILED", "atomic_view_write_failed"))
      return 65
    end
  end
  print_line(view)
  return 0
end

fn cmd_sign_hb() -> Int effect[Io]
  if !ro_gate_allowed()
    print_line(err_json("sign-hb", "ERR_READONLY_GATE", "readonly_gate_active"))
    return 64
  end
  if cli_argc() < 9
    print_line(err_json("sign-hb", "ERR_USAGE", "sign-hb <node_id> <ip> <port> <caps_csv> <role> <now_ms> <state_seq>"))
    return 64
  end
  let nid = trim_ws(cli_arg(2))
  let ip = trim_ws(cli_arg(3))
  let port = atoi(cli_arg(4), -1)
  let caps = to_lower(trim_ws(cli_arg(5)))
  let role = to_lower(trim_ws(cli_arg(6)))
  let now_ms = atoi(cli_arg(7), -1)
  let seq = atoi(cli_arg(8), -1)
  let sig = heartbeat_expected_sig(nid, ip, port, caps, role, now_ms, seq)
  print_line(sc4("{\"schema\":\"augur-dynamic-mesh/1\",\"ok\":true,\"cmd\":\"sign-hb\",\"node_id\":", json_q(nid), ",\"sig_blake3\":", sc(json_q(sig), "}")))
  return 0
end

fn main() -> Int effect[Io]
  let argc = cli_argc()
  if argc < 2
    print_line(err_json("cli", "ERR_USAGE", "expected audit-self | sign-hb | register | sweep | route | sync-delta | emit-view"))
    let _ = os_exit(64)
    return 64
  end
  let cmd = cli_arg(1)
  if str_eq(cmd, "audit-self")
    let mut opt = ""
    if argc >= 3
      opt = cli_arg(2)
    end
    let rc = cmd_audit_self(opt)
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "sign-hb")
    let rc = cmd_sign_hb()
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "register")
    let rc = cmd_register()
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "sweep")
    let rc = cmd_sweep()
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "route")
    let rc = cmd_route()
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "sync-delta")
    let rc = cmd_sync_delta()
    let _ = os_exit(rc)
    return rc
  end
  if str_eq(cmd, "emit-view")
    let rc = cmd_emit_view()
    let _ = os_exit(rc)
    return rc
  end
  print_line(err_json("cli", "ERR_UNKNOWN_CMD", cmd))
  let _ = os_exit(64)
  return 64
end
