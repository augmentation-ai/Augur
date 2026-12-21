#!/usr/bin/env python3
"""Unified Augur Speed, Neuron Index & Multi-Turn Steer Benchmark Runner.

Measures offline or against a private/mesh Augur inference + daemon stack:
  1. TTFT (time to first non-empty streamed token/delta)
  2. Throughput (completion tokens / wall-clock second)
  3. SSE chunk timing (per-chunk inter-arrival latency quantiles & chunk rate)
  4. Neuron Index hit-rate (shortlist_hits / (shortlist_hits + shortlist_fallbacks),
     sparse_ffn_rows_skipped, early_exit_tokens, planner_prefetch_hints deltas)
  5. Multi-turn steer latency (JSON-RPC turn/steer ack latency & turn/checkpoint
     absorbed latency over Unix domain socket or stdio worker)

Strictly refuses external/public endpoints unless explicitly allowlisted, refuses
credentialed URLs, refuses symlinks, and enforces AUG_READONLY_GATE on --out writes.
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
from typing import Any

MAX_HTTP_BYTES = 2 * 1024 * 1024
MAX_LINE_BYTES = 1024 * 1024
READONLY_TRUE = frozenset({"1", "true", "yes", "on"})
HEALTH_COUNTERS = (
    "shortlist_hits",
    "shortlist_fallbacks",
    "sparse_ffn_rows_skipped",
    "early_exit_tokens",
    "planner_prefetch_hints",
)
DEFAULT_PROMPTS = (
    "Summarize why deterministic local memory indexes keep tail latency predictable.",
    "Explain how sparse expert routing reduces active compute per token.",
    "Describe bounded verification checks before activating candidate runtime changes.",
)


class BenchError(ValueError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise BenchError(msg)


def _strict_json_loads(raw: bytes | str) -> Any:
    def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def _bad_const(val: str) -> Any:
        raise BenchError(f"non-finite JSON constant: {val}")

    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_bad_const)


def _check_non_negative_int(val: Any, name: str) -> int:
    _require(type(val) is int and 0 <= val < (1 << 64), f"invalid counter {name}")
    return val


def parse_endpoint(raw: str, allow_hosts: set[str] | None = None) -> tuple[str, int]:
    """Validate http://host:port endpoint against loopback/RFC1918/CGNAT or explicit allowlist."""
    _require(not any(ord(c) < 32 or ord(c) == 127 for c in raw), "control char in endpoint")
    _require("@" not in raw and "?" not in raw and "#" not in raw, "userinfo/query/fragment disallowed")
    m = re.fullmatch(r"http://(\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+):([1-9][0-9]{0,4})/?", raw)
    _require(m is not None, f"invalid http endpoint: {raw}")
    host_raw = m.group(1)
    host = host_raw.strip("[]")
    port = int(m.group(2))
    _require(1 <= port <= 65535, "port out of range")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        _require(
            allow_hosts is not None and host.lower() in allow_hosts,
            f"DNS hostname requires explicit --allow-host: {host}",
        )
        return host, port
    if ip == ipaddress.ip_address("::1"):
        return host, port
    if isinstance(ip, ipaddress.IPv4Address):
        v = int(ip)
        is_allowed_v4 = (
            (v & 0xFF000000) == 0x7F000000
            or (v & 0xFF000000) == 0x0A000000
            or (v & 0xFFF00000) == 0xAC100000
            or (v & 0xFFFF0000) == 0xC0A80000
            or (v & 0xFFC00000) == 0x64400000
        )
        _require(
            is_allowed_v4 and ip.packed[-1] not in (0, 255),
            f"non-private IPv4 endpoint refused: {host}",
        )
        return host, port
    raise BenchError(f"unsupported IPv6 endpoint: {host}")


def _validate_safe_socket_path(raw: str) -> Path:
    _require(bool(raw) and not any(ord(c) < 32 or ord(c) == 127 for c in raw), "unsafe socket path")
    p = Path(raw)
    _require(p.is_absolute(), "steer socket path must be absolute")
    cur = Path("/")
    for part in p.parts[1:]:
        cur = cur / part
        _require(not cur.is_symlink(), f"symlink in socket path refused: {cur}")
    _require(p.exists() and p.is_socket(), f"not a Unix socket: {p}")
    return p


def _quantiles(seq: list[float]) -> dict[str, float] | None:
    if not seq:
        return None
    ordered = sorted(seq)
    p95_idx = max(0, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 6),
        "median": round(statistics.median(ordered), 6),
        "mean": round(statistics.fmean(ordered), 6),
        "p95": round(ordered[p95_idx], 6),
        "max": round(ordered[-1], 6),
    }


def _read_sse_events(resp: http.client.HTTPResponse, chunk_timeout: float) -> list[tuple[int, dict[str, Any]]]:
    """Read SSE frames until [DONE], capturing monotonic arrival timestamps (ns)."""
    events: list[tuple[int, dict[str, Any]]] = []
    remaining = MAX_HTTP_BYTES
    parts: list[bytes] = []
    sock = resp.fp.raw._sock if hasattr(resp.fp, "raw") and hasattr(resp.fp.raw, "_sock") else None
    if sock is not None:
        sock.settimeout(chunk_timeout)
    while remaining > 0:
        line = resp.readline(min(remaining, 65537))
        _require(bool(line) and len(line) <= 65536, "truncated or oversized SSE line")
        remaining -= len(line)
        s = line.rstrip(b"\r\n")
        if s.startswith(b"data:"):
            parts.append(s[5:].removeprefix(b" "))
        elif not s and parts:
            payload = b"\n".join(parts)
            parts.clear()
            if payload == b"[DONE]":
                return events
            ts_ns = time.perf_counter_ns()
            obj = _strict_json_loads(payload)
            _require(isinstance(obj, dict) and "error" not in obj, "SSE error payload")
            events.append((ts_ns, obj))
    raise BenchError("SSE stream missing [DONE] or exceeded byte cap")


def fetch_health(addr: tuple[str, int], timeout: float) -> dict[str, Any]:
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=timeout)
    try:
        conn.request("GET", "/health", headers={"Connection": "close"})
        with conn.getresponse() as resp:
            _require(resp.status == 200, f"/health returned HTTP {resp.status}")
            raw = resp.read(MAX_HTTP_BYTES + 1)
            _require(len(raw) <= MAX_HTTP_BYTES, "/health exceeded size cap")
            obj = _strict_json_loads(raw)
            _require(isinstance(obj, dict) and "error" not in obj, "invalid /health JSON")
            _require("ok" in obj or "status" in obj, "/health missing ok/status")
            _require(
                obj.get("ok", True) is True and obj.get("status", "ok") in ("ok", "healthy", "ready"),
                "/health unhealthy",
            )
            snap: dict[str, Any] = {
                "neuron_index_loaded": obj.get("neuron_index_loaded")
                if isinstance(obj.get("neuron_index_loaded"), bool)
                else None
            }
            for k in HEALTH_COUNTERS:
                snap[k] = _check_non_negative_int(obj[k], k) if k in obj and obj[k] is not None else None
            return snap
    finally:
        conn.close()


def _nonstream_usage(addr: tuple[str, int], model: str, prompt: str, max_tokens: int, timeout: float) -> tuple[int, int]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=timeout)
    t0 = time.perf_counter_ns()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Connection": "close", "Content-Type": "application/json"},
        )
        with conn.getresponse() as resp:
            _require(resp.status == 200, f"non-stream POST returned {resp.status}")
            raw = resp.read(MAX_HTTP_BYTES + 1)
            elapsed = time.perf_counter_ns() - t0
            _require(len(raw) <= MAX_HTTP_BYTES, "non-stream payload oversized")
            obj = _strict_json_loads(raw)
            usage = obj.get("usage")
            _require(isinstance(usage, dict) and "completion_tokens" in usage, "missing usage.completion_tokens")
            toks = _check_non_negative_int(usage["completion_tokens"], "completion_tokens")
            _require(0 < toks <= max_tokens, "completion_tokens out of range")
            return toks, elapsed
    finally:
        conn.close()


def run_sse_sample(
    addr: tuple[str, int],
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    chunk_timeout: float,
    allow_usage_fallback: bool,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=timeout)
    t0 = time.perf_counter_ns()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Connection": "close", "Content-Type": "application/json"},
        )
        with conn.getresponse() as resp:
            _require(resp.status == 200, f"SSE POST returned {resp.status}")
            _require(resp.headers.get_content_type() == "text/event-stream", "expected text/event-stream")
            frames = _read_sse_events(resp, chunk_timeout)
            total_ns = time.perf_counter_ns() - t0
    finally:
        conn.close()

    chunk_ts: list[int] = []
    parts: list[str] = []
    token_ids: list[int] = []
    tokens: int | None = None
    for ts_ns, ev in frames:
        usage = ev.get("usage")
        if isinstance(usage, dict) and "completion_tokens" in usage and usage["completion_tokens"] is not None:
            tokens = _check_non_negative_int(usage["completion_tokens"], "completion_tokens")
        choices = ev.get("choices") or []
        if not choices:
            continue
        _require(len(choices) == 1, "expected 1 choice per SSE delta")
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content is None or content == "":
            continue
        _require(isinstance(content, str), "delta.content must be str")
        chunk_ts.append(ts_ns)
        parts.append(content)
        if "token_id" in delta or "token_id" in choice:
            tid = delta.get("token_id", choice.get("token_id"))
            token_ids.append(_check_non_negative_int(tid, "token_id"))

    _require(len(chunk_ts) > 0, "no content chunks received in SSE stream")
    ttft_ns = chunk_ts[0] - t0
    _require(ttft_ns > 0, "non-positive ttft")
    inter_chunk_ms = [
        (chunk_ts[i] - chunk_ts[i - 1]) / 1e6 for i in range(1, len(chunk_ts))
    ]
    source = "stream_usage"
    if tokens is None and len(token_ids) == len(parts) and token_ids:
        tokens = len(token_ids)
        source = "stream_token_ids"
    if tokens is None:
        _require(allow_usage_fallback, "SSE stream omitted usage.completion_tokens and token_id")
        source = "unavailable"
    else:
        _require(0 < tokens <= max_tokens, "completion tokens out of expected range")

    tok_per_s = (tokens * 1e9 / total_ns) if tokens is not None else None
    chunks_per_s = len(chunk_ts) * 1e9 / total_ns
    return {
        "ttft_ms": ttft_ns / 1e6,
        "tok_per_s": tok_per_s,
        "completion_tokens": tokens,
        "token_count_source": source,
        "chunks_count": len(chunk_ts),
        "chunks_per_s": chunks_per_s,
        "inter_chunk_ms": inter_chunk_ms,
        "text": "".join(parts),
    }


def benchmark_http_arm(
    addr: tuple[str, int],
    *,
    model: str,
    prompts: list[str],
    max_tokens: int,
    timeout: float,
    chunk_timeout: float,
    allow_usage_fallback: bool,
) -> dict[str, Any]:
    before = fetch_health(addr, timeout)
    samples = [
        run_sse_sample(
            addr,
            model=model,
            prompt=p,
            max_tokens=max_tokens,
            timeout=timeout,
            chunk_timeout=chunk_timeout,
            allow_usage_fallback=allow_usage_fallback,
        )
        for p in prompts
    ]
    after = fetch_health(addr, timeout)

    # Isolate optional auxiliary non-stream usage probes after SSE health snapshot
    # so auxiliary requests never contaminate SSE timings or /health deltas.
    for prompt, sample in zip(prompts, samples):
        if sample["completion_tokens"] is None and allow_usage_fallback:
            aux_tokens, _aux_ns = _nonstream_usage(addr, model, prompt, max_tokens, timeout)
            sample["auxiliary_completion_tokens"] = aux_tokens

    deltas: dict[str, int | None] = {}
    for k in HEALTH_COUNTERS:
        b_val, a_val = before[k], after[k]
        if b_val is None or a_val is None:
            _require(b_val is None and a_val is None, f"health counter {k} appeared/disappeared")
            deltas[k] = None
        else:
            _require(a_val >= b_val, f"health counter {k} decreased")
            deltas[k] = a_val - b_val

    hits = deltas["shortlist_hits"]
    falls = deltas["shortlist_fallbacks"]
    hit_rate: float | None = None
    if hits is not None and falls is not None and (hits + falls) > 0:
        hit_rate = round(hits / float(hits + falls), 6)

    known_tokens = [s["completion_tokens"] for s in samples if s["completion_tokens"] is not None]
    all_have_tokens = len(known_tokens) == len(samples)
    total_tokens: int | None = sum(known_tokens) if all_have_tokens else None
    early_exit = deltas["early_exit_tokens"]
    early_exit_rate = (
        round(early_exit / float(total_tokens), 6)
        if (all_have_tokens and early_exit is not None and total_tokens and early_exit <= total_tokens)
        else None
    )

    tps_values = [s["tok_per_s"] for s in samples if s["tok_per_s"] is not None]
    all_inter_chunks = [v for s in samples for v in s["inter_chunk_ms"]]
    return {
        "samples": samples,
        "summary": {
            "requests": len(samples),
            "total_completion_tokens": total_tokens,
            "token_count_sources": sorted({s["token_count_source"] for s in samples}),
            "ttft_ms": _quantiles([s["ttft_ms"] for s in samples]),
            "tok_per_s": _quantiles(tps_values) if len(tps_values) == len(samples) else None,
            "sse_chunk_timing": {
                "chunks_total": sum(s["chunks_count"] for s in samples),
                "chunks_per_s": _quantiles([s["chunks_per_s"] for s in samples]),
                "inter_chunk_ms": _quantiles(all_inter_chunks),
            },
            "neuron_index": {
                "neuron_index_loaded": after["neuron_index_loaded"],
                "shortlist_hit_rate": hit_rate,
                "early_exit_rate": early_exit_rate,
                "health_before": before,
                "health_after": after,
                "health_delta": deltas,
            },
        },
    }


def _pop_json_line(buf: bytearray) -> dict[str, Any] | None:
    nl = buf.find(b"\n")
    if nl == -1:
        _require(len(buf) <= MAX_LINE_BYTES, "oversized JSON-RPC line")
        return None
    _require(nl <= MAX_LINE_BYTES, "oversized JSON-RPC line")
    raw = bytes(buf[:nl])
    del buf[: nl + 1]
    obj = _strict_json_loads(raw.rstrip(b"\r"))
    _require(isinstance(obj, dict), "JSON-RPC line must be object")
    return obj


def _check_buffer_line_bounds(buf: bytearray) -> None:
    start = 0
    while True:
        nl = buf.find(b"\n", start)
        if nl == -1:
            _require(len(buf) - start <= MAX_LINE_BYTES, "oversized JSON-RPC line")
            return
        _require(nl - start <= MAX_LINE_BYTES, "oversized JSON-RPC line")
        start = nl + 1


def _drain_ready_bytes_sock(sock: socket.socket, buf: bytearray) -> bool:
    while True:
        rlist, _, _ = select.select([sock], [], [], 0)
        if not rlist:
            return False
        try:
            chunk = sock.recv(4096, socket.MSG_DONTWAIT)
        except BlockingIOError:
            return False
        if not chunk:
            return True
        buf.extend(chunk)
        _check_buffer_line_bounds(buf)


def _drain_ready_bytes_fd(fd: int, buf: bytearray) -> bool:
    while True:
        rlist, _, _ = select.select([fd], [], [], 0)
        if not rlist:
            return False
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            return False
        if not chunk:
            return True
        buf.extend(chunk)
        _check_buffer_line_bounds(buf)


def _read_json_line_sock_buf(sock: socket.socket, buf: bytearray, deadline_ns: int) -> dict[str, Any]:
    while True:
        obj = _pop_json_line(buf)
        if obj is not None:
            return obj
        rem_s = (deadline_ns - time.perf_counter_ns()) / 1e9
        if rem_s <= 0:
            raise TimeoutError("steer turn deadline exceeded")
        rlist, _, _ = select.select([sock], [], [], rem_s)
        if not rlist:
            raise TimeoutError("steer turn deadline exceeded")
        chunk = sock.recv(4096)
        _require(bool(chunk), "EOF or oversized JSON-RPC line")
        buf.extend(chunk)


def _read_json_line_fd(fd: int, buf: bytearray, deadline_ns: int) -> dict[str, Any]:
    while True:
        obj = _pop_json_line(buf)
        if obj is not None:
            return obj
        rem_s = (deadline_ns - time.perf_counter_ns()) / 1e9
        if rem_s <= 0:
            raise TimeoutError("stdio turn deadline exceeded")
        rlist, _, _ = select.select([fd], [], [], rem_s)
        if not rlist:
            raise TimeoutError("stdio turn deadline exceeded")
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            continue
        _require(bool(chunk), "unexpected EOF from stdio worker")
        buf.extend(chunk)


def _extract_turn_id(params: dict[str, Any], label: str) -> str | None:
    has_snake = "turn_id" in params
    has_camel = "turnId" in params
    if not has_snake and not has_camel:
        return None
    snake_val = params.get("turn_id")
    camel_val = params.get("turnId")
    if has_snake:
        _require(isinstance(snake_val, str) and bool(snake_val), f"{label} invalid turn_id")
    if has_camel:
        _require(isinstance(camel_val, str) and bool(camel_val), f"{label} invalid turnId")
    if has_snake and has_camel:
        _require(snake_val == camel_val, f"{label} conflicting turn_id and turnId")
    return snake_val if has_snake else camel_val


def _require_non_bool_scalar(val: Any, field: str, label: str) -> Any:
    _require(not isinstance(val, bool), f"{label} boolean disallowed for {field}")
    _require(type(val) in (int, str), f"{label} invalid type for {field}")
    return val


def _extract_alias_field(obj: dict[str, Any], keys: tuple[str, ...], label: str) -> Any:
    present = [k for k in keys if k in obj and obj[k] is not None]
    if not present:
        return None
    val = _require_non_bool_scalar(obj[present[0]], present[0], label)
    for k in present[1:]:
        other = _require_non_bool_scalar(obj[k], k, label)
        _require(type(other) is type(val) and other == val, f"{label} conflicting {present[0]} and {k}")
    return val


def _extract_optional_corr(obj: dict[str, Any], label: str) -> tuple[Any, Any, Any]:
    sid_val = _extract_alias_field(obj, ("steer_id", "steerId", "request_id", "requestId"), label)
    tok_val = _extract_alias_field(obj, ("token", "steer_token", "steerToken"), label)
    seq_val = _extract_alias_field(obj, ("steer_seq", "steerSeq", "seq"), label)
    return sid_val, tok_val, seq_val


def _validate_corr_pair(
    steer_id: int,
    ack_corr: tuple[Any, Any, Any],
    cp_corr: tuple[Any, Any, Any],
) -> None:
    ack_sid, ack_tok, ack_seq = ack_corr
    cp_sid, cp_tok, cp_seq = cp_corr
    if ack_sid is not None:
        _require(type(ack_sid) is int and ack_sid == steer_id, "turn/steer ACK steer_id mismatch")
    if cp_sid is not None:
        _require(type(cp_sid) is int and cp_sid == steer_id, "turn/checkpoint steer_id mismatch")
    if ack_sid is not None and cp_sid is not None:
        _require(type(cp_sid) is type(ack_sid) and cp_sid == ack_sid, "turn/checkpoint steer_id mismatch")
    if ack_tok is not None and cp_tok is not None:
        _require(not isinstance(ack_tok, bool) and not isinstance(cp_tok, bool), "turn/checkpoint token boolean disallowed")
        _require(type(cp_tok) is type(ack_tok) and cp_tok == ack_tok, "turn/checkpoint token mismatch")
    if ack_seq is not None and cp_seq is not None:
        _require(not isinstance(ack_seq, bool) and not isinstance(cp_seq, bool), "turn/checkpoint seq boolean disallowed")
        _require(type(cp_seq) is type(ack_seq) and cp_seq == ack_seq, "turn/checkpoint seq mismatch")


def _check_pre_send_event(ev: dict[str, Any], turn_id: str, steer_id: int, run_id: int) -> None:
    ev_id = ev.get("id")
    _require(not (type(ev_id) is int and ev_id == steer_id), "steer ack before steer sent")
    _require(not (type(ev_id) is int and ev_id == run_id), "turn/run completed before steer sent")
    params = ev.get("params") if isinstance(ev.get("params"), dict) else {}
    ev_turn = _extract_turn_id(params, str(ev.get("method") or "notification"))
    is_steer_absorb = (
        ev.get("method") == "turn/checkpoint"
        and params.get("tool") == "steer"
        and params.get("status") == "absorbed"
        and ev_turn == turn_id
    )
    _require(not is_steer_absorb, "steer absorbed before steer sent")


def _validate_turn_result(res: Any, turn_id: str, label: str) -> dict[str, Any]:
    _require(isinstance(res, dict), f"{label} result must be object")
    if "turnId" in res:
        _require(res.get("turnId") == turn_id, f"{label} turnId mismatch")
    if "turn_id" in res:
        _require(res.get("turn_id") == turn_id, f"{label} turn_id mismatch")
    return res


def _write_all_fd(fd: int, data: bytes, deadline_ns: int) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        rem_s = (deadline_ns - time.perf_counter_ns()) / 1e9
        if rem_s <= 0:
            raise TimeoutError("stdio turn deadline exceeded")
        _, wlist, _ = select.select([], [fd], [], rem_s)
        if not wlist:
            raise TimeoutError("stdio turn deadline exceeded")
        try:
            n = os.write(fd, view[written:])
        except BlockingIOError:
            continue
        except BrokenPipeError as exc:
            raise BenchError("broken pipe writing to stdio worker") from exc
        _require(n > 0, "short write to stdio worker")
        written += n


def _process_unix_ack_obj(
    ack_obj: dict[str, Any],
    turn_id: str,
    steer_id: int,
) -> tuple[Any, Any, Any]:
    ack_id = ack_obj.get("id")
    _require(type(ack_id) is int and ack_id == steer_id, "turn/steer ACK id mismatch")
    _require("error" not in ack_obj, f"turn/steer error: {ack_obj.get('error')}")
    res = ack_obj.get("result") or {}
    _require(res.get("accepted") is True, f"turn/steer rejected: {res}")
    _validate_turn_result(res, turn_id, "turn/steer ACK")
    ack_corr = _extract_optional_corr(res, "turn/steer ACK")
    if ack_corr[0] is not None:
        _require(type(ack_corr[0]) is int and ack_corr[0] == steer_id, "turn/steer ACK steer_id mismatch")
    return ack_corr


def benchmark_steer_unix_socket(
    sock_path: Path,
    *,
    turns: int,
    timeout: float,
    steer_text: str,
) -> dict[str, Any]:
    """Measure turn/steer ACK latency and turn/checkpoint(status=absorbed) latency over Unix socket."""
    ack_latencies: list[float] = []
    absorb_latencies: list[float] = []
    turn_latencies: list[float] = []

    for i in range(1, turns + 1):
        turn_id = f"bench-steer-turn-{i}"
        run_id = i * 10
        steer_id = i * 10 + 1
        s1 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s1.settimeout(timeout)
        s1.connect(str(sock_path))
        s1_buf = bytearray()
        s2: socket.socket | None = None
        try:
            run_req = {
                "jsonrpc": "2.0",
                "id": run_id,
                "method": "turn/run",
                "params": {
                    "thread_id": "bench-thread",
                    "turn_id": turn_id,
                    "prompt": f"Steer latency turn {i}",
                    "stream_events": True,
                },
            }
            t_turn_start = time.perf_counter_ns()
            turn_deadline_ns = t_turn_start + int(timeout * 1e9)
            s1.settimeout(max(0.001, (turn_deadline_ns - time.perf_counter_ns()) / 1e9))
            s1.sendall((json.dumps(run_req, separators=(",", ":")) + "\n").encode("utf-8"))

            turn_active_seen = False
            steer_sent_ns: int | None = None

            while not turn_active_seen:
                ev = _read_json_line_sock_buf(s1, s1_buf, turn_deadline_ns)
                _check_pre_send_event(ev, turn_id, steer_id, run_id)
                params = ev.get("params") if isinstance(ev.get("params"), dict) else {}
                ev_turn = _extract_turn_id(params, str(ev.get("method") or "notification"))
                if (
                    ev.get("method") in ("turn/started", "turn/checkpoint", "turn/delta")
                    and ev_turn in (None, turn_id)
                ):
                    turn_active_seen = True

            _drain_ready_bytes_sock(s1, s1_buf)
            while (pre_ev := _pop_json_line(s1_buf)) is not None:
                _check_pre_send_event(pre_ev, turn_id, steer_id, run_id)

            s2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            rem_ack_s = (turn_deadline_ns - time.perf_counter_ns()) / 1e9
            if rem_ack_s <= 0:
                raise TimeoutError("steer turn deadline exceeded")
            s2.settimeout(rem_ack_s)
            s2.connect(str(sock_path))
            s2_buf = bytearray()
            steer_req = {
                "jsonrpc": "2.0",
                "id": steer_id,
                "method": "turn/steer",
                "params": {"turnId": turn_id, "text": steer_text},
            }
            _drain_ready_bytes_sock(s1, s1_buf)
            while (pre_ev := _pop_json_line(s1_buf)) is not None:
                _check_pre_send_event(pre_ev, turn_id, steer_id, run_id)
            pre_send_partial = bool(s1_buf)
            steer_sent_ns = time.perf_counter_ns()
            s2.sendall((json.dumps(steer_req, separators=(",", ":")) + "\n").encode("utf-8"))
            try:
                s2.shutdown(socket.SHUT_WR)
            except OSError:
                pass

            s1.setblocking(False)
            s2.setblocking(False)
            s2_eof = False
            ack_seen = False
            absorb_seen = False
            turn_done = False
            ack_ns: int | None = None
            cp_ns: int | None = None
            turn_ns: int | None = None
            ack_corr: tuple[Any, Any, Any] | None = None
            pending_cp: tuple[int, tuple[Any, Any, Any]] | None = None

            while not (turn_done and s2_eof):
                rem_s = (turn_deadline_ns - time.perf_counter_ns()) / 1e9
                if rem_s <= 0:
                    raise TimeoutError("steer turn deadline exceeded")
                watch: list[socket.socket] = []
                if not turn_done:
                    watch.append(s1)
                if not s2_eof:
                    watch.append(s2)
                rlist, _, _ = select.select(watch, [], [], rem_s)
                if not rlist:
                    raise TimeoutError("steer turn deadline exceeded")

                if s2 in rlist:
                    try:
                        chunk = s2.recv(4096)
                    except BlockingIOError:
                        chunk = None
                    if chunk is not None:
                        recv_ns = time.perf_counter_ns()
                        if not chunk:
                            _require(not s2_buf, "truncated JSON-RPC line on turn/steer ACK socket")
                            _require(ack_seen, "EOF before turn/steer ACK")
                            s2_eof = True
                        else:
                            if ack_seen:
                                _require(False, "duplicate turn/steer ACK")
                            s2_buf.extend(chunk)
                            ack_obj = _pop_json_line(s2_buf)
                            if ack_obj is not None:
                                if s2_buf:
                                    _require(False, "duplicate turn/steer ACK")
                                ack_ns = recv_ns - steer_sent_ns
                                ack_corr = _process_unix_ack_obj(ack_obj, turn_id, steer_id)
                                ack_seen = True
                                if pending_cp is not None:
                                    pending_cp_ns, cp_corr = pending_cp
                                    _validate_corr_pair(steer_id, ack_corr, cp_corr)
                                    cp_ns = pending_cp_ns
                                    absorb_seen = True

                if not turn_done and s1 in rlist:
                    try:
                        chunk = s1.recv(4096)
                    except BlockingIOError:
                        chunk = None
                    if chunk is not None:
                        recv_ns = time.perf_counter_ns()
                        _require(bool(chunk), "EOF on turn socket before turn/run completion")
                        s1_buf.extend(chunk)
                        while (ev := _pop_json_line(s1_buf)) is not None:
                            if pre_send_partial:
                                pre_send_partial = False
                                _check_pre_send_event(ev, turn_id, steer_id, run_id)
                            params = ev.get("params") if isinstance(ev.get("params"), dict) else {}
                            ev_turn = _extract_turn_id(params, str(ev.get("method") or "notification"))
                            is_steer_absorb = (
                                ev.get("method") == "turn/checkpoint"
                                and params.get("tool") == "steer"
                                and params.get("status") == "absorbed"
                                and ev_turn == turn_id
                            )
                            ev_id = ev.get("id")
                            if is_steer_absorb:
                                _require(not absorb_seen and pending_cp is None, "duplicate steer absorbed checkpoint")
                                cur_cp_ns = recv_ns - steer_sent_ns
                                cp_corr = _extract_optional_corr(params, "turn/checkpoint")
                                if cp_corr[0] is not None:
                                    _require(type(cp_corr[0]) is int and cp_corr[0] == steer_id, "turn/checkpoint steer_id mismatch")
                                pending_cp = (cur_cp_ns, cp_corr)
                                if ack_seen:
                                    assert ack_corr is not None
                                    _validate_corr_pair(steer_id, ack_corr, cp_corr)
                                    cp_ns = cur_cp_ns
                                    absorb_seen = True
                            elif type(ev_id) is int and ev_id == steer_id:
                                _require(False, "duplicate turn/steer ACK")
                            elif type(ev_id) is int and ev_id == run_id:
                                _require("error" not in ev, f"turn/run failed: {ack_or_err(ev)}")
                                _require("result" in ev, "turn/run result missing")
                                _validate_turn_result(ev["result"], turn_id, "turn/run result")
                                _require(not turn_done, "duplicate turn/run result")
                                turn_ns = recv_ns - t_turn_start
                                turn_done = True
                                break

            _require(
                turn_active_seen
                and ack_seen
                and absorb_seen
                and s2_eof
                and ack_ns is not None
                and cp_ns is not None
                and turn_ns is not None,
                "turn completed without matching ACK and post-send absorbed checkpoint",
            )
            ack_latencies.append(ack_ns / 1e6)
            absorb_latencies.append(cp_ns / 1e6)
            turn_latencies.append(turn_ns / 1e6)
        finally:
            if s2 is not None:
                s2.close()
            s1.close()

    return {
        "transport": "unix_socket",
        "turns_measured": turns,
        "steer_ack_ms": _quantiles(ack_latencies),
        "steer_absorb_ms": _quantiles(absorb_latencies),
        "turn_total_ms": _quantiles(turn_latencies),
    }


def ack_or_err(ev: dict[str, Any]) -> Any:
    return ev.get("error")


def benchmark_steer_stdio(
    cmd: list[str],
    *,
    turns: int,
    timeout: float,
    chunk_timeout: float,
    steer_text: str,
) -> dict[str, Any]:
    """Measure turn/steer ACK & absorbed latency against an NDJSON stdio worker command."""
    _require(len(cmd) >= 1 and os.path.isabs(cmd[0]), "steer command executable must be absolute path")
    ack_latencies: list[float] = []
    absorb_latencies: list[float] = []
    turn_latencies: list[float] = []

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    in_fd = proc.stdin.fileno()
    out_fd = proc.stdout.fileno()
    os.set_blocking(in_fd, False)
    os.set_blocking(out_fd, False)
    out_buf = bytearray()
    try:
        for i in range(1, turns + 1):
            turn_id = f"bench-stdio-turn-{i}"
            run_id = i * 10
            steer_id = i * 10 + 1
            run_req = {
                "jsonrpc": "2.0",
                "id": run_id,
                "method": "turn/run",
                "params": {
                    "thread_id": "bench-thread",
                    "turn_id": turn_id,
                    "prompt": f"Steer latency turn {i}",
                    "stream_events": True,
                },
            }
            t_turn_start = time.perf_counter_ns()
            turn_deadline_ns = t_turn_start + int(timeout * 1e9)
            run_bytes = (json.dumps(run_req, separators=(",", ":")) + "\n").encode("utf-8")
            _write_all_fd(in_fd, run_bytes, turn_deadline_ns)

            steer_sent_ns: int | None = None
            pre_send_partial = False
            ack_seen = False
            absorb_seen = False
            turn_done = False
            ack_ns: int | None = None
            ack_corr: tuple[Any, Any, Any] | None = None
            pending_cp: tuple[int, tuple[Any, Any, Any]] | None = None

            while not turn_done:
                read_deadline_ns = min(
                    turn_deadline_ns,
                    time.perf_counter_ns() + int(chunk_timeout * 1e9),
                )
                ev = _read_json_line_fd(out_fd, out_buf, read_deadline_ns)
                if pre_send_partial:
                    pre_send_partial = False
                    _check_pre_send_event(ev, turn_id, steer_id, run_id)
                params = ev.get("params") if isinstance(ev.get("params"), dict) else {}
                ev_turn = _extract_turn_id(params, str(ev.get("method") or "notification"))
                is_steer_absorb = (
                    ev.get("method") == "turn/checkpoint"
                    and params.get("tool") == "steer"
                    and params.get("status") == "absorbed"
                    and ev_turn == turn_id
                )
                if is_steer_absorb:
                    _require(steer_sent_ns is not None, "steer absorbed before steer sent")
                    _require(not absorb_seen and pending_cp is None, "duplicate steer absorbed checkpoint")
                    cp_ns = time.perf_counter_ns() - steer_sent_ns
                    cp_corr = _extract_optional_corr(params, "turn/checkpoint")
                    if cp_corr[0] is not None:
                        _require(type(cp_corr[0]) is int and cp_corr[0] == steer_id, "turn/checkpoint steer_id mismatch")
                    pending_cp = (cp_ns, cp_corr)
                    if ack_seen:
                        assert ack_corr is not None and ack_ns is not None
                        _validate_corr_pair(steer_id, ack_corr, cp_corr)
                        ack_latencies.append(ack_ns / 1e6)
                        absorb_latencies.append(cp_ns / 1e6)
                        absorb_seen = True
                elif (
                    steer_sent_ns is None
                    and ev.get("method") in ("turn/started", "turn/checkpoint", "turn/delta")
                    and ev_turn in (None, turn_id)
                ):
                    steer_req = {
                        "jsonrpc": "2.0",
                        "id": steer_id,
                        "method": "turn/steer",
                        "params": {"turnId": turn_id, "text": steer_text},
                    }
                    steer_bytes = (json.dumps(steer_req, separators=(",", ":")) + "\n").encode("utf-8")
                    _drain_ready_bytes_fd(out_fd, out_buf)
                    while (pre_ev := _pop_json_line(out_buf)) is not None:
                        _check_pre_send_event(pre_ev, turn_id, steer_id, run_id)
                    pre_send_partial = bool(out_buf)
                    steer_sent_ns = time.perf_counter_ns()
                    _write_all_fd(in_fd, steer_bytes, turn_deadline_ns)
                elif type(ev.get("id")) is int and ev.get("id") == steer_id:
                    _require(steer_sent_ns is not None, "steer ack before steer sent")
                    _require(not ack_seen, "duplicate turn/steer ACK")
                    ack_ns = time.perf_counter_ns() - steer_sent_ns
                    _require("error" not in ev, f"turn/steer error: {ev.get('error')}")
                    res = ev.get("result") or {}
                    _require(res.get("accepted") is True, f"turn/steer rejected: {res}")
                    _validate_turn_result(res, turn_id, "turn/steer ACK")
                    ack_corr = _extract_optional_corr(res, "turn/steer ACK")
                    if ack_corr[0] is not None:
                        _require(type(ack_corr[0]) is int and ack_corr[0] == steer_id, "turn/steer ACK steer_id mismatch")
                    ack_seen = True
                    if pending_cp is not None:
                        cp_ns, cp_corr = pending_cp
                        _validate_corr_pair(steer_id, ack_corr, cp_corr)
                        ack_latencies.append(ack_ns / 1e6)
                        absorb_latencies.append(cp_ns / 1e6)
                        absorb_seen = True
                elif type(ev.get("id")) is int and ev.get("id") == run_id:
                    _require("error" not in ev, f"turn/run failed: {ack_or_err(ev)}")
                    _require("result" in ev, "turn/run result missing")
                    _validate_turn_result(ev["result"], turn_id, "turn/run result")
                    turn_done = True
                    turn_latencies.append((time.perf_counter_ns() - t_turn_start) / 1e6)

            _require(ack_seen and absorb_seen, "missing matching steer ack or absorbed checkpoint")
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        for fh in (proc.stdin, proc.stdout):
            try:
                fh.close()
            except OSError:
                pass

    return {
        "transport": "stdio",
        "turns_measured": turns,
        "steer_ack_ms": _quantiles(ack_latencies),
        "steer_absorb_ms": _quantiles(absorb_latencies),
        "turn_total_ms": _quantiles(turn_latencies),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--endpoint", help="Primary HTTP/SSE endpoint (http://host:port)")
    ap.add_argument("--baseline-url", help="Optional baseline HTTP/SSE endpoint for paired comparison")
    ap.add_argument("--allow-host", action="append", default=[], help="Allowlist explicit private/mesh DNS host")
    ap.add_argument("--model", default="augur", help="Model name for /v1/chat/completions")
    ap.add_argument("--rounds", type=int, default=1, help="Prompt rounds (default: 1)")
    ap.add_argument("--max-tokens", type=int, default=32, help="Max tokens per request")
    ap.add_argument("--timeout", type=float, default=90.0, help="Overall request/turn timeout (s)")
    ap.add_argument("--chunk-timeout", type=float, default=15.0, help="Per-SSE-chunk timeout (s)")
    ap.add_argument("--allow-usage-fallback", action="store_true", help="Fallback to non-stream usage if stream omits counts")
    ap.add_argument("--steer-socket", help="Absolute Unix domain socket path for multi-turn steer benchmark")
    ap.add_argument("--steer-cmd", help="Absolute worker command for stdio JSON-RPC multi-turn steer benchmark")
    ap.add_argument("--steer-turns", type=int, default=3, help="Multi-turn steer iterations (default: 3)")
    ap.add_argument("--steer-text", default="Also verify edge cases cleanly.", help="Guidance text for turn/steer")
    ap.add_argument("--out", help="Optional absolute new file path to write JSON report (blocked under AUG_READONLY_GATE=1)")
    return ap


def run_benchmark(argv_or_args: list[str] | argparse.Namespace | None = None) -> dict[str, Any]:
    if isinstance(argv_or_args, argparse.Namespace):
        args = argv_or_args
    else:
        args = _build_arg_parser().parse_args(argv_or_args)

    _require(bool(args.endpoint or args.steer_socket or args.steer_cmd), "provide --endpoint and/or --steer-socket/--steer-cmd")
    _require(1 <= args.rounds <= 100 and 1 <= args.max_tokens <= 4096, "rounds/max-tokens out of range")
    _require(1 <= args.steer_turns <= 100, "steer-turns out of range")
    _require(0.1 <= args.timeout <= 600.0 and 0.1 <= args.chunk_timeout <= args.timeout, "invalid timeout settings")
    _require(re.fullmatch(r"[A-Za-z0-9._/-]{1,128}", args.model) is not None, "invalid model name")

    allow_hosts = {h.strip().lower() for h in args.allow_host if h.strip()}
    result: dict[str, Any] = {
        "schema_version": "augur.unified_bench/1",
        "model": args.model,
        "http_sse_neuron": None,
        "paired_comparison": None,
        "multi_turn_steer": None,
    }

    if args.endpoint:
        fast_addr = parse_endpoint(args.endpoint, allow_hosts)
        prompts = list(DEFAULT_PROMPTS) * args.rounds
        if args.baseline_url:
            base_addr = parse_endpoint(args.baseline_url, allow_hosts)
            _require(base_addr != fast_addr, "--baseline-url and --endpoint must be distinct")
            base_res = benchmark_http_arm(
                base_addr,
                model=args.model,
                prompts=prompts,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                chunk_timeout=args.chunk_timeout,
                allow_usage_fallback=args.allow_usage_fallback,
            )
            fast_res = benchmark_http_arm(
                fast_addr,
                model=args.model,
                prompts=prompts,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                chunk_timeout=args.chunk_timeout,
                allow_usage_fallback=args.allow_usage_fallback,
            )
            result["http_sse_neuron"] = fast_res["summary"]
            b_ttft = base_res["summary"]["ttft_ms"]["median"]
            f_ttft = fast_res["summary"]["ttft_ms"]["median"]
            b_tps = (base_res["summary"]["tok_per_s"] or {}).get("median")
            f_tps = (fast_res["summary"]["tok_per_s"] or {}).get("median")
            same_src = (
                base_res["summary"]["token_count_sources"]
                == fast_res["summary"]["token_count_sources"]
            )
            exact_rate = sum(
                x["text"] == y["text"] for x, y in zip(base_res["samples"], fast_res["samples"])
            ) / float(len(prompts))
            result["paired_comparison"] = {
                "baseline": base_res["summary"],
                "candidate": fast_res["summary"],
                "ttft_speedup": round(b_ttft / f_ttft, 6) if f_ttft > 0 else None,
                "throughput_speedup": round(f_tps / b_tps, 6) if (same_src and b_tps and f_tps) else None,
                "exact_reply_rate": round(exact_rate, 6),
            }
        else:
            fast_res = benchmark_http_arm(
                fast_addr,
                model=args.model,
                prompts=prompts,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                chunk_timeout=args.chunk_timeout,
                allow_usage_fallback=args.allow_usage_fallback,
            )
            result["http_sse_neuron"] = fast_res["summary"]

    if args.steer_socket:
        sock_path = _validate_safe_socket_path(args.steer_socket)
        result["multi_turn_steer"] = benchmark_steer_unix_socket(
            sock_path,
            turns=args.steer_turns,
            timeout=args.timeout,
            steer_text=args.steer_text,
        )
    elif args.steer_cmd:
        cmd = shlex.split(args.steer_cmd)
        result["multi_turn_steer"] = benchmark_steer_stdio(
            cmd,
            turns=args.steer_turns,
            timeout=args.timeout,
            chunk_timeout=args.chunk_timeout,
            steer_text=args.steer_text,
        )

    return result


def _write_out_checked(path_str: str, payload: str) -> None:
    gate = os.environ.get("AUG_READONLY_GATE", "0").strip().lower()
    if gate in READONLY_TRUE:
        raise SystemExit(64)
    p = Path(path_str)
    _require(p.is_absolute() and not any(ord(c) < 32 or ord(c) == 127 for c in path_str), "invalid --out path")
    cur = Path("/")
    for part in p.parts[1:]:
        cur = cur / part
        _require(not cur.is_symlink(), f"symlink in --out path refused: {cur}")
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        os.fchmod(fd, 0o600)
        fh.write(payload)
        fh.flush()
        os.fsync(fd)


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    try:
        raw_argv = sys.argv[1:] if argv is None else argv
        args = _build_arg_parser().parse_args(raw_argv)
        if args.out is not None:
            gate = os.environ.get("AUG_READONLY_GATE", "0").strip().lower()
            if gate in READONLY_TRUE:
                print("REFUSED [AUG_READONLY_GATE]: --out write blocked in read-only mode", file=sys.stderr)
                return 64
        report = run_benchmark(args)
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out is not None:
            _write_out_checked(args.out, text)
        sys.stdout.write(text)
        return 0
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        print(f"BENCH_REFUSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
