#!/usr/bin/env python3
"""Offline positive and negative unit/integration tests for scripts/bench-augur-unified.sh."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SH = REPO_ROOT / "scripts" / "bench-augur-unified.sh"


class _MockArmState:
    def __init__(self, *, token_delay_s: float, hits_per_req: int, fallbacks_per_req: int, early_per_req: int) -> None:
        self.token_delay_s = token_delay_s
        self.hits_per_req = hits_per_req
        self.fallbacks_per_req = fallbacks_per_req
        self.early_per_req = early_per_req
        self.hits = 10
        self.fallbacks = 2
        self.skipped = 1000
        self.early = 5
        self.prefetch = 4
        self.lock = threading.Lock()


def _start_mock_http_server(state: _MockArmState) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            with state.lock:
                payload = {
                    "ok": True,
                    "status": "ok",
                    "neuron_index_loaded": True,
                    "shortlist_hits": state.hits,
                    "shortlist_fallbacks": state.fallbacks,
                    "sparse_ffn_rows_skipped": state.skipped,
                    "early_exit_tokens": state.early,
                    "planner_prefetch_hints": state.prefetch,
                }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with state.lock:
                state.hits += state.hits_per_req
                state.fallbacks += state.fallbacks_per_req
                state.skipped += 512
                state.early += state.early_per_req
                state.prefetch += 2

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            words = ["Deterministic", " local", " inference", " verified."]
            for idx, w in enumerate(words):
                time.sleep(state.token_delay_s)
                frame = {
                    "choices": [{"index": 0, "delta": {"content": w, "token_id": 100 + idx}}],
                }
                if idx == len(words) - 1:
                    frame["usage"] = {"completion_tokens": len(words)}
                self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


def _start_mock_steer_socket(sock_path: Path, *, refuse_steer: bool = False) -> tuple[socket.socket, threading.Event]:
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(0.2)
    stop = threading.Event()
    steered_turns: dict[str, str] = {}
    mu = threading.Lock()

    def handle_conn(conn: socket.socket) -> None:
        fh = conn.makefile("rwb", buffering=0)
        try:
            raw = fh.readline(65536)
            if not raw:
                return
            req = json.loads(raw.decode("utf-8"))
            method = req.get("method")
            req_id = req.get("id")
            params = req.get("params") or {}
            if method == "turn/run":
                tid = params["turn_id"]
                fh.write((json.dumps({"jsonrpc": "2.0", "method": "turn/started", "params": {"turn_id": tid}}) + "\n").encode("utf-8"))
                fh.flush()
                deadline = time.monotonic() + 2.0
                guided = None
                while time.monotonic() < deadline:
                    with mu:
                        guided = steered_turns.pop(tid, None)
                    if guided is not None:
                        break
                    time.sleep(0.01)
                if guided is not None:
                    fh.write((json.dumps({
                        "jsonrpc": "2.0",
                        "method": "turn/checkpoint",
                        "params": {"turn_id": tid, "tool": "steer", "status": "absorbed"},
                    }) + "\n").encode("utf-8"))
                    fh.flush()
                fh.write((json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True, "turn_id": tid}}) + "\n").encode("utf-8"))
                fh.flush()
            elif method == "turn/steer":
                tid = params.get("turnId", "")
                if refuse_steer:
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": {"accepted": False, "reason": "turn_completing"}}
                else:
                    with mu:
                        steered_turns[tid] = str(params.get("text", ""))
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": {"accepted": True, "queued": True, "turnId": tid}}
                fh.write((json.dumps(resp) + "\n").encode("utf-8"))
                fh.flush()
        finally:
            fh.close()
            conn.close()

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return srv, stop


def _short_sock_tmpdir() -> tempfile.TemporaryDirectory[str]:
    base = tempfile.gettempdir()
    if len(base.encode("utf-8")) > 60 and Path("/tmp").is_dir():
        return tempfile.TemporaryDirectory(dir="/tmp", prefix="aug-b-")
    return tempfile.TemporaryDirectory(prefix="aug-b-")


class BenchAugurUnifiedTests(unittest.TestCase):
    def test_positive_all_five_metrics_and_paired_comparison(self) -> None:
        base_state = _MockArmState(token_delay_s=0.012, hits_per_req=2, fallbacks_per_req=2, early_per_req=1)
        fast_state = _MockArmState(token_delay_s=0.004, hits_per_req=9, fallbacks_per_req=1, early_per_req=2)
        b_srv, b_port = _start_mock_http_server(base_state)
        f_srv, f_port = _start_mock_http_server(fast_state)
        with _short_sock_tmpdir() as td:
            sock_path = Path(td) / "s.sock"
            u_srv, u_stop = _start_mock_steer_socket(sock_path, refuse_steer=False)
            try:
                res = subprocess.run(
                    [
                        "bash",
                        str(BENCH_SH),
                        "--endpoint",
                        f"http://127.0.0.1:{f_port}",
                        "--baseline-url",
                        f"http://127.0.0.1:{b_port}",
                        "--steer-socket",
                        str(sock_path),
                        "--rounds",
                        "1",
                        "--steer-turns",
                        "3",
                        "--max-tokens",
                        "16",
                    ],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "AUG_READONLY_GATE": "1"},
                    check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                data = json.loads(res.stdout)
                self.assertEqual(data["schema_version"], "augur.unified_bench/1")

                http = data["http_sse_neuron"]
                self.assertEqual(http["requests"], 3)
                self.assertEqual(http["total_completion_tokens"], 12)
                self.assertGreater(http["ttft_ms"]["median"], 0.0)
                self.assertGreater(http["tok_per_s"]["median"], 0.0)
                self.assertEqual(http["sse_chunk_timing"]["chunks_total"], 12)
                self.assertIsNotNone(http["sse_chunk_timing"]["inter_chunk_ms"])
                self.assertAlmostEqual(http["neuron_index"]["shortlist_hit_rate"], 0.9, places=6)
                self.assertEqual(http["neuron_index"]["health_delta"]["shortlist_hits"], 27)
                self.assertEqual(http["neuron_index"]["health_delta"]["shortlist_fallbacks"], 3)
                self.assertEqual(http["neuron_index"]["health_delta"]["sparse_ffn_rows_skipped"], 1536)
                self.assertEqual(http["neuron_index"]["health_delta"]["early_exit_tokens"], 6)

                paired = data["paired_comparison"]
                self.assertGreater(paired["ttft_speedup"], 1.2)
                self.assertGreater(paired["throughput_speedup"], 1.2)
                self.assertEqual(paired["exact_reply_rate"], 1.0)

                steer = data["multi_turn_steer"]
                self.assertEqual(steer["turns_measured"], 3)
                self.assertGreater(steer["steer_ack_ms"]["median"], 0.0)
                self.assertGreater(steer["steer_absorb_ms"]["median"], 0.0)
            finally:
                u_stop.set()
                u_srv.close()
                b_srv.shutdown()
                b_srv.server_close()
                f_srv.shutdown()
                f_srv.server_close()

    def test_negative_url_symlink_readonly_out_and_rejected_steer(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            # 1. Credentialed / external / unallowlisted DNS URLs refused
            for bad_url, expected_err in (
                ("http://user" + ":pass@127.0.0.1:18440", "userinfo/query/fragment disallowed"),
                ("http://198.51.100.1:18440", "non-private IPv4 endpoint refused"),
                (f"http://{192}.{168}.{1}.{255}:18440", "non-private IPv4 endpoint refused"),
                ("http://unapproved-host.example:18440", "DNS hostname requires explicit --allow-host"),
            ):
                r = subprocess.run(
                    ["bash", str(BENCH_SH), "--timeout", "0.5", "--chunk-timeout", "0.5", "--endpoint", bad_url],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(r.returncode, 0, f"expected refusal for {bad_url}")
                self.assertIn(expected_err, r.stderr, f"unexpected error for {bad_url}: {r.stderr}")

            # 2. --out under AUG_READONLY_GATE=1 returns 64
            r_ro = subprocess.run(
                ["bash", str(BENCH_SH), "--endpoint", "http://127.0.0.1:18440", "--out", str(root / "r.json")],
                capture_output=True,
                text=True,
                env={**os.environ, "AUG_READONLY_GATE": "1"},
                check=False,
            )
            self.assertEqual(r_ro.returncode, 64)

            # 3. Symlinked steer socket refused
            real_sock = root / "real.sock"
            u_srv, u_stop = _start_mock_steer_socket(real_sock, refuse_steer=True)
            sym_sock = root / "sym.sock"
            sym_sock.symlink_to(real_sock)
            try:
                r_sym = subprocess.run(
                    ["bash", str(BENCH_SH), "--steer-socket", str(sym_sock), "--steer-turns", "1"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(r_sym.returncode, 0)

                # 4. Rejected steer fails closed
                r_rej = subprocess.run(
                    ["bash", str(BENCH_SH), "--steer-socket", str(real_sock), "--steer-turns", "1"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(r_rej.returncode, 0)
                self.assertIn("turn/steer rejected", r_rej.stderr, r_rej.stderr)
            finally:
                u_stop.set()
                u_srv.close()

    def test_positive_stdio_steer_transport(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            worker = Path(td) / "mock_stdio_worker.py"
            worker.write_text(
                "import json, sys, time\n"
                "while True:\n"
                "    line = sys.stdin.readline()\n"
                "    if not line:\n"
                "        break\n"
                "    req = json.loads(line)\n"
                "    m = req.get('method')\n"
                "    rid = req.get('id')\n"
                "    p = req.get('params') or {}\n"
                "    if m == 'turn/run':\n"
                "        tid = p['turn_id']\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'method': 'turn/started', 'params': {'turn_id': tid}}), flush=True)\n"
                "        sline = sys.stdin.readline()\n"
                "        sreq = json.loads(sline)\n"
                "        time.sleep(0.003)\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': sreq['id'], 'result': {'accepted': True, 'turnId': tid}}), flush=True)\n"
                "        time.sleep(0.003)\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'method': 'turn/checkpoint', 'params': {'turn_id': tid, 'tool': 'steer', 'status': 'absorbed'}}), flush=True)\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}}), flush=True)\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    "bash",
                    str(BENCH_SH),
                    "--steer-cmd",
                    f"/usr/bin/python3 -IB {worker}",
                    "--steer-turns",
                    "2",
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "AUG_READONLY_GATE": "1"},
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            data = json.loads(res.stdout)
            steer = data["multi_turn_steer"]
            self.assertEqual(steer["transport"], "stdio")
            self.assertEqual(steer["turns_measured"], 2)
            self.assertGreater(steer["steer_ack_ms"]["median"], 0.0)
            self.assertGreater(steer["steer_absorb_ms"]["median"], 0.0)

    def test_a2o_fallback_correlation_stdio_timeout_and_out_equals_form(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            # 1. --out=PATH gate 1 refusal and gate 0 write
            worker = root / "fast_worker.py"
            worker.write_text(
                "import json, sys, time\n"
                "req = json.loads(sys.stdin.readline())\n"
                "tid = req['params']['turn_id']\n"
                "if '--delay' in sys.argv:\n"
                "    time.sleep(0.6)\n"
                "print(json.dumps({'jsonrpc':'2.0','method':'turn/started','params':{'turn_id':tid}}), flush=True)\n"
                "s = json.loads(sys.stdin.readline())\n"
                "ack_id = s['id'] + (1 if '--wrong-ack' in sys.argv else 0)\n"
                "cp_tid = 'other' if '--other-turn' in sys.argv else tid\n"
                "print(json.dumps({'jsonrpc':'2.0','id':ack_id,'result':{'accepted':True,'turnId':tid}}), flush=True)\n"
                "print(json.dumps({'jsonrpc':'2.0','method':'turn/checkpoint','params':{'turn_id':cp_tid,'tool':'steer','status':'absorbed'}}), flush=True)\n"
                "print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'ok':True,'turn_id':tid}}), flush=True)\n",
                encoding="utf-8",
            )
            out_eq = root / "out_eq.json"
            r_ro = subprocess.run(
                [
                    "bash",
                    str(BENCH_SH),
                    "--steer-cmd",
                    f"/usr/bin/python3 -IB {worker}",
                    "--steer-turns",
                    "1",
                    f"--out={out_eq}",
                ],
                capture_output=True,
                env={**os.environ, "AUG_READONLY_GATE": "1"},
                check=False,
            )
            self.assertEqual(r_ro.returncode, 64)
            self.assertFalse(out_eq.exists())

            r_rw = subprocess.run(
                [
                    "bash",
                    str(BENCH_SH),
                    "--steer-cmd",
                    f"/usr/bin/python3 -IB {worker}",
                    "--steer-turns",
                    "1",
                    f"--out={out_eq}",
                ],
                capture_output=True,
                env={**os.environ, "AUG_READONLY_GATE": "0"},
                check=False,
            )
            self.assertEqual(r_rw.returncode, 0, r_rw.stderr)
            self.assertTrue(out_eq.is_file())

            # 2. Monotonic stdio timeout fails <= 0.4s on 0.6s delayed worker (A2O-07)
            t0 = time.monotonic()
            r_to = subprocess.run(
                [
                    "bash",
                    str(BENCH_SH),
                    "--steer-cmd",
                    f"/usr/bin/python3 -IB {worker} --delay",
                    "--steer-turns",
                    "1",
                    "--timeout",
                    "0.2",
                    "--chunk-timeout",
                    "0.1",
                ],
                capture_output=True,
                env={**os.environ, "AUG_READONLY_GATE": "1"},
                check=False,
            )
            elapsed = time.monotonic() - t0
            self.assertNotEqual(r_to.returncode, 0)
            self.assertLess(elapsed, 0.5)

            # 3. Other-turn checkpoint, wrong-ack, pre-send, duplicate, duplicate-ack, other-final fail closed (A2O-06 / A2O-R2-06)
            w2 = root / "edge_worker.py"
            w2.write_text(
                "import json, sys, time\n"
                "mode = sys.argv[1]\n"
                "req = json.loads(sys.stdin.readline())\n"
                "tid = req['params']['turn_id']\n"
                "def emit(obj):\n"
                "    print(json.dumps({'jsonrpc': '2.0', **obj}), flush=True)\n"
                "def absorb():\n"
                "    emit({'method': 'turn/checkpoint', 'params': {'turn_id': tid, 'tool': 'steer', 'status': 'absorbed'}})\n"
                "if mode == 'pre-send':\n"
                "    absorb()\n"
                "else:\n"
                "    emit({'method': 'turn/started', 'params': {'turn_id': tid}})\n"
                "if mode == 'backpressure':\n"
                "    time.sleep(1.0)\n"
                "s = json.loads(sys.stdin.readline())\n"
                "for _ in range(2 if mode == 'duplicate-ack' else 1):\n"
                "    emit({'id': s['id'], 'result': {'accepted': True, 'turnId': tid}})\n"
                "if mode != 'pre-send':\n"
                "    absorb()\n"
                "if mode == 'duplicate':\n"
                "    absorb()\n"
                "fin_res = {'ok': True, 'turnId': 'other'} if mode == 'other-final' else {'ok': True, 'turn_id': tid}\n"
                "emit({'id': req['id'], 'result': fin_res})\n",
                encoding="utf-8",
            )
            for flag in ("--other-turn", "--wrong-ack"):
                r_corr = subprocess.run(
                    [
                        "bash",
                        str(BENCH_SH),
                        "--steer-cmd",
                        f"/usr/bin/python3 -IB {worker} {flag}",
                        "--steer-turns",
                        "1",
                        "--timeout",
                        "0.4",
                        "--chunk-timeout",
                        "0.2",
                    ],
                    capture_output=True,
                    env={**os.environ, "AUG_READONLY_GATE": "1"},
                    check=False,
                )
                self.assertNotEqual(r_corr.returncode, 0, flag)

            for bad_mode in ("pre-send", "duplicate", "duplicate-ack", "other-final"):
                r_edge = subprocess.run(
                    [
                        "bash",
                        str(BENCH_SH),
                        "--steer-cmd",
                        f"/usr/bin/python3 -IB {w2} {bad_mode}",
                        "--steer-turns",
                        "1",
                        "--timeout",
                        "0.5",
                        "--chunk-timeout",
                        "0.2",
                    ],
                    capture_output=True,
                    env={**os.environ, "AUG_READONLY_GATE": "1"},
                    check=False,
                )
                self.assertNotEqual(r_edge.returncode, 0, bad_mode)

            # 4. Full 64 KiB pipe backpressure expires within monotonic turn deadline (A2O-R2-07)
            t_bp = time.monotonic()
            r_bp = subprocess.run(
                [
                    "bash",
                    str(BENCH_SH),
                    "--steer-cmd",
                    f"/usr/bin/python3 -IB {w2} backpressure",
                    "--steer-turns",
                    "1",
                    "--timeout",
                    "0.30",
                    "--chunk-timeout",
                    "0.15",
                    "--steer-text",
                    "x" * 100000,
                ],
                capture_output=True,
                env={**os.environ, "AUG_READONLY_GATE": "1"},
                check=False,
            )
            bp_elapsed = time.monotonic() - t_bp
            self.assertNotEqual(r_bp.returncode, 0)
            self.assertLess(bp_elapsed, 0.75)

    def test_a2o_r3_queued_presend_unix_dup_ack_and_turn_id_consistency(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            w_path = root / "r3_worker.py"
            w_path.write_text(
                "import json, socket, sys\n"
                "def pack(**kw):\n"
                "    return (json.dumps({'jsonrpc': '2.0', **kw}, separators=(',', ':')) + '\\n').encode('utf-8')\n"
                "def interact(mode, r, w, server=None):\n"
                "    run = json.loads(r.readline())\n"
                "    tid = run['params']['turn_id']\n"
                "    start_p = {'turnId': tid} if mode == 'camel-only' else {'turn_id': tid}\n"
                "    if mode == 'start-conflict':\n"
                "        start_p['turnId'] = 'other'\n"
                "    start = pack(method='turn/started', params=start_p)\n"
                "    cp_p = {'turnId': tid, 'tool': 'steer', 'status': 'absorbed'} if mode == 'camel-only' else {'turn_id': tid, 'tool': 'steer', 'status': 'absorbed'}\n"
                "    if mode == 'cp-conflict':\n"
                "        cp_p['turnId'] = 'other'\n"
                "    if mode in ('corr-ok', 'corr-bad-sid', 'corr-bad-tok'):\n"
                "        cp_p['token'] = 'tok-1'\n"
                "        cp_p['seq'] = 7\n"
                "    cp = pack(method='turn/checkpoint', params=cp_p)\n"
                "    w(start + cp if mode == 'queued-presend' else start)\n"
                "    if server:\n"
                "        try:\n"
                "            s2, _ = server.accept()\n"
                "        except OSError:\n"
                "            return\n"
                "        s2.settimeout(2)\n"
                "        f2 = s2.makefile('rb')\n"
                "        try:\n"
                "            raw_s = f2.readline()\n"
                "            if not raw_s:\n"
                "                f2.close()\n"
                "                s2.close()\n"
                "                return\n"
                "            sreq = json.loads(raw_s)\n"
                "        except Exception:\n"
                "            f2.close()\n"
                "            s2.close()\n"
                "            return\n"
                "    else:\n"
                "        raw_s = r.readline()\n"
                "        if not raw_s:\n"
                "            return\n"
                "        sreq = json.loads(raw_s)\n"
                "    ack_res = {'accepted': True, 'turnId': tid}\n"
                "    if mode in ('corr-ok', 'corr-bad-sid', 'corr-bad-tok'):\n"
                "        ack_res.update({'steer_id': sreq['id'], 'token': 'tok-1', 'seq': 7})\n"
                "        if mode == 'corr-bad-sid':\n"
                "            cp_p['steer_id'] = sreq['id'] + 99\n"
                "        elif mode == 'corr-bad-tok':\n"
                "            cp_p['token'] = 'tok-wrong'\n"
                "        else:\n"
                "            cp_p['steer_id'] = sreq['id']\n"
                "        cp = pack(method='turn/checkpoint', params=cp_p)\n"
                "    ack = pack(id=sreq['id'], result=ack_res)\n"
                "    if mode == 'dup-ack':\n"
                "        ack = ack + ack\n"
                "    if server:\n"
                "        s2.sendall(ack)\n"
                "        f2.close()\n"
                "        s2.close()\n"
                "    else:\n"
                "        w(ack)\n"
                "    body = b'' if mode == 'queued-presend' else cp\n"
                "    w(body + pack(id=run['id'], result={'ok': True, 'turn_id': tid}))\n"
                "if sys.argv[1] == 'stdio':\n"
                "    interact(sys.argv[2], sys.stdin.buffer, lambda d: sys.stdout.buffer.write(d) and sys.stdout.buffer.flush())\n",
                encoding="utf-8",
            )
            # Load helper module for in-process Unix server
            ns: dict[str, object] = {}
            exec(w_path.read_text(encoding="utf-8").replace("if sys.argv[1] == 'stdio':", "if False:"), ns)
            interact = ns["interact"]

            cases = [
                ("camel-only", True, None),
                ("corr-ok", True, None),
                ("queued-presend", False, "steer absorbed before steer sent"),
                ("dup-ack", False, "duplicate turn/steer ACK"),
                ("start-conflict", False, "conflicting turn_id and turnId"),
                ("cp-conflict", False, "conflicting turn_id and turnId"),
                ("corr-bad-sid", False, "steer_id mismatch"),
                ("corr-bad-tok", False, "token mismatch"),
            ]
            for transport in ("unix", "stdio"):
                for idx, (mode, want_ok, err_sub) in enumerate(cases):
                    if transport == "unix":
                        sock_path = root / f"u{idx}.sock"
                        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        srv.bind(str(sock_path))
                        srv.listen(4)
                        srv.settimeout(3)

                        def serve(cur_mode: str = mode, cur_srv: socket.socket = srv) -> None:
                            try:
                                conn, _ = cur_srv.accept()
                            except OSError:
                                return
                            with conn, conn.makefile("rb") as r:
                                conn.settimeout(3)
                                try:
                                    interact(cur_mode, r, conn.sendall, cur_srv)  # type: ignore[operator]
                                except OSError:
                                    pass

                        th = threading.Thread(target=serve, daemon=True)
                        th.start()
                        try:
                            res = subprocess.run(
                                [
                                    "bash",
                                    str(BENCH_SH),
                                    "--steer-socket",
                                    str(sock_path),
                                    "--steer-turns",
                                    "1",
                                    "--timeout",
                                    "1.5",
                                    "--chunk-timeout",
                                    "0.8",
                                ],
                                capture_output=True,
                                text=True,
                                env={**os.environ, "AUG_READONLY_GATE": "1"},
                                check=False,
                            )
                        finally:
                            srv.close()
                            th.join(timeout=1)
                    else:
                        res = subprocess.run(
                            [
                                "bash",
                                str(BENCH_SH),
                                "--steer-cmd",
                                f"/usr/bin/python3 -IB {w_path} stdio {mode}",
                                "--steer-turns",
                                "1",
                                "--timeout",
                                "1.5",
                                "--chunk-timeout",
                                "0.8",
                            ],
                            capture_output=True,
                            text=True,
                            env={**os.environ, "AUG_READONLY_GATE": "1"},
                            check=False,
                        )
                    if want_ok:
                        self.assertEqual(res.returncode, 0, (transport, mode, res.stderr))
                    else:
                        self.assertEqual(res.returncode, 1, (transport, mode, res.stdout, res.stderr))
                        assert err_sub is not None
                        self.assertIn(err_sub, res.stderr, (transport, mode, res.stderr))

    def test_a2o_r4_early_checkpoint_and_token_alias_correlation(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            w_path = root / "r4_worker.py"
            w_path.write_text(
                "import json, sys, time\n"
                "def pack(**kw):\n"
                "    return (json.dumps({'jsonrpc': '2.0', **kw}, separators=(',', ':')) + '\\n').encode('utf-8')\n"
                "def interact(mode, r, w, server=None):\n"
                "    run = json.loads(r.readline())\n"
                "    tid = run['params']['turn_id']\n"
                "    w(pack(method='turn/started', params={'turn_id': tid}))\n"
                "    if server:\n"
                "        s2, _ = server.accept()\n"
                "        s2.settimeout(2)\n"
                "        f2 = s2.makefile('rb')\n"
                "        sreq = json.loads(f2.readline())\n"
                "    else:\n"
                "        sreq = json.loads(r.readline())\n"
                "    ack_res = {'accepted': True, 'turnId': tid, 'token': 'blue', 'seq': 7, 'steer_id': sreq['id']}\n"
                "    cp_p = {'turn_id': tid, 'tool': 'steer', 'status': 'absorbed', 'token': 'blue', 'seq': 7, 'request_id': sreq['id']}\n"
                "    if mode == 'early-token':\n"
                "        cp_p['token'] = 'red'\n"
                "    elif mode == 'early-seq':\n"
                "        cp_p['seq'] = 8\n"
                "    elif mode == 'early-id':\n"
                "        cp_p['request_id'] = sreq['id'] + 1\n"
                "    elif mode == 'alias-cp':\n"
                "        cp_p['steer_token'] = 'red'\n"
                "    elif mode == 'alias-ack':\n"
                "        ack_res['steerToken'] = 'red'\n"
                "    elif mode == 'alias-agree':\n"
                "        cp_p['steer_token'] = 'blue'\n"
                "        ack_res['steerToken'] = 'blue'\n"
                "    ack = pack(id=sreq['id'], result=ack_res)\n"
                "    cp = pack(method='turn/checkpoint', params=cp_p)\n"
                "    end = pack(id=run['id'], result={'ok': True, 'turn_id': tid})\n"
                "    if server:\n"
                "        if mode.startswith('early-'):\n"
                "            w(cp)\n"
                "        s2.sendall(ack)\n"
                "        f2.close()\n"
                "        s2.close()\n"
                "        w(end if mode.startswith('early-') else (cp + end))\n"
                "    else:\n"
                "        if mode.startswith('early-'):\n"
                "            w(cp)\n"
                "            if mode == 'early-ok':\n"
                "                time.sleep(0.025)\n"
                "            w(ack + end)\n"
                "        else:\n"
                "            w(ack + cp + end)\n"
                "if sys.argv[1] == 'stdio':\n"
                "    interact(sys.argv[2], sys.stdin.buffer, lambda d: sys.stdout.buffer.write(d) and sys.stdout.buffer.flush())\n",
                encoding="utf-8",
            )
            ns: dict[str, object] = {}
            exec(w_path.read_text(encoding="utf-8").replace("if sys.argv[1] == 'stdio':", "if False:"), ns)
            interact = ns["interact"]

            cases = [
                ("early-ok", True, None),
                ("alias-agree", True, None),
                ("early-token", False, "token mismatch"),
                ("early-seq", False, "seq mismatch"),
                ("early-id", False, "steer_id mismatch"),
                ("alias-cp", False, "conflicting token and steer_token"),
                ("alias-ack", False, "conflicting token and steerToken"),
            ]
            for transport in ("unix", "stdio"):
                for idx, (mode, want_ok, err_sub) in enumerate(cases):
                    if transport == "unix":
                        sock_path = root / f"r4_{idx}.sock"
                        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        srv.bind(str(sock_path))
                        srv.listen(4)
                        srv.settimeout(3)

                        def serve(cur_mode: str = mode, cur_srv: socket.socket = srv) -> None:
                            try:
                                conn, _ = cur_srv.accept()
                            except OSError:
                                return
                            with conn, conn.makefile("rb") as r:
                                conn.settimeout(3)
                                try:
                                    interact(cur_mode, r, conn.sendall, cur_srv)  # type: ignore[operator]
                                except OSError:
                                    pass

                        th = threading.Thread(target=serve, daemon=True)
                        th.start()
                        try:
                            res = subprocess.run(
                                [
                                    "bash",
                                    str(BENCH_SH),
                                    "--steer-socket",
                                    str(sock_path),
                                    "--steer-turns",
                                    "1",
                                    "--timeout",
                                    "1.5",
                                    "--chunk-timeout",
                                    "0.8",
                                ],
                                capture_output=True,
                                text=True,
                                env={**os.environ, "AUG_READONLY_GATE": "1"},
                                check=False,
                            )
                        finally:
                            srv.close()
                            th.join(timeout=1)
                    else:
                        res = subprocess.run(
                            [
                                "bash",
                                str(BENCH_SH),
                                "--steer-cmd",
                                f"/usr/bin/python3 -IB {w_path} stdio {mode}",
                                "--steer-turns",
                                "1",
                                "--timeout",
                                "1.5",
                                "--chunk-timeout",
                                "0.8",
                            ],
                            capture_output=True,
                            text=True,
                            env={**os.environ, "AUG_READONLY_GATE": "1"},
                            check=False,
                        )
                    if want_ok:
                        self.assertEqual(res.returncode, 0, (transport, mode, res.stderr))
                        if transport == "stdio" and mode == "early-ok":
                            s = json.loads(res.stdout)["multi_turn_steer"]
                            self.assertLess(s["steer_absorb_ms"]["median"], s["steer_ack_ms"]["median"])
                    else:
                        self.assertEqual(res.returncode, 1, (transport, mode, res.stdout, res.stderr))
                        assert err_sub is not None
                        self.assertIn(err_sub, res.stderr, (transport, mode, res.stderr))

    def test_a2o_r5_strict_json_types_and_unix_ack_multiplexing(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            w_path = root / "r5_worker.py"
            w_path.write_text(
                "import json, sys, time\n"
                "def pack(**kw):\n"
                "    return (json.dumps({'jsonrpc': '2.0', **kw}, separators=(',', ':')) + '\\n').encode('utf-8')\n"
                "def interact(mode, r, w, server=None):\n"
                "    run = json.loads(r.readline())\n"
                "    tid = run['params']['turn_id']\n"
                "    w(pack(method='turn/started', params={'turn_id': tid}))\n"
                "    if server:\n"
                "        s2, _ = server.accept()\n"
                "        s2.settimeout(2)\n"
                "        f2 = s2.makefile('rb')\n"
                "        sreq = json.loads(f2.readline())\n"
                "    else:\n"
                "        sreq = json.loads(r.readline())\n"
                "    ack_res = {'accepted': True, 'turnId': tid, 'token': 'blue', 'seq': 7, 'steer_id': sreq['id']}\n"
                "    cp_p = {'turn_id': tid, 'tool': 'steer', 'status': 'absorbed', 'token': 'blue', 'seq': 7, 'request_id': sreq['id']}\n"
                "    if mode.endswith('bool-cp') or mode.endswith('bool-ack'):\n"
                "        cp_p.pop('token')\n"
                "        ack_res.pop('token')\n"
                "        target = cp_p if mode.endswith('bool-cp') else ack_res\n"
                "        target.update({'token': 1, 'steerToken': True})\n"
                "    elif mode.endswith('bool-pair'):\n"
                "        ack_res['token'] = 1\n"
                "        cp_p['token'] = True\n"
                "    elif mode.endswith('bool-sequence'):\n"
                "        ack_res['seq'] = 1\n"
                "        cp_p['seq'] = True\n"
                "    elif mode.endswith('bool-only'):\n"
                "        ack_res.pop('seq')\n"
                "        cp_p['seq'] = True\n"
                "    elif mode.endswith('negative-control'):\n"
                "        ack_res['seq'] = 2\n"
                "        cp_p['seq'] = True\n"
                "    elif mode.endswith('numeric-control'):\n"
                "        ack_res['seq'] = 1\n"
                "        cp_p['seq'] = 1\n"
                "    ack = pack(id=sreq['id'], result=ack_res)\n"
                "    cp = pack(method='turn/checkpoint', params=cp_p)\n"
                "    end = pack(id=run['id'], result={'ok': True, 'turn_id': tid})\n"
                "    if server:\n"
                "        try:\n"
                "            if mode.startswith('early-'):\n"
                "                w(cp)\n"
                "            if mode == 'early-delay':\n"
                "                time.sleep(0.25)\n"
                "            s2.sendall(ack)\n"
                "            if mode == 'late-eof':\n"
                "                w(cp + end)\n"
                "                time.sleep(0.25)\n"
                "                return\n"
                "            if mode == 'late-trailing-ack':\n"
                "                w(cp + end)\n"
                "                time.sleep(0.03)\n"
                "                s2.sendall(ack)\n"
                "                return\n"
                "            f2.close()\n"
                "            s2.close()\n"
                "            w(end if mode.startswith('early-') else (cp + end))\n"
                "        finally:\n"
                "            try:\n"
                "                f2.close()\n"
                "            except Exception:\n"
                "                pass\n"
                "            try:\n"
                "                s2.close()\n"
                "            except Exception:\n"
                "                pass\n"
                "    else:\n"
                "        if mode.startswith('early-'):\n"
                "            w(cp + ack + end)\n"
                "        else:\n"
                "            w(ack + cp + end)\n"
                "if sys.argv[1] == 'stdio':\n"
                "    interact(sys.argv[2], sys.stdin.buffer, lambda d: sys.stdout.buffer.write(d) and sys.stdout.buffer.flush())\n",
                encoding="utf-8",
            )
            ns: dict[str, object] = {}
            exec(w_path.read_text(encoding="utf-8").replace("if sys.argv[1] == 'stdio':", "if False:"), ns)
            interact = ns["interact"]

            bool_cases = [
                (f"{order}-{item}", item == "numeric-control")
                for order in ("early", "late")
                for item in ("bool-cp", "bool-ack", "bool-pair", "bool-sequence", "bool-only", "negative-control", "numeric-control")
            ]
            for transport in ("unix", "stdio"):
                t_cases = list(bool_cases)
                if transport == "unix":
                    t_cases += [("early-delay", True), ("late-eof", True), ("late-trailing-ack", False)]
                for idx, (mode, want_ok) in enumerate(t_cases):
                    if transport == "unix":
                        sock_path = root / f"r5_{idx}.sock"
                        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        srv.bind(str(sock_path))
                        srv.listen(4)
                        srv.settimeout(3)

                        def serve(cur_mode: str = mode, cur_srv: socket.socket = srv) -> None:
                            try:
                                conn, _ = cur_srv.accept()
                            except OSError:
                                return
                            with conn, conn.makefile("rb") as r:
                                conn.settimeout(3)
                                try:
                                    interact(cur_mode, r, conn.sendall, cur_srv)  # type: ignore[operator]
                                except OSError:
                                    pass

                        th = threading.Thread(target=serve, daemon=True)
                        th.start()
                        try:
                            res = subprocess.run(
                                [
                                    "bash",
                                    str(BENCH_SH),
                                    "--steer-socket",
                                    str(sock_path),
                                    "--steer-turns",
                                    "1",
                                    "--timeout",
                                    "1.5",
                                    "--chunk-timeout",
                                    "0.8",
                                ],
                                capture_output=True,
                                text=True,
                                env={**os.environ, "AUG_READONLY_GATE": "1"},
                                check=False,
                            )
                        finally:
                            srv.close()
                            th.join(timeout=1)
                    else:
                        res = subprocess.run(
                            [
                                "bash",
                                str(BENCH_SH),
                                "--steer-cmd",
                                f"/usr/bin/python3 -IB {w_path} stdio {mode}",
                                "--steer-turns",
                                "1",
                                "--timeout",
                                "1.5",
                                "--chunk-timeout",
                                "0.8",
                            ],
                            capture_output=True,
                            text=True,
                            env={**os.environ, "AUG_READONLY_GATE": "1"},
                            check=False,
                        )
                    if want_ok:
                        self.assertEqual(res.returncode, 0, (transport, mode, res.stderr))
                        steer = json.loads(res.stdout)["multi_turn_steer"]
                        if mode == "early-delay":
                            self.assertGreater(steer["steer_ack_ms"]["median"], 200.0)
                            self.assertLess(steer["steer_absorb_ms"]["median"], 50.0)
                        elif mode == "late-eof":
                            self.assertLess(steer["steer_ack_ms"]["median"], 50.0)
                            self.assertLess(steer["steer_absorb_ms"]["median"], 50.0)
                            self.assertLess(steer["turn_total_ms"]["median"], 50.0)
                    else:
                        self.assertEqual(res.returncode, 1, (transport, mode, res.stdout, res.stderr))
                        self.assertIn("BENCH_REFUSED:", res.stderr, (transport, mode, res.stderr))

    def test_a2o_r6_unix_turn_boundary_and_run_result_type_validation(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            # 1. A2O-R6-01: Unix turn boundary stops at first final result regardless of write splitting
            for idx, (order, split, want_ok) in enumerate(
                [
                    ("normal", False, True),
                    ("normal", True, True),
                    ("late", False, False),
                    ("late", True, False),
                    ("extra", False, True),
                    ("extra", True, True),
                ]
            ):
                sock_path = root / f"r6_b_{idx}.sock"
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.bind(str(sock_path))
                srv.listen(4)
                srv.settimeout(3)

                def serve_boundary(
                    cur_order: str = order,
                    cur_split: bool = split,
                    cur_srv: socket.socket = srv,
                ) -> None:
                    try:
                        conn, _ = cur_srv.accept()
                    except OSError:
                        return
                    with conn, conn.makefile("rb") as r:
                        conn.settimeout(3)
                        run = json.loads(r.readline())
                        tid = run["params"]["turn_id"]
                        conn.sendall(
                            (json.dumps({"jsonrpc": "2.0", "method": "turn/started", "params": {"turn_id": tid}}) + "\n").encode("utf-8")
                        )
                        s2, _ = cur_srv.accept()
                        with s2, s2.makefile("rb") as f2:
                            s2.settimeout(3)
                            sreq = json.loads(f2.readline())
                            ack = (
                                json.dumps(
                                    {"jsonrpc": "2.0", "id": sreq["id"], "result": {"accepted": True, "turnId": tid}}
                                )
                                + "\n"
                            ).encode("utf-8")
                            cp = (
                                json.dumps(
                                    {
                                        "jsonrpc": "2.0",
                                        "method": "turn/checkpoint",
                                        "params": {"turn_id": tid, "tool": "steer", "status": "absorbed"},
                                    }
                                )
                                + "\n"
                            ).encode("utf-8")
                            fin = (
                                json.dumps({"jsonrpc": "2.0", "id": run["id"], "result": {"ok": True, "turn_id": tid}})
                                + "\n"
                            ).encode("utf-8")
                            if cur_order == "normal":
                                first, second = cp, fin
                            elif cur_order == "late":
                                first, second = fin, cp
                            else:
                                first, second = cp + fin, cp
                            s2.sendall(ack)
                            if cur_split:
                                conn.sendall(first)
                                time.sleep(0.05)
                                conn.sendall(second)
                            else:
                                conn.sendall(first + second)
                            time.sleep(0.08)

                th = threading.Thread(target=serve_boundary, daemon=True)
                th.start()
                try:
                    res = subprocess.run(
                        [
                            "bash",
                            str(BENCH_SH),
                            "--steer-socket",
                            str(sock_path),
                            "--steer-turns",
                            "1",
                            "--timeout",
                            "1.5",
                            "--chunk-timeout",
                            "0.8",
                        ],
                        capture_output=True,
                        text=True,
                        env={**os.environ, "AUG_READONLY_GATE": "1"},
                        check=False,
                    )
                finally:
                    srv.close()
                    th.join(timeout=1)

                if want_ok:
                    self.assertEqual(res.returncode, 0, (order, split, res.stderr))
                    steer = json.loads(res.stdout)["multi_turn_steer"]
                    self.assertEqual(steer["turns_measured"], 1)
                else:
                    self.assertEqual(res.returncode, 1, (order, split, res.stdout, res.stderr))
                    self.assertEqual(res.stdout, "")
                    self.assertTrue(res.stderr.startswith("BENCH_REFUSED:"), res.stderr)

            # 2. A2O-R6-02: Both transports refuse missing and falsy/non-dict turn/run result
            w_path = root / "r6_types_worker.py"
            w_path.write_text(
                "import json, sys\n"
                "def pack(**kw):\n"
                "    return (json.dumps({'jsonrpc': '2.0', **kw}, separators=(',', ':')) + '\\n').encode('utf-8')\n"
                "def interact(mode, r, w, server=None):\n"
                "    run = json.loads(r.readline())\n"
                "    tid = run['params']['turn_id']\n"
                "    w(pack(method='turn/started', params={'turn_id': tid}))\n"
                "    if server:\n"
                "        s2, _ = server.accept()\n"
                "        s2.settimeout(2)\n"
                "        f2 = s2.makefile('rb')\n"
                "        sreq = json.loads(f2.readline())\n"
                "        s2.sendall(pack(id=sreq['id'], result={'accepted': True, 'turnId': tid}))\n"
                "        f2.close()\n"
                "        s2.close()\n"
                "    else:\n"
                "        sreq = json.loads(r.readline())\n"
                "        w(pack(id=sreq['id'], result={'accepted': True, 'turnId': tid}))\n"
                "    cp = pack(method='turn/checkpoint', params={'turn_id': tid, 'tool': 'steer', 'status': 'absorbed'})\n"
                "    vals = {\n"
                "        'object': {'ok': True, 'turn_id': tid},\n"
                "        'false': False,\n"
                "        'null': None,\n"
                "        'zero': 0,\n"
                "        'empty_str': '',\n"
                "        'empty_list': [],\n"
                "        'true': True,\n"
                "        'one': 1,\n"
                "        'nonempty_list': [1],\n"
                "    }\n"
                "    fin = {'id': run['id']}\n"
                "    if mode != 'missing':\n"
                "        fin['result'] = vals[mode]\n"
                "    w(cp + pack(**fin))\n"
                "if sys.argv[1] == 'stdio':\n"
                "    interact(sys.argv[2], sys.stdin.buffer, lambda d: sys.stdout.buffer.write(d) and sys.stdout.buffer.flush())\n",
                encoding="utf-8",
            )
            ns: dict[str, object] = {}
            exec(w_path.read_text(encoding="utf-8").replace("if sys.argv[1] == 'stdio':", "if False:"), ns)
            interact = ns["interact"]

            result_modes = [
                ("object", True, None),
                ("missing", False, "turn/run result missing"),
                ("false", False, "turn/run result result must be object"),
                ("null", False, "turn/run result result must be object"),
                ("zero", False, "turn/run result result must be object"),
                ("empty_str", False, "turn/run result result must be object"),
                ("empty_list", False, "turn/run result result must be object"),
                ("true", False, "turn/run result result must be object"),
                ("one", False, "turn/run result result must be object"),
                ("nonempty_list", False, "turn/run result result must be object"),
            ]
            for transport in ("unix", "stdio"):
                for idx, (mode, want_ok, err_sub) in enumerate(result_modes):
                    if transport == "unix":
                        sock_path = root / f"r6_t_{idx}.sock"
                        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        srv.bind(str(sock_path))
                        srv.listen(4)
                        srv.settimeout(3)

                        def serve_t(cur_mode: str = mode, cur_srv: socket.socket = srv) -> None:
                            try:
                                conn, _ = cur_srv.accept()
                            except OSError:
                                return
                            with conn, conn.makefile("rb") as r:
                                conn.settimeout(3)
                                try:
                                    interact(cur_mode, r, conn.sendall, cur_srv)  # type: ignore[operator]
                                except OSError:
                                    pass

                        th = threading.Thread(target=serve_t, daemon=True)
                        th.start()
                        try:
                            res = subprocess.run(
                                [
                                    "bash",
                                    str(BENCH_SH),
                                    "--steer-socket",
                                    str(sock_path),
                                    "--steer-turns",
                                    "1",
                                    "--timeout",
                                    "1.5",
                                    "--chunk-timeout",
                                    "0.8",
                                ],
                                capture_output=True,
                                text=True,
                                env={**os.environ, "AUG_READONLY_GATE": "1"},
                                check=False,
                            )
                        finally:
                            srv.close()
                            th.join(timeout=1)
                    else:
                        res = subprocess.run(
                            [
                                "bash",
                                str(BENCH_SH),
                                "--steer-cmd",
                                f"/usr/bin/python3 -IB {w_path} stdio {mode}",
                                "--steer-turns",
                                "1",
                                "--timeout",
                                "1.5",
                                "--chunk-timeout",
                                "0.8",
                            ],
                            capture_output=True,
                            text=True,
                            env={**os.environ, "AUG_READONLY_GATE": "1"},
                            check=False,
                        )
                    if want_ok:
                        self.assertEqual(res.returncode, 0, (transport, mode, res.stderr))
                    else:
                        self.assertEqual(res.returncode, 1, (transport, mode, res.stdout, res.stderr))
                        self.assertEqual(res.stdout, "")
                        assert err_sub is not None
                        self.assertIn(err_sub, res.stderr, (transport, mode, res.stderr))

    def test_a2o_r7_split_pre_steer_and_near_mib_adjacent_frames(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            w_path = root / "r7_worker.py"
            w_path.write_text(
                "import json, sys, time\n"
                "MAX_LINE_BYTES = 1024 * 1024\n"
                "def pack(**kw):\n"
                "    return (json.dumps(kw, separators=(',', ':')) + '\\n').encode('utf-8')\n"
                "def interact(mode, r, w, srv=None):\n"
                "    req = json.loads(r.readline())\n"
                "    tid = req['params']['turn_id']\n"
                "    started = pack(jsonrpc='2.0', method='turn/started', params={'turnId': tid})\n"
                "    cp = pack(jsonrpc='2.0', method='turn/checkpoint', params={'turnId': tid, 'tool': 'steer', 'status': 'absorbed'})\n"
                "    delta = pack(jsonrpc='2.0', method='turn/delta', params={'turnId': tid, 'text': 'hi'})\n"
                "    fin = pack(jsonrpc='2.0', id=req['id'], result={'turnId': tid, 'ok': True})\n"
                "    if mode in ('last_byte', 'split_status', 'split_delta_ok'):\n"
                "        cut = -1 if mode != 'split_status' else cp.index(b'absorbed') + 2\n"
                "        pre = cp[:cut] if mode != 'split_delta_ok' else delta[:cut]\n"
                "        rest = cp[cut:] if mode != 'split_delta_ok' else delta[cut:]\n"
                "        w(started + pre)\n"
                "        if srv is not None:\n"
                "            c2, _ = srv.accept()\n"
                "            r2 = c2.makefile('rb')\n"
                "            w2 = c2.sendall\n"
                "        else:\n"
                "            r2, w2 = r, w\n"
                "        try:\n"
                "            sreq = json.loads(r2.readline())\n"
                "            ack = pack(jsonrpc='2.0', id=sreq['id'], result={'turnId': tid, 'accepted': True})\n"
                "            tail = (rest + cp + fin) if mode == 'split_delta_ok' else (rest + fin)\n"
                "            if srv is not None:\n"
                "                w(tail)\n"
                "                time.sleep(0.01)\n"
                "                w2(ack)\n"
                "            else:\n"
                "                stail = (rest + ack + cp + fin) if mode == 'split_delta_ok' else (rest + ack + fin)\n"
                "                w2(stail)\n"
                "        finally:\n"
                "            if srv is not None:\n"
                "                r2.close()\n"
                "                c2.close()\n"
                "        return\n"
                "    def near_delta(n):\n"
                "        base = pack(jsonrpc='2.0', method='turn/delta', params={'turnId': tid, 'text': ''})\n"
                "        return pack(jsonrpc='2.0', method='turn/delta', params={'turnId': tid, 'text': 'd' * (n - (len(base) - 1))})\n"
                "    def near_cp(n):\n"
                "        base = pack(jsonrpc='2.0', method='turn/checkpoint', params={'turnId': tid, 'tool': 'steer', 'status': 'absorbed', 'pad': ''})\n"
                "        return pack(jsonrpc='2.0', method='turn/checkpoint', params={'turnId': tid, 'tool': 'steer', 'status': 'absorbed', 'pad': 'x' * (n - (len(base) - 1))})\n"
                "    def near_fin(n):\n"
                "        base = pack(jsonrpc='2.0', id=req['id'], result={'turnId': tid, 'ok': True, 'pad': ''})\n"
                "        return pack(jsonrpc='2.0', id=req['id'], result={'turnId': tid, 'ok': True, 'pad': 'y' * (n - (len(base) - 1))})\n"
                "    w(started)\n"
                "    if srv is not None:\n"
                "        c2, _ = srv.accept()\n"
                "        r2 = c2.makefile('rb')\n"
                "        w2 = c2.sendall\n"
                "    else:\n"
                "        r2, w2 = r, w\n"
                "    try:\n"
                "        sreq = json.loads(r2.readline())\n"
                "        ack = pack(jsonrpc='2.0', id=sreq['id'], result={'turnId': tid, 'accepted': True})\n"
                "        w2(ack)\n"
                "    finally:\n"
                "        if srv is not None:\n"
                "            r2.close()\n"
                "            c2.close()\n"
                "    if srv is not None:\n"
                "        time.sleep(0.01)\n"
                "    if mode == 'adj_cp_fin':\n"
                "        w(near_cp(MAX_LINE_BYTES - 16) + near_fin(MAX_LINE_BYTES - 16))\n"
                "    elif mode == 'adj_delta_cp':\n"
                "        w(near_delta(MAX_LINE_BYTES - 16) + near_cp(MAX_LINE_BYTES - 16) + fin)\n"
                "    elif mode == 'fin_then_trailing':\n"
                "        w(cp + near_fin(MAX_LINE_BYTES - 16) + (b'x' * 2048))\n"
                "    elif mode == 'oversized':\n"
                "        w(near_fin(MAX_LINE_BYTES + 1))\n"
                "    else:\n"
                "        raise ValueError(mode)\n"
                "if sys.argv[1] == 'stdio':\n"
                "    interact(sys.argv[2], sys.stdin.buffer, lambda d: sys.stdout.buffer.write(d) and sys.stdout.buffer.flush())\n",
                encoding="utf-8",
            )
            ns: dict[str, object] = {}
            exec(w_path.read_text(encoding="utf-8").replace("if sys.argv[1] == 'stdio':", "if False:"), ns)
            interact = ns["interact"]

            cases = [
                ("last_byte", False, "steer absorbed before steer sent"),
                ("split_status", False, "steer absorbed before steer sent"),
                ("split_delta_ok", True, None),
                ("adj_cp_fin", True, None),
                ("adj_delta_cp", True, None),
                ("fin_then_trailing", True, None),
                ("oversized", False, "oversized JSON-RPC line"),
            ]
            for transport in ("unix", "stdio"):
                for idx, (mode, want_ok, err_sub) in enumerate(cases):
                    if transport == "unix":
                        sock_path = root / f"r7_t_{idx}.sock"
                        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        srv.bind(str(sock_path))
                        srv.listen(4)
                        srv.settimeout(3)

                        def serve_r7(cur_mode: str = mode, cur_srv: socket.socket = srv) -> None:
                            try:
                                conn, _ = cur_srv.accept()
                            except OSError:
                                return
                            with conn, conn.makefile("rb") as r:
                                conn.settimeout(3)
                                try:
                                    interact(cur_mode, r, conn.sendall, cur_srv)  # type: ignore[operator]
                                except OSError:
                                    pass

                        th = threading.Thread(target=serve_r7, daemon=True)
                        th.start()
                        try:
                            res = subprocess.run(
                                [
                                    "bash",
                                    str(BENCH_SH),
                                    "--steer-socket",
                                    str(sock_path),
                                    "--steer-turns",
                                    "1",
                                    "--timeout",
                                    "2.0",
                                    "--chunk-timeout",
                                    "1.0",
                                ],
                                capture_output=True,
                                text=True,
                                env={**os.environ, "AUG_READONLY_GATE": "1"},
                                check=False,
                            )
                        finally:
                            srv.close()
                            th.join(timeout=1)
                    else:
                        res = subprocess.run(
                            [
                                "bash",
                                str(BENCH_SH),
                                "--steer-cmd",
                                f"/usr/bin/python3 -IB {w_path} stdio {mode}",
                                "--steer-turns",
                                "1",
                                "--timeout",
                                "2.0",
                                "--chunk-timeout",
                                "1.0",
                            ],
                            capture_output=True,
                            text=True,
                            env={**os.environ, "AUG_READONLY_GATE": "1"},
                            check=False,
                        )
                    if want_ok:
                        self.assertEqual(res.returncode, 0, (transport, mode, res.stderr))
                    else:
                        self.assertEqual(res.returncode, 1, (transport, mode, res.stdout, res.stderr))
                        self.assertEqual(res.stdout, "")
                        assert err_sub is not None
                        self.assertIn(err_sub, res.stderr, (transport, mode, res.stderr))

    def test_a2o_r8_exact_mib_ack_boundary(self) -> None:
        with _short_sock_tmpdir() as td:
            root = Path(td)
            w_path = root / "r8_worker.py"
            w_path.write_text(
                "import json, sys, time\n"
                "LIMIT = 1024 * 1024\n"
                "def pack(obj, target=0):\n"
                "    def enc():\n"
                "        return json.dumps(obj, separators=(',', ':'), ensure_ascii=True).encode('ascii')\n"
                "    if target:\n"
                "        obj['result']['detail'] = ''\n"
                "        obj['result']['detail'] = 'x' * (target - len(enc()))\n"
                "    wire = enc()\n"
                "    assert not target or len(wire) == target\n"
                "    return wire + b'\\n'\n"
                "def interact(mode, r, w, srv=None):\n"
                "    req = json.loads(r.readline())\n"
                "    tid = req['params']['turn_id']\n"
                "    w(pack({'jsonrpc': '2.0', 'method': 'turn/started', 'params': {'turnId': tid}}))\n"
                "    if srv is not None:\n"
                "        c2, _ = srv.accept()\n"
                "        r2 = c2.makefile('rb')\n"
                "        w2 = c2.sendall\n"
                "    else:\n"
                "        r2, w2 = r, w\n"
                "    try:\n"
                "        sreq = json.loads(r2.readline())\n"
                "        sizes = {\n"
                "            'limit_minus_1': LIMIT - 1,\n"
                "            'limit_joined': LIMIT,\n"
                "            'limit_split': LIMIT,\n"
                "            'limit_plus_1': LIMIT + 1,\n"
                "            'dup_after_exact': LIMIT,\n"
                "        }\n"
                "        ack = pack({'jsonrpc': '2.0', 'id': sreq['id'], 'result': {'accepted': True}}, sizes[mode])\n"
                "        if mode == 'limit_split':\n"
                "            w2(ack[:-1])\n"
                "            time.sleep(0.01)\n"
                "            w2(ack[-1:])\n"
                "        elif mode == 'dup_after_exact':\n"
                "            w2(ack + b'x')\n"
                "        else:\n"
                "            w2(ack)\n"
                "    finally:\n"
                "        if srv is not None:\n"
                "            r2.close()\n"
                "            c2.close()\n"
                "    cp = pack({'jsonrpc': '2.0', 'method': 'turn/checkpoint', 'params': {'turnId': tid, 'tool': 'steer', 'status': 'absorbed'}})\n"
                "    fin = pack({'jsonrpc': '2.0', 'id': req['id'], 'result': {'turnId': tid, 'ok': True}})\n"
                "    try:\n"
                "        w(cp + fin)\n"
                "    except (BrokenPipeError, ConnectionResetError):\n"
                "        pass\n"
                "if sys.argv[1] == 'stdio':\n"
                "    interact(sys.argv[2], sys.stdin.buffer, lambda d: sys.stdout.buffer.write(d) and sys.stdout.buffer.flush())\n",
                encoding="utf-8",
            )
            ns: dict[str, object] = {}
            exec(w_path.read_text(encoding="utf-8").replace("if sys.argv[1] == 'stdio':", "if False:"), ns)
            interact = ns["interact"]

            cases = [
                ("unix", "limit_minus_1", True, None),
                ("unix", "limit_joined", True, None),
                ("unix", "limit_split", True, None),
                ("unix", "limit_plus_1", False, "oversized JSON-RPC line"),
                ("unix", "dup_after_exact", False, "duplicate turn/steer ACK"),
                ("stdio", "limit_minus_1", True, None),
                ("stdio", "limit_joined", True, None),
                ("stdio", "limit_split", True, None),
                ("stdio", "limit_plus_1", False, "oversized JSON-RPC line"),
            ]
            for idx, (transport, mode, want_ok, err_sub) in enumerate(cases):
                if transport == "unix":
                    sock_path = root / f"r8_t_{idx}.sock"
                    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    srv.bind(str(sock_path))
                    srv.listen(4)
                    srv.settimeout(3)

                    def serve_r8(cur_mode: str = mode, cur_srv: socket.socket = srv) -> None:
                        try:
                            conn, _ = cur_srv.accept()
                        except OSError:
                            return
                        with conn, conn.makefile("rb") as r:
                            conn.settimeout(3)
                            try:
                                interact(cur_mode, r, conn.sendall, cur_srv)  # type: ignore[operator]
                            except OSError:
                                pass

                    th = threading.Thread(target=serve_r8, daemon=True)
                    th.start()
                    try:
                        res = subprocess.run(
                            [
                                "bash",
                                str(BENCH_SH),
                                "--steer-socket",
                                str(sock_path),
                                "--steer-turns",
                                "1",
                                "--timeout",
                                "2.0",
                                "--chunk-timeout",
                                "1.0",
                            ],
                            capture_output=True,
                            text=True,
                            env={**os.environ, "AUG_READONLY_GATE": "1"},
                            check=False,
                        )
                    finally:
                        srv.close()
                        th.join(timeout=1)
                else:
                    res = subprocess.run(
                        [
                            "bash",
                            str(BENCH_SH),
                            "--steer-cmd",
                            f"/usr/bin/python3 -IB {w_path} stdio {mode}",
                            "--steer-turns",
                            "1",
                            "--timeout",
                            "2.0",
                            "--chunk-timeout",
                            "1.0",
                        ],
                        capture_output=True,
                        text=True,
                        env={**os.environ, "AUG_READONLY_GATE": "1"},
                        check=False,
                    )
                if want_ok:
                    self.assertEqual(res.returncode, 0, (transport, mode, res.stderr))
                else:
                    self.assertEqual(res.returncode, 1, (transport, mode, res.stdout, res.stderr))
                    self.assertEqual(res.stdout, "")
                    assert err_sub is not None
                    self.assertIn(err_sub, res.stderr, (transport, mode, res.stderr))


if __name__ == "__main__":
    unittest.main(verbosity=2)
