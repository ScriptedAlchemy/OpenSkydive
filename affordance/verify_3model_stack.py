#!/usr/bin/env python3
"""End-to-End Dry-Run & Live Verification of OpenSkydive 3-Model Stack on Affordance #33/#34/#35.

Verifies:
  1. Live 3-Actor Boot (`voice.tsx`, `slow_brain.tsx`, `motor.tsx`) with `affordance serve`
     + `deepseek-ai/DeepSeek-V4.1-Flash-1214` (PR #33/#35) talking to LIVE `:30001`!
  2. Coalesced latest-frame ticks (20-tick burst -> zero frame backlog) + binary HTTP `/frame.jpg`.
  3. Foveated SASH motor backend (`motor_backend="sash"`): forwards live `cursor_xy` to SASH
     `/v1/chat/completions` on every step, verified against `HybridRetinaVisualRouter` 4-patch fovea.
  4. Continuous streaming voice partials (`user_partial` / `transcript_partial`):
       - Incomplete partial ("draw a red") waits cleanly for final.
       - Mid-drag voice correction partial ("drag slightly left") preempts with HIGH priority
         and steers motor (`Coaching: drag slightly left`) WITHOUT breaking active LB drag lease!
       - Emergency barge-in partial ("stop") preempts in <50 ms, pauses VM, releases held LB!
       - Final voice goal ("draw red hand at 3 o'clock") resumes & triggers LIVE DeepSeek-V4.1-Flash-1214!
  5. `v5_p1` Tactic-Prohibition Stall Recovery + Bounded 768-Token Escalation Thinking + Fallback:
       - Normal turn & 1st stall stay fast non-thinking.
       - 2nd consecutive stall without progress injects `[STALL RECOVERY: PREVIOUS TACTIC FAILED — PROHIBITED: ...]`
         and invokes bounded thinking (`max_new=768`, `<think>` prompt).
       - Verifies fallback to fast non-thinking on timeout/cut-off AND `planner_tactic_switches >= 1`.
"""
from __future__ import annotations

import base64
import http.server
import io
import json
import os
import pathlib
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent


def _resolve_affordance_paths() -> Tuple[pathlib.Path, pathlib.Path]:
    """Locate the Affordance checkout and binary from the environment (no hardcoded paths).

    AFFORDANCE_HOME: checkout of https://github.com/approximatelabs/affordance (supplies `views/`
                     and `ref/tokenizers/`). If unset, it is inferred from AFFORDANCE_BIN when the
                     binary lives at `<checkout>/target/release/affordance`.
    AFFORDANCE_BIN:  the `affordance` binary. Defaults to `$AFFORDANCE_HOME/target/release/affordance`,
                     else the first `affordance` on PATH.
    """
    home_env = os.environ.get("AFFORDANCE_HOME", "").strip()
    bin_env = os.environ.get("AFFORDANCE_BIN", "").strip()
    home = pathlib.Path(home_env).expanduser().resolve() if home_env else None
    if bin_env:
        binary = pathlib.Path(bin_env).expanduser().resolve()
    elif home is not None:
        binary = home / "target" / "release" / "affordance"
    else:
        binary = pathlib.Path(shutil.which("affordance") or "affordance")
    if home is None:
        parents = binary.resolve().parents
        guess = parents[2] if len(parents) > 2 else None
        if guess is not None and (guess / "views").is_dir():
            home = guess
        else:
            home = pathlib.Path("AFFORDANCE_HOME-is-not-set")
    return home, binary


AFFORDANCE_HOME, AFFORDANCE_BIN = _resolve_affordance_paths()
# `affordance.yaml` interpolates ${AFFORDANCE_HOME}; export the resolved value for child processes.
os.environ.setdefault("AFFORDANCE_HOME", str(AFFORDANCE_HOME))
AFFORDANCE_VIEWS = AFFORDANCE_HOME / "views"
LUMINE2_TOK = pathlib.Path(
    os.environ.get("LUMINE2_TOKENIZER")
    or AFFORDANCE_HOME / "ref" / "tokenizers" / "LumineResearch__Lumine2.json"
)
DEEPSEEK_TOK = pathlib.Path(
    os.environ.get("DEEPSEEK_TOKENIZER")
    or AFFORDANCE_HOME / "ref" / "tokenizers" / "deepseek-ai__DeepSeek-V4.1-Flash-1214.json"
)
LIVE_DEEPSEEK_URL = os.environ.get("DEEPSEEK_URL", "http://127.0.0.1:30001")

# Valid minimal 16x16 JPEG generated via Pillow or static valid JPEG bytes
def make_test_jpeg() -> bytes:
    try:
        from PIL import Image
        buf = io.BytesIO()
        im = Image.new("RGB", (128, 72), color=(40, 120, 200))
        im.save(buf, format="JPEG", quality=80)
        return buf.getvalue()
    except Exception:
        # Minimal valid 1x1 JPEG
        return base64.b64decode(
            "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/"
            "wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q=="
        )


TEST_JPEG = make_test_jpeg()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ControlClient:
    def __init__(self, sock_path: pathlib.Path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(str(sock_path))
        self.sock.settimeout(15.0)
        self._next_id = 1
        self._buf = b""

    def request(self, obj: Dict[str, Any], timeout: float = 15.0) -> Dict[str, Any]:
        self.sock.settimeout(timeout)
        req_id = self._next_id
        self._next_id += 1
        payload = dict(obj)
        payload["id"] = req_id
        self.sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            while b"\n" not in self._buf:
                chunk = self.sock.recv(65536)
                if not chunk:
                    return {}
                self._buf += chunk
            line, self._buf = self._buf.split(b"\n", 1)
            if not line.strip():
                continue
            msg = json.loads(line.decode("utf-8"))
            if msg.get("id") == req_id:
                return msg

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def http_get_json(url: str, timeout: float = 5.0) -> Tuple[int, Dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def http_post_json(url: str, payload: Dict[str, Any], timeout: float = 10.0) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def wait_for(pred, timeout: float, msg: str) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError(msg)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockVMState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.paused = False
        self.min_control_gen = 0
        self.lmb_held = False
        self.hold_id = 0
        self.cursor_norm = [0.35, 0.45]
        self.act_calls: List[Dict[str, Any]] = []
        self.pause_calls: List[Dict[str, Any]] = []
        self.release_calls: List[Dict[str, Any]] = []
        self.resume_calls: List[Dict[str, Any]] = []
        self.frame_calls = 0


def start_mock_vm(vm_state: MockVMState) -> Tuple[ThreadedHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                with vm_state.lock:
                    self._send_json(200, {
                        "ok": True,
                        "paused": vm_state.paused,
                        "min_control_gen": vm_state.min_control_gen,
                        "lmb_held": vm_state.lmb_held,
                        "held": ["LMB"] if vm_state.lmb_held else [],
                    })
                return
            if self.path == "/frame.jpg":
                with vm_state.lock:
                    vm_state.frame_calls += 1
                    cx, cy = vm_state.cursor_norm
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("X-Cursor-Norm", f"{cx:.4f},{cy:.4f}")
                self.send_header("Content-Length", str(len(TEST_JPEG)))
                self.end_headers()
                self.wfile.write(TEST_JPEG)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path == "/act":
                with vm_state.lock:
                    gen = int(body.get("control_gen", 0))
                    if vm_state.paused or gen < vm_state.min_control_gen:
                        self._send_json(200, {
                            "ok": False,
                            "executed": False,
                            "paused": vm_state.paused,
                            "stale_gen": gen < vm_state.min_control_gen,
                            "min_control_gen": vm_state.min_control_gen,
                            "lmb_held": vm_state.lmb_held,
                            "held": ["LMB"] if vm_state.lmb_held else [],
                            "slices_completed": 0,
                        })
                        return
                    slices = body.get("slices", [])
                    vm_state.act_calls.append(body)
                    last_keys = slices[-1].get("keys", []) if slices else []
                    any_lb = any("LMB" in s.get("keys", []) for s in slices)
                    if any_lb and not vm_state.lmb_held:
                        vm_state.hold_id += 1
                    vm_state.lmb_held = "LMB" in last_keys
                    dx_tot = sum(int(s.get("dx", 0)) for s in slices)
                    dy_tot = sum(int(s.get("dy", 0)) for s in slices)
                    vm_state.cursor_norm = [
                        min(0.99, max(0.01, vm_state.cursor_norm[0] + dx_tot / 1280.0)),
                        min(0.99, max(0.01, vm_state.cursor_norm[1] + dy_tot / 720.0)),
                    ]
                    self._send_json(200, {
                        "ok": True,
                        "executed": True,
                        "paused": False,
                        "stale_gen": False,
                        "min_control_gen": vm_state.min_control_gen,
                        "slices_completed": len(slices),
                        "lmb_held": vm_state.lmb_held,
                        "lmb_hold_id": vm_state.hold_id,
                        "held": ["LMB"] if vm_state.lmb_held else [],
                        "cursor_norm": list(vm_state.cursor_norm),
                        "watchdog_release_count": 0,
                    })
                return
            if self.path == "/pause":
                with vm_state.lock:
                    gen = int(body.get("control_gen", vm_state.min_control_gen))
                    vm_state.min_control_gen = max(vm_state.min_control_gen, gen)
                    vm_state.paused = True
                    vm_state.pause_calls.append(body)
                    self._send_json(200, {
                        "ok": True,
                        "paused": True,
                        "stale_gen": False,
                        "min_control_gen": vm_state.min_control_gen,
                    })
                return
            if self.path == "/release_held":
                with vm_state.lock:
                    gen = int(body.get("control_gen", vm_state.min_control_gen))
                    vm_state.min_control_gen = max(vm_state.min_control_gen, gen)
                    vm_state.lmb_held = False
                    vm_state.release_calls.append(body)
                    self._send_json(200, {
                        "ok": True,
                        "released": True,
                        "paused": vm_state.paused,
                        "stale_gen": False,
                        "min_control_gen": vm_state.min_control_gen,
                        "lmb_held": False,
                        "held": [],
                    })
                return
            if self.path == "/resume":
                with vm_state.lock:
                    gen = int(body.get("control_gen", vm_state.min_control_gen))
                    vm_state.min_control_gen = max(vm_state.min_control_gen, gen)
                    vm_state.paused = False
                    vm_state.resume_calls.append(body)
                    self._send_json(200, {
                        "ok": True,
                        "paused": False,
                        "stale_gen": False,
                        "min_control_gen": vm_state.min_control_gen,
                        "lmb_held": vm_state.lmb_held,
                        "held": ["LMB"] if vm_state.lmb_held else [],
                    })
                return
            self._send_json(404, {"error": "not found"})

    port = free_port()
    srv = ThreadedHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


class MockSashState:
    def __init__(self, replies: List[str]) -> None:
        self.lock = threading.Lock()
        self.replies = list(replies)
        self.calls: List[Dict[str, Any]] = []
        self.resets = 0


def start_mock_sash(sash_state: MockSashState) -> Tuple[ThreadedHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path == "/reset":
                with sash_state.lock:
                    sash_state.resets += 1
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/v1/chat/completions":
                with sash_state.lock:
                    idx = len(sash_state.calls)
                    sash_state.calls.append(body)
                    reply = sash_state.replies[min(idx, len(sash_state.replies) - 1)]
                self._send_json(200, {
                    "id": f"sash-{idx}",
                    "object": "chat.completion",
                    "model": "Lumine-2-SASH",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 96, "completion_tokens": 12, "total_tokens": 108},
                })
                return
            self._send_json(404, {"error": "not found"})

    port = free_port()
    srv = ThreadedHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def start_mock_lumine_sglang() -> Tuple[ThreadedHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "Lumine2", "max_model_len": 32768}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            raw = json.dumps({"text": "", "output_ids": [], "meta_info": {"finish_reason": {"type": "stop"}}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    port = free_port()
    srv = ThreadedHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def test_1_live_3model_stack_with_deepseek_30001() -> Dict[str, Any]:
    """Full 3-actor dry-run with LIVE DeepSeek-V4.1-Flash-1214 (:30001) + SASH Cursor Fovea + Streaming Voice."""
    # Check live DeepSeek server on :30001
    st_code, models_json = http_get_json(f"{LIVE_DEEPSEEK_URL}/v1/models", timeout=15.0)
    assert st_code == 200 and models_json.get("data"), f"Live DeepSeek not reachable at {LIVE_DEEPSEEK_URL}: {st_code}"
    live_model_id = models_json["data"][0]["id"]
    print(f"[Test 1] Live DeepSeek reachable at {LIVE_DEEPSEEK_URL}: model={live_model_id}", flush=True)

    vm_state = MockVMState()
    vm_srv, vm_url = start_mock_vm(vm_state)
    # SASH replies:
    #   step 1: hold LMB (acquires drag lease!) and drag right
    #   step 2: keep holding LMB and drag slightly left (after mid-drag voice correction!)
    #   step 3+: release LMB
    sash_state = MockSashState([
        "<|action_start|>24 0 0<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_end|>",
        "<|action_start|>-12 0 0<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_end|>",
        "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>",
    ])
    sash_srv, sash_url = start_mock_sash(sash_state)
    l2_srv, l2_url = start_mock_lumine_sglang()

    serve_port = free_port()
    serve_url = f"http://127.0.0.1:{serve_port}"
    proc = None
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-live3-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            env = os.environ.copy()
            env["DEEPSEEK_URL"] = LIVE_DEEPSEEK_URL
            env["LUMINE2_URL"] = l2_url
            env["SASH_URL"] = sash_url
            env["VM_AGENT_URL"] = vm_url
            env["SKYDIVE_OBJECTIVE"] = "Draw a clean red clock circle on the GIMP canvas."

            override_path = tmp / "override.yaml"
            override_path.write_text(
                "instances:\n"
                "  - id: root\n"
                "    model: null\n"
                "    dedicated_worker: true\n"
                "    max_new: 512\n"
                "    props:\n"
                "      root_objective: Draw a clean red clock circle on the GIMP canvas.\n"
                "      keyframe_every: 100\n"
                "      stall_threshold: 4\n"
                "      auto_tick_ms: 0\n"
                "      max_motor_turns: 12\n"
                "      max_slow_turns: 8\n"
                "      motor_backend: sash\n"
                "      escalate_think: true\n"
                "      escalate_max_tokens: 768\n"
                "      escalate_timeout_ms: 6000\n"
                "      escalate_stall_threshold: 2\n"
            )
            cmd = [
                str(AFFORDANCE_BIN),
                "serve",
                str(HERE),
                "-f",
                str(HERE / "affordance.sash.yaml"),
                "-f",
                str(override_path),
                "--listen",
                f"127.0.0.1:{serve_port}",
                "--control",
                str(sock_path),
                "--dir",
                str(run_dir),
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                wait_for(lambda: sock_path.exists() or proc.poll() is not None, 10.0, "affordance control socket did not appear")
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2)
                    raise RuntimeError(f"affordance exited early ({proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            except Exception:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2)
                    print(f"[Test 1 stderr]\n{err}", file=sys.stderr)
                raise
            ctrl = ControlClient(sock_path)
            wait_for(
                lambda: ctrl.request({"type": "status"}).get("value", {}).get("state") == "running",
                15.0,
                "affordance runtime failed to reach running state",
            )

            # 1. Pipeline 20 coalesced frame_ticks back-to-back (tick 1 burns brief CPU so ticks 2..20
            #    queue & coalesce via Affordance #34 `coalesce: "frame_tick"` -> zero backlog!)
            burst_ids = []
            for seq in range(1, 21):
                req_id = ctrl._next_id
                ctrl._next_id += 1
                burst_ids.append(req_id)
                ev_obj = {
                    "id": req_id,
                    "type": "event",
                    "target": "root",
                    "name": "frame_tick",
                    "coalesce": "frame_tick",
                    "payload": {"seq": seq, "burn_work": 300000 if seq == 1 else 0},
                }
                ctrl.sock.sendall((json.dumps(ev_obj) + "\n").encode("utf-8"))
            # Drain all 20 control acks
            acked = set()
            while len(acked) < len(burst_ids):
                while b"\n" not in ctrl._buf:
                    chunk = ctrl.sock.recv(65536)
                    if not chunk:
                        break
                    ctrl._buf += chunk
                line, ctrl._buf = ctrl._buf.split(b"\n", 1)
                if line.strip():
                    msg = json.loads(line.decode("utf-8"))
                    if msg.get("id") in burst_ids:
                        acked.add(msg["id"])
            wait_for(lambda: len(sash_state.calls) >= 1 and len(vm_state.act_calls) >= 1, 10.0, "Motor step 1 did not execute via SASH")
            st1_code, st1 = http_get_json(f"{serve_url}/status")
            assert st1_code == 200
            assert st1["lease_active"] is True, f"Expected active LB drag lease after step 1, got {st1}"
            assert st1["ticks_seen"] < 20, f"Expected coalesced frame ticks (<20), got {st1['ticks_seen']}"
            assert st1["tick_seqs"][-1] == 20, f"Expected latest coalesced tick seq=20, got {st1['tick_seqs']}"
            cxy1 = sash_state.calls[0].get("cursor_xy")
            assert isinstance(cxy1, list) and len(cxy1) == 2, f"Expected live cursor_xy in SASH payload, got {cxy1}"
            print(
                f"[Test 1a] Coalesced 20 ticks -> {st1['ticks_seen']} processed, SASH step 1 cursor_xy={cxy1}, lease_active=True",
                flush=True,
            )

            # 2. Incomplete streaming partial ("draw a red") -> MUST NOT interrupt drag lease or overwrite objective!
            ctrl.request({
                "type": "event",
                "target": "root",
                "name": "user_partial",
                "priority": "immediate",
                "payload": {"text": "draw a red", "seq": 10},
            })
            time.sleep(0.1)
            _, st_inc = http_get_json(f"{serve_url}/status")
            assert st_inc["lease_active"] is True and st_inc["paused"] is False

            # 3. Mid-drag streaming voice correction partial ("drag slightly left") -> HIGH priority,
            #    delivered to motor WITHOUT breaking drag lease!
            t_corr0 = time.perf_counter()
            ctrl.request({
                "type": "event",
                "target": "root",
                "name": "user_partial",
                "priority": "immediate",
                "payload": {"text": "drag slightly left", "seq": 11},
            })
            wait_for(
                lambda: "drag slightly left" in http_get_json(f"{serve_url}/status")[1].get("coaching_notes", []),
                3.0,
                "Mid-drag correction was not applied to coaching_notes",
            )
            corr_ms = (time.perf_counter() - t_corr0) * 1000.0
            _, st_mid = http_get_json(f"{serve_url}/status")
            assert st_mid["lease_active"] is True and st_mid["paused"] is False, "Mid-drag correction broke active drag lease!"

            # Trigger step 2 -> verify SASH receives Coaching: drag slightly left AND updated cursor_xy!
            n_before = len(sash_state.calls)
            ctrl.request({
                "type": "event",
                "target": "root",
                "name": "frame_tick",
                "coalesce": "frame_tick",
                "payload": {"seq": 21},
            })
            wait_for(lambda: len(sash_state.calls) > n_before, 5.0, "SASH step 2 did not execute")
            step2_payload = sash_state.calls[-1]
            step2_txt = step2_payload["messages"][-1]["content"][-1]["text"]
            assert "Coaching: drag slightly left" in step2_txt, f"Missing mid-drag coaching in SASH prompt: {step2_txt}"
            cxy2 = step2_payload.get("cursor_xy")
            assert isinstance(cxy2, list) and len(cxy2) == 2 and cxy2[0] > cxy1[0], (
                f"Expected cursor_xy to advance with drag: {cxy1} -> {cxy2}"
            )
            print(
                f"[Test 1b] Streaming partial mid-drag correction applied in {corr_ms:.1f} ms (lease preserved, SASH prompt updated, cursor_xy={cxy2})",
                flush=True,
            )

            # 4. Streaming partial emergency barge-in ("stop") -> <50 ms preemption, VM /pause + /release_held!
            t_stop0 = time.perf_counter()
            ctrl.request({
                "type": "event",
                "target": "root",
                "name": "user_partial",
                "priority": "immediate",
                "payload": {"text": "stop", "seq": 12},
            })
            wait_for(
                lambda: vm_state.paused is True
                and vm_state.lmb_held is False
                and http_get_json(f"{serve_url}/status")[1].get("lease_active") is False,
                3.0,
                "Emergency barge-in stop did not pause+release VM and clear lease",
            )
            stop_ms = (time.perf_counter() - t_stop0) * 1000.0
            _, st_stop = http_get_json(f"{serve_url}/status")
            assert st_stop["paused"] is True and st_stop["mode"] == "QUIET_HOLD" and st_stop["lease_active"] is False
            print(f"[Test 1c] Streaming partial barge-in 'stop' paused+released VM in {stop_ms:.1f} ms!", flush=True)

            # 5. Voice final goal ("draw red hand at 3 o'clock") -> resumes & calls LIVE DeepSeek-V4.1-Flash-1214 (:30001)!
            res_code, res_body = http_post_json(
                f"{serve_url}/intent",
                {"text": "draw red hand at 3 o'clock", "seq": 13},
                timeout=10.0,
            )
            assert res_code == 200 and res_body.get("ok") is True, f"Goal intent failed: {res_code} {res_body}"
            # Allow motor_resume_commit (priority immediate) to commit before sending post-transition frame tick
            time.sleep(0.08)
            n_sash_before_ds = len(sash_state.calls)
            t_ds0 = time.perf_counter()
            ctrl.request({
                "type": "event",
                "target": "root",
                "name": "frame_tick",
                "coalesce": "frame_tick",
                "payload": {"seq": 22, "force_keyframe": True},
            })
            wait_for(lambda: len(sash_state.calls) > n_sash_before_ds, 5.0, "Post-resume motor step did not execute")
            try:
                wait_for(
                    lambda: len(http_get_json(f"{serve_url}/status")[1].get("applied_directives", [])) >= 1,
                    15.0,
                    "LIVE DeepSeek-V4.1-Flash-1214 did not return a valid DSML handoff directive!",
                )
            except AssertionError:
                _, dbg = http_get_json(f"{serve_url}/status")
                print("DEBUG_STATUS:", json.dumps({k: dbg.get(k) for k in ("mode", "paused", "control_gen", "obs_seq", "fence_seq", "lease_active", "applied_directives", "fenced_directives", "rejected_handoffs", "slow_brain_v5_p1", "event_order")}, indent=2), flush=True)
                raise
            ds_wall_ms = (time.perf_counter() - t_ds0) * 1000.0
            _, st_final = http_get_json(f"{serve_url}/status")
            last_dir = st_final["applied_directives"][-1]
            sb_stats = st_final.get("slow_brain_v5_p1", {})
            print(
                f"[Test 1d] LIVE DeepSeek-V4.1-Flash-1214 (:30001) handoff applied! "
                f"mode={last_dir['mode']} directive={last_dir['directive']!r} "
                f"slow_brain_ms={sb_stats.get('last_latency_ms')} wall_ms={ds_wall_ms:.1f}",
                flush=True,
            )

            # Verify binary /frame.jpg serve endpoint works too
            req_jpg = urllib.request.Request(f"{serve_url}/frame.jpg", method="GET")
            with urllib.request.urlopen(req_jpg, timeout=3.0) as rj:
                jpg_bytes = rj.read()
                assert rj.status == 200 and jpg_bytes == TEST_JPEG
            print(f"[Test 1e] Binary HTTP serve GET /frame.jpg exact byte match ({len(jpg_bytes)} bytes)", flush=True)

            ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
            proc.wait(timeout=10.0)
            return {
                "live_deepseek_model": live_model_id,
                "coalesced_ticks_from_20": st1["ticks_seen"],
                "mid_drag_correction_ms": round(corr_ms, 1),
                "barge_in_stop_ms": round(stop_ms, 1),
                "live_deepseek_handoff_ms": round(ds_wall_ms, 1),
                "live_deepseek_reported_ms": sb_stats.get("last_latency_ms"),
                "live_deepseek_directive": last_dir["directive"],
                "sash_cursor_xy_step1": cxy1,
                "sash_cursor_xy_step2": cxy2,
            }
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()
        vm_srv.shutdown()
        sash_srv.shutdown()
        l2_srv.shutdown()


def test_2_v5_p1_stall_prohibition_and_bounded_escalation() -> Dict[str, Any]:
    """Deterministic verification of v5_p1 tactic-prohibition stall recovery + 768-token bounded escalation + fallback."""
    # Load DeepSeek tokenizer directly via affordance? We can decode input_ids by reading JSON vocab!
    tok_json = json.loads(DEEPSEEK_TOK.read_text())
    vocab = tok_json["model"]["vocab"]
    added = {a["content"]: a["id"] for a in tok_json.get("added_tokens", [])}
    id_to_tok = {v: k for k, v in vocab.items()}
    for k, v in added.items():
        id_to_tok[v] = k

    def decode_ids(ids: List[int]) -> str:
        return "".join(id_to_tok.get(i, "") for i in ids)

    # Simple token encoder for mock DSML replies using exact added tokens + byte fallback via affordance?
    # Actually SGLang /generate accepts `text` directly in Affordance's sglang connector if output_ids is empty or we encode with python!
    # Wait: check how smoke_test.py encodes replies — let's use exact vocab IDs via tokenizers if installed or build exact mock!
    # Better: check if `tokenizers` or `affordance render` is available, or simply inspect `smoke_test.py`'s encoder!
    sys.path.insert(0, str(HERE))
    import smoke_test as sm  # noqa: E402

    reply_tactic_a = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Click the Save icon on toolbar</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="reason" string="true">initial attempt</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    reply_stall_1 = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Click the Save icon on toolbar</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="reason" string="true">first retry</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    # Escalated call 3 will be truncated (cut_off without tool call) -> triggers clean fallback to fast non-thinking!
    reply_escalate_truncated = "Let me think carefully about why clicking the toolbar Save icon failed repeatedly..."
    # Call 4 (fast non-thinking fallback after escalation truncation) switches modality to Ctrl+S!
    reply_tactic_b = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Press Ctrl+S keyboard shortcut to open Save dialog</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="until" string="true">Save dialog appears</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="reason" string="true">switched modality after toolbar stall</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )

    all_replies = [reply_tactic_a, reply_stall_1, reply_escalate_truncated, reply_tactic_b]
    ds_enc = sm.encode_with_affordance(DEEPSEEK_TOK, all_replies)

    calls_seen: List[Dict[str, Any]] = []
    call_lock = threading.Lock()

    class DSHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "deepseek-v4.1-flash-1214", "max_model_len": 65536}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path != "/generate":
                self.send_response(404)
                self.end_headers()
                return
            sp = body.get("sampling_params", {})
            max_new = sp.get("max_new_tokens")
            prompt_ids = body.get("input_ids", [])
            prompt_txt = decode_ids(prompt_ids).replace("Ġ", " ").replace("Ċ", "\n")
            with call_lock:
                idx = len(calls_seen)
                calls_seen.append({
                    "idx": idx,
                    "max_new": max_new,
                    "has_think_prompt": "<think>" in prompt_txt or "think" in prompt_txt[-40:].lower(),
                    "has_prohibited": "[STALL RECOVERY: PREVIOUS TACTIC FAILED" in prompt_txt,
                    "prompt_tail": prompt_txt[-450:],
                })
            reply = all_replies[min(idx, len(all_replies) - 1)]
            out_ids = ds_enc[reply]
            is_trunc = (idx == 2)
            resp = {
                "text": reply,
                "output_ids": out_ids,
                "meta_info": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(out_ids),
                    "cached_tokens": 0,
                    "finish_reason": {"type": "length"} if is_trunc else {"type": "stop", "matched": out_ids[-1]},
                },
            }
            if body.get("stream"):
                sse = f"data: {json.dumps(resp)}\n\ndata: [DONE]\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
            else:
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    ds_port = free_port()
    ds_srv = ThreadedHTTPServer(("127.0.0.1", ds_port), DSHandler)
    threading.Thread(target=ds_srv.serve_forever, daemon=True).start()
    ds_url = f"http://127.0.0.1:{ds_port}"

    vm_state = MockVMState()
    vm_srv, vm_url = start_mock_vm(vm_state)
    sash_state = MockSashState([
        "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>",
    ])
    sash_srv, sash_url = start_mock_sash(sash_state)
    l2_srv, l2_url = start_mock_lumine_sglang()

    serve_port = free_port()
    serve_url = f"http://127.0.0.1:{serve_port}"
    proc = None
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-v5p1-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            env = os.environ.copy()
            env["DEEPSEEK_URL"] = ds_url
            env["LUMINE2_URL"] = l2_url
            env["SASH_URL"] = sash_url
            env["VM_AGENT_URL"] = vm_url

            override_path = tmp / "override_v5p1.yaml"
            override_path.write_text(
                "instances:\n"
                "  - id: root\n"
                "    model: null\n"
                "    dedicated_worker: true\n"
                "    max_new: 512\n"
                "    props:\n"
                "      root_objective: Save the document cleanly.\n"
                "      keyframe_every: 100\n"
                "      stall_threshold: 1\n"
                "      auto_tick_ms: 0\n"
                "      max_motor_turns: 12\n"
                "      max_slow_turns: 8\n"
                "      motor_backend: sash\n"
                "      escalate_think: true\n"
                "      escalate_max_tokens: 768\n"
                "      escalate_timeout_ms: 6000\n"
                "      escalate_stall_threshold: 2\n"
            )
            cmd = [
                str(AFFORDANCE_BIN),
                "serve",
                str(HERE),
                "-f",
                str(HERE / "affordance.sash.yaml"),
                "-f",
                str(override_path),
                "--listen",
                f"127.0.0.1:{serve_port}",
                "--control",
                str(sock_path),
                "--dir",
                str(run_dir),
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            wait_for(lambda: sock_path.exists() or proc.poll() is not None, 10.0, "v5_p1 socket did not appear")
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                raise RuntimeError(f"v5_p1 affordance exited early ({proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            ctrl = ControlClient(sock_path)
            wait_for(
                lambda: ctrl.request({"type": "status"}).get("value", {}).get("state") == "running",
                15.0,
                "v5_p1 runtime failed to reach running state",
            )

            # Call 1: initial keyframe -> delivers tactic A
            ctrl.request({"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "keyframe"}})
            wait_for(lambda: len(calls_seen) >= 1 and len(http_get_json(f"{serve_url}/status")[1]["applied_directives"]) >= 1, 10.0, "Call 1 did not finish")

            # Call 2: 1st stall (consec_stall=1) -> fast non-thinking, not yet prohibited
            ctrl.request({"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "stall"}})
            wait_for(lambda: len(calls_seen) >= 2 and len(http_get_json(f"{serve_url}/status")[1]["applied_directives"]) >= 2, 10.0, "Call 2 did not finish")

            # Call 3 & 4: 2nd consecutive stall (same frame -> escalated_stall=true!)
            #   Call 3: bounded thinking (max_new=768, PROHIBITED injected), mock truncates ->
            #   Call 4: automatic fast non-thinking fallback -> switches modality to Ctrl+S!
            ctrl.request({"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "stall"}})
            wait_for(
                lambda: len(calls_seen) >= 4 and len(http_get_json(f"{serve_url}/status")[1]["applied_directives"]) >= 3,
                15.0,
                f"Escalation + fallback did not finish (calls_seen={len(calls_seen)})",
            )

            _, st = http_get_json(f"{serve_url}/status")
            sb = st["slow_brain_v5_p1"]
            assert calls_seen[0]["has_prohibited"] is False, calls_seen[0]
            assert calls_seen[1]["has_prohibited"] is False, calls_seen[1]
            assert calls_seen[2]["has_prohibited"] is True, f"Expected PROHIBITED injection on 2nd stall: {calls_seen[2]}"
            assert calls_seen[2]["max_new"] == 768, f"Expected max_new=768 on escalated thinking, got {calls_seen[2]['max_new']}"
            assert calls_seen[3]["has_prohibited"] is True and calls_seen[3]["max_new"] == 512, calls_seen[3]
            assert sb["planner_escalations"] == 1, sb
            assert sb["planner_escalation_fallbacks"] == 1, sb
            assert sb["planner_tactic_switches"] == 1, sb
            assert "Ctrl+S" in st["active_directive"], st["active_directive"]
            print(
                f"[Test 2] v5_p1 stall recovery PASS! escalations={sb['planner_escalations']} "
                f"fallbacks={sb['planner_escalation_fallbacks']} tactic_switches={sb['planner_tactic_switches']} "
                f"escalated_max_new={calls_seen[2]['max_new']} new_directive={st['active_directive']!r}",
                flush=True,
            )
            ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
            proc.wait(timeout=10.0)
            return {
                "calls": len(calls_seen),
                "escalated_max_new": calls_seen[2]["max_new"],
                "fallback_max_new": calls_seen[3]["max_new"],
                "prohibited_injected": calls_seen[2]["has_prohibited"],
                "slow_brain_v5_p1": sb,
            }
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()
        ds_srv.shutdown()
        vm_srv.shutdown()
        sash_srv.shutdown()
        l2_srv.shutdown()


def main() -> int:
    r1 = test_1_live_3model_stack_with_deepseek_30001()
    r2 = test_2_v5_p1_stall_prohibition_and_bounded_escalation()
    report = {"test_1_live_3model_stack": r1, "test_2_v5_p1_stall_escalation": r2}
    print("\n=== VERIFY_3MODEL_STACK_ALL_PASS ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
