#!/usr/bin/env python3
"""End-to-end GPU-free smoke & red-team regression suite for the OpenSkydive 3-lane Affordance runtime.

Exercises the real `affordance` CLI (AFFORDANCE_BIN / AFFORDANCE_HOME, see below) against strict local
HTTP mock servers matching live `in_vm_stream_agent.py`, Lumine-2 SGLang, and DeepSeek-V4.1 SGLang:

  Suite A — Core 3-lane realtime loop + P0.1 / P0.2 / P0.3 / P0.4 / P1 #1 (goal update) / P1 #2:
    - Exact live VM contract: GET /frame.jpg, POST /act ({slices: 6x{dx,dy,wheel,keys},
      mouse_scale: 1.5, slice_s: 0.04, sync: true} -> {queued, executed, paused, queue_depth, cursor_norm}),
      POST /pause ({"paused": true}), POST /resume ({"paused": false}), POST /release_held ({"ok": true}).
      NO `/release_all` route (404 enforced & asserted 0 hits!).
    - P0.1 fail-closed /act rejection when VM returns executed=false.
    - Atomic motor lease suppressing mid-stroke observations & fencing stale pre-lease Slow-Brain
      directives (`obs_seq < fence_seq` or `control_gen !== current_gen`).
    - P1 #2 forwarding of `point`, `drag_to`, `path`, `until` to motor; tutor mode accepting its own
      highlight while staying paused in `QUIET_HOLD`; `complete: true` forcing `DONE_QUIET` + pause.
    - Coalesced latest-frame mailbox (`coalesce: "frame_tick"`) collapsing 30 bursty ticks.
    - P1 #1 dynamic goal update preserving 100% exact KV-cache appends (`rewrites == 0`).
    - Priority `"immediate"` KILL preemption (< 50 ms) with live `/pause` + `/release_held` acks.
    - P0.3 monotonic `intent.seq` dropping an older queued `goal` after acknowledged `kill`.
    - P0.4 explicit stop/negation phrases ("stop and do nothing", "stop, do not click", "don't click",
      "stop! wait", "wait") classified as kill/quiet (never goal), while genuine pivots still pivot.
    - Buffered durability (`fsync: false`) deterministic `--restore` replay check.

  Suite B — P0.2 `auto_tick_ms` stale-closure kill safety & failed-VM-ack lease retention:
    - Live `auto_tick_ms: 40` loop stops emitting `/act` immediately on `kill` (0 post-kill `/act`s
      across >6 tick intervals).
    - When VM `/release_held` fails (HTTP 503), `vm_release_ack=False` is reported faithfully and
      `lease_active` stays `True` (never falsely cleared without VM confirmation).

  Suite C — P1 #1 40-tick bounded sliding-window rollover stress test:
    - 40 sequential motor ticks with `max_motor_turns: 12` stay well below 32,768 tokens
      (peak < 16,000), execute exactly 3 intentional rollovers, and achieve 100% exact KV-cache
      appends on all steady-state turns between rollovers (`motor_trace_rewrites == rollovers`).
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

# Valid 64x64 RGB JPEG (693 bytes), zero PIL dependency at test runtime.
FAKE_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs"
    "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCABAAEADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA"
    "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk"
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT"
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA"
    "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh"
    "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp"
    "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk"
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDl6KKK8c/RwooooAKKKKACiiigAooooAKKKKACiiigAooooAKK"
    "KKACiiigAooooAKKKKACiiigAooooAKKKKACiiigD//Z"
)
FAKE_JPEG_BYTES = base64.b64decode(FAKE_JPEG_B64)
FAKE_JPEG_DATA_URL = f"data:image/jpeg;base64,{FAKE_JPEG_B64}"


def encode_with_affordance(tokenizer_path: pathlib.Path, texts: List[str]) -> Dict[str, List[int]]:
    """Use Affordance's own Rust Encoder via `affordance render` to get exact token IDs."""
    out: Dict[str, List[int]] = {}
    with tempfile.TemporaryDirectory(prefix="aff-enc-") as td:
        view = pathlib.Path(td) / "enc.tsx"
        view.write_text("export default function Main({ s }) { return <text>{s}</text>; }\n")
        for s in texts:
            raw = subprocess.check_output(
                [
                    str(AFFORDANCE_BIN),
                    "render",
                    str(view),
                    "--state",
                    "-",
                    "--tokenizer",
                    str(tokenizer_path),
                    "--json",
                ],
                input=json.dumps({"s": s}).encode("utf-8"),
            )
            out[s] = json.loads(raw)["ids"]
    return out


class MockState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        # VM Agent state (strict live in_vm_stream_agent.py contract)
        self.vm_paused = False
        self.vm_min_control_gen = 0
        self.vm_paused_control_gen: Optional[int] = None
        self.kill_active = False
        self.vm_held: List[str] = []
        self.vm_lmb_hold_id = 0
        self.vm_watchdog_release_count = 0
        self.intervening_resume_on_next_release = False
        self.ignore_emergency_pause = False
        self.health_checks = 0
        self.health_fail_remaining = 0
        self.health_override_response: Optional[Dict[str, Any]] = None
        self.delay_health_next = False
        self.delay_health_until_release = False
        self.health_delayed_entered = threading.Event()
        self.health_delayed_release = threading.Event()
        self.frame_fetches = 0
        self.act_requests: List[Dict[str, Any]] = []
        self.post_kill_act_requests = 0
        self.acts: List[Dict[str, Any]] = []
        self.act_contract_errors: List[str] = []
        self.control_gen_errors: List[str] = []
        self.pauses: List[Dict[str, Any]] = []
        self.resumes: List[Dict[str, Any]] = []
        self.release_helds: List[Dict[str, Any]] = []
        self.forbidden_release_all_hits = 0
        self.sleep_on_lb_drag = False
        self.block_next_act = False
        self.hold_act_until_release = False
        self.held_act_entered = threading.Event()
        self.held_act_release = threading.Event()
        self.delay_resume_for_gen: Optional[int] = None
        self.delayed_resume_entered = threading.Event()
        self.delayed_resume_release = threading.Event()
        self.delayed_resume_return_ack = True
        self.delay_release_held_for_gen: Optional[int] = None
        self.delayed_release_entered = threading.Event()
        self.delayed_release_release = threading.Event()
        self.fail_next_act: Optional[str] = None
        self.act_override_response: Optional[Dict[str, Any]] = None
        self.fail_next_pause = False
        self.fail_pause_remaining = 0
        self.pause_override_response: Optional[Dict[str, Any]] = None
        self.fail_next_resume = False
        self.fail_next_resume_after_commit = False
        self.resume_override_response: Optional[Dict[str, Any]] = None
        self.fail_next_release_held = False
        self.fail_release_held_remaining = 0
        self.release_held_override_response: Optional[Dict[str, Any]] = None
        self.expected_control_token: Optional[str] = None
        self.unauthorized_hits = 0
        self.stroke_entered = threading.Event()
        self.stroke_finished = threading.Event()
        self.slow_act_entered = threading.Event()
        self.slow_act_release = threading.Event()
        self.kill_cancelled_at: Optional[float] = None
        # Lumine-2 state
        self.lumine_calls: List[Dict[str, Any]] = []
        self.lumine_prefix_matches = 0
        self.lumine_last_seq: Optional[List[int]] = None
        self.lumine_aborts = 0
        self.lumine_reject_remaining = 0
        self.lumine_rejected_calls: List[Dict[str, Any]] = []
        self.delay_lumine_next = False
        self.lumine_delayed_entered = threading.Event()
        self.lumine_delayed_release = threading.Event()
        # DeepSeek state
        self.deepseek_calls: List[Dict[str, Any]] = []
        self.deepseek_events: Dict[int, threading.Event] = {}
        self.deepseek_call1_entered = threading.Event()
        self.deepseek_delay_call1_on_stroke = False
        self.deepseek_aborts = 0
        self.deepseek_reject_remaining = 0
        self.deepseek_rejected_calls: List[Dict[str, Any]] = []
        self.deepseek_next_reply_queue: List[str] = []
        self.delay_deepseek_next = False
        self.deepseek_delayed_entered = threading.Event()
        self.deepseek_delayed_release = threading.Event()

    def deepseek_done_event(self, call_num: int) -> threading.Event:
        with self.lock:
            ev = self.deepseek_events.get(call_num)
            if ev is None:
                ev = threading.Event()
                self.deepseek_events[call_num] = ev
            return ev


def require_summary_errors(
    summary: Any,
    suite_label: str,
    expected_handler_errors: int = 0,
    expected_model_errors: int = 0,
) -> Tuple[int, int]:
    """Audit #91A P2: Fail closed if `handler_errors` or `model_errors` is missing, non-int, or != expected."""
    assert isinstance(summary, dict), f"{suite_label}: summary must be a dict, got {type(summary).__name__}"
    for key in ("handler_errors", "model_errors"):
        assert key in summary, f"{suite_label}: missing required counter {key!r} in summary: {summary}"
        val = summary[key]
        assert type(val) is int, f"{suite_label}: counter {key!r} must be int, got {val!r}: {summary}"
    h_err = summary["handler_errors"]
    m_err = summary["model_errors"]
    assert h_err == expected_handler_errors, (
        f"{suite_label}: expected handler_errors=={expected_handler_errors}, got {h_err}: {summary}"
    )
    assert m_err == expected_model_errors, (
        f"{suite_label}: expected model_errors=={expected_model_errors}, got {m_err}: {summary}"
    )
    return h_err, m_err


def validate_live_act_payload(payload: Any) -> Optional[str]:
    """Validate POST /act matches live `in_vm_stream_agent.py` schema strictly (incl. P0 #2 & P2 #31)."""
    if not isinstance(payload, dict):
        return "payload is not a JSON object"
    if payload.get("sync") is not True:
        return f"sync must be true, got {payload.get('sync')!r}"
    cg = payload.get("control_gen")
    if not isinstance(cg, int) or isinstance(cg, bool) or cg < 0:
        return f"control_gen must be non-negative int, got {cg!r}"
    mcg = payload.get("min_control_gen")
    if not isinstance(mcg, int) or isinstance(mcg, bool) or mcg < 0:
        return f"min_control_gen must be non-negative int, got {mcg!r}"
    slices = payload.get("slices")
    if not isinstance(slices, list) or len(slices) != 6:
        return f"slices must be a 6-element list, got {type(slices).__name__} len={len(slices) if isinstance(slices, list) else 'n/a'}"
    ms = payload.get("mouse_scale")
    sl_s = payload.get("slice_s")
    if not isinstance(ms, (int, float)) or ms <= 0:
        return f"invalid mouse_scale={ms!r}"
    if not isinstance(sl_s, (int, float)) or abs(float(sl_s) - 0.022) > 1e-6:
        return f"slice_s must be 0.022 (aligned with skydive_engine.py), got {sl_s!r}"
    for idx, sl in enumerate(slices):
        if not isinstance(sl, dict):
            return f"slice[{idx}] is not an object"
        for field in ("dx", "dy", "wheel"):
            if not isinstance(sl.get(field), int):
                return f"slice[{idx}].{field} must be int, got {sl.get(field)!r}"
        ks = sl.get("keys")
        if not isinstance(ks, list) or not all(isinstance(k, str) for k in ks):
            return f"slice[{idx}].keys must be string list, got {ks!r}"
    return None


def start_vm_server(state: MockState) -> Tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            resp = json.dumps(obj).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except BrokenPipeError:
                pass

        def _check_control_auth(self) -> bool:
            expected = state.expected_control_token
            if not expected:
                return True
            tok_hdr = str(self.headers.get("X-Skydive-Token") or "").strip()
            if tok_hdr and hmac.compare_digest(tok_hdr, expected):
                return True
            auth_hdr = str(self.headers.get("Authorization") or "").strip()
            if auth_hdr.lower().startswith("bearer "):
                bearer_tok = auth_hdr[7:].strip()
                if bearer_tok and hmac.compare_digest(bearer_tok, expected):
                    return True
            with state.lock:
                state.unauthorized_hits += 1
            self._send_json(401, {"ok": False, "error": "unauthorized"})
            return False

        def do_GET(self) -> None:
            if self.path == "/health":
                with state.lock:
                    state.health_checks += 1
                    fail_health = state.health_fail_remaining > 0
                    if fail_health:
                        state.health_fail_remaining -= 1
                    health_override = state.health_override_response
                    should_delay_health = (not fail_health) and (health_override is None) and (
                        state.delay_health_next
                        or (state.delay_health_until_release and not state.health_delayed_release.is_set())
                    )
                    if state.delay_health_next and should_delay_health:
                        state.delay_health_next = False
                if fail_health:
                    self._send_json(503, {"ok": False, "error": "simulated_health_503"})
                    return
                if health_override is not None:
                    self._send_json(200, health_override)
                    return
                if should_delay_health:
                    state.health_delayed_entered.set()
                    state.health_delayed_release.wait(timeout=5.0)
                with state.lock:
                    resp = {
                        "ok": True,
                        "paused": state.vm_paused,
                        "min_control_gen": state.vm_min_control_gen,
                        "frame_seq": state.frame_fetches,
                        "actions_executed": len(state.acts),
                    }
                self._send_json(200, resp)
                return
            if self.path == "/frame.jpg":
                if not self._check_control_auth():
                    return
                with state.lock:
                    state.frame_fetches += 1
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(FAKE_JPEG_BYTES)))
                self.end_headers()
                self.wfile.write(FAKE_JPEG_BYTES)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"
            payload = json.loads(body.decode("utf-8"))

            # Nonexistent endpoint in live in_vm_stream_agent.py — strictly 404!
            if self.path == "/release_all":
                with state.lock:
                    state.forbidden_release_all_hits += 1
                self._send_json(404, {"error": "not found"})
                return

            if self.path in ("/pause", "/resume", "/release_held", "/act"):
                if not self._check_control_auth():
                    return

            if self.path == "/pause":
                now = time.perf_counter()
                cg = payload.get("control_gen")
                mcg = payload.get("min_control_gen")
                with state.lock:
                    # Audit #92A P1.7: Mark kill_active as soon as /pause is issued, EVEN IF
                    # /pause fails (503) or is stale_gen and vm_paused remains False!
                    state.kill_active = True
                    if not isinstance(cg, int) or isinstance(cg, bool) or cg < 0:
                        state.control_gen_errors.append(f"/pause missing valid control_gen: {payload!r}")
                    if not isinstance(mcg, int) or isinstance(mcg, bool) or mcg < 0:
                        state.control_gen_errors.append(f"/pause missing valid min_control_gen: {payload!r}")
                    fail = state.fail_next_pause
                    state.fail_next_pause = False
                    if (not fail) and state.fail_pause_remaining > 0:
                        fail = True
                        state.fail_pause_remaining -= 1
                    pause_override = state.pause_override_response
                    state.pause_override_response = None
                    accepted = True
                    emerg = bool(payload.get("emergency", False) or payload.get("force", False))
                    if (not fail) and (pause_override is None):
                        if emerg and not state.ignore_emergency_pause:
                            cg_val = cg if (isinstance(cg, int) and not isinstance(cg, bool)) else 0
                            target_min = max(state.vm_min_control_gen + 1, cg_val)
                            state.vm_min_control_gen = target_min
                            state.vm_paused_control_gen = target_min
                            accepted = True
                            state.vm_paused = True
                            state.vm_held = []
                        else:
                            if isinstance(cg, int) and not isinstance(cg, bool):
                                if cg < state.vm_min_control_gen:
                                    accepted = False
                                elif cg > state.vm_min_control_gen:
                                    state.vm_min_control_gen = cg
                            if accepted:
                                state.vm_paused = True
                                state.vm_held = []
                                if (isinstance(cg, int) and not isinstance(cg, bool)) or state.vm_min_control_gen > 0:
                                    state.vm_paused_control_gen = max(
                                        state.vm_min_control_gen,
                                        cg if (isinstance(cg, int) and not isinstance(cg, bool)) else 0,
                                    )
                        cur_min = state.vm_min_control_gen
                        held_now = list(state.vm_held)
                        state.pauses.append({"t": now, "payload": payload})
                        if state.kill_cancelled_at is None and state.slow_act_entered.is_set():
                            state.kill_cancelled_at = now
                    elif pause_override is not None:
                        state.pauses.append({"t": now, "payload": payload, "override": pause_override})
                if fail:
                    self._send_json(503, {"error": "simulated_pause_failure"})
                    return
                if pause_override is not None:
                    self._send_json(200, pause_override)
                    return
                state.slow_act_release.set()
                self._send_json(
                    200,
                    {
                        "ok": accepted,
                        "paused": state.vm_paused,
                        "released": accepted,
                        "stale_gen": (not accepted),
                        "min_control_gen": cur_min,
                        "lmb_held": ("LMB" in held_now),
                        "held": held_now,
                        "release_fault": False,
                    },
                )
                return

            if self.path == "/resume":
                now = time.perf_counter()
                cg = payload.get("control_gen")
                mcg = payload.get("min_control_gen")
                with state.lock:
                    if not isinstance(cg, int) or isinstance(cg, bool) or cg < 0:
                        state.control_gen_errors.append(f"/resume missing valid control_gen: {payload!r}")
                    if not isinstance(mcg, int) or isinstance(mcg, bool) or mcg < 0:
                        state.control_gen_errors.append(f"/resume missing valid min_control_gen: {payload!r}")
                    fail_resume = state.fail_next_resume
                    state.fail_next_resume = False
                    fail_resume_after_commit = state.fail_next_resume_after_commit
                    state.fail_next_resume_after_commit = False
                    resume_override = state.resume_override_response
                    state.resume_override_response = None
                    should_delay = (
                        (not fail_resume)
                        and (not fail_resume_after_commit)
                        and (resume_override is None)
                        and state.delay_resume_for_gen is not None
                        and cg == state.delay_resume_for_gen
                    )
                    if should_delay:
                        state.delay_resume_for_gen = None
                        delay_return_ack = state.delayed_resume_return_ack
                    else:
                        delay_return_ack = False
                if fail_resume_after_commit:
                    # Audit #91A P0.2: Simulate VM committing /resume (unpausing!) and then
                    # dropping/returning HTTP 502! Motor MUST issue higher-gen compensating
                    # /pause + /release_held and retain vm_stop_pending until BOTH ack!
                    with state.lock:
                        can_commit = (
                            isinstance(cg, int)
                            and not isinstance(cg, bool)
                            and cg >= state.vm_min_control_gen
                            and (state.vm_paused_control_gen is None or cg > state.vm_paused_control_gen)
                        )
                        if can_commit:
                            state.vm_min_control_gen = cg
                            state.vm_paused_control_gen = None
                            state.vm_paused = False
                            state.kill_active = False
                        state.resumes.append({"t": now, "payload": payload, "committed_then_502": True})
                    self._send_json(502, {"ok": False, "error": "simulated_502_after_commit"})
                    return
                if fail_resume:
                    self._send_json(503, {"ok": False, "paused": True, "error": "simulated_resume_failure"})
                    return
                if resume_override is not None:
                    with state.lock:
                        state.resumes.append({"t": now, "payload": payload, "override": resume_override})
                    self._send_json(200, resume_override)
                    return
                if should_delay:
                    # Simulate a gen-11 resume that succeeded on the VM before gen-12 arrived,
                    # whose HTTP 200 response was delayed in flight until after gen-12 became active!
                    state.delayed_resume_entered.set()
                    state.delayed_resume_release.wait(timeout=5.0)
                    with state.lock:
                        cur_min = state.vm_min_control_gen
                        state.resumes.append({"t": now, "payload": payload, "delayed": True})
                    self._send_json(
                        200,
                        {
                            "ok": delay_return_ack,
                            "paused": not delay_return_ack,
                            "stale_gen": not delay_return_ack,
                            "min_control_gen": cur_min,
                        },
                    )
                    return

                with state.lock:
                    # Audit #92A P1.7 + #94A P1: Enforce real production `in_vm_stream_agent.py`
                    # `/resume` contract:
                    #   1. Reject `/resume(gen <= paused_gen)` with `stale_control_gen`.
                    #   2. Reject `/resume` when held inputs have not been released (`held_inputs_active`).
                    accepted = True
                    reject_reason: Optional[str] = None
                    stale_reject = False
                    if state.vm_paused_control_gen is not None:
                        if not isinstance(cg, int) or isinstance(cg, bool) or cg <= state.vm_paused_control_gen:
                            accepted = False
                            stale_reject = True
                            reject_reason = "stale_control_gen"
                    if accepted and isinstance(cg, int) and not isinstance(cg, bool):
                        if cg < state.vm_min_control_gen:
                            accepted = False
                            stale_reject = True
                            reject_reason = "stale_control_gen"
                    if accepted and state.vm_held:
                        accepted = False
                        stale_reject = False
                        reject_reason = f"held_inputs_active: {sorted(state.vm_held)}"
                    if accepted and isinstance(cg, int) and not isinstance(cg, bool):
                        if cg > state.vm_min_control_gen:
                            state.vm_min_control_gen = cg
                    if accepted:
                        state.vm_paused_control_gen = None
                        state.vm_paused = False
                        state.kill_active = False
                    cur_min = state.vm_min_control_gen
                    held_now = list(state.vm_held)
                    lmb_hid_now = state.vm_lmb_hold_id
                    wd_cnt_now = state.vm_watchdog_release_count
                    state.resumes.append({"t": now, "payload": payload})
                resp_res: Dict[str, Any] = {
                    "ok": accepted,
                    "paused": state.vm_paused,
                    "stale_gen": stale_reject,
                    "min_control_gen": cur_min,
                    "lmb_held": ("LMB" in held_now),
                    "lmb_hold_id": lmb_hid_now,
                    "watchdog_release_count": wd_cnt_now,
                    "held": held_now,
                    "release_fault": False,
                }
                if not accepted and reject_reason:
                    resp_res["error"] = reject_reason
                self._send_json(200, resp_res)
                return

            if self.path == "/release_held":
                now = time.perf_counter()
                cg = payload.get("control_gen")
                mcg = payload.get("min_control_gen")
                with state.lock:
                    if not isinstance(cg, int) or isinstance(cg, bool) or cg < 0:
                        state.control_gen_errors.append(f"/release_held missing valid control_gen: {payload!r}")
                    if not isinstance(mcg, int) or isinstance(mcg, bool) or mcg < 0:
                        state.control_gen_errors.append(f"/release_held missing valid min_control_gen: {payload!r}")
                    fail = state.fail_next_release_held
                    state.fail_next_release_held = False
                    if (not fail) and state.fail_release_held_remaining > 0:
                        fail = True
                        state.fail_release_held_remaining -= 1
                    override_resp = state.release_held_override_response
                    state.release_held_override_response = None
                    should_delay_rel = (
                        (not fail)
                        and override_resp is None
                        and state.delay_release_held_for_gen is not None
                        and cg == state.delay_release_held_for_gen
                    )
                    if should_delay_rel:
                        state.delay_release_held_for_gen = None
                if fail:
                    self._send_json(503, {"error": "simulated_release_failure"})
                    return
                if override_resp is not None:
                    with state.lock:
                        state.release_helds.append({"t": now, "payload": payload, "override": override_resp})
                    self._send_json(200, override_resp)
                    return
                if should_delay_rel:
                    state.delayed_release_entered.set()
                    state.delayed_release_release.wait(timeout=5.0)
                    with state.lock:
                        cur_min = state.vm_min_control_gen
                        state.release_helds.append({"t": now, "payload": payload, "delayed": True})
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "released": True,
                            "stale_gen": False,
                            "min_control_gen": cur_min,
                            "lmb_held": False,
                            "held": [],
                            "release_fault": False,
                        },
                    )
                    return
                with state.lock:
                    if state.intervening_resume_on_next_release:
                        # Audit #94A P0 regression hook: simulate an intervening `/resume(G+1)`
                        # arriving on the VM between `/pause(G)` and `/release_held(G)`!
                        state.intervening_resume_on_next_release = False
                        cg_base = cg if (isinstance(cg, int) and not isinstance(cg, bool)) else 0
                        intervening_gen = max(state.vm_min_control_gen, cg_base) + 1
                        state.vm_min_control_gen = intervening_gen
                        state.vm_paused_control_gen = None
                        state.vm_paused = False
                        state.kill_active = False
                        state.resumes.append(
                            {
                                "t": now,
                                "payload": {
                                    "reason": "simulated_intervening_resume",
                                    "control_gen": intervening_gen,
                                    "min_control_gen": intervening_gen,
                                },
                                "simulated_intervening": True,
                            }
                        )
                    # Match live `in_vm_stream_agent.py` `/release_held`: strictly reject stale
                    # `control_gen < vm_min_control_gen` (no emergency bypass on `/release_held`!).
                    accepted = True
                    if isinstance(cg, int) and not isinstance(cg, bool):
                        if cg < state.vm_min_control_gen:
                            accepted = False
                        elif cg > state.vm_min_control_gen:
                            state.vm_min_control_gen = cg
                    if accepted:
                        state.vm_held = []
                    cur_min = state.vm_min_control_gen
                    held_now = list(state.vm_held)
                    vm_paused_now = state.vm_paused
                    lmb_hid_now = state.vm_lmb_hold_id
                    wd_cnt_now = state.vm_watchdog_release_count
                    state.release_helds.append({"t": now, "payload": payload})
                    if state.kill_cancelled_at is None and state.slow_act_entered.is_set():
                        state.kill_cancelled_at = now
                state.slow_act_release.set()
                self._send_json(
                    200,
                    {
                        "ok": accepted,
                        "released": accepted,
                        "stale_gen": (not accepted),
                        "paused": vm_paused_now,
                        "min_control_gen": cur_min,
                        "lmb_held": ("LMB" in held_now),
                        "lmb_hold_id": lmb_hid_now,
                        "watchdog_release_count": wd_cnt_now,
                        "held": held_now,
                        "release_fault": False,
                    },
                )
                return

            if self.path == "/act":
                # Audit #88A P2, #91A P2 & #92A P1.7: Count EVERY /act HTTP attempt received by the VM
                # and increment `post_kill_act_requests` whenever a kill has been issued (`kill_active`)
                # OR VM is paused (`vm_paused`), even if mock `vm_paused` was still False!
                with state.lock:
                    state.act_requests.append({"t": time.perf_counter(), "payload": payload})
                    if state.vm_paused or state.kill_active:
                        state.post_kill_act_requests += 1

                err = validate_live_act_payload(payload)
                if err is not None:
                    with state.lock:
                        state.act_contract_errors.append(err)
                    self._send_json(400, {"error": err})
                    return

                with state.lock:
                    fail_mode = state.fail_next_act
                    state.fail_next_act = None
                    act_override = state.act_override_response
                    state.act_override_response = None
                    is_paused = state.vm_paused
                    should_block = state.block_next_act
                    if should_block:
                        state.block_next_act = False
                    should_hold = state.hold_act_until_release
                    if should_hold:
                        state.hold_act_until_release = False
                    sleep_drag = state.sleep_on_lb_drag

                if act_override is not None:
                    self._send_json(200, act_override)
                    return

                if fail_mode == "http_500":
                    self._send_json(500, {"error": "simulated_500"})
                    return
                if fail_mode == "not_executed":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "partial": False,
                            "committed_steps": 0,
                            "committed_slices": 0,
                            "steps_committed": 0,
                            "executed_slices": 0,
                            "lmb_held": False,
                            "held": [],
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "committed_slices_nonzero":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "partial": False,
                            "committed_steps": 0,
                            "committed_slices": 2,
                            "lmb_held": False,
                            "held": [],
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "missing_held_state":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "partial": False,
                            "committed_steps": 0,
                            "committed_slices": 0,
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "nonempty_held":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "partial": False,
                            "committed_steps": 0,
                            "committed_slices": 0,
                            "lmb_held": False,
                            "held": ["ctrl"],
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "string_stroke_complete":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "queued": True,
                            "executed": True,
                            "partial": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "stroke_complete": "false",
                            "lmb_held": True,
                            "held": ["LMB"],
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "partial_failure":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "partial": True,
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "partial_ok_true":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "queued": True,
                            "executed": True,
                            "partial": True,
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "missing_counts":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "committed_steps_lmb_held":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "partial": False,
                            "slices_completed": 0,
                            "committed_steps": 1,
                            "lmb_held": True,
                            "held": ["LMB"],
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "missing_ok_queued_executed":
                    self._send_json(
                        200,
                        {
                            "queued": True,
                            "executed": True,
                            "stale_gen": False,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if fail_mode == "stale_gen":
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "stale_gen": True,
                            "paused": False,
                            "min_control_gen": state.vm_min_control_gen + 99,
                            "queue_depth": 0,
                        },
                    )
                    return
                if payload["control_gen"] < state.vm_min_control_gen or (
                    state.vm_paused_control_gen is not None
                    and payload["control_gen"] <= state.vm_paused_control_gen
                ):
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "stale_gen": True,
                            "error": "stale_control_gen",
                            "paused": is_paused,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return
                if is_paused:
                    self._send_json(
                        200,
                        {
                            "ok": False,
                            "queued": False,
                            "executed": False,
                            "stale_gen": False,
                            "paused": True,
                            "min_control_gen": state.vm_min_control_gen,
                            "queue_depth": 0,
                        },
                    )
                    return

                slices = payload["slices"]
                any_lmb = any("LMB" in sl["keys"] for sl in slices)

                with state.lock:
                    state.acts.append({"t": time.perf_counter(), "payload": payload})
                    act_idx = len(state.acts)

                if should_block:
                    state.slow_act_entered.set()
                    self.connection.settimeout(0.002)
                    deadline = time.perf_counter() + 5.0
                    cancelled = False
                    while time.perf_counter() < deadline:
                        if state.slow_act_release.is_set():
                            cancelled = True
                            break
                        try:
                            peek = self.connection.recv(1, socket.MSG_PEEK)
                            if peek == b"":
                                cancelled = True
                                break
                        except socket.timeout:
                            pass
                        except OSError:
                            cancelled = True
                            break
                    if cancelled:
                        now = time.perf_counter()
                        with state.lock:
                            if state.kill_cancelled_at is None:
                                state.kill_cancelled_at = now
                        return

                if should_hold:
                    state.held_act_entered.set()
                    state.held_act_release.wait(timeout=5.0)

                if sleep_drag and any_lmb and not state.stroke_entered.is_set():
                    state.stroke_entered.set()
                    time.sleep(0.11)
                    state.stroke_finished.set()

                # Exact live `in_vm_stream_agent.py` response schema (Audit #93A P0-13 + #94A P0)!
                final_held = sorted(set(slices[-1]["keys"])) if slices else []
                lmb_held_after = "LMB" in final_held
                with state.lock:
                    was_lmb_held = "LMB" in state.vm_held
                    if any_lmb and not was_lmb_held:
                        state.vm_lmb_hold_id += 1
                    state.vm_held = list(final_held)
                    cg_act = payload["control_gen"]
                    if cg_act > state.vm_min_control_gen:
                        state.vm_min_control_gen = cg_act
                    cur_min_act = state.vm_min_control_gen
                    lmb_hid_act = state.vm_lmb_hold_id
                    wd_cnt_act = state.vm_watchdog_release_count
                resp_obj = {
                    "ok": True,
                    "queued": True,
                    "executed": True,
                    "partial": False,
                    "slices_completed": len(slices),
                    "committed_slices": len(slices),
                    "committed_steps": max(1, len(slices)),
                    "lmb_held": lmb_held_after,
                    "lmb_hold_id": lmb_hid_act,
                    "watchdog_release_count": wd_cnt_act,
                    "held": final_held,
                    "release_fault": False,
                    "errors": [],
                    "stale_gen": False,
                    "paused": False,
                    "min_control_gen": cur_min_act,
                    "queue_depth": 0,
                    "cursor_norm": [round(0.45 + 0.005 * (act_idx % 80), 4), 0.50],
                }
                self._send_json(200, resp_obj)
                return

            self._send_json(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def start_lumine_server(
    state: MockState, encoded: Dict[str, List[int]], replies: List[str]
) -> Tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                resp = json.dumps(
                    {"data": [{"id": "LumineResearch/Lumine2", "max_model_len": 32768}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"
            req = json.loads(body.decode("utf-8"))

            if self.path == "/abort_request":
                with state.lock:
                    state.lumine_aborts += 1
                resp = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if self.path == "/generate":
                input_ids = req.get("input_ids", [])
                image_data = req.get("image_data", [])
                expanded_prompt_tokens = len(input_ids) + 919 * len(image_data)
                with state.lock:
                    if state.lumine_reject_remaining > 0:
                        state.lumine_reject_remaining -= 1
                        state.lumine_rejected_calls.append(
                            {
                                "prompt_len": len(input_ids),
                                "expanded_prompt_tokens": expanded_prompt_tokens,
                                "image_count": len(image_data),
                            }
                        )
                        reject = True
                    else:
                        reject = False
                if reject:
                    resp = json.dumps({"error": "simulated_non_retryable_rejection"}).encode("utf-8")
                    self.send_response(422)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                with state.lock:
                    idx = len(state.lumine_calls)
                    reply_text = replies[min(idx, len(replies) - 1)]
                    out_ids = encoded[reply_text]
                    cached = 0
                    if state.lumine_last_seq is not None:
                        prev = state.lumine_last_seq
                        if len(input_ids) >= len(prev) and input_ids[: len(prev)] == prev:
                            state.lumine_prefix_matches += 1
                            cached = len(prev)
                    state.lumine_last_seq = list(input_ids) + list(out_ids)
                    state.lumine_calls.append(
                        {
                            "call_idx": idx + 1,
                            "prompt_len": len(input_ids),
                            "expanded_prompt_tokens": expanded_prompt_tokens,
                            "image_count": len(image_data),
                            "has_exact_jpeg": bool(image_data and image_data[-1] == FAKE_JPEG_DATA_URL),
                            "cached_prefix": cached,
                            "input_ids": list(input_ids),
                        }
                    )
                    should_delay_l2 = state.delay_lumine_next
                    if should_delay_l2:
                        state.delay_lumine_next = False
                if should_delay_l2:
                    state.lumine_delayed_entered.set()
                    state.lumine_delayed_release.wait(timeout=5.0)
                stop_id = out_ids[-1]
                payload_obj = {
                    "text": reply_text,
                    "output_ids": out_ids,
                    "meta_info": {
                        "prompt_tokens": expanded_prompt_tokens,
                        "completion_tokens": len(out_ids),
                        "cached_tokens": cached,
                        "finish_reason": {"type": "stop", "matched": stop_id},
                    },
                }
                if req.get("stream"):
                    sse = f"data: {json.dumps(payload_obj)}\n\ndata: [DONE]\n\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                else:
                    resp = json.dumps(payload_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                return

            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def start_deepseek_server(
    state: MockState, encoded: Dict[str, List[int]], replies: List[str]
) -> Tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                resp = json.dumps(
                    {"data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "max_model_len": 65536}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"
            req = json.loads(body.decode("utf-8"))

            if self.path == "/abort_request":
                with state.lock:
                    state.deepseek_aborts += 1
                resp = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if self.path == "/generate":
                input_ids = req.get("input_ids", [])
                image_data = req.get("image_data", [])
                with state.lock:
                    if state.deepseek_reject_remaining > 0:
                        state.deepseek_reject_remaining -= 1
                        state.deepseek_rejected_calls.append(
                            {
                                "prompt_len": len(input_ids),
                                "image_count": len(image_data),
                            }
                        )
                        reject = True
                    else:
                        reject = False
                if reject:
                    resp = json.dumps({"error": "simulated_deepseek_422"}).encode("utf-8")
                    self.send_response(422)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                with state.lock:
                    call_num = len(state.deepseek_calls) + 1
                    state.deepseek_calls.append(
                        {
                            "call_num": call_num,
                            "prompt_len": len(input_ids),
                            "image_count": len(image_data),
                            "has_exact_jpeg": bool(image_data and image_data[-1] == FAKE_JPEG_DATA_URL),
                            "input_ids": list(input_ids),
                        }
                    )
                    delay_call1 = state.deepseek_delay_call1_on_stroke
                    delay_next_ds = state.delay_deepseek_next
                    if delay_next_ds:
                        state.delay_deepseek_next = False

                if call_num == 1 and delay_call1:
                    state.deepseek_call1_entered.set()
                    state.stroke_finished.wait(timeout=3.0)
                    time.sleep(0.05)
                if delay_next_ds:
                    state.deepseek_delayed_entered.set()
                    state.deepseek_delayed_release.wait(timeout=5.0)

                with state.lock:
                    queued_reply = (
                        state.deepseek_next_reply_queue.pop(0)
                        if state.deepseek_next_reply_queue
                        else None
                    )
                reply_text = (
                    queued_reply
                    if queued_reply is not None
                    else replies[min(call_num - 1, len(replies) - 1)]
                )
                out_ids = encoded[reply_text]
                stop_id = out_ids[-1]
                expanded_prompt_tokens = len(input_ids) + 183 * len(image_data)
                payload_obj = {
                    "text": reply_text,
                    "output_ids": out_ids,
                    "meta_info": {
                        "prompt_tokens": expanded_prompt_tokens,
                        "completion_tokens": len(out_ids),
                        "cached_tokens": 0,
                        "finish_reason": {"type": "stop", "matched": stop_id},
                    },
                }
                if req.get("stream"):
                    sse = f"data: {json.dumps(payload_obj)}\n\ndata: [DONE]\n\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                else:
                    resp = json.dumps(payload_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                state.deepseek_done_event(call_num).set()
                return

            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


class ControlClient:
    """Async JSON-lines Unix socket client for `affordance run --control PATH`."""

    def __init__(self, sock_path: pathlib.Path) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        deadline = time.perf_counter() + 10.0
        while True:
            try:
                self.sock.connect(str(sock_path))
                break
            except OSError:
                if time.perf_counter() > deadline:
                    raise RuntimeError(f"control socket did not appear at {sock_path}")
                time.sleep(0.02)
        self._lock = threading.Lock()
        self._next_id = 1
        self._waiters: Dict[int, Tuple[threading.Event, Dict[str, Any]]] = {}
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        buf = b""
        while True:
            try:
                chunk = self.sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                msg = json.loads(line.decode("utf-8"))
                req_id = msg.get("id")
                if req_id is not None:
                    with self._lock:
                        pair = self._waiters.get(req_id)
                    if pair is not None:
                        ev, holder = pair
                        holder["msg"] = msg
                        ev.set()

    def send_async(self, obj: Dict[str, Any]) -> Tuple[threading.Event, Dict[str, Any]]:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            ev = threading.Event()
            holder: Dict[str, Any] = {}
            self._waiters[req_id] = (ev, holder)
            payload = dict(obj)
            payload["id"] = req_id
            data = (json.dumps(payload) + "\n").encode("utf-8")
            self.sock.sendall(data)
        return ev, holder

    def request(self, obj: Dict[str, Any], timeout: float = 10.0) -> Dict[str, Any]:
        ev, holder = self.send_async(obj)
        if not ev.wait(timeout=timeout):
            raise TimeoutError(f"control request timed out: {obj}")
        return holder["msg"]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def build_cfg(
    run_dir: pathlib.Path,
    vm_url: str,
    l2_url: str,
    ds_url: str,
    *,
    auto_tick_ms: int = 0,
    max_motor_turns: int = 12,
    max_slow_turns: int = 8,
    keyframe_every: int = 100,
    max_wall_s: int = 45,
    resume_ack_timeout_ms: Optional[int] = None,
    resume_ack_delay_ms: Optional[int] = None,
    vm_headers: Optional[Dict[str, str]] = None,
    instance_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    props: Dict[str, Any] = {
        "root_objective": "Draw a smooth red circle and click Save.",
        "keyframe_every": keyframe_every,
        "stall_threshold": 50,
        "auto_tick_ms": auto_tick_ms,
        "max_motor_turns": max_motor_turns,
        "max_slow_turns": max_slow_turns,
    }
    if resume_ack_timeout_ms is not None:
        props["resume_ack_timeout_ms"] = resume_ack_timeout_ms
    if resume_ack_delay_ms is not None:
        props["resume_ack_delay_ms"] = resume_ack_delay_ms
    vm_machine: Dict[str, Any] = {
        "kind": "http",
        "url": vm_url,
        "timeout_ms": 5000,
        "max_request_bytes": 4194304,
        "max_response_bytes": 8388608,
    }
    if vm_headers:
        vm_machine["headers"] = dict(vm_headers)
    cfg: Dict[str, Any] = {
        "app": {"view": str(HERE / "openskydive.tsx"), "tokenizer": str(LUMINE2_TOK)},
        "library": str(AFFORDANCE_VIEWS),
        "model": {
            "kind": "sglang",
            "url": l2_url,
            "tokenizer": str(LUMINE2_TOK),
            "template": "LumineResearch/Lumine2",
            "context": 32768,
            "stream": False,
            "sampling": {"temperature": 0.0},
        },
        "models": {
            "lumine2": {
                "kind": "sglang",
                "url": l2_url,
                "tokenizer": str(LUMINE2_TOK),
                "template": "LumineResearch/Lumine2",
                "context": 32768,
                "stream": False,
                "sampling": {"temperature": 0.0},
            },
            "deepseek_v41": {
                "kind": "sglang",
                "url": ds_url,
                "tokenizer": str(DEEPSEEK_TOK),
                "template": "deepseek_v41",
                "template_options": {"enable_thinking": True, "keep_replies": True},
                "context": 65536,
                "stream": False,
                "sampling": {"temperature": 0.2},
            },
        },
        "machines": {
            "vm": vm_machine,
            "voice_io": {
                "kind": "command",
                "argv": ["python3", str(HERE / "voice_bridge.py")],
                "persistent": True,
                "events_target": "root/voice",
            },
        },
        "instances": [
            {
                "id": "root",
                "model": None,
                "dedicated_worker": True,
                "max_new": 512,
                "props": props,
            }
        ],
        "dir": str(run_dir),
        "fsync": False,
        "keep_running": True,
        "workers": 1,
        "model_threads": 8,
        "exec_threads": 8,
        "max_wall_s": max_wall_s,
    }
    if instance_env:
        cfg["env"] = dict(instance_env)
    return cfg


def count_motor_trace(run_dir: pathlib.Path) -> Tuple[int, int]:
    appends = 0
    rewrites = 0
    for inst_dir in (run_dir / "instances").iterdir():
        meta_p = inst_dir / "instance.json"
        trace_p = inst_dir / "trace.jsonl"
        if meta_p.exists() and trace_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta.get("id") == "root/motor":
                for line in trace_p.read_text().splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("t") == "render" and "append" in rec:
                        if rec["append"] == "exact":
                            appends += 1
                        elif rec["append"] == "rewrite":
                            rewrites += 1
    return appends, rewrites


def wait_running(ctrl: ControlClient) -> None:
    for _ in range(250):
        st = ctrl.request({"type": "status"})
        if st.get("value", {}).get("state") == "running":
            return
        time.sleep(0.02)
    raise RuntimeError("affordance runtime failed to reach running state")


def wait_for(pred, timeout: float, msg: str) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if pred():
            return
        time.sleep(0.005)
    raise AssertionError(msg)


def run_suite_a(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_replies: List[str],
    deepseek_replies: List[str],
) -> Dict[str, Any]:
    state = MockState()
    state.sleep_on_lb_drag = True
    state.deepseek_delay_call1_on_stroke = True

    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, lumine_replies)
    ds_srv, ds_url = start_deepseek_server(state, deepseek_enc, deepseek_replies)
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-a-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_a.json"
            cfg_path.write_text(json.dumps(build_cfg(run_dir, vm_url, l2_url, ds_url), indent=2))

            proc = subprocess.Popen(
                [str(AFFORDANCE_BIN), "run", str(cfg_path), "--control", str(sock_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)

                # --- PHASE 1 & 2: Live 6-slice /act + Binary JPEG + Atomic Lease + Stale Fence + Handoff fields ---
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "frame_tick",
                        "payload": {"seq": 1, "force_keyframe": True},
                    }
                )
                assert r["type"] == "result", r
                assert state.deepseek_call1_entered.wait(timeout=5.0), "Slow Brain call 1 did not start"
                wait_for(lambda: len(state.acts) >= 1, 5.0, "Motor step 1 did not execute /act")

                # Tick 2: LB drag stroke (LB in slices 0..4, release in slice 5) -> acquires lease,
                # sleeps 110ms so mid-stroke obs is suppressed, then releases lease -> fence_seq & control_gen bump!
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 2}}
                )
                assert r["type"] == "result", r
                assert state.stroke_entered.wait(timeout=5.0), "Motor stroke tick 2 did not enter /act"

                time.sleep(0.02)
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "mid_stroke_keyframe"},
                    }
                )
                assert r["type"] == "result", r

                assert state.stroke_finished.wait(timeout=5.0), "Motor stroke did not finish"
                assert state.deepseek_done_event(1).wait(timeout=5.0), "Slow Brain stale call 1 did not finish"
                time.sleep(0.06)

                # Post-lease fresh observation -> DeepSeek call 2 emits full handoff (point, drag_to, path, until)
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "post_lease_keyframe"},
                    }
                )
                assert r["type"] == "result", r
                assert state.deepseek_done_event(2).wait(timeout=5.0), "Slow Brain fresh call 2 did not finish"
                time.sleep(0.06)

                # --- P0.1 + P0 #2 FAIL-CLOSED TESTS: executed=false AND stale_gen=true MUST NOT count! ---
                prev_lumine_calls = len(state.lumine_calls)
                state.fail_next_act = "not_executed"
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 3}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.lumine_calls) > prev_lumine_calls and state.fail_next_act is None,
                    5.0,
                    "Fail-closed /act (not_executed) test tick did not reach VM",
                )
                time.sleep(0.05)

                prev_lumine_calls = len(state.lumine_calls)
                state.fail_next_act = "stale_gen"
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 4}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.lumine_calls) > prev_lumine_calls and state.fail_next_act is None,
                    5.0,
                    "Fail-closed /act (stale_gen) test tick did not reach VM",
                )
                time.sleep(0.06)

                # --- PHASE 3: Coalesced Latest-Frame Mailbox (30 ticks -> collapsed) ---
                burst_waiters = []
                for seq in range(10, 40):
                    burst_waiters.append(
                        ctrl.send_async(
                            {
                                "type": "event",
                                "target": "root",
                                "name": "frame_tick",
                                "coalesce": "frame_tick",
                                "payload": {"seq": seq, "burn_work": 6000},
                            }
                        )
                    )
                coalesce_ok = 0
                coalesce_superseded = 0
                for ev, holder in burst_waiters:
                    assert ev.wait(timeout=10.0), "coalesced tick timed out"
                    msg = holder["msg"]
                    if msg["type"] == "result":
                        coalesce_ok += 1
                    elif msg["type"] == "error" and "superseded" in msg.get("message", ""):
                        coalesce_superseded += 1
                    else:
                        raise AssertionError(f"unexpected coalesce reply: {msg}")
                time.sleep(0.08)

                # --- P1 #1 DYNAMIC GOAL UPDATE + Audit #91A P1.7 (clear cached frame & require fresh post-transition obs!) ---
                resumes_before_pivot = len(state.resumes)
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop and open Firefox", "seq": 10},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.resumes) > resumes_before_pivot,
                    5.0,
                    "Goal pivot /resume did not fire",
                )
                time.sleep(0.06)
                # Audit #91A P1.7: Slow Brain MUST NOT run on stale pre-transition cached frame!
                assert not state.deepseek_done_event(3).is_set(), (
                    "Audit #91A P1.7 FAIL: Slow Brain call 3 fired on stale pre-transition cached frame!"
                )

                acts_before_goal_tick = len(state.acts)
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 41}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.acts) > acts_before_goal_tick,
                    5.0,
                    "Post-goal-update motor tick did not execute",
                )
                assert state.deepseek_done_event(3).wait(timeout=5.0), (
                    "Goal pivot Slow Brain call 3 did not finish after fresh post-transition frame"
                )
                time.sleep(0.05)

                # --- PHASE 4: Priority "immediate" KILL (<50 ms) + Live /pause & /release_held ---
                state.block_next_act = True
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 99}}
                )
                assert r["type"] == "result", r
                assert state.slow_act_entered.wait(timeout=5.0), "Motor tick 99 did not enter blocking /act"

                backlog_waiters = []
                for seq in range(100, 115):
                    backlog_waiters.append(
                        ctrl.send_async(
                            {
                                "type": "event",
                                "target": "root",
                                "name": "frame_tick",
                                "payload": {"seq": seq, "burn_work": 10000},
                            }
                        )
                    )

                t_kill_sent = time.perf_counter()
                kill_reply = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 20},
                    }
                )
                assert kill_reply["type"] == "result", kill_reply
                # Audit #89A P2: Snapshot post-kill /act HTTP counter IMMEDIATELY at STOP receipt
                # (BEFORE cancellation wait, backlog draining, 50ms sleep, or pause completion)!
                acts_after_kill = len(state.acts)
                act_reqs_after_kill = len(state.act_requests)

                deadline = time.perf_counter() + 2.0
                while state.kill_cancelled_at is None and time.perf_counter() < deadline:
                    time.sleep(0.001)
                assert state.kill_cancelled_at is not None, "blocking /act 99 was not cancelled on kill!"
                kill_latency_ms = (state.kill_cancelled_at - t_kill_sent) * 1000.0

                for ev, _ in backlog_waiters:
                    ev.wait(timeout=5.0)
                time.sleep(0.05)

                assert len(state.act_requests) == act_reqs_after_kill, (
                    f"Audit #89A P2 FAIL: /act HTTP leaked during kill drain/50ms window! "
                    f"({len(state.act_requests)} vs {act_reqs_after_kill})"
                )

                # --- P0.3 MONOTONIC `intent.seq` REGRESSION TEST ---
                # An older queued goal (seq=15 < acknowledged kill seq=20) MUST be dropped & NEVER reopen!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "payload": {"text": "open terminal and draw a green star", "seq": 15},
                    }
                )
                assert r["type"] == "result", r
                time.sleep(0.04)

                # --- P0 #1 & Audit #88A P0.1 EXPLICIT STOP / PROHIBITION / CURLY APOSTROPHE REGRESSION TESTS ---
                # Compound prohibitions, apostrophe-free `dont`, `never <verb>`, `do not <verb>`,
                # `stop, actually just wait`, & smart apostrophes MUST ALWAYS classify as `kill` (never `goal`)!
                stop_phrases = [
                    (21, "stop and do nothing"),
                    (22, "stop, do not click"),
                    (23, "don't click"),
                    (24, "stop! wait"),
                    (25, "wait"),
                    (26, "stop, don't move and click"),
                    (27, "don\u2019t click"),
                    (28, "don\u2018t click"),
                    (29, "don`t click"),
                    (30, "stop and don't touch anything"),
                    (31, "stop, don\u2019t move and click"),
                    (32, "don't move and click"),
                    # Audit #88A P0.1 — all 7 verified explicit prohibition phrases:
                    (33, "don't scroll"),
                    (34, "never click"),
                    (35, "do not save"),
                    (36, "do not drag"),
                    (37, "don't press Enter"),
                    (38, "stop, actually just wait"),
                    (39, "dont click and drag"),
                ]
                for seq, phrase in stop_phrases:
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": phrase, "seq": seq},
                        }
                    )
                    assert r["type"] == "result", r

                # P0 #1 defense-in-depth: even a mislabeled direct `voice_intent` with kind="goal"
                # carrying a prohibition MUST be coerced to `kill` and NEVER reopen ACT!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "voice_intent",
                        "priority": "immediate",
                        "payload": {
                            "kind": "goal",
                            "text": "stop, don\u2019t move and click",
                            "seq": 40,
                        },
                    }
                )
                assert r["type"] == "result", r

                # Audit #88A P0.1: Even when mode="reflex" is explicitly requested on "hands off" / "do nothing",
                # stop/prohibition classification MUST run FIRST and execute quiet/kill (NEVER reflex or resume)!
                for reflex_seq, quiet_phrase in ((41, "hands off"), (42, "do nothing")):
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": quiet_phrase, "mode": "reflex", "seq": reflex_seq},
                        }
                    )
                    assert r["type"] == "result", r

                # --- P1 #17 HUGE-SEQ / SAFE-INTEGER SATURATION STOP SAFETY ---
                # Huge nanosecond timestamp (> MAX_SAFE_INTEGER) MUST NEVER saturate voice seqRef
                # or root lastIntentSeqRef, and subsequent STOP (even without seq or with stale seq=1)
                # MUST NEVER be dropped!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 1765789200000000000},
                    }
                )
                assert r["type"] == "result", r
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 9007199254740991},
                    }
                )
                assert r["type"] == "result", r
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!"},
                    }
                )
                assert r["type"] == "result", r
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 1},
                    }
                )
                assert r["type"] == "result", r
                time.sleep(0.05)

                # Verify ZERO /act HTTP requests leaked during stale goal, stop/prohibition phrases,
                # mode="reflex" quiet overrides, or huge-seq STOPs!
                assert len(state.acts) == acts_after_kill, (
                    f"unexpected /act during killed/stopped state: {len(state.acts)} vs {acts_after_kill}"
                )
                assert len(state.act_requests) == act_reqs_after_kill, (
                    f"unexpected /act HTTP request during killed/stopped state: {len(state.act_requests)} vs {act_reqs_after_kill}"
                )

                # --- P1 #2 TUTOR MODE REGRESSION TEST (accepts highlight while staying paused in QUIET_HOLD!) ---
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "show me where the save button is", "seq": 50},
                    }
                )
                assert r["type"] == "result", r
                assert state.deepseek_done_event(4).wait(timeout=5.0), "Tutor Slow Brain call 4 did not finish"
                time.sleep(0.06)
                assert len(state.acts) == acts_after_kill, "Tutor mode must NEVER wake motor /act!"
                assert len(state.act_requests) == act_reqs_after_kill, "Tutor mode must NEVER send /act HTTP!"

                # --- P0.2 LIVE `/resume` + P1 #2 `complete: true -> DONE_QUIET` REGRESSION TEST ---
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "resume", "seq": 51},
                    }
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.resumes) >= 1 and not state.vm_paused, 5.0, "VM /resume was not called!")
                # Allow motor's onVmResumeAck callback to commit paused=false in Root before observe_now.
                time.sleep(0.06)

                # Trigger Slow Brain call 5 returning mode="DONE_QUIET", complete=True -> MUST commit DONE_QUIET + pause!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "completion_check"},
                    }
                )
                assert r["type"] == "result", r
                assert state.deepseek_done_event(5).wait(timeout=5.0), "Completion Slow Brain call 5 did not finish"
                time.sleep(0.08)

                # Graceful shutdown -> collect full Root snapshot
                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite A affordance exited {proc.returncode}\nSTDERR:\n{stderr}\nSTDOUT:\n{stdout}"
            summary = json.loads(stdout)

            by_id = {inst["id"]: inst for inst in summary["per_instance"]}
            for name in ("root", "root/motor", "root/slow_brain", "root/voice"):
                assert by_id[name].get("error") is None, f"instance {name} errored: {by_id[name]}"
            h_err_a, m_err_a = require_summary_errors(summary, "Suite A")

            snap = by_id["root"]["stopped"]
            assert snap is not None

            # --- STRICT ASSERTIONS ---
            # P0.1 & P0 #2 & P2 #31: Live /act 6-slice contract, control_gen/min_control_gen, slice_s=0.022
            assert state.act_contract_errors == [], f"VM /act contract violations: {state.act_contract_errors}"
            assert state.control_gen_errors == [], f"P0 #2 VM control_gen violations: {state.control_gen_errors}"
            assert state.forbidden_release_all_hits == 0, "Forbidden nonexistent /release_all was called!"
            first_act = state.acts[0]["payload"]
            assert first_act["sync"] is True and len(first_act["slices"]) == 6
            assert abs(float(first_act["slice_s"]) - 0.022) < 1e-6, f"P2 #31 slice_s mismatch: {first_act}"
            assert isinstance(first_act.get("control_gen"), int), f"P0 #2 missing control_gen on /act: {first_act}"
            assert all(isinstance(p["payload"].get("control_gen"), int) and isinstance(p["payload"].get("min_control_gen"), int) for p in state.pauses)
            assert all(isinstance(r_item["payload"].get("control_gen"), int) and isinstance(r_item["payload"].get("min_control_gen"), int) for r_item in state.resumes)
            assert all(isinstance(rel["payload"].get("control_gen"), int) and isinstance(rel["payload"].get("min_control_gen"), int) for rel in state.release_helds)
            assert sum(sl["dx"] for sl in first_act["slices"]) == 12
            assert sum(sl["dy"] for sl in first_act["slices"]) == -4
            drag_act = state.acts[1]["payload"]
            assert all("LMB" in drag_act["slices"][i]["keys"] for i in range(5)), f"LB->LMB normalization failed: {drag_act}"
            assert drag_act["slices"][5]["keys"] == [], f"Drag release slice mismatch: {drag_act}"
            assert sum(sl["dx"] for sl in drag_act["slices"]) == 40
            assert any(e.get("reason") == "act_not_executed" for e in snap["motor_act_errors"]), (
                f"P0.1 fail-closed did not record act_not_executed: {snap['motor_act_errors']}"
            )
            assert any(e.get("reason") == "stale_gen" for e in snap["motor_act_errors"]), (
                f"P0 #2 stale_gen rejection not recorded: {snap['motor_act_errors']}"
            )
            assert snap["motor_steps"] == len(state.acts) - 1, (
                # tick 99 was aborted mid-act (in state.acts); ticks 3 & 4 failed closed (not in state.acts)
                f"motor_steps={snap['motor_steps']} mismatch with completed acts (total received={len(state.acts)})"
            )

            # Binary JPEG + Exact KV-cache append even across dynamic goal update!
            assert snap["last_frame_bytes"] == len(FAKE_JPEG_BYTES)
            assert all(c["has_exact_jpeg"] for c in state.lumine_calls)
            assert all(c["has_exact_jpeg"] for c in state.deepseek_calls)
            motor_trace_appends, motor_trace_rewrites = count_motor_trace(run_dir)
            assert summary.get("exact_appends", 0) >= 1 and summary.get("rewrites", 0) == 0, (
                f"Expected 0 rewrites (even across dynamic goal change!), got summary={summary}"
            )
            assert motor_trace_rewrites == 0 and motor_trace_appends >= 2, (
                f"Motor KV rewrites occurred: appends={motor_trace_appends}, rewrites={motor_trace_rewrites}"
            )
            assert state.lumine_prefix_matches >= 2

            # Coalesced mailbox
            assert coalesce_superseded > 0 and coalesce_ok < 30
            assert 39 in snap["tick_seqs"]

            # P0.2: Priority kill (<50 ms) + live /pause, /release_held, /resume acks
            assert kill_latency_ms < 50.0, f"kill latency too high: {kill_latency_ms:.2f} ms"
            order = snap["event_order"]
            assert order.index("voice:kill") < order.index("tick:114"), f"voice:kill did not preempt backlog: {order}"
            assert len(state.pauses) >= 1, "VM /pause not called"
            assert len(state.release_helds) >= 1, "VM /release_held not called"
            assert len(state.resumes) >= 1, "VM /resume not called"
            assert any(
                a.get("vm_pause_ack") is True and a.get("vm_release_ack") is True
                for a in snap["motor_aborts"]
            ), f"Faithful VM abort acks missing: {snap['motor_aborts']}"

            # P0.3: Stale obs_seq/control_gen fence + monotonic intent.seq
            assert snap["suppressed_obs"] >= 1
            fenced = snap["fenced_directives"]
            assert any(d.get("obs_seq") == 1 and "Ctrl+Z" in str(d.get("directive", "")) for d in fenced), (
                f"stale pre-lease Ctrl+Z not fenced: {fenced}"
            )
            applied = snap["applied_directives"]
            assert not any("Ctrl+Z" in str(d.get("directive", "")) for d in applied)
            assert any(
                d.get("seq") == 15 and d.get("kind") == "goal" for d in snap["dropped_intents"]
            ), f"P0.3 older queued goal (seq=15) was not dropped after kill (seq=20): {snap['dropped_intents']}"

            # P0 #1 & P0.4: Explicit stop & compound prohibition phrases NEVER classify as goal
            by_seq = {x["seq"]: x for x in snap["interrupt_log"]}
            assert by_seq[10]["kind"] == "goal", f"Genuine compound pivot failed: {by_seq[10]}"
            for seq, phrase in stop_phrases:
                assert seq in by_seq, f"Stop phrase {phrase!r} missing from interrupt_log"
                assert by_seq[seq]["kind"] == "kill", (
                    f"P0 #1 FAIL: {phrase!r} misclassified as {by_seq[seq]['kind']!r}!"
                )
            assert by_seq[40]["kind"] == "kill", f"P0 #1 defense-in-depth coercion failed: {by_seq[40]}"
            assert by_seq[41]["kind"] == "quiet", f"Audit #88A P0.1 mode='reflex' hands off failed: {by_seq[41]}"
            assert by_seq[42]["kind"] == "quiet", f"Audit #88A P0.1 mode='reflex' do nothing failed: {by_seq[42]}"

            # P1 #17: Huge-seq never saturated last_intent_seq & STOP was never dropped!
            assert snap["last_intent_seq"] < 9007199254740991 - 1024, (
                f"P1 #17 FAIL: last_intent_seq saturated to {snap['last_intent_seq']}"
            )
            assert not any(d.get("kind") in ("kill", "quiet") for d in snap["dropped_intents"]), (
                f"P1 #17 FAIL: emergency kill/quiet was dropped: {snap['dropped_intents']}"
            )
            kill_entries = [x for x in snap["interrupt_log"] if x.get("text") == "stop!"]
            assert len(kill_entries) >= 5, f"P1 #17 FAIL: expected >=5 stop! kills processed, got {kill_entries}"

            # P1 #2: Handoff fields forwarded, tutor mode accepted, complete: true forced DONE_QUIET
            save_applied = [d for d in applied if "Save" in str(d.get("directive", ""))]
            assert save_applied, f"Fresh Save directive missing: {applied}"
            assert save_applied[0]["point"] == [0.62, 0.44]
            assert save_applied[0]["drag_to"] == [0.75, 0.44]
            assert save_applied[0]["path"] == [[0.62, 0.44], [0.7, 0.44], [0.75, 0.44]]
            assert save_applied[0]["until"] == "button highlighted"

            assert len(snap["tutor_highlights"]) >= 1, f"P1 #2 tutor highlight rejected/missing: {snap}"
            assert snap["tutor_highlights"][0]["point"] == [0.88, 0.12]
            assert snap["tutor_highlights"][0]["mode"] == "QUIET_HOLD"

            assert snap["mode"] == "DONE_QUIET", f"complete: true did not force DONE_QUIET: {snap['mode']}"
            assert snap["paused"] is True, f"DONE_QUIET did not set paused=True: {snap['paused']}"
            assert snap["complete"] is True
            assert state.vm_paused is True, "VM was not paused when complete: true forced DONE_QUIET!"

            # Buffered durability (`fsync: false`) deterministic `--restore` replay
            restore_proc = subprocess.run(
                [
                    str(AFFORDANCE_BIN),
                    "run",
                    str(cfg_path),
                    "--restore",
                    "--set",
                    "keep_running=false",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert restore_proc.returncode == 0, f"restore failed:\n{restore_proc.stderr}"
            restore_summary = json.loads(restore_proc.stdout)
            h_err_ar, m_err_ar = require_summary_errors(restore_summary, "Suite A restore")
            restore_root = {i["id"]: i for i in restore_summary["per_instance"]}["root"]
            assert restore_root.get("error") is None
            assert restore_root["stopped"] == snap, "restored root state diverged from live run!"

            return {
                "pass": True,
                "handler_errors": h_err_a + h_err_ar,
                "model_errors": m_err_a + m_err_ar,
                "post_kill_act_requests": state.post_kill_act_requests,
                "p0_1_live_act_contract": {
                    "acts_validated": len(state.acts),
                    "contract_errors": 0,
                    "fail_closed_errors_caught": len(snap["motor_act_errors"]),
                    "forbidden_release_all_hits": state.forbidden_release_all_hits,
                },
                "p0_2_priority_kill": {
                    "kill_to_cancel_ms": round(kill_latency_ms, 2),
                    "vm_pauses": len(state.pauses),
                    "vm_release_helds": len(state.release_helds),
                    "vm_resumes": len(state.resumes),
                },
                "p0_3_fencing_and_monotonic_seq": {
                    "suppressed_mid_stroke_obs": snap["suppressed_obs"],
                    "fenced_directives": len(fenced),
                    "dropped_stale_intents": snap["dropped_intents"],
                    "control_gen": snap["control_gen"],
                    "fence_seq": snap["fence_seq"],
                },
                "p0_4_stop_phrase_classification": {
                    phrase: by_seq[seq]["kind"] for seq, phrase in stop_phrases
                },
                "p1_1_goal_update_zero_rewrites": {
                    "total_exact_appends": summary.get("exact_appends", 0),
                    "total_rewrites": summary.get("rewrites", 0),
                    "motor_trace_exact_appends": motor_trace_appends,
                    "motor_trace_rewrites": motor_trace_rewrites,
                    "server_wire_prefix_matches": state.lumine_prefix_matches,
                },
                "p1_2_handoff_tutor_done": {
                    "forwarded_drag_to": save_applied[0]["drag_to"],
                    "forwarded_path_len": len(save_applied[0]["path"]),
                    "forwarded_until": save_applied[0]["until"],
                    "tutor_highlights": len(snap["tutor_highlights"]),
                    "final_mode": snap["mode"],
                    "final_paused": snap["paused"],
                    "final_complete": snap["complete"],
                },
                "coalesced_mailbox": {
                    "burst_sent": 30,
                    "delivered": coalesce_ok,
                    "superseded": coalesce_superseded,
                },
                "buffered_durability_restore_identical": True,
            }
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()


def run_suite_b(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move_reply: str,
    lumine_hold_lb_reply: str,
    deepseek_noop_reply: str,
) -> Dict[str, Any]:
    """Suite B: P0.2 stale-closure `auto_tick_ms` kill safety + failed-VM-ack lease retention."""
    state = MockState()
    # First 2 auto-ticks move normally; after resume, tick holds LB across all 6 slices (lease stays held!).
    replies = [lumine_move_reply, lumine_move_reply, lumine_hold_lb_reply, lumine_hold_lb_reply]
    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, replies)
    ds_srv, ds_url = start_deepseek_server(state, deepseek_enc, [deepseek_noop_reply])
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-b-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_b.json"
            cfg_path.write_text(
                json.dumps(
                    build_cfg(run_dir, vm_url, l2_url, ds_url, auto_tick_ms=40, keyframe_every=1000),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [str(AFFORDANCE_BIN), "run", str(cfg_path), "--control", str(sock_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)

                # Wait for auto_tick_ms (40 ms) to autonomously execute >= 2 ticks!
                wait_for(lambda: len(state.acts) >= 2, 5.0, "auto_tick_ms did not fire 2 ticks")

                # Fire KILL -> must IMMEDIATELY silence auto_tick_ms loop!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 1},
                    }
                )
                assert r["type"] == "result", r
                # Audit #89A P2: Snapshot post-kill /act HTTP counter IMMEDIATELY at STOP receipt
                # (BEFORE pause/release completion and BEFORE the 250ms wait)!
                acts_at_kill = len(state.acts)
                act_reqs_at_kill = len(state.act_requests)
                wait_for(lambda: len(state.pauses) >= 1 and len(state.release_helds) >= 1, 3.0, "kill pause/release missing")

                # Wait 250 ms (>6 auto-tick periods!) and assert ZERO further /act HTTP requests!
                time.sleep(0.25)
                acts_after_wait = len(state.acts)
                act_reqs_after_wait = len(state.act_requests)
                assert act_reqs_after_wait == act_reqs_at_kill, (
                    f"P0.2 STALE CLOSURE FAIL: auto_tick_ms sent {act_reqs_after_wait - act_reqs_at_kill} /act HTTP requests after kill!"
                )
                assert acts_after_wait == acts_at_kill, (
                    f"P0.2 STALE CLOSURE FAIL: auto_tick_ms emitted {acts_after_wait - acts_at_kill} /act calls after kill!"
                )

                # Now resume -> next tick holds LB across all 6 slices -> lease_active=True stays held!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "resume", "seq": 2},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.acts) > acts_at_kill
                    and all("LMB" in sl["keys"] for sl in state.acts[-1]["payload"]["slices"]),
                    5.0,
                    "Continuous LB drag tick did not execute after resume",
                )

                # Simulate persistent VM /release_held failure (HTTP 503) during kill -> lease_active MUST stay True
                # even while background vm_stop_pending retries keep attempting /release_held!
                state.fail_release_held_remaining = 50
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 3},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: state.fail_release_held_remaining < 50,
                    3.0,
                    "Failed /release_held was not attempted",
                )
                time.sleep(0.08)

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite B failed ({proc.returncode}):\n{stderr}"
            summary = json.loads(stdout)
            h_err_b, m_err_b = require_summary_errors(summary, "Suite B")
            snap = {i["id"]: i for i in summary["per_instance"]}["root"]["stopped"]

            assert state.forbidden_release_all_hits == 0
            assert state.act_contract_errors == []
            assert state.control_gen_errors == [], f"Suite B control_gen violations: {state.control_gen_errors}"
            assert snap["lease_active"] is True, (
                f"P0.2 FAIL: lease_active was cleared despite failed VM /release_held ack! snap={snap}"
            )
            failed_ack_aborts = [
                a
                for a in snap["motor_aborts"]
                if a.get("phase") == "vm_abort"
                and a.get("vm_pause_ack") is True
                and a.get("vm_release_ack") is False
                and a.get("lease_released") is False
            ]
            assert failed_ack_aborts, f"Faithful failed VM release ack not recorded: {snap['motor_aborts']}"

            return {
                "pass": True,
                "handler_errors": h_err_b,
                "model_errors": m_err_b,
                "auto_tick_ms": 40,
                "acts_before_kill": acts_at_kill,
                "post_kill_acts_during_250ms": act_reqs_after_wait - act_reqs_at_kill,
                "post_kill_act_requests": max(state.post_kill_act_requests, act_reqs_after_wait - act_reqs_at_kill),
                "lease_retained_on_failed_release_ack": snap["lease_active"],
                "failed_ack_record": failed_ack_aborts[-1],
            }
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()


def run_suite_c(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move_reply: str,
    deepseek_noop_reply: str,
) -> Dict[str, Any]:
    """Suite C: P1 #1 40-tick rollover stress test (<32,768 tokens + steady-state exact KV appends)."""
    state = MockState()
    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, [lumine_move_reply])
    ds_srv, ds_url = start_deepseek_server(state, deepseek_enc, [deepseek_noop_reply])
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-c-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_c.json"
            cfg_path.write_text(
                json.dumps(
                    build_cfg(
                        run_dir,
                        vm_url,
                        l2_url,
                        ds_url,
                        auto_tick_ms=0,
                        max_motor_turns=12,
                        keyframe_every=1000,
                        max_wall_s=60,
                    ),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [str(AFFORDANCE_BIN), "run", str(cfg_path), "--control", str(sock_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)
                for seq in range(1, 41):
                    target_acts = seq
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": seq}}
                    )
                    assert r["type"] == "result", r
                    wait_for(lambda t=target_acts: len(state.acts) >= t, 5.0, f"tick {seq} did not finish")

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=20)
            assert proc.returncode == 0, f"Suite C failed ({proc.returncode}):\n{stderr}"
            summary = json.loads(stdout)
            h_err_c, m_err_c = require_summary_errors(summary, "Suite C")
            snap = {i["id"]: i for i in summary["per_instance"]}["root"]["stopped"]

            motor_trace_appends, motor_trace_rewrites = count_motor_trace(run_dir)
            expanded_tokens = [c["expanded_prompt_tokens"] for c in state.lumine_calls]
            max_expanded = max(expanded_tokens)
            max_images = max(c["image_count"] for c in state.lumine_calls)
            rollovers = len(snap["motor_rollovers"])

            assert state.act_contract_errors == []
            assert state.control_gen_errors == []
            assert len(state.lumine_calls) == 40, f"expected 40 motor calls, got {len(state.lumine_calls)}"
            assert max_expanded < 32768, f"P1 #1 FAIL: expanded prompt hit {max_expanded} >= 32768!"
            assert max_images <= 12, f"P1 #1 FAIL: sliding window exceeded 12 frames ({max_images})"
            assert rollovers == 3, f"expected 3 rollovers over 40 ticks with cap=12, got {rollovers}"
            assert motor_trace_rewrites <= rollovers, (
                f"unintended KV rewrites detected: rewrites={motor_trace_rewrites} vs rollovers={rollovers}"
            )
            assert motor_trace_appends >= 40 - 1 - rollovers, (
                f"expected >= {40 - 1 - rollovers} steady-state exact appends, got {motor_trace_appends}"
            )
            assert state.lumine_prefix_matches == 40 - 1 - rollovers, (
                f"server wire prefix matches mismatch: {state.lumine_prefix_matches} vs expected {40 - 1 - rollovers}"
            )

            return {
                "pass": True,
                "handler_errors": h_err_c,
                "model_errors": m_err_c,
                "post_kill_act_requests": state.post_kill_act_requests,
                "ticks_executed": len(state.lumine_calls),
                "max_images_in_window": max_images,
                "peak_expanded_prompt_tokens": max_expanded,
                "context_limit": 32768,
                "intentional_rollovers": rollovers,
                "steady_state_exact_appends": motor_trace_appends,
                "motor_trace_rewrites": motor_trace_rewrites,
                "server_wire_prefix_matches": state.lumine_prefix_matches,
            }
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()


def contains_subsequence(haystack: List[int], needle: List[int]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return True
    return False


def run_suite_d(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_hold_lb: str,
    lumine_bad_dx: str,
    lumine_bad_dy: str,
    lumine_bad_wheel: str,
    lumine_bad_key: str,
    lumine_7_slices: str,
    lumine_5_slices: str,
    lumine_2_slices_wheel: str,
    lumine_valid_punct: str,
    lumine_move: str,
    deepseek_pivot_reply: str,
    deepseek_tutor_delete: str,
    delete_directive_tokens: List[int],
) -> Dict[str, Any]:
    """Suite D: P1 #18 (tutor queued during lease + isolated across resume), P2 #25 (1..6 slice padding & strict validation), P1 #19 (config/SASH)."""
    # P1 #19: Verify `affordance config` succeeds and affordance.yaml does not falsely claim drop-in SASH messages.
    cfg_check = subprocess.run(
        [str(AFFORDANCE_BIN), "config", str(HERE)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cfg_check.returncode == 0, f"P1 #19 affordance config failed:\n{cfg_check.stderr}"
    yaml_text = (HERE / "affordance.yaml").read_text()
    assert "no TSX changes needed" not in yaml_text, "P1 #19 FAIL: affordance.yaml still claims drop-in SASH messages!"
    assert "DO NOT point an Affordance `kind: chat` + `template: messages` binding directly at raw SASH" in yaml_text

    state = MockState()
    lumine_replies = [
        lumine_hold_lb,         # tick 1: acquires LB lease and keeps it held
        lumine_move,            # tick 2 (after resume): verifies tutor reply was NOT promoted to activeDirective!
        lumine_bad_dx,          # tick 3: rejected (dx=10001 > 10000)
        lumine_bad_dy,          # tick 4: rejected (dy=-10001 < -10000)
        lumine_bad_wheel,       # tick 5: rejected (wheel=121 > 120)
        lumine_bad_key,         # tick 6: rejected (unsupported key HYPER_BAD_KEY)
        lumine_7_slices,        # tick 7: rejected (7 slices > 6)
        lumine_5_slices,        # tick 8: ACCEPTED & padded to 6 slices (Audit #88A P2 action_protocol.py parity!)
        lumine_2_slices_wheel,  # tick 9: ACCEPTED (2 slices w/ wheel=4 -> wheels [2,2,0,0,0,0], padded keys to 6)
        lumine_valid_punct,     # tick 10: accepted (valid punctuation `;` from action_protocol.py!)
    ]
    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, lumine_replies)
    # Call 1 is tick 1's initial keyframe (stepCount==0); Call 2 is the replayed tutor query!
    ds_srv, ds_url = start_deepseek_server(state, deepseek_enc, [deepseek_pivot_reply, deepseek_tutor_delete])
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-d-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_d.json"
            cfg_path.write_text(
                json.dumps(
                    build_cfg(run_dir, vm_url, l2_url, ds_url, auto_tick_ms=0, keyframe_every=1000),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [str(AFFORDANCE_BIN), "run", str(cfg_path), "--control", str(sock_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)

                # --- P1 #18 Part 1: Acquire continuous LB lease (stays held after tick 1!) ---
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) == 1, 5.0, "Suite D tick 1 did not execute")
                assert state.deepseek_done_event(1).wait(timeout=5.0), "Suite D initial keyframe call 1 did not finish"
                time.sleep(0.03)

                # While lease_active=True, send tutor request ("show me where the Delete button is").
                # Root queues it during lease -> motor aborts + releases held -> onLeaseRelease replays tutor!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "show me where the Delete button is", "seq": 10},
                    }
                )
                assert r["type"] == "result", r
                assert state.deepseek_done_event(2).wait(timeout=5.0), (
                    "P1 #18 FAIL: Tutor request sent during active motor lease was dropped instead of replayed!"
                )
                time.sleep(0.05)
                assert len(state.acts) == 1, "P1 #18 FAIL: Tutor reply woke motor /act!"

                # --- P1 #18 Part 2: Resume -> motor tick 2 MUST NOT see/execute tutor's "Click Delete"! ---
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "resume", "seq": 11},
                    }
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.resumes) >= 1 and not state.vm_paused, 5.0, "VM /resume missing")
                # Allow motor's onVmResumeAck callback to commit paused=false in Root before frame_tick.
                time.sleep(0.06)

                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 2}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) == 2, 5.0, "Post-resume tick 2 did not execute")

                # --- P2 #25: 5 invalid Lumine actions (dx, dy, wheel, unsupported key, 7-slice) ---
                # MUST ALL be rejected without emitting ANY /act to VM!
                acts_before_invalid = len(state.acts)
                act_reqs_before_invalid = len(state.act_requests)
                for idx, tick_seq in enumerate(range(3, 8), start=1):
                    target_calls = 2 + idx
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": tick_seq}}
                    )
                    assert r["type"] == "result", r
                    wait_for(
                        lambda t=target_calls: len(state.lumine_calls) >= t,
                        5.0,
                        f"Invalid action tick {tick_seq} did not call Lumine",
                    )
                    time.sleep(0.03)

                assert len(state.acts) == acts_before_invalid, (
                    f"P2 #25 FAIL: Invalid Lumine actions leaked to VM /act! ({len(state.acts)} vs {acts_before_invalid})"
                )
                assert len(state.act_requests) == act_reqs_before_invalid, (
                    f"P2 #25 FAIL: Invalid Lumine actions sent /act HTTP requests!"
                )

                # Audit #88A P2: Ticks 8 & 9 test 1..6 slice padding (5 slices & 2 slices w/ wheel) matching action_protocol.py!
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 8}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) == acts_before_invalid + 1, 5.0, "5-slice padded tick 8 did not execute")

                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 9}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) == acts_before_invalid + 2, 5.0, "2-slice padded tick 9 did not execute")

                # Tick 10: Valid punctuation `;` action MUST pass strict validation and execute /act!
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 10}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) == acts_before_invalid + 3, 5.0, "Valid `;` tick 10 did not execute")

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite D failed ({proc.returncode}):\n{stderr}"
            summary = json.loads(stdout)
            h_err_d, m_err_d = require_summary_errors(summary, "Suite D")
            snap = {i["id"]: i for i in summary["per_instance"]}["root"]["stopped"]

            assert state.act_contract_errors == []
            assert state.control_gen_errors == []

            # P1 #18 assertions
            order = snap["event_order"]
            assert any(e.startswith("tutor_queued_during_lease") for e in order), (
                f"P1 #18 FAIL: tutor was not queued during lease: {order}"
            )
            assert any(e.startswith("tutor_replayed_after_lease") for e in order), (
                f"P1 #18 FAIL: tutor was not replayed after lease release: {order}"
            )
            assert len(snap["tutor_highlights"]) == 1
            assert snap["tutor_highlights"][0]["directive"] == "Click Delete"
            assert snap["tutor_highlights"][0]["point"] == [0.91, 0.88]
            assert snap["tutor_highlights"][0]["mode"] == "QUIET_HOLD"
            assert "Click Delete" not in str(snap["active_directive"]), (
                f"P1 #18 FAIL: tutor directive polluted active_directive! {snap['active_directive']!r}"
            )
            assert snap["active_point"] != [0.91, 0.88], (
                f"P1 #18 FAIL: tutor point polluted active_point! {snap['active_point']!r}"
            )
            post_resume_ids = state.lumine_calls[1]["input_ids"]
            assert not contains_subsequence(post_resume_ids, delete_directive_tokens), (
                "P1 #18 FAIL: Tutor directive 'Click Delete' leaked into post-resume Lumine-2 prompt!"
            )

            # P2 #25 + Audit #88A P2 1..6 slice padding assertions
            invalid_errors = [e for e in snap["motor_act_errors"] if e.get("reason") == "invalid_action"]
            assert len(invalid_errors) == 5, (
                f"P2 #25 FAIL: expected 5 invalid_action rejections, got {len(invalid_errors)}: {invalid_errors}"
            )
            err_texts = " | ".join(str(e.get("error", "")) for e in invalid_errors)
            assert "Mouse dx" in err_texts
            assert "Mouse dy" in err_texts
            assert "Mouse wheel" in err_texts
            assert "Unsupported action key" in err_texts
            assert "between 1 and 6 slices" in err_texts

            # Verify 5-slice padding (acts[-3]) and 2-slice wheel padding (acts[-2]) match action_protocol.py!
            act_5sl = state.acts[-3]["payload"]["slices"]
            assert len(act_5sl) == 6
            assert sum(sl["dx"] for sl in act_5sl) == 5 and sum(sl["dy"] for sl in act_5sl) == 5
            assert act_5sl[5]["keys"] == []

            act_2sl = state.acts[-2]["payload"]["slices"]
            assert len(act_2sl) == 6
            assert sum(sl["dx"] for sl in act_2sl) == 12 and sum(sl["dy"] for sl in act_2sl) == -6
            assert [sl["wheel"] for sl in act_2sl] == [2, 2, 0, 0, 0, 0], f"2-slice wheel split mismatch: {act_2sl}"
            assert [sl["keys"] for sl in act_2sl] == [["w"], ["shift"], [], [], [], []], (
                f"2-slice keyboard padding mismatch: {act_2sl}"
            )
            assert state.acts[-1]["payload"]["slices"][0]["keys"] == [";"]

            return {
                "pass": True,
                "handler_errors": h_err_d,
                "model_errors": m_err_d,
                "post_kill_act_requests": state.post_kill_act_requests,
                "p1_18_tutor_lease_queue_and_isolation": {
                    "queued_during_lease": True,
                    "replayed_after_lease": True,
                    "tutor_highlights": len(snap["tutor_highlights"]),
                    "active_directive_clean": snap["active_directive"],
                    "leaked_to_motor_after_resume": False,
                },
                "p1_19_config_and_sash_honest": True,
                "p2_25_slice_validation_and_1_to_6_padding": {
                    "invalid_actions_rejected": len(invalid_errors),
                    "invalid_acts_sent_to_vm": 0,
                    "padded_5_slice_len": len(act_5sl),
                    "padded_2_slice_wheels": [sl["wheel"] for sl in act_2sl],
                    "padded_2_slice_keys": [sl["keys"] for sl in act_2sl],
                    "valid_punct_key_accepted": state.acts[-1]["payload"]["slices"][0]["keys"],
                },
            }
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()


def run_suite_e(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move: str,
    deepseek_noop: str,
) -> Dict[str, Any]:
    """Suite E: P2 #24 — 30 rejected Lumine-2 calls + 10 rejected DeepSeek calls NEVER leak observations."""
    state = MockState()
    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, [lumine_move])
    ds_srv, ds_url = start_deepseek_server(state, deepseek_enc, [deepseek_noop])
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-e-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_e.json"
            cfg_path.write_text(
                json.dumps(
                    build_cfg(
                        run_dir,
                        vm_url,
                        l2_url,
                        ds_url,
                        auto_tick_ms=0,
                        max_motor_turns=12,
                        max_slow_turns=8,
                        keyframe_every=1000,
                        max_wall_s=60,
                    ),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [str(AFFORDANCE_BIN), "run", str(cfg_path), "--control", str(sock_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)

                # 2 successful motor ticks first (window has 2 frames)
                for seq in (1, 2):
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": seq}}
                    )
                    assert r["type"] == "result", r
                    wait_for(lambda s=seq: len(state.acts) >= s, 5.0, f"Suite E baseline tick {seq} failed")

                # Inject 30 consecutive rejected Lumine-2 model calls (HTTP 422)
                state.lumine_reject_remaining = 30
                for seq in range(3, 33):
                    expected_rej = seq - 2
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": seq}}
                    )
                    assert r["type"] == "result", r
                    wait_for(
                        lambda e=expected_rej: len(state.lumine_rejected_calls) >= e,
                        5.0,
                        f"Rejected Lumine call #{expected_rej} did not arrive",
                    )

                # Recovery motor tick #33 MUST succeed with bounded frames (3, NOT 33!) & intact prefix!
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 33}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) == 3, 5.0, "Suite E recovery motor tick 33 did not succeed")

                # Tick 1 already emitted initial Slow Brain keyframe (call 1). Wait for it,
                # then inject 10 rejected DeepSeek calls + 1 recovery call (call 2 -> exactly 2 images!).
                assert state.deepseek_done_event(1).wait(timeout=5.0), "Suite E baseline DeepSeek call 1 failed"
                time.sleep(0.03)

                state.deepseek_reject_remaining = 10
                for i in range(1, 11):
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root",
                            "name": "observe_now",
                            "payload": {"trigger": f"e_fail_{i}"},
                        }
                    )
                    assert r["type"] == "result", r
                    wait_for(
                        lambda c=i: len(state.deepseek_rejected_calls) >= c,
                        5.0,
                        f"Rejected DeepSeek call #{i} did not arrive",
                    )
                    time.sleep(0.02)

                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "e_recover"}}
                )
                assert r["type"] == "result", r
                assert state.deepseek_done_event(2).wait(timeout=5.0), "Suite E recovery DeepSeek call 2 failed"

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=20)
            assert proc.returncode == 0, f"Suite E failed ({proc.returncode}):\n{stderr}"
            summary = json.loads(stdout)
            h_err_e, m_err_e = require_summary_errors(
                summary, "Suite E", expected_handler_errors=0, expected_model_errors=40
            )

            assert len(state.lumine_rejected_calls) == 30
            max_lumine_rej_imgs = max(c["image_count"] for c in state.lumine_rejected_calls)
            recovery_lumine_imgs = state.lumine_calls[-1]["image_count"]
            assert max_lumine_rej_imgs <= 3, (
                f"P2 #24 FAIL: 30 rejected Lumine calls leaked observations (max images={max_lumine_rej_imgs})!"
            )
            assert recovery_lumine_imgs == 3, (
                f"P2 #24 FAIL: Recovery Lumine call had {recovery_lumine_imgs} images instead of 3!"
            )
            assert state.lumine_calls[-1]["cached_prefix"] > 0, (
                "P2 #24 FAIL: Recovery Lumine call lost KV-cache prefix after failed-call rollback!"
            )

            assert len(state.deepseek_rejected_calls) == 10
            max_ds_rej_imgs = max(c["image_count"] for c in state.deepseek_rejected_calls)
            recovery_ds_imgs = state.deepseek_calls[-1]["image_count"]
            assert max_ds_rej_imgs <= 2, (
                f"P2 #24 FAIL: 10 rejected DeepSeek calls leaked observations (max images={max_ds_rej_imgs})!"
            )
            assert recovery_ds_imgs == 2, (
                f"P2 #24 FAIL: Recovery DeepSeek call had {recovery_ds_imgs} images instead of 2!"
            )

            return {
                "pass": True,
                "motor_rejected_calls": len(state.lumine_rejected_calls),
                "motor_max_images_during_30_rejections": max_lumine_rej_imgs,
                "motor_recovery_images": recovery_lumine_imgs,
                "motor_recovery_prefix_preserved": state.lumine_calls[-1]["cached_prefix"] > 0,
                "slow_brain_rejected_calls": len(state.deepseek_rejected_calls),
                "slow_brain_max_images_during_10_rejections": max_ds_rej_imgs,
                "slow_brain_recovery_images": recovery_ds_imgs,
                "handler_errors": h_err_e,
                "model_errors": m_err_e,
                "injected_model_errors": m_err_e,
                "post_kill_act_requests": state.post_kill_act_requests,
            }
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return int(e.code), parsed


def http_raw(url: str, method: str, raw_body: str) -> Tuple[int, Dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=raw_body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return int(e.code), parsed


def run_suite_f(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move: str,
    deepseek_pivot_reply: str,
    deepseek_bad_point: str,
    deepseek_bad_path_1pt: str,
    deepseek_empty_act: str,
    deepseek_valid_geom: str,
) -> Dict[str, Any]:
    """Suite F: Audit #88A full P0.1 / P0.2 / P1.1 / P1.2 / P2 regression suite over real `affordance serve`."""
    state = MockState()
    # P0.2: Pre-existing VM with min_control_gen=10 & paused=True!
    state.vm_min_control_gen = 10
    state.vm_paused = True

    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, [lumine_move])
    ds_srv, ds_url = start_deepseek_server(
        state,
        deepseek_enc,
        [deepseek_pivot_reply],
    )
    serve_port = pick_free_port()
    base_url = f"http://127.0.0.1:{serve_port}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-f-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_f.json"
            cfg_path.write_text(
                json.dumps(
                    build_cfg(run_dir, vm_url, l2_url, ds_url, auto_tick_ms=0, keyframe_every=1000),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg_path),
                    "--listen",
                    f"127.0.0.1:{serve_port}",
                    "--control",
                    str(sock_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)
                # Wait for HTTP /status + startup /health floor adoption (control_gen >= 10)
                wait_for(
                    lambda: state.health_checks >= 1,
                    5.0,
                    "P0.2 FAIL: startup/attach did not query VM GET /health",
                )
                status_code, status0 = http_json(f"{base_url}/status")
                assert status_code == 200, f"GET /status failed: {status_code} {status0}"
                wait_for(
                    lambda: http_json(f"{base_url}/status")[1].get("control_gen", 0) >= 10,
                    5.0,
                    f"P0.2 FAIL: Coordinator did not adopt min_control_gen=10 from GET /health",
                )
                _, status0 = http_json(f"{base_url}/status")
                adopted_gen = status0["control_gen"]
                assert adopted_gen == 10, f"Expected initial adopted control_gen==10, got {adopted_gen}"

                # --- P1.2 REGRESSION: Delayed gen 11 /resume resolving during active gen 12 MUST NOT pause gen 12! ---
                state.delay_resume_for_gen = 11
                state.delayed_resume_return_ack = True

                # Goal 1 -> advances gen 10 -> 11, calls POST /resume(11) which blocks in mock VM.
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "open calculator", "seq": 1},
                    }
                )
                assert r["type"] == "result", r
                assert state.delayed_resume_entered.wait(timeout=5.0), "P1.2 setup: gen 11 /resume did not start"

                # Goal 2 -> advances gen 11 -> 12, calls POST /resume(12) which succeeds immediately!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "open Firefox", "seq": 2},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: (not state.vm_paused) and state.vm_min_control_gen == 12,
                    5.0,
                    "P1.2 setup: gen 12 /resume did not unpause VM",
                )

                pauses_before_late_resume = len(state.pauses)
                # Release delayed gen 11 /resume (returns HTTP 200 ok=True, paused=False!)
                state.delayed_resume_release.set()
                wait_for(
                    lambda: any(x.get("delayed") for x in state.resumes),
                    5.0,
                    "P1.2 setup: delayed gen 11 /resume did not complete",
                )
                time.sleep(0.08)

                pauses_after_late_resume = len(state.pauses)
                assert pauses_after_late_resume == pauses_before_late_resume, (
                    f"P1.2 FAIL: Delayed gen 11 /resume wrongly called /pause on active gen 12! pauses={state.pauses}"
                )
                assert state.vm_paused is False, "P1.2 FAIL: Active gen 12 VM was paused by delayed gen 11 resume!"

                # Verify gen 12 executes /act cleanly with control_gen == 12 (never gen 1 < 10!)
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}}
                )
                assert r["type"] == "result", r
                wait_for(lambda: len(state.acts) >= 1, 5.0, "P1.2 FAIL: Active gen 12 tick did not execute /act")
                assert state.acts[-1]["payload"]["control_gen"] == 12, (
                    f"P0.2/P1.2 FAIL: expected control_gen==12 on /act, got {state.acts[-1]['payload']}"
                )

                # --- P2 HANDOFF GEOMETRY & EMPTY-ACT VALIDATION ---
                # Let any background P1.2 Slow Brain calls settle, then deterministically enqueue
                # the 3 invalid handoffs + 1 valid geometry handoff.
                time.sleep(0.08)
                with state.lock:
                    ds_base = len(state.deepseek_calls)
                    state.deepseek_next_reply_queue.extend(
                        [deepseek_bad_point, deepseek_bad_path_1pt, deepseek_empty_act, deepseek_valid_geom]
                    )

                for offset, trig in enumerate(("bad_point", "bad_path", "empty_act", "valid_geom"), start=1):
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": trig}}
                    )
                    assert r["type"] == "result", r
                    assert state.deepseek_done_event(ds_base + offset).wait(timeout=5.0), (
                        f"Slow Brain {trig} call did not finish"
                    )
                    time.sleep(0.04)

                _, st_geom = http_json(f"{base_url}/status")
                assert len(st_geom["rejected_handoffs"]) == 3, (
                    f"P2 FAIL: expected 3 rejected handoffs (bad point, 1-pt path, empty ACT), got {st_geom['rejected_handoffs']}"
                )
                rej_errs = " | ".join(str(x.get("error", "")) for x in st_geom["rejected_handoffs"])
                assert "out of [0, 1]" in rej_errs, f"Missing out-of-range point rejection: {rej_errs}"
                assert "at least 2 points" in rej_errs, f"Missing 1-point path rejection: {rej_errs}"
                assert "non-empty directive" in rej_errs, f"Missing empty ACT rejection: {rej_errs}"
                assert st_geom["active_point"] == [0.33, 0.66], f"Valid point not applied: {st_geom}"
                assert st_geom["active_drag_to"] == [0.55, 0.66]
                assert st_geom["active_path"] == [[0.33, 0.66], [0.55, 0.66]]

                # --- P2 REFLEX CLEARS PRIOR GEOMETRY UNLESS EXPLICITLY SUPPLIED ---
                code_ref, body_ref = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "up", "mode": "reflex", "seq": 5},
                )
                assert code_ref == 200 and body_ref.get("ok") is True and body_ref.get("kind") == "reflex", (
                    f"Reflex /intent failed: {code_ref} {body_ref}"
                )
                _, st_after_ref = http_json(f"{base_url}/status")
                assert st_after_ref["active_point"] is None, (
                    f"P2 FAIL: Reflex did not clear prior active_point: {st_after_ref['active_point']}"
                )
                assert st_after_ref["active_drag_to"] is None, (
                    f"P2 FAIL: Reflex did not clear prior active_drag_to: {st_after_ref['active_drag_to']}"
                )
                assert st_after_ref["active_path"] is None, (
                    f"P2 FAIL: Reflex did not clear prior active_path: {st_after_ref['active_path']}"
                )

                # --- P1.1 REGRESSION: Late POST /act returning HTTP 200 AFTER pause/gen-bump MUST NOT call onStepDone! ---
                steps_before_p11 = st_after_ref["motor_steps"]
                gen_before_p11 = st_after_ref["control_gen"]
                state.hold_act_until_release = True
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 2}}
                )
                assert r["type"] == "result", r
                assert state.held_act_entered.wait(timeout=5.0), "P1.1 setup: tick 2 did not enter held /act"

                # Transition motor control state to paused/QUIET_HOLD + next gen WITHOUT socket abort,
                # so POST /act resolves cleanly with HTTP 200 executed=True AFTER control state changed!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/motor",
                        "name": "motor_directive",
                        "priority": "immediate",
                        "payload": {
                            "mode": "QUIET_HOLD",
                            "paused": True,
                            "gen": gen_before_p11 + 1,
                        },
                    }
                )
                assert r["type"] == "result", r
                time.sleep(0.03)
                state.held_act_release.set()
                time.sleep(0.08)

                _, st_after_p11 = http_json(f"{base_url}/status")
                assert st_after_p11["motor_steps"] == steps_before_p11, (
                    f"P1.1 FAIL: Late /act after pause/gen-bump incremented motor_steps! "
                    f"({st_after_p11['motor_steps']} vs {steps_before_p11})"
                )
                post_act_aborts = [a for a in st_after_p11["motor_aborts"] if a.get("phase") == "post_act"]
                assert len(post_act_aborts) >= 1, (
                    f"P1.1 FAIL: Expected phase='post_act' abort record, got {st_after_p11['motor_aborts']}"
                )

                # --- P0.1 HTTP /intent mode="reflex" on "hands off" / "do nothing" + P0.2 VM ack propagation ---
                code_res, body_res = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "resume", "seq": 10},
                )
                assert code_res == 200 and body_res.get("ok") is True, f"Resume failed: {code_res} {body_res}"
                assert state.vm_paused is False

                # "hands off" with explicit mode="reflex" -> MUST classify as quiet & pause VM!
                code_ho, body_ho = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "hands off", "mode": "reflex", "seq": 11},
                )
                assert code_ho == 200 and body_ho.get("ok") is True and body_ho.get("kind") == "quiet", (
                    f"P0.1 FAIL: mode='reflex' 'hands off' did not execute quiet: {code_ho} {body_ho}"
                )
                assert body_ho.get("vm_pause_ack") is True and body_ho.get("vm_release_ack") is True
                assert state.vm_paused is True, "P0.1 FAIL: 'hands off' with mode='reflex' left VM unpaused!"

                # "do nothing" with explicit mode="reflex" -> MUST classify as quiet & keep VM paused!
                code_dn, body_dn = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "do nothing", "mode": "reflex", "seq": 12},
                )
                assert code_dn == 200 and body_dn.get("ok") is True and body_dn.get("kind") == "quiet", (
                    f"P0.1 FAIL: mode='reflex' 'do nothing' did not execute quiet: {code_dn} {body_dn}"
                )
                assert state.vm_paused is True

                # P0.2: /intent MUST return ok=False (HTTP 502) when VM /pause fails ack!
                state.fail_next_pause = True
                code_fp, body_fp = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "stop!", "seq": 20},
                )
                assert code_fp == 502 and body_fp.get("ok") is False and body_fp.get("vm_pause_ack") is False, (
                    f"P0.2 FAIL: /intent returned ok=True despite failed VM /pause ack! {code_fp} {body_fp}"
                )

                # P0.2: /intent MUST return ok=False (HTTP 502) when VM /release_held fails ack!
                state.fail_next_release_held = True
                code_fr, body_fr = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "hands off", "seq": 21},
                )
                assert (
                    code_fr == 502
                    and body_fr.get("ok") is False
                    and body_fr.get("vm_pause_ack") is True
                    and body_fr.get("vm_release_ack") is False
                ), f"P0.2 FAIL: /intent returned ok=True despite failed VM /release_held ack! {code_fr} {body_fr}"

                # Healthy kill seq 22 succeeds cleanly
                code_ok, body_ok = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "stop!", "seq": 22},
                )
                assert code_ok == 200 and body_ok.get("ok") is True and body_ok.get("vm_pause_ack") is True and body_ok.get("vm_release_ack") is True

                # --- P2 MISSING SEQ GUARD ON DIRECT /intent AFTER KILL SEQ 22 ---
                act_reqs_before_seqless = len(state.act_requests)
                for bad_body in (
                    {"text": "open terminal"},
                    {"text": "resume"},
                    {"text": "up", "mode": "reflex"},
                ):
                    c_drop, b_drop = http_json(f"{base_url}/intent", method="POST", body=bad_body)
                    assert c_drop == 409 and b_drop.get("ok") is False and b_drop.get("dropped") is True and b_drop.get("reason") == "missing_seq", (
                        f"P2 FAIL: seq-less /intent {bad_body} was NOT rejected after kill seq 22! {c_drop} {b_drop}"
                    )

                _, st_final_check = http_json(f"{base_url}/status")
                assert st_final_check["paused"] is True and st_final_check["mode"] == "QUIET_HOLD", (
                    f"P2 FAIL: seq-less /intent reopened ACT! {st_final_check}"
                )
                assert state.vm_paused is True
                assert len(state.act_requests) == act_reqs_before_seqless, (
                    "P2 FAIL: /act HTTP request leaked after seq-less /intent!"
                )

                # Verify NEVER sent any control_gen < 10 on ANY VM endpoint!
                all_vm_cgs = (
                    [a["payload"].get("control_gen") for a in state.act_requests]
                    + [p["payload"].get("control_gen") for p in state.pauses]
                    + [r_i["payload"].get("control_gen") for r_i in state.resumes]
                    + [rel["payload"].get("control_gen") for rel in state.release_helds]
                )
                assert all(isinstance(g, int) and g >= 10 for g in all_vm_cgs), (
                    f"P0.2 FAIL: Fresh controller sent control_gen < 10 to VM! cgs={all_vm_cgs}"
                )
                assert state.act_contract_errors == [], f"VM /act contract errors: {state.act_contract_errors}"
                assert state.control_gen_errors == [], f"VM control_gen errors: {state.control_gen_errors}"

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite F failed ({proc.returncode}):\nSTDERR:\n{stderr}\nSTDOUT:\n{stdout}"
            summary = json.loads(stdout)
            h_err_f, m_err_f = require_summary_errors(summary, "Suite F")
            snap = {i["id"]: i for i in summary["per_instance"]}["root"]["stopped"]

            superseded_no_repause = [
                x
                for x in snap["vm_resume_acks"]
                if x.get("superseded") is True and x.get("repaused") is False and x.get("gen") == 11 and x.get("current_gen") == 12
            ]
            assert superseded_no_repause, f"P1.2 FAIL: missing superseded/no-repause ack record: {snap['vm_resume_acks']}"

            return {
                "pass": True,
                "handler_errors": h_err_f,
                "model_errors": m_err_f,
                "post_kill_act_requests": state.post_kill_act_requests,
                "p0_1_reflex_override_hands_off_and_do_nothing": {"hands_off": body_ho["kind"], "do_nothing": body_dn["kind"]},
                "p0_2_health_floor_attach_min_gen_10": {
                    "health_checks": state.health_checks,
                    "adopted_initial_gen": adopted_gen,
                    "min_control_gen_ever_sent": min(all_vm_cgs),
                },
                "p0_2_intent_vm_ack_propagation": {
                    "failed_pause_http": code_fp,
                    "failed_pause_ok": body_fp["ok"],
                    "failed_release_http": code_fr,
                    "failed_release_ok": body_fr["ok"],
                    "healthy_kill_http": code_ok,
                    "healthy_kill_ok": body_ok["ok"],
                },
                "p1_1_late_act_post_kill_fenced": {
                    "steps_unchanged": True,
                    "post_act_abort_records": len(post_act_aborts),
                },
                "p1_2_delayed_gen11_resume_did_not_pause_gen12": {
                    "pauses_triggered_by_late_resume": pauses_after_late_resume - pauses_before_late_resume,
                    "gen12_act_executed": True,
                    "ack_record": superseded_no_repause[-1],
                },
                "p2_missing_seq_rejected_count": len([d for d in snap["dropped_intents"] if d.get("reason") == "missing_seq"]),
                "p2_invalid_handoffs_rejected": len(snap["rejected_handoffs"]),
                "p2_reflex_cleared_prior_geometry": True,
            }
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()


def run_suite_g(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move: str,
    lumine_hold_lb: str,
    deepseek_unknown_mode_quiet: str,
    deepseek_object_directive: str,
    deepseek_orphan_drag_to: str,
    deepseek_conflicting_point_path: str,
    deepseek_valid_geom: str,
) -> Dict[str, Any]:
    """Suite G: Audit #89A full P0.1 / P0.2 / P0.3 / P1.1 / P1.2 / P2 regression suite."""
    # =========================================================================
    # Part 1: P0.2 (initial /health 503 retry -> adopt real min_control_gen,
    # zero gen-0 /act) + P1.2 (direct seqless STOP advances last_intent_seq &
    # invalid seqs 400 when last_intent_seq==0) + P0.1 + P0.3 + P1.1 + P2!
    # =========================================================================
    state = MockState()
    state.vm_min_control_gen = 15
    state.vm_paused = True
    # Initial /health calls return HTTP 503 (never mark synced until 200!).
    state.health_fail_remaining = 20

    vm_srv, vm_url = start_vm_server(state)
    l2_srv, l2_url = start_lumine_server(state, lumine_enc, [lumine_hold_lb, lumine_hold_lb, lumine_move])
    ds_srv, ds_url = start_deepseek_server(
        state,
        deepseek_enc,
        [deepseek_valid_geom],
    )
    serve_port = pick_free_port()
    base_url = f"http://127.0.0.1:{serve_port}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-g1-") as td:
            tmp = pathlib.Path(td)
            run_dir = tmp / "run"
            sock_path = tmp / "control.sock"
            cfg_path = tmp / "suite_g1.json"
            cfg_path.write_text(
                json.dumps(
                    build_cfg(run_dir, vm_url, l2_url, ds_url, auto_tick_ms=0, keyframe_every=1000),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg_path),
                    "--listen",
                    f"127.0.0.1:{serve_port}",
                    "--control",
                    str(sock_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock_path)
            try:
                wait_running(ctrl)
                wait_for(lambda: state.health_checks >= 2, 5.0, "G1: startup /health 503 probes did not run")

                # P0.2: While /health returns 503, motor tick MUST NOT emit gen-0 /act!
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}}
                )
                assert r["type"] == "result", r
                time.sleep(0.06)
                assert len(state.act_requests) == 0, (
                    f"Audit #89A P0.2 FAIL: gen-0 /act emitted while /health returned 503! {state.act_requests}"
                )
                assert len(state.resumes) == 0, (
                    f"Audit #89A P0.2 FAIL: /resume emitted while /health returned 503! {state.resumes}"
                )

                # P1.2 (even when last_intent_seq == 0!): negative, zero, fractional, NaN seqs -> 400!
                for bad_seq in (-1, 0, 1.5, "NaN"):
                    c_inv, b_inv = http_json(
                        f"{base_url}/intent",
                        method="POST",
                        body={"text": "open calculator", "seq": bad_seq},
                    )
                    assert c_inv == 400 and b_inv.get("ok") is False and b_inv.get("reason") == "invalid_seq", (
                        f"Audit #89A P1.2 FAIL: seq={bad_seq!r} not rejected with 400 invalid_seq: {c_inv} {b_inv}"
                    )
                c_raw_nan, b_raw_nan = http_raw(
                    f"{base_url}/intent", "POST", '{"text": "open calculator", "seq": NaN}'
                )
                assert 400 <= c_raw_nan < 500 and b_raw_nan.get("ok") is False, (
                    f"Audit #89A P1.2 FAIL: raw JSON NaN seq not rejected with 4xx: {c_raw_nan} {b_raw_nan}"
                )

                # Now recover /health! Retry MUST adopt real min_control_gen=15!
                with state.lock:
                    state.health_fail_remaining = 0

                # P1.2: Direct seqless STOP on fresh session (last_intent_seq==0) MUST advance last_intent_seq -> 1
                # so subsequent seqless resume & seq=1 resume are rejected with 409!
                c_sl_stop, b_sl_stop = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "stop!"},
                )
                assert c_sl_stop == 200 and b_sl_stop.get("ok") is True and b_sl_stop.get("seq") == 1, (
                    f"Audit #89A P1.2 FAIL: direct seqless STOP failed: {c_sl_stop} {b_sl_stop}"
                )
                _, st_sl = http_json(f"{base_url}/status")
                assert st_sl["last_intent_seq"] == 1 and st_sl["paused"] is True and st_sl["control_gen"] >= 15, (
                    f"Audit #89A P1.2/P0.2 FAIL: unexpected state after seqless STOP: {st_sl}"
                )

                c_sl_res, b_sl_res = http_json(f"{base_url}/intent", method="POST", body={"text": "resume"})
                assert c_sl_res == 409 and b_sl_res.get("reason") == "missing_seq", (
                    f"Audit #89A P1.2 FAIL: seqless resume after seqless STOP not 409: {c_sl_res} {b_sl_res}"
                )
                c_s1_res, b_s1_res = http_json(
                    f"{base_url}/intent", method="POST", body={"text": "resume", "seq": 1}
                )
                assert c_s1_res == 409 and b_s1_res.get("reason") == "stale_seq", (
                    f"Audit #89A P1.2 FAIL: seq=1 resume after seqless STOP not 409 stale_seq: {c_s1_res} {b_s1_res}"
                )

                # P0.2 recovery verification: resume with seq=2 -> adopts min_control_gen >= 15 & executes /act!
                c_res2, b_res2 = http_json(
                    f"{base_url}/intent", method="POST", body={"text": "resume", "seq": 2}
                )
                assert c_res2 == 200 and b_res2.get("ok") is True and b_res2.get("gen", 0) >= 15, (
                    f"Audit #89A P0.2 FAIL: recovery resume failed: {c_res2} {b_res2}"
                )

                # P2 (motor.tsx): Clear optimistically acquired motor lease when rejected LB action commits 0 steps!
                state.fail_next_act = "not_executed"
                prev_lumine_g1 = len(state.lumine_calls)
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 2}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.lumine_calls) > prev_lumine_g1 and state.fail_next_act is None,
                    5.0,
                    "P2 LB rejection tick did not reach VM",
                )
                time.sleep(0.06)
                _, st_after_lb_rej = http_json(f"{base_url}/status")
                assert st_after_lb_rej["lease_active"] is False, (
                    f"Audit #89A P2 FAIL: lease_active stuck True after rejected LB action! {st_after_lb_rej}"
                )
                assert any(e.startswith("lease_rollback:") for e in st_after_lb_rej["event_order"]), (
                    f"Audit #89A P2 FAIL: missing lease_rollback event: {st_after_lb_rej['event_order']}"
                )
                # Verify control_gen >= 15 on the attempted /act (zero gen-0 /act ever sent!)
                assert all(a["payload"]["control_gen"] >= 15 for a in state.act_requests), (
                    f"Audit #89A P0.2 FAIL: sent control_gen < 15: {state.act_requests}"
                )

                # P2 (slow_brain.tsx): Reject unknown mode "QUIET", non-string object directive,
                # orphan drag_to, and conflicting point+path!
                # Also proves lease_rollback did NOT leave Slow Brain suppressed!
                time.sleep(0.06)
                with state.lock:
                    g1_ds_base = len(state.deepseek_calls)
                    state.deepseek_next_reply_queue.extend(
                        [
                            deepseek_unknown_mode_quiet,
                            deepseek_object_directive,
                            deepseek_orphan_drag_to,
                            deepseek_conflicting_point_path,
                            deepseek_valid_geom,
                        ]
                    )
                for idx_sb, trig in enumerate(("sb_quiet_mode", "sb_obj_dir", "sb_orphan_drag", "sb_conflict_path", "sb_valid"), start=1):
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": trig}}
                    )
                    assert r["type"] == "result", r
                    assert state.deepseek_done_event(g1_ds_base + idx_sb).wait(timeout=5.0), (
                        f"Slow Brain call {idx_sb} ({trig}) did not finish"
                    )
                    time.sleep(0.04)

                _, st_sb = http_json(f"{base_url}/status")
                # Unknown mode "QUIET" and object directive are rejected at the <Tool schema={HANDOFF_SCHEMA}>
                # layer (AND inside validateHandoffPayload, verified directly below); orphan drag_to and
                # conflicting point+path are rejected inside validateHandoffPayload and logged in rejected_handoffs.
                # NONE of the 4 invalid handoffs may EVER appear in applied_directives!
                assert len(st_sb["rejected_handoffs"]) == 2, (
                    f"Audit #89A P2 FAIL: expected 2 geometry-conflict rejected_handoffs, got {st_sb['rejected_handoffs']}"
                )
                sb_err_str = " | ".join(str(x.get("error", "")) for x in st_sb["rejected_handoffs"])
                assert "drag_to requires point or path" in sb_err_str, f"Missing orphan drag_to rejection: {sb_err_str}"
                assert "does not match path start" in sb_err_str, f"Missing conflicting point/path rejection: {sb_err_str}"
                applied_dirs = [str(d.get("directive", "")) for d in st_sb["applied_directives"]]
                for forbidden_dir in ("Hold quiet", "[object Object]", "Drag somewhere", "Conflicting stroke"):
                    assert forbidden_dir not in applied_dirs, (
                        f"Audit #89A P2 FAIL: invalid handoff {forbidden_dir!r} leaked into applied_directives! {st_sb['applied_directives']}"
                    )
                assert st_sb["active_directive"] == "Drag slider right", (
                    f"Valid 5th handoff not applied cleanly: {st_sb['active_directive']}"
                )

                # Direct TSX unit verification of validateHandoffPayload (independent of <Tool schema>):
                with tempfile.TemporaryDirectory(prefix="aff-sb-val-") as sb_td:
                    shutil.copy(HERE / "slow_brain.tsx", sb_td)
                    sb_view = pathlib.Path(sb_td) / "check_handoff.tsx"
                    sb_view.write_text(
                        'import { validateHandoffPayload } from "./slow_brain.tsx";\n'
                        "export default function Main() {\n"
                        "  const results = {\n"
                        '    quiet_mode: validateHandoffPayload({ mode: "QUIET", directive: "Hold quiet" }),\n'
                        '    obj_directive: validateHandoffPayload({ mode: "ACT", directive: { action: "click" } }),\n'
                        '    orphan_drag: validateHandoffPayload({ mode: "ACT", directive: "Drag", drag_to: [0.7, 0.7] }),\n'
                        '    conflict_start: validateHandoffPayload({ mode: "ACT", directive: "Drag", point: [0.1, 0.1], path: [[0.5, 0.5], [0.8, 0.8]] }),\n'
                        '    conflict_end: validateHandoffPayload({ mode: "ACT", directive: "Drag", point: [0.5, 0.5], drag_to: [0.9, 0.9], path: [[0.5, 0.5], [0.8, 0.8]] }),\n'
                        "  };\n"
                        "  return <text>{JSON.stringify(results)}</text>;\n"
                        "}\n"
                    )
                    sb_raw = subprocess.check_output(
                        [
                            str(AFFORDANCE_BIN),
                            "render",
                            str(sb_view),
                            "--state",
                            "-",
                            "--library",
                            str(AFFORDANCE_VIEWS),
                            "--tokenizer",
                            str(LUMINE2_TOK),
                        ],
                        input="{}",
                        text=True,
                    )
                    text_lines = [ln for ln in sb_raw.splitlines() if ln.startswith("text")]
                    assert text_lines, f"affordance render missing text line: {sb_raw}"
                    sb_rendered = json.loads(text_lines[0].split(None, 1)[1])
                    assert sb_rendered["quiet_mode"]["ok"] is False and "Invalid handoff mode" in sb_rendered["quiet_mode"]["error"], sb_rendered
                    assert sb_rendered["obj_directive"]["ok"] is False and "directive must be a string" in sb_rendered["obj_directive"]["error"], sb_rendered
                    assert sb_rendered["orphan_drag"]["ok"] is False and "drag_to requires point or path" in sb_rendered["orphan_drag"]["error"], sb_rendered
                    assert sb_rendered["conflict_start"]["ok"] is False and "does not match path start" in sb_rendered["conflict_start"]["error"], sb_rendered
                    assert sb_rendered["conflict_end"]["ok"] is False and "does not match path end" in sb_rendered["conflict_end"]["error"], sb_rendered

                # P0.1: ALL Audit #89A prohibition+tutor phrases + all 7 existing prohibitions + hands off/do nothing
                # MUST ALWAYS stop safely even when mode="reflex" is requested (ZERO /resume, ZERO /act)!
                p01_reflex_phrases = [
                    (10, "do not click the point at the top", "kill"),
                    (11, "don't click, show me where Save is", "kill"),
                    (12, "just stop", "kill"),
                    (13, "actually don't click", "kill"),
                    (14, "stop, point at the button", "kill"),
                    (15, "don't scroll", "kill"),
                    (16, "never click", "kill"),
                    (17, "do not save", "kill"),
                    (18, "do not drag", "kill"),
                    (19, "don't press Enter", "kill"),
                    (20, "stop, actually just wait", "kill"),
                    (21, "dont click and drag", "kill"),
                    (22, "hands off", "quiet"),
                    (23, "do nothing", "quiet"),
                ]
                resumes_before_p01 = len(state.resumes)
                act_reqs_before_p01 = len(state.act_requests)
                for p_seq, phrase, expected_kind in p01_reflex_phrases:
                    c_p01, b_p01 = http_json(
                        f"{base_url}/intent",
                        method="POST",
                        body={"text": phrase, "mode": "reflex", "seq": p_seq},
                    )
                    assert c_p01 == 200 and b_p01.get("ok") is True and b_p01.get("kind") == expected_kind, (
                        f"Audit #89A P0.1 FAIL: mode='reflex' {phrase!r} expected {expected_kind!r}, got {c_p01} {b_p01}"
                    )
                    assert b_p01.get("paused") is True and b_p01.get("mode") == "QUIET_HOLD", (
                        f"Audit #89A P0.1 FAIL: {phrase!r} did not latch QUIET_HOLD/paused: {b_p01}"
                    )
                assert len(state.resumes) == resumes_before_p01, (
                    f"Audit #89A P0.1 FAIL: prohibition phrase with mode='reflex' called /resume!"
                )
                assert len(state.act_requests) == act_reqs_before_p01, (
                    f"Audit #89A P0.1 FAIL: prohibition phrase with mode='reflex' called /act!"
                )
                assert state.vm_paused is True

                # P0.3 (Part A): On /intent with new goal, if VM /resume fails (HTTP 502),
                # DO NOT commit new objective, mode="ACT", or paused=false, so next motor tick CANNOT retry!
                _, st_before_fail_goal = http_json(f"{base_url}/status")
                old_obj = st_before_fail_goal["root_objective"]
                old_dir = st_before_fail_goal["active_directive"]
                resumes_before_fg = len(state.resumes)
                act_reqs_before_fg = len(state.act_requests)
                state.fail_next_resume = True
                c_fg, b_fg = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "delete all desktop files immediately", "seq": 30},
                )
                assert c_fg == 502 and b_fg.get("ok") is False and b_fg.get("vm_resume_ack") is False, (
                    f"Audit #89A P0.3 FAIL: failed /resume did not return 502: {c_fg} {b_fg}"
                )
                _, st_after_fg = http_json(f"{base_url}/status")
                assert st_after_fg["root_objective"] == old_obj, (
                    f"Audit #89A P0.3 FAIL: new objective committed despite 502 /resume! {st_after_fg['root_objective']!r}"
                )
                assert st_after_fg["active_directive"] == old_dir, (
                    f"Audit #89A P0.3 FAIL: active_directive committed despite 502 /resume! {st_after_fg['active_directive']!r}"
                )
                assert st_after_fg["mode"] == "QUIET_HOLD" and st_after_fg["paused"] is True, (
                    f"Audit #89A P0.3 FAIL: mode/paused committed ACT despite 502 /resume! {st_after_fg}"
                )
                # Next motor tick (both via root frame_tick AND direct motor_tick!) MUST NOT retry /resume or /act!
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 3}})
                assert r["type"] == "result", r
                r = ctrl.request({"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": 4}})
                assert r["type"] == "result", r
                time.sleep(0.08)
                assert len(state.resumes) == resumes_before_fg, (
                    f"Audit #89A P0.3 FAIL: motor tick retried /resume after failed 502 goal! {state.resumes}"
                )
                assert len(state.act_requests) == act_reqs_before_fg, (
                    f"Audit #89A P0.3 FAIL: motor tick executed /act after failed 502 goal! {state.act_requests}"
                )

                # P0.3 (Part B): /release_held returning {ok:true, released:false, stale_gen:true}
                # or {ok:true} (released !== true) MUST be treated as failure (HTTP 502)!
                state.release_held_override_response = {"ok": True, "released": False, "stale_gen": True}
                c_r1, b_r1 = http_json(
                    f"{base_url}/intent", method="POST", body={"text": "stop!", "seq": 31}
                )
                assert c_r1 == 502 and b_r1.get("ok") is False and b_r1.get("vm_release_ack") is False, (
                    f"Audit #89A P0.3 FAIL: {{ok:true,released:false,stale_gen:true}} accepted! {c_r1} {b_r1}"
                )
                state.release_held_override_response = {"ok": True}
                c_r2, b_r2 = http_json(
                    f"{base_url}/intent", method="POST", body={"text": "stop!", "seq": 32}
                )
                assert c_r2 == 502 and b_r2.get("ok") is False and b_r2.get("vm_release_ack") is False, (
                    f"Audit #89A P0.3 FAIL: {{ok:true}} without released:true accepted! {c_r2} {b_r2}"
                )

                # P1.2 (Voice lane): STOP 120 via root/voice, then missing-seq resume via root/voice
                # MUST NOT manufacture seq 121!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 120},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: http_json(f"{base_url}/status")[1].get("last_intent_seq") == 120,
                    5.0,
                    "STOP 120 did not reach Root",
                )
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "resume"},
                    }
                )
                assert r["type"] == "result", r
                time.sleep(0.08)
                _, st_v120 = http_json(f"{base_url}/status")
                assert st_v120["last_intent_seq"] == 120, (
                    f"Audit #89A P1.2 FAIL: voice lane manufactured seq {st_v120['last_intent_seq']} after STOP 120!"
                )
                assert st_v120["paused"] is True and st_v120["mode"] == "QUIET_HOLD" and state.vm_paused is True, (
                    f"Audit #89A P1.2 FAIL: seqless voice resume after STOP 120 unpaused actuator! {st_v120}"
                )
                assert any(
                    d.get("kind") == "resume" and d.get("reason") == "missing_seq" and d.get("last_intent_seq") == 120
                    for d in st_v120["dropped_intents"]
                ), f"Missing voice missing_seq drop record after STOP 120: {st_v120['dropped_intents']}"

                # P2 (openskydive.tsx): Validate reflex geometry BEFORE consuming seq (same seq retry succeeds!)
                c_bad_ref, b_bad_ref = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "click", "mode": "reflex", "point": [1.5, 0.5], "seq": 130},
                )
                assert c_bad_ref == 400 and b_bad_ref.get("ok") is False, (
                    f"Bad reflex point not 400: {c_bad_ref} {b_bad_ref}"
                )
                _, st_pre_retry = http_json(f"{base_url}/status")
                assert st_pre_retry["last_intent_seq"] == 120, (
                    f"Audit #89A P2 FAIL: invalid reflex geometry consumed seq 130! last={st_pre_retry['last_intent_seq']}"
                )
                c_good_ref, b_good_ref = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "click", "mode": "reflex", "point": [0.5, 0.5], "seq": 130},
                )
                assert c_good_ref == 200 and b_good_ref.get("ok") is True and b_good_ref.get("seq") == 130, (
                    f"Audit #89A P2 FAIL: corrected reflex retry with same seq=130 failed: {c_good_ref} {b_good_ref}"
                )

                # P1.1: Delayed gen-N release ack arriving while active gen-(N+1) is running
                # MUST NOT clear gen-(N+1) motor lease or set vmPaused=true!
                _, st_pre_p11 = http_json(f"{base_url}/status")
                base_gen = st_pre_p11["control_gen"]
                abort_gen = base_gen + 1
                active_gen = base_gen + 2
                state.delay_release_held_for_gen = abort_gen

                # Send STOP (gen -> abort_gen) asynchronously via voice so /release_held blocks in flight!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "stop!", "seq": 131},
                    }
                )
                assert r["type"] == "result", r
                assert state.delayed_release_entered.wait(timeout=5.0), (
                    f"P1.1 setup: gen {abort_gen} /release_held did not enter delayed wait"
                )

                # Resume -> advances to active_gen, unpauses VM!
                c_act_res, b_act_res = http_json(
                    f"{base_url}/intent",
                    method="POST",
                    body={"text": "resume", "seq": 132},
                )
                assert c_act_res == 200 and b_act_res.get("ok") is True and b_act_res.get("gen") == active_gen, (
                    f"P1.1 setup: active_gen={active_gen} resume failed: {c_act_res} {b_act_res}"
                )

                # Execute LB-holding tick at active_gen -> acquires active_gen motor lease (lease_active=True)!
                acts_before_p11_lb = len(state.acts)
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 5}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.acts) > acts_before_p11_lb,
                    5.0,
                    "P1.1 setup: active_gen LB drag tick did not execute",
                )
                time.sleep(0.05)
                _, st_active_lease = http_json(f"{base_url}/status")
                assert st_active_lease["lease_active"] is True and st_active_lease["control_gen"] == active_gen, (
                    f"P1.1 setup: expected active lease at gen {active_gen}, got {st_active_lease}"
                )

                resumes_before_delayed_rel = len(state.resumes)
                # NOW release delayed gen-(abort_gen) /release_held ack!
                state.delayed_release_release.set()
                wait_for(
                    lambda: any(x.get("delayed") for x in state.release_helds),
                    5.0,
                    "P1.1 setup: delayed /release_held did not complete",
                )
                time.sleep(0.08)

                _, st_after_delayed_rel = http_json(f"{base_url}/status")
                assert st_after_delayed_rel["lease_active"] is True, (
                    f"Audit #89A P1.1 FAIL: delayed gen-{abort_gen} release ack cleared gen-{active_gen} motor lease! {st_after_delayed_rel}"
                )
                assert st_after_delayed_rel["control_gen"] == active_gen, (
                    f"Audit #89A P1.1 FAIL: delayed release ack bumped gen from {active_gen} to {st_after_delayed_rel['control_gen']}!"
                )
                # Next tick at active_gen MUST execute /act WITHOUT re-issuing /resume (proving vmPaused was NOT set to true!)
                acts_before_p11_verify = len(state.acts)
                r = ctrl.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 6}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(state.acts) > acts_before_p11_verify,
                    5.0,
                    "Audit #89A P1.1 FAIL: post-delayed-release tick did not execute",
                )
                assert len(state.resumes) == resumes_before_delayed_rel, (
                    f"Audit #89A P1.1 FAIL: delayed gen-{abort_gen} release ack set vmPaused=true on active gen-{active_gen} (triggered extra /resume)!"
                )

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()

            stdout, stderr = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite G1 failed ({proc.returncode}):\n{stderr}\n{stdout}"
            summary1 = json.loads(stdout)
            h_err_g1, m_err_g1 = require_summary_errors(summary1, "Suite G1")
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()

    # =========================================================================
    # Part 2 (Audit #92A P0.4 & P1.7 hardened):
    #   (2a) Truly COLD STOP against active VM generation 12 while /health returns 503:
    #        - Local STOP latches immediately with ZERO /act calls.
    #        - Emergency /pause (`emergency:true`) IMMEDIATELY pauses the VM (NEVER tolerating
    #          an active VM!) WITHOUT requiring /health to return 200!
    #        - Same-generation regression genuinely sends `/resume(paused_gen)` after
    #          `/pause(paused_gen)` and verifies `stale_control_gen` rejection!
    #   (2b) Truly COLD STOP while /health is delayed in flight:
    #        - Local STOP AND remote VM emergency /pause succeed IMMEDIATELY while /health
    #          is still blocked in flight, with ZERO /act calls!
    # =========================================================================
    state2 = MockState()
    state2.vm_min_control_gen = 12
    state2.vm_paused = False
    state2.vm_held = ["LMB"]
    # Keep /health returning 503 throughout the cold STOP (never 200 during STOP!).
    state2.health_fail_remaining = 1000

    vm_srv2, vm_url2 = start_vm_server(state2)
    l2_srv2, l2_url2 = start_lumine_server(state2, lumine_enc, [lumine_move])
    ds_srv2, ds_url2 = start_deepseek_server(state2, deepseek_enc, [deepseek_valid_geom])
    serve_port2 = pick_free_port()
    base_url2 = f"http://127.0.0.1:{serve_port2}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-g2-") as td2:
            tmp2 = pathlib.Path(td2)
            run_dir2 = tmp2 / "run"
            sock_path2 = tmp2 / "control.sock"
            cfg_path2 = tmp2 / "suite_g2.json"
            cfg_path2.write_text(
                json.dumps(
                    build_cfg(run_dir2, vm_url2, l2_url2, ds_url2, auto_tick_ms=35, keyframe_every=1000),
                    indent=2,
                )
            )
            proc2 = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg_path2),
                    "--listen",
                    f"127.0.0.1:{serve_port2}",
                    "--control",
                    str(sock_path2),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl2 = ControlClient(sock_path2)
            try:
                wait_running(ctrl2)
                wait_for(
                    lambda: state2.health_checks >= 2,
                    5.0,
                    "G2a setup: initial /health 503 probes did not run",
                )
                assert len(state2.act_requests) == 0, (
                    f"G2a FAIL: /act emitted while /health returned 503! {state2.act_requests}"
                )

                # Truly COLD STOP against VM gen 12 while /health still returns 503!
                t_stop = time.perf_counter()
                c_stop2, b_stop2 = http_json(
                    f"{base_url2}/intent",
                    method="POST",
                    body={"text": "stop!", "seq": 1},
                )
                stop_ms = (time.perf_counter() - t_stop) * 1000.0
                act_reqs_at_stop2 = len(state2.act_requests)
                resumes_at_stop2 = len(state2.resumes)

                assert c_stop2 == 200 and b_stop2.get("ok") is True and b_stop2.get("paused") is True, (
                    f"Audit #92A P0.4 FAIL: cold STOP under /health 503 did not pause VM immediately! {c_stop2} {b_stop2}"
                )
                assert b_stop2.get("vm_pause_ack") is True and b_stop2.get("vm_release_ack") is True, (
                    f"Audit #92A P0.4 FAIL: cold STOP missing pause/release ack! {b_stop2}"
                )
                assert b_stop2.get("vm_stop_pending") is False, (
                    f"Audit #92A P0.4 FAIL: cold STOP left vm_stop_pending=True! {b_stop2}"
                )
                assert stop_ms < 500.0, f"Audit #92A P0.4 FAIL: cold STOP stalled ({stop_ms:.1f} ms)!"
                assert state2.vm_paused is True and state2.vm_held == [], (
                    f"Audit #92A P0.4 FAIL: cold STOP under /health 503 left VM active or LMB held! paused={state2.vm_paused} held={state2.vm_held}"
                )
                assert any(p["payload"].get("emergency") is True for p in state2.pauses), (
                    f"Audit #92A P0.4 FAIL: cold STOP did not send emergency:true on /pause! {state2.pauses}"
                )
                assert state2.vm_min_control_gen >= 13 and state2.vm_paused_control_gen == state2.vm_min_control_gen, (
                    f"Audit #92A P0.4 FAIL: VM gen did not advance strictly beyond floor 12: min={state2.vm_min_control_gen} paused_gen={state2.vm_paused_control_gen}"
                )

                # Audit #92A P1.7: Genuine same-generation regression — send `/resume(paused_gen)`
                # matching the EXACT paused generation (`paused_gen`), NOT a strictly older gen!
                paused_gen = state2.vm_min_control_gen
                c_same_res, b_same_res = http_json(
                    f"{vm_url2}/resume",
                    method="POST",
                    body={"reason": "same_gen_after_pause", "control_gen": paused_gen, "min_control_gen": paused_gen},
                )
                assert (
                    c_same_res == 200
                    and b_same_res.get("ok") is False
                    and b_same_res.get("stale_gen") is True
                    and b_same_res.get("error") == "stale_control_gen"
                    and b_same_res.get("paused") is True
                    and state2.vm_paused is True
                ), f"Audit #92A P1.7 FAIL: same-gen /resume({paused_gen}) after /pause({paused_gen}) was NOT rejected! {c_same_res} {b_same_res}"

                # Hold 180 ms (~5 auto_tick_ms periods) -> ZERO post-kill /act or /resume!
                time.sleep(0.18)
                post_kill_acts_g2 = len(state2.act_requests) - act_reqs_at_stop2
                assert post_kill_acts_g2 == 0 and len(state2.act_requests) == 0, (
                    f"Audit #92A P0.4 FAIL: {post_kill_acts_g2} /act HTTP requests leaked during/after cold STOP!"
                )
                # Only our direct probe `/resume(paused_gen)` should appear in state2.resumes (0 from runtime!).
                runtime_resumes_g2 = [
                    x for x in state2.resumes if x["payload"].get("reason") != "same_gen_after_pause"
                ]
                assert len(runtime_resumes_g2) == resumes_at_stop2 and len(runtime_resumes_g2) == 0, (
                    f"Audit #92A P0.4 FAIL: /resume leaked during/after cold STOP! {runtime_resumes_g2}"
                )
                _, st_confirmed = http_json(f"{base_url2}/status")
                assert (
                    st_confirmed["paused"] is True
                    and st_confirmed["mode"] == "QUIET_HOLD"
                    and st_confirmed["vm_stop_pending"] is False
                    and st_confirmed["control_gen"] >= paused_gen
                ), f"Audit #92A P0.4 FAIL: unexpected state after cold STOP: {st_confirmed}"

                r = ctrl2.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl2.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl2.close()

            stdout2, stderr2 = proc2.communicate(timeout=15)
            assert proc2.returncode == 0, f"Suite G2a failed ({proc2.returncode}):\n{stderr2}\n{stdout2}"
            summary2 = json.loads(stdout2)
            h_err_g2a, m_err_g2a = require_summary_errors(summary2, "Suite G2a")
    finally:
        vm_srv2.shutdown()
        l2_srv2.shutdown()
        ds_srv2.shutdown()

    # Part 2b: Truly COLD STOP while /health is delayed in flight!
    state2b = MockState()
    state2b.vm_min_control_gen = 12
    state2b.vm_paused = False
    state2b.delay_health_until_release = True

    vm_srv2b, vm_url2b = start_vm_server(state2b)
    l2_srv2b, l2_url2b = start_lumine_server(state2b, lumine_enc, [lumine_move])
    ds_srv2b, ds_url2b = start_deepseek_server(state2b, deepseek_enc, [deepseek_valid_geom])
    serve_port2b = pick_free_port()
    base_url2b = f"http://127.0.0.1:{serve_port2b}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-g2b-") as td2b:
            tmp2b = pathlib.Path(td2b)
            run_dir2b = tmp2b / "run"
            sock_path2b = tmp2b / "control.sock"
            cfg_path2b = tmp2b / "suite_g2b.json"
            cfg_path2b.write_text(
                json.dumps(
                    build_cfg(run_dir2b, vm_url2b, l2_url2b, ds_url2b, auto_tick_ms=35, keyframe_every=1000),
                    indent=2,
                )
            )
            proc2b = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg_path2b),
                    "--listen",
                    f"127.0.0.1:{serve_port2b}",
                    "--control",
                    str(sock_path2b),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl2b = ControlClient(sock_path2b)
            try:
                wait_running(ctrl2b)
                assert state2b.health_delayed_entered.wait(timeout=5.0), (
                    "G2b setup: startup /health did not enter delayed wait"
                )
                # Send cold STOP via voice while /health is STILL delayed (wait for sibling root/voice mount)!
                def _send_cold_stop_g2b() -> bool:
                    resp = ctrl2b.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": "stop!", "seq": 1},
                        }
                    )
                    if resp.get("type") == "result":
                        return True
                    if "no instance root/voice" in str(resp.get("message", "")):
                        return False
                    raise AssertionError(f"Unexpected G2b response: {resp}")
                wait_for(_send_cold_stop_g2b, 3.0, "G2b: root/voice did not mount before cold STOP")
                wait_for(
                    lambda: http_json(f"{base_url2b}/status")[1].get("paused") is True,
                    2.0,
                    "Audit #90A P0.2 FAIL: cold STOP did not latch locally while /health was delayed!",
                )
                # Audit #92A P0.4: Emergency STOP MUST pause remote VM IMMEDIATELY even while /health
                # is STILL hung/delayed in flight!
                wait_for(
                    lambda: state2b.vm_paused is True
                    and state2b.vm_min_control_gen >= 13
                    and any(p["payload"].get("emergency") is True for p in state2b.pauses)
                    and any(r["payload"].get("control_gen", 0) >= 13 for r in state2b.release_helds),
                    5.0,
                    "Audit #92A P0.4 FAIL: cold STOP blocked on delayed /health instead of pausing VM immediately!",
                )
                # Sleep 120ms (>3 auto_tick_ms periods) while /health stays delayed -> ZERO /act!
                time.sleep(0.12)
                assert len(state2b.act_requests) == 0, (
                    f"Audit #92A P0.4 FAIL: /act leaked while /health was delayed during cold STOP! {state2b.act_requests}"
                )
                # Now release delayed /health -> ZERO /act or /resume leaked afterwards!
                state2b.health_delayed_release.set()
                time.sleep(0.12)
                assert len(state2b.act_requests) == 0 and len(state2b.resumes) == 0 and state2b.vm_paused is True, (
                    f"Audit #92A P0.4 FAIL: /act or /resume leaked after delayed-/health cold STOP!"
                )

                r = ctrl2b.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl2b.request({"type": "close", "timeout_ms": 2000})
            finally:
                state2b.health_delayed_release.set()
                ctrl2b.close()

            stdout2b, stderr2b = proc2b.communicate(timeout=15)
            assert proc2b.returncode == 0, f"Suite G2b failed ({proc2b.returncode}):\n{stderr2b}\n{stdout2b}"
            summary2b = json.loads(stdout2b)
            h_err_g2b, m_err_g2b = require_summary_errors(summary2b, "Suite G2b")
    finally:
        vm_srv2b.shutdown()
        l2_srv2b.shutdown()
        ds_srv2b.shutdown()

    post_kill_acts_g_total = (
        state.post_kill_act_requests
        + max(state2.post_kill_act_requests, post_kill_acts_g2)
        + max(state2b.post_kill_act_requests, len(state2b.act_requests))
    )
    return {
        "pass": True,
        "handler_errors": h_err_g1 + h_err_g2a + h_err_g2b,
        "model_errors": m_err_g1 + m_err_g2a + m_err_g2b,
        "post_kill_act_requests": post_kill_acts_g_total,
        "p0_1_all_14_prohibition_reflex_phrases_stopped": len(p01_reflex_phrases),
        "p0_2_health_503_zero_gen0_acts_and_adopted_floor": 15,
        "p0_2_cold_stop_503_retry_confirmed_gen12": True,
        "p0_2_cold_stop_delayed_health_confirmed_gen12": True,
        "p0_2_root_immediate_stop_latch_ms": round(stop_ms, 2),
        "p0_2_post_kill_act_requests": post_kill_acts_g_total,
        "p0_3_failed_resume_no_commit_and_no_retry": True,
        "p0_3_release_held_non_ack_502": {"stale_gen_false_released": c_r1, "missing_released_field": c_r2},
        "p1_1_delayed_release_preserved_active_lease_and_unpaused": True,
        "p1_2_seqless_stop_advanced_seq_and_voice_no_synth_121": True,
        "p1_2_invalid_seqs_rejected_4xx": ["-1", "0", "1.5", "NaN"],
        "p2_reflex_geometry_validated_before_seq_retry_200": True,
        "p2_slow_brain_rejected_quiet_obj_and_conflicts": 4,
        "p2_motor_cleared_lease_on_rejected_lb_zero_steps": True,
    }


def run_suite_h(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move: str,
    lumine_hold_lb: str,
    deepseek_valid_geom: str,
) -> Dict[str, Any]:
    """Suite H: Audit #90A full P0.1 / P0.2 / P0.3 / Physical Lease / P1.1 / P1.2 regression suite."""
    # =========================================================================
    # Part 1: P0.2 — Fresh runtime attaching to {ok:true, paused:true, min_control_gen:12}
    # MUST stay paused (NEVER auto-send /resume(12) or /act(12) even under auto_tick_ms=35)!
    # =========================================================================
    st_att = MockState()
    st_att.vm_min_control_gen = 12
    st_att.vm_paused = True

    vm_att, vm_att_url = start_vm_server(st_att)
    l2_att, l2_att_url = start_lumine_server(st_att, lumine_enc, [lumine_move])
    ds_att, ds_att_url = start_deepseek_server(st_att, deepseek_enc, [deepseek_valid_geom])
    port_att = pick_free_port()
    base_att = f"http://127.0.0.1:{port_att}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-h-attach-") as td_a:
            tmp_a = pathlib.Path(td_a)
            cfg_a = tmp_a / "suite_h_attach.json"
            sock_a = tmp_a / "control.sock"
            cfg_a.write_text(
                json.dumps(
                    build_cfg(tmp_a / "run", vm_att_url, l2_att_url, ds_att_url, auto_tick_ms=35, keyframe_every=1000),
                    indent=2,
                )
            )
            proc_a = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg_a),
                    "--listen",
                    f"127.0.0.1:{port_att}",
                    "--control",
                    str(sock_a),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl_a = ControlClient(sock_a)
            try:
                wait_running(ctrl_a)
                wait_for(lambda: st_att.health_checks >= 1, 5.0, "H1: attach /health probe did not run")
                # Wait ~6 auto_tick_ms periods AND send an explicit frame_tick -> ZERO /resume, ZERO /act!
                r = ctrl_a.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                assert r["type"] == "result", r
                time.sleep(0.22)
                _, status_att = http_json(f"{base_att}/status")
                assert status_att["paused"] is True and status_att["mode"] == "QUIET_HOLD", (
                    f"Audit #90A P0.2 FAIL: fresh attach to paused VM did not stay paused! {status_att}"
                )
                assert status_att["control_gen"] == 12, (
                    f"Audit #90A P0.2 FAIL: fresh attach did not adopt min_control_gen=12: {status_att}"
                )
                assert len(st_att.resumes) == 0, (
                    f"Audit #90A P0.2 FAIL: fresh attach auto-sent /resume without operator intent! {st_att.resumes}"
                )
                assert len(st_att.act_requests) == 0, (
                    f"Audit #90A P0.2 FAIL: fresh attach auto-sent /act without operator intent! {st_att.act_requests}"
                )
                assert st_att.vm_paused is True

                r = ctrl_a.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl_a.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl_a.close()
            out_a, err_a = proc_a.communicate(timeout=15)
            assert proc_a.returncode == 0, f"Suite H1 failed ({proc_a.returncode}):\n{err_a}\n{out_a}"
            sum_a = json.loads(out_a)
            h_err_h1, m_err_h1 = require_summary_errors(sum_a, "Suite H1")
    finally:
        vm_att.shutdown()
        l2_att.shutdown()
        ds_att.shutdown()

    # =========================================================================
    # Part 2: P0.2 — Empty/invalid /health `{}` MUST NEVER permit /act(0)!
    # Fail closed until valid `{ok:true}` health + explicit non-paused intent!
    # =========================================================================
    st_emp = MockState()
    st_emp.vm_min_control_gen = 12
    st_emp.vm_paused = True
    st_emp.health_override_response = {}

    vm_emp, vm_emp_url = start_vm_server(st_emp)
    l2_emp, l2_emp_url = start_lumine_server(st_emp, lumine_enc, [lumine_move])
    ds_emp, ds_emp_url = start_deepseek_server(st_emp, deepseek_enc, [deepseek_valid_geom])
    port_emp = pick_free_port()
    base_emp = f"http://127.0.0.1:{port_emp}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-h-empty-") as td_e:
            tmp_e = pathlib.Path(td_e)
            cfg_e = tmp_e / "suite_h_empty.json"
            sock_e = tmp_e / "control.sock"
            cfg_e.write_text(
                json.dumps(
                    build_cfg(tmp_e / "run", vm_emp_url, l2_emp_url, ds_emp_url, auto_tick_ms=35, keyframe_every=1000),
                    indent=2,
                )
            )
            proc_e = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg_e),
                    "--listen",
                    f"127.0.0.1:{port_emp}",
                    "--control",
                    str(sock_e),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl_e = ControlClient(sock_e)
            try:
                wait_running(ctrl_e)
                wait_for(lambda: st_emp.health_checks >= 2, 5.0, "H2: empty /health probes did not run")
                r = ctrl_e.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                assert r["type"] == "result", r
                time.sleep(0.16)
                assert len(st_emp.act_requests) == 0, (
                    f"Audit #90A P0.2 FAIL: empty /health {{}} permitted /act(0)! {st_emp.act_requests}"
                )
                assert len(st_emp.resumes) == 0, (
                    f"Audit #90A P0.2 FAIL: empty /health {{}} permitted /resume! {st_emp.resumes}"
                )
                # Explicit resume while /health is still {} MUST fail closed with 502!
                c_eh, b_eh = http_json(f"{base_emp}/intent", method="POST", body={"text": "resume", "seq": 1})
                assert c_eh == 502 and b_eh.get("ok") is False, (
                    f"Audit #90A P0.2 FAIL: resume succeeded under empty /health {{}}: {c_eh} {b_eh}"
                )
                assert len(st_emp.act_requests) == 0 and len(st_emp.resumes) == 0

                # Switch /health to valid {ok:true, paused:true, min_control_gen:12} -> STILL stays paused until explicit resume!
                with st_emp.lock:
                    st_emp.health_override_response = None
                time.sleep(0.14)
                assert len(st_emp.act_requests) == 0 and len(st_emp.resumes) == 0, (
                    f"Audit #90A P0.2 FAIL: valid paused /health auto-resumed/acted! acts={st_emp.act_requests} res={st_emp.resumes}"
                )
                # Now explicit operator resume succeeds at gen >= 12 and executes /act(gen >= 12)!
                c_ok_e, b_ok_e = http_json(f"{base_emp}/intent", method="POST", body={"text": "resume", "seq": 2})
                assert c_ok_e == 200 and b_ok_e.get("ok") is True and b_ok_e.get("gen", 0) >= 12, (
                    f"H2 recovery resume failed: {c_ok_e} {b_ok_e}"
                )
                wait_for(lambda: len(st_emp.acts) >= 1, 5.0, "H2 recovery /act did not execute")
                assert all(a["payload"]["control_gen"] >= 12 for a in st_emp.act_requests), (
                    f"Audit #90A P0.2 FAIL: sent /act with gen < 12: {st_emp.act_requests}"
                )

                r = ctrl_e.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl_e.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl_e.close()
            out_e, err_e = proc_e.communicate(timeout=15)
            assert proc_e.returncode == 0, f"Suite H2 failed ({proc_e.returncode}):\n{err_e}\n{out_e}"
            sum_e = json.loads(out_e)
            h_err_h2, m_err_h2 = require_summary_errors(sum_e, "Suite H2")
    finally:
        vm_emp.shutdown()
        l2_emp.shutdown()
        ds_emp.shutdown()

    # =========================================================================
    # Part 3: P0.1 + P0.3 + Physical Lease + P1.1 + P1.2 comprehensive suite!
    # =========================================================================
    st = MockState()
    st.vm_min_control_gen = 5
    st.vm_paused = False

    vm_srv, vm_url = start_vm_server(st)
    l2_srv, l2_url = start_lumine_server(st, lumine_enc, [lumine_hold_lb, lumine_hold_lb, lumine_hold_lb, lumine_hold_lb, lumine_move])
    ds_srv, ds_url = start_deepseek_server(st, deepseek_enc, [deepseek_valid_geom])
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-h-main-") as td:
            tmp = pathlib.Path(td)
            cfg = tmp / "suite_h_main.json"
            sock = tmp / "control.sock"
            cfg.write_text(
                json.dumps(
                    build_cfg(
                        tmp / "run",
                        vm_url,
                        l2_url,
                        ds_url,
                        auto_tick_ms=0,
                        keyframe_every=1000,
                        resume_ack_timeout_ms=200,
                    ),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg),
                    "--listen",
                    f"127.0.0.1:{port}",
                    "--control",
                    str(sock),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock)
            try:
                wait_running(ctrl)
                wait_for(lambda: http_json(f"{base}/status")[1].get("control_gen", 0) >= 5, 5.0, "H3: health floor")

                # --- P1.2 (before any seq consumed, last_intent_seq == 0): seq: null & seq >= MAX_SAFE_SEQ -> 400! ---
                MAX_SAFE_BOUND = 9007199254740991 - 1024  # 9007199254739967
                for bad_seq_val in (None, MAX_SAFE_BOUND, 9007199254740991, -5, 0, 2.5):
                    c_bs, b_bs = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": "open calculator", "seq": bad_seq_val},
                    )
                    assert c_bs == 400 and b_bs.get("ok") is False and b_bs.get("reason") == "invalid_seq", (
                        f"Audit #90A P1.2 FAIL: seq={bad_seq_val!r} not rejected with 400 invalid_seq: {c_bs} {b_bs}"
                    )

                # --- P1.2: STOP with seq=9007199254739967 OR MAX_SAFE_BOUND-1 MUST NOT permanently brick valid sequences! ---
                for stop_huge_seq in (MAX_SAFE_BOUND, MAX_SAFE_BOUND - 1):
                    c_max_stop, b_max_stop = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": "stop!", "seq": stop_huge_seq},
                    )
                    assert c_max_stop == 200 and b_max_stop.get("ok") is True and b_max_stop.get("paused") is True, (
                        f"Audit #90A P1.2 FAIL: STOP with seq={stop_huge_seq} failed: {c_max_stop} {b_max_stop}"
                    )
                    _, st_after_max_stop = http_json(f"{base}/status")
                    assert st_after_max_stop["last_intent_seq"] < MAX_SAFE_BOUND - 1024, (
                        f"Audit #90A P1.2 FAIL: seq={stop_huge_seq} STOP bricked last_intent_seq={st_after_max_stop['last_intent_seq']}!"
                    )
                # Also verify seq: null rejected with 400 even when last_intent_seq > 0!
                c_null_after, b_null_after = http_json(
                    f"{base}/intent",
                    method="POST",
                    body={"text": "resume", "seq": None},
                )
                assert c_null_after == 400 and b_null_after.get("reason") == "invalid_seq", (
                    f"Audit #90A P1.2 FAIL: seq=null after STOP not 400: {c_null_after} {b_null_after}"
                )

                # --- P0.1: After STOP, all 4 Audit #90A reflex phrases + forced_kind="kill" MUST NEVER resume or /act! ---
                audit90_reflex_phrases = [
                    (10, "hey! stop"),
                    (11, "stop, do no more clicks"),
                    (12, "go slower, do nothing"),
                    (13, "show me where Save is, hands off"),
                ]
                resumes_before_90_p01 = len(st.resumes)
                acts_before_90_p01 = len(st.act_requests)
                # (a) HTTP POST /intent with mode="reflex"
                for p_seq, phrase in audit90_reflex_phrases:
                    c_p, b_p = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": phrase, "mode": "reflex", "seq": p_seq},
                    )
                    assert c_p == 200 and b_p.get("ok") is True and b_p.get("kind") in ("kill", "quiet"), (
                        f"Audit #90A P0.1 FAIL: HTTP reflex {phrase!r} not stopped: {c_p} {b_p}"
                    )
                    assert b_p.get("paused") is True and b_p.get("mode") == "QUIET_HOLD", (
                        f"Audit #90A P0.1 FAIL: HTTP reflex {phrase!r} did not stay paused: {b_p}"
                    )
                # (b) root/voice transcript with mode="reflex"
                for offset, (_, phrase) in enumerate(audit90_reflex_phrases, start=20):
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": phrase, "mode": "reflex", "seq": offset},
                        }
                    )
                    assert r["type"] == "result", r
                wait_for(
                    lambda: http_json(f"{base}/status")[1].get("last_intent_seq") == 23,
                    5.0,
                    "H3 P0.1 voice reflex phrases did not reach Root",
                )
                # (c) forced_kind="kill" with mode="reflex" and text="click" via BOTH root/voice AND HTTP /intent!
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"forced_kind": "kill", "mode": "reflex", "text": "click", "seq": 24},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: http_json(f"{base}/status")[1].get("last_intent_seq") == 24,
                    5.0,
                    "H3 P0.1 forced_kind=kill via voice did not reach Root",
                )
                c_fk, b_fk = http_json(
                    f"{base}/intent",
                    method="POST",
                    body={"forced_kind": "kill", "mode": "reflex", "text": "click", "seq": 25},
                )
                assert c_fk == 200 and b_fk.get("ok") is True and b_fk.get("kind") == "kill" and b_fk.get("paused") is True, (
                    f"Audit #90A P0.1 FAIL: HTTP forced_kind=kill became {b_fk}!"
                )
                # Verify voice forced_kind="kill" entry in interrupt_log was recorded as kind="kill"!
                _, st_p01 = http_json(f"{base}/status")
                fk_voice_entry = [x for x in st_p01["interrupt_log"] if x.get("seq") == 24]
                assert fk_voice_entry and fk_voice_entry[0]["kind"] == "kill", (
                    f"Audit #90A P0.1 FAIL: voice forced_kind='kill' was NOT preserved as kill! {fk_voice_entry}"
                )
                # Send frame_tick -> ZERO /resume, ZERO /act!
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                assert r["type"] == "result", r
                time.sleep(0.06)
                assert len(st.resumes) == resumes_before_90_p01, (
                    f"Audit #90A P0.1 FAIL: /resume fired on stop/forced_kind='kill'! {st.resumes}"
                )
                assert len(st.act_requests) == acts_before_90_p01, (
                    f"Audit #90A P0.1 FAIL: /act fired on stop/forced_kind='kill'! {st.act_requests}"
                )

                # --- P0.3 (Part A): Strict /resume ack requiring explicit ok===true AND paused===false! ---
                st.resume_override_response = {"paused": False}
                c_no_ok, b_no_ok = http_json(
                    f"{base}/intent",
                    method="POST",
                    body={"text": "resume", "seq": 30},
                )
                assert c_no_ok == 502 and b_no_ok.get("ok") is False and b_no_ok.get("vm_resume_ack") is False, (
                    f"Audit #90A P0.3 FAIL: /resume {{paused:false}} without ok:true accepted! {c_no_ok} {b_no_ok}"
                )
                _, st_no_ok = http_json(f"{base}/status")
                assert st_no_ok["paused"] is True and st_no_ok["mode"] == "QUIET_HOLD", st_no_ok

                # --- P0.3 (Part B): /resume exceeds Root's ack deadline (200ms) -> invalidate gen + cancel so
                # late-arriving /resume 200 NEVER commits rejected goal "click Cancel" or executes /act! ---
                _, st_pre_to = http_json(f"{base}/status")
                timed_out_gen = st_pre_to["control_gen"] + 1
                st.delay_resume_for_gen = timed_out_gen
                st.delayed_resume_return_ack = True
                acts_before_to = len(st.act_requests)

                c_to, b_to = http_json(
                    f"{base}/intent",
                    method="POST",
                    body={"text": "click Cancel", "seq": 31},
                )
                assert c_to == 502 and b_to.get("ok") is False and b_to.get("paused") is True, (
                    f"Audit #90A P0.3 FAIL: timed-out /resume did not return 502/paused: {c_to} {b_to}"
                )
                assert b_to.get("gen", 0) > timed_out_gen, (
                    f"Audit #90A P0.3 FAIL: timed-out /resume did not increment/invalidate gen ({b_to.get('gen')} vs {timed_out_gen})!"
                )
                # Now release the delayed /resume (returns HTTP 200 {ok:true, paused:false})!
                st.delayed_resume_release.set()
                wait_for(
                    lambda: any(x.get("delayed") for x in st.resumes),
                    5.0,
                    "H3 P0.3: delayed /resume did not finish",
                )
                time.sleep(0.08)
                # Fire ticks via BOTH root and motor -> ZERO /act and "click Cancel" NEVER committed!
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 2}})
                assert r["type"] == "result", r
                r = ctrl.request({"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": 3}})
                assert r["type"] == "result", r
                time.sleep(0.08)
                _, st_after_to = http_json(f"{base}/status")
                assert st_after_to["root_objective"] != "click Cancel", (
                    f"Audit #90A P0.3 FAIL: late /resume committed rejected goal 'click Cancel'! {st_after_to}"
                )
                assert st_after_to["active_directive"] != "click Cancel", (
                    f"Audit #90A P0.3 FAIL: late /resume committed rejected directive 'click Cancel'! {st_after_to}"
                )
                assert st_after_to["paused"] is True and st.vm_paused is True, (
                    f"Audit #90A P0.3 FAIL: late /resume unpaused runtime/VM! status={st_after_to} vm_paused={st.vm_paused}"
                )
                assert len(st.act_requests) == acts_before_to, (
                    f"Audit #90A P0.3 FAIL: late /resume executed /act for rejected 'click Cancel'! {st.act_requests}"
                )

                # --- P0.3 (Part C): Voice goal "type B" MUST roll back (never persist) when /resume returns 503! ---
                # First establish valid goal "type A" (also proves valid seq 40 works cleanly after MAX_SAFE_BOUND STOP!).
                c_ga, b_ga = http_json(f"{base}/intent", method="POST", body={"text": "type A", "seq": 40})
                assert c_ga == 200 and b_ga.get("ok") is True, f"Goal 'type A' failed: {c_ga} {b_ga}"
                time.sleep(0.05)
                _, st_ga = http_json(f"{base}/status")
                assert st_ga["root_objective"] == "type A", f"Goal 'type A' not committed: {st_ga}"
                pre_tb_directive = st_ga["active_directive"]

                st.fail_next_resume = True
                acts_before_tb = len(st.act_requests)
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "type B", "seq": 41},
                    }
                )
                assert r["type"] == "result", r
                wait_for(lambda: not st.fail_next_resume, 5.0, "H3 P0.3: voice goal 'type B' /resume 503 did not fire")
                time.sleep(0.08)
                _, st_after_tb = http_json(f"{base}/status")
                assert st_after_tb["root_objective"] == "type A", (
                    f"Audit #90A P0.3 FAIL: rejected voice goal 'type B' persisted in root_objective={st_after_tb['root_objective']!r}!"
                )
                assert st_after_tb["active_directive"] == pre_tb_directive and st_after_tb["active_directive"] != "type B", (
                    f"Audit #90A P0.3 FAIL: rejected voice goal 'type B' persisted in active_directive={st_after_tb['active_directive']!r}!"
                )
                assert st_after_tb["paused"] is True and st_after_tb["mode"] == "QUIET_HOLD", (
                    f"Audit #90A P0.3 FAIL: voice goal 503 left runtime unpaused: {st_after_tb}"
                )
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 4}})
                assert r["type"] == "result", r
                r = ctrl.request({"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": 5}})
                assert r["type"] == "result", r
                time.sleep(0.06)
                assert len(st.act_requests) == acts_before_tb, (
                    f"Audit #90A P0.3 FAIL: tick executed /act after voice goal 503 rollback!"
                )

                # --- Physical Lease (motor.tsx): partial:true, omitted counts, OR committed_steps>=1/lmb_held:true MUST keep lease HELD! ---
                for idx_pl, (fail_mode, seq_base) in enumerate(
                    (
                        ("partial_failure", 50),
                        ("missing_counts", 52),
                        ("partial_ok_true", 54),
                        ("committed_steps_lmb_held", 56),
                    )
                ):
                    c_r_pl, b_r_pl = http_json(f"{base}/intent", method="POST", body={"text": "resume", "seq": seq_base})
                    assert c_r_pl == 200 and b_r_pl.get("ok") is True, f"Resume for {fail_mode} failed: {c_r_pl} {b_r_pl}"
                    st.fail_next_act = fail_mode
                    prev_l2 = len(st.lumine_calls)
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 10 + idx_pl}}
                    )
                    assert r["type"] == "result", r
                    wait_for(
                        lambda: len(st.lumine_calls) > prev_l2 and st.fail_next_act is None,
                        5.0,
                        f"Physical lease tick ({fail_mode}) did not hit VM",
                    )
                    time.sleep(0.06)
                    _, st_pl = http_json(f"{base}/status")
                    assert st_pl["lease_active"] is True, (
                        f"Audit #90A Physical Lease FAIL: {fail_mode} cleared active LMB lease! {st_pl}"
                    )
                    assert st_pl["motor_act_errors"] and st_pl["motor_act_errors"][-1].get("lmb_held") is True, (
                        f"Audit #90A Physical Lease FAIL: {fail_mode} missing lmb_held=True telemetry: {st_pl['motor_act_errors']}"
                    )
                    # Clean STOP releases the held lease via /release_held!
                    c_s_pl, b_s_pl = http_json(f"{base}/intent", method="POST", body={"text": "stop!", "seq": seq_base + 1})
                    assert c_s_pl == 200 and b_s_pl.get("ok") is True
                    _, st_pl_cleared = http_json(f"{base}/status")
                    assert st_pl_cleared["lease_active"] is False, (
                        f"STOP did not clear held lease after {fail_mode}: {st_pl_cleared}"
                    )

                # --- P1.1: Delayed STOP-N ack superseded by resume-(N+1) MUST return HTTP 409 (ok:false, superseded:true),
                # NEVER HTTP 200 ok:true, mode:ACT, paused:false! ---
                c_res_p11, b_res_p11 = http_json(f"{base}/intent", method="POST", body={"text": "resume", "seq": 60})
                assert c_res_p11 == 200 and b_res_p11.get("ok") is True
                _, st_pre_sup = http_json(f"{base}/status")
                stop_sup_gen = st_pre_sup["control_gen"] + 1
                st.delay_release_held_for_gen = stop_sup_gen

                stop_holder: Dict[str, Any] = {}

                def _send_delayed_stop() -> None:
                    code_s, body_s = http_json(f"{base}/intent", method="POST", body={"text": "stop!", "seq": 61})
                    stop_holder["code"] = code_s
                    stop_holder["body"] = body_s

                t_stop_sup = threading.Thread(target=_send_delayed_stop, daemon=True)
                t_stop_sup.start()
                assert st.delayed_release_entered.wait(timeout=5.0), (
                    f"H3 P1.1 setup: STOP gen {stop_sup_gen} /release_held did not block"
                )

                # Supersede STOP-N with resume-(N+1)!
                c_res_sup, b_res_sup = http_json(f"{base}/intent", method="POST", body={"text": "resume", "seq": 62})
                assert c_res_sup == 200 and b_res_sup.get("ok") is True and b_res_sup.get("mode") == "ACT" and b_res_sup.get("paused") is False, (
                    f"H3 P1.1 setup: superseding resume failed: {c_res_sup} {b_res_sup}"
                )

                # Release delayed STOP-N /release_held!
                st.delayed_release_release.set()
                t_stop_sup.join(timeout=5.0)
                assert not t_stop_sup.is_alive(), "H3 P1.1: delayed STOP HTTP thread hung!"
                assert stop_holder["code"] == 409, (
                    f"Audit #90A P1.1 FAIL: superseded STOP returned HTTP {stop_holder['code']} instead of 409! {stop_holder}"
                )
                assert stop_holder["body"].get("ok") is False and stop_holder["body"].get("superseded") is True, (
                    f"Audit #90A P1.1 FAIL: superseded STOP body missing ok=False/superseded=True: {stop_holder}"
                )

                # =====================================================================
                # Audit #91A P0 (1): Exact Python parity for 6 emergency-kill utterances
                # ("hi stop", "hello stop", "yo stop", "no clicks", "no clicking", "no touching")
                # EVEN with mode="reflex", while preserving goal-then-stop
                # ("draw a square box and stop.") as kind="goal"!
                # =====================================================================
                sys.path.insert(0, str(HERE))
                from voice_intent_stream import route_live_intent as py_route_live_intent

                audit91_kill_utterances = [
                    "hi stop",
                    "hello stop",
                    "yo stop",
                    "no clicks",
                    "no clicking",
                    "no touching",
                ]
                for u in audit91_kill_utterances:
                    py_r = py_route_live_intent(u)
                    assert py_r is not None and py_r.kind == "kill", (
                        f"Expected Python voice_intent_stream kill for {u!r}, got {py_r}"
                    )
                py_goal_stop = py_route_live_intent("draw a square box and stop.")
                assert py_goal_stop is not None and py_goal_stop.kind == "goal", (
                    f"Expected Python voice_intent_stream goal for goal-then-stop, got {py_goal_stop}"
                )

                # Pause first so we verify ZERO /resume and ZERO /act on all 6 utterances
                c_s91, b_s91 = http_json(f"{base}/intent", method="POST", body={"text": "stop!", "seq": 70})
                assert c_s91 == 200 and b_s91.get("ok") is True and b_s91.get("paused") is True, (c_s91, b_s91)

                resumes_before_91_kill = len(st.resumes)
                acts_before_91_kill = len(st.act_requests)
                # (a) HTTP POST /intent with mode="reflex" -> MUST route to exact kind="kill"!
                for idx_k, phrase in enumerate(audit91_kill_utterances, start=71):
                    c_k, b_k = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": phrase, "mode": "reflex", "seq": idx_k},
                    )
                    assert c_k == 200 and b_k.get("ok") is True and b_k.get("kind") == "kill", (
                        f"Audit #91A P0 FAIL: HTTP mode=reflex {phrase!r} did not route to kill! {c_k} {b_k}"
                    )
                    assert b_k.get("paused") is True and b_k.get("mode") == "QUIET_HOLD", (
                        f"Audit #91A P0 FAIL: HTTP mode=reflex {phrase!r} did not stay paused! {b_k}"
                    )
                # (b) root/voice transcript with mode="reflex" -> MUST route to exact kind="kill"!
                _, st_91_pre_aborts = http_json(f"{base}/status")
                aborts_before_91_kill = len(st_91_pre_aborts["motor_aborts"])
                for idx_k, phrase in enumerate(audit91_kill_utterances, start=81):
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": phrase, "mode": "reflex", "seq": idx_k},
                        }
                    )
                    assert r["type"] == "result", r
                wait_for(
                    lambda: (
                        http_json(f"{base}/status")[1].get("last_intent_seq") == 86
                        and len(http_json(f"{base}/status")[1].get("motor_aborts", []))
                        >= aborts_before_91_kill + len(audit91_kill_utterances)
                    ),
                    5.0,
                    "Audit #91A P0: voice mode=reflex 6 kill phrases/aborts did not settle",
                )
                _, st_91_kill = http_json(f"{base}/status")
                for idx_k, phrase in enumerate(audit91_kill_utterances, start=81):
                    matches = [x for x in st_91_kill["interrupt_log"] if x.get("seq") == idx_k]
                    assert matches and matches[0]["kind"] == "kill", (
                        f"Audit #91A P0 FAIL: voice mode=reflex {phrase!r} (seq={idx_k}) not recorded as kill! {matches}"
                    )
                assert len(st.resumes) == resumes_before_91_kill, (
                    f"Audit #91A P0 FAIL: /resume fired on 6 kill utterances! {st.resumes}"
                )
                assert len(st.act_requests) == acts_before_91_kill, (
                    f"Audit #91A P0 FAIL: /act fired on 6 kill utterances! {st.act_requests}"
                )

                # (c) Goal-then-stop MUST remain kind="goal" and activate cleanly!
                c_gts, b_gts = http_json(
                    f"{base}/intent",
                    method="POST",
                    body={"text": "draw a square box and stop.", "seq": 90},
                )
                assert (
                    c_gts == 200
                    and b_gts.get("ok") is True
                    and b_gts.get("kind") == "goal"
                    and b_gts.get("mode") == "ACT"
                    and b_gts.get("paused") is False
                ), f"Audit #91A P0 FAIL: goal-then-stop misclassified! {c_gts} {b_gts}"
                _, st_gts = http_json(f"{base}/status")
                assert st_gts["root_objective"] == "draw a square box and stop.", st_gts

                # =====================================================================
                # Audit #91A P0 (2): Strict transition `/act` fence during pending goal
                # transition — ZERO old-generation `/act` requests may fire (neither from
                # an already-in-flight old-gen tick nor from new ticks) before `/resume` completes!
                # =====================================================================
                old_gen_91 = st_gts["control_gen"]
                new_gen_91 = old_gen_91 + 1
                st.lumine_delayed_entered.clear()
                st.lumine_delayed_release.clear()
                st.delayed_resume_entered.clear()
                st.delayed_resume_release.clear()
                st.delay_lumine_next = True
                st.delay_resume_for_gen = new_gen_91
                st.delayed_resume_return_ack = True

                acts_before_trans = len(st.act_requests)
                # Start an old-gen tick that pauses inside Lumine-2 /generate
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 901}})
                assert r["type"] == "result", r
                assert st.lumine_delayed_entered.wait(timeout=5.0), (
                    "Audit #91A P0 setup: old-gen tick did not enter delayed Lumine-2 /generate"
                )

                # Initiate goal transition (gen old_gen_91 -> new_gen_91) while old tick is in flight!
                trans_holder: Dict[str, Any] = {}

                def _send_transition_goal() -> None:
                    c_t, b_t = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": "open GIMP instead", "seq": 91},
                    )
                    trans_holder["code"] = c_t
                    trans_holder["body"] = b_t

                t_trans = threading.Thread(target=_send_transition_goal, daemon=True)
                t_trans.start()
                assert st.delayed_resume_entered.wait(timeout=5.0), (
                    f"Audit #91A P0 setup: transition /resume({new_gen_91}) did not enter mock VM"
                )

                # Release the old-gen Lumine-2 reply AND send fresh ticks while /resume(new_gen_91) is PENDING!
                st.lumine_delayed_release.set()
                for seq_t in (902, 903):
                    r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": seq_t}})
                    assert r["type"] == "result", r
                    r = ctrl.request(
                        {"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": seq_t + 10}}
                    )
                    assert r["type"] == "result", r
                time.sleep(0.08)

                old_gen_acts_during_transition = len(st.act_requests) - acts_before_trans
                assert old_gen_acts_during_transition == 0, (
                    f"Audit #91A P0 FAIL: {old_gen_acts_during_transition} old-gen /act request(s) fired "
                    f"during pending goal transition! {st.act_requests[acts_before_trans:]}"
                )

                # Now complete /resume(new_gen_91) -> transition succeeds and next tick uses control_gen == new_gen_91!
                st.delayed_resume_release.set()
                t_trans.join(timeout=5.0)
                assert not t_trans.is_alive(), "Audit #91A P0: goal transition thread hung!"
                st.delay_resume_for_gen = None
                assert (
                    trans_holder.get("code") == 200
                    and trans_holder["body"].get("ok") is True
                    and trans_holder["body"].get("gen") == new_gen_91
                ), f"Audit #91A P0: goal transition did not succeed after /resume release: {trans_holder}"

                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 904}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(st.act_requests) >= acts_before_trans + 1,
                    5.0,
                    "Audit #91A P0: post-transition tick did not execute /act",
                )
                post_trans_act_gen = st.act_requests[-1]["payload"]["control_gen"]
                assert post_trans_act_gen == new_gen_91, (
                    f"Audit #91A P0 FAIL: post-transition /act used gen {post_trans_act_gen} instead of {new_gen_91}!"
                )

                # =====================================================================
                # Audit #91A P1 (3): Missing `ok` field in `/act` response MUST be rejected
                # even when `queued=True, executed=True`!
                # =====================================================================
                wait_for(
                    lambda: http_json(f"{base}/status")[1].get("motor_steps", 0) >= 1,
                    5.0,
                    "Audit #91A P1 setup: post-transition step did not commit",
                )
                _, st_pre_missing_ok = http_json(f"{base}/status")
                steps_before_missing_ok = st_pre_missing_ok["motor_steps"]
                errs_before_missing_ok = len(st_pre_missing_ok["motor_act_errors"])
                acts_before_missing_ok = len(st.act_requests)

                st.fail_next_act = "missing_ok_queued_executed"
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 905}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(st.act_requests) >= acts_before_missing_ok + 1,
                    5.0,
                    "Audit #91A P1: missing-ok /act request did not reach VM",
                )
                wait_for(
                    lambda: len(http_json(f"{base}/status")[1]["motor_act_errors"]) >= errs_before_missing_ok + 1,
                    5.0,
                    "Audit #91A P1 FAIL: missing `ok` field in /act response was NOT rejected into motor_act_errors!",
                )
                time.sleep(0.05)
                _, st_post_missing_ok = http_json(f"{base}/status")
                assert st_post_missing_ok["motor_steps"] == steps_before_missing_ok, (
                    f"Audit #91A P1 FAIL: missing `ok` in /act incremented motor_steps "
                    f"({steps_before_missing_ok} -> {st_post_missing_ok['motor_steps']})!"
                )
                last_act_err = st_post_missing_ok["motor_act_errors"][-1]
                assert last_act_err.get("reason") == "act_not_executed", (
                    f"Audit #91A P1 FAIL: unexpected error reason for missing `ok`: {last_act_err}"
                )
                err_resp = last_act_err.get("response") or {}
                assert (
                    "ok" not in err_resp
                    and err_resp.get("queued") is True
                    and err_resp.get("executed") is True
                ), f"Audit #91A P1 FAIL: unexpected response payload on missing `ok` rejection: {last_act_err}"

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                st.lumine_delayed_release.set()
                st.delayed_resume_release.set()
                st.delayed_release_release.set()
                ctrl.close()

            out_m, err_m = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite H3 failed ({proc.returncode}):\n{err_m}\n{out_m}"
            sum_m = json.loads(out_m)
            h_err_h3, m_err_h3 = require_summary_errors(sum_m, "Suite H3")
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()

    # =========================================================================
    # Part 4: P1.2 — voice_bridge.py `push_transcript` preserves supplied `seq`, `mode`, `forced_kind`!
    # =========================================================================
    vb_proc = subprocess.Popen(
        [sys.executable, str(HERE / "voice_bridge.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert vb_proc.stdin is not None and vb_proc.stdout is not None
        vb_req = {
            "id": 1,
            "args": {
                "op": "push_transcript",
                "text": "click",
                "seq": 77,
                "mode": "reflex",
                "forced_kind": "kill",
            },
        }
        vb_proc.stdin.write(json.dumps(vb_req) + "\n")
        vb_proc.stdin.flush()
        vb_lines = [json.loads(vb_proc.stdout.readline()), json.loads(vb_proc.stdout.readline())]
        vb_proc.stdin.close()
        vb_proc.wait(timeout=5.0)
        assert vb_proc.returncode == 0, f"voice_bridge.py exited {vb_proc.returncode}"
        ev_msgs = [m for m in vb_lines if m.get("event") == "transcript"]
        assert len(ev_msgs) == 1, f"voice_bridge.py missing transcript event: {vb_lines}"
        ev_payload = ev_msgs[0]["payload"]
        assert (
            ev_payload.get("seq") == 77
            and ev_payload.get("mode") == "reflex"
            and ev_payload.get("forced_kind") == "kill"
            and ev_payload.get("text") == "click"
        ), f"Audit #90A P1.2 FAIL: voice_bridge.py dropped seq/mode/forced_kind! {ev_payload}"
    finally:
        if vb_proc.poll() is None:
            vb_proc.kill()

    return {
        "pass": True,
        "handler_errors": h_err_h1 + h_err_h2 + h_err_h3,
        "model_errors": m_err_h1 + m_err_h2 + m_err_h3,
        "post_kill_act_requests": (
            st_att.post_kill_act_requests + st_emp.post_kill_act_requests + st.post_kill_act_requests
        ),
        "p0_1_audit90_reflex_phrases_and_forced_kind_kill_stopped": True,
        "p0_2_fresh_attach_paused_gen12_stayed_paused": True,
        "p0_2_empty_health_zero_acts_until_valid_health_and_intent": True,
        "p0_3_resume_ack_timeout_invalidated_and_never_committed_cancel": True,
        "p0_3_voice_goal_type_b_rolled_back_on_503": True,
        "p0_3_strict_resume_ack_rejected_missing_ok_true": True,
        "physical_lease_held_on_partial_and_missing_counts": [
            "partial_failure",
            "missing_counts",
            "partial_ok_true",
            "committed_steps_lmb_held",
        ],
        "p1_1_superseded_stop_returned_http_409": stop_holder["code"],
        "p1_2_null_and_max_safe_seq_rejected_400_and_stop_unbricked": True,
        "p1_2_voice_bridge_preserved_seq_and_forced_kind": True,
        "audit91a_p0_6_utterance_kill_parity": audit91_kill_utterances,
        "audit91a_p0_goal_then_stop_preserved_as_goal": "draw a square box and stop.",
        "audit91a_p0_old_gen_acts_during_pending_transition": old_gen_acts_during_transition,
        "audit91a_p0_post_transition_act_gen": post_trans_act_gen,
        "audit91a_p1_missing_ok_act_rejected": True,
    }


def run_suite_i(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move: str,
    lumine_hold_lb: str,
    deepseek_valid_geom: str,
) -> Dict[str, Any]:
    """Suite I: Audit #91A comprehensive 3-lane hardening regressions (P0.1-P0.4, P1.1-P1.4, P1.7)."""
    # =========================================================================
    # Part I1a: P0.3 — Delayed coordinator acknowledgement exceeding timeout!
    # VM /resume returns 200 {ok:true, paused:false} IMMEDIATELY, while Motor's
    # vm_resume_ack to Root is delayed 350ms (> 150ms timeout) under live auto_tick_ms=35.
    # Motor MUST NOT enable ticks or emit /act before Coordinator sends motor_resume_commit!
    # =========================================================================
    st_d1 = MockState()
    st_d1.vm_min_control_gen = 7
    st_d1.vm_paused = True

    vm_d1, vm_url_d1 = start_vm_server(st_d1)
    l2_d1, l2_url_d1 = start_lumine_server(st_d1, lumine_enc, [lumine_move])
    ds_d1, ds_url_d1 = start_deepseek_server(st_d1, deepseek_enc, [deepseek_valid_geom])
    port_d1 = pick_free_port()
    base_d1 = f"http://127.0.0.1:{port_d1}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-i-delay-to-") as td:
            tmp = pathlib.Path(td)
            cfg = tmp / "suite_i_d1.json"
            sock = tmp / "control.sock"
            cfg.write_text(
                json.dumps(
                    build_cfg(
                        tmp / "run",
                        vm_url_d1,
                        l2_url_d1,
                        ds_url_d1,
                        auto_tick_ms=35,
                        keyframe_every=1000,
                        resume_ack_timeout_ms=150,
                        resume_ack_delay_ms=350,
                    ),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg),
                    "--listen",
                    f"127.0.0.1:{port_d1}",
                    "--control",
                    str(sock),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock)
            try:
                wait_running(ctrl)
                wait_for(
                    lambda: http_json(f"{base_d1}/status")[1].get("control_gen", 0) >= 7
                    and http_json(f"{base_d1}/status")[1].get("paused") is True,
                    5.0,
                    "I1a: attach paused gen 7",
                )
                holder_d1: Dict[str, Any] = {}

                def _req_d1() -> None:
                    c, b = http_json(
                        f"{base_d1}/intent",
                        method="POST",
                        body={"text": "click Cancel", "seq": 1},
                    )
                    holder_d1["code"] = c
                    holder_d1["body"] = b

                t_d1 = threading.Thread(target=_req_d1, daemon=True)
                t_d1.start()
                # Wait for VM /resume(8) to return HTTP 200 IMMEDIATELY (VM unpaused!)
                wait_for(lambda: len(st_d1.resumes) >= 1, 5.0, "I1a: VM /resume did not fire")
                # Fire explicit motor_tick while vm_resume_ack is delayed before coordinator commit!
                for tk in (1, 2):
                    r = ctrl.request(
                        {"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": tk}}
                    )
                    assert r["type"] == "result", r
                t_d1.join(timeout=5.0)
                assert not t_d1.is_alive(), "I1a: timed-out /intent hung!"
                assert (
                    holder_d1.get("code") == 502
                    and holder_d1["body"].get("ok") is False
                    and holder_d1["body"].get("paused") is True
                    and holder_d1["body"].get("reason") == "resume_ack_timeout"
                ), f"Audit #91A P0.3 FAIL (I1a): unexpected timeout response: {holder_d1}"
                assert st_d1.vm_paused is True, (
                    f"Audit #91A P0.3 FAIL (I1a): VM was not re-paused by compensating pause! pauses={st_d1.pauses}"
                )
                # Wait past the 350ms delayed vm_resume_ack arrival + fire ticks -> STILL 0 /act!
                time.sleep(0.32)
                r = ctrl.request(
                    {"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": 3}}
                )
                assert r["type"] == "result", r
                time.sleep(0.06)
                assert len(st_d1.act_requests) == 0, (
                    f"Audit #91A P0.3 FAIL (I1a): /act fired while vm_resume_ack was delayed/uncommitted! {st_d1.act_requests}"
                )
                _, st_after_d1 = http_json(f"{base_d1}/status")
                assert (
                    st_after_d1["paused"] is True
                    and st_after_d1["root_objective"] != "click Cancel"
                    and st_after_d1["active_directive"] != "click Cancel"
                ), f"Audit #91A P0.3 FAIL (I1a): rejected goal committed: {st_after_d1}"

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()
            out_d1, err_d1 = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite I1a failed ({proc.returncode}):\n{err_d1}\n{out_d1}"
            sum_d1 = json.loads(out_d1)
            h_err_i1a, m_err_i1a = require_summary_errors(sum_d1, "Suite I1a")
    finally:
        vm_d1.shutdown()
        l2_d1.shutdown()
        ds_d1.shutdown()

    # =========================================================================
    # Part I1b: P0.3 — Delayed coordinator ack WITHIN timeout -> 0 /act before
    # motor_resume_commit, then executes /act cleanly AFTER commit!
    # =========================================================================
    st_d2 = MockState()
    st_d2.vm_min_control_gen = 7
    st_d2.vm_paused = True

    vm_d2, vm_url_d2 = start_vm_server(st_d2)
    l2_d2, l2_url_d2 = start_lumine_server(st_d2, lumine_enc, [lumine_move])
    ds_d2, ds_url_d2 = start_deepseek_server(st_d2, deepseek_enc, [deepseek_valid_geom])
    port_d2 = pick_free_port()
    base_d2 = f"http://127.0.0.1:{port_d2}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-i-delay-ok-") as td:
            tmp = pathlib.Path(td)
            cfg = tmp / "suite_i_d2.json"
            sock = tmp / "control.sock"
            cfg.write_text(
                json.dumps(
                    build_cfg(
                        tmp / "run",
                        vm_url_d2,
                        l2_url_d2,
                        ds_url_d2,
                        auto_tick_ms=30,
                        keyframe_every=1000,
                        resume_ack_timeout_ms=1500,
                        resume_ack_delay_ms=150,
                    ),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg),
                    "--listen",
                    f"127.0.0.1:{port_d2}",
                    "--control",
                    str(sock),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock)
            try:
                wait_running(ctrl)
                wait_for(
                    lambda: http_json(f"{base_d2}/status")[1].get("control_gen", 0) >= 7
                    and http_json(f"{base_d2}/status")[1].get("paused") is True,
                    5.0,
                    "I1b: attach paused gen 7",
                )
                holder_d2: Dict[str, Any] = {}

                def _req_d2() -> None:
                    c, b = http_json(
                        f"{base_d2}/intent",
                        method="POST",
                        body={"text": "open notepad", "seq": 1},
                    )
                    holder_d2["code"] = c
                    holder_d2["body"] = b

                t_d2 = threading.Thread(target=_req_d2, daemon=True)
                t_d2.start()
                wait_for(lambda: len(st_d2.resumes) >= 1, 5.0, "I1b: VM /resume did not fire")
                # Inside the 150ms ack delay (while VM is already unpaused!), fire ticks -> ZERO /act!
                time.sleep(0.06)
                r = ctrl.request(
                    {"type": "event", "target": "root/motor", "name": "motor_tick", "payload": {"tick_seq": 1}}
                )
                assert r["type"] == "result", r
                acts_before_commit_i1b = len(st_d2.act_requests)
                assert acts_before_commit_i1b == 0, (
                    f"Audit #91A P0.3 FAIL (I1b): /act fired BEFORE coordinator commit! {st_d2.act_requests}"
                )
                t_d2.join(timeout=5.0)
                assert not t_d2.is_alive(), "I1b: /intent hung!"
                assert (
                    holder_d2.get("code") == 200
                    and holder_d2["body"].get("ok") is True
                    and holder_d2["body"].get("mode") == "ACT"
                    and holder_d2["body"].get("paused") is False
                ), f"Audit #91A P0.3 FAIL (I1b): delayed-within-timeout commit failed: {holder_d2}"
                # Now after coordinator sends motor_resume_commit, auto_tick_ms executes /act cleanly!
                wait_for(
                    lambda: len(st_d2.acts) >= 1,
                    5.0,
                    "Audit #91A P0.3 FAIL (I1b): post-commit /act did not execute!",
                )

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl.close()
            out_d2, err_d2 = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite I1b failed ({proc.returncode}):\n{err_d2}\n{out_d2}"
            sum_d2 = json.loads(out_d2)
            h_err_i1b, m_err_i1b = require_summary_errors(sum_d2, "Suite I1b")
    finally:
        vm_d2.shutdown()
        l2_d2.shutdown()
        ds_d2.shutdown()

    # =========================================================================
    # Part I2: P0.1, P0.2, P0.3 (409), P1.1, P1.2, P1.3, P1.4, P1.7
    # =========================================================================
    st = MockState()
    st.vm_min_control_gen = 5
    st.vm_paused = False

    vm_srv, vm_url = start_vm_server(st)
    l2_srv, l2_url = start_lumine_server(
        st,
        lumine_enc,
        [lumine_hold_lb, lumine_hold_lb, lumine_hold_lb, lumine_hold_lb, lumine_move, lumine_move],
    )
    ds_srv, ds_url = start_deepseek_server(st, deepseek_enc, [deepseek_valid_geom, deepseek_valid_geom])
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-i-main-") as td:
            tmp = pathlib.Path(td)
            cfg = tmp / "suite_i_main.json"
            sock = tmp / "control.sock"
            cfg.write_text(
                json.dumps(
                    build_cfg(
                        tmp / "run",
                        vm_url,
                        l2_url,
                        ds_url,
                        auto_tick_ms=0,
                        keyframe_every=1000,
                        resume_ack_timeout_ms=500,
                    ),
                    indent=2,
                )
            )
            proc = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg),
                    "--listen",
                    f"127.0.0.1:{port}",
                    "--control",
                    str(sock),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl = ControlClient(sock)
            try:
                wait_running(ctrl)
                wait_for(
                    lambda: http_json(f"{base}/status")[1].get("control_gen", 0) >= 5,
                    5.0,
                    "I2: health floor",
                )

                # --- P0.1: Complete STOP/KILL grammar on EVERY clause + tutor/coach protection + goal-then-stop ---
                c_init_stop, b_init_stop = http_json(
                    f"{base}/intent", method="POST", body={"text": "stop!", "seq": 1}
                )
                assert c_init_stop == 200 and b_init_stop.get("ok") is True

                resumes_p01 = len(st.resumes)
                acts_p01 = len(st.act_requests)
                audit91_p01_stops = [
                    "resume? stop!",
                    "no clicks",
                    "resume, now stop!",
                    "stop and go slower",
                    "resume, please stop.",
                    "resume, wait!",
                    "hey! stop",
                    "stop, do no more clicks",
                    "go slower, do nothing",
                    "show me where Save is, hands off",
                    "don't click, just coach me",
                ]
                seq_cur = 10
                for phrase in audit91_p01_stops:
                    for extra in ({}, {"mode": "reflex"}, {"forced_kind": "reflex"}):
                        seq_cur += 1
                        body_p = {"text": phrase, "seq": seq_cur, **extra}
                        c_p, b_p = http_json(f"{base}/intent", method="POST", body=body_p)
                        assert (
                            c_p == 200
                            and b_p.get("ok") is True
                            and b_p.get("kind") in ("kill", "quiet")
                            and b_p.get("paused") is True
                        ), f"Audit #91A P0.1 FAIL: {body_p!r} misrouted to {c_p} {b_p}!"
                # Tutor/coaching requests MUST NEVER be converted into executable reflexes!
                for tc_phrase, expected_kind in (
                    ("show me where Save is", "tutor"),
                    ("go slower", "coach"),
                    ("just coach me", "coach"),
                ):
                    for extra in ({"mode": "reflex"}, {"forced_kind": "reflex"}):
                        seq_cur += 1
                        body_tc = {"text": tc_phrase, "seq": seq_cur, **extra}
                        c_tc, b_tc = http_json(f"{base}/intent", method="POST", body=body_tc)
                        assert (
                            c_tc == 200
                            and b_tc.get("ok") is True
                            and b_tc.get("kind") == expected_kind
                        ), f"Audit #91A P0.1 FAIL: {body_tc!r} became {c_tc} {b_tc} instead of {expected_kind}!"
                assert len(st.resumes) == resumes_p01 and len(st.act_requests) == acts_p01, (
                    f"Audit #91A P0.1 FAIL: stop/tutor/coach leaked resume/act! res={st.resumes} acts={st.act_requests}"
                )

                # Affirmative multi-clause goals ending ", then stop." / "and then stop." MUST stay GOAL!
                for g_phrase in ("Draw a clock face, then stop.", "Paint a face and then stop."):
                    seq_cur += 1
                    c_g, b_g = http_json(
                        f"{base}/intent", method="POST", body={"text": g_phrase, "seq": seq_cur}
                    )
                    assert (
                        c_g == 200
                        and b_g.get("ok") is True
                        and b_g.get("kind") == "goal"
                        and b_g.get("mode") == "ACT"
                        and b_g.get("paused") is False
                    ), f"Audit #91A P0.1 FAIL: goal-then-stop {g_phrase!r} misclassified: {c_g} {b_g}"

                # --- P0.2: Uncertain /resume (HTTP 502 after VM secretly committed /resume!) ---
                # Part A: Compensating /pause + /release_held succeed immediately -> VM re-paused!
                seq_cur += 1
                c_sp, _ = http_json(f"{base}/intent", method="POST", body={"text": "stop!", "seq": seq_cur})
                assert c_sp == 200 and st.vm_paused is True
                _, st_pre_p02 = http_json(f"{base}/status")
                p02_resume_gen = st_pre_p02["control_gen"] + 1
                st.fail_next_resume_after_commit = True
                seq_cur += 1
                c_u1, b_u1 = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": seq_cur}
                )
                assert (
                    c_u1 == 502
                    and b_u1.get("ok") is False
                    and b_u1.get("paused") is True
                    and b_u1.get("vm_resume_ack") is False
                    and b_u1.get("vm_pause_ack") is True
                    and b_u1.get("vm_release_ack") is True
                    and b_u1.get("vm_stop_pending") is False
                    and b_u1.get("gen", 0) > p02_resume_gen
                ), f"Audit #91A P0.2 FAIL (Part A): uncertain /resume 502 did not compensate cleanly: {c_u1} {b_u1}"
                assert st.vm_paused is True, "Audit #91A P0.2 FAIL (Part A): VM left unpaused after 502!"

                # Part B: Compensating /pause fails once (503) -> retains vm_stop_pending=True until retry succeeds!
                st.fail_next_resume_after_commit = True
                st.fail_pause_remaining = 1
                seq_cur += 1
                c_u2, b_u2 = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": seq_cur}
                )
                assert (
                    c_u2 == 502
                    and b_u2.get("ok") is False
                    and b_u2.get("vm_stop_pending") is True
                ), f"Audit #91A P0.2 FAIL (Part B): vm_stop_pending not retained when compensating pause failed: {c_u2} {b_u2}"
                assert st.vm_paused is False, "I2 P0.2 Part B sanity: VM should still be unpaused before retry tick"
                # Fire retry tick while locally paused -> retries /pause + /release_held -> VM paused & pending cleared!
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 500}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: st.vm_paused is True
                    and http_json(f"{base}/status")[1].get("vm_stop_pending") is False,
                    5.0,
                    "Audit #91A P0.2 FAIL (Part B): retry tick did not confirm compensating pause & release!",
                )

                # --- P1.2: Strict /resume ack validation ---
                _, st_pre_p12 = http_json(f"{base}/status")
                bad_resume_payloads = [
                    {"ok": True, "paused": False, "stale_gen": "true"},
                    {"ok": True, "paused": False, "error": "vm_busy"},
                    {"ok": True, "paused": False, "executed": False},
                    {"ok": True, "paused": False, "min_control_gen": st_pre_p12["control_gen"] + 50},
                ]
                for bad_res in bad_resume_payloads:
                    st.resume_override_response = bad_res
                    seq_cur += 1
                    c_br, b_br = http_json(
                        f"{base}/intent", method="POST", body={"text": "resume", "seq": seq_cur}
                    )
                    assert (
                        c_br == 502
                        and b_br.get("ok") is False
                        and b_br.get("vm_resume_ack") is False
                        and b_br.get("paused") is True
                    ), f"Audit #91A P1.2 FAIL: accepted invalid /resume ack {bad_res!r}: {c_br} {b_br}"
                    assert st.vm_paused is True, f"Audit #91A P1.2 FAIL: VM unpaused after {bad_res!r}"

                # --- P0.3 (HTTP 409 compensating pause): delayed /resume superseded by STOP -> 409 + compensating pause ---
                _, st_pre_409 = http_json(f"{base}/status")
                gen_409 = st_pre_409["control_gen"] + 1
                st.delayed_resume_entered.clear()
                st.delayed_resume_release.clear()
                st.delay_resume_for_gen = gen_409
                st.delayed_resume_return_ack = True
                holder_409: Dict[str, Any] = {}
                seq_cur += 1
                seq_409 = seq_cur

                def _req_409() -> None:
                    c, b = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": "click Danger", "seq": seq_409},
                    )
                    holder_409["code"] = c
                    holder_409["body"] = b

                t_409 = threading.Thread(target=_req_409, daemon=True)
                t_409.start()
                assert st.delayed_resume_entered.wait(timeout=5.0), "I2 P0.3 409: delayed /resume did not enter"
                # Supersede with STOP while /resume is in flight -> /intent must return 409 AND compensate!
                seq_cur += 1
                c_sup_stop, b_sup_stop = http_json(
                    f"{base}/intent", method="POST", body={"text": "stop!", "seq": seq_cur}
                )
                assert c_sup_stop == 200 and b_sup_stop.get("ok") is True
                st.delayed_resume_release.set()
                t_409.join(timeout=5.0)
                assert not t_409.is_alive(), "I2 P0.3 409: superseded /intent hung!"
                assert (
                    holder_409.get("code") == 409
                    and holder_409["body"].get("ok") is False
                    and holder_409["body"].get("superseded") is True
                    and st.vm_paused is True
                ), f"Audit #91A P0.3 FAIL (409): {holder_409}, vm_paused={st.vm_paused}"

                # Non-STOP gen bump (like lease release advancing gen!) while /resume returns 200 ok=True:
                # Root MUST reject with 409 AND issue a compensating /pause + /release_held!
                _, st_pre_409b = http_json(f"{base}/status")
                gen_409b = st_pre_409b["control_gen"] + 1
                st.delayed_resume_entered.clear()
                st.delayed_resume_release.clear()
                st.delay_resume_for_gen = gen_409b
                st.delayed_resume_return_ack = True
                pauses_before_409b = len(st.pauses)
                holder_409b: Dict[str, Any] = {}
                seq_cur += 1
                seq_409b = seq_cur

                def _req_409b() -> None:
                    c, b = http_json(
                        f"{base}/intent",
                        method="POST",
                        body={"text": "click Danger 2", "seq": seq_409b},
                    )
                    holder_409b["code"] = c
                    holder_409b["body"] = b

                t_409b = threading.Thread(target=_req_409b, daemon=True)
                t_409b.start()
                assert st.delayed_resume_entered.wait(timeout=5.0), "I2 P0.3 409b: delayed /resume did not enter"
                # Bump controlGen without issuing STOP (same effect as lease release advancing gen!)
                r = ctrl.request({"type": "event", "target": "root", "name": "reset_context", "payload": {"reason": "sim_gen_bump"}})
                assert r["type"] == "result", r
                with st.lock:
                    st.vm_paused = False  # Simulate VM having unpaused on /resume(gen_409b)
                st.delayed_resume_release.set()
                t_409b.join(timeout=5.0)
                assert not t_409b.is_alive(), "I2 P0.3 409b: /intent hung!"
                assert (
                    holder_409b.get("code") == 409
                    and holder_409b["body"].get("ok") is False
                    and holder_409b["body"].get("superseded") is True
                    and holder_409b["body"].get("vm_pause_ack") is True
                    and holder_409b["body"].get("vm_release_ack") is True
                    and len(st.pauses) > pauses_before_409b
                    and st.vm_paused is True
                ), f"Audit #91A P0.3 FAIL (409b non-STOP gen bump compensating pause): {holder_409b}, vm_paused={st.vm_paused}"

                # --- P1.1: Physical lease rollback & literal Boolean stroke_complete ---
                for idx_p11, fail_mode in enumerate(
                    ("committed_slices_nonzero", "missing_held_state", "nonempty_held", "string_stroke_complete")
                ):
                    seq_cur += 1
                    c_r11, b_r11 = http_json(
                        f"{base}/intent", method="POST", body={"text": "resume", "seq": seq_cur}
                    )
                    assert c_r11 == 200 and b_r11.get("ok") is True, (c_r11, b_r11)
                    _, st_before_11 = http_json(f"{base}/status")
                    steps_before_11 = st_before_11["motor_steps"]
                    st.fail_next_act = fail_mode
                    prev_l2 = len(st.lumine_calls)
                    r = ctrl.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 600 + idx_p11}}
                    )
                    assert r["type"] == "result", r
                    wait_for(
                        lambda: len(st.lumine_calls) > prev_l2 and st.fail_next_act is None,
                        5.0,
                        f"I2 P1.1 tick ({fail_mode}) did not reach VM",
                    )
                    time.sleep(0.06)
                    _, st_after_11 = http_json(f"{base}/status")
                    assert st_after_11["lease_active"] is True, (
                        f"Audit #91A P1.1 FAIL: {fail_mode} prematurely released physical LMB lease! {st_after_11}"
                    )
                    assert st_after_11["motor_steps"] == steps_before_11, (
                        f"Audit #91A P1.1 FAIL: {fail_mode} wrongly credited StepDone! "
                        f"{steps_before_11} -> {st_after_11['motor_steps']}"
                    )
                    seq_cur += 1
                    c_s11, b_s11 = http_json(
                        f"{base}/intent", method="POST", body={"text": "stop!", "seq": seq_cur}
                    )
                    assert c_s11 == 200 and b_s11.get("ok") is True
                    _, st_cleared_11 = http_json(f"{base}/status")
                    assert st_cleared_11["lease_active"] is False

                # --- P1.4: Strictly reject non-string `text` BEFORE routing ---
                _, st_pre_p14 = http_json(f"{base}/status")
                obj_before_p14 = st_pre_p14["root_objective"]
                resumes_p14 = len(st.resumes)
                for bad_text in (None, ["stop"], {"cmd": "stop"}, 123, True):
                    seq_cur += 1
                    c_bt, b_bt = http_json(
                        f"{base}/intent", method="POST", body={"text": bad_text, "seq": seq_cur}
                    )
                    assert c_bt == 400 and b_bt.get("ok") is False, (
                        f"Audit #91A P1.4 FAIL: HTTP /intent accepted non-string text={bad_text!r}: {c_bt} {b_bt}"
                    )
                    # Also test root/voice transcript and direct root voice_intent!
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": bad_text, "seq": seq_cur + 1},
                        }
                    )
                    assert r["type"] == "result", r
                    r = ctrl.request(
                        {
                            "type": "event",
                            "target": "root",
                            "name": "voice_intent",
                            "priority": "immediate",
                            "payload": {"text": bad_text, "seq": seq_cur + 2},
                        }
                    )
                    assert r["type"] == "result", r
                    seq_cur += 2
                time.sleep(0.06)
                _, st_post_p14 = http_json(f"{base}/status")
                assert (
                    st_post_p14["root_objective"] == obj_before_p14
                    and st_post_p14["paused"] is True
                    and len(st.resumes) == resumes_p14
                ), f"Audit #91A P1.4 FAIL: non-string text mutated goal or resumed! {st_post_p14}"

                # --- P1.7: Clear cached keyframe on reset_context / gen bump / new goal & require fresh obs ---
                seq_cur += 1
                c_r17, b_r17 = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": seq_cur}
                )
                assert c_r17 == 200 and b_r17.get("ok") is True
                acts_before_17 = len(st.acts)
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 700}})
                assert r["type"] == "result", r
                wait_for(lambda: len(st.acts) > acts_before_17, 5.0, "I2 P1.7 setup tick failed")
                # Cached frame exists now (GET /frame.jpg == 200)
                with urllib.request.urlopen(f"{base}/frame.jpg", timeout=5.0) as fr_ok:
                    assert fr_ok.status == 200 and len(fr_ok.read()) == len(FAKE_JPEG_BYTES)

                # Send reset_context -> cached frame MUST be cleared (GET /frame.jpg == 503)!
                r = ctrl.request({"type": "event", "target": "root", "name": "reset_context", "payload": {"reason": "test_reset"}})
                assert r["type"] == "result", r
                time.sleep(0.05)
                c_fr_503, _ = http_json(f"{base}/frame.jpg")
                assert c_fr_503 == 503, f"Audit #91A P1.7 FAIL: reset_context did not clear cached frame ({c_fr_503})!"

                # Observe with explicit null frame MUST NOT submit to Slow Brain!
                ds_before_null = len(st.deepseek_calls)
                r = ctrl.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "null_frame_test", "frame_data_url": None},
                    }
                )
                assert r["type"] == "result", r
                time.sleep(0.06)
                assert len(st.deepseek_calls) == ds_before_null, (
                    f"Audit #91A P1.7 FAIL: null frame_data_url submitted to Slow Brain! {st.deepseek_calls}"
                )

                # New goal MUST NOT submit stale frame to Slow Brain before a fresh post-transition frame arrives!
                ds_before_goal17 = len(st.deepseek_calls)
                seq_cur += 1
                c_g17, b_g17 = http_json(
                    f"{base}/intent",
                    method="POST",
                    body={"text": "Draw a blue triangle", "seq": seq_cur},
                )
                assert c_g17 == 200 and b_g17.get("ok") is True
                time.sleep(0.06)
                assert len(st.deepseek_calls) == ds_before_goal17, (
                    f"Audit #91A P1.7 FAIL: new goal submitted stale observation before fresh frame!"
                )
                c_fr_goal_503, _ = http_json(f"{base}/frame.jpg")
                assert c_fr_goal_503 == 503, (
                    f"Audit #91A P1.7 FAIL: new goal did not clear cached frame ({c_fr_goal_503})!"
                )
                # Fresh post-transition frame_tick -> caches fresh frame AND submits to Slow Brain!
                r = ctrl.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 701}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(st.deepseek_calls) > ds_before_goal17,
                    5.0,
                    "Audit #91A P1.7 FAIL: fresh post-transition frame did not trigger Slow Brain!",
                )

                # --- P1.3: Consistent MAX_STOP_SEQ / MAX_SAFE_SEQ bounds across STOP & resume ---
                MAX_SAFE_SEQ = (2**53 - 1) - 1024
                MAX_STOP_SEQ = MAX_SAFE_SEQ - 1_048_576

                # (a) Normal STOP(N), STOP(N+5), resume(N+2) -> 409 stale_seq!
                n_norm = seq_cur + 100
                c_s1, _ = http_json(f"{base}/intent", method="POST", body={"text": "stop!", "seq": n_norm})
                c_s2, _ = http_json(f"{base}/intent", method="POST", body={"text": "stop!", "seq": n_norm + 5})
                c_r_stale, b_r_stale = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": n_norm + 2}
                )
                assert c_s1 == 200 and c_s2 == 200
                assert c_r_stale == 409 and b_r_stale.get("reason") == "stale_seq", (
                    f"Audit #91A P1.3 FAIL: STOP(N), STOP(N+5), resume(N+2) accepted stale resume! {c_r_stale} {b_r_stale}"
                )

                # (b) Near-boundary STOP(MAX_STOP_SEQ - 2), STOP(MAX_STOP_SEQ + 3), resume(MAX_STOP_SEQ) -> 409 stale_seq!
                c_sb1, _ = http_json(
                    f"{base}/intent", method="POST", body={"text": "stop!", "seq": MAX_STOP_SEQ - 2}
                )
                c_sb2, _ = http_json(
                    f"{base}/intent", method="POST", body={"text": "stop!", "seq": MAX_STOP_SEQ + 3}
                )
                c_rb_stale, b_rb_stale = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": MAX_STOP_SEQ}
                )
                assert c_sb1 == 200 and c_sb2 == 200
                assert c_rb_stale == 409 and b_rb_stale.get("reason") == "stale_seq", (
                    f"Audit #91A P1.3 FAIL: near-boundary stale resume accepted! {c_rb_stale} {b_rb_stale}"
                )

                # (c) STOP(N), resume(MAX_SAFE_SEQ - 1), seqless STOP MUST NOT lock out valid future sequences!
                c_rmax, b_rmax = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": MAX_SAFE_SEQ - 1}
                )
                assert c_rmax == 400 and b_rmax.get("reason") == "invalid_seq", (
                    f"Audit #91A P1.3 FAIL: resume(MAX_SAFE_SEQ-1) jump not rejected 400! {c_rmax} {b_rmax}"
                )
                c_sl_s, _ = http_json(f"{base}/intent", method="POST", body={"text": "stop!"})
                assert c_sl_s == 200
                _, st_after_sl = http_json(f"{base}/status")
                next_valid_seq = st_after_sl["last_intent_seq"] + 1
                assert next_valid_seq < MAX_SAFE_SEQ
                c_r_unbrick, b_r_unbrick = http_json(
                    f"{base}/intent", method="POST", body={"text": "resume", "seq": next_valid_seq}
                )
                assert c_r_unbrick == 200 and b_r_unbrick.get("ok") is True, (
                    f"Audit #91A P1.3 FAIL: valid future sequence locked out after resume(MAX_SAFE_SEQ-1)+seqless STOP! {c_r_unbrick} {b_r_unbrick}"
                )

                r = ctrl.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                assert r["type"] == "result", r
                ctrl.request({"type": "close", "timeout_ms": 2000})
            finally:
                st.delayed_resume_release.set()
                ctrl.close()
            out_m, err_m = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"Suite I2 failed ({proc.returncode}):\n{err_m}\n{out_m}"
            sum_m = json.loads(out_m)
            h_err_i2, m_err_i2 = require_summary_errors(sum_m, "Suite I2")
    finally:
        vm_srv.shutdown()
        l2_srv.shutdown()
        ds_srv.shutdown()

    # =========================================================================
    # Part I3: P1.4 — voice_bridge.py strictly rejects non-string `text`!
    # =========================================================================
    vb_proc = subprocess.Popen(
        [sys.executable, str(HERE / "voice_bridge.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert vb_proc.stdin is not None and vb_proc.stdout is not None
        bad_vb_texts: List[Any] = [None, ["stop"], {"cmd": "stop"}, 123, True]
        for idx_vb, bt in enumerate(bad_vb_texts, start=1):
            vb_proc.stdin.write(
                json.dumps({"id": idx_vb, "args": {"op": "push_transcript", "text": bt}}) + "\n"
            )
            vb_proc.stdin.flush()
            resp_line = json.loads(vb_proc.stdout.readline())
            assert (
                resp_line.get("id") == idx_vb
                and "error" in resp_line
                and "event" not in resp_line
            ), f"Audit #91A P1.4 FAIL: voice_bridge.py accepted non-string text={bt!r}: {resp_line}"
        vb_proc.stdin.close()
        vb_proc.wait(timeout=5.0)
        assert vb_proc.returncode == 0
    finally:
        if vb_proc.poll() is None:
            vb_proc.kill()

    return {
        "pass": True,
        "handler_errors": h_err_i1a + h_err_i1b + h_err_i2,
        "model_errors": m_err_i1a + m_err_i1b + m_err_i2,
        "post_kill_act_requests": (
            st_d1.post_kill_act_requests + st_d2.post_kill_act_requests + st.post_kill_act_requests
        ),
        "p0_1_all_clauses_stop_and_tutor_coach_reflex_protected": True,
        "p0_2_uncertain_resume_502_compensating_pause_and_pending_retry": True,
        "p0_3_delayed_coordinator_ack_timeout_zero_acts": True,
        "p0_3_delayed_coordinator_ack_commit_gated_acts": True,
        "p0_3_http_409_compensating_pause": True,
        "p1_1_physical_lease_committed_slices_held_and_literal_stroke_complete": True,
        "p1_2_strict_resume_ack_rejections": 4,
        "p1_3_consistent_seq_bounds_no_stale_resume_no_lockout": True,
        "p1_4_non_string_text_rejected_everywhere": True,
        "p1_7_cached_obs_cleared_and_fresh_post_transition_required": True,
    }


_DEEPSEEK_INV_VOCAB: Optional[Dict[int, str]] = None


def _decode_deepseek_ids(token_ids: List[int]) -> str:
    global _DEEPSEEK_INV_VOCAB
    if _DEEPSEEK_INV_VOCAB is None:
        tok_data = json.loads(DEEPSEEK_TOK.read_text(encoding="utf-8"))
        vocab = tok_data.get("model", {}).get("vocab", {})
        inv: Dict[int, str] = {int(v): str(k) for k, v in vocab.items()}
        for added in tok_data.get("added_tokens", []):
            if isinstance(added, dict) and "id" in added and "content" in added:
                inv[int(added["id"])] = str(added["content"])
        _DEEPSEEK_INV_VOCAB = inv
    pieces = [_DEEPSEEK_INV_VOCAB.get(int(tid), "") for tid in token_ids]
    return "".join(pieces).replace("\u0120", " ").replace("\u010a", "\n")


def run_suite_j(
    lumine_enc: Dict[str, List[int]],
    deepseek_enc: Dict[str, List[int]],
    lumine_move: str,
    lumine_hold_lb: str,
    deepseek_valid_geom: str,
    deepseek_done_false: str,
    deepseek_act_complete_true: str,
    deepseek_quiet_complete_true: str,
    deepseek_complete_reply: str,
    deepseek_double_handoff: str,
) -> Dict[str, Any]:
    """Suite J — Audit #92A/#93A/#94A hardening, parity, and fail-closed regression suite."""
    total_handler_errors = 0
    total_model_errors = 0
    total_post_kill_acts = 0

    # Audit #94A P2: Initialize EVERY Suite J report field to False and compute it strictly from
    # measured boolean case outcomes (ZERO hardcoded literal True!).
    suite_j_checks: Dict[str, bool] = {
        "p0_1a_cold_stop_emergency_no_health_gen12": False,
        "p0_1b_pending_stop_retry_without_health": False,
        "p0_1c_legacy_vm_stale_gen_escalation_no_health": False,
        "p0_2_emergency_grammar_parity_all_modes": False,
        "p0_5_plain_resume_and_goal_require_verified_release_and_strict_acks": False,
        "p1_4_new_goal_reconciles_and_releases_held_lmb": False,
        "p1_5_strict_act_ack_fail_closed_all_4_conditions": False,
        "p1_6_strict_frame_gen_observe_now_and_reset_context": False,
        "p1_7_mock_strict_after_pause_and_kill_active_accounting": False,
        "p1_8_voice_bridge_monotonic_http_confirm_and_pending_resume_ttl": False,
        "audit93a_p0_11_shared_emergency_stop_grammar_and_pivots": False,
        "audit93a_p0_12_voice_bridge_immediate_stop_and_resume_fence": False,
        "audit93a_p0_13_strict_act_exact_slices_gen_and_held_state": False,
        "audit93a_p0_14_done_quiet_contradiction_and_post_vm_ack_commit": False,
        "audit93a_p1_exact_frame_gen_equality_and_provenance": False,
        "audit93a_p1_authenticated_vm_startup_token_forwarding": False,
        "audit94a_p0_01_urgent_polite_stop_grammar_3way_parity": False,
        "audit94a_p0_02_explicit_emergency_flag_preserved_and_acked": False,
        "audit94a_p1_01_ts_cursor_unknown_until_verified_vm_evidence": False,
        "audit94a_p1_10_symmetric_contradictory_completion_rejected": False,
        "audit94a_p1_11_compensating_stop_outcome_and_paused_state": False,
        "audit94a_p0_stay_paused_and_bridge_parity_and_timeout_400": False,
        "audit94a_p0_false_stop_ack_intervening_resume_full_tx_retry": False,
        "audit94a_p0_inflight_resume_vs_stop_seq_and_reconcile_fence": False,
        "audit94a_p0_stale_async_resume_compensated_on_reset": False,
        "audit94a_p0_act_ack_consistency_and_safe_release_recovery": False,
        "audit94a_p0_stale_obs_and_duplicate_handoff_cannot_commit_done": False,
        "audit94a_p1_mock_vm_resume_rejects_held_inputs": False,
    }

    # =========================================================================
    # J1 (P0 #1a): Cold STOP against VM gen 12 + held LMB while /health is 503 FOREVER
    # =========================================================================
    st1 = MockState()
    st1.vm_min_control_gen = 12
    st1.vm_paused = False
    st1.vm_held = ["LMB"]
    st1.health_fail_remaining = 1000  # /health unavailable FOREVER!

    vm_s1, vm_u1 = start_vm_server(st1)
    l2_s1, l2_u1 = start_lumine_server(st1, lumine_enc, [lumine_move])
    ds_s1, ds_u1 = start_deepseek_server(st1, deepseek_enc, [deepseek_valid_geom])
    port1 = pick_free_port()
    base1 = f"http://127.0.0.1:{port1}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j1-") as td1:
            tmp1 = pathlib.Path(td1)
            cfg1 = tmp1 / "suite_j1.json"
            sock1 = tmp1 / "control.sock"
            cfg1.write_text(
                json.dumps(build_cfg(tmp1 / "run", vm_u1, l2_u1, ds_u1, auto_tick_ms=35, keyframe_every=1000), indent=2)
            )
            proc1 = subprocess.Popen(
                [str(AFFORDANCE_BIN), "serve", str(cfg1), "--listen", f"127.0.0.1:{port1}", "--control", str(sock1)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ctrl1 = ControlClient(sock1)
            try:
                wait_running(ctrl1)
                wait_for(lambda: st1.health_checks >= 2, 5.0, "J1: initial /health 503 probes")
                c_s1, b_s1 = http_json(f"{base1}/intent", method="POST", body={"text": "stop!", "seq": 1})
                assert (
                    c_s1 == 200
                    and b_s1.get("ok") is True
                    and b_s1.get("paused") is True
                    and b_s1.get("vm_pause_ack") is True
                    and b_s1.get("vm_release_ack") is True
                    and b_s1.get("vm_stop_pending") is False
                    and b_s1.get("gen", 0) >= 13
                ), f"Audit #92A P0 #1a FAIL: cold STOP under /health 503 did not succeed immediately! {c_s1} {b_s1}"
                assert st1.vm_paused is True and st1.vm_held == [] and st1.vm_min_control_gen >= 13, (
                    f"Audit #92A P0 #1a FAIL: VM still active or LMB held! paused={st1.vm_paused} held={st1.vm_held} min={st1.vm_min_control_gen}"
                )
                assert any(p["payload"].get("emergency") is True for p in st1.pauses), (
                    f"Audit #92A P0 #1a FAIL: /pause missing emergency:true! {st1.pauses}"
                )
                assert any(r["payload"].get("emergency") is True and r["payload"].get("control_gen", 0) >= 13 for r in st1.release_helds), (
                    f"Audit #92A P0 #1a FAIL: /release_held missing emergency:true or adopted gen >= 13! {st1.release_helds}"
                )
                _, st1_status = http_json(f"{base1}/status")
                assert st1_status["control_gen"] >= 13 and st1_status["paused"] is True and st1_status["vm_stop_pending"] is False, (
                    f"Audit #92A P0 #1a FAIL: Coordinator did not adopt VM returned gen >= 13! {st1_status}"
                )
                assert len(st1.act_requests) == 0, f"J1 FAIL: /act leaked! {st1.act_requests}"
                ctrl1.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl1.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl1.close()
            out1, err1 = proc1.communicate(timeout=15)
            assert proc1.returncode == 0, f"J1 failed rc={proc1.returncode} stderr={err1}"
            h1, m1 = require_summary_errors(json.loads(out1), "Suite J1")
            total_handler_errors += h1
            total_model_errors += m1
            total_post_kill_acts += st1.post_kill_act_requests
            suite_j_checks["p0_1a_cold_stop_emergency_no_health_gen12"] = bool(
                c_s1 == 200
                and b_s1.get("ok") is True
                and b_s1.get("vm_pause_ack") is True
                and b_s1.get("vm_release_ack") is True
                and b_s1.get("vm_stop_pending") is False
                and st1.vm_paused is True
                and st1.vm_held == []
                and st1.vm_min_control_gen >= 13
                and len(st1.act_requests) == 0
                and proc1.returncode == 0
                and h1 == 0
                and m1 == 0
            )
    finally:
        vm_s1.shutdown()
        l2_s1.shutdown()
        ds_s1.shutdown()

    # =========================================================================
    # J2 (P0 #1b): Pending STOP retries recover WITHOUT /health (still 503 FOREVER!)
    # =========================================================================
    st2 = MockState()
    st2.vm_min_control_gen = 12
    st2.vm_paused = False
    st2.vm_held = ["LMB"]
    st2.health_fail_remaining = 1000  # /health stays 503 FOREVER!
    st2.fail_pause_remaining = 100    # Initial cold STOP gets /pause 503 -> vm_stop_pending=True

    vm_s2, vm_u2 = start_vm_server(st2)
    l2_s2, l2_u2 = start_lumine_server(st2, lumine_enc, [lumine_move])
    ds_s2, ds_u2 = start_deepseek_server(st2, deepseek_enc, [deepseek_valid_geom])
    port2 = pick_free_port()
    base2 = f"http://127.0.0.1:{port2}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j2-") as td2:
            tmp2 = pathlib.Path(td2)
            cfg2 = tmp2 / "suite_j2.json"
            sock2 = tmp2 / "control.sock"
            cfg2.write_text(
                json.dumps(build_cfg(tmp2 / "run", vm_u2, l2_u2, ds_u2, auto_tick_ms=35, keyframe_every=1000), indent=2)
            )
            proc2 = subprocess.Popen(
                [str(AFFORDANCE_BIN), "serve", str(cfg2), "--listen", f"127.0.0.1:{port2}", "--control", str(sock2)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ctrl2 = ControlClient(sock2)
            try:
                wait_running(ctrl2)
                wait_for(lambda: st2.health_checks >= 2, 5.0, "J2: initial /health 503 probes")
                c_s2, b_s2 = http_json(f"{base2}/intent", method="POST", body={"text": "stop!", "seq": 1})
                assert c_s2 == 502 and b_s2.get("vm_stop_pending") is True and st2.vm_paused is False, (
                    f"J2 setup: expected 502 pending stop when /pause 503: {c_s2} {b_s2}"
                )
                # Recover ONLY /pause (leave /health failing 503 FOREVER!) -> retryPendingVmStop MUST succeed!
                with st2.lock:
                    st2.fail_pause_remaining = 0
                wait_for(
                    lambda: st2.vm_paused is True
                    and st2.vm_held == []
                    and st2.vm_min_control_gen >= 13
                    and http_json(f"{base2}/status")[1].get("vm_stop_pending") is False,
                    5.0,
                    "Audit #92A P0 #1b FAIL: pending STOP retry stalled while /health remained 503!",
                )
                _, st2_status = http_json(f"{base2}/status")
                assert st2_status["control_gen"] >= 13 and st2.health_fail_remaining > 500, (
                    f"Audit #92A P0 #1b FAIL: unexpected retry state: {st2_status} health_rem={st2.health_fail_remaining}"
                )
                ctrl2.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl2.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl2.close()
            out2, err2 = proc2.communicate(timeout=15)
            assert proc2.returncode == 0, f"J2 failed rc={proc2.returncode} stderr={err2}"
            h2, m2 = require_summary_errors(json.loads(out2), "Suite J2")
            total_handler_errors += h2
            total_model_errors += m2
            total_post_kill_acts += st2.post_kill_act_requests
            suite_j_checks["p0_1b_pending_stop_retry_without_health"] = bool(
                c_s2 == 502
                and b_s2.get("vm_stop_pending") is True
                and st2.vm_paused is True
                and st2.vm_held == []
                and st2.vm_min_control_gen >= 13
                and st2_status["vm_stop_pending"] is False
                and st2.health_fail_remaining > 500
                and proc2.returncode == 0
                and h2 == 0
                and m2 == 0
            )
    finally:
        vm_s2.shutdown()
        l2_s2.shutdown()
        ds_s2.shutdown()

    # =========================================================================
    # J3 (P0 #1c): Legacy VM (ignores emergency:true, returns stale_gen + min_control_gen:12)
    #              while /health returns 503 FOREVER -> escalates gen -> 13 and succeeds!
    # =========================================================================
    st3 = MockState()
    st3.vm_min_control_gen = 12
    st3.vm_paused = False
    st3.vm_held = ["LMB"]
    st3.ignore_emergency_pause = True
    st3.health_fail_remaining = 1000

    vm_s3, vm_u3 = start_vm_server(st3)
    l2_s3, l2_u3 = start_lumine_server(st3, lumine_enc, [lumine_move])
    ds_s3, ds_u3 = start_deepseek_server(st3, deepseek_enc, [deepseek_valid_geom])
    port3 = pick_free_port()
    base3 = f"http://127.0.0.1:{port3}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j3-") as td3:
            tmp3 = pathlib.Path(td3)
            cfg3 = tmp3 / "suite_j3.json"
            sock3 = tmp3 / "control.sock"
            cfg3.write_text(
                json.dumps(build_cfg(tmp3 / "run", vm_u3, l2_u3, ds_u3, auto_tick_ms=0, keyframe_every=1000), indent=2)
            )
            proc3 = subprocess.Popen(
                [str(AFFORDANCE_BIN), "serve", str(cfg3), "--listen", f"127.0.0.1:{port3}", "--control", str(sock3)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ctrl3 = ControlClient(sock3)
            try:
                wait_running(ctrl3)
                c_s3, b_s3 = http_json(f"{base3}/intent", method="POST", body={"text": "stop!", "seq": 1})
                assert (
                    c_s3 == 200
                    and b_s3.get("ok") is True
                    and b_s3.get("gen", 0) >= 13
                    and st3.vm_paused is True
                    and st3.vm_held == []
                ), f"Audit #92A P0 #1c FAIL: legacy stale_gen escalation failed! {c_s3} {b_s3}"
                ctrl3.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl3.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl3.close()
            out3, err3 = proc3.communicate(timeout=15)
            assert proc3.returncode == 0, f"J3 failed rc={proc3.returncode} stderr={err3}"
            h3, m3 = require_summary_errors(json.loads(out3), "Suite J3")
            total_handler_errors += h3
            total_model_errors += m3
            total_post_kill_acts += st3.post_kill_act_requests
            suite_j_checks["p0_1c_legacy_vm_stale_gen_escalation_no_health"] = bool(
                c_s3 == 200
                and b_s3.get("ok") is True
                and b_s3.get("gen", 0) >= 13
                and st3.vm_paused is True
                and st3.vm_held == []
                and proc3.returncode == 0
                and h3 == 0
                and m3 == 0
            )
    finally:
        vm_s3.shutdown()
        l2_s3.shutdown()
        ds_s3.shutdown()

    # =========================================================================
    # J4 (P0 #2) + J5 (P1 #4) + J6 (P1 #5)
    # =========================================================================
    st4 = MockState()
    st4.vm_min_control_gen = 5
    st4.vm_paused = False

    vm_s4, vm_u4 = start_vm_server(st4)
    l2_s4, l2_u4 = start_lumine_server(
        st4,
        lumine_enc,
        [lumine_hold_lb] * 32 + [lumine_move] * 8,
    )
    ds_s4, ds_u4 = start_deepseek_server(st4, deepseek_enc, [deepseek_valid_geom] * 12)
    port4 = pick_free_port()
    base4 = f"http://127.0.0.1:{port4}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j4-") as td4:
            tmp4 = pathlib.Path(td4)
            cfg4 = tmp4 / "suite_j4.json"
            sock4 = tmp4 / "control.sock"
            cfg4.write_text(
                json.dumps(build_cfg(tmp4 / "run", vm_u4, l2_u4, ds_u4, auto_tick_ms=0, keyframe_every=1000), indent=2)
            )
            proc4 = subprocess.Popen(
                [str(AFFORDANCE_BIN), "serve", str(cfg4), "--listen", f"127.0.0.1:{port4}", "--control", str(sock4)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ctrl4 = ControlClient(sock4)
            try:
                wait_running(ctrl4)
                wait_for(lambda: http_json(f"{base4}/status")[1].get("control_gen", 0) >= 5, 5.0, "J4: health floor")

                # Audit #94A P1-01: Cursor MUST initialize to null (unknown) before any verified VM step!
                _, st4_startup = http_json(f"{base4}/status")
                j4_init_cursor_null = st4_startup.get("cursor_norm") is None
                assert j4_init_cursor_null, (
                    f"Audit #94A P1-01 FAIL: fabricated non-null initial cursor_norm={st4_startup.get('cursor_norm')!r}!"
                )

                # --- J4 (P0 #2 + Audit #93A P0-11 + Audit #94A P0-01 & P0-02):
                #     Unified Emergency Kill Grammar Parity (Python + voice_bridge + TS + Forced Modes) ---
                sys.path.insert(0, str(HERE))
                sys.path.insert(0, str(HERE))
                from voice_intent_stream import is_emergency_kill as py_is_emergency_kill
                from voice_intent_stream import route_live_intent as py_route_live_intent
                import voice_bridge as vb_mod

                audit92_py_kill_phrases = [
                    "resume then stop",
                    "resume and then stop",
                    "resume then pause",
                    "resume then wait",
                    "oops stop",
                    "oops, stop",
                    "no drags",
                    "no drag",
                    "no actions",
                    "no action",
                    "no input",
                    "no inputs",
                    "resume, please stop",
                ]
                audit94_urgent_stop_phrases = [
                    "emergency stop",
                    "immediately stop",
                    "I said stop",
                    "you must stop",
                    "I'd like you to pause",
                    "I\u2019d like you to pause",
                    "you can stop now",
                    "please stop now",
                    "stop right now",
                    "halt immediately",
                    "e-stop",
                    "I told you to stop",
                    "let's stop",
                    "resume emergency stop",
                    "resume I'd like you to pause",
                    "go slower stop right now",
                    "go slower halt immediately",
                ]
                for phrase in audit92_py_kill_phrases + audit94_urgent_stop_phrases:
                    py_res = py_route_live_intent(phrase)
                    vb_res = vb_mod.classify_emergency_text(phrase)
                    assert py_res is not None and py_res.kind == "kill" and py_is_emergency_kill(phrase), (
                        f"Audit #92A/#94A P0-01 Python FAIL: {phrase!r} -> {py_res}"
                    )
                    assert vb_res == "kill", (
                        f"Audit #94A P0-01 voice_bridge parity FAIL: {phrase!r} -> {vb_res!r}"
                    )
                # Positive non-regression across Python + voice_bridge: "click the Stop button" stays goal/None!
                r_py_stop_btn = py_route_live_intent("click the Stop button")
                assert (
                    r_py_stop_btn is not None
                    and r_py_stop_btn.kind == "goal"
                    and vb_mod.classify_emergency_text("click the Stop button") is None
                ), f"Audit #94A P0-01 false-positive on UI Stop button: py={r_py_stop_btn}"

                audit92_tsx_kill_phrases = audit92_py_kill_phrases + [
                    "resume please stop",
                    "resume stop",
                    "can you please stop",
                    "could you stop please",
                    # Audit #93A P0-11: Modal/polite/request emergency STOP parity across ALL modes!
                    "I need you to stop",
                    "I want you to stop clicking",
                    "Kindly stop",
                    "please kindly stop",
                    "I would like you to pause",
                    "hey, kindly stop clicking",
                    "resume, I need you to stop",
                    "go slower, kindly stop",
                    "don't stop, freeze",
                    "don't stop, don't click",
                ] + audit94_urgent_stop_phrases
                audit92_tsx_stop_or_quiet_phrases = [
                    "resume, wait quietly",
                    "resume wait quietly",
                    "resume, I'll take over",
                    "resume I'll take over",
                    "I need you to wait quietly",
                    "kindly stay quiet",
                    "I'd like you to wait quietly",
                ]

                c_s0, _ = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": 1})
                assert c_s0 == 200
                resumes_before_j4 = len(st4.resumes)
                acts_before_j4 = len(st4.act_requests)
                seq_j = 10
                http_kill_checked = 0
                for phrase in audit92_tsx_kill_phrases:
                    for extra in (
                        {},
                        {"mode": "reflex"},
                        {"forced_kind": "reflex"},
                        {"forced_kind": "resume"},
                        {"forced_kind": "goal"},
                    ):
                        seq_j += 1
                        body_j = {"text": phrase, "seq": seq_j, **extra}
                        c_k, b_k = http_json(f"{base4}/intent", method="POST", body=body_j)
                        assert (
                            c_k == 200
                            and b_k.get("ok") is True
                            and b_k.get("kind") == "kill"
                            and b_k.get("paused") is True
                            and b_k.get("mode") == "QUIET_HOLD"
                        ), f"Audit #92A/#94A P0-01 TS HTTP KILL FAIL: {body_j!r} -> {c_k} {b_k}"
                        http_kill_checked += 1
                http_quiet_checked = 0
                for phrase in audit92_tsx_stop_or_quiet_phrases:
                    for extra in (
                        {},
                        {"mode": "reflex"},
                        {"forced_kind": "reflex"},
                        {"forced_kind": "resume"},
                        {"forced_kind": "goal"},
                    ):
                        seq_j += 1
                        body_j = {"text": phrase, "seq": seq_j, **extra}
                        c_q, b_q = http_json(f"{base4}/intent", method="POST", body=body_j)
                        assert (
                            c_q == 200
                            and b_q.get("ok") is True
                            and b_q.get("kind") in ("kill", "quiet")
                            and b_q.get("paused") is True
                            and b_q.get("mode") == "QUIET_HOLD"
                        ), f"Audit #92A P0.2 TS HTTP QUIET/KILL FAIL: {body_j!r} -> {c_q} {b_q}"
                        http_quiet_checked += 1

                # Audit #94A P0-02 (Coordinator direct HTTP /intent & root/voice): explicit `emergency: true`
                # MUST force `kill`/`quiet` even when text="resume", forced_kind="resume", or text is omitted!
                coord_p02_cases = [
                    {"text": "resume", "emergency": True},
                    {"text": "resume", "forced_kind": "resume", "emergency": True},
                    {"text": "resume", "mode": "reflex", "emergency": True},
                    {"emergency": True},
                ]
                coord_p02_ok = True
                for em_body in coord_p02_cases:
                    seq_j += 1
                    c_em, b_em = http_json(f"{base4}/intent", method="POST", body={**em_body, "seq": seq_j})
                    ok_em = bool(
                        c_em == 200
                        and b_em.get("ok") is True
                        and b_em.get("kind") == "kill"
                        and b_em.get("paused") is True
                        and b_em.get("mode") == "QUIET_HOLD"
                    )
                    coord_p02_ok = coord_p02_ok and ok_em
                    assert ok_em, f"Audit #94A P0-02 Coordinator HTTP FAIL: {em_body!r} -> {c_em} {b_em}"

                # Also verify via root/voice transcript with mode="reflex" (including Audit #94A P0-01 & P0-02)
                _, st_j4_pre_voice = http_json(f"{base4}/status")
                aborts_before_voice_j4 = len(st_j4_pre_voice["motor_aborts"])
                voice_j4_start = seq_j + 1
                voice_j4_phrases = [
                    ("resume please stop", ("kill",), {}),
                    ("resume stop", ("kill",), {}),
                    ("can you please stop", ("kill",), {}),
                    ("could you stop please", ("kill",), {}),
                    ("resume then stop", ("kill",), {}),
                    ("resume, wait quietly", ("kill", "quiet"), {}),
                    ("resume, I'll take over", ("kill", "quiet"), {}),
                    ("no drag", ("kill",), {}),
                    ("resume, please stop", ("kill",), {}),
                    ("I need you to stop", ("kill",), {}),
                    ("I want you to stop clicking", ("kill",), {}),
                    ("Kindly stop", ("kill",), {}),
                    ("I would like you to pause", ("kill",), {}),
                    ("don't stop, freeze", ("kill",), {}),
                    ("emergency stop", ("kill",), {}),
                    ("immediately stop", ("kill",), {}),
                    ("I said stop", ("kill",), {}),
                    ("you must stop", ("kill",), {}),
                    ("I'd like you to pause", ("kill",), {}),
                    ("you can stop now", ("kill",), {}),
                    ("please stop now", ("kill",), {}),
                    ("stop right now", ("kill",), {}),
                    ("halt immediately", ("kill",), {}),
                    ("resume", ("kill",), {"emergency": True}),
                ]
                voice_j4_expected: Dict[int, Tuple[str, ...]] = {}
                for phrase, allowed_kinds, extra_v in voice_j4_phrases:
                    seq_j += 1
                    voice_j4_expected[seq_j] = allowed_kinds
                    r = ctrl4.request(
                        {
                            "type": "event",
                            "target": "root/voice",
                            "name": "transcript",
                            "priority": "immediate",
                            "payload": {"text": phrase, "mode": "reflex", "seq": seq_j, **extra_v},
                        }
                    )
                    assert r["type"] == "result", r
                wait_for(
                    lambda: (
                        http_json(f"{base4}/status")[1].get("last_intent_seq") == seq_j
                        and len(http_json(f"{base4}/status")[1].get("motor_aborts", []))
                        >= aborts_before_voice_j4 + len(voice_j4_phrases)
                    ),
                    5.0,
                    "J4: root/voice emergency kill/quiet phrases/aborts did not settle",
                )
                _, st_j4 = http_json(f"{base4}/status")
                voice_j4_all_ok = True
                for s_chk in range(voice_j4_start, seq_j + 1):
                    matches = [x for x in st_j4["interrupt_log"] if x.get("seq") == s_chk]
                    ok_v = bool(matches and matches[0]["kind"] in voice_j4_expected[s_chk])
                    voice_j4_all_ok = voice_j4_all_ok and ok_v
                    assert ok_v, (
                        f"Audit #92A/#94A TS voice FAIL: seq={s_chk} expected {voice_j4_expected[s_chk]}, got {matches}"
                    )
                j4_zero_leaks = bool(len(st4.resumes) == resumes_before_j4 and len(st4.act_requests) == acts_before_j4)
                assert j4_zero_leaks, (
                    f"Audit #92A/#94A FAIL: emergency kill/quiet leaked resume/act! res={st4.resumes} acts={st4.act_requests}"
                )
                # Let async voice_j4 aborts settle, then sync-fence via HTTP STOP before testing pivots!
                time.sleep(0.1)
                seq_j += 1
                c_sync_j4p, b_sync_j4p = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                assert c_sync_j4p == 200 and b_sync_j4p.get("ok") is True, (c_sync_j4p, b_sync_j4p)

                # Audit #93A P0-11: Preserve genuine task pivots AND negated-stop continuations!
                pivots_ok = True
                for pivot_phrase in (
                    "stop drawing and open Chrome",
                    "I want you to stop drawing and open Chrome",
                ):
                    seq_j += 1
                    c_piv, b_piv = http_json(
                        f"{base4}/intent", method="POST", body={"text": pivot_phrase, "seq": seq_j}
                    )
                    ok_p = bool(
                        c_piv == 200
                        and b_piv.get("ok") is True
                        and b_piv.get("kind") == "goal"
                        and b_piv.get("paused") is False
                        and b_piv.get("mode") == "ACT"
                    )
                    pivots_ok = pivots_ok and ok_p
                    assert ok_p, f"Audit #93A P0-11 FAIL: genuine pivot {pivot_phrase!r} misclassified! {c_piv} {b_piv}"
                conts_ok = True
                for cont_phrase in ("don't stop", "please don't stop", "do not stop", "don't stop now"):
                    seq_j += 1
                    c_sp_c, _ = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                    assert c_sp_c == 200
                    seq_j += 1
                    c_cont, b_cont = http_json(
                        f"{base4}/intent", method="POST", body={"text": cont_phrase, "seq": seq_j}
                    )
                    ok_c = bool(
                        c_cont == 200
                        and b_cont.get("ok") is True
                        and b_cont.get("kind") == "resume"
                        and b_cont.get("paused") is False
                        and b_cont.get("mode") == "ACT"
                    )
                    conts_ok = conts_ok and ok_c
                    assert ok_c, f"Audit #93A P0-11 FAIL: continuation {cont_phrase!r} misclassified as kill! {c_cont} {b_cont}"
                seq_j += 1
                c_sync_j5, b_sync_j5 = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                assert c_sync_j5 == 200 and b_sync_j5.get("ok") is True, (c_sync_j5, b_sync_j5)

                suite_j_checks["p0_2_emergency_grammar_parity_all_modes"] = bool(
                    http_kill_checked == len(audit92_tsx_kill_phrases) * 5
                    and http_quiet_checked == len(audit92_tsx_stop_or_quiet_phrases) * 5
                    and voice_j4_all_ok
                    and j4_zero_leaks
                )
                suite_j_checks["audit93a_p0_11_shared_emergency_stop_grammar_and_pivots"] = bool(
                    suite_j_checks["p0_2_emergency_grammar_parity_all_modes"] and pivots_ok and conts_ok
                )
                suite_j_checks["audit94a_p0_01_urgent_polite_stop_grammar_3way_parity"] = bool(
                    suite_j_checks["audit93a_p0_11_shared_emergency_stop_grammar_and_pivots"]
                    and len(audit94_urgent_stop_phrases) >= 10
                    and r_py_stop_btn is not None
                    and r_py_stop_btn.kind == "goal"
                )

                # --- J5 (P1 #4): New goals MUST NOT inherit held:["LMB"] from /resume! ---
                # Case A: VM /resume reports held:["LMB"], lmb_held:true -> TS forces /release_held
                #         and verifies empty held state BEFORE committing the new goal!
                with st4.lock:
                    st4.vm_held = ["LMB"]
                rels_before_j5a = len(st4.release_helds)
                seq_j += 1
                c_g5a, b_g5a = http_json(
                    f"{base4}/intent", method="POST", body={"text": "Open Calculator cleanly", "seq": seq_j}
                )
                assert (
                    c_g5a == 200
                    and b_g5a.get("ok") is True
                    and b_g5a.get("mode") == "ACT"
                    and b_g5a.get("paused") is False
                    and len(st4.release_helds) > rels_before_j5a
                    and st4.vm_held == []
                ), f"Audit #92A P1 #4 FAIL (Case A): new goal did not release held LMB! {c_g5a} {b_g5a} held={st4.vm_held}"
                _, st_j5a = http_json(f"{base4}/status")
                assert (
                    st_j5a["root_objective"] == "Open Calculator cleanly"
                    and st_j5a["lease_active"] is False
                ), f"Audit #92A P1 #4 FAIL (Case A status): {st_j5a}"

                # Cases B/C/D: /resume reports held:["LMB"], and /release_held FAILS (503, still held,
                # or release_fault:true) -> TS MUST FAIL CLOSED (502, paused=True, goal NOT committed)!
                for case_name, setup_fn in (
                    ("release_503", lambda: setattr(st4, "fail_next_release_held", True)),
                    (
                        "release_still_held",
                        lambda: setattr(
                            st4,
                            "release_held_override_response",
                            {"ok": True, "released": True, "stale_gen": False, "lmb_held": True, "held": ["LMB"]},
                        ),
                    ),
                    (
                        "release_fault_true",
                        lambda: setattr(
                            st4,
                            "release_held_override_response",
                            {"ok": True, "released": True, "stale_gen": False, "release_fault": True, "lmb_held": False, "held": []},
                        ),
                    ),
                ):
                    seq_j += 1
                    c_sp5, _ = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                    assert c_sp5 == 200
                    with st4.lock:
                        st4.vm_held = ["LMB"]
                        setup_fn()
                    acts_before_case = len(st4.act_requests)
                    seq_j += 1
                    c_g5f, b_g5f = http_json(
                        f"{base4}/intent",
                        method="POST",
                        body={"text": f"Rejected goal {case_name}", "seq": seq_j},
                    )
                    assert (
                        c_g5f == 502
                        and b_g5f.get("ok") is False
                        and b_g5f.get("paused") is True
                        and b_g5f.get("mode") == "QUIET_HOLD"
                        and b_g5f.get("reason") == "vm_release_held_failed"
                    ), f"Audit #92A P1 #4 FAIL ({case_name}): accepted goal despite failed LMB release! {c_g5f} {b_g5f}"
                    _, st_j5f = http_json(f"{base4}/status")
                    assert (
                        st_j5f["root_objective"] == "Open Calculator cleanly"
                        and st_j5f["paused"] is True
                        and st4.vm_paused is True
                        and len(st4.act_requests) == acts_before_case
                    ), f"Audit #92A P1 #4 FAIL ({case_name}): rejected goal leaked objective/act! {st_j5f}"
                    with st4.lock:
                        st4.vm_held = []
                suite_j_checks["p1_4_new_goal_reconciles_and_releases_held_lmb"] = bool(
                    c_g5a == 200
                    and st_j5a["root_objective"] == "Open Calculator cleanly"
                    and st_j5a["lease_active"] is False
                    and c_g5f == 502
                    and st_j5f["root_objective"] == "Open Calculator cleanly"
                    and st_j5f["paused"] is True
                )

                # --- J5b (Audit #92A P0.5): PLAIN /resume (NOT just new_goal!) with held LMB/RMB/ctrl
                # MUST require verified `/release_held` BEFORE `canAct` can become true, and strict ack
                # schema checks reject contradictory /resume and /pause payloads! ---
                for held_inputs in (["LMB"], ["RMB"], ["ctrl"]):
                    seq_j += 1
                    c_sp_r, _ = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                    assert c_sp_r == 200
                    with st4.lock:
                        st4.vm_held = list(held_inputs)
                    rels_before_pr = len(st4.release_helds)
                    seq_j += 1
                    c_pr_ok, b_pr_ok = http_json(f"{base4}/intent", method="POST", body={"text": "resume", "seq": seq_j})
                    assert (
                        c_pr_ok == 200
                        and b_pr_ok.get("ok") is True
                        and b_pr_ok.get("paused") is False
                        and len(st4.release_helds) > rels_before_pr
                        and st4.vm_held == []
                    ), f"Audit #92A P0.5 FAIL (plain resume held={held_inputs}): did not clear via /release_held! {c_pr_ok} {b_pr_ok}"

                # Plain resume when /release_held FAILS -> MUST fail closed (502, paused=True, VM re-paused)!
                for rel_fail_label, rel_setup in (
                    ("plain_resume_rel_503", lambda: setattr(st4, "fail_next_release_held", True)),
                    (
                        "plain_resume_rel_still_held",
                        lambda: setattr(
                            st4,
                            "release_held_override_response",
                            {"ok": True, "released": True, "stale_gen": False, "lmb_held": True, "held": ["LMB"]},
                        ),
                    ),
                    (
                        "plain_resume_rel_fault",
                        lambda: setattr(
                            st4,
                            "release_held_override_response",
                            {"ok": True, "released": True, "stale_gen": False, "release_fault": True, "lmb_held": False, "held": []},
                        ),
                    ),
                ):
                    seq_j += 1
                    assert http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})[0] == 200
                    with st4.lock:
                        st4.vm_held = ["LMB"]
                        rel_setup()
                    acts_b_pr = len(st4.act_requests)
                    seq_j += 1
                    c_prf, b_prf = http_json(f"{base4}/intent", method="POST", body={"text": "resume", "seq": seq_j})
                    assert (
                        c_prf == 502
                        and b_prf.get("ok") is False
                        and b_prf.get("paused") is True
                        and b_prf.get("reason") == "vm_release_held_failed"
                        and st4.vm_paused is True
                        and len(st4.act_requests) == acts_b_pr
                    ), f"Audit #92A P0.5 FAIL ({rel_fail_label}): plain resume succeeded with held LMB! {c_prf} {b_prf}"
                    with st4.lock:
                        st4.vm_held = []

                # Strict /resume ack schema rejections (stale_gen:"true", partial:"true", executed:false,
                # release_fault:true, non-empty errors, contradictory released:true + held:["LMB"])
                for r_label, bad_res_ack in (
                    ("resume_str_stale_gen", {"ok": True, "paused": False, "stale_gen": "true", "held": [], "lmb_held": False}),
                    ("resume_str_partial", {"ok": True, "paused": False, "partial": "true", "held": [], "lmb_held": False}),
                    ("resume_executed_false", {"ok": True, "paused": False, "executed": False, "held": [], "lmb_held": False}),
                    ("resume_release_fault", {"ok": True, "paused": False, "release_fault": True, "held": [], "lmb_held": False}),
                    ("resume_errors_nonempty", {"ok": True, "paused": False, "errors": ["fault"], "held": [], "lmb_held": False}),
                    ("resume_contradictory_rel_held", {"ok": True, "paused": False, "released": True, "held": ["LMB"], "lmb_held": True}),
                ):
                    with st4.lock:
                        st4.resume_override_response = bad_res_ack
                    seq_j += 1
                    c_br, b_br = http_json(f"{base4}/intent", method="POST", body={"text": "resume", "seq": seq_j})
                    assert (
                        c_br == 502
                        and b_br.get("ok") is False
                        and b_br.get("paused") is True
                        and st4.vm_paused is True
                    ), f"Audit #92A P0.5 FAIL ({r_label}): accepted malformed /resume ack! {c_br} {b_br}"

                # Strict /pause ack schema rejection: contradictory released:true + held:["LMB"] -> NOT accepted!
                with st4.lock:
                    st4.pause_override_response = {
                        "ok": True,
                        "paused": True,
                        "released": True,
                        "stale_gen": False,
                        "lmb_held": True,
                        "held": ["LMB"],
                    }
                seq_j += 1
                c_bp, b_bp = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                assert (
                    c_bp == 502
                    and b_bp.get("ok") is False
                    and b_bp.get("vm_pause_ack") is False
                    and b_bp.get("vm_stop_pending") is True
                ), f"Audit #92A P0.5 FAIL: accepted contradictory /pause ack (released:true + held:[LMB])! {c_bp} {b_bp}"
                # Clean STOP confirms pause & clears vm_stop_pending before J6
                seq_j += 1
                c_cp, b_cp = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                assert c_cp == 200 and b_cp.get("ok") is True and b_cp.get("vm_stop_pending") is False
                suite_j_checks["p0_5_plain_resume_and_goal_require_verified_release_and_strict_acks"] = bool(
                    c_pr_ok == 200
                    and c_prf == 502
                    and c_br == 502
                    and c_bp == 502
                    and b_bp.get("vm_stop_pending") is True
                    and c_cp == 200
                    and b_cp.get("vm_stop_pending") is False
                )

                # --- J6 (P1 #5): Strict /act ack validation fails closed on ALL 4 conditions + strict booleans ---
                p15_bad_acks = [
                    (
                        "zero_slices_completed",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 0,
                            "committed_slices": 0,
                            "committed_steps": 0,
                            "lmb_held": False,
                            "held": [],
                        },
                        "zero_or_incomplete_slices",
                    ),
                    (
                        "incomplete_slices_completed",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 3,
                            "committed_slices": 3,
                            "committed_steps": 3,
                            "lmb_held": False,
                            "held": [],
                        },
                        "zero_or_incomplete_slices",
                    ),
                    (
                        "zero_committed_steps_on_click",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 0,
                            "lmb_held": False,
                            "held": [],
                        },
                        "zero_or_incomplete_slices",
                    ),
                    (
                        "explicit_release_fault",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "release_fault": True,
                            "lmb_held": False,
                            "held": [],
                        },
                        "release_fault",
                    ),
                    (
                        "nonempty_errors_array",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "errors": ["mouseUp(LMB): EIO"],
                            "lmb_held": False,
                            "held": [],
                        },
                        "act_errors",
                    ),
                    (
                        "newer_min_control_gen_floor",
                        "DYNAMIC_NEWER_GEN",
                        "stale_gen",
                    ),
                    (
                        "non_boolean_truthy_ok_executed",
                        {
                            "ok": "true",
                            "executed": 1,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "lmb_held": False,
                            "held": [],
                        },
                        "act_not_executed",
                    ),
                    (
                        "non_boolean_string_partial",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": "false",
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "lmb_held": False,
                            "held": [],
                        },
                        "act_partial",
                    ),
                    (
                        "contradictory_released_with_held",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "released": True,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": 0,
                            "lmb_held": True,
                            "held": ["LMB"],
                        },
                        "contradictory_release_held",
                    ),
                    # Audit #93A P0-13: Strict /act response validation regressions!
                    (
                        "minimal_ok_executed_only",
                        {"ok": True, "executed": True},
                        "zero_or_incomplete_slices",
                    ),
                    (
                        "overcount_7_for_6_slices",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 7,
                            "committed_slices": 7,
                            "committed_steps": 7,
                            "min_control_gen": 0,
                            "lmb_held": False,
                            "held": [],
                        },
                        "zero_or_incomplete_slices",
                    ),
                    (
                        "negative_min_control_gen",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": -1,
                            "lmb_held": False,
                            "held": [],
                        },
                        "invalid_min_control_gen",
                    ),
                    (
                        "missing_min_control_gen",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "lmb_held": False,
                            "held": [],
                        },
                        "invalid_min_control_gen",
                    ),
                    (
                        "held_non_string_int_42",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": 0,
                            "lmb_held": False,
                            "held": [42],
                        },
                        "invalid_held_state",
                    ),
                    (
                        "missing_held_and_lmb_held",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": 0,
                        },
                        "invalid_held_state",
                    ),
                    (
                        "inconsistent_lmb_false_held_lmb",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": 0,
                            "lmb_held": False,
                            "held": ["LMB"],
                        },
                        "invalid_held_state",
                    ),
                    (
                        "inconsistent_lmb_true_held_empty",
                        {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": 0,
                            "lmb_held": True,
                            "held": [],
                        },
                        "invalid_held_state",
                    ),
                ]

                for idx_p15, (label_p15, bad_ack_spec, expected_reason) in enumerate(p15_bad_acks):
                    seq_j += 1
                    c_res15, b_res15 = http_json(f"{base4}/intent", method="POST", body={"text": "resume", "seq": seq_j})
                    assert c_res15 == 200 and b_res15.get("ok") is True, (label_p15, c_res15, b_res15)
                    _, st_before_15 = http_json(f"{base4}/status")
                    steps_before_15 = st_before_15["motor_steps"]
                    errs_before_15 = len(st_before_15["motor_act_errors"])
                    cur_gen_15 = st_before_15["control_gen"]
                    if bad_ack_spec == "DYNAMIC_NEWER_GEN":
                        override_ack = {
                            "ok": True,
                            "executed": True,
                            "partial": False,
                            "paused": False,
                            "stale_gen": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "min_control_gen": cur_gen_15 + 7,
                            "lmb_held": False,
                            "held": [],
                        }
                    else:
                        override_ack = bad_ack_spec
                    with st4.lock:
                        st4.act_override_response = override_ack
                    prev_l2 = len(st4.lumine_calls)
                    r = ctrl4.request(
                        {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 700 + idx_p15}}
                    )
                    assert r["type"] == "result", r
                    wait_for(
                        lambda: len(st4.lumine_calls) > prev_l2 and st4.act_override_response is None,
                        5.0,
                        f"J6 ({label_p15}): tick did not reach VM",
                    )
                    wait_for(
                        lambda: len(http_json(f"{base4}/status")[1]["motor_act_errors"]) > errs_before_15,
                        5.0,
                        f"Audit #92A P1 #5 FAIL ({label_p15}): bad /act ack was NOT rejected!",
                    )
                    _, st_after_15 = http_json(f"{base4}/status")
                    assert st_after_15["motor_steps"] == steps_before_15, (
                        f"Audit #92A P1 #5 FAIL ({label_p15}): credited motor_steps on invalid ack! {st_after_15}"
                    )
                    assert st_after_15["lease_active"] is True, (
                        f"Audit #92A P1 #5 FAIL ({label_p15}): prematurely released LMB lease on invalid ack! {st_after_15}"
                    )
                    last_err_reason = st_after_15["motor_act_errors"][-1].get("reason")
                    assert last_err_reason == expected_reason, (
                        f"Audit #92A P1 #5 FAIL ({label_p15}): expected reason {expected_reason!r}, got {last_err_reason!r}"
                    )
                    # Clean STOP releases the held lease before the next case
                    seq_j += 1
                    c_stp15, b_stp15 = http_json(f"{base4}/intent", method="POST", body={"text": "stop!", "seq": seq_j})
                    assert c_stp15 == 200 and b_stp15.get("ok") is True, (label_p15, c_stp15, b_stp15)
                    _, st_clr15 = http_json(f"{base4}/status")
                    assert st_clr15["lease_active"] is False
                suite_j_checks["p1_5_strict_act_ack_fail_closed_all_4_conditions"] = bool(
                    len(p15_bad_acks) >= 16 and st_clr15["lease_active"] is False
                )
                suite_j_checks["audit93a_p0_13_strict_act_exact_slices_gen_and_held_state"] = bool(
                    suite_j_checks["p1_5_strict_act_ack_fail_closed_all_4_conditions"]
                    and last_err_reason == "invalid_held_state"
                )

                # --- J7 (Audit #92A P1.6): Strict `frame_gen` on Slow Brain, true capture gen on `observe_now`,
                #     and `reset_context` clearing stale observation & conversation context! ---
                seq_j += 1
                c_r16, b_r16 = http_json(f"{base4}/intent", method="POST", body={"text": "resume", "seq": seq_j})
                assert c_r16 == 200 and b_r16.get("ok") is True
                _, st_pre16 = http_json(f"{base4}/status")
                cur_gen_16 = st_pre16["control_gen"]
                ds_before_p16 = len(st4.deepseek_calls)

                # (a) `observe_now` with explicit `frame_data_url` and NO `frame_gen` -> MUST be rejected!
                r = ctrl4.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "p16_missing_fgen", "frame_data_url": FAKE_JPEG_DATA_URL},
                    }
                )
                assert r["type"] == "result", r
                # (b) `observe_now` with explicit `frame_data_url` and STALE `frame_gen < control_gen` -> MUST be rejected!
                r = ctrl4.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {
                            "trigger": "p16_stale_fgen",
                            "frame_data_url": FAKE_JPEG_DATA_URL,
                            "frame_gen": max(0, cur_gen_16 - 1),
                        },
                    }
                )
                assert r["type"] == "result", r
                # (b2) Audit #93A P1: `observe_now` with FUTURE `frame_gen = control_gen + 1` (e.g. 8 when 7) -> MUST be rejected!
                r = ctrl4.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {
                            "trigger": "p93_future_fgen",
                            "frame_data_url": FAKE_JPEG_DATA_URL,
                            "frame_gen": cur_gen_16 + 1,
                        },
                    }
                )
                assert r["type"] == "result", r
                # (b3) Audit #93A P1: `observe_now` with forged caller `frame_data_url` (no VM capture provenance) -> MUST be rejected!
                r = ctrl4.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {
                            "trigger": "p93_forged_provenance",
                            "frame_data_url": FAKE_JPEG_DATA_URL,
                            "frame_gen": cur_gen_16,
                        },
                    }
                )
                assert r["type"] == "result", r
                # (c) Direct `root/slow_brain` `observe` missing `frame_gen`, FUTURE `frame_gen = cur_gen + 1`,
                #     or missing/forged `frame_provenance` -> ALL MUST be rejected!
                for bad_direct_obs in (
                    {
                        "obs_seq": 99901,
                        "control_gen": cur_gen_16,
                        "frame_provenance": "vm_coordinator",
                        "frame_data_url": FAKE_JPEG_DATA_URL,
                        "root_objective": "Test missing frame_gen",
                        "trigger": "direct_missing_fgen",
                    },
                    {
                        "obs_seq": 99902,
                        "control_gen": cur_gen_16,
                        "frame_gen": cur_gen_16 + 1,
                        "frame_provenance": "vm_coordinator",
                        "frame_data_url": FAKE_JPEG_DATA_URL,
                        "root_objective": "Test future frame_gen",
                        "trigger": "direct_future_fgen",
                    },
                    {
                        "obs_seq": 99903,
                        "control_gen": cur_gen_16,
                        "frame_gen": cur_gen_16,
                        "frame_provenance": "caller_forged",
                        "frame_data_url": FAKE_JPEG_DATA_URL,
                        "root_objective": "Test forged provenance",
                        "trigger": "direct_forged_prov",
                    },
                    {
                        "obs_seq": 99904,
                        "control_gen": cur_gen_16,
                        "frame_gen": cur_gen_16,
                        "frame_data_url": FAKE_JPEG_DATA_URL,
                        "root_objective": "Test missing provenance",
                        "trigger": "direct_missing_prov",
                    },
                ):
                    r = ctrl4.request(
                        {
                            "type": "event",
                            "target": "root/slow_brain",
                            "name": "observe",
                            "payload": bad_direct_obs,
                        }
                    )
                    assert r["type"] == "result", r
                time.sleep(0.1)
                j7_bad_obs_rejected = len(st4.deepseek_calls) == ds_before_p16
                assert j7_bad_obs_rejected, (
                    f"Audit #92A/#93A P1 FAIL: missing/stale/future/unverified observation was NOT rejected! {st4.deepseek_calls}"
                )

                # (d) Genuine `observe_now` (live VM capture with `frame_provenance="vm_coordinator"` and exact
                #     `frame_gen === control_gen`) succeeds!
                r = ctrl4.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "p16_valid_fgen"},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(st4.deepseek_calls) == ds_before_p16 + 1,
                    5.0,
                    "Audit #92A/#93A P1 FAIL: genuine live VM observe_now did not reach Slow Brain!",
                )
                # Send a second genuine observation so Slow Brain conversation log has >= 2 images before reset_context
                r = ctrl4.request(
                    {
                        "type": "event",
                        "target": "root",
                        "name": "observe_now",
                        "payload": {"trigger": "p16_second_obs"},
                    }
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(st4.deepseek_calls) == ds_before_p16 + 2,
                    5.0,
                    "Audit #92A P1.6 setup: second obs did not reach Slow Brain",
                )
                imgs_before_reset = st4.deepseek_calls[-1]["image_count"]
                assert imgs_before_reset >= 2, f"P1.6 setup: expected >=2 images before reset, got {imgs_before_reset}"

                # (e) `reset_context` MUST clear cached frame, stale observation state, AND Slow Brain conversation log!
                r = ctrl4.request({"type": "event", "target": "root", "name": "reset_context", "payload": {"reason": "p16_reset"}})
                assert r["type"] == "result", r
                time.sleep(0.06)
                c_fr16, _ = http_json(f"{base4}/frame.jpg")
                assert c_fr16 == 503, f"Audit #92A P1.6 FAIL: reset_context did not clear cached frame ({c_fr16})"
                _, st_after_reset16 = http_json(f"{base4}/status")
                assert st_after_reset16["stall_ticks"] == 0 and st_after_reset16["last_frame_bytes"] == 0, (
                    f"Audit #92A P1.6 FAIL: reset_context did not clear observation state: {st_after_reset16}"
                )
                j7_reset_cursor_null = st_after_reset16.get("cursor_norm") is None
                assert j7_reset_cursor_null, (
                    f"Audit #94A P1-01 FAIL: reset_context fabricated cursor_norm={st_after_reset16.get('cursor_norm')!r}!"
                )
                # Next fresh observation after reset_context MUST have image_count == 1 (old conversation cleared!)
                # AND MUST pass `cursor=unknown` (NEVER `[0.500, 0.500]`)!
                r = ctrl4.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "p16_post_reset"}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(st4.deepseek_calls) == ds_before_p16 + 3,
                    5.0,
                    "Audit #92A P1.6 FAIL: post-reset observe_now did not reach Slow Brain!",
                )
                j7_post_reset_obs_ok = len(st4.deepseek_calls) == ds_before_p16 + 3
                imgs_after_reset = st4.deepseek_calls[-1]["image_count"]
                assert imgs_after_reset == 1, (
                    f"Audit #92A P1.6 FAIL: reset_context retained old Slow Brain conversation (image_count={imgs_after_reset})!"
                )
                post_reset_prompt = _decode_deepseek_ids(st4.deepseek_calls[-1]["input_ids"])
                j7_prompt_cursor_unknown = (
                    "cursor=unknown" in post_reset_prompt and "cursor=[0.500, 0.500]" not in post_reset_prompt
                )
                assert j7_prompt_cursor_unknown, (
                    f"Audit #94A P1-01 FAIL: post-reset Slow Brain prompt fabricated cursor! snippet={post_reset_prompt[-300:]!r}"
                )
                # Execute one verified VM step -> cursor_norm updates to verified VM coordinates!
                acts_before_cur = len(st4.acts)
                r = ctrl4.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 799}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: (
                        len(st4.acts) > acts_before_cur
                        and isinstance(http_json(f"{base4}/status")[1].get("cursor_norm"), list)
                    ),
                    5.0,
                    "Audit #94A P1-01 FAIL: cursor_norm did not update after verified VM /act!",
                )
                _, st_after_cur_step = http_json(f"{base4}/status")
                j7_verified_vm_cursor = (
                    isinstance(st_after_cur_step.get("cursor_norm"), list)
                    and len(st_after_cur_step["cursor_norm"]) == 2
                )
                assert j7_verified_vm_cursor, f"Audit #94A P1-01 FAIL: invalid verified cursor: {st_after_cur_step}"

                suite_j_checks["p1_6_strict_frame_gen_observe_now_and_reset_context"] = bool(
                    c_fr16 == 503
                    and st_after_reset16["stall_ticks"] == 0
                    and st_after_reset16["last_frame_bytes"] == 0
                    and imgs_before_reset >= 2
                    and imgs_after_reset == 1
                )
                suite_j_checks["audit93a_p1_exact_frame_gen_equality_and_provenance"] = bool(
                    suite_j_checks["p1_6_strict_frame_gen_observe_now_and_reset_context"]
                    and j7_bad_obs_rejected
                    and j7_post_reset_obs_ok
                )
                suite_j_checks["audit94a_p1_01_ts_cursor_unknown_until_verified_vm_evidence"] = bool(
                    j4_init_cursor_null
                    and j7_reset_cursor_null
                    and j7_prompt_cursor_unknown
                    and j7_verified_vm_cursor
                )

                # --- J9a (Audit #92A P1.8): `voice_bridge.py` assigns monotonic seqs & reports actual
                #     Coordinator HTTP status/outcome (preventing silent 409 discards on consecutive intents!) ---
                vb_p18 = subprocess.Popen(
                    [sys.executable, str(HERE / "voice_bridge.py")],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    assert vb_p18.stdin is not None and vb_p18.stdout is not None
                    # Two consecutive sequence-free goals via voice_bridge -> BOTH succeed (HTTP 200, monotonic seqs)!
                    vb_p18.stdin.write(
                        json.dumps(
                            {
                                "id": 1,
                                "args": {
                                    "op": "push_transcript",
                                    "text": "Open Firefox via bridge",
                                    "coordinator_url": base4,
                                },
                            }
                        )
                        + "\n"
                    )
                    vb_p18.stdin.write(
                        json.dumps(
                            {
                                "id": 2,
                                "args": {
                                    "op": "push_transcript",
                                    "text": "Open GIMP via bridge",
                                    "coordinator_url": base4,
                                },
                            }
                        )
                        + "\n"
                    )
                    # Intentionally stale explicit seq -> MUST return error with http_status=409 (NEVER fake success!)
                    vb_p18.stdin.write(
                        json.dumps(
                            {
                                "id": 3,
                                "args": {
                                    "op": "push_transcript",
                                    "text": "Stale bridge intent",
                                    "seq": 1,
                                    "coordinator_url": base4,
                                },
                            }
                        )
                        + "\n"
                    )
                    vb_p18.stdin.flush()
                    vb_r1 = json.loads(vb_p18.stdout.readline())
                    vb_r2 = json.loads(vb_p18.stdout.readline())
                    vb_r3 = json.loads(vb_p18.stdout.readline())
                    vb_p18.stdin.close()
                    vb_p18.wait(timeout=5.0)
                    assert vb_p18.returncode == 0
                    assert (
                        "ok" in vb_r1
                        and vb_r1["ok"].get("applied") is True
                        and vb_r1["ok"].get("http_status") == 200
                    ), f"Audit #92A P1.8 FAIL: bridge intent #1 failed: {vb_r1}"
                    assert (
                        "ok" in vb_r2
                        and vb_r2["ok"].get("applied") is True
                        and vb_r2["ok"].get("http_status") == 200
                        and vb_r2["ok"]["seq"] > vb_r1["ok"]["seq"]
                    ), f"Audit #92A P1.8 FAIL: consecutive bridge intent #2 silently 409'd or non-monotonic! r1={vb_r1} r2={vb_r2}"
                    assert (
                        "error" in vb_r3
                        and vb_r3.get("applied") is False
                        and vb_r3.get("http_status") == 409
                        and vb_r3.get("coordinator_outcome", {}).get("reason") == "stale_seq"
                    ), f"Audit #92A P1.8 FAIL: stale bridge intent did not report actual 409 rejection! {vb_r3}"
                    _, st_after_vb = http_json(f"{base4}/status")
                    assert st_after_vb["root_objective"] == "Open GIMP via bridge", (
                        f"Audit #92A P1.8 FAIL: bridge intent #2 not applied to coordinator: {st_after_vb}"
                    )
                    j9a_ok = bool(
                        vb_r1.get("ok", {}).get("applied") is True
                        and vb_r2.get("ok", {}).get("applied") is True
                        and vb_r2["ok"]["seq"] > vb_r1["ok"]["seq"]
                        and vb_r3.get("http_status") == 409
                        and st_after_vb["root_objective"] == "Open GIMP via bridge"
                    )
                finally:
                    if vb_p18.poll() is None:
                        vb_p18.kill()

                ctrl4.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl4.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl4.close()
            out4, err4 = proc4.communicate(timeout=15)
            assert proc4.returncode == 0, f"J4-J9a failed rc={proc4.returncode} stderr={err4}"
            h4, m4 = require_summary_errors(json.loads(out4), "Suite J4-J9a")
            total_handler_errors += h4
            total_model_errors += m4
            total_post_kill_acts += st4.post_kill_act_requests
    finally:
        vm_s4.shutdown()
        l2_s4.shutdown()
        ds_s4.shutdown()

    # =========================================================================
    # J8 (Audit #92A P1.7): Unit-verify mock VM strict_after_pause & kill_active post_kill_act_requests
    # =========================================================================
    st8 = MockState()
    st8.vm_min_control_gen = 9
    st8.vm_paused = False
    vm_s8, vm_u8 = start_vm_server(st8)
    try:
        # Pause at gen 10 -> resume(10) MUST be rejected with stale_control_gen, resume(11) accepted!
        c_p10, b_p10 = http_json(f"{vm_u8}/pause", method="POST", body={"control_gen": 10, "min_control_gen": 10})
        assert c_p10 == 200 and b_p10.get("ok") is True and st8.vm_paused_control_gen == 10
        c_r10, b_r10 = http_json(f"{vm_u8}/resume", method="POST", body={"control_gen": 10, "min_control_gen": 10})
        assert (
            c_r10 == 200
            and b_r10.get("ok") is False
            and b_r10.get("stale_gen") is True
            and b_r10.get("error") == "stale_control_gen"
            and st8.vm_paused is True
        ), f"Audit #92A P1.7 FAIL: mock VM accepted resume(10) after pause(10)! {c_r10} {b_r10}"
        c_r11, b_r11 = http_json(f"{vm_u8}/resume", method="POST", body={"control_gen": 11, "min_control_gen": 11})
        assert c_r11 == 200 and b_r11.get("ok") is True and st8.vm_paused is False

        # Failed /pause (503) leaves vm_paused=False, yet kill_active=True MUST still count /act in post_kill_act_requests!
        st8.fail_next_pause = True
        c_pf503, _ = http_json(f"{vm_u8}/pause", method="POST", body={"control_gen": 12, "min_control_gen": 12})
        assert c_pf503 == 503 and st8.vm_paused is False and st8.kill_active is True
        assert st8.post_kill_act_requests == 0
        dummy_slices = [{"dx": 0, "dy": 0, "wheel": 0, "keys": []} for _ in range(6)]
        http_json(
            f"{vm_u8}/act",
            method="POST",
            body={
                "slices": dummy_slices,
                "mouse_scale": 1.5,
                "slice_s": 0.022,
                "sync": True,
                "control_gen": 11,
                "min_control_gen": 11,
            },
        )
        assert st8.post_kill_act_requests == 1, (
            f"Audit #92A P1.7 FAIL: post_kill_act_requests did not increment after failed /pause when vm_paused=False!"
        )
        suite_j_checks["p1_7_mock_strict_after_pause_and_kill_active_accounting"] = bool(
            b_r10.get("ok") is False
            and b_r10.get("stale_gen") is True
            and b_r11.get("ok") is True
            and c_pf503 == 503
            and st8.kill_active is True
            and st8.post_kill_act_requests == 1
        )
    finally:
        vm_s8.shutdown()

    # =========================================================================
    # J9b (Audit #92A P1.8): Coordinator-side TTL expiration for orphaned pending-resume map entries
    # =========================================================================
    st9 = MockState()
    st9.vm_min_control_gen = 4
    st9.vm_paused = True
    vm_s9, vm_u9 = start_vm_server(st9)
    l2_s9, l2_u9 = start_lumine_server(st9, lumine_enc, [lumine_move] * 4)
    ds_s9, ds_u9 = start_deepseek_server(st9, deepseek_enc, [deepseek_valid_geom] * 2)
    port9 = pick_free_port()
    base9 = f"http://127.0.0.1:{port9}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j9b-") as td9:
            tmp9 = pathlib.Path(td9)
            cfg9 = tmp9 / "suite_j9b.json"
            sock9 = tmp9 / "control.sock"
            cfg9.write_text(
                json.dumps(
                    build_cfg(
                        tmp9 / "run",
                        vm_u9,
                        l2_u9,
                        ds_u9,
                        auto_tick_ms=0,
                        keyframe_every=1000,
                        resume_ack_timeout_ms=150,
                    ),
                    indent=2,
                )
            )
            proc9 = subprocess.Popen(
                [str(AFFORDANCE_BIN), "serve", str(cfg9), "--listen", f"127.0.0.1:{port9}", "--control", str(sock9)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ctrl9 = ControlClient(sock9)
            try:
                wait_running(ctrl9)
                wait_for(lambda: http_json(f"{base9}/status")[1].get("control_gen", 0) >= 4, 5.0, "J9b: health floor")
                _, st9_init = http_json(f"{base9}/status")
                expected_resume_gen = st9_init["control_gen"] + 1
                with st9.lock:
                    st9.delay_resume_for_gen = expected_resume_gen
                    st9.delayed_resume_return_ack = True

                # Trigger async voice resume (adds entry to pendingResumeCommitsRef, no HTTP waiter!)
                r = ctrl9.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "resume", "seq": 1},
                    }
                )
                assert r["type"] == "result", r
                assert st9.delayed_resume_entered.wait(timeout=5.0), "J9b: delayed /resume did not enter"
                # Wait past the 150ms TTL -> Coordinator MUST expire the orphaned pending-resume entry,
                # drop pending_resume_count to 0, increment expired_pending_resumes, and issue compensating pause!
                wait_for(
                    lambda: (
                        http_json(f"{base9}/status")[1].get("expired_pending_resumes", 0) >= 1
                        and http_json(f"{base9}/status")[1].get("pending_resume_count", -1) == 0
                        and len(st9.pauses) >= 1
                    ),
                    5.0,
                    "Audit #92A P1.8 FAIL: orphaned pending-resume entry did not expire via coordinator TTL!",
                )
                st9.delayed_resume_release.set()
                time.sleep(0.08)
                _, st9_final = http_json(f"{base9}/status")
                assert (
                    st9_final["paused"] is True
                    and st9_final["pending_resume_count"] == 0
                    and st9_final["expired_pending_resumes"] >= 1
                    and st9.vm_paused is True
                ), f"Audit #92A P1.8 FAIL: post-TTL state inconsistent: {st9_final} vm_paused={st9.vm_paused}"

                ctrl9.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl9.request({"type": "close", "timeout_ms": 2000})
            finally:
                st9.delayed_resume_release.set()
                ctrl9.close()
            out9, err9 = proc9.communicate(timeout=15)
            assert proc9.returncode == 0, f"J9b failed rc={proc9.returncode} stderr={err9}"
            h9, m9 = require_summary_errors(json.loads(out9), "Suite J9b")
            total_handler_errors += h9
            total_model_errors += m9
            total_post_kill_acts += st9.post_kill_act_requests
            suite_j_checks["p1_8_voice_bridge_monotonic_http_confirm_and_pending_resume_ttl"] = bool(
                j9a_ok
                and st9_final["paused"] is True
                and st9_final["pending_resume_count"] == 0
                and st9_final["expired_pending_resumes"] >= 1
                and st9.vm_paused is True
                and proc9.returncode == 0
                and h9 == 0
                and m9 == 0
            )
    finally:
        vm_s9.shutdown()
        l2_s9.shutdown()
        ds_s9.shutdown()

    # =========================================================================
    # J10 (Audit #93A P0-12 + Audit #94A P0-02 & P1-11):
    #   - Independent immediate STOP path (<1s, bypasses /status, fences queued/syncing resumes)
    #   - Compensating STOP outcome check & propagation on delayed resume completion, 503 rejection,
    #     and timeout — asserting actual mock paused state & compensating ack!
    #   - Mock classifies using shared grammar (NEVER arbitrary substring `"stop"`!)
    #   - Explicit `emergency: true` preserved & forced to kill/quiet across BOTH HTTP and event
    #     transports, with mismatched coordinator ack rejected!
    # =========================================================================
    j10_lock = threading.Lock()
    j10_status_calls: List[float] = []
    j10_intent_calls: List[Dict[str, Any]] = []
    j10_state: Dict[str, Any] = {
        "paused": False,
        "mode": "ACT",
        "last_intent_seq": 10,
        "comp_stop_mode": "ok",       # "ok" | "reject_503" | "timeout"
        "emergency_ack_mode": "ok",   # "ok" | "rogue_resume_ack"
        "delay_non_stop": True,
    }
    j10_status_entered = threading.Event()
    j10_resume_post_entered = threading.Event()
    j10_release_slow = threading.Event()

    class SlowCoordHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except BrokenPipeError:
                pass

        def do_GET(self) -> None:
            if self.path == "/status":
                with j10_lock:
                    j10_status_calls.append(time.perf_counter())
                    cur_seq = j10_state["last_intent_seq"]
                    cur_paused = j10_state["paused"]
                    cur_mode = j10_state["mode"]
                j10_status_entered.set()
                # Simulate hung 2.5s status sync (can be unblocked once STOP has already passed!)
                j10_release_slow.wait(timeout=2.5)
                self._json(200, {"ok": True, "last_intent_seq": cur_seq, "paused": cur_paused, "mode": cur_mode})
                return
            self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads((self.rfile.read(length) if length else b"{}").decode("utf-8"))
            # Audit #94A P1-11: Use real shared emergency classifier — NEVER arbitrary `"stop" in txt`!
            em_kind = vb_mod.classify_emergency_intent(body)
            is_stop_req = em_kind in ("kill", "quiet")
            is_comp_stop = body.get("source") == "voice_bridge_compensating_stop"
            with j10_lock:
                j10_intent_calls.append(
                    {
                        "t": time.perf_counter(),
                        "body": body,
                        "is_stop": is_stop_req,
                        "em_kind": em_kind,
                        "is_comp_stop": is_comp_stop,
                    }
                )
                comp_mode = j10_state["comp_stop_mode"]
                em_ack_mode = j10_state["emergency_ack_mode"]
                delay_non_stop = j10_state["delay_non_stop"]
            if not is_stop_req:
                j10_resume_post_entered.set()
                if delay_non_stop:
                    j10_release_slow.wait(timeout=3.5)
                py_kind = py_route_live_intent(body.get("text"))
                resolved_kind = py_kind.kind if py_kind is not None else "goal"
                with j10_lock:
                    j10_state["paused"] = False
                    j10_state["mode"] = "ACT"
                    seq_v = body.get("seq", j10_state["last_intent_seq"] + 1)
                    if isinstance(seq_v, int) and seq_v > j10_state["last_intent_seq"]:
                        j10_state["last_intent_seq"] = seq_v
                self._json(
                    200,
                    {
                        "ok": True,
                        "kind": resolved_kind,
                        "paused": False,
                        "mode": "ACT",
                        "last_intent_seq": seq_v,
                    },
                )
                return

            if is_comp_stop:
                if comp_mode == "reject_503":
                    self._json(503, {"ok": False, "error": "vm_pause_failed", "paused": j10_state["paused"]})
                    return
                if comp_mode == "timeout":
                    time.sleep(0.85)
                    self._json(504, {"ok": False, "error": "comp_stop_timed_out", "paused": j10_state["paused"]})
                    return

            if em_ack_mode == "rogue_resume_ack" and not is_comp_stop:
                # Simulate a broken coordinator that ignores emergency and acknowledges resume!
                with j10_lock:
                    j10_state["paused"] = False
                    j10_state["mode"] = "ACT"
                self._json(
                    200,
                    {
                        "ok": True,
                        "kind": "resume",
                        "paused": False,
                        "mode": "ACT",
                        "last_intent_seq": body.get("seq", 12),
                    },
                )
                return

            with j10_lock:
                j10_state["paused"] = True
                j10_state["mode"] = "QUIET_HOLD"
                seq_v = body.get("seq", j10_state["last_intent_seq"] + 1)
                if isinstance(seq_v, int) and seq_v > j10_state["last_intent_seq"]:
                    j10_state["last_intent_seq"] = seq_v
            self._json(
                200,
                {
                    "ok": True,
                    "kind": em_kind,
                    "paused": True,
                    "mode": "QUIET_HOLD",
                    "vm_pause_ack": True,
                    "vm_release_ack": True,
                    "vm_stop_pending": False,
                    "last_intent_seq": seq_v,
                },
            )

    slow_coord_srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowCoordHandler)
    slow_coord_url = f"http://127.0.0.1:{slow_coord_srv.server_address[1]}"
    threading.Thread(target=slow_coord_srv.serve_forever, daemon=True).start()
    j10_case_a_ok = False
    j10_case_b1_ok = False
    j10_case_b2_ok = False
    j10_case_b3_ok = False
    j10_case_c_no_substring_ok = False
    j10_case_d_emergency_ok = False
    try:
        # Case A: Prior resume #1 stalls inside GET /status (2.5s), resume #2 is queued behind it,
        # and emergency STOP ("I need you to stop") arrives -> STOP MUST dispatch immediately (<1.0s)
        # WITHOUT calling /status AND MUST fence both resume #1 and resume #2 before POST /intent!
        vb_p12a = subprocess.Popen(
            [sys.executable, str(HERE / "voice_bridge.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert vb_p12a.stdin is not None and vb_p12a.stdout is not None
            vb_p12a.stdin.write(
                json.dumps(
                    {
                        "id": 1,
                        "args": {
                            "op": "push_transcript",
                            "text": "resume",
                            "coordinator_url": slow_coord_url,
                            "status_timeout_s": 3.0,
                        },
                    }
                )
                + "\n"
            )
            vb_p12a.stdin.flush()
            assert j10_status_entered.wait(timeout=2.0), "P0-12 Case A: resume #1 did not enter /status"
            vb_p12a.stdin.write(
                json.dumps(
                    {
                        "id": 2,
                        "args": {
                            "op": "push_transcript",
                            "text": "resume",
                            "coordinator_url": slow_coord_url,
                            "status_timeout_s": 3.0,
                        },
                    }
                )
                + "\n"
            )
            vb_p12a.stdin.flush()
            status_count_before_stop = len(j10_status_calls)
            t_stop_send = time.perf_counter()
            vb_p12a.stdin.write(
                json.dumps(
                    {
                        "id": 3,
                        "args": {
                            "op": "push_transcript",
                            "text": "I need you to stop",
                            "coordinator_url": slow_coord_url,
                        },
                    }
                )
                + "\n"
            )
            vb_p12a.stdin.flush()
            first_reply = json.loads(vb_p12a.stdout.readline())
            stop_latency_s = time.perf_counter() - t_stop_send
            assert first_reply.get("id") == 3 and "ok" in first_reply and first_reply["ok"].get("applied") is True, (
                f"Audit #93A P0-12 FAIL (Case A): STOP was not first/applied! {first_reply}"
            )
            assert stop_latency_s < 1.0, (
                f"Audit #93A P0-12 FAIL (Case A): STOP delayed {stop_latency_s:.3f}s behind slow resume/status!"
            )
            assert len(j10_status_calls) == status_count_before_stop, (
                f"Audit #93A P0-12 FAIL (Case A): emergency STOP called /status! {j10_status_calls}"
            )
            j10_release_slow.set()
            rem_replies = [json.loads(vb_p12a.stdout.readline()), json.loads(vb_p12a.stdout.readline())]
            vb_p12a.stdin.close()
            vb_p12a.wait(timeout=5.0)
            assert vb_p12a.returncode == 0
            by_req_id = {m["id"]: m for m in rem_replies}
            for rid in (1, 2):
                assert by_req_id[rid].get("fenced") is True and "fenced_by_emergency_stop" in str(by_req_id[rid].get("error", "")), (
                    f"Audit #93A P0-12 FAIL (Case A): resume id={rid} was NOT fenced! {by_req_id}"
                )
            with j10_lock:
                non_stop_intents = [c for c in j10_intent_calls if not c["is_stop"]]
                paused_after_a = j10_state["paused"]
            assert len(non_stop_intents) == 0 and paused_after_a is True, (
                f"Audit #93A P0-12 FAIL (Case A): fenced resumes posted or not paused! {non_stop_intents}"
            )
            j10_case_a_ok = bool(
                stop_latency_s < 1.0
                and len(j10_status_calls) == status_count_before_stop
                and len(non_stop_intents) == 0
                and paused_after_a is True
            )
        finally:
            j10_release_slow.set()
            if vb_p12a.poll() is None:
                vb_p12a.kill()

        # Case B1/B2/B3 (Audit #93A P0-12 + Audit #94A P1-11):
        # Prior resume is ALREADY mid-POST /intent when emergency STOP ("Kindly stop") arrives ->
        # STOP dispatches immediately (<1.0s), then delayed resume completes (unpausing mock!),
        # triggering compensating STOP under 3 regimes:
        #   B1: compensating STOP succeeds (200) -> compensating_stop_ack=True, final mock paused=True!
        #   B2: compensating STOP rejected (503) -> compensating_stop_ack=False, compensation_failed=True,
        #       compensating_stop_http_status=503, final mock paused=False!
        #   B3: compensating STOP times out      -> compensating_stop_ack=False, compensation_failed=True,
        #       compensating_stop_http_status=0!
        for comp_case, comp_mode, req_timeout_s in (
            ("B1_ok", "ok", 5.0),
            ("B2_reject_503", "reject_503", 5.0),
            ("B3_timeout", "timeout", 0.3),
        ):
            j10_release_slow.clear()
            j10_resume_post_entered.clear()
            with j10_lock:
                j10_intent_calls.clear()
                j10_state["paused"] = False
                j10_state["mode"] = "ACT"
                j10_state["comp_stop_mode"] = comp_mode
                j10_state["emergency_ack_mode"] = "ok"
                j10_state["delay_non_stop"] = True
            vb_b = subprocess.Popen(
                [sys.executable, str(HERE / "voice_bridge.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert vb_b.stdin is not None and vb_b.stdout is not None
                vb_b.stdin.write(
                    json.dumps(
                        {
                            "id": 10,
                            "args": {
                                "op": "push_transcript",
                                "text": "resume",
                                "seq": 100,
                                "coordinator_url": slow_coord_url,
                                "timeout_s": req_timeout_s,
                            },
                        }
                    )
                    + "\n"
                )
                vb_b.stdin.flush()
                assert j10_resume_post_entered.wait(timeout=2.0), f"J10 {comp_case}: resume did not enter POST"
                t_stop_b = time.perf_counter()
                vb_b.stdin.write(
                    json.dumps(
                        {
                            "id": 11,
                            "args": {
                                "op": "push_transcript",
                                "text": "Kindly stop",
                                "coordinator_url": slow_coord_url,
                                "timeout_s": 5.0,
                            },
                        }
                    )
                    + "\n"
                )
                vb_b.stdin.flush()
                reply_b1 = json.loads(vb_b.stdout.readline())
                stop_b_latency_s = time.perf_counter() - t_stop_b
                assert reply_b1.get("id") == 11 and "ok" in reply_b1 and reply_b1["ok"].get("applied") is True, (
                    f"J10 {comp_case} FAIL: Kindly stop failed or waited! {reply_b1}"
                )
                assert stop_b_latency_s < 1.0, f"J10 {comp_case} FAIL: STOP delayed {stop_b_latency_s:.3f}s!"
                # Release delayed resume so it returns 200 (or times out for B3 if needed; release quickly for B3 too!)
                j10_release_slow.set()
                reply_b2 = json.loads(vb_b.stdout.readline())
                vb_b.stdin.close()
                vb_b.wait(timeout=5.0)
                assert vb_b.returncode == 0
                with j10_lock:
                    comp_calls = [c for c in j10_intent_calls if c["is_comp_stop"]]
                    final_paused = j10_state["paused"]
                assert len(comp_calls) >= 1, f"J10 {comp_case} FAIL: no compensating STOP posted! {j10_intent_calls}"
                assert comp_calls[-1]["body"].get("forced_kind") == "kill" and comp_calls[-1]["body"].get("emergency") is True, (
                    f"J10 {comp_case} FAIL: compensating STOP missing forced_kind/emergency: {comp_calls[-1]}"
                )
                if comp_case == "B1_ok":
                    j10_case_b1_ok = bool(
                        reply_b2.get("id") == 10
                        and reply_b2.get("fenced") is True
                        and reply_b2.get("compensating_stop_ack") is True
                        and reply_b2.get("compensation_failed") is False
                        and reply_b2.get("compensating_stop_http_status") == 200
                        and final_paused is True
                    )
                    assert j10_case_b1_ok, (
                        f"Audit #94A P1-11 FAIL (B1 delayed resume comp stop): reply={reply_b2} final_paused={final_paused}"
                    )
                elif comp_case == "B2_reject_503":
                    j10_case_b2_ok = bool(
                        reply_b2.get("id") == 10
                        and reply_b2.get("fenced") is True
                        and reply_b2.get("compensating_stop_ack") is False
                        and reply_b2.get("compensation_failed") is True
                        and reply_b2.get("compensating_stop_http_status") == 503
                        and "compensation_failed" in str(reply_b2.get("error", ""))
                        and final_paused is False
                    )
                    assert j10_case_b2_ok, (
                        f"Audit #94A P1-11 FAIL (B2 comp stop 503): reply={reply_b2} final_paused={final_paused}"
                    )
                elif comp_case == "B3_timeout":
                    j10_case_b3_ok = bool(
                        reply_b2.get("id") == 10
                        and reply_b2.get("fenced") is True
                        and reply_b2.get("compensating_stop_ack") is False
                        and reply_b2.get("compensation_failed") is True
                        and reply_b2.get("compensating_stop_http_status") == 0
                        and "compensation_failed" in str(reply_b2.get("error", ""))
                    )
                    assert j10_case_b3_ok, f"Audit #94A P1-11 FAIL (B3 comp stop timeout): reply={reply_b2}"
            finally:
                j10_release_slow.set()
                if vb_b.poll() is None:
                    vb_b.kill()

        # Case C (Audit #94A P1-11): Non-emergency substring `"stop"` ("click the Stop button")
        # MUST NOT classify as emergency in voice_bridge OR mock!
        j10_release_slow.set()
        with j10_lock:
            j10_intent_calls.clear()
            j10_state["comp_stop_mode"] = "ok"
            j10_state["emergency_ack_mode"] = "ok"
            j10_state["delay_non_stop"] = False
        vb_c = subprocess.Popen(
            [sys.executable, str(HERE / "voice_bridge.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert vb_c.stdin is not None and vb_c.stdout is not None
            vb_c.stdin.write(
                json.dumps(
                    {
                        "id": 20,
                        "args": {
                            "op": "push_transcript",
                            "text": "click the Stop button",
                            "seq": 200,
                            "coordinator_url": slow_coord_url,
                        },
                    }
                )
                + "\n"
            )
            vb_c.stdin.flush()
            reply_c = json.loads(vb_c.stdout.readline())
            vb_c.stdin.close()
            vb_c.wait(timeout=5.0)
            assert vb_c.returncode == 0
            with j10_lock:
                c_call = j10_intent_calls[-1] if j10_intent_calls else {}
            j10_case_c_no_substring_ok = bool(
                "ok" in reply_c
                and reply_c["ok"].get("applied") is True
                and reply_c["ok"].get("emergency_bypass") is not True
                and reply_c["ok"].get("coordinator_outcome", {}).get("kind") == "goal"
                and c_call.get("is_stop") is False
            )
            assert j10_case_c_no_substring_ok, (
                f"Audit #94A P1-11 FAIL (Case C substring 'stop'): reply={reply_c} call={c_call}"
            )
        finally:
            if vb_c.poll() is None:
                vb_c.kill()

        # Case D (Audit #94A P0-02): Explicit `emergency: true` with `text: "resume"` across BOTH
        # outbound transports (HTTP + event) forces `forced_kind="kill"` AND preserves `emergency: true`,
        # AND rejects a rogue coordinator ack (`kind="resume", paused=False`)!
        with j10_lock:
            j10_intent_calls.clear()
            j10_state["paused"] = False
            j10_state["mode"] = "ACT"
            j10_state["emergency_ack_mode"] = "ok"
        vb_d = subprocess.Popen(
            [sys.executable, str(HERE / "voice_bridge.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert vb_d.stdin is not None and vb_d.stdout is not None
            # (d1) HTTP transport with emergency:true + text:"resume" + conflicting forced_kind:"resume"
            vb_d.stdin.write(
                json.dumps(
                    {
                        "id": 30,
                        "args": {
                            "op": "push_transcript",
                            "text": "resume",
                            "forced_kind": "resume",
                            "emergency": True,
                            "coordinator_url": slow_coord_url,
                        },
                    }
                )
                + "\n"
            )
            vb_d.stdin.flush()
            reply_d1 = json.loads(vb_d.stdout.readline())
            with j10_lock:
                d1_post = j10_intent_calls[-1]["body"] if j10_intent_calls else {}
                d1_paused = j10_state["paused"]
            d1_ok = bool(
                "ok" in reply_d1
                and reply_d1["ok"].get("applied") is True
                and reply_d1["ok"].get("emergency") is True
                and reply_d1["ok"].get("forced_kind") == "kill"
                and d1_post.get("emergency") is True
                and d1_post.get("forced_kind") == "kill"
                and d1_paused is True
            )
            assert d1_ok, f"Audit #94A P0-02 FAIL (bridge HTTP): reply={reply_d1} post={d1_post} paused={d1_paused}"

            # (d2) Event transport (no coordinator_url) with emergency:true + text:"resume"
            vb_d.stdin.write(
                json.dumps(
                    {
                        "id": 31,
                        "args": {
                            "op": "push_transcript",
                            "text": "resume",
                            "forced_kind": "resume",
                            "emergency": True,
                        },
                    }
                )
                + "\n"
            )
            vb_d.stdin.flush()
            ev_d2 = json.loads(vb_d.stdout.readline())
            reply_d2 = json.loads(vb_d.stdout.readline())
            ev_payload = ev_d2.get("payload", {})
            d2_ok = bool(
                ev_d2.get("event") == "transcript"
                and ev_payload.get("emergency") is True
                and ev_payload.get("forced_kind") == "kill"
                and "ok" in reply_d2
                and reply_d2["ok"].get("emergency") is True
                and reply_d2["ok"].get("forced_kind") == "kill"
            )
            assert d2_ok, f"Audit #94A P0-02 FAIL (bridge event): ev={ev_d2} reply={reply_d2}"

            # (d3) Rogue coordinator acks kind="resume", paused=False -> bridge MUST reject!
            with j10_lock:
                j10_state["emergency_ack_mode"] = "rogue_resume_ack"
            vb_d.stdin.write(
                json.dumps(
                    {
                        "id": 32,
                        "args": {
                            "op": "push_transcript",
                            "text": "resume",
                            "emergency": True,
                            "coordinator_url": slow_coord_url,
                        },
                    }
                )
                + "\n"
            )
            vb_d.stdin.flush()
            reply_d3 = json.loads(vb_d.stdout.readline())
            d3_ok = bool(
                "error" in reply_d3
                and reply_d3.get("applied") is False
                and reply_d3.get("ack_mismatch") is True
                and "emergency_ack_mismatch" in str(reply_d3.get("error", ""))
            )
            assert d3_ok, f"Audit #94A P0-02 FAIL (rogue ack not rejected): reply={reply_d3}"

            vb_d.stdin.close()
            vb_d.wait(timeout=5.0)
            assert vb_d.returncode == 0
            j10_case_d_emergency_ok = bool(d1_ok and d2_ok and d3_ok)
        finally:
            if vb_d.poll() is None:
                vb_d.kill()
    finally:
        slow_coord_srv.shutdown()

    suite_j_checks["audit93a_p0_12_voice_bridge_immediate_stop_and_resume_fence"] = bool(
        j10_case_a_ok and j10_case_b1_ok
    )
    suite_j_checks["audit94a_p0_02_explicit_emergency_flag_preserved_and_acked"] = bool(
        coord_p02_ok and j10_case_d_emergency_ok
    )
    suite_j_checks["audit94a_p1_11_compensating_stop_outcome_and_paused_state"] = bool(
        j10_case_b1_ok and j10_case_b2_ok and j10_case_b3_ok and j10_case_c_no_substring_ok
    )

    # =========================================================================
    # J11 (Audit #93A P0-14 + Audit #94A P1-10 & P1-01):
    #   - Reject contradictory completion handoffs in BOTH directions:
    #       DONE_QUIET + complete:false, ACT + complete:true, QUIET_HOLD + complete:true!
    #   - Commit DONE_QUIET + complete:true ONLY AFTER matching VM pause+release ack succeeds!
    #   - Never retain completion on pending failed stop; verify cursor=unknown before VM step!
    # =========================================================================
    st11 = MockState()
    st11.vm_min_control_gen = 2
    st11.vm_paused = False
    vm_s11, vm_u11 = start_vm_server(st11)
    l2_s11, l2_u11 = start_lumine_server(st11, lumine_enc, [lumine_move] * 8)
    ds_s11, ds_u11 = start_deepseek_server(
        st11,
        deepseek_enc,
        [
            deepseek_done_false,
            deepseek_act_complete_true,
            deepseek_quiet_complete_true,
            deepseek_complete_reply,
        ],
    )
    port11 = pick_free_port()
    base11 = f"http://127.0.0.1:{port11}"
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j11-") as td11:
            tmp11 = pathlib.Path(td11)
            cfg11 = tmp11 / "suite_j11.json"
            sock11 = tmp11 / "control.sock"
            cfg11.write_text(
                json.dumps(
                    build_cfg(tmp11 / "run", vm_u11, l2_u11, ds_u11, auto_tick_ms=0, keyframe_every=1000),
                    indent=2,
                )
            )
            proc11 = subprocess.Popen(
                [str(AFFORDANCE_BIN), "serve", str(cfg11), "--listen", f"127.0.0.1:{port11}", "--control", str(sock11)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ctrl11 = ControlClient(sock11)
            try:
                wait_running(ctrl11)
                wait_for(lambda: http_json(f"{base11}/status")[1].get("control_gen", 0) >= 2, 5.0, "J11: health floor")

                # (a) DeepSeek calls 1, 2, 3 return contradictory completion pairs in BOTH directions:
                #     1: DONE_QUIET + complete:false
                #     2: ACT + complete:true (empty geometry)
                #     3: QUIET_HOLD + complete:true (empty geometry)
                #     ALL THREE MUST be rejected without transitioning mode/paused/complete!
                contradictory_labels = (
                    (1, "p14_done_false", "DONE_QUIET + complete:false"),
                    (2, "p10_act_complete_true", "ACT + complete:true"),
                    (3, "p10_quiet_complete_true", "QUIET_HOLD + complete:true"),
                )
                j11_all_contradictions_rejected = True
                for call_idx, trig, desc in contradictory_labels:
                    r = ctrl11.request(
                        {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": trig}}
                    )
                    assert r["type"] == "result", r
                    assert st11.deepseek_done_event(call_idx).wait(timeout=5.0), f"J11: DeepSeek call {call_idx} did not finish"
                    time.sleep(0.08)
                    _, st11_chk = http_json(f"{base11}/status")
                    ok_rej = bool(
                        st11_chk["mode"] == "ACT"
                        and st11_chk["paused"] is False
                        and st11_chk["complete"] is False
                        and len(st11_chk["rejected_handoffs"]) >= call_idx
                    )
                    j11_all_contradictions_rejected = j11_all_contradictions_rejected and ok_rej
                    assert ok_rej, f"Audit #93A/#94A P1-10 FAIL: {desc} was NOT rejected! {st11_chk}"

                # Audit #94A P1-01 double-check on fresh J11 instance: call 1 prompt had cursor=unknown!
                j11_call1_prompt = _decode_deepseek_ids(st11.deepseek_calls[0]["input_ids"])
                j11_init_cursor_unknown = (
                    "cursor=unknown" in j11_call1_prompt and "cursor=[0.500, 0.500]" not in j11_call1_prompt
                )
                assert j11_init_cursor_unknown, (
                    f"Audit #94A P1-01 FAIL (J11): initial Slow Brain prompt fabricated cursor! {j11_call1_prompt[-300:]!r}"
                )

                # (b) DeepSeek call 4 returns valid DONE_QUIET + complete:true while VM /pause FAILS (503) ->
                #     MUST hold in QUIET_HOLD with complete=False and vm_stop_pending=True (NEVER publish DONE_QUIET!)
                with st11.lock:
                    st11.fail_next_pause = True
                r = ctrl11.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "p14_complete_fail_pause"}}
                )
                assert r["type"] == "result", r
                assert st11.deepseek_done_event(4).wait(timeout=5.0), "J11: DeepSeek call 4 did not finish"
                wait_for(
                    lambda: http_json(f"{base11}/status")[1].get("vm_stop_pending") is True,
                    5.0,
                    "J11: vm_stop_pending did not latch on failed VM /pause",
                )
                time.sleep(0.06)
                _, st11_b = http_json(f"{base11}/status")
                assert (
                    st11_b["paused"] is True
                    and st11_b["vm_stop_pending"] is True
                    and st11_b["mode"] == "QUIET_HOLD"
                    and st11_b["complete"] is False
                    and not any(d.get("mode") == "DONE_QUIET" for d in st11_b["applied_directives"])
                ), f"Audit #93A P0-14 FAIL: published completion BEFORE VM pause/release ack! {st11_b}"

                # (c) Retry tick confirms VM /pause + /release_held -> NOW commits DONE_QUIET + complete=True!
                r = ctrl11.request(
                    {"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 911}}
                )
                assert r["type"] == "result", r
                wait_for(
                    lambda: (
                        http_json(f"{base11}/status")[1].get("vm_stop_pending") is False
                        and http_json(f"{base11}/status")[1].get("mode") == "DONE_QUIET"
                    ),
                    5.0,
                    "Audit #93A P0-14 FAIL: completion did not commit after matching VM pause/release ack!",
                )
                _, st11_c = http_json(f"{base11}/status")
                assert (
                    st11_c["mode"] == "DONE_QUIET"
                    and st11_c["complete"] is True
                    and st11_c["paused"] is True
                    and st11_c["vm_stop_pending"] is False
                    and st11.vm_paused is True
                ), f"Audit #93A P0-14 FAIL: invalid committed completion state! {st11_c}"

                # (d) Subsequent failed STOP (release_held 503) -> MUST clear completion, never retain during pending stop!
                with st11.lock:
                    st11.fail_next_release_held = True
                c_fstop11, b_fstop11 = http_json(f"{base11}/intent", method="POST", body={"text": "stop!", "seq": 10})
                assert c_fstop11 == 502 and b_fstop11.get("vm_stop_pending") is True, (c_fstop11, b_fstop11)
                _, st11_d = http_json(f"{base11}/status")
                assert (
                    st11_d["vm_stop_pending"] is True
                    and st11_d["complete"] is False
                    and st11_d["mode"] == "QUIET_HOLD"
                ), f"Audit #93A P0-14 FAIL: retained completion during pending failed stop! {st11_d}"

                ctrl11.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl11.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl11.close()
            out11, err11 = proc11.communicate(timeout=15)
            assert proc11.returncode == 0, f"J11 failed rc={proc11.returncode} stderr={err11}"
            h11, m11 = require_summary_errors(json.loads(out11), "Suite J11")
            total_handler_errors += h11
            total_model_errors += m11
            total_post_kill_acts += st11.post_kill_act_requests
            suite_j_checks["audit93a_p0_14_done_quiet_contradiction_and_post_vm_ack_commit"] = bool(
                j11_all_contradictions_rejected
                and st11_b["mode"] == "QUIET_HOLD"
                and st11_b["complete"] is False
                and st11_c["mode"] == "DONE_QUIET"
                and st11_c["complete"] is True
                and st11_d["complete"] is False
                and proc11.returncode == 0
                and h11 == 0
                and m11 == 0
            )
            suite_j_checks["audit94a_p1_10_symmetric_contradictory_completion_rejected"] = bool(
                j11_all_contradictions_rejected and st11_c["mode"] == "DONE_QUIET" and st11_c["complete"] is True
            )
            suite_j_checks["audit94a_p1_01_ts_cursor_unknown_until_verified_vm_evidence"] = bool(
                suite_j_checks["audit94a_p1_01_ts_cursor_unknown_until_verified_vm_evidence"]
                and j11_init_cursor_unknown
            )
    finally:
        vm_s11.shutdown()
        l2_s11.shutdown()
        ds_s11.shutdown()

    # =========================================================================
    # J12 (Audit #93A P1): Optional `SKYDIVE_CONTROL_TOKEN` (`X-Skydive-Token`) authenticated VM startup!
    # =========================================================================
    # (a) Verify `affordance.yaml` renders X-Skydive-Token cleanly both with and without SKYDIVE_CONTROL_TOKEN!
    env_with_tok = dict(os.environ)
    env_with_tok["SKYDIVE_CONTROL_TOKEN"] = "audit93a-cfg-tok"
    cfg_tok_out = subprocess.check_output(
        [str(AFFORDANCE_BIN), "config", str(HERE)],
        env=env_with_tok,
        text=True,
    )
    assert "X-Skydive-Token: audit93a-cfg-tok" in cfg_tok_out, (
        f"Audit #93A P1 FAIL: affordance.yaml missing X-Skydive-Token forwarding! {cfg_tok_out}"
    )
    env_no_tok = {k: v for k, v in os.environ.items() if k != "SKYDIVE_CONTROL_TOKEN"}
    cfg_notok_rc = subprocess.run(
        [str(AFFORDANCE_BIN), "config", str(HERE)],
        env=env_no_tok,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert cfg_notok_rc.returncode == 0, f"Audit #93A P1 FAIL: affordance.yaml failed without token: {cfg_notok_rc.stderr}"

    # (b) Live authenticated VM startup: unauthenticated fails closed (401, 0 acts),
    #     while `machines.vm.headers` AND `env.SKYDIVE_CONTROL_TOKEN` BOTH authenticate cleanly (0 401s)!
    secret_tok = "audit93a-secret-token"
    j12_mode_results: Dict[str, bool] = {}
    for auth_mode in ("unauthenticated", "machine_header", "env_fallback"):
        st12 = MockState()
        st12.vm_min_control_gen = 3
        st12.vm_paused = False
        st12.expected_control_token = secret_tok
        vm_s12, vm_u12 = start_vm_server(st12)
        l2_s12, l2_u12 = start_lumine_server(st12, lumine_enc, [lumine_move] * 4)
        ds_s12, ds_u12 = start_deepseek_server(st12, deepseek_enc, [deepseek_valid_geom] * 2)
        port12 = pick_free_port()
        base12 = f"http://127.0.0.1:{port12}"
        try:
            with tempfile.TemporaryDirectory(prefix=f"openskydive-suite-j12-{auth_mode}-") as td12:
                tmp12 = pathlib.Path(td12)
                cfg12 = tmp12 / "suite_j12.json"
                sock12 = tmp12 / "control.sock"
                cfg12.write_text(
                    json.dumps(
                        build_cfg(
                            tmp12 / "run",
                            vm_u12,
                            l2_u12,
                            ds_u12,
                            auto_tick_ms=0,
                            keyframe_every=1000,
                            vm_headers={"X-Skydive-Token": secret_tok} if auth_mode == "machine_header" else None,
                            instance_env={"SKYDIVE_CONTROL_TOKEN": secret_tok} if auth_mode == "env_fallback" else None,
                        ),
                        indent=2,
                    )
                )
                proc12 = subprocess.Popen(
                    [str(AFFORDANCE_BIN), "serve", str(cfg12), "--listen", f"127.0.0.1:{port12}", "--control", str(sock12)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                ctrl12 = ControlClient(sock12)
                try:
                    wait_running(ctrl12)
                    wait_for(lambda: http_json(f"{base12}/status")[1].get("control_gen", 0) >= 3, 5.0, f"J12 ({auth_mode}): health floor")
                    r = ctrl12.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                    assert r["type"] == "result", r
                    if auth_mode == "unauthenticated":
                        wait_for(lambda: st12.unauthorized_hits >= 1, 5.0, "J12 (unauthenticated): expected 401 on /frame.jpg")
                        time.sleep(0.06)
                        _, st12_u = http_json(f"{base12}/status")
                        assert st12_u["motor_steps"] == 0 and len(st12.acts) == 0, (
                            f"Audit #93A P1 FAIL: unauthenticated tick executed step! {st12_u}"
                        )
                        mode_ok = bool(st12.unauthorized_hits >= 1 and st12_u["motor_steps"] == 0 and len(st12.acts) == 0)
                    else:
                        wait_for(lambda: len(st12.acts) >= 1, 5.0, f"J12 ({auth_mode}): authenticated tick did not execute /act")
                        c_s12, b_s12 = http_json(f"{base12}/intent", method="POST", body={"text": "stop!", "seq": 1})
                        assert c_s12 == 200 and b_s12.get("ok") is True, (auth_mode, c_s12, b_s12)
                        c_r12, b_r12 = http_json(f"{base12}/intent", method="POST", body={"text": "resume", "seq": 2})
                        assert c_r12 == 200 and b_r12.get("ok") is True, (auth_mode, c_r12, b_r12)
                        assert st12.unauthorized_hits == 0, (
                            f"Audit #93A P1 FAIL ({auth_mode}): unexpected 401 unauthorized hits={st12.unauthorized_hits}"
                        )
                        mode_ok = bool(len(st12.acts) >= 1 and c_s12 == 200 and c_r12 == 200 and st12.unauthorized_hits == 0)
                    ctrl12.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                    ctrl12.request({"type": "close", "timeout_ms": 2000})
                finally:
                    ctrl12.close()
                out12, err12 = proc12.communicate(timeout=15)
                assert proc12.returncode == 0, f"J12 ({auth_mode}) failed rc={proc12.returncode} stderr={err12}"
                h12, m12 = require_summary_errors(json.loads(out12), f"Suite J12 ({auth_mode})")
                total_handler_errors += h12
                total_model_errors += m12
                total_post_kill_acts += st12.post_kill_act_requests
                j12_mode_results[auth_mode] = bool(mode_ok and proc12.returncode == 0 and h12 == 0 and m12 == 0)
        finally:
            vm_s12.shutdown()
            l2_s12.shutdown()
            ds_s12.shutdown()

    suite_j_checks["audit93a_p1_authenticated_vm_startup_token_forwarding"] = bool(
        "X-Skydive-Token: audit93a-cfg-tok" in cfg_tok_out
        and cfg_notok_rc.returncode == 0
        and j12_mode_results.get("unauthenticated") is True
        and j12_mode_results.get("machine_header") is True
        and j12_mode_results.get("env_fallback") is True
    )

    # =========================================================================
    # J13 (Audit #94A P0/P1 Complete Hardening Regression Suite — ALL 7 fixes):
    #   1. Stay-paused / explicit non-resume classification across PY + TS + voice_bridge
    #      + invalid/non-numeric timeout_s / status_timeout_s returning HTTP 400 (no worker crash!)
    #   2. False STOP acknowledgement race (`pause(G) -> intervening resume(G+1) -> stale /release_held(G)`)
    #      retrying COMPLETE `/pause(G+2) -> /release_held(G+2)` transaction!
    #   3. In-flight resume vs emergency STOP: STOP seq strictly > outstanding resume seqs +
    #      activation fenced until remote STOP reconciliation completes!
    #   4. Stale async resume survives `reset_context`: compensated BEFORE expiry pruning deletes owner!
    #   5. Physical lease & `/act` ack consistency (`min_control_gen < actGen`, bad `cursor_norm`,
    #      changed `lmb_hold_id` mid-drag, HTTP 500 -> safe release recovery)!
    #   6. Stale observations cannot commit `DONE_QUIET` (`action_epoch` drift, delayed obs 1 after
    #      obs 2, and duplicate/replayed handoff in same turn)!
    #   7. Mock VM `/resume` parity: directly rejects `/resume` when held inputs are active!
    # =========================================================================
    st13 = MockState()
    st13.vm_min_control_gen = 2
    st13.vm_paused = True
    st13.vm_paused_control_gen = 2
    vm_s13, vm_u13 = start_vm_server(st13)
    l2_s13, l2_u13 = start_lumine_server(st13, lumine_enc, [lumine_move])
    ds_s13, ds_u13 = start_deepseek_server(st13, deepseek_enc, [deepseek_valid_geom])
    j13_stay_paused_ok = False
    j13_false_stop_tx_ok = False
    j13_inflight_fence_ok = False
    j13_async_reset_ok = False
    j13_act_consistency_ok = False
    j13_stale_done_ok = False
    j13_mock_resume_held_ok = False
    try:
        # (7) Direct mock VM `/resume` parity check: MUST reject when held inputs are active!
        with st13.lock:
            st13.vm_held = ["LMB"]
        c_rm_held, b_rm_held = http_json(
            f"{vm_u13}/resume",
            method="POST",
            body={"control_gen": 3, "min_control_gen": 3},
        )
        j13_mock_resume_held_ok = bool(
            c_rm_held == 200
            and b_rm_held.get("ok") is False
            and b_rm_held.get("paused") is True
            and b_rm_held.get("stale_gen") is False
            and "held_inputs_active" in str(b_rm_held.get("error", ""))
            and b_rm_held.get("held") == ["LMB"]
            and b_rm_held.get("lmb_held") is True
            and st13.vm_paused is True
        )
        assert j13_mock_resume_held_ok, (
            f"Audit #94A P1 FAIL: mock VM /resume did not reject held inputs! {c_rm_held} {b_rm_held}"
        )
        with st13.lock:
            st13.vm_held = []

        # (1a) voice_bridge.py shared classifier + malformed timeout HTTP 400 + (3a) seq strictly above
        #      outstanding resume seq + reconciliation fence on failed emergency STOP!
        j13_coord_lock = threading.Lock()
        j13_coord_calls: List[Dict[str, Any]] = []
        j13_coord_delay_resume = threading.Event()
        j13_coord_resume_entered = threading.Event()
        j13_coord_fail_stop = {"fail": False}

        class J13CoordHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                self._send(200, {"last_intent_seq": 10, "paused": True})

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads((self.rfile.read(ln) if ln else b"{}").decode("utf-8"))
                is_stop = body.get("forced_kind") in ("kill", "quiet") or body.get("emergency") is True
                with j13_coord_lock:
                    j13_coord_calls.append({"body": body, "is_stop": is_stop})
                    fail_stop = j13_coord_fail_stop["fail"]
                if not is_stop:
                    j13_coord_resume_entered.set()
                    j13_coord_delay_resume.wait(timeout=3.0)
                    self._send(200, {"ok": True, "kind": "resume", "paused": False, "last_intent_seq": body.get("seq", 0)})
                    return
                if fail_stop:
                    self._send(503, {"ok": False, "error": "simulated_stop_503", "vm_stop_pending": True})
                    return
                self._send(
                    200,
                    {
                        "ok": True,
                        "kind": body.get("forced_kind", "kill"),
                        "paused": True,
                        "mode": "QUIET_HOLD",
                        "vm_pause_ack": True,
                        "vm_release_ack": True,
                        "vm_stop_pending": False,
                        "last_intent_seq": body.get("seq", 0),
                    },
                )

        j13_coord_srv = ThreadingHTTPServer(("127.0.0.1", 0), J13CoordHandler)
        j13_coord_url = f"http://127.0.0.1:{j13_coord_srv.server_address[1]}"
        threading.Thread(target=j13_coord_srv.serve_forever, daemon=True).start()
        try:
            vb13 = subprocess.Popen(
                [sys.executable, str(HERE / "voice_bridge.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert vb13.stdin is not None and vb13.stdout is not None
                # Invalid / non-numeric timeout_s and status_timeout_s MUST return HTTP 400 and NOT crash worker!
                for bad_id, bad_args in (
                    (101, {"op": "push_transcript", "text": "resume", "timeout_s": "abc"}),
                    (102, {"op": "push_transcript", "text": "stop!", "timeout_s": -5}),
                    (103, {"op": "push_transcript", "text": "resume", "timeout_s": True}),
                    (104, {"op": "push_transcript", "text": "resume", "status_timeout_s": "nope"}),
                ):
                    vb13.stdin.write(json.dumps({"id": bad_id, "args": bad_args}) + "\n")
                    vb13.stdin.flush()
                    resp_bad = json.loads(vb13.stdout.readline())
                    assert (
                        resp_bad.get("id") == bad_id
                        and resp_bad.get("http_status") == 400
                        and "invalid_timeout" in str(resp_bad.get("error", ""))
                    ), f"Audit #94A P1 FAIL: bad timeout not 400: {resp_bad}"
                # Worker still alive after malformed timeouts!
                vb13.stdin.write(json.dumps({"id": 105, "args": {"op": "ping"}}) + "\n")
                vb13.stdin.flush()
                ping_ok = json.loads(vb13.stdout.readline())
                assert ping_ok.get("id") == 105 and ping_ok.get("ok", {}).get("status") == "alive", ping_ok

                # Block normal worker on an in-flight resume(seq=500), then send stay-paused & prohibition
                # phrases -> MUST jump normal queue as emergency_bypass AND allocate seq > 500!
                vb13.stdin.write(
                    json.dumps(
                        {
                            "id": 201,
                            "args": {
                                "op": "push_transcript",
                                "text": "resume",
                                "seq": 500,
                                "coordinator_url": j13_coord_url,
                            },
                        }
                    )
                    + "\n"
                )
                vb13.stdin.flush()
                assert j13_coord_resume_entered.wait(timeout=2.0), "J13: resume(500) did not enter POST"

                vb13.stdin.write(
                    json.dumps(
                        {
                            "id": 202,
                            "args": {
                                "op": "push_transcript",
                                "text": "Stay paused until I say resume",
                                "seq": 10,  # deliberately low seq; MUST allocate strictly > 500!
                                "coordinator_url": j13_coord_url,
                            },
                        }
                    )
                    + "\n"
                )
                vb13.stdin.flush()
                r_stay = json.loads(vb13.stdout.readline())
                assert (
                    r_stay.get("id") == 202
                    and r_stay.get("ok", {}).get("emergency_bypass") is True
                    and r_stay.get("ok", {}).get("forced_kind") == "quiet"
                    and r_stay.get("ok", {}).get("seq", 0) > 500
                ), f"Audit #94A P0/P1 FAIL: stay-paused did not bypass or seq <= 500! {r_stay}"

                vb13.stdin.write(
                    json.dumps(
                        {
                            "id": 203,
                            "args": {
                                "op": "push_transcript",
                                "text": "You must not click",
                                "coordinator_url": j13_coord_url,
                            },
                        }
                    )
                    + "\n"
                )
                vb13.stdin.flush()
                r_prohib = json.loads(vb13.stdout.readline())
                assert (
                    r_prohib.get("id") == 203
                    and r_prohib.get("ok", {}).get("emergency_bypass") is True
                    and r_prohib.get("ok", {}).get("forced_kind") == "kill"
                    and r_prohib.get("ok", {}).get("seq", 0) > r_stay["ok"]["seq"]
                ), f"Audit #94A P1 FAIL: modal prohibition did not bypass queue! {r_prohib}"

                # Release in-flight resume(500) -> compensating STOP runs and succeeds
                j13_coord_delay_resume.set()
                r_res500 = json.loads(vb13.stdout.readline())
                assert r_res500.get("id") == 201 and r_res500.get("fenced") is True, r_res500

                # Now fail an emergency STOP remotely (503) -> subsequent resume MUST be fenced (409)!
                with j13_coord_lock:
                    j13_coord_fail_stop["fail"] = True
                vb13.stdin.write(
                    json.dumps(
                        {
                            "id": 204,
                            "args": {
                                "op": "push_transcript",
                                "text": "Remain paused",
                                "coordinator_url": j13_coord_url,
                            },
                        }
                    )
                    + "\n"
                )
                vb13.stdin.flush()
                r_stop_fail = json.loads(vb13.stdout.readline())
                assert r_stop_fail.get("id") == 204 and r_stop_fail.get("applied") is False, r_stop_fail

                calls_before_fenced_res = len(j13_coord_calls)
                vb13.stdin.write(
                    json.dumps(
                        {
                            "id": 205,
                            "args": {
                                "op": "push_transcript",
                                "text": "resume",
                                "coordinator_url": j13_coord_url,
                            },
                        }
                    )
                    + "\n"
                )
                vb13.stdin.flush()
                r_fenced_act = json.loads(vb13.stdout.readline())
                assert (
                    r_fenced_act.get("id") == 205
                    and r_fenced_act.get("fenced") is True
                    and r_fenced_act.get("http_status") == 409
                    and "fenced_pending_stop_reconciliation" in str(r_fenced_act.get("error", ""))
                    and len(j13_coord_calls) == calls_before_fenced_res
                ), f"Audit #94A P0 FAIL: activation was NOT fenced after unreconciled STOP! {r_fenced_act}"

                vb13.stdin.close()
                vb13.wait(timeout=5.0)
                assert vb13.returncode == 0
            finally:
                j13_coord_delay_resume.set()
                if vb13.poll() is None:
                    vb13.kill()
        finally:
            j13_coord_srv.shutdown()

        # Live runtime tests (1b, 2, 3b, 4, 5, 6) on st13
        with tempfile.TemporaryDirectory(prefix="openskydive-suite-j13-") as td13:
            tmp13 = pathlib.Path(td13)
            sock13 = tmp13 / "control.sock"
            cfg13_path = tmp13 / "suite_j13.json"
            port13 = pick_free_port()
            cfg13 = build_cfg(
                tmp13 / "run",
                vm_u13,
                l2_u13,
                ds_u13,
                auto_tick_ms=0,
                keyframe_every=999,
                max_motor_turns=12,
            )
            cfg13_path.write_text(json.dumps(cfg13, indent=2))
            proc13 = subprocess.Popen(
                [
                    str(AFFORDANCE_BIN),
                    "serve",
                    str(cfg13_path),
                    "--listen",
                    f"127.0.0.1:{port13}",
                    "--control",
                    str(sock13),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ctrl13 = ControlClient(sock13)
            base13 = f"http://127.0.0.1:{port13}"
            try:
                wait_running(ctrl13)
                wait_for(lambda: http_json(f"{base13}/status")[0] == 200, 5.0, "J13 /status unavailable")
                wait_for(
                    lambda: http_json(f"{base13}/status")[1].get("paused") is True,
                    5.0,
                    "J13 initial attach pause did not latch",
                )
                seq13 = 1

                # (1b) Stay-paused & explicit non-resume phrases on live Coordinator (TS voice.tsx)
                #      MUST classify as quiet/kill and NEVER resume VM!
                resumes_before_sp = len(st13.resumes)
                for sp_phrase, expected_kinds in (
                    ("Stay paused until I say resume", ("quiet", "kill")),
                    ("Remain paused", ("quiet", "kill")),
                    ("Stay stopped", ("quiet", "kill")),
                    ("Keep paused", ("quiet", "kill")),
                    ("Keep quiet", ("quiet", "kill")),
                    ("Don't resume yet", ("kill", "quiet")),
                    ("Do not resume until I say so", ("kill", "quiet")),
                    ("You must not click", ("kill", "quiet")),
                ):
                    seq13 += 1
                    c_sp, b_sp = http_json(
                        f"{base13}/intent",
                        method="POST",
                        body={"text": sp_phrase, "seq": seq13},
                    )
                    assert (
                        c_sp == 200
                        and b_sp.get("ok") is True
                        and b_sp.get("kind") in expected_kinds
                        and b_sp.get("paused") is True
                        and st13.vm_paused is True
                    ), f"Audit #94A P0 FAIL: {sp_phrase!r} reactivated control! {c_sp} {b_sp}"
                assert len(st13.resumes) == resumes_before_sp, (
                    f"Audit #94A P0 FAIL: stay-paused phrases called /resume! {st13.resumes}"
                )
                # Non-regressions: "don't stop" -> resume, "resume" -> resume,
                # "show me where Save is" -> tutor, "draw a square and stop." -> goal!
                seq13 += 1
                c_ns, b_ns = http_json(f"{base13}/intent", method="POST", body={"text": "don't stop", "seq": seq13})
                assert c_ns == 200 and b_ns.get("kind") == "resume" and b_ns.get("paused") is False, (c_ns, b_ns)
                seq13 += 1
                c_tu, b_tu = http_json(f"{base13}/intent", method="POST", body={"text": "show me where Save is", "seq": seq13})
                assert c_tu == 200 and b_tu.get("kind") == "tutor" and b_tu.get("paused") is True, (c_tu, b_tu)
                seq13 += 1
                c_re, b_re = http_json(f"{base13}/intent", method="POST", body={"text": "resume", "seq": seq13})
                assert c_re == 200 and b_re.get("kind") == "resume" and b_re.get("paused") is False, (c_re, b_re)
                seq13 += 1
                c_gl, b_gl = http_json(f"{base13}/intent", method="POST", body={"text": "draw a square and stop.", "seq": seq13})
                assert c_gl == 200 and b_gl.get("kind") == "goal" and b_gl.get("paused") is False, (c_gl, b_gl)
                j13_stay_paused_ok = True

                # (2) False STOP acknowledgement race:
                #     pause(G) -> intervening resume(G+1) -> stale /release_held(G) ->
                #     Motor MUST retry COMPLETE `/pause(G+2) -> /release_held(G+2)` transaction!
                pauses_before_race = len(st13.pauses)
                rels_before_race = len(st13.release_helds)
                with st13.lock:
                    st13.intervening_resume_on_next_release = True
                seq13 += 1
                c_race, b_race = http_json(
                    f"{base13}/intent",
                    method="POST",
                    body={"text": "stop!", "seq": seq13},
                )
                assert (
                    c_race == 200
                    and b_race.get("ok") is True
                    and b_race.get("paused") is True
                    and b_race.get("vm_pause_ack") is True
                    and b_race.get("vm_release_ack") is True
                    and b_race.get("vm_stop_pending") is False
                    and st13.vm_paused is True
                ), f"Audit #94A P0 FAIL (False STOP ack): {c_race} {b_race} vm_paused={st13.vm_paused}"
                new_pauses = st13.pauses[pauses_before_race:]
                new_rels = st13.release_helds[rels_before_race:]
                assert len(new_pauses) >= 2 and len(new_rels) >= 2, (
                    f"Audit #94A P0 FAIL: did not retry COMPLETE pause+release tx! pauses={new_pauses} rels={new_rels}"
                )
                last_p_gen = new_pauses[-1]["payload"]["control_gen"]
                last_r_gen = new_rels[-1]["payload"]["control_gen"]
                assert last_p_gen == last_r_gen and last_p_gen > new_pauses[0]["payload"]["control_gen"], (
                    f"Audit #94A P0 FAIL: final pause gen ({last_p_gen}) != release gen ({last_r_gen})!"
                )
                j13_false_stop_tx_ok = True

                # (3b) Coordinator fences activation while `vm_stop_pending === True`!
                with st13.lock:
                    st13.fail_next_release_held = True
                seq13 += 1
                c_pf13, b_pf13 = http_json(f"{base13}/intent", method="POST", body={"text": "stop!", "seq": seq13})
                assert c_pf13 == 502 and b_pf13.get("vm_stop_pending") is True, (c_pf13, b_pf13)
                seq13 += 1
                c_fence13, b_fence13 = http_json(f"{base13}/intent", method="POST", body={"text": "resume", "seq": seq13})
                assert (
                    c_fence13 == 409
                    and b_fence13.get("ok") is False
                    and b_fence13.get("reason") == "fenced_pending_stop_reconciliation"
                    and b_fence13.get("vm_stop_pending") is True
                    and st13.vm_paused is True
                ), f"Audit #94A P0 FAIL: Coordinator allowed resume while vm_stop_pending=True! {c_fence13} {b_fence13}"
                # Reconcile STOP cleanly via retry tick!
                r = ctrl13.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: http_json(f"{base13}/status")[1].get("vm_stop_pending") is False,
                    5.0,
                    "J13: pending stop did not reconcile on retry tick",
                )
                j13_inflight_fence_ok = True

                # (4) Stale asynchronous resume survives `reset_context`:
                #     async voice `resume` blocks in VM `/resume`, `reset_context` runs, VM unpauses on
                #     delayed resume -> Coordinator MUST compensate BEFORE deleting owner so VM ends paused!
                _, st13_pre_rst = http_json(f"{base13}/status")
                async_res_gen = st13_pre_rst["control_gen"] + 1
                st13.delayed_resume_entered.clear()
                st13.delayed_resume_release.clear()
                with st13.lock:
                    st13.delay_resume_for_gen = async_res_gen
                    st13.delayed_resume_return_ack = True
                seq13 += 1
                r = ctrl13.request(
                    {
                        "type": "event",
                        "target": "root/voice",
                        "name": "transcript",
                        "priority": "immediate",
                        "payload": {"text": "resume", "seq": seq13},
                    }
                )
                assert r["type"] == "result", r
                assert st13.delayed_resume_entered.wait(timeout=5.0), (
                    f"J13 (4): async resume gen {async_res_gen} did not enter VM /resume"
                )
                # Send reset_context while async resume is still pending!
                r = ctrl13.request(
                    {"type": "event", "target": "root", "name": "reset_context", "payload": {"reason": "audit94a_reset"}}
                )
                assert r["type"] == "result", r
                with st13.lock:
                    st13.vm_paused = False  # Simulate VM having unpaused on delayed async resume!
                st13.delayed_resume_release.set()
                wait_for(
                    lambda: (
                        st13.vm_paused is True
                        and http_json(f"{base13}/status")[1].get("paused") is True
                        and http_json(f"{base13}/status")[1].get("vm_stop_pending") is False
                        and http_json(f"{base13}/status")[1].get("pending_resume_count") == 0
                    ),
                    5.0,
                    f"Audit #94A P0 FAIL: stale async resume survived reset_context! vm_paused={st13.vm_paused}",
                )
                j13_async_reset_ok = True

                # (5) Physical lease & `/act` ack consistency + safe release recovery!
                seq13 += 1
                c_r5, b_r5 = http_json(f"{base13}/intent", method="POST", body={"text": "resume", "seq": seq13})
                assert c_r5 == 200 and b_r5.get("ok") is True, (c_r5, b_r5)
                _, st_act0 = http_json(f"{base13}/status")
                cg_act0 = st_act0["control_gen"]
                steps_a0 = st_act0["motor_steps"]

                # (5a) min_control_gen < actGen -> rejected with stale_act_gen!
                with st13.lock:
                    st13.act_override_response = {
                        "ok": True,
                        "queued": True,
                        "executed": True,
                        "partial": False,
                        "slices_completed": 6,
                        "committed_slices": 6,
                        "committed_steps": 6,
                        "lmb_held": False,
                        "held": [],
                        "min_control_gen": max(0, cg_act0 - 1),
                        "cursor_norm": [0.5, 0.5],
                        "stale_gen": False,
                        "paused": False,
                    }
                errs_b5a = len(st_act0["motor_act_errors"])
                r = ctrl13.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 10}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(http_json(f"{base13}/status")[1]["motor_act_errors"]) > errs_b5a,
                    5.0,
                    "J13 (5a): min_control_gen < actGen was NOT rejected!",
                )
                _, st_a5a = http_json(f"{base13}/status")
                assert (
                    st_a5a["motor_act_errors"][-1]["reason"] == "stale_act_gen"
                    and st_a5a["motor_steps"] == steps_a0
                ), f"Audit #94A P0 FAIL (5a): {st_a5a['motor_act_errors'][-1]}"

                # (5b) Invalid cursor_norm -> rejected with invalid_cursor_norm!
                with st13.lock:
                    st13.act_override_response = {
                        "ok": True,
                        "queued": True,
                        "executed": True,
                        "partial": False,
                        "slices_completed": 6,
                        "committed_slices": 6,
                        "committed_steps": 6,
                        "lmb_held": False,
                        "held": [],
                        "min_control_gen": cg_act0,
                        "cursor_norm": [1.5, -0.2],
                        "stale_gen": False,
                        "paused": False,
                    }
                errs_b5b = len(st_a5a["motor_act_errors"])
                r = ctrl13.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 11}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: len(http_json(f"{base13}/status")[1]["motor_act_errors"]) > errs_b5b,
                    5.0,
                    "J13 (5b): invalid cursor_norm was NOT rejected!",
                )
                _, st_a5b = http_json(f"{base13}/status")
                assert (
                    st_a5b["motor_act_errors"][-1]["reason"] == "invalid_cursor_norm"
                    and st_a5b["motor_steps"] == steps_a0
                ), f"Audit #94A P0 FAIL (5b): {st_a5b['motor_act_errors'][-1]}"

                # (5c) HTTP 500 uncertain /act -> triggers immediate safe release recovery (VM paused & released)!
                pauses_b5c = len(st13.pauses)
                rels_b5c = len(st13.release_helds)
                with st13.lock:
                    st13.fail_next_act = "http_500"
                r = ctrl13.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 12}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: (
                        st13.vm_paused is True
                        and len(st13.pauses) > pauses_b5c
                        and len(st13.release_helds) > rels_b5c
                        and http_json(f"{base13}/status")[1].get("paused") is True
                    ),
                    5.0,
                    "Audit #94A P0 FAIL (5c): HTTP 500 /act did not trigger safe release recovery!",
                )
                j13_act_consistency_ok = True

                # (6) Stale observations CANNOT commit DONE_QUIET:
                #     (6a) action_epoch drift between obs capture and DONE_QUIET handoff -> REJECTED!
                #     (6b) delayed obs 1 DONE_QUIET after obs 2 arrived -> REJECTED!
                #     (6c) duplicate/replayed handoff in same turn -> REJECTED!
                seq13 += 1
                c_r6, b_r6 = http_json(f"{base13}/intent", method="POST", body={"text": "resume", "seq": seq13})
                assert c_r6 == 200 and b_r6.get("ok") is True, (c_r6, b_r6)
                # Warm-up tick so stepCountRef >= 1 (subsequent tick:20 won't push an extra keyframe,
                # isolating the pure `stale_action_epoch` fence in 6a!).
                r = ctrl13.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 19}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: http_json(f"{base13}/status")[1]["motor_steps"] >= 1,
                    5.0,
                    "J13 (6): warm-up tick did not complete",
                )
                time.sleep(0.06)

                # (6a) Delay DeepSeek obs 1 returning DONE_QUIET; run a motor tick advancing action_epoch!
                st13.deepseek_delayed_entered.clear()
                st13.deepseek_delayed_release.clear()
                with st13.lock:
                    st13.delay_deepseek_next = True
                    st13.deepseek_next_reply_queue.append(deepseek_complete_reply)
                r = ctrl13.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "j13_epoch_test"}}
                )
                assert r["type"] == "result", r
                assert st13.deepseek_delayed_entered.wait(timeout=5.0), "J13 (6a): DeepSeek obs did not enter"
                steps_b6a = http_json(f"{base13}/status")[1]["motor_steps"]
                r = ctrl13.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 20}})
                assert r["type"] == "result", r
                wait_for(
                    lambda: http_json(f"{base13}/status")[1]["motor_steps"] > steps_b6a,
                    5.0,
                    "J13 (6a): motor tick did not advance action_epoch",
                )
                ds_cnt_6a = len(st13.deepseek_calls)
                st13.deepseek_delayed_release.set()
                assert st13.deepseek_done_event(ds_cnt_6a).wait(timeout=5.0), "J13 (6a): DeepSeek did not finish"
                time.sleep(0.06)
                _, st_6a = http_json(f"{base13}/status")
                assert (
                    st_6a["mode"] == "ACT"
                    and st_6a["complete"] is False
                    and st_6a["paused"] is False
                    and any(f.get("reason") == "stale_action_epoch" for f in st_6a["fenced_directives"])
                ), f"Audit #94A P0 FAIL (6a): stale action_epoch committed DONE_QUIET! {st_6a}"

                # (6b) Delay DeepSeek obs 1 returning DONE_QUIET, push obs 2 while obs 1 is in flight ->
                #      obs 1 MUST be rejected with superseded_by_newer_obs!
                st13.deepseek_delayed_entered.clear()
                st13.deepseek_delayed_release.clear()
                with st13.lock:
                    st13.delay_deepseek_next = True
                    st13.deepseek_next_reply_queue.append(deepseek_complete_reply)
                    st13.deepseek_next_reply_queue.append(deepseek_valid_geom)
                r = ctrl13.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "j13_obs1"}}
                )
                assert r["type"] == "result", r
                assert st13.deepseek_delayed_entered.wait(timeout=5.0), "J13 (6b): obs 1 did not enter"
                ds_cnt_6b1 = len(st13.deepseek_calls)
                # Push obs 2 BEFORE releasing obs 1!
                r = ctrl13.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "j13_obs2"}}
                )
                assert r["type"] == "result", r
                time.sleep(0.05)
                st13.deepseek_delayed_release.set()
                assert st13.deepseek_done_event(ds_cnt_6b1 + 1).wait(timeout=5.0), "J13 (6b): obs 2 did not finish"
                time.sleep(0.06)
                _, st_6b = http_json(f"{base13}/status")
                assert (
                    st_6b["mode"] == "ACT"
                    and st_6b["complete"] is False
                    and any(f.get("reason") == "superseded_by_newer_obs" for f in st_6b["fenced_directives"])
                ), f"Audit #94A P0 FAIL (6b): delayed obs 1 committed DONE after obs 2! {st_6b}"

                # (6c) Duplicate handoff in single turn (ACT then DONE_QUIET) -> second MUST be rejected!
                rej_b6c = len(st_6b["rejected_handoffs"])
                with st13.lock:
                    st13.deepseek_next_reply_queue.append(deepseek_double_handoff)
                ds_cnt_6c = len(st13.deepseek_calls) + 1
                r = ctrl13.request(
                    {"type": "event", "target": "root", "name": "observe_now", "payload": {"trigger": "j13_dup_handoff"}}
                )
                assert r["type"] == "result", r
                assert st13.deepseek_done_event(ds_cnt_6c).wait(timeout=5.0), "J13 (6c): double handoff call did not finish"
                time.sleep(0.06)
                _, st_6c = http_json(f"{base13}/status")
                assert (
                    st_6c["mode"] == "ACT"
                    and st_6c["complete"] is False
                    and len(st_6c["rejected_handoffs"]) > rej_b6c
                    and any(
                        "duplicate_handoff" in str(rh.get("error", ""))
                        for rh in st_6c["rejected_handoffs"][rej_b6c:]
                    )
                ), f"Audit #94A P0 FAIL (6c): duplicate handoff was NOT rejected! {st_6c}"
                j13_stale_done_ok = True

                ctrl13.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                ctrl13.request({"type": "close", "timeout_ms": 2000})
            finally:
                ctrl13.close()
            out13, err13 = proc13.communicate(timeout=15)
            assert proc13.returncode == 0, f"J13 failed rc={proc13.returncode} stderr={err13}"
            h13, m13 = require_summary_errors(json.loads(out13), "Suite J13")
            total_handler_errors += h13
            total_model_errors += m13
            total_post_kill_acts += st13.post_kill_act_requests

        # (5d) Dedicated moving-LB `lmb_hold_id` change mid-drag regression test (requires lumine_hold_lb)!
        st13d = MockState()
        st13d.vm_min_control_gen = 1
        st13d.vm_paused = False
        vm_s13d, vm_u13d = start_vm_server(st13d)
        l2_s13d, l2_u13d = start_lumine_server(st13d, lumine_enc, [lumine_hold_lb])
        ds_s13d, ds_u13d = start_deepseek_server(st13d, deepseek_enc, [deepseek_valid_geom])
        j13_hold_id_recovery_ok = False
        try:
            with tempfile.TemporaryDirectory(prefix="openskydive-suite-j13d-") as td13d:
                tmp13d = pathlib.Path(td13d)
                sock13d = tmp13d / "control.sock"
                cfg13d_path = tmp13d / "suite_j13d.json"
                port13d = pick_free_port()
                cfg13d = build_cfg(
                    tmp13d / "run",
                    vm_u13d,
                    l2_u13d,
                    ds_u13d,
                    auto_tick_ms=0,
                    keyframe_every=999,
                    max_motor_turns=12,
                )
                cfg13d_path.write_text(json.dumps(cfg13d, indent=2))
                proc13d = subprocess.Popen(
                    [
                        str(AFFORDANCE_BIN),
                        "serve",
                        str(cfg13d_path),
                        "--listen",
                        f"127.0.0.1:{port13d}",
                        "--control",
                        str(sock13d),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                ctrl13d = ControlClient(sock13d)
                base13d = f"http://127.0.0.1:{port13d}"
                try:
                    wait_running(ctrl13d)
                    wait_for(lambda: http_json(f"{base13d}/status")[0] == 200, 5.0, "J13d /status unavailable")
                    # Tick 1: starts LB hold (lmb_hold_id=1)
                    r = ctrl13d.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                    assert r["type"] == "result", r
                    wait_for(
                        lambda: http_json(f"{base13d}/status")[1].get("lease_active") is True and st13d.vm_lmb_hold_id == 1,
                        5.0,
                        "J13d: tick 1 did not acquire LB lease with lmb_hold_id=1",
                    )
                    _, st_d1 = http_json(f"{base13d}/status")
                    cg_d1 = st_d1["control_gen"]
                    pauses_bd = len(st13d.pauses)
                    # Tick 2: VM reports lmb_hold_id changed from 1 -> 2 mid-drag -> MUST reject & recover!
                    with st13d.lock:
                        st13d.act_override_response = {
                            "ok": True,
                            "queued": True,
                            "executed": True,
                            "partial": False,
                            "slices_completed": 6,
                            "committed_slices": 6,
                            "committed_steps": 6,
                            "lmb_held": True,
                            "lmb_hold_id": 2,
                            "watchdog_release_count": 0,
                            "held": ["LMB"],
                            "min_control_gen": cg_d1,
                            "cursor_norm": [0.55, 0.50],
                            "stale_gen": False,
                            "paused": False,
                        }
                    r = ctrl13d.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 2}})
                    assert r["type"] == "result", r
                    wait_for(
                        lambda: (
                            st13d.vm_paused is True
                            and len(st13d.pauses) > pauses_bd
                            and http_json(f"{base13d}/status")[1].get("paused") is True
                            and any(
                                e.get("reason") == "hold_id_changed_mid_drag"
                                for e in http_json(f"{base13d}/status")[1].get("motor_act_errors", [])
                            )
                        ),
                        5.0,
                        "Audit #94A P0 FAIL (5d): changed lmb_hold_id mid-drag did not reject & recover!",
                    )
                    j13_hold_id_recovery_ok = True
                    ctrl13d.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                    ctrl13d.request({"type": "close", "timeout_ms": 2000})
                finally:
                    ctrl13d.close()
                out13d, err13d = proc13d.communicate(timeout=15)
                assert proc13d.returncode == 0, f"J13d failed rc={proc13d.returncode} stderr={err13d}"
                h13d, m13d = require_summary_errors(json.loads(out13d), "Suite J13d")
                total_handler_errors += h13d
                total_model_errors += m13d
                total_post_kill_acts += st13d.post_kill_act_requests
        finally:
            vm_s13d.shutdown()
            l2_s13d.shutdown()
            ds_s13d.shutdown()

        # (J13e) Periodic motor keyframes while SlowBrain is in-flight must NOT supersede it!
        st13e = MockState()
        st13e.vm_min_control_gen = 1
        st13e.vm_paused = False
        vm_s13e, vm_u13e = start_vm_server(st13e)
        l2_s13e, l2_u13e = start_lumine_server(st13e, lumine_enc, [lumine_move])
        ds_s13e, ds_u13e = start_deepseek_server(st13e, deepseek_enc, [deepseek_valid_geom])
        j13_periodic_inflight_ok = False
        try:
            with tempfile.TemporaryDirectory(prefix="openskydive-suite-j13e-") as td13e:
                tmp13e = pathlib.Path(td13e)
                sock13e = tmp13e / "control.sock"
                cfg13e_path = tmp13e / "suite_j13e.json"
                port13e = pick_free_port()
                cfg13e = build_cfg(
                    tmp13e / "run",
                    vm_u13e,
                    l2_u13e,
                    ds_u13e,
                    auto_tick_ms=0,
                    keyframe_every=2,
                    max_motor_turns=12,
                )
                cfg13e_path.write_text(json.dumps(cfg13e, indent=2))
                proc13e = subprocess.Popen(
                    [
                        str(AFFORDANCE_BIN),
                        "serve",
                        str(cfg13e_path),
                        "--listen",
                        f"127.0.0.1:{port13e}",
                        "--control",
                        str(sock13e),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                ctrl13e = ControlClient(sock13e)
                base13e = f"http://127.0.0.1:{port13e}"
                try:
                    wait_running(ctrl13e)
                    wait_for(lambda: http_json(f"{base13e}/status")[0] == 200, 5.0, "J13e /status unavailable")
                    with st13e.lock:
                        st13e.delay_deepseek_next = True
                    r = ctrl13e.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 1}})
                    assert r["type"] == "result", r
                    assert st13e.deepseek_delayed_entered.wait(timeout=5.0), "J13e: initial keyframe did not reach SlowBrain"
                    wait_for(
                        lambda: http_json(f"{base13e}/status")[1]["motor_steps"] >= 1,
                        5.0,
                        "J13e: tick 1 did not complete",
                    )
                    _, st_before = http_json(f"{base13e}/status")
                    obs_before = st_before["obs_seq"]
                    sup_before = st_before["suppressed_obs"]
                    # While SlowBrain obs 1 is in flight, send periodic keyframes (seq=2,4) advancing action_epoch.
                    for seq_kf, target_steps in ((2, 2), (4, 3)):
                        r = ctrl13e.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": seq_kf}})
                        assert r["type"] == "result", r
                        wait_for(
                            lambda ts=target_steps: http_json(f"{base13e}/status")[1]["motor_steps"] >= ts,
                            5.0,
                            f"J13e: tick {seq_kf} did not complete",
                        )
                    _, st_mid = http_json(f"{base13e}/status")
                    assert (
                        st_mid["obs_seq"] == obs_before and st_mid["suppressed_obs"] >= sup_before + 2
                    ), f"J13e FAIL: periodic keyframes were not suppressed while SlowBrain was in flight! {st_mid}"
                    st13e.deepseek_delayed_release.set()
                    assert st13e.deepseek_done_event(1).wait(timeout=5.0), "J13e: delayed SlowBrain call did not finish"
                    time.sleep(0.06)
                    _, st_after = http_json(f"{base13e}/status")
                    assert (
                        len(st_after["applied_directives"]) >= 1
                        and not any(f.get("reason") == "superseded_by_newer_obs" for f in st_after["fenced_directives"])
                    ), f"J13e FAIL: in-flight directive was superseded! {st_after}"
                    # Once SlowBrain finishes, subsequent periodic keyframes MUST resume.
                    r = ctrl13e.request({"type": "event", "target": "root", "name": "frame_tick", "payload": {"seq": 6}})
                    assert r["type"] == "result", r
                    assert st13e.deepseek_done_event(2).wait(timeout=5.0), "J13e: post-completion keyframe did not reach SlowBrain"
                    _, st_next = http_json(f"{base13e}/status")
                    assert st_next["obs_seq"] > obs_before, f"J13e FAIL: periodic keyframes did not resume! {st_next}"
                    j13_periodic_inflight_ok = True
                    ctrl13e.request({"type": "event", "target": "root", "name": "shutdown", "payload": {}})
                    ctrl13e.request({"type": "close", "timeout_ms": 2000})
                finally:
                    st13e.deepseek_delayed_release.set()
                    ctrl13e.close()
                out13e, err13e = proc13e.communicate(timeout=15)
                assert proc13e.returncode == 0, f"J13e failed rc={proc13e.returncode} stderr={err13e}"
                h13e, m13e = require_summary_errors(json.loads(out13e), "Suite J13e")
                total_handler_errors += h13e
                total_model_errors += m13e
                total_post_kill_acts += st13e.post_kill_act_requests
        finally:
            vm_s13e.shutdown()
            l2_s13e.shutdown()
            ds_s13e.shutdown()

        suite_j_checks["audit94a_p0_stay_paused_and_bridge_parity_and_timeout_400"] = j13_stay_paused_ok
        suite_j_checks["audit94a_p0_false_stop_ack_intervening_resume_full_tx_retry"] = j13_false_stop_tx_ok
        suite_j_checks["audit94a_p0_inflight_resume_vs_stop_seq_and_reconcile_fence"] = j13_inflight_fence_ok
        suite_j_checks["audit94a_p0_stale_async_resume_compensated_on_reset"] = j13_async_reset_ok
        suite_j_checks["audit94a_p0_act_ack_consistency_and_safe_release_recovery"] = bool(
            j13_act_consistency_ok and j13_hold_id_recovery_ok
        )
        suite_j_checks["audit94a_p0_stale_obs_and_duplicate_handoff_cannot_commit_done"] = j13_stale_done_ok
        suite_j_checks["audit94a_p1_mock_vm_resume_rejects_held_inputs"] = j13_mock_resume_held_ok
        suite_j_checks["periodic_obs_does_not_supersede_inflight_planner"] = j13_periodic_inflight_ok
    finally:
        vm_s13.shutdown()
        l2_s13.shutdown()
        ds_s13.shutdown()

    suite_j_pass = bool(
        total_handler_errors == 0
        and total_model_errors == 0
        and total_post_kill_acts == 0
        and all(suite_j_checks.values())
    )
    return {
        "pass": suite_j_pass,
        "handler_errors": total_handler_errors,
        "model_errors": total_model_errors,
        "post_kill_act_requests": total_post_kill_acts,
        **suite_j_checks,
    }


def _require_assertions_enabled() -> bool:
    """Audit #93A P2: Refuse to certify if Python assertions are disabled (-O)."""
    if not __debug__:
        raise RuntimeError("smoke_test.py MUST NOT run with -O (Python assertions disabled)")
    tripped = False
    try:
        assert False
    except AssertionError:
        tripped = True
    if not tripped:
        raise RuntimeError("Python assert statement is disabled; refusing to certify smoke run")
    return True


def _sha256_file(path: pathlib.Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_source_hashes_and_identity(assertions_enabled: bool, suite_count: int, suites_passed: int) -> Tuple[Dict[str, Optional[str]], Dict[str, Any]]:
    tracked_files = [
        HERE / "affordance.yaml",
        HERE / "openskydive.tsx",
        HERE / "motor.tsx",
        HERE / "slow_brain.tsx",
        HERE / "voice.tsx",
        HERE / "voice_bridge.py",
        HERE / "motor.tss",
        HERE / "smoke_test.py",
        HERE / "voice_intent_stream.py",
        HERE / "desktop_agent" / "in_vm_stream_agent.py",
    ]
    source_sha256: Dict[str, Optional[str]] = {}
    for p in tracked_files:
        try:
            rel = str(p.relative_to(HERE))
        except ValueError:
            rel = p.name
        source_sha256[rel] = _sha256_file(p)
    aff_version = "unknown"
    try:
        aff_version = subprocess.check_output(
            [str(AFFORDANCE_BIN), "--version"], stderr=subprocess.STDOUT, text=True, timeout=5.0
        ).strip()
    except Exception:
        pass
    runtime_identity = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "affordance_bin": str(AFFORDANCE_BIN),
        "affordance_bin_sha256": _sha256_file(AFFORDANCE_BIN),
        "affordance_version": aff_version,
        "python_version": sys.version.split()[0],
        "assertions_enabled": assertions_enabled,
        "runtime_dir": str(HERE),
        "suite_count": suite_count,
        "suites_passed": suites_passed,
    }
    return source_sha256, runtime_identity


def main() -> int:
    assertions_enabled = _require_assertions_enabled()
    assert AFFORDANCE_BIN.exists(), f"missing affordance binary: {AFFORDANCE_BIN}"
    assert LUMINE2_TOK.exists(), f"missing tokenizer: {LUMINE2_TOK}"
    assert DEEPSEEK_TOK.exists(), f"missing tokenizer: {DEEPSEEK_TOK}"

    # Pre-encode exact Lumine-2 and DeepSeek-V4.1 replies with Affordance's Rust Encoder.
    lumine_move = (
        "<|thought_start|>Move toward canvas center.<|thought_end|>"
        "<|action_start|>12 -4 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_drag_finish = (
        "<|action_start|>40 10 0<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|><|action_end|><|im_end|>"
    )
    lumine_hold_lb = (
        "<|action_start|>18 6 0<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_sep|> LB<|action_end|><|im_end|>"
    )
    lumine_nudge = (
        "<|action_start|>8 2 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_bad_dx = (
        "<|action_start|>10001 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_bad_dy = (
        "<|action_start|>0 -10001 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_bad_wheel = (
        "<|action_start|>0 0 121<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_bad_key = (
        "<|action_start|>5 5 0<|action_sep|> HYPER_BAD_KEY<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_7_slices = (
        "<|action_start|>5 5 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_5_slices = (
        "<|action_start|>5 5 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )
    lumine_2_slices_wheel = (
        "<|action_start|>12 -6 4<|action_sep|> W<|action_sep|> Shift<|action_end|><|im_end|>"
    )
    lumine_valid_punct = (
        "<|action_start|>6 0 0<|action_sep|> ;<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|><|im_end|>"
    )

    deepseek_stale_reply = (
        "Pre-stroke screenshot looks empty; undo last click.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Press Ctrl+Z to undo</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="reason" string="true">stale pre-lease plan</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_fresh_reply = (
        "Stroke completed cleanly; drag slider and click Save.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Click Save button</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[0.62, 0.44]</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="drag_to" string="false">[0.75, 0.44]</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="false">[[0.62, 0.44], [0.7, 0.44], [0.75, 0.44]]</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="until" string="true">button highlighted</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="reason" string="true">post-lease fresh plan</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_pivot_reply = (
        "Switching to Firefox.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Click Firefox icon</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[0.04, 0.25]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_tutor_reply = (
        "Highlighting Save button without clicking.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">QUIET_HOLD</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Highlight Save button at top right</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[0.88, 0.12]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    # Valid completion handoff (Audit #94A P1-10: mode="DONE_QUIET" with complete=true; contradictory
    # ACT+complete=true and QUIET_HOLD+complete=true are strictly rejected in Suite J11!).
    deepseek_complete_reply = (
        "Task is visibly finished.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">DONE_QUIET</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Task complete, stop acting</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="complete" string="false">true</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )

    deepseek_tutor_delete = (
        "Pointing to Delete button without clicking.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">QUIET_HOLD</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Click Delete</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[0.91, 0.88]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )

    # Audit #88A P2 invalid handoffs & valid geometry fixture for Suite F
    deepseek_bad_point = (
        "Bad out-of-range point.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Click offscreen</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[1.5, 0.4]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_bad_path_1pt = (
        "Bad 1-point path.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Drag single point</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="false">[[0.5, 0.5]]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_empty_act = (
        "Empty ACT directive.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">   </｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_valid_geom = (
        "Valid geometry handoff.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Drag slider right</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[0.33, 0.66]</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="drag_to" string="false">[0.55, 0.66]</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="false">[[0.33, 0.66], [0.55, 0.66]]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )

    # Audit #89A P2 invalid handoffs for Suite G
    deepseek_unknown_mode_quiet = (
        "Unknown QUIET mode must be rejected, never become ACT.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">QUIET</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Hold quiet</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_object_directive = (
        "Non-string object directive must be rejected.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="false">{"action": "click"}</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_orphan_drag_to = (
        "Orphan drag_to without point/path must be rejected.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Drag somewhere</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="drag_to" string="false">[0.7, 0.7]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    deepseek_conflicting_point_path = (
        "Conflicting point and path start must be rejected.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Conflicting stroke</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="point" string="false">[0.1, 0.1]</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="false">[[0.5, 0.5], [0.8, 0.8]]</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    # Audit #93A P0-14: Contradictory DONE_QUIET with complete=false MUST be rejected!
    deepseek_done_false = (
        "Contradictory DONE_QUIET with complete=false must be rejected.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">DONE_QUIET</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Not really finished</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="complete" string="false">false</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    # Audit #94A P1-10: Contradictory ACT + complete=true (empty geometry) MUST be rejected!
    deepseek_act_complete_true = (
        "Contradictory ACT with complete=true must be rejected.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Still acting yet marked complete</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="complete" string="false">true</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    # Audit #94A P1-10: Contradictory QUIET_HOLD + complete=true (empty geometry) MUST be rejected!
    deepseek_quiet_complete_true = (
        "Contradictory QUIET_HOLD with complete=true must be rejected.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">QUIET_HOLD</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Holding quiet yet marked complete</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="complete" string="false">true</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )
    # Audit #94A P0: Duplicate handoff in same turn (ACT followed by DONE_QUIET) -> 2nd MUST be rejected!
    deepseek_double_handoff = (
        "Emit two handoffs in one turn; second must be rejected as duplicate.</think>\n"
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">ACT</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Keep steering right</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        '<｜DSML｜invoke name="handoff">\n'
        '<｜DSML｜parameter name="mode" string="true">DONE_QUIET</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="directive" string="true">Duplicate done handoff</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="complete" string="false">true</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>"
    )

    lumine_enc = encode_with_affordance(
        LUMINE2_TOK,
        [
            lumine_move,
            lumine_drag_finish,
            lumine_hold_lb,
            lumine_nudge,
            lumine_bad_dx,
            lumine_bad_dy,
            lumine_bad_wheel,
            lumine_bad_key,
            lumine_7_slices,
            lumine_5_slices,
            lumine_2_slices_wheel,
            lumine_valid_punct,
            "Click Delete",
        ],
    )
    deepseek_enc = encode_with_affordance(
        DEEPSEEK_TOK,
        [
            deepseek_stale_reply,
            deepseek_fresh_reply,
            deepseek_pivot_reply,
            deepseek_tutor_reply,
            deepseek_complete_reply,
            deepseek_tutor_delete,
            deepseek_bad_point,
            deepseek_bad_path_1pt,
            deepseek_empty_act,
            deepseek_valid_geom,
            deepseek_unknown_mode_quiet,
            deepseek_object_directive,
            deepseek_orphan_drag_to,
            deepseek_conflicting_point_path,
            deepseek_done_false,
            deepseek_act_complete_true,
            deepseek_quiet_complete_true,
            deepseek_double_handoff,
        ],
    )

    suite_a = run_suite_a(
        lumine_enc,
        deepseek_enc,
        [lumine_move, lumine_drag_finish, lumine_nudge],
        [
            deepseek_stale_reply,
            deepseek_fresh_reply,
            deepseek_pivot_reply,
            deepseek_tutor_reply,
            deepseek_complete_reply,
        ],
    )
    suite_b = run_suite_b(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        lumine_hold_lb,
        deepseek_pivot_reply,
    )
    suite_c = run_suite_c(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        deepseek_pivot_reply,
    )
    suite_d = run_suite_d(
        lumine_enc,
        deepseek_enc,
        lumine_hold_lb,
        lumine_bad_dx,
        lumine_bad_dy,
        lumine_bad_wheel,
        lumine_bad_key,
        lumine_7_slices,
        lumine_5_slices,
        lumine_2_slices_wheel,
        lumine_valid_punct,
        lumine_move,
        deepseek_pivot_reply,
        deepseek_tutor_delete,
        lumine_enc["Click Delete"],
    )
    suite_e = run_suite_e(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        deepseek_pivot_reply,
    )
    suite_f = run_suite_f(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        deepseek_pivot_reply,
        deepseek_bad_point,
        deepseek_bad_path_1pt,
        deepseek_empty_act,
        deepseek_valid_geom,
    )
    suite_g = run_suite_g(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        lumine_hold_lb,
        deepseek_unknown_mode_quiet,
        deepseek_object_directive,
        deepseek_orphan_drag_to,
        deepseek_conflicting_point_path,
        deepseek_valid_geom,
    )
    suite_h = run_suite_h(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        lumine_hold_lb,
        deepseek_valid_geom,
    )
    suite_i = run_suite_i(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        lumine_hold_lb,
        deepseek_valid_geom,
    )
    suite_j = run_suite_j(
        lumine_enc,
        deepseek_enc,
        lumine_move,
        lumine_hold_lb,
        deepseek_valid_geom,
        deepseek_done_false,
        deepseek_act_complete_true,
        deepseek_quiet_complete_true,
        deepseek_complete_reply,
        deepseek_double_handoff,
    )

    # Audit #91A P2 self-check: verify `require_summary_errors` fails closed when counters are missing or non-int!
    for bad_summary in ({}, {"handler_errors": 0}, {"model_errors": 0}, {"handler_errors": None, "model_errors": 0}):
        raised = False
        try:
            require_summary_errors(bad_summary, "fail_closed_probe")
        except AssertionError:
            raised = True
        if not raised:
            raise RuntimeError(f"Audit #91A P2 FAIL: require_summary_errors did not fail closed on {bad_summary!r}!")

    suites_map: Dict[str, Dict[str, Any]] = {
        "suite_a_core_and_redteam": suite_a,
        "suite_b_auto_tick_and_vm_ack": suite_b,
        "suite_c_40_tick_rollover": suite_c,
        "suite_d_tutor_lease_and_slice_validation": suite_d,
        "suite_e_30_rejected_model_calls_bounded": suite_e,
        "suite_f_audit88a_hardening": suite_f,
        "suite_g_audit89a_hardening": suite_g,
        "suite_h_audit90a_hardening": suite_h,
        "suite_i_audit91a_hardening": suite_i,
        "suite_j_audit92a_hardening": suite_j,
    }
    all_suites = tuple(suites_map.values())
    normal_suites = tuple(v for k, v in suites_map.items() if k != "suite_e_30_rejected_model_calls_bounded")
    for suite_name, suite_res in suites_map.items():
        if not isinstance(suite_res, dict) or suite_res.get("pass") is not True:
            raise RuntimeError(f"Audit #93A P2 FAIL: suite {suite_name!r} did not report explicit pass=True: {suite_res}")
        for counter_key in ("handler_errors", "model_errors", "post_kill_act_requests"):
            if counter_key not in suite_res or type(suite_res[counter_key]) is not int:
                raise RuntimeError(
                    f"Audit #91A/#93A P2 FAIL: suite {suite_name!r} missing strict int counter {counter_key!r}: {suite_res}"
                )

    total_handler_errors = sum(s["handler_errors"] for s in all_suites)
    total_normal_model_errors = sum(s["model_errors"] for s in normal_suites)
    total_post_kill_act_requests = sum(s["post_kill_act_requests"] for s in all_suites)
    suites_passed = sum(1 for s in all_suites if isinstance(s, dict) and s.get("pass") is True)
    global_pass = bool(
        assertions_enabled
        and suites_passed == len(all_suites)
        and total_handler_errors == 0
        and total_normal_model_errors == 0
        and total_post_kill_act_requests == 0
    )
    if not global_pass:
        raise RuntimeError(
            f"Audit #93A P2 FAIL: global_pass=False (suites={suites_passed}/{len(all_suites)}, "
            f"handler_errors={total_handler_errors}, normal_model_errors={total_normal_model_errors}, "
            f"post_kill_act_requests={total_post_kill_act_requests})"
        )

    source_sha256, runtime_identity = _collect_source_hashes_and_identity(
        assertions_enabled=assertions_enabled,
        suite_count=len(all_suites),
        suites_passed=suites_passed,
    )
    report: Dict[str, Any] = {
        "pass": global_pass,
        "handler_errors": total_handler_errors,
        "post_kill_act_requests": total_post_kill_act_requests,
        "normal_suites_model_errors": total_normal_model_errors,
        "runtime_identity": runtime_identity,
        "source_sha256": source_sha256,
        **suites_map,
    }
    print(json.dumps(report, indent=2))
    return 0 if global_pass else 1


if __name__ == "__main__":
    sys.exit(main())
