#!/usr/bin/env python3
"""Persistent JSON-lines Affordance command machine (`persistent: true`) for OpenSkydive Lane 1.

Protocol (Affordance HARNESS.md §5):
  - Stdin:  {"id": N, "client": {...}, "call": N, "env": {...}, "args": {...}}
            {"cancel": N}
  - Stdout: {"id": N, "ok": {...}} | {"id": N, "error": "..."}
            {"event": "transcript", "target": "root/voice", "priority": "immediate", "payload": {...}}

Audit #92A P1.8 + #93A P0-12 + #94A P0/P1 hardening:
  - Imports and shares the exact negation/prohibition/stay-paused classifier from
    `voice_intent_stream.py` (zero regex drift!) so ALL prohibitions & stay-paused commands
    bypass the normal queue as emergency priority.
  - Validates numeric timeout arguments (`timeout_s`, `status_timeout_s`) upfront and returns
    HTTP 400 (`http_status: 400`) on malformed inputs instead of crashing the worker.
  - Allocates emergency STOP sequences strictly above every outstanding intent sequence
    (queued, explicit-seq, or in-flight), and fences subsequent activation until remote STOP
    reconciliation completes and succeeds.
"""

from __future__ import annotations

import base64
import json
import math
import os
import pathlib
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# `voice_intent_stream.py` lives beside this file.
_HERE_DIR = str(pathlib.Path(__file__).resolve().parent)
if _HERE_DIR not in sys.path:
    sys.path.insert(0, _HERE_DIR)

from voice_intent_stream import (  # noqa: E402
    LocalStreamingASR,
    is_mid_drag_correction,
    route_live_intent,
    route_streaming_partial,
)

_STREAM_ASR: Optional[LocalStreamingASR] = None
_STREAM_ASR_LOCK = threading.Lock()


def _get_stream_asr() -> LocalStreamingASR:
    global _STREAM_ASR
    with _STREAM_ASR_LOCK:
        if _STREAM_ASR is None:
            _STREAM_ASR = LocalStreamingASR(model_hint=os.environ.get("OPENSKYDIVE_ASR_BACKEND", "auto"))
        return _STREAM_ASR

PID = os.getpid()
EMIT_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
STATE_COND = threading.Condition(STATE_LOCK)
MAX_SAFE_SEQ = (2**53 - 1) - 1024
MAX_STOP_SEQ = MAX_SAFE_SEQ - 1_048_576
LAST_SEQ = 0
EMERGENCY_EPOCH = 0
EMERGENCY_SEQ_FLOOR = 0
OUTSTANDING_SEQ_FLOOR = 0
PENDING_STOP_RECONCILIATIONS = 0
UNRECONCILED_STOP_EPOCH = 0


def classify_emergency_text(raw_text: Any) -> Optional[str]:
    """Return 'kill' or 'quiet' iff raw_text matches the canonical `voice_intent_stream` classifier."""
    routed = route_live_intent(raw_text)
    if routed is not None and routed.kind in ("kill", "quiet"):
        return routed.kind
    return None


def classify_emergency_intent(args: Dict[str, Any]) -> Optional[str]:
    forced_kind = args.get("forced_kind")
    if forced_kind in ("kill", "quiet"):
        return str(forced_kind)
    if args.get("emergency") is True:
        text_kind = classify_emergency_text(args.get("text"))
        return "quiet" if text_kind == "quiet" else "kill"
    return classify_emergency_text(args.get("text"))


def _parse_positive_timeout(
    args: Dict[str, Any],
    key: str,
    default: float,
) -> Tuple[Optional[float], Optional[str]]:
    if key not in args:
        return default, None
    raw = args.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"{key} must be a positive finite number, got {raw!r}"
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return None, f"{key} must be a positive finite number, got {raw!r}"
    return val, None


def emit(obj: Dict[str, Any]) -> None:
    with EMIT_LOCK:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def log_err(record: Dict[str, Any]) -> None:
    with EMIT_LOCK:
        sys.stderr.write(json.dumps(record) + "\n")
        sys.stderr.flush()


def _is_valid_floor_seq(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 0 < val <= MAX_STOP_SEQ


def _sync_seq_from_coordinator(coordinator_url: str, timeout_s: float = 2.0) -> None:
    global LAST_SEQ, OUTSTANDING_SEQ_FLOOR
    url = coordinator_url.rstrip("/") + "/status"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    remote_seq = data.get("last_intent_seq")
                    if _is_valid_floor_seq(remote_seq):
                        with STATE_LOCK:
                            if remote_seq > LAST_SEQ:
                                LAST_SEQ = remote_seq
                            if remote_seq > OUTSTANDING_SEQ_FLOOR:
                                OUTSTANDING_SEQ_FLOOR = remote_seq
    except Exception:
        # Best-effort floor sync; local monotonic counter still advances strictly.
        pass


def _post_intent_to_coordinator(
    coordinator_url: str,
    payload: Dict[str, Any],
    timeout_s: float = 5.0,
) -> Tuple[int, Dict[str, Any]]:
    url = coordinator_url.rstrip("/") + "/intent"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return resp.status, parsed if isinstance(parsed, dict) else {"raw": parsed}
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8")
        except Exception:
            pass
        try:
            parsed = json.loads(raw) if raw else {}
        except Exception:
            parsed = {"error": raw or str(exc)}
        return exc.code, parsed if isinstance(parsed, dict) else {"raw": parsed}
    except Exception as exc:
        return 0, {"ok": False, "error": f"coordinator_transport_error: {exc}"}


def _allocate_local_seq_locked(args: Dict[str, Any], is_emergency: bool = False) -> Any:
    global LAST_SEQ, EMERGENCY_SEQ_FLOOR, OUTSTANDING_SEQ_FLOOR
    if is_emergency:
        # Audit #94A P0: Emergency STOP sequences MUST ALWAYS be allocated strictly above
        # every outstanding intent sequence (queued, explicit-seq, or in-flight)!
        floor = max(LAST_SEQ, EMERGENCY_SEQ_FLOOR, OUTSTANDING_SEQ_FLOOR)
        raw_seq = args.get("seq") if "seq" in args else None
        if _is_valid_floor_seq(raw_seq) and raw_seq > floor:
            next_seq = raw_seq
        else:
            next_seq = min(floor + 1, MAX_SAFE_SEQ - 1)
        if next_seq > LAST_SEQ:
            LAST_SEQ = next_seq
        if next_seq > EMERGENCY_SEQ_FLOOR:
            EMERGENCY_SEQ_FLOOR = next_seq
        if next_seq > OUTSTANDING_SEQ_FLOOR:
            OUTSTANDING_SEQ_FLOOR = next_seq
        return next_seq

    if "seq" in args:
        raw_seq = args["seq"]
        if _is_valid_floor_seq(raw_seq):
            if raw_seq > LAST_SEQ:
                LAST_SEQ = raw_seq
            if raw_seq > OUTSTANDING_SEQ_FLOOR:
                OUTSTANDING_SEQ_FLOOR = raw_seq
        return raw_seq
    base = max(LAST_SEQ, EMERGENCY_SEQ_FLOOR, OUTSTANDING_SEQ_FLOOR)
    next_seq = min(base + 1, MAX_SAFE_SEQ - 1)
    LAST_SEQ = next_seq
    if next_seq > OUTSTANDING_SEQ_FLOOR:
        OUTSTANDING_SEQ_FLOOR = next_seq
    return next_seq


def _extract_coordinator_url(args: Dict[str, Any]) -> Optional[str]:
    coordinator_url_raw = args.get("coordinator_url") or os.environ.get("OPENSKYDIVE_COORDINATOR_URL")
    if isinstance(coordinator_url_raw, str) and coordinator_url_raw.strip():
        return coordinator_url_raw.strip()
    return None


def _build_payload(
    args: Dict[str, Any],
    text: str,
    used_seq: Any,
    emergency_kind: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "text": text,
        "source": "voice_bridge",
        "pid": PID,
        "seq": used_seq,
    }
    for key in ("mode", "forced_kind", "point", "drag_to", "path", "until"):
        if key in args:
            payload[key] = args[key]
    if args.get("emergency") is True:
        payload["emergency"] = True
    if emergency_kind in ("kill", "quiet"):
        # Audit #94A P0-02: Force resolved kill/quiet kind AND preserve emergency:true in BOTH
        # outbound transports so an emergency-marked resume/goal can NEVER reach Coordinator as resume!
        payload["forced_kind"] = emergency_kind
        payload["emergency"] = True
    return payload


def _is_valid_emergency_ack(
    http_status: int,
    outcome: Dict[str, Any],
    expected_kind: str,
) -> bool:
    if http_status != 200 or not isinstance(outcome, dict) or outcome.get("ok") is not True:
        return False
    ack_kind = outcome.get("kind")
    if expected_kind == "kill":
        if ack_kind != "kill":
            return False
    else:
        if ack_kind not in ("kill", "quiet"):
            return False
    if outcome.get("paused") is not True:
        return False
    if outcome.get("vm_stop_pending") is True:
        return False
    if outcome.get("vm_pause_ack") is False or outcome.get("vm_release_ack") is False:
        return False
    ack_mode = outcome.get("mode")
    if ack_mode is not None and ack_mode not in ("QUIET_HOLD", "DONE_QUIET"):
        return False
    return True


def _dispatch_emergency_http(
    req_id: Any,
    text: str,
    used_seq: Any,
    payload: Dict[str, Any],
    coordinator_url: str,
    timeout_s: float,
    stop_epoch: int,
    expected_kind: str = "kill",
) -> None:
    global LAST_SEQ, OUTSTANDING_SEQ_FLOOR, PENDING_STOP_RECONCILIATIONS, UNRECONCILED_STOP_EPOCH
    try:
        http_status, outcome = _post_intent_to_coordinator(coordinator_url, payload, timeout_s=timeout_s)
        remote_seq = outcome.get("last_intent_seq")
        applied = _is_valid_emergency_ack(http_status, outcome, expected_kind)
        ack_mismatch = bool(http_status == 200 and outcome.get("ok") is True and not applied)
        with STATE_LOCK:
            if _is_valid_floor_seq(remote_seq):
                if remote_seq > LAST_SEQ:
                    LAST_SEQ = remote_seq
                if remote_seq > OUTSTANDING_SEQ_FLOOR:
                    OUTSTANDING_SEQ_FLOOR = remote_seq
            if applied:
                if stop_epoch >= UNRECONCILED_STOP_EPOCH:
                    UNRECONCILED_STOP_EPOCH = 0
            else:
                if stop_epoch > UNRECONCILED_STOP_EPOCH:
                    UNRECONCILED_STOP_EPOCH = stop_epoch
    finally:
        with STATE_LOCK:
            PENDING_STOP_RECONCILIATIONS = max(0, PENDING_STOP_RECONCILIATIONS - 1)
            STATE_COND.notify_all()

    log_err(
        {
            "bridge": "voice_bridge",
            "pid": PID,
            "seq": used_seq,
            "emergency_bypass": True,
            "expected_kind": expected_kind,
            "forced_kind": payload.get("forced_kind"),
            "emergency": bool(payload.get("emergency")),
            "http_status": http_status,
            "applied": applied,
            "ack_mismatch": ack_mismatch,
            "kind": outcome.get("kind"),
            "paused": outcome.get("paused"),
            "reason": outcome.get("reason") or outcome.get("error"),
        }
    )
    if applied:
        emit(
            {
                "id": req_id,
                "ok": {
                    "pid": PID,
                    "pushed": text,
                    "seq": used_seq,
                    "applied": True,
                    "emergency_bypass": True,
                    "emergency": bool(payload.get("emergency")),
                    "forced_kind": payload.get("forced_kind"),
                    "http_status": http_status,
                    "coordinator_outcome": outcome,
                },
            }
        )
    else:
        if ack_mismatch:
            reason = (
                f"emergency_ack_mismatch: expected={expected_kind} "
                f"got_kind={outcome.get('kind')!r} paused={outcome.get('paused')!r} mode={outcome.get('mode')!r}"
            )
        else:
            reason = outcome.get("reason") or outcome.get("error") or f"http_{http_status}"
        emit(
            {
                "id": req_id,
                "error": f"coordinator_rejected: http_status={http_status} reason={reason}",
                "seq": used_seq,
                "applied": False,
                "emergency_bypass": True,
                "emergency": bool(payload.get("emergency")),
                "forced_kind": payload.get("forced_kind"),
                "ack_mismatch": ack_mismatch,
                "http_status": http_status,
                "coordinator_outcome": outcome,
            }
        )


def _handle_normal_call(msg: Dict[str, Any], enqueued_epoch: int) -> None:
    global LAST_SEQ, EMERGENCY_SEQ_FLOOR, OUTSTANDING_SEQ_FLOOR, PENDING_STOP_RECONCILIATIONS, UNRECONCILED_STOP_EPOCH
    req_id = msg.get("id")
    args = msg.get("args") or {}
    op = args.get("op", "ping")
    if op != "push_transcript":
        emit({"id": req_id, "ok": {"pid": PID, "op": op, "echo": args}})
        return

    text = args.get("text")
    assert isinstance(text, str)
    coordinator_url = _extract_coordinator_url(args)
    status_timeout_s, status_err = _parse_positive_timeout(args, "status_timeout_s", 2.0)
    if status_err is not None or status_timeout_s is None:
        emit({"id": req_id, "error": f"invalid_timeout: {status_err}", "http_status": 400, "applied": False})
        return
    intent_timeout_s, timeout_err = _parse_positive_timeout(args, "timeout_s", 5.0)
    if timeout_err is not None or intent_timeout_s is None:
        emit({"id": req_id, "error": f"invalid_timeout: {timeout_err}", "http_status": 400, "applied": False})
        return

    with STATE_LOCK:
        if EMERGENCY_EPOCH != enqueued_epoch:
            emit(
                {
                    "id": req_id,
                    "error": "fenced_by_emergency_stop",
                    "fenced": True,
                    "applied": False,
                }
            )
            return
        # Audit #94A P0: Fence activation until all in-flight remote STOP reconciliations
        # complete AND succeed!
        if coordinator_url is not None and PENDING_STOP_RECONCILIATIONS > 0:
            deadline = time.monotonic() + intent_timeout_s
            while PENDING_STOP_RECONCILIATIONS > 0 and EMERGENCY_EPOCH == enqueued_epoch:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                STATE_COND.wait(timeout=rem)
            if EMERGENCY_EPOCH != enqueued_epoch:
                emit(
                    {
                        "id": req_id,
                        "error": "fenced_by_emergency_stop",
                        "fenced": True,
                        "applied": False,
                    }
                )
                return
            if PENDING_STOP_RECONCILIATIONS > 0:
                emit(
                    {
                        "id": req_id,
                        "error": "fenced_pending_stop_reconciliation",
                        "fenced": True,
                        "applied": False,
                        "http_status": 409,
                    }
                )
                return
        if coordinator_url is not None and UNRECONCILED_STOP_EPOCH >= enqueued_epoch and UNRECONCILED_STOP_EPOCH > 0:
            emit(
                {
                    "id": req_id,
                    "error": "fenced_pending_stop_reconciliation",
                    "fenced": True,
                    "applied": False,
                    "http_status": 409,
                }
            )
            return

    if coordinator_url is not None and "seq" not in args:
        _sync_seq_from_coordinator(coordinator_url, timeout_s=status_timeout_s)

    with STATE_LOCK:
        if EMERGENCY_EPOCH != enqueued_epoch:
            emit(
                {
                    "id": req_id,
                    "error": "fenced_by_emergency_stop",
                    "fenced": True,
                    "applied": False,
                }
            )
            return
        if coordinator_url is not None and (
            PENDING_STOP_RECONCILIATIONS > 0
            or (UNRECONCILED_STOP_EPOCH >= enqueued_epoch and UNRECONCILED_STOP_EPOCH > 0)
        ):
            emit(
                {
                    "id": req_id,
                    "error": "fenced_pending_stop_reconciliation",
                    "fenced": True,
                    "applied": False,
                    "http_status": 409,
                }
            )
            return
        used_seq = _allocate_local_seq_locked(args, is_emergency=False)

    payload = _build_payload(args, text, used_seq)
    if coordinator_url is not None:
        http_status, outcome = _post_intent_to_coordinator(coordinator_url, payload, timeout_s=intent_timeout_s)
        remote_seq = outcome.get("last_intent_seq")
        applied = bool(http_status == 200 and outcome.get("ok") is True)
        with STATE_LOCK:
            if _is_valid_floor_seq(remote_seq):
                if remote_seq > LAST_SEQ:
                    LAST_SEQ = remote_seq
                if remote_seq > OUTSTANDING_SEQ_FLOOR:
                    OUTSTANDING_SEQ_FLOOR = remote_seq
            fenced_during_post = EMERGENCY_EPOCH != enqueued_epoch
            needs_comp_stop = bool(fenced_during_post and (applied or http_status == 0))
            comp_epoch = EMERGENCY_EPOCH
            comp_seq = (
                min(max(LAST_SEQ, EMERGENCY_SEQ_FLOOR, OUTSTANDING_SEQ_FLOOR) + 1, MAX_SAFE_SEQ - 1)
                if needs_comp_stop
                else None
            )
            if comp_seq is not None:
                LAST_SEQ = comp_seq
                if comp_seq > EMERGENCY_SEQ_FLOOR:
                    EMERGENCY_SEQ_FLOOR = comp_seq
                if comp_seq > OUTSTANDING_SEQ_FLOOR:
                    OUTSTANDING_SEQ_FLOOR = comp_seq
                PENDING_STOP_RECONCILIATIONS += 1
        if needs_comp_stop and comp_seq is not None:
            # Audit #94A P1-11: An emergency STOP arrived while this non-emergency intent was already
            # in flight and either applied (200) or timed out (status 0, server state unknown).
            # Issue a compensating STOP immediately, CHECK its actual HTTP/ack outcome, and propagate it!
            try:
                comp_status, comp_outcome = _post_intent_to_coordinator(
                    coordinator_url,
                    {
                        "text": "stop!",
                        "forced_kind": "kill",
                        "emergency": True,
                        "source": "voice_bridge_compensating_stop",
                        "pid": PID,
                        "seq": comp_seq,
                    },
                    timeout_s=intent_timeout_s,
                )
                comp_remote_seq = comp_outcome.get("last_intent_seq")
                comp_ack_ok = _is_valid_emergency_ack(comp_status, comp_outcome, expected_kind="kill")
                with STATE_LOCK:
                    if _is_valid_floor_seq(comp_remote_seq):
                        if comp_remote_seq > LAST_SEQ:
                            LAST_SEQ = comp_remote_seq
                        if comp_remote_seq > OUTSTANDING_SEQ_FLOOR:
                            OUTSTANDING_SEQ_FLOOR = comp_remote_seq
                    if comp_ack_ok:
                        if comp_epoch >= UNRECONCILED_STOP_EPOCH:
                            UNRECONCILED_STOP_EPOCH = 0
                    else:
                        if comp_epoch > UNRECONCILED_STOP_EPOCH:
                            UNRECONCILED_STOP_EPOCH = comp_epoch
            finally:
                with STATE_LOCK:
                    PENDING_STOP_RECONCILIATIONS = max(0, PENDING_STOP_RECONCILIATIONS - 1)
                    STATE_COND.notify_all()

            comp_reason = (
                comp_outcome.get("reason")
                or comp_outcome.get("error")
                or (f"http_{comp_status}" if comp_status != 200 else "emergency_ack_mismatch")
            )
            err_msg = (
                "fenced_by_emergency_stop"
                if comp_ack_ok
                else f"fenced_by_emergency_stop_compensation_failed: http_status={comp_status} reason={comp_reason}"
            )
            log_err(
                {
                    "bridge": "voice_bridge",
                    "pid": PID,
                    "seq": used_seq,
                    "http_status": http_status,
                    "applied": False,
                    "fenced": True,
                    "compensating_stop_seq": comp_seq,
                    "compensating_stop_ack": comp_ack_ok,
                    "compensating_stop_http_status": comp_status,
                    "compensation_failed": not comp_ack_ok,
                    "reason": err_msg,
                }
            )
            emit(
                {
                    "id": req_id,
                    "error": err_msg,
                    "seq": used_seq,
                    "fenced": True,
                    "applied": False,
                    "http_status": http_status,
                    "coordinator_outcome": outcome,
                    "compensating_stop_seq": comp_seq,
                    "compensating_stop_ack": comp_ack_ok,
                    "compensating_stop_http_status": comp_status,
                    "compensating_stop_outcome": comp_outcome,
                    "compensation_failed": not comp_ack_ok,
                }
            )
            return

        log_err(
            {
                "bridge": "voice_bridge",
                "pid": PID,
                "seq": used_seq,
                "http_status": http_status,
                "applied": applied,
                "kind": outcome.get("kind"),
                "reason": outcome.get("reason") or outcome.get("error"),
            }
        )
        if applied:
            emit(
                {
                    "id": req_id,
                    "ok": {
                        "pid": PID,
                        "pushed": text,
                        "seq": used_seq,
                        "applied": True,
                        "http_status": http_status,
                        "coordinator_outcome": outcome,
                    },
                }
            )
        else:
            reason = outcome.get("reason") or outcome.get("error") or f"http_{http_status}"
            emit(
                {
                    "id": req_id,
                    "error": f"coordinator_rejected: http_status={http_status} reason={reason}",
                    "seq": used_seq,
                    "applied": False,
                    "http_status": http_status,
                    "coordinator_outcome": outcome,
                }
            )
        return

    with STATE_LOCK:
        if EMERGENCY_EPOCH != enqueued_epoch:
            emit(
                {
                    "id": req_id,
                    "error": "fenced_by_emergency_stop",
                    "fenced": True,
                    "applied": False,
                }
            )
            return

    priority = args.get("priority", "immediate")
    emit(
        {
            "event": "transcript",
            "target": args.get("target", "root/voice"),
            "priority": priority,
            "payload": payload,
        }
    )
    emit(
        {
            "id": req_id,
            "ok": {
                "pid": PID,
                "pushed": text,
                "seq": used_seq,
                "delivery": "event_enqueued",
            },
        }
    )


NORMAL_QUEUE: "queue.Queue[Optional[Tuple[Dict[str, Any], int]]]" = queue.Queue()
EMERGENCY_THREADS: List[threading.Thread] = []


def _normal_worker_loop() -> None:
    while True:
        item = NORMAL_QUEUE.get()
        try:
            if item is None:
                return
            msg, enqueued_epoch = item
            try:
                _handle_normal_call(msg, enqueued_epoch)
            except Exception as exc:
                emit(
                    {
                        "id": msg.get("id"),
                        "error": f"worker_internal_error: {exc}",
                        "http_status": 500,
                        "applied": False,
                    }
                )
        finally:
            NORMAL_QUEUE.task_done()


def handle_call(msg: Dict[str, Any]) -> None:
    global EMERGENCY_EPOCH, OUTSTANDING_SEQ_FLOOR, PENDING_STOP_RECONCILIATIONS
    req_id = msg.get("id")
    args = msg.get("args") or {}
    if not isinstance(args, dict):
        emit({"id": req_id, "error": "invalid_args: args must be an object", "http_status": 400, "applied": False})
        return
    op = args.get("op", "ping")
    if op == "ping":
        with STATE_LOCK:
            last_seq = LAST_SEQ
            epoch = EMERGENCY_EPOCH
            pending_rec = PENDING_STOP_RECONCILIATIONS
        emit(
            {
                "id": req_id,
                "ok": {
                    "pid": PID,
                    "status": "alive",
                    "last_seq": last_seq,
                    "emergency_epoch": epoch,
                    "pending_stop_reconciliations": pending_rec,
                },
            }
        )
        return
    if op == "push_partial":
        raw_text = args.get("text")
        if not isinstance(raw_text, str):
            emit({"id": req_id, "error": "invalid_text: text must be a string", "http_status": 400, "applied": False})
            return
        routed_partial = route_streaming_partial(raw_text)
        if routed_partial is None:
            emit({"id": req_id, "ok": {"pid": PID, "partial": raw_text, "emitted": False, "reason": "awaiting_final"}})
            return
        is_emg = routed_partial.kind in ("kill", "quiet")
        if is_emg:
            # Delegate emergency partial straight through the Audit #94A emergency stop path!
            emg_args = dict(args)
            emg_args["op"] = "push_transcript"
            emg_args["is_partial"] = True
            emg_args["emergency"] = True
            emg_args["forced_kind"] = routed_partial.kind
            handle_call({"id": req_id, "args": emg_args})
            return
        # Immediate coalesced mid-drag steering correction (zero phrase timeout!)
        with STATE_LOCK:
            used_seq = _allocate_local_seq_locked(args, is_emergency=False)
        payload = _build_payload(args, raw_text, used_seq)
        payload["is_partial"] = True
        payload["mid_drag_correction"] = True
        payload["source"] = "voice_partial"
        if isinstance(args.get("utterance_id"), str):
            payload["utterance_id"] = args["utterance_id"]
        emit(
            {
                "event": "transcript_partial",
                "target": args.get("target", "root/voice"),
                "priority": "immediate",
                "coalesce": "voice_correction",
                "payload": payload,
            }
        )
        emit(
            {
                "id": req_id,
                "ok": {
                    "pid": PID,
                    "partial": raw_text,
                    "seq": used_seq,
                    "emitted": True,
                    "kind": "mid_drag_correction",
                    "delivery": "event_enqueued",
                },
            }
        )
        return
    if op == "push_audio_chunk":
        b64 = args.get("wav_base64") or args.get("audio_base64")
        if not isinstance(b64, str) or not b64.strip():
            emit({"id": req_id, "error": "invalid_audio: wav_base64 must be a non-empty string", "http_status": 400, "applied": False})
            return
        try:
            raw_b64 = b64.split(",", 1)[1] if ";base64," in b64 else b64
            wav_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            emit({"id": req_id, "error": f"invalid_audio_base64: {exc}", "http_status": 400, "applied": False})
            return
        asr = _get_stream_asr()
        text, lat_ms = asr.transcribe_wav_bytes(wav_bytes)
        if not text:
            emit({"id": req_id, "ok": {"pid": PID, "asr_backend": asr.backend, "text": "", "asr_ms": round(lat_ms, 2), "emitted": False}})
            return
        fwd_args = dict(args)
        fwd_args["text"] = text
        fwd_args["asr_backend"] = asr.backend
        fwd_args["asr_ms"] = round(lat_ms, 2)
        fwd_args["op"] = "push_partial" if args.get("is_partial") is True else "push_transcript"
        handle_call({"id": req_id, "args": fwd_args})
        return
    if op == "push_transcript":
        raw_text = args.get("text")
        forced_kind = args.get("forced_kind")
        is_explicit_emergency = args.get("emergency") is True
        if not isinstance(raw_text, str):
            if not (
                raw_text is None
                and "text" not in args
                and (is_explicit_emergency or forced_kind in ("kill", "quiet"))
            ):
                emit({"id": req_id, "error": "invalid_text: text must be a string", "http_status": 400, "applied": False})
                return
            text = ""
        else:
            text = raw_text

        # Audit #94A P1: Validate timeout arguments upfront so malformed/non-numeric timeouts
        # return HTTP 400 instead of crashing the stdin loop or normal worker thread!
        intent_timeout_s, timeout_err = _parse_positive_timeout(args, "timeout_s", 5.0)
        if timeout_err is not None or intent_timeout_s is None:
            emit({"id": req_id, "error": f"invalid_timeout: {timeout_err}", "http_status": 400, "applied": False})
            return
        status_timeout_s, status_err = _parse_positive_timeout(args, "status_timeout_s", 2.0)
        if status_err is not None or status_timeout_s is None:
            emit({"id": req_id, "error": f"invalid_timeout: {status_err}", "http_status": 400, "applied": False})
            return

        emergency_kind = classify_emergency_intent(args)
        if emergency_kind is not None:
            # Audit #93A P0-12 + #94A P0: Independent immediate STOP path!
            #   1. Advance EMERGENCY_EPOCH immediately to fence ALL queued/syncing normal intents.
            #   2. Allocate monotonic local seq STRICTLY ABOVE every outstanding intent sequence
            #      WITHOUT calling `/status` (zero status-sync delay).
            #   3. Force resolved `kill`/`quiet` kind AND preserve `emergency: true` in BOTH transports!
            #   4. Increment PENDING_STOP_RECONCILIATIONS before spawning HTTP thread so activation
            #      is fenced until remote STOP reconciliation completes and succeeds!
            coordinator_url = _extract_coordinator_url(args)
            with STATE_LOCK:
                EMERGENCY_EPOCH += 1
                stop_epoch = EMERGENCY_EPOCH
                used_seq = _allocate_local_seq_locked(args, is_emergency=True)
                if coordinator_url is not None:
                    PENDING_STOP_RECONCILIATIONS += 1
                STATE_COND.notify_all()
            payload = _build_payload(args, text, used_seq, emergency_kind=emergency_kind)
            if coordinator_url is not None:
                t = threading.Thread(
                    target=_dispatch_emergency_http,
                    args=(
                        req_id,
                        text,
                        used_seq,
                        payload,
                        coordinator_url,
                        intent_timeout_s,
                        stop_epoch,
                        emergency_kind,
                    ),
                    daemon=False,
                )
                t.start()
                EMERGENCY_THREADS[:] = [th for th in EMERGENCY_THREADS if th.is_alive()]
                EMERGENCY_THREADS.append(t)
                return

            priority = args.get("priority", "immediate")
            emit(
                {
                    "event": "transcript",
                    "target": args.get("target", "root/voice"),
                    "priority": priority,
                    "payload": payload,
                }
            )
            emit(
                {
                    "id": req_id,
                    "ok": {
                        "pid": PID,
                        "pushed": text,
                        "seq": used_seq,
                        "emergency_bypass": True,
                        "emergency": bool(payload.get("emergency")),
                        "forced_kind": payload.get("forced_kind"),
                        "delivery": "event_enqueued",
                    },
                }
            )
            return

        with STATE_LOCK:
            # Audit #94A P0: Record any valid explicit seq on queued intents into OUTSTANDING_SEQ_FLOOR
            # IMMEDIATELY so any subsequent emergency STOP allocates strictly above it!
            if "seq" in args and _is_valid_floor_seq(args["seq"]) and args["seq"] > OUTSTANDING_SEQ_FLOOR:
                OUTSTANDING_SEQ_FLOOR = args["seq"]
            enqueued_epoch = EMERGENCY_EPOCH
        NORMAL_QUEUE.put((msg, enqueued_epoch))
        return

    with STATE_LOCK:
        enqueued_epoch = EMERGENCY_EPOCH
    NORMAL_QUEUE.put((msg, enqueued_epoch))


def main() -> None:
    worker = threading.Thread(target=_normal_worker_loop, daemon=False)
    worker.start()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict) or "cancel" in msg:
                continue
            if "id" in msg:
                handle_call(msg)
    finally:
        NORMAL_QUEUE.put(None)
        worker.join()
        for t in list(EMERGENCY_THREADS):
            t.join()


if __name__ == "__main__":
    main()
