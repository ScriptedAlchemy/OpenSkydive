"""The closed control loop: capture -> motor -> execute, with safety stops."""

from __future__ import annotations

import json
import math
import signal
import time
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .desktop import Desktop, Executor, encode_jpeg, motor_frame
from .motor import MotorClient, MotorError
from .protocol import MOTOR_H, MOTOR_W, ActionParseError, parse_action, plan_chunk


@dataclass
class RunConfig:
    objective: str
    max_seconds: float = 120.0
    max_steps: int = 0                # 0 = no step limit
    slice_s: float = 0.022            # 6 slices -> 132 ms of motion per chunk
    settle_s: float = 0.045           # let the screen settle before the next frame
    action_only: bool = False
    dry_run: bool = False
    allow_keyboard: bool = True
    human_stop: bool = True           # stop when a human moves the pointer
    human_stop_px: int = 12
    idle_stop_steps: int = 25         # stop after this many consecutive no-op chunks (0 = never)
    stop_on_done: bool = True         # stop when the model's own thought declares the task finished
    max_parse_errors: int = 5
    countdown_s: float = 3.0
    hint: str = ""
    run_dir: Optional[Path] = None
    save_frames: bool = False
    jpeg_quality: int = 78


@dataclass
class RunResult:
    reason: str
    steps: int = 0
    seconds: float = 0.0
    parse_errors: int = 0
    latencies_ms: list = field(default_factory=list)

    @property
    def latency_p50_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        return ordered[len(ordered) // 2]

    @property
    def steps_per_s(self) -> float:
        return self.steps / self.seconds if self.seconds > 0 else 0.0


def run(
    desktop: Desktop,
    motor: MotorClient,
    cfg: RunConfig,
    *,
    log: Callable[[str], None] = print,
    hint_fn: Optional[Callable[[], Optional[str]]] = None,
    done_fn: Optional[Callable[[], bool]] = None,
    on_frame: Optional[Callable[[bytes], None]] = None,
) -> RunResult:
    """Drive ``desktop`` toward ``cfg.objective`` until a stop condition hits.

    ``hint_fn`` returns the current per-step guidance (e.g. from a planner),
    ``done_fn`` returns True when something external decided the task is done,
    and ``on_frame`` receives every JPEG sent to the motor.
    """
    executor = Executor(
        desktop, slice_s=cfg.slice_s, allow_keyboard=cfg.allow_keyboard, dry_run=cfg.dry_run)
    result = RunResult(reason="unknown")
    trace = None
    if cfg.run_dir is not None:
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        trace = open(cfg.run_dir / "trace.jsonl", "a", encoding="utf-8")

    def _write(record: Dict[str, Any]) -> None:
        if trace is not None:
            trace.write(json.dumps(record, ensure_ascii=False) + "\n")
            trace.flush()

    def _on_signal(_signum, _frame):
        raise KeyboardInterrupt

    previous_term = None
    try:
        previous_term = signal.signal(signal.SIGTERM, _on_signal)
    except ValueError:
        pass  # not on the main thread

    t_start = time.monotonic()
    try:
        motor.health()
        motor.reset()
        sw, sh = desktop.screen_size()
        scale_x, scale_y = sw / MOTOR_W, sh / MOTOR_H
        _write({"event": "start", "objective": cfg.objective, "screen": [sw, sh],
                "desktop": desktop.name, "dry_run": cfg.dry_run, "action_only": cfg.action_only})

        if cfg.countdown_s > 0 and not cfg.dry_run:
            log(f"Taking control in {cfg.countdown_s:.0f}s. To stop: move the mouse, or press Ctrl+C here.")
            time.sleep(cfg.countdown_s)

        executor.expected_cursor = desktop.cursor_pos()
        t_start = time.monotonic()
        idle_run = 0
        parse_run = 0

        while True:
            elapsed = time.monotonic() - t_start
            if cfg.max_seconds > 0 and elapsed >= cfg.max_seconds:
                result.reason = "time_limit"
                break
            if cfg.max_steps > 0 and result.steps >= cfg.max_steps:
                result.reason = "step_limit"
                break
            if done_fn is not None and done_fn():
                result.reason = "planner_done"
                break
            if _human_moved(desktop, executor, cfg):
                result.reason = "human_input"
                break

            frame, _, cursor = motor_frame(desktop)
            jpeg = encode_jpeg(frame, cfg.jpeg_quality)
            if on_frame is not None:
                on_frame(jpeg)
            hint = (hint_fn() if hint_fn is not None else None) or cfg.hint or None
            reply = motor.act(jpeg, cfg.objective, hint=hint, action_only=cfg.action_only)
            result.latencies_ms.append(reply.latency_ms)

            step = result.steps
            if cfg.save_frames and cfg.run_dir is not None:
                (cfg.run_dir / f"frame_{step:05d}.jpg").write_bytes(jpeg)

            try:
                action = parse_action(reply.text)
            except ActionParseError as exc:
                result.parse_errors += 1
                parse_run += 1
                log(f"[{step:4d} {elapsed:6.1f}s {reply.latency_ms:4.0f}ms] unparseable reply ({exc})")
                _write({"event": "parse_error", "step": step, "t": round(elapsed, 3),
                        "error": str(exc), "raw": reply.text[:400]})
                if parse_run >= cfg.max_parse_errors:
                    result.reason = "parse_errors"
                    break
                continue
            parse_run = 0

            # The pointer may have been grabbed while the motor was thinking.
            if _human_moved(desktop, executor, cfg):
                result.reason = "human_input"
                break

            plan = plan_chunk(action, scale_x, scale_y, held_mouse_at_start=executor.mouse_held)
            completed = executor.execute(plan)
            result.steps += 1

            if action.thought:
                log(f"      thought: {action.thought[:160]}")
            log(f"[{step:4d} {elapsed:6.1f}s {reply.latency_ms:4.0f}ms] {plan.mode:13s} {action.describe()}")
            _write({"event": "step", "step": step, "t": round(elapsed, 3),
                    "latency_ms": round(reply.latency_ms, 1), "cursor": list(cursor),
                    "mode": plan.mode, "dx": action.dx, "dy": action.dy, "wheel": action.wheel,
                    "keys": [sorted(ks) for ks in action.keys], "thought": action.thought,
                    "hint": hint, "raw": reply.text[:400]})

            if not completed:
                result.reason = "aborted"
                break
            if cfg.stop_on_done and action.is_noop and _DONE_RE.search(action.thought):
                result.reason = "model_done"
                break
            idle_run = idle_run + 1 if action.is_noop else 0
            if cfg.idle_stop_steps > 0 and idle_run >= cfg.idle_stop_steps:
                result.reason = "model_idle"
                break
            if cfg.settle_s > 0:
                time.sleep(cfg.settle_s)
    except KeyboardInterrupt:
        result.reason = "interrupted"
    except MotorError as exc:
        result.reason = f"motor_error: {exc}"
    finally:
        executor.abort.set()
        executor.release_all()
        result.seconds = time.monotonic() - t_start
        _write({"event": "stop", "reason": result.reason, "steps": result.steps,
                "seconds": round(result.seconds, 2), "parse_errors": result.parse_errors,
                "latency_p50_ms": round(result.latency_p50_ms, 1)})
        if trace is not None:
            trace.close()
        if previous_term is not None:
            try:
                signal.signal(signal.SIGTERM, previous_term)
            except ValueError:
                pass
    return result


# The motor ends its own episodes with a thought like "... DONE" (or "... FAIL")
# followed by idle chunks.
_DONE_RE = re.compile(r"\b(DONE|FAIL)\b\W*$")


def _human_moved(desktop: Desktop, executor: Executor, cfg: RunConfig) -> bool:
    if not cfg.human_stop or cfg.dry_run or executor.expected_cursor is None:
        return False
    x, y = desktop.cursor_pos()
    ex, ey = executor.expected_cursor
    return math.hypot(x - ex, y - ey) > cfg.human_stop_px


STOP_MESSAGES = {
    "time_limit": "Stopped: reached the time limit (--max-seconds).",
    "step_limit": "Stopped: reached the step limit (--max-steps).",
    "human_input": "Stopped: you moved the mouse, so control was handed back to you.",
    "model_idle": "Stopped: the model has been idle (no actions) for a while.",
    "model_done": "Stopped: the model reported that it is finished.",
    "parse_errors": "Stopped: the motor returned too many unparseable replies in a row.",
    "planner_done": "Stopped: the planner reported the task as done.",
    "interrupted": "Stopped: interrupted (Ctrl+C).",
    "aborted": "Stopped: aborted mid-action.",
}


def describe_stop(result: RunResult) -> str:
    msg = STOP_MESSAGES.get(result.reason, f"Stopped: {result.reason}")
    return (f"{msg}\n  {result.steps} steps in {result.seconds:.1f}s "
            f"({result.steps_per_s:.1f} decisions/s), motor p50 {result.latency_p50_ms:.0f} ms, "
            f"{result.parse_errors} parse errors.")

