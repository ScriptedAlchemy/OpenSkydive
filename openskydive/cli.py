"""``openskydive`` command line interface."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import __version__
from .desktop import DesktopError, encode_jpeg, motor_frame, open_desktop
from .motor import MotorClient, MotorError
from .protocol import ActionParseError, parse_action
from .runner import RunConfig, describe_stop, run

DEFAULT_MOTOR_URL = "http://127.0.0.1:19891"


def _motor_url(args: argparse.Namespace) -> str:
    return args.motor_url or os.environ.get("OPENSKYDIVE_MOTOR_URL") or DEFAULT_MOTOR_URL


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--motor-url", default=None,
                   help=f"motor server URL (env OPENSKYDIVE_MOTOR_URL, default {DEFAULT_MOTOR_URL})")
    p.add_argument("--display", default=None,
                   help="X11 display to control, e.g. :99 for a sandbox (Linux only; default $DISPLAY)")
    p.add_argument("--no-ctrl-as-cmd", action="store_true",
                   help="macOS: send Ctrl as Control instead of mapping it to Command")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openskydive",
        description="Real-time computer use with the OpenSkydive motor model (research preview).",
    )
    parser.add_argument("--version", action="version", version=f"openskydive {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run", help="let the model control this desktop toward an objective",
        description="Capture the screen, ask the motor for the next 200 ms of input, execute it, repeat. "
                    "Stops when you move the mouse, press Ctrl+C, the time limit hits, or the model goes idle.")
    p_run.add_argument("objective", help='what to do, e.g. "Open the Files app"')
    _add_common(p_run)
    p_run.add_argument("--max-seconds", type=float, default=120.0, help="time limit (default 120; 0 = none)")
    p_run.add_argument("--max-steps", type=int, default=0, help="step limit (default none)")
    p_run.add_argument("--dry-run", action="store_true",
                       help="show what the model would do without touching mouse or keyboard")
    p_run.add_argument("--no-keyboard", action="store_true", help="mouse only: ignore the model's key presses")
    p_run.add_argument("--no-human-stop", action="store_true",
                       help="do not stop when the pointer is moved by someone else")
    p_run.add_argument("--idle-stop", type=int, default=25, metavar="STEPS",
                       help="stop after this many consecutive idle steps (default 25; 0 = never)")
    p_run.add_argument("--keep-going", action="store_true",
                       help="do not stop when the model itself says it is done")
    p_run.add_argument("--action-only", action="store_true",
                       help="skip the model's adaptive thinking (faster, less deliberate)")
    p_run.add_argument("--hint", default="", help="extra per-step guidance text sent with every frame")
    p_run.add_argument("--countdown", type=float, default=3.0, help="seconds before taking control (default 3)")
    p_run.add_argument("--run-dir", default=None,
                       help="where to write trace.jsonl (default ./openskydive-runs/<timestamp>)")
    p_run.add_argument("--no-trace", action="store_true", help="do not write a trace")
    p_run.add_argument("--save-frames", action="store_true",
                       help="also save every frame sent to the motor (these are screenshots of your screen)")
    p_run.add_argument("--slice-ms", type=float, default=22.0, help=argparse.SUPPRESS)
    p_run.add_argument("--settle-ms", type=float, default=45.0, help=argparse.SUPPRESS)

    p_doc = sub.add_parser(
        "doctor", help="check that capture, input permissions and the motor server work",
        description="Runs the setup checks without moving the mouse or pressing keys.")
    _add_common(p_doc)
    p_doc.add_argument("--save-frame", default="openskydive-doctor.jpg",
                       help="where to save the captured 1280x720 frame (default ./openskydive-doctor.jpg)")
    return parser


def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True

    def check(label: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        print(f"  [{'ok' if passed else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))

    print(f"openskydive {__version__} on {sys.platform} (python {sys.version.split()[0]})")
    desktop = None
    jpeg = None
    try:
        desktop = open_desktop(args.display, ctrl_as_cmd=not args.no_ctrl_as_cmd)
        sw, sh = desktop.screen_size()
        check("desktop adapter", True, f"{desktop.name}, screen {sw}x{sh}")
        frame, _, cursor = motor_frame(desktop)
        extrema = frame.convert("L").getextrema()
        jpeg = encode_jpeg(frame)
        Path(args.save_frame).write_bytes(jpeg)
        blank = extrema[0] == extrema[1]
        check("screen capture", not blank,
              f"saved {args.save_frame}, cursor at {cursor}"
              + (" -- frame is a single flat color; is capture permission granted?" if blank else ""))
        if abs(sw / sh - 16 / 9) > 0.02:
            print(f"  [note] screen is {sw}x{sh}, not 16:9. The model was trained on 16:9 "
                  "(1920x1080); other shapes are stretched and may be less precise.")
        if sys.platform == "darwin":
            from .desktop.macos import accessibility_trusted, screen_recording_granted
            where = "System Settings > Privacy & Security"
            rec = screen_recording_granted(prompt=True)
            check("screen permission (Screen Recording)", rec,
                  "" if rec else f"the frame above shows only the wallpaper. Allow your terminal app under "
                  f"{where} > Screen & System Audio Recording, then quit and reopen it")
            acc = accessibility_trusted(prompt=True)
            check("input permission (Accessibility)", acc,
                  "" if acc else f"allow your terminal app under {where} > Accessibility, then quit and reopen it")
    except DesktopError as exc:
        check("desktop adapter", False, str(exc))

    url = _motor_url(args)
    motor = MotorClient(url)
    try:
        health = motor.health()
        check("motor server", True, f"{url} engine={health.get('engine')} "
              f"router_loaded={health.get('router_loaded')} lora={health.get('lora_adapter_path')}")
        if health.get("busy"):
            print("  [note] the motor reports busy: another client may be using it (it serves one episode at a time).")
        elif jpeg is not None:
            motor.reset()
            reply = motor.act(jpeg, "Keep the mouse still and do not click anything.")
            try:
                action = parse_action(reply.text)
                check("motor round trip", True, f"{reply.latency_ms:.0f} ms (first call is slower) -> {action.describe()}")
            except ActionParseError as exc:
                check("motor round trip", False, f"unparseable reply ({exc}): {reply.text[:120]!r}")
            motor.reset()
    except MotorError as exc:
        check("motor server", False, str(exc))
        print("         Start one with server/launch_motor.sh, or point --motor-url at a remote one "
              "(for example through `ssh -L 19891:127.0.0.1:19891 gpu-host`).")
    finally:
        if desktop is not None:
            desktop.close()

    print("All checks passed." if ok else "Some checks failed.")
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    try:
        desktop = open_desktop(args.display, ctrl_as_cmd=not args.no_ctrl_as_cmd)
    except DesktopError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if sys.platform == "darwin":
        from .desktop.macos import accessibility_trusted, screen_recording_granted
        missing = []
        if not screen_recording_granted():
            missing.append("Screen Recording")
        if not args.dry_run and not accessibility_trusted():
            missing.append("Accessibility")
        if missing:
            print(f"error: missing macOS permission: {', '.join(missing)}.\n"
                  "Run `openskydive doctor` to request it, then quit and reopen your terminal app.",
                  file=sys.stderr)
            desktop.close()
            return 2
    motor = MotorClient(_motor_url(args))
    try:
        motor.health()
    except MotorError as exc:
        print(f"error: {exc}\nRun `openskydive doctor` for setup help.", file=sys.stderr)
        desktop.close()
        return 2

    run_dir: Optional[Path] = None
    if not args.no_trace:
        run_dir = Path(args.run_dir) if args.run_dir else Path("openskydive-runs") / time.strftime("%Y%m%d-%H%M%S")
    cfg = RunConfig(
        objective=args.objective,
        max_seconds=args.max_seconds,
        max_steps=args.max_steps,
        slice_s=args.slice_ms / 1000.0,
        settle_s=args.settle_ms / 1000.0,
        action_only=args.action_only,
        dry_run=args.dry_run,
        allow_keyboard=not args.no_keyboard,
        human_stop=not args.no_human_stop,
        idle_stop_steps=args.idle_stop,
        stop_on_done=not args.keep_going,
        countdown_s=args.countdown,
        hint=args.hint,
        run_dir=run_dir,
        save_frames=args.save_frames,
    )
    sw, sh = desktop.screen_size()
    print(f"Objective: {cfg.objective}")
    print(f"Desktop: {desktop.name} {sw}x{sh}   Motor: {motor.url}"
          + ("   [DRY RUN: no input will be sent]" if cfg.dry_run else ""))
    try:
        result = run(desktop, motor, cfg)
    finally:
        desktop.close()
    print(describe_stop(result))
    if run_dir is not None:
        print(f"  trace: {run_dir / 'trace.jsonl'}")
    return 0 if not result.reason.startswith("motor_error") else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "run":
        return cmd_run(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
