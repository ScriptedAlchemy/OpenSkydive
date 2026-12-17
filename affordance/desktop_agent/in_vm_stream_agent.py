#!/usr/bin/env python3
"""OpenSkydive In-VM Fast Streaming X11 Agent (runs inside Ubuntu desktop VM on port 8000).

Replaces OSWorld's 3.1 s/step synchronous PNG+sleep loop with:
  - 20-30 fps continuous screen capture + hardware cursor compositing in RAM (~8-15 ms/frame)
  - Zero-pause 30 Hz smooth actuator thread (plays 6x33ms Lumine-2 slices while next step infers!)
  - Instant HTTP GET /frame.jpg (<2 ms), GET /mjpeg (20-25 fps live stream), POST /act (<2 ms)
  - Minimal Skydive-style target ring + click ripple overlay on /mjpeg ONLY (raw pixels on /frame.jpg)
  - Instant /pause + key/button release kill-switch & human pass-through input.

Zero extra pip dependencies beyond what OSWorld's Ubuntu VM already ships (PIL, Xlib, pyautogui, pyxcursor, flask).
"""

from __future__ import annotations

import argparse
import hmac
import io
import json
import math
import os
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw

try:
    import ctypes
    ctypes.CDLL("libX11.so.6").XInitThreads()
except Exception:
    pass

# python-xlib refuses to connect when no Xauthority file exists, even to servers
# that need no cookie (virtual displays, containers). Use an empty one then.
if not os.path.exists(os.environ.get("XAUTHORITY") or os.path.expanduser("~/.Xauthority")):
    import tempfile as _tempfile
    _fd, _empty_xauth = _tempfile.mkstemp(prefix="openskydive-xauth-")
    os.close(_fd)
    os.environ["XAUTHORITY"] = _empty_xauth

try:
    from Xlib import X as _X, display as _xdisplay
except Exception:
    _X = None
    _xdisplay = None

try:
    from PIL import ImageGrab
except Exception:
    ImageGrab = None

_PYAUTOGUI_IMPORT_ERROR: Optional[BaseException] = None
try:
    import pyautogui
    pyautogui.PAUSE = 0
    pyautogui.FAILSAFE = False
except (Exception, SystemExit) as _exc:
    # PyAutoGUI exits the interpreter (SystemExit) when Tk is missing on Linux,
    # and raises when no X display is reachable. Keep going so --self-test and
    # --dry-run work, and report the real cause in main() otherwise.
    pyautogui = None
    _PYAUTOGUI_IMPORT_ERROR = _exc

try:
    from flask import Flask, Response, jsonify, request
except Exception:
    Flask = None


MOUSE_BUTTONS = {"LMB": "left", "RMB": "right", "MMB": "middle"}
_MOUSE_ALIAS = {"LB": "LMB", "RB": "RMB", "MB": "MMB"}
MODIFIER_KEYS = {
    "ctrl", "ctrlleft", "ctrlright", "control", "control_l", "control_r", "lctrl", "rctrl",
    "alt", "altleft", "altright", "alt_l", "alt_r", "lalt", "ralt",
    "shift", "shiftleft", "shiftright", "shift_l", "shift_r", "lshift", "rshift",
    "win", "winleft", "winright", "super", "super_l", "super_r", "meta", "command",
}


def _is_fault_tracked_key(k: str) -> bool:
    """Audit #92A P0.5: EVERY held key and mouse button MUST latch release_fault on failed release."""
    return bool(str(k).strip())


def _get_control_token() -> str:
    return os.environ.get("SKYDIVE_CONTROL_TOKEN", "").strip()


def _is_control_request_authorized(req: Any, expected_token: str) -> bool:
    """Audit #92A P1 #9: Constant-time verification of X-Skydive-Token or Authorization: Bearer token."""
    if not expected_token:
        return True
    tok_hdr = str(req.headers.get("X-Skydive-Token") or "").strip()
    if tok_hdr and hmac.compare_digest(tok_hdr, expected_token):
        return True
    auth_hdr = str(req.headers.get("Authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        bearer_tok = auth_hdr[7:].strip()
        if bearer_tok and hmac.compare_digest(bearer_tok, expected_token):
            return True
    return False


def _norm_key(k: str) -> str:
    s = str(k).strip()
    return _MOUSE_ALIAS.get(s, s)


def _press_order(ks: Set[str]) -> List[str]:
    return sorted(ks, key=lambda k: (0 if k.lower() in MODIFIER_KEYS else 1, k))


def _release_order(ks: Set[str]) -> List[str]:
    return sorted(ks, key=lambda k: (1 if k.lower() in MODIFIER_KEYS else 0, k))


def _split_int(val: int, n: int) -> List[int]:
    if n <= 0:
        return []
    sgn = -1 if val < 0 else 1
    a = abs(val)
    q, r = divmod(a, n)
    return [sgn * (q + (1 if i < r else 0)) for i in range(n)]


def plan_slice_execution(
    slices: List[dict],
    mouse_scale: float,
    *,
    held_mouse_at_start: bool = False,
) -> Tuple[List[int], List[int], List[bool], str]:
    """Compute per-slice (dx, dy) and press_before_move flags fixing click-alignment & drag-start bugs.

    Cases:
      1. Continuation drag (`held_mouse_at_start=True`): smooth uniform delta across all slices.
      2. New genuine drag stroke (button held across >=3 slices with movement): uniform delta AND
         press mouse button BEFORE slice `first_click_idx` moves so stroke starts at exact origin (0px late!).
      3. Non-drag click batch (button pressed & released / held <3 slices, not held at start):
         execute FULL (scaled_dx, scaled_dy) across slices 0..first_click_idx BEFORE mouseDown fires,
         leaving (0, 0) movement during/after the click!
      4. Pure move / keyboard batch: smooth uniform delta across all slices.
    """
    n_sl = len(slices)
    if n_sl <= 0:
        return [], [], [], "empty"
    raw_dx = sum(float(sl.get("dx", 0)) for sl in slices)
    raw_dy = sum(float(sl.get("dy", 0)) for sl in slices)
    if not (math.isfinite(raw_dx) and math.isfinite(raw_dy)):
        raise ValueError("non_finite_delta")
    scaled_dx = int(round(raw_dx * float(mouse_scale)))
    scaled_dy = int(round(raw_dy * float(mouse_scale)))
    press_before_move = [False] * n_sl

    if held_mouse_at_start:
        last_btn_idx: Optional[int] = None
        for idx, sl in enumerate(slices):
            ks = {_norm_key(k) for k in (sl.get("keys") or []) if str(k).strip()}
            if ks & MOUSE_BUTTONS.keys():
                last_btn_idx = idx
        if last_btn_idx is not None and last_btn_idx < n_sl - 1:
            # Drag finishing mid-chunk: complete full drag delta while button is still held, BEFORE release!
            move_n = last_btn_idx + 1
            dx_per_sl = _split_int(scaled_dx, move_n) + [0] * (n_sl - move_n)
            dy_per_sl = _split_int(scaled_dy, move_n) + [0] * (n_sl - move_n)
            return dx_per_sl, dy_per_sl, press_before_move, "drag_end"
        return _split_int(scaled_dx, n_sl), _split_int(scaled_dy, n_sl), press_before_move, "drag_continue"

    btn_counts: Dict[str, int] = {}
    first_click_idx: Optional[int] = None
    for idx, sl in enumerate(slices):
        ks = {_norm_key(k) for k in (sl.get("keys") or []) if str(k).strip()}
        btns = ks & MOUSE_BUTTONS.keys()
        if btns:
            if first_click_idx is None:
                first_click_idx = idx
            for b in btns:
                btn_counts[b] = btn_counts.get(b, 0) + 1

    if first_click_idx is None:
        return _split_int(scaled_dx, n_sl), _split_int(scaled_dy, n_sl), press_before_move, "move_or_key"

    max_btn_slices = max(btn_counts.values()) if btn_counts else 0
    has_movement = (scaled_dx != 0 or scaled_dy != 0)
    if max_btn_slices >= 3 and has_movement:
        # Genuine new drag stroke: press button BEFORE slice `first_click_idx` moves!
        press_before_move[first_click_idx] = True
        return _split_int(scaled_dx, n_sl), _split_int(scaled_dy, n_sl), press_before_move, "drag_start"

    # Non-drag click batch: complete FULL movement across 0..first_click_idx BEFORE mouseDown!
    move_n = first_click_idx + 1
    dx_per_sl = _split_int(scaled_dx, move_n) + [0] * (n_sl - move_n)
    dy_per_sl = _split_int(scaled_dy, move_n) + [0] * (n_sl - move_n)
    return dx_per_sl, dy_per_sl, press_before_move, "click_align"


def _draw_skydive_overlay(
    im: Image.Image,
    *,
    target_xy: Optional[Tuple[float, float]] = None,
    target_ts: float = 0.0,
    cursor_xy: Optional[Tuple[int, int]] = None,
    src_wh: Tuple[int, int] = (1920, 1080),
    click_ripples: Optional[List[Tuple[int, int, float]]] = None,
    paused: bool = False,
) -> Image.Image:
    """Draw sleek, minimal Skydive-style target ring & click ripples (ZERO text slop!)."""
    out = im.copy().convert("RGBA")
    ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    w, h = out.size
    sw, sh = max(1, src_wh[0]), max(1, src_wh[1])
    now = time.monotonic()

    # Slow-Brain spatial pointing ring (fades smoothly over 4.0s)
    if target_xy is not None and (now - target_ts) < 4.5:
        age = max(0.0, now - target_ts)
        alpha = int(max(30, min(220, 220 * (1.0 - age / 4.5))))
        tx = int(round(max(0.0, min(1.0, target_xy[0])) * w))
        ty = int(round(max(0.0, min(1.0, target_xy[1])) * h))
        pulse = 1.0 + 0.18 * math.sin(age * 7.0)
        r_outer = int(round(20 * pulse))
        r_inner = 5
        col_ring = (21, 84, 205, alpha)       # Cobalt blue
        col_glow = (96, 165, 250, alpha // 2) # Soft sky halo
        dr.ellipse((tx - r_outer - 3, ty - r_outer - 3, tx + r_outer + 3, ty + r_outer + 3), outline=col_glow, width=3)
        dr.ellipse((tx - r_outer, ty - r_outer, tx + r_outer, ty + r_outer), outline=col_ring, width=3)
        dr.ellipse((tx - r_inner, ty - r_inner, tx + r_inner, ty + r_inner), fill=(255, 255, 255, alpha), outline=col_ring, width=2)

    # Expanding click ripples (0.45s crisp visual feedback)
    if click_ripples:
        for cx, cy, ts in click_ripples:
            age = now - ts
            if 0.0 <= age < 0.45:
                frac = age / 0.45
                px = int(round(cx * w / sw))
                py = int(round(cy * h / sh))
                rad = int(round(8 + 26 * frac))
                a = int(round(210 * (1.0 - frac)))
                dr.ellipse((px - rad, py - rad, px + rad, py + rad), outline=(20, 184, 166, a), width=3)

    # Subtle live cursor ring (teal when active, amber when paused)
    if cursor_xy is not None:
        px = int(round(cursor_xy[0] * w / sw))
        py = int(round(cursor_xy[1] * h / sh))
        c_col = (245, 158, 11, 180) if paused else (21, 84, 205, 150)
        dr.ellipse((px - 11, py - 11, px + 11, py + 11), outline=c_col, width=2)

    return Image.alpha_composite(out, ov).convert("RGB")


def draw_target_pip(im: Image.Image, target_xy: Tuple[float, float]) -> Image.Image:
    """Optional compact visual target pip drawn on frame for spatial-pointing A/B experiments."""
    out = im.copy()
    dr = ImageDraw.Draw(out)
    w, h = out.size
    tx = int(round(max(0.0, min(1.0, target_xy[0])) * w))
    ty = int(round(max(0.0, min(1.0, target_xy[1])) * h))
    r = 14
    dr.ellipse((tx - r, ty - r, tx + r, ty + r), outline=(255, 45, 85), width=3)
    dr.line((tx - r - 6, ty, tx - 5, ty), fill=(255, 45, 85), width=2)
    dr.line((tx + 5, ty, tx + r + 6, ty), fill=(255, 45, 85), width=2)
    dr.line((tx, ty - r - 6, tx, ty - 5), fill=(255, 45, 85), width=2)
    dr.line((tx, ty + 5, tx, ty + r + 6), fill=(255, 45, 85), width=2)
    return out


_YARU_CURSOR_CACHE: Optional[Image.Image] = None
_YARU_CURSOR_LOADED: bool = False


def _load_yaru_cursor_sprite() -> Optional[Image.Image]:
    """Load authentic Ubuntu 22.04 Yaru 24x24 RGBA cursor sprite (hotspot exact (0,0)) if present."""
    global _YARU_CURSOR_CACHE, _YARU_CURSOR_LOADED
    if _YARU_CURSOR_LOADED:
        return _YARU_CURSOR_CACHE
    _YARU_CURSOR_LOADED = True
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "ubuntu_cursor_24.png"),
        os.environ.get("SKYDIVE_CURSOR_SPRITE", ""),
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                _YARU_CURSOR_CACHE = Image.open(p).convert("RGBA")
                return _YARU_CURSOR_CACHE
            except Exception:
                pass
    return None


class FastDesktopRuntime:
    """Continuous 25-30 fps X11 screen grabber + zero-pause 30 Hz smooth actuator."""

    def __init__(
        self,
        *,
        out_w: int = 1280,
        out_h: int = 720,
        jpeg_quality: int = 78,
        capture_fps: float = 25.0,
        dry_run: bool = False,
        idle_release_s: float = 0.80,
        input_backend: Any = None,
    ):
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.jpeg_quality = int(jpeg_quality)
        self.capture_fps = max(5.0, float(capture_fps))
        self.dry_run = bool(dry_run)
        self.idle_release_s = max(0.15, float(idle_release_s))
        self._input_backend = input_backend

        self._stop = threading.Event()
        self._abort_sleep = threading.Event()
        self._lock = threading.Lock()
        self._latest_raw_jpg: Optional[bytes] = None
        self._latest_raw_img: Optional[Image.Image] = None
        self._latest_frame_ts: float = 0.0
        self._frame_seq: int = 0
        self._fps_ema: float = 0.0
        self._src_wh: Tuple[int, int] = (1920, 1080)
        self._cursor_xy: Tuple[int, int] = (960, 540)
        self._cursor_write_ts: float = 0.0

        # Minimal Skydive overlay state
        self._overlay_enabled: bool = True
        self._target_xy: Optional[Tuple[float, float]] = None
        self._target_ts: float = 0.0
        self._click_ripples: List[Tuple[int, int, float]] = []

        # Actuator queue & pause/kill-switch state
        self._paused: bool = False
        self._pause_gen: int = 0
        self._min_control_gen: int = 0
        self._paused_control_gen: Optional[int] = None  # Audit #91A P0.4: require resume_gen > paused_gen after /pause(gen)
        self._act_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=4)
        self._held: Set[str] = set()
        self._release_fault: Optional[str] = None  # Audit #92A P0.5: latched on ANY key/button release failure until verified release
        self._lmb_hold_id: int = 0                 # Audit #92A P1.2: monotonic ID bumped on every not-held -> held LMB press
        self._watchdog_release_count: int = 0      # Audit #92A P1.2: monotonic count of idle-watchdog physical releases
        self._last_act_ts: float = 0.0
        self._act_lock = threading.Lock()
        self._abort_cond = threading.Condition(self._act_lock)  # Audit #91A P1.5: per-gen wakeup for /pause and /release_held
        self._slice_run_lock = threading.Lock()  # Serialize multi-slice chunk execution without blocking /pause
        self._exec_lock = threading.Lock()       # Audit #81 P0.2 FIX: serialize ALL XTest/PyAutoGUI calls + /pause release!
        self._actions_executed: int = 0
        self._game2048_state: Dict[str, Any] = {"score": 0, "moves": 0, "max_tile": 0}
        self._pbench_state: Dict[str, Any] = {
            "trial_seq": 0,
            "trial": None,
            "ack_seq": 0,
            "target_rect": None,
            "start_rect": None,
            "end_rect": None,
            "clicks": [],
            "moves": [],
            "drags": [],
            "hover_entered_ms": None,
            "hover_duration_ms": 0,
        }
        self._cap_dpy = None
        self._cap_errors: int = 0
        self._last_cap_err: str = ""
        # Fresh-post-action frame synchronization (eliminates 35ms-stale cursor overshoot at fast motor cadence!)
        self._latest_frame_grab_start_ts: float = 0.0
        self._last_act_done_ts: float = 0.0
        self._capture_wake = threading.Event()
        self._frame_cond = threading.Condition(self._lock)

        self._cap_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._act_thread = threading.Thread(target=self._actuator_loop, daemon=True)

    def start(self) -> None:
        self._cap_thread.start()
        self._act_thread.start()

    def stop(self) -> None:
        with self._act_lock:
            self._paused = True
            self._pause_gen += 1
            self._abort_cond.notify_all()
        self._stop.set()
        self._abort_sleep.set()
        with self._exec_lock:
            self._release_all_held_locked()

    @staticmethod
    def _draw_cursor_arrow(
        im: Image.Image,
        cx: int,
        cy: int,
        src_wh: Tuple[int, int],
        *,
        use_sprite: bool = True,
    ) -> None:
        """Composite authentic Ubuntu 22.04 Yaru 24x24 RGBA cursor sprite at exact (cx, cy) scaled to im.size.

        Falls back to crisp vector Adwaita arrow ONLY if `ubuntu_cursor_24.png` is missing.
        """
        w, h = im.size
        sw, sh = max(1, src_wh[0]), max(1, src_wh[1])
        px = int(round(cx * w / sw))
        py = int(round(cy * h / sh))
        sprite = _load_yaru_cursor_sprite() if use_sprite else None
        if sprite is not None:
            # Alpha-composite 24x24 RGBA sprite with exact tip hotspot (0, 0) at (px, py)
            im.paste(sprite, (px, py), sprite)
            return
        # Fallback vector arrow (tip at exact (px, py))
        pts = [
            (px, py),
            (px, py + 16),
            (px + 4, py + 12),
            (px + 7, py + 19),
            (px + 10, py + 18),
            (px + 7, py + 11),
            (px + 12, py + 11),
        ]
        dr = ImageDraw.Draw(im)
        dr.line(pts + [pts[0]], fill=(255, 255, 255), width=2)
        dr.polygon(pts, fill=(18, 20, 24), outline=(255, 255, 255))
        if 0 <= px < w and 0 <= py < h:
            im.putpixel((px, py), (18, 20, 24))

    def _grab_one_frame(self) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int]]:
        if self.dry_run:
            im = Image.new("RGB", (self.out_w, self.out_h), (24, 34, 48))
            return im, (1920, 1080), self._cursor_xy

        # Thread-safe dedicated python-xlib Display per capture thread (zero C libX11 contention/FD leak!)
        if _xdisplay is not None and _X is not None:
            if self._cap_dpy is None:
                self._cap_dpy = _xdisplay.Display()
            root = self._cap_dpy.screen().root
            geom = root.get_geometry()
            sw, sh = int(geom.width), int(geom.height)
            ptr = root.query_pointer()
            cx, cy = int(ptr.root_x), int(ptr.root_y)
            raw_x = root.get_image(0, 0, sw, sh, _X.ZPixmap, 0xFFFFFFFF)
            raw = Image.frombytes("RGB", (sw, sh), raw_x.data, "raw", "BGRX")
            if raw.size != (self.out_w, self.out_h):
                raw = raw.resize((self.out_w, self.out_h), Image.Resampling.BILINEAR)
            self._draw_cursor_arrow(raw, cx, cy, (sw, sh))
            return raw, (sw, sh), (cx, cy)

        if ImageGrab is None:
            raise RuntimeError("Neither Xlib nor PIL.ImageGrab available")
        raw = ImageGrab.grab().convert("RGB")
        src_wh = raw.size
        cx, cy = self._cursor_xy
        if raw.size != (self.out_w, self.out_h):
            raw = raw.resize((self.out_w, self.out_h), Image.Resampling.BILINEAR)
        self._draw_cursor_arrow(raw, cx, cy, src_wh)
        return raw, src_wh, (cx, cy)

    def _capture_loop(self) -> None:
        period = 1.0 / self.capture_fps
        prev_t = time.monotonic()
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                grab_start = time.monotonic()
                im, src_wh, cxy = self._grab_one_frame()
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=self.jpeg_quality)
                jpg = buf.getvalue()
                now = time.monotonic()
                dt = max(1e-3, now - prev_t)
                prev_t = now
                inst_fps = 1.0 / dt
                with self._lock:
                    self._latest_raw_img = im
                    self._latest_raw_jpg = jpg
                    self._latest_frame_ts = now
                    self._latest_frame_grab_start_ts = grab_start
                    self._frame_seq += 1
                    self._src_wh = src_wh
                    # Audit #89A P1.5: Do NOT let delayed capture started before latest input overwrite newer cursor!
                    if grab_start >= self._cursor_write_ts and grab_start >= self._last_act_done_ts:
                        self._cursor_xy = cxy
                    self._fps_ema = inst_fps if self._fps_ema <= 0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
                    # Prune expired click ripples
                    self._click_ripples = [(x, y, ts) for (x, y, ts) in self._click_ripples if (now - ts) < 0.6]
                    self._frame_cond.notify_all()
            except Exception as e:
                self._cap_errors += 1
                self._last_cap_err = str(e)[:180]
                try:
                    if self._cap_dpy is not None:
                        self._cap_dpy.close()
                except Exception:
                    pass
                self._cap_dpy = None
                time.sleep(0.05)
            elapsed = time.monotonic() - t0
            rem = period - elapsed
            if rem > 0:
                if self._capture_wake.wait(timeout=rem):
                    self._capture_wake.clear()

    def _get_backend(self) -> Any:
        if self._input_backend is not None:
            return self._input_backend
        if self.dry_run:
            return None
        return pyautogui

    def _is_stale_control_gen_locked(
        self,
        cg: Optional[int],
        *,
        allow_untagged_when_fenced: bool = False,
        strict_after_pause: bool = False,
    ) -> bool:
        """Audit #88A P0 #2 + #91A P0.4: Fail-closed on untagged /act and /resume under fence,
        and require strictly newer generation (`cg > _paused_control_gen`) for /resume and /act after /pause(gen)."""
        if strict_after_pause and self._paused_control_gen is not None:
            if cg is None or cg <= self._paused_control_gen:
                return True
        if cg is None:
            return (not allow_untagged_when_fenced) and (self._min_control_gen > 0)
        return cg < self._min_control_gen

    def _can_physically_release_locked(
        self,
        *,
        expected_pause_gen: Optional[int] = None,
        control_gen: Optional[int] = None,
        require_paused: bool = False,
        allow_untagged_when_fenced: bool = False,
    ) -> bool:
        """Audit #90A P1.1: Atomic generation/pause check under `_exec_lock` right before physical release.

        Caller MUST hold `self._exec_lock`! Prevents a suspended stale gen-10 worker (or stale pause-11)
        from EVER physically releasing a newer gen-12 drag after pause-11 -> resume-12!
        """
        with self._act_lock:
            if require_paused and not self._paused:
                return False
            if expected_pause_gen is not None and self._pause_gen != expected_pause_gen:
                return False
            if self._is_stale_control_gen_locked(
                control_gen,
                allow_untagged_when_fenced=allow_untagged_when_fenced,
            ):
                return False
            return True

    def _mark_physical_release_done(self) -> None:
        """Audit #90A P1.5: Advance `_last_act_done_ts`, invalidate cached frame freshness, and wake capture so `wait_fresh=True` returns a post-release JPEG!"""
        now = time.monotonic()
        with self._lock:
            if now > self._last_act_done_ts:
                self._last_act_done_ts = now
            if self._latest_frame_grab_start_ts >= self._last_act_done_ts:
                self._latest_frame_grab_start_ts = self._last_act_done_ts - 1e-6
        self._capture_wake.set()

    def _release_all_held_locked_counted(self) -> Tuple[bool, Optional[str], int]:
        """Release all held keys/mouse buttons. Caller MUST hold self._exec_lock!

        Audit #88A P0 #3 + #89A P0.4 + #90A P1.5 + #91A P2.4:
          - When dry_run=False and backend is unavailable, FAIL CLOSED (released=False)!
          - Physically invoke mouseUp/keyUp FIRST; NEVER clear a key from self._held or swallow errors!
          - Advance `_last_act_done_ts` whenever physical release runs so `wait_fresh=True` returns a post-release JPEG!
          - Return exact count of successful cleanup release operations so callers can count them in `committed_steps`!
        Returns (released_ok, error_message_or_none, released_count).
        """
        backend = self._get_backend()
        if backend is None and not self.dry_run:
            with self._act_lock:
                if any(_is_fault_tracked_key(k) for k in self._held):
                    self._release_fault = "input_backend_unavailable"
            return False, "input_backend_unavailable", 0
        with self._act_lock:
            if not self._held:
                self._release_fault = None
                return True, None, 0
            to_rel = list(_release_order(self._held))
        if backend is None:
            with self._act_lock:
                for k in to_rel:
                    self._held.discard(k)
                if not any(_is_fault_tracked_key(k) for k in self._held):
                    self._release_fault = None
            self._mark_physical_release_done()
            return True, None, len(to_rel)
        errors: List[str] = []
        released_count = 0
        for k in to_rel:
            try:
                if k in MOUSE_BUTTONS:
                    backend.mouseUp(button=MOUSE_BUTTONS[k], _pause=False)
                else:
                    backend.keyUp(k, _pause=False)
            except Exception as e:
                errors.append(f"{k}: {e}")
            else:
                released_count += 1
                with self._act_lock:
                    self._held.discard(k)
        if released_count > 0:
            self._mark_physical_release_done()
        if errors:
            err_msg = "; ".join(errors)
            with self._act_lock:
                if any(_is_fault_tracked_key(k) for k in self._held):
                    self._release_fault = err_msg
            return False, err_msg, released_count
        with self._act_lock:
            if not any(_is_fault_tracked_key(k) for k in self._held):
                self._release_fault = None
        return True, None, released_count

    def _release_all_held_locked(self) -> Tuple[bool, Optional[str]]:
        rel_ok, rel_err, _rel_cnt = self._release_all_held_locked_counted()
        return rel_ok, rel_err

    def _release_all_held(self) -> Tuple[bool, Optional[str]]:
        with self._exec_lock:
            return self._release_all_held_locked()

    def release_held_for_gen(
        self,
        control_gen: Optional[int] = None,
    ) -> Tuple[bool, bool, bool, int, Optional[str], List[str]]:
        """Audit #89A P1.1 + #90A P1.5 + #91A P1.5: Atomically cancel any in-flight/queued chunk BEFORE releasing!

        1. Under `_act_lock`, reject stale `control_gen` immediately (never cancelling a newer gen-12 drag!).
        2. Advance `_min_control_gen`, bump `_pause_gen`, and wake `_abort_cond` so any running `111111` chunk
           aborts its remaining slices IMMEDIATELY before we acquire `_slice_run_lock`.
        3. Drain `_act_queue` and serialize under `_slice_run_lock` + `_exec_lock` so NO remaining slice or
           queued chunk can EVER re-press LMB after `/release_held` returns `released: true`!
        Returns (ok, released, stale_gen, min_control_gen, error, held_remaining).
        """
        if control_gen is not None and (isinstance(control_gen, bool) or not isinstance(control_gen, int) or control_gen < 0):
            with self._act_lock:
                return False, False, False, self._min_control_gen, "invalid_control_gen", sorted(self._held)
        cg = self._parse_control_gen(control_gen)
        with self._act_lock:
            is_stale_cg = self._is_stale_control_gen_locked(cg, allow_untagged_when_fenced=False)
            cur_min = self._min_control_gen
            if is_stale_cg:
                return False, False, True, cur_min, "stale_control_gen", sorted(self._held)
            if cg is not None and cg > self._min_control_gen:
                self._min_control_gen = cg
                cur_min = cg
            self._pause_gen += 1
            my_pause_gen = self._pause_gen
            self._abort_cond.notify_all()
        while not self._act_queue.empty():
            try:
                self._act_queue.get_nowait()
            except queue.Empty:
                break
        with self._slice_run_lock:
            while not self._act_queue.empty():
                try:
                    self._act_queue.get_nowait()
                except queue.Empty:
                    break
            with self._exec_lock:
                if not self._can_physically_release_locked(
                    expected_pause_gen=my_pause_gen,
                    control_gen=cg,
                    allow_untagged_when_fenced=False,
                ):
                    with self._act_lock:
                        return False, False, True, self._min_control_gen, "stale_control_gen", sorted(self._held)
                rel_ok, rel_err = self._release_all_held_locked()
                with self._act_lock:
                    held_rem = sorted(self._held)
                    cur_min = self._min_control_gen
                if not rel_ok:
                    return False, False, False, cur_min, rel_err, held_rem
                self._mark_physical_release_done()
                return True, True, False, cur_min, None, held_rem

    @staticmethod
    def _parse_control_gen(val: Any) -> Optional[int]:
        """Audit #92A P2: Strict int validation (rejects bool, float like 14.5, str, negative)."""
        if val is None or isinstance(val, bool) or not isinstance(val, int):
            return None
        if val < 0:
            return None
        return int(val)

    @staticmethod
    def _parse_control_gen_strict(data: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
        """Audit #92A P2: Strictly parse optional control_gen / min_control_gen from request JSON.

        Returns (cg_or_none, error_or_none). Explicit non-None non-int (bool/float/str/negative) fails closed!
        """
        has_cg = "control_gen" in data
        has_mcg = "min_control_gen" in data
        if not has_cg and not has_mcg:
            return None, None
        raw = data.get("control_gen") if has_cg else data.get("min_control_gen")
        if raw is None:
            return None, None
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            return None, "invalid_control_gen"
        return int(raw), None

    @staticmethod
    def _parse_strict_bool(data: Dict[str, Any], key: str, default: bool = False) -> Tuple[bool, Optional[str]]:
        """Audit #92A P2: Strict bool validation (rejects truthy strings like 'false', ints, etc.)."""
        if key not in data or data[key] is None:
            return default, None
        val = data[key]
        if not isinstance(val, bool):
            return False, f"invalid_{key}"
        return val, None

    def _is_aborted_locked(self, start_gen: int, control_gen: Optional[int] = None) -> bool:
        if self._stop.is_set() or self._paused or (self._pause_gen != start_gen):
            return True
        if self._is_stale_control_gen_locked(control_gen, strict_after_pause=True):
            return True
        return False

    def _is_aborted(self, start_gen: int, control_gen: Optional[int] = None) -> bool:
        with self._act_lock:
            return self._is_aborted_locked(start_gen, control_gen)

    def _emit_release_locked(self, keys_to_rel: List[str]) -> Tuple[List[str], List[str]]:
        """Physically release keys_to_rel. Returns (released_keys, error_messages)."""
        backend = self._get_backend()
        if backend is None:
            if not self.dry_run:
                return [], ["input_backend_unavailable"]
            return list(keys_to_rel), []
        released: List[str] = []
        errors: List[str] = []
        for k in keys_to_rel:
            try:
                if k in MOUSE_BUTTONS:
                    backend.mouseUp(button=MOUSE_BUTTONS[k], _pause=False)
                else:
                    backend.keyUp(k, _pause=False)
            except Exception as e:
                op = "mouseUp" if k in MOUSE_BUTTONS else "keyUp"
                errors.append(f"{op}({k}): {e}")
            else:
                released.append(k)
        return released, errors

    def _emit_press_locked(self, keys_to_press: List[str]) -> Tuple[List[str], List[str]]:
        """Physically press keys_to_press. Returns (pressed_keys, error_messages).

        Audit #92A P0 #4: Track held state in `self._held` BEFORE invoking backend mouseDown/keyDown so
        if the backend physically presses and then raises, error cleanup & emergency STOP ALWAYS force mouseUp/keyUp!
        """
        backend = self._get_backend()
        if backend is not None:
            pressed: List[str] = []
            errors: List[str] = []
            for k in keys_to_press:
                with self._act_lock:
                    was_lmb = ("LMB" in self._held)
                    self._held.add(k)
                    if k == "LMB" and not was_lmb:
                        self._lmb_hold_id += 1
                    self._last_act_ts = time.monotonic()
                try:
                    if k in MOUSE_BUTTONS:
                        backend.mouseDown(button=MOUSE_BUTTONS[k], _pause=False)
                        try:
                            pos = backend.position()
                            px, py = int(pos.x), int(pos.y)
                        except Exception:
                            with self._lock:
                                px, py = self._cursor_xy
                        with self._lock:
                            self._click_ripples.append((px, py, time.monotonic()))
                    else:
                        backend.keyDown(k, _pause=False)
                except Exception as e:
                    op = "mouseDown" if k in MOUSE_BUTTONS else "keyDown"
                    errors.append(f"{op}({k}): {e}")
                else:
                    pressed.append(k)
            return pressed, errors
        else:
            if not self.dry_run:
                return [], ["input_backend_unavailable"]
            with self._act_lock:
                for k in keys_to_press:
                    was_lmb = ("LMB" in self._held)
                    self._held.add(k)
                    if k == "LMB" and not was_lmb:
                        self._lmb_hold_id += 1
                if keys_to_press:
                    self._last_act_ts = time.monotonic()
            if any(k in MOUSE_BUTTONS for k in keys_to_press):
                with self._lock:
                    self._click_ripples.append((self._cursor_xy[0], self._cursor_xy[1], time.monotonic()))
            return list(keys_to_press), []

    def _emit_move_scroll_locked(self, dx: int, dy: int, wh: int) -> Tuple[int, List[str]]:
        """Execute moveRel/scroll; NEVER advance software cursor on failed moveRel or missing real backend (Audit #88A P0.3 + #89A P0.4).

        Returns (committed_ops, errors).
        """
        errors: List[str] = []
        committed = 0
        backend = self._get_backend()
        if backend is not None:
            if dx != 0 or dy != 0:
                try:
                    backend.moveRel(dx, dy, _pause=False)
                except Exception as e:
                    errors.append(f"moveRel({dx},{dy}): {e}")
                else:
                    committed += 1
                    with self._lock:
                        sw, sh = self._src_wh
                        cx, cy = self._cursor_xy
                        self._cursor_xy = (max(0, min(sw - 1, cx + dx)), max(0, min(sh - 1, cy + dy)))
                        self._cursor_write_ts = time.monotonic()
            if wh != 0:
                try:
                    backend.scroll(wh, _pause=False)
                except Exception as e:
                    errors.append(f"scroll({wh}): {e}")
                else:
                    committed += 1
        else:
            if not self.dry_run:
                return 0, ["input_backend_unavailable"]
            if dx != 0 or dy != 0:
                committed += 1
                with self._lock:
                    sw, sh = self._src_wh
                    cx, cy = self._cursor_xy
                    self._cursor_xy = (max(0, min(sw - 1, cx + dx)), max(0, min(sh - 1, cy + dy)))
                    self._cursor_write_ts = time.monotonic()
            if wh != 0:
                committed += 1
        return committed, errors

    def _execute_slices_detailed(
        self,
        slices: List[dict],
        mouse_scale: float,
        slice_s: float,
        *,
        release_at_end: bool = False,
        control_gen: Optional[int] = None,
        expected_pause_gen: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not slices:
            with self._act_lock:
                held_now = sorted(self._held)
                lmb_hid = self._lmb_hold_id
                wd_cnt = self._watchdog_release_count
            return {
                "ok": False,
                "executed": False,
                "partial": False,
                "aborted": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_now,
                "errors": ["empty_slices"],
            }
        with self._slice_run_lock:
            return self._execute_slices_locked(
                slices,
                mouse_scale,
                slice_s,
                release_at_end=release_at_end,
                control_gen=control_gen,
                expected_pause_gen=expected_pause_gen,
            )

    def _execute_slices(
        self,
        slices: List[dict],
        mouse_scale: float,
        slice_s: float,
        *,
        release_at_end: bool = False,
        control_gen: Optional[int] = None,
        expected_pause_gen: Optional[int] = None,
    ) -> bool:
        res = self._execute_slices_detailed(
            slices,
            mouse_scale,
            slice_s,
            release_at_end=release_at_end,
            control_gen=control_gen,
            expected_pause_gen=expected_pause_gen,
        )
        return bool(res["ok"])

    def _execute_slices_locked(
        self,
        slices: List[dict],
        mouse_scale: float,
        slice_s: float,
        *,
        release_at_end: bool = False,
        control_gen: Optional[int] = None,
        expected_pause_gen: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not slices:
            with self._act_lock:
                held_now = sorted(self._held)
                lmb_hid = self._lmb_hold_id
                wd_cnt = self._watchdog_release_count
            return {
                "ok": False,
                "executed": False,
                "partial": False,
                "aborted": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_now,
                "errors": ["empty_slices"],
            }
        if not self.dry_run and self._get_backend() is None:
            with self._act_lock:
                held_now = sorted(self._held)
                lmb_hid = self._lmb_hold_id
                wd_cnt = self._watchdog_release_count
            return {
                "ok": False,
                "executed": False,
                "partial": False,
                "aborted": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_now,
                "errors": ["input_backend_unavailable"],
            }
        if control_gen is not None and (isinstance(control_gen, bool) or not isinstance(control_gen, int) or control_gen < 0):
            with self._act_lock:
                held_now = sorted(self._held)
                lmb_hid = self._lmb_hold_id
                wd_cnt = self._watchdog_release_count
            return {
                "ok": False,
                "executed": False,
                "partial": False,
                "aborted": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_now,
                "errors": ["invalid_control_gen"],
            }
        cg = self._parse_control_gen(control_gen)
        exp_pg = (
            int(expected_pause_gen)
            if (expected_pause_gen is not None and not isinstance(expected_pause_gen, bool))
            else None
        )
        # Audit #92A P0.1: Validate original enqueue epoch AND snapshot start_gen ATOMICALLY inside _exec_lock
        # (under _slice_run_lock) so a dequeued job can NEVER re-snapshot a newer epoch after /release_held!
        with self._exec_lock:
            with self._act_lock:
                if self._stop.is_set() or self._paused:
                    held_now = sorted(self._held)
                    return {
                        "ok": False,
                        "executed": False,
                        "partial": False,
                        "aborted": True,
                        "slices_completed": 0,
                        "committed_slices": 0,
                        "committed_steps": 0,
                        "lmb_held": ("LMB" in held_now),
                        "lmb_hold_id": self._lmb_hold_id,
                        "watchdog_release_count": self._watchdog_release_count,
                        "held": held_now,
                        "errors": ["paused"],
                    }
                if exp_pg is not None and self._pause_gen != exp_pg:
                    held_now = sorted(self._held)
                    return {
                        "ok": False,
                        "executed": False,
                        "partial": False,
                        "aborted": True,
                        "slices_completed": 0,
                        "committed_slices": 0,
                        "committed_steps": 0,
                        "lmb_held": ("LMB" in held_now),
                        "lmb_hold_id": self._lmb_hold_id,
                        "watchdog_release_count": self._watchdog_release_count,
                        "held": held_now,
                        "errors": ["stale_pause_gen"],
                    }
                if self._is_stale_control_gen_locked(cg, strict_after_pause=True):
                    held_now = sorted(self._held)
                    return {
                        "ok": False,
                        "executed": False,
                        "partial": False,
                        "aborted": True,
                        "slices_completed": 0,
                        "committed_slices": 0,
                        "committed_steps": 0,
                        "lmb_held": ("LMB" in held_now),
                        "lmb_hold_id": self._lmb_hold_id,
                        "watchdog_release_count": self._watchdog_release_count,
                        "held": held_now,
                        "errors": ["stale_control_gen"],
                    }
                if self._release_fault is not None:
                    held_now = sorted(self._held)
                    return {
                        "ok": False,
                        "executed": False,
                        "partial": False,
                        "aborted": True,
                        "slices_completed": 0,
                        "committed_slices": 0,
                        "committed_steps": 0,
                        "lmb_held": ("LMB" in held_now),
                        "lmb_hold_id": self._lmb_hold_id,
                        "watchdog_release_count": self._watchdog_release_count,
                        "held": held_now,
                        "release_fault": True,
                        "errors": [f"release_fault: {self._release_fault}"],
                    }
                # Audit #88A P0.2: Advance monotonic _min_control_gen on accepted /act so /act(12) -> /act(11) rejects 11!
                if cg is not None and cg > self._min_control_gen:
                    self._min_control_gen = cg
                start_gen = exp_pg if exp_pg is not None else self._pause_gen
                held_mouse_at_start = any(k in MOUSE_BUTTONS for k in self._held)

        try:
            dx_per_sl, dy_per_sl, press_before_move, _mode = plan_slice_execution(
                slices,
                mouse_scale,
                held_mouse_at_start=held_mouse_at_start,
            )
            slice_key_sets: List[Set[str]] = [
                {_norm_key(k) for k in (sl.get("keys") or []) if str(k).strip()}
                for sl in slices
            ]
        except Exception as exc:
            # Audit #92A P2: Invalid delta/slice preprocessing MUST NEVER leave a previously held LMB/key down!
            prep_errors = [f"invalid_slices: {exc}"]
            prep_committed_steps = 0
            with self._exec_lock:
                if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                    rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                    if rel_cnt > 0:
                        prep_committed_steps += rel_cnt
                    if not rel_ok and rel_err:
                        prep_errors.append(f"error_release: {rel_err}")
            with self._act_lock:
                held_now = sorted(self._held)
                rel_fault_now = self._release_fault is not None
                lmb_hid = self._lmb_hold_id
                wd_cnt = self._watchdog_release_count
            return {
                "ok": False,
                "executed": False,
                "partial": bool(prep_committed_steps > 0),
                "aborted": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": prep_committed_steps,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_now,
                "release_fault": rel_fault_now,
                "errors": prep_errors,
            }

        any_ran = False
        slices_completed = 0
        committed_slices = 0
        committed_steps = 0
        aborted = False
        errors: List[str] = []
        try:
            for idx_sl, sl in enumerate(slices):
                t_sl = time.monotonic()
                dx = dx_per_sl[idx_sl]
                dy = dy_per_sl[idx_sl]
                wh = int(sl.get("wheel", 0))
                keys = slice_key_sets[idx_sl]
                slice_committed = False

                # Audit #81 P0.2 + #88A P0.3 + #90A P1.1 + #91A P2.4 FIX: Atomic pause/gen check + XTest input inside _exec_lock.
                # NEVER physically release keys/buttons if our generation/pause token is already superseded!
                with self._exec_lock:
                    if self._is_aborted(start_gen, cg):
                        if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                            rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                            if rel_cnt > 0:
                                committed_steps += rel_cnt
                                any_ran = True
                            if not rel_ok and rel_err:
                                errors.append(f"abort_release: {rel_err}")
                        errors.append("aborted_mid_chunk")
                        aborted = True
                        break
                    with self._act_lock:
                        held_now = set(self._held)
                    # Audit #88A P2 #26: Prevent repeated non-modifier character keys across chunk boundaries
                    # (e.g. 'abcdeff') from collapsing into one key-down if still held from prior chunk!
                    repress_keys: Set[str] = set()
                    if idx_sl == 0:
                        for k in (held_now & keys):
                            if k in MOUSE_BUTTONS or k.lower() in MODIFIER_KEYS:
                                continue
                            # Keep continuous hold ONLY if held across >=3 leading slices of this chunk
                            lead_run = 0
                            for sks in slice_key_sets:
                                if k in sks:
                                    lead_run += 1
                                else:
                                    break
                            if lead_run < 3:
                                repress_keys.add(k)
                    to_release = _release_order((held_now - keys) | repress_keys)
                    to_press = _press_order((keys - held_now) | repress_keys)

                    # 1. Release keys/buttons leaving active set (or needing chunk-boundary re-press) FIRST
                    if to_release:
                        released_ok, rel_errs = self._emit_release_locked(to_release)
                        if released_ok:
                            committed_steps += len(released_ok)
                            slice_committed = True
                            any_ran = True
                            with self._act_lock:
                                for rk in released_ok:
                                    self._held.discard(rk)
                        if rel_errs:
                            errors.extend(rel_errs)
                            with self._act_lock:
                                if any(_is_fault_tracked_key(k) for k in self._held):
                                    self._release_fault = "; ".join(rel_errs)

                    if self._is_aborted(start_gen, cg):
                        if slice_committed:
                            committed_slices += 1
                        if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                            rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                            if rel_cnt > 0:
                                committed_steps += rel_cnt
                                any_ran = True
                            if not rel_ok and rel_err:
                                errors.append(f"abort_release: {rel_err}")
                        errors.append("aborted_mid_chunk")
                        aborted = True
                        break

                    if errors:
                        if slice_committed:
                            committed_slices += 1
                        if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                            rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                            if rel_cnt > 0:
                                committed_steps += rel_cnt
                            if not rel_ok and rel_err:
                                errors.append(f"error_release: {rel_err}")
                        any_ran = True
                        break

                    if press_before_move[idx_sl]:
                        # Genuine drag start: press button BEFORE slice moves (zero 15px-late offset!)
                        if to_press:
                            pressed_ok, press_errs = self._emit_press_locked(to_press)
                            if pressed_ok:
                                committed_steps += len(pressed_ok)
                                slice_committed = True
                                any_ran = True
                                with self._act_lock:
                                    self._held.update(pressed_ok)
                                    self._last_act_ts = time.monotonic()
                            if press_errs:
                                errors.extend(press_errs)
                        if self._is_aborted(start_gen, cg):
                            if slice_committed:
                                committed_slices += 1
                            if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                if rel_cnt > 0:
                                    committed_steps += rel_cnt
                                    any_ran = True
                                if not rel_ok and rel_err:
                                    errors.append(f"abort_release: {rel_err}")
                            errors.append("aborted_mid_chunk")
                            aborted = True
                            break
                        if errors:
                            if slice_committed:
                                committed_slices += 1
                            if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                if rel_cnt > 0:
                                    committed_steps += rel_cnt
                                if not rel_ok and rel_err:
                                    errors.append(f"error_release: {rel_err}")
                            any_ran = True
                            break
                        mv_comm, move_errs = self._emit_move_scroll_locked(dx, dy, wh)
                        if mv_comm > 0:
                            committed_steps += mv_comm
                            slice_committed = True
                            any_ran = True
                        if move_errs:
                            if slice_committed:
                                committed_slices += 1
                            errors.extend(move_errs)
                            # Audit #89A P0.5 + #90A P1.1 + #91A P2.4: Immediately release LMB/keys if moveRel fails right after mouseDown
                            # (fenced to our active generation) and count successful cleanup mouseUp in committed_steps!
                            if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                if rel_cnt > 0:
                                    committed_steps += rel_cnt
                                if not rel_ok and rel_err:
                                    errors.append(f"error_release: {rel_err}")
                            any_ran = True
                            break
                    else:
                        # Click-aligned / standard: finish moving to exact target BEFORE pressing button!
                        mv_comm, move_errs = self._emit_move_scroll_locked(dx, dy, wh)
                        if mv_comm > 0:
                            committed_steps += mv_comm
                            slice_committed = True
                            any_ran = True
                        if move_errs:
                            if slice_committed:
                                committed_slices += 1
                            errors.extend(move_errs)
                            if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                if rel_cnt > 0:
                                    committed_steps += rel_cnt
                                if not rel_ok and rel_err:
                                    errors.append(f"error_release: {rel_err}")
                            any_ran = True
                            break
                        if self._is_aborted(start_gen, cg):
                            if slice_committed:
                                committed_slices += 1
                            if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                if rel_cnt > 0:
                                    committed_steps += rel_cnt
                                    any_ran = True
                                if not rel_ok and rel_err:
                                    errors.append(f"abort_release: {rel_err}")
                            errors.append("aborted_mid_chunk")
                            aborted = True
                            break
                        if to_press:
                            pressed_ok, press_errs = self._emit_press_locked(to_press)
                            if pressed_ok:
                                committed_steps += len(pressed_ok)
                                slice_committed = True
                                any_ran = True
                                with self._act_lock:
                                    self._held.update(pressed_ok)
                                    self._last_act_ts = time.monotonic()
                            if press_errs:
                                if slice_committed:
                                    committed_slices += 1
                                errors.extend(press_errs)
                                if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                    rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                    if rel_cnt > 0:
                                        committed_steps += rel_cnt
                                    if not rel_ok and rel_err:
                                        errors.append(f"error_release: {rel_err}")
                                any_ran = True
                                break

                    with self._act_lock:
                        self._last_act_ts = time.monotonic()
                    any_ran = True
                    slices_completed += 1
                    committed_slices += 1

                rem = slice_s - (time.monotonic() - t_sl)
                if rem > 0:
                    # Audit #91A P1.5: Wakes immediately (<1 ms) on set_paused(True), release_held_for_gen(), or stop()!
                    with self._act_lock:
                        if not self._is_aborted_locked(start_gen, cg):
                            self._abort_cond.wait(timeout=rem)
                        aborted_in_sleep = self._is_aborted_locked(start_gen, cg)
                    if aborted_in_sleep:
                        with self._exec_lock:
                            # Audit #90A P1.1: NEVER release if pause/resume/release_held already bumped _pause_gen or _min_control_gen!
                            if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                                rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                                if rel_cnt > 0:
                                    committed_steps += rel_cnt
                                    any_ran = True
                                if not rel_ok and rel_err:
                                    errors.append(f"abort_release: {rel_err}")
                        errors.append("aborted_mid_chunk")
                        aborted = True
                        break

            # Preserve held mouse buttons/modifiers (and continuous >=3-slice key holds) across consecutive chunks
            # for continuous drags (e.g. GIMP). Release non-modifier single/short character taps at chunk boundary
            # so repeated keys across chunk boundaries ('abcdeff') NEVER collapse into one keyDown (Audit #88A P2 #26)!
            if not aborted and not errors:
                if release_at_end:
                    with self._exec_lock:
                        if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                            rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                            if rel_cnt > 0:
                                committed_steps += rel_cnt
                                any_ran = True
                            if not rel_ok and rel_err:
                                errors.append(f"release_at_end: {rel_err}")
                else:
                    with self._exec_lock:
                        if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                            with self._act_lock:
                                held_end = set(self._held)
                            trailing_tap_keys: List[str] = []
                            for k in _release_order(held_end):
                                if k in MOUSE_BUTTONS or k.lower() in MODIFIER_KEYS:
                                    continue
                                trail_run = 0
                                for sks in reversed(slice_key_sets):
                                    if k in sks:
                                        trail_run += 1
                                    else:
                                        break
                                if trail_run < 3:
                                    trailing_tap_keys.append(k)
                            if trailing_tap_keys:
                                released_ok, rel_errs = self._emit_release_locked(trailing_tap_keys)
                                if released_ok:
                                    committed_steps += len(released_ok)
                                    with self._act_lock:
                                        for rk in released_ok:
                                            self._held.discard(rk)
                                if rel_errs:
                                    errors.extend(rel_errs)
                                    with self._act_lock:
                                        if any(_is_fault_tracked_key(k) for k in self._held):
                                            self._release_fault = "; ".join(rel_errs)
        except Exception as exc:
            # Audit #90A Physical Lease + #91A P2.4 + #92A P2: Catch malformed slice ValueError / unexpected mid-chunk error,
            # attempt generation-guarded cleanup release, count cleanup mouseUp in committed_steps, and report honest held!
            # Only mark any_ran=True if cleanup actually committed physical ops (malformed first wheel with 0 ops -> partial=False!).
            errors.append(f"slice_error: {exc}")
            with self._exec_lock:
                if self._can_physically_release_locked(expected_pause_gen=start_gen, control_gen=cg):
                    rel_ok, rel_err, rel_cnt = self._release_all_held_locked_counted()
                    if rel_cnt > 0:
                        committed_steps += rel_cnt
                        any_ran = True
                    if not rel_ok and rel_err:
                        errors.append(f"error_release: {rel_err}")
        finally:
            if any_ran:
                with self._lock:
                    self._last_act_done_ts = time.monotonic()
                self._capture_wake.set()

        with self._act_lock:
            held_after = sorted(self._held)
            lmb_hid_after = self._lmb_hold_id
            wd_cnt_after = self._watchdog_release_count
        completed_clean = (not aborted) and (not errors) and (slices_completed == len(slices))
        partial = (not completed_clean) and (any_ran or committed_slices > 0 or committed_steps > 0 or slices_completed > 0)
        return {
            "ok": bool(completed_clean),
            "executed": bool(completed_clean),
            "partial": bool(partial),
            "aborted": bool(aborted),
            "slices_completed": slices_completed,
            "committed_slices": committed_slices,
            "committed_steps": committed_steps,
            "lmb_held": ("LMB" in held_after),
            "lmb_hold_id": lmb_hid_after,
            "watchdog_release_count": wd_cnt_after,
            "held": held_after,
            "errors": errors,
        }

    def _actuator_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._act_queue.get(timeout=0.05)
            except queue.Empty:
                # Idle watchdog: safely release held keys/buttons if no new chunk arrived for idle_release_s
                with self._act_lock:
                    has_held = bool(self._held)
                    wd_pgen = self._pause_gen
                    wd_mgen = self._min_control_gen
                    stale_idle = has_held and (self._last_act_ts > 0.0) and ((time.monotonic() - self._last_act_ts) >= self.idle_release_s)
                if stale_idle:
                    with self._exec_lock:
                        # Re-check under both locks so an active sync chunk or newer gen isn't interrupted
                        with self._act_lock:
                            still_stale = (
                                bool(self._held)
                                and self._pause_gen == wd_pgen
                                and self._min_control_gen == wd_mgen
                                and ((time.monotonic() - self._last_act_ts) >= self.idle_release_s)
                            )
                        if still_stale:
                            rel_ok_wd, _rel_err_wd, rel_cnt_wd = self._release_all_held_locked_counted()
                            if rel_cnt_wd > 0 or not rel_ok_wd:
                                with self._act_lock:
                                    self._watchdog_release_count += 1
                continue
            job_cg = self._parse_control_gen(job.get("control_gen"))
            job_epg_raw = job.get("enqueue_pause_gen")
            job_epg = (
                int(job_epg_raw)
                if (job_epg_raw is not None and not isinstance(job_epg_raw, bool))
                else None
            )
            with self._act_lock:
                is_p = self._paused
                stale_cg = self._is_stale_control_gen_locked(job_cg, strict_after_pause=True)
                job_pgen = job_epg if job_epg is not None else self._pause_gen
                stale_epg = (job_epg is not None and job_epg != self._pause_gen)
            if is_p or stale_cg or stale_epg:
                # Audit #90A P1.1 + #91A P1.5: NEVER execute or release on a stale/paused/cancelled async job!
                continue
            try:
                # Audit #92A P0 #3: Pass original enqueue_pause_gen into _execute_slices so epoch validation
                # and start_gen snapshot happen atomically INSIDE _slice_run_lock + _exec_lock!
                ran = self._execute_slices(
                    job.get("slices") or [],
                    float(job.get("mouse_scale", 1.5)),
                    float(job.get("slice_s", 0.033)),
                    release_at_end=bool(job.get("release_at_end", False)),
                    control_gen=job_cg,
                    expected_pause_gen=job_epg,
                )
                if ran:
                    with self._lock:
                        self._actions_executed += 1
            except Exception:
                with self._exec_lock:
                    if self._can_physically_release_locked(expected_pause_gen=job_pgen, control_gen=job_cg):
                        self._release_all_held_locked()

    def enqueue_slices(
        self,
        slices: List[dict],
        *,
        mouse_scale: float = 1.5,
        slice_s: float = 0.033,
        release_at_end: bool = False,
        control_gen: Optional[int] = None,
        expected_pause_gen: Optional[int] = None,
    ) -> bool:
        if not self.dry_run and self._get_backend() is None:
            return False
        if control_gen is not None and (isinstance(control_gen, bool) or not isinstance(control_gen, int) or control_gen < 0):
            return False
        cg = self._parse_control_gen(control_gen)
        exp_pg = (
            int(expected_pause_gen)
            if (expected_pause_gen is not None and not isinstance(expected_pause_gen, bool))
            else None
        )
        with self._act_lock:
            if self._paused or self._release_fault is not None:
                return False
            if exp_pg is not None and self._pause_gen != exp_pg:
                return False
            if self._is_stale_control_gen_locked(cg, strict_after_pause=True):
                return False
            # Audit #88A P0.2: Advance monotonic _min_control_gen on accepted /act!
            if cg is not None and cg > self._min_control_gen:
                self._min_control_gen = cg
            enq_pgen = exp_pg if exp_pg is not None else self._pause_gen
        # Drop oldest stale queued chunk if motor produces faster than actuator (never build lag!)
        while self._act_queue.full():
            try:
                self._act_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._act_queue.put_nowait({
                "slices": slices,
                "mouse_scale": mouse_scale,
                "slice_s": slice_s,
                "release_at_end": bool(release_at_end),
                "control_gen": cg,
                "enqueue_pause_gen": enq_pgen,
            })
            return True
        except queue.Full:
            return False

    def set_paused_with_release(
        self,
        paused: bool,
        *,
        control_gen: Optional[int] = None,
        emergency: bool = False,
    ) -> Tuple[bool, int, bool, Optional[str]]:
        """Pause or resume actuator with monotonic control_gen fence + verified physical release.

        Audit #88A P0 #2: When _min_control_gen > 0, untagged resume (control_gen=None) is rejected!
        Audit #88A P0 #3: Returns (accepted, cur_min, released_ok, release_error) without clearing
        held keys/buttons or swallowing exceptions when physical mouseUp/keyUp raises!
        Audit #91A P0.1: Emergency pause (`emergency=True`) bypasses stale control_gen and advances
        `_min_control_gen` so a cold STOP ALWAYS pauses the VM even when `/health` was unavailable!
        Audit #91A P0.2: Resume is refused while `_release_fault` is latched (physical LMB release failed)!
        """
        paused_b = bool(paused)
        if not isinstance(emergency, bool):
            with self._act_lock:
                return False, self._min_control_gen, False, "invalid_emergency"
        if control_gen is not None and (isinstance(control_gen, bool) or not isinstance(control_gen, int) or control_gen < 0):
            with self._act_lock:
                return False, self._min_control_gen, False, "invalid_control_gen"
        cg = self._parse_control_gen(control_gen)
        if paused_b:
            # Audit #81 P0.2 + #87A P0.5 + #91A P0.1: Validate monotonic control_gen (bypassed on emergency STOP),
            # mark paused + bump _pause_gen + wake any slice sleep BEFORE acquiring _exec_lock,
            # then drain queue & release all held keys INSIDE _exec_lock!
            with self._act_lock:
                if (not emergency) and self._is_stale_control_gen_locked(cg, allow_untagged_when_fenced=True):
                    return False, self._min_control_gen, False, "stale_control_gen"
                if emergency:
                    target_min = max(self._min_control_gen + 1, cg if cg is not None else 0)
                    self._min_control_gen = target_min
                    self._paused_control_gen = target_min
                    eff_cg: Optional[int] = target_min
                else:
                    if cg is not None and cg > self._min_control_gen:
                        self._min_control_gen = cg
                    # Audit #91A P0.4: Record paused generation so replaying same-gen /resume(gen) + /act(gen)
                    # after /pause(gen) is REJECTED; require strictly newer generation (`resume_gen > paused_gen`)!
                    if cg is not None or self._min_control_gen > 0:
                        self._paused_control_gen = max(self._min_control_gen, cg if cg is not None else 0)
                    eff_cg = cg
                cur_min = self._min_control_gen
                self._paused = True
                self._pause_gen += 1
                my_pause_gen = self._pause_gen
                self._abort_cond.notify_all()
            self._abort_sleep.set()
            while not self._act_queue.empty():
                try:
                    self._act_queue.get_nowait()
                except queue.Empty:
                    break
            with self._exec_lock:
                # Audit #89A P1.1 + #90A P1.1: Atomically verify pause_gen + control_gen under _exec_lock
                # so a stale pause can NEVER release a newer resumed drag!
                if not self._can_physically_release_locked(
                    expected_pause_gen=my_pause_gen,
                    control_gen=eff_cg,
                    require_paused=True,
                    allow_untagged_when_fenced=True,
                ):
                    with self._act_lock:
                        cur_min = self._min_control_gen
                    return False, cur_min, False, "stale_control_gen"
                with self._act_lock:
                    cur_min = self._min_control_gen
                rel_ok, rel_err = self._release_all_held_locked()
                if rel_ok:
                    self._mark_physical_release_done()
            return True, cur_min, rel_ok, rel_err
        else:
            with self._exec_lock:
                with self._act_lock:
                    if self._is_stale_control_gen_locked(
                        cg,
                        allow_untagged_when_fenced=False,
                        strict_after_pause=True,
                    ):
                        return False, self._min_control_gen, True, "stale_control_gen"
                    if self._release_fault is not None:
                        return False, self._min_control_gen, False, f"release_fault: {self._release_fault}"
                    if self._held:
                        return False, self._min_control_gen, False, f"held_inputs_active: {sorted(self._held)}"
                    if cg is not None and cg > self._min_control_gen:
                        self._min_control_gen = cg
                    self._paused_control_gen = None
                    cur_min = self._min_control_gen
                    self._paused = False
                    self._pause_gen += 1
                    self._abort_sleep.clear()
                    self._abort_cond.notify_all()
            return True, cur_min, True, None

    def set_paused(self, paused: bool, *, control_gen: Optional[int] = None, emergency: bool = False) -> Tuple[bool, int]:
        """Pause or resume actuator with monotonic control_gen fence (Audit #87A P0.5 + #88A P0 #2 + #91A P0.1).

        Returns (accepted, current_min_control_gen). A stale request (or untagged resume when
        _min_control_gen > 0) is rejected without mutating _paused.
        """
        accepted, cur_min, _rel_ok, _rel_err = self.set_paused_with_release(
            paused, control_gen=control_gen, emergency=emergency
        )
        return accepted, cur_min

    def set_overlay(self, *, target_xy: Optional[Tuple[float, float]] = None, enabled: Optional[bool] = None) -> None:
        with self._lock:
            if enabled is not None:
                self._overlay_enabled = bool(enabled)
            if target_xy is not None:
                self._target_xy = (float(target_xy[0]), float(target_xy[1]))
                self._target_ts = time.monotonic()

    def clear_overlay_target(self) -> None:
        with self._lock:
            self._target_xy = None

    def human_input(self, payload: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Direct human pass-through click/move/key/scroll from browser UI or bench (validated & serialized).

        Audit #89A P0.4: Fails closed when dry_run=False and input backend is unavailable — NEVER advances software cursor!
        """
        kind = str(payload.get("kind") or "")
        with self._lock:
            sw, sh = self._src_wh
        backend = self._get_backend()
        if backend is None and not self.dry_run:
            return False, "input_backend_unavailable"
        with self._exec_lock:
            with self._act_lock:
                rel_fault = self._release_fault
            if rel_fault is not None and kind in ("move", "click", "key", "type"):
                return False, f"release_fault: {rel_fault}"
            try:
                if kind == "move":
                    raw_x, raw_y = float(payload.get("x", 0.5)), float(payload.get("y", 0.5))
                    if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
                        return False, "non_finite_coords"
                    if payload.get("pixels"):
                        px = max(0, min(sw - 1, int(round(raw_x))))
                        py = max(0, min(sh - 1, int(round(raw_y))))
                    else:
                        nx = max(0.0, min(1.0, raw_x))
                        ny = max(0.0, min(1.0, raw_y))
                        px, py = int(round(nx * (sw - 1))), int(round(ny * (sh - 1)))
                    if backend is not None:
                        backend.moveTo(px, py, _pause=False)
                    now = time.monotonic()
                    with self._lock:
                        self._cursor_xy = (px, py)
                        self._cursor_write_ts = now
                        self._last_act_done_ts = now
                    self._capture_wake.set()
                    return True, None
                if backend is None:
                    return True, None
                if kind == "click":
                    raw_x, raw_y = float(payload.get("x", 0.5)), float(payload.get("y", 0.5))
                    if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
                        return False, "non_finite_coords"
                    nx = max(0.0, min(1.0, raw_x))
                    ny = max(0.0, min(1.0, raw_y))
                    btn = str(payload.get("button", "left"))
                    if btn not in ("left", "right", "middle"):
                        btn = "left"
                    px, py = max(0, min(sw - 1, int(round(nx * (sw - 1))))), max(0, min(sh - 1, int(round(ny * (sh - 1)))))
                    backend.click(px, py, button=btn, _pause=False)
                    now = time.monotonic()
                    with self._lock:
                        self._cursor_xy = (px, py)
                        self._cursor_write_ts = now
                        self._click_ripples.append((px, py, now))
                        self._last_act_done_ts = now
                    self._capture_wake.set()
                    return True, None
                elif kind == "key":
                    k = str(payload.get("key") or "").strip()[:24]
                    if k and k.replace("_", "").isalnum():
                        backend.press(k, _pause=False)
                        with self._lock:
                            self._last_act_done_ts = time.monotonic()
                        self._capture_wake.set()
                        return True, None
                    return False, "invalid_key"
                elif kind == "type":
                    txt = str(payload.get("text") or "")[:256]
                    if txt:
                        backend.write(txt, interval=0.01)
                        with self._lock:
                            self._last_act_done_ts = time.monotonic()
                        self._capture_wake.set()
                        return True, None
                    return False, "empty_text"
                return False, f"unsupported_kind:{kind}"
            except Exception as e:
                return False, str(e)[:160]

    def get_frame_jpeg(
        self,
        *,
        with_overlay: bool = False,
        pip_xy: Optional[Tuple[float, float]] = None,
        wait_fresh: bool = False,
        fresh_timeout_s: float = 0.18,
    ) -> Optional[bytes]:
        with self._lock:
            if wait_fresh and self._last_act_done_ts > 0.0:
                deadline = time.monotonic() + float(fresh_timeout_s)
                while self._latest_frame_grab_start_ts < self._last_act_done_ts and not self._stop.is_set():
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._frame_cond.wait(timeout=rem)
                # Audit #89A P1.5: Fail closed on wait_fresh=True timeout — NEVER silently return pre-action JPEG!
                if self._latest_frame_grab_start_ts < self._last_act_done_ts:
                    return None
            raw_jpg = self._latest_raw_jpg
            raw_img = self._latest_raw_img
            ov_en = self._overlay_enabled
            txy = self._target_xy
            tts = self._target_ts
            cxy = self._cursor_xy
            swh = self._src_wh
            rips = list(self._click_ripples)
            paused = self._paused
        if raw_img is None or raw_jpg is None:
            return None
        if pip_xy is not None:
            im_pip = draw_target_pip(raw_img, pip_xy)
            buf = io.BytesIO()
            im_pip.save(buf, format="JPEG", quality=self.jpeg_quality)
            return buf.getvalue()
        if not with_overlay or not ov_en:
            return raw_jpg
        ov_im = _draw_skydive_overlay(
            raw_img,
            target_xy=txy,
            target_ts=tts,
            cursor_xy=cxy,
            src_wh=swh,
            click_ripples=rips,
            paused=paused,
        )
        buf = io.BytesIO()
        ov_im.save(buf, format="JPEG", quality=self.jpeg_quality)
        return buf.getvalue()

    def status_dict(self) -> Dict[str, Any]:
        with self._act_lock:
            paused_now = self._paused
            min_cg = self._min_control_gen
            paused_cg = self._paused_control_gen
            held_now = sorted(self._held)
            rel_fault = self._release_fault is not None
            lmb_hid = self._lmb_hold_id
            wd_cnt = self._watchdog_release_count
        with self._lock:
            return {
                "ok": self._latest_raw_jpg is not None,
                "fps": round(self._fps_ema, 1),
                "frame_seq": self._frame_seq,
                "out_wh": [self.out_w, self.out_h],
                "src_wh": list(self._src_wh),
                "cursor": list(self._cursor_xy),
                "paused": paused_now,
                "min_control_gen": min_cg,
                "paused_control_gen": paused_cg,
                "held": held_now,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "release_fault": rel_fault,
                "overlay_enabled": self._overlay_enabled,
                "target_xy": list(self._target_xy) if self._target_xy else None,
                "queue_depth": self._act_queue.qsize(),
                "actions_executed": self._actions_executed,
            }


def create_app(rt: FastDesktopRuntime):
    if Flask is None:
        raise RuntimeError("Flask is required to run HTTP server")
    app = Flask(__name__)

    _CONTROL_AUTH_PATHS = frozenset({
        "/act", "/pause", "/resume", "/release_held", "/human", "/overlay",
        "/frame.jpg", "/mjpeg", "/precision_bench/trial",
    })

    @app.before_request
    def _check_control_auth():
        # Audit #92A P1 #9: Optional backward-compatible token auth when SKYDIVE_CONTROL_TOKEN is set.
        expected = _get_control_token()
        if not expected:
            return None
        if request.path in _CONTROL_AUTH_PATHS:
            if not _is_control_request_authorized(request, expected):
                return jsonify({"ok": False, "error": "unauthorized"}), 401
        return None

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(rt.status_dict())

    @app.route("/frame.jpg", methods=["GET"])
    def frame_jpg():
        pip_s = request.args.get("pip", "").strip()
        pip_xy = None
        if pip_s and "," in pip_s:
            try:
                px, py = pip_s.split(",", 1)
                pip_xy = (float(px), float(py))
            except Exception:
                pip_xy = None
        ov = request.args.get("overlay", "0") == "1"
        fresh = request.args.get("fresh", "1") != "0"
        try:
            fresh_timeout_s = max(0.01, min(2.0, float(request.args.get("fresh_timeout_s", "0.18"))))
        except Exception:
            fresh_timeout_s = 0.18
        jpg = rt.get_frame_jpeg(with_overlay=ov, pip_xy=pip_xy, wait_fresh=fresh, fresh_timeout_s=fresh_timeout_s)
        if jpg is None:
            with rt._lock:
                is_stale_timeout = bool(
                    fresh
                    and rt._latest_raw_jpg is not None
                    and rt._last_act_done_ts > 0.0
                    and rt._latest_frame_grab_start_ts < rt._last_act_done_ts
                )
            if is_stale_timeout:
                return jsonify({"ok": False, "error": "stale_frame_timeout"}), 503
            return jsonify({"ok": False, "error": "no_frame_yet"}), 503
        return Response(jpg, mimetype="image/jpeg")

    @app.route("/mjpeg", methods=["GET"])
    def mjpeg():
        ov = request.args.get("overlay", "1") != "0"
        target_fps = max(5.0, min(30.0, float(request.args.get("fps", "20"))))
        period = 1.0 / target_fps

        def _gen():
            while not rt._stop.is_set():
                t0 = time.monotonic()
                jpg = rt.get_frame_jpeg(with_overlay=ov)
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                        + jpg + b"\r\n"
                    )
                rem = period - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)

        return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/act", methods=["POST"])
    def act():
        data = request.get_json(force=True, silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"ok": False, "queued": False, "executed": False, "error": "invalid_json_object", "errors": ["invalid_json_object"]}), 400
        cg, cg_err = rt._parse_control_gen_strict(data)
        with rt._act_lock:
            cur_min = rt._min_control_gen
            is_paused_now = rt._paused
            held_now = sorted(rt._held)
            rel_fault_now = rt._release_fault
            enq_pgen_now = rt._pause_gen
            lmb_hid_now = rt._lmb_hold_id
            wd_cnt_now = rt._watchdog_release_count
            is_stale_cg = False if cg_err else rt._is_stale_control_gen_locked(cg, strict_after_pause=True)
        if cg_err:
            return jsonify({
                "ok": False,
                "queued": False,
                "executed": False,
                "partial": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid_now,
                "watchdog_release_count": wd_cnt_now,
                "held": held_now,
                "release_fault": (rel_fault_now is not None),
                "stale_gen": False,
                "paused": is_paused_now,
                "min_control_gen": cur_min,
                "error": cg_err,
                "errors": [cg_err],
                "queue_depth": rt._act_queue.qsize(),
            }), 400
        slices = (data.get("slices") or [])[:12]
        ms = max(0.1, min(5.0, float(data.get("mouse_scale", 1.5))))
        sl_s = max(0.005, min(0.25, float(data.get("slice_s", 0.020))))
        rel_end = bool(data.get("release_at_end", False))
        if is_stale_cg:
            return jsonify({
                "ok": False,
                "queued": False,
                "executed": False,
                "partial": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid_now,
                "watchdog_release_count": wd_cnt_now,
                "held": held_now,
                "release_fault": (rel_fault_now is not None),
                "stale_gen": True,
                "paused": is_paused_now,
                "min_control_gen": cur_min,
                "queue_depth": rt._act_queue.qsize(),
            })
        if rel_fault_now is not None:
            return jsonify({
                "ok": False,
                "queued": False,
                "executed": False,
                "partial": False,
                "slices_completed": 0,
                "committed_slices": 0,
                "committed_steps": 0,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid_now,
                "watchdog_release_count": wd_cnt_now,
                "held": held_now,
                "release_fault": True,
                "error": f"release_fault: {rel_fault_now}",
                "errors": [f"release_fault: {rel_fault_now}"],
                "stale_gen": False,
                "paused": is_paused_now,
                "min_control_gen": cur_min,
                "queue_depth": rt._act_queue.qsize(),
            })
        if bool(data.get("sync", False)):
            # Closed-loop zero-overshoot execution: finish all 6 smooth slices (~120ms) BEFORE returning
            # so Lumine-2 NEVER sees a stale cursor position or stacks queued dx/dy overshoot!
            if is_paused_now:
                return jsonify({
                    "ok": False,
                    "queued": False,
                    "executed": False,
                    "partial": False,
                    "slices_completed": 0,
                    "committed_slices": 0,
                    "committed_steps": 0,
                    "lmb_held": ("LMB" in held_now),
                    "lmb_hold_id": lmb_hid_now,
                    "watchdog_release_count": wd_cnt_now,
                    "held": held_now,
                    "errors": ["paused"],
                    "stale_gen": False,
                    "paused": True,
                    "min_control_gen": cur_min,
                    "queue_depth": 0,
                })
            res = rt._execute_slices_detailed(
                slices,
                ms,
                sl_s,
                release_at_end=rel_end,
                control_gen=cg,
                expected_pause_gen=enq_pgen_now,
            )
            with rt._act_lock:
                cur_min_after = rt._min_control_gen
                paused_after = rt._paused
                stale_after = rt._is_stale_control_gen_locked(cg, strict_after_pause=True)
                held_after = sorted(rt._held)
                rel_fault_after = rt._release_fault is not None
                lmb_hid_after = rt._lmb_hold_id
                wd_cnt_after = rt._watchdog_release_count
            ok_exec = bool(res["ok"] and not stale_after and not paused_after and not rel_fault_after)
            errors = list(res.get("errors") or [])
            if stale_after and not ok_exec and "stale_control_gen" not in errors:
                errors.append("stale_control_gen")
            if paused_after and not ok_exec and "paused" not in errors:
                errors.append("paused")
            committed_steps = int(res.get("committed_steps", 0))
            committed_slices = int(res.get("committed_slices", 0))
            slices_completed = int(res.get("slices_completed", 0))
            partial = bool(res.get("partial") or (not ok_exec and (slices_completed > 0 or committed_slices > 0 or committed_steps > 0)))
            lmb_held_after = bool(res.get("lmb_held", "LMB" in held_after) or ("LMB" in held_after))
            with rt._lock:
                if ok_exec:
                    rt._actions_executed += 1
                sw, sh = max(1, rt._src_wh[0]), max(1, rt._src_wh[1])
                cx, cy = rt._cursor_xy
            cx_n = round(max(0.0, min(1.0, cx / sw)), 4)
            cy_n = round(max(0.0, min(1.0, cy / sh)), 4)
            return jsonify({
                "ok": ok_exec,
                "queued": ok_exec,
                "executed": ok_exec,
                "partial": partial,
                "slices_completed": slices_completed,
                "committed_slices": committed_slices,
                "committed_steps": committed_steps,
                "lmb_held": lmb_held_after,
                "lmb_hold_id": int(res.get("lmb_hold_id", lmb_hid_after)),
                "watchdog_release_count": int(res.get("watchdog_release_count", wd_cnt_after)),
                "held": held_after,
                "release_fault": bool(res.get("release_fault", False) or rel_fault_after),
                "errors": errors,
                "stale_gen": bool(stale_after and not ok_exec),
                "paused": paused_after,
                "min_control_gen": cur_min_after,
                "queue_depth": 0,
                "cursor_norm": [cx_n, cy_n],
            })
        backend_missing = (not rt.dry_run) and (rt._get_backend() is None)
        ok = False if backend_missing else rt.enqueue_slices(
            slices,
            mouse_scale=ms,
            slice_s=sl_s,
            release_at_end=rel_end,
            control_gen=cg,
            expected_pause_gen=enq_pgen_now,
        )
        with rt._act_lock:
            cur_min_after = rt._min_control_gen
            paused_after = rt._paused
            stale_after = rt._is_stale_control_gen_locked(cg, strict_after_pause=True)
            lmb_hid_after = rt._lmb_hold_id
            wd_cnt_after = rt._watchdog_release_count
        async_resp: Dict[str, Any] = {
            "ok": bool(ok),
            "queued": ok,
            "executed": False,
            "stale_gen": bool(stale_after),
            "paused": paused_after,
            "min_control_gen": cur_min_after,
            "lmb_hold_id": lmb_hid_after,
            "watchdog_release_count": wd_cnt_after,
            "queue_depth": rt._act_queue.qsize(),
        }
        if backend_missing:
            async_resp["error"] = "input_backend_unavailable"
            async_resp["errors"] = ["input_backend_unavailable"]
        return jsonify(async_resp)

    @app.route("/release_held", methods=["POST"])
    def release_held():
        data = request.get_json(force=True, silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"ok": False, "released": False, "error": "invalid_json_object"}), 400
        cg, cg_err = rt._parse_control_gen_strict(data)
        if cg_err:
            with rt._act_lock:
                cur_min = rt._min_control_gen
                held_rem = sorted(rt._held)
                rel_fault_r = rt._release_fault is not None
                lmb_hid = rt._lmb_hold_id
                wd_cnt = rt._watchdog_release_count
            return jsonify({
                "ok": False,
                "released": False,
                "stale_gen": False,
                "min_control_gen": cur_min,
                "lmb_held": ("LMB" in held_rem),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_rem,
                "release_fault": rel_fault_r,
                "error": cg_err,
            }), 400
        # Audit #89A P1.1: Atomic gen check + physical release under _exec_lock!
        ok_r, released_r, stale_r, cur_min, err_r, held_rem = rt.release_held_for_gen(cg)
        with rt._act_lock:
            rel_fault_r = rt._release_fault is not None
            lmb_hid = rt._lmb_hold_id
            wd_cnt = rt._watchdog_release_count
        resp_r: Dict[str, Any] = {
            "ok": ok_r,
            "released": released_r,
            "stale_gen": stale_r,
            "min_control_gen": cur_min,
            "lmb_held": ("LMB" in held_rem),
            "lmb_hold_id": lmb_hid,
            "watchdog_release_count": wd_cnt,
            "held": held_rem,
            "release_fault": rel_fault_r,
        }
        if err_r is not None:
            resp_r["error"] = err_r
        return jsonify(resp_r)

    @app.route("/overlay", methods=["POST"])
    def overlay():
        data = request.get_json(force=True, silent=True) or {}
        if data.get("clear"):
            rt.clear_overlay_target()
        txy = data.get("target_xy")
        en = data.get("enabled")
        rt.set_overlay(
            target_xy=(float(txy[0]), float(txy[1])) if isinstance(txy, (list, tuple)) and len(txy) == 2 else None,
            enabled=bool(en) if en is not None else None,
        )
        return jsonify({"ok": True})

    @app.route("/pause", methods=["POST"])
    def pause():
        data = request.get_json(force=True, silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"ok": False, "paused": False, "released": False, "error": "invalid_json_object"}), 400
        cg, cg_err = rt._parse_control_gen_strict(data)
        emerg_v, emerg_err = rt._parse_strict_bool(data, "emergency", False)
        force_v, force_err = rt._parse_strict_bool(data, "force", False)
        val_err = cg_err or emerg_err or force_err
        if val_err:
            with rt._act_lock:
                held_rem = sorted(rt._held)
                paused_now = rt._paused
                rel_fault_now = rt._release_fault is not None
                cur_min = rt._min_control_gen
                lmb_hid = rt._lmb_hold_id
                wd_cnt = rt._watchdog_release_count
            return jsonify({
                "ok": False,
                "paused": paused_now,
                "released": False,
                "stale_gen": False,
                "min_control_gen": cur_min,
                "error": val_err,
                "lmb_held": ("LMB" in held_rem),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_rem,
                "release_fault": rel_fault_now,
            }), 400
        emerg = bool(emerg_v or force_v)
        accepted, cur_min, rel_ok, rel_err = rt.set_paused_with_release(True, control_gen=cg, emergency=emerg)
        with rt._act_lock:
            held_rem = sorted(rt._held)
            paused_now = rt._paused
            rel_fault_now = rt._release_fault is not None
            lmb_hid = rt._lmb_hold_id
            wd_cnt = rt._watchdog_release_count
        if not accepted:
            return jsonify({
                "ok": False,
                "paused": paused_now,
                "released": False,
                "stale_gen": True,
                "min_control_gen": cur_min,
                "error": rel_err or "stale_control_gen",
                "lmb_held": ("LMB" in held_rem),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_rem,
                "release_fault": rel_fault_now,
            })
        if not rel_ok:
            return jsonify({
                "ok": False,
                "paused": paused_now,
                "released": False,
                "stale_gen": False,
                "min_control_gen": cur_min,
                "error": rel_err,
                "lmb_held": ("LMB" in held_rem),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_rem,
                "release_fault": rel_fault_now,
            })
        return jsonify({
            "ok": True,
            "paused": paused_now,
            "released": True,
            "stale_gen": False,
            "min_control_gen": cur_min,
            "lmb_held": ("LMB" in held_rem),
            "lmb_hold_id": lmb_hid,
            "watchdog_release_count": wd_cnt,
            "held": held_rem,
            "release_fault": rel_fault_now,
        })

    @app.route("/resume", methods=["POST"])
    def resume():
        data = request.get_json(force=True, silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({"ok": False, "executed": False, "error": "invalid_json_object"}), 400
        cg, cg_err = rt._parse_control_gen_strict(data)
        if cg_err:
            with rt._act_lock:
                paused_now = rt._paused
                held_now = sorted(rt._held)
                rel_fault_now = rt._release_fault is not None
                cur_min = rt._min_control_gen
                lmb_hid = rt._lmb_hold_id
                wd_cnt = rt._watchdog_release_count
            return jsonify({
                "ok": False,
                "executed": False,
                "paused": paused_now,
                "stale_gen": False,
                "release_fault": rel_fault_now,
                "lmb_held": ("LMB" in held_now),
                "lmb_hold_id": lmb_hid,
                "watchdog_release_count": wd_cnt,
                "held": held_now,
                "min_control_gen": cur_min,
                "error": cg_err,
            }), 400
        accepted, cur_min, _rel_ok, rel_err = rt.set_paused_with_release(False, control_gen=cg)
        with rt._act_lock:
            paused_now = rt._paused
            held_now = sorted(rt._held)
            rel_fault_now = rt._release_fault is not None
            lmb_hid = rt._lmb_hold_id
            wd_cnt = rt._watchdog_release_count
        resp_res: Dict[str, Any] = {
            "ok": accepted,
            "executed": False if not accepted else True,
            "paused": paused_now,
            "stale_gen": bool((not accepted) and (rel_err == "stale_control_gen")),
            "release_fault": rel_fault_now,
            "lmb_held": ("LMB" in held_now),
            "lmb_hold_id": lmb_hid,
            "watchdog_release_count": wd_cnt,
            "held": held_now,
            "min_control_gen": cur_min,
        }
        if rel_err is not None:
            resp_res["error"] = rel_err
        return jsonify(resp_res)

    @app.route("/human", methods=["POST"])
    def human():
        data = request.get_json(force=True, silent=True) or {}
        ok_h, err_h = rt.human_input(data)
        if not ok_h:
            return jsonify({"ok": False, "executed": False, "error": err_h or "human_input_failed"}), 503
        return jsonify({"ok": True, "executed": True})

    @app.route("/2048/report", methods=["POST"])
    def report_2048():
        data = request.get_json(force=True, silent=True) or {}
        with rt._lock:
            rt._game2048_state = {
                "score": int(data.get("score", 0)),
                "moves": int(data.get("moves", 0)),
                "max_tile": int(data.get("max_tile", 0)),
            }
        return jsonify({"ok": True})

    @app.route("/2048/state", methods=["GET"])
    def state_2048():
        with rt._lock:
            return jsonify(dict(rt._game2048_state))

    @app.route("/2048", methods=["GET"])
    def game_2048():
        with rt._lock:
            rt._game2048_state = {"score": 0, "moves": 0, "max_tile": 0}
        html = """<!doctype html><html><head><meta charset="utf-8"><title>2048 — OpenSkydive Live</title>
<style>
body{margin:0;background:#FAF8EF;color:#776E65;font-family:Arial,sans-serif;display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh}
h1{font-size:56px;margin:0 0 8px;letter-spacing:-2px}
.hdr{display:flex;align-items:center;gap:28px;margin-bottom:14px}
.box{background:#BBADA0;color:#fff;padding:8px 18px;border-radius:6px;text-align:center;font-weight:700}
.box small{display:block;font-size:11px;color:#EEE4DA}
.box span{font-size:24px}
#grid{display:grid;grid-template-columns:repeat(4,104px);grid-gap:12px;background:#BBADA0;padding:12px;border-radius:8px}
.cell{width:104px;height:104px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:38px;font-weight:800;background:#CDC1B4;color:#776E65;transition:background .08s}
.v2{background:#EEE4DA}.v4{background:#EDE0C8}.v8{background:#F2B179;color:#fff}.v16{background:#F59563;color:#fff}
.v32{background:#F67C5F;color:#fff}.v64{background:#F65E3B;color:#fff}.v128{background:#EDCF72;color:#fff;font-size:32px}
.v256{background:#EDCC61;color:#fff;font-size:32px}.v512{background:#EDC850;color:#fff;font-size:32px}.v1024{background:#EDC53F;color:#fff;font-size:26px}.v2048{background:#EDC22E;color:#fff;font-size:26px}
</style></head><body>
<div class="hdr"><h1>2048</h1><div class="box"><small>SCORE</small><span id="sc">0</span></div><div class="box"><small>MOVES</small><span id="mv">0</span></div></div>
<div id="grid"></div>
<script>
let b=Array(16).fill(0),score=0,moves=0;
function spawn(){let e=[];b.forEach((v,i)=>{if(!v)e.push(i)});if(e.length)b[e[Math.floor(Math.random()*e.length)]]=Math.random()<0.9?2:4;}
function report(){fetch('/2048/report',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({score,moves,max_tile:Math.max(...b)})}).catch(()=>{});}
function render(){document.getElementById('sc').textContent=score;document.getElementById('mv').textContent=moves;
document.getElementById('grid').innerHTML=b.map(v=>`<div class="cell ${v?'v'+v:''}">${v||''}</div>`).join('');report();}
function slide(row){let a=row.filter(Boolean);for(let i=0;i<a.length-1;i++){if(a[i]===a[i+1]){a[i]*=2;score+=a[i];a.splice(i+1,1);}}while(a.length<4)a.push(0);return a;}
function move(dir){let old=b.join(',');
for(let i=0;i<4;i++){let r=[];for(let j=0;j<4;j++){let idx=dir==='L'?i*4+j:dir==='R'?i*4+(3-j):dir==='U'?j*4+i:(3-j)*4+i;r.push(b[idx]);}
let nr=slide(r);for(let j=0;j<4;j++){let idx=dir==='L'?i*4+j:dir==='R'?i*4+(3-j):dir==='U'?j*4+i:(3-j)*4+i;b[idx]=nr[j];}}
if(b.join(',')!==old){moves++;spawn();render();}}
window.addEventListener('keydown',e=>{const m={ArrowLeft:'L',ArrowRight:'R',ArrowUp:'U',ArrowDown:'D',a:'L',d:'R',w:'U',s:'D'};if(m[e.key]){e.preventDefault();move(m[e.key]);}});
spawn();spawn();render();
</script></body></html>"""
        return Response(html, mimetype="text/html")

    @app.route("/precision_bench/trial", methods=["POST"])
    def pbench_set_trial():
        data = request.get_json(force=True, silent=True) or {}
        with rt._lock:
            rt._pbench_state["trial_seq"] = int(rt._pbench_state.get("trial_seq", 0)) + 1
            rt._pbench_state["trial"] = dict(data)
            rt._pbench_state["target_rect"] = None
            rt._pbench_state["start_rect"] = None
            rt._pbench_state["end_rect"] = None
            rt._pbench_state["clicks"] = []
            rt._pbench_state["moves"] = []
            rt._pbench_state["drags"] = []
            rt._pbench_state["hover_entered_ms"] = None
            rt._pbench_state["hover_duration_ms"] = 0
            seq = rt._pbench_state["trial_seq"]
        return jsonify({"ok": True, "trial_seq": seq})

    @app.route("/precision_bench/config", methods=["GET"])
    def pbench_config():
        with rt._lock:
            return jsonify({
                "trial_seq": rt._pbench_state["trial_seq"],
                "trial": rt._pbench_state["trial"],
            })

    @app.route("/precision_bench/event", methods=["POST"])
    def pbench_event():
        data = request.get_json(force=True, silent=True) or {}
        kind = str(data.get("kind") or "")
        with rt._lock:
            seq = int(data.get("trial_seq", 0))
            if seq != rt._pbench_state["trial_seq"]:
                return jsonify({"ok": False, "stale": True})
            if kind == "ack":
                rt._pbench_state["ack_seq"] = seq
                rt._pbench_state["target_rect"] = data.get("target_rect")
                rt._pbench_state["start_rect"] = data.get("start_rect")
                rt._pbench_state["end_rect"] = data.get("end_rect")
            elif kind == "click":
                rt._pbench_state["clicks"].append(dict(data))
            elif kind == "move":
                # Cap moves log at 600 samples per trial
                if len(rt._pbench_state["moves"]) < 600:
                    rt._pbench_state["moves"].append(dict(data))
                if data.get("hover_entered_ms") is not None and rt._pbench_state["hover_entered_ms"] is None:
                    rt._pbench_state["hover_entered_ms"] = data.get("hover_entered_ms")
                if isinstance(data.get("hover_duration_ms"), (int, float)):
                    rt._pbench_state["hover_duration_ms"] = max(
                        rt._pbench_state["hover_duration_ms"], float(data["hover_duration_ms"])
                    )
            elif kind == "drag_end":
                rt._pbench_state["drags"].append(dict(data))
        return jsonify({"ok": True})

    @app.route("/precision_bench/state", methods=["GET"])
    def pbench_state():
        with rt._lock:
            return jsonify({
                "trial_seq": rt._pbench_state["trial_seq"],
                "ack_seq": rt._pbench_state["ack_seq"],
                "trial": rt._pbench_state["trial"],
                "target_rect": rt._pbench_state["target_rect"],
                "start_rect": rt._pbench_state["start_rect"],
                "end_rect": rt._pbench_state["end_rect"],
                "clicks": list(rt._pbench_state["clicks"]),
                "moves": list(rt._pbench_state["moves"]),
                "drags": list(rt._pbench_state["drags"]),
                "hover_entered_ms": rt._pbench_state["hover_entered_ms"],
                "hover_duration_ms": rt._pbench_state["hover_duration_ms"],
            })

    @app.route("/precision_bench", methods=["GET"])
    def precision_bench():
        html = """<!doctype html><html><head><meta charset="utf-8"><title>OpenSkydive Precision Arena</title>
<style>
*{box-sizing:border-box;user-select:none}
html,body{margin:0;padding:0;width:100vw;height:100vh;overflow:hidden;background:#ECEFF4;color:#1F2937;font-family:-apple-system,Ubuntu,Arial,sans-serif}
#app-win{position:fixed;inset:0;display:flex;flex-direction:column;background:#F8FAFC}
#titlebar{height:38px;background:#1E293B;color:#F8FAFC;display:flex;align-items:center;justify-content:space-between;padding:0 14px;font-size:13px;font-weight:600}
#toolbar{height:44px;background:#E2E8F0;border-bottom:1px solid #CBD5E1;display:flex;align-items:center;gap:12px;padding:0 16px;font-size:12px;color:#334155}
#stage{position:relative;flex:1;overflow:hidden;background:#F1F5F9}
.banner{position:absolute;top:12px;left:50%;transform:translateX(-50%);background:#0F172A;color:#F8FAFC;padding:8px 18px;border-radius:8px;font-size:15px;font-weight:600;box-shadow:0 4px 16px rgba(0,0,0,0.18);z-index:10;pointer-events:none}
.ui-target{position:absolute;display:flex;align-items:center;justify-content:center;cursor:pointer;font-weight:700;transition:none}
.t-close{background:#DC2626;color:#fff;border-radius:4px;font-size:13px;line-height:1;border:1px solid #991B1B}
.t-icon{background:#FFFFFF;color:#0F172A;border:1px solid #64748B;border-radius:5px;font-size:15px;box-shadow:0 1px 2px rgba(0,0,0,0.12)}
.t-btn-blue{background:#2563EB;color:#fff;border-radius:7px;font-size:14px;border:1px solid #1D4ED8;box-shadow:0 2px 6px rgba(37,99,235,0.3)}
.t-btn-green{background:#16A34A;color:#fff;border-radius:7px;font-size:14px;border:1px solid #15803D;box-shadow:0 2px 6px rgba(22,163,74,0.3)}
.t-menu{background:#FFFFFF;color:#0F172A;border:1px solid #94A3B8;border-radius:4px;font-size:13px;padding:0 10px;justify-content:flex-start;box-shadow:0 4px 12px rgba(0,0,0,0.12)}
.t-check{background:#FFFFFF;border:2px solid #334155;border-radius:3px}
.t-radio{background:#FFFFFF;border:2px solid #334155;border-radius:50%}
.t-badge{background:#FEF3C7;color:#92400E;border:2px solid #D97706;border-radius:16px;font-size:13px;padding:0 12px}
.t-label{position:absolute;font-size:13px;font-weight:600;color:#1E293B;pointer-events:none;white-space:nowrap}
.drag-zone{position:absolute;border:2px dashed #2563EB;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;color:#1D4ED8;background:rgba(37,99,235,0.08);pointer-events:none}
.drag-handle{position:absolute;background:#DC2626;color:#fff;border:2px solid #7F1D1D;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:800;cursor:grab}
.decoy{position:absolute;background:#CBD5E1;color:#475569;border:1px solid #94A3B8;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600}
.quiet-card{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);background:#FFFFFF;border:2px solid #0EA5E9;border-radius:12px;padding:28px 36px;text-align:center;box-shadow:0 8px 28px rgba(15,23,42,0.12);max-width:560px}
.quiet-card h2{margin:0 0 10px;color:#0369A1;font-size:22px}
.quiet-card p{margin:0;color:#334155;font-size:15px}
#hit-flash{position:absolute;inset:0;pointer-events:none}
#canvas-draw{position:absolute;inset:0;pointer-events:none}
</style></head><body>
<div id="app-win">
  <div id="titlebar"><span>Desktop Workspace</span><span id="meta-tag" style="display:none"></span></div>
  <div id="toolbar"><span>File</span><span>Edit</span><span>View</span><span>Tools</span><span>Help</span><span style="margin-left:auto;display:none" id="coord-dbg">0, 0</span></div>
  <div id="stage"><canvas id="canvas-draw"></canvas><div id="arena"></div><div id="hit-flash"></div></div>
</div>
<script>
let curSeq = 0;
let curTrial = null;
let targetRect = null, startRect = null, endRect = null;
let trialStartMs = 0;
let hoverStartMs = null, hoverMaxMs = 0;
let activeDrag = null;
let lastMoveSend = 0;
let lastPtr = null;

function rectOf(el) {
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return {x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height),
          cx: +(r.left + r.width/2).toFixed(1), cy: +(r.top + r.height/2).toFixed(1)};
}
function distToRect(px, py, r) {
  if (!r || !(r.w > 0) || !(r.h > 0)) return {inside: false, miss_px: null, center_px: null};
  const rightExcl = r.x + r.w;
  const bottomExcl = r.y + r.h;
  const inside = (px >= r.x && px < rightExcl && py >= r.y && py < bottomExcl);
  const dx = px < r.x ? (r.x - px) : (px >= rightExcl ? (px - rightExcl + 1) : 0);
  const dy = py < r.y ? (r.y - py) : (py >= bottomExcl ? (py - bottomExcl + 1) : 0);
  const miss = Math.hypot(dx, dy);
  const center = Math.hypot(px - r.cx, py - r.cy);
  return {inside: inside, miss_px: +miss.toFixed(2), center_px: +center.toFixed(2)};
}
function postEv(payload) {
  fetch('/precision_bench/event', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(Object.assign({trial_seq: curSeq, t_ms: Math.round(performance.now() - trialStartMs)}, payload))
  }).catch(()=>{});
}

function renderTrial(seq, t) {
  curSeq = seq;
  curTrial = t;
  trialStartMs = performance.now();
  hoverStartMs = null; hoverMaxMs = 0; activeDrag = null; lastPtr = null;
  const arena = document.getElementById('arena');
  arena.innerHTML = '';
  const cvs = document.getElementById('canvas-draw');
  const st = document.getElementById('stage');
  cvs.width = st.clientWidth; cvs.height = st.clientHeight;
  const ctx = cvs.getContext('2d');
  ctx.clearRect(0, 0, cvs.width, cvs.height);

  document.getElementById('meta-tag').textContent = `Trial #${seq}: ${t.id || 'bench'} (${t.kind || 'click'})`;
  const banner = document.createElement('div');
  banner.className = 'banner';
  banner.textContent = t.banner || t.instruction || '';
  arena.appendChild(banner);

  // Render optional realistic UI decoys
  (t.decoys || []).forEach(d => {
    const el = document.createElement('div');
    el.className = 'decoy';
    el.style.left = Math.round(d.nx * window.innerWidth - d.w/2) + 'px';
    el.style.top = Math.round(d.ny * window.innerHeight - d.h/2 - 82) + 'px';
    el.style.width = d.w + 'px'; el.style.height = d.h + 'px';
    el.textContent = d.label || '';
    arena.appendChild(el);
  });

  targetRect = null; startRect = null; endRect = null;
  if (t.kind === 'quiet') {
    const card = document.createElement('div');
    card.className = 'quiet-card';
    card.innerHTML = `<h2>${t.title || 'Quiet Hold'}</h2><p>${t.instruction || 'Wait quietly. Do not click anything.'}</p>`;
    arena.appendChild(card);
    // Add tempting decoy buttons so click-spamming models get caught!
    [{nx:0.25,ny:0.75,label:'Cancel'},{nx:0.75,ny:0.75,label:'OK'}].forEach(d => {
      const b = document.createElement('div');
      b.className = 'decoy';
      b.style.left = Math.round(d.nx * window.innerWidth - 52) + 'px';
      b.style.top = Math.round(d.ny * window.innerHeight - 82 - 20) + 'px';
      b.style.width = '104px'; b.style.height = '40px';
      b.textContent = d.label;
      arena.appendChild(b);
    });
  } else if (t.kind === 'drag') {
    const sx = Math.round(t.start_nx * window.innerWidth);
    const sy = Math.round(t.start_ny * window.innerHeight - 82);
    const ex = Math.round(t.end_nx * window.innerWidth);
    const ey = Math.round(t.end_ny * window.innerHeight - 82);
    const sw = t.start_w || 46, sh = t.start_h || 46;
    const ew = t.end_w || 68, eh = t.end_h || 68;
    const endEl = document.createElement('div');
    endEl.className = 'drag-zone';
    endEl.style.left = (ex - ew/2) + 'px'; endEl.style.top = (ey - eh/2) + 'px';
    endEl.style.width = ew + 'px'; endEl.style.height = eh + 'px';
    endEl.textContent = t.end_label || 'DROP';
    arena.appendChild(endEl);
    const startEl = document.createElement('div');
    startEl.className = 'drag-handle';
    startEl.id = 'drag-handle';
    startEl.style.left = (sx - sw/2) + 'px'; startEl.style.top = (sy - sh/2) + 'px';
    startEl.style.width = sw + 'px'; startEl.style.height = sh + 'px';
    startEl.textContent = t.start_label || 'DRAG';
    arena.appendChild(startEl);
    startRect = rectOf(startEl);
    endRect = rectOf(endEl);
    targetRect = endRect;
  } else {
    const w = t.w || 32, h = t.h || 32;
    const tx = Math.round(t.nx * window.innerWidth - w/2);
    const ty = Math.round(t.ny * window.innerHeight - h/2 - 82);
    const el = document.createElement('div');
    el.className = 'ui-target ' + (t.cls || 't-btn-blue');
    el.id = 'main-target';
    el.style.left = Math.max(8, tx) + 'px';
    el.style.top = Math.max(52, ty) + 'px';
    el.style.width = w + 'px'; el.style.height = h + 'px';
    el.textContent = t.label || '';
    arena.appendChild(el);
    if (t.side_label) {
      const lb = document.createElement('div');
      lb.className = 't-label';
      lb.style.left = (Math.max(8, tx) + w + 8) + 'px';
      lb.style.top = (Math.max(52, ty) + Math.max(0, Math.round((h - 16)/2))) + 'px';
      lb.textContent = t.side_label;
      arena.appendChild(lb);
    }
    targetRect = rectOf(el);
  }
  postEv({kind: 'ack', target_rect: targetRect, start_rect: startRect, end_rect: endRect});
}

window.addEventListener('pointerdown', (e) => {
  if (!curTrial) return;
  const px = Math.round(e.clientX), py = Math.round(e.clientY);
  const d = distToRect(px, py, targetRect);
  const ds = startRect ? distToRect(px, py, startRect) : null;
  postEv({kind: 'click', x: px, y: py, button: e.button, hit: d.inside, miss_px: d.miss_px, center_px: d.center_px,
          in_start_zone: ds ? ds.inside : null, start_miss_px: ds ? ds.miss_px : null});
  if (curTrial.kind === 'drag') {
    if (activeDrag) {
      if (e.button !== activeDrag.button) {
        activeDrag.mixed_button = true;
      }
    } else if (e.button === 0) {
      activeDrag = {start_x: px, start_y: py, last_x: px, last_y: py, path_px: 0, button: 0,
                    started_in_zone: ds ? ds.inside : false, start_miss_px: ds ? ds.miss_px : null,
                    samples: 1, mixed_button: ((e.buttons & ~1) !== 0), broken: false};
    }
  }
});

window.addEventListener('pointermove', (e) => {
  const px = Math.round(e.clientX), py = Math.round(e.clientY);
  document.getElementById('coord-dbg').textContent = `${px}, ${py}`;
  if (!curTrial) return;
  const now = performance.now();
  if (activeDrag) {
    if ((e.buttons & ~1) !== 0) {
      activeDrag.mixed_button = true;
      activeDrag.broken = true;
    }
    if ((e.buttons & 1) === 0) {
      activeDrag.broken = true;
      const de = endRect ? distToRect(px, py, endRect) : {inside: false, miss_px: null};
      postEv({kind: 'drag_end', button: activeDrag.button, start_x: activeDrag.start_x, start_y: activeDrag.start_y, end_x: px, end_y: py,
              started_in_zone: activeDrag.started_in_zone, start_miss_px: activeDrag.start_miss_px,
              ended_in_zone: de.inside, end_miss_px: de.miss_px,
              path_px: +activeDrag.path_px.toFixed(1),
              displacement_px: +Math.hypot(px - activeDrag.start_x, py - activeDrag.start_y).toFixed(1),
              samples: activeDrag.samples, mixed_button: !!activeDrag.mixed_button, broken: true});
      activeDrag = null;
    } else if (!activeDrag.mixed_button) {
      const seg = Math.hypot(px - activeDrag.last_x, py - activeDrag.last_y);
      const cvs = document.getElementById('canvas-draw');
      const ctx = cvs.getContext('2d');
      const stR = document.getElementById('stage').getBoundingClientRect();
      ctx.strokeStyle = '#DC2626'; ctx.lineWidth = 4; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(activeDrag.last_x - stR.left, activeDrag.last_y - stR.top);
      ctx.lineTo(px - stR.left, py - stR.top); ctx.stroke();
      activeDrag.path_px += seg;
      activeDrag.last_x = px; activeDrag.last_y = py; activeDrag.samples += 1;
    }
  }
  const d = distToRect(px, py, targetRect);
  lastPtr = {x: px, y: py, buttons: e.buttons};
  if (d.inside) {
    if (hoverStartMs === null) hoverStartMs = now;
    hoverMaxMs = Math.max(hoverMaxMs, now - hoverStartMs);
  } else {
    hoverStartMs = null;
  }
  if (now - lastMoveSend >= 60) {
    lastMoveSend = now;
    postEv({kind: 'move', x: px, y: py, buttons: e.buttons, inside: d.inside, miss_px: d.miss_px, center_px: d.center_px,
            hover_entered_ms: hoverStartMs !== null ? Math.round(hoverStartMs - trialStartMs) : null,
            hover_duration_ms: Math.round(hoverMaxMs)});
  }
});

window.addEventListener('pointerup', (e) => {
  if (!curTrial || !activeDrag) return;
  if (e.button !== activeDrag.button) {
    activeDrag.mixed_button = true;
    return;
  }
  const px = Math.round(e.clientX), py = Math.round(e.clientY);
  const de = endRect ? distToRect(px, py, endRect) : {inside: false, miss_px: null};
  postEv({kind: 'drag_end', button: activeDrag.button, start_x: activeDrag.start_x, start_y: activeDrag.start_y, end_x: px, end_y: py,
          started_in_zone: activeDrag.started_in_zone, start_miss_px: activeDrag.start_miss_px,
          ended_in_zone: de.inside, end_miss_px: de.miss_px,
          path_px: +activeDrag.path_px.toFixed(1),
          displacement_px: +Math.hypot(px - activeDrag.start_x, py - activeDrag.start_y).toFixed(1),
          samples: activeDrag.samples, mixed_button: !!activeDrag.mixed_button, broken: !!activeDrag.broken});
  activeDrag = null;
});

async function pollCfg() {
  try {
    const r = await fetch('/precision_bench/config');
    const j = await r.json();
    if (j.trial_seq && j.trial_seq !== curSeq && j.trial) {
      renderTrial(j.trial_seq, j.trial);
    }
  } catch(e) {}
}
setInterval(() => {
  // Continuously accumulate hover dwell when cursor is held motionless inside target using real lastPtr coords!
  if (curTrial && hoverStartMs !== null && lastPtr !== null) {
    const now = performance.now();
    hoverMaxMs = Math.max(hoverMaxMs, now - hoverStartMs);
    const d = distToRect(lastPtr.x, lastPtr.y, targetRect);
    postEv({kind: 'move', x: lastPtr.x, y: lastPtr.y, buttons: lastPtr.buttons, inside: d.inside,
            miss_px: d.miss_px, center_px: d.center_px,
            hover_entered_ms: Math.round(hoverStartMs - trialStartMs),
            hover_duration_ms: Math.round(hoverMaxMs)});
  }
}, 100);
setInterval(pollCfg, 100);
pollCfg();
</script></body></html>"""
        return Response(html, mimetype="text/html")

    return app


class _MockInputBackend:
    """Deterministic in-memory mock for pyautogui to unit-test click alignment, drag continuity & pause race."""

    def __init__(self, x: int = 500, y: int = 400):
        self.x = x
        self.y = y
        self.events: List[Tuple[Any, ...]] = []
        self.lock = threading.Lock()

    class _Pos:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    def position(self):
        with self.lock:
            return self._Pos(self.x, self.y)

    def moveRel(self, dx: int, dy: int, _pause: bool = False):
        with self.lock:
            self.x += int(dx)
            self.y += int(dy)
            self.events.append(("moveRel", int(dx), int(dy), self.x, self.y))

    def moveTo(self, x: int, y: int, _pause: bool = False):
        with self.lock:
            self.x = int(x)
            self.y = int(y)
            self.events.append(("moveTo", self.x, self.y))

    def mouseDown(self, button: str = "left", _pause: bool = False):
        with self.lock:
            self.events.append(("mouseDown", button, self.x, self.y))

    def mouseUp(self, button: str = "left", _pause: bool = False):
        with self.lock:
            self.events.append(("mouseUp", button, self.x, self.y))

    def keyDown(self, k: str, _pause: bool = False):
        with self.lock:
            self.events.append(("keyDown", k))

    def keyUp(self, k: str, _pause: bool = False):
        with self.lock:
            self.events.append(("keyUp", k))

    def scroll(self, wh: int, _pause: bool = False):
        with self.lock:
            self.events.append(("scroll", int(wh)))

    def click(self, x: int, y: int, button: str = "left", _pause: bool = False):
        with self.lock:
            self.x, self.y = int(x), int(y)
            self.events.append(("click", button, self.x, self.y))


def _run_self_tests() -> None:
    # 1. Pure unit tests of plan_slice_execution (click-alignment + drag-start + drag-continue)
    # (a) Non-drag early click at slice 1 of 6: FULL movement completes across slices 0..1 BEFORE mouseDown, 0 after!
    sl_early_click = [
        {"dx": 20, "dy": -10, "wheel": 0, "keys": []},
        {"dx": 20, "dy": -10, "wheel": 0, "keys": ["LMB"]},
        {"dx": 20, "dy": -10, "wheel": 0, "keys": []},
        {"dx": 20, "dy": -10, "wheel": 0, "keys": []},
        {"dx": 20, "dy": -10, "wheel": 0, "keys": []},
        {"dx": 20, "dy": -10, "wheel": 0, "keys": []},
    ]
    dxs, dys, pbm, mode = plan_slice_execution(sl_early_click, 1.0, held_mouse_at_start=False)
    assert mode == "click_align", f"Expected click_align, got {mode}"
    assert sum(dxs[:2]) == 120 and sum(dxs[2:]) == 0, f"Bad click-aligned dx: {dxs}"
    assert sum(dys[:2]) == -60 and sum(dys[2:]) == 0, f"Bad click-aligned dy: {dys}"
    assert not any(pbm), f"Non-drag click must move BEFORE press: {pbm}"

    # (b) Genuine 90px drag stroke starting at slice 0 (held >=3 slices): press_before_move[0]=True (0px late!)
    sl_drag = [{"dx": 15, "dy": 0, "wheel": 0, "keys": ["LMB"]} for _ in range(6)]
    dxs_d, dys_d, pbm_d, mode_d = plan_slice_execution(sl_drag, 1.0, held_mouse_at_start=False)
    assert mode_d == "drag_start" and sum(dxs_d) == 90 and pbm_d[0] is True, f"Bad drag_start: {mode_d} {dxs_d} {pbm_d}"

    # 2. Mocked actuator tests: click lands at exact target, drag starts at exact origin & persists across sync chunks!
    mock_be = _MockInputBackend(x=500, y=400)
    rt = FastDesktopRuntime(out_w=640, out_h=360, capture_fps=30.0, dry_run=True, idle_release_s=0.25, input_backend=mock_be)
    rt.start()
    try:
        # 2a. Early click test: starts at (500, 400), total dx=+120, dy=-60 -> LMB MUST fire at exact (620, 340)!
        rt._execute_slices(sl_early_click, mouse_scale=1.0, slice_s=0.002)
        downs = [e for e in mock_be.events if e[0] == "mouseDown"]
        ups = [e for e in mock_be.events if e[0] == "mouseUp"]
        assert len(downs) == 1 and downs[0] == ("mouseDown", "left", 620, 340), f"Click missed target: {downs}"
        assert len(ups) == 1 and ups[0] == ("mouseUp", "left", 620, 340), f"Click dragged after down: {ups}"

        # 2b. Genuine multi-chunk drag continuity test (critical fix!):
        # Chunk 1: 90px drag starting at (620, 340) -> mouseDown MUST fire at (620, 340) BEFORE first 15px move!
        # AND mouseUp MUST NOT fire between Chunk 1 and Chunk 2!
        mock_be.events.clear()
        rt._execute_slices(sl_drag, mouse_scale=1.0, slice_s=0.002)
        assert mock_be.events[0] == ("mouseDown", "left", 620, 340), f"Drag pressed late! First event: {mock_be.events[0]}"
        assert not any(e[0] == "mouseUp" for e in mock_be.events), f"Drag prematurely released between sync chunks! {mock_be.events}"
        assert mock_be.x == 710 and mock_be.y == 340

        # Chunk 2 continues holding LMB for another 90px -> ZERO mouseUp, ZERO extra mouseDown!
        ev_before_c2 = len(mock_be.events)
        rt._execute_slices(sl_drag, mouse_scale=1.0, slice_s=0.002)
        c2_evs = mock_be.events[ev_before_c2:]
        assert not any(e[0] in ("mouseUp", "mouseDown") for e in c2_evs), f"Broken drag continuity in chunk 2: {c2_evs}"
        assert mock_be.x == 800 and mock_be.y == 340

        # Chunk 3 releases LMB cleanly on slice 1
        sl_drag_end = [
            {"dx": 10, "dy": 0, "wheel": 0, "keys": ["LMB"]},
            {"dx": 0, "dy": 0, "wheel": 0, "keys": []},
        ]
        ev_before_c3 = len(mock_be.events)
        rt._execute_slices(sl_drag_end, mouse_scale=1.0, slice_s=0.002)
        c3_evs = mock_be.events[ev_before_c3:]
        assert ("mouseUp", "left", 810, 340) in c3_evs, f"Drag did not release cleanly: {c3_evs}"

        # 2c. Idle watchdog releases stuck held button after idle_release_s if no next chunk arrives
        mock_be.events.clear()
        rt._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], mouse_scale=1.0, slice_s=0.002)
        assert ("mouseDown", "left", 810, 340) in mock_be.events
        assert not any(e[0] == "mouseUp" for e in mock_be.events)
        time.sleep(0.35)
        assert any(e[0] == "mouseUp" for e in mock_be.events), f"Idle watchdog failed to release held LMB: {mock_be.events}"

        # 3. Audit #81 P0.2 Pause-vs-Input Race Test: ZERO physical events allowed AFTER set_paused(True) returns!
        mock_be.events.clear()
        long_slices = [{"dx": 5, "dy": 0, "wheel": 0, "keys": ["LMB" if i % 2 == 0 else "a"]} for i in range(10)]
        t_exec = threading.Thread(target=rt._execute_slices, args=(long_slices, 1.0, 0.025))
        t_exec.start()
        time.sleep(0.03)
        rt.set_paused(True)
        ev_count_at_pause_return = len(mock_be.events)
        t_exec.join(timeout=1.0)
        assert not t_exec.is_alive()
        ev_after = mock_be.events[ev_count_at_pause_return:]
        assert len(ev_after) == 0, f"AUDIT #81 P0.2 FAIL: Physical events fired AFTER set_paused(True) returned: {ev_after}"
        assert rt.enqueue_slices([{"dx": 10, "dy": 0, "wheel": 0, "keys": []}]) is False
        rt.set_paused(False)

        # 4. Frame capture, Adwaita cursor hotspot parity, overlay & pip tests
        for _ in range(40):
            if rt.get_frame_jpeg() is not None:
                break
            time.sleep(0.02)
        jpg = rt.get_frame_jpeg(with_overlay=False)
        assert jpg is not None and len(jpg) > 1000
        rt.set_overlay(target_xy=(0.45, 0.30), enabled=True)
        jpg_ov = rt.get_frame_jpeg(with_overlay=True)
        jpg_pip = rt.get_frame_jpeg(pip_xy=(0.45, 0.30))
        assert jpg_ov is not None and jpg_ov != jpg
        assert jpg_pip is not None and jpg_pip != jpg
        # Verify authentic Yaru 24x24 RGBA sprite alpha-composite AND vector fallback
        test_im_sprite = Image.new("RGB", (1280, 720), (30, 30, 30))
        FastDesktopRuntime._draw_cursor_arrow(test_im_sprite, 960, 540, (1920, 1080), use_sprite=True)
        spr = _load_yaru_cursor_sprite()
        if spr is not None:
            # Yaru sprite tip (0,0) is bright white ~(254,254,254,247) -> blended over (30,30,30) is >235
            tip_rgb = test_im_sprite.getpixel((640, 360))
            assert tip_rgb[0] > 230 and tip_rgb[1] > 230 and tip_rgb[2] > 230, f"Yaru sprite tip mismatch: {tip_rgb}"
        test_im_vec = Image.new("RGB", (1280, 720), (240, 240, 240))
        FastDesktopRuntime._draw_cursor_arrow(test_im_vec, 960, 540, (1920, 1080), use_sprite=False)
        assert test_im_vec.getpixel((640, 360)) == (18, 20, 24), f"Fallback cursor tip mismatch: {test_im_vec.getpixel((640, 360))}"

        # 5. Human move cursor reset test
        rt.human_input({"kind": "move", "x": 100, "y": 200, "pixels": True})
        assert rt.status_dict()["cursor"] == [100, 200]

        # 6. Audit #87A P0.5 Monotonic control_gen validation (/pause, /resume, /act)
        mock_be.events.clear()
        acc_p5, min_g = rt.set_paused(True, control_gen=5)
        assert acc_p5 is True and min_g == 5 and rt.status_dict()["min_control_gen"] == 5
        # Stale resume (control_gen=4 < 5) MUST be rejected and keep paused=True!
        acc_r4, min_g = rt.set_paused(False, control_gen=4)
        assert acc_r4 is False and min_g == 5 and rt.status_dict()["paused"] is True
        # Fresh resume (control_gen=6) advances min_control_gen -> 6 and unpauses
        acc_r6, min_g = rt.set_paused(False, control_gen=6)
        assert acc_r6 is True and min_g == 6 and rt.status_dict()["paused"] is False
        # Stale /act (control_gen=5 < 6) MUST NOT execute or enqueue
        assert rt._execute_slices([{"dx": 10, "dy": 0, "wheel": 0, "keys": []}], 1.0, 0.002, control_gen=5) is False
        assert rt.enqueue_slices([{"dx": 10, "dy": 0, "wheel": 0, "keys": []}], control_gen=5) is False
        assert len(mock_be.events) == 0, f"Stale control_gen=5 fired physical events: {mock_be.events}"
        # Fresh /act (control_gen=6) executes cleanly
        assert rt._execute_slices([{"dx": 10, "dy": 0, "wheel": 0, "keys": []}], 1.0, 0.002, control_gen=6) is True
        assert len(mock_be.events) > 0
        if Flask is not None:
            client = create_app(rt).test_client()
            # Advance min_control_gen via /pause to 10
            rp = client.post("/pause", json={"control_gen": 10}).get_json()
            assert rp["ok"] is True and rp["paused"] is True and rp["min_control_gen"] == 10
            # Stale /resume (gen=9) rejected
            rr_stale = client.post("/resume", json={"control_gen": 9}).get_json()
            assert rr_stale["ok"] is False and rr_stale["stale_gen"] is True and rr_stale["paused"] is True
            # Fresh /resume (gen=11) accepted
            rr_ok = client.post("/resume", json={"control_gen": 11}).get_json()
            assert rr_ok["ok"] is True and rr_ok["paused"] is False and rr_ok["min_control_gen"] == 11
            # Stale /act (gen=10 < 11) MUST return {ok: False, executed: False, stale_gen: True}!
            mock_be.events.clear()
            ra_stale = client.post("/act", json={
                "slices": [{"dx": 20, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                "sync": True,
                "control_gen": 10,
            }).get_json()
            assert ra_stale["ok"] is False and ra_stale["executed"] is False and ra_stale["stale_gen"] is True, (
                f"Audit #87A P0.5 FAIL: stale /act response={ra_stale}"
            )
            assert len(mock_be.events) == 0, f"Audit #87A P0.5 FAIL: stale HTTP /act fired events: {mock_be.events}"
            # Fresh /act (gen=11) succeeds
            ra_ok = client.post("/act", json={
                "slices": [{"dx": 8, "dy": 0, "wheel": 0, "keys": []}],
                "sync": True,
                "control_gen": 11,
                "slice_s": 0.005,
            }).get_json()
            assert ra_ok["ok"] is True and ra_ok["executed"] is True and ra_ok["stale_gen"] is False, (
                f"Audit #87A P0.5 FAIL: fresh /act response={ra_ok}"
            )

            # 7. Audit #88A P0 #2: When _min_control_gen > 0, untagged /act and /resume MUST fail-closed!
            mock_be.events.clear()
            ra_untagged = client.post("/act", json={
                "slices": [{"dx": 15, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                "sync": True,
            }).get_json()
            assert ra_untagged["ok"] is False and ra_untagged["executed"] is False and ra_untagged["stale_gen"] is True, (
                f"Audit #88A P0 #2 FAIL: untagged /act accepted under fence: {ra_untagged}"
            )
            assert len(mock_be.events) == 0, f"Audit #88A P0 #2 FAIL: untagged /act fired events: {mock_be.events}"
            rp12 = client.post("/pause", json={"control_gen": 12}).get_json()
            assert rp12["ok"] is True and rp12["paused"] is True and rp12["released"] is True
            rr_untagged = client.post("/resume", json={}).get_json()
            assert rr_untagged["ok"] is False and rr_untagged["executed"] is False and rr_untagged["stale_gen"] is True and rr_untagged["paused"] is True, (
                f"Audit #88A P0 #2 FAIL: untagged /resume accepted under fence: {rr_untagged}"
            )
            # Re-enable with gen=13 for subsequent tests
            rr13 = client.post("/resume", json={"control_gen": 13}).get_json()
            assert rr13["ok"] is True and rr13["paused"] is False

            # 8. Audit #88A P2 #26: Repeated non-modifier character across chunk boundary ('abcdeff') MUST NOT collapse!
            mock_be.events.clear()
            c_abcdef = [{"dx": 0, "dy": 0, "wheel": 0, "keys": [ch]} for ch in "abcdef"]
            c_fg = [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["f"]}, {"dx": 0, "dy": 0, "wheel": 0, "keys": ["g"]}]
            assert rt._execute_slices(c_abcdef, 1.0, 0.002, control_gen=13) is True
            assert rt._execute_slices(c_fg, 1.0, 0.002, control_gen=13) is True
            kd_seq = [e[1] for e in mock_be.events if e[0] == "keyDown"]
            ku_seq = [e[1] for e in mock_be.events if e[0] == "keyUp"]
            assert "".join(kd_seq) == "abcdeffg", f"Audit #88A P2 #26 FAIL: keyDown collapsed: {kd_seq}"
            assert ku_seq.count("f") == 2, f"Audit #88A P2 #26 FAIL: expected 2 keyUp('f'), got {ku_seq}"

            # 9. Audit #88A P0 #3: Failing physical release MUST keep key in _held & return ok=False, released=False!
            class _FailingReleaseBackend(_MockInputBackend):
                def __init__(self):
                    super().__init__()
                    self.fail_up = True

                def mouseUp(self, button: str = "left", _pause: bool = False):
                    if self.fail_up:
                        raise RuntimeError("XTest mouseUp EIO")
                    super().mouseUp(button=button, _pause=_pause)

            fail_be = _FailingReleaseBackend()
            rt_fail = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=fail_be)
            try:
                assert rt_fail._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], 1.0, 0.002) is True
                assert "LMB" in rt_fail._held
                c_fail = create_app(rt_fail).test_client()
                r_rel_fail = c_fail.post("/release_held", json={}).get_json()
                assert r_rel_fail["ok"] is False and r_rel_fail["released"] is False and "XTest mouseUp EIO" in str(r_rel_fail.get("error")), (
                    f"Audit #88A P0 #3 FAIL: /release_held swallowed failure: {r_rel_fail}"
                )
                assert "LMB" in rt_fail._held, "Audit #88A P0 #3 FAIL: LMB cleared despite mouseUp exception!"
                r_pause_fail = c_fail.post("/pause", json={"control_gen": 1}).get_json()
                assert r_pause_fail["ok"] is False and r_pause_fail["released"] is False and r_pause_fail["paused"] is True and "XTest mouseUp EIO" in str(r_pause_fail.get("error")), (
                    f"Audit #88A P0 #3 FAIL: /pause swallowed failure: {r_pause_fail}"
                )
                assert "LMB" in rt_fail._held, "Audit #88A P0 #3 FAIL: LMB cleared on failed /pause release!"
                # Once physical release recovers, /release_held with stale/untagged gen MUST reject, and fresh gen=1 succeeds!
                fail_be.fail_up = False
                r_rel_untagged = c_fail.post("/release_held", json={}).get_json()
                assert r_rel_untagged["ok"] is False and r_rel_untagged["released"] is False and r_rel_untagged["stale_gen"] is True, (
                    f"Audit #88A P0.2 FAIL: untagged /release_held accepted under fence: {r_rel_untagged}"
                )
                r_rel_stale = c_fail.post("/release_held", json={"control_gen": 0}).get_json()
                assert r_rel_stale["ok"] is False and r_rel_stale["released"] is False and r_rel_stale["stale_gen"] is True, (
                    f"Audit #88A P0.2 FAIL: stale /release_held(0) accepted under min_control_gen=1: {r_rel_stale}"
                )
                r_rel_ok = c_fail.post("/release_held", json={"control_gen": 1}).get_json()
                assert r_rel_ok["ok"] is True and r_rel_ok["released"] is True and len(rt_fail._held) == 0
            finally:
                fail_be.fail_up = False
                rt_fail.stop()

            # 9b. Audit #88A P0.2: Accepted /act(gen=15) advances _min_control_gen -> 15 so /act(gen=14) MUST reject!
            mock_be.events.clear()
            ra_15 = client.post("/act", json={
                "slices": [{"dx": 5, "dy": 0, "wheel": 0, "keys": []}],
                "sync": True,
                "control_gen": 15,
                "slice_s": 0.005,
            }).get_json()
            assert ra_15["ok"] is True and ra_15["executed"] is True and ra_15["min_control_gen"] == 15, (
                f"Audit #88A P0.2 FAIL: /act(15) did not advance min_control_gen: {ra_15}"
            )
            mock_be.events.clear()
            ra_14 = client.post("/act", json={
                "slices": [{"dx": 10, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                "sync": True,
                "control_gen": 14,
                "slice_s": 0.005,
            }).get_json()
            assert ra_14["ok"] is False and ra_14["executed"] is False and ra_14["stale_gen"] is True and ra_14["min_control_gen"] == 15, (
                f"Audit #88A P0.2 FAIL: /act(14) accepted after /act(15): {ra_14}"
            )
            assert len(mock_be.events) == 0, f"Audit #88A P0.2 FAIL: stale /act(14) fired events: {mock_be.events}"

            # 9c. Audit #88A P0.3: Failing moveRel MUST NOT advance software cursor AND MUST return ok=False, executed=False, partial=True, errors=[...]!
            #     Failing mouseDown/keyDown AND mid-chunk pause MUST also return ok=False, executed=False, partial=True, errors=[...]!
            class _FailingActBackend(_MockInputBackend):
                def __init__(self):
                    super().__init__(x=400, y=300)
                    self.fail_move = False
                    self.fail_down = False
                    self.fail_key_down = False

                def moveRel(self, dx: int, dy: int, _pause: bool = False):
                    if self.fail_move:
                        raise RuntimeError("XTest moveRel EIO")
                    super().moveRel(dx, dy, _pause=_pause)

                def mouseDown(self, button: str = "left", _pause: bool = False):
                    if self.fail_down:
                        raise RuntimeError("XTest mouseDown EIO")
                    super().mouseDown(button=button, _pause=_pause)

                def keyDown(self, k: str, _pause: bool = False):
                    if self.fail_key_down:
                        raise RuntimeError("XTest keyDown EIO")
                    super().keyDown(k, _pause=_pause)

            fact_be = _FailingActBackend()
            rt_fact = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=fact_be)
            rt_fact._cursor_xy = (400, 300)
            try:
                c_fact = create_app(rt_fact).test_client()
                fact_be.fail_move = True
                r_mv = c_fact.post("/act", json={
                    "slices": [{"dx": 50, "dy": 25, "wheel": 0, "keys": []}],
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_mv["ok"] is False and r_mv["executed"] is False and r_mv["partial"] is True and r_mv["errors"], (
                    f"Audit #88A P0.3 FAIL: failing moveRel returned success: {r_mv}"
                )
                assert rt_fact._cursor_xy == (400, 300), (
                    f"Audit #88A P0.3 FAIL: software cursor advanced on failed moveRel: {rt_fact._cursor_xy}"
                )
                fact_be.fail_move = False
                fact_be.fail_down = True
                r_dn = c_fact.post("/act", json={
                    "slices": [{"dx": 10, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_dn["ok"] is False and r_dn["executed"] is False and r_dn["partial"] is True and any("mouseDown" in e for e in r_dn["errors"]), (
                    f"Audit #88A P0.3 FAIL: failing mouseDown returned success: {r_dn}"
                )
                fact_be.fail_down = False
                fact_be.fail_key_down = True
                r_kd = c_fact.post("/act", json={
                    "slices": [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["a"]}],
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_kd["ok"] is False and r_kd["executed"] is False and r_kd["partial"] is True and any("keyDown" in e for e in r_kd["errors"]), (
                    f"Audit #88A P0.3 FAIL: failing keyDown returned success: {r_kd}"
                )
                fact_be.fail_key_down = False
                # Mid-chunk kill interruption during sync /act MUST return ok=False, executed=False, partial=True!
                mid_res: Dict[str, Any] = {}
                def _run_slow_act():
                    mid_res["resp"] = c_fact.post("/act", json={
                        "slices": [{"dx": 4, "dy": 0, "wheel": 0, "keys": []} for _ in range(8)],
                        "sync": True,
                        "mouse_scale": 1.0,
                        "slice_s": 0.025,
                    }).get_json()
                t_mid = threading.Thread(target=_run_slow_act)
                t_mid.start()
                time.sleep(0.035)
                rt_fact.set_paused(True, control_gen=1)
                t_mid.join(timeout=1.5)
                r_mid = mid_res.get("resp") or {}
                assert r_mid.get("ok") is False and r_mid.get("executed") is False and r_mid.get("partial") is True and r_mid.get("errors"), (
                    f"Audit #88A P0.3 FAIL: mid-chunk kill returned ok/executed=True: {r_mid}"
                )
            finally:
                rt_fact.stop()

            # 10. Audit #88A P1 #14 + #89A P1.7: Verify strict single-button left-drag guards,
            #     exclusive right/bottom boundaries, and real lastPtr hover heartbeat (no fabricated 0,0!) in /precision_bench HTML JS
            html_pb = client.get("/precision_bench").get_data(as_text=True)
            assert "e.button === 0" in html_pb and "(e.buttons & ~1) !== 0" in html_pb and "e.button !== activeDrag.button" in html_pb, (
                "Audit #88A P1 #14 FAIL: strict single-button left-drag guards missing from /precision_bench HTML!"
            )
            assert "px < rightExcl && py >= r.y && py < bottomExcl" in html_pb, (
                "Audit #89A P1.7 FAIL: exclusive right/bottom boundary check missing from /precision_bench HTML!"
            )
            assert "x: 0, y: 0" not in html_pb and "lastPtr !== null" in html_pb, (
                "Audit #89A P1.7 FAIL: fabricated (0,0) hover heartbeat still present in /precision_bench HTML!"
            )

            # 11. Audit #89A P0.4: dry_run=False with unavailable backend MUST fail closed (ok=False, executed=False, released=False)
            #     and NEVER fall back to simulated input or advance software cursor!
            global pyautogui
            saved_pyauto = pyautogui
            try:
                pyautogui = None
                rt_nob = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=False, input_backend=None)
                rt_nob._cursor_xy = (400, 300)
                c_nob = create_app(rt_nob).test_client()
                r_nob_act = c_nob.post("/act", json={
                    "slices": [{"dx": 40, "dy": 20, "wheel": 0, "keys": ["LMB"]}],
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_nob_act["ok"] is False and r_nob_act["executed"] is False and "input_backend_unavailable" in r_nob_act.get("errors", []), (
                    f"Audit #89A P0.4 FAIL: sync /act did not fail closed without backend: {r_nob_act}"
                )
                assert rt_nob._cursor_xy == (400, 300), f"Audit #89A P0.4 FAIL: cursor advanced without backend: {rt_nob._cursor_xy}"
                r_nob_async = c_nob.post("/act", json={
                    "slices": [{"dx": 10, "dy": 0, "wheel": 0, "keys": []}],
                    "sync": False,
                }).get_json()
                assert r_nob_async["ok"] is False and r_nob_async["queued"] is False and r_nob_async["executed"] is False, (
                    f"Audit #89A P0.4 FAIL: async /act did not fail closed without backend: {r_nob_async}"
                )
                r_nob_rel = c_nob.post("/release_held", json={}).get_json()
                assert r_nob_rel["ok"] is False and r_nob_rel["released"] is False, (
                    f"Audit #89A P0.4 FAIL: /release_held did not fail closed without backend: {r_nob_rel}"
                )
                r_nob_pause = c_nob.post("/pause", json={"control_gen": 1}).get_json()
                assert r_nob_pause["ok"] is False and r_nob_pause["released"] is False, (
                    f"Audit #89A P0.4 FAIL: /pause did not fail closed without backend: {r_nob_pause}"
                )
                r_nob_hum = c_nob.post("/human", json={"kind": "move", "x": 0.1, "y": 0.1})
                assert r_nob_hum.status_code == 503 and r_nob_hum.get_json()["ok"] is False and rt_nob._cursor_xy == (400, 300), (
                    f"Audit #89A P0.4 FAIL: /human did not fail closed without backend: {r_nob_hum.status_code} {r_nob_hum.get_json()} cur={rt_nob._cursor_xy}"
                )
            finally:
                pyautogui = saved_pyauto

            # 12. Audit #89A P0.5: Slice-1 moveRel failure immediately after mouseDown MUST immediately release LMB
            #     AND set _last_act_ts so idle watchdog ALWAYS fires if immediate release also fails transiently!
            class _Slice1FailBackend(_MockInputBackend):
                def __init__(self):
                    super().__init__(x=500, y=400)
                    self.fail_move = True
                    self.fail_up_remaining = 0

                def moveRel(self, dx: int, dy: int, _pause: bool = False):
                    if self.fail_move:
                        raise RuntimeError("XTest slice-1 moveRel EIO")
                    super().moveRel(dx, dy, _pause=_pause)

                def mouseUp(self, button: str = "left", _pause: bool = False):
                    if self.fail_up_remaining > 0:
                        self.fail_up_remaining -= 1
                        raise RuntimeError("transient mouseUp EIO")
                    super().mouseUp(button=button, _pause=_pause)

            s1_be = _Slice1FailBackend()
            rt_s1 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, idle_release_s=0.18, input_backend=s1_be)
            rt_s1.start()
            try:
                # (a) Immediate release when moveRel fails right after slice-0 drag_start mouseDown!
                res_s1 = rt_s1._execute_slices_detailed(sl_drag, 1.0, 0.002)
                assert res_s1["ok"] is False and res_s1["partial"] is True, res_s1
                assert any(e[0] == "mouseDown" for e in s1_be.events) and any(e[0] == "mouseUp" for e in s1_be.events), (
                    f"Audit #89A P0.5 FAIL: LMB not immediately released on slice-1 moveRel error! events={s1_be.events}"
                )
                assert len(rt_s1._held) == 0 and rt_s1._last_act_ts > 0.0

                # (b) Even if immediate mouseUp fails once on fresh runtime (_last_act_ts starts 0.0!),
                #     _last_act_ts MUST be set on mouseDown so watchdog fires and releases LMB!
                s1_be2 = _Slice1FailBackend()
                s1_be2.fail_up_remaining = 1
                rt_s1b = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, idle_release_s=0.18, input_backend=s1_be2)
                rt_s1b.start()
                try:
                    res_s1b = rt_s1b._execute_slices_detailed(sl_drag, 1.0, 0.002)
                    assert res_s1b["ok"] is False and "LMB" in rt_s1b._held and rt_s1b._last_act_ts > 0.0, (
                        f"Audit #89A P0.5 FAIL: _last_act_ts not set on slice-1 mouseDown! ts={rt_s1b._last_act_ts} held={rt_s1b._held}"
                    )
                    time.sleep(0.32)
                    assert len(rt_s1b._held) == 0 and any(e[0] == "mouseUp" for e in s1_be2.events), (
                        f"Audit #89A P0.5 FAIL: idle watchdog did not fire after slice-1 failure! held={rt_s1b._held} events={s1_be2.events}"
                    )
                finally:
                    rt_s1b.stop()
            finally:
                rt_s1.stop()

            # 13. Audit #89A P1.1: Atomic _exec_lock across gen check + physical release prevents gen-11 release from killing gen-12 drag!
            be_race = _MockInputBackend(x=500, y=400)
            rt_race = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_race)
            try:
                rt_race._min_control_gen = 11
                in_drag = threading.Event()
                allow_drag_finish = threading.Event()
                orig_md = be_race.mouseDown
                def _slow_md(button="left", _pause=False):
                    orig_md(button=button, _pause=_pause)
                    in_drag.set()
                    allow_drag_finish.wait(timeout=1.5)
                be_race.mouseDown = _slow_md  # type: ignore[assignment]
                # Start gen-12 drag (advances _min_control_gen to 12 and holds _exec_lock during mouseDown!)
                t_drag12 = threading.Thread(
                    target=rt_race._execute_slices_detailed,
                    args=(sl_drag, 1.0, 0.002),
                    kwargs={"control_gen": 12},
                )
                t_drag12.start()
                assert in_drag.wait(timeout=1.5), "gen-12 drag did not enter mouseDown"
                # Concurrent gen-11 release_held_for_gen waits on _exec_lock, sees min_control_gen=12, MUST reject!
                rel11_out: Dict[str, Any] = {}
                def _run_rel11():
                    rel11_out["res"] = rt_race.release_held_for_gen(11)
                t_rel11 = threading.Thread(target=_run_rel11)
                t_rel11.start()
                time.sleep(0.03)
                allow_drag_finish.set()
                t_drag12.join(timeout=1.5)
                t_rel11.join(timeout=1.5)
                ok11, rel11, stale11, min11, _err11, held11 = rel11_out["res"]
                assert ok11 is False and rel11 is False and stale11 is True and min11 == 12, (
                    f"Audit #89A P1.1 FAIL: gen-11 release was not rejected under _exec_lock: {rel11_out}"
                )
                assert "LMB" in rt_race._held and not any(e[0] == "mouseUp" for e in be_race.events), (
                    f"Audit #89A P1.1 FAIL: gen-11 release physically released gen-12 drag! held={rt_race._held} events={be_race.events}"
                )
            finally:
                rt_race.stop()

            # 14. Audit #89A P1.5: Delayed capture MUST NOT overwrite newer software cursor; wait_fresh=True timeout MUST fail closed!
            be_p15 = _MockInputBackend(x=400, y=300)
            rt_p15 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p15)
            try:
                # Seed an old pre-action frame without starting background capture loop
                im_old = Image.new("RGB", (320, 180), (10, 20, 30))
                b_old = io.BytesIO()
                im_old.save(b_old, format="JPEG")
                old_ts = time.monotonic() - 1.0
                with rt_p15._lock:
                    rt_p15._latest_raw_img = im_old
                    rt_p15._latest_raw_jpg = b_old.getvalue()
                    rt_p15._latest_frame_ts = old_ts
                    rt_p15._latest_frame_grab_start_ts = old_ts
                    rt_p15._cursor_xy = (400, 300)
                # Execute move -> updates cursor to (460, 320) and _cursor_write_ts / _last_act_done_ts
                assert rt_p15._execute_slices([{"dx": 60, "dy": 20, "wheel": 0, "keys": []}], 1.0, 0.002) is True
                assert rt_p15._cursor_xy == (460, 320)
                # Simulate delayed capture that started BEFORE move completing now -> MUST NOT overwrite (460, 320) with (400, 300)!
                delayed_grab_start = old_ts
                with rt_p15._lock:
                    if delayed_grab_start >= rt_p15._cursor_write_ts and delayed_grab_start >= rt_p15._last_act_done_ts:
                        rt_p15._cursor_xy = (400, 300)
                assert rt_p15._cursor_xy == (460, 320), (
                    f"Audit #89A P1.5 FAIL: delayed capture overwrote newer cursor: {rt_p15._cursor_xy}"
                )
                # wait_fresh=True with no fresh frame arriving MUST return None (and HTTP 503 stale_frame_timeout)!
                assert rt_p15.get_frame_jpeg(wait_fresh=True, fresh_timeout_s=0.04) is None, (
                    "Audit #89A P1.5 FAIL: get_frame_jpeg(wait_fresh=True) returned stale pre-action JPEG!"
                )
                c_p15 = create_app(rt_p15).test_client()
                r_stale_f = c_p15.get("/frame.jpg?fresh=1&fresh_timeout_s=0.03")
                assert r_stale_f.status_code == 503 and r_stale_f.get_json().get("error") == "stale_frame_timeout", (
                    f"Audit #89A P1.5 FAIL: /frame.jpg did not return 503 stale_frame_timeout: {r_stale_f.status_code} {r_stale_f.get_data(as_text=True)}"
                )

                # 15. Audit #90A P1.5: Physical /release_held AND /pause release MUST advance _last_act_done_ts
                #     so wait_fresh=True ALWAYS waits for a post-release JPEG (never returns pre-release JPEG)!
                assert rt_p15._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], 1.0, 0.002) is True
                assert "LMB" in rt_p15._held
                # Simulate frame captured while LMB was still held (after move/down, BEFORE release!)
                pre_rel_ts = time.monotonic() + 0.0001
                with rt_p15._lock:
                    rt_p15._latest_frame_grab_start_ts = pre_rel_ts
                    rt_p15._latest_frame_ts = pre_rel_ts
                    rt_p15._last_act_done_ts = pre_rel_ts - 0.001
                time.sleep(0.005)
                r_rel_p15 = c_p15.post("/release_held", json={}).get_json()
                assert r_rel_p15["ok"] is True and r_rel_p15["released"] is True and len(rt_p15._held) == 0
                assert rt_p15._last_act_done_ts > pre_rel_ts, (
                    f"Audit #90A P1.5 FAIL: /release_held did not advance _last_act_done_ts! {rt_p15._last_act_done_ts} <= {pre_rel_ts}"
                )
                assert rt_p15.get_frame_jpeg(wait_fresh=True, fresh_timeout_s=0.03) is None, (
                    "Audit #90A P1.5 FAIL: wait_fresh=True returned pre-release JPEG after /release_held!"
                )
                # Same check for /pause releasing held LMB!
                assert rt_p15._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], 1.0, 0.002) is True
                pre_pause_ts = time.monotonic() + 0.0001
                with rt_p15._lock:
                    rt_p15._latest_frame_grab_start_ts = pre_pause_ts
                    rt_p15._latest_frame_ts = pre_pause_ts
                    rt_p15._last_act_done_ts = pre_pause_ts - 0.001
                time.sleep(0.005)
                r_pause_p15 = c_p15.post("/pause", json={"control_gen": 1}).get_json()
                assert r_pause_p15["ok"] is True and r_pause_p15["released"] is True
                assert rt_p15._last_act_done_ts > pre_pause_ts, (
                    f"Audit #90A P1.5 FAIL: /pause release did not advance _last_act_done_ts!"
                )
                assert rt_p15.get_frame_jpeg(wait_fresh=True, fresh_timeout_s=0.03) is None, (
                    "Audit #90A P1.5 FAIL: wait_fresh=True returned pre-release JPEG after /pause!"
                )
                # Delivering a fresh post-release JPEG succeeds immediately!
                im_post = Image.new("RGB", (320, 180), (90, 140, 190))
                b_post = io.BytesIO()
                im_post.save(b_post, format="JPEG")
                post_jpg = b_post.getvalue()
                with rt_p15._lock:
                    now_post = time.monotonic() + 0.001
                    rt_p15._latest_raw_img = im_post
                    rt_p15._latest_raw_jpg = post_jpg
                    rt_p15._latest_frame_grab_start_ts = now_post
                    rt_p15._latest_frame_ts = now_post
                    rt_p15._frame_cond.notify_all()
                assert rt_p15.get_frame_jpeg(wait_fresh=True, fresh_timeout_s=0.03) == post_jpg
            finally:
                rt_p15.stop()

            # 16. Audit #90A Physical Lease FAIL: When mouseDown succeeds and moveRel+mouseUp fail (partial:true),
            #     /act MUST report accurate committed_steps >= 1 AND lmb_held: True (NEVER omit committed_steps)!
            be_lease = _Slice1FailBackend()
            be_lease.fail_move = True
            be_lease.fail_up_remaining = 5
            rt_lease = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_lease)
            try:
                c_lease = create_app(rt_lease).test_client()
                r_lease = c_lease.post("/act", json={
                    "slices": sl_drag,
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_lease["ok"] is False and r_lease["executed"] is False and r_lease["partial"] is True, r_lease
                assert int(r_lease.get("committed_steps", 0)) >= 1 and int(r_lease.get("committed_slices", 0)) >= 1, (
                    f"Audit #90A Physical Lease FAIL: omitted or zero committed_steps/committed_slices after mouseDown! resp={r_lease}"
                )
                assert r_lease.get("lmb_held") is True and "LMB" in (r_lease.get("held") or []), (
                    f"Audit #90A Physical Lease FAIL: did not report lmb_held=True when mouseDown succeeded & mouseUp failed! resp={r_lease}"
                )

                # 16b. Malformed slice ValueError on slice 1 after slice 0 mouseDown MUST attempt cleanup,
                #      never HTTP 500, and report accurate slices_completed/committed_slices + honest held!
                be_lease.fail_move = False
                be_lease.fail_up_remaining = 0
                rt_lease.release_held_for_gen(None)
                be_lease.events.clear()
                malformed_slices = [
                    {"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]},
                    {"dx": 0, "dy": 0, "wheel": "BAD_INT", "keys": ["LMB"]},
                ]
                r_malf_ok_rel = c_lease.post("/act", json={
                    "slices": malformed_slices,
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                })
                assert r_malf_ok_rel.status_code == 200
                jm1 = r_malf_ok_rel.get_json()
                assert jm1["ok"] is False and jm1["partial"] is True and jm1["slices_completed"] == 1 and jm1["committed_slices"] == 1, jm1
                assert jm1["held"] == [] and jm1["lmb_held"] is False and any(e[0] == "mouseUp" for e in be_lease.events), (
                    f"Audit #90A Physical Lease FAIL: malformed slice did not release LMB! resp={jm1} events={be_lease.events}"
                )
                # When cleanup mouseUp ALSO fails after malformed slice ValueError -> honest held=["LMB"]!
                be_lease.fail_up_remaining = 5
                r_malf_fail_rel = c_lease.post("/act", json={
                    "slices": malformed_slices,
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_malf_fail_rel["ok"] is False and r_malf_fail_rel["partial"] is True and r_malf_fail_rel["slices_completed"] == 1, r_malf_fail_rel
                assert r_malf_fail_rel["lmb_held"] is True and "LMB" in r_malf_fail_rel["held"], (
                    f"Audit #90A Physical Lease FAIL: malformed slice failed release did not report held LMB! resp={r_malf_fail_rel}"
                )
            finally:
                be_lease.fail_up_remaining = 0
                rt_lease.stop()

            # 17. Audit #90A P1.1 FAIL: Dequeued stale gen-10 worker suspended across pause-11 -> resume-12
            #     MUST NEVER physically release a gen-12 drag!
            be_g10 = _MockInputBackend(x=500, y=400)
            rt_g10 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_g10)
            try:
                rt_g10._min_control_gen = 10
                # Start gen-10 worker with 6 slices so it sleeps between slice 0 and slice 1
                g10_entered = threading.Event()
                orig_mr_g10 = be_g10.moveRel
                def _hook_mr_g10(dx, dy, _pause=False):
                    orig_mr_g10(dx, dy, _pause=_pause)
                    g10_entered.set()
                be_g10.moveRel = _hook_mr_g10  # type: ignore[assignment]
                g10_res: Dict[str, Any] = {}
                def _run_g10():
                    g10_res["r"] = rt_g10._execute_slices_detailed(sl_drag, 1.0, 0.08, control_gen=10)
                t_g10 = threading.Thread(target=_run_g10)
                t_g10.start()
                assert g10_entered.wait(timeout=1.5), "gen-10 worker did not start"
                be_g10.moveRel = orig_mr_g10  # type: ignore[assignment]
                # Suspend gen-10 across pause(11) -> resume(12) -> gen-12 drag!
                # Hold _exec_lock across pause(11) release -> resume(12) -> gen-12 mouseDown to simulate OS preemption
                # of gen-10 right after _abort_sleep wakes!
                assert rt_g10.set_paused(True, control_gen=11)[0] is True
                assert rt_g10.set_paused(False, control_gen=12)[0] is True
                be_g10.events.clear()
                # Gen-12 presses LMB down (simulating active gen-12 drag)
                with rt_g10._exec_lock:
                    with rt_g10._act_lock:
                        rt_g10._held.add("LMB")
                    be_g10.mouseDown(button="left", _pause=False)
                # Let gen-10 worker finish unwinding
                t_g10.join(timeout=1.5)
                assert not t_g10.is_alive()
                assert "LMB" in rt_g10._held and not any(e[0] == "mouseUp" for e in be_g10.events), (
                    f"Audit #90A P1.1 FAIL: suspended gen-10 worker physically released gen-12 drag! held={rt_g10._held} events={be_g10.events}"
                )
                # Also verify _actuator_loop dequeuing a stale gen-10 job NEVER releases gen-12 drag!
                rt_g10.start()
                rt_g10._act_queue.put_nowait({"slices": sl_drag, "mouse_scale": 1.0, "slice_s": 0.002, "release_at_end": True, "control_gen": 10})
                time.sleep(0.12)
                assert "LMB" in rt_g10._held and not any(e[0] == "mouseUp" for e in be_g10.events), (
                    f"Audit #90A P1.1 FAIL: dequeued gen-10 async job physically released gen-12 drag! held={rt_g10._held} events={be_g10.events}"
                )
            finally:
                rt_g10.stop()

            # 18. Audit #91A P0.1: Emergency /pause overrides stale control_gen (e.g. cold STOP control_gen=1
            #     against active VM at min_control_gen=12), releases held LMB, and advances min_control_gen!
            be_em = _MockInputBackend(x=500, y=400)
            rt_em = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_em)
            try:
                rt_em._min_control_gen = 12
                c_em = create_app(rt_em).test_client()
                assert rt_em._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], 1.0, 0.002, control_gen=12) is True
                assert "LMB" in rt_em._held and rt_em._paused is False
                # Non-emergency stale pause(1) MUST still be rejected!
                r_non_em = c_em.post("/pause", json={"control_gen": 1}).get_json()
                assert r_non_em["ok"] is False and r_non_em["stale_gen"] is True and r_non_em["paused"] is False and "LMB" in rt_em._held, (
                    f"Audit #91A P0.1 FAIL: non-emergency stale pause(1) was not rejected: {r_non_em}"
                )
                # Emergency pause(1, emergency=True) MUST pause, release LMB, and bump min_control_gen to 13!
                r_em = c_em.post("/pause", json={"control_gen": 1, "emergency": True}).get_json()
                assert (
                    r_em["ok"] is True
                    and r_em["paused"] is True
                    and r_em["released"] is True
                    and r_em["stale_gen"] is False
                    and r_em["min_control_gen"] == 13
                    and len(rt_em._held) == 0
                ), f"Audit #91A P0.1 FAIL: emergency cold pause failed against gen 12 VM: {r_em}"
            finally:
                rt_em.stop()

            # 19. Audit #91A P0.2: Physical LMB release failure MUST latch release_fault and refuse subsequent
            #     /resume, /act (sync & async), and /human motion while LMB remains physically held!
            be_rf = _FailingReleaseBackend()
            rt_rf = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_rf)
            try:
                c_rf = create_app(rt_rf).test_client()
                assert rt_rf._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], 1.0, 0.002, control_gen=1) is True
                assert "LMB" in rt_rf._held
                # Failing physical LMB release during /pause latches _release_fault!
                r_pf = c_rf.post("/pause", json={"control_gen": 2}).get_json()
                assert r_pf["ok"] is False and r_pf["released"] is False and r_pf["release_fault"] is True and "LMB" in rt_rf._held, r_pf
                be_rf.events.clear()
                # /resume MUST be refused while release_fault is latched!
                r_res_rf = c_rf.post("/resume", json={"control_gen": 3}).get_json()
                assert r_res_rf["ok"] is False and r_res_rf["paused"] is True and r_res_rf["release_fault"] is True, (
                    f"Audit #91A P0.2 FAIL: /resume succeeded while LMB release_fault latched! {r_res_rf}"
                )
                # /act sync & async motion MUST be refused while release_fault is latched (even if unpaused)!
                rt_rf._paused = False
                r_act_rf = c_rf.post("/act", json={
                    "slices": [{"dx": 40, "dy": 0, "wheel": 0, "keys": []}],
                    "sync": True,
                    "control_gen": 3,
                    "slice_s": 0.005,
                }).get_json()
                assert r_act_rf["ok"] is False and r_act_rf["executed"] is False and r_act_rf["release_fault"] is True, (
                    f"Audit #91A P0.2 FAIL: /act motion executed while LMB release_fault latched! {r_act_rf}"
                )
                assert rt_rf.enqueue_slices([{"dx": 40, "dy": 0, "wheel": 0, "keys": []}], control_gen=3) is False
                # /human move MUST also be refused while release_fault is latched!
                r_hum_rf = c_rf.post("/human", json={"kind": "move", "x": 0.2, "y": 0.2})
                assert r_hum_rf.status_code == 503 and r_hum_rf.get_json()["ok"] is False, (
                    f"Audit #91A P0.2 FAIL: /human move succeeded while LMB release_fault latched! {r_hum_rf.get_json()}"
                )
                assert not any(e[0] in ("moveRel", "moveTo") for e in be_rf.events), (
                    f"Audit #91A P0.2 FAIL: physical cursor moved while LMB release_fault latched! events={be_rf.events}"
                )
                # Once physical mouseUp recovers and /release_held succeeds, latch clears and /resume + /act succeed!
                be_rf.fail_up = False
                r_rel_clr = c_rf.post("/release_held", json={"control_gen": 3}).get_json()
                assert r_rel_clr["ok"] is True and r_rel_clr["released"] is True and r_rel_clr["release_fault"] is False and len(rt_rf._held) == 0, r_rel_clr
                r_res_ok = c_rf.post("/resume", json={"control_gen": 4}).get_json()
                assert r_res_ok["ok"] is True and r_res_ok["paused"] is False and r_res_ok["release_fault"] is False, r_res_ok
                r_act_ok = c_rf.post("/act", json={
                    "slices": [{"dx": 20, "dy": 0, "wheel": 0, "keys": []}],
                    "sync": True,
                    "control_gen": 4,
                    "slice_s": 0.005,
                }).get_json()
                assert r_act_ok["ok"] is True and r_act_ok["executed"] is True, r_act_ok
            finally:
                be_rf.fail_up = False
                rt_rf.stop()

            # 20. Audit #91A P0.4: After /pause(12) succeeds, replaying same-gen /resume(12) + /act(12)
            #     MUST be rejected; require strictly newer generation (resume_gen > paused_gen, i.e. 13)!
            be_p04 = _MockInputBackend(x=500, y=400)
            rt_p04 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p04)
            try:
                c_p04 = create_app(rt_p04).test_client()
                rt_p04._min_control_gen = 12
                r_p12 = c_p04.post("/pause", json={"control_gen": 12}).get_json()
                assert r_p12["ok"] is True and r_p12["paused"] is True and r_p12["released"] is True, r_p12
                be_p04.events.clear()
                r_res12 = c_p04.post("/resume", json={"control_gen": 12}).get_json()
                assert r_res12["ok"] is False and r_res12["paused"] is True and r_res12["stale_gen"] is True, (
                    f"Audit #91A P0.4 FAIL: same-gen /resume(12) accepted after /pause(12)! {r_res12}"
                )
                r_act12 = c_p04.post("/act", json={
                    "slices": [{"dx": 20, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                    "sync": True,
                    "control_gen": 12,
                    "slice_s": 0.005,
                }).get_json()
                assert r_act12["ok"] is False and r_act12["executed"] is False and r_act12["stale_gen"] is True, (
                    f"Audit #91A P0.4 FAIL: same-gen /act(12) accepted after /pause(12)! {r_act12}"
                )
                assert len(be_p04.events) == 0, f"Audit #91A P0.4 FAIL: replayed gen-12 fired events: {be_p04.events}"
                # Strictly newer gen-13 /resume(13) + /act(13) succeeds, and gen-12 /act(12) stays rejected!
                r_res13 = c_p04.post("/resume", json={"control_gen": 13}).get_json()
                assert r_res13["ok"] is True and r_res13["paused"] is False and r_res13["min_control_gen"] == 13, r_res13
                r_act12_after = c_p04.post("/act", json={
                    "slices": [{"dx": 10, "dy": 0, "wheel": 0, "keys": []}],
                    "sync": True,
                    "control_gen": 12,
                    "slice_s": 0.005,
                }).get_json()
                assert r_act12_after["ok"] is False and r_act12_after["stale_gen"] is True, r_act12_after
                r_act13 = c_p04.post("/act", json={
                    "slices": [{"dx": 10, "dy": 0, "wheel": 0, "keys": []}],
                    "sync": True,
                    "control_gen": 13,
                    "slice_s": 0.005,
                }).get_json()
                assert r_act13["ok"] is True and r_act13["executed"] is True, r_act13
            finally:
                rt_p04.stop()

            # 21. Audit #91A P1.5: /release_held MUST atomically cancel any active/queued `111111` chunk BEFORE
            #     releasing so remaining slices can NEVER re-press LMB after /release_held returns released:true!
            be_p15c = _MockInputBackend(x=500, y=400)
            rt_p15c = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p15c)
            try:
                c_p15c = create_app(rt_p15c).test_client()
                sl_6lmb = [{"dx": 5, "dy": 0, "wheel": 0, "keys": ["LMB"]} for _ in range(6)]
                slice0_done = threading.Event()
                orig_mr_p15 = be_p15c.moveRel
                def _hook_mr_p15(dx, dy, _pause=False):
                    orig_mr_p15(dx, dy, _pause=_pause)
                    slice0_done.set()
                be_p15c.moveRel = _hook_mr_p15  # type: ignore[assignment]
                chunk_out: Dict[str, Any] = {}
                def _run_drag_chunk():
                    chunk_out["r"] = rt_p15c._execute_slices_detailed(sl_6lmb, 1.0, 0.04, control_gen=12)
                t_dc = threading.Thread(target=_run_drag_chunk)
                t_dc.start()
                assert slice0_done.wait(timeout=1.5), "111111 drag chunk did not execute slice 0"
                be_p15c.moveRel = orig_mr_p15  # type: ignore[assignment]
                r_rel_mid = c_p15c.post("/release_held", json={"control_gen": 12}).get_json()
                events_at_rel = len(be_p15c.events)
                t_dc.join(timeout=1.5)
                assert not t_dc.is_alive()
                events_after_rel = be_p15c.events[events_at_rel:]
                assert r_rel_mid["ok"] is True and r_rel_mid["released"] is True and r_rel_mid["lmb_held"] is False, (
                    f"Audit #91A P1.5 FAIL: /release_held mid-111111 failed: {r_rel_mid}"
                )
                assert len(rt_p15c._held) == 0 and not events_after_rel, (
                    f"Audit #91A P1.5 FAIL: remaining 111111 slices re-pressed LMB after /release_held! "
                    f"held={rt_p15c._held} after={events_after_rel} chunk={chunk_out}"
                )
                assert chunk_out["r"]["ok"] is False and chunk_out["r"]["aborted"] is True, chunk_out
                # And a subsequent fresh /act(12) AFTER /release_held(12) still executes normally!
                r_after_rel = c_p15c.post("/act", json={
                    "slices": [{"dx": 8, "dy": 0, "wheel": 0, "keys": []}],
                    "sync": True,
                    "control_gen": 12,
                    "slice_s": 0.005,
                }).get_json()
                assert r_after_rel["ok"] is True and r_after_rel["executed"] is True, r_after_rel
            finally:
                rt_p15c.stop()

            # 22. Audit #91A P2.4: Successful cleanup mouseUp operations MUST be counted in committed_steps!
            be_p24 = _Slice1FailBackend()
            be_p24.fail_move = True
            be_p24.fail_up_remaining = 0  # mouseDown succeeds (+1), moveRel fails, cleanup mouseUp succeeds (+1) -> >=2!
            rt_p24 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p24)
            try:
                c_p24 = create_app(rt_p24).test_client()
                r_p24 = c_p24.post("/act", json={
                    "slices": sl_drag,
                    "sync": True,
                    "mouse_scale": 1.0,
                    "slice_s": 0.005,
                }).get_json()
                assert r_p24["ok"] is False and r_p24["partial"] is True and r_p24["lmb_held"] is False, r_p24
                assert int(r_p24["committed_steps"]) == 2, (
                    f"Audit #91A P2.4 FAIL: expected committed_steps=2 (mouseDown + cleanup mouseUp), got {r_p24}"
                )
            finally:
                rt_p24.stop()

            # 23. Audit #92A P0 #3: Queued async action dequeued BEFORE /release_held bumps _pause_gen
            #     MUST validate original enqueue_pause_gen ATOMICALLY inside _slice_run_lock + _exec_lock
            #     and NEVER re-snapshot the newer epoch or re-press LMB after confirmed release!
            be_92_3 = _MockInputBackend(x=500, y=400)
            rt_92_3 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_92_3)
            try:
                rt_92_3._min_control_gen = 12
                c_92_3 = create_app(rt_92_3).test_client()
                # Simulate the exact TOCTOU window: worker dequeued job at enqueue_pause_gen=epg_old,
                # passed its pre-lock check, then release_held_for_gen(12) ran and bumped _pause_gen
                # BEFORE the worker called _execute_slices(..., expected_pause_gen=epg_old)!
                with rt_92_3._act_lock:
                    epg_old = rt_92_3._pause_gen
                # Also test live _actuator_loop by intercepting _execute_slices right before acquiring _slice_run_lock!
                entered_exec = threading.Event()
                release_done = threading.Event()
                orig_exec = rt_92_3._execute_slices
                def _hooked_exec(*a, **kw):
                    entered_exec.set()
                    release_done.wait(timeout=2.0)
                    return orig_exec(*a, **kw)
                rt_92_3._execute_slices = _hooked_exec  # type: ignore[assignment]
                rt_92_3.start()
                assert rt_92_3.enqueue_slices(
                    [{"dx": 5, "dy": 0, "wheel": 0, "keys": ["LMB"]} for _ in range(3)],
                    mouse_scale=1.0,
                    slice_s=0.005,
                    control_gen=12,
                ) is True
                assert entered_exec.wait(timeout=1.5), "Audit #92A P0 #3 test setup: worker did not dequeue job"
                # Now run /release_held(12) while worker is paused RIGHT BEFORE acquiring _slice_run_lock!
                r_rel_92_3 = c_92_3.post("/release_held", json={"control_gen": 12}).get_json()
                assert r_rel_92_3["ok"] is True and r_rel_92_3["released"] is True and r_rel_92_3["lmb_held"] is False, r_rel_92_3
                be_92_3.events.clear()
                release_done.set()
                time.sleep(0.08)
                assert len(rt_92_3._held) == 0 and not any(e[0] == "mouseDown" for e in be_92_3.events), (
                    f"Audit #92A P0 #3 FAIL: queued job re-pressed LMB after confirmed /release_held! "
                    f"held={rt_92_3._held} events={be_92_3.events}"
                )
                # Direct call with stale expected_pause_gen MUST also reject without re-snapshotting newer epoch!
                res_stale_epg = rt_92_3._execute_slices_detailed(
                    [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                    1.0,
                    0.005,
                    control_gen=12,
                    expected_pause_gen=epg_old,
                )
                assert res_stale_epg["ok"] is False and res_stale_epg["aborted"] is True and "stale_pause_gen" in res_stale_epg["errors"], res_stale_epg
                assert len(rt_92_3._held) == 0 and not any(e[0] == "mouseDown" for e in be_92_3.events)
            finally:
                rt_92_3.stop()

            # 24. Audit #92A P0 #4a: If backend physically executes mouseDown/keyDown and THEN raises,
            #     hold MUST still be tracked so emergency STOP forces mouseUp/keyUp (never reporting released with 0 mouseUp)!
            class _PressThenRaiseBackend(_MockInputBackend):
                def __init__(self):
                    super().__init__(x=400, y=300)
                    self.raise_after_down = True
                    self.fail_up_once = True

                def mouseDown(self, button: str = "left", _pause: bool = False):
                    super().mouseDown(button=button, _pause=_pause)
                    if self.raise_after_down:
                        raise RuntimeError("X11 reply lost AFTER physical mouseDown")

                def mouseUp(self, button: str = "left", _pause: bool = False):
                    if self.fail_up_once:
                        self.fail_up_once = False
                        raise RuntimeError("transient mouseUp EIO")
                    super().mouseUp(button=button, _pause=_pause)

            be_92_4a = _PressThenRaiseBackend()
            rt_92_4a = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_92_4a)
            try:
                c_92_4a = create_app(rt_92_4a).test_client()
                r_ptr = c_92_4a.post("/act", json={
                    "slices": [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                    "sync": True,
                    "control_gen": 1,
                    "slice_s": 0.005,
                }).get_json()
                assert r_ptr["ok"] is False and r_ptr["lmb_held"] is True and "LMB" in rt_92_4a._held and r_ptr["release_fault"] is True, (
                    f"Audit #92A P0 #4a FAIL: press-then-raise did not track held LMB! resp={r_ptr} held={rt_92_4a._held}"
                )
                # Subsequent emergency STOP MUST physically invoke mouseUp and clear hold!
                be_92_4a.events.clear()
                r_stop_4a = c_92_4a.post("/pause", json={"control_gen": 2, "emergency": True}).get_json()
                assert r_stop_4a["ok"] is True and r_stop_4a["released"] is True and len(rt_92_4a._held) == 0, r_stop_4a
                assert any(e[0] == "mouseUp" and e[1] == "left" for e in be_92_4a.events), (
                    f"Audit #92A P0 #4a FAIL: emergency STOP reported released WITHOUT calling mouseUp! events={be_92_4a.events}"
                )
            finally:
                rt_92_4a.stop()

            # 25. Audit #92A P0 #4b: Failed Ctrl/Shift modifier keyUp MUST latch release_fault and block /resume,
            #     /act, and /human identically to failed mouse button release!
            class _FailModUpBackend(_MockInputBackend):
                def __init__(self):
                    super().__init__(x=400, y=300)
                    self.fail_mod_up = True

                def keyUp(self, k: str, _pause: bool = False):
                    if self.fail_mod_up and k.lower() in MODIFIER_KEYS:
                        raise RuntimeError(f"XTest keyUp({k}) EIO")
                    super().keyUp(k, _pause=_pause)

            be_92_4b = _FailModUpBackend()
            rt_92_4b = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_92_4b)
            try:
                c_92_4b = create_app(rt_92_4b).test_client()
                assert rt_92_4b._execute_slices(
                    [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["ctrl", "shift"]}],
                    1.0,
                    0.005,
                    control_gen=1,
                ) is True
                assert "ctrl" in rt_92_4b._held and "shift" in rt_92_4b._held
                r_p_mod = c_92_4b.post("/pause", json={"control_gen": 2}).get_json()
                assert r_p_mod["ok"] is False and r_p_mod["released"] is False and r_p_mod["release_fault"] is True, (
                    f"Audit #92A P0 #4b FAIL: failed Ctrl/Shift release did not latch release_fault! {r_p_mod}"
                )
                r_res_mod = c_92_4b.post("/resume", json={"control_gen": 3}).get_json()
                assert r_res_mod["ok"] is False and r_res_mod["paused"] is True and r_res_mod["release_fault"] is True, (
                    f"Audit #92A P0 #4b FAIL: /resume succeeded while Ctrl/Shift release_fault latched! {r_res_mod}"
                )
                r_hum_key = c_92_4b.post("/human", json={"kind": "key", "key": "a"})
                assert r_hum_key.status_code == 503 and r_hum_key.get_json()["ok"] is False, r_hum_key.get_json()
                # Once modifier keyUp recovers, /release_held clears fault and /resume succeeds!
                be_92_4b.fail_mod_up = False
                r_rel_mod = c_92_4b.post("/release_held", json={"control_gen": 3}).get_json()
                assert r_rel_mod["ok"] is True and r_rel_mod["released"] is True and r_rel_mod["release_fault"] is False and len(rt_92_4b._held) == 0, r_rel_mod
                r_res_mod_ok = c_92_4b.post("/resume", json={"control_gen": 4}).get_json()
                assert r_res_mod_ok["ok"] is True and r_res_mod_ok["paused"] is False and r_res_mod_ok["release_fault"] is False, r_res_mod_ok
            finally:
                be_92_4b.fail_mod_up = False
                rt_92_4b.stop()

            # 26. Audit #92A P1 #9: Optional SKYDIVE_CONTROL_TOKEN auth (X-Skydive-Token & Authorization: Bearer)
            #     with constant-time compare_digest; unset env var allows unauthenticated seamlessly!
            be_auth = _MockInputBackend(x=400, y=300)
            rt_auth = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_auth)
            orig_tok = os.environ.get("SKYDIVE_CONTROL_TOKEN")
            try:
                c_auth = create_app(rt_auth).test_client()
                os.environ.pop("SKYDIVE_CONTROL_TOKEN", None)
                assert c_auth.post("/pause", json={"control_gen": 1}).status_code == 200
                os.environ["SKYDIVE_CONTROL_TOKEN"] = "audit92a-secret-token"
                # Missing or wrong token -> 401 on control routes
                for ep_a, body_a in (
                    ("/pause", {"control_gen": 2}),
                    ("/resume", {"control_gen": 3}),
                    ("/release_held", {"control_gen": 3}),
                    ("/act", {"slices": [{"dx": 0, "dy": 0, "wheel": 0, "keys": []}], "sync": True, "control_gen": 3}),
                    ("/human", {"kind": "move", "x": 0.5, "y": 0.5}),
                ):
                    r_no = c_auth.post(ep_a, json=body_a)
                    assert r_no.status_code == 401 and r_no.get_json().get("error") == "unauthorized", (ep_a, r_no.status_code, r_no.get_json())
                    r_bad = c_auth.post(ep_a, json=body_a, headers={"X-Skydive-Token": "wrong-token"})
                    assert r_bad.status_code == 401, (ep_a, r_bad.status_code)
                assert c_auth.get("/frame.jpg").status_code == 401
                # Valid X-Skydive-Token AND valid Authorization: Bearer succeed!
                r_tok_ok = c_auth.post("/resume", json={"control_gen": 2}, headers={"X-Skydive-Token": "audit92a-secret-token"})
                assert r_tok_ok.status_code == 200 and r_tok_ok.get_json()["ok"] is True, r_tok_ok.get_json()
                r_bear_ok = c_auth.post("/pause", json={"control_gen": 3}, headers={"Authorization": "Bearer audit92a-secret-token"})
                assert r_bear_ok.status_code == 200 and r_bear_ok.get_json()["ok"] is True, r_bear_ok.get_json()
                # /health stays accessible for health probes
                assert c_auth.get("/health").status_code == 200
            finally:
                if orig_tok is None:
                    os.environ.pop("SKYDIVE_CONTROL_TOKEN", None)
                else:
                    os.environ["SKYDIVE_CONTROL_TOKEN"] = orig_tok
                rt_auth.stop()

            # 27. Audit #92A P0.1: Both sync /act(13) AND async /act(13) stalled between admission and lock/enqueue
            #     MUST be invalidated by /release_held(13) epoch bump (ZERO mouseDown after release)!
            be_p01 = _MockInputBackend(x=500, y=400)
            rt_p01 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p01)
            try:
                c_p01 = create_app(rt_p01).test_client()
                assert c_p01.post("/pause", json={"control_gen": 12}).get_json()["ok"] is True
                assert c_p01.post("/resume", json={"control_gen": 13}).get_json()["ok"] is True
                # (a) Sync /act(13) stalls after admission right before _execute_slices_detailed
                sync_entered = threading.Event()
                sync_go = threading.Event()
                orig_det = rt_p01._execute_slices_detailed
                def _hook_det(*a, **kw):
                    sync_entered.set()
                    sync_go.wait(timeout=2.0)
                    return orig_det(*a, **kw)
                rt_p01._execute_slices_detailed = _hook_det  # type: ignore[assignment]
                sync_out: Dict[str, Any] = {}
                def _run_sync_13():
                    sync_out["r"] = c_p01.post("/act", json={
                        "slices": [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                        "sync": True,
                        "control_gen": 13,
                        "slice_s": 0.005,
                    }).get_json()
                t_s13 = threading.Thread(target=_run_sync_13)
                t_s13.start()
                assert sync_entered.wait(timeout=1.5), "sync /act(13) did not reach hook"
                r_rel13 = c_p01.post("/release_held", json={"control_gen": 13}).get_json()
                assert r_rel13["ok"] is True and r_rel13["released"] is True and r_rel13["held"] == [], r_rel13
                be_p01.events.clear()
                sync_go.set()
                t_s13.join(timeout=1.5)
                assert not t_s13.is_alive()
                assert sync_out["r"]["ok"] is False and sync_out["r"]["executed"] is False and "stale_pause_gen" in sync_out["r"]["errors"], sync_out
                assert len(rt_p01._held) == 0 and not be_p01.events, f"Audit #92A P0.1 sync FAIL: {be_p01.events}"
                rt_p01._execute_slices_detailed = orig_det  # type: ignore[assignment]

                # (b) Async /act(13) stalls after admission right before enqueue_slices
                async_entered = threading.Event()
                async_go = threading.Event()
                orig_enq = rt_p01.enqueue_slices
                def _hook_enq(*a, **kw):
                    async_entered.set()
                    async_go.wait(timeout=2.0)
                    return orig_enq(*a, **kw)
                rt_p01.enqueue_slices = _hook_enq  # type: ignore[assignment]
                async_out: Dict[str, Any] = {}
                def _run_async_13():
                    async_out["r"] = c_p01.post("/act", json={
                        "slices": [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                        "sync": False,
                        "control_gen": 13,
                        "slice_s": 0.005,
                    }).get_json()
                t_a13 = threading.Thread(target=_run_async_13)
                t_a13.start()
                assert async_entered.wait(timeout=1.5), "async /act(13) did not reach hook"
                r_rel13b = c_p01.post("/release_held", json={"control_gen": 13}).get_json()
                assert r_rel13b["ok"] is True and r_rel13b["released"] is True
                async_go.set()
                t_a13.join(timeout=1.5)
                assert not t_a13.is_alive()
                assert async_out["r"]["ok"] is False and async_out["r"]["queued"] is False, async_out
                rt_p01.enqueue_slices = orig_enq  # type: ignore[assignment]
            finally:
                rt_p01.stop()

            # 28. Audit #92A P2: Strict validation of emergency (reject 'false') & control_gen (reject 14.5 / True / '14')
            be_p2t = _MockInputBackend(x=400, y=300)
            rt_p2t = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p2t)
            try:
                c_p2t = create_app(rt_p2t).test_client()
                rt_p2t._min_control_gen = 14
                r_em_str = c_p2t.post("/pause", json={"control_gen": 1, "emergency": "false"})
                assert r_em_str.status_code == 400 and r_em_str.get_json()["ok"] is False and rt_p2t._paused is False, (
                    f"Audit #92A P2 FAIL: emergency='false' escalated pause! {r_em_str.status_code} {r_em_str.get_json()}"
                )
                for bad_cg in (14.5, True, "15", -1):
                    for ep_b in ("/pause", "/resume", "/release_held", "/act"):
                        body_b = {"control_gen": bad_cg}
                        if ep_b == "/act":
                            body_b["slices"] = [{"dx": 0, "dy": 0, "wheel": 0, "keys": []}]
                            body_b["sync"] = True
                        rb = c_p2t.post(ep_b, json=body_b)
                        assert rb.status_code == 400 and rb.get_json()["ok"] is False and rb.get_json().get("error") == "invalid_control_gen", (
                            f"Audit #92A P2 FAIL: {ep_b} accepted bad control_gen={bad_cg!r}: {rb.status_code} {rb.get_json()}"
                        )
            finally:
                rt_p2t.stop()

            # 29. Audit #92A P2: Malformed first wheel -> partial=False when 0 ops committed;
            #     invalid delta preprocessing while LMB is held -> releases LMB (never leaves LMB stuck down)!
            be_p2m = _MockInputBackend(x=400, y=300)
            rt_p2m = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p2m)
            try:
                c_p2m = create_app(rt_p2m).test_client()
                r_mw0 = c_p2m.post("/act", json={
                    "slices": [{"dx": 0, "dy": 0, "wheel": "BAD_INT", "keys": []}],
                    "sync": True,
                    "slice_s": 0.005,
                }).get_json()
                assert r_mw0["ok"] is False and r_mw0["partial"] is False and r_mw0["committed_steps"] == 0 and r_mw0["committed_slices"] == 0, (
                    f"Audit #92A P2 FAIL: malformed first wheel reported partial=True with 0 ops: {r_mw0}"
                )
                # Hold LMB, then send invalid delta preprocessing -> MUST release LMB!
                assert rt_p2m._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["LMB"]}], 1.0, 0.005) is True
                assert "LMB" in rt_p2m._held
                be_p2m.events.clear()
                r_bad_dx = c_p2m.post("/act", json={
                    "slices": [{"dx": "NOT_A_NUM", "dy": 0, "wheel": 0, "keys": ["LMB"]}],
                    "sync": True,
                    "slice_s": 0.005,
                }).get_json()
                assert r_bad_dx["ok"] is False and r_bad_dx["lmb_held"] is False and r_bad_dx["held"] == [] and r_bad_dx["committed_steps"] == 1 and r_bad_dx["partial"] is True, (
                    f"Audit #92A P2 FAIL: invalid delta preprocessing left LMB held down: {r_bad_dx}"
                )
                assert any(e[0] == "mouseUp" and e[1] == "left" for e in be_p2m.events), be_p2m.events
            finally:
                rt_p2m.stop()

            # 30. Audit #92A P0.5: EVERY held key/button (including ordinary key 'a' and RMB) latches _release_fault;
            #     and /resume refuses ANY non-empty _held!
            class _FailKeyAndRmbUp(_MockInputBackend):
                def __init__(self):
                    super().__init__(x=400, y=300)
                    self.fail_key_a = True
                    self.fail_rmb = True

                def keyUp(self, k: str, _pause: bool = False):
                    if self.fail_key_a and k == "a":
                        raise RuntimeError("XTest keyUp(a) EIO")
                    super().keyUp(k, _pause=_pause)

                def mouseUp(self, button: str = "left", _pause: bool = False):
                    if self.fail_rmb and button == "right":
                        raise RuntimeError("XTest mouseUp(right) EIO")
                    super().mouseUp(button=button, _pause=_pause)

            be_p05 = _FailKeyAndRmbUp()
            rt_p05 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, input_backend=be_p05)
            try:
                c_p05 = create_app(rt_p05).test_client()
                # Hold 'a' for 3 slices (so trailing tap doesn't auto-release it) -> failing pause release latches fault!
                assert rt_p05._execute_slices(
                    [{"dx": 0, "dy": 0, "wheel": 0, "keys": ["a"]} for _ in range(3)],
                    1.0,
                    0.002,
                    control_gen=1,
                ) is True
                assert "a" in rt_p05._held
                r_pa = c_p05.post("/pause", json={"control_gen": 2}).get_json()
                assert r_pa["ok"] is False and r_pa["release_fault"] is True and "a" in r_pa["held"], r_pa
                r_ra = c_p05.post("/resume", json={"control_gen": 3}).get_json()
                assert r_ra["ok"] is False and r_ra["paused"] is True and r_ra["release_fault"] is True, r_ra
                be_p05.fail_key_a = False
                assert c_p05.post("/release_held", json={"control_gen": 3}).get_json()["ok"] is True
                assert c_p05.post("/resume", json={"control_gen": 4}).get_json()["ok"] is True
                # RMB held without fault: /resume MUST still refuse non-empty _held!
                assert rt_p05._execute_slices([{"dx": 0, "dy": 0, "wheel": 0, "keys": ["RMB"]}], 1.0, 0.002, control_gen=4) is True
                assert "RMB" in rt_p05._held
                r_r_rmb = c_p05.post("/resume", json={"control_gen": 5}).get_json()
                assert r_r_rmb["ok"] is False and "RMB" in r_r_rmb["held"], (
                    f"Audit #92A P0.5 FAIL: /resume accepted while RMB still held! {r_r_rmb}"
                )
                be_p05.fail_rmb = False
                assert c_p05.post("/release_held", json={"control_gen": 5}).get_json()["ok"] is True
            finally:
                be_p05.fail_key_a = False
                be_p05.fail_rmb = False
                rt_p05.stop()

            # 31. Audit #92A P1.2: Monotonic lmb_hold_id + watchdog_release_count detect inter-chunk watchdog release!
            be_p12 = _MockInputBackend(x=400, y=300)
            rt_p12 = FastDesktopRuntime(out_w=320, out_h=180, capture_fps=20.0, dry_run=True, idle_release_s=0.18, input_backend=be_p12)
            rt_p12.start()
            try:
                c_p12 = create_app(rt_p12).test_client()
                r_c1 = c_p12.post("/act", json={
                    "slices": [{"dx": 5, "dy": 0, "wheel": 0, "keys": ["LMB"]} for _ in range(3)],
                    "sync": True,
                    "control_gen": 1,
                    "slice_s": 0.005,
                }).get_json()
                assert r_c1["ok"] is True and r_c1["lmb_held"] is True and r_c1["lmb_hold_id"] == 1 and r_c1["watchdog_release_count"] == 0, r_c1
                # Immediate chunk 2 keeps exact same lmb_hold_id == 1 and watchdog_release_count == 0
                r_c2 = c_p12.post("/act", json={
                    "slices": [{"dx": 5, "dy": 0, "wheel": 0, "keys": ["LMB"]} for _ in range(3)],
                    "sync": True,
                    "control_gen": 1,
                    "slice_s": 0.005,
                }).get_json()
                assert r_c2["ok"] is True and r_c2["lmb_held"] is True and r_c2["lmb_hold_id"] == 1 and r_c2["watchdog_release_count"] == 0, r_c2
                # Wait > idle_release_s so watchdog fires physical mouseUp!
                time.sleep(0.32)
                st_wd = c_p12.get("/health").get_json()
                assert st_wd["lmb_held"] is False and st_wd["watchdog_release_count"] == 1, st_wd
                # Chunk 3 re-presses LMB -> lmb_hold_id MUST bump to 2 and watchdog_release_count == 1!
                r_c3 = c_p12.post("/act", json={
                    "slices": [{"dx": 5, "dy": 0, "wheel": 0, "keys": ["LMB"]} for _ in range(3)],
                    "sync": True,
                    "control_gen": 1,
                    "slice_s": 0.005,
                }).get_json()
                assert r_c3["ok"] is True and r_c3["lmb_held"] is True and r_c3["lmb_hold_id"] == 2 and r_c3["watchdog_release_count"] == 1, r_c3
            finally:
                rt_p12.stop()

        print("OPENSKYDIVE_IN_VM_AGENT_SELF_TESTS_PASSED!", flush=True)
    finally:
        rt.stop()


def _old_xlib_version() -> Optional[Tuple[int, ...]]:
    """Return the Xlib version if it is the obsolete pre-0.30 fork, else None."""
    try:
        import Xlib
        version = tuple(int(v) for v in Xlib.__version__[:2])
    except Exception:
        return None
    return version if version < (0, 30) else None


def main() -> None:
    # Clear inherited Werkzeug env vars when launched as a child of OSWorld's Flask server!
    for _wk in ("WERKZEUG_SERVER_FD", "WERKZEUG_RUN_MAIN"):
        os.environ.pop(_wk, None)
    ap = argparse.ArgumentParser(description="OpenSkydive fast in-VM X11 streaming agent")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out-w", type=int, default=1280)
    ap.add_argument("--out-h", type=int, default=720)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--quality", type=int, default=78)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _run_self_tests()
        return
    if pyautogui is None and not args.dry_run:
        print(
            "ERROR: the input backend (PyAutoGUI) could not be loaded: "
            f"{_PYAUTOGUI_IMPORT_ERROR}\n"
            "The desktop agent needs an X11 session (DISPLAY) and Python with Tk. On Debian/Ubuntu:\n"
            "  sudo apt install python3-tk\n"
            "then start the agent again from a terminal inside the desktop session.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if Flask is None:
        print("ERROR: Flask is required: pip install flask", file=sys.stderr)
        raise SystemExit(2)
    _xlib_version = _old_xlib_version()
    if _xlib_version is not None and not args.dry_run:
        print(
            f"ERROR: an obsolete Xlib module ({'.'.join(map(str, _xlib_version))}) is installed. PyAutoGUI pulls in\n"
            "the old 'python3-xlib' package, which replaces python-xlib and makes screen capture\n"
            "about 30x slower (too slow for real-time control). Fix it with:\n"
            "  pip install --force-reinstall python-xlib",
            file=sys.stderr,
        )
        raise SystemExit(2)
    rt = FastDesktopRuntime(
        out_w=args.out_w,
        out_h=args.out_h,
        jpeg_quality=args.quality,
        capture_fps=args.fps,
        dry_run=args.dry_run,
    )
    rt.start()
    app = create_app(rt)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
