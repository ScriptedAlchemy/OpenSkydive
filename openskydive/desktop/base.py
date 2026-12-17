"""Desktop adapter interface and the platform-independent chunk executor."""

from __future__ import annotations

import io
import threading
import time
from typing import List, Optional, Set, Tuple

from PIL import Image, ImageDraw

from ..protocol import MODIFIER_KEYS, MOTOR_H, MOTOR_W, MOUSE_BUTTONS, ChunkPlan


class DesktopError(RuntimeError):
    """The desktop adapter could not capture the screen or inject input."""


class Desktop:
    """Minimal surface a platform adapter has to implement.

    Coordinates are in the platform's *input* units (X11 pixels, macOS points),
    with (0, 0) at the top-left of the main display.
    """

    name = "abstract"

    def screen_size(self) -> Tuple[int, int]:
        raise NotImplementedError

    def cursor_pos(self) -> Tuple[int, int]:
        raise NotImplementedError

    def grab(self) -> Image.Image:
        """Return the main display as an RGB image (any resolution, no cursor)."""
        raise NotImplementedError

    def move_to(self, x: int, y: int) -> None:
        raise NotImplementedError

    def button(self, name: str, down: bool) -> None:
        raise NotImplementedError

    def key(self, name: str, down: bool) -> None:
        raise NotImplementedError

    def scroll(self, clicks: int) -> None:
        """Positive scrolls up, negative scrolls down."""
        raise NotImplementedError

    def close(self) -> None:
        pass


# A plain arrow drawn with the tip exactly at the pointer position. Screen grabs
# do not contain the OS cursor, and the motor needs to see where the pointer is.
_ARROW = [(0, 0), (0, 16), (4, 12), (7, 19), (10, 18), (7, 11), (12, 11)]


def draw_cursor(frame: Image.Image, x: int, y: int) -> None:
    pts = [(x + px, y + py) for px, py in _ARROW]
    draw = ImageDraw.Draw(frame)
    draw.line(pts + [pts[0]], fill=(255, 255, 255), width=2)
    draw.polygon(pts, fill=(18, 20, 24), outline=(255, 255, 255))
    if 0 <= x < frame.width and 0 <= y < frame.height:
        frame.putpixel((x, y), (18, 20, 24))


def motor_frame(desktop: Desktop) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int]]:
    """Capture the screen as the motor expects it: 1280x720 with a visible cursor.

    Returns ``(frame, screen_size, cursor_pos)``.
    """
    raw = desktop.grab()
    sw, sh = desktop.screen_size()
    cx, cy = desktop.cursor_pos()
    if raw.mode != "RGB":
        raw = raw.convert("RGB")
    if raw.size != (MOTOR_W, MOTOR_H):
        raw = raw.resize((MOTOR_W, MOTOR_H), Image.Resampling.BILINEAR)
    draw_cursor(raw, int(round(cx * MOTOR_W / max(1, sw))), int(round(cy * MOTOR_H / max(1, sh))))
    return raw, (sw, sh), (cx, cy)


def encode_jpeg(frame: Image.Image, quality: int = 78) -> bytes:
    buf = io.BytesIO()
    frame.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _press_order(keys: Set[str]) -> List[str]:
    return sorted(keys, key=lambda k: (0 if k in MODIFIER_KEYS else 1, k))


def _release_order(keys: Set[str]) -> List[str]:
    return sorted(keys, key=lambda k: (1 if k in MODIFIER_KEYS else 0, k))


class Executor:
    """Plays action chunks on a desktop and tracks what is physically held.

    Keys and buttons stay held across chunk boundaries when consecutive chunks
    keep them down (this is how drags and held modifiers work), so callers must
    call :meth:`release_all` whenever the control loop stops for any reason.
    """

    def __init__(
        self,
        desktop: Desktop,
        *,
        slice_s: float = 0.022,
        allow_keyboard: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.desktop = desktop
        self.slice_s = float(slice_s)
        self.allow_keyboard = allow_keyboard
        self.dry_run = dry_run
        self.abort = threading.Event()
        self._held: Set[str] = set()
        self._lock = threading.Lock()
        # Where the pointer should be after our own last move; lets the control
        # loop tell "a human grabbed the mouse" apart from its own motion.
        self.expected_cursor: Optional[Tuple[int, int]] = None

    @property
    def held(self) -> Set[str]:
        return set(self._held)

    @property
    def mouse_held(self) -> bool:
        return bool(self._held & MOUSE_BUTTONS)

    def _emit(self, name: str, down: bool) -> None:
        if self.dry_run:
            return
        if name in MOUSE_BUTTONS:
            self.desktop.button(name, down)
        else:
            self.desktop.key(name, down)

    def _filter(self, keys) -> Set[str]:
        if self.allow_keyboard:
            return set(keys)
        return {k for k in keys if k in MOUSE_BUTTONS}

    def execute(self, plan: ChunkPlan) -> bool:
        """Play one chunk. Returns False if it was aborted part-way."""
        with self._lock:
            sw, sh = self.desktop.screen_size()
            key_sets = [self._filter(ks) for ks in plan.keys]
            for i, keys in enumerate(key_sets):
                if self.abort.is_set():
                    self._release_all_locked()
                    return False
                t0 = time.monotonic()

                # A character key still held from the previous chunk that is not
                # held through the start of this one is a new keystroke, not a
                # continued hold: release and re-press it.
                repress: Set[str] = set()
                if i == 0:
                    for k in self._held & keys:
                        if k in MOUSE_BUTTONS or k in MODIFIER_KEYS:
                            continue
                        lead = 0
                        for ks in key_sets:
                            if k not in ks:
                                break
                            lead += 1
                        if lead < 3:
                            repress.add(k)

                for k in _release_order((self._held - keys) | repress):
                    self._emit(k, False)
                    self._held.discard(k)
                to_press = _press_order((keys - self._held) | repress)

                if plan.press_before_move[i]:
                    for k in to_press:
                        self._emit(k, True)
                        self._held.add(k)
                    to_press = []

                dx, dy = plan.dx[i], plan.dy[i]
                if dx or dy:
                    if self.dry_run:
                        cx, cy = self.expected_cursor or self.desktop.cursor_pos()
                    else:
                        cx, cy = self.desktop.cursor_pos()
                    nx = min(max(cx + dx, 0), sw - 1)
                    ny = min(max(cy + dy, 0), sh - 1)
                    if not self.dry_run:
                        self.desktop.move_to(nx, ny)
                    self.expected_cursor = (nx, ny)

                for k in to_press:
                    self._emit(k, True)
                    self._held.add(k)

                if plan.wheel[i] and not self.dry_run:
                    self.desktop.scroll(plan.wheel[i])

                remaining = self.slice_s - (time.monotonic() - t0)
                if remaining > 0 and self.abort.wait(remaining):
                    self._release_all_locked()
                    return False
            if self.expected_cursor is None and not self.dry_run:
                self.expected_cursor = self.desktop.cursor_pos()
            return True

    def _release_all_locked(self) -> None:
        for k in _release_order(set(self._held)):
            try:
                self._emit(k, False)
            except Exception:
                pass
            self._held.discard(k)

    def release_all(self) -> None:
        """Release every key and button this executor is holding."""
        with self._lock:
            self._release_all_locked()
