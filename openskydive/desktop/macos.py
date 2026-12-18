"""macOS desktop adapter (Quartz capture + CGEvent input via pyobjc).

Needs two privacy permissions for the app that launches ``openskydive``
(Terminal, iTerm, ...), both under System Settings > Privacy & Security:

* Screen & System Audio Recording  -- to capture the screen
* Accessibility                    -- to move the pointer and press keys

Status: experimental. The motor was trained on a 16:9 Linux desktop.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from typing import Dict, Optional, Tuple

from PIL import Image

from .base import Desktop, DesktopError

try:
    import Quartz
except ImportError as exc:  # pragma: no cover - import guard
    raise DesktopError(
        "pyobjc is required for the macOS adapter: pip install pyobjc-framework-Quartz"
    ) from exc

# ANSI US virtual key codes.
_KEYCODES: Dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
    "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26,
    "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
    "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
    "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
    "backspace": 51, "esc": 53, "cmd": 55, "shift": 56, "capslock": 57, "alt": 58,
    "ctrl": 59, "shiftright": 60, "altright": 61, "ctrlright": 62,
    "f5": 96, "f6": 97, "f7": 98, "f3": 99, "f8": 100, "f9": 101, "f11": 103,
    "printscreen": 105, "f10": 109, "f12": 111, "insert": 114, "home": 115,
    "pageup": 116, "delete": 117, "f4": 118, "end": 119, "f2": 120, "pagedown": 121,
    "f1": 122, "left": 123, "right": 124, "down": 125, "up": 126,
}
_MOD_FLAGS = {
    "shift": Quartz.kCGEventFlagMaskShift, "shiftright": Quartz.kCGEventFlagMaskShift,
    "ctrl": Quartz.kCGEventFlagMaskControl, "ctrlright": Quartz.kCGEventFlagMaskControl,
    "alt": Quartz.kCGEventFlagMaskAlternate, "altright": Quartz.kCGEventFlagMaskAlternate,
    "cmd": Quartz.kCGEventFlagMaskCommand,
}
_BUTTON = {
    "LMB": (Quartz.kCGMouseButtonLeft, Quartz.kCGEventLeftMouseDown,
            Quartz.kCGEventLeftMouseUp, Quartz.kCGEventLeftMouseDragged),
    "RMB": (Quartz.kCGMouseButtonRight, Quartz.kCGEventRightMouseDown,
            Quartz.kCGEventRightMouseUp, Quartz.kCGEventRightMouseDragged),
    "MMB": (Quartz.kCGMouseButtonCenter, Quartz.kCGEventOtherMouseDown,
            Quartz.kCGEventOtherMouseUp, Quartz.kCGEventOtherMouseDragged),
}
_DOUBLE_CLICK_S = 0.5
_DOUBLE_CLICK_PX = 4


class MacDesktop(Desktop):
    name = "macos"

    def __init__(self, ctrl_as_cmd: bool = True) -> None:
        # The motor's key vocabulary has no Command key and it learned shortcuts
        # as Ctrl+<key>; on macOS those are Command+<key>.
        self._ctrl_as_cmd = ctrl_as_cmd
        self._display = Quartz.CGMainDisplayID()
        self._flags = 0
        self._held_mods: Dict[str, int] = {}
        self._held_buttons: set = set()
        self._last_click: Optional[Tuple[float, int, int, str]] = None
        self._click_state = 1
        # Where we last sent the pointer. macOS applies a posted move a moment
        # later, so reading the position back right after a move still returns
        # the old one, and a click placed there would land short of its target.
        self._sent_to: Optional[Tuple[int, int]] = None
        self._capture = self._pick_capture()

    # -- geometry -----------------------------------------------------------
    def screen_size(self) -> Tuple[int, int]:
        bounds = Quartz.CGDisplayBounds(self._display)
        return int(bounds.size.width), int(bounds.size.height)

    def cursor_pos(self) -> Tuple[int, int]:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return int(round(loc.x)), int(round(loc.y))

    # -- capture ------------------------------------------------------------
    def _grab_quartz(self) -> Image.Image:
        image = Quartz.CGDisplayCreateImage(self._display)
        if image is None:
            raise DesktopError("CGDisplayCreateImage returned no image")
        width = Quartz.CGImageGetWidth(image)
        height = Quartz.CGImageGetHeight(image)
        stride = Quartz.CGImageGetBytesPerRow(image)
        data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
        return Image.frombuffer("RGBA", (width, height), bytes(data), "raw", "BGRA", stride, 1).convert("RGB")

    def _grab_screencapture(self) -> Image.Image:
        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            proc = subprocess.run(
                ["/usr/sbin/screencapture", "-x", "-m", "-t", "jpg", path],
                capture_output=True, timeout=10,
            )
            if proc.returncode != 0 or os.path.getsize(path) == 0:
                raise DesktopError(f"screencapture failed: {proc.stderr.decode(errors='replace').strip()}")
            with Image.open(path) as im:
                return im.convert("RGB")
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _pick_capture(self):
        errors = []
        for fn in (self._grab_quartz, self._grab_screencapture):
            try:
                fn()
                return fn
            except Exception as exc:  # try the next capture path
                errors.append(f"{fn.__name__}: {exc}")
        raise DesktopError(
            "cannot capture the screen. Grant Screen Recording permission to your "
            "terminal app (System Settings > Privacy & Security > Screen & System "
            "Audio Recording), then restart it. Details: " + "; ".join(errors)
        )

    def grab(self) -> Image.Image:
        return self._capture()

    # -- input --------------------------------------------------------------
    def _post(self, event) -> None:
        Quartz.CGEventSetFlags(event, self._flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def move_to(self, x: int, y: int) -> None:
        if self._held_buttons:
            name = next(iter(self._held_buttons))
            button, _, _, dragged = _BUTTON[name]
            event = Quartz.CGEventCreateMouseEvent(None, dragged, (x, y), button)
        else:
            event = Quartz.CGEventCreateMouseEvent(
                None, Quartz.kCGEventMouseMoved, (x, y), Quartz.kCGMouseButtonLeft)
        self._post(event)
        self._sent_to = (x, y)
        # Give the system a moment to apply it, so the next position read is current.
        deadline = time.monotonic() + 0.003
        while time.monotonic() < deadline and self.cursor_pos() != (x, y):
            time.sleep(0.0002)

    def button(self, name: str, down: bool) -> None:
        button, ev_down, ev_up, _ = _BUTTON[name]
        x, y = self._sent_to or self.cursor_pos()
        if down:
            now = time.monotonic()
            last = self._last_click
            if (last and last[3] == name and now - last[0] <= _DOUBLE_CLICK_S
                    and abs(x - last[1]) <= _DOUBLE_CLICK_PX and abs(y - last[2]) <= _DOUBLE_CLICK_PX):
                self._click_state = min(self._click_state + 1, 3)
            else:
                self._click_state = 1
            self._last_click = (now, x, y, name)
            self._held_buttons.add(name)
        else:
            self._held_buttons.discard(name)
        event = Quartz.CGEventCreateMouseEvent(None, ev_down if down else ev_up, (x, y), button)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, self._click_state)
        self._post(event)

    def key(self, name: str, down: bool) -> None:
        if self._ctrl_as_cmd and name in ("ctrl", "ctrlright"):
            name = "cmd"
        code = _KEYCODES.get(name)
        if code is None:
            raise DesktopError(f"no macOS key code for {name!r}")
        flag = _MOD_FLAGS.get(name)
        if flag is not None:
            count = self._held_mods.get(name, 0) + (1 if down else -1)
            self._held_mods[name] = max(count, 0)
            self._flags = 0
            for mod, held in self._held_mods.items():
                if held > 0:
                    self._flags |= _MOD_FLAGS[mod]
        event = Quartz.CGEventCreateKeyboardEvent(None, code, down)
        self._post(event)

    def scroll(self, clicks: int) -> None:
        event = Quartz.CGEventCreateScrollWheelEvent(
            None, Quartz.kCGScrollEventUnitLine, 1, int(clicks))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def screen_recording_granted(prompt: bool = False) -> bool:
    """True if this process may capture other apps' windows (Screen Recording).

    Without it macOS still returns an image, but only the wallpaper and menu
    bar, so the model would be looking at an empty desktop.
    """
    try:
        if Quartz.CGPreflightScreenCaptureAccess():
            return True
        if prompt:
            Quartz.CGRequestScreenCaptureAccess()
        return False
    except Exception:
        return True  # cannot tell on this macOS version


def accessibility_trusted(prompt: bool = False) -> bool:
    """True if this process may post input events (Accessibility permission)."""
    try:
        import ApplicationServices as AS
        if prompt:
            return bool(AS.AXIsProcessTrustedWithOptions({AS.kAXTrustedCheckOptionPrompt: True}))
        return bool(AS.AXIsProcessTrusted())
    except Exception:
        return True  # cannot tell; let the first real event decide
