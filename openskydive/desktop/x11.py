"""Linux X11 desktop adapter (screen capture + XTest input via python-xlib)."""

from __future__ import annotations

import os
from typing import Dict, Tuple

from PIL import Image

from .base import Desktop, DesktopError

try:
    from Xlib import X, XK, display
    from Xlib.ext import xtest
except ImportError as exc:  # pragma: no cover - import guard
    raise DesktopError(
        "python-xlib is required for the X11 adapter: pip install python-xlib"
    ) from exc

_KEYSYMS: Dict[str, str] = {
    **{c: c for c in "abcdefghijklmnopqrstuvwxyz0123456789"},
    **{f"f{i}": f"F{i}" for i in range(1, 13)},
    "capslock": "Caps_Lock", "esc": "Escape",
    "alt": "Alt_L", "ctrl": "Control_L", "shift": "Shift_L",
    "altright": "Alt_R", "ctrlright": "Control_R", "shiftright": "Shift_R",
    "space": "space", "tab": "Tab", "backspace": "BackSpace", "enter": "Return",
    "printscreen": "Print", "insert": "Insert", "delete": "Delete",
    "pageup": "Prior", "pagedown": "Next", "end": "End", "home": "Home",
    "left": "Left", "up": "Up", "right": "Right", "down": "Down",
    ";": "semicolon", "=": "equal", ",": "comma", "-": "minus", ".": "period",
    "/": "slash", "`": "grave", "[": "bracketleft", "\\": "backslash",
    "]": "bracketright", "'": "apostrophe",
}
_BUTTONS = {"LMB": 1, "MMB": 2, "RMB": 3}


class X11Desktop(Desktop):
    name = "x11"

    def __init__(self, display_name: str | None = None) -> None:
        display_name = display_name or os.environ.get("DISPLAY")
        if not display_name:
            raise DesktopError(
                "DISPLAY is not set. Run inside an X11 session, or pass --display "
                "(for example --display :99 for an Xvfb sandbox)."
            )
        try:
            self._dpy = display.Display(display_name)
        except Exception as exc:
            raise DesktopError(f"cannot open X display {display_name!r}: {exc}") from exc
        if not self._dpy.query_extension("XTEST"):
            raise DesktopError("the X server does not support the XTEST extension")
        self._root = self._dpy.screen().root
        self._keycodes: Dict[str, int] = {}

    def screen_size(self) -> Tuple[int, int]:
        geom = self._root.get_geometry()
        return int(geom.width), int(geom.height)

    def cursor_pos(self) -> Tuple[int, int]:
        ptr = self._root.query_pointer()
        return int(ptr.root_x), int(ptr.root_y)

    def grab(self) -> Image.Image:
        w, h = self.screen_size()
        raw = self._root.get_image(0, 0, w, h, X.ZPixmap, 0xFFFFFFFF)
        return Image.frombytes("RGB", (w, h), raw.data, "raw", "BGRX")

    def move_to(self, x: int, y: int) -> None:
        xtest.fake_input(self._dpy, X.MotionNotify, x=int(x), y=int(y))
        self._dpy.sync()

    def button(self, name: str, down: bool) -> None:
        xtest.fake_input(self._dpy, X.ButtonPress if down else X.ButtonRelease, _BUTTONS[name])
        self._dpy.sync()

    def _keycode(self, name: str) -> int:
        code = self._keycodes.get(name)
        if code is None:
            keysym = XK.string_to_keysym(_KEYSYMS[name])
            code = self._dpy.keysym_to_keycode(keysym)
            if not code:
                raise DesktopError(f"no keycode for key {name!r} on this keyboard layout")
            self._keycodes[name] = code
        return code

    def key(self, name: str, down: bool) -> None:
        xtest.fake_input(self._dpy, X.KeyPress if down else X.KeyRelease, self._keycode(name))
        self._dpy.sync()

    def scroll(self, clicks: int) -> None:
        btn = 4 if clicks > 0 else 5
        for _ in range(abs(int(clicks))):
            xtest.fake_input(self._dpy, X.ButtonPress, btn)
            xtest.fake_input(self._dpy, X.ButtonRelease, btn)
        self._dpy.sync()

    def close(self) -> None:
        try:
            self._dpy.close()
        except Exception:
            pass
