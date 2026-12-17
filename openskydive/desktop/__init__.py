"""Desktop adapters: screen capture and input injection per platform."""

from __future__ import annotations

import os
import sys
from typing import Optional

from .base import Desktop, DesktopError, Executor, draw_cursor, encode_jpeg, motor_frame

__all__ = [
    "Desktop", "DesktopError", "Executor", "draw_cursor", "encode_jpeg",
    "motor_frame", "open_desktop",
]


def open_desktop(display: Optional[str] = None, *, ctrl_as_cmd: bool = True) -> Desktop:
    """Open the adapter for the current platform."""
    if sys.platform == "darwin":
        from .macos import MacDesktop
        return MacDesktop(ctrl_as_cmd=ctrl_as_cmd)
    if sys.platform.startswith("linux"):
        if not display and os.environ.get("XDG_SESSION_TYPE") == "wayland" and not os.environ.get("DISPLAY"):
            raise DesktopError(
                "Wayland sessions are not supported yet. Log in to an Xorg session, "
                "or run against a virtual X display (see docs/SANDBOX.md)."
            )
        from .x11 import X11Desktop
        return X11Desktop(display)
    raise DesktopError(
        f"no desktop adapter for platform {sys.platform!r} yet (Linux X11 and macOS are supported)"
    )
