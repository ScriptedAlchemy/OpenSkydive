"""The OpenSkydive motor contract: prompt, action grammar, and slice planning.

Everything in this module is pure Python with no I/O, so any backend or desktop
adapter can reuse it. The three pieces are:

* ``build_system_prompt``  -- the exact system prompt the motor was trained with.
* ``parse_action``         -- strict parser for one 200 ms action chunk.
* ``plan_chunk``           -- turns a parsed chunk into per-slice pointer motion
                              so clicks land *after* the move and drags press
                              *before* it.

Coordinate frame: the motor sees a 1280x720 frame and emits relative pointer
deltas in that frame ("motor pixels"). ``plan_chunk`` scales them to the real
screen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

MOTOR_W = 1280
MOTOR_H = 720
NUM_SLICES = 6
MAX_MOUSE_DELTA = 10_000
MAX_WHEEL_DELTA = 120

ACTION_START = "<|action_start|>"
ACTION_SEP = "<|action_sep|>"
ACTION_END = "<|action_end|>"
THOUGHT_START = "<|thought_start|>"
THOUGHT_END = "<|thought_end|>"

_PROMPT_PLACEHOLDER = "<instruction>"


def _load_prompt_template() -> str:
    return resources.files(__package__).joinpath("system_prompt.txt").read_text(encoding="utf-8")


SYSTEM_PROMPT_TEMPLATE = _load_prompt_template()


def build_system_prompt(objective: str) -> str:
    """Return the motor system prompt with the user's objective filled in.

    The template is used verbatim (it matches the training distribution,
    including the "Ubuntu Linux Desktop" environment line) -- do not edit it.
    """
    objective = " ".join(str(objective).split())
    if not objective:
        raise ValueError("objective must be a non-empty string")
    return SYSTEM_PROMPT_TEMPLATE.replace(_PROMPT_PLACEHOLDER, objective)


# Model key name -> canonical key name used by desktop adapters.
# Mouse buttons are LMB / RMB / MMB; everything else is a lower-case key name.
_KEY_NAME_MAP: Dict[str, str] = {
    "LB": "LMB", "RB": "RMB", "MB": "MMB",
    "Zero": "0", "One": "1", "Two": "2", "Three": "3", "Four": "4",
    "Five": "5", "Six": "6", "Seven": "7", "Eight": "8", "Nine": "9",
    **{c: c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{f"F{i}": f"f{i}" for i in range(1, 13)},
    "Caps": "capslock", "Esc": "esc", "Escape": "esc",
    "Alt": "alt", "Ctrl": "ctrl", "Shift": "shift",
    "LALT": "alt", "LCTRL": "ctrl", "LSHIFT": "shift",
    "RAlt": "altright", "RCtrl": "ctrlright", "RShift": "shiftright",
    "Space": "space", "Tab": "tab", "Backspace": "backspace", "Enter": "enter",
    "PrintScreen": "printscreen", "Insert": "insert", "Delete": "delete",
    "PageUp": "pageup", "PageDown": "pagedown", "End": "end", "Home": "home",
    "Left": "left", "Up": "up", "Right": "right", "Down": "down",
    ";": ";", "=": "=", ",": ",", "-": "-", ".": ".", "/": "/",
    "`": "`", "[": "[", "\\": "\\", "]": "]", "'": "'",
}
_KEY_LOOKUP: Dict[str, str] = {
    **{k.casefold(): v for k, v in _KEY_NAME_MAP.items()},
    **{v.casefold(): v for v in _KEY_NAME_MAP.values()},
}

MOUSE_BUTTONS: FrozenSet[str] = frozenset({"LMB", "RMB", "MMB"})
MODIFIER_KEYS: FrozenSet[str] = frozenset(
    {"ctrl", "ctrlright", "alt", "altright", "shift", "shiftright"}
)
ALL_KEYS: FrozenSet[str] = frozenset(_KEY_NAME_MAP.values())

_INT_RE = re.compile(r"^[+-]?[0-9]+\Z")


class ActionParseError(ValueError):
    """The motor reply was not a valid action chunk."""


@dataclass(frozen=True)
class Action:
    """One parsed 200 ms action chunk."""

    dx: int                         # pointer delta over the whole chunk, motor pixels
    dy: int
    wheel: int                      # > 0 scrolls up, < 0 scrolls down
    keys: Tuple[FrozenSet[str], ...]  # keys/buttons held during each of the 6 slices
    thought: str = ""

    @property
    def is_noop(self) -> bool:
        return self.dx == 0 and self.dy == 0 and self.wheel == 0 and not any(self.keys)

    def describe(self) -> str:
        groups = " | ".join(" ".join(sorted(ks)) or "-" for ks in self.keys)
        return f"move=({self.dx:+d},{self.dy:+d}) wheel={self.wheel:+d} keys=[{groups}]"


def parse_action(raw: str) -> Action:
    """Parse a motor reply. Strict: any deviation raises ``ActionParseError``.

    Expected form (optionally preceded by a thought block)::

        <|action_start|>dx dy wheel<|action_sep|>S0<|action_sep|>...<|action_sep|>S5<|action_end|>

    where each ``Sk`` is a space-separated list of key names held during slice k.
    """
    if not isinstance(raw, str):
        raise ActionParseError("reply is not a string")
    if raw.count(ACTION_START) != 1 or raw.count(ACTION_END) != 1:
        raise ActionParseError("expected exactly one action block")
    thought_raw, _, remainder = raw.partition(ACTION_START)
    body, _, trailing = remainder.partition(ACTION_END)
    if trailing.strip():
        raise ActionParseError("unexpected text after the action block")

    parts = body.split(ACTION_SEP)
    key_groups = parts[1:]
    if len(key_groups) != NUM_SLICES:
        raise ActionParseError(f"expected {NUM_SLICES} key slices, got {len(key_groups)}")

    mouse = parts[0].split()
    if len(mouse) != 3 or any(_INT_RE.fullmatch(tok) is None for tok in mouse):
        raise ActionParseError(f"bad mouse header: {parts[0]!r}")
    dx, dy, wheel = (int(tok) for tok in mouse)
    if abs(dx) > MAX_MOUSE_DELTA or abs(dy) > MAX_MOUSE_DELTA or abs(wheel) > MAX_WHEEL_DELTA:
        raise ActionParseError("mouse delta out of range")

    keys: List[FrozenSet[str]] = []
    for group in key_groups:
        names = set()
        for name in group.split():
            canon = _KEY_LOOKUP.get(name.casefold())
            if canon is None:
                raise ActionParseError(f"unknown key name: {name!r}")
            names.add(canon)
        keys.append(frozenset(names))

    return Action(dx=dx, dy=dy, wheel=wheel, keys=tuple(keys), thought=_clean_thought(thought_raw))


def _clean_thought(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        text = text.rsplit("<think>", 1)[0]
    for tok in ("</think>", "<|im_start|>", THOUGHT_START, THOUGHT_END):
        text = text.replace(tok, "")
    return text.strip()


def split_int(total: int, n: int) -> List[int]:
    """Split ``total`` into ``n`` integers that sum to it, as evenly as possible."""
    if n <= 0:
        return []
    sign = -1 if total < 0 else 1
    q, r = divmod(abs(int(total)), n)
    return [sign * (q + (1 if i < r else 0)) for i in range(n)]


@dataclass(frozen=True)
class ChunkPlan:
    """Per-slice execution plan for one action chunk, in screen units."""

    dx: Tuple[int, ...]
    dy: Tuple[int, ...]
    wheel: Tuple[int, ...]
    keys: Tuple[FrozenSet[str], ...]
    press_before_move: Tuple[bool, ...]
    mode: str  # move_or_key | click_align | drag_start | drag_continue | drag_end


def plan_chunk(
    action: Action,
    scale_x: float,
    scale_y: float,
    *,
    held_mouse_at_start: bool = False,
) -> ChunkPlan:
    """Decide how pointer motion is distributed across the six slices.

    * click (button down for 1-2 slices): finish the whole move *before* the
      button goes down, so the click lands on target.
    * new drag (button down for >= 3 slices while moving): press the button
      *before* the first moving slice, so the stroke starts at its origin.
    * drag continuing from the previous chunk: move smoothly; if the button is
      released mid-chunk, finish the move while it is still held.
    * pure move / keyboard: move smoothly across all slices.
    """
    n = len(action.keys)
    sdx = int(round(action.dx * float(scale_x)))
    sdy = int(round(action.dy * float(scale_y)))
    wheel = tuple(split_int(action.wheel, n))
    press_before = [False] * n

    def _plan(dxs: Sequence[int], dys: Sequence[int], mode: str) -> ChunkPlan:
        return ChunkPlan(tuple(dxs), tuple(dys), wheel, action.keys, tuple(press_before), mode)

    button_slices = [i for i, ks in enumerate(action.keys) if ks & MOUSE_BUTTONS]

    if held_mouse_at_start:
        if button_slices and button_slices[-1] < n - 1:
            move_n = button_slices[-1] + 1
            pad = [0] * (n - move_n)
            return _plan(split_int(sdx, move_n) + pad, split_int(sdy, move_n) + pad, "drag_end")
        return _plan(split_int(sdx, n), split_int(sdy, n), "drag_continue")

    if not button_slices:
        return _plan(split_int(sdx, n), split_int(sdy, n), "move_or_key")

    first = button_slices[0]
    counts: Dict[str, int] = {}
    for ks in action.keys:
        for b in ks & MOUSE_BUTTONS:
            counts[b] = counts.get(b, 0) + 1
    if max(counts.values()) >= 3 and (sdx != 0 or sdy != 0):
        press_before[first] = True
        return _plan(split_int(sdx, n), split_int(sdy, n), "drag_start")

    move_n = first + 1
    pad = [0] * (n - move_n)
    return _plan(split_int(sdx, move_n) + pad, split_int(sdy, move_n) + pad, "click_align")


# The motor ends its own episodes with a thought like "... DONE" (or "... FAIL")
# followed by idle chunks.
_DONE_RE = re.compile(r"\b(DONE|FAIL)\b\W*$")


def thought_signals_done(thought: str) -> bool:
    """True when a thought marks the end of the episode ("... DONE" / "... FAIL")."""
    return _DONE_RE.search(thought) is not None


def format_hint(
    next_step: str,
    target: Optional[Tuple[float, float]] = None,
    until: str = "",
) -> str:
    """Format a planner directive the way the motor saw directives in evaluation.

    ``target`` is a normalized (x, y) screen position in [0, 1].
    """
    parts = ["Next step: " + " ".join(str(next_step).split())[:220]]
    if target is not None:
        tx, ty = target
        parts.append(f"Target location: ({int(round(tx * 100))}% from left, {int(round(ty * 100))}% from top)")
    until = " ".join(str(until).split())[:120]
    if until:
        parts.append(f"Until: {until}")
    return " | ".join(parts)
