"""Generate the shared conformance vectors from the Python reference.

    python spec/generate_vectors.py            # rewrite spec/vectors/contract.json
    python spec/generate_vectors.py --check    # fail if the file is out of date

Every implementation of the motor contract (the Python harness, the macOS app)
runs these vectors in its own tests. The Python code in ``openskydive/protocol.py``
is the reference: change behaviour there, regenerate, and the other
implementations fail until they match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openskydive import protocol  # noqa: E402
from openskydive.protocol import (  # noqa: E402
    ActionParseError,
    build_system_prompt,
    format_hint,
    parse_action,
    plan_chunk,
    thought_signals_done,
)

OUT = Path(__file__).resolve().parent / "vectors" / "contract.json"

S, P, E = protocol.ACTION_START, protocol.ACTION_SEP, protocol.ACTION_END

# (scale_x, scale_y, pointer button already held when the chunk starts)
PLAN_SETUPS = [
    (1.0, 1.0, False),
    (1.5, 1.5, False),
    (1341 / 1280, 838 / 720, False),   # a 16:10 Mac display
    (1.5, 1.5, True),
    (0.75, 0.6, True),
]


def chunk(header: str, *groups: str, thought: str = "") -> str:
    padded = list(groups) + [""] * (6 - len(groups))
    return thought + S + header + "".join(P + g for g in padded) + E


def handwritten() -> list:
    t = "<|thought_start|>{}<|thought_end|>".format
    key_names = sorted(protocol._KEY_NAME_MAP) + sorted(set(protocol._KEY_NAME_MAP.values()))
    cases = [
        chunk("0 0 0"),
        chunk("34 -12 0", "", " LB", " LB"),
        chunk("60 0 0", "", "", " LB"),
        chunk("0 0 0", "", "", "", " LB", "", " LB"),                 # double-click
        chunk("60 30 0", *[" LB"] * 6),                               # stroke
        chunk("60 0 0", " LB", " LB"),                                # ends mid-chunk
        chunk("-7 5 0", " RB"),
        chunk("3 3 0", " MB", " MB", " MB"),
        chunk("15 -15 0", " LB RB", " LB", " LB"),
        chunk("0 0 3"),
        chunk("0 0 -120"),
        chunk("10000 -10000 120"),
        chunk("+5 -0 +1"),
        chunk("1 1 0", " Ctrl", " Ctrl S", " Ctrl"),
        chunk("0 0 0", " H", " E", " L", "", " L", " O"),
        chunk("0 0 0", " One", " Enter", " PageDown", " ;", " RShift", " F11"),
        chunk("0 0 0", " lmb", " lb", " LMB", " escape", " ESC", " capslock"),
        chunk("  12\t-3\n0 ", "\tA  B ", "\nShift\tA"),
        chunk("5 5 0", thought=t("Click the Save button.")),
        chunk("0 0 0", thought=t("Terminate the task with success status. DONE")),
        chunk("0 0 0", thought="<think>scratch</think>" + t("  Visible thought  ")),
        chunk("0 0 0", thought="kept<think>dropped</think> kept too <think>unclosed"),
        chunk("0 0 0", thought="<|im_start|>plain text before the action"),
        chunk("2 2 0", thought=t("line one\nline two")),
    ]
    cases += [chunk("0 0 0", " " + name) for name in key_names]
    cases += [
        "",
        "no action here",
        chunk("0 0"),
        chunk("0.5 0 0"),
        chunk("1e2 0 0"),
        chunk("0 0 0 0"),
        chunk("a b c"),
        S + "0 0 0" + P * 5 + E,
        S + "0 0 0" + P * 7 + E,
        chunk("0 0 0", " Banana"),
        chunk("0 0 0", " Cmd"),
        chunk("10001 0 0"),
        chunk("0 -10001 0"),
        chunk("0 0 121"),
        chunk("0 0 0") + chunk("0 0 0"),
        chunk("0 0 0") + " trailing",
        chunk("0 0 0")[: -len(E)],
        E + S + "0 0 0",
    ]
    return cases


def generated(rng: random.Random, count: int) -> list:
    letters = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    others = ["Space", "Enter", "Tab", "Backspace", "Esc", "Left", "Right", "Up", "Down", "One", "Nine", "/", ".", "F5"]
    mods = ["Ctrl", "Shift", "Alt", "RShift", "LCTRL"]
    cases = []
    for _ in range(count):
        kind = rng.choice(["move", "click", "click", "stroke", "release", "type", "shortcut", "mixed"])
        span = rng.choice([3, 20, 150, 900])
        dx, dy = rng.randint(-span, span), rng.randint(-span, span)
        wheel = rng.choice([0, 0, 0, 0, 1, -1, 3, -5])
        slices = [[] for _ in range(6)]
        button = rng.choice(["LB", "LB", "LB", "RB", "MB"])
        if kind == "click":
            start = rng.randint(0, 5)
            for i in range(start, min(6, start + rng.randint(1, 2))):
                slices[i].append(button)
        elif kind == "stroke":
            start = rng.randint(0, 3)
            for i in range(start, 6):
                slices[i].append(button)
        elif kind == "release":
            for i in range(rng.randint(1, 5)):
                slices[i].append(button)
        elif kind == "type":
            for i in range(6):
                if rng.random() < 0.7:
                    slices[i].append(rng.choice(letters + others))
        elif kind == "shortcut":
            mod = rng.choice(mods)
            first = rng.randint(0, 2)
            for i in range(first, min(6, first + 3)):
                slices[i].append(mod)
            slices[min(5, first + 1)].append(rng.choice(letters))
        elif kind == "mixed":
            for i in range(6):
                for name in rng.sample(letters + others + mods + ["LB", "RB"], rng.randint(0, 3)):
                    slices[i].append(name)
        groups = ["".join(" " + name for name in s) for s in slices]
        cases.append(chunk(f"{dx} {dy} {wheel}", *groups))
    return cases


def parse_vector(raw: str, setups: list) -> dict:
    try:
        action = parse_action(raw)
    except ActionParseError:
        return {"raw": raw, "valid": False}
    plans = []
    for scale_x, scale_y, held in setups:
        plan = plan_chunk(action, scale_x, scale_y, held_mouse_at_start=held)
        plans.append({
            "scale_x": scale_x, "scale_y": scale_y, "held": held, "mode": plan.mode,
            "dx": list(plan.dx), "dy": list(plan.dy), "wheel": list(plan.wheel),
            "press_before_move": list(plan.press_before_move),
        })
    return {
        "raw": raw, "valid": True,
        "dx": action.dx, "dy": action.dy, "wheel": action.wheel,
        "keys": [sorted(ks) for ks in action.keys],
        "thought": action.thought, "noop": action.is_noop, "summary": action.describe(),
        "plans": plans,
    }


def build() -> dict:
    rng = random.Random(20261218)
    parse = [parse_vector(raw, PLAN_SETUPS) for raw in handwritten()]
    for i, raw in enumerate(generated(rng, 160)):
        setups = [PLAN_SETUPS[i % len(PLAN_SETUPS)], PLAN_SETUPS[(i + 3) % len(PLAN_SETUPS)]]
        parse.append(parse_vector(raw, setups))

    done_inputs = [
        "Terminate the task with success status. DONE",
        "Cannot find the button. FAIL",
        "FAIL.",
        "DONE!!!",
        "DONE\n",
        "done",
        "Click the Done button",
        "The task is DONE and I will wait",
        "UNDONE",
        "task_DONE",
        "DONE_",
        "",
        "Almost DONE ...   ",
    ]
    hints = [
        ("Click  Save", [0.25, 0.5], "dialog closes"),
        ("Open the File menu", None, ""),
        ("x" * 300, [0.005, 0.995], "y" * 200),
        ("  spaced\n\tout  ", [0.125, 0.375], "  the   list scrolls "),
        ("Drag the slider", [0.5, 0.045], ""),
    ]
    objectives = ["Click the Save button", "  Open   the Files app ", "line one\nline two\t end"]
    return {
        "version": 1,
        "about": "Conformance vectors for the OpenSkydive motor contract. Generated by "
                 "spec/generate_vectors.py from openskydive/protocol.py; do not edit by hand.",
        "system_prompt_sha256": hashlib.sha256(protocol.SYSTEM_PROMPT_TEMPLATE.encode()).hexdigest(),
        "prompt": [
            {"objective": o, "sha256": hashlib.sha256(build_system_prompt(o).encode()).hexdigest()}
            for o in objectives
        ],
        "hint": [
            {"next_step": n, "target": t, "until": u,
             "text": format_hint(n, tuple(t) if t else None, u)}
            for n, t, u in hints
        ],
        "done": [{"thought": t, "done": thought_signals_done(t)} for t in done_inputs],
        "parse": parse,
    }


def render(data: dict) -> str:
    """One vector per line: small on disk and readable in a diff."""
    def dump(value) -> str:
        return json.dumps(value, ensure_ascii=True, separators=(",", ":"))

    lines = ["{"]
    keys = list(data)
    for k, key in enumerate(keys):
        value = data[key]
        tail = "," if k < len(keys) - 1 else ""
        if isinstance(value, list):
            lines.append(f"{dump(key)}:[")
            lines += [dump(item) + ("," if i < len(value) - 1 else "") for i, item in enumerate(value)]
            lines.append("]" + tail)
        else:
            lines.append(f"{dump(key)}:{dump(value)}{tail}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the vectors file is out of date")
    args = parser.parse_args()
    text = render(build())
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is out of date; run: python spec/generate_vectors.py")
            return 1
        print(f"{OUT} is up to date")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    counts = {k: len(v) for k, v in build().items() if isinstance(v, list)}
    print(f"wrote {OUT} {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
