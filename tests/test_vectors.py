"""The shared conformance vectors: up to date, and true of the reference."""

import hashlib
import importlib.util
import json
from pathlib import Path

from openskydive import protocol
from openskydive.protocol import (
    ActionParseError,
    build_system_prompt,
    format_hint,
    parse_action,
    plan_chunk,
    thought_signals_done,
)

SPEC = Path(__file__).resolve().parent.parent / "spec"
VECTORS = SPEC / "vectors" / "contract.json"


def _generator():
    spec = importlib.util.spec_from_file_location("generate_vectors", SPEC / "generate_vectors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vectors_file_is_up_to_date():
    gen = _generator()
    assert VECTORS.read_text(encoding="utf-8") == gen.render(gen.build()), (
        "spec/vectors/contract.json is out of date; run: python spec/generate_vectors.py")


def test_vectors_hold_for_the_reference():
    data = json.loads(VECTORS.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert hashlib.sha256(protocol.SYSTEM_PROMPT_TEMPLATE.encode()).hexdigest() == data["system_prompt_sha256"]
    for case in data["prompt"]:
        assert hashlib.sha256(build_system_prompt(case["objective"]).encode()).hexdigest() == case["sha256"]
    for case in data["hint"]:
        target = tuple(case["target"]) if case["target"] else None
        assert format_hint(case["next_step"], target, case["until"]) == case["text"]
    for case in data["done"]:
        assert thought_signals_done(case["thought"]) is case["done"]

    valid = invalid = plans = 0
    for case in data["parse"]:
        if not case["valid"]:
            invalid += 1
            try:
                parse_action(case["raw"])
            except ActionParseError:
                continue
            raise AssertionError(f"should not parse: {case['raw']!r}")
        valid += 1
        action = parse_action(case["raw"])
        assert (action.dx, action.dy, action.wheel) == (case["dx"], case["dy"], case["wheel"])
        assert [sorted(ks) for ks in action.keys] == case["keys"]
        assert action.thought == case["thought"]
        assert action.is_noop is case["noop"]
        assert action.describe() == case["summary"]
        for plan in case["plans"]:
            plans += 1
            got = plan_chunk(action, plan["scale_x"], plan["scale_y"], held_mouse_at_start=plan["held"])
            assert got.mode == plan["mode"]
            assert list(got.dx) == plan["dx"] and list(got.dy) == plan["dy"]
            assert list(got.wheel) == plan["wheel"]
            assert list(got.press_before_move) == plan["press_before_move"]
    # Enough of each kind that the file cannot quietly shrink to nothing.
    assert valid > 200 and invalid > 10 and plans > 700
