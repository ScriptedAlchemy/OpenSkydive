"""The three-model runtime must send the same motor prompt as the Python harness."""

import json
from pathlib import Path

from openskydive.protocol import SYSTEM_PROMPT_TEMPLATE

MOTOR_TSX = Path(__file__).resolve().parents[1] / "affordance" / "motor.tsx"
MARKER = "export const TRAINED_MOTOR_SYSTEM_PROMPT ="


def test_runtime_motor_prompt_matches_the_trained_prompt():
    lines = MOTOR_TSX.read_text(encoding="utf-8").splitlines()
    index = next((i for i, line in enumerate(lines) if line.strip() == MARKER), None)
    assert index is not None, f"{MARKER!r} not found in affordance/motor.tsx"
    literal = lines[index + 1].strip()
    assert literal.endswith(";"), "the prompt literal must be a single JSON string on the next line"
    assert json.loads(literal[:-1]) == SYSTEM_PROMPT_TEMPLATE
