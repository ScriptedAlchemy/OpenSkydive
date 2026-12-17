import hashlib

import pytest

from openskydive.protocol import (
    SYSTEM_PROMPT_TEMPLATE,
    Action,
    ActionParseError,
    build_system_prompt,
    format_hint,
    parse_action,
    plan_chunk,
    split_int,
)

S, P, E = "<|action_start|>", "<|action_sep|>", "<|action_end|>"


def chunk(header, *groups):
    groups = list(groups) + [""] * (6 - len(groups))
    return S + header + "".join(P + g for g in groups) + E


def test_prompt_template_is_bit_exact():
    # The motor was trained with this exact prompt; editing it changes behavior.
    digest = hashlib.sha256(SYSTEM_PROMPT_TEMPLATE.encode()).hexdigest()
    assert digest == "bddb4adeaf96972efcdfdf26fd3f87a8ba4e4ebaf66b554c92ca2e0cf3e19ba3"


def test_build_system_prompt_inserts_objective():
    prompt = build_system_prompt("  Open   the Files app ")
    assert prompt.endswith("**Overall objective**\nOpen the Files app\n")
    assert "<instruction>" not in prompt
    with pytest.raises(ValueError):
        build_system_prompt("   ")


def test_parse_click():
    a = parse_action(chunk("34 -12 0", "", " LB", " LB"))
    assert (a.dx, a.dy, a.wheel) == (34, -12, 0)
    assert a.keys[0] == frozenset() and a.keys[1] == {"LMB"} and a.keys[2] == {"LMB"}
    assert len(a.keys) == 6 and not a.is_noop


def test_parse_thought_and_keys():
    raw = "<|thought_start|>Save the file.<|thought_end|>" + chunk("0 0 0", " Ctrl", " Ctrl S", " Ctrl")
    a = parse_action(raw)
    assert a.thought == "Save the file."
    assert a.keys[1] == {"ctrl", "s"}


def test_parse_key_names():
    a = parse_action(chunk("0 0 -3", " One", " Enter", " PageDown", " ;", " RShift", " F11"))
    assert [sorted(k) for k in a.keys] == [["1"], ["enter"], ["pagedown"], [";"], ["shiftright"], ["f11"]]
    assert a.wheel == -3


def test_noop():
    assert parse_action(chunk("0 0 0")).is_noop


@pytest.mark.parametrize("raw", [
    "",
    "no action here",
    chunk("0 0"),                                  # short mouse header
    chunk("0.5 0 0"),                              # fractional delta
    S + "0 0 0" + P * 5 + E,                       # 5 slices
    S + "0 0 0" + P * 7 + E,                       # 7 slices
    chunk("0 0 0", " Banana"),                     # unknown key
    chunk("20000 0 0"),                            # out of range
    chunk("0 0 500"),                              # wheel out of range
    chunk("0 0 0") + chunk("0 0 0"),               # two blocks
    chunk("0 0 0") + " trailing",                  # trailing text
])
def test_parse_rejects(raw):
    with pytest.raises(ActionParseError):
        parse_action(raw)


def test_parse_accepts_canonical_aliases():
    assert parse_action(chunk("0 0 0", " LMB", " lb")).keys[:2] == (frozenset({"LMB"}), frozenset({"LMB"}))


def test_split_int():
    assert split_int(10, 6) == [2, 2, 2, 2, 1, 1]
    assert split_int(-7, 3) == [-3, -2, -2]
    assert sum(split_int(1234, 6)) == 1234
    assert split_int(5, 0) == []


def _action(dx, dy, keys):
    keys = [frozenset(k) for k in keys] + [frozenset()] * (6 - len(keys))
    return Action(dx=dx, dy=dy, wheel=0, keys=tuple(keys))


def test_plan_pure_move_scales_and_spreads():
    plan = plan_chunk(_action(120, -60, []), 1.5, 1.5)
    assert plan.mode == "move_or_key"
    assert sum(plan.dx) == 180 and sum(plan.dy) == -90
    assert all(d == 30 for d in plan.dx)


def test_plan_click_finishes_move_before_button_down():
    plan = plan_chunk(_action(60, 0, [[], [], ["LMB"]]), 1.0, 1.0)
    assert plan.mode == "click_align"
    assert sum(plan.dx[:3]) == 60 and plan.dx[3:] == (0, 0, 0)
    assert not any(plan.press_before_move)


def test_plan_new_drag_presses_before_moving():
    plan = plan_chunk(_action(60, 30, [["LMB"]] * 6), 1.0, 1.0)
    assert plan.mode == "drag_start"
    assert plan.press_before_move[0] and sum(plan.dx) == 60


def test_plan_drag_continue_and_end():
    cont = plan_chunk(_action(60, 0, [["LMB"]] * 6), 1.0, 1.0, held_mouse_at_start=True)
    assert cont.mode == "drag_continue" and not any(cont.press_before_move)
    end = plan_chunk(_action(60, 0, [["LMB"], ["LMB"]]), 1.0, 1.0, held_mouse_at_start=True)
    assert end.mode == "drag_end"
    assert sum(end.dx[:2]) == 60 and end.dx[2:] == (0, 0, 0, 0)


def test_plan_anisotropic_scale():
    plan = plan_chunk(_action(100, 100, []), 2.0, 1.25)
    assert sum(plan.dx) == 200 and sum(plan.dy) == 125


def test_format_hint():
    assert format_hint("Click  Save", (0.25, 0.5), "dialog closes") == (
        "Next step: Click Save | Target location: (25% from left, 50% from top) | Until: dialog closes")
    assert format_hint("Wait") == "Next step: Wait"
