"""Control-loop and executor tests against a fake desktop and a scripted motor."""

from typing import List, Tuple

from PIL import Image

from openskydive.desktop.base import Desktop, Executor, motor_frame
from openskydive.motor import MotorReply
from openskydive.protocol import Action, plan_chunk
from openskydive.runner import RunConfig, run

S, P, E = "<|action_start|>", "<|action_sep|>", "<|action_end|>"


def chunk(header, *groups, thought=""):
    groups = list(groups) + [""] * (6 - len(groups))
    prefix = f"<|thought_start|>{thought}<|thought_end|>" if thought else ""
    return prefix + S + header + "".join(P + g for g in groups) + E


class FakeDesktop(Desktop):
    name = "fake"

    def __init__(self, size=(1920, 1080), cursor=(960, 540)):
        self.size = size
        self.cursor = cursor
        self.events: List[Tuple] = []

    def screen_size(self):
        return self.size

    def cursor_pos(self):
        return self.cursor

    def grab(self):
        return Image.new("RGB", self.size, (40, 60, 80))

    def move_to(self, x, y):
        self.cursor = (x, y)
        self.events.append(("move", x, y))

    def button(self, name, down):
        self.events.append(("button", name, down, self.cursor))

    def key(self, name, down):
        self.events.append(("key", name, down))

    def scroll(self, clicks):
        self.events.append(("scroll", clicks))


class ScriptedMotor:
    url = "fake://motor"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.resets = 0
        self.hints = []

    def health(self):
        return {"status": "ok"}

    def reset(self):
        self.resets += 1

    def act(self, frame_jpeg, objective, *, hint=None, action_only=False):
        assert frame_jpeg[:2] == b"\xff\xd8"  # a JPEG
        self.hints.append(hint)
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return MotorReply(text=reply, latency_ms=1.0)


def _cfg(**kw):
    base = dict(objective="test", countdown_s=0, settle_s=0, slice_s=0.0, max_seconds=5)
    base.update(kw)
    return RunConfig(**base)


def _action(dx, dy, keys, wheel=0):
    keys = [frozenset(k) for k in keys] + [frozenset()] * (6 - len(keys))
    return Action(dx=dx, dy=dy, wheel=wheel, keys=tuple(keys))


def test_motor_frame_is_720p_with_cursor():
    d = FakeDesktop(cursor=(960, 540))
    frame, size, cursor = motor_frame(d)
    assert frame.size == (1280, 720) and size == (1920, 1080) and cursor == (960, 540)
    assert frame.getpixel((640, 360)) == (18, 20, 24)       # arrow tip at the pointer
    assert frame.getpixel((100, 100)) == (40, 60, 80)       # background untouched


def test_click_lands_after_the_move():
    d = FakeDesktop()
    ex = Executor(d, slice_s=0.0)
    ex.execute(plan_chunk(_action(40, 20, [[], ["LMB"]]), 1.5, 1.5))
    down = [e for e in d.events if e[0] == "button" and e[2]]
    assert down == [("button", "LMB", True, (1020, 570))]   # full 60x30 px move happened first
    assert ex.held == set()                                  # released in the next slice
    assert ex.expected_cursor == (1020, 570)


def test_drag_holds_across_chunks_and_releases():
    d = FakeDesktop()
    ex = Executor(d, slice_s=0.0)
    drag = _action(60, 0, [["LMB"]] * 6)
    ex.execute(plan_chunk(drag, 1.0, 1.0))
    assert ex.mouse_held and d.events[0] == ("button", "LMB", True, (960, 540))  # pressed at origin
    ex.execute(plan_chunk(drag, 1.0, 1.0, held_mouse_at_start=True))
    presses = [e for e in d.events if e[0] == "button" and e[2]]
    assert len(presses) == 1                                  # never re-pressed mid-drag
    ex.execute(plan_chunk(_action(0, 0, []), 1.0, 1.0, held_mouse_at_start=True))
    assert not ex.mouse_held and d.cursor == (1080, 540)


def test_modifier_pressed_first_released_last():
    d = FakeDesktop()
    ex = Executor(d, slice_s=0.0)
    ex.execute(plan_chunk(_action(0, 0, [["ctrl", "s"]]), 1.0, 1.0))
    keys = [e for e in d.events if e[0] == "key"]
    assert keys == [("key", "ctrl", True), ("key", "s", True), ("key", "s", False), ("key", "ctrl", False)]


def test_repeated_letter_across_chunks_is_two_keystrokes():
    d = FakeDesktop()
    ex = Executor(d, slice_s=0.0)
    ex.execute(plan_chunk(_action(0, 0, [[], [], [], [], [], ["l"]]), 1.0, 1.0))
    ex.execute(plan_chunk(_action(0, 0, [["l"]]), 1.0, 1.0))
    assert [e for e in d.events if e[0] == "key" and e[2]] == [("key", "l", True), ("key", "l", True)]


def test_pointer_is_clamped_to_screen():
    d = FakeDesktop(cursor=(5, 5))
    ex = Executor(d, slice_s=0.0)
    ex.execute(plan_chunk(_action(-500, -500, []), 1.0, 1.0))
    assert d.cursor == (0, 0)


def test_no_keyboard_mode_drops_keys_but_keeps_mouse():
    d = FakeDesktop()
    ex = Executor(d, slice_s=0.0, allow_keyboard=False)
    ex.execute(plan_chunk(_action(0, 0, [["a", "LMB"]]), 1.0, 1.0))
    assert not [e for e in d.events if e[0] == "key"]
    assert [e for e in d.events if e[0] == "button"]


def test_dry_run_sends_nothing():
    d = FakeDesktop()
    ex = Executor(d, slice_s=0.0, dry_run=True)
    ex.execute(plan_chunk(_action(50, 50, [["LMB", "a"]], wheel=3), 1.0, 1.0))
    assert d.events == []


def test_run_stops_when_model_says_done_and_releases_everything():
    d = FakeDesktop()
    motor = ScriptedMotor([
        chunk("30 0 0", " LB"),
        chunk("0 0 0", thought="Terminate the task with success status. DONE"),
    ])
    result = run(d, motor, _cfg(), log=lambda _m: None)
    assert result.reason == "model_done" and result.steps == 2
    assert motor.resets == 1
    downs = sum(1 for e in d.events if e[0] == "button" and e[2])
    ups = sum(1 for e in d.events if e[0] == "button" and not e[2])
    assert downs == ups == 1


def test_run_stops_on_idle():
    result = run(FakeDesktop(), ScriptedMotor([chunk("0 0 0")]), _cfg(idle_stop_steps=3), log=lambda _m: None)
    assert result.reason == "model_idle" and result.steps == 3


def test_run_stops_when_a_human_moves_the_pointer():
    d = FakeDesktop()

    class Grabby(ScriptedMotor):
        def act(self, *a, **kw):
            if self.calls == 2:
                d.cursor = (d.cursor[0] + 300, d.cursor[1])   # someone grabs the mouse mid-inference
            return super().act(*a, **kw)

    result = run(d, Grabby([chunk("10 0 0")]), _cfg(idle_stop_steps=0), log=lambda _m: None)
    assert result.reason == "human_input" and result.steps == 2


def test_run_survives_bad_replies_then_gives_up():
    result = run(FakeDesktop(), ScriptedMotor(["garbage"]), _cfg(max_parse_errors=3), log=lambda _m: None)
    assert result.reason == "parse_errors" and result.parse_errors == 3 and result.steps == 0


def test_run_step_limit_and_hint_passthrough():
    motor = ScriptedMotor([chunk("5 0 0")])
    result = run(FakeDesktop(), motor, _cfg(max_steps=4, hint="Next step: Click Save"), log=lambda _m: None)
    assert result.reason == "step_limit" and result.steps == 4
    assert set(motor.hints) == {"Next step: Click Save"}


def test_held_button_released_when_time_runs_out():
    d = FakeDesktop()
    motor = ScriptedMotor([chunk("10 0 0", *[" LB"] * 6)])
    result = run(d, motor, _cfg(max_steps=3), log=lambda _m: None)
    assert result.reason == "step_limit"
    assert d.events[-1][:3] == ("button", "LMB", False)
