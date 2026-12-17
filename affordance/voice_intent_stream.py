#!/usr/bin/env python3
"""OpenSkydive 4-Way Real-Time Streaming Voice & Intent Router (100% Local).

Splits continuous incremental transcripts (or raw 16kHz PCM audio via Moonshine / faster-whisper)
in <5 ms into 4 live intents without ever stalling the 5 Hz × 30 Hz Lumine-2 motor:
  1. KILL   ("stop", "pause", "wait", "freeze", "hold on") -> <5 ms motor pause + release keys
  2. TUTOR  ("show me where...", "highlight...", "point to...") -> pause clicking & circle target [x,y]
  3. REFLEX ("up", "down", "left", "right", "undo", "save", "scroll down") -> <200 ms direct to Lumine-2
  4. GOAL   ("open 2048", "actually open GIMP instead", "draft an email...") -> instant head-start + async Slow Brain
"""

from __future__ import annotations

import io
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RoutedIntent:
    kind: str            # "kill" | "quiet" | "resume" | "tutor" | "coach" | "reflex" | "goal"
    text: str
    is_pivot: bool = False
    reflex_tokens: Tuple[str, ...] = ()
    latency_ms: float = 0.0


_APOSTROPHE_TRANS = str.maketrans({
    "\u2019": "'",  # right single quotation mark ’
    "\u2018": "'",  # left single quotation mark ‘
    "\u02bc": "'",  # modifier letter apostrophe ʼ
    "\u2032": "'",  # prime ′
    "`": "'",       # grave accent
})


def _normalize_apostrophes(text: str) -> str:
    return str(text or "").translate(_APOSTROPHE_TRANS)


_POLITE_PREFIX = r"(?:(?:hey|hi|hello|yo|ok|okay|please|kindly|no|whoa|woah|uh|um|just|actually)[,\s!.;:\-\u2014]+)*"
# Audit #93A P0-11 + #94A P0-01: Exact shared urgent/polite/modal/directive emergency STOP grammar
# matching affordance_runtime/voice.tsx and affordance_runtime/voice_bridge.py 100%!
_MOD_FILLER = r"(?:(?:please|just|now|right\s+now|actually|kindly|immediately|urgently)[,\s!.;:\-\u2014]+)*"
_MODAL_REQUEST_PREFIX = (
    r"(?:"
    rf"(?:can|could|would|will|do)\s+(?:you|we)\s+{_MOD_FILLER}"
    rf"|i(?:'?d\s+like|\s+(?:want|need|would\s+like))\s+you\s+{_MOD_FILLER}to\s+{_MOD_FILLER}"
    rf"|i\s+(?:want|need)\s+{_MOD_FILLER}to\s+{_MOD_FILLER}"
    rf"|i(?:\s+(?:said|mean|meant|told\s+you(?:\s+to)?|asked\s+you(?:\s+to)?|am\s+(?:telling|asking)\s+you\s+to)|'?m\s+(?:telling|asking)\s+you\s+to)[,\s!.;:\-\u2014]+{_MOD_FILLER}"
    rf"|(?:you(?:\s+(?:must|should|need\s+to|have\s+to|ought\s+to|gotta|better|can|could|may|will)|'?d\s+better|'?ll|'?ve\s+got\s+to)|we(?:\s+(?:must|should|need\s+to|have\s+to|can|better)|'?d\s+better)|let'?s|lets)\s+{_MOD_FILLER}"
    rf"|(?:it(?:'?s|\s+is)\s+)?time\s+to\s+{_MOD_FILLER}"
    r")"
)
_STOP_PREFIX = (
    r"(?:(?:hey|hi|hello|yo|ok|okay|please|kindly|no|whoa|woah|uh|um|just|actually|now|right\s+now|"
    r"really|seriously|oops|but|emergency|immediately|immediate|urgently|urgent|instantly)[,\s!.;:\-\u2014]+"
    rf"|{_MODAL_REQUEST_PREFIX})*"
)

# Audit #93A P0-11: Preserve negated-stop continuations ("don't stop", "do not pause") as non-emergency
# while keeping all other prohibitions ("don't click", "don't stop, don't click") and trailing stops ("don't stop, freeze") as KILL!
_NEGATED_STOP_RE = re.compile(r"\b(?:don'?t|do\s+not)\s+(?:stop|pause|halt|freeze)\b", re.IGNORECASE)


def _strip_negated_stop(norm_text: str) -> str:
    return _NEGATED_STOP_RE.sub(" ", norm_text)


_PROHIBITED_VERBS = (
    r"(?:click|press|type|drag|move|scroll|touch|act|open|close|save|delete|submit|send|run|draw|paint|edit|do|"
    r"resume|continue|unpause|start|proceed|go|restart)"
)
_MODAL_PROHIBITION_UNIT = (
    rf"(?:(?:can|could|would|will)\s+(?:you|we)\s+(?:(?:please|just|kindly|now)\s+)*not|"
    rf"(?:you|we)\s+(?:must|should|better|can|could|will|may)\s+(?:(?:please|just|really|strictly)\s+)*not|"
    rf"(?:mustn'?t|shouldn'?t|can'?t|cannot|won'?t))\s+{_PROHIBITED_VERBS}\b"
)
_STAY_PAUSED_UNIT = (
    r"(?:stay|remain|keep)\s+(?:quiet|still|paused|stopped|halted|frozen|idle|waiting|hands\s+off|"
    r"on\s+pause|in\s+quiet(?:\s+mode)?)"
)

_KILL_PROHIBITIVE_LEAD_RE = re.compile(
    rf"^{_STOP_PREFIX}(?:(?:don'?t|do\s+not)(?!\s+(?:stop|pause|halt|freeze)\b)|never(?!\s*mind\b)|(?:not|mustn'?t|shouldn'?t|can'?t|cannot|won'?t)(?=\s+{_PROHIBITED_VERBS}\b))\b",
    re.IGNORECASE,
)

_KILL_RE = re.compile(
    rf"^{_STOP_PREFIX}(?:stop|e-?stop|(?:full|hard|dead|all)\s+stop|pause|halt|freeze|hold\s+on|wait(?:\s+(?:a\s+(?:sec(?:ond)?|min(?:ute)?|moment)|up|here|there|please))?|cancel|abort|never\s*mind|mind\s+(?:stopping|pausing|halting|freezing|waiting)|(?:(?:don'?t|do\s+not)(?!\s+(?:stop|pause|halt|freeze)\b)|never(?!\s*mind\b))\s+\w+|(?:not|mustn'?t|shouldn'?t|can'?t|cannot|won'?t)\s+{_PROHIBITED_VERBS}\b)(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_QUIET_RE = re.compile(
    rf"^{_STOP_PREFIX}(?:be\s+quiet|{_STAY_PAUSED_UNIT}|quiet(?:\s+mode)?|wait\s+quietly|hold\s+still|"
    r"hands\s+off|do\s+(?:absolutely\s+)?nothing|(?:don'?t|do\s+not)\s+(?:touch|do)\s+anything|just\s+watch|stand\s*by|chill|sit\s+tight|"
    r"let\s+me\s+(?:handle\s+(?:this|it)|take\s+over)|(?:i'?ll|i\s+will|ill)\s+take\s+over|i(?:'?m|\s+am)\s+taking\s+over)(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_RESUME_LEAD_PREFIX_RE = re.compile(
    rf"^{_POLITE_PREFIX}(?:resume|continue|keep\s+going|unpause|go\s+ahead)"
    r"(?:\s+(?:now|please|it|the\s+(?:task|goal|work)))*\s+",
    re.IGNORECASE,
)
_TAKEOVER_QUIET_CLAUSE_RE = re.compile(
    rf"\b(?:{_STAY_PAUSED_UNIT}|wait\s+quietly|quiet\s+mode|stand\s*by|sit\s+tight|do\s+(?:absolutely\s+)?nothing|"
    r"let\s+me\s+(?:handle\s+(?:this|it)|take\s+over)|(?:i'?ll|i\s+will|ill)\s+take\s+over|i(?:'?m|\s+am)\s+taking\s+over)\b",
    re.IGNORECASE,
)
_INLINE_POLITE_STOP_TAIL_RE = re.compile(
    rf"(?:"
    rf"\b(?:{_MODAL_REQUEST_PREFIX}|(?:please|kindly|now|right\s+now|actually|oops|hey|no|emergency|immediately|immediate|urgently|urgent|instantly)\s+)"
    r"(?:stop(?!\s+spamming\b)|e-?stop|(?:full|hard|dead|all)\s+stop|pause|halt|freeze|hold\s+on|wait(?:\s+a\s+(?:sec(?:ond)?|min(?:ute)?|moment))?|cancel|abort|mind\s+(?:stopping|pausing|halting|freezing|waiting))"
    r"(?:\s+(?:please|right\s+now|right\s+there|at\s+once|immediately|urgently|now|already|it|that|clicking|dragging|moving|typing|everything))*"
    r"|\b(?:stop(?!\s+spamming\b)|pause|halt|freeze|hold\s+on|cancel|abort)\s+(?:right\s+now|now|immediately|at\s+once|urgently|right\s+there|already)(?:\s+please)?"
    r"|\b(?:emergency\s+(?:stop|pause|halt|abort|cancel)|e-?stop)"
    r")[.!?,]*$",
    re.IGNORECASE,
)
_MID_DRAG_STEER_RE = re.compile(
    rf"^{_POLITE_PREFIX}(?:"
    r"(?:a\s+(?:little|bit)|slightly)\s+(?:more\s+)?(?:to\s+the\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|"
    r"(?:drag|move|go|aim|pull|nudge|shift)\s+(?:it\s+)?(?:a\s+(?:little|bit)|slightly)\s+(?:more\s+)?(?:to\s+the\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|"
    r"(?:go|move|drag)\s+(?:a\s+)?(?:little|bit|much|way|slightly)?\s*(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently)|"
    r"slow\s+down|speed\s+up|closer\s+to\s+the\s+center"
    r")(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_COACH_RE = re.compile(
    rf"^{_POLITE_PREFIX}(?:"
    r"(?:go|move|click|type|drag)\s+(?:a\s+)?(?:little|bit|much|way|slightly)?\s*(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently)|"
    r"slow\s+down|speed\s+up|take\s+your\s+time|be\s+(?:more\s+)?careful|careful\b|"
    r"don'?t\s+(?:click\s+(?:so\s+(?:much|fast|often)|too\s+(?:much|fast|often)|randomly)|rush|spam)|"
    r"stop\s+spamming(?:\s+clicks?)?|"
    r"(?:less|fewer)\s+click(?:s|ing)?|only\s+click\s+once|wait\s+before\s+clicking|aim\s+(?:more\s+)?carefully|"
    r"(?:a\s+(?:little|bit)|slightly)\s+(?:more\s+)?(?:to\s+the\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|"
    r"(?:drag|move|go|aim|pull|nudge|shift)\s+(?:it\s+)?(?:a\s+(?:little|bit)|slightly)\s+(?:more\s+)?(?:to\s+the\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|"
    r"try\s+(?:again|clicking\s+once|being\s+more\s+careful)|"
    r"not\s+that\s+one|closer\s+to\s+the\s+center"
    r")(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_RESUME_RE = re.compile(
    rf"^{_POLITE_PREFIX}(?:(?:resume|continue|keep\s+going|unpause|go\s+ahead)"
    r"(?:\s+(?:now|please|it|the\s+(?:task|goal|work)))*|"
    r"(?:don'?t|do\s+not)\s+(?:stop|pause|halt|freeze)(?:\s+(?:now|yet|please))*)[.!?,]*$",
    re.IGNORECASE,
)
_TUTOR_RE = re.compile(
    r"\b(?:show\s+me\s+(?:where|how)|where\s+is\s+(?:the|that)|point\s+(?:to|at)|highlight\s+(?:the|that)|circle\s+(?:the|that))\b",
    re.IGNORECASE,
)
_PIVOT_RE = re.compile(
    r"\b(?:actually|instead|switch\s+to|forget\s+that|never\s*mind\s*,?\s*(?:open|do(?!\s+(?:not|nothing|no)\b)|go)|now\s+(?:open|switch|go|draft))\b",
    re.IGNORECASE,
)
_KILL_THEN_ACT_RE = re.compile(
    r"(?:\b(?:and|then)|,)\s+(?!don'?t\b|do\s+(?:not|nothing|no)\b|not\b|never\b|no\b|just\s+(?:wait|stop|pause|watch|hold)\b)"
    r"(?:open|click(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently|once\b))|"
    r"go(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently|ahead)\b)|"
    r"draw|type(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently)\b)|"
    r"close|run|start|launch|switch|play|"
    r"move(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently|(?:more\s+)?(?:to\s+the\s+)?(?:left|right|up|down|higher|lower))\b)|"
    r"press|create|write|draft|search|find|edit|invert|paint|save|scroll|do(?!\s+(?:not|nothing|no)\b))\b",
    re.IGNORECASE,
)
_PIVOT_AFFIRMATIVE_RE = re.compile(
    r"\b(?:actually|instead|switch\s+to|forget\s+that|never\s*mind|now)\b[^.!?;]*\b"
    r"(?!don'?t\b|do\s+(?:not|nothing|no)\b)"
    r"(?:open|click(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently|once\b))|"
    r"go(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently|ahead)\b)|"
    r"draw|type(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently)\b)|"
    r"close|run|start|launch|switch|play|"
    r"move(?!\s+(?:(?:a\s+)?(?:little|bit|much|way|slightly)\s+)?(?:slower|faster|more\s+slowly|more\s+carefully|carefully|gently|(?:more\s+)?(?:to\s+the\s+)?(?:left|right|up|down|higher|lower))\b)|"
    r"press|create|write|draft|search|find|edit|invert|paint|save|scroll|do(?!\s+(?:not|nothing|no)\b))\b",
    re.IGNORECASE,
)
# Unified prohibition target nouns (Audit #92A P0 #2: exact parity with affordance_runtime/voice.tsx!)
_NO_PROHIBITION_NOUNS = (
    r"(?:click(?:s|ing)?|typing|drag(?:s|ging)?|mov(?:e|es|ing)|"
    r"scroll(?:s|ing)?|act(?:ion)?s?|inputs?|press(?:es|ing)?|touch(?:es|ing)?)"
)
# Prohibitive/passive tail clauses that MUST keep a leading kill/wait strictly in kill/quiet (Audit #87A P0.4 + #88A P0.1 + #89A P0.1 + #90A P0.1 + #91A P0.1 + #92A P0.2)
_KILL_PROHIBITIVE_TAIL_RE = re.compile(
    r"(?:^|\b(?:and|then|actually|instead)\s+|[,;:.!?\-\u2014\s]+)"
    rf"(?:do\s+(?:absolutely\s+)?nothing|do\s+no(?:\s+more)?\b|do\s+not\b|don'?t\b|"
    rf"{_MODAL_PROHIBITION_UNIT}|"
    rf"no\s+(?:more\s+)?{_NO_PROHIBITION_NOUNS}\b|"
    r"never\s+(?!mind\b)\w+|hands\s+off\b|hold\s+still\b|stay\s+still\b|"
    r"be\s+quiet\b|stay\s+quiet\b|just\s+(?:wait|watch|stop|pause|freeze|hold\s+on|stay\s+still)\b|nothing\b)",
    re.IGNORECASE,
)
# Any non-coaching prohibition anywhere (prefix, infix, OR suffix) ALWAYS beats tutor/coach/goal (Audit #89A P0.1 + #90A P0.1 + #91A P0.1 + #92A P0.2 + #94A P0)!
_NON_COACH_PROHIBITION_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never(?!\s*mind\b))(?!\s+(?:click\s+(?:so|too)\s+(?:much|fast|often)|click\s+randomly|rush\b|spam\b))\b"
    rf"|\b{_MODAL_PROHIBITION_UNIT}"
    r"|\bdo\s+no(?:\s+more)?\b"
    rf"|\bno\s+(?:more\s+)?{_NO_PROHIBITION_NOUNS}\b",
    re.IGNORECASE,
)
# Passive / hands-off clauses anywhere (even after coaching or tutor prefixes/punctuation) MUST beat coach/tutor/goal (Audit #90A P0.1)!
_PASSIVE_HOLD_CLAUSE_RE = re.compile(
    r"\b(?:do\s+nothing|hands\s+off|hold\s+still|stay\s+still|be\s+quiet|stay\s+quiet|"
    r"just\s+(?:wait|watch|stop|pause|freeze|hold\s+on|stay\s+still))\b",
    re.IGNORECASE,
)
# Audit #91A P0.1: Complete clause-level STOP grammar applied to EVERY clause BEFORE pivot/resume/reflex classification!
# Matches polite/filler prefixes (including "please", "now", "just", "actually", "oops", "hey", "ok", "but")
# plus full STOP verbs ("stop", "pause", "halt", "freeze", "hold on", "wait", "cancel", "abort", "never mind").
# Affirmative multi-clause goals ending ", then stop." / "and then stop." / "and stop." are preserved as GOAL!
_CLAUSE_SPLIT_RE = re.compile(r"(?:[.!?;\u2014]+|,\s*|:\s+|\s+-\s+|\s+\bbut\s+)", re.IGNORECASE)
_CLAUSE_LEAD_PREFIX = _STOP_PREFIX
_CLAUSE_STOP_RE = re.compile(
    rf"^{_CLAUSE_LEAD_PREFIX}(?:"
    r"stop(?!\s+spamming\b)"
    r"|e-?stop|(?:full|hard|dead|all)\s+stop"
    r"|pause"
    r"|halt"
    r"|freeze"
    r"|hold\s+on"
    r"|wait(?!\s+(?:before\s+clicking\b|quietly\b))(?:\s+a\s+(?:sec(?:ond)?|min(?:ute)?|moment))?"
    r"|cancel"
    r"|abort"
    r"|never\s*mind"
    r"|mind\s+(?:stopping|pausing|halting|freezing|waiting)"
    r"|(?:(?:don'?t|do\s+not)(?!\s+(?:stop|pause|halt|freeze)\b)|never(?!\s*mind\b))(?!\s+(?:click\s+(?:so|too)\s+(?:much|fast|often)|click\s+randomly|rush\b|spam\b))\s+\w+"
    r")(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_CLAUSE_THEN_STOP_RE = re.compile(
    rf"^(?:and\s+)?then\s+{_CLAUSE_LEAD_PREFIX}(?:stop(?!\s+spamming\b)|pause|halt|freeze|wait(?!\s+(?:before\s+clicking\b|quietly\b))|hold\s+on|cancel|abort)(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_INLINE_AND_STOP_RE = re.compile(
    rf"\b(?:and(?:\s+then)?|then)\s+{_CLAUSE_LEAD_PREFIX}(?:stop(?!\s+spamming\b)|pause|halt|freeze|wait(?!\s+(?:before\s+clicking\b|quietly\b))|hold\s+on|cancel|abort)(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)
_AFFIRMATIVE_GOAL_VERB_RE = re.compile(
    r"\b(?:draw|sketch|paint|open|click|type|close|run|start|launch|switch|play|move|press|create|write|"
    r"draft|search|find|edit|invert|save|scroll|fill|select|drag|place|trace|color|change|pick|set|add|make|put|finish|complete)\b",
    re.IGNORECASE,
)
_STOP_CLAUSE_RE = re.compile(
    rf"(?:^|[.!?;:,\-\u2014]\s*|\bbut\s+){_CLAUSE_LEAD_PREFIX}"
    r"(?:stop(?!\s+spamming\b)|pause|halt|freeze|hold\s+on|wait(?!\s+(?:before\s+clicking\b|quietly\b))|abort|cancel|never\s*mind)(?:\b|[.!?,]*$)",
    re.IGNORECASE,
)


def _is_affirmative_goal_prefix(prefix: str) -> bool:
    """True iff prefix describes an affirmative multi-word task (NOT a bare control/resume/coach/kill command)."""
    p = prefix.strip(" .,!?;:-\u2014")
    if len(p.split()) < 2:
        return False
    if _RESUME_RE.match(p) or _KILL_RE.match(p) or _QUIET_RE.match(p) or _COACH_RE.match(p):
        return False
    if _NON_COACH_PROHIBITION_RE.search(p) or _PASSIVE_HOLD_CLAUSE_RE.search(p) or _TAKEOVER_QUIET_CLAUSE_RE.search(p):
        return False
    return bool(_AFFIRMATIVE_GOAL_VERB_RE.search(p))


def _find_emergency_stop_ends(norm: str) -> List[int]:
    """Audit #91A P0.1: Scan EVERY clause for complete STOP grammar, returning end offsets of emergency stops.

    Preserves affirmative multi-clause goals ending with `, then stop.` / `and then stop.` / `and stop.`!
    """
    stop_ends: List[int] = []
    # Split norm into (start, end, text) clauses while preserving exact offsets.
    clauses: List[Tuple[int, int, str]] = []
    pos = 0
    for m_sep in _CLAUSE_SPLIT_RE.finditer(norm):
        s_i, e_i = pos, m_sep.start()
        seg = norm[s_i:e_i]
        ltrim = len(seg) - len(seg.lstrip(" \t"))
        rtrim = len(seg) - len(seg.rstrip(" \t"))
        cl = seg.strip()
        if cl:
            clauses.append((s_i + ltrim, e_i - rtrim, cl))
        pos = m_sep.end()
    if pos <= len(norm):
        seg = norm[pos:]
        ltrim = len(seg) - len(seg.lstrip(" \t"))
        rtrim = len(seg) - len(seg.rstrip(" \t"))
        cl = seg.strip()
        if cl:
            clauses.append((pos + ltrim, len(norm) - rtrim, cl))

    for idx, (c_start, c_end, cl) in enumerate(clauses):
        m_cl = _CLAUSE_STOP_RE.match(cl)
        if m_cl:
            stop_ends.append(c_start + m_cl.end())
            continue
        # Handle ", then stop" clauses: allow ONLY as terminal task completion after an affirmative goal!
        m_then = _CLAUSE_THEN_STOP_RE.match(cl)
        if m_then:
            is_terminal_stop = bool(re.match(r"^(?:and\s+)?then\s+stop\b", cl, re.IGNORECASE))
            if not (idx > 0 and is_terminal_stop and _is_affirmative_goal_prefix(norm[:c_start])):
                stop_ends.append(c_start + m_then.end())
            continue
        # Handle inline "and stop" / "and then stop" / "and wait" inside a clause (e.g. "resume and stop" vs "draw a box and stop")
        for m_in in _INLINE_AND_STOP_RE.finditer(cl):
            prefix_here = norm[: c_start + m_in.start()]
            is_terminal_stop = bool(re.match(r"^(?:and(?:\s+then)?|then)\s+stop\b", m_in.group(0), re.IGNORECASE))
            if not (is_terminal_stop and _is_affirmative_goal_prefix(prefix_here)):
                stop_ends.append(c_start + m_in.end())
    return stop_ends
_EXPLICIT_STOP_CLICK_RE = re.compile(
    rf"^{_POLITE_PREFIX}(?:stop\s+click(?:ing)?|don'?t\s+click)(?:\s+(?:that|it|now|please|the\s+\w+|\w+))?$",
    re.IGNORECASE,
)
_SINGLE_REFLEX_MAP = {
    "up": "Press Up arrow key",
    "down": "Press Down arrow key",
    "left": "Press Left arrow key",
    "right": "Press Right arrow key",
    "enter": "Press Enter key",
    "return": "Press Enter key",
    "escape": "Press Escape key",
    "esc": "Press Escape key",
    "space": "Press Spacebar",
    "tab": "Press Tab key",
    "backspace": "Press Backspace",
    "undo": "Press Ctrl+Z to undo",
    "redo": "Press Ctrl+Shift+Z to redo",
    "save": "Press Ctrl+S to save",
    "copy": "Press Ctrl+C to copy",
    "paste": "Press Ctrl+V to paste",
    "back": "Go back (Alt+Left)",
    "refresh": "Refresh page (Ctrl+R)",
    "scroll up": "Scroll up",
    "scroll down": "Scroll down",
    "click": "Left click at current cursor position",
    "double click": "Double click at current cursor position",
    "right click": "Right click at current cursor position",
}


def is_emergency_kill(raw_text: str) -> bool:
    """True iff raw_text is an emergency stop / pause command (MUST NEVER be overridden by mode='reflex'!)."""
    routed = route_live_intent(raw_text)
    return bool(routed is not None and routed.kind == "kill")


def is_stop_or_quiet(raw_text: str) -> bool:
    """True iff raw_text is a kill/prohibition OR quiet-hold command (MUST NEVER resume VM even with mode='reflex'!)."""
    routed = route_live_intent(raw_text)
    return bool(routed is not None and routed.kind in ("kill", "quiet"))


def route_live_intent(raw_text: Any) -> Optional[RoutedIntent]:
    """Sub-millisecond streaming intent router for live voice/text control.

    Kinds:
      - "kill"   : emergency stop / pause ("stop", "pause", "stop click", "stop clicking", "don't click save")
      - "quiet"  : passive watch / quiet hold ("be quiet", "wait quietly", "hands off", "hold still")
      - "resume" : resume from pause/quiet ("resume", "continue", "keep going")
      - "tutor"  : highlight target without clicking ("show me where...")
      - "coach"  : pacing / steering feedback that NEVER overwrites root objective ("go a little slower", "don't click so much")
      - "reflex" : direct single/short arrow or shortcut reflex ("up", "left", "undo", "save")
      - "goal"   : new or pivoted task objective ("Draw a clock in GIMP", "stop clicking that and open GIMP")
    """
    t0 = time.perf_counter()
    # Audit #92A P0.2: Reject non-string inputs (e.g. ["stop"]) cleanly instead of str()-converting into a goal!
    if not isinstance(raw_text, str):
        return None
    clean = " ".join(raw_text.split()).strip()
    if not clean:
        return None
    clean_ascii = _normalize_apostrophes(clean)
    norm = clean_ascii.lower().strip(" .,!?;:")
    if not norm:
        return None
    norm_no_neg_stop = _strip_negated_stop(norm)

    # 1. Coaching phrases starting with "don't click so much/fast" or "stop spamming clicks" (checked BEFORE _KILL_RE
    #    ONLY for explicit pacing/spam coaching; "stop click", "stop clicking", "don't click save", and any non-coaching
    #    prohibition, stop clause, or hands-off/do-nothing clause like "go slower, do nothing" stay KILL!)
    clause_stop_ends = _find_emergency_stop_ends(norm)
    if (
        _COACH_RE.match(norm)
        and not _EXPLICIT_STOP_CLICK_RE.match(norm)
        and not _NON_COACH_PROHIBITION_RE.search(norm_no_neg_stop)
        and not _PASSIVE_HOLD_CLAUSE_RE.search(norm)
        and not _TAKEOVER_QUIET_CLAUSE_RE.search(norm)
        and not clause_stop_ends
        and not _INLINE_POLITE_STOP_TAIL_RE.search(norm_no_neg_stop)
        and not re.search(r"(?:\b(?:please|kindly)\s+)?\b(?:stop(?!\s+spamming\b)|pause|halt|freeze|hold\s+on|abort|cancel)(?:\s+please)?$", norm, re.IGNORECASE)
    ):
        return RoutedIntent(
            kind="coach",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # 2. QUIET_HOLD ("be quiet", "wait quietly...", "hold still", "hands off", "just watch", "can you wait quietly")
    if _QUIET_RE.match(norm):
        return RoutedIntent(
            kind="quiet",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # 2b. Audit #92A P0.2: Punctuation-free ASR resume + STOP/QUIET/PROHIBITION fail-closed check!
    #     Catches "resume please stop", "resume stop", "resume wait", "resume wait quietly",
    #     "resume I'll take over", "continue please stop", "unpause pause", "resume kindly stop",
    #     "resume I need you to stop" -> KILL/QUIET, NEVER goal/resume!
    m_res_lead = _RESUME_LEAD_PREFIX_RE.match(norm)
    if m_res_lead:
        rest_after_res = norm[m_res_lead.end():].strip(" .,!?;:-\u2014")
        if rest_after_res:
            rest_no_neg_stop = _strip_negated_stop(rest_after_res)
            if (
                _QUIET_RE.match(rest_after_res)
                or _TAKEOVER_QUIET_CLAUSE_RE.search(rest_after_res)
            ):
                return RoutedIntent(
                    kind="quiet",
                    text=clean,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            if (
                _KILL_RE.match(rest_after_res)
                or _CLAUSE_STOP_RE.match(rest_after_res)
                or _CLAUSE_THEN_STOP_RE.match(rest_after_res)
                or _NON_COACH_PROHIBITION_RE.search(rest_no_neg_stop)
                or _PASSIVE_HOLD_CLAUSE_RE.search(rest_after_res)
                or _INLINE_POLITE_STOP_TAIL_RE.search(rest_no_neg_stop)
                or _find_emergency_stop_ends(rest_after_res)
            ):
                return RoutedIntent(
                    kind="kill",
                    text=clean,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )

    # 3. Instant KILL / PAUSE / PROHIBITION BEFORE TUTOR/RESUME/REFLEX/PIVOT (Audit #89A/#90A/#91A/#92A/#93A P0-11:
    #    Complete STOP grammar applied to EVERY clause!):
    #    "resume, please stop.", "resume, wait!", "resume? stop!", "no clicks", "resume, now stop!",
    #    "can you please stop", "could you stop please", "I need you to stop", "I want you to stop clicking",
    #    "Kindly stop", "would you mind stopping", "stop and go slower", "hey! stop",
    #    "go slower, do nothing", "show me where Save is, hands off" MUST route to KILL!
    #    Only an explicit non-prohibitive, non-coaching positive mid-flight pivot AFTER the LAST stop clause
    #    ("wait, actually open GIMP", "stop clicking that and open GIMP", "stop drawing and open Chrome") routes to goal.
    m_kill = _KILL_RE.match(norm)
    if m_kill or clause_stop_ends:
        last_stop_end = max(
            [m_kill.end() if m_kill else 0] + clause_stop_ends
        )
        tail_after_stop = norm[last_stop_end:].strip(" .,!?;:-\u2014")
        tail_no_conj = re.sub(r"^(?:and|then|but)\s+", "", tail_after_stop, flags=re.IGNORECASE).strip()
        tail_is_non_goal = bool(
            tail_no_conj
            and (
                _COACH_RE.match(tail_no_conj)
                or _QUIET_RE.match(tail_no_conj)
                or _RESUME_RE.match(tail_no_conj)
                or _KILL_RE.match(tail_no_conj)
            )
        )
        has_prohibitive = (
            bool(_KILL_PROHIBITIVE_TAIL_RE.search(norm_no_neg_stop))
            or bool(_KILL_PROHIBITIVE_LEAD_RE.match(norm))
            or bool(_NON_COACH_PROHIBITION_RE.search(norm_no_neg_stop))
            or bool(_PASSIVE_HOLD_CLAUSE_RE.search(norm))
            or bool(_TAKEOVER_QUIET_CLAUSE_RE.search(norm))
        )
        has_positive_pivot = (not has_prohibitive) and (not tail_is_non_goal) and (
            bool(_KILL_THEN_ACT_RE.search(norm, pos=last_stop_end))
            or bool(_PIVOT_AFFIRMATIVE_RE.search(norm, pos=last_stop_end))
        )
        if has_positive_pivot and len(norm.split()) >= 4:
            return RoutedIntent(
                kind="goal",
                text=clean,
                is_pivot=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        return RoutedIntent(
            kind="kill",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # 3b. Non-leading / suffix prohibition, passive hands-off, or takeover/quiet clauses MUST beat TUTOR/RESUME/GOAL!
    if (
        _NON_COACH_PROHIBITION_RE.search(norm_no_neg_stop)
        or _PASSIVE_HOLD_CLAUSE_RE.search(norm)
        or _KILL_PROHIBITIVE_TAIL_RE.search(norm_no_neg_stop)
    ):
        return RoutedIntent(
            kind="kill",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if _TAKEOVER_QUIET_CLAUSE_RE.search(norm):
        return RoutedIntent(
            kind="quiet",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    # 3c. Trailing punctuation-free polite/desire STOP after coaching/non-goal prefix (e.g. "go slower please stop",
    #     "go slower kindly stop", "go slower I need you to stop")
    if _INLINE_POLITE_STOP_TAIL_RE.search(norm_no_neg_stop):
        return RoutedIntent(
            kind="kill",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # 4. TUTOR check strictly AFTER all kill/prohibition checks ("Show me where the Chrome icon is")
    if _TUTOR_RE.search(clean_ascii):
        return RoutedIntent(
            kind="tutor",
            text=clean,
            is_pivot=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if _RESUME_RE.match(norm):
        return RoutedIntent(
            kind="resume",
            text=clean,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # 5. Direct single or multi-word reflex (e.g. "up", "left", "up left", "scroll down", "undo")
    if norm in _SINGLE_REFLEX_MAP:
        return RoutedIntent(
            kind="reflex",
            text=_SINGLE_REFLEX_MAP[norm],
            reflex_tokens=(norm,),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    toks = [w.strip(".,!?") for w in norm.split() if w.strip(".,!?")]
    if 1 <= len(toks) <= 4 and all(w in ("up", "down", "left", "right") for w in toks):
        seq_str = ", then ".join(f"{w.capitalize()} arrow" for w in toks)
        return RoutedIntent(
            kind="reflex",
            text=f"Press {seq_str}",
            reflex_tokens=tuple(toks),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # 6. Multi-step goal or mid-flight pivot
    return RoutedIntent(
        kind="goal",
        text=clean,
        is_pivot=bool(_PIVOT_RE.search(clean_ascii)),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def is_mid_drag_correction(raw_text: Any) -> bool:
    """True iff raw_text is a non-prohibitive live mid-drag directional or pacing steering nudge."""
    if not isinstance(raw_text, str):
        return False
    routed = route_live_intent(raw_text)
    if routed is None or routed.kind != "coach":
        return False
    norm = _normalize_apostrophes(raw_text).strip().lower().rstrip(".!?,")
    return bool(_MID_DRAG_STEER_RE.match(norm))


def route_streaming_partial(raw_partial: Any) -> Optional[RoutedIntent]:
    """Low-latency streaming ASR partial classifier (<1 ms, zero phrase-timeout wait):
      - Emergency `kill` / `quiet` partials fire IMMEDIATELY (barge-in).
      - Live mid-drag steering nudges (`drag slightly left`, `slightly higher`, `slower`) fire IMMEDIATELY.
      - Incomplete open-ended goals (e.g. 'draw a...') wait for the final transcript.
    """
    routed = route_live_intent(raw_partial)
    if routed is None:
        return None
    if routed.kind in ("kill", "quiet"):
        return routed
    if routed.kind == "coach" and is_mid_drag_correction(raw_partial):
        return routed
    return None


class LocalStreamingASR:
    """Optional 100% local streaming audio backend (auto-detects Moonshine ONNX or faster-whisper).
    Keeps all mic audio strictly on local hardware; falls back gracefully when audio packages are absent.
    """

    def __init__(self, model_hint: str = "auto"):
        self.backend: str = "none"
        self._model = None
        self._lock = threading.Lock()
        self._init_backend(model_hint)

    def _init_backend(self, hint: str) -> None:
        if hint in ("auto", "moonshine"):
            try:
                import moonshine_onnx  # type: ignore
                self._model = moonshine_onnx
                self.backend = "moonshine_onnx"
                return
            except Exception:
                pass
        if hint in ("auto", "faster_whisper"):
            try:
                from faster_whisper import WhisperModel  # type: ignore
                self._model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
                self.backend = "faster_whisper_tiny_en"
                return
            except Exception:
                pass

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if self.backend == "none" or not wav_bytes:
            return "", 0.0
        with self._lock:
            if self.backend == "moonshine_onnx":
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
                    f.write(wav_bytes)
                    f.flush()
                    res = self._model.transcribe(f.name, "moonshine/tiny")
                    txt = " ".join(res) if isinstance(res, list) else str(res)
                    return txt.strip(), (time.perf_counter() - t0) * 1000.0
            if self.backend == "faster_whisper_tiny_en":
                audio_in: Any = io.BytesIO(wav_bytes)
                try:
                    import wave
                    import numpy as np
                    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                        nch = wf.getnchannels()
                        sw = wf.getsampwidth()
                        sr = wf.getframerate()
                        raw_pcm = wf.readframes(wf.getnframes())
                    if sw == 2 and sr == 16000:
                        arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        if nch > 1:
                            arr = arr.reshape(-1, nch).mean(axis=1)
                        audio_in = arr
                except Exception:
                    audio_in = io.BytesIO(wav_bytes)
                segs, _ = self._model.transcribe(audio_in, beam_size=1, vad_filter=True)
                txt = " ".join(s.text.strip() for s in segs).strip()
                return txt, (time.perf_counter() - t0) * 1000.0
        return "", 0.0


def _run_self_tests() -> None:
    # Emergency stop / kill tests (Audit #81 P0.1)
    for kill_phrase in (
        "stop!",
        "stop",
        "pause",
        "please stop",
        "stop click",
        "stop clicking",
        "don't click",
        "don't click save",
        "don't click that",
        # Audit #87A P0.4 regressions: prohibitive compound kills & bare "wait" MUST NEVER classify as goal!
        "stop and do nothing",
        "stop, do not click",
        "stop don't move",
        "stop, don't move",
        "stop and do not move",
        "stop and don't click anything",
        "never mind, do nothing",
        "wait",
        "wait!",
        "please wait",
        "wait and do nothing",
        # Audit #88A P0 #1 regressions: curly/smart apostrophes & ALL prohibitions MUST ALWAYS classify as kill!
        "stop, don't move and click",
        "stop, don\u2019t move and click",
        "don\u2019t click",
        "don\u2018t click",
        "don`t click",
        "don't move and click",
        "stop, do not move and click",
        "don\u2019t click save",
        "don't scroll",
        "never click",
        "do not save",
        "do not drag",
        "don't press Enter",
        "stop, actually just wait",
        "dont click and drag",
        # Audit #89A P0.1 regressions: prohibition ALWAYS beats tutor recognition (both prefix AND suffix!)
        # + leading "just"/"actually" kills!
        "do not click the point at the top",
        "don't click, show me where Save is",
        "just stop",
        "actually don't click",
        "stop, point at the button",
        "Wait, don't click it — show me where the Export button is",
        "Show me where the Chrome icon is, don't click it",
        "go slower, don't click Save",
        "click Save, actually don't click",
        # Audit #90A P0.1 regressions: prefixed/punctuated stop, "do no more clicks", coaching + "do nothing",
        # and tutor + "hands off" MUST ALWAYS route to KILL (NEVER resume VM)!
        "hey! stop",
        "stop, do no more clicks",
        "go slower, do nothing",
        "show me where Save is, hands off",
        "show me where Save is — hands off",
        "whoa! pause",
        "oops! stop",
        "go slower, hands off",
        "go slower, stop",
        "click Save — stop",
        "stop! no more clicks",
        # Audit #91A P0.1 regressions: complete STOP grammar on EVERY clause BEFORE pivot/resume/reflex!
        "resume, please stop.",
        "resume, wait!",
        "resume? stop!",
        "no clicks",
        "resume, now stop!",
        "stop and go slower",
        "resume, hold on",
        "resume, no clicks",
        "resume and stop",
        "resume, then stop.",
        "wait, actually open GIMP, stop!",
        "pause and slow down",
        "open Chrome, please wait",
        # Audit #92A P0 #2 regressions: exact TS/Python emergency kill grammar parity!
        "resume then stop",
        "resume and then stop",
        "resume then pause",
        "resume then wait",
        "oops stop",
        "oops, stop",
        "no drags",
        "no drag",
        "no dragging",
        "no actions",
        "no action",
        "no input",
        "no inputs",
        "no more actions",
        "no more inputs",
        # Audit #92A P0.2 regressions: punctuation-free ASR & polite modal STOP phrases MUST ALWAYS kill!
        "resume please stop",
        "resume stop",
        "can you please stop",
        "could you stop please",
        "would you please pause",
        "please can you stop",
        "will you wait",
        "continue please stop",
        "unpause stop",
        "go slower please stop",
        "resume, please stop",
        # Audit #93A P0-11 regressions: polite/desire emergency STOP phrasings matching TS voice.tsx 100%!
        "I need you to stop",
        "I want you to stop clicking",
        "I would like you to pause",
        "I'd like you to stop",
        "I need you to please stop",
        "I want you to kindly halt",
        "Kindly stop",
        "kindly pause",
        "please kindly stop",
        "can you kindly stop",
        "would you mind stopping",
        "would you mind pausing",
        "resume kindly stop",
        "resume I need you to stop",
        "go slower kindly stop",
        "go slower I need you to stop",
        "don't stop, don't click",
        "don't stop, freeze",
        # Audit #94A P0-01 regressions: urgent/directive/polite stop/pause phrasings MUST ALWAYS kill!
        "emergency stop",
        "emergency pause",
        "e-stop",
        "immediately stop",
        "immediately pause",
        "I said stop",
        "I said, stop!",
        "I told you to stop",
        "I'm telling you to stop",
        "you must stop",
        "you have to stop",
        "you need to stop",
        "you should pause",
        "I'd like you to pause",
        "I\u2019d like you to pause",
        "you can stop now",
        "you may stop now",
        "please stop now",
        "stop right now",
        "halt immediately",
        "pause immediately",
        "freeze right now",
        "let's stop",
        "time to stop",
        "resume emergency stop",
        "resume immediately stop",
        "resume I said stop",
        "resume you must stop",
        "resume I'd like you to pause",
        "resume you can stop now",
        "resume please stop now",
        "resume stop right now",
        "resume halt immediately",
        "go slower stop right now",
        "go slower halt immediately",
        "go slower emergency stop",
        "go slower I said stop",
        "go slower you must stop",
        "go slower I'd like you to pause",
        "go slower you can stop now",
        "don't stop, emergency stop",
        "don't stop, halt immediately",
        # Audit #94A P0 explicit non-resume / prohibition regressions:
        "Don't resume yet",
        "Do not resume until I say so",
        "You must not click",
        "You must not resume",
        "Cannot resume yet",
        "Go slower, you must not click",
    ):
        rk = route_live_intent(kill_phrase)
        assert rk and rk.kind in ("kill", "quiet") and rk.latency_ms < 5.0, (
            f"Expected kill/quiet for {kill_phrase!r}, got {rk}"
        )
        assert rk.kind == "kill", f"Expected kill for {kill_phrase!r}, got {rk}"
        assert is_emergency_kill(kill_phrase) is True
        assert is_stop_or_quiet(kill_phrase) is True

    # Quiet-hold & takeover mode tests (including Audit #92A P0.2 resume + quiet/takeover)
    for q_phrase in (
        "be quiet",
        "stay quiet",
        "wait quietly, do not click anything for 5 seconds",
        "hands off",
        "do nothing",
        "hold still",
        "just watch",
        "resume, wait quietly",
        "resume wait quietly",
        "resume, I'll take over",
        "resume I'll take over",
        "resume, let me handle this",
        "can you wait quietly",
        "could you be quiet please",
        "I need you to be quiet",
        "I want you to hold still",
        "Kindly wait quietly",
        "I'd like you to stay quiet",
        # Audit #94A P0 explicit stay-paused / remain-paused / keep-quiet regressions:
        "Stay paused until I say resume",
        "Remain paused",
        "Stay stopped",
        "Keep paused",
        "Keep quiet",
        "Remain quiet",
        "Please stay paused until I say resume",
        "Can you remain paused",
        "Resume, stay paused",
        "Go slower, stay paused",
        "Show me where Save is, stay paused",
    ):
        rq = route_live_intent(q_phrase)
        assert rq and rq.kind == "quiet", f"Expected quiet for {q_phrase!r}, got {rq}"
        assert is_stop_or_quiet(q_phrase) is True

    # Audit #92A P0.2: Non-string inputs MUST return None (never stringify ["stop"] into a goal!)
    for bad_in in (["stop"], {"text": "stop"}, 123, True, None):
        assert route_live_intent(bad_in) is None, f"Non-string {bad_in!r} was not rejected!"
    # Positive non-regression: "click the Stop button" stays a goal!
    r_stop_btn = route_live_intent("click the Stop button")
    assert r_stop_btn and r_stop_btn.kind == "goal", f"False kill on UI button: {r_stop_btn}"

    # Coaching / steering notes (MUST NOT overwrite root objective!)
    for c_phrase in (
        "go a little slower, take your time between clicks",
        "go slower",
        "slow down",
        "take your time",
        "don't click so much",
        "don't click so fast",
        "stop spamming clicks",
        "a little to the left",
        "move slightly higher",
        "drag slightly left",
        "drag a little to the right",
        "pull slightly up",
        "be more careful",
    ):
        rc = route_live_intent(c_phrase)
        assert rc and rc.kind == "coach", f"Expected coach for {c_phrase!r}, got {rc}"

    # Streaming partial barge-in & mid-drag correction checks (zero phrase-timeout wait)
    assert is_mid_drag_correction("drag slightly left") is True
    assert is_mid_drag_correction("drag slightly left, stop") is False
    p_kill = route_streaming_partial("stop")
    assert p_kill and p_kill.kind == "kill", p_kill
    p_drag = route_streaming_partial("drag slightly left")
    assert p_drag and p_drag.kind == "coach", p_drag
    p_inc = route_streaming_partial("draw a red")
    assert p_inc is None, f"Incomplete goal partial should wait for final, got {p_inc}"
    r_hand = route_live_intent("draw red hand at 3 o'clock")
    assert r_hand and r_hand.kind == "goal", r_hand

    r2 = route_live_intent("Show me where the Export button is")
    assert r2 and r2.kind == "tutor"
    r2b = route_live_intent("Show me where the Chrome icon is")
    assert r2b and r2b.kind == "tutor"
    r2c = route_live_intent("Show me where the Chrome icon is, don't click it")
    assert r2c and r2c.kind == "kill" and is_emergency_kill("Show me where the Chrome icon is, don't click it") is True
    r3 = route_live_intent("up")
    assert r3 and r3.kind == "reflex" and r3.reflex_tokens == ("up",)
    r4 = route_live_intent("up left down")
    assert r4 and r4.kind == "reflex" and r4.reflex_tokens == ("up", "left", "down")
    r5 = route_live_intent("wait, actually open GIMP and invert the colors instead")
    assert r5 and r5.kind == "goal" and r5.is_pivot is True
    r5b = route_live_intent("stop clicking that and open GIMP")
    assert r5b and r5b.kind == "goal" and r5b.is_pivot is True
    # Audit #93A P0-11: Preserve genuine pivots & negated-stop continuations ("stop drawing and open Chrome", "don't stop")!
    r5c = route_live_intent("stop drawing and open Chrome")
    assert r5c and r5c.kind == "goal" and r5c.is_pivot is True and is_emergency_kill("stop drawing and open Chrome") is False, r5c
    for keep_going_phrase in ("don't stop", "do not stop", "don't stop now", "don't pause", "please don't stop"):
        r_ns = route_live_intent(keep_going_phrase)
        assert r_ns and r_ns.kind == "resume" and is_emergency_kill(keep_going_phrase) is False and is_stop_or_quiet(keep_going_phrase) is False, (
            f"Audit #93A P0-11 FAIL: negated-stop continuation misclassified: {keep_going_phrase!r} -> {r_ns}"
        )
    r_ns_goal = route_live_intent("don't stop drawing the clock")
    assert r_ns_goal and r_ns_goal.kind == "goal" and is_emergency_kill("don't stop drawing the clock") is False, r_ns_goal
    r6 = route_live_intent("Open Chrome and go to 2048")
    assert r6 and r6.kind == "goal" and r6.is_pivot is False
    r7 = route_live_intent("Draw a clock in GIMP")
    assert r7 and r7.kind == "goal" and r7.is_pivot is False
    # Cycle-4 peer regression: multi-clause task goals ending with "then stop" / "and then stop" MUST stay goal (never kill!)
    for goal_then_stop in (
        "Draw a bold, clean analog clock showing 10:10 in GIMP, then stop cleanly once the clock circle and both hands are visibly drawn.",
        "sketch an analog clock on the canvas, then stop.",
        "paint a smiling face and then stop.",
        "draw a square box and stop.",
    ):
        rg = route_live_intent(goal_then_stop)
        assert rg and rg.kind == "goal" and is_emergency_kill(goal_then_stop) is False, (
            f"Goal-then-stop regression: {goal_then_stop!r} -> {rg}"
        )
    r8 = route_live_intent("resume")
    assert r8 and r8.kind == "resume"
    asr = LocalStreamingASR()
    assert asr.backend in ("none", "moonshine_onnx", "faster_whisper_tiny_en")
    print(f"OPENSKYDIVE_VOICE_INTENT_SELF_TESTS_PASSED! (local_asr={asr.backend})", flush=True)


if __name__ == "__main__":
    _run_self_tests()
