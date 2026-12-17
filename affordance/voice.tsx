// Lane 1: Voice / Text Intent Router (<Mount key="voice">).
// Classifies incremental transcripts (from persistent ASR/voice command machine or
// operator control events) into OpenSkydive's 7 live intents in <1 ms and delivers
// emergency interrupts (`kill`, `quiet`, `resume`, `tutor`, `reflex`) to Root with
// `priority: "immediate"` so they jump any queued tick backlog.

export const MAX_SAFE_SEQ = Number.MAX_SAFE_INTEGER - 1024;
// Reserve >= 1,048,576 monotonic follow-up sequences below MAX_SAFE_SEQ so no single
// STOP or resume jump can ever exhaust valid follow-up sequences.
export const MAX_STOP_SEQ = MAX_SAFE_SEQ - 1_048_576;
export const MAX_TAIL_SEQ_STEP = 1024;

export function isValidSeq(seq: unknown): boolean {
  return (
    typeof seq === "number" &&
    Number.isFinite(seq) &&
    Number.isSafeInteger(seq) &&
    seq > 0 &&
    seq < MAX_SAFE_SEQ
  );
}

// Audit #91A P1.3: Consistent sequence ceiling enforced identically across STOP & resume.
// Below MAX_STOP_SEQ, any safe integer in [1, MAX_STOP_SEQ] is accepted. Above MAX_STOP_SEQ
// (only reachable when lastSeq is already near MAX_STOP_SEQ), require bounded forward steps
// (<= MAX_TAIL_SEQ_STEP above lastSeq, strictly < MAX_SAFE_SEQ) so neither STOP nor
// resume(MAX_SAFE_SEQ - 1) can jump to the ceiling and permanently lock out future sequences.
export function isValidSeqForLast(seq: unknown, lastSeq: number): boolean {
  if (!isValidSeq(seq)) {
    return false;
  }
  const n = seq as number;
  const safeLast = Number.isSafeInteger(lastSeq) && lastSeq > 0 ? lastSeq : 0;
  const upperBound = Math.min(
    MAX_SAFE_SEQ - 1,
    Math.max(MAX_STOP_SEQ, safeLast + MAX_TAIL_SEQ_STEP)
  );
  return n <= upperBound;
}

export function normalizeUtterance(rawText: string): string {
  return String(rawText || "")
    .replace(/[\u2018\u2019\u02BC\u2032`]/g, "'")
    .trim();
}

const POLITE = "(?:(?:hey|hi|hello|yo|ok|okay|please|kindly|no|whoa|woah|uh|um)[,!?;.:\\-\\u2014\\s]+)*";
const STOP_FILLER =
  "(?:hey|hi|hello|yo|ok|okay|please|kindly|no|whoa|woah|uh|um|actually|just|now|right\\s+now|really|seriously|oops|but|emergency|immediately|immediate|urgently|urgent|instantly)[,!?;.:\\-\\u2014\\s]+";
// Audit #92A P0.2 + #93A P0-11 + #94A P0-01: Shared emergency STOP/QUIET grammar matching Python across ALL modes!
// Covers urgent, modal, directive, and polite stop/pause phrasings ("emergency stop", "immediately stop",
// "I said stop", "you must stop", "I'd like you to pause", "you can stop now", "please stop now",
// "stop right now", "halt immediately", "can you please stop", "could you stop please", "Kindly stop", ...).
const MOD_FILLER =
  "(?:(?:please|just|now|right\\s+now|actually|kindly|immediately|urgently)[,!?;.:\\-\\u2014\\s]+)*";
const POLITE_MODAL_UNIT =
  "(?:" +
  `(?:can|could|would|will|do)\\s+(?:you|we)\\s+${MOD_FILLER}` +
  `|i(?:'?d\\s+like|\\s+(?:want|need|would\\s+like))\\s+you\\s+${MOD_FILLER}to\\s+${MOD_FILLER}` +
  `|i\\s+(?:want|need)\\s+${MOD_FILLER}to\\s+${MOD_FILLER}` +
  `|i(?:\\s+(?:said|mean|meant|told\\s+you(?:\\s+to)?|asked\\s+you(?:\\s+to)?|am\\s+(?:telling|asking)\\s+you\\s+to)|'?m\\s+(?:telling|asking)\\s+you\\s+to)[,!?;.:\\-\\u2014\\s]+${MOD_FILLER}` +
  `|(?:you(?:\\s+(?:must|should|need\\s+to|have\\s+to|ought\\s+to|gotta|better|can|could|may|will)|'?d\\s+better|'?ll|'?ve\\s+got\\s+to)|we(?:\\s+(?:must|should|need\\s+to|have\\s+to|can|better)|'?d\\s+better)|let'?s|lets)\\s+${MOD_FILLER}` +
  `|(?:it(?:'?s|\\s+is)\\s+)?time\\s+to\\s+${MOD_FILLER}` +
  ")";
const STOP_LEAD = `(?:${STOP_FILLER}|${POLITE_MODAL_UNIT})*`;
const KILL_RE = new RegExp(
  `^${STOP_LEAD}(?:stop|e-?stop|(?:full|hard|dead|all)\\s+stop|pause|halt|freeze|hold\\s+on|wait(?:\\s+(?:a\\s+(?:sec(?:ond)?|min(?:ute)?|moment)|up|here|there|please))?|cancel|abort|never\\s*mind|mind\\s+(?:stopping|pausing|halting|freezing|waiting))(?:\\b|[.!?,]*$)`,
  "i"
);
const PROHIBITIVE_LEAD_RE = new RegExp(
  `^${STOP_LEAD}(?:don'?t|do\\s+not|never|not|mustn'?t|shouldn'?t|can'?t|cannot|won'?t)\\s+[a-z]+`,
  "i"
);
const STAY_PAUSED_UNIT =
  "(?:stay|remain|keep)\\s+(?:quiet|still|paused|stopped|halted|frozen|idle|waiting|hands\\s+off|on\\s+pause|in\\s+quiet(?:\\s+mode)?)";
const QUIET_RE = new RegExp(
  `^${STOP_LEAD}(?:be\\s+quiet|${STAY_PAUSED_UNIT}|quiet(?:\\s+mode)?|wait\\s+quietly|hold\\s+still|hands\\s+off|do\\s+(?:absolutely\\s+)?nothing|(?:don'?t|do\\s+not)\\s+(?:touch|do)\\s+anything|just\\s+watch|stand\\s*by|chill|sit\\s+tight|let\\s+me\\s+(?:handle\\s+(?:this|it)|take\\s+over)|i(?:'?ll|\\s+will)\\s+take\\s+over|ill\\s+take\\s+over|i(?:'?m|\\s+am)\\s+taking\\s+over)(?:\\b|[.!?,]*$)`,
  "i"
);
const RESUME_LEAD_RE = new RegExp(
  `^${POLITE}(?:resume|continue|keep\\s+going|unpause|go\\s+ahead)(?:\\b|[.!?,]*$)`,
  "i"
);
const RESUME_PREFIX_STRIP_RE = new RegExp(
  `^${POLITE}(?:resume|continue|keep\\s+going|unpause|go\\s+ahead)(?:\\s+(?:now|please|it|the\\s+(?:task|goal|work)))*[,!?;.:\\-\\u2014\\s]+(.+)$`,
  "i"
);
const RESUME_RE = new RegExp(
  `^${POLITE}(?:(?:resume|continue|keep\\s+going|unpause|go\\s+ahead)(?:\\s+(?:now|please|it|the\\s+(?:task|goal|work)))*|(?:don'?t|do\\s+not)\\s+(?:stop|pause|halt|freeze)(?:\\s+(?:now|yet|please))*)[.!?,]*$`,
  "i"
);
const INLINE_QUIET_OR_TAKEOVER_RE = new RegExp(
  `\\b(?:be\\s+quiet|${STAY_PAUSED_UNIT}|wait\\s+quietly|hold\\s+still|hands\\s+off|do\\s+(?:absolutely\\s+)?nothing|just\\s+watch|stand\\s*by|sit\\s+tight|let\\s+me\\s+(?:handle\\s+(?:this|it)|take\\s+over)|i(?:'?ll|\\s+will)\\s+take\\s+over|ill\\s+take\\s+over|i(?:'?m|\\s+am)\\s+taking\\s+over)\\b`,
  "i"
);
const INLINE_RESUME_STOP_WORD_RE =
  /\b(?:stop|pause|halt|freeze|hold\s+on|wait|cancel|abort|never\s*mind)\b/i;
const INLINE_POLITE_STOP_TAIL_RE = new RegExp(
  "(?:" +
  `\\b(?:${POLITE_MODAL_UNIT}|(?:please|kindly|now|right\\s+now|actually|oops|hey|no|emergency|immediately|immediate|urgently|urgent|instantly)\\s+)` +
  "(?:stop|e-?stop|(?:full|hard|dead|all)\\s+stop|pause|halt|freeze|hold\\s+on|wait(?:\\s+a\\s+(?:sec(?:ond)?|min(?:ute)?|moment))?|cancel|abort|mind\\s+(?:stopping|pausing|halting|freezing|waiting))" +
  "(?:\\s+(?:please|right\\s+now|right\\s+there|at\\s+once|immediately|urgently|now|already|it|that|clicking|dragging|moving|typing|everything))*" +
  "|\\b(?:stop|pause|halt|freeze|hold\\s+on|cancel|abort)\\s+(?:right\\s+now|now|immediately|at\\s+once|urgently|right\\s+there|already)(?:\\s+please)?" +
  "|\\b(?:emergency\\s+(?:stop|pause|halt|abort|cancel)|e-?stop)" +
  ")[.!?,]*$",
  "i"
);
const MID_DRAG_STEER_RE = new RegExp(
  `^${POLITE}(?:(?:a\\s+(?:little|bit)|slightly)\\s+(?:more\\s+)?(?:to\\s+the\\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|(?:drag|move|go|aim|pull|nudge|shift)\\s+(?:it\\s+)?(?:a\\s+(?:little|bit)|slightly)\\s+(?:more\\s+)?(?:to\\s+the\\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|(?:go|move|drag)\\s+(?:a\\s+)?(?:little|bit|much|way|slightly)?\\s*(?:slower|faster|more\\s+slowly|more\\s+carefully|carefully|gently)|slow\\s+down|speed\\s+up|closer\\s+to\\s+the\\s+center)(?:\\b|[.!?,]*$)`,
  "i"
);
const COACH_RE = new RegExp(
  `^${POLITE}(?:(?:go|move|click|type|drag)\\s+(?:a\\s+)?(?:little|bit|much|way|slightly)?\\s*(?:slower|faster|more\\s+slowly|more\\s+carefully|carefully|gently)|slow\\s+down|speed\\s+up|take\\s+your\\s+time|be\\s+(?:more\\s+)?careful|careful\\b|don'?t\\s+(?:click\\s+(?:so|too)\\s+(?:much|fast|often)|rush|spam)|only\\s+click\\s+once|aim\\s+(?:more\\s+)?carefully|(?:a\\s+(?:little|bit)|slightly)\\s+(?:more\\s+)?(?:to\\s+the\\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|(?:drag|move|go|aim|pull|nudge|shift)\\s+(?:it\\s+)?(?:a\\s+(?:little|bit)|slightly)\\s+(?:more\\s+)?(?:to\\s+the\\s+)?(?:left|right|up|down|higher|lower|closer|farther|further)|closer\\s+to\\s+the\\s+center|(?:just\\s+)?coach\\s+me)(?:\\b|[.!?,]*$)`,
  "i"
);
const PURE_NEGATED_COACH_RE = new RegExp(
  `^${POLITE}don'?t\\s+(?:click\\s+(?:so|too)\\s+(?:much|fast|often)|rush|spam)[.!?,]*$`,
  "i"
);
const TUTOR_RE = /\b(?:show\s+me\s+(?:where|how)|where\s+is\s+(?:the|that)|point\s+(?:to|at)|highlight\s+(?:the|that)|circle\s+(?:the|that))\b/i;
const PIVOT_RE = /\b(?:actually|instead|switch\s+to|forget\s+that|now\s+(?:open|switch|go|draft))\b/i;
const NEVERMIND_PIVOT_RE = /\bnever\s*mind\s*,?\s*(?:open|go|do\s+\S)/i;
const NEGATED_DO_RE = /\bdo\s+(?:not|n't|nothing|no)\b/i;
// Audit #92A P0 #2 + #94A: Unified prohibition nouns & modal prohibitions matching voice_intent_stream.py 100%!
const EXPLICIT_PROHIBITION_RE =
  /\b(?:don'?t|do\s+(?:not|n't|(?:absolutely\s+)?nothing|no)|(?:(?:can|could|would|will)\s+(?:you|we)\s+(?:(?:please|just|kindly|now)\s+)*not|(?:you|we)\s+(?:must|should|better|can|could|will|may)\s+(?:(?:please|just|really|strictly)\s+)*not|(?:mustn'?t|shouldn'?t|can'?t|cannot|won'?t))\s+(?:click|press|type|drag|move|scroll|touch|act|open|close|save|delete|submit|send|run|draw|paint|edit|do|resume|continue|unpause|start|proceed|go|restart)\b|no\s+(?:more\s+)?(?:click(?:s|ing)?|typing|drag(?:s|ging)?|mov(?:e|es|ing)|scroll(?:s|ing)?|act(?:ion)?s?|inputs?|press(?:es|ing)?|touch(?:es|ing)?)|hands\s+off)\b/i;
const AFFIRMATIVE_GOAL_VERB_RE =
  /\b(?:draw|sketch|paint|open|click|type|close|run|start|launch|switch|play|move|press|create|write|draft|search|find|edit|invert|save|scroll|fill|select|drag|place|trace|color|change|pick|set|add|make|put|finish|complete)\b/i;

// Audit #93A P0-11: Preserve negated-stop continuations ("don't stop", "do not pause")
// as non-emergency intents while still treating any other prohibition ("don't click",
// "don't stop, don't click") or trailing stop ("don't stop, freeze") as emergency KILL!
const NEGATED_STOP_RE = /\b(?:don'?t|do\s+not)\s+(?:stop|pause|halt|freeze)\b/gi;

function stripNegatedStop(normText: string): string {
  return normText.replace(NEGATED_STOP_RE, " ");
}

function hasProhibition(normText: string): boolean {
  const scrubbed = stripNegatedStop(normText);
  if (EXPLICIT_PROHIBITION_RE.test(scrubbed)) return true;
  const matches = scrubbed.match(/\bnever\s+[a-z]+/gi);
  if (matches) {
    for (const m of matches) {
      const parts = m.trim().split(/\s+/);
      if (parts.length >= 2 && parts[1].toLowerCase() !== "mind") {
        return true;
      }
    }
  }
  return false;
}

// Compound stop-then-act guard (Rust regex compatible — no lookahead):
// a trailing clause after `and|then|,|!|;` only upgrades a stop/wait phrase into a pivot
// `goal` when it is an AFFIRMATIVE action (never negated `do nothing` / `do not ...` /
// `don't ...` / `dont ...` / `never <verb>` — including compound prohibitions like
// "stop, don't move and click" or "dont click and drag" — and never another stop/quiet/wait
// verb like "stop, actually just wait").
const NEGATED_OR_STOP_CLAUSE_RE =
  /^\s*(?:(?:actually|instead|please|now|just)\s+)*(?:do\s+(?:not|n't|nothing|no)\b|no\s+more\b|don'?t\b|never\b|not\b|nothing\b|no\b|stop\b|pause\b|halt\b|freeze\b|wait\b|hold\b|stay\b|remain\b|keep\s+(?:paused|stopped|halted|frozen|quiet|still|idle|waiting)\b|be\s+quiet\b|quiet\b|chill\b|stand\s*by\b|sit\s+tight\b|hands\s+off\b|watch\b|let\s+me\b)/i;
const AFFIRMATIVE_ACTION_CLAUSE_RE =
  /^\s*(?:(?:actually|instead|please|now|just)\s+)*(?:open|click|go|draw|type|close|run|start|launch|switch|play|move|press|create|write|save|select|drag|scroll|search|find|navigate)\b/i;
const AFFIRMATIVE_DO_CLAUSE_RE = /^\s*(?:(?:actually|instead|please|now|just)\s+)*do\s+\S/i;

function classifyClauseStopOrQuiet(clause: string): "kill" | "quiet" | null {
  const c = clause.trim();
  if (!c) return null;
  if (QUIET_RE.test(c)) return "quiet";
  if (KILL_RE.test(c)) return "kill";
  if (
    (PROHIBITIVE_LEAD_RE.test(c) || hasProhibition(c)) &&
    hasProhibition(c) &&
    !PURE_NEGATED_COACH_RE.test(c)
  ) {
    return "kill";
  }
  return null;
}

function isAffirmativeGoalPrefix(prefix: string): boolean {
  const p = prefix.replace(/^[\s.,!?;:\-\u2014]+|[\s.,!?;:\-\u2014]+$/g, "");
  const words = p ? p.split(/\s+/) : [];
  if (words.length < 2) return false;
  if (
    RESUME_LEAD_RE.test(p) ||
    KILL_RE.test(p) ||
    QUIET_RE.test(p) ||
    COACH_RE.test(p) ||
    TUTOR_RE.test(p)
  ) {
    return false;
  }
  if (hasProhibition(p)) return false;
  return AFFIRMATIVE_GOAL_VERB_RE.test(p);
}

function classifyTrailingStopOrQuietClause(normText: string): "kill" | "quiet" | null {
  // Audit #91A P0.1 + #92A P0.2: Match Python fail-closed STOP/QUIET/TAKEOVER/PROHIBITION grammar:
  //   - Scan EVERY punctuation/`but`-separated clause AND every inline `and`/`then`/`and then`
  //     junction AND punctuation-free resume+stop/quiet/takeover and polite modal tails BEFORE
  //     resume/coach/tutor/reflex/goal!
  //   - Preserve affirmative multi-word task-completion endings (", then stop.", "and then stop.",
  //     "and stop.") ONLY when the prefix is a genuine affirmative multi-word goal (NOT resume,
  //     coach, tutor, single-word reflex, or prohibition).
  //   - Thus "resume please stop", "resume stop", "can you please stop", "could you stop please",
  //     "resume then stop", "resume, wait quietly", "resume, I'll take over", "no drag",
  //     "resume, please stop" ALWAYS fail closed to kill/quiet (never resume or goal)!
  const sepRe = /(?:\bbut\b|[,!?.;:\-\u2014])+/gi;
  const clauses: { start: number; text: string }[] = [];
  let lastIdx = 0;
  let m: RegExpExecArray | null;
  while ((m = sepRe.exec(normText)) !== null) {
    const seg = normText.slice(lastIdx, m.index);
    const trimmed = seg.trim();
    if (trimmed) {
      const leadWs = seg.length - seg.trimStart().length;
      clauses.push({ start: lastIdx + leadWs, text: trimmed });
    }
    lastIdx = sepRe.lastIndex;
  }
  if (lastIdx <= normText.length) {
    const seg = normText.slice(lastIdx);
    const trimmed = seg.trim();
    if (trimmed) {
      const leadWs = seg.length - seg.trimStart().length;
      clauses.push({ start: lastIdx + leadWs, text: trimmed });
    }
  }

  let foundQuiet = false;
  for (let i = 1; i < clauses.length; i++) {
    const cl = clauses[i];
    const directRes = classifyClauseStopOrQuiet(cl.text);
    if (directRes === "kill") return "kill";
    if (directRes === "quiet") foundQuiet = true;

    if (/^(?:and\s+)?then\b/i.test(cl.text)) {
      const rest = cl.text.replace(/^(?:and\s+)?then\b\s*/i, "").trim();
      const thenRes = classifyClauseStopOrQuiet(rest);
      if (thenRes !== null) {
        const isTerminalStop =
          thenRes === "kill" &&
          /^stop\b/i.test(rest) &&
          !hasProhibition(rest) &&
          isAffirmativeGoalPrefix(normText.slice(0, cl.start));
        if (!isTerminalStop) {
          if (thenRes === "kill") return "kill";
          foundQuiet = true;
        }
      }
    }
  }

  // Scan inline `and` / `and then` / `then` junctions inside any clause (e.g. "resume then stop",
  // "resume and stop", "go slower then pause") while preserving affirmative goal-then-stop!
  const conjRe = /\b(?:and(?:\s+then)?|then)\b/gi;
  let cm: RegExpExecArray | null;
  while ((cm = conjRe.exec(normText)) !== null) {
    const prefix = normText.slice(0, cm.index);
    const restFull = normText.slice(conjRe.lastIndex).trim();
    if (!restFull) continue;
    const firstSub = restFull.split(/[,!?.;:\-\u2014]/)[0].trim();
    const candidate = firstSub || restFull;
    const conjRes = classifyClauseStopOrQuiet(candidate);
    if (conjRes !== null) {
      const isTerminalStop =
        conjRes === "kill" &&
        /^stop\b/i.test(candidate) &&
        !hasProhibition(candidate) &&
        isAffirmativeGoalPrefix(prefix);
      if (!isTerminalStop) {
        if (conjRes === "kill") return "kill";
        foundQuiet = true;
      }
    }
  }

  // Audit #92A P0.2: Punctuation-free ASR resume + stop/quiet/takeover fail-closed check
  // ("resume please stop", "resume stop", "resume wait quietly", "resume I'll take over").
  const resMatch = RESUME_PREFIX_STRIP_RE.exec(normText);
  if (resMatch && resMatch[1]) {
    const tail = resMatch[1].trim();
    const tailRes = classifyClauseStopOrQuiet(tail);
    if (tailRes === "kill") return "kill";
    if (tailRes === "quiet") foundQuiet = true;
    if (INLINE_RESUME_STOP_WORD_RE.test(stripNegatedStop(tail))) {
      if (
        !foundQuiet ||
        /\b(?:stop|pause|halt|freeze|hold\s+on|cancel|abort|never\s*mind)\b/i.test(stripNegatedStop(tail))
      ) {
        return "kill";
      }
    }
    if (INLINE_QUIET_OR_TAKEOVER_RE.test(tail)) {
      foundQuiet = true;
    }
  }

  // Audit #92A P0.2 + #94A P0-01: Punctuation-free polite/urgent/terminal STOP or inline quiet/takeover anywhere
  // (scrub negated-stop continuations like "don't stop now" first so they stay `resume`).
  if (INLINE_POLITE_STOP_TAIL_RE.test(stripNegatedStop(normText))) {
    return "kill";
  }
  if (INLINE_QUIET_OR_TAKEOVER_RE.test(normText)) {
    foundQuiet = true;
  }

  return foundQuiet ? "quiet" : null;
}

function hasAffirmativePivotClause(normText: string): boolean {
  // Any prohibition ("don't ...", "dont ...", "do not ...", "do nothing", "do no more ...",
  // "no clicks", "never <verb>") or trailing stop/quiet clause MUST stay `kill` — never treat a
  // negated or coaching/tutor tail (e.g. "stop and go slower", "stop, don't move and click",
  // "stop, do no more clicks", "dont click and drag") as an affirmative pivot!
  if (hasProhibition(normText)) return false;
  if (classifyTrailingStopOrQuietClause(normText) !== null) return false;
  const parts = normText.split(/(?:\b(?:and|or|then|but)\b|[,!?.;:])+/i);
  if (parts.length < 2) return false;
  for (let i = 1; i < parts.length; i++) {
    const clause = parts[i].trim();
    if (!clause) continue;
    if (NEGATED_OR_STOP_CLAUSE_RE.test(clause)) continue;
    if (COACH_RE.test(clause) || TUTOR_RE.test(clause)) continue;
    if (AFFIRMATIVE_ACTION_CLAUSE_RE.test(clause)) return true;
    if (AFFIRMATIVE_DO_CLAUSE_RE.test(clause) && !NEGATED_DO_RE.test(clause)) return true;
  }
  return false;
}

const REFLEX_MAP: Record<string, string> = {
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
};

export function classifyIntent(rawText: unknown) {
  if (typeof rawText !== "string") return null;
  const text = rawText.trim();
  if (!text) return null;
  // Fast-path for bare emergency kill commands (<0.05 ms even under heavy CPU load)
  if (/^(?:stop|e-?stop|pause|halt|freeze|cancel|abort)[!.,?]*$/i.test(text)) {
    return { kind: "kill", text, is_pivot: false, urgent: true };
  }
  const normText = normalizeUtterance(text);
  const norm = normText.toLowerCase().replace(/[.!?,]+$/, "").trim();

  // Audit #90A/#91A/#92A P0.2: Compute trailing/inline STOP/QUIET/TAKEOVER first so pure quiet
  // phrases ("wait quietly", "hands off", "I'll take over") stay `quiet` while any trailing kill
  // ("wait quietly, stop") or leading kill without affirmative pivot stays `kill`.
  const trailingStopOrQuiet = classifyTrailingStopOrQuietClause(normText);

  if (QUIET_RE.test(normText) && trailingStopOrQuiet !== "kill") {
    return { kind: "quiet", text, is_pivot: false, urgent: true };
  }
  // Emergency kill has top precedence unless followed by an explicit affirmative action pivot.
  // Negated/prohibition/quiet/coaching tails ("stop and do nothing", "stop and go slower",
  // "stop, don't move and click", "stop, actually just wait", "stop and don't touch anything",
  // "stop! wait") ALWAYS stay `kill`.
  if (KILL_RE.test(normText) && !hasAffirmativePivotClause(normText)) {
    return { kind: "kill", text, is_pivot: false, urgent: true };
  }
  if (trailingStopOrQuiet !== null) {
    return { kind: trailingStopOrQuiet, text, is_pivot: false, urgent: true };
  }
  // Audit #89A/#90A/#91A P0.1: Explicit prohibitions MUST ALWAYS take precedence over tutor/coach/reflex
  // (e.g. "no clicks", "do not click the point at the top", "don't click, just coach me",
  // "don't click, show me where Save is", "actually don't click", "stop, do no more clicks",
  // "don't scroll", "never click", "do not save", "do not drag", "don't press Enter", "dont click and drag")!
  if (
    (PROHIBITIVE_LEAD_RE.test(normText) || hasProhibition(normText)) &&
    hasProhibition(normText) &&
    !PURE_NEGATED_COACH_RE.test(normText)
  ) {
    return { kind: "kill", text, is_pivot: false, urgent: true };
  }
  if (TUTOR_RE.test(normText)) {
    return { kind: "tutor", text, is_pivot: false, urgent: true };
  }
  if (COACH_RE.test(normText)) {
    const midDrag = MID_DRAG_STEER_RE.test(normText);
    return {
      kind: "coach",
      text,
      is_pivot: false,
      urgent: midDrag,
      mid_drag_correction: midDrag,
    };
  }
  if (RESUME_RE.test(normText)) {
    return { kind: "resume", text, is_pivot: false, urgent: true };
  }
  const reflexText = REFLEX_MAP[norm];
  if (typeof reflexText === "string") {
    return {
      kind: "reflex",
      text: reflexText,
      raw: text,
      is_pivot: false,
      urgent: true,
    };
  }
  const isPivot =
    PIVOT_RE.test(normText) ||
    (NEVERMIND_PIVOT_RE.test(normText) && !NEGATED_DO_RE.test(normText)) ||
    hasAffirmativePivotClause(normText);
  return {
    kind: "goal",
    text,
    is_pivot: isPivot,
    urgent: isPivot,
  };
}

export function classifyStopOrProhibition(rawText: unknown): "kill" | "quiet" | null {
  if (typeof rawText !== "string") return null;
  const c = classifyIntent(rawText);
  if (c !== null && (c.kind === "kill" || c.kind === "quiet")) {
    return c.kind;
  }
  return null;
}

export function isStopOrProhibition(rawText: unknown): boolean {
  return classifyStopOrProhibition(rawText) !== null;
}

export function resolveIntentWithMode(
  rawText: unknown,
  mode?: string,
  forcedKind?: string,
  emergency?: boolean
) {
  // Audit #91A P1.4: Strictly reject non-string text (null, arrays, objects, numbers)
  // BEFORE routing — NEVER stringify `["stop"]` or `{}` into an executable goal!
  if (rawText !== undefined && typeof rawText !== "string") {
    return null;
  }
  const text = typeof rawText === "string" ? rawText.trim() : "";
  // Audit #90A P0.1 + #94A P0-02: Explicit forced_kind="kill"/"quiet" OR emergency===true ALWAYS
  // enforces emergency STOP/QUIET — even when text="resume", mode="reflex", or forced_kind="resume"!
  if (forcedKind === "kill" || forcedKind === "quiet") {
    return {
      kind: forcedKind,
      text: text || forcedKind,
      is_pivot: false,
      urgent: true,
    };
  }
  if (emergency === true) {
    const textEmergency = text ? classifyStopOrProhibition(text) : null;
    const resolvedEmergencyKind: "kill" | "quiet" = textEmergency === "quiet" ? "quiet" : "kill";
    return {
      kind: resolvedEmergencyKind,
      text: text || resolvedEmergencyKind,
      is_pivot: false,
      urgent: true,
    };
  }
  if (rawText === undefined) {
    return null;
  }
  // Audit #88A/#90A/#91A P0.1: ALWAYS run stop/prohibition classification FIRST — even when
  // mode === "reflex" or forced_kind === "reflex" is explicitly requested!
  const classified = classifyIntent(text);
  if (classified && (classified.kind === "kill" || classified.kind === "quiet")) {
    return classified;
  }
  // Audit #91A P0.1: Tutor/coaching requests MUST NEVER be converted into executable reflexes!
  if (
    classified &&
    (classified.kind === "tutor" || classified.kind === "coach") &&
    (mode === "reflex" || forcedKind === "reflex")
  ) {
    return classified;
  }
  if (forcedKind) {
    return {
      kind: forcedKind,
      text: text || forcedKind,
      is_pivot: forcedKind === "goal",
      urgent:
        forcedKind === "resume" ||
        forcedKind === "tutor" ||
        forcedKind === "reflex",
    };
  }
  if (mode === "reflex") {
    if (!text) return null;
    if (classified && classified.kind === "reflex") {
      return classified;
    }
    return {
      kind: "reflex",
      text,
      raw: text,
      is_pivot: false,
      urgent: true,
    };
  }
  return classified;
}

export function VoiceLane({ rootId = "root" }: { rootId?: string }) {
  const [routedCount, setRoutedCount] = useState(0, "routedCount");
  const [lastKind, setLastKind] = useState("none", "lastKind");
  const [partialsHandled, setPartialsHandled] = useState(0, "partialsHandled");

  const handleUtterance = async (
    p: {
      text?: unknown;
      seq?: unknown;
      source?: string;
      forced_kind?: string;
      emergency?: boolean;
      mode?: string;
      is_partial?: boolean;
      utterance_id?: string;
      point?: unknown;
      drag_to?: unknown;
      path?: unknown;
      until?: unknown;
    },
    forcePartial = false
  ) => {
    // Audit #91A P1.4 + #94A P0-02: Strictly reject non-string `text` (null, arrays, objects, numbers)
    // BEFORE routing! Allow omitted text only for explicit kill/quiet/emergency interrupts.
    if (!p || typeof p !== "object") return;
    const isExplicitEmergency = p.emergency === true;
    const isPartial = forcePartial || p.is_partial === true;
    if (
      typeof p.text !== "string" &&
      !(
        p.text === undefined &&
        (isExplicitEmergency || p.forced_kind === "kill" || p.forced_kind === "quiet")
      )
    ) {
      return;
    }
    const intent = resolveIntentWithMode(p.text, p.mode, p.forced_kind, isExplicitEmergency);
    if (!intent) return;

    // Affordance #34 continuous streaming voice partials:
    //   - Emergency `kill` / `quiet` partials fire IMMEDIATELY (barge-in, zero phrase timeout!)
    //   - Mid-drag steering nudges (`drag slightly left`, `slightly higher`, `slower`) fire
    //     IMMEDIATELY with `coalesce: "voice_correction"` so they adjust trajectory mid-stroke!
    //   - Incomplete open-ended goal partials wait for the final transcript.
    const isMidDrag = Boolean((intent as Record<string, unknown>).mid_drag_correction);
    if (isPartial) {
      if (intent.kind !== "kill" && intent.kind !== "quiet" && !isMidDrag) {
        return;
      }
      setPartialsHandled(n => n + 1);
    }

    // Audit #89A P1.2: NEVER manufacture a synthetic monotonic seq (e.g. seq 121 for a
    // missing-sequence resume after STOP 120). Forward p.seq verbatim when supplied so Root
    // enforces missing_seq (409), stale_seq (409), and invalid_seq (400) strictly.
    const payload: Record<string, unknown> = {
      ...intent,
      source: p.source || (isPartial ? "voice_partial" : "voice"),
      barge_in: Boolean(
        intent.kind === "kill" ||
          intent.kind === "quiet" ||
          isMidDrag ||
          intent.is_pivot ||
          p.source === "voice_stream"
      ),
    };
    if (isPartial) payload.is_partial = true;
    if (typeof p.utterance_id === "string" && p.utterance_id) payload.utterance_id = p.utterance_id;
    if (p.seq !== undefined) payload.seq = p.seq;
    if (p.mode !== undefined) payload.mode = p.mode;
    if (isExplicitEmergency) {
      payload.emergency = true;
      payload.forced_kind = intent.kind;
    } else if (p.forced_kind !== undefined) {
      payload.forced_kind = p.forced_kind;
    }
    if (p.point !== undefined) payload.point = p.point;
    if (p.drag_to !== undefined) payload.drag_to = p.drag_to;
    if (p.path !== undefined) payload.path = p.path;
    if (p.until !== undefined) payload.until = p.until;

    const opts = isMidDrag
      ? { event: "voice_intent", priority: "immediate" as const, coalesce: "voice_correction" }
      : intent.urgent || payload.barge_in
        ? { event: "voice_intent", priority: "immediate" as const }
        : { event: "voice_intent" };
    await harness.send(rootId, payload, opts);
    setRoutedCount(n => n + 1);
    setLastKind(isMidDrag ? "mid_drag_correction" : intent.kind);
  };

  useEvent("transcript", p => handleUtterance(p, false));
  useEvent("transcript_partial", p => handleUtterance(p, true));
  useEvent("voice_text", p => handleUtterance(p, false));

  return <text>{`voice_lane routed=${routedCount} partials=${partialsHandled} last=${lastKind}`}</text>;
}
