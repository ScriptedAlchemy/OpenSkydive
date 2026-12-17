// Lane 3: Fast Motor (<Mount key="motor" model="lumine2" machines={["vm"]}>).
// Closed-loop visual keyboard+mouse motor (~4-5 Hz tick ceiling before inference;
// ~2.5-3.5 Hz live effective cadence with ~120-132 ms sync motor chunk + inference + capture):
//   - Native binary JPEG fetch via Affordance `http` machine (`responseEncoding: "data_url"`)
//   - Lumine-2 native `syntax: "lumine"` action parsing & exact KV-cache prefix appends
//   - Strict 6-slice validation matching `official/client/lumine2_client/model/action_protocol.py`
//   - Exact 6-slice normalized `POST /act` ({slices, mouse_scale: 1.5, slice_s: 0.022, sync: true,
//     control_gen}) matching live `in_vm_stream_agent.py` with fail-closed `stale_gen` & ack checks
//   - Bounded context window rollover (`maxMotorTurns=12`, always well below 32,768 tokens),
//     failed-model-call rollback, and static system/initial prefix for exact KV-cache appends
//   - Live ref-backed control guards (eliminates stale-closure autoTickMs ticks) + live VM
//     `POST /pause`, `POST /release_held`, and `POST /resume` carrying `control_gen` & `min_control_gen`

import "./motor.tss";
import { ModelContext } from "@affordance/lib/model.tsx";
import { useLog } from "@affordance/lib/log.tsx";
import { Tool } from "@affordance/lib/tool.tsx";
import { createFetch } from "@affordance/lib/http.tsx";

const LUMINE2_SYSTEM_PROMPT = [
  "You are an experienced PC user with advanced keyboard and mouse skills.",
  "You receive consecutive desktop images sampled at 200 ms intervals, along with your executed actions.",
  "Plan the next 200 ms of input as 6 time slices spaced 33 ms apart.",
  "Output format: <|action_start|>dx dy wheel<|action_sep|> k1<|action_sep|> k2<|action_sep|> k3<|action_sep|> k4<|action_sep|> k5<|action_sep|> k6<|action_end|>",
  "When reasoning is necessary, prefix with <|thought_start|>...<|thought_end|>.",
  "Use LB/RB/MB for mouse buttons.",
].join("\n");

// The prompt the motor was trained with, byte-identical to openskydive/system_prompt.txt
// (tests/test_runtime_prompt.py holds the two together). `<instruction>` is replaced by
// the objective. The SASH lane uses this one: with the short prompt above the motor
// repeats a click on every tick, while with the trained prompt it clicks once and then
// holds still.
export const TRAINED_MOTOR_SYSTEM_PROMPT =
  "You are an experienced PC user with advanced keyboard and mouse skills. You understand desktop interfaces, applications, and timing, quickly identify relevant information in real-time screen images, and make precise decisions based on the current objective.\n\nYou receive consecutive historical images sampled at 200 ms intervals, along with their corresponding executed actions. Use the historical images, historical actions, current image, and current objective to plan the next 200 ms of input. Each action contains 6 time slices spaced 33 ms apart; the input for each slice remains active for 33 ms until the next slice begins.\n\nYou have two operating modes:\n\n1. Instant mode\n- Always output actions only.\n- Do not output any reasoning.\n\n2. Adaptive Thinking mode\n- Output actions only by default.\n- Output reasoning only when the situation changes significantly, the previous strategy no longer applies, or you need to reassess the objective or adjust your tactics.\n- If the previous strategy still applies, the objective has not changed, and the image provides no significant new information, output actions directly without reasoning.\n- Whenever you output reasoning, you must also output actions.\n\n**Output format**\n- In Instant mode, or when reasoning is unnecessary in Adaptive Thinking mode:\n<|action_start|>dx dy wheel<|action_sep|> k1 k2 k3<|action_sep|> k4 k5<|action_sep|> k6<|action_sep|> k7<|action_sep|> k8<|action_sep|> k9 k10<|action_end|>\n\n- When reasoning is necessary in Adaptive Thinking mode:\n<|thought_start|>reasoning text<|thought_end|><|action_start|>dx dy wheel<|action_sep|> k1 k2 k3<|action_sep|> k4 k5<|action_sep|> k6<|action_sep|> k7<|action_sep|> k8<|action_sep|> k9 k10<|action_end|>\n\n**Instructions**\n1. Always output keyboard and mouse actions inside <|action_start|> and <|action_end|>.\n2. In Adaptive Thinking mode, output reasoning only when necessary, inside <|thought_start|> and <|thought_end|>.\n3. Mouse movement: first specify the relative displacement dx, dy and the scroll amount wheel.\n- dx>0 moves the mouse right; dx<0 moves it left.\n- dy>0 moves the mouse down; dy<0 moves it up.\n- wheel>0 scrolls up; wheel<0 scrolls down.\n4. Key sequence: after the mouse movement, provide exactly 6 groups of keys, each covering 33 ms.\n- Separate multiple keys within a group with spaces.\n- Separate groups with <|action_sep|>.\n- If a group has no keys, leave it empty but retain <|action_sep|>.\n5. Use key names exactly as listed under \"Valid key names\" below.\n6. Output only a single string in the required format, with no line breaks, explanations, or quotation marks.\n\n**Valid key names**\n- Mouse buttons: LB RB MB\n- Number keys: Zero One Two Three Four Five Six Seven Eight Nine\n- Letter keys: A B C D E F G H I J K L M N O P Q R S T U V W X Y Z\n- Function keys: F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12\n- Control keys: Caps Esc Alt Ctrl Shift RAlt RCtrl RShift Space Tab Backspace Enter\n- Screenshot key: PrintScreen\n- Editing keys: Insert Delete\n- Navigation keys: Home End PageUp PageDown Left Up Right Down\n- Symbol keys: ; = , - . / ` [ \\ ] '\n\n**Key constraints**\n- Alt, Ctrl, and Shift mean the left Alt, Ctrl, and Shift keys; RAlt, RCtrl, and RShift mean their right-side counterparts.\n- Use English names for number keys: output One for 1 and Two for 2; do not output literal 1/2/3/4 as key names.\n- Use LB/RB/MB for the left, right, and middle mouse buttons respectively; do not output LMB/RMB/MMB.\n- Do not output any key name outside the valid key list.\n\n**Current environment**\nUbuntu Linux Desktop (1280x720 view of 1920x1080 screen)\n\n**Basic desktop controls**\n- Move the visible cursor with relative dx, dy to hover over buttons, menus, tabs, or text fields.\n- Left click: press LB for 1-2 slices; double-click: LB, empty slice, LB; right click: RB.\n- Scroll: wheel>0 up, wheel<0 down.\n- Typing & shortcuts: press letter/number/symbol keys or hold Ctrl/Shift/Alt with another key (e.g. Ctrl S to save, Ctrl L for browser address bar, Enter to confirm).\n\n**Operating mode**\nAdaptive Thinking\n\n**Overall objective**\n<instruction>\n";
const TRAINED_MOTOR_PROMPT_SLOT = "<instruction>";

// Static index-0 turn: NEVER interpolate mutable objectives/directives here so KV-cache
// prefix reuse stays 100% intact across dynamic goal updates until intentional rollover.
const MOTOR_STATIC_INTRO = {
  kind: "input" as const,
  content:
    "Desktop motor session active. Follow the latest Objective, Directive, and spatial target appended with each frame.",
};

const NUM_ACTION_SLICES = 6;
const DEFAULT_MOUSE_SCALE = 1.5;
// Aligned with `skydive_engine.py` (`6 x 20-22 ms = 120-132 ms` smooth sync chunk):
// avoids inflating motor chunk duration to 240 ms while staying smooth in XTest/PyAutoGUI.
const DEFAULT_SLICE_S = 0.022;
const MAX_MOUSE_DELTA = 10000;
const MAX_WHEEL_DELTA = 120;

// Canonical key mapping matching `official/client/lumine2_client/model/action_protocol.py`
// and `open_skydive/in_vm_stream_agent.py` strictly (case-insensitive on names & canonical values).
const KEY_FORMAT_MAP: Record<string, string> = {
  lb: "LMB",
  lmb: "LMB",
  rb: "RMB",
  rmb: "RMB",
  mb: "MMB",
  mmb: "MMB",
  zero: "0",
  one: "1",
  two: "2",
  three: "3",
  four: "4",
  five: "5",
  six: "6",
  seven: "7",
  eight: "8",
  nine: "9",
  caps: "capslock",
  capslock: "capslock",
  esc: "esc",
  escape: "esc",
  alt: "alt",
  lalt: "alt",
  ralt: "altright",
  altright: "altright",
  ctrl: "ctrl",
  lctrl: "ctrl",
  rctrl: "ctrlright",
  ctrlright: "ctrlright",
  shift: "shift",
  lshift: "shift",
  rshift: "shiftright",
  shiftright: "shiftright",
  space: "space",
  tab: "tab",
  backspace: "backspace",
  enter: "enter",
  printscreen: "printscreen",
  insert: "insert",
  delete: "delete",
  pageup: "pageup",
  pagedown: "pagedown",
  end: "end",
  home: "home",
  left: "left",
  up: "up",
  right: "right",
  down: "down",
};

const ALLOWED_PUNCTUATION_KEYS: Record<string, string> = {
  ";": ";",
  "=": "=",
  ",": ",",
  "-": "-",
  ".": ".",
  "/": "/",
  "`": "`",
  "[": "[",
  "\\": "\\",
  "]": "]",
  "'": "'",
};

function canonicalKey(raw: string): string | null {
  const s = String(raw || "").trim();
  if (!s) return null;
  if (typeof ALLOWED_PUNCTUATION_KEYS[s] === "string") {
    return ALLOWED_PUNCTUATION_KEYS[s];
  }
  const lower = s.toLowerCase();
  const mapped = KEY_FORMAT_MAP[lower];
  if (typeof mapped === "string") {
    return mapped;
  }
  if (/^[a-z0-9]$/i.test(s) || /^f(?:[1-9]|1[0-2])$/i.test(s)) {
    return lower;
  }
  return null;
}

function splitEvenly(total: number, count: number): number[] {
  if (count <= 0) return [];
  const t = Math.trunc(Number(total) || 0);
  const dir = t < 0 ? -1 : 1;
  const abs = Math.abs(t);
  const base = Math.floor(abs / count);
  const rem = abs % count;
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    out.push(dir * (base + (i < rem ? 1 : 0)));
  }
  return out;
}

export interface ActSlice {
  dx: number;
  dy: number;
  wheel: number;
  keys: string[];
}

type SliceValidationResult =
  | { ok: true; slices: ActSlice[] }
  | { ok: false; error: string };

function normalizeSliceKeysStrict(
  rawSlice: unknown,
  sliceIdx: number
): { ok: true; keys: string[] } | { ok: false; error: string } {
  const tokens: string[] = [];
  let rawTokens: string[];
  if (Array.isArray(rawSlice)) {
    rawTokens = [];
    for (const item of rawSlice) {
      if (typeof item !== "string") {
        return { ok: false, error: `slice[${sliceIdx}] contains non-string key` };
      }
      const trimmed = item.trim();
      if (trimmed) rawTokens.push(trimmed);
    }
  } else if (typeof rawSlice === "string") {
    rawTokens = rawSlice.trim() ? rawSlice.trim().split(/\s+/) : [];
  } else {
    return { ok: false, error: `slice[${sliceIdx}] keys must be string[] or string` };
  }

  for (const tok of rawTokens) {
    const c = canonicalKey(tok);
    if (c === null) {
      return { ok: false, error: `Unsupported action key: ${JSON.stringify(tok)}` };
    }
    if (!tokens.includes(c)) tokens.push(c);
  }
  return { ok: true, keys: tokens };
}

function validateAndBuildActSlices(
  dx: unknown,
  dy: unknown,
  wheel: unknown,
  keys: unknown
): SliceValidationResult {
  if (typeof dx !== "number" || !Number.isInteger(dx) || Math.abs(dx) > MAX_MOUSE_DELTA) {
    return {
      ok: false,
      error: `Mouse dx must be an integer in [-${MAX_MOUSE_DELTA}, ${MAX_MOUSE_DELTA}], got ${String(dx)}`,
    };
  }
  if (typeof dy !== "number" || !Number.isInteger(dy) || Math.abs(dy) > MAX_MOUSE_DELTA) {
    return {
      ok: false,
      error: `Mouse dy must be an integer in [-${MAX_MOUSE_DELTA}, ${MAX_MOUSE_DELTA}], got ${String(dy)}`,
    };
  }
  if (typeof wheel !== "number" || !Number.isInteger(wheel) || Math.abs(wheel) > MAX_WHEEL_DELTA) {
    return {
      ok: false,
      error: `Mouse wheel must be an integer in [-${MAX_WHEEL_DELTA}, ${MAX_WHEEL_DELTA}], got ${String(wheel)}`,
    };
  }
  if (!Array.isArray(keys) || keys.length < 1 || keys.length > NUM_ACTION_SLICES) {
    return {
      ok: false,
      error: `Action must contain between 1 and ${NUM_ACTION_SLICES} slices, got ${Array.isArray(keys) ? keys.length : typeof keys}`,
    };
  }

  // Match official/client/lumine2_client/model/action_protocol.py:
  // - Spread dx/dy across all 6 slices so X/Y totals execute smoothly over 200 ms.
  // - Spread wheel across the supplied slices and pad remainder with 0.
  // - Pad omitted keyboard slices (1..6 accepted) with [] no-op slices to 6.
  const suppliedCount = keys.length;
  const dxs = splitEvenly(dx, NUM_ACTION_SLICES);
  const dys = splitEvenly(dy, NUM_ACTION_SLICES);
  const suppliedWheels = splitEvenly(wheel, suppliedCount);
  const wheels: number[] = [];
  for (let i = 0; i < NUM_ACTION_SLICES; i++) {
    wheels.push(i < suppliedCount ? suppliedWheels[i] : 0);
  }
  const slices: ActSlice[] = [];
  for (let i = 0; i < NUM_ACTION_SLICES; i++) {
    let sliceKeys: string[] = [];
    if (i < suppliedCount) {
      const parsedKeys = normalizeSliceKeysStrict(keys[i], i);
      if (!parsedKeys.ok) {
        return parsedKeys;
      }
      sliceKeys = parsedKeys.keys;
    }
    slices.push({
      dx: dxs[i],
      dy: dys[i],
      wheel: wheels[i],
      keys: sliceKeys,
    });
  }
  if (slices.length !== NUM_ACTION_SLICES) {
    return { ok: false, error: `Built slice count mismatch: ${slices.length}` };
  }
  return { ok: true, slices };
}

function isValidHeldArray(val: unknown): boolean {
  return (
    Array.isArray(val) &&
    val.every(k => typeof k === "string" && k.trim().length > 0)
  );
}

function isValidNormPoint(val: unknown): boolean {
  return (
    Array.isArray(val) &&
    val.length === 2 &&
    typeof val[0] === "number" &&
    typeof val[1] === "number" &&
    Number.isFinite(val[0]) &&
    Number.isFinite(val[1]) &&
    val[0] >= 0 &&
    val[0] <= 1 &&
    val[1] >= 0 &&
    val[1] <= 1
  );
}

function hasNonEmptyErrors(o: Record<string, unknown>): boolean {
  return Boolean(
    o.error ||
      (o.errors !== undefined && (!Array.isArray(o.errors) || o.errors.length > 0))
  );
}

function hasReleaseFaultFlag(o: Record<string, unknown>): boolean {
  return o.release_fault !== undefined && o.release_fault !== false;
}

function validateActAckPure(
  status: number,
  actData: Record<string, unknown> | null,
  actGen: number,
  sliceLen: number,
  requestedFreshInput: boolean,
  wasHolding: boolean,
  continuesHold: boolean,
  activeLmbHoldId: number | null,
  maxLmbHoldIdSeen: number,
  lastWatchdogReleaseCount: number
) {
  const isValidActObj = actData !== null && !Array.isArray(actData);
  const isPartial = Boolean(
    isValidActObj && actData.partial !== undefined && actData.partial !== false
  );
  const isAbortedField = Boolean(
    isValidActObj && actData.aborted !== undefined && actData.aborted !== false
  );
  const badStrokeComplete = Boolean(
    isValidActObj &&
      actData.stroke_complete !== undefined &&
      typeof actData.stroke_complete !== "boolean"
  );
  const heldArrayValid = Boolean(isValidActObj && isValidHeldArray(actData.held));
  const heldIncludesLmb = Boolean(
    heldArrayValid &&
      (actData!.held as string[]).some(k => k === "LMB" || k === "LB")
  );
  const badLmbHeldField = Boolean(!isValidActObj || typeof actData.lmb_held !== "boolean");
  const badHeldField = Boolean(
    !heldArrayValid || (!badLmbHeldField && actData!.lmb_held !== heldIncludesLmb)
  );
  const badContradictoryRelease = Boolean(
    isValidActObj &&
      ((actData.released !== undefined && typeof actData.released !== "boolean") ||
        (actData.released === true &&
          (actData.lmb_held === true ||
            (Array.isArray(actData.held) && actData.held.length > 0))))
  );
  const hasReleaseFault = Boolean(isValidActObj && hasReleaseFaultFlag(actData));
  const hasActErrors = Boolean(isValidActObj && hasNonEmptyErrors(actData));
  const badMinControlGen = Boolean(
    !isValidActObj ||
      typeof actData.min_control_gen !== "number" ||
      !Number.isSafeInteger(actData.min_control_gen) ||
      actData.min_control_gen < 0
  );
  const minGenExceeds = Boolean(
    isValidActObj && !badMinControlGen && (actData.min_control_gen as number) > actGen
  );
  const badMinGenBelow = Boolean(
    isValidActObj && !badMinControlGen && (actData.min_control_gen as number) < actGen
  );
  const badQueuedField = Boolean(
    isValidActObj && actData.queued !== undefined && actData.queued !== true
  );
  const badCursorNorm = Boolean(!isValidActObj || !isValidNormPoint(actData.cursor_norm));
  const rawHoldId = isValidActObj
    ? actData.lmb_hold_id !== undefined
      ? actData.lmb_hold_id
      : actData.hold_id
    : undefined;
  const hasHoldId = rawHoldId !== undefined;
  const badHoldIdType = Boolean(
    hasHoldId && (typeof rawHoldId !== "number" || !Number.isSafeInteger(rawHoldId) || rawHoldId < 0)
  );
  const badHoldIdMonotonic = Boolean(
    hasHoldId && !badHoldIdType && (rawHoldId as number) < maxLmbHoldIdSeen
  );
  const badHoldIdZeroWhileHeld = Boolean(
    hasHoldId && !badHoldIdType && heldIncludesLmb && (rawHoldId as number) === 0
  );
  const holdIdChangedMidDrag = Boolean(
    hasHoldId &&
      !badHoldIdType &&
      wasHolding &&
      continuesHold &&
      activeLmbHoldId !== null &&
      (rawHoldId as number) !== activeLmbHoldId
  );
  const rawWdCnt = isValidActObj ? actData.watchdog_release_count : undefined;
  const hasWdCnt = rawWdCnt !== undefined;
  const badWdCntType = Boolean(
    hasWdCnt && (typeof rawWdCnt !== "number" || !Number.isSafeInteger(rawWdCnt) || rawWdCnt < 0)
  );
  const badWdCntMonotonic = Boolean(
    hasWdCnt &&
      !badWdCntType &&
      lastWatchdogReleaseCount >= 0 &&
      (rawWdCnt as number) < lastWatchdogReleaseCount
  );
  const watchdogReleasedMidDrag = Boolean(
    hasWdCnt &&
      !badWdCntType &&
      wasHolding &&
      continuesHold &&
      lastWatchdogReleaseCount >= 0 &&
      (rawWdCnt as number) > lastWatchdogReleaseCount
  );
  const badHoldConsistency =
    badHoldIdType ||
    badHoldIdMonotonic ||
    badHoldIdZeroWhileHeld ||
    holdIdChangedMidDrag ||
    badWdCntType ||
    badWdCntMonotonic ||
    watchdogReleasedMidDrag;
  const sliceCompletionFields = isValidActObj
    ? [actData.slices_completed, actData.committed_slices, actData.executed_slices].filter(
        v => v !== undefined
      )
    : [];
  const badSliceCompletion = Boolean(
    sliceCompletionFields.length === 0 ||
      sliceCompletionFields.some(
        v => typeof v !== "number" || !Number.isSafeInteger(v) || v !== sliceLen
      )
  );
  const stepCountFields = isValidActObj
    ? [actData.committed_steps, actData.steps_committed].filter(v => v !== undefined)
    : [];
  const badStepCount = Boolean(
    stepCountFields.some(
      v =>
        typeof v !== "number" ||
        !Number.isSafeInteger(v) ||
        v < 0 ||
        (requestedFreshInput && v === 0)
    )
  );
  const actOk =
    status === 200 &&
    isValidActObj &&
    actData.ok === true &&
    actData.executed === true &&
    !isPartial &&
    !isAbortedField &&
    !badStrokeComplete &&
    !badLmbHeldField &&
    !badHeldField &&
    !badContradictoryRelease &&
    !hasReleaseFault &&
    !hasActErrors &&
    !badMinControlGen &&
    !minGenExceeds &&
    !badMinGenBelow &&
    !badQueuedField &&
    !badCursorNorm &&
    !badHoldConsistency &&
    !badSliceCompletion &&
    !badStepCount &&
    (actData.paused === false || actData.paused === undefined) &&
    (actData.stale_gen === false || actData.stale_gen === undefined);

  const failReason = actOk
    ? ""
    : status === 401
      ? "vm_unauthorized"
      : hasReleaseFault
        ? "release_fault"
        : hasActErrors
          ? "act_errors"
          : badContradictoryRelease
            ? "contradictory_release_held"
            : (isValidActObj && actData.stale_gen === true) || minGenExceeds
              ? "stale_gen"
              : isPartial
                ? "act_partial"
                : isAbortedField
                  ? "act_aborted"
                  : isValidActObj && actData.paused === true
                    ? "vm_paused"
                    : !isValidActObj || actData.ok !== true || actData.executed !== true
                      ? "act_not_executed"
                      : badSliceCompletion || badStepCount
                        ? "zero_or_incomplete_slices"
                        : badMinControlGen
                          ? "invalid_min_control_gen"
                          : badStrokeComplete
                            ? "invalid_stroke_complete"
                            : badLmbHeldField || badHeldField
                              ? "invalid_held_state"
                              : holdIdChangedMidDrag
                                ? "hold_id_changed_mid_drag"
                                : watchdogReleasedMidDrag
                                  ? "watchdog_release_mid_drag"
                                  : badHoldIdType || badHoldIdMonotonic || badHoldIdZeroWhileHeld
                                    ? "invalid_hold_id"
                                    : badWdCntType || badWdCntMonotonic
                                      ? "invalid_watchdog_release_count"
                                      : badMinGenBelow
                                        ? "stale_act_gen"
                                        : badQueuedField
                                          ? "invalid_queued_state"
                                          : badCursorNorm
                                            ? "invalid_cursor_norm"
                                            : "act_not_executed";

  return {
    actOk,
    failReason,
    isValidActObj,
    isPartial,
    hasReleaseFault,
    hasHoldId,
    rawHoldId,
    badHoldIdType,
    badHoldIdMonotonic,
    badHoldIdZeroWhileHeld,
    holdIdChangedMidDrag,
    hasWdCnt,
    rawWdCnt,
    badWdCntType,
    watchdogReleasedMidDrag,
  };
}

function buildVmHeaders(extra?: Record<string, string>): Record<string, string> | undefined {
  const out: Record<string, string> = extra ? { ...extra } : {};
  const envTok =
    typeof harness !== "undefined" &&
    harness.env &&
    typeof harness.env.SKYDIVE_CONTROL_TOKEN === "string"
      ? harness.env.SKYDIVE_CONTROL_TOKEN.trim()
      : "";
  if (envTok) {
    out["X-Skydive-Token"] = envTok;
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function slicesHoldButton(slices: ActSlice[], button: string): boolean {
  for (const sl of slices) {
    if (sl.keys.includes(button)) return true;
  }
  return false;
}

// True when LMB is held from the first slice in one unbroken run, i.e. the chunk
// continues the stroke that was held at the end of the previous chunk. Only then
// must the desktop agent report the same physical hold. A chunk that starts
// released, or releases and presses again (a click or double-click that follows a
// click), legitimately gets a new hold id and is not a broken drag.
function continuesLmbHold(slices: ActSlice[]): boolean {
  if (slices.length === 0 || !slices[0].keys.includes("LMB")) return false;
  let released = false;
  for (const sl of slices) {
    if (!sl.keys.includes("LMB")) released = true;
    else if (released) return false;
  }
  return true;
}

// The motor often places a click on the last slice of a chunk, which leaves the
// button physically down until the next chunk arrives. The coordinator treats a
// button held across a chunk boundary as a stroke in progress: it keeps the motor
// lease and withholds planner observations until the button is released. A motor
// that clicks once per chunk would therefore never release the lease, and the
// planner would never get to see the result or say the task is done.
//
// A click is "LB for 1-2 slices" (see the motor prompt). When a chunk is not
// continuing a held stroke and presses LB in at most two slices ending on the
// last one, shift those presses one slice earlier so the click completes inside
// the chunk. Drags (3+ LB slices, or a hold continuing from the previous chunk)
// are left untouched.
export function finishClicksInChunk(slices: ActSlice[], continuingHold: boolean): ActSlice[] {
  const n = slices.length;
  if (continuingHold || n < 2) return slices;
  const holds = slices.map(sl => sl.keys.includes("LMB"));
  const count = holds.filter(Boolean).length;
  if (count === 0 || count > 2 || !holds[n - 1] || holds[0]) return slices;
  return slices.map((sl, i) => {
    const keys = sl.keys.filter(k => k !== "LMB");
    if (i + 1 < n && holds[i + 1]) keys.push("LMB");
    return { ...sl, keys };
  });
}

function estimateBase64Bytes(dataUrl: string): number {
  const comma = dataUrl.indexOf(",");
  const b64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
  let pad = 0;
  if (b64.endsWith("==")) pad = 2;
  else if (b64.endsWith("=")) pad = 1;
  return Math.max(0, Math.floor((b64.length * 3) / 4) - pad);
}

function squashText(text: string, limit: number): string {
  return String(text || "")
    .split(/\s+/)
    .filter(Boolean)
    .join(" ")
    .slice(0, limit);
}

// Per-step guidance for the motor in the format it was evaluated with:
//   Next step: <imperative> | Target location: (X% from left, Y% from top) | Until: <condition>
// Returns "" when there is nothing beyond the objective itself, in which case the
// motor gets the frame alone, as in training.
function formatMotorHint(
  ctl: {
    directive?: string;
    point?: [number, number] | null;
    dragTo?: [number, number] | null;
    until?: string;
  },
  objective: string,
  coaching: string[]
): string {
  const pct = (v: number) => Math.round(Number(v) * 100);
  const parts: string[] = [];
  const directive = squashText(ctl.directive || "", 220).replace(/LMB/g, "LB");
  if (directive && directive !== squashText(objective, 220)) {
    parts.push(`Next step: ${directive}`);
  }
  if (Array.isArray(ctl.point) && ctl.point.length === 2) {
    parts.push(`Target location: (${pct(ctl.point[0])}% from left, ${pct(ctl.point[1])}% from top)`);
  }
  if (Array.isArray(ctl.dragTo) && ctl.dragTo.length === 2) {
    parts.push(`Drag to: (${pct(ctl.dragTo[0])}% from left, ${pct(ctl.dragTo[1])}% from top)`);
  }
  const notes = coaching
    .slice(-2)
    .map(n => squashText(n, 80))
    .filter(Boolean);
  if (notes.length > 0) parts.push(`User coaching: ${notes.join("; ")}`);
  const until = squashText(ctl.until || "", 120).replace(/LMB/g, "LB");
  if (until) parts.push(`Until: ${until}`);
  return parts.join(" | ");
}

function formatPoint(pt: [number, number] | null | undefined): string {
  if (!Array.isArray(pt) || pt.length !== 2) return "";
  return `[${Number(pt[0]).toFixed(3)}, ${Number(pt[1]).toFixed(3)}]`;
}

function formatPath(path: [number, number][] | null | undefined): string {
  if (!Array.isArray(path) || path.length === 0) return "";
  const pts: string[] = [];
  for (const p of path) {
    if (Array.isArray(p) && p.length === 2) {
      pts.push(formatPoint(p));
    }
  }
  return pts.length > 0 ? `[${pts.join(", ")}]` : "";
}

export function parseLumineActionText(
  rawReply: string
): { ok: true; dx: number; dy: number; wheel: number; keys: string[] } | { ok: false; error: string } {
  const s = String(rawReply || "");
  const m = s.match(/<\|action_start\|>([\s\S]*?)<\|action_end\|>/);
  if (!m) {
    return { ok: false, error: "missing <|action_start|>...<|action_end|> block" };
  }
  const segs = m[1].split("<|action_sep|>");
  if (segs.length < 2) {
    return { ok: false, error: `expected at least 2 action segments, got ${segs.length}` };
  }
  const mouseParts = segs[0].trim().split(/\s+/).filter(Boolean);
  if (mouseParts.length !== 3) {
    return { ok: false, error: `mouse header must have 3 ints (dx dy wheel), got ${mouseParts.length}` };
  }
  const dx = Number(mouseParts[0]);
  const dy = Number(mouseParts[1]);
  const wheel = Number(mouseParts[2]);
  if (!Number.isInteger(dx) || !Number.isInteger(dy) || !Number.isInteger(wheel)) {
    return { ok: false, error: `non-integer mouse header: ${segs[0]}` };
  }
  const keys = segs.slice(1, NUM_ACTION_SLICES + 1).map(k => k.trim());
  return { ok: true, dx, dy, wheel, keys };
}

function parseCursorHeader(raw: string | null): [number, number] | null {
  if (!raw) return null;
  const parts = raw.split(",").map(s => Number(s.trim()));
  if (parts.length !== 2) return null;
  const [x, y] = parts;
  if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) return null;
  return [x, y];
}

interface LiveControl {
  mode: "ACT" | "QUIET_HOLD" | "DONE_QUIET";
  paused: boolean;
  rootObjective: string;
  directive: string;
  point: [number, number] | null;
  dragTo: [number, number] | null;
  path: [number, number][] | null;
  until: string;
  gen: number;
  vmPaused: boolean;
}

export interface MotorProps {
  rootObjective: string;
  activeDirective: string;
  activePoint: [number, number] | null;
  activeDragTo?: [number, number] | null;
  activePath?: [number, number][] | null;
  activeUntil?: string;
  coachingNotes?: string[];
  cursorNorm?: [number, number] | null;
  motorBackend?: "sglang" | "sash";
  mode: "ACT" | "QUIET_HOLD" | "DONE_QUIET";
  paused: boolean;
  controlGen?: number;
  keyframeEvery?: number;
  autoTickMs?: number;
  maxMotorTurns?: number;
  resumeAckDelayMs?: number;
  onFrame: (info: Record<string, unknown>) => void;
  onStepDone: (info: Record<string, unknown>) => void;
  onLeaseAcquire: (info: Record<string, unknown>) => void;
  onLeaseRelease: (info: Record<string, unknown>) => void;
  onAborted: (info: Record<string, unknown>) => void;
  onActError?: (info: Record<string, unknown>) => void;
  onRollover?: (info: Record<string, unknown>) => void;
  onVmResumeAck?: (info: Record<string, unknown>) => void;
  onControlGenSync?: (info: Record<string, unknown>) => void;
  onVmStopPending?: (info: Record<string, unknown>) => void;
}

export function FastMotor({
  rootObjective,
  activeDirective,
  activePoint,
  activeDragTo = null,
  activePath = null,
  activeUntil = "",
  coachingNotes = [],
  cursorNorm = null,
  motorBackend = "sglang",
  mode,
  paused,
  controlGen = 0,
  keyframeEvery = 5,
  autoTickMs = 0,
  maxMotorTurns = 12,
  resumeAckDelayMs = 0,
  onFrame,
  onStepDone,
  onLeaseAcquire,
  onLeaseRelease,
  onAborted,
  onActError,
  onRollover,
  onVmResumeAck,
  onControlGenSync,
  onVmStopPending,
}: MotorProps) {
  const fetchVm = createFetch("vm");
  const useSashBackend = motorBackend === "sash" && harness.machines.includes("sash");
  const fetchSash = useSashBackend ? createFetch("sash") : null;
  const log = useLog("motor");

  const [ctrlRef, setCtrlRef] = useRef<AbortController | null>(null, "ctrl");
  const [busyRef, setBusyRef] = useRef(false, "busy");
  const [pendingTickRef, setPendingTickRef] = useRef<{
    tick_seq?: number;
    force_keyframe?: boolean;
    retry_stop_only?: boolean;
  } | null>(null, "pendingTickRef");
  const [coachingNotesRef, setCoachingNotesRef] = useRef<string[]>(
    Array.isArray(coachingNotes) ? coachingNotes : [],
    "coachingNotesRef"
  );
  const [lastCursorNormRef, setLastCursorNormRef] = useRef<[number, number] | null>(
    isValidNormPoint(cursorNorm) ? (cursorNorm as [number, number]) : null,
    "lastCursorNormRef"
  );
  const [sashInitializedRef, setSashInitializedRef] = useRef(false, "sashInitializedRef");
  const [sashObjectiveRef, setSashObjectiveRef] = useRef<string | null>(null, "sashObjectiveRef");
  // Which planner directive the step hint belongs to, and whether the motor has already
  // pressed a key or button under it (see the SASH request below).
  const [hintDirectiveRef, setHintDirectiveRef] = useRef("", "hintDirectiveRef");
  const [hintSpentRef, setHintSpentRef] = useRef(false, "hintSpentRef");
  const [leaseRef, setLeaseRef] = useRef(false, "lease");
  const [leaseGenRef, setLeaseGenRef] = useRef(0, "leaseGenRef");
  const [stepCount, setStepCount] = useState(0, "stepCount");
  const [stepCountRef, setStepCountRef] = useRef(0, "stepCountRef");
  const [tickSeenRef, setTickSeenRef] = useRef(0, "tickSeenRef");
  const [lastTickSeqRef, setLastTickSeqRef] = useRef(0, "lastTickSeqRef");
  const [windowTurnsRef, setWindowTurnsRef] = useRef(0, "windowTurnsRef");
  const [rolloverCountRef, setRolloverCountRef] = useRef(0, "rolloverCountRef");
  const [healthSyncedRef, setHealthSyncedRef] = useRef(false, "healthSyncedRef");
  const [healthSyncPromiseRef, setHealthSyncPromiseRef] = useRef<Promise<boolean> | null>(
    null,
    "healthSyncPromiseRef"
  );
  const [vmFloorGenRef, setVmFloorGenRef] = useRef(0, "vmFloorGenRef");
  const [localTransitionGenRef, setLocalTransitionGenRef] = useRef(controlGen, "localTransitionGenRef");
  const [resumeFailedGenRef, setResumeFailedGenRef] = useRef(-1, "resumeFailedGenRef");
  const [explicitResumeSeenRef, setExplicitResumeSeenRef] = useRef(false, "explicitResumeSeenRef");
  const [vmAttachPausedRef, setVmAttachPausedRef] = useRef(false, "vmAttachPausedRef");
  const [vmStopPendingRef, setVmStopPendingRef] = useRef<{
    reason: string;
    gen: number;
    mode: "QUIET_HOLD" | "DONE_QUIET";
  } | null>(null, "vmStopPendingRef");
  const [vmStopRetryBusyRef, setVmStopRetryBusyRef] = useRef(false, "vmStopRetryBusyRef");
  const [resumeCtrlsRef, setResumeCtrlsRef] = useRef<Record<number, AbortController>>({}, "resumeCtrlsRef");
  const [pendingTransitionGenRef, setPendingTransitionGenRef] = useRef(0, "pendingTransitionGenRef");
  const [preparedResumeRef, setPreparedResumeRef] = useRef<{
    gen: number;
    reason: string;
    held_cleared?: boolean;
    root_objective?: string;
    directive?: string;
    point?: [number, number] | null;
    drag_to?: [number, number] | null;
    path?: [number, number][] | null;
    until?: string;
    clear_geometry?: boolean;
  } | null>(null, "preparedResumeRef");
  const [activeStopGenRef, setActiveStopGenRef] = useRef(0, "activeStopGenRef");
  const [vmResumeSentRef, setVmResumeSentRef] = useRef(false, "vmResumeSentRef");
  const [activeLmbHoldIdRef, setActiveLmbHoldIdRef] = useRef<number | null>(null, "activeLmbHoldIdRef");
  const [maxLmbHoldIdSeenRef, setMaxLmbHoldIdSeenRef] = useRef(0, "maxLmbHoldIdSeenRef");
  const [lastWatchdogReleaseCountRef, setLastWatchdogReleaseCountRef] = useRef(
    -1,
    "lastWatchdogReleaseCountRef"
  );
  const [actRecoveryRequiredRef, setActRecoveryRequiredRef] = useRef(false, "actRecoveryRequiredRef");
  const [lastKeyframeGenRef, setLastKeyframeGenRef] = useRef(-1, "lastKeyframeGenRef");
  const [controlRef, setControlRef] = useRef<LiveControl>(
    {
      mode,
      paused,
      rootObjective,
      directive: activeDirective || rootObjective,
      point: activePoint,
      dragTo: activeDragTo,
      path: activePath,
      until: activeUntil,
      gen: controlGen,
      vmPaused: paused || mode !== "ACT",
    },
    "controlRef"
  );
  const [inFlightTick, setInFlightTick] = useRef<{
    tick_seq: number;
    frame_bytes: number;
    gen: number;
    signal: AbortSignal;
  } | null>(null, "inFlightTick");

  // Audit #88A/#89A/#90A P0.2: Query GET /health on attach/startup (before first /resume or /act)
  // and adopt VM `min_control_gen` into our control_gen floor.
  //   - Require EXPLICIT `{ok: true, paused: boolean, min_control_gen: safeInt >= 0}`:
  //     empty `{}` or HTTP 503 NEVER marks health synced and NEVER permits `/act(0)`!
  //   - Fresh attach to `{ok: true, paused: true, min_control_gen: N}` MUST latch paused/QUIET_HOLD
  //     and NEVER auto-send `/resume(N)` or `/act(N)` without explicit operator intent!
  const syncVmHealthFloor = async (force = false): Promise<boolean> => {
    if (!force && healthSyncedRef()) {
      return true;
    }
    const existing = healthSyncPromiseRef();
    if (existing) {
      return await existing;
    }
    const p = (async () => {
      try {
        const res = await fetchVm("/health", { method: "GET" });
        if (res.status === 200) {
          const j = await res.json();
          if (
            j &&
            typeof j === "object" &&
            !Array.isArray(j) &&
            j.ok === true &&
            typeof j.paused === "boolean" &&
            typeof j.min_control_gen === "number" &&
            Number.isSafeInteger(j.min_control_gen) &&
            j.min_control_gen >= 0
          ) {
            const validMin = j.min_control_gen;
            const vmPausedFromHealth = j.paused;
            const wasSynced = healthSyncedRef();
            if (validMin > vmFloorGenRef()) {
              setVmFloorGenRef(validMin);
            }
            const effectiveMin = Math.max(validMin, vmFloorGenRef());
            if (effectiveMin > localTransitionGenRef()) {
              setLocalTransitionGenRef(effectiveMin);
            }
            const shouldAttachPause = !wasSynced && vmPausedFromHealth && !explicitResumeSeenRef();
            if (shouldAttachPause) {
              setVmAttachPausedRef(true);
            }
            setControlRef(cur => ({
              ...cur,
              gen: Math.max(cur.gen, effectiveMin),
              vmPaused: shouldAttachPause ? true : cur.vmPaused || vmPausedFromHealth,
              paused: shouldAttachPause ? true : cur.paused,
              mode: shouldAttachPause
                ? cur.mode === "DONE_QUIET"
                  ? "DONE_QUIET"
                  : "QUIET_HOLD"
                : cur.mode,
            }));
            setHealthSyncedRef(true);
            if (onControlGenSync) {
              onControlGenSync({
                min_control_gen: validMin,
                vm_paused: vmPausedFromHealth,
                synced: true,
                initial_attach_paused: shouldAttachPause,
              });
            }
            return true;
          }
        }
        return false;
      } catch (_e) {
        // Transport or JSON error: leave healthSyncedRef=false so next tick/control retries!
        return false;
      } finally {
        setHealthSyncPromiseRef(null);
      }
    })();
    setHealthSyncPromiseRef(p);
    return await p;
  };

  useEffect(() => {
    syncVmHealthFloor();
  }, []);

  // Keep live controlRef synced with Root props whenever props are at or ahead of local gen.
  useEffect(() => {
    setControlRef(cur => {
      if (hasPendingTransition()) {
        return cur;
      }
      const effectiveGen = Math.max(controlGen, vmFloorGenRef());
      if (controlGen < localTransitionGenRef() || controlGen <= resumeFailedGenRef()) {
        return cur;
      }
      // Fresh attach to a paused VM: never let stale initial paused=false props unpause Motor!
      if (vmAttachPausedRef() && !paused) {
        return cur;
      }
      if (vmAttachPausedRef() && paused) {
        setVmAttachPausedRef(false);
      }
      if (controlGen > localTransitionGenRef()) {
        setLocalTransitionGenRef(controlGen);
      }
      return {
        ...cur,
        mode,
        paused,
        rootObjective,
        directive: activeDirective || cur.directive || rootObjective,
        point: activePoint,
        dragTo: activeDragTo ?? null,
        path: activePath ?? null,
        until: activeUntil ?? "",
        gen: Math.max(cur.gen, effectiveGen),
      };
    });
  }, [
    mode,
    paused,
    rootObjective,
    activeDirective,
    activePoint,
    activeDragTo,
    activePath,
    activeUntil,
    controlGen,
  ]);

  // Audit #91A P0.3 + #94A P0: Strict transition `/act` fence — true whenever a goal/resume
  // transition is in flight OR any prepared resume is awaiting Coordinator's `motor_resume_commit`.
  const hasPendingTransition = (): boolean => {
    const ctlGen = controlRef().gen;
    const pGen = pendingTransitionGenRef();
    if (pGen > 0 && pGen >= ctlGen) return true;
    const prep = preparedResumeRef();
    if (prep !== null) return true;
    if (localTransitionGenRef() > ctlGen) return true;
    const resumes = resumeCtrlsRef();
    for (const genKey of Object.keys(resumes)) {
      if (Number(genKey) >= ctlGen) return true;
    }
    return false;
  };

  const canAct = (expectedGen: number, signal?: AbortSignal): boolean => {
    if (signal && signal.aborted) return false;
    if (hasPendingTransition()) return false;
    const ctl = controlRef();
    return (
      !ctl.paused &&
      !ctl.vmPaused &&
      ctl.mode === "ACT" &&
      ctl.gen === expectedGen &&
      localTransitionGenRef() <= expectedGen &&
      ctl.gen >= vmFloorGenRef()
    );
  };

  const adoptVmReturnedFloor = (payload: unknown): number | null => {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) return null;
    const m = (payload as Record<string, unknown>).min_control_gen;
    if (typeof m === "number" && Number.isSafeInteger(m) && m >= 0) {
      if (m > vmFloorGenRef()) {
        setVmFloorGenRef(m);
      }
      return m;
    }
    return null;
  };

  const isStrictPauseAck = (pj: unknown): boolean => {
    if (!pj || typeof pj !== "object" || Array.isArray(pj)) return false;
    const o = pj as Record<string, unknown>;
    const vmMin = adoptVmReturnedFloor(o);
    if (o.min_control_gen !== undefined && vmMin === null) {
      return false;
    }
    return Boolean(
      o.ok === true &&
        o.paused === true &&
        (o.stale_gen === false || o.stale_gen === undefined) &&
        (o.partial === false || o.partial === undefined) &&
        (o.executed === true || o.executed === undefined) &&
        (o.released === true || o.released === undefined) &&
        !hasReleaseFaultFlag(o) &&
        !hasNonEmptyErrors(o) &&
        (o.lmb_held === false || o.lmb_held === undefined) &&
        (o.held === undefined || (isValidHeldArray(o.held) && o.held.length === 0))
    );
  };

  const isStrictReleaseAck = (
    rj: unknown,
    opts?: { maxGen?: number; exactGen?: number; requireNotUnpaused?: boolean }
  ): boolean => {
    if (!rj || typeof rj !== "object" || Array.isArray(rj)) return false;
    const o = rj as Record<string, unknown>;
    const vmMin = adoptVmReturnedFloor(o);
    if (o.min_control_gen !== undefined && vmMin === null) {
      return false;
    }
    if (opts?.requireNotUnpaused && o.paused === false) {
      return false;
    }
    if (
      opts?.exactGen !== undefined &&
      o.min_control_gen !== undefined &&
      (vmMin === null || vmMin !== opts.exactGen)
    ) {
      return false;
    }
    if (
      opts?.maxGen !== undefined &&
      o.min_control_gen !== undefined &&
      (vmMin === null || vmMin > opts.maxGen)
    ) {
      return false;
    }
    return Boolean(
      o.ok === true &&
        o.released === true &&
        (o.stale_gen === false || o.stale_gen === undefined) &&
        (o.partial === false || o.partial === undefined) &&
        (o.executed === true || o.executed === undefined) &&
        !hasReleaseFaultFlag(o) &&
        !hasNonEmptyErrors(o) &&
        (o.lmb_held === false || o.lmb_held === undefined) &&
        isValidHeldArray(o.held) &&
        o.held.length === 0
    );
  };

  // Audit #92A P0 #1: Emergency VM `/pause` and `/release_held` ALWAYS send `emergency: true`,
  // adopt VM's returned `min_control_gen` even when `/health` is unavailable, and escalate +
  // retry once if a legacy VM rejects `stale_gen` with a higher `min_control_gen` floor!
  const adoptStopGenProgress = (newGen: number, vmPaused: boolean, emitFloorSync = true) => {
    if (newGen > localTransitionGenRef()) {
      setLocalTransitionGenRef(newGen);
    }
    if (newGen > activeStopGenRef()) {
      setActiveStopGenRef(newGen);
    }
    if (newGen > controlRef().gen) {
      setControlRef(cur =>
        cur.paused || cur.mode !== "ACT"
          ? { ...cur, gen: Math.max(cur.gen, newGen) }
          : cur
      );
    }
    if (emitFloorSync && onControlGenSync) {
      onControlGenSync({
        min_control_gen: newGen,
        vm_paused: vmPaused,
        synced: healthSyncedRef(),
      });
    }
  };

  // Audit #92A P0 #1 + Audit #94A P0 (False STOP acknowledgement):
  // Execute a COMPLETE matched-generation `/pause(txGen) -> /release_held(txGen)` transaction.
  // If `/release_held` returns `stale_gen` with a higher VM floor, reports `paused: false`,
  // or returns `min_control_gen > txGen` (indicating an intervening `/resume` between `/pause`
  // and `/release_held`), NEVER retry `/release_held` alone — escalate `txGen` above floor and
  // retry the COMPLETE `/pause(txGen) -> /release_held(txGen)` transaction so VM is confirmed
  // paused AND released at ONE matching generation before acknowledging STOP or DONE_QUIET!
  const executePauseAndReleaseTransaction = async (
    reason: string,
    initialGen: number,
    isSupersededFn: (g: number) => boolean,
    emitFloorSync = true
  ): Promise<{
    vmPauseAck: boolean;
    vmReleaseAck: boolean;
    txGenMatched: boolean;
    gen: number;
    superseded: boolean;
  }> => {
    let txGen = initialGen;
    const MAX_TX_ATTEMPTS = 3;
    for (let attempt = 0; attempt < MAX_TX_ATTEMPTS; attempt++) {
      if (isSupersededFn(txGen)) {
        return {
          vmPauseAck: false,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: true,
        };
      }

      // Step 1: Emergency POST /pause at txGen
      let pj: Record<string, unknown> | null = null;
      let pStatus = 0;
      try {
        const pRes = await fetchVm("/pause", {
          method: "POST",
          headers: buildVmHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({
            reason,
            control_gen: txGen,
            min_control_gen: txGen,
            emergency: true,
          }),
        });
        pStatus = pRes.status;
        if (pStatus === 200 || pStatus === 409) {
          const parsed = await pRes.json();
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            pj = parsed as Record<string, unknown>;
          }
        }
      } catch (_e) {
        return {
          vmPauseAck: false,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: isSupersededFn(txGen),
        };
      }
      if (!pj || (pStatus !== 200 && pStatus !== 409)) {
        return {
          vmPauseAck: false,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: isSupersededFn(txGen),
        };
      }
      const prevFloorP = vmFloorGenRef();
      const vmMinP = adoptVmReturnedFloor(pj);
      if (emitFloorSync && vmMinP !== null && vmMinP > prevFloorP && onControlGenSync) {
        onControlGenSync({
          min_control_gen: vmMinP,
          vm_paused: pj.paused === true,
          synced: healthSyncedRef(),
        });
      }
      const pauseOk = pStatus === 200 && isStrictPauseAck(pj) && !(vmMinP !== null && vmMinP < txGen);
      if (!pauseOk) {
        if (
          attempt + 1 < MAX_TX_ATTEMPTS &&
          pj.stale_gen === true &&
          vmMinP !== null &&
          !isSupersededFn(txGen)
        ) {
          txGen = Math.max(txGen, localTransitionGenRef(), vmMinP) + 1;
          adoptStopGenProgress(txGen, false, emitFloorSync);
          continue;
        }
        return {
          vmPauseAck: false,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: isSupersededFn(txGen),
        };
      }
      if (vmMinP !== null && vmMinP > txGen && !isSupersededFn(txGen)) {
        txGen = vmMinP;
        adoptStopGenProgress(txGen, true, emitFloorSync);
      }

      if (isSupersededFn(txGen)) {
        return {
          vmPauseAck: true,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: true,
        };
      }

      // Step 2: Matching POST /release_held at exact txGen
      let rj: Record<string, unknown> | null = null;
      let rStatus = 0;
      try {
        const rRes = await fetchVm("/release_held", {
          method: "POST",
          headers: buildVmHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({
            reason,
            control_gen: txGen,
            min_control_gen: txGen,
            emergency: true,
          }),
        });
        rStatus = rRes.status;
        if (rStatus === 200 || rStatus === 409) {
          const parsed = await rRes.json();
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            rj = parsed as Record<string, unknown>;
          }
        }
      } catch (_e) {
        return {
          vmPauseAck: true,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: isSupersededFn(txGen),
        };
      }
      if (!rj || (rStatus !== 200 && rStatus !== 409)) {
        return {
          vmPauseAck: true,
          vmReleaseAck: false,
          txGenMatched: false,
          gen: txGen,
          superseded: isSupersededFn(txGen),
        };
      }
      const prevFloorR = vmFloorGenRef();
      const vmMinR = adoptVmReturnedFloor(rj);
      if (emitFloorSync && vmMinR !== null && vmMinR > prevFloorR && onControlGenSync) {
        onControlGenSync({
          min_control_gen: vmMinR,
          vm_paused: rj.paused === true ? true : rj.paused === false ? false : controlRef().vmPaused,
          synced: healthSyncedRef(),
        });
      }
      if (rStatus === 200 && isStrictReleaseAck(rj, { exactGen: txGen, requireNotUnpaused: true })) {
        setVmResumeSentRef(false);
        setActRecoveryRequiredRef(false);
        return {
          vmPauseAck: true,
          vmReleaseAck: true,
          txGenMatched: true,
          gen: txGen,
          superseded: isSupersededFn(txGen),
        };
      }
      const vmUnpausedOrDrifted = Boolean(
        rj.paused === false ||
          (vmMinR !== null && vmMinR > txGen) ||
          (rj.stale_gen === true && vmMinR !== null)
      );
      if (attempt + 1 < MAX_TX_ATTEMPTS && vmUnpausedOrDrifted && !isSupersededFn(txGen)) {
        // Intervening resume or generation drift occurred between /pause and /release_held:
        // escalate above floor and retry the COMPLETE /pause -> /release_held transaction!
        txGen = Math.max(txGen, localTransitionGenRef(), vmMinR ?? txGen) + 1;
        adoptStopGenProgress(txGen, false, emitFloorSync);
        continue;
      }
      return {
        vmPauseAck: !vmUnpausedOrDrifted,
        vmReleaseAck: false,
        txGenMatched: false,
        gen: txGen,
        superseded: isSupersededFn(txGen),
      };
    }
    return {
      vmPauseAck: false,
      vmReleaseAck: false,
      txGenMatched: false,
      gen: txGen,
      superseded: isSupersededFn(txGen),
    };
  };

  // Audit #91A P0.2: Issue a strictly higher-generation compensating `/pause` AND `/release_held`
  // on EVERY uncertain `/resume` outcome (HTTP 502/503/timeout/network drop/malformed ack, or
  // superseded while stopped), and retain `vm_stop_pending` until BOTH acknowledgements arrive!
  const issueCompensatingStop = async (
    reason: string,
    minGen: number,
    targetMode: "QUIET_HOLD" | "DONE_QUIET",
    emitSync = false
  ): Promise<{
    gen: number;
    vmPauseAck: boolean;
    vmReleaseAck: boolean;
    stopPending: boolean;
    superseded: boolean;
  }> => {
    let compGen = Math.max(minGen, controlRef().gen, localTransitionGenRef(), vmFloorGenRef()) + 1;
    if (compGen > localTransitionGenRef()) {
      setLocalTransitionGenRef(compGen);
    }
    if (compGen > activeStopGenRef()) {
      setActiveStopGenRef(compGen);
    }
    const prep = preparedResumeRef();
    if (prep && prep.gen <= compGen) {
      setPreparedResumeRef(null);
    }
    if (pendingTransitionGenRef() <= compGen) {
      setPendingTransitionGenRef(0);
    }
    setControlRef(cur => ({
      ...cur,
      gen: Math.max(cur.gen, compGen),
      mode: targetMode,
      paused: true,
    }));
    setVmStopPendingRef({ reason, gen: compGen, mode: targetMode });
    if (emitSync && onControlGenSync) {
      onControlGenSync({ min_control_gen: compGen, vm_paused: true, synced: healthSyncedRef() });
    }

    const isCompSuperseded = (g: number): boolean => {
      const c = controlRef();
      return (
        (!c.paused && c.mode === "ACT") ||
        (localTransitionGenRef() > g &&
          activeStopGenRef() < localTransitionGenRef() &&
          resumeFailedGenRef() < localTransitionGenRef())
      );
    };

    const txRes = await executePauseAndReleaseTransaction(reason, compGen, isCompSuperseded, emitSync);
    const vmPauseAck = txRes.vmPauseAck;
    const vmReleaseAck = txRes.vmReleaseAck;
    const txGenMatched = txRes.txGenMatched;
    compGen = txRes.gen;

    const superseded = txRes.superseded || isCompSuperseded(compGen);

    const stopPending = !vmPauseAck || !vmReleaseAck || !txGenMatched;
    if (!superseded) {
      setControlRef(cur =>
        cur.gen === compGen && (cur.paused || cur.mode !== "ACT")
          ? { ...cur, vmPaused: cur.vmPaused || (vmPauseAck && txGenMatched) }
          : cur
      );
      const hadLease = leaseRef();
      if (hadLease && leaseGenRef() <= compGen && vmPauseAck && vmReleaseAck && txGenMatched) {
        setLeaseRef(false);
        setLeaseGenRef(0);
        setActiveLmbHoldIdRef(null);
        setActRecoveryRequiredRef(false);
        onLeaseRelease({
          holder: "motor",
          reason: "compensating_stop:" + reason,
          tick_seq: lastTickSeqRef(),
          vm_pause_ack: vmPauseAck,
          vm_release_ack: vmReleaseAck,
          goal_transition_cleanup: !emitSync,
        });
      }
      if (stopPending) {
        setVmStopPendingRef({ reason, gen: compGen, mode: targetMode });
        if (onVmStopPending) {
          onVmStopPending({
            pending: true,
            reason,
            gen: compGen,
            vm_pause_ack: vmPauseAck,
            vm_release_ack: vmReleaseAck,
            tx_gen_matched: txGenMatched,
          });
        }
      } else {
        setVmStopPendingRef(null);
        if (onVmStopPending) {
          onVmStopPending({
            pending: false,
            reason,
            gen: compGen,
            vm_pause_ack: true,
            vm_release_ack: true,
            tx_gen_matched: true,
          });
        }
      }
    }

    return { gen: compGen, vmPauseAck, vmReleaseAck, stopPending, superseded };
  };

  // Audit #90A P0.2 & #91A P0.4: Retry pending VM `/health -> /pause(floor+1) -> /release_held(floor+1)`
  // on background ticks EVEN WHILE locally paused, until VM confirms paused & released (or a
  // newer explicit operator resume commits ACT)!
  const retryPendingVmStop = async (): Promise<boolean> => {
    const pending = vmStopPendingRef();
    if (!pending || vmStopRetryBusyRef()) {
      return false;
    }
    const startCtl = controlRef();
    if (!startCtl.paused && startCtl.mode === "ACT") {
      setVmStopPendingRef(null);
      if (onVmStopPending) {
        onVmStopPending({ pending: false, cleared_by: "active_mode", gen: startCtl.gen });
      }
      return false;
    }
    setVmStopRetryBusyRef(true);
    try {
      // Audit #92A P0.4: NEVER block pending STOP retries on `/health` (even when /health is
      // 503 or hung) — proceed directly to emergency `/pause` + `/release_held` and escalate
      // immediately from VM's returned `min_control_gen`!
      const afterHealthCtl = controlRef();
      if (!afterHealthCtl.paused && afterHealthCtl.mode === "ACT") {
        setVmStopPendingRef(null);
        if (onVmStopPending) {
          onVmStopPending({ pending: false, cleared_by: "resumed_during_health", gen: afterHealthCtl.gen });
        }
        return false;
      }
      // Audit #91A P0.4: Advance STOP generation STRICTLY beyond observed VM `min_control_gen`
      // floor (`floor + 1`) so any delayed same-generation `/resume(floor)` is rejected as stale!
      let retryGen = Math.max(pending.gen, afterHealthCtl.gen, vmFloorGenRef() + 1);
      if (retryGen > localTransitionGenRef()) {
        setLocalTransitionGenRef(retryGen);
      }
      if (retryGen > activeStopGenRef()) {
        setActiveStopGenRef(retryGen);
      }
      if (retryGen > controlRef().gen) {
        setControlRef(cur => ({ ...cur, gen: Math.max(cur.gen, retryGen) }));
      }
      if (retryGen > pending.gen && onControlGenSync) {
        onControlGenSync({ min_control_gen: retryGen, vm_paused: true, synced: healthSyncedRef() });
      }

      const isRetrySuperseded = (g: number): boolean => {
        const c = controlRef();
        return (
          (!c.paused && c.mode === "ACT") ||
          (localTransitionGenRef() > g && resumeFailedGenRef() < localTransitionGenRef())
        );
      };

      const txRes = await executePauseAndReleaseTransaction(pending.reason, retryGen, isRetrySuperseded);
      const vmPauseAck = txRes.vmPauseAck;
      const vmReleaseAck = txRes.vmReleaseAck;
      const txGenMatched = txRes.txGenMatched;
      retryGen = txRes.gen;

      if (txRes.superseded || isRetrySuperseded(retryGen)) {
        return false;
      }

      setControlRef(cur =>
        cur.gen === retryGen && (cur.paused || cur.mode !== "ACT")
          ? { ...cur, vmPaused: cur.vmPaused || (vmPauseAck && txGenMatched) }
          : cur
      );

      const hadLease = leaseRef();
      let leaseReleased = false;
      if (hadLease && leaseGenRef() <= retryGen && vmPauseAck && vmReleaseAck && txGenMatched) {
        setLeaseRef(false);
        setLeaseGenRef(0);
        setActiveLmbHoldIdRef(null);
        setActRecoveryRequiredRef(false);
        leaseReleased = true;
        onLeaseRelease({
          holder: "motor",
          reason: "aborted_retry:" + pending.reason,
          tick_seq: lastTickSeqRef(),
          vm_pause_ack: vmPauseAck,
          vm_release_ack: vmReleaseAck,
        });
      }

      if (vmPauseAck && vmReleaseAck && txGenMatched) {
        setVmStopPendingRef(null);
        if (onVmStopPending) {
          onVmStopPending({
            pending: false,
            reason: pending.reason,
            gen: retryGen,
            vm_pause_ack: true,
            vm_release_ack: true,
            tx_gen_matched: true,
          });
        }
        onAborted({
          reason: pending.reason,
          phase: "vm_abort_retry",
          gen: retryGen,
          tick_seq: lastTickSeqRef(),
          vm_pause_ack: true,
          vm_release_ack: true,
          tx_gen_matched: true,
          lease_held_before: hadLease,
          lease_released: leaseReleased,
          superseded: false,
        });
        return true;
      }

      setVmStopPendingRef({ ...pending, gen: retryGen });
      return false;
    } finally {
      setVmStopRetryBusyRef(false);
    }
  };

  /** Execute one motor chunk as 6 strictly validated normalized slices on live VM `POST /act`. */
  async function action({
    dx,
    dy,
    wheel,
    keys,
  }: {
    dx: number;
    dy: number;
    wheel: number;
    keys: string[][];
  }) {
    const meta = inFlightTick();
    const signal = meta ? meta.signal : undefined;
    const expectedGen = meta ? meta.gen : controlRef().gen;

    // Immediate pre-/act safety fence: a killed/paused/superseded or unsynced motor NEVER emits /act.
    if (!healthSyncedRef()) {
      if (onActError) {
        onActError({
          reason: "health_sync_failed",
          tick_seq: meta?.tick_seq ?? 0,
        });
      }
      return "error: health_not_synced";
    }
    if (!canAct(expectedGen, signal)) {
      onAborted({
        reason: String((signal && signal.reason) || "control_fenced_before_act"),
        phase: "pre_act",
        tick_seq: meta?.tick_seq ?? 0,
      });
      return "aborted";
    }

    // P2 #25: Strict 6-slice validation matching `official/client/lumine2_client/model/action_protocol.py`.
    const validated = validateAndBuildActSlices(dx, dy, wheel, keys);
    if (!validated.ok) {
      if (onActError) {
        onActError({
          reason: "invalid_action",
          error: validated.error,
          dx,
          dy,
          wheel,
          slice_count: Array.isArray(keys) ? keys.length : -1,
          tick_seq: meta?.tick_seq ?? 0,
        });
      }
      return `error: invalid_action: ${validated.error}`;
    }

    const slices = finishClicksInChunk(validated.slices, leaseRef());
    // Audit #91A P0: Re-verify strict transition & generation fence immediately before
    // acquiring lease or sending POST /act so zero old-gen `/act` can fire mid-transition.
    const actGen = Math.max(controlRef().gen, vmFloorGenRef());
    if (actGen !== expectedGen || !canAct(expectedGen, signal)) {
      onAborted({
        reason: String((signal && signal.reason) || "transition_fenced_before_act"),
        phase: "pre_act",
        tick_seq: meta?.tick_seq ?? 0,
        expected_gen: expectedGen,
        current_gen: Math.max(actGen, localTransitionGenRef()),
      });
      return "aborted";
    }
    const anyHoldsLb = slicesHoldButton(slices, "LMB");
    const lastSliceHoldsLb = slices.length > 0 && slices[slices.length - 1].keys.includes("LMB");
    const wasHolding = leaseRef();
    // Only a stroke takes the motor lease: a press that is still down when the chunk
    // ends, or one held for three or more slices. A click that completes inside the
    // chunk does not. Taking the lease for every click advanced the control
    // generation on each one, so a motor clicking a few times per second fenced
    // every planner reply as stale and the planner could never say "done".
    const lbSliceCount = slices.filter(sl => sl.keys.includes("LMB")).length;
    const takesLease = lastSliceHoldsLb || lbSliceCount >= 3;
    const acquiredForThisAct = takesLease && !wasHolding;

    if (acquiredForThisAct) {
      setLeaseRef(true);
      setLeaseGenRef(actGen);
      onLeaseAcquire({ holder: "motor", reason: "lb_drag", tick_seq: meta?.tick_seq ?? 0 });
    }

    let res;
    try {
      res = await fetchVm("/act", {
        method: "POST",
        headers: buildVmHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          slices,
          mouse_scale: DEFAULT_MOUSE_SCALE,
          slice_s: DEFAULT_SLICE_S,
          sync: true,
          control_gen: actGen,
          min_control_gen: actGen,
        }),
        signal,
      });
    } catch (e: unknown) {
      const err = e as { name?: string; message?: string };
      if ((err && err.name === "AbortError") || (signal && signal.aborted)) {
        onAborted({
          reason: String((signal && signal.reason) || err?.name || "AbortError"),
          phase: "act",
          tick_seq: meta?.tick_seq ?? 0,
        });
        return "aborted";
      }
      // Audit #94A P0: Never continue silently after /act transport loss (VM physical state is unknown)!
      // Emit error with recovery_triggered=true AND run compensating /pause + /release_held immediately.
      if (onActError) {
        onActError({
          reason: String(err?.message || e),
          status: 0,
          lmb_held: leaseRef(),
          recovery_triggered: true,
          tick_seq: meta?.tick_seq ?? 0,
        });
      }
      await issueCompensatingStop("act_transport_failed", actGen, "QUIET_HOLD", true);
      return "error: act_transport_failed";
    }

    let actData: Record<string, unknown> | null = null;
    try {
      const parsed = await res.json();
      if (parsed && typeof parsed === "object") {
        actData = parsed as Record<string, unknown>;
      }
    } catch (_e) {
      actData = null;
    }

    // Fail-closed contract matching live `in_vm_stream_agent.py` (Audit #91A P1.1 + #92A P1 #5 + #93A P0-13):
    //   - HTTP 200, JSON object
    //   - Strict boolean checks: `ok === true`, `executed === true`, `partial === false || undefined`,
    //     `aborted === false || undefined`, `paused === false || undefined`,
    //     `stale_gen === false || undefined`, `stroke_complete` Boolean if present
    //   - Explicit exact slice counts: at least one of `slices_completed` / `committed_slices` /
    //     `executed_slices` MUST be present and EVERY present count MUST strictly equal `slices.length`
    //     (reject `{ok:true, executed:true}` alone AND reject over-count e.g. 7 for 6!)
    //   - Valid non-negative generation floor: `min_control_gen` MUST be a safe integer in `[0, actGen]`
    //     (reject missing, negative `-1`, non-integer, or `> actGen`)
    //   - Explicit consistent physical held state: `lmb_held` MUST be boolean, `held` MUST be an array
    //     of non-empty strings (reject missing or `held:[42]`), and `lmb_held` MUST match LMB/LB presence
    //   - Explicit `release_fault` and non-empty `error` / `errors` fail closed
    const requestedFreshInput =
      dx !== 0 ||
      dy !== 0 ||
      wheel !== 0 ||
      acquiredForThisAct ||
      (anyHoldsLb && !lastSliceHoldsLb) ||
      slices.some(sl => sl.keys.some(k => k !== "LMB"));
    const v = validateActAckPure(
      res.status,
      actData,
      actGen,
      slices.length,
      requestedFreshInput,
      wasHolding,
      continuesLmbHold(slices),
      activeLmbHoldIdRef(),
      maxLmbHoldIdSeenRef(),
      lastWatchdogReleaseCountRef()
    );
    const {
      actOk,
      failReason,
      isValidActObj,
      isPartial,
      hasReleaseFault,
      hasHoldId,
      rawHoldId,
      badHoldIdType,
      badHoldIdMonotonic,
      badHoldIdZeroWhileHeld,
      holdIdChangedMidDrag,
      hasWdCnt,
      rawWdCnt,
      badWdCntType,
      watchdogReleasedMidDrag,
    } = v;

    if (!actOk) {
      // Audit #90A/#91A P1.1 & #92A P1 #5 Physical Lease: ONLY roll back an optimistically acquired
      // motor lease when VM explicitly returns a clean non-contradictory rejection (`ok === false &&
      // executed === false`), HTTP 200, `!isPartial`, `!hasReleaseFault`, actual VM held state
      // (`lmb_held === false && Array.isArray(held) && held.length === 0`), AND at least one explicit
      // integer committed-step/slice counter === 0 with ZERO non-zero/invalid counters across
      // `committed_steps`, `committed_slices`, `steps_committed`, `executed_slices`, and
      // `slices_completed`. Otherwise keep lease HELD (`lmb_held=true`) until confirmed `/release_held`!
      const vmConfirmsNotHeld = Boolean(
        isValidActObj &&
          actData.ok === false &&
          actData.executed === false &&
          actData.lmb_held === false &&
          Array.isArray(actData.held) &&
          actData.held.length === 0
      );
      const countFields =
        isValidActObj
          ? [
              actData.committed_steps,
              actData.committed_slices,
              actData.steps_committed,
              actData.executed_slices,
              actData.slices_completed,
            ].filter(v => v !== undefined)
          : [];
      const hasExplicitZeroSteps =
        countFields.length > 0 &&
        countFields.every(v => typeof v === "number" && Number.isInteger(v) && v === 0);
      const cleanZeroStepRejection = Boolean(
        res.status === 200 &&
          !isPartial &&
          !hasReleaseFault &&
          vmConfirmsNotHeld &&
          hasExplicitZeroSteps
      );
      if (
        cleanZeroStepRejection &&
        acquiredForThisAct &&
        leaseRef() &&
        leaseGenRef() === actGen
      ) {
        setLeaseRef(false);
        setLeaseGenRef(0);
        setActiveLmbHoldIdRef(null);
        onLeaseRelease({
          holder: "motor",
          reason: `act_rejected:${failReason}`,
          tick_seq: meta?.tick_seq ?? 0,
          no_steps_committed: true,
        });
      }
      // Audit #94A P0: Trigger immediate safe release recovery on uncertain server/transport errors
      // (HTTP 5xx, unparseable JSON, broken hold_id / watchdog release mid-drag), and latch
      // `actRecoveryRequiredRef` on uncertain partial/invalid acks so subsequent ticks NEVER
      // continue silently without verified release recovery!
      const needsImmediateRecovery = Boolean(
        res.status >= 500 ||
          res.status === 0 ||
          (res.status === 200 && !isValidActObj) ||
          holdIdChangedMidDrag ||
          watchdogReleasedMidDrag ||
          badHoldIdType ||
          badHoldIdMonotonic ||
          badHoldIdZeroWhileHeld
      );
      if (!cleanZeroStepRejection && (leaseRef() || anyHoldsLb || isPartial || hasReleaseFault)) {
        setActRecoveryRequiredRef(true);
      }
      if (onActError) {
        onActError({
          reason: failReason,
          status: res.status,
          partial: isPartial,
          release_fault: hasReleaseFault,
          lmb_held: leaseRef(),
          recovery_triggered: needsImmediateRecovery,
          response: actData,
          control_gen: actGen,
          tick_seq: meta?.tick_seq ?? 0,
        });
      }
      if (needsImmediateRecovery) {
        await issueCompensatingStop(`act_recovery:${failReason}`, actGen, "QUIET_HOLD", true);
      }
      return "error: act_failed";
    }

    // Audit #88A P1.1 & #91A P0: Re-check live control & transition state AFTER awaiting POST /act
    // BEFORE updating step counters, releasing lease, or invoking onStepDone!
    const postCtl = controlRef();
    if (
      (signal && signal.aborted) ||
      hasPendingTransition() ||
      localTransitionGenRef() > expectedGen ||
      postCtl.gen !== expectedGen ||
      postCtl.paused ||
      postCtl.vmPaused ||
      postCtl.mode !== "ACT"
    ) {
      onAborted({
        reason: String((signal && signal.reason) || "control_fenced_after_act"),
        phase: "post_act",
        tick_seq: meta?.tick_seq ?? 0,
        expected_gen: expectedGen,
        current_gen: Math.max(postCtl.gen, localTransitionGenRef()),
      });
      return "aborted";
    }

    // Audit #91A P1.1 & #92A P1 #5: Require literal Boolean `stroke_complete === true` AND reconcile
    // actual VM held state (both acquiring if VM reports held LMB and releasing only when unheld)!
    const vmStillHoldingLb = Boolean(
      isValidActObj &&
        (actData.lmb_held === true ||
          (Array.isArray(actData.held) && actData.held.includes("LMB")))
    );
    if (vmStillHoldingLb && !leaseRef()) {
      setLeaseRef(true);
      setLeaseGenRef(actGen);
      onLeaseAcquire({
        holder: "motor",
        reason: "vm_act_lmb_held",
        tick_seq: meta?.tick_seq ?? 0,
      });
    }
    const strokeComplete = Boolean(isValidActObj && actData.stroke_complete === true);
    if (hasHoldId && !badHoldIdType) {
      const hid = rawHoldId as number;
      if (hid > maxLmbHoldIdSeenRef()) {
        setMaxLmbHoldIdSeenRef(hid);
      }
      if (vmStillHoldingLb) {
        if (activeLmbHoldIdRef() === null) {
          setActiveLmbHoldIdRef(hid);
        }
      } else {
        setActiveLmbHoldIdRef(null);
      }
    } else if (!vmStillHoldingLb) {
      setActiveLmbHoldIdRef(null);
    }
    if (hasWdCnt && !badWdCntType) {
      setLastWatchdogReleaseCountRef(rawWdCnt as number);
    }
    if (leaseRef() && !vmStillHoldingLb && (!lastSliceHoldsLb || strokeComplete)) {
      setLeaseRef(false);
      setLeaseGenRef(0);
      setActiveLmbHoldIdRef(null);
      onLeaseRelease({
        holder: "motor",
        reason: strokeComplete ? "stroke_complete" : "lb_release",
        tick_seq: meta?.tick_seq ?? 0,
      });
    }

    const nextStep = stepCountRef() + 1;
    setStepCountRef(nextStep);
    setStepCount(nextStep);
    const actCursorNorm = isValidNormPoint(actData?.cursor_norm)
      ? (actData!.cursor_norm as [number, number])
      : null;
    if (actCursorNorm) {
      setLastCursorNormRef(actCursorNorm);
    }
    onStepDone({
      step: nextStep,
      tick_seq: meta?.tick_seq ?? 0,
      frame_bytes: meta?.frame_bytes ?? 0,
      dx,
      dy,
      wheel,
      slices,
      cursor_norm: actCursorNorm,
      moved: dx !== 0 || dy !== 0 || wheel !== 0 || anyHoldsLb,
      // True when the chunk moved, scrolled or pressed anything. An idle chunk
      // (0 0 0 with empty slices) leaves the screen as the planner last saw it.
      had_input: dx !== 0 || dy !== 0 || wheel !== 0 || slices.some(sl => sl.keys.length > 0),
    });
    return "ok";
  }

  const runTick = async (tickPayload: {
    tick_seq?: number;
    force_keyframe?: boolean;
    retry_stop_only?: boolean;
  }) => {
    if (tickPayload?.retry_stop_only) {
      if (vmStopPendingRef()) {
        await retryPendingVmStop();
      }
      return;
    }
    if (busyRef()) {
      // Latest-only coalescing while a motor tick is in flight: overwrite stale pending tick!
      setPendingTickRef(tickPayload);
      return;
    }
    const nextSeen = tickSeenRef() + 1;
    setTickSeenRef(nextSeen);
    const tickSeq = Number(tickPayload?.tick_seq || nextSeen);
    setLastTickSeqRef(tickSeq);

    const preCtl = controlRef();
    if (actRecoveryRequiredRef() && !preCtl.paused && preCtl.mode === "ACT") {
      // Audit #94A P0: Never continue issuing /act ticks after an uncertain execution fault!
      await issueCompensatingStop("uncertain_act_recovery", preCtl.gen, "QUIET_HOLD", true);
      return;
    }
    if (
      preCtl.paused ||
      preCtl.vmPaused ||
      preCtl.mode !== "ACT" ||
      hasPendingTransition() ||
      localTransitionGenRef() > preCtl.gen
    ) {
      if ((preCtl.paused || preCtl.mode !== "ACT") && vmStopPendingRef()) {
        await retryPendingVmStop();
      }
      return;
    }

    setBusyRef(true);
    const c = new AbortController();
    setCtrlRef(c);

    try {
      // Audit #88A/#89A/#90A P0.2: Ensure VM /health min_control_gen floor is adopted BEFORE first /act.
      // If /health failed (e.g. HTTP 503 or empty `{}`), NEVER proceed with generation-0 /act!
      if (!healthSyncedRef()) {
        const synced = await syncVmHealthFloor();
        if (!synced || !healthSyncedRef()) {
          if (onActError) {
            onActError({
              reason: "health_sync_failed",
              tick_seq: tickSeq,
            });
          }
          return;
        }
      }
      const startCtl = controlRef();
      // Audit #90A P0.2 & #91A P0: If VM is paused or a goal/resume transition is pending,
      // NEVER auto-send `/resume` or execute old-generation `/act`!
      if (
        startCtl.paused ||
        startCtl.vmPaused ||
        startCtl.mode !== "ACT" ||
        hasPendingTransition() ||
        localTransitionGenRef() > startCtl.gen ||
        c.signal.aborted
      ) {
        return;
      }
      const startGen = Math.max(startCtl.gen, vmFloorGenRef());

      if (!canAct(startGen, c.signal)) {
        return;
      }

      // 1. Native binary JPEG fetch via Affordance HTTP machine -> data URL.
      const frameHeaders = buildVmHeaders();
      const frameRes = await fetchVm("/frame.jpg", {
        method: "GET",
        ...(frameHeaders ? { headers: frameHeaders } : {}),
        responseEncoding: "data_url",
        signal: c.signal,
      });
      if (!frameRes.ok) {
        if (frameRes.status === 401 && onActError) {
          onActError({
            reason: "vm_unauthorized",
            status: 401,
            phase: "frame",
            tick_seq: tickSeq,
          });
        }
        throw new Error(`GET /frame.jpg failed with HTTP ${frameRes.status}`);
      }
      const frameDataUrl = await frameRes.dataUrl();
      const frameBytes = estimateBase64Bytes(frameDataUrl);
      const hdrCursor = parseCursorHeader(frameRes.headers.get("x-cursor-norm"));
      if (hdrCursor) {
        setLastCursorNormRef(hdrCursor);
      }

      // Re-check live control ref immediately AFTER frame fetch.
      if (!canAct(startGen, c.signal)) {
        return;
      }

      const shouldReportKeyframe =
        Boolean(tickPayload?.force_keyframe) ||
        stepCountRef() === 0 ||
        (keyframeEvery > 0 && tickSeq % keyframeEvery === 0);
      const isFirstFrameInGen = startGen > lastKeyframeGenRef();

      if (shouldReportKeyframe || isFirstFrameInGen) {
        setLastKeyframeGenRef(startGen);
      }

      onFrame({
        tick_seq: tickSeq,
        control_gen: startGen,
        frame_bytes: frameBytes,
        cursor_norm: lastCursorNormRef(),
        keyframe: shouldReportKeyframe,
        frame_data_url: shouldReportKeyframe || isFirstFrameInGen ? frameDataUrl : null,
        frame_provenance: "vm_motor",
      });

      // Bounded sliding window with intentional rollover well below 32,768 tokens.
      // The rollover bounds the context this app keeps for a token-level (SGLang) motor
      // binding. The SASH motor server keeps and bounds the episode itself, so there is
      // nothing here to roll over, and resetting it every few steps erased the motor's
      // memory of what it had just done: it would repeat a finished click after each
      // reset. (Measured: 90 steps without a reset, flat latency, one click.)
      const turnCap = Math.max(1, Number(maxMotorTurns) || 12);
      let rolloverBanner = "";
      if (!fetchSash && windowTurnsRef() >= turnCap) {
        const cleared = windowTurnsRef();
        const nextRoll = rolloverCountRef() + 1;
        setRolloverCountRef(nextRoll);
        setWindowTurnsRef(0);
        log.reset([]);
        if (fetchSash) {
          try {
            await fetchSash("/reset", { method: "POST", signal: c.signal });
          } catch (_resetErr) {
            // Best-effort SASH KV reset on rollover
          }
          setSashInitializedRef(false);
        }
        rolloverBanner = `[Context rollover #${nextRoll} after ${stepCountRef()} steps] `;
        if (onRollover) {
          onRollover({
            rollover: nextRoll,
            cleared_turns: cleared,
            total_steps: stepCountRef(),
            tick_seq: tickSeq,
          });
        }
      }

      // 2. Append multimodal observation + live goal/directive/spatial guidance + mid-drag voice coaching
      //    as a user turn (never mutating system/initial prefix -> exact KV-cache append!).
      const liveCtl = controlRef();
      const objText = liveCtl.rootObjective || "Follow live directives.";
      const dirText = liveCtl.directive || objText;
      const parts: string[] = [
        `${rolloverBanner}tick=${tickSeq}`,
        `Objective: ${objText}`,
        `Directive: ${dirText}`,
      ];
      const liveCoach = coachingNotesRef();
      if (liveCoach.length > 0) {
        parts.push(`Coaching: ${liveCoach.slice(-3).join("; ")}`);
      }
      const ptText = formatPoint(liveCtl.point);
      if (ptText) parts.push(`Target=${ptText}`);
      const dragText = formatPoint(liveCtl.dragTo);
      if (dragText) parts.push(`DragTo=${dragText}`);
      const pathText = formatPath(liveCtl.path);
      if (pathText) parts.push(`Path=${pathText}`);
      if (liveCtl.until) parts.push(`Until=${liveCtl.until}`);
      const liveCursor = lastCursorNormRef();

      const obsTag = `motor_obs_${tickSeq}_${nextSeen}`;
      let appendedObs = false;
      let modelCallCompleted = false;

      if (fetchSash) {
        // Optional SASH `/v1/chat/completions` backend with live 4-Patch Cursor-Anchored Fovea!
        setInFlightTick({ tick_seq: tickSeq, frame_bytes: frameBytes, gen: startGen, signal: c.signal });
        // Send the system message with every request. The SASH server keeps the
        // episode in its KV cache and matches each request against that cached
        // prefix: a request without the system message is treated as a new
        // conversation with no system prompt, and the motor then fails to
        // produce a valid action (HTTP 500 on every call after the first).
        //
        // The objective lives in the system prompt, as in training, so a new objective
        // is a new episode for the motor server: reset it before the first request.
        // This includes the very first objective. The server may still hold an episode
        // from an earlier client, and it refuses action-only requests (HTTP 409) while
        // that cached history contains anything else.
        const sashObjective = squashText(objText, 2000);
        if (sashObjectiveRef() !== sashObjective) {
          try {
            await fetchSash("/reset", { method: "POST", signal: c.signal });
          } catch (_resetErr) {
            // Best effort: a failed reset shows up as a failed request just below.
          }
          setSashObjectiveRef(sashObjective);
        }
        const sashUserContent: Record<string, unknown>[] = [
          { type: "image_url", image_url: { url: frameDataUrl } },
        ];
        // A planner directive describes the next step. Once the motor has pressed a key or
        // button under it, that step has been taken; sending the same "click X" with every
        // following frame makes the motor click again on each tick (a checkbox was toggled
        // nine times this way). So the step text is dropped after the first press, and the
        // motor judges the result against the objective until the planner, which is about
        // to see the new screen, issues its next directive.
        const directiveKey = `${liveCtl.directive || ""}|${formatPoint(liveCtl.point)}|${formatPoint(liveCtl.dragTo)}`;
        if (hintDirectiveRef() !== directiveKey) {
          setHintDirectiveRef(directiveKey);
          setHintSpentRef(false);
        }
        const sashHint = hintSpentRef() ? "" : formatMotorHint(liveCtl, objText, liveCoach);
        if (sashHint) sashUserContent.push({ type: "text", text: sashHint });
        const sashMsgs: Record<string, unknown>[] = [
          {
            role: "system",
            content: TRAINED_MOTOR_SYSTEM_PROMPT.replace(TRAINED_MOTOR_PROMPT_SLOT, sashObjective),
          },
          { role: "user", content: sashUserContent },
        ];
        const sashBody: Record<string, unknown> = {
          messages: sashMsgs,
          max_tokens: 64,
          temperature: 0.0,
          action_only: true,
        };
        if (liveCursor) {
          sashBody.cursor_xy = liveCursor;
        }
        const sashRes = await fetchSash("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(sashBody),
          signal: c.signal,
        });
        if (!sashRes.ok) {
          throw new Error(`SASH /v1/chat/completions failed with HTTP ${sashRes.status}`);
        }
        const sashJson = (await sashRes.json()) as {
          choices?: { message?: { content?: string } }[];
        };
        setSashInitializedRef(true);
        setWindowTurnsRef(n => n + 1);
        if (!canAct(startGen, c.signal)) {
          onAborted({
            reason: String(c.signal.reason || "control_fenced_after_sash_model"),
            phase: "model",
            tick_seq: tickSeq,
          });
        } else {
          const replyText = String(sashJson?.choices?.[0]?.message?.content || "");
          const parsedAct = parseLumineActionText(replyText);
          if (!parsedAct.ok) {
            if (onActError) {
              onActError({
                reason: "invalid_sash_action",
                error: parsedAct.error,
                reply_preview: replyText.slice(0, 120),
                tick_seq: tickSeq,
              });
            }
          } else {
            const actResult = await action({
              dx: parsedAct.dx,
              dy: parsedAct.dy,
              wheel: parsedAct.wheel,
              keys: parsedAct.keys,
            });
            if (actResult === "ok" && parsedAct.keys.some(ks => ks.length > 0)) {
              setHintSpentRef(true);
            }
          }
        }
      } else {
        try {
          log.append({
            kind: "input",
            obs_tag: obsTag,
            content: [
              { type: "image_url", image_url: { url: frameDataUrl } },
              { type: "text", text: parts.join(" | ") },
            ],
          });
          appendedObs = true;

          setInFlightTick({ tick_seq: tickSeq, frame_bytes: frameBytes, gen: startGen, signal: c.signal });

          // 3. Call Lumine-2 model (syntax="lumine", keep_replies=true) and check live control
          //    ref AGAIN immediately after model() before dispatching /act!
          const out = await log.call(undefined, { signal: c.signal });
          modelCallCompleted = true;
          setWindowTurnsRef(n => n + 1);

          if (out.aborted || !canAct(startGen, c.signal)) {
            log.close(out, "aborted");
            onAborted({
              reason: String(c.signal.reason || (out.aborted ? "model_aborted" : "control_fenced_after_model")),
              phase: "model",
              tick_seq: tickSeq,
            });
          } else {
            await log.dispatch(out);
          }
        } catch (modelErr: unknown) {
          // P2 #24: Roll back orphaned observation on rejected/failed model call so repeated
          // rejections NEVER accumulate leaked frames in unbounded history!
          if (appendedObs && !modelCallCompleted) {
            try {
              const curRecords = await log.read(0, 1000000);
              const cleaned = curRecords.filter(r => !r || r.obs_tag !== obsTag);
              log.reset(cleaned);
            } catch (_rollbackErr) {
              setWindowTurnsRef(n => n + 1);
            }
          }
          throw modelErr;
        }
      }
    } catch (e: unknown) {
      const err = e as { name?: string; message?: string };
      if ((err && err.name === "AbortError") || c.signal.aborted) {
        onAborted({ reason: String(c.signal.reason || "AbortError"), phase: "io", tick_seq: tickSeq });
      } else {
        onAborted({ reason: String(err?.message || e), phase: "error", tick_seq: tickSeq });
      }
    } finally {
      setInFlightTick(null);
      if (ctrlRef() === c) setCtrlRef(null);
      setBusyRef(false);
      const nextPending = pendingTickRef();
      if (nextPending) {
        setPendingTickRef(null);
        const postCtl = controlRef();
        if (!postCtl.paused && !postCtl.vmPaused && postCtl.mode === "ACT" && !hasPendingTransition()) {
          runTick(nextPending);
        }
      }
    }
  };

  useEvent("motor_tick", runTick);

  useEvent(
    "motor_correction",
    (c: { coaching_notes?: string[]; correction?: string; mid_drag?: boolean; gen?: number }) => {
      if (!c) return;
      if (Array.isArray(c.coaching_notes)) {
        setCoachingNotesRef(c.coaching_notes.filter(x => typeof x === "string" && x.trim().length > 0));
      } else if (typeof c.correction === "string" && c.correction.trim()) {
        setCoachingNotesRef(prev => [...prev.slice(-4), c.correction!.trim()]);
      }
    }
  );

  useEvent(
    "motor_directive",
    (d: {
      directive?: string;
      root_objective?: string;
      point?: [number, number] | null;
      drag_to?: [number, number] | null;
      path?: [number, number][] | null;
      until?: string;
      complete?: boolean;
      mode?: "ACT" | "QUIET_HOLD" | "DONE_QUIET";
      paused?: boolean;
      gen?: number;
    }) => {
      if (!d) return;
      const incomingGen = typeof d.gen === "number" ? d.gen : controlRef().gen;
      if (incomingGen < localTransitionGenRef()) {
        return;
      }
      if (incomingGen > localTransitionGenRef()) {
        setLocalTransitionGenRef(incomingGen);
      }
      const isComplete = Boolean(d.complete) || d.mode === "DONE_QUIET";
      setControlRef(cur => ({
        ...cur,
        gen: Math.max(cur.gen, incomingGen, vmFloorGenRef()),
        rootObjective: typeof d.root_objective === "string" && d.root_objective ? d.root_objective : cur.rootObjective,
        directive: typeof d.directive === "string" && d.directive ? d.directive : cur.directive,
        point: d.point !== undefined ? d.point : cur.point,
        dragTo: d.drag_to !== undefined ? d.drag_to : cur.dragTo,
        path: d.path !== undefined ? d.path : cur.path,
        until: typeof d.until === "string" ? d.until : cur.until,
        mode: isComplete ? "DONE_QUIET" : d.mode || cur.mode,
        paused: isComplete ? true : typeof d.paused === "boolean" ? d.paused : cur.paused,
      }));
    }
  );

  useEvent(
    "motor_resume",
    async (p: {
      reason?: string;
      gen?: number;
      mode?: "ACT";
      directive?: string;
      root_objective?: string;
      point?: [number, number] | null;
      drag_to?: [number, number] | null;
      path?: [number, number][] | null;
      until?: string;
      clear_geometry?: boolean;
      ack_id?: string;
    }) => {
      const preCtl = controlRef();
      const preTargetGen = typeof p?.gen === "number" ? p.gen : preCtl.gen;
      const prePausedFloorStale =
        preCtl.vmPaused && vmFloorGenRef() > 0 && preTargetGen <= vmFloorGenRef();
      if (healthSyncedRef() && (preTargetGen < localTransitionGenRef() || prePausedFloorStale)) {
        const floorGen = Math.max(preCtl.gen, localTransitionGenRef(), vmFloorGenRef());
        if (onControlGenSync) {
          onControlGenSync({
            min_control_gen: floorGen,
            vm_paused: preCtl.vmPaused,
            synced: healthSyncedRef(),
          });
        }
        if (p?.ack_id) {
          await harness.send(
            "root",
            {
              ack_id: p.ack_id,
              gen: floorGen,
              ok: false,
              stale_gen: true,
              current_gen: floorGen,
              reason: "stale_gen_before_resume",
            },
            { event: "vm_resume_ack", priority: "immediate" }
          );
        }
        if (onVmResumeAck) {
          onVmResumeAck({
            ok: false,
            stale_gen: true,
            superseded: false,
            has_ack_id: Boolean(p?.ack_id),
            gen: preTargetGen,
            current_gen: floorGen,
            reason: "stale_gen_before_resume",
          });
        }
        return;
      }

      // Audit #91A P0: Latch strict transition `/act` fence BEFORE any `await` (including
      // `/health` or `/resume`), advance `localTransitionGenRef`, and immediately abort any
      // in-flight old-generation tick so ZERO old-gen `/act` requests can fire mid-transition!
      let fenceGen = Math.max(preCtl.gen, preTargetGen, vmFloorGenRef(), 1);
      if (fenceGen > pendingTransitionGenRef()) {
        setPendingTransitionGenRef(fenceGen);
      }
      if (preTargetGen > localTransitionGenRef()) {
        setLocalTransitionGenRef(preTargetGen);
      }
      const activeTickCtrl = ctrlRef();
      if (activeTickCtrl && !activeTickCtrl.signal.aborted) {
        activeTickCtrl.abort("goal_transition_pending");
      }

      const releaseTransitionFence = (genToClear: number) => {
        if (pendingTransitionGenRef() <= genToClear) {
          setPendingTransitionGenRef(0);
        }
      };

      let ackToSend: {
        ack_id?: string;
        cbPayload?: Record<string, unknown>;
        rootPayload?: Record<string, unknown>;
      } | null = null;

      try {
        let canProceed = true;
        if (!healthSyncedRef()) {
          const synced = await syncVmHealthFloor();
          if (!synced || !healthSyncedRef()) {
            setResumeFailedGenRef(fenceGen);
            if (p?.ack_id) {
              ackToSend = {
                ack_id: p.ack_id,
                rootPayload: {
                  ack_id: p.ack_id,
                  gen: controlRef().gen,
                  ok: false,
                  reason: "health_sync_failed",
                  compensated: false,
                  vm_stop_pending: Boolean(vmStopPendingRef()),
                },
              };
            }
            canProceed = false;
          }
        }
        const cur = controlRef();
        const rawTargetGen = typeof p?.gen === "number" ? p.gen : cur.gen;
        const curPausedFloorStale =
          cur.vmPaused && vmFloorGenRef() > 0 && rawTargetGen <= vmFloorGenRef();
        if (canProceed && (rawTargetGen < localTransitionGenRef() || curPausedFloorStale)) {
          const floorGen = Math.max(cur.gen, localTransitionGenRef(), vmFloorGenRef());
          if (onControlGenSync) {
            onControlGenSync({
              min_control_gen: floorGen,
              vm_paused: cur.vmPaused,
              synced: healthSyncedRef(),
            });
          }
          ackToSend = {
            ack_id: p?.ack_id,
            cbPayload: {
              ok: false,
              stale_gen: true,
              superseded: false,
              has_ack_id: Boolean(p?.ack_id),
              gen: rawTargetGen,
              current_gen: floorGen,
              reason: "stale_gen_before_resume",
            },
            rootPayload: p?.ack_id
              ? {
                  ack_id: p.ack_id,
                  gen: floorGen,
                  ok: false,
                  stale_gen: true,
                  current_gen: floorGen,
                  reason: "stale_gen_before_resume",
                }
              : undefined,
          };
          canProceed = false;
        }
        if (canProceed) {
          const effectiveGen = Math.max(cur.gen, rawTargetGen, vmFloorGenRef());
          fenceGen = Math.max(fenceGen, effectiveGen);
          if (effectiveGen > pendingTransitionGenRef()) {
            setPendingTransitionGenRef(effectiveGen);
          }
          if (effectiveGen > localTransitionGenRef()) {
            setLocalTransitionGenRef(effectiveGen);
          }

          // Re-abort any in-flight old-generation tick before awaiting POST /resume.
          const midTickCtrl = ctrlRef();
          if (midTickCtrl && !midTickCtrl.signal.aborted) {
            midTickCtrl.abort("goal_transition_pending");
          }

          // Audit #89A/#90A/#91A P1.2 + #92A P0.5: Strict `/resume` ack validation:
          //   - HTTP 200
          //   - `ok === true`, `paused === false`
          //   - `stale_gen === false || stale_gen === undefined` (reject non-boolean e.g. `"true"`!)
          //   - `partial === false || partial === undefined` (reject non-boolean e.g. `"true"`!)
          //   - `release_fault === false || release_fault === undefined`
          //   - no truthy `error` or non-empty `errors`, `executed === true || executed === undefined`
          //   - `lmb_held` boolean if present, `held` array if present, no contradictory `released:true` with non-empty `held`
          //   - `!(min_control_gen !== undefined && (invalid || min_control_gen > effectiveGen))`
          //   - On ALL transitions (plain `resume`, `voice_reflex`, `new_goal`, `goal_pivot`), if VM
          //     reports ANY non-empty `held` OR `lmb_held === true` OR local lease is held, MUST run
          //     verified `/release_held` returning `released === true && held.length === 0 && !release_fault`
          //     BEFORE `canAct` can become true (fail closed otherwise)!
          const isGoalTransition = p?.reason === "new_goal" || p?.reason === "goal_pivot";
          const rc = new AbortController();
          setResumeCtrlsRef(prev => ({ ...prev, [effectiveGen]: rc }));
          let vmResumeAck = false;
          let staleGen = false;
          let resumeLmbHeld = false;
          let resumeHasAnyHeld = false;
          let heldCleared = false;
          let resumeFailReason: string | undefined = undefined;
          try {
            const parseResumeResponse = (j: unknown) => {
              const validObj = Boolean(j && typeof j === "object" && !Array.isArray(j));
              const o = validObj ? (j as Record<string, unknown>) : null;
              const vmMinFromResume = o ? adoptVmReturnedFloor(o) : null;
              const minGenExceeds = Boolean(
                o &&
                  o.min_control_gen !== undefined &&
                  (vmMinFromResume === null || vmMinFromResume > effectiveGen)
              );
              const staleFieldOk = Boolean(
                o && (o.stale_gen === false || o.stale_gen === undefined)
              );
              const partialFieldOk = Boolean(
                o && (o.partial === false || o.partial === undefined)
              );
              const releaseFaultOk = Boolean(o && !hasReleaseFaultFlag(o));
              const errorsOk = Boolean(o && !hasNonEmptyErrors(o));
              const executedOk = Boolean(
                o && (o.executed === true || o.executed === undefined)
              );
              const lmbFieldOk = Boolean(
                o && (o.lmb_held === undefined || typeof o.lmb_held === "boolean")
              );
              const heldFieldOk = Boolean(
                o && (o.held === undefined || isValidHeldArray(o.held))
              );
              const heldConsistentOk = Boolean(
                o &&
                  (o.lmb_held === undefined ||
                    o.held === undefined ||
                    !isValidHeldArray(o.held) ||
                    o.lmb_held === (o.held as string[]).some(k => k === "LMB" || k === "LB"))
              );
              const isStale = Boolean(o && (!staleFieldOk || minGenExceeds));
              const lmbHeld = Boolean(
                o &&
                  (o.lmb_held === true ||
                    (isValidHeldArray(o.held) &&
                      (o.held as string[]).some(k => k === "LMB" || k === "LB")))
              );
              const hasAnyHeld = Boolean(
                o && (lmbHeld || (Array.isArray(o.held) && o.held.length > 0))
              );
              const releasedFieldOk = Boolean(
                o &&
                  (o.released === undefined || typeof o.released === "boolean") &&
                  !(o.released === true && hasAnyHeld)
              );
              const ackOk = Boolean(
                o &&
                  o.ok === true &&
                  o.paused === false &&
                  staleFieldOk &&
                  partialFieldOk &&
                  releaseFaultOk &&
                  errorsOk &&
                  executedOk &&
                  lmbFieldOk &&
                  heldFieldOk &&
                  heldConsistentOk &&
                  releasedFieldOk &&
                  !minGenExceeds
              );
              let failReason: string | undefined = undefined;
              if (!ackOk && o) {
                if (!releaseFaultOk) failReason = "release_fault";
                else if (!staleFieldOk || minGenExceeds) failReason = "stale_gen";
                else if (!errorsOk) failReason = "resume_errors";
                else if (!releasedFieldOk) failReason = "contradictory_release_held";
                else if (!lmbFieldOk || !heldFieldOk || !heldConsistentOk) failReason = "invalid_held_state";
                else if (!partialFieldOk) failReason = "invalid_partial_field";
                else if (!executedOk) failReason = "resume_not_executed";
              }
              const heldRejectedByVm = Boolean(
                !ackOk &&
                  o &&
                  o.ok === false &&
                  !isStale &&
                  releaseFaultOk &&
                  hasAnyHeld &&
                  (o.error === undefined ||
                    (typeof o.error === "string" && o.error.startsWith("held_inputs_active")))
              );
              return { ackOk, isStale, lmbHeld, hasAnyHeld, failReason, heldRejectedByVm };
            };

            const clearHeldInputsForResume = async (lmbHeldHint: boolean): Promise<boolean> => {
              let relVerified = false;
              try {
                const relRes = await fetchVm("/release_held", {
                  method: "POST",
                  headers: buildVmHeaders({ "Content-Type": "application/json" }),
                  body: JSON.stringify({
                    reason: isGoalTransition ? "goal_clear_held" : "resume_clear_held",
                    control_gen: effectiveGen,
                    min_control_gen: effectiveGen,
                  }),
                  signal: rc.signal,
                });
                if (relRes.status === 200) {
                  const rj = await relRes.json();
                  relVerified = isStrictReleaseAck(rj, { maxGen: effectiveGen });
                }
              } catch (_e) {
                relVerified = false;
              }
              if (relVerified) {
                setActiveLmbHoldIdRef(null);
                setActRecoveryRequiredRef(false);
                if (leaseRef()) {
                  setLeaseRef(false);
                  setLeaseGenRef(0);
                  onLeaseRelease({
                    holder: "motor",
                    reason: isGoalTransition ? "goal_clear_held" : "resume_clear_held",
                    tick_seq: lastTickSeqRef(),
                    goal_transition_cleanup: true,
                  });
                }
                return true;
              }
              if (lmbHeldHint && !leaseRef()) {
                setLeaseRef(true);
                setLeaseGenRef(effectiveGen);
                onLeaseAcquire({
                  holder: "motor",
                  reason: "vm_resume_lmb_held",
                  tick_seq: lastTickSeqRef(),
                });
              }
              return false;
            };

            setVmResumeSentRef(true);
            const res = await fetchVm("/resume", {
              method: "POST",
              headers: buildVmHeaders({ "Content-Type": "application/json" }),
              body: JSON.stringify({
                reason: p?.reason || "motor_resume",
                control_gen: effectiveGen,
                min_control_gen: effectiveGen,
              }),
              signal: rc.signal,
            });
            if (res.status === 401) {
              resumeFailReason = "vm_unauthorized";
            } else if (res.status === 200) {
              const j = await res.json();
              const parsed1 = parseResumeResponse(j);
              vmResumeAck = parsed1.ackOk;
              staleGen = parsed1.isStale;
              resumeLmbHeld = parsed1.lmbHeld;
              resumeHasAnyHeld = parsed1.hasAnyHeld;
              resumeFailReason = parsed1.failReason;

              // Audit #94A P1 (Production VM `/resume` parity): Production `in_vm_stream_agent.py`
              // rejects `/resume` while held inputs exist (`held_inputs_active`). Release held inputs
              // via verified `/release_held` FIRST, then retry `/resume` once at the same generation!
              if (
                parsed1.heldRejectedByVm &&
                !rc.signal.aborted &&
                localTransitionGenRef() === effectiveGen &&
                controlRef().gen <= effectiveGen
              ) {
                const cleared = await clearHeldInputsForResume(resumeLmbHeld);
                if (!cleared) {
                  heldCleared = false;
                  vmResumeAck = false;
                  resumeFailReason = "vm_release_held_failed";
                } else if (
                  !rc.signal.aborted &&
                  localTransitionGenRef() === effectiveGen &&
                  controlRef().gen <= effectiveGen
                ) {
                  setVmResumeSentRef(true);
                  const res2 = await fetchVm("/resume", {
                    method: "POST",
                    headers: buildVmHeaders({ "Content-Type": "application/json" }),
                    body: JSON.stringify({
                      reason: p?.reason || "motor_resume",
                      control_gen: effectiveGen,
                      min_control_gen: effectiveGen,
                    }),
                    signal: rc.signal,
                  });
                  if (res2.status === 401) {
                    vmResumeAck = false;
                    resumeFailReason = "vm_unauthorized";
                  } else if (res2.status === 200) {
                    const j2 = await res2.json();
                    const parsed2 = parseResumeResponse(j2);
                    vmResumeAck = parsed2.ackOk;
                    staleGen = parsed2.isStale;
                    resumeLmbHeld = parsed2.lmbHeld;
                    resumeHasAnyHeld = parsed2.hasAnyHeld;
                    resumeFailReason = parsed2.failReason;
                    if (vmResumeAck && !resumeHasAnyHeld) {
                      heldCleared = true;
                    }
                  } else {
                    vmResumeAck = false;
                  }
                }
              }
            }

            // Audit #92A P0.5: NEVER allow `canAct` to become true while ANY input is held
            // (`held.length > 0 || lmb_held === true || leaseRef()`) on ANY resume transition!
            // Require verified `/release_held` returning `released === true && held.length === 0 && !release_fault`.
            if (
              vmResumeAck &&
              !rc.signal.aborted &&
              localTransitionGenRef() === effectiveGen &&
              controlRef().gen <= effectiveGen
            ) {
              if (resumeHasAnyHeld || leaseRef()) {
                const cleared = await clearHeldInputsForResume(resumeLmbHeld);
                if (cleared) {
                  heldCleared = true;
                } else {
                  heldCleared = false;
                  vmResumeAck = false;
                  resumeFailReason = "vm_release_held_failed";
                }
              } else {
                heldCleared = true;
              }
            }
          } catch (_e) {
            vmResumeAck = false;
          } finally {
            setResumeCtrlsRef(prev => {
              if (prev[effectiveGen] !== rc) return prev;
              const next = { ...prev };
              delete next[effectiveGen];
              return next;
            });
          }

          const postCtl = controlRef();
          if (rc.signal.aborted || localTransitionGenRef() !== effectiveGen || postCtl.gen > effectiveGen) {
            releaseTransitionFence(effectiveGen);
            const currentlyStopped = postCtl.paused || postCtl.mode !== "ACT";
            const latestGen = Math.max(postCtl.gen, localTransitionGenRef());
            let compRes: {
              gen: number;
              vmPauseAck: boolean;
              vmReleaseAck: boolean;
              stopPending: boolean;
              superseded: boolean;
            } | null = null;
            if (currentlyStopped) {
              // Audit #91A P0.2: Even when superseded while stopped, if `/resume` succeeded OR had an
              // uncertain outcome (e.g. aborted/network drop after VM may have committed), issue a
              // higher-generation compensating `/pause` + `/release_held` and retain `vm_stop_pending`
              // until BOTH acknowledgements arrive!
              const safeMode: "QUIET_HOLD" | "DONE_QUIET" =
                postCtl.mode === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
              if (vmResumeAck || !postCtl.vmPaused || vmStopPendingRef() !== null) {
                compRes = await issueCompensatingStop(
                  "resume_superseded_while_stopped",
                  Math.max(latestGen, effectiveGen),
                  safeMode,
                  true
                );
              }
            }
            ackToSend = {
              ack_id: p?.ack_id,
              cbPayload: {
                ok: false,
                superseded: true,
                has_ack_id: Boolean(p?.ack_id),
                repaused: Boolean(compRes ? compRes.vmPauseAck : false),
                stale_gen: staleGen,
                gen: effectiveGen,
                current_gen: compRes ? compRes.gen : latestGen,
                compensated: Boolean(compRes),
                vm_pause_ack: compRes ? compRes.vmPauseAck : undefined,
                vm_release_ack: compRes ? compRes.vmReleaseAck : undefined,
                vm_stop_pending: compRes ? compRes.stopPending : Boolean(vmStopPendingRef()),
              },
              rootPayload: p?.ack_id
                ? {
                    ack_id: p.ack_id,
                    gen: compRes ? compRes.gen : latestGen,
                    ok: false,
                    superseded: true,
                    compensated: Boolean(compRes),
                    vm_stop_pending: compRes ? compRes.stopPending : Boolean(vmStopPendingRef()),
                  }
                : undefined,
            };
          } else {
            if (vmResumeAck) {
              // Audit #91A P0.3: Do NOT enable motor ticks (`mode="ACT", paused=false, vmPaused=false`)
              // until Coordinator explicitly commits via `motor_resume_commit`! Store prepared resume
              // so `hasPendingTransition()` blocks `/act` while `vm_resume_ack` is in flight/delayed!
              setPreparedResumeRef({
                gen: effectiveGen,
                reason: p?.reason || "motor_resume",
                held_cleared: heldCleared,
                root_objective: p?.root_objective,
                directive: p?.directive,
                point: p?.point,
                drag_to: p?.drag_to,
                path: p?.path,
                until: p?.until,
                clear_geometry: p?.clear_geometry,
              });
              if (resumeAckDelayMs > 0) {
                await harness.wait({ ms: resumeAckDelayMs });
              }
              const prepAfterDelay = preparedResumeRef();
              const ctlAfterDelay = controlRef();
              if (
                !prepAfterDelay ||
                prepAfterDelay.gen !== effectiveGen ||
                localTransitionGenRef() !== effectiveGen ||
                ctlAfterDelay.gen > effectiveGen
              ) {
                const stoppedAfterDelay = ctlAfterDelay.paused || ctlAfterDelay.mode !== "ACT";
                let delayComp: {
                  gen: number;
                  vmPauseAck: boolean;
                  vmReleaseAck: boolean;
                  stopPending: boolean;
                  superseded: boolean;
                } | null = null;
                if (stoppedAfterDelay && (vmResumeSentRef() || !ctlAfterDelay.vmPaused)) {
                  const safeModeDelay: "QUIET_HOLD" | "DONE_QUIET" =
                    ctlAfterDelay.mode === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
                  delayComp = await issueCompensatingStop(
                    "resume_superseded_after_delay",
                    Math.max(effectiveGen, ctlAfterDelay.gen, localTransitionGenRef()),
                    safeModeDelay,
                    true
                  );
                }
                const latestDelayGen = delayComp
                  ? delayComp.gen
                  : Math.max(ctlAfterDelay.gen, localTransitionGenRef());
                ackToSend = {
                  ack_id: p?.ack_id,
                  cbPayload: {
                    ok: false,
                    superseded: true,
                    has_ack_id: Boolean(p?.ack_id),
                    stale_gen: staleGen,
                    gen: effectiveGen,
                    current_gen: latestDelayGen,
                    compensated: Boolean(delayComp),
                    vm_pause_ack: delayComp ? delayComp.vmPauseAck : undefined,
                    vm_release_ack: delayComp ? delayComp.vmReleaseAck : undefined,
                    vm_stop_pending: delayComp ? delayComp.stopPending : Boolean(vmStopPendingRef()),
                  },
                  rootPayload: p?.ack_id
                    ? {
                        ack_id: p.ack_id,
                        gen: latestDelayGen,
                        ok: false,
                        superseded: true,
                        compensated: Boolean(delayComp),
                        vm_stop_pending: delayComp ? delayComp.stopPending : Boolean(vmStopPendingRef()),
                      }
                    : undefined,
                };
              } else {
                ackToSend = {
                  ack_id: p?.ack_id,
                  cbPayload: {
                    ok: true,
                    superseded: false,
                    has_ack_id: Boolean(p?.ack_id),
                    stale_gen: false,
                    gen: effectiveGen,
                    held_cleared: heldCleared,
                    awaiting_commit: true,
                  },
                  rootPayload: p?.ack_id
                    ? {
                        ack_id: p.ack_id,
                        gen: effectiveGen,
                        ok: true,
                        held_cleared: heldCleared,
                        awaiting_commit: true,
                      }
                    : undefined,
                };
              }
            } else {
              // Audit #91A P0.2: On EVERY uncertain/failed `/resume` outcome (HTTP 502/503/timeout/
              // network drop/strict-ack failure), NEVER commit ACT AND ALWAYS issue a strictly
              // higher-generation compensating `/pause` + `/release_held`, retaining `vm_stop_pending`
              // until BOTH acknowledgements arrive!
              setResumeFailedGenRef(effectiveGen);
              const safeMode: "QUIET_HOLD" | "DONE_QUIET" =
                controlRef().mode === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
              const comp = await issueCompensatingStop(
                resumeFailReason
                  ? `compensating_stop_after_${resumeFailReason}`
                  : "compensating_stop_after_resume_uncertain",
                effectiveGen,
                safeMode,
                false
              );
              ackToSend = {
                ack_id: p?.ack_id,
                cbPayload: {
                  ok: false,
                  superseded: false,
                  has_ack_id: Boolean(p?.ack_id),
                  stale_gen: staleGen,
                  gen: effectiveGen,
                  comp_gen: comp.gen,
                  compensated: true,
                  reason: resumeFailReason,
                  vm_pause_ack: comp.vmPauseAck,
                  vm_release_ack: comp.vmReleaseAck,
                  vm_stop_pending: comp.stopPending,
                },
                rootPayload: p?.ack_id
                  ? {
                      ack_id: p.ack_id,
                      gen: comp.gen,
                      ok: false,
                      compensated: true,
                      reason: resumeFailReason,
                      vm_pause_ack: comp.vmPauseAck,
                      vm_release_ack: comp.vmReleaseAck,
                      vm_stop_pending: comp.stopPending,
                    }
                  : undefined,
              };
            }
          }
        }
      } finally {
        releaseTransitionFence(fenceGen);
      }

      if (ackToSend) {
        if (ackToSend.ack_id && ackToSend.rootPayload) {
          await harness.send(
            "root",
            ackToSend.rootPayload,
            { event: "vm_resume_ack", priority: "immediate" }
          );
        }
        if (ackToSend.cbPayload && onVmResumeAck) {
          onVmResumeAck(ackToSend.cbPayload);
        }
      }
    }
  );

  // Audit #91A P0.3: Separate Coordinator commit required BEFORE enabling motor ticks so `/act`
  // can NEVER fire while `vm_resume_ack` is delayed, unacknowledged, timed out, or 409'd!
  useEvent(
    "motor_resume_commit",
    (p: {
      gen?: number;
      reason?: string;
      root_objective?: string;
      directive?: string;
      point?: [number, number] | null;
      drag_to?: [number, number] | null;
      path?: [number, number][] | null;
      until?: string;
      clear_geometry?: boolean;
    }) => {
      const commitGen = typeof p?.gen === "number" ? p.gen : -1;
      const prep = preparedResumeRef();
      if (!prep || prep.gen !== commitGen) {
        return;
      }
      if (
        commitGen < localTransitionGenRef() ||
        commitGen <= resumeFailedGenRef() ||
        commitGen < controlRef().gen
      ) {
        return;
      }
      // Audit #92A P0.5: Fail closed at commit for ALL resumes/goals if held inputs were not cleared!
      if (prep.held_cleared !== true || leaseRef()) {
        setPreparedResumeRef(null);
        return;
      }
      setPreparedResumeRef(null);
      if (pendingTransitionGenRef() <= commitGen) {
        setPendingTransitionGenRef(0);
      }
      setExplicitResumeSeenRef(true);
      setVmAttachPausedRef(false);
      setVmStopPendingRef(null);
      if (onVmStopPending) {
        onVmStopPending({ pending: false, cleared_by: "resume_commit", gen: commitGen });
      }
      const rootObj = p.root_objective !== undefined ? p.root_objective : prep.root_objective;
      const dir = p.directive !== undefined ? p.directive : prep.directive;
      const pt = p.point !== undefined ? p.point : prep.point;
      const drag = p.drag_to !== undefined ? p.drag_to : prep.drag_to;
      const path = p.path !== undefined ? p.path : prep.path;
      const until = p.until !== undefined ? p.until : prep.until;
      const clearGeom = p.clear_geometry !== undefined ? p.clear_geometry : prep.clear_geometry;
      setControlRef(prev => ({
        ...prev,
        gen: commitGen,
        mode: "ACT",
        paused: false,
        vmPaused: false,
        rootObjective:
          typeof rootObj === "string" && rootObj ? rootObj : prev.rootObjective,
        directive: typeof dir === "string" && dir ? dir : prev.directive,
        point: pt !== undefined ? pt : clearGeom ? null : prev.point,
        dragTo: drag !== undefined ? drag : clearGeom ? null : prev.dragTo,
        path: path !== undefined ? path : clearGeom ? null : prev.path,
        until: typeof until === "string" ? until : clearGeom ? "" : prev.until,
      }));
    }
  );

  // Priority "immediate" abort from Root:
  //   1. Immediately latches paused/mode/gen in controlRef so ZERO further /act calls can start.
  //   2. Aborts in-flight fetch/model/act via AbortController in <5 ms.
  //   3. Ensures VM /health floor is synced, then calls live VM `POST /pause` AND `POST /release_held`
  //      with `{control_gen, min_control_gen}`.
  //   4. Strictly checks `/release_held` (`ok === true && released === true && stale_gen !== true`) and
  //      NEVER lets a delayed stale-gen abort clear a newer generation's motor lease or set vmPaused=true!
  useEvent(
    "abort",
    async (p: {
      reason?: string;
      mode?: "QUIET_HOLD" | "DONE_QUIET";
      paused?: boolean;
      gen?: number;
      ack_id?: string;
    }) => {
      const reason = p?.reason || "kill_switch";
      const targetMode = p?.mode === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
      const curCtl = controlRef();
      const hasExplicitGen = typeof p?.gen === "number" && Number.isSafeInteger(p.gen);
      const requestedGen = hasExplicitGen ? (p.gen as number) : curCtl.gen + 1;

      // Spot-Check #50 Action #3: Prevent rapid async STOP bursts (e.g. 26 consecutive voice kills)
      // from flooding the VM with concurrent out-of-order emergency `/pause` calls and snowballing
      // `control_gen` ahead of Root! If an async abort (`!p?.ack_id`, not `DONE_QUIET`) arrives while
      // Motor & VM are ALREADY confirmed paused with zero pending stop, zero held lease, and zero
      // pending transition, advance local gen cleanly to `max(curCtl.gen, requestedGen, vmFloor)`
      // without firing a redundant HTTP `/pause` storm!
      if (
        !p?.ack_id &&
        reason !== "slow_brain_DONE_QUIET" &&
        curCtl.paused &&
        curCtl.vmPaused &&
        curCtl.mode !== "ACT" &&
        vmStopPendingRef() === null &&
        !leaseRef() &&
        !vmResumeSentRef() &&
        !actRecoveryRequiredRef() &&
        !hasPendingTransition()
      ) {
        const curStopGen = Math.max(curCtl.gen, requestedGen, activeStopGenRef(), vmFloorGenRef());
        if (curStopGen > localTransitionGenRef()) {
          setLocalTransitionGenRef(curStopGen);
        }
        if (curStopGen > activeStopGenRef()) {
          setActiveStopGenRef(curStopGen);
        }
        setControlRef(cur => ({
          ...cur,
          mode: targetMode,
          paused: true,
          gen: Math.max(cur.gen, curStopGen),
        }));
        if (onControlGenSync && curStopGen > requestedGen) {
          onControlGenSync({ min_control_gen: curStopGen, vm_paused: true, synced: healthSyncedRef() });
        }
        onAborted({
          reason,
          phase: "vm_abort",
          gen: curStopGen,
          tick_seq: lastTickSeqRef(),
          vm_pause_ack: true,
          vm_release_ack: true,
          vm_stop_pending: false,
          lease_held_before: false,
          lease_released: false,
          superseded: requestedGen < activeStopGenRef(),
        });
        return;
      }

      const c = ctrlRef();
      setPendingTickRef(null);
      if (c && !c.signal.aborted) {
        c.abort(reason);
      }

      const immediateGen = Math.max(
        requestedGen <= curCtl.gen ? curCtl.gen + 1 : requestedGen,
        vmFloorGenRef() + 1
      );
      if (immediateGen > localTransitionGenRef()) {
        setLocalTransitionGenRef(immediateGen);
      }
      if (immediateGen > activeStopGenRef()) {
        setActiveStopGenRef(immediateGen);
      }
      const prepBeforeAbort = preparedResumeRef();
      if (prepBeforeAbort && prepBeforeAbort.gen <= immediateGen) {
        setPreparedResumeRef(null);
      }
      if (pendingTransitionGenRef() <= immediateGen) {
        setPendingTransitionGenRef(0);
      }

      setControlRef(cur => ({
        ...cur,
        mode: targetMode,
        paused: true,
        gen: Math.max(cur.gen, immediateGen),
      }));
      // Audit #90A/#91A P0.3: Cancel any in-flight `/resume` from an earlier or equal generation
      // so a timed-out or superseded `/resume` cannot commit a rejected goal!
      const activeResumes = resumeCtrlsRef();
      for (const genKey of Object.keys(activeResumes)) {
        const gNum = Number(genKey);
        const rc = activeResumes[gNum];
        if (rc && gNum <= immediateGen && !rc.signal.aborted) {
          rc.abort(reason);
        }
      }

      // Audit #92A P0.4: NEVER block emergency STOP on `/health` (even when `/health` is 503 or
      // hung in flight)! Send `emergency: true` on `/pause` AND `/release_held` immediately, and
      // escalate from VM's returned `min_control_gen` if `stale_gen: true`!
      let pauseGen = Math.max(immediateGen, vmFloorGenRef() + 1);
      if (pauseGen > localTransitionGenRef()) {
        setLocalTransitionGenRef(pauseGen);
      }
      if (pauseGen > activeStopGenRef()) {
        setActiveStopGenRef(pauseGen);
      }
      if (pauseGen > controlRef().gen) {
        setControlRef(cur => ({ ...cur, gen: Math.max(cur.gen, pauseGen) }));
      }
      if (pauseGen > requestedGen && onControlGenSync) {
        onControlGenSync({ min_control_gen: pauseGen, vm_paused: true, synced: healthSyncedRef() });
      }

      const isAbortSupersededAt = (g: number): boolean => {
        const c = controlRef();
        return (
          (!c.paused && c.mode === "ACT") ||
          (preparedResumeRef() !== null && (preparedResumeRef()?.gen ?? 0) > g) ||
          activeStopGenRef() > g ||
          (localTransitionGenRef() > g && resumeFailedGenRef() < localTransitionGenRef()) ||
          (c.gen > g && resumeFailedGenRef() < c.gen)
        );
      };

      let vmPauseAck = false;
      let vmReleaseAck = false;
      let txGenMatched = false;
      let txSuperseded = isAbortSupersededAt(pauseGen);
      if (!txSuperseded) {
        const txRes = await executePauseAndReleaseTransaction(reason, pauseGen, isAbortSupersededAt);
        vmPauseAck = txRes.vmPauseAck;
        vmReleaseAck = txRes.vmReleaseAck;
        txGenMatched = txRes.txGenMatched;
        txSuperseded = txRes.superseded;
        pauseGen = txRes.gen;
      }

      // Audit #89A/#90A P1.1 & #91A P0.2 & #94A P0:
      // - If a newer ACTIVE generation (e.g. gen-11 resume) superseded this abort (e.g. gen-10 stop)
      //   while /pause or /release_held was delayed, MUST NOT clear its lease or set vmPaused=true.
      // - If a delayed FAILED stop was only superseded by another FAILED resume (still stopped, no
      //   newer confirmed stop), retain `vm_stop_pending` so background retries confirm pause+release!
      const postAbortCtl = controlRef();
      const supersededByActive =
        (!postAbortCtl.paused && postAbortCtl.mode === "ACT") ||
        (preparedResumeRef() !== null && (preparedResumeRef()?.gen ?? 0) > pauseGen);
      const supersededByNewerStop = activeStopGenRef() > pauseGen;
      const abortSuperseded =
        txSuperseded ||
        supersededByActive ||
        supersededByNewerStop ||
        (localTransitionGenRef() > pauseGen && resumeFailedGenRef() < localTransitionGenRef()) ||
        (postAbortCtl.gen > pauseGen && resumeFailedGenRef() < postAbortCtl.gen);

      let stopPending = false;
      if (!abortSuperseded) {
        setControlRef(cur =>
          cur.gen === pauseGen && (cur.paused || cur.mode !== "ACT")
            ? { ...cur, vmPaused: cur.vmPaused || (vmPauseAck && txGenMatched) }
            : cur
        );
        // Audit #90A P0.2 + #94A P0: Require BOTH pause AND release confirmed at the SAME matched
        // generation (`txGenMatched === true`) before clearing `vm_stop_pending` or acknowledging STOP!
        if (!vmPauseAck || !vmReleaseAck || !txGenMatched) {
          stopPending = true;
          setVmStopPendingRef({ reason, gen: pauseGen, mode: targetMode });
          if (onVmStopPending) {
            onVmStopPending({
              pending: true,
              reason,
              gen: pauseGen,
              vm_pause_ack: vmPauseAck,
              vm_release_ack: vmReleaseAck,
              tx_gen_matched: txGenMatched,
            });
          }
        } else {
          setVmStopPendingRef(null);
          if (onVmStopPending) {
            onVmStopPending({
              pending: false,
              reason,
              gen: pauseGen,
              vm_pause_ack: true,
              vm_release_ack: true,
              tx_gen_matched: true,
            });
          }
        }
      } else if (
        (!vmPauseAck || !vmReleaseAck || !txGenMatched) &&
        !supersededByActive &&
        !supersededByNewerStop &&
        (postAbortCtl.paused || postAbortCtl.mode !== "ACT") &&
        vmStopPendingRef() === null &&
        !postAbortCtl.vmPaused
      ) {
        const recoveryGen = Math.max(pauseGen, localTransitionGenRef(), vmFloorGenRef() + 1);
        stopPending = true;
        setVmStopPendingRef({ reason, gen: recoveryGen, mode: targetMode });
        if (onVmStopPending) {
          onVmStopPending({
            pending: true,
            reason,
            gen: recoveryGen,
            vm_pause_ack: vmPauseAck,
            vm_release_ack: vmReleaseAck,
            tx_gen_matched: txGenMatched,
          });
        }
      }

      const hadLease = leaseRef();
      let leaseReleased = false;
      if (
        !abortSuperseded &&
        hadLease &&
        leaseGenRef() <= pauseGen &&
        vmPauseAck &&
        vmReleaseAck &&
        txGenMatched
      ) {
        setLeaseRef(false);
        setLeaseGenRef(0);
        setActiveLmbHoldIdRef(null);
        setActRecoveryRequiredRef(false);
        leaseReleased = true;
        onLeaseRelease({
          holder: "motor",
          reason: "aborted:" + reason,
          tick_seq: lastTickSeqRef(),
          vm_pause_ack: vmPauseAck,
          vm_release_ack: vmReleaseAck,
        });
      }

      onAborted({
        reason,
        phase: "vm_abort",
        gen: pauseGen,
        tick_seq: lastTickSeqRef(),
        vm_pause_ack: vmPauseAck,
        vm_release_ack: vmReleaseAck,
        tx_gen_matched: txGenMatched,
        vm_stop_pending: stopPending,
        lease_held_before: hadLease,
        lease_released: leaseReleased,
        superseded: abortSuperseded,
      });

      if (p?.ack_id) {
        await harness.send(
          "root",
          {
            ack_id: p.ack_id,
            gen: pauseGen,
            vm_pause_ack: vmPauseAck,
            vm_release_ack: vmReleaseAck,
            tx_gen_matched: txGenMatched,
            vm_stop_pending: stopPending,
            lease_released: leaseReleased,
            superseded: abortSuperseded,
          },
          { event: "vm_abort_ack", priority: "immediate" }
        );
      }
    }
  );

  // Self-paced timer loop for live deployments (autoTickMs: 200 -> ~4-5 Hz tick ceiling before
  // inference, ~2.5-3.5 Hz live closed-loop with ~120-132 ms sync motor chunk + inference + capture).
  // Reads live controlRef (and runTick uses live refs for all mutable state) — zero stale closures!
  useEffect(() => {
    if (!autoTickMs || autoTickMs <= 0) return;
    let alive = true;
    (async () => {
      let seq = 1;
      while (alive) {
        await harness.wait({ ms: autoTickMs });
        if (!alive) break;
        const ctl = controlRef();
        if (ctl.paused || ctl.mode !== "ACT") {
          if (vmStopPendingRef()) {
            await retryPendingVmStop();
          }
          continue;
        }
        if (ctl.vmPaused || hasPendingTransition() || localTransitionGenRef() > ctl.gen) {
          continue;
        }
        await runTick({ tick_seq: seq++ });
      }
    })();
    return () => {
      alive = false;
    };
  }, [autoTickMs]);

  // Lumine-2 reads only its constant static intro, observations, and its own exact replies.
  const seen = log.records.filter(r => r.kind !== "action");

  return (
    <ModelContext
      system={LUMINE2_SYSTEM_PROMPT}
      strategy="unrolled"
      log={[MOTOR_STATIC_INTRO, ...seen]}
    >
      <Tool fn={action} />
    </ModelContext>
  );
}
