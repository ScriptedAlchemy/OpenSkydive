// Lane 2: Async Slow Brain (<Mount key="slow_brain" model={planner_model}>).
// Wakes asynchronously on keyframes, stalls, tutor queries, or goal pivots, receives
// the latest desktop screenshot + coordinator context, and emits structured
// `<Tool fn={handoff}/>` directives tagged with the exact triggering `obs_seq`,
// `control_gen`, and `trigger` so Root can fence any stale directive cleanly.
// Enforces a bounded sliding window (`maxSlowTurns=8`) with explicit context rollover
// while keeping the system prefix 100% static for exact KV-cache appends between rollovers.

import { ModelContext, templateApps } from "@affordance/lib/model.tsx";
import { useLog } from "@affordance/lib/log.tsx";
import { Tool } from "@affordance/lib/tool.tsx";
import { TurnStrategy } from "@affordance/strategies/turn_strategy.tsx";

const SLOW_BRAIN_SYSTEM = [
  "You are the stateful Frontier Slow Brain (v5_p1) of OpenSkydive, steering a fast 5 Hz x 30 Hz visual keyboard+mouse motor (Lumine-2) on a live Ubuntu Linux desktop.",
  "Inspect the current desktop keyframe, the Root Objective, any Coaching Notes, and recent motor telemetry, then call the `handoff` tool once with the next physical directive.",
  "Modes:",
  "- ACT: Actively steer the motor toward the Root Objective, respecting all Coaching Notes.",
  "- QUIET_HOLD: Hold the motor completely quiet (zero clicks, zero mouse spam) while waiting, paused, or answering a tutor highlight query.",
  "- DONE_QUIET: The Root Objective is visibly complete on screen (saved/applied, correct paths/formats, all parts finished); hold quiet with complete=true.",
  "When the motor stalls or repeats actions with tiny visual change, diagnose WHY (wrong focus, modal dialog, wrong menu, missing shortcut, typo, unsaved file) and prescribe a genuinely DIFFERENT recovery modality/tactic with a single observable completion check.",
  "Always refer to the left mouse button as LB (never LMB). Normalized coordinates [x, y] are in [0.0, 1.0].",
].join("\n");

const TACTIC_STOP_WORDS = new Set([
  "the", "a", "an", "to", "in", "on", "of", "and", "or", "for", "with",
  "at", "by", "is", "it", "that", "this", "be", "as", "from", "into", "then",
]);

export function tacticTokens(text: string): Set<string> {
  const matches = String(text || "").toLowerCase().match(/[a-z0-9]+/g) || [];
  const filtered = matches.filter(t => !TACTIC_STOP_WORDS.has(t));
  return new Set(filtered.length > 0 ? filtered : matches);
}

export function tacticSimilarity(a: string, b: string): number {
  const na = String(a || "").trim().toLowerCase().replace(/\s+/g, " ");
  const nb = String(b || "").trim().toLowerCase().replace(/\s+/g, " ");
  if (!na || !nb) return 0.0;
  if (na === nb) return 1.0;
  const ta = tacticTokens(na);
  const tb = tacticTokens(nb);
  if (ta.size === 0 || tb.size === 0) return 0.0;
  let inter = 0;
  ta.forEach(tok => {
    if (tb.has(tok)) inter += 1;
  });
  const union = ta.size + tb.size - inter;
  return union > 0 ? inter / union : 0.0;
}

function fastFrameSignature(dataUrl: string): string {
  const s = String(dataUrl || "");
  const n = s.length;
  if (n <= 128) return s;
  const q1 = Math.floor(n * 0.25);
  const q2 = Math.floor(n * 0.5);
  const q3 = Math.floor(n * 0.75);
  return `${n}:${s.slice(32, 64)}:${s.slice(q1, q1 + 24)}:${s.slice(q2, q2 + 24)}:${s.slice(q3, q3 + 24)}:${s.slice(n - 24)}`;
}

export interface HandoffArgs {
  mode: "ACT" | "QUIET_HOLD" | "DONE_QUIET";
  directive: string;
  until?: string;
  point?: [number, number] | null;
  drag_to?: [number, number] | null;
  path?: [number, number][] | null;
  complete?: boolean;
  reason?: string;
}

export interface ObservePayload {
  obs_seq: number;
  obs_gen?: number;
  control_gen?: number;
  action_epoch?: number;
  obs_token?: string;
  frame_gen?: number;
  frame_provenance?: string;
  frame_data_url?: string | null;
  root_objective: string;
  coaching_notes?: string[];
  cursor_norm?: [number, number] | null;
  stall_ticks?: number;
  trigger?: string;
  tutor_query?: string;
}

const VALID_IMAGE_DATA_URL_RE = /^data:image\/(?:jpeg|jpg|png|webp);base64,[A-Za-z0-9+/=\s]+$/i;
const VALID_FRAME_PROVENANCE = new Set(["vm_motor", "vm_coordinator"]);

const HANDOFF_SCHEMA = {
  type: "object",
  properties: {
    mode: { type: "string", enum: ["ACT", "QUIET_HOLD", "DONE_QUIET"] },
    directive: { type: "string" },
    until: { type: "string" },
    point: {
      type: ["array", "null"],
      items: { type: "number" },
      minItems: 2,
      maxItems: 2,
    },
    drag_to: {
      type: ["array", "null"],
      items: { type: "number" },
      minItems: 2,
      maxItems: 2,
    },
    path: {
      type: ["array", "null"],
      items: {
        type: "array",
        items: { type: "number" },
        minItems: 2,
        maxItems: 2,
      },
    },
    complete: { type: "boolean" },
    reason: { type: "string" },
  },
  required: ["mode", "directive"],
};

export type PointValidationResult =
  | { ok: true; value: [number, number] | null }
  | { ok: false; error: string };

export type PathValidationResult =
  | { ok: true; value: [number, number][] | null }
  | { ok: false; error: string };

export type HandoffValidationResult =
  | {
      ok: true;
      mode: "ACT" | "QUIET_HOLD" | "DONE_QUIET";
      directive: string;
      until: string;
      point: [number, number] | null;
      drag_to: [number, number] | null;
      path: [number, number][] | null;
      complete: boolean;
      reason: string;
    }
  | { ok: false; error: string };

export function validateNormalizedPoint(raw: unknown, field: string): PointValidationResult {
  if (raw === null || raw === undefined) {
    return { ok: true, value: null };
  }
  if (!Array.isArray(raw) || raw.length !== 2) {
    return { ok: false, error: `${field} must be a [x, y] pair in [0, 1]` };
  }
  const rx = raw[0];
  const ry = raw[1];
  if (typeof rx !== "number" || typeof ry !== "number" || !Number.isFinite(rx) || !Number.isFinite(ry)) {
    return { ok: false, error: `${field} coordinates must be finite numbers` };
  }
  if (rx < 0 || rx > 1 || ry < 0 || ry > 1) {
    return { ok: false, error: `${field} coordinate [${rx}, ${ry}] out of [0, 1] range` };
  }
  return { ok: true, value: [rx, ry] };
}

export function validateNormalizedPath(raw: unknown): PathValidationResult {
  if (raw === null || raw === undefined) {
    return { ok: true, value: null };
  }
  if (!Array.isArray(raw)) {
    return { ok: false, error: "path must be an array of [x, y] points" };
  }
  if (raw.length < 2) {
    return { ok: false, error: `path must contain at least 2 points, got ${raw.length}` };
  }
  const pts: [number, number][] = [];
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] === null || raw[i] === undefined) {
      return { ok: false, error: `path[${i}] must be a [x, y] pair in [0, 1]` };
    }
    const check = validateNormalizedPoint(raw[i], `path[${i}]`);
    if (!check.ok || check.value === null) {
      return { ok: false, error: check.ok ? `path[${i}] is null` : check.error };
    }
    pts.push(check.value);
  }
  return { ok: true, value: pts };
}

const GEOM_EPS = 1e-4;

function pointsClose(a: [number, number], b: [number, number]): boolean {
  return Math.abs(a[0] - b[0]) <= GEOM_EPS && Math.abs(a[1] - b[1]) <= GEOM_EPS;
}

export function validateGeometryConsistency(
  point: [number, number] | null,
  dragTo: [number, number] | null,
  path: [number, number][] | null
): { ok: true } | { ok: false; error: string } {
  if (dragTo !== null && point === null && path === null) {
    return { ok: false, error: "conflicting geometry: drag_to requires point or path" };
  }
  if (path !== null) {
    if (point !== null && !pointsClose(point, path[0])) {
      return {
        ok: false,
        error: `conflicting geometry: point [${point[0]}, ${point[1]}] does not match path start [${path[0][0]}, ${path[0][1]}]`,
      };
    }
    const pathEnd = path[path.length - 1];
    if (dragTo !== null && !pointsClose(dragTo, pathEnd)) {
      return {
        ok: false,
        error: `conflicting geometry: drag_to [${dragTo[0]}, ${dragTo[1]}] does not match path end [${pathEnd[0]}, ${pathEnd[1]}]`,
      };
    }
  }
  return { ok: true };
}

export function validateHandoffPayload(args: Record<string, unknown>): HandoffValidationResult {
  if (!args || typeof args !== "object" || Array.isArray(args)) {
    return { ok: false, error: "handoff payload must be an object" };
  }
  // Audit #89A P2: Reject unknown modes strictly (e.g. "QUIET" MUST NOT silently coerce to "ACT"!).
  const rawMode = args.mode;
  if (rawMode !== "ACT" && rawMode !== "QUIET_HOLD" && rawMode !== "DONE_QUIET") {
    return {
      ok: false,
      error: `Invalid handoff mode: ${JSON.stringify(rawMode)} (expected ACT, QUIET_HOLD, or DONE_QUIET)`,
    };
  }
  if (args.complete !== undefined && typeof args.complete !== "boolean") {
    return { ok: false, error: `complete must be a boolean, got ${typeof args.complete}` };
  }
  // Audit #93A P0-14 + #94A P1-10: Reject contradictory completion pairs in BOTH directions!
  // Neither `DONE_QUIET + complete:false` nor `ACT/QUIET_HOLD + complete:true` may silently coerce.
  if (rawMode === "DONE_QUIET" && args.complete === false) {
    return {
      ok: false,
      error: "contradictory handoff: DONE_QUIET cannot have complete=false",
    };
  }
  if ((rawMode === "ACT" || rawMode === "QUIET_HOLD") && args.complete === true) {
    return {
      ok: false,
      error: `contradictory handoff: ${rawMode} cannot have complete=true`,
    };
  }
  const mode: "ACT" | "QUIET_HOLD" | "DONE_QUIET" = rawMode;
  const isComplete = rawMode === "DONE_QUIET";

  // Audit #89A P2: Reject non-string directives (e.g. objects/arrays/numbers must NOT coerce to "[object Object]").
  if (typeof args.directive !== "string") {
    return {
      ok: false,
      error: `directive must be a string, got ${args.directive === null ? "null" : typeof args.directive}`,
    };
  }
  const directive = args.directive.trim();
  if (mode === "ACT" && !directive) {
    return { ok: false, error: "ACT handoff requires a non-empty directive" };
  }
  if (args.until !== undefined && args.until !== null && typeof args.until !== "string") {
    return { ok: false, error: `until must be a string, got ${typeof args.until}` };
  }
  if (args.reason !== undefined && args.reason !== null && typeof args.reason !== "string") {
    return { ok: false, error: `reason must be a string, got ${typeof args.reason}` };
  }

  const ptCheck = validateNormalizedPoint(args.point, "point");
  if (!ptCheck.ok) return ptCheck;
  const dragCheck = validateNormalizedPoint(args.drag_to, "drag_to");
  if (!dragCheck.ok) return dragCheck;
  const pathCheck = validateNormalizedPath(args.path);
  if (!pathCheck.ok) return pathCheck;

  // Audit #89A P2: Reject conflicting point/drag_to/path combinations and invalid geometry on quiet/done modes.
  const geomCheck = validateGeometryConsistency(ptCheck.value, dragCheck.value, pathCheck.value);
  if (!geomCheck.ok) return geomCheck;
  if (mode === "DONE_QUIET" && (ptCheck.value !== null || dragCheck.value !== null || pathCheck.value !== null)) {
    return { ok: false, error: "DONE_QUIET handoff must not include point, drag_to, or path" };
  }
  if (mode === "QUIET_HOLD" && (dragCheck.value !== null || pathCheck.value !== null)) {
    return { ok: false, error: "QUIET_HOLD handoff must not include drag_to or path" };
  }

  return {
    ok: true,
    mode,
    directive,
    until: typeof args.until === "string" ? args.until : "",
    point: ptCheck.value,
    drag_to: dragCheck.value,
    path: pathCheck.value,
    complete: isComplete,
    reason: typeof args.reason === "string" ? args.reason : "",
  };
}

export function SlowBrain({
  maxSlowTurns = 8,
  plannerMaxTokens,
  escalateThink = true,
  escalateMaxTokens = 768,
  escalateTimeoutMs = 6000,
  escalateStallThreshold = 2,
  onDirective,
  onStatus,
}: {
  maxSlowTurns?: number;
  plannerMaxTokens?: number;
  escalateThink?: boolean;
  escalateMaxTokens?: number;
  escalateTimeoutMs?: number;
  escalateStallThreshold?: number;
  onDirective: (d: Record<string, unknown>) => void;
  onStatus?: (s: Record<string, unknown>) => void;
}) {
  const log = useLog("slow");
  const binding = harness.model;
  const baseThinking = Boolean(
    binding &&
      binding.template_options &&
      (binding.template_options.thinking === true || binding.template_options.enable_thinking === true)
  );
  const normalMaxTokens =
    typeof plannerMaxTokens === "number" &&
    Number.isFinite(plannerMaxTokens) &&
    plannerMaxTokens >= 128
      ? Math.floor(plannerMaxTokens)
      : undefined;
  const escMaxTokens = Math.max(128, Number(escalateMaxTokens) || 768, normalMaxTokens || 0);
  const baseCallOpts = normalMaxTokens !== undefined ? { max_new: normalMaxTokens } : {};
  const [thinkingMode, setThinkingMode] = useState(baseThinking, "thinkingMode");
  const [inFlight, setInFlight] = useRef<{
    ctrl: AbortController;
    escCtrl?: AbortController | null;
    obs_seq: number;
    control_gen: number;
  } | null>(null, "inFlight");
  const [pendingObs, setPendingObs] = useRef<ObservePayload | null>(null, "pendingObs");
  const [activeObsRef, setActiveObsRef] = useRef<{
    obs_seq: number;
    obs_gen: number;
    control_gen: number;
    action_epoch: number | null;
    obs_token: string;
    trigger: string;
    handoff_emitted: boolean;
    escalated_stall: boolean;
    prohibited_tactic: string;
    frame_sig: string;
  }>(
    {
      obs_seq: 0,
      obs_gen: 0,
      control_gen: 0,
      action_epoch: null,
      obs_token: "",
      trigger: "keyframe",
      handoff_emitted: false,
      escalated_stall: false,
      prohibited_tactic: "",
      frame_sig: "",
    },
    "activeObsRef"
  );
  const [minControlGenRef, setMinControlGenRef] = useRef(0, "minControlGenRef");
  const [highestObsSeqSeenRef, setHighestObsSeqSeenRef] = useRef(0, "highestObsSeqSeenRef");
  const [windowTurnsRef, setWindowTurnsRef] = useRef(0, "windowTurnsRef");
  const [rolloverCountRef, setRolloverCountRef] = useRef(0, "rolloverCountRef");
  const [obsTagSeqRef, setObsTagSeqRef] = useRef(0, "obsTagSeqRef");
  const [turns, setTurns] = useState(0, "turns");
  // v5_p1 Stall Recovery + Bounded Escalation Thinking state
  const [recentTacticsRef, setRecentTacticsRef] = useRef<
    { directive: string; frame_sig: string; obs_seq: number }[]
  >([], "recentTacticsRef");
  const [consecStallNoProgressRef, setConsecStallNoProgressRef] = useRef(0, "consecStallNoProgressRef");
  const [escalationsRef, setEscalationsRef] = useRef(0, "escalationsRef");
  const [escalationFallbacksRef, setEscalationFallbacksRef] = useRef(0, "escalationFallbacksRef");
  const [tacticSwitchesRef, setTacticSwitchesRef] = useRef(0, "tacticSwitchesRef");

  /** Emit the next physical steering directive and optional spatial target to OpenSkydive Root. */
  function handoff(args: HandoffArgs) {
    const meta = activeObsRef();
    // Audit #94A P0: Single-use handoff per issued observation (reject duplicate/replayed tool calls!).
    if (meta.obs_seq <= 0 || meta.handoff_emitted) {
      if (onStatus) {
        onStatus({
          invalid_handoff: true,
          duplicate_handoff: meta.handoff_emitted,
          obs_seq: meta.obs_seq,
          obs_gen: meta.obs_gen,
          control_gen: meta.control_gen,
          action_epoch: meta.action_epoch,
          obs_token: meta.obs_token,
          trigger: meta.trigger,
          error: meta.handoff_emitted ? "duplicate_handoff_for_obs" : "no_active_observation",
          raw: args,
        });
      }
      return meta.handoff_emitted
        ? `error: duplicate_handoff: obs_seq=${meta.obs_seq} already consumed`
        : "error: invalid_handoff: no active observation";
    }
    const validated = validateHandoffPayload((args || {}) as unknown as Record<string, unknown>);
    if (!validated.ok) {
      if (onStatus) {
        onStatus({
          invalid_handoff: true,
          obs_seq: meta.obs_seq,
          obs_gen: meta.obs_gen,
          control_gen: meta.control_gen,
          action_epoch: meta.action_epoch,
          obs_token: meta.obs_token,
          trigger: meta.trigger,
          error: validated.error,
          raw: args,
        });
      }
      return `error: invalid_handoff: ${validated.error}`;
    }
    setActiveObsRef({ ...meta, handoff_emitted: true });
    let tacticSwitched = false;
    if (validated.mode === "ACT" && validated.directive) {
      if (meta.escalated_stall && meta.prohibited_tactic) {
        const sim = tacticSimilarity(validated.directive, meta.prohibited_tactic);
        if (sim < 0.72) {
          tacticSwitched = true;
          setTacticSwitchesRef(n => n + 1);
        }
      }
      setRecentTacticsRef(prev => [
        ...prev.slice(-2),
        { directive: validated.directive, frame_sig: meta.frame_sig, obs_seq: meta.obs_seq },
      ]);
    }
    onDirective({
      obs_seq: meta.obs_seq,
      obs_gen: meta.obs_gen,
      control_gen: meta.control_gen,
      action_epoch: meta.action_epoch,
      obs_token: meta.obs_token,
      trigger: meta.trigger,
      escalated_stall: meta.escalated_stall,
      tactic_switched: tacticSwitched,
      mode: validated.mode,
      directive: validated.directive,
      until: validated.until,
      point: validated.point,
      drag_to: validated.drag_to,
      path: validated.path,
      complete: validated.complete,
      reason: validated.reason,
    });
    return `handoff accepted for obs_seq=${meta.obs_seq} gen=${meta.control_gen} mode=${validated.mode}`;
  }

  const isFreshObservation = (
    obs: ObservePayload,
    opts?: { allowEqualHighestSeq?: boolean }
  ):
    | {
        ok: true;
        frameUrl: string;
        obsGen: number;
        frameGen: number;
        actionEpoch: number | null;
        obsToken: string;
      }
    | { ok: false; reason: string; obsGen: number } => {
    if (!obs || typeof obs !== "object") {
      return { ok: false, reason: "invalid_observation", obsGen: -1 };
    }
    const rawSeq = obs.obs_seq;
    if (typeof rawSeq !== "number" || !Number.isSafeInteger(rawSeq) || rawSeq <= 0) {
      return { ok: false, reason: "invalid_obs_seq", obsGen: -1 };
    }
    const rawGen = obs.control_gen;
    if (typeof rawGen !== "number" || !Number.isSafeInteger(rawGen) || rawGen < 0) {
      return { ok: false, reason: "missing_or_invalid_control_gen", obsGen: -1 };
    }
    const obsGen = rawGen;
    if (obs.obs_gen !== undefined) {
      if (
        typeof obs.obs_gen !== "number" ||
        !Number.isSafeInteger(obs.obs_gen) ||
        obs.obs_gen !== obsGen
      ) {
        return { ok: false, reason: "mismatched_obs_gen", obsGen };
      }
    }
    if (obsGen < minControlGenRef()) {
      return { ok: false, reason: "stale_control_gen", obsGen };
    }
    const highestSeq = highestObsSeqSeenRef();
    if (opts?.allowEqualHighestSeq ? rawSeq < highestSeq : rawSeq <= highestSeq) {
      return { ok: false, reason: "stale_obs_seq", obsGen };
    }
    let actionEpoch: number | null = null;
    if (obs.action_epoch !== undefined) {
      if (
        typeof obs.action_epoch !== "number" ||
        !Number.isSafeInteger(obs.action_epoch) ||
        obs.action_epoch < 0
      ) {
        return { ok: false, reason: "invalid_action_epoch", obsGen };
      }
      actionEpoch = obs.action_epoch;
    }
    const obsToken = typeof obs.obs_token === "string" ? obs.obs_token : "";
    const frameUrl = typeof obs.frame_data_url === "string" ? obs.frame_data_url.trim() : "";
    if (!frameUrl || !VALID_IMAGE_DATA_URL_RE.test(frameUrl)) {
      return { ok: false, reason: "missing_fresh_frame", obsGen };
    }
    // Audit #93A P1: Require genuine VM capture provenance (`vm_motor` or `vm_coordinator`)!
    const provenance = typeof obs.frame_provenance === "string" ? obs.frame_provenance : "";
    if (!VALID_FRAME_PROVENANCE.has(provenance)) {
      return { ok: false, reason: "unverified_frame_provenance", obsGen };
    }
    // Audit #92A P1.6 + #93A P1: Strictly require exact `frame_gen === obsGen` (reject both
    // stale `frame_gen < obsGen` AND future `frame_gen > obsGen`, e.g. 8 when control_gen is 7!)
    const rawFrameGen = obs.frame_gen;
    if (typeof rawFrameGen !== "number" || !Number.isSafeInteger(rawFrameGen) || rawFrameGen < 0) {
      return { ok: false, reason: "missing_or_invalid_frame_gen", obsGen };
    }
    if (rawFrameGen !== obsGen || rawFrameGen < minControlGenRef()) {
      return {
        ok: false,
        reason: rawFrameGen > obsGen ? "future_frame_gen" : "stale_frame_gen",
        obsGen,
      };
    }
    return { ok: true, frameUrl, obsGen, frameGen: rawFrameGen, actionEpoch, obsToken };
  };

  const runObservation = async (obs: ObservePayload) => {
    // Audit #91A P1.7 + #94A P0: Require a fresh post-transition frame observation (never null/empty,
    // pre-transition frame_gen < control_gen, or delayed older obs_seq after a newer obs arrived)!
    const fresh = isFreshObservation(obs, { allowEqualHighestSeq: true });
    if (!fresh.ok) {
      if (onStatus && fresh.reason !== "stale_control_gen") {
        onStatus({
          stale_or_missing_obs: true,
          obs_seq: obs.obs_seq,
          control_gen: fresh.obsGen,
          frame_gen: obs.frame_gen ?? null,
          trigger: String(obs.trigger || "keyframe"),
          reason: fresh.reason,
        });
      }
      return;
    }
    const obsGen = fresh.obsGen;
    const frameUrl = fresh.frameUrl;
    if (obs.obs_seq > highestObsSeqSeenRef()) {
      setHighestObsSeqSeenRef(obs.obs_seq);
    }

    const ctrl = new AbortController();
    const trigger = String(obs.trigger || "keyframe");
    const frameSig = fastFrameSignature(frameUrl);
    const recentTactics = recentTacticsRef();
    const lastTacticRec = recentTactics.length > 0 ? recentTactics[recentTactics.length - 1] : null;
    let consecStall = consecStallNoProgressRef();
    if (trigger === "stall") {
      if (lastTacticRec && lastTacticRec.frame_sig === frameSig) {
        consecStall += 1;
      } else {
        consecStall = consecStall > 0 ? consecStall + 1 : 1;
      }
      setConsecStallNoProgressRef(consecStall);
    } else if (trigger === "pivot" || trigger === "goal") {
      consecStall = 0;
      setConsecStallNoProgressRef(0);
    } else if (lastTacticRec && lastTacticRec.frame_sig !== frameSig) {
      consecStall = 0;
      setConsecStallNoProgressRef(0);
    }

    const escThresh = Math.max(2, Number(escalateStallThreshold) || 2);
    const isEscalatedStall = trigger === "stall" && consecStall >= escThresh;
    const prohibitedTactic = isEscalatedStall && lastTacticRec ? lastTacticRec.directive : "";
    const useEscalateThink =
      isEscalatedStall && Boolean(escalateThink) && !baseThinking;

    setInFlight({ ctrl, obs_seq: obs.obs_seq, control_gen: obsGen });
    setActiveObsRef({
      obs_seq: obs.obs_seq,
      obs_gen: obsGen,
      control_gen: obsGen,
      action_epoch: fresh.actionEpoch,
      obs_token: fresh.obsToken,
      trigger,
      handoff_emitted: false,
      escalated_stall: isEscalatedStall,
      prohibited_tactic: prohibitedTactic,
      frame_sig: frameSig,
    });
    if (onStatus) {
      onStatus({
        busy: true,
        obs_seq: obs.obs_seq,
        control_gen: obsGen,
        escalated_stall: isEscalatedStall,
        use_escalate_think: useEscalateThink,
        consec_stall_no_progress: consecStall,
      });
    }

    // Bounded sliding window with intentional rollover well below 65,536 tokens.
    const turnCap = Math.max(1, Number(maxSlowTurns) || 8);
    let rolloverBanner = "";
    if (windowTurnsRef() >= turnCap) {
      const nextRoll = rolloverCountRef() + 1;
      setRolloverCountRef(nextRoll);
      setWindowTurnsRef(0);
      log.reset([]);
      rolloverBanner = `[Context rollover #${nextRoll} after ${turns} turns]\n`;
      if (onStatus) {
        onStatus({ rollover: nextRoll, cleared_turns: turnCap, obs_seq: obs.obs_seq });
      }
    }

    const coaching =
      Array.isArray(obs.coaching_notes) && obs.coaching_notes.length > 0
        ? obs.coaching_notes.join("; ")
        : "(none)";
    const hasValidCursor =
      Array.isArray(obs.cursor_norm) &&
      obs.cursor_norm.length === 2 &&
      typeof obs.cursor_norm[0] === "number" &&
      typeof obs.cursor_norm[1] === "number" &&
      Number.isFinite(obs.cursor_norm[0]) &&
      Number.isFinite(obs.cursor_norm[1]) &&
      obs.cursor_norm[0] >= 0 &&
      obs.cursor_norm[0] <= 1 &&
      obs.cursor_norm[1] >= 0 &&
      obs.cursor_norm[1] <= 1;
    const cursor = hasValidCursor
      ? `[${(obs.cursor_norm as [number, number])[0].toFixed(3)}, ${(obs.cursor_norm as [number, number])[1].toFixed(3)}]`
      : "unknown";

    const buildObsText = (includeBoundedThinkHint: boolean): string => {
      const lines = [
        `${rolloverBanner}obs_seq=${obs.obs_seq} control_gen=${obsGen} trigger=${trigger} stall_ticks=${obs.stall_ticks || 0} consec_stall=${consecStall} cursor=${cursor}`,
        `Root Objective: ${obs.root_objective || "(none)"}`,
        `Coaching Notes: ${coaching}`,
      ];
      if (obs.tutor_query) {
        lines.push(`Tutor Query (stay in QUIET_HOLD and highlight target): ${obs.tutor_query}`);
      }
      if (isEscalatedStall) {
        const prohib = prohibitedTactic || "previous tactic";
        lines.push(
          `[STALL RECOVERY: PREVIOUS TACTIC FAILED — PROHIBITED: "${prohib}". Choose a DIFFERENT modality/tactic (e.g., keyboard shortcut, Name Box/cell ref + formula, address bar, or terminal) with a single observable completion check.]`
        );
        if (recentTactics.length > 1) {
          const prevList = recentTactics
            .slice(-3)
            .map(r => `"${r.directive}"`)
            .join(" | ");
          lines.push(`Recent unsuccessful tactics (do NOT repeat): ${prevList}`);
        }
        if (includeBoundedThinkHint) {
          lines.push(
            `Keep your reasoning concise (<=120 words) so you finish cleanly within the ${escMaxTokens}-token budget and call handoff once.`
          );
        }
      } else if (trigger === "stall") {
        lines.push(
          "The fast motor appears STUCK. Diagnose what went wrong and prescribe a concrete alternative path."
        );
      }
      lines.push("Call handoff with the next directive.");
      return lines.join("\n");
    };

    const rollbackObsTag = async (tag: string) => {
      try {
        const curRecords = await log.read(0, 1000000);
        const cleaned = curRecords.filter(r => !r || r.obs_tag !== tag);
        log.reset(cleaned);
      } catch (_rollbackErr) {
        setWindowTurnsRef(n => n + 1);
      }
    };

    const tStartMs = harness.now();
    let usedFallback = false;
    let modelCallCompleted = false;
    let obsTag = "";
    try {
      let out: any = null;
      if (useEscalateThink) {
        setEscalationsRef(n => n + 1);
        const escTagSeq = obsTagSeqRef() + 1;
        setObsTagSeqRef(escTagSeq);
        obsTag = `slow_obs_esc_${obs.obs_seq}_${escTagSeq}`;
        log.append({
          kind: "input",
          obs_tag: obsTag,
          content: [
            { type: "image_url", image_url: { url: frameUrl } },
            { type: "text", text: buildObsText(true) },
          ],
        });
        setThinkingMode(true);
        const escCtrl = new AbortController();
        setInFlight({ ctrl, escCtrl, obs_seq: obs.obs_seq, control_gen: obsGen });
        let escTimedOut = false;
        let escDone = false;
        const escTimeoutMs = Math.max(500, Number(escalateTimeoutMs) || 6000);
        // Bounded 6s thinking deadline (never stalls the Slow Brain!)
        (async () => {
          await harness.wait({ ms: escTimeoutMs });
          if (!escDone && !escCtrl.signal.aborted) {
            escTimedOut = true;
            escCtrl.abort("escalation_thinking_timeout");
          }
        })();
        try {
          const escOut = await log.call(undefined, {
            max_new: escMaxTokens,
            signal: escCtrl.signal,
          });
          escDone = true;
          const escHasCall = Array.isArray(escOut?.calls) && escOut.calls.length > 0;
          if (!escTimedOut && !escOut.aborted && !ctrl.signal.aborted && escHasCall) {
            out = escOut;
            modelCallCompleted = true;
          } else if (ctrl.signal.aborted || obsGen < minControlGenRef()) {
            out = escOut;
            modelCallCompleted = true;
          } else {
            // Cut off, timed out, or missing tool call -> close & fall back to fast non-thinking!
            log.close(escOut, escTimedOut ? "escalation_timeout" : "escalation_no_handoff");
            await rollbackObsTag(obsTag);
            usedFallback = true;
          }
        } catch (_escErr) {
          escDone = true;
          if (ctrl.signal.aborted || obsGen < minControlGenRef()) {
            throw _escErr;
          }
          await rollbackObsTag(obsTag);
          usedFallback = true;
        } finally {
          setThinkingMode(baseThinking);
          const curFlight = inFlight();
          if (curFlight && curFlight.ctrl === ctrl) {
            setInFlight({ ctrl, escCtrl: null, obs_seq: obs.obs_seq, control_gen: obsGen });
          }
        }

        if (usedFallback && !ctrl.signal.aborted && obsGen >= minControlGenRef()) {
          setEscalationFallbacksRef(n => n + 1);
          const fbTagSeq = obsTagSeqRef() + 1;
          setObsTagSeqRef(fbTagSeq);
          obsTag = `slow_obs_fb_${obs.obs_seq}_${fbTagSeq}`;
          log.append({
            kind: "input",
            obs_tag: obsTag,
            content: [
              { type: "image_url", image_url: { url: frameUrl } },
              { type: "text", text: buildObsText(false) },
            ],
          });
          out = await log.call(undefined, { ...baseCallOpts, signal: ctrl.signal });
          modelCallCompleted = true;
        }
      } else {
        setThinkingMode(baseThinking);
        const nextObsTagSeq = obsTagSeqRef() + 1;
        setObsTagSeqRef(nextObsTagSeq);
        obsTag = `slow_obs_${obs.obs_seq}_${nextObsTagSeq}`;
        log.append({
          kind: "input",
          obs_tag: obsTag,
          content: [
            { type: "image_url", image_url: { url: frameUrl } },
            { type: "text", text: buildObsText(false) },
          ],
        });
        out = await log.call(undefined, { ...baseCallOpts, signal: ctrl.signal });
        modelCallCompleted = true;
      }

      if (out) {
        setWindowTurnsRef(n => n + 1);
        if (out.aborted || ctrl.signal.aborted || obsGen < minControlGenRef()) {
          log.close(out, "aborted");
        } else {
          await log.dispatch(out);
          setTurns(t => t + 1);
        }
      }
    } catch (e: unknown) {
      // P2 #24: Roll back orphaned observation on rejected/failed model call so repeated
      // failures NEVER accumulate leaked frames in unbounded history!
      if (!modelCallCompleted && obsTag) {
        await rollbackObsTag(obsTag);
      }
      const err = e as { name?: string; message?: string };
      if (!err || err.name !== "AbortError") {
        if (onStatus) onStatus({ busy: false, obs_seq: obs.obs_seq, error: String(err?.message || e) });
      }
    } finally {
      const latMs = Math.max(0, harness.now() - tStartMs);
      const cur = inFlight();
      if (cur && cur.ctrl === ctrl) setInFlight(null);
      if (onStatus) {
        onStatus({
          busy: false,
          obs_seq: obs.obs_seq,
          control_gen: obsGen,
          latency_ms: latMs,
          escalated_stall: isEscalatedStall,
          used_escalation_think: useEscalateThink,
          escalation_fallback: usedFallback,
          planner_escalations: escalationsRef(),
          planner_escalation_fallbacks: escalationFallbacksRef(),
          planner_tactic_switches: tacticSwitchesRef(),
        });
      }
      const next = pendingObs();
      if (next) {
        setPendingObs(null);
        if (Number(next.control_gen ?? 0) >= minControlGenRef()) {
          runObservation(next);
        }
      }
    }
  };

  useEvent("observe", async (obs: ObservePayload) => {
    const fresh = isFreshObservation(obs);
    if (!fresh.ok) {
      if (onStatus && fresh.reason !== "stale_control_gen") {
        onStatus({
          stale_or_missing_obs: true,
          obs_seq: obs.obs_seq,
          control_gen: fresh.obsGen,
          frame_gen: obs.frame_gen ?? null,
          trigger: String(obs.trigger || "keyframe"),
          reason: fresh.reason,
        });
      }
      return;
    }
    if (obs.obs_seq > highestObsSeqSeenRef()) {
      setHighestObsSeqSeenRef(obs.obs_seq);
    }
    if (inFlight() !== null) {
      // Latest-only coalescing while a Slow-Brain generation is already active.
      setPendingObs(obs);
      return;
    }
    await runObservation(obs);
  });

  const handleAbortOrReset = (
    p: { reason?: string; gen?: number; clear_cached?: boolean; reset_context?: boolean },
    forceReset = false
  ) => {
    const abortGen =
      typeof p?.gen === "number" && Number.isSafeInteger(p.gen) && p.gen >= 0 ? p.gen : null;
    if (abortGen !== null && abortGen > minControlGenRef()) {
      setMinControlGenRef(abortGen);
    }
    const shouldResetContext = forceReset || p?.reset_context === true;
    const clearCached = shouldResetContext || Boolean(p?.clear_cached);
    const pending = pendingObs();
    if (
      pending &&
      (clearCached || abortGen === null || Number(pending.control_gen ?? 0) < abortGen)
    ) {
      setPendingObs(null);
    }
    const cur = inFlight();
    if (cur && (shouldResetContext || abortGen === null || cur.control_gen < abortGen)) {
      const why = p?.reason || (shouldResetContext ? "reset_context" : "coordinator_abort");
      cur.ctrl.abort(why);
      if (cur.escCtrl && !cur.escCtrl.signal.aborted) {
        cur.escCtrl.abort(why);
      }
    }
    if (clearCached && (!cur || shouldResetContext || abortGen === null || cur.control_gen < abortGen)) {
      setActiveObsRef({
        obs_seq: 0,
        obs_gen: abortGen ?? minControlGenRef(),
        control_gen: abortGen ?? minControlGenRef(),
        action_epoch: null,
        obs_token: "",
        trigger: shouldResetContext ? "reset_context" : "clear_cached",
        handoff_emitted: true,
        escalated_stall: false,
        prohibited_tactic: "",
        frame_sig: "",
      });
    }
    if (shouldResetContext) {
      setWindowTurnsRef(0);
      setConsecStallNoProgressRef(0);
      setRecentTacticsRef([]);
      setThinkingMode(baseThinking);
      log.reset([]);
      if (onStatus) {
        onStatus({
          reset_context: true,
          gen: abortGen ?? minControlGenRef(),
          reason: p?.reason || "reset_context",
        });
      }
    }
  };

  useEvent("abort", (p: { reason?: string; gen?: number; clear_cached?: boolean; reset_context?: boolean }) => {
    handleAbortOrReset(p || {}, false);
  });

  useEvent("reset_context", (p: { reason?: string; gen?: number }) => {
    handleAbortOrReset(p || {}, true);
  });

  const Template = binding && binding.template ? templateApps[binding.template] : null;
  if (Template && binding && binding.template !== "messages") {
    const isFlash1214 = binding.template === "deepseek-ai/DeepSeek-V4.1-Flash-1214";
    const dynamicOpts: Record<string, unknown> = {
      ...(binding.template_options || {}),
      enable_thinking: thinkingMode,
      ...(isFlash1214 ? { thinking: thinkingMode } : {}),
    };
    return (
      <Template {...dynamicOpts} system={SLOW_BRAIN_SYSTEM}>
        <TurnStrategy log={log.records} strategy="unrolled" callable={true}>
          <Tool fn={handoff} schema={HANDOFF_SCHEMA} />
        </TurnStrategy>
      </Template>
    );
  }

  return (
    <ModelContext system={SLOW_BRAIN_SYSTEM} strategy="unrolled" log={log.records}>
      <Tool fn={handoff} schema={HANDOFF_SCHEMA} />
    </ModelContext>
  );
}
