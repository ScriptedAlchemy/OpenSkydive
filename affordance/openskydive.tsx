// OpenSkydive Canonical 3-Lane Real-Time Affordance Runtime
//
// Root Coordinator (no model, dedicated_worker: true):
//   Owns canonical task/control state + atomic motor-lease, monotonic `intent.seq`,
//   `obs_seq` + `control_gen` stale-directive fencing, and orchestrates:
//     - Lane 1: Voice/Intent (`<Mount key="voice">`) — priority "immediate" kill/quiet/resume/tutor
//     - Lane 2: Slow Brain (`<Mount key="slow_brain" model={planner_model}>`) — async planning
//     - Lane 3: Fast Motor (`<Mount key="motor" model="lumine2" machines={["vm"]}>`) — 5 Hz binary JPEG loop

import { useRequests } from "@affordance/lib/http_server.tsx";
import { createFetch } from "@affordance/lib/http.tsx";
import {
  VoiceLane,
  classifyStopOrProhibition,
  resolveIntentWithMode,
  isValidSeqForLast,
  MAX_SAFE_SEQ,
} from "./voice.tsx";
import {
  SlowBrain,
  validateHandoffPayload,
  validateNormalizedPoint,
  validateNormalizedPath,
  validateGeometryConsistency,
} from "./slow_brain.tsx";
import { FastMotor } from "./motor.tsx";

const VALID_IMAGE_DATA_URL_RE = /^data:image\/(?:jpeg|jpg|png|webp);base64,[A-Za-z0-9+/=\s]+$/i;

function buildCoordinatorVmHeaders(): Record<string, string> | undefined {
  const envTok =
    typeof harness !== "undefined" &&
    harness.env &&
    typeof harness.env.SKYDIVE_CONTROL_TOKEN === "string"
      ? harness.env.SKYDIVE_CONTROL_TOKEN.trim()
      : "";
  return envTok ? { "X-Skydive-Token": envTok } : undefined;
}

// While the screen is unchanged, wait this many motor steps for the planner to answer a
// periodic observation before issuing another one (about two to three seconds).
const PERIODIC_OBS_MIN_STEPS = 6;

export interface OpenSkydiveProps {
  root_objective?: string;
  keyframe_every?: number;
  stall_threshold?: number;
  auto_tick_ms?: number;
  max_motor_turns?: number;
  max_slow_turns?: number;
  resume_ack_timeout_ms?: number;
  resume_ack_delay_ms?: number;
  motor_backend?: "sglang" | "sash";
  planner_model?: string;
  planner_max_tokens?: number;
  escalate_think?: boolean;
  escalate_max_tokens?: number;
  escalate_timeout_ms?: number;
  escalate_stall_threshold?: number;
}

export default function Main({
  root_objective: initialObjective = "Complete the user's desktop task smoothly.",
  keyframe_every = 5,
  stall_threshold = 4,
  auto_tick_ms = 0,
  max_motor_turns = 12,
  max_slow_turns = 8,
  resume_ack_timeout_ms = 5000,
  resume_ack_delay_ms = 0,
  motor_backend = "sglang",
  planner_model = "deepseek_v41",
  planner_max_tokens,
  escalate_think = true,
  escalate_max_tokens = 768,
  escalate_timeout_ms = 6000,
  escalate_stall_threshold = 2,
}: OpenSkydiveProps) {
  // Canonical OpenSkydive Coordinator State
  const [rootObjective, setRootObjective] = useState(initialObjective, "root_objective");
  const [coachingNotes, setCoachingNotes] = useState<string[]>([], "coaching_notes");
  const [mode, setMode] = useState<"ACT" | "QUIET_HOLD" | "DONE_QUIET">("ACT", "mode");
  const [paused, setPaused] = useState(false, "paused");
  const [activeDirective, setActiveDirective] = useState(initialObjective, "active_directive");
  const [activePoint, setActivePoint] = useState<[number, number] | null>(null, "active_point");
  const [activeDragTo, setActiveDragTo] = useState<[number, number] | null>(null, "active_drag_to");
  const [activePath, setActivePath] = useState<[number, number][] | null>(null, "active_path");
  const [activeUntil, setActiveUntil] = useState("", "active_until");
  const [taskComplete, setTaskComplete] = useState(false, "complete");
  const [cursorNorm, setCursorNorm] = useState<[number, number] | null>(null, "cursor_norm");
  const [obsSeq, setObsSeq] = useState(0, "obs_seq");
  const [fenceSeq, setFenceSeq] = useState(0, "fence_seq");
  const [controlGen, setControlGen] = useState(0, "control_gen");
  const [lastIntentSeq, setLastIntentSeq] = useState(0, "last_intent_seq");
  const [leaseActive, setLeaseActive] = useState(false, "lease_active");
  const [stallTicks, setStallTicks] = useState(0, "stall_ticks");
  const [vmStopPending, setVmStopPending] = useState(false, "vm_stop_pending");
  const [expiredPendingResumes, setExpiredPendingResumes] = useState(0, "expired_pending_resumes");

  // Telemetry & verification state (inspectable via `harness.inspect`, `/status`, or `shutdown`)
  const [latestFrameB64, setLatestFrameB64] = useState<string | null>(null, "latest_frame_b64");
  const [lastFrameBytes, setLastFrameBytes] = useState(0, "last_frame_bytes");
  const [ticksSeen, setTicksSeen] = useState(0, "ticks_seen");
  const [tickSeqs, setTickSeqs] = useState<number[]>([], "tick_seqs");
  const [motorSteps, setMotorSteps] = useState(0, "motor_steps");
  const [motorAborts, setMotorAborts] = useState<Record<string, unknown>[]>([], "motor_aborts");
  const [motorActErrors, setMotorActErrors] = useState<Record<string, unknown>[]>([], "motor_act_errors");
  const [motorRollovers, setMotorRollovers] = useState<Record<string, unknown>[]>([], "motor_rollovers");
  const [vmResumeAcks, setVmResumeAcks] = useState<Record<string, unknown>[]>([], "vm_resume_acks");
  const [suppressedObs, setSuppressedObs] = useState(0, "suppressed_obs");
  const [fencedDirectives, setFencedDirectives] = useState<Record<string, unknown>[]>([], "fenced_directives");
  const [rejectedHandoffs, setRejectedHandoffs] = useState<Record<string, unknown>[]>([], "rejected_handoffs");
  const [appliedDirectives, setAppliedDirectives] = useState<Record<string, unknown>[]>([], "applied_directives");
  const [tutorHighlights, setTutorHighlights] = useState<Record<string, unknown>[]>([], "tutor_highlights");
  const [interruptLog, setInterruptLog] = useState<Record<string, unknown>[]>([], "interrupt_log");
  const [droppedIntents, setDroppedIntents] = useState<Record<string, unknown>[]>([], "dropped_intents");
  const [eventOrder, setEventOrder] = useState<string[]>([], "event_order");
  const [slowBrainStats, setSlowBrainStats] = useState<{
    planner_escalations: number;
    planner_escalation_fallbacks: number;
    planner_tactic_switches: number;
    last_latency_ms: number;
  }>(
    {
      planner_escalations: 0,
      planner_escalation_fallbacks: 0,
      planner_tactic_switches: 0,
      last_latency_ms: 0,
    },
    "slow_brain_stats"
  );

  // Mutable refs for synchronous visibility across concurrent event arrivals in one turn.
  const [rootObjectiveRef, setRootObjectiveRef] = useRef(initialObjective, "rootObjectiveRef");
  const [coachingNotesRef, setCoachingNotesRef] = useRef<string[]>([], "coachingNotesRef");
  const [modeRef, setModeRef] = useRef<"ACT" | "QUIET_HOLD" | "DONE_QUIET">("ACT", "modeRef");
  const [pausedRef, setPausedRef] = useRef(false, "pausedRef");
  const [cursorNormRef, setCursorNormRef] = useRef<[number, number] | null>(null, "cursorNormRef");
  const [latestFrameB64Ref, setLatestFrameB64Ref] = useRef<string | null>(null, "latestFrameB64Ref");
  const [latestFrameGenRef, setLatestFrameGenRef] = useRef(-1, "latestFrameGenRef");
  const [latestFrameProvenanceRef, setLatestFrameProvenanceRef] = useRef<
    "vm_motor" | "vm_coordinator" | null
  >(null, "latestFrameProvenanceRef");
  const [taskCompleteRef, setTaskCompleteRef] = useRef(false, "taskCompleteRef");
  const [pendingCompletionRef, setPendingCompletionRef] = useRef<{
    gen: number;
    stopEpoch: number;
    obs_seq: number;
    appliedRec: Record<string, unknown>;
  } | null>(null, "pendingCompletionRef");
  const [pendingGoalObsRef, setPendingGoalObsRef] = useRef<{
    trigger: string;
    gen: number;
    objective: string;
  } | null>(null, "pendingGoalObsRef");
  const [stallTicksRef, setStallTicksRef] = useRef(0, "stallTicksRef");
  const [leaseRef, setLeaseRef] = useRef(false, "leaseRef");
  const [obsSeqRef, setObsSeqRef] = useRef(0, "obsSeqRef");
  const [fenceSeqRef, setFenceSeqRef] = useRef(0, "fenceSeqRef");
  const [controlGenRef, setControlGenRef] = useRef(0, "controlGenRef");
  const [actionEpochRef, setActionEpochRef] = useRef(0, "actionEpochRef");
  const [lastIntentSeqRef, setLastIntentSeqRef] = useRef(0, "lastIntentSeqRef");
  const [outstandingIntentSeqRef, setOutstandingIntentSeqRef] = useRef(0, "outstandingIntentSeqRef");
  const [latestNonTutorObsSeqRef, setLatestNonTutorObsSeqRef] = useRef(0, "latestNonTutorObsSeqRef");
  // Back-pressure for periodic planner looks (see pushSlowBrainObservation).
  const [motorStepCountRef, setMotorStepCountRef] = useRef(0, "motorStepCountRef");
  const [lastPeriodicObsRef, setLastPeriodicObsRef] = useRef<{
    step: number;
    epoch: number;
    gen: number;
  } | null>(null, "lastPeriodicObsRef");
  const [plannerInFlightRef, setPlannerInFlightRef] = useRef<{
    obs_seq: number;
    gen: number;
  } | null>(null, "plannerInFlightRef");
  const [issuedObsBySeqRef, setIssuedObsBySeqRef] = useRef<
    Record<
      number,
      {
        obs_seq: number;
        obs_gen: number;
        action_epoch: number;
        obs_token: string;
        trigger: string;
        consumed: boolean;
      }
    >
  >({}, "issuedObsBySeqRef");
  const [tutorPendingRef, setTutorPendingRef] = useRef(false, "tutorPendingRef");
  const [queuedTutorRef, setQueuedTutorRef] = useRef<{
    text: string;
    frameDataUrl: string | null;
  } | null>(null, "queuedTutorRef");
  const [vmFloorSyncedRef, setVmFloorSyncedRef] = useRef(false, "vmFloorSyncedRef");
  const [vmFloorPromiseRef, setVmFloorPromiseRef] = useRef<Promise<boolean> | null>(null, "vmFloorPromiseRef");
  const [stopEpochRef, setStopEpochRef] = useRef(0, "stopEpochRef");
  const [ackSeqRef, setAckSeqRef] = useRef(0, "ackSeqRef");
  const [abortAcksRef, setAbortAcksRef] = useRef<Record<string, Record<string, unknown>>>({}, "abortAcksRef");
  const [resumeAcksRef, setResumeAcksRef] = useRef<Record<string, Record<string, unknown>>>({}, "resumeAcksRef");
  const [vmStopPendingRef, setVmStopPendingRef] = useRef(false, "vmStopPendingRef");
  const [operatorResumedRef, setOperatorResumedRef] = useRef(false, "operatorResumedRef");
  const [pendingResumeCommitsRef, setPendingResumeCommitsRef] = useRef<
    Record<
      number,
      {
        kind: "resume" | "reflex" | "goal";
        gen: number;
        stopEpoch: number;
        resolvedText: string;
        isPivot: boolean;
        point: [number, number] | null;
        dragTo: [number, number] | null;
        path: [number, number][] | null;
        until: string;
        retryCount?: number;
        createdAt: number;
        expiresAt: number;
      }
    >
  >({}, "pendingResumeCommitsRef");

  const adoptControlGenFloor = (floorGen: number, source: string) => {
    if (!Number.isSafeInteger(floorGen) || floorGen <= 0) return;
    if (floorGen > controlGenRef()) {
      setControlGenRef(floorGen);
      setControlGen(floorGen);
      setEventOrder(xs => [...xs, `control_gen_floor:${source}:${floorGen}`]);
    }
  };

  // Audit #88A/#89A/#90A P0.2: Query GET /health on attach/startup so Coordinator adopts VM
  // `min_control_gen` into control_gen AND respects initial `paused: true` on attach.
  // Require EXPLICIT `{ok: true, paused: boolean, min_control_gen: safeInt >= 0}`:
  // empty `{}` or HTTP 503 NEVER marks health synced!
  const ensureVmFloorSynced = async (): Promise<boolean> => {
    if (!harness.machines.includes("vm")) {
      setVmFloorSyncedRef(true);
      return true;
    }
    if (vmFloorSyncedRef()) {
      return true;
    }
    const existing = vmFloorPromiseRef();
    if (existing) {
      return await existing;
    }
    const p = (async () => {
      try {
        const fetchVm = createFetch("vm");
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
            const vmMin = j.min_control_gen;
            if (vmMin > 0) {
              adoptControlGenFloor(vmMin, "vm_health");
            }
            if (j.paused === true && !operatorResumedRef()) {
              const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
              setPausedRef(true);
              setPaused(true);
              setModeRef(safeMode);
              setMode(safeMode);
              setEventOrder(xs => [...xs, `vm_attach_paused:gen=${vmMin}`]);
            }
            setVmFloorSyncedRef(true);
            return true;
          }
        }
        return false;
      } catch (_e) {
        // Transport or parse error: allow retry on next control transition.
        return false;
      } finally {
        setVmFloorPromiseRef(null);
      }
    })();
    setVmFloorPromiseRef(p);
    return await p;
  };

  useEffect(() => {
    ensureVmFloorSynced();
  }, []);

  useEvent("vm_abort_ack", (ack: Record<string, unknown>) => {
    if (ack && typeof ack.ack_id === "string") {
      const id = ack.ack_id;
      setAbortAcksRef(prev => ({ ...prev, [id]: ack }));
    }
  });

  useEvent("vm_resume_ack", (ack: Record<string, unknown>) => {
    if (ack && typeof ack.ack_id === "string") {
      const id = ack.ack_id;
      setResumeAcksRef(prev => ({ ...prev, [id]: ack }));
    }
  });

  const waitForAbortAck = async (
    ackId: string,
    expectedGen: number,
    timeoutMs = 5000
  ): Promise<{
    vm_pause_ack: boolean;
    vm_release_ack: boolean;
    tx_gen_matched: boolean;
    vm_stop_pending: boolean;
    superseded: boolean;
    gen: number;
    timed_out?: boolean;
  }> => {
    const parseAbortAck = (rec: Record<string, unknown>) => ({
      vm_pause_ack: rec.vm_pause_ack === true,
      vm_release_ack: rec.vm_release_ack === true,
      tx_gen_matched: rec.tx_gen_matched !== false,
      vm_stop_pending: rec.vm_stop_pending === true,
      superseded: rec.superseded === true,
      gen: Number(rec.gen ?? expectedGen),
    });
    const existing = abortAcksRef()[ackId];
    if (existing) {
      return parseAbortAck(existing);
    }
    const deadline = harness.now() + timeoutMs;
    while (true) {
      const cached = abortAcksRef()[ackId];
      if (cached) {
        return parseAbortAck(cached);
      }
      const rem = deadline - harness.now();
      if (rem <= 0) {
        return {
          vm_pause_ack: false,
          vm_release_ack: false,
          tx_gen_matched: false,
          vm_stop_pending: true,
          superseded: false,
          gen: expectedGen,
          timed_out: true,
        };
      }
      const w = (await harness.wait({ ms: rem, events: ["vm_abort_ack"] })) as {
        woke?: string;
        payload?: Record<string, unknown>;
      };
      if (w && w.woke === "event" && w.payload && typeof w.payload.ack_id === "string") {
        const pid = w.payload.ack_id;
        setAbortAcksRef(prev => ({ ...prev, [pid]: w.payload as Record<string, unknown> }));
        if (pid === ackId) {
          return parseAbortAck(w.payload);
        }
      } else if (w && w.woke === "timeout") {
        return {
          vm_pause_ack: false,
          vm_release_ack: false,
          tx_gen_matched: false,
          vm_stop_pending: true,
          superseded: false,
          gen: expectedGen,
          timed_out: true,
        };
      }
    }
  };

  const waitForResumeAck = async (
    ackId: string,
    expectedGen: number,
    timeoutMs = resume_ack_timeout_ms
  ): Promise<{
    ok: boolean;
    superseded: boolean;
    gen: number;
    timed_out?: boolean;
    compensated?: boolean;
    vm_pause_ack?: boolean;
    vm_release_ack?: boolean;
    vm_stop_pending?: boolean;
    held_cleared?: boolean;
    reason?: string;
  }> => {
    const parseAck = (rec: Record<string, unknown>) => ({
      ok: rec.ok === true && rec.held_cleared !== false,
      superseded: rec.superseded === true,
      gen: Number(rec.gen ?? expectedGen),
      compensated: rec.compensated === true,
      vm_pause_ack: typeof rec.vm_pause_ack === "boolean" ? rec.vm_pause_ack : undefined,
      vm_release_ack: typeof rec.vm_release_ack === "boolean" ? rec.vm_release_ack : undefined,
      vm_stop_pending: typeof rec.vm_stop_pending === "boolean" ? rec.vm_stop_pending : undefined,
      held_cleared: typeof rec.held_cleared === "boolean" ? rec.held_cleared : undefined,
      reason: typeof rec.reason === "string" ? rec.reason : undefined,
    });
    const existing = resumeAcksRef()[ackId];
    if (existing) {
      return parseAck(existing);
    }
    const deadline = harness.now() + timeoutMs;
    while (true) {
      const cached = resumeAcksRef()[ackId];
      if (cached) {
        return parseAck(cached);
      }
      const rem = deadline - harness.now();
      if (rem <= 0) {
        return { ok: false, superseded: false, gen: expectedGen, timed_out: true };
      }
      const w = (await harness.wait({ ms: rem, events: ["vm_resume_ack"] })) as {
        woke?: string;
        payload?: Record<string, unknown>;
      };
      if (w && w.woke === "event" && w.payload && typeof w.payload.ack_id === "string") {
        const pid = w.payload.ack_id;
        setResumeAcksRef(prev => ({ ...prev, [pid]: w.payload as Record<string, unknown> }));
        if (pid === ackId) {
          return parseAck(w.payload);
        }
      } else if (w && w.woke === "timeout") {
        return { ok: false, superseded: false, gen: expectedGen, timed_out: true };
      }
    }
  };

  const snapshot = () => ({
    root_objective: rootObjective,
    coaching_notes: coachingNotes,
    mode: modeRef(),
    paused: pausedRef(),
    active_directive: activeDirective,
    active_point: activePoint,
    active_drag_to: activeDragTo,
    active_path: activePath,
    active_until: activeUntil,
    complete: taskCompleteRef(),
    cursor_norm: cursorNormRef(),
    obs_seq: obsSeqRef(),
    fence_seq: fenceSeqRef(),
    control_gen: controlGenRef(),
    action_epoch: actionEpochRef(),
    last_intent_seq: lastIntentSeqRef(),
    lease_active: leaseRef(),
    stall_ticks: stallTicksRef(),
    vm_stop_pending: vmStopPendingRef(),
    pending_resume_count: Object.keys(pendingResumeCommitsRef()).length,
    expired_pending_resumes: expiredPendingResumes,
    last_frame_bytes: lastFrameBytes,
    ticks_seen: ticksSeen,
    tick_seqs: tickSeqs,
    motor_steps: motorSteps,
    motor_aborts: motorAborts,
    motor_act_errors: motorActErrors,
    motor_rollovers: motorRollovers,
    vm_resume_acks: vmResumeAcks,
    suppressed_obs: suppressedObs,
    fenced_directives: fencedDirectives,
    rejected_handoffs: rejectedHandoffs,
    applied_directives: appliedDirectives,
    tutor_highlights: tutorHighlights,
    interrupt_log: interruptLog,
    dropped_intents: droppedIntents,
    slow_brain_v5_p1: slowBrainStats,
    motor_backend,
    event_order: eventOrder,
  });

  // Audit #91A P1.7 + #92A P1.6: Clear cached previous keyframe & stale observation counters on
  const clearPlannerInFlight = (obsSeq?: number) => {
    const cur = plannerInFlightRef();
    if (cur !== null && (obsSeq === undefined || obsSeq >= cur.obs_seq)) {
      setPlannerInFlightRef(null);
    }
  };

  // reset_context, generation bump, or new goal so stale pre-transition observations are NEVER reused!
  const clearCachedObservation = () => {
    setLatestFrameB64Ref(null);
    setLatestFrameB64(null);
    setLatestFrameGenRef(-1);
    setLatestFrameProvenanceRef(null);
    setPendingGoalObsRef(null);
    setStallTicksRef(0);
    setStallTicks(0);
    setPlannerInFlightRef(null);
  };

  // Audit #93A P0-14: Clear completion whenever a stop is pending/failed or superseded!
  const clearCompletionState = (downgradeMode = true) => {
    setPendingCompletionRef(null);
    setTaskCompleteRef(false);
    setTaskComplete(false);
    if (downgradeMode && modeRef() === "DONE_QUIET") {
      setModeRef("QUIET_HOLD");
      setMode("QUIET_HOLD");
    }
  };

  const fetchFreshVmFrame = async (
    expectedGen: number,
    expectedStopEpoch?: number
  ): Promise<{ url: string; gen: number; provenance: "vm_coordinator" } | null> => {
    if (!harness.machines.includes("vm")) return null;
    try {
      const fetchVm = createFetch("vm");
      const hdrs = buildCoordinatorVmHeaders();
      const frameRes = await fetchVm("/frame.jpg", {
        method: "GET",
        ...(hdrs ? { headers: hdrs } : {}),
        responseEncoding: "data_url",
      });
      if (!frameRes.ok) return null;
      const url = await frameRes.dataUrl();
      if (typeof url !== "string" || !VALID_IMAGE_DATA_URL_RE.test(url.trim())) return null;
      const postGen = controlGenRef();
      if (expectedStopEpoch !== undefined) {
        // Same control epoch (e.g., tutor abort's own emergency pause synced controlGen upward):
        // frame was captured AFTER the transition and belongs to `postGen >= expectedGen`.
        if (stopEpochRef() !== expectedStopEpoch || postGen < expectedGen) return null;
      } else if (postGen !== expectedGen) {
        return null;
      }
      const comma = url.indexOf(",");
      const b64 = comma >= 0 ? url.slice(comma + 1) : url;
      setLatestFrameB64Ref(b64);
      setLatestFrameB64(b64);
      setLatestFrameGenRef(postGen);
      setLatestFrameProvenanceRef("vm_coordinator");
      return { url, gen: postGen, provenance: "vm_coordinator" };
    } catch (_e) {
      return null;
    }
  };

  const bumpActionEpoch = () => {
    const nextEpoch = actionEpochRef() + 1;
    setActionEpochRef(nextEpoch);
    return nextEpoch;
  };

  // Atomically advance `fence_seq`, `control_gen`, and `action_epoch` on every control transition,
  // clearing any cached pre-transition keyframe observation.
  const advanceControlFence = () => {
    const nextFence = obsSeqRef() + 1;
    setObsSeqRef(nextFence);
    setObsSeq(nextFence);
    setFenceSeqRef(nextFence);
    setFenceSeq(nextFence);
    const nextGen = controlGenRef() + 1;
    setControlGenRef(nextGen);
    setControlGen(nextGen);
    bumpActionEpoch();
    clearCachedObservation();
    return { fence: nextFence, gen: nextGen };
  };

  // Audit #92A P1.8 + #94A P0: Coordinator-side TTL expiration for orphaned entries in
  // pendingResumeCommitsRef. Compensate ANY uncompensated pending physical transition BEFORE
  // expiry/stale pruning deletes the pending owner so VM can NEVER stay resumed while
  // Coordinator resets to quiet!
  const pruneExpiredPendingResumeCommits = (
    reason = "pending_resume_ttl_expired",
    supersededByNewResume = false
  ) => {
    const map = pendingResumeCommitsRef();
    const keys = Object.keys(map);
    if (keys.length === 0) return;
    const now = harness.now();
    const curGen = controlGenRef();
    const curEpoch = stopEpochRef();
    let changed = false;
    let uncompensatedEntry: { gen: number; kind: string; expired: boolean } | null = null;
    const nextMap: typeof map = {};
    for (const k of keys) {
      const g = Number(k);
      const entry = map[g];
      if (!entry) {
        changed = true;
        continue;
      }
      const isExpired = now >= entry.expiresAt;
      const isStale = entry.gen < curGen || entry.stopEpoch !== curEpoch;
      if (isExpired || isStale) {
        changed = true;
        // Compensate BEFORE deleting if:
        //   (a) the entry expired without a newer resume taking over, OR
        //   (b) control_gen advanced without a STOP (entry.stopEpoch === curEpoch, e.g.
        //       reset_context or lease release) while Coordinator is quiet and no newer
        //       resume is taking over!
        if (
          (isExpired && !supersededByNewResume) ||
          (isStale &&
            !supersededByNewResume &&
            entry.stopEpoch === curEpoch &&
            (pausedRef() || modeRef() !== "ACT"))
        ) {
          uncompensatedEntry = { gen: entry.gen, kind: entry.kind, expired: isExpired };
        }
      } else {
        nextMap[g] = entry;
      }
    }
    if (!changed) return;
    if (uncompensatedEntry && Object.keys(nextMap).length === 0) {
      if (uncompensatedEntry.expired) {
        setExpiredPendingResumes(n => n + 1);
      }
      clearCompletionState(true);
      const safeMode = "QUIET_HOLD";
      setStopEpochRef(n => n + 1);
      const { gen: cancelGen } = advanceControlFence();
      setPausedRef(true);
      setPaused(true);
      setModeRef(safeMode);
      setMode(safeMode);
      setVmStopPendingRef(true);
      setVmStopPending(true);
      setEventOrder(xs => [
        ...xs,
        `pending_resume_expired:gen=${uncompensatedEntry!.gen}:${uncompensatedEntry!.kind}:${reason}:cancel_gen=${cancelGen}`,
      ]);
      // Dispatch compensating STOP BEFORE deleting the pending owner!
      harness.send(
        "root/motor",
        { reason, mode: safeMode, paused: true, gen: cancelGen },
        { event: "abort", priority: "immediate" }
      );
      setPendingResumeCommitsRef({});
      return;
    }
    setPendingResumeCommitsRef(nextMap);
  };

  const registerPendingResumeCommit = (
    gen: number,
    entry: {
      kind: "resume" | "reflex" | "goal";
      gen: number;
      stopEpoch: number;
      resolvedText: string;
      isPivot: boolean;
      point: [number, number] | null;
      dragTo: [number, number] | null;
      path: [number, number][] | null;
      until: string;
      retryCount?: number;
    }
  ) => {
    pruneExpiredPendingResumeCommits("pre_register_prune", true);
    const now = harness.now();
    const ttlMs = Math.max(50, Number(resume_ack_timeout_ms) || 5000);
    setPendingResumeCommitsRef(prev => ({
      ...prev,
      [gen]: {
        ...entry,
        createdAt: now,
        expiresAt: now + ttlMs,
      },
    }));
    (async () => {
      await harness.wait({ ms: ttlMs });
      if (pendingResumeCommitsRef()[gen]) {
        pruneExpiredPendingResumeCommits("ttl_timer");
      }
    })();
  };

  // Push an observation keyframe to Lane 2 (Slow Brain) UNLESS Fast Motor holds an atomic lease,
  // Slow Brain is suspended (`paused` / `QUIET_HOLD` / `DONE_QUIET`) outside a tutor query,
  // or the observation is missing/stale for the current control generation (Audit #91A P1.7).
  const pushSlowBrainObservation = (
    frameDataUrl: string | null,
    trigger: string,
    objectiveOverride?: string,
    notesOverride?: string[],
    allowWhilePaused = false,
    tutorQuery?: string,
    frameGen?: number,
    frameProvenance?: "vm_motor" | "vm_coordinator" | null
  ) => {
    if (leaseRef()) {
      setSuppressedObs(n => n + 1);
      setEventOrder(xs => [...xs, `obs_suppressed:${trigger}`]);
      return;
    }
    if ((pausedRef() || modeRef() !== "ACT") && !allowWhilePaused) {
      setSuppressedObs(n => n + 1);
      setEventOrder(xs => [...xs, `obs_suspended:${trigger}`]);
      return;
    }
    const gen = controlGenRef();
    const cleanUrl = typeof frameDataUrl === "string" ? frameDataUrl.trim() : "";
    const effectiveFrameGen =
      typeof frameGen === "number" && Number.isSafeInteger(frameGen)
        ? frameGen
        : latestFrameGenRef();
    const effectiveProvenance =
      frameProvenance !== undefined ? frameProvenance : latestFrameProvenanceRef();
    // Audit #93A P1: Require EXACT `frame_gen === control_gen` equality (reject future frame_gen > gen
    // AND stale frame_gen < gen) AND genuine VM capture provenance (`vm_motor` | `vm_coordinator`)!
    if (
      !cleanUrl ||
      !VALID_IMAGE_DATA_URL_RE.test(cleanUrl) ||
      !Number.isSafeInteger(effectiveFrameGen) ||
      effectiveFrameGen !== gen ||
      (effectiveProvenance !== "vm_motor" && effectiveProvenance !== "vm_coordinator")
    ) {
      setSuppressedObs(n => n + 1);
      setEventOrder(xs => [
        ...xs,
        `obs_stale_or_missing:${trigger}:gen=${gen}:fgen=${effectiveFrameGen}:prov=${String(effectiveProvenance ?? "none")}`,
      ]);
      return;
    }
    const nextSeq = obsSeqRef() + 1;
    setObsSeqRef(nextSeq);
    setObsSeq(nextSeq);
    const curActionEpoch = actionEpochRef();
    const obsToken = `obs_${nextSeq}_g${gen}_e${curActionEpoch}`;
    setIssuedObsBySeqRef(prev => {
      const next: typeof prev = {};
      const keys = Object.keys(prev).map(Number).sort((a, b) => a - b);
      const keepKeys = keys.slice(-63);
      for (const k of keepKeys) {
        next[k] = prev[k];
      }
      next[nextSeq] = {
        obs_seq: nextSeq,
        obs_gen: gen,
        action_epoch: curActionEpoch,
        obs_token: obsToken,
        trigger,
        consumed: false,
      };
      return next;
    });
    if (trigger !== "tutor") {
      setLatestNonTutorObsSeqRef(nextSeq);
      setPlannerInFlightRef({ obs_seq: nextSeq, gen });
    }
    setEventOrder(xs => [...xs, `obs_push:${nextSeq}:gen=${gen}:ep=${curActionEpoch}:${trigger}`]);
    harness.send(
      "root/slow_brain",
      {
        obs_seq: nextSeq,
        obs_gen: gen,
        control_gen: gen,
        action_epoch: curActionEpoch,
        obs_token: obsToken,
        frame_gen: effectiveFrameGen,
        frame_provenance: effectiveProvenance,
        frame_data_url: cleanUrl,
        root_objective: objectiveOverride ?? rootObjectiveRef(),
        coaching_notes: notesOverride ?? coachingNotesRef(),
        cursor_norm: cursorNormRef(),
        stall_ticks: stallTicksRef(),
        trigger,
        tutor_query: tutorQuery || "",
      },
      { event: "observe", coalesce: "slow_obs" }
    );
  };

  // Back-pressure for motor-driven periodic looks (keyframe / stall). Explicit
  // observe_now, goal, pivot, coach, and tutor observations bypass this throttle.
  // While the planner has an unanswered look in this generation, or while the screen
  // is unchanged for fewer than PERIODIC_OBS_MIN_STEPS motor steps, suppress periodic
  // re-polls so slow planners are not fenced as superseded_by_newer_obs.
  const pushPeriodicObservation = (
    frameDataUrl: string,
    trigger: "keyframe" | "stall",
    frameGen: number,
    frameProvenance: "vm_motor" | "vm_coordinator"
  ) => {
    const gen = controlGenRef();
    if (leaseRef() || pausedRef() || modeRef() !== "ACT" || frameGen !== gen) {
      pushSlowBrainObservation(
        frameDataUrl,
        trigger,
        undefined,
        undefined,
        false,
        undefined,
        frameGen,
        frameProvenance
      );
      return;
    }
    const inFlight = plannerInFlightRef();
    const last = lastPeriodicObsRef();
    const step = motorStepCountRef();
    if (
      (inFlight !== null && inFlight.gen === gen) ||
      (last !== null &&
        last.epoch === actionEpochRef() &&
        last.gen === gen &&
        step - last.step < PERIODIC_OBS_MIN_STEPS)
    ) {
      setSuppressedObs(n => n + 1);
      return;
    }
    setLastPeriodicObsRef({ step, epoch: actionEpochRef(), gen });
    pushSlowBrainObservation(
      frameDataUrl,
      trigger,
      undefined,
      undefined,
      false,
      undefined,
      frameGen,
      frameProvenance
    );
  };

  // Lane 1 -> Root & HTTP POST /intent shared handler:
  //   - Audit #88A/#89A P0.1: Runs stop/prohibition classification FIRST (ahead of tutor & reflex)!
  //   - Audit #89A P0.2: Latches local STOP & sends motor abort IMMEDIATELY BEFORE awaiting /health!
  //   - Audit #89A P0.3: Never commits new objective / mode="ACT" / paused=false if VM /resume fails!
  //   - Audit #89A P1.2: Direct seqless STOP advances last_intent_seq; rejects negative/NaN/fractional seqs with 400!
  //   - Audit #89A P2: Validates reflex geometry BEFORE consuming seq so corrected retries are not 409'd!
  const applyIntent = async (
    intent: {
      kind?: string;
      mode?: string;
      forced_kind?: string;
      emergency?: boolean;
      text?: unknown;
      is_pivot?: boolean;
      seq?: unknown;
      source?: string;
      point?: unknown;
      drag_to?: unknown;
      path?: unknown;
      until?: unknown;
    },
    opts: { waitForAck?: boolean } = {}
  ): Promise<{
    ok: boolean;
    status: number;
    kind: string;
    seq?: number;
    gen?: number;
    dropped?: boolean;
    superseded?: boolean;
    reason?: string;
    last_intent_seq?: number;
    vm_pause_ack?: boolean;
    vm_release_ack?: boolean;
    vm_resume_ack?: boolean;
    vm_stop_pending?: boolean;
    mode?: string;
    paused?: boolean;
  }> => {
    // Audit #92A P1.8: Evict any expired/orphaned pending async resume entries on every intent arrival.
    pruneExpiredPendingResumeCommits("intent_arrival");

    // Audit #91A P1.4: Strictly reject non-string `text` (`null`, arrays `["stop"]`, objects,
    // numbers) BEFORE routing — NEVER stringify into an executable goal!
    if (!intent || typeof intent !== "object") {
      return { ok: false, status: 400, kind: "invalid", reason: "invalid_text" };
    }
    const isExplicitEmergency = intent.emergency === true;
    if (
      typeof intent.text !== "string" &&
      !(
        intent.text === undefined &&
        (isExplicitEmergency || intent.forced_kind === "kill" || intent.forced_kind === "quiet")
      )
    ) {
      setDroppedIntents(xs => [
        ...xs,
        {
          kind: String(intent.kind || "invalid"),
          text: null,
          seq: intent.seq ?? null,
          last_intent_seq: lastIntentSeqRef(),
          reason: "invalid_text",
        },
      ]);
      setEventOrder(xs => [...xs, "intent_dropped:invalid_text"]);
      return { ok: false, status: 400, kind: "invalid", dropped: true, reason: "invalid_text" };
    }
    const rawText = typeof intent.text === "string" ? intent.text : "";
    // Audit #88A/#89A/#90A P0.1 + #94A P0-02:
    //   1. Explicit forced_kind="kill"/"quiet" OR emergency===true ALWAYS enforces emergency STOP/QUIET
    //      — even with text="resume", mode="reflex", or forced_kind="resume"!
    //   2. Stop/prohibition/hands-off classification ALWAYS runs ahead of tutor/coach/reflex/goal!
    //   3. Preserved kind="kill"/"quiet" from VoiceLane ALWAYS enforces STOP even when mode="reflex"!
    const fastKillAlready =
      intent.forced_kind === "kill" || (intent.kind === "kill" && !isExplicitEmergency);
    const stopOverride = fastKillAlready ? "kill" : classifyStopOrProhibition(rawText);
    let kind: string;
    let resolvedText = rawText.trim();
    let isPivot = Boolean(intent.is_pivot);
    if (
      isExplicitEmergency ||
      intent.forced_kind === "kill" ||
      intent.forced_kind === "quiet" ||
      intent.kind === "kill" ||
      intent.kind === "quiet"
    ) {
      if (isExplicitEmergency) {
        kind =
          intent.forced_kind === "quiet" ||
          (intent.forced_kind !== "kill" && intent.kind !== "kill" && stopOverride === "quiet")
            ? "quiet"
            : "kill";
      } else {
        kind =
          intent.forced_kind === "kill" || intent.kind === "kill" || stopOverride === "kill"
            ? "kill"
            : "quiet";
      }
      isPivot = false;
    } else if (stopOverride !== null) {
      kind = stopOverride;
      isPivot = false;
    } else if (intent.forced_kind) {
      const resolved = resolveIntentWithMode(rawText, intent.mode, intent.forced_kind, false);
      kind = resolved ? resolved.kind : intent.forced_kind;
      resolvedText = resolved ? resolved.text : resolvedText;
      isPivot = Boolean(resolved && resolved.is_pivot);
    } else if (intent.mode === "reflex") {
      const resolved = resolveIntentWithMode(rawText, "reflex", intent.forced_kind, false);
      kind = resolved ? resolved.kind : "reflex";
      resolvedText = resolved ? resolved.text : resolvedText;
      isPivot = false;
    } else if (intent.kind) {
      kind = intent.kind;
    } else {
      const resolved = resolveIntentWithMode(rawText, intent.mode, intent.forced_kind, false);
      if (!resolved) {
        return { ok: false, status: 400, kind: "empty", reason: "empty_intent" };
      }
      kind = resolved.kind;
      resolvedText = resolved.text;
      isPivot = Boolean(resolved.is_pivot);
    }

    if (
      kind !== "kill" &&
      kind !== "quiet" &&
      kind !== "resume" &&
      kind !== "tutor" &&
      kind !== "coach" &&
      kind !== "reflex" &&
      kind !== "goal"
    ) {
      return { ok: false, status: 400, kind, reason: `unknown_kind:${kind}` };
    }

    const isEmergencyStop = kind === "kill" || kind === "quiet";
    // Audit #90A P1.2 & #91A P1.3: Consistent sequence bounds across STOP & resume via
    // `isValidSeqForLast(intent.seq, lastIntentSeqRef())`:
    //   - `STOP(N), STOP(N+5), resume(N+2)` ALWAYS advances to `N+5` and rejects stale `N+2` (409).
    //   - `STOP(N), resume(MAX_SAFE_SEQ - 1), seqless STOP` rejects out-of-bound `resume` (400)
    //     and NEVER permanently locks out valid future sequences!
    const hasRawSeq = intent.seq !== undefined;
    const isValidSafeSeq = isValidSeqForLast(intent.seq, lastIntentSeqRef());
    const safeSeq = isValidSafeSeq ? (intent.seq as number) : 0;
    const priorSeqFloor = Math.max(lastIntentSeqRef(), outstandingIntentSeqRef());

    // Audit #88A/#89A P1.2:
    //   - Reject negative, zero, NaN, Infinity, fractional, >MAX_SAFE_SEQ, or non-number seqs with 400
    //     on ALL non-stop intents (even when last_intent_seq === 0).
    //   - When last_intent_seq > 0, reject missing or stale seqs with 409 on non-stop intents.
    //   - Emergency `kill` / `quiet` ALWAYS win and are NEVER dropped by seq guards (P1 #17).
    if (!isEmergencyStop) {
      if (hasRawSeq && !isValidSafeSeq) {
        const seqDesc = typeof intent.seq === "number" && Number.isNaN(intent.seq) ? "NaN" : intent.seq;
        setDroppedIntents(xs => [
          ...xs,
          {
            kind,
            text: resolvedText,
            seq: seqDesc,
            last_intent_seq: lastIntentSeqRef(),
            reason: "invalid_seq",
          },
        ]);
        setEventOrder(xs => [
          ...xs,
          `intent_dropped:${kind}:invalid_seq:${String(seqDesc)}`,
        ]);
        return {
          ok: false,
          status: 400,
          kind,
          dropped: true,
          reason: "invalid_seq",
          last_intent_seq: lastIntentSeqRef(),
        };
      }
      if (lastIntentSeqRef() > 0) {
        if (!hasRawSeq) {
          setDroppedIntents(xs => [
            ...xs,
            {
              kind,
              text: resolvedText,
              seq: null,
              last_intent_seq: lastIntentSeqRef(),
              reason: "missing_seq",
            },
          ]);
          setEventOrder(xs => [
            ...xs,
            `intent_dropped:${kind}:missing_seq:last=${lastIntentSeqRef()}`,
          ]);
          return {
            ok: false,
            status: 409,
            kind,
            dropped: true,
            reason: "missing_seq",
            last_intent_seq: lastIntentSeqRef(),
          };
        }
        if (safeSeq <= lastIntentSeqRef()) {
          setDroppedIntents(xs => [
            ...xs,
            {
              kind,
              text: resolvedText,
              seq: safeSeq,
              last_intent_seq: lastIntentSeqRef(),
              reason: "stale_seq",
            },
          ]);
          setEventOrder(xs => [...xs, `intent_dropped:${kind}:${safeSeq}<=${lastIntentSeqRef()}`]);
          return {
            ok: false,
            status: 409,
            kind,
            seq: safeSeq,
            dropped: true,
            reason: "stale_seq",
            last_intent_seq: lastIntentSeqRef(),
          };
        }
      }
    }

    // Audit #89A P2: Validate reflex geometry BEFORE consuming `last_intent_seq` so a corrected
    // retry with the same `seq` is NEVER 409'd as stale!
    let reflexPoint: [number, number] | null = null;
    let reflexDragTo: [number, number] | null = null;
    let reflexPath: [number, number][] | null = null;
    let reflexUntil = "";
    if (kind === "reflex") {
      if (intent.point !== undefined && intent.point !== null) {
        const ptCheck = validateNormalizedPoint(intent.point, "point");
        if (!ptCheck.ok) {
          return { ok: false, status: 400, kind, reason: ptCheck.error };
        }
        reflexPoint = ptCheck.value;
      }
      if (intent.drag_to !== undefined && intent.drag_to !== null) {
        const dragCheck = validateNormalizedPoint(intent.drag_to, "drag_to");
        if (!dragCheck.ok) {
          return { ok: false, status: 400, kind, reason: dragCheck.error };
        }
        reflexDragTo = dragCheck.value;
      }
      if (intent.path !== undefined && intent.path !== null) {
        const pathCheck = validateNormalizedPath(intent.path);
        if (!pathCheck.ok) {
          return { ok: false, status: 400, kind, reason: pathCheck.error };
        }
        reflexPath = pathCheck.value;
      }
      const geomCheck = validateGeometryConsistency(reflexPoint, reflexDragTo, reflexPath);
      if (!geomCheck.ok) {
        return { ok: false, status: 400, kind, reason: geomCheck.error };
      }
      if (intent.until !== undefined && intent.until !== null && typeof intent.until !== "string") {
        return { ok: false, status: 400, kind, reason: "until must be a string" };
      }
      reflexUntil = typeof intent.until === "string" ? intent.until : "";
    }

    // Audit #94A P0: Fence activating intents (`resume`/`reflex`/`goal`) while an unreconciled
    // STOP (`vmStopPendingRef() === true`) has not yet completed remote VM pause+release!
    if (
      !isEmergencyStop &&
      (kind === "resume" || kind === "reflex" || kind === "goal") &&
      vmStopPendingRef()
    ) {
      setDroppedIntents(xs => [
        ...xs,
        {
          kind,
          text: resolvedText,
          seq: isValidSafeSeq ? safeSeq : null,
          last_intent_seq: lastIntentSeqRef(),
          reason: "fenced_pending_stop_reconciliation",
        },
      ]);
      setEventOrder(xs => [...xs, `intent_fenced:${kind}:vm_stop_pending`]);
      return {
        ok: false,
        status: 409,
        kind,
        seq: isValidSafeSeq ? safeSeq : undefined,
        dropped: true,
        reason: "fenced_pending_stop_reconciliation",
        last_intent_seq: lastIntentSeqRef(),
        mode: modeRef(),
        paused: pausedRef(),
        vm_resume_ack: false,
        vm_stop_pending: true,
      };
    }

    // Audit #89A/#90A/#91A P1.3 + #94A P0: Allocate emergency STOP sequences strictly above
    // every outstanding intent sequence (`max(lastIntentSeqRef, outstandingIntentSeqRef)`),
    // and never jump to MAX_SAFE_SEQ ceiling!
    let recordedSeq: number;
    if (isEmergencyStop) {
      if (isValidSafeSeq && safeSeq > priorSeqFloor) {
        recordedSeq = safeSeq;
      } else {
        recordedSeq = Math.min(priorSeqFloor + 1, MAX_SAFE_SEQ - 1);
      }
      setLastIntentSeqRef(recordedSeq);
      if (recordedSeq > outstandingIntentSeqRef()) {
        setOutstandingIntentSeqRef(recordedSeq);
      }
    } else if (isValidSafeSeq && safeSeq > lastIntentSeqRef()) {
      recordedSeq = safeSeq;
      setLastIntentSeqRef(safeSeq);
      setLastIntentSeq(safeSeq);
      if (recordedSeq > outstandingIntentSeqRef()) {
        setOutstandingIntentSeqRef(recordedSeq);
      }
    } else {
      recordedSeq = Math.min(lastIntentSeqRef() + 1, MAX_SAFE_SEQ - 1);
      setLastIntentSeqRef(recordedSeq);
      setLastIntentSeq(recordedSeq);
      if (recordedSeq > outstandingIntentSeqRef()) {
        setOutstandingIntentSeqRef(recordedSeq);
      }
    }

    const nextAckId = opts.waitForAck
      ? (() => {
          const id = `ack_${ackSeqRef() + 1}`;
          setAckSeqRef(n => n + 1);
          return id;
        })()
      : undefined;

    // Audit #89A/#90A P0.2: Emergency STOP (`kill` / `quiet`) and `tutor` MUST locally fence/latch STOP
    // and dispatch immediate `abort` to Motor & Slow Brain SYNCHRONOUSLY BEFORE any `await` or `/health`!
    if (kind === "kill" || kind === "quiet") {
      const reason = kind === "kill" ? "voice_kill" : "voice_quiet";
      // Update all synchronous refs and dispatch immediate motor abort BEFORE React useState writes!
      setStopEpochRef(n => n + 1);
      setPendingResumeCommitsRef({});
      const nextFence = obsSeqRef() + 1;
      setObsSeqRef(nextFence);
      setFenceSeqRef(nextFence);
      const gen = controlGenRef() + 1;
      setControlGenRef(gen);
      bumpActionEpoch();
      setLatestFrameB64Ref(null);
      setLatestFrameGenRef(-1);
      setLatestFrameProvenanceRef(null);
      setPendingGoalObsRef(null);
      setStallTicksRef(0);
      setPausedRef(true);
      setModeRef("QUIET_HOLD");
      setTutorPendingRef(false);
      setQueuedTutorRef(null);
      setPendingCompletionRef(null);
      setTaskCompleteRef(false);
      setEventOrder(xs => [...xs, `voice:${kind}`]);
      await harness.send(
        "root/motor",
        { reason, mode: "QUIET_HOLD", paused: true, gen, ack_id: nextAckId },
        { event: "abort", priority: "immediate" }
      );
      setObsSeq(nextFence);
      setFenceSeq(nextFence);
      setControlGen(gen);
      setLastIntentSeq(recordedSeq);
      setLatestFrameB64(null);
      setStallTicks(0);
      setTaskComplete(false);
      setInterruptLog(xs => [...xs, { kind, text: resolvedText, seq: recordedSeq }]);
      setPaused(true);
      setMode("QUIET_HOLD");
      setActivePoint(null);
      setActiveDragTo(null);
      setActivePath(null);
      setActiveUntil("");
      await harness.send(
        "root/slow_brain",
        { reason, gen, clear_cached: true },
        { event: "abort", priority: "immediate" }
      );
      if (nextAckId) {
        const ack = await waitForAbortAck(nextAckId, gen);
        // Audit #90A P1.1: NEVER discard `superseded` or return HTTP 200 `{ok:true, mode:"ACT", paused:false}`
        // when a delayed STOP ack was superseded by a newer resume! Return HTTP 409 `{ok:false, superseded:true}`!
        const superseded =
          Boolean(ack.superseded) ||
          (!pausedRef() && modeRef() === "ACT") ||
          (controlGenRef() > Math.max(gen, ack.gen) && !pausedRef());
        if (superseded) {
          return {
            ok: false,
            status: 409,
            kind,
            seq: recordedSeq,
            gen: controlGenRef(),
            superseded: true,
            reason: "superseded_during_abort",
            mode: modeRef(),
            paused: pausedRef(),
            vm_pause_ack: ack.vm_pause_ack,
            vm_release_ack: ack.vm_release_ack,
          };
        }
        if (ack.gen > controlGenRef()) {
          adoptControlGenFloor(ack.gen, "vm_abort_ack");
        }
        const ackOk = Boolean(ack.vm_pause_ack && ack.vm_release_ack && ack.tx_gen_matched);
        const pendingStop = !ackOk || Boolean(ack.vm_stop_pending);
        setVmStopPendingRef(pendingStop);
        setVmStopPending(pendingStop);
        return {
          ok: ackOk,
          status: ackOk ? 200 : 502,
          kind,
          seq: recordedSeq,
          gen: ack.gen,
          mode: modeRef(),
          paused: pausedRef(),
          vm_pause_ack: ack.vm_pause_ack,
          vm_release_ack: ack.vm_release_ack,
          vm_stop_pending: pendingStop,
        };
      }
      return { ok: true, status: 200, kind, seq: recordedSeq, gen, mode: modeRef(), paused: pausedRef() };
    }

    if (kind === "tutor") {
      const tutorStopEpoch = stopEpochRef() + 1;
      setStopEpochRef(tutorStopEpoch);
      setPendingResumeCommitsRef({});
      clearCompletionState(true);
      setInterruptLog(xs => [...xs, { kind, text: resolvedText, seq: recordedSeq }]);
      setEventOrder(xs => [...xs, `voice:${kind}`]);
      const { gen } = advanceControlFence();
      setPausedRef(true);
      setPaused(true);
      setModeRef("QUIET_HOLD");
      setMode("QUIET_HOLD");
      setTutorPendingRef(true);
      await Promise.all([
        harness.send(
          "root/motor",
          { reason: "voice_tutor", mode: "QUIET_HOLD", paused: true, gen, ack_id: nextAckId },
          { event: "abort", priority: "immediate" }
        ),
        harness.send(
          "root/slow_brain",
          { reason: "voice_tutor", gen, clear_cached: true },
          { event: "abort", priority: "immediate" }
        ),
      ]);
      // P1 #18 & Audit #91A P1.7: If a motor lease is still active while motor aborts/releases held buttons,
      // queue the tutor request so onLeaseRelease replays it with a fresh post-transition frame!
      // Otherwise fetch a fresh post-transition frame directly from VM (never reuse stale cached frame!).
      if (leaseRef()) {
        setQueuedTutorRef({ text: resolvedText, frameDataUrl: null });
        setEventOrder(xs => [...xs, `tutor_queued_during_lease:gen=${gen}`]);
      } else {
        setQueuedTutorRef(null);
        const freshTutor = await fetchFreshVmFrame(gen, tutorStopEpoch);
        if (freshTutor && tutorPendingRef() && stopEpochRef() === tutorStopEpoch) {
          pushSlowBrainObservation(
            freshTutor.url,
            "tutor",
            rootObjectiveRef(),
            coachingNotesRef(),
            true,
            resolvedText,
            freshTutor.gen,
            freshTutor.provenance
          );
        }
      }
      if (nextAckId) {
        const ack = await waitForAbortAck(nextAckId, gen);
        const superseded =
          Boolean(ack.superseded) ||
          (!pausedRef() && modeRef() === "ACT") ||
          (controlGenRef() > Math.max(gen, ack.gen) && !pausedRef());
        if (superseded) {
          return {
            ok: false,
            status: 409,
            kind,
            seq: recordedSeq,
            gen: controlGenRef(),
            superseded: true,
            reason: "superseded_during_abort",
            mode: modeRef(),
            paused: pausedRef(),
            vm_pause_ack: ack.vm_pause_ack,
            vm_release_ack: ack.vm_release_ack,
          };
        }
        if (ack.gen > controlGenRef()) {
          adoptControlGenFloor(ack.gen, "vm_abort_ack");
        }
        const ackOk = Boolean(ack.vm_pause_ack && ack.vm_release_ack && ack.tx_gen_matched);
        const pendingStop = !ackOk || Boolean(ack.vm_stop_pending);
        setVmStopPendingRef(pendingStop);
        setVmStopPending(pendingStop);
        return {
          ok: ackOk,
          status: ackOk ? 200 : 502,
          kind,
          seq: recordedSeq,
          gen: ack.gen,
          mode: modeRef(),
          paused: pausedRef(),
          vm_pause_ack: ack.vm_pause_ack,
          vm_release_ack: ack.vm_release_ack,
          vm_stop_pending: pendingStop,
        };
      }
      return { ok: true, status: 200, kind, seq: recordedSeq, gen, mode: modeRef(), paused: pausedRef() };
    }

    if (kind === "coach") {
      const midDragActive = leaseRef();
      setInterruptLog(xs => [...xs, { kind, text: resolvedText, seq: recordedSeq, mid_drag: midDragActive }]);
      setEventOrder(xs => [...xs, midDragActive ? `voice:mid_drag_correction` : `voice:${kind}`]);
      const nextNotes = [...coachingNotesRef().slice(-5), resolvedText];
      setCoachingNotesRef(nextNotes);
      setCoachingNotes(nextNotes);
      // Affordance #34: Deliver live mid-drag voice correction to FastMotor with HIGH priority
      // and coalesced mailbox so the trajectory adjusts on the VERY NEXT 200ms tick WITHOUT
      // breaking an active drag lease!
      await harness.send(
        "root/motor",
        {
          coaching_notes: nextNotes,
          correction: resolvedText,
          mid_drag: midDragActive,
          gen: controlGenRef(),
        },
        { event: "motor_correction", priority: "immediate", coalesce: "motor_correction" }
      );
      const b64 = latestFrameB64Ref();
      const fGen = latestFrameGenRef();
      const fProv = latestFrameProvenanceRef();
      if (!midDragActive && b64 && fGen === controlGenRef() && fProv !== null) {
        pushSlowBrainObservation(
          `data:image/jpeg;base64,${b64}`,
          "coach",
          rootObjectiveRef(),
          nextNotes,
          false,
          undefined,
          fGen,
          fProv
        );
      }
      return {
        ok: true,
        status: 200,
        kind,
        seq: recordedSeq,
        mid_drag_correction: midDragActive,
        mode: modeRef(),
        paused: pausedRef(),
      };
    }

    // Non-stop actuator-resuming intents (`resume`, `reflex`, `goal`):
    // Ensure VM /health min_control_gen floor is synced BEFORE advancing control_gen and resuming!
    const preStopEpoch = stopEpochRef();
    if (!vmFloorSyncedRef()) {
      const synced = await ensureVmFloorSynced();
      if (stopEpochRef() !== preStopEpoch || lastIntentSeqRef() > recordedSeq) {
        return {
          ok: false,
          status: 409,
          kind,
          seq: recordedSeq,
          dropped: true,
          reason: "superseded_during_health_sync",
          mode: modeRef(),
          paused: pausedRef(),
          vm_resume_ack: false,
        };
      }
      if (!synced) {
        return {
          ok: false,
          status: 502,
          kind,
          seq: recordedSeq,
          reason: "vm_health_sync_failed",
          mode: modeRef(),
          paused: pausedRef(),
          vm_resume_ack: false,
        };
      }
    }

    setInterruptLog(xs => [...xs, { kind, text: resolvedText, seq: recordedSeq }]);
    setEventOrder(xs => [...xs, `voice:${kind}`]);

    // Audit #90A/#91A P0.2 & P0.3: On `/resume` timeout, 409 supersession (e.g., after lease
    // release advances gen), or uncompensated failure, ALWAYS invalidate the pending generation
    // token AND issue a higher-generation compensating `/pause` + `/release_held` via `abort`,
    // retaining `vm_stop_pending` until BOTH acknowledgements arrive!
    const cancelAndCompensateResume = async (
      safeMode: "QUIET_HOLD" | "DONE_QUIET",
      reason: string
    ): Promise<{
      gen: number;
      vm_pause_ack: boolean;
      vm_release_ack: boolean;
      vm_stop_pending: boolean;
    }> => {
      setStopEpochRef(n => n + 1);
      setPendingResumeCommitsRef({});
      clearCompletionState(true);
      const { gen: cancelGen } = advanceControlFence();
      setPausedRef(true);
      setPaused(true);
      setModeRef("QUIET_HOLD");
      setMode("QUIET_HOLD");
      setVmStopPendingRef(true);
      setVmStopPending(true);
      setEventOrder(xs => [...xs, `resume_compensating_pause:${reason}:gen=${cancelGen}`]);
      const cancelAckId = `ack_${ackSeqRef() + 1}`;
      setAckSeqRef(n => n + 1);
      await harness.send(
        "root/motor",
        { reason, mode: "QUIET_HOLD", paused: true, gen: cancelGen, ack_id: cancelAckId },
        { event: "abort", priority: "immediate" }
      );
      const abortAck = await waitForAbortAck(
        cancelAckId,
        cancelGen,
        Math.max(250, Math.min(resume_ack_timeout_ms, 1500))
      );
      if (abortAck.gen > controlGenRef()) {
        adoptControlGenFloor(abortAck.gen, "compensating_abort_ack");
      }
      const okStop = Boolean(abortAck.vm_pause_ack && abortAck.vm_release_ack && !abortAck.timed_out);
      const stillPending = !okStop || Boolean(abortAck.vm_stop_pending);
      setVmStopPendingRef(stillPending);
      setVmStopPending(stillPending);
      return {
        gen: Math.max(cancelGen, abortAck.gen),
        vm_pause_ack: abortAck.vm_pause_ack,
        vm_release_ack: abortAck.vm_release_ack,
        vm_stop_pending: stillPending,
      };
    };

    if (kind === "resume") {
      if (nextAckId) {
        // Audit #89A/#90A/#91A P0.3: Do NOT commit mode="ACT" or paused=false until VM /resume acks,
        // and send explicit `motor_resume_commit` AFTER coordinator commit!
        const nextFence = obsSeqRef() + 1;
        setObsSeqRef(nextFence);
        setFenceSeqRef(nextFence);
        const gen = controlGenRef() + 1;
        setControlGenRef(gen);
        await harness.send(
          "root/motor",
          { reason: "voice_resume", mode: "ACT", gen, ack_id: nextAckId },
          { event: "motor_resume", priority: "immediate" }
        );
        const ack = await waitForResumeAck(nextAckId, gen);
        if (ack.superseded || controlGenRef() !== gen || stopEpochRef() !== preStopEpoch) {
          const alreadyAbortedByStop =
            ack.superseded === true &&
            ack.ok === false &&
            pausedRef() &&
            modeRef() !== "ACT" &&
            stopEpochRef() !== preStopEpoch;
          if (alreadyAbortedByStop) {
            if (ack.vm_stop_pending === true) {
              setVmStopPendingRef(true);
              setVmStopPending(true);
            }
            return {
              ok: false,
              status: 409,
              kind,
              seq: recordedSeq,
              gen: controlGenRef(),
              dropped: true,
              superseded: true,
              reason: "superseded_during_resume",
              mode: modeRef(),
              paused: pausedRef(),
              vm_resume_ack: false,
              vm_pause_ack: ack.vm_pause_ack,
              vm_release_ack: ack.vm_release_ack,
              vm_stop_pending: Boolean(ack.vm_stop_pending || vmStopPendingRef()),
            };
          }
          const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
          const comp = await cancelAndCompensateResume(safeMode, "resume_superseded_409");
          return {
            ok: false,
            status: 409,
            kind,
            seq: recordedSeq,
            gen: comp.gen,
            dropped: true,
            superseded: true,
            reason: "superseded_during_resume",
            mode: modeRef(),
            paused: pausedRef(),
            vm_resume_ack: false,
            vm_pause_ack: comp.vm_pause_ack,
            vm_release_ack: comp.vm_release_ack,
            vm_stop_pending: comp.vm_stop_pending,
          };
        }
        setObsSeq(nextFence);
        setFenceSeq(nextFence);
        setControlGen(gen);
        if (!ack.ok) {
          const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
          let finalGen = ack.gen;
          let vmPauseAck = ack.vm_pause_ack;
          let vmReleaseAck = ack.vm_release_ack;
          let stopPending =
            typeof ack.vm_stop_pending === "boolean"
              ? ack.vm_stop_pending
              : Boolean(vmStopPendingRef());
          if (ack.timed_out) {
            const comp = await cancelAndCompensateResume(safeMode, "resume_ack_timeout");
            finalGen = comp.gen;
            vmPauseAck = comp.vm_pause_ack;
            vmReleaseAck = comp.vm_release_ack;
            stopPending = comp.vm_stop_pending;
          } else {
            if (ack.gen > controlGenRef()) {
              adoptControlGenFloor(ack.gen, "resume_compensating_stop");
            }
            setPausedRef(true);
            setPaused(true);
            setModeRef(safeMode);
            setMode(safeMode);
            setVmStopPendingRef(stopPending);
            setVmStopPending(stopPending);
          }
          return {
            ok: false,
            status: 502,
            kind,
            seq: recordedSeq,
            gen: finalGen,
            reason: ack.timed_out ? "resume_ack_timeout" : ack.reason || "vm_resume_failed",
            mode: modeRef(),
            paused: pausedRef(),
            vm_resume_ack: false,
            vm_pause_ack: vmPauseAck,
            vm_release_ack: vmReleaseAck,
            vm_stop_pending: stopPending,
          };
        }
        clearCachedObservation();
        setOperatorResumedRef(true);
        setVmStopPendingRef(false);
        setVmStopPending(false);
        setPausedRef(false);
        setPaused(false);
        setModeRef("ACT");
        setMode("ACT");
        setTutorPendingRef(false);
        setQueuedTutorRef(null);
        clearCompletionState(false);
        await harness.send(
          "root/motor",
          { gen, reason: "voice_resume" },
          { event: "motor_resume_commit", priority: "immediate" }
        );
        return {
          ok: true,
          status: 200,
          kind,
          seq: recordedSeq,
          gen: ack.gen,
          mode: modeRef(),
          paused: pausedRef(),
          vm_resume_ack: true,
        };
      }
      // Audit #90A P0.3 & #91A P0: Even on async voice resume, NEVER commit ACT or push
      // controlGen props to Motor before VM /resume confirms!
      const nextFence = obsSeqRef() + 1;
      setObsSeqRef(nextFence);
      setFenceSeqRef(nextFence);
      const gen = controlGenRef() + 1;
      setControlGenRef(gen);
      registerPendingResumeCommit(gen, {
        kind: "resume",
        gen,
        stopEpoch: preStopEpoch,
        resolvedText,
        isPivot: false,
        point: null,
        dragTo: null,
        path: null,
        until: "",
      });
      await harness.send(
        "root/motor",
        { reason: "voice_resume", mode: "ACT", gen },
        { event: "motor_resume", priority: "immediate" }
      );
      return { ok: true, status: 200, kind, seq: recordedSeq, gen, mode: modeRef(), paused: pausedRef() };
    }

    if (kind === "reflex") {
      if (nextAckId) {
        // Audit #89A/#90A/#91A P0.3: Do NOT commit directive, geometry, mode="ACT", or paused=false
        // until VM /resume acks, then send explicit `motor_resume_commit`!
        const nextFence = obsSeqRef() + 1;
        setObsSeqRef(nextFence);
        setFenceSeqRef(nextFence);
        const gen = controlGenRef() + 1;
        setControlGenRef(gen);
        await harness.send(
          "root/motor",
          {
            reason: "voice_reflex",
            mode: "ACT",
            gen,
            root_objective: rootObjectiveRef(),
            directive: resolvedText,
            point: reflexPoint,
            drag_to: reflexDragTo,
            path: reflexPath,
            until: reflexUntil,
            clear_geometry: true,
            ack_id: nextAckId,
          },
          { event: "motor_resume", priority: "immediate" }
        );
        const ack = await waitForResumeAck(nextAckId, gen);
        if (ack.superseded || controlGenRef() !== gen || stopEpochRef() !== preStopEpoch) {
          const alreadyAbortedByStop =
            ack.superseded === true &&
            ack.ok === false &&
            pausedRef() &&
            modeRef() !== "ACT" &&
            stopEpochRef() !== preStopEpoch;
          if (alreadyAbortedByStop) {
            if (ack.vm_stop_pending === true) {
              setVmStopPendingRef(true);
              setVmStopPending(true);
            }
            return {
              ok: false,
              status: 409,
              kind,
              seq: recordedSeq,
              gen: controlGenRef(),
              dropped: true,
              superseded: true,
              reason: "superseded_during_resume",
              mode: modeRef(),
              paused: pausedRef(),
              vm_resume_ack: false,
              vm_pause_ack: ack.vm_pause_ack,
              vm_release_ack: ack.vm_release_ack,
              vm_stop_pending: Boolean(ack.vm_stop_pending || vmStopPendingRef()),
            };
          }
          const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
          const comp = await cancelAndCompensateResume(safeMode, "resume_superseded_409");
          return {
            ok: false,
            status: 409,
            kind,
            seq: recordedSeq,
            gen: comp.gen,
            dropped: true,
            superseded: true,
            reason: "superseded_during_resume",
            mode: modeRef(),
            paused: pausedRef(),
            vm_resume_ack: false,
            vm_pause_ack: comp.vm_pause_ack,
            vm_release_ack: comp.vm_release_ack,
            vm_stop_pending: comp.vm_stop_pending,
          };
        }
        setObsSeq(nextFence);
        setFenceSeq(nextFence);
        setControlGen(gen);
        if (!ack.ok) {
          const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
          let finalGen = ack.gen;
          let vmPauseAck = ack.vm_pause_ack;
          let vmReleaseAck = ack.vm_release_ack;
          let stopPending =
            typeof ack.vm_stop_pending === "boolean"
              ? ack.vm_stop_pending
              : Boolean(vmStopPendingRef());
          if (ack.timed_out) {
            const comp = await cancelAndCompensateResume(safeMode, "resume_ack_timeout");
            finalGen = comp.gen;
            vmPauseAck = comp.vm_pause_ack;
            vmReleaseAck = comp.vm_release_ack;
            stopPending = comp.vm_stop_pending;
          } else {
            if (ack.gen > controlGenRef()) {
              adoptControlGenFloor(ack.gen, "resume_compensating_stop");
            }
            setPausedRef(true);
            setPaused(true);
            setModeRef(safeMode);
            setMode(safeMode);
            setVmStopPendingRef(stopPending);
            setVmStopPending(stopPending);
          }
          return {
            ok: false,
            status: 502,
            kind,
            seq: recordedSeq,
            gen: finalGen,
            reason: ack.timed_out ? "resume_ack_timeout" : ack.reason || "vm_resume_failed",
            mode: modeRef(),
            paused: pausedRef(),
            vm_resume_ack: false,
            vm_pause_ack: vmPauseAck,
            vm_release_ack: vmReleaseAck,
            vm_stop_pending: stopPending,
          };
        }
        clearCachedObservation();
        setOperatorResumedRef(true);
        setVmStopPendingRef(false);
        setVmStopPending(false);
        setPausedRef(false);
        setPaused(false);
        setModeRef("ACT");
        setMode("ACT");
        setTutorPendingRef(false);
        setQueuedTutorRef(null);
        clearCompletionState(false);
        setActiveDirective(resolvedText);
        setActivePoint(reflexPoint);
        setActiveDragTo(reflexDragTo);
        setActivePath(reflexPath);
        setActiveUntil(reflexUntil);
        await Promise.all([
          harness.send(
            "root/motor",
            {
              gen,
              reason: "voice_reflex",
              root_objective: rootObjectiveRef(),
              directive: resolvedText,
              point: reflexPoint,
              drag_to: reflexDragTo,
              path: reflexPath,
              until: reflexUntil,
              clear_geometry: true,
            },
            { event: "motor_resume_commit", priority: "immediate" }
          ),
          harness.send(
            "root/slow_brain",
            { reason: "voice_reflex", gen, clear_cached: true },
            { event: "abort", priority: "immediate" }
          ),
        ]);
        return {
          ok: true,
          status: 200,
          kind,
          seq: recordedSeq,
          gen: ack.gen,
          mode: modeRef(),
          paused: pausedRef(),
          vm_resume_ack: true,
        };
      }

      // Audit #90A P0.3 & #91A P0: Defer voice reflex commit & controlGen prop sync until VM
      // /resume confirms (roll back cleanly on 503!).
      const nextFence = obsSeqRef() + 1;
      setObsSeqRef(nextFence);
      setFenceSeqRef(nextFence);
      const gen = controlGenRef() + 1;
      setControlGenRef(gen);
      registerPendingResumeCommit(gen, {
        kind: "reflex",
        gen,
        stopEpoch: preStopEpoch,
        resolvedText,
        isPivot: false,
        point: reflexPoint,
        dragTo: reflexDragTo,
        path: reflexPath,
        until: reflexUntil,
      });
      await harness.send(
        "root/motor",
        {
          reason: "voice_reflex",
          mode: "ACT",
          gen,
          root_objective: rootObjectiveRef(),
          directive: resolvedText,
          point: reflexPoint,
          drag_to: reflexDragTo,
          path: reflexPath,
          until: reflexUntil,
          clear_geometry: true,
        },
        { event: "motor_resume", priority: "immediate" }
      );
      return { ok: true, status: 200, kind, seq: recordedSeq, gen, mode: modeRef(), paused: pausedRef() };
    }

    if (kind === "goal") {
      if (nextAckId) {
        // Audit #89A/#90A/#91A P0.3: On /intent with a new goal, NEVER commit the new objective,
        // mode="ACT", or paused=false until VM /resume confirms success, then commit Motor!
        const nextFence = obsSeqRef() + 1;
        setObsSeqRef(nextFence);
        setFenceSeqRef(nextFence);
        const gen = controlGenRef() + 1;
        setControlGenRef(gen);
        await harness.send(
          "root/motor",
          {
            reason: isPivot ? "goal_pivot" : "new_goal",
            mode: "ACT",
            gen,
            root_objective: resolvedText,
            directive: resolvedText,
            clear_geometry: true,
            ack_id: nextAckId,
          },
          { event: "motor_resume", priority: "immediate" }
        );
        const ack = await waitForResumeAck(nextAckId, gen);
        if (ack.superseded || controlGenRef() !== gen || stopEpochRef() !== preStopEpoch) {
          const alreadyAbortedByStop =
            ack.superseded === true &&
            ack.ok === false &&
            pausedRef() &&
            modeRef() !== "ACT" &&
            stopEpochRef() !== preStopEpoch;
          if (alreadyAbortedByStop) {
            if (ack.vm_stop_pending === true) {
              setVmStopPendingRef(true);
              setVmStopPending(true);
            }
            return {
              ok: false,
              status: 409,
              kind,
              seq: recordedSeq,
              gen: controlGenRef(),
              dropped: true,
              superseded: true,
              reason: "superseded_during_resume",
              mode: modeRef(),
              paused: pausedRef(),
              vm_resume_ack: false,
              vm_pause_ack: ack.vm_pause_ack,
              vm_release_ack: ack.vm_release_ack,
              vm_stop_pending: Boolean(ack.vm_stop_pending || vmStopPendingRef()),
            };
          }
          const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
          const comp = await cancelAndCompensateResume(safeMode, "resume_superseded_409");
          return {
            ok: false,
            status: 409,
            kind,
            seq: recordedSeq,
            gen: comp.gen,
            dropped: true,
            superseded: true,
            reason: "superseded_during_resume",
            mode: modeRef(),
            paused: pausedRef(),
            vm_resume_ack: false,
            vm_pause_ack: comp.vm_pause_ack,
            vm_release_ack: comp.vm_release_ack,
            vm_stop_pending: comp.vm_stop_pending,
          };
        }
        setObsSeq(nextFence);
        setFenceSeq(nextFence);
        setControlGen(gen);
        if (!ack.ok) {
          const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
          let finalGen = ack.gen;
          let vmPauseAck = ack.vm_pause_ack;
          let vmReleaseAck = ack.vm_release_ack;
          let stopPending =
            typeof ack.vm_stop_pending === "boolean"
              ? ack.vm_stop_pending
              : Boolean(vmStopPendingRef());
          if (ack.timed_out) {
            const comp = await cancelAndCompensateResume(safeMode, "resume_ack_timeout");
            finalGen = comp.gen;
            vmPauseAck = comp.vm_pause_ack;
            vmReleaseAck = comp.vm_release_ack;
            stopPending = comp.vm_stop_pending;
          } else {
            if (ack.gen > controlGenRef()) {
              adoptControlGenFloor(ack.gen, "resume_compensating_stop");
            }
            setPausedRef(true);
            setPaused(true);
            setModeRef(safeMode);
            setMode(safeMode);
            setVmStopPendingRef(stopPending);
            setVmStopPending(stopPending);
          }
          return {
            ok: false,
            status: 502,
            kind,
            seq: recordedSeq,
            gen: finalGen,
            reason: ack.timed_out ? "resume_ack_timeout" : ack.reason || "vm_resume_failed",
            mode: modeRef(),
            paused: pausedRef(),
            vm_resume_ack: false,
            vm_pause_ack: vmPauseAck,
            vm_release_ack: vmReleaseAck,
            vm_stop_pending: stopPending,
          };
        }
        // Audit #91A P1.7: Clear cached previous keyframe/observation on new goal and require a
        // fresh post-transition frame before submitting to Slow Brain!
        clearCachedObservation();
        setPendingGoalObsRef({
          trigger: isPivot ? "pivot" : "goal",
          gen,
          objective: resolvedText,
        });
        setOperatorResumedRef(true);
        setVmStopPendingRef(false);
        setVmStopPending(false);
        setRootObjectiveRef(resolvedText);
        setRootObjective(resolvedText);
        setActiveDirective(resolvedText);
        setActivePoint(null);
        setActiveDragTo(null);
        setActivePath(null);
        setActiveUntil("");
        setPausedRef(false);
        setPaused(false);
        setModeRef("ACT");
        setMode("ACT");
        setTutorPendingRef(false);
        setQueuedTutorRef(null);
        clearCompletionState(false);
        await Promise.all([
          harness.send(
            "root/motor",
            {
              gen,
              reason: isPivot ? "goal_pivot" : "new_goal",
              root_objective: resolvedText,
              directive: resolvedText,
              clear_geometry: true,
            },
            { event: "motor_resume_commit", priority: "immediate" }
          ),
          harness.send(
            "root/slow_brain",
            { reason: isPivot ? "goal_pivot" : "new_goal", gen, clear_cached: true },
            { event: "abort", priority: "immediate" }
          ),
        ]);
        return {
          ok: true,
          status: 200,
          kind,
          seq: recordedSeq,
          gen: ack.gen,
          mode: modeRef(),
          paused: pausedRef(),
          vm_resume_ack: true,
        };
      }

      // Audit #90A P0.3 & #91A P0: Defer voice goal commit & controlGen prop sync until VM
      // /resume confirms — NEVER persist a rejected voice goal (e.g. "type B") or push new gen
      // with old objective before /resume completes!
      const nextFence = obsSeqRef() + 1;
      setObsSeqRef(nextFence);
      setFenceSeqRef(nextFence);
      const gen = controlGenRef() + 1;
      setControlGenRef(gen);
      registerPendingResumeCommit(gen, {
        kind: "goal",
        gen,
        stopEpoch: preStopEpoch,
        resolvedText,
        isPivot,
        point: null,
        dragTo: null,
        path: null,
        until: "",
      });
      await harness.send(
        "root/motor",
        {
          reason: isPivot ? "goal_pivot" : "new_goal",
          mode: "ACT",
          gen,
          root_objective: resolvedText,
          directive: resolvedText,
          clear_geometry: true,
        },
        { event: "motor_resume", priority: "immediate" }
      );
      return { ok: true, status: 200, kind, seq: recordedSeq, gen, mode: modeRef(), paused: pausedRef() };
    }

    return { ok: false, status: 400, kind, reason: `unknown_kind:${kind}` };
  };

  useEvent(
    "voice_intent",
    async (intent: {
      kind?: string;
      mode?: string;
      forced_kind?: string;
      emergency?: boolean;
      text?: unknown;
      is_pivot?: boolean;
      seq?: unknown;
      source?: string;
      point?: unknown;
      drag_to?: unknown;
      path?: unknown;
      until?: unknown;
    }) => {
      // Audit #91A P1.4 + #94A P0-02: Strictly reject non-string `text` BEFORE routing!
      if (!intent || typeof intent !== "object") return;
      if (
        typeof intent.text !== "string" &&
        !(
          intent.text === undefined &&
          (intent.emergency === true || intent.forced_kind === "kill" || intent.forced_kind === "quiet")
        )
      ) {
        setDroppedIntents(xs => [
          ...xs,
          {
            kind: String(intent.kind || "invalid"),
            text: null,
            seq: intent.seq ?? null,
            last_intent_seq: lastIntentSeqRef(),
            reason: "invalid_text",
          },
        ]);
        setEventOrder(xs => [...xs, "intent_dropped:invalid_text"]);
        return;
      }
      await applyIntent(intent, { waitForAck: false });
    }
  );

  // Convenience entry point: operator or voice bridge posts raw text directly to Root or Voice.
  useEvent(
    "user_text",
    async (p: { text?: unknown; seq?: unknown; mode?: string; forced_kind?: string; emergency?: boolean; is_partial?: boolean }) => {
      if (!p || typeof p !== "object") return;
      if (
        typeof p.text !== "string" &&
        !(
          p.text === undefined &&
          (p.emergency === true || p.forced_kind === "kill" || p.forced_kind === "quiet")
        )
      ) {
        return;
      }
      await harness.send("root/voice", p, {
        event: p.is_partial === true ? "transcript_partial" : "transcript",
        priority: "immediate",
      });
    }
  );

  useEvent(
    "user_partial",
    async (p: { text?: unknown; seq?: unknown; utterance_id?: string }) => {
      if (!p || typeof p !== "object" || typeof p.text !== "string") return;
      await harness.send(
        "root/voice",
        { ...p, is_partial: true },
        { event: "transcript_partial", priority: "immediate" }
      );
    }
  );

  // Coalesced latest-frame tick mailbox (e.g. 5 Hz clock or burst of ticks with `coalesce: "frame_tick"`).
  useEvent(
    "frame_tick",
    async (p: { seq?: number; force_keyframe?: boolean; burn_work?: number }) => {
      pruneExpiredPendingResumeCommits("frame_tick");
      const seq = Number(p?.seq ?? ticksSeen + 1);
      // Optional deterministic CPU work hook used in smoke tests to verify backlog coalescing/preemption.
      if (p && typeof p.burn_work === "number" && p.burn_work > 0) {
        let acc = 0;
        for (let i = 0; i < p.burn_work; i++) acc += i;
        if (acc < 0) setStallTicks(0);
      }
      setTicksSeen(n => n + 1);
      setTickSeqs(xs => [...xs.slice(-63), seq]);
      setEventOrder(xs => [...xs, `tick:${seq}`]);

      if (pausedRef() || modeRef() !== "ACT") {
        // Audit #90A P0.2: Even while locally paused, allow pending VM stop retries on ticks!
        if (vmStopPendingRef()) {
          await harness.send(
            "root/motor",
            { tick_seq: seq, retry_stop_only: true },
            { event: "motor_tick", coalesce: "motor_tick" }
          );
        }
        return;
      }
      await harness.send(
        "root/motor",
        { tick_seq: seq, force_keyframe: Boolean(p?.force_keyframe) },
        { event: "motor_tick", coalesce: "motor_tick" }
      );
    }
  );

  // Explicit context reset: advance generation fence, compensate any pending async resume
  // transitions BEFORE clearing their owners (Audit #94A P0), clear ALL cached observation state
  // in Root, and clear stale observation & conversation context in Slow Brain (Audit #92A P1.6)!
  useEvent("reset_context", async (p?: { reason?: string }) => {
    const reason = p?.reason || "reset_context";
    const hadPendingResumes = Object.keys(pendingResumeCommitsRef()).length > 0;
    clearCompletionState(true);
    if (hadPendingResumes) {
      setStopEpochRef(n => n + 1);
    }
    const { gen } = advanceControlFence();
    setLastFrameBytes(0);
    setCursorNormRef(null);
    setCursorNorm(null);
    setTutorPendingRef(false);
    setQueuedTutorRef(null);
    if (hadPendingResumes) {
      setPausedRef(true);
      setPaused(true);
      setModeRef("QUIET_HOLD");
      setMode("QUIET_HOLD");
      setVmStopPendingRef(true);
      setVmStopPending(true);
      setEventOrder(xs => [...xs, `reset_context_compensate_pending_resume:gen=${gen}:${reason}`]);
      // Compensate pending physical transitions BEFORE deleting the pending owners!
      await harness.send(
        "root/motor",
        { reason: `reset_context:${reason}`, mode: "QUIET_HOLD", paused: true, gen },
        { event: "abort", priority: "immediate" }
      );
      setPendingResumeCommitsRef({});
    }
    setEventOrder(xs => [...xs, `reset_context:gen=${gen}:${reason}`]);
    await harness.send(
      "root/slow_brain",
      { reason, gen, reset_context: true, clear_cached: true },
      { event: "reset_context", priority: "immediate" }
    );
  });

  // Explicit observation push (e.g. keyframe/stall trigger from external driver or test harness).
  // Audit #91A P1.7 + #92A P1.6 + #93A P1: Require genuine VM capture provenance AND exact
  // `frame_gen === control_gen` equality! NEVER accept caller-forged `frame_data_url` without
  // verified capture provenance and NEVER accept future/stale `frame_gen !== control_gen`!
  useEvent("observe_now", async (p: { frame_data_url?: string | null; frame_gen?: unknown; trigger?: string }) => {
    if (!vmFloorSyncedRef()) {
      await ensureVmFloorSynced();
    }
    const gen = controlGenRef();
    let frameUrl: string | null = null;
    let frameGen = -1;
    let frameProvenance: "vm_motor" | "vm_coordinator" | null = null;
    if (p?.frame_data_url !== undefined) {
      // Caller-supplied frames lack verified VM capture provenance -> fail closed!
      frameUrl = typeof p.frame_data_url === "string" && p.frame_data_url.trim() ? p.frame_data_url : null;
      frameGen =
        typeof p.frame_gen === "number" && Number.isSafeInteger(p.frame_gen) && p.frame_gen >= 0
          ? p.frame_gen
          : -1;
      frameProvenance = null;
    } else {
      const b64 = latestFrameB64Ref();
      const cachedProv = latestFrameProvenanceRef();
      if (b64 && latestFrameGenRef() === gen && cachedProv !== null) {
        frameUrl = `data:image/jpeg;base64,${b64}`;
        frameGen = latestFrameGenRef();
        frameProvenance = cachedProv;
      } else if (harness.machines.includes("vm")) {
        const fetched = await fetchFreshVmFrame(gen);
        frameUrl = fetched ? fetched.url : null;
        frameGen = fetched ? fetched.gen : -1;
        frameProvenance = fetched ? fetched.provenance : null;
      }
    }
    pushSlowBrainObservation(
      frameUrl,
      p?.trigger || "explicit",
      undefined,
      undefined,
      false,
      undefined,
      frameGen,
      frameProvenance
    );
  });

  // Clean shutdown event for tests & graceful controller teardown.
  useEvent("shutdown", () => {
    harness.stop(snapshot());
  });

  // Optional HTTP serve surface when launched via `affordance serve`.
  if (harness.machines.includes("client")) {
    useRequests(async (req, res) => {
      if (req.method === "GET" && req.path === "/status") {
        pruneExpiredPendingResumeCommits("status_poll");
        return await res.json(snapshot());
      }
      if (req.method === "GET" && req.path === "/frame.jpg") {
        const b64 = latestFrameB64Ref();
        if (!b64) {
          return await res.json({ error: "no frame captured yet" }, 503);
        }
        return await res.bytes(b64, 200, { "content-type": "image/jpeg" });
      }
      if (req.method === "POST" && req.path === "/intent") {
        let body: Record<string, unknown>;
        try {
          body = JSON.parse(req.body || "{}");
        } catch (_e) {
          return await res.json({ ok: false, error: "invalid_json" }, 400);
        }
        if (!body || typeof body !== "object" || Array.isArray(body)) {
          return await res.json({ ok: false, error: "invalid_json" }, 400);
        }
        const reqMode = typeof body.mode === "string" ? body.mode : undefined;
        const rawForcedKind = typeof body.forced_kind === "string" ? body.forced_kind : undefined;
        const isExplicitEmergency = body.emergency === true;
        // Audit #91A P1.4 + #94A P0-02: Strictly reject non-string `text` (`null`, arrays `["stop"]`,
        // objects, numbers) BEFORE routing (HTTP 400 invalid_text)! Allow omitted `text` only for
        // explicit emergency/kill/quiet interrupts.
        if (
          typeof body.text !== "string" &&
          !(
            body.text === undefined &&
            (isExplicitEmergency || rawForcedKind === "kill" || rawForcedKind === "quiet")
          )
        ) {
          return await res.json({ ok: false, error: "invalid_text", reason: "invalid_text" }, 400);
        }
        const text = typeof body.text === "string" ? body.text : "";
        let effectiveForcedKind = rawForcedKind;
        if (isExplicitEmergency) {
          if (rawForcedKind === "kill" || rawForcedKind === "quiet") {
            effectiveForcedKind = rawForcedKind;
          } else {
            effectiveForcedKind = classifyStopOrProhibition(text) === "quiet" ? "quiet" : "kill";
          }
        }
        const resolved = resolveIntentWithMode(text, reqMode, effectiveForcedKind, isExplicitEmergency);
        if (!resolved) {
          return await res.json({ ok: false, error: "empty_intent" }, 400);
        }
        const result = await applyIntent(
          {
            kind: resolved.kind,
            mode: reqMode,
            forced_kind: effectiveForcedKind,
            emergency: isExplicitEmergency,
            text: resolved.text,
            is_pivot: resolved.is_pivot,
            seq: body.seq,
            source: "http_intent",
            point: body.point,
            drag_to: body.drag_to,
            path: body.path,
            until: body.until,
          },
          { waitForAck: true }
        );
        return await res.json(result, result.status);
      }
      if (req.method === "POST" && req.path === "/audio") {
        let body: Record<string, unknown>;
        try {
          body = JSON.parse(req.body || "{}");
        } catch (_e) {
          return await res.json({ ok: false, error: "invalid_json" }, 400);
        }
        if (!harness.machines.includes("voice_io")) {
          return await res.json({ ok: false, error: "voice_io_machine_not_bound" }, 503);
        }
        const wavB64 = typeof body.wav_base64 === "string" ? body.wav_base64 : (typeof body.audio_base64 === "string" ? body.audio_base64 : "");
        if (!wavB64) {
          return await res.json({ ok: false, error: "missing_wav_base64" }, 400);
        }
        const t0 = Date.now();
        try {
          const out = await harness.machine.get("voice_io").call({
            op: "push_audio_chunk",
            wav_base64: wavB64,
            seq: body.seq,
            is_partial: body.is_partial === true,
            source: typeof body.source === "string" ? body.source : "mic_audio_asr",
          });
          return await res.json({ ok: true, wall_ms: Date.now() - t0, asr: out }, 200);
        } catch (err) {
          return await res.json({ ok: false, error: String(err), wall_ms: Date.now() - t0 }, 500);
        }
      }
      return await res.json({ error: "not found" }, 404);
    });
  }

  const hasVoiceIo = harness.machines.includes("voice_io");
  const hasSash = harness.machines.includes("sash");

  return (
    <box>
      <text>{`openskydive mode=${mode} paused=${paused} obs=${obsSeq} fence=${fenceSeq} gen=${controlGen} lease=${leaseActive} steps=${motorSteps}`}</text>

      <Mount key="voice" machines={hasVoiceIo ? ["voice_io"] : []}>
        <VoiceLane rootId="root" />
      </Mount>

      <Mount key="slow_brain" model={planner_model} machines={[]}>
        <SlowBrain
          maxSlowTurns={max_slow_turns}
          plannerMaxTokens={planner_max_tokens}
          escalateThink={escalate_think}
          escalateMaxTokens={escalate_max_tokens}
          escalateTimeoutMs={escalate_timeout_ms}
          escalateStallThreshold={escalate_stall_threshold}
          onStatus={(st: Record<string, unknown>) => {
            if (st?.reset_context === true) {
              clearPlannerInFlight();
            } else if (
              (st?.busy === false || st?.stale_or_missing_obs === true) &&
              typeof st.obs_seq === "number"
            ) {
              clearPlannerInFlight(st.obs_seq);
            }
            if (st && st.invalid_handoff) {
              setRejectedHandoffs(xs => [...xs, st]);
              setEventOrder(xs => [...xs, `handoff_rejected:${String(st.error || "invalid")}`]);
            }
            if (
              st &&
              (typeof st.planner_escalations === "number" ||
                typeof st.planner_tactic_switches === "number" ||
                typeof st.latency_ms === "number")
            ) {
              setSlowBrainStats(prev => ({
                planner_escalations:
                  typeof st.planner_escalations === "number"
                    ? st.planner_escalations
                    : prev.planner_escalations,
                planner_escalation_fallbacks:
                  typeof st.planner_escalation_fallbacks === "number"
                    ? st.planner_escalation_fallbacks
                    : prev.planner_escalation_fallbacks,
                planner_tactic_switches:
                  typeof st.planner_tactic_switches === "number"
                    ? st.planner_tactic_switches
                    : prev.planner_tactic_switches,
                last_latency_ms:
                  typeof st.latency_ms === "number" ? st.latency_ms : prev.last_latency_ms,
              }));
            }
          }}
          onDirective={(d: Record<string, unknown>) => {
            const dSeq = Number(d.obs_seq ?? 0);
            const dGen = Number(d.control_gen ?? -1);
            const dObsGen = Number(d.obs_gen ?? d.control_gen ?? -1);
            const dActionEpoch =
              typeof d.action_epoch === "number" && Number.isSafeInteger(d.action_epoch)
                ? d.action_epoch
                : -1;
            const dObsToken = typeof d.obs_token === "string" ? d.obs_token : "";
            const curGen = controlGenRef();
            const curActionEpoch = actionEpochRef();
            const issued = issuedObsBySeqRef()[dSeq];
            const isTutorReply =
              tutorPendingRef() &&
              d.trigger === "tutor" &&
              dGen === curGen &&
              dSeq >= fenceSeqRef();
            if (!isTutorReply) clearPlannerInFlight(dSeq);

            // ATOMIC MOTOR-LEASE, `obs_seq`, AND `control_gen` STALE-DIRECTIVE FENCE:
            // Any directive computed before a fence (`dSeq < fenceSeq`), from a stale control
            // generation (`dGen !== curGen` or `dObsGen !== curGen`), or arriving mid-stroke
            // (`leaseActive === true`) is dropped and recorded!
            if (leaseRef() || dSeq < fenceSeqRef() || dGen !== curGen || dObsGen !== curGen) {
              setFencedDirectives(xs => [
                ...xs,
                {
                  obs_seq: dSeq,
                  fence_seq: fenceSeqRef(),
                  control_gen: dGen,
                  obs_gen: dObsGen,
                  current_gen: curGen,
                  lease_active: leaseRef(),
                  directive: d.directive,
                  mode: d.mode,
                  reason: leaseRef()
                    ? "lease_active"
                    : dGen !== curGen || dObsGen !== curGen
                      ? "stale_control_gen"
                      : "stale_obs_seq",
                },
              ]);
              setEventOrder(xs => [...xs, `fenced:${dSeq}<${fenceSeqRef()}:gen=${dGen}!=${curGen}`]);
              return;
            }
            if (pausedRef() && !isTutorReply) {
              setFencedDirectives(xs => [
                ...xs,
                {
                  obs_seq: dSeq,
                  fence_seq: fenceSeqRef(),
                  control_gen: dGen,
                  current_gen: curGen,
                  lease_active: false,
                  paused: true,
                  directive: d.directive,
                  mode: d.mode,
                  reason: "paused",
                },
              ]);
              setEventOrder(xs => [...xs, `fenced:paused:${dSeq}`]);
              return;
            }

            // Audit #94A P0: Bind directives to a single-use, issued observation (`obs_gen` +
            // `obs_token`, rejecting unissued/forged, duplicate/replayed handoffs, and delayed
            // obs 1 after obs 2 arrived)!
            if (
              !issued ||
              issued.consumed ||
              issued.obs_gen !== curGen ||
              (dObsToken && dObsToken !== issued.obs_token) ||
              (!isTutorReply && dSeq < latestNonTutorObsSeqRef())
            ) {
              const obsFenceReason = !issued
                ? "unissued_obs"
                : issued.consumed
                  ? "duplicate_or_replayed_handoff"
                  : issued.obs_gen !== curGen
                    ? "stale_control_gen"
                    : dObsToken && dObsToken !== issued.obs_token
                      ? "invalid_obs_token"
                      : "superseded_by_newer_obs";
              setFencedDirectives(xs => [
                ...xs,
                {
                  obs_seq: dSeq,
                  fence_seq: fenceSeqRef(),
                  latest_obs_seq: latestNonTutorObsSeqRef(),
                  control_gen: dGen,
                  obs_gen: dObsGen,
                  current_gen: curGen,
                  directive: d.directive,
                  mode: d.mode,
                  reason: obsFenceReason,
                },
              ]);
              setEventOrder(xs => [...xs, `fenced:${obsFenceReason}:${dSeq}`]);
              return;
            }

            // Audit #88A P2 defense-in-depth: validate handoff geometry ([0,1], path len >= 2)
            // and non-empty ACT directive before applying!
            const validated = validateHandoffPayload(d);
            if (!validated.ok) {
              const rec = {
                obs_seq: dSeq,
                control_gen: dGen,
                error: validated.error,
                raw: d,
              };
              setRejectedHandoffs(xs => [...xs, rec]);
              setFencedDirectives(xs => [
                ...xs,
                {
                  obs_seq: dSeq,
                  fence_seq: fenceSeqRef(),
                  control_gen: dGen,
                  current_gen: curGen,
                  directive: d.directive,
                  mode: d.mode,
                  reason: `invalid_handoff:${validated.error}`,
                },
              ]);
              setEventOrder(xs => [...xs, `handoff_rejected:${validated.error}`]);
              return;
            }

            // Audit #94A P0: Bind EVERY `DONE_QUIET` directive to an exact single-use issued
            // `obs_gen` + `action_epoch`! If ANY motor step or control transition advanced
            // `action_epoch` after the observation was captured, REJECT `DONE_QUIET` as stale!
            if (
              !isTutorReply &&
              (validated.mode === "DONE_QUIET" || validated.complete) &&
              (dActionEpoch !== issued.action_epoch || dActionEpoch !== curActionEpoch)
            ) {
              setFencedDirectives(xs => [
                ...xs,
                {
                  obs_seq: dSeq,
                  fence_seq: fenceSeqRef(),
                  control_gen: dGen,
                  obs_gen: dObsGen,
                  action_epoch: dActionEpoch,
                  issued_action_epoch: issued.action_epoch,
                  current_action_epoch: curActionEpoch,
                  current_gen: curGen,
                  directive: d.directive,
                  mode: d.mode,
                  reason: "stale_action_epoch",
                },
              ]);
              setEventOrder(xs => [
                ...xs,
                `fenced:stale_action_epoch:${dSeq}:ep=${dActionEpoch}!=${curActionEpoch}`,
              ]);
              // Liveness. The verdict above stays rejected: the motor acted after the
              // planner looked, so "done" was judged on an old screen. But a motor that
              // acts every tick would make every "done" late and never stop. Hand the
              // planner's own directive (it says to hold still) to the motor without
              // changing mode. Idle steps do not advance the action epoch, so once the
              // motor settles the planner's next look can confirm completion properly.
              if (validated.directive && modeRef() === "ACT" && !pausedRef()) {
                setActiveDirective(validated.directive);
                setActivePoint(null);
                setActiveDragTo(null);
                setActivePath(null);
                setActiveUntil("");
                setEventOrder(xs => [...xs, `settle_requested:${dSeq}`]);
                harness.send(
                  "root/motor",
                  {
                    obs_seq: dSeq,
                    gen: curGen,
                    root_objective: rootObjectiveRef(),
                    directive: validated.directive,
                    point: null,
                    drag_to: null,
                    path: null,
                    until: "",
                    complete: false,
                    mode: "ACT",
                    paused: false,
                  },
                  { event: "motor_directive" }
                );
              }
              return;
            }

            // Consume single-use observation token BEFORE committing any state update!
            setIssuedObsBySeqRef(prev =>
              prev[dSeq] ? { ...prev, [dSeq]: { ...prev[dSeq], consumed: true } } : prev
            );

            const isComplete = validated.complete;
            const nextMode: "ACT" | "QUIET_HOLD" | "DONE_QUIET" = isTutorReply
              ? "QUIET_HOLD"
              : validated.mode;
            const nextDir = validated.directive;
            const nextPt = validated.point;
            const nextDragTo = validated.drag_to;
            const nextPath = validated.path;
            const nextUntil = validated.until;

            const appliedRec = {
              obs_seq: dSeq,
              control_gen: dGen,
              mode: nextMode,
              directive: nextDir,
              point: nextPt,
              drag_to: nextDragTo,
              path: nextPath,
              until: nextUntil,
              complete: isComplete && !isTutorReply,
              tutor: isTutorReply,
            };

            if (isTutorReply) {
              // P1 #18: Tutor highlight is strictly isolated from active motor state
              // (activeDirective/activePoint/activeDragTo/activePath/activeUntil) so a tutor
              // reply (e.g. "Click Delete" + point) is NEVER executed or promoted on resume!
              setTutorPendingRef(false);
              setQueuedTutorRef(null);
              setTutorHighlights(xs => [...xs, appliedRec]);
              setEventOrder(xs => [...xs, `applied_tutor:${dSeq}:QUIET_HOLD`]);
              return;
            }

            if (nextDir) setActiveDirective(nextDir);
            setActivePoint(nextPt);
            setActiveDragTo(nextDragTo);
            setActivePath(nextPath);
            setActiveUntil(nextUntil);

            if (nextMode === "ACT") {
              setAppliedDirectives(xs => [...xs, appliedRec]);
              setModeRef("ACT");
              setMode("ACT");
              setStallTicksRef(0);
              setStallTicks(0);
              clearCompletionState(false);
              setEventOrder(xs => [...xs, `applied:${dSeq}:ACT`]);
              harness.send(
                "root/motor",
                {
                  obs_seq: dSeq,
                  gen: curGen,
                  root_objective: rootObjectiveRef(),
                  directive: nextDir,
                  point: nextPt,
                  drag_to: nextDragTo,
                  path: nextPath,
                  until: nextUntil,
                  complete: false,
                  mode: "ACT",
                  paused: false,
                },
                { event: "motor_directive" }
              );
            } else if (nextMode === "DONE_QUIET" || isComplete) {
              // Audit #93A P0-14: NEVER publish completion (`mode="DONE_QUIET"`, `complete=true`)
              // BEFORE matching VM `/pause` + `/release_held` acknowledgment succeeds, and NEVER
              // retain completion during a pending failed stop! Hold safely in `QUIET_HOLD` with
              // `complete=false` and `vm_stop_pending=true` until VM confirms both pause & release!
              const { gen } = advanceControlFence();
              setPausedRef(true);
              setPaused(true);
              setModeRef("QUIET_HOLD");
              setMode("QUIET_HOLD");
              setTaskCompleteRef(false);
              setTaskComplete(false);
              setVmStopPendingRef(true);
              setVmStopPending(true);
              setPendingCompletionRef({
                gen,
                stopEpoch: stopEpochRef(),
                obs_seq: dSeq,
                appliedRec,
              });
              setEventOrder(xs => [...xs, `completion_pending:${dSeq}:gen=${gen}`]);
              harness.send(
                "root/motor",
                { reason: "slow_brain_DONE_QUIET", mode: "QUIET_HOLD", paused: true, gen },
                { event: "abort", priority: "immediate" }
              );
              harness.send(
                "root/slow_brain",
                { reason: "slow_brain_DONE_QUIET", gen },
                { event: "abort", priority: "immediate" }
              );
            } else {
              // QUIET_HOLD (non-complete): suspend motor & Slow Brain!
              setAppliedDirectives(xs => [...xs, appliedRec]);
              const { gen } = advanceControlFence();
              setPausedRef(true);
              setPaused(true);
              setModeRef("QUIET_HOLD");
              setMode("QUIET_HOLD");
              clearCompletionState(false);
              setEventOrder(xs => [...xs, `applied:${dSeq}:QUIET_HOLD`]);
              harness.send(
                "root/motor",
                { reason: "slow_brain_QUIET_HOLD", mode: "QUIET_HOLD", paused: true, gen },
                { event: "abort", priority: "immediate" }
              );
              harness.send(
                "root/slow_brain",
                { reason: "slow_brain_QUIET_HOLD", gen },
                { event: "abort", priority: "immediate" }
              );
            }
          }}
        />
      </Mount>

      <Mount key="motor" model="lumine2" machines={hasSash ? ["vm", "sash"] : ["vm"]}>
        <FastMotor
          rootObjective={rootObjective}
          activeDirective={activeDirective}
          activePoint={activePoint}
          activeDragTo={activeDragTo}
          activePath={activePath}
          activeUntil={activeUntil}
          coachingNotes={coachingNotes}
          cursorNorm={cursorNorm}
          motorBackend={motor_backend}
          mode={mode}
          paused={paused}
          controlGen={controlGen}
          keyframeEvery={keyframe_every}
          autoTickMs={auto_tick_ms}
          maxMotorTurns={max_motor_turns}
          resumeAckDelayMs={resume_ack_delay_ms}
          onFrame={(info: Record<string, unknown>) => {
            const bytes = Number(info.frame_bytes || 0);
            if (bytes > 0) setLastFrameBytes(bytes);
            const url = typeof info.frame_data_url === "string" ? info.frame_data_url : null;
            const frameGen = typeof info.control_gen === "number" ? info.control_gen : -1;
            const frameProv = info.frame_provenance === "vm_motor" ? "vm_motor" : null;
            if (url && VALID_IMAGE_DATA_URL_RE.test(url.trim()) && frameGen === controlGenRef() && frameProv !== null) {
              const comma = url.indexOf(",");
              const b64 = comma >= 0 ? url.slice(comma + 1) : url;
              setLatestFrameB64Ref(b64);
              setLatestFrameB64(b64);
              setLatestFrameGenRef(frameGen);
              setLatestFrameProvenanceRef(frameProv);
              const pendingGoal = pendingGoalObsRef();
              if (pendingGoal && pendingGoal.gen === frameGen && !pausedRef() && modeRef() === "ACT") {
                setPendingGoalObsRef(null);
                pushSlowBrainObservation(
                  url,
                  pendingGoal.trigger,
                  pendingGoal.objective,
                  coachingNotesRef(),
                  false,
                  undefined,
                  frameGen,
                  frameProv
                );
              } else if (info.keyframe && !pausedRef() && modeRef() === "ACT") {
                pushPeriodicObservation(url, "keyframe", frameGen, frameProv);
              }
            }
          }}
          onStepDone={(info: Record<string, unknown>) => {
            setMotorSteps(n => n + 1);
            setMotorStepCountRef(n => n + 1);
            // The action epoch binds a planner verdict to the screen it was judged on.
            // An idle step changes nothing on screen, so it must not make a pending
            // "done" stale; only steps that moved, scrolled or pressed something do.
            if (info.had_input !== false) bumpActionEpoch();
            if (
              Array.isArray(info.cursor_norm) &&
              info.cursor_norm.length === 2 &&
              typeof info.cursor_norm[0] === "number" &&
              typeof info.cursor_norm[1] === "number" &&
              Number.isFinite(info.cursor_norm[0]) &&
              Number.isFinite(info.cursor_norm[1]) &&
              info.cursor_norm[0] >= 0 &&
              info.cursor_norm[0] <= 1 &&
              info.cursor_norm[1] >= 0 &&
              info.cursor_norm[1] <= 1
            ) {
              const cn: [number, number] = [info.cursor_norm[0], info.cursor_norm[1]];
              setCursorNormRef(cn);
              setCursorNorm(cn);
            }
            const nextStall = info.moved ? 0 : stallTicksRef() + 1;
            setStallTicksRef(nextStall);
            setStallTicks(nextStall);
            const b64 = latestFrameB64Ref();
            const fGen = latestFrameGenRef();
            const fProv = latestFrameProvenanceRef();
            if (
              nextStall >= stall_threshold &&
              b64 &&
              fGen === controlGenRef() &&
              fProv !== null &&
              !pausedRef() &&
              modeRef() === "ACT"
            ) {
              pushPeriodicObservation(`data:image/jpeg;base64,${b64}`, "stall", fGen, fProv);
            }
          }}
          onLeaseAcquire={(info: Record<string, unknown>) => {
            setLeaseRef(true);
            setLeaseActive(true);
            bumpActionEpoch();
            setEventOrder(xs => [...xs, `lease_acquire:${String(info.reason || "motor")}`]);
          }}
          onLeaseRelease={(info: Record<string, unknown>) => {
            let gen = controlGenRef();
            if (info.no_steps_committed === true || info.goal_transition_cleanup === true) {
              // Audit #89A P2 / #92A P1 #4: Clear lease without bumping control_gen on
              // rejected LB action (0 steps committed) or in-flight goal-transition cleanup!
              setLeaseRef(false);
              setLeaseActive(false);
              setEventOrder(xs => [
                ...xs,
                info.goal_transition_cleanup === true
                  ? `lease_goal_cleanup:${String(info.reason || "goal_clear_held")}`
                  : `lease_rollback:${String(info.reason || "rejected")}`,
              ]);
            } else {
              // Bump obs_seq, fence_seq, and control_gen atomically on confirmed lease release!
              const bumped = advanceControlFence();
              gen = bumped.gen;
              setLeaseRef(false);
              setLeaseActive(false);
              setEventOrder(xs => [
                ...xs,
                `lease_release:fence=${bumped.fence}:gen=${bumped.gen}:${String(info.reason || "motor")}`,
              ]);
            }
            // P1 #18 & Audit #91A P1.7: Automatically replay any tutor request queued while the motor lease
            // was active, fetching a fresh post-lease frame from VM!
            const queuedTutor = queuedTutorRef();
            if (queuedTutor && tutorPendingRef() && pausedRef() && modeRef() === "QUIET_HOLD") {
              setQueuedTutorRef(null);
              const targetGen = gen;
              const targetStopEpoch = stopEpochRef();
              const tutorText = queuedTutor.text;
              setEventOrder(xs => [...xs, `tutor_replayed_after_lease:gen=${targetGen}`]);
              (async () => {
                const fresh = await fetchFreshVmFrame(targetGen, targetStopEpoch);
                if (
                  fresh &&
                  tutorPendingRef() &&
                  pausedRef() &&
                  modeRef() === "QUIET_HOLD" &&
                  stopEpochRef() === targetStopEpoch
                ) {
                  pushSlowBrainObservation(
                    fresh.url,
                    "tutor",
                    rootObjectiveRef(),
                    coachingNotesRef(),
                    true,
                    tutorText,
                    fresh.gen,
                    fresh.provenance
                  );
                }
              })();
            }
          }}
          onAborted={(info: Record<string, unknown>) => {
            setMotorAborts(xs => [...xs, info]);
            setEventOrder(xs => [...xs, `motor_aborted:${String(info.reason || "abort")}`]);
          }}
          onActError={(info: Record<string, unknown>) => {
            setMotorActErrors(xs => [...xs, info]);
            setEventOrder(xs => [...xs, `motor_act_error:${String(info.reason || "act_failed")}`]);
            if (info && info.recovery_triggered === true) {
              clearCompletionState(true);
              setPausedRef(true);
              setPaused(true);
              setModeRef("QUIET_HOLD");
              setMode("QUIET_HOLD");
            }
          }}
          onRollover={(info: Record<string, unknown>) => {
            setMotorRollovers(xs => [...xs, info]);
            setEventOrder(xs => [...xs, `motor_rollover:${String(info.rollover || 0)}`]);
          }}
          onVmResumeAck={(info: Record<string, unknown>) => {
            setVmResumeAcks(xs => [...xs, info]);
            const ackGen = Number(info?.gen ?? -1);
            // Audit #94A P0: Look up pending owner BEFORE expiry/stale pruning so an expired or
            // reset-superseded async resume ack is ALWAYS compensated instead of silently dropped!
            const pendingMap = pendingResumeCommitsRef();
            const pending = pendingMap[ackGen];
            if (pending) {
              const nextMap = { ...pendingMap };
              delete nextMap[ackGen];
              setPendingResumeCommitsRef(nextMap);
            }
            pruneExpiredPendingResumeCommits("vm_resume_ack");
            if (
              info &&
              info.ok === true &&
              info.superseded !== true &&
              info.held_cleared !== false &&
              pending &&
              ackGen === controlGenRef() &&
              pending.stopEpoch === stopEpochRef()
            ) {
              clearCachedObservation();
              setOperatorResumedRef(true);
              setVmStopPendingRef(false);
              setVmStopPending(false);
              setObsSeq(obsSeqRef());
              setFenceSeq(fenceSeqRef());
              setControlGen(ackGen);
              setPausedRef(false);
              setPaused(false);
              setModeRef("ACT");
              setMode("ACT");
              setTutorPendingRef(false);
              setQueuedTutorRef(null);
              clearCompletionState(false);
              if (pending.kind === "resume") {
                harness.send(
                  "root/motor",
                  { gen: ackGen, reason: "voice_resume" },
                  { event: "motor_resume_commit", priority: "immediate" }
                );
              } else if (pending.kind === "reflex") {
                setActiveDirective(pending.resolvedText);
                setActivePoint(pending.point);
                setActiveDragTo(pending.dragTo);
                setActivePath(pending.path);
                setActiveUntil(pending.until);
                harness.send(
                  "root/motor",
                  {
                    gen: ackGen,
                    reason: "voice_reflex",
                    root_objective: rootObjectiveRef(),
                    directive: pending.resolvedText,
                    point: pending.point,
                    drag_to: pending.dragTo,
                    path: pending.path,
                    until: pending.until,
                    clear_geometry: true,
                  },
                  { event: "motor_resume_commit", priority: "immediate" }
                );
                harness.send(
                  "root/slow_brain",
                  { reason: "voice_reflex", gen: ackGen, clear_cached: true },
                  { event: "abort", priority: "immediate" }
                );
              } else if (pending.kind === "goal") {
                setRootObjectiveRef(pending.resolvedText);
                setRootObjective(pending.resolvedText);
                setActiveDirective(pending.resolvedText);
                setActivePoint(null);
                setActiveDragTo(null);
                setActivePath(null);
                setActiveUntil("");
                // Audit #91A P1.7: Clear cached pre-transition observation and wait for fresh
                // post-transition frame before submitting to Slow Brain!
                setPendingGoalObsRef({
                  trigger: pending.isPivot ? "pivot" : "goal",
                  gen: ackGen,
                  objective: pending.resolvedText,
                });
                harness.send(
                  "root/motor",
                  {
                    gen: ackGen,
                    reason: pending.isPivot ? "goal_pivot" : "new_goal",
                    root_objective: pending.resolvedText,
                    directive: pending.resolvedText,
                    clear_geometry: true,
                  },
                  { event: "motor_resume_commit", priority: "immediate" }
                );
                harness.send(
                  "root/slow_brain",
                  {
                    reason: pending.isPivot ? "goal_pivot" : "new_goal",
                    gen: ackGen,
                    clear_cached: true,
                  },
                  { event: "abort", priority: "immediate" }
                );
              }
            } else if (
              info &&
              info.ok === true &&
              info.superseded !== true &&
              !info.has_ack_id &&
              (pausedRef() || modeRef() !== "ACT") &&
              (!pending || ackGen !== controlGenRef() || pending.stopEpoch !== stopEpochRef())
            ) {
              // Audit #91A P0.3 + #94A P0: Async voice resume succeeded on VM, but Coordinator
              // rejected it (e.g. reset_context, TTL expiry, lease release, or STOP intervened —
              // even if `pending` was already cleared!) -> ALWAYS issue compensating pause!
              clearCompletionState(true);
              const safeMode = "QUIET_HOLD";
              setStopEpochRef(n => n + 1);
              setPendingResumeCommitsRef({});
              const { gen: cancelGen } = advanceControlFence();
              setPausedRef(true);
              setPaused(true);
              setModeRef(safeMode);
              setMode(safeMode);
              setVmStopPendingRef(true);
              setVmStopPending(true);
              setEventOrder(xs => [...xs, `voice_resume_rejected_compensating_pause:gen=${cancelGen}`]);
              harness.send(
                "root/motor",
                { reason: "voice_resume_superseded", mode: safeMode, paused: true, gen: cancelGen },
                { event: "abort", priority: "immediate" }
              );
            } else if (
              info &&
              info.ok === false &&
              info.stale_gen === true &&
              info.reason === "stale_gen_before_resume" &&
              info.superseded !== true &&
              pending &&
              (pending.retryCount ?? 0) < 3 &&
              ackGen === controlGenRef() &&
              pending.stopEpoch === stopEpochRef()
            ) {
              // Spot-Check #50 Action #3: Rapid STOP bursts can advance Motor's localTransitionGenRef
              // ahead of Root's controlGenRef before async onControlGenSync lands. Adopt the floor and
              // issue bounded retries (<=3) ONLY while this intent is still current and un-stopped!
              const syncFloor = Number(info.current_gen ?? ackGen);
              if (Number.isSafeInteger(syncFloor) && syncFloor > controlGenRef()) {
                adoptControlGenFloor(syncFloor, "motor_resume_stale_gen");
              }
              const retryGen =
                Math.max(controlGenRef(), Number.isSafeInteger(syncFloor) ? syncFloor : ackGen) + 1;
              setControlGenRef(retryGen);
              registerPendingResumeCommit(retryGen, {
                kind: pending.kind,
                gen: retryGen,
                stopEpoch: pending.stopEpoch,
                resolvedText: pending.resolvedText,
                isPivot: pending.isPivot,
                point: pending.point,
                dragTo: pending.dragTo,
                path: pending.path,
                until: pending.until,
                retryCount: (pending.retryCount ?? 0) + 1,
              });
              setEventOrder(xs => [
                ...xs,
                `voice_resume_resync_retry:${pending.kind}:${ackGen}->${retryGen}`,
              ]);
              if (pending.kind === "resume") {
                harness.send(
                  "root/motor",
                  { reason: "voice_resume", mode: "ACT", gen: retryGen },
                  { event: "motor_resume", priority: "immediate" }
                );
              } else if (pending.kind === "reflex") {
                harness.send(
                  "root/motor",
                  {
                    reason: "voice_reflex",
                    mode: "ACT",
                    gen: retryGen,
                    root_objective: rootObjectiveRef(),
                    directive: pending.resolvedText,
                    point: pending.point,
                    drag_to: pending.dragTo,
                    path: pending.path,
                    until: pending.until,
                    clear_geometry: true,
                  },
                  { event: "motor_resume", priority: "immediate" }
                );
              } else if (pending.kind === "goal") {
                harness.send(
                  "root/motor",
                  {
                    reason: pending.isPivot ? "goal_pivot" : "new_goal",
                    mode: "ACT",
                    gen: retryGen,
                    root_objective: pending.resolvedText,
                    directive: pending.resolvedText,
                    clear_geometry: true,
                  },
                  { event: "motor_resume", priority: "immediate" }
                );
              }
            } else if (
              info &&
              info.ok === false &&
              info.superseded !== true &&
              pending &&
              !info.has_ack_id &&
              ackGen === controlGenRef()
            ) {
              const pendingStopNow = info.vm_stop_pending === true || vmStopPendingRef();
              if (pendingStopNow) {
                clearCompletionState(true);
              }
              const safeMode = !pendingStopNow && modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
              const compGen = Number(info.comp_gen ?? ackGen);
              setObsSeq(obsSeqRef());
              setFenceSeq(fenceSeqRef());
              if (Number.isSafeInteger(compGen) && compGen > controlGenRef()) {
                adoptControlGenFloor(compGen, "voice_resume_compensating_stop");
              } else {
                setControlGen(ackGen);
              }
              setPausedRef(true);
              setPaused(true);
              setModeRef(safeMode);
              setMode(safeMode);
              if (info.vm_stop_pending === true) {
                setVmStopPendingRef(true);
                setVmStopPending(true);
              }
              setEventOrder(xs => [...xs, `voice_resume_rolled_back:${pending.kind}:gen=${ackGen}`]);
            }
          }}
          onVmStopPending={(info: Record<string, unknown>) => {
            const pending = Boolean(info && info.pending === true);
            const ackGen = Number(info?.gen ?? -1);
            setVmStopPendingRef(pending);
            setVmStopPending(pending);
            if (pending) {
              // Audit #93A P0-14: NEVER retain completion during a pending failed stop!
              setTaskCompleteRef(false);
              setTaskComplete(false);
              if (modeRef() === "DONE_QUIET") {
                setModeRef("QUIET_HOLD");
                setMode("QUIET_HOLD");
              }
              const pc = pendingCompletionRef();
              if (pc && pc.stopEpoch !== stopEpochRef()) {
                setPendingCompletionRef(null);
              }
            } else {
              // Audit #93A P0-14: Commit completion ONLY AFTER matching VM pause+release ack succeeds!
              const pc = pendingCompletionRef();
              if (pc) {
                const matchingConfirmedStop = Boolean(
                  info?.vm_pause_ack === true &&
                    info?.vm_release_ack === true &&
                    info?.tx_gen_matched !== false &&
                    pc.stopEpoch === stopEpochRef() &&
                    pausedRef() &&
                    modeRef() !== "ACT" &&
                    Number.isSafeInteger(ackGen) &&
                    ackGen >= pc.gen &&
                    ackGen >= controlGenRef()
                );
                if (matchingConfirmedStop) {
                  if (ackGen > controlGenRef()) {
                    adoptControlGenFloor(ackGen, "completion_stop_ack");
                  }
                  setPendingCompletionRef(null);
                  setModeRef("DONE_QUIET");
                  setMode("DONE_QUIET");
                  setTaskCompleteRef(true);
                  setTaskComplete(true);
                  setAppliedDirectives(xs => [...xs, pc.appliedRec]);
                  setEventOrder(xs => [...xs, `applied:${pc.obs_seq}:DONE_QUIET:gen=${ackGen}`]);
                } else if (
                  pc.stopEpoch !== stopEpochRef() ||
                  info?.cleared_by === "resume_commit" ||
                  info?.cleared_by === "active_mode"
                ) {
                  setPendingCompletionRef(null);
                }
              }
            }
            setEventOrder(xs => [
              ...xs,
              pending
                ? `vm_stop_pending:gen=${String(info?.gen ?? 0)}`
                : `vm_stop_confirmed:gen=${String(info?.gen ?? 0)}`,
            ]);
          }}
          onControlGenSync={(info: Record<string, unknown>) => {
            const vmMin = Number(info.min_control_gen ?? 0);
            if (Number.isSafeInteger(vmMin) && vmMin > 0) {
              adoptControlGenFloor(vmMin, "motor_sync");
            }
            if (info.synced === true) {
              setVmFloorSyncedRef(true);
            }
            if (info.initial_attach_paused === true && !operatorResumedRef()) {
              const safeMode = modeRef() === "DONE_QUIET" ? "DONE_QUIET" : "QUIET_HOLD";
              setPausedRef(true);
              setPaused(true);
              setModeRef(safeMode);
              setMode(safeMode);
              setEventOrder(xs => [...xs, `vm_attach_paused_motor:gen=${vmMin}`]);
            }
          }}
        />
      </Mount>
    </box>
  );
}
