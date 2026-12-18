import Foundation

// One run of the control loop: capture -> motor -> execute, with safety stops.
// Mirrors openskydive/runner.py. The loop only reports what happened, as a
// stream of `RunEvent`s; everything a surface shows is a fold of that stream
// (`RunSnapshot`), and the same stream is what gets written to trace.jsonl.

// MARK: - Boundaries

public struct CapturedFrame {
    public var jpeg: Data
    public var screen: (width: Int, height: Int)
    public var cursor: (x: Int, y: Int)

    public init(jpeg: Data, screen: (width: Int, height: Int), cursor: (x: Int, y: Int)) {
        self.jpeg = jpeg
        self.screen = screen
        self.cursor = cursor
    }
}

/// A desktop the loop can see and act on.
public protocol Desktop: AnyObject {
    var name: String { get }
    var input: InputDevice { get }
    /// The screen as the motor expects it: 1280x720 JPEG with a visible pointer.
    /// `jpegQuality` is on the usual 1-100 scale of the Python harness (libjpeg).
    func captureMotorFrame(jpegQuality: Int) async throws -> CapturedFrame
}

public struct DesktopError: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String) { description = message }
}

/// The motor, as the loop uses it.
public protocol MotorService: AnyObject {
    func health() async throws -> MotorHealth
    func reset() async throws
    func act(frameJPEG: Data, objective: String, hint: String?, actionOnly: Bool) async throws -> MotorReply
}

extension MotorClient: MotorService {}

// MARK: - Configuration

public struct RunConfig: Equatable {
    public var objective: String
    public var maxSeconds: Double = 120
    public var maxSteps: Int = 0                 // 0 = no step limit
    public var sliceSeconds: Double = 0.022      // 6 slices -> 132 ms of motion per chunk
    public var settleSeconds: Double = 0.045     // let the screen settle before the next frame
    public var actionOnly: Bool = false
    public var dryRun: Bool = false
    public var allowKeyboard: Bool = true
    public var humanStop: Bool = true            // stop when a person moves the pointer
    public var humanStopDistance: Double = 12
    public var idleStopSteps: Int = 25           // consecutive no-op chunks before stopping (0 = never)
    public var stopOnDone: Bool = true           // stop when the model's own thought says it is finished
    public var maxParseErrors: Int = 5
    public var countdownSeconds: Double = 3
    public var hint: String = ""
    public var jpegQuality: Int = 78

    public init(objective: String) { self.objective = objective }
}

// MARK: - Stopping

public enum StopReason: Equatable {
    case timeLimit
    case stepLimit
    case humanInput
    case modelDone
    case modelIdle
    case parseErrors
    case userStop
    case aborted
    case motorError(String)
    case desktopError(String)

    /// Stable identifier, as written to the trace.
    public var code: String {
        switch self {
        case .timeLimit: return "time_limit"
        case .stepLimit: return "step_limit"
        case .humanInput: return "human_input"
        case .modelDone: return "model_done"
        case .modelIdle: return "model_idle"
        case .parseErrors: return "parse_errors"
        case .userStop: return "user_stop"
        case .aborted: return "aborted"
        case .motorError(let m): return "motor_error: \(m)"
        case .desktopError(let m): return "desktop_error: \(m)"
        }
    }

    public var message: String {
        switch self {
        case .timeLimit: return "Reached the time limit."
        case .stepLimit: return "Reached the step limit."
        case .humanInput: return "You took over."
        case .modelDone: return "The model reported that it is finished."
        case .modelIdle: return "The model went idle."
        case .parseErrors: return "The motor returned too many unreadable replies."
        case .userStop: return "Stopped."
        case .aborted: return "Stopped mid-action."
        case .motorError(let m): return "Motor problem: \(m)"
        case .desktopError(let m): return "Desktop problem: \(m)"
        }
    }

    public var isFailure: Bool {
        switch self {
        case .parseErrors, .motorError, .desktopError: return true
        default: return false
        }
    }
}

/// The one place a stop is decided. The first request wins; later ones are
/// ignored. Anyone may ask (the person, the input monitor, a limit).
public final class StopSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var reason: StopReason?
    private var handlers: [() -> Void] = []

    public init() {}

    public var requested: StopReason? {
        lock.lock(); defer { lock.unlock() }
        return reason
    }

    /// Returns true if this call is the one that stopped the run.
    @discardableResult
    public func request(_ why: StopReason) -> Bool {
        lock.lock()
        guard reason == nil else { lock.unlock(); return false }
        reason = why
        let toRun = handlers
        handlers = []
        lock.unlock()
        for h in toRun { h() }
        return true
    }

    /// Run `handler` when the stop is requested (immediately if it already was).
    public func onRequest(_ handler: @escaping () -> Void) {
        lock.lock()
        if reason != nil { lock.unlock(); handler(); return }
        handlers.append(handler)
        lock.unlock()
    }
}

// MARK: - Events

public struct StepRecord: Equatable {
    public var step: Int
    public var t: Double
    public var latencyMs: Double
    public var captureMs: Double
    public var cursor: [Int]
    public var mode: String
    public var dx: Int
    public var dy: Int
    public var wheel: Int
    public var keys: [[String]]
    public var thought: String
    public var hint: String?
    public var raw: String
    public var summary: String
}

public enum RunEvent {
    case connecting(objective: String, dryRun: Bool)
    case start(objective: String, screen: [Int], desktop: String, dryRun: Bool, actionOnly: Bool)
    case countdown(remaining: Double)
    case control                                   // the loop now owns the pointer
    case frame(step: Int, jpeg: Data)              // what the motor is about to see; not journaled
    case step(StepRecord)
    case parseError(step: Int, t: Double, error: String, raw: String)
    case stop(reason: StopReason, steps: Int, seconds: Double, parseErrors: Int, latencyP50Ms: Double)
}

public struct RunResult: Equatable {
    public var reason: StopReason
    public var steps = 0
    public var seconds = 0.0
    public var parseErrors = 0
    public var latenciesMs: [Double] = []

    public var latencyP50Ms: Double {
        guard !latenciesMs.isEmpty else { return 0 }
        return latenciesMs.sorted()[latenciesMs.count / 2]
    }

    public var stepsPerSecond: Double { seconds > 0 ? Double(steps) / seconds : 0 }
}

// MARK: - What a surface shows

/// Everything a surface needs to draw a run, derived only from its events.
public struct RunSnapshot: Equatable {
    public enum Phase: Equatable {
        case idle
        case connecting
        case countdown(Double)
        case running
        case finished(StopReason)
    }

    public struct LogLine: Equatable, Identifiable {
        public enum Kind: Equatable { case thought, action, problem, status }
        public var id: Int
        public var kind: Kind
        public var text: String
    }

    public static let logLimit = 400

    public var phase: Phase = .idle
    public var objective = ""
    public var dryRun = false
    public var steps = 0
    public var parseErrors = 0
    public var seconds = 0.0
    public var lastThought = ""
    public var lastAction = ""
    public var lastLatencyMs = 0.0
    public var latencyP50Ms = 0.0
    public var log: [LogLine] = []
    private var nextLine = 0

    public init() {}

    public var isActive: Bool {
        switch phase {
        case .connecting, .countdown, .running: return true
        case .idle, .finished: return false
        }
    }

    public var stepsPerSecond: Double { seconds > 0 ? Double(steps) / seconds : 0 }

    private mutating func append(_ kind: LogLine.Kind, _ text: String) {
        log.append(LogLine(id: nextLine, kind: kind, text: text))
        nextLine += 1
        if log.count > Self.logLimit { log.removeFirst(log.count - Self.logLimit) }
    }

    public mutating func apply(_ event: RunEvent) {
        switch event {
        case .connecting(let objective, let dryRun):
            self = RunSnapshot()
            self.objective = objective
            self.dryRun = dryRun
            phase = .connecting
            append(.status, dryRun ? "Watch only: \(objective)" : "Goal: \(objective)")
        case .start:
            break
        case .countdown(let remaining):
            phase = .countdown(remaining)
        case .control:
            phase = .running
        case .frame:
            break
        case .step(let s):
            steps = s.step + 1
            seconds = s.t
            lastLatencyMs = s.latencyMs
            lastAction = s.summary
            if !s.thought.isEmpty {
                lastThought = s.thought
                append(.thought, s.thought)
            }
            if !(s.dx == 0 && s.dy == 0 && s.wheel == 0 && s.keys.allSatisfy { $0.isEmpty }) {
                append(.action, "\(ChunkMode(rawValue: s.mode)?.label ?? s.mode): \(s.summary)")
            }
        case .parseError(_, _, let error, _):
            parseErrors += 1
            append(.problem, "Unreadable reply: \(error)")
        case .stop(let reason, let steps, let seconds, let parseErrors, let p50):
            phase = .finished(reason)
            self.steps = steps
            self.seconds = seconds
            self.parseErrors = parseErrors
            latencyP50Ms = p50
            append(reason.isFailure ? .problem : .status, reason.message)
        }
    }
}

// MARK: - The loop

public final class SessionRunner {
    private let desktop: Desktop
    private let motor: MotorService
    private let config: RunConfig
    private let stop: StopSignal
    private let emit: (RunEvent) -> Void
    private let executor: ChunkExecutor
    private let executorQueue = DispatchQueue(label: "openskydive.executor", qos: .userInteractive)

    /// `emit` is called from the loop's task, in order.
    public init(desktop: Desktop, motor: MotorService, config: RunConfig, stop: StopSignal,
                emit: @escaping (RunEvent) -> Void) {
        self.desktop = desktop
        self.motor = motor
        self.config = config
        self.stop = stop
        self.emit = emit
        executor = ChunkExecutor(device: desktop.input, sliceSeconds: config.sliceSeconds,
                                 allowKeyboard: config.allowKeyboard, dryRun: config.dryRun)
    }

    /// Where the pointer should be after the loop's own last move.
    public var expectedCursor: (x: Int, y: Int)? { executor.expectedCursor }

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    private func sleep(_ seconds: Double) async {
        guard seconds > 0 else { return }
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
    }

    private func humanMoved() -> Bool {
        guard config.humanStop, !config.dryRun, let expected = executor.expectedCursor else { return false }
        let at = desktop.input.cursorPosition()
        let dx = Double(at.x - expected.x), dy = Double(at.y - expected.y)
        return (dx * dx + dy * dy).squareRoot() > config.humanStopDistance
    }

    public func run() async -> RunResult {
        var result = RunResult(reason: .aborted)
        var started = Self.now()
        let executor = self.executor
        stop.onRequest { executor.abort() }
        emit(.connecting(objective: config.objective, dryRun: config.dryRun))

        do {
            _ = try await motor.health()
            try await motor.reset()
            let screen = desktop.input.screenSize()
            let scaleX = Double(screen.width) / Double(MotorFrame.width)
            let scaleY = Double(screen.height) / Double(MotorFrame.height)
            emit(.start(objective: config.objective, screen: [screen.width, screen.height],
                        desktop: desktop.name, dryRun: config.dryRun, actionOnly: config.actionOnly))

            if config.countdownSeconds > 0 && !config.dryRun {
                var remaining = config.countdownSeconds
                while remaining > 0 && stop.requested == nil {
                    emit(.countdown(remaining: remaining))
                    let tick = min(1.0, remaining)
                    await sleep(tick)
                    remaining -= tick
                }
            }

            executor.resetExpectedCursor()
            started = Self.now()
            var idleRun = 0
            var parseRun = 0
            if stop.requested == nil { emit(.control) }

            loop: while true {
                let elapsed = Self.now() - started
                if let why = stop.requested { result.reason = why; break }
                if config.maxSeconds > 0 && elapsed >= config.maxSeconds { result.reason = .timeLimit; break }
                if config.maxSteps > 0 && result.steps >= config.maxSteps { result.reason = .stepLimit; break }
                if humanMoved() { result.reason = .humanInput; break }

                let captureStarted = Self.now()
                let frame = try await desktop.captureMotorFrame(jpegQuality: config.jpegQuality)
                let captureMs = (Self.now() - captureStarted) * 1000
                let step = result.steps
                emit(.frame(step: step, jpeg: frame.jpeg))
                let hint = config.hint.isEmpty ? nil : config.hint
                let reply = try await motor.act(frameJPEG: frame.jpeg, objective: config.objective,
                                                hint: hint, actionOnly: config.actionOnly)
                result.latenciesMs.append(reply.latencyMs)
                if let why = stop.requested { result.reason = why; break }

                let action: Action
                do {
                    action = try parseAction(reply.text)
                } catch {
                    result.parseErrors += 1
                    parseRun += 1
                    emit(.parseError(step: step, t: elapsed, error: "\(error)", raw: String(reply.text.prefix(400))))
                    if parseRun >= config.maxParseErrors { result.reason = .parseErrors; break loop }
                    continue
                }
                parseRun = 0

                // The pointer may have been grabbed while the motor was thinking.
                if humanMoved() { result.reason = .humanInput; break }

                let plan = planChunk(action, scaleX: scaleX, scaleY: scaleY, heldMouseAtStart: executor.mouseHeld)
                let completed: Bool = await withCheckedContinuation { cont in
                    executorQueue.async { cont.resume(returning: executor.execute(plan)) }
                }
                result.steps += 1
                emit(.step(StepRecord(
                    step: step, t: elapsed, latencyMs: reply.latencyMs, captureMs: captureMs,
                    cursor: [frame.cursor.x, frame.cursor.y], mode: plan.mode.rawValue,
                    dx: action.dx, dy: action.dy, wheel: action.wheel,
                    keys: action.keys.map { $0.sorted() }, thought: action.thought, hint: hint,
                    raw: String(reply.text.prefix(400)), summary: action.summary)))

                if !completed { result.reason = stop.requested ?? .aborted; break }
                if config.stopOnDone && action.isNoop && thoughtSignalsDone(action.thought) {
                    result.reason = .modelDone
                    break
                }
                idleRun = action.isNoop ? idleRun + 1 : 0
                if config.idleStopSteps > 0 && idleRun >= config.idleStopSteps { result.reason = .modelIdle; break }
                await sleep(config.settleSeconds)
            }
        } catch let error as DesktopError {
            result.reason = stop.requested ?? .desktopError(error.description)
        } catch let error as MotorError {
            result.reason = stop.requested ?? .motorError(error.description)
        } catch {
            result.reason = stop.requested ?? .motorError("\(error)")
        }

        // Whatever happened, nothing stays held.
        executor.abort()
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            executorQueue.async { executor.releaseAll(); cont.resume() }
        }
        result.seconds = Self.now() - started
        emit(.stop(reason: result.reason, steps: result.steps, seconds: result.seconds,
                   parseErrors: result.parseErrors, latencyP50Ms: result.latencyP50Ms))
        return result
    }
}

// MARK: - Trace

/// Writes a run's events as JSON lines, in the same shape as the Python
/// harness (`trace.jsonl`), so one tool can read runs from either.
public final class TraceWriter {
    private let handle: FileHandle
    public let url: URL

    public init(directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        url = directory.appendingPathComponent("trace.jsonl")
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        handle = try FileHandle(forWritingTo: url)
        handle.seekToEndOfFile()
    }

    deinit { try? handle.close() }

    private static func round(_ v: Double, _ places: Double) -> Double {
        let m = pow(10, places)
        return (v * m).rounded() / m
    }

    public static func record(for event: RunEvent) -> [String: Any]? {
        switch event {
        case .connecting, .countdown, .control, .frame:
            return nil
        case .start(let objective, let screen, let desktop, let dryRun, let actionOnly):
            return ["event": "start", "objective": objective, "screen": screen, "desktop": desktop,
                    "dry_run": dryRun, "action_only": actionOnly]
        case .step(let s):
            return ["event": "step", "step": s.step, "t": round(s.t, 3), "latency_ms": round(s.latencyMs, 1),
                    "capture_ms": round(s.captureMs, 1), "cursor": s.cursor, "mode": s.mode, "dx": s.dx, "dy": s.dy, "wheel": s.wheel,
                    "keys": s.keys, "thought": s.thought, "hint": s.hint ?? NSNull(), "raw": s.raw]
        case .parseError(let step, let t, let error, let raw):
            return ["event": "parse_error", "step": step, "t": round(t, 3), "error": error, "raw": raw]
        case .stop(let reason, let steps, let seconds, let parseErrors, let p50):
            return ["event": "stop", "reason": reason.code, "steps": steps, "seconds": round(seconds, 2),
                    "parse_errors": parseErrors, "latency_p50_ms": round(p50, 1)]
        }
    }

    public func write(_ event: RunEvent) {
        guard let record = Self.record(for: event),
              let data = try? JSONSerialization.data(withJSONObject: record, options: [.withoutEscapingSlashes]) else {
            return
        }
        handle.write(data)
        handle.write(Data("\n".utf8))
    }
}
