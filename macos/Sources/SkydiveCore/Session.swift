import Foundation

public struct CapturedFrame {
    public let jpeg: Data
    public let geometry: FrameGeometry
    public let cursor: (x: Int, y: Int)

    public init(jpeg: Data, geometry: FrameGeometry, cursor: (Int, Int)) {
        self.jpeg = jpeg
        self.geometry = geometry
        self.cursor = cursor
    }
}

public protocol Desktop: AnyObject {
    var name: String { get }
    var input: InputDevice { get }
    func capture(crop: PixelRect?) async throws -> CapturedFrame
}

public struct DesktopError: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String) { description = message }
}

public struct RunConfig: Equatable {
    public var objective: String
    public var maxSeconds = 120.0
    public var maxSteps = 100
    public var settleSeconds = 0.35
    public var dryRun = false
    public var allowKeyboard = true
    public var countdownSeconds = 3.0

    public init(objective: String) { self.objective = objective }
}

// MARK: - Stopping

public enum StopReason: Equatable {
    case timeLimit
    case stepLimit
    case humanInput
    case modelDone
    case approvalRequired
    case parseErrors
    case userStop
    case aborted
    case modelError(String)
    case desktopError(String)

    /// Stable identifier, as written to the trace.
    public var code: String {
        switch self {
        case .timeLimit: return "time_limit"
        case .stepLimit: return "step_limit"
        case .humanInput: return "human_input"
        case .modelDone: return "model_done"
        case .approvalRequired: return "approval_required"
        case .parseErrors: return "parse_errors"
        case .userStop: return "user_stop"
        case .aborted: return "aborted"
        case .modelError(let m): return "model_error: \(m)"
        case .desktopError(let m): return "desktop_error: \(m)"
        }
    }

    public var message: String {
        switch self {
        case .timeLimit: return "Reached the time limit."
        case .stepLimit: return "Reached the step limit."
        case .humanInput: return "You took over."
        case .modelDone: return "The model reported that it is finished."
        case .approvalRequired: return "Stopped for your approval or clarification."
        case .parseErrors: return "Stopped on an invalid tool call."
        case .userStop: return "Stopped."
        case .aborted: return "Stopped mid-action."
        case .modelError(let m): return "DeepSeek problem: \(m)"
        case .desktopError(let m): return "Desktop problem: \(m)"
        }
    }

    public var isFailure: Bool {
        switch self {
        case .parseErrors, .modelError, .desktopError: return true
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
    public var summary: String
}

public enum RunEvent {
    case connecting(objective: String, dryRun: Bool)
    case start(objective: String, screen: [Int], desktop: String, dryRun: Bool)
    case countdown(remaining: Double)
    case control                                   // the loop now owns the pointer
    case frame(step: Int, jpeg: Data)              // what the model is about to see; not journaled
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
        public enum Kind: Equatable { case action, problem, status }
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
            append(.action, s.summary)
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
    private let client: VisionService
    private let config: RunConfig
    private let stop: StopSignal
    private let startMonitor: () -> Bool
    private let emit: (RunEvent) -> Void

    public init(desktop: Desktop, client: VisionService, config: RunConfig, stop: StopSignal,
                startMonitor: @escaping () -> Bool, emit: @escaping (RunEvent) -> Void) {
        self.desktop = desktop
        self.client = client
        self.config = config
        self.stop = stop
        self.startMonitor = startMonitor
        self.emit = emit
    }

    private static func now() -> Double { ProcessInfo.processInfo.systemUptime }

    public func run() async -> RunResult {
        var result = RunResult(reason: .aborted)
        var started = Self.now()
        var history: [String] = []
        var crop: PixelRect?
        let executor = ActionExecutor(device: desktop.input, config: config, stop: stop)
        emit(.connecting(objective: config.objective, dryRun: config.dryRun))
        do {
            try await client.checkModel()
            try Task.checkCancellation()
            let screen = desktop.input.screenSize()
            emit(.start(objective: config.objective, screen: [screen.width, screen.height],
                        desktop: desktop.name, dryRun: config.dryRun))

            if !config.dryRun && !startMonitor() {
                throw DesktopError("Cannot listen for takeover. Check macOS input permissions.")
            }
            var remaining = config.dryRun ? 0 : config.countdownSeconds
            while remaining > 0 && stop.requested == nil {
                emit(.countdown(remaining: remaining))
                let tick = min(1.0, remaining)
                try await Task.sleep(for: .seconds(tick))
                remaining -= tick
            }

            started = Self.now()
            let timer = Task { [config, stop] in
                guard config.maxSeconds > 0 else { return }
                try await Task.sleep(for: .seconds(config.maxSeconds))
                stop.request(.timeLimit)
            }
            defer { timer.cancel() }
            var expected = desktop.input.cursorPosition()
            func checkSafety() throws {
                try Task.checkCancellation()
                if config.maxSeconds > 0 && Self.now() - started >= config.maxSeconds {
                    stop.request(.timeLimit)
                }
                if stop.requested != nil { throw CancellationError() }
                guard screen == desktop.input.screenSize() else { throw DesktopError("Display size changed.") }
                if !config.dryRun {
                    let at = desktop.input.cursorPosition()
                    if hypot(Double(at.x - expected.x), Double(at.y - expected.y)) > 12 {
                        stop.request(.humanInput)
                        throw CancellationError()
                    }
                }
            }
            try checkSafety()
            emit(.control)
            result.reason = .stepLimit
            for step in 0..<max(0, config.maxSteps) {
                try checkSafety()
                let captureStarted = Self.now()
                let frame = try await desktop.capture(crop: crop)
                let captureMs = (Self.now() - captureStarted) * 1000
                try checkSafety()
                emit(.frame(step: step, jpeg: frame.jpeg))
                let sent = Self.now()
                let action: VisionAction
                do {
                    action = try await client.next(frame: frame, objective: config.objective,
                                                   history: history, allowKeyboard: config.allowKeyboard)
                } catch let error as VisionError where error.invalidTool {
                    result.parseErrors += 1
                    result.reason = .parseErrors
                    emit(.parseError(step: step, t: Self.now() - started, error: error.description, raw: ""))
                    break
                }
                let latency = (Self.now() - sent) * 1000
                result.latenciesMs.append(latency)
                try checkSafety()
                expected = try executor.execute(action, frame: frame)
                history.append(action.summary)
                result.steps += 1
                emit(.step(StepRecord(step: step, t: Self.now() - started, latencyMs: latency, captureMs: captureMs,
                                      cursor: [frame.cursor.x, frame.cursor.y], mode: config.dryRun ? "preview" : "vision",
                                      summary: action.summary)))
                if action == .done { result.reason = .modelDone; break }
                if action == .askUser { result.reason = .approvalRequired; break }
                if case .zoom(let region) = action { crop = region } else { crop = nil }
                try await Task.sleep(for: .seconds(config.settleSeconds))
            }
        } catch let error as DesktopError {
            result.reason = .desktopError(error.description)
        } catch is CancellationError {
            result.reason = .aborted
        } catch {
            result.reason = .modelError(error.localizedDescription)
        }

        result.reason = stop.requested ?? result.reason
        result.seconds = Self.now() - started
        emit(.stop(reason: result.reason, steps: result.steps, seconds: result.seconds,
                   parseErrors: result.parseErrors, latencyP50Ms: result.latencyP50Ms))
        return result
    }
}

// MARK: - Trace

/// Write timing and action summaries without persisting the model's raw response.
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
        case .start(let objective, let screen, let desktop, let dryRun):
            return ["event": "start", "objective": objective, "screen": screen, "desktop": desktop,
                    "dry_run": dryRun, "model": VisionClient.model]
        case .step(let s):
            return ["event": "step", "step": s.step, "t": round(s.t, 3), "latency_ms": round(s.latencyMs, 1),
                    "capture_ms": round(s.captureMs, 1), "cursor": s.cursor, "mode": s.mode, "action": s.summary]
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
