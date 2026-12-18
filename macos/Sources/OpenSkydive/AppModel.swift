import AppKit
import Observation
import SkydiveCore
import SkydiveMac

/// Whether the configured motor answers.
enum ConnectionState: Equatable {
    case unknown
    case checking
    case ready(engine: String, pingMs: Double)
    case failed(String)

    var isReady: Bool {
        if case .ready = self { return true }
        return false
    }
}

enum Pane: String, CaseIterable, Identifiable {
    case run, models, permissions, activity, settings

    var id: String { rawValue }

    var title: String {
        switch self {
        case .run: return "Run"
        case .models: return "Models"
        case .permissions: return "Permissions"
        case .activity: return "Activity"
        case .settings: return "Settings"
        }
    }

    var symbol: String {
        switch self {
        case .run: return "play.circle"
        case .models: return "cpu"
        case .permissions: return "lock.shield"
        case .activity: return "list.bullet.rectangle"
        case .settings: return "gearshape"
        }
    }
}

/// The app's state, in one place.
///
/// Each fact has one owner: settings live in `settings` (and its file),
/// permissions are read from macOS, the run is a fold of the run's events.
/// Views read from here and send intents (`start`, `stop`, ...); they keep
/// nothing of their own beyond what is being typed.
@MainActor
@Observable
final class AppModel {
    static let shared = AppModel()

    let paths: AppPaths
    let hardware = HardwareInfo.current()
    let models: [ModelEntry]

    var settings: AppSettings {
        didSet {
            guard settings != oldValue else { return }
            settingsDidChange(from: oldValue)
        }
    }

    private(set) var permissions = Permissions.status()
    private(set) var connection: ConnectionState = .unknown
    private(set) var run = RunSnapshot()
    private(set) var framePreview: NSImage?
    private(set) var lastRunDirectory: URL?
    private(set) var controlStatus = ""
    /// Why the last start was refused, if it was.
    var notice: String?

    // What the person is in the middle of doing.
    var pane: Pane? = .run
    var goalDraft = ""
    var watchOnly = false

    /// The effects of the run in progress. Nil when nothing is running.
    private final class ActiveRun {
        let stop: StopSignal
        let monitor: HumanInputMonitor
        let dryRun: Bool
        init(stop: StopSignal, monitor: HumanInputMonitor, dryRun: Bool) {
            self.stop = stop
            self.monitor = monitor
            self.dryRun = dryRun
        }
    }

    @ObservationIgnored private let store: SettingsStore
    @ObservationIgnored private var active: ActiveRun?
    @ObservationIgnored private var connectionTask: Task<Void, Never>?
    @ObservationIgnored private var permissionTimer: Timer?
    @ObservationIgnored private var controlServer: ControlServer?
    @ObservationIgnored private var whenRunEnds: (() -> Void)?
    @ObservationIgnored let overlay = OverlayController()

    private init() {
        paths = AppPaths.standard()
        store = SettingsStore(url: paths.settings)
        settings = store.load()
        models = ModelCatalog.models(for: hardware)
    }

    var isRunning: Bool { active != nil }

    // MARK: Lifecycle

    func bootstrap() {
        permissionTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
            MainActor.assumeIsolated { AppModel.shared.refreshPermissions() }
        }
        checkConnection()
        restartControlServer()
    }

    func shutdown() {
        active?.stop.request(.userStop)
        controlServer?.stop()
    }

    /// Stops the run in progress and calls `done` once it has let go of the
    /// keyboard and mouse. Returns false when nothing is running.
    func stopBeforeQuitting(_ done: @escaping () -> Void) -> Bool {
        guard let active else { return false }
        whenRunEnds = done
        active.stop.request(.userStop)
        Task { [weak self] in
            // Never let a stuck run block quitting.
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            self?.runEnded()
        }
        return true
    }

    private func runEnded() {
        let done = whenRunEnds
        whenRunEnds = nil
        done?()
    }

    private func settingsDidChange(from old: AppSettings) {
        do {
            try store.save(settings)
        } catch {
            notice = "Could not save settings: \(error.localizedDescription)"
        }
        if settings.motorURL != old.motorURL { checkConnection(after: 0.6) }
        if settings.localControlEnabled != old.localControlEnabled || settings.localControlPort != old.localControlPort {
            restartControlServer()
        }
    }

    // MARK: Permissions

    func refreshPermissions() {
        let now = Permissions.status()
        if now != permissions { permissions = now }
    }

    func requestScreenRecording() {
        Permissions.requestScreenRecording()
        Permissions.openSettings(.screenRecording)
    }

    func requestAccessibility() {
        Permissions.requestAccessibility()
    }

    func relaunch() {
        let url = Bundle.main.bundleURL
        guard url.pathExtension == "app" else { return }
        let config = NSWorkspace.OpenConfiguration()
        config.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: url, configuration: config) { _, _ in
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }

    // MARK: Connection

    func checkConnection(after delay: Double = 0) {
        connectionTask?.cancel()
        guard active == nil else { return }
        guard let client = MotorClient(urlString: settings.motorURL) else {
            connection = .failed("That is not a valid http:// address.")
            return
        }
        connection = .checking
        connectionTask = Task { [weak self] in
            if delay > 0 { try? await Task.sleep(nanoseconds: UInt64(delay * 1e9)) }
            guard !Task.isCancelled else { return }
            let started = Date()
            do {
                let health = try await client.health()
                guard !Task.isCancelled else { return }
                self?.connection = .ready(engine: health.engine, pingMs: Date().timeIntervalSince(started) * 1000)
            } catch {
                guard !Task.isCancelled else { return }
                self?.connection = .failed("\(error)")
            }
        }
    }

    // MARK: Running

    /// Why a run cannot start right now, or nil if it can.
    func refusal(objective: String, dryRun: Bool) -> String? {
        if active != nil { return "A run is already in progress." }
        if objective.isEmpty { return "Type what you want done first." }
        refreshPermissions()
        if !permissions.screenRecording {
            return "Allow Screen Recording first, so the model can see the screen."
        }
        if !dryRun && !permissions.accessibility {
            return "Allow Accessibility first, so the model can move the pointer. Watch only works without it."
        }
        if MotorClient(urlString: settings.motorURL) == nil {
            return "The model address is not a valid http:// address."
        }
        return nil
    }

    /// Starts a run. Returns the reason if it was refused.
    @discardableResult
    func start(objective: String? = nil, dryRun: Bool? = nil) -> String? {
        let text = (objective ?? goalDraft).trimmingCharacters(in: .whitespacesAndNewlines)
        let dry = dryRun ?? watchOnly
        if let why = refusal(objective: text, dryRun: dry) {
            notice = why
            return why
        }
        guard let motor = MotorClient(urlString: settings.motorURL) else { return "invalid address" }
        notice = nil
        connectionTask?.cancel()
        settings.remember(objective: text)

        let config = settings.runConfig(objective: text, dryRun: dry)
        let stop = StopSignal()
        let desktop = MacDesktop(ctrlAsCommand: settings.ctrlAsCommand)
        let directory = paths.newRunDirectory()
        let trace = try? TraceWriter(directory: directory)
        lastRunDirectory = directory

        let saveFrames = settings.saveFrames
        let runner = SessionRunner(desktop: desktop, motor: motor, config: config, stop: stop) { [weak self] event in
            trace?.write(event)
            if saveFrames, case .frame(let step, let jpeg) = event {
                try? jpeg.write(to: directory.appendingPathComponent(String(format: "frame_%05d.jpg", step)))
            }
            DispatchQueue.main.async {
                MainActor.assumeIsolated { self?.handle(event, from: stop) }
            }
        }
        let monitor = HumanInputMonitor { _ in stop.request(.humanInput) }
        active = ActiveRun(stop: stop, monitor: monitor, dryRun: dry)
        // Show the new run at once. The loop's own first event says the same
        // thing and arrives a moment later; applying it twice changes nothing.
        run.apply(.connecting(objective: text, dryRun: dry))
        // The overlay has to exist before the capture is set up, so it is
        // known as one of this app's windows and left out of every frame.
        overlay.show()
        let task = Task.detached(priority: .userInitiated) {
            try? await desktop.prepare()
            _ = await runner.run()
        }
        stop.onRequest { task.cancel() }
        return nil
    }

    func stop() {
        active?.stop.request(.userStop)
    }

    /// Applies one event from a run. Events from a run that is no longer the
    /// active one are dropped.
    private func handle(_ event: RunEvent, from stop: StopSignal) {
        guard let active, active.stop === stop else { return }
        if case .frame(_, let jpeg) = event {
            framePreview = NSImage(data: jpeg)
            return
        }
        run.apply(event)
        switch event {
        case .start:
            // The model answered; get out of the way so the desktop is in front.
            if !active.dryRun { NSApp.hide(nil) }
        case .control:
            if settings.stopOnHumanInput && !active.dryRun { _ = active.monitor.start() }
        case .stop(let reason, _, _, _, _):
            active.monitor.stop()
            self.active = nil
            overlay.hide(after: 5)
            if !active.dryRun && reason != .humanInput && reason != .userStop {
                NSApp.unhideWithoutActivation()
            }
            runEnded()
        default:
            break
        }
    }

    func revealLastRun() {
        guard let dir = lastRunDirectory else { return }
        NSWorkspace.shared.activateFileViewerSelecting([dir.appendingPathComponent("trace.jsonl")])
    }

    /// One frame, exactly as the model would see it right now.
    func capturePreview() async -> String? {
        refreshPermissions()
        guard permissions.screenRecording else { return "Allow Screen Recording first." }
        do {
            let jpeg = try await currentFrame()
            framePreview = NSImage(data: jpeg)
            return nil
        } catch {
            return "\(error)"
        }
    }

    func currentFrame() async throws -> Data {
        let desktop = MacDesktop(ctrlAsCommand: settings.ctrlAsCommand)
        return try await desktop.captureMotorFrame(jpegQuality: 78).jpeg
    }

    // MARK: Local control surface

    private func restartControlServer() {
        controlServer?.stop()
        controlServer = nil
        controlStatus = ""
        guard settings.localControlEnabled else { return }
        guard let port = UInt16(exactly: settings.localControlPort), port > 0 else {
            controlStatus = "Port \(settings.localControlPort) is not usable."
            return
        }
        do {
            let token = try ControlServer.loadOrCreateToken(at: paths.controlToken)
            let server = ControlServer(port: port, token: token) { request in
                await AppModel.shared.respond(to: request)
            }
            try server.start()
            controlServer = server
            controlStatus = "Listening on 127.0.0.1:\(port)"
        } catch {
            controlStatus = "Could not start: \(error.localizedDescription)"
        }
    }

    private func statusJSON() -> [String: Any] {
        var phase = "idle"
        var stopReason: Any = NSNull()
        switch run.phase {
        case .idle: phase = "idle"
        case .connecting: phase = "connecting"
        case .countdown: phase = "countdown"
        case .running: phase = "running"
        case .finished(let reason):
            phase = "finished"
            stopReason = reason.code
        }
        var connectionText = "unknown"
        switch connection {
        case .unknown: connectionText = "unknown"
        case .checking: connectionText = "checking"
        case .ready: connectionText = "ready"
        case .failed(let why): connectionText = "failed: \(why)"
        }
        return [
            "app": "OpenSkydive",
            "version": Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev",
            "permissions": ["screen_recording": permissions.screenRecording, "accessibility": permissions.accessibility],
            "motor_url": settings.motorURL,
            "connection": connectionText,
            "run": [
                "phase": phase, "objective": run.objective, "dry_run": run.dryRun, "steps": run.steps,
                "seconds": (run.seconds * 100).rounded() / 100, "parse_errors": run.parseErrors,
                "last_thought": run.lastThought, "last_action": run.lastAction,
                "latency_p50_ms": (run.latencyP50Ms * 10).rounded() / 10, "stop_reason": stopReason,
            ] as [String: Any],
            "run_dir": lastRunDirectory?.path ?? NSNull(),
        ]
    }

    func respond(to request: ControlServer.Request) async -> ControlServer.Response {
        switch (request.method, request.path) {
        case ("GET", "/status"):
            refreshPermissions()
            return .json(statusJSON())
        case ("GET", "/frame.jpg"):
            do {
                return ControlServer.Response(status: 200, contentType: "image/jpeg", body: try await currentFrame())
            } catch {
                return .json(["error": "\(error)"], status: 500)
            }
        case ("POST", "/stop"):
            stop()
            return .json(["ok": true])
        case ("POST", "/check"):
            checkConnection()
            return .json(["ok": true])
        case ("POST", "/intent"):
            let body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] ?? [:]
            // Same shape as the full runtime's control surface: a stop needs
            // nothing but the flag.
            if body["emergency"] as? Bool == true {
                stop()
                return .json(["ok": true, "stopped": true])
            }
            guard let text = body["text"] as? String else {
                return .json(["error": "expected {\"text\": ...} or {\"emergency\": true}"], status: 400)
            }
            if let why = start(objective: text, dryRun: body["dry_run"] as? Bool ?? false) {
                return .json(["ok": false, "refused": why], status: 409)
            }
            return .json(["ok": true])
        default:
            return .json(["error": "not found"], status: 404)
        }
    }
}
