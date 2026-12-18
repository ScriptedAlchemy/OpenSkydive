import CoreGraphics
import Foundation

/// Watches for input that did not come from this app, so control can be handed
/// back the instant a person touches the mouse or keyboard.
///
/// It only listens; it never changes or blocks an event. It runs on its own
/// thread so a busy interface cannot delay a takeover.
public final class HumanInputMonitor {
    public enum Kind: String {
        case pointer, button, scroll, key
    }

    private let pointerThreshold: Double
    private let handler: (Kind) -> Void
    private let lock = NSLock()
    private var tap: CFMachPort?
    private var runLoop: CFRunLoop?
    private var fired = false
    private var lastLocation: CGPoint?
    private var travelled = 0.0
    private var travelStarted = 0.0

    /// `handler` is called once, on the monitor's thread, for the first input
    /// that is not the app's own.
    public init(pointerThreshold: Double = 6, handler: @escaping (Kind) -> Void) {
        self.pointerThreshold = pointerThreshold
        self.handler = handler
    }

    deinit { stop() }

    /// Returns false when macOS refuses the listener (Accessibility not granted).
    public func start() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard tap == nil else { return true }
        let types: [CGEventType] = [
            .mouseMoved, .leftMouseDown, .rightMouseDown, .otherMouseDown,
            .leftMouseDragged, .rightMouseDragged, .otherMouseDragged, .scrollWheel, .keyDown,
        ]
        let mask = types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << CGEventMask($1.rawValue)) }
        let callback: CGEventTapCallBack = { _, type, event, info in
            if let info {
                Unmanaged<HumanInputMonitor>.fromOpaque(info).takeUnretainedValue().handle(type, event)
            }
            return Unmanaged.passUnretained(event)
        }
        guard let port = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
            eventsOfInterest: mask, callback: callback,
            userInfo: Unmanaged.passUnretained(self).toOpaque()) else {
            return false
        }
        tap = port
        fired = false
        lastLocation = CGEvent(source: nil)?.location
        travelled = 0
        let thread = Thread { [weak self] in
            guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0) else { return }
            let loop = CFRunLoopGetCurrent()
            CFRunLoopAddSource(loop, source, .commonModes)
            CGEvent.tapEnable(tap: port, enable: true)
            self?.setRunLoop(loop)
            CFRunLoopRun()
        }
        thread.name = "openskydive.human-input"
        thread.qualityOfService = .userInteractive
        thread.start()
        return true
    }

    private func setRunLoop(_ loop: CFRunLoop?) {
        lock.lock(); runLoop = loop; lock.unlock()
    }

    public func stop() {
        lock.lock()
        let port = tap
        let loop = runLoop
        tap = nil
        runLoop = nil
        lock.unlock()
        if let port {
            CGEvent.tapEnable(tap: port, enable: false)
            CFMachPortInvalidate(port)
        }
        if let loop { CFRunLoopStop(loop) }
    }

    private func handle(_ type: CGEventType, _ event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            lock.lock(); let port = tap; lock.unlock()
            if let port { CGEvent.tapEnable(tap: port, enable: true) }
            return
        }
        let ours = event.getIntegerValueField(.eventSourceUserData) == EventInjector.eventTag
        guard let kind = classify(type, at: event.location, ours: ours) else { return }
        // Hand off so the handler never runs on the event path.
        DispatchQueue.global(qos: .userInteractive).async { [handler] in handler(kind) }
    }

    /// Decides whether this event is the one that hands control back.
    private func classify(_ type: CGEventType, at location: CGPoint, ours: Bool) -> Kind? {
        lock.lock()
        defer { lock.unlock() }
        switch type {
        case .mouseMoved, .leftMouseDragged, .rightMouseDragged, .otherMouseDragged:
            let previous = lastLocation
            lastLocation = location
            if ours || fired { return nil }
            // A person's pointer has to travel a little before it counts, so a
            // bumped desk does not end a run. Travel is forgotten after a pause.
            let now = ProcessInfo.processInfo.systemUptime
            if now - travelStarted > 0.5 { travelled = 0; travelStarted = now }
            if let previous {
                travelled += hypot(Double(location.x - previous.x), Double(location.y - previous.y))
            }
            guard travelled >= pointerThreshold else { return nil }
            fired = true
            return .pointer
        case .leftMouseDown, .rightMouseDown, .otherMouseDown:
            if ours || fired { return nil }
            fired = true
            return .button
        case .scrollWheel:
            if ours || fired { return nil }
            fired = true
            return .scroll
        case .keyDown:
            if ours || fired { return nil }
            fired = true
            return .key
        default:
            return nil
        }
    }
}
