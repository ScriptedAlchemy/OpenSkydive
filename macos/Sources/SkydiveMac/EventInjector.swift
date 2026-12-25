import CoreGraphics
import Foundation
import SkydiveCore

/// Posts mouse and keyboard events to the main display.
///
/// Every event carries `EventInjector.eventTag`, so the app can tell its own
/// input apart from a person's (see `HumanInputMonitor`).
public final class EventInjector: InputDevice {
    /// "OSDV". Stamped on every event this app posts.
    public static let eventTag: Int64 = 0x4F53_4456

    /// How many lines one wheel click scrolls. The model learned wheel clicks on
    /// Linux, where one click is about three lines.
    public static let linesPerWheelClick = 3

    private let displayID: CGDirectDisplayID
    private let source: CGEventSource?
    private var flags: CGEventFlags = []
    private var heldModifiers: [String: Int] = [:]
    private var heldButtons: [String] = []
    private var lastClick: (time: Double, x: Int, y: Int, name: String)?
    private var clickState: Int64 = 1
    /// Where this injector last sent the pointer. macOS applies a posted move
    /// a moment later, so asking the system right after a move still returns
    /// the old position; a click placed there would land short of its target.
    private var sentTo: (x: Int, y: Int)?

    private static let doubleClickSeconds = 0.5
    private static let doubleClickDistance = 4

    public init(displayID: CGDirectDisplayID = CGMainDisplayID()) {
        self.displayID = displayID
        source = CGEventSource(stateID: .hidSystemState)
        source?.userData = Self.eventTag
        // Never hold back the person's own mouse or keyboard after we post.
        source?.localEventsSuppressionInterval = 0
        source?.setLocalEventsFilterDuringSuppressionState(
            [.permitLocalMouseEvents, .permitLocalKeyboardEvents, .permitSystemDefinedEvents],
            state: .eventSuppressionStateSuppressionInterval)
    }

    private var origin: CGPoint { CGDisplayBounds(displayID).origin }

    public func screenSize() -> (width: Int, height: Int) {
        let size = CGDisplayBounds(displayID).size
        return (Int(size.width), Int(size.height))
    }

    public func cursorPosition() -> (x: Int, y: Int) {
        let at = CGEvent(source: nil)?.location ?? .zero
        let o = origin
        return (Int((at.x - o.x).rounded()), Int((at.y - o.y).rounded()))
    }

    private func post(_ event: CGEvent?) {
        guard let event else { return }
        event.flags = flags
        event.setIntegerValueField(.eventSourceUserData, value: Self.eventTag)
        event.post(tap: .cghidEventTap)
    }

    private func global(_ x: Int, _ y: Int) -> CGPoint {
        let o = origin
        return CGPoint(x: o.x + CGFloat(x), y: o.y + CGFloat(y))
    }

    private struct Button {
        var button: CGMouseButton
        var down: CGEventType
        var up: CGEventType
        var dragged: CGEventType
    }

    private static let buttons: [String: Button] = [
        "LMB": Button(button: .left, down: .leftMouseDown, up: .leftMouseUp, dragged: .leftMouseDragged),
        "RMB": Button(button: .right, down: .rightMouseDown, up: .rightMouseUp, dragged: .rightMouseDragged),
        "MMB": Button(button: .center, down: .otherMouseDown, up: .otherMouseUp, dragged: .otherMouseDragged),
    ]

    /// Where the next button event belongs: the last place we sent the
    /// pointer, or the real position if we have not moved it yet.
    private func pointer() -> (x: Int, y: Int) { sentTo ?? cursorPosition() }

    /// Waits (briefly) until the system reports the pointer at `target`, so the
    /// next position read is not stale.
    private func settle(at target: (x: Int, y: Int)) {
        let deadline = ProcessInfo.processInfo.systemUptime + 0.003
        while ProcessInfo.processInfo.systemUptime < deadline {
            let now = cursorPosition()
            if now.x == target.x && now.y == target.y { return }
            usleep(150)
        }
    }

    public func moveTo(x: Int, y: Int) {
        let from = pointer()
        let event: CGEvent?
        if let name = heldButtons.first, let b = Self.buttons[name] {
            event = CGEvent(mouseEventSource: source, mouseType: b.dragged,
                            mouseCursorPosition: global(x, y), mouseButton: b.button)
        } else {
            event = CGEvent(mouseEventSource: source, mouseType: .mouseMoved,
                            mouseCursorPosition: global(x, y), mouseButton: .left)
        }
        event?.setIntegerValueField(.mouseEventDeltaX, value: Int64(x - from.x))
        event?.setIntegerValueField(.mouseEventDeltaY, value: Int64(y - from.y))
        post(event)
        sentTo = (x, y)
        settle(at: (x, y))
    }

    public func button(_ name: String, down: Bool) {
        guard let b = Self.buttons[name] else { return }
        let at = pointer()
        if down {
            let now = ProcessInfo.processInfo.systemUptime
            if let last = lastClick, last.name == name, now - last.time <= Self.doubleClickSeconds,
               abs(at.x - last.x) <= Self.doubleClickDistance, abs(at.y - last.y) <= Self.doubleClickDistance {
                clickState = min(clickState + 1, 3)
            } else {
                clickState = 1
            }
            lastClick = (now, at.x, at.y, name)
            if !heldButtons.contains(name) { heldButtons.append(name) }
        } else {
            heldButtons.removeAll { $0 == name }
        }
        let event = CGEvent(mouseEventSource: source, mouseType: down ? b.down : b.up,
                            mouseCursorPosition: global(at.x, at.y), mouseButton: b.button)
        event?.setIntegerValueField(.mouseEventClickState, value: clickState)
        post(event)
    }

    public func typeCharacter(_ text: String) {
        let units = Array(text.utf16)
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down)
            event?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
            post(event)
        }
    }

    public func key(_ key: String, down: Bool) {
        guard let code = Self.keyCodes[key] else { return }
        if Self.modifierFlags[key] != nil {
            heldModifiers[key] = max(0, (heldModifiers[key] ?? 0) + (down ? 1 : -1))
            flags = []
            for (mod, held) in heldModifiers where held > 0 {
                if let f = Self.modifierFlags[mod] { flags.insert(f) }
            }
        }
        post(CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down))
    }

    public func scroll(clicks: Int) {
        let lines = Int32(clicks * Self.linesPerWheelClick)
        let event = CGEvent(scrollWheelEvent2Source: source, units: .line, wheelCount: 1,
                            wheel1: lines, wheel2: 0, wheel3: 0)
        post(event)
    }

    /// Whether this app knows how to press `name` (a canonical key name).
    public static func canPress(_ name: String) -> Bool {
        keyCodes[name] != nil || buttons[name] != nil
    }

    private static let modifierFlags: [String: CGEventFlags] = [
        "shift": .maskShift, "shiftright": .maskShift,
        "ctrl": .maskControl, "ctrlright": .maskControl,
        "alt": .maskAlternate, "altright": .maskAlternate,
        "cmd": .maskCommand,
    ]

    // ANSI US virtual key codes.
    private static let keyCodes: [String: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
        "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26,
        "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
        "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
        "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
        "backspace": 51, "esc": 53, "cmd": 55, "shift": 56, "capslock": 57, "alt": 58,
        "ctrl": 59, "shiftright": 60, "altright": 61, "ctrlright": 62,
        "f5": 96, "f6": 97, "f7": 98, "f3": 99, "f8": 100, "f9": 101, "f11": 103,
        "printscreen": 105, "f10": 109, "f12": 111, "insert": 114, "home": 115,
        "pageup": 116, "delete": 117, "f4": 118, "end": 119, "f2": 120, "pagedown": 121,
        "f1": 122, "left": 123, "right": 124, "down": 125, "up": 126,
    ]
}
