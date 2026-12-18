import Foundation

// The OpenSkydive motor contract: action grammar and slice planning.
// Mirrors openskydive/protocol.py; see docs/PROTOCOL.md.

public enum MotorFrame {
    public static let width = 1280
    public static let height = 720
}

public let numSlices = 6
public let maxMouseDelta = 10_000
public let maxWheelDelta = 120

public let mouseButtons: Set<String> = ["LMB", "RMB", "MMB"]
public let modifierKeys: Set<String> = ["ctrl", "ctrlright", "alt", "altright", "shift", "shiftright"]

private let actionStart = "<|action_start|>"
private let actionSep = "<|action_sep|>"
private let actionEnd = "<|action_end|>"

/// Model key name -> canonical key name used by input devices.
private let keyNameMap: [String: String] = {
    var m: [String: String] = [
        "LB": "LMB", "RB": "RMB", "MB": "MMB",
        "Zero": "0", "One": "1", "Two": "2", "Three": "3", "Four": "4",
        "Five": "5", "Six": "6", "Seven": "7", "Eight": "8", "Nine": "9",
        "Caps": "capslock", "Esc": "esc", "Escape": "esc",
        "Alt": "alt", "Ctrl": "ctrl", "Shift": "shift",
        "LALT": "alt", "LCTRL": "ctrl", "LSHIFT": "shift",
        "RAlt": "altright", "RCtrl": "ctrlright", "RShift": "shiftright",
        "Space": "space", "Tab": "tab", "Backspace": "backspace", "Enter": "enter",
        "PrintScreen": "printscreen", "Insert": "insert", "Delete": "delete",
        "PageUp": "pageup", "PageDown": "pagedown", "End": "end", "Home": "home",
        "Left": "left", "Up": "up", "Right": "right", "Down": "down",
        ";": ";", "=": "=", ",": ",", "-": "-", ".": ".", "/": "/",
        "`": "`", "[": "[", "\\": "\\", "]": "]", "'": "'",
    ]
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" { m[String(c)] = String(c).lowercased() }
    for i in 1...12 { m["F\(i)"] = "f\(i)" }
    return m
}()

private let keyLookup: [String: String] = {
    var m: [String: String] = [:]
    for (k, v) in keyNameMap {
        m[k.lowercased()] = v
        m[v.lowercased()] = v
    }
    return m
}()

public struct ActionParseError: Error, CustomStringConvertible {
    public let description: String
    init(_ message: String) { description = message }
}

/// One parsed 200 ms action chunk.
public struct Action: Equatable, Sendable {
    public var dx: Int            // pointer delta over the whole chunk, in 1280x720 frame pixels
    public var dy: Int
    public var wheel: Int         // > 0 scrolls up
    public var keys: [Set<String>]  // keys/buttons held during each of the 6 slices
    public var thought: String

    public init(dx: Int, dy: Int, wheel: Int = 0, keys: [Set<String>], thought: String = "") {
        self.dx = dx
        self.dy = dy
        self.wheel = wheel
        self.keys = keys + Array(repeating: [], count: max(0, numSlices - keys.count))
        self.thought = thought
    }

    public var isNoop: Bool {
        dx == 0 && dy == 0 && wheel == 0 && keys.allSatisfy { $0.isEmpty }
    }

    public var summary: String {
        let groups = keys.map { $0.isEmpty ? "-" : $0.sorted().joined(separator: " ") }.joined(separator: " | ")
        return String(format: "move=(%+d,%+d) wheel=%+d keys=[%@]", dx, dy, wheel, groups)
    }
}

/// Strictly parse a motor reply. Anything unexpected throws.
public func parseAction(_ raw: String) throws -> Action {
    guard raw.components(separatedBy: actionStart).count == 2,
          raw.components(separatedBy: actionEnd).count == 2 else {
        throw ActionParseError("expected exactly one action block")
    }
    let head = raw.components(separatedBy: actionStart)
    let tail = head[1].components(separatedBy: actionEnd)
    let trailing = tail.count > 1 ? tail[1] : ""
    guard trailing.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
        throw ActionParseError("unexpected text after the action block")
    }
    let parts = tail[0].components(separatedBy: actionSep)
    let groups = Array(parts.dropFirst())
    guard groups.count == numSlices else {
        throw ActionParseError("expected \(numSlices) key slices, got \(groups.count)")
    }
    let mouse = parts[0].split(whereSeparator: { $0.isWhitespace }).map(String.init)
    guard mouse.count == 3 else { throw ActionParseError("bad mouse header: \(parts[0])") }
    var ints: [Int] = []
    for tok in mouse {
        guard isPlainInteger(tok), let v = Int(tok) else { throw ActionParseError("bad mouse header: \(parts[0])") }
        ints.append(v)
    }
    guard abs(ints[0]) <= maxMouseDelta, abs(ints[1]) <= maxMouseDelta, abs(ints[2]) <= maxWheelDelta else {
        throw ActionParseError("mouse delta out of range")
    }
    var keys: [Set<String>] = []
    for group in groups {
        var names = Set<String>()
        for name in group.split(whereSeparator: { $0.isWhitespace }) {
            guard let canon = keyLookup[name.lowercased()] else {
                throw ActionParseError("unknown key name: \(name)")
            }
            names.insert(canon)
        }
        keys.append(names)
    }
    return Action(dx: ints[0], dy: ints[1], wheel: ints[2], keys: keys, thought: cleanThought(head[0]))
}

private func isPlainInteger(_ s: String) -> Bool {
    var chars = Substring(s)
    if let first = chars.first, first == "+" || first == "-" { chars = chars.dropFirst() }
    return !chars.isEmpty && chars.allSatisfy { $0.isASCII && $0.isNumber }
}

private func cleanThought(_ text: String) -> String {
    var t = text
    // Drop closed <think>...</think> blocks, then anything after an unclosed one.
    while let open = t.range(of: "<think>"),
          let close = t.range(of: "</think>", range: open.upperBound..<t.endIndex) {
        t.removeSubrange(open.lowerBound..<close.upperBound)
    }
    if let unclosed = t.range(of: "<think>", options: .backwards) {
        t = String(t[..<unclosed.lowerBound])
    }
    for tok in ["</think>", "<|im_start|>", "<|thought_start|>", "<|thought_end|>"] {
        t = t.replacingOccurrences(of: tok, with: "")
    }
    return t.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Split `total` into `n` integers that sum to it, as evenly as possible.
public func splitInt(_ total: Int, _ n: Int) -> [Int] {
    guard n > 0 else { return [] }
    let sign = total < 0 ? -1 : 1
    let (q, r) = abs(total).quotientAndRemainder(dividingBy: n)
    return (0..<n).map { sign * (q + ($0 < r ? 1 : 0)) }
}

public enum ChunkMode: String, Sendable {
    case moveOrKey = "move_or_key"
    case clickAlign = "click_align"
    case dragStart = "drag_start"
    case dragContinue = "drag_continue"
    case dragEnd = "drag_end"

    /// A short word for people.
    public var label: String {
        switch self {
        case .moveOrKey: return "move"
        case .clickAlign: return "click"
        case .dragStart: return "press"
        case .dragContinue: return "hold"
        case .dragEnd: return "release"
        }
    }
}

/// Per-slice execution plan for one chunk, in screen units.
public struct ChunkPlan: Equatable, Sendable {
    public var dx: [Int]
    public var dy: [Int]
    public var wheel: [Int]
    public var keys: [Set<String>]
    public var pressBeforeMove: [Bool]
    public var mode: ChunkMode
}

/// Decide how pointer motion is distributed across the slices.
///
/// - click: finish the whole move before the button goes down.
/// - new drag: press the button before the first moving slice.
/// - continuing drag: move smoothly; if released mid-chunk, finish while held.
/// - move / keys: move smoothly across all slices.
public func planChunk(_ action: Action, scaleX: Double, scaleY: Double, heldMouseAtStart: Bool = false) -> ChunkPlan {
    let n = action.keys.count
    let sdx = Int((Double(action.dx) * scaleX).rounded(.toNearestOrEven))
    let sdy = Int((Double(action.dy) * scaleY).rounded(.toNearestOrEven))
    let wheel = splitInt(action.wheel, n)
    var pressBefore = Array(repeating: false, count: n)

    func plan(_ dxs: [Int], _ dys: [Int], _ mode: ChunkMode) -> ChunkPlan {
        ChunkPlan(dx: dxs, dy: dys, wheel: wheel, keys: action.keys, pressBeforeMove: pressBefore, mode: mode)
    }
    func front(_ total: Int, _ moveN: Int) -> [Int] {
        splitInt(total, moveN) + Array(repeating: 0, count: n - moveN)
    }

    let buttonSlices = action.keys.indices.filter { !action.keys[$0].isDisjoint(with: mouseButtons) }

    if heldMouseAtStart {
        if let last = buttonSlices.last, last < n - 1 {
            return plan(front(sdx, last + 1), front(sdy, last + 1), .dragEnd)
        }
        return plan(splitInt(sdx, n), splitInt(sdy, n), .dragContinue)
    }
    guard let first = buttonSlices.first else {
        return plan(splitInt(sdx, n), splitInt(sdy, n), .moveOrKey)
    }
    var counts: [String: Int] = [:]
    for ks in action.keys { for b in ks.intersection(mouseButtons) { counts[b, default: 0] += 1 } }
    if (counts.values.max() ?? 0) >= 3 && (sdx != 0 || sdy != 0) {
        pressBefore[first] = true
        return plan(splitInt(sdx, n), splitInt(sdy, n), .dragStart)
    }
    return plan(front(sdx, first + 1), front(sdy, first + 1), .clickAlign)
}

/// Format step guidance the way the motor saw it in evaluation.
public func formatHint(nextStep: String, target: (x: Double, y: Double)? = nil, until: String = "") -> String {
    func squash(_ s: String, _ limit: Int) -> String {
        let joined = s.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        return String(String.UnicodeScalarView(joined.unicodeScalars.prefix(limit)))
    }
    var parts = ["Next step: " + squash(nextStep, 220)]
    if let t = target {
        parts.append("Target location: (\(Int((t.x * 100).rounded(.toNearestOrEven)))% from left, \(Int((t.y * 100).rounded(.toNearestOrEven)))% from top)")
    }
    let u = squash(until, 120)
    if !u.isEmpty { parts.append("Until: " + u) }
    return parts.joined(separator: " | ")
}

private let donePattern = try? NSRegularExpression(pattern: #"\b(DONE|FAIL)\b\W*$"#)

/// True when a thought marks the end of the episode ("... DONE" / "... FAIL").
public func thoughtSignalsDone(_ thought: String) -> Bool {
    guard let donePattern else { return false }
    let range = NSRange(thought.startIndex..<thought.endIndex, in: thought)
    return donePattern.firstMatch(in: thought, range: range) != nil
}
