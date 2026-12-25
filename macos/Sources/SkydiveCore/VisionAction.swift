import Foundation

public struct VisionError: LocalizedError, CustomStringConvertible {
    public let description: String
    public var errorDescription: String? { description }
    let invalidTool: Bool
    public init(_ message: String, invalidTool: Bool = false) {
        description = message
        self.invalidTool = invalidTool
    }
}

public struct PixelRect: Equatable {
    public let x, y, width, height: Int

    public init(x: Int, y: Int, width: Int, height: Int) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    func fits(width w: Int, height h: Int) -> Bool {
        x >= 0 && y >= 0 && width > 0 && height > 0 &&
        width <= w && height <= h && x <= w - width && y <= h - height
    }
}

/// The encoded image may be downsampled and may cover only part of the display.
/// Keep its exact source rectangle in capture pixels until the final conversion to points.
public struct FrameGeometry {
    public let width, height: Int
    public let source: PixelRect
    public let capture: (width: Int, height: Int)
    public let screen: (width: Int, height: Int)

    public init(width: Int, height: Int, capture: (Int, Int), screen: (Int, Int), crop: PixelRect? = nil) throws {
        let source = crop ?? PixelRect(x: 0, y: 0, width: capture.0, height: capture.1)
        guard [width, height, capture.0, capture.1, screen.0, screen.1].allSatisfy({ (1...65536).contains($0) }),
              source.fits(width: capture.0, height: capture.1) else {
            throw VisionError("Invalid screen or crop dimensions.")
        }
        self.width = width
        self.height = height
        self.capture = capture
        self.screen = screen
        self.source = source
    }

    public func point(x: Int, y: Int) throws -> (x: Int, y: Int) {
        guard (0..<width).contains(x), (0..<height).contains(y) else {
            throw VisionError("The target is outside the screenshot.", invalidTool: true)
        }
        let px = (source.x * width + x * source.width) * screen.width / (width * capture.width)
        let py = (source.y * height + y * source.height) * screen.height / (height * capture.height)
        return (px, py)
    }

    public func crop(_ r: PixelRect) throws -> PixelRect {
        guard r.fits(width: width, height: height) else { throw VisionError("Invalid screenshot region.", invalidTool: true) }
        let left = r.x * source.width / width
        let top = r.y * source.height / height
        let right = ((r.x + r.width) * source.width + width - 1) / width
        let bottom = ((r.y + r.height) * source.height + height - 1) / height
        return PixelRect(x: source.x + left, y: source.y + top, width: right - left, height: bottom - top)
    }
}

public enum VisionAction: Equatable {
    case click(Int, Int)
    case move(Int, Int)
    case scroll(Int, Int, Int)
    case key(String)
    case type(String)
    case screenshot
    case zoom(PixelRect)
    case done
    case askUser

    public var summary: String {
        switch self {
        case let .click(x, y): return "Click (\(x), \(y))"
        case let .move(x, y): return "Move to (\(x), \(y))"
        case let .scroll(x, y, amount): return "Scroll \(amount) at (\(x), \(y))"
        case let .key(key): return "Press \(key)"
        case let .type(text): return "Type \(text.count) characters"
        case .screenshot: return "Refresh screenshot"
        case .zoom: return "Inspect region"
        case .done: return "Done"
        case .askUser: return "User approval required"
        }
    }

    static let keys = ["enter", "esc", "tab", "backspace", "space", "left", "right", "up", "down",
                       "home", "end", "pageup", "pagedown", "cmd+a", "cmd+c", "cmd+f", "cmd+l", "cmd+r"]

    static func tools(for frame: FrameGeometry, allowKeyboard: Bool) -> [[String: Any]] {
        typealias Schema = [String: Any]
        func integer(_ min: Int, _ max: Int) -> Schema {
            ["type": "integer", "minimum": min, "maximum": max]
        }
        func tool(_ name: String, _ description: String, _ fields: [String: Schema] = [:]) -> Schema {
            let parameters: Schema = ["type": "object", "properties": fields,
                                      "required": fields.keys.sorted(), "additionalProperties": false]
            let function: Schema = ["name": name, "description": description, "parameters": parameters]
            return ["type": "function", "function": function]
        }
        let xy = ["x": integer(0, frame.width - 1), "y": integer(0, frame.height - 1)]
        var tools = [
            tool("click", "Single left click at the target center in screenshot pixels.", xy),
            tool("move", "Hover at screenshot pixel coordinates.", xy),
            tool("scroll", "Scroll at a point. Positive ticks scroll up, negative down.",
                 xy.merging(["ticks": integer(-10, 10)]) { _, b in b }),
            tool("screenshot", "Wait and refresh the full display."),
            tool("zoom", "Inspect a rectangle in the current screenshot at higher detail.",
                 xy.merging(["width": integer(1, frame.width), "height": integer(1, frame.height)]) { _, b in b }),
            tool("done", "Finish when the goal has been reached."),
            tool("ask_user", "Stop and return control for approval or clarification.")
        ]
        if allowKeyboard {
            tools.append(tool("key", "Press a listed key or shortcut.", ["key": ["type": "string", "enum": keys]]))
            tools.append(tool("type_text", "Type a single line of plain text into the focused field.",
                              ["text": ["type": "string", "minLength": 1, "maxLength": 512]]))
        }
        return tools
    }

    public static func parse(name: String, arguments: String, frame: FrameGeometry, allowKeyboard: Bool) throws -> Self {
        let invalid = VisionError("Rejected invalid or unsupported tool call.", invalidTool: true)
        guard arguments.utf8.count <= 8192,
              let fields = try? JSONSerialization.jsonObject(with: Data(arguments.utf8)) as? [String: Any] else { throw invalid }
        func int(_ key: String) throws -> Int {
            guard let n = fields[key] as? NSNumber, ["q", "i", "s"].contains(String(cString: n.objCType)),
                  let value = Int(n.stringValue) else { throw invalid }
            return value
        }
        switch name {
        case "screenshot" where fields.isEmpty: return .screenshot
        case "done" where fields.isEmpty: return .done
        case "ask_user" where fields.isEmpty: return .askUser
        case "key" where allowKeyboard && fields.count == 1:
            guard let key = fields["key"] as? String, keys.contains(key) else { throw invalid }
            return .key(key)
        case "type_text" where allowKeyboard && fields.count == 1:
            guard let text = fields["text"] as? String, (1...512).contains(text.utf16.count),
                  text.rangeOfCharacter(from: .controlCharacters.union(.newlines)) == nil else { throw invalid }
            return .type(text)
        default:
            let x = try int("x"), y = try int("y")
            _ = try frame.point(x: x, y: y)
            switch name {
            case "click" where fields.count == 2: return .click(x, y)
            case "move" where fields.count == 2: return .move(x, y)
            case "scroll" where fields.count == 3:
                let ticks = try int("ticks")
                guard (-10...10).contains(ticks), ticks != 0 else { throw invalid }
                return .scroll(x, y, ticks)
            case "zoom" where fields.count == 4:
                let r = try PixelRect(x: x, y: y, width: int("width"), height: int("height"))
                return .zoom(try frame.crop(r))
            default: throw invalid
            }
        }
    }
}
