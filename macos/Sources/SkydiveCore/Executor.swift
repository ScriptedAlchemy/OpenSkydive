import Foundation

public protocol InputDevice: AnyObject {
    func screenSize() -> (width: Int, height: Int)
    func cursorPosition() -> (x: Int, y: Int)
    func moveTo(x: Int, y: Int)
    func button(_ name: String, down: Bool)
    func key(_ name: String, down: Bool)
    func typeCharacter(_ text: String)
    func scroll(clicks: Int)
}

struct ActionExecutor {
    let device: InputDevice
    let config: RunConfig
    let stop: StopSignal

    /// Return the expected pointer location for takeover detection.
    func execute(_ action: VisionAction, frame: CapturedFrame) throws -> (x: Int, y: Int) {
        let g = frame.geometry
        guard device.screenSize() == g.screen else { throw DesktopError("The display size changed.") }
        var cursor = frame.cursor
        switch action {
        case let .move(x, y), let .click(x, y), let .scroll(x, y, _):
            cursor = try g.point(x: x, y: y)
            guard !config.dryRun, stop.requested == nil else { return cursor }
            device.moveTo(x: cursor.x, y: cursor.y)
            guard stop.requested == nil else { return cursor }
            if case .click = action {
                device.button("LMB", down: true)
                device.button("LMB", down: false)
            } else if case .scroll(_, _, let ticks) = action {
                device.scroll(clicks: ticks)
            }
        case let .key(key):
            guard config.allowKeyboard, !config.dryRun else { return cursor }
            var pressed: [String] = []
            defer { for key in pressed.reversed() { device.key(key, down: false) } }
            for part in key.components(separatedBy: "+") {
                guard stop.requested == nil else { break }
                device.key(part, down: true)
                pressed.append(part)
            }
        case let .type(text):
            guard config.allowKeyboard, !config.dryRun else { return cursor }
            for character in text {
                guard stop.requested == nil else { break }
                device.typeCharacter(String(character))
            }
        case .zoom, .screenshot, .askUser, .done: break
        }
        return cursor
    }
}
