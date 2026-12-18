import CoreGraphics
import CryptoKit
import Foundation
import SkydiveCore
import SkydiveMac

// Assertions for the app's logic. Runs with the command line tools alone, and
// needs no permissions, screen or model:
//     swift run skydive-selftest
// It also runs the shared conformance vectors (spec/vectors/contract.json),
// which are generated from the Python reference.

var failures = 0
var checks = 0

func check(_ condition: @autoclosure () -> Bool, _ label: String, line: Int = #line) {
    checks += 1
    if !condition() {
        failures += 1
        print("FAIL line \(line): \(label)")
    }
}

func throwsParseError(_ raw: String) -> Bool {
    do { _ = try parseAction(raw); return false } catch { return true }
}

let S = "<|action_start|>", P = "<|action_sep|>", E = "<|action_end|>"

func chunk(_ header: String, _ groups: [String] = [], thought: String = "") -> String {
    let padded = groups + Array(repeating: "", count: 6 - groups.count)
    let prefix = thought.isEmpty ? "" : "<|thought_start|>\(thought)<|thought_end|>"
    return prefix + S + header + padded.map { P + $0 }.joined() + E
}

func action(_ dx: Int, _ dy: Int, _ keys: [[String]], wheel: Int = 0) -> Action {
    Action(dx: dx, dy: dy, wheel: wheel, keys: keys.map { Set($0) })
}

final class FakeDevice: InputDevice {
    var size = (width: 1920, height: 1080)
    var cursor = (x: 960, y: 540)
    var events: [String] = []
    func screenSize() -> (width: Int, height: Int) { size }
    func cursorPosition() -> (x: Int, y: Int) { cursor }
    func moveTo(x: Int, y: Int) { cursor = (x, y); events.append("move \(x) \(y)") }
    func button(_ name: String, down: Bool) { events.append("button \(name) \(down ? "down" : "up") @\(cursor.x),\(cursor.y)") }
    func key(_ name: String, down: Bool) { events.append("key \(name) \(down ? "down" : "up")") }
    func scroll(clicks: Int) { events.append("scroll \(clicks)") }
}

// --- prompt ---------------------------------------------------------------
let digest = SHA256.hash(data: Data(SystemPrompt.template.utf8)).map { String(format: "%02x", $0) }.joined()
check(digest == SystemPrompt.sha256, "system prompt matches its pinned SHA-256 (got \(digest))")
check(digest == "bddb4adeaf96972efcdfdf26fd3f87a8ba4e4ebaf66b554c92ca2e0cf3e19ba3", "prompt matches the Python harness")
let built = SystemPrompt.build(objective: "  Open   the Files app ")
check(built.hasSuffix("**Overall objective**\nOpen the Files app\n"), "objective is inserted and squashed")
check(!built.contains("<instruction>"), "placeholder is replaced")

// --- parser ---------------------------------------------------------------
do {
    let a = try parseAction(chunk("34 -12 0", ["", " LB", " LB"]))
    check(a.dx == 34 && a.dy == -12 && a.wheel == 0, "click header")
    check(a.keys[0].isEmpty && a.keys[1] == ["LMB"] && a.keys[2] == ["LMB"] && a.keys.count == 6, "click slices")
    check(!a.isNoop, "click is not a no-op")

    let b = try parseAction(chunk("0 0 0", [" Ctrl", " Ctrl S", " Ctrl"], thought: "Save the file."))
    check(b.thought == "Save the file.", "thought extracted")
    check(b.keys[1] == ["ctrl", "s"], "shortcut keys")

    let c = try parseAction(chunk("0 0 -3", [" One", " Enter", " PageDown", " ;", " RShift", " F11"]))
    check(c.keys.map { $0.sorted() } == [["1"], ["enter"], ["pagedown"], [";"], ["shiftright"], ["f11"]], "key names")
    check(c.wheel == -3, "wheel")

    let idle = try parseAction(chunk("0 0 0"))
    check(idle.isNoop, "idle chunk is a no-op")
    let alias = try parseAction(chunk("0 0 0", [" LMB", " lb"]))
    check(alias.keys[1] == ["LMB"], "canonical aliases accepted")
} catch {
    failures += 1
    print("FAIL: valid chunk threw \(error)")
}
for bad in [
    "", "no action here", chunk("0 0"), chunk("0.5 0 0"),
    S + "0 0 0" + String(repeating: P, count: 5) + E,
    S + "0 0 0" + String(repeating: P, count: 7) + E,
    chunk("0 0 0", [" Banana"]), chunk("20000 0 0"), chunk("0 0 500"),
    chunk("0 0 0") + chunk("0 0 0"), chunk("0 0 0") + " trailing",
] {
    check(throwsParseError(bad), "rejects \(bad.prefix(50))")
}

// --- planning -------------------------------------------------------------
check(splitInt(10, 6) == [2, 2, 2, 2, 1, 1] && splitInt(-7, 3) == [-3, -2, -2] && splitInt(5, 0).isEmpty, "splitInt")
let move = planChunk(action(120, -60, []), scaleX: 1.5, scaleY: 1.5)
check(move.mode == .moveOrKey && move.dx.reduce(0, +) == 180 && move.dy.reduce(0, +) == -90, "move scales and spreads")
let click = planChunk(action(60, 0, [[], [], ["LMB"]]), scaleX: 1, scaleY: 1)
check(click.mode == .clickAlign && click.dx[..<3].reduce(0, +) == 60 && Array(click.dx[3...]) == [0, 0, 0], "click finishes move first")
let drag = planChunk(action(60, 30, Array(repeating: ["LMB"], count: 6)), scaleX: 1, scaleY: 1)
check(drag.mode == .dragStart && drag.pressBeforeMove[0], "new drag presses before moving")
let cont = planChunk(action(60, 0, Array(repeating: ["LMB"], count: 6)), scaleX: 1, scaleY: 1, heldMouseAtStart: true)
check(cont.mode == .dragContinue && !cont.pressBeforeMove.contains(true), "drag continues")
let end = planChunk(action(60, 0, [["LMB"], ["LMB"]]), scaleX: 1, scaleY: 1, heldMouseAtStart: true)
check(end.mode == .dragEnd && end.dx[..<2].reduce(0, +) == 60 && Array(end.dx[2...]) == [0, 0, 0, 0], "drag end moves while held")
let aniso = planChunk(action(100, 100, []), scaleX: 2.0, scaleY: 1.25)
check(aniso.dx.reduce(0, +) == 200 && aniso.dy.reduce(0, +) == 125, "anisotropic scale")
check(formatHint(nextStep: "Click  Save", target: (0.25, 0.5), until: "dialog closes")
        == "Next step: Click Save | Target location: (25% from left, 50% from top) | Until: dialog closes", "hint format")
check(thoughtSignalsDone("Terminate the task with success status. DONE"), "DONE thought")
check(thoughtSignalsDone("Cannot find it. FAIL.") && !thoughtSignalsDone("Click the Done button"), "FAIL / not-done thoughts")

// --- executor -------------------------------------------------------------
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0)
    ex.execute(planChunk(action(40, 20, [[], ["LMB"]]), scaleX: 1.5, scaleY: 1.5))
    check(d.events.first { $0.hasPrefix("button LMB down") } == "button LMB down @1020,570", "click lands after the full move")
    check(ex.heldKeys.isEmpty, "click released")
}
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0)
    let stroke = action(60, 0, Array(repeating: ["LMB"], count: 6))
    ex.execute(planChunk(stroke, scaleX: 1, scaleY: 1))
    check(d.events.first == "button LMB down @960,540" && ex.mouseHeld, "drag presses at its origin and holds")
    ex.execute(planChunk(stroke, scaleX: 1, scaleY: 1, heldMouseAtStart: true))
    check(d.events.filter { $0.hasPrefix("button LMB down") }.count == 1, "no re-press mid-drag")
    ex.execute(planChunk(action(0, 0, []), scaleX: 1, scaleY: 1, heldMouseAtStart: true))
    check(!ex.mouseHeld && d.cursor.x == 1080, "drag released at its end point")
}
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0)
    ex.execute(planChunk(action(0, 0, [["ctrl", "s"]]), scaleX: 1, scaleY: 1))
    check(d.events == ["key ctrl down", "key s down", "key s up", "key ctrl up"], "modifier first in, last out")
}
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0)
    ex.execute(planChunk(action(0, 0, [[], [], [], [], [], ["l"]]), scaleX: 1, scaleY: 1))
    ex.execute(planChunk(action(0, 0, [["l"]]), scaleX: 1, scaleY: 1))
    check(d.events.filter { $0 == "key l down" }.count == 2, "repeated letter across chunks is two keystrokes")
}
do {
    let d = FakeDevice()
    d.cursor = (5, 5)
    let ex = ChunkExecutor(device: d, sliceSeconds: 0)
    ex.execute(planChunk(action(-500, -500, []), scaleX: 1, scaleY: 1))
    check(d.cursor == (0, 0), "pointer clamped to the screen")
}
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0, allowKeyboard: false)
    ex.execute(planChunk(action(0, 0, [["a", "LMB"]]), scaleX: 1, scaleY: 1))
    check(!d.events.contains { $0.hasPrefix("key") } && d.events.contains { $0.hasPrefix("button") }, "mouse-only mode drops keys")
}
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0, dryRun: true)
    ex.execute(planChunk(action(50, 50, [["LMB", "a"]], wheel: 3), scaleX: 1, scaleY: 1))
    check(d.events.isEmpty, "dry run sends nothing")
}
do {
    let d = FakeDevice()
    let ex = ChunkExecutor(device: d, sliceSeconds: 0)
    ex.execute(planChunk(action(10, 0, Array(repeating: ["LMB"], count: 6)), scaleX: 1, scaleY: 1))
    ex.abort()
    check(ex.execute(planChunk(action(10, 0, Array(repeating: ["LMB"], count: 6)), scaleX: 1, scaleY: 1, heldMouseAtStart: true)) == false, "abort stops the chunk")
    check(ex.heldKeys.isEmpty && d.events.last == "button LMB up @970,540", "abort releases what was held")
}

// --- catalog --------------------------------------------------------------
let hw = HardwareInfo.current()
check(hw.memoryGB > 1 && !hw.chip.isEmpty, "hardware detected (\(hw.chip), \(Int(hw.memoryGB)) GB)")
let models = ModelCatalog.models(for: hw)
check(models.count == 1 && models[0].runtimes.first?.availability == .available, "catalog offers the remote runtime")

// --- run loop ---------------------------------------------------------------
final class FakeDesktop: Desktop {
    let name = "fake"
    let device = FakeDevice()
    var captures = 0
    var input: InputDevice { device }
    func captureMotorFrame(jpegQuality: Int) async throws -> CapturedFrame {
        captures += 1
        return CapturedFrame(jpeg: Data([0xFF, 0xD8, 0xFF, 0xD9]), screen: device.size, cursor: device.cursor)
    }
}

final class ScriptedMotor: MotorService {
    var replies: [String]
    var resets = 0
    var acts = 0
    var failAt: Int?
    var onAct: ((Int) -> Void)?
    init(_ replies: [String]) { self.replies = replies }
    func health() async throws -> MotorHealth { MotorHealth(engine: "scripted", busy: false, routerLoaded: false, raw: [:]) }
    func reset() async throws { resets += 1 }
    func act(frameJPEG: Data, objective: String, hint: String?, actionOnly: Bool) async throws -> MotorReply {
        let index = acts
        acts += 1
        onAct?(index)
        if failAt == index { throw MotorError("the scripted motor failed on purpose") }
        return MotorReply(text: index < replies.count ? replies[index] : chunk("0 0 0"), latencyMs: 5)
    }
}

struct LoopOutcome {
    var result: RunResult
    var events: [RunEvent]
    var desktop: FakeDesktop
    var motor: ScriptedMotor
    var stop: StopSignal
    var snapshot: RunSnapshot {
        var snap = RunSnapshot()
        for e in events { snap.apply(e) }
        return snap
    }
}

func runLoop(_ replies: [String], configure: (inout RunConfig) -> Void = { _ in },
             setup: (ScriptedMotor, FakeDesktop, StopSignal) -> Void = { _, _, _ in }) async -> LoopOutcome {
    var cfg = RunConfig(objective: "Click the Save button")
    cfg.countdownSeconds = 0
    cfg.sliceSeconds = 0
    cfg.settleSeconds = 0
    configure(&cfg)
    let desktop = FakeDesktop(), motor = ScriptedMotor(replies), stop = StopSignal()
    setup(motor, desktop, stop)
    var events: [RunEvent] = []
    let runner = SessionRunner(desktop: desktop, motor: motor, config: cfg, stop: stop) { events.append($0) }
    let result = await runner.run()
    return LoopOutcome(result: result, events: events, desktop: desktop, motor: motor, stop: stop)
}

let doneThought = "Terminate the task with success status. DONE"
do {
    let o = await runLoop([chunk("40 20 0"), chunk("0 0 0", ["", " LB"]), chunk("0 0 0", thought: doneThought)])
    check(o.result.reason == .modelDone && o.result.steps == 3, "loop stops when the model says it is done")
    check(o.motor.resets == 1 && o.desktop.captures == 3, "one reset, one frame per step")
    check(o.desktop.device.events.contains("button LMB down @1020,570"), "click lands after the scaled move")
    check(o.desktop.device.events.last == "button LMB up @1020,570", "nothing is left held")
    let snap = o.snapshot
    check(snap.phase == .finished(.modelDone) && snap.steps == 3 && snap.lastThought == doneThought, "snapshot is the fold of the events")
    check(snap.log.contains { $0.kind == .thought } && snap.log.contains { $0.kind == .action }, "snapshot keeps thoughts and actions")
    var first = false, last = false
    if case .connecting = o.events.first { first = true }
    if case .stop = o.events.last { last = true }
    check(first && last, "a run's events start with connecting and end with stop")
}
do {
    let o = await runLoop([], configure: { $0.idleStopSteps = 3 })
    check(o.result.reason == .modelIdle && o.result.steps == 3, "idle chunks end the run")
}
do {
    let o = await runLoop([], configure: { $0.maxSteps = 2 })
    check(o.result.reason == .stepLimit && o.result.steps == 2 && o.desktop.captures == 2, "step limit")
}
do {
    let o = await runLoop([chunk("10 0 0"), chunk("10 0 0"), chunk("10 0 0")], setup: { motor, desktop, _ in
        motor.onAct = { index in if index == 1 { desktop.device.cursor = (5, 5) } }
    })
    check(o.result.reason == .humanInput && o.result.steps == 1, "a moved pointer hands control back before the next chunk")
    check(o.desktop.device.cursor == (5, 5), "nothing is injected after the takeover")
}
do {
    let o = await runLoop(Array(repeating: "not an action", count: 9))
    check(o.result.reason == .parseErrors && o.result.parseErrors == 5 && o.result.steps == 0, "unreadable replies end the run")
    check(o.desktop.device.events.isEmpty, "an unreadable reply is never executed")
}
do {
    let o = await runLoop([chunk("40 20 0", ["", " LB", " A"]), chunk("0 0 0", thought: doneThought)], configure: { $0.dryRun = true })
    check(o.result.reason == .modelDone && o.result.steps == 2 && o.desktop.device.events.isEmpty, "watch only injects nothing")
    check(o.snapshot.dryRun, "snapshot knows it was watch only")
}
do {
    let o = await runLoop([chunk("5 0 0"), chunk("5 0 0"), chunk("5 0 0"), chunk("5 0 0")], setup: { motor, _, stop in
        motor.onAct = { index in if index == 2 { stop.request(.userStop) } }
    })
    check(o.result.reason == .userStop && o.result.steps == 2, "a stop wins over the reply that was in flight")
    check(o.stop.request(.humanInput) == false && o.stop.requested == .userStop, "the first stop is the one that counts")
}
do {
    let o = await runLoop([chunk("5 0 0")], setup: { motor, _, _ in motor.failAt = 1 })
    var failed = false
    if case .motorError = o.result.reason { failed = true }
    check(failed && o.result.reason.isFailure && o.result.steps == 1, "a motor failure ends the run as a failure")
}
do {
    let o = await runLoop([chunk("60 0 0", Array(repeating: " LB", count: 6))], configure: { $0.maxSteps = 1 })
    check(o.result.reason == .stepLimit && o.desktop.device.events.last?.hasPrefix("button LMB up") == true, "a stroke in progress is released when the run ends")
}
do {
    let o = await runLoop([chunk("0 0 0", thought: doneThought)], configure: { $0.countdownSeconds = 0.02 })
    var sawCountdown = false, countdownFirst = false
    for e in o.events {
        if case .countdown = e { sawCountdown = true }
        if case .control = e { countdownFirst = sawCountdown }
    }
    check(countdownFirst, "the countdown comes before control")
}

// --- trace ------------------------------------------------------------------
do {
    let stop = TraceWriter.record(for: .stop(reason: .modelDone, steps: 3, seconds: 1.234, parseErrors: 0, latencyP50Ms: 101.26))
    check(stop?["event"] as? String == "stop" && stop?["reason"] as? String == "model_done" && stop?["steps"] as? Int == 3, "stop record")
    check(TraceWriter.record(for: .frame(step: 0, jpeg: Data())) == nil && TraceWriter.record(for: .control) == nil, "frames and phases are not journaled")
    check(StopReason.humanInput.code == "human_input" && StopReason.timeLimit.code == "time_limit" && StopReason.userStop.code == "user_stop", "stop reason names")
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("osd-selftest-\(UUID().uuidString)")
    let o = await runLoop([chunk("40 20 0"), chunk("0 0 0", thought: doneThought)])
    if let writer = try? TraceWriter(directory: dir) {
        for e in o.events { writer.write(e) }
        let lines = ((try? String(contentsOf: writer.url, encoding: .utf8)) ?? "").split(separator: "\n")
        let kinds = lines.compactMap { (try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])?["event"] as? String }
        check(kinds == ["start", "step", "step", "stop"], "trace file is one JSON line per start, step and stop (got \(kinds))")
        let step = (try? JSONSerialization.jsonObject(with: Data(lines[1].utf8))) as? [String: Any]
        check(step?["mode"] as? String == "move_or_key" && step?["dx"] as? Int == 40, "trace uses the contract's mode names")
    } else {
        check(false, "trace writer can be created")
    }
    try? FileManager.default.removeItem(at: dir)
}

// --- settings ---------------------------------------------------------------
do {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("osd-selftest-\(UUID().uuidString)")
    let store = SettingsStore(url: dir.appendingPathComponent("settings.json"))
    check(store.load() == AppSettings(), "defaults when there is no file")
    var settings = AppSettings()
    settings.motorURL = "http://gpu-box:19891"
    settings.remember(objective: " a ")
    settings.remember(objective: "b")
    settings.remember(objective: "a")
    check(settings.recentObjectives == ["a", "b"], "recent objectives are unique, newest first")
    try? store.save(settings)
    check(store.load() == settings, "settings survive a save and load")
    let partial = try? JSONDecoder().decode(AppSettings.self, from: Data(#"{"motorURL":"http://x:2"}"#.utf8))
    check(partial?.motorURL == "http://x:2" && partial?.maxSeconds == 120 && partial?.stopOnHumanInput == true
            && partial?.localControlEnabled == false && partial?.saveFrames == false, "missing keys take their defaults")
    settings.maxSeconds = 30
    settings.actionOnly = true
    let cfg = settings.runConfig(objective: "go", dryRun: true)
    check(cfg.objective == "go" && cfg.dryRun && cfg.maxSeconds == 30 && cfg.actionOnly && cfg.jpegQuality == 78, "settings produce the run configuration")
    try? FileManager.default.removeItem(at: dir)
}

// --- frame ------------------------------------------------------------------
do {
    check(ScreenCapturer.captureSize(points: (1341, 838), nativePixelWidth: 2682) == (2560, 1600), "capture keeps a 16:10 display's shape")
    check(ScreenCapturer.captureSize(points: (1920, 1080), nativePixelWidth: 1920) == (1920, 1080), "capture never upscales")
    check(FrameRenderer.encoderQuality(forHarnessQuality: 78) == 0.52 && FrameRenderer.encoderQuality(forHarnessQuality: 70) == 0.46
            && FrameRenderer.encoderQuality(forHarnessQuality: 85) == 0.61, "JPEG quality mapping at its measured points")
    let low = FrameRenderer.encoderQuality(forHarnessQuality: 1), high = FrameRenderer.encoderQuality(forHarnessQuality: 100)
    check(low >= 0.2 && high <= 0.95 && low < high, "JPEG quality mapping stays in range")

    if let space = CGColorSpace(name: CGColorSpace.sRGB),
       let source = CGContext(data: nil, width: 2560, height: 1600, bitsPerComponent: 8, bytesPerRow: 0,
                              space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) {
        source.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
        source.fill(CGRect(x: 0, y: 0, width: 2560, height: 1600))
        if let image = source.makeImage(), let frame = try? FrameRenderer.motorFrame(from: image, cursorInFrame: (100, 100)) {
            check(frame.width == 1280 && frame.height == 720, "motor frame is 1280x720 whatever the screen's shape")
            var pixels = [UInt8](repeating: 0, count: 1280 * 720 * 4)
            pixels.withUnsafeMutableBytes { buffer in
                if let ctx = CGContext(data: buffer.baseAddress, width: 1280, height: 720, bitsPerComponent: 8, bytesPerRow: 1280 * 4,
                                       space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) {
                    ctx.draw(frame, in: CGRect(x: 0, y: 0, width: 1280, height: 720))
                }
            }
            func isDark(_ x: Int, _ y: Int) -> Bool { let i = (y * 1280 + x) * 4; return pixels[i] < 40 && pixels[i + 1] < 40 && pixels[i + 2] < 45 }
            func isWhite(_ x: Int, _ y: Int) -> Bool { let i = (y * 1280 + x) * 4; return pixels[i] > 240 && pixels[i + 1] > 240 && pixels[i + 2] > 240 }
            check(isDark(100, 100), "the pointer's tip is exactly at the pointer position")
            check(isDark(103, 108) && isWhite(96, 100) && isWhite(300, 300), "the pointer is a dark arrow on the frame, and only there")
            let jpeg = (try? FrameRenderer.jpeg(frame, harnessQuality: 78)) ?? Data()
            check(jpeg.count > 500 && jpeg.prefix(2) == Data([0xFF, 0xD8]), "frame encodes as JPEG")
        } else {
            check(false, "motor frame renders")
        }
    }
}

// --- shared conformance vectors -----------------------------------------------
func vectorsURL() -> URL? {
    let args = CommandLine.arguments
    if let i = args.firstIndex(of: "--vectors"), i + 1 < args.count { return URL(fileURLWithPath: args[i + 1]) }
    let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    for candidate in ["../spec/vectors/contract.json", "spec/vectors/contract.json"] {
        let url = cwd.appendingPathComponent(candidate)
        if FileManager.default.fileExists(atPath: url.path) { return url }
    }
    return nil
}

func sha256Hex(_ text: String) -> String {
    SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
}

if let url = vectorsURL(), let data = try? Data(contentsOf: url),
   let vectors = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
    var mismatches: [String] = []
    var counted = 0
    func note(_ ok: Bool, _ what: @autoclosure () -> String) {
        counted += 1
        if !ok && mismatches.count < 5 { mismatches.append(what()) }
        if !ok && mismatches.count == 5 { mismatches.append("...") }
    }

    note(vectors["system_prompt_sha256"] as? String == SystemPrompt.sha256, "system prompt hash")
    for c in vectors["prompt"] as? [[String: Any]] ?? [] {
        let objective = c["objective"] as? String ?? ""
        note(sha256Hex(SystemPrompt.build(objective: objective)) == c["sha256"] as? String, "prompt for \(objective.debugDescription)")
    }
    for c in vectors["hint"] as? [[String: Any]] ?? [] {
        let t = (c["target"] as? [NSNumber]).map { (x: $0[0].doubleValue, y: $0[1].doubleValue) }
        let got = formatHint(nextStep: c["next_step"] as? String ?? "", target: t, until: c["until"] as? String ?? "")
        note(got == c["text"] as? String, "hint \(got.prefix(60))")
    }
    for c in vectors["done"] as? [[String: Any]] ?? [] {
        let thought = c["thought"] as? String ?? ""
        note(thoughtSignalsDone(thought) == (c["done"] as? Bool ?? false), "done rule for \(thought.debugDescription)")
    }
    var plans = 0
    for c in vectors["parse"] as? [[String: Any]] ?? [] {
        let raw = c["raw"] as? String ?? ""
        guard c["valid"] as? Bool == true else {
            note(throwsParseError(raw), "should not parse: \(raw.debugDescription.prefix(80))")
            continue
        }
        guard let a = try? parseAction(raw) else {
            note(false, "should parse: \(raw.debugDescription.prefix(80))")
            continue
        }
        let same = a.dx == c["dx"] as? Int && a.dy == c["dy"] as? Int && a.wheel == c["wheel"] as? Int
            && a.keys.map({ $0.sorted() }) == c["keys"] as? [[String]] ?? []
            && a.thought == c["thought"] as? String && a.isNoop == c["noop"] as? Bool
            && a.summary == c["summary"] as? String
        note(same, "parsed fields for \(raw.debugDescription.prefix(80))")
        for p in c["plans"] as? [[String: Any]] ?? [] {
            plans += 1
            let got = planChunk(a, scaleX: (p["scale_x"] as? NSNumber)?.doubleValue ?? 1,
                                scaleY: (p["scale_y"] as? NSNumber)?.doubleValue ?? 1,
                                heldMouseAtStart: p["held"] as? Bool ?? false)
            let ok = got.mode.rawValue == p["mode"] as? String && got.dx == p["dx"] as? [Int] ?? [] && got.dy == p["dy"] as? [Int] ?? []
                && got.wheel == p["wheel"] as? [Int] ?? [] && got.pressBeforeMove == p["press_before_move"] as? [Bool] ?? []
            note(ok, "plan (\(p["scale_x"] ?? "?"), \(p["scale_y"] ?? "?"), held \(p["held"] ?? "?")) for \(raw.debugDescription.prefix(80))")
        }
    }
    check(mismatches.isEmpty, "all \(counted) conformance vectors match the reference: \(mismatches.joined(separator: "; "))")
    check(counted > 1000 && plans > 700, "the vectors file is the full one (\(counted) vectors, \(plans) plans)")
} else {
    check(false, "conformance vectors found (pass --vectors <path to spec/vectors/contract.json>)")
}

print(failures == 0 ? "skydive-selftest: all \(checks) checks passed" : "skydive-selftest: \(failures) of \(checks) checks FAILED")
exit(failures == 0 ? 0 : 1)
