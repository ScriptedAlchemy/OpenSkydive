import Foundation
import SkydiveCore
import SkydiveMac

// Uses generated fixtures and a recording device. Never request desktop permissions.
var failures = 0
var checks = 0

func check(_ ok: Bool, _ label: String, line: Int = #line) {
    checks += 1
    if !ok {
        failures += 1
        print("FAIL line \(line): \(label)")
    }
}

final class TestDesktop: Desktop, InputDevice {
    let name = "synthetic"
    var input: InputDevice { self }
    var cursor = (0, 0)
    var events: [String] = []
    var captures: [PixelRect?] = []
    var onInput: (() -> Void)?
    func cursorPosition() -> (x: Int, y: Int) { cursor }
    func screenSize() -> (width: Int, height: Int) { (1440, 900) }
    func capture(crop: PixelRect?) async throws -> CapturedFrame {
        captures.append(crop)
        let g = try FrameGeometry(width: crop?.width ?? 1600, height: crop?.height ?? 1000,
                                  capture: (2880, 1800), screen: screenSize(), crop: crop)
        return CapturedFrame(jpeg: Data([UInt8(captures.count)]), geometry: g, cursor: cursor)
    }
    func moveTo(x: Int, y: Int) { cursor = (x, y); events.append("move"); onInput?() }
    func button(_ name: String, down: Bool) { events.append("\(name) \(down)"); onInput?() }
    func key(_ name: String, down: Bool) { events.append("\(name) \(down)"); onInput?() }
    func typeCharacter(_ text: String) { events.append(text); onInput?() }
    func scroll(clicks: Int) { events.append("scroll \(clicks)") }
}

final class TestClient: VisionService {
    let actions: [VisionAction]
    var onReply: (() async throws -> Void)?
    var calls = 0
    var checked = false
    init(_ actions: [VisionAction]) { self.actions = actions }
    func checkModel() async throws { checked = true }
    func next(frame: CapturedFrame, objective: String, history: [String], allowKeyboard: Bool) async throws -> VisionAction {
        guard checked, history == actions.prefix(calls).map(\.summary),
              frame.jpeg == Data([UInt8(calls + 1)]), calls < actions.count else {
            throw VisionError("Unexpected history, stale frame or extra call.")
        }
        try await onReply?()
        defer { calls += 1 }
        return actions[calls]
    }
}

func run(_ actions: [VisionAction], dry: Bool = false, keyboard: Bool = true, monitor: Bool = true,
         seconds: Double = 5, steps: Int = 10,
         setup: (TestDesktop, TestClient, StopSignal) -> Void = { _, _, _ in }) async -> (RunResult, TestDesktop) {
    let desktop = TestDesktop()
    let client = TestClient(actions)
    let stop = StopSignal()
    setup(desktop, client, stop)
    var cfg = RunConfig(objective: "Synthetic test")
    cfg.countdownSeconds = 0
    cfg.settleSeconds = 0
    cfg.maxSteps = steps
    cfg.maxSeconds = seconds
    cfg.dryRun = dry
    cfg.allowKeyboard = keyboard
    var snapshot = RunSnapshot()
    let runner = SessionRunner(desktop: desktop, client: client, config: cfg, stop: stop, startMonitor: { monitor }) {
        snapshot.apply($0)
    }
    let result = await runner.run()
    check(snapshot.phase == .finished(result.reason) && snapshot.steps == result.steps, "final status matches run")
    return (result, desktop)
}

do {
    let frame = try ChromeFixture.cases[1].frame()
    let g = frame.geometry
    check(g.width == 1600 && g.height == 1000 && frame.jpeg.starts(with: [255, 216]), "Retina JPEG preserves aspect")
    check(try g.point(x: 800, y: 500) == (720, 450), "Retina center")
    check(try g.point(x: 1599, y: 999) == (1439, 899), "last pixel")
    let crop = try g.crop(PixelRect(x: 100, y: 50, width: 300, height: 200))
    check(crop == PixelRect(x: 180, y: 90, width: 540, height: 360), "crop converted to source pixels")
    let cropped = try ChromeFixture.cases[2].frame()
    check(try cropped.geometry.point(x: 240, y: 132) == (184, 116), "crop origin and Retina scale")
    check(try cropped.geometry.crop(PixelRect(x: 10, y: 20, width: 40, height: 45)) ==
          PixelRect(x: 138, y: 120, width: 40, height: 45), "nested crop")
    func parse(_ name: String, _ json: String, keyboard: Bool = true) -> VisionAction? {
        try? VisionAction.parse(name: name, arguments: json, frame: g, allowKeyboard: keyboard)
    }
    check(parse("click", #"{"x":0,"y":1}"#) == .click(0, 1), "integer coordinates")
    for bad in [#"{"x":-1,"y":10}"#, #"{"x":1600,"y":1}"#, #"{"x":1,"y":1000}"#,
                #"{"x":true,"y":2}"#, #"{"x":1.5,"y":3}"#, #"{"x":"1","y":3}"#,
                #"{"x":0,"y":1,"extra":1}"#, #"{"x":1}"#, "[]", "not json"] {
        check(parse("click", bad) == nil, "reject malformed coordinate \(bad)")
    }
    check(parse("zoom", #"{"x":1,"y":1,"width":9223372036854775807,"height":100}"#) == nil, "crop overflow")
    check(parse("scroll", #"{"x":1,"y":1,"ticks":11}"#) == nil, "scroll limit")
    check(parse("key", #"{"key":"cmd+r"}"#) == .key("cmd+r"), "allowed shortcut")
    check(parse("key", #"{"key":"cmd+r"}"#, keyboard: false) == nil, "keyboard disabled")
    check(parse("key", #"{"key":"cmd+q"}"#) == nil, "unknown shortcut")
    check(parse("type_text", #"{"text":"a\nb"}"#) == nil, "no embedded return")
    check(parse("run_shell", "{}") == nil, "unknown tool")
    let payload = try VisionClient.payload(frame: frame, objective: "Reload", history: [], allowKeyboard: false)
    let body = try JSONSerialization.jsonObject(with: payload) as! [String: Any]
    check(body["model"] as? String == VisionClient.model && body["tool_choice"] as? String == "auto", "pinned model")
    check(!String(decoding: payload, as: UTF8.self).contains("type_text"), "keyboard tools omitted")
    let fn = ["name":"click","arguments":#"{"x":10,"y":20}"#]
    let call: [String: Any] = ["type":"function","function":fn]
    func response(_ calls: [[String: Any]], model: String = VisionClient.model, finish: String = "tool_calls") -> VisionAction? {
        let choice: [String: Any] = ["finish_reason":finish,"message":["tool_calls":calls]]
        let data = try! JSONSerialization.data(withJSONObject: ["model":model,"choices":[choice]])
        return try? VisionClient.parse(data, geometry: g, allowKeyboard: true)
    }
    check(response([call]) == .click(10, 20), "one tool call")
    check(response([call,call]) == nil && response([]) == nil, "no missing or multiple actions")
    check(response([call], model: "other") == nil, "reject another model")
    check(response([call], finish: "length") == nil, "reject truncation")
    check(response([], finish: "stop") == .askUser, "abstention stops safely")

    let (done, d) = await run([.zoom(crop), .click(188,142), .done])
    check(done.reason == .modelDone && d.captures == [nil, crop, nil], "full image after crop click")
    check(d.events == ["move","LMB true","LMB false"] && d.cursor == (184,116), "input in logical points")
    let (watch, w) = await run([.click(1,1), .type("abc"), .key("cmd+r"), .scroll(1,1,1), .done], dry: true, monitor: false)
    check(watch.reason == .modelDone && w.events.isEmpty, "Watch only emits no events")
    let (_, k) = await run([.type("abc"), .key("enter"), .done], keyboard: false)
    check(k.events.isEmpty, "keyboard disabled at executor")
    let (refusal, refused) = await run([.click(1,1)], monitor: false)
    check(refusal.reason.isFailure && refused.captures.isEmpty && refused.events.isEmpty, "fail closed without takeover")
    let (handoff, h) = await run([.askUser])
    check(handoff.reason == .approvalRequired && h.events.isEmpty, "approval ends run")
    let (cancel, c) = await run([.click(20,20)]) { _, client, stop in
        client.onReply = { stop.request(.userStop); stop.request(.humanInput) }
    }
    check(cancel.reason == .userStop && c.events.isEmpty, "first stop wins over late reply")
    let (takeover, m) = await run([.click(20,20)]) { desktop, client, _ in
        client.onReply = { desktop.cursor = (25, 25) }
    }
    check(takeover.reason == .humanInput && m.events.isEmpty, "takeover while waiting")
    let (interrupted, i) = await run([.key("cmd+r")]) { desktop, _, stop in
        desktop.onInput = { stop.request(.humanInput) }
    }
    check(interrupted.reason == .humanInput && i.events == ["cmd true","cmd false"], "modifier released on stop")
    let (limit, l) = await run([.click(20,20)], seconds: 0.01) { _, client, _ in
        client.onReply = { try await Task.sleep(for: .milliseconds(50)) }
    }
    check(limit.reason == .timeLimit && l.events.isEmpty, "no late action past time limit")
    let (bounded, b) = await run([.screenshot], steps: 1)
    check(bounded.reason == .stepLimit && b.events.isEmpty, "step limit")
    let (malformed, e) = await run([.click(1,1)]) { _, client, _ in
        client.onReply = { throw VisionError("Invalid", invalidTool: true) }
    }
    check(malformed.reason == .parseErrors && malformed.parseErrors == 1 && e.events.isEmpty, "invalid tool stops")
    let settings = try JSONDecoder().decode(AppSettings.self, from: Data(#"{"motorURL":"http://invalid","allowKeyboard":false}"#.utf8))
    check(!settings.allowKeyboard && !settings.saveFrames && !settings.localControlEnabled, "preserve safety settings")
    check(!String(decoding: try JSONEncoder().encode(settings), as: UTF8.self).contains("motorURL"), "ignore old endpoint")
    check(TraceWriter.record(for: .frame(step: 0, jpeg: frame.jpeg)) == nil, "no screenshot in trace")
    if CommandLine.arguments.contains("--local-vision") {
        let client = VisionClient()
        try await client.checkModel()
        for fixture in ChromeFixture.cases {
            try await fixture.verify(client: client)
            checks += 1
        }
    }
} catch {
    check(false, String(describing: error))
}
print("skydive-selftest: \(checks) checks, \(failures) failures")
exit(failures == 0 ? 0 : 1)
