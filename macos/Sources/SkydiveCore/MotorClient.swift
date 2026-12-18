import Foundation

public struct MotorError: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String) { description = message }
}

public struct MotorHealth {
    public var engine: String
    public var busy: Bool
    public var routerLoaded: Bool
    public var raw: [String: Any]

    public init(engine: String, busy: Bool, routerLoaded: Bool, raw: [String: Any]) {
        self.engine = engine
        self.busy = busy
        self.routerLoaded = routerLoaded
        self.raw = raw
    }
}

public struct MotorReply {
    public var text: String
    public var latencyMs: Double

    public init(text: String, latencyMs: Double) {
        self.text = text
        self.latencyMs = latencyMs
    }
}

/// HTTP client for the OpenSkydive motor server (OpenAI-style chat endpoint).
///
/// The server is stateful: it keeps one episode's frames and actions and
/// expects one client at a time. Call `reset()` when a new episode starts.
public final class MotorClient {
    public let baseURL: URL
    private let session: URLSession

    public init?(urlString: String) {
        var s = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasSuffix("/") { s.removeLast() }
        guard let url = URL(string: s), let scheme = url.scheme, ["http", "https"].contains(scheme), url.host != nil else {
            return nil
        }
        baseURL = url
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 30
        config.httpMaximumConnectionsPerHost = 1
        session = URLSession(configuration: config)
    }

    private func request(_ path: String, method: String, body: Data? = nil, timeout: TimeInterval) async throws -> Data {
        var req = URLRequest(url: baseURL.appendingPathComponent(path))
        req.httpMethod = method
        req.timeoutInterval = timeout
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: req)
        } catch {
            throw MotorError("cannot reach the motor at \(baseURL.absoluteString): \(error.localizedDescription)")
        }
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw MotorError("motor returned HTTP \(code) for \(path)")
        }
        return data
    }

    public func health() async throws -> MotorHealth {
        let data = try await request("health", method: "GET", timeout: 5)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              obj["status"] as? String == "ok" else {
            throw MotorError("the server at \(baseURL.absoluteString) is not an OpenSkydive motor")
        }
        return MotorHealth(
            engine: obj["engine"] as? String ?? "?",
            busy: obj["busy"] as? Bool ?? false,
            routerLoaded: obj["router_loaded"] as? Bool ?? false,
            raw: obj)
    }

    public func reset() async throws {
        let data = try await request("reset", method: "POST", timeout: 10)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              obj["status"] as? String == "ok" else {
            throw MotorError("motor reset failed")
        }
    }

    /// Send the current frame, get the next 200 ms action chunk as raw text.
    public func act(frameJPEG: Data, objective: String, hint: String? = nil, actionOnly: Bool = false) async throws -> MotorReply {
        var content: [[String: Any]] = [[
            "type": "image_url",
            "image_url": ["url": "data:image/jpeg;base64," + frameJPEG.base64EncodedString()],
        ]]
        if let hint, !hint.isEmpty { content.append(["type": "text", "text": hint]) }
        var payload: [String: Any] = [
            "messages": [
                ["role": "system", "content": SystemPrompt.build(objective: objective)],
                ["role": "user", "content": content],
            ],
            "max_tokens": actionOnly ? 64 : 384,
            "stream": false,
        ]
        if actionOnly { payload["action_only"] = true }
        let body = try JSONSerialization.data(withJSONObject: payload)
        let started = Date()
        let data = try await request("v1/chat/completions", method: "POST", body: body, timeout: 30)
        let latency = Date().timeIntervalSince(started) * 1000
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = obj["choices"] as? [[String: Any]],
              let message = choices.first?["message"] as? [String: Any],
              let text = message["content"] as? String else {
            throw MotorError("unexpected response from the motor")
        }
        return MotorReply(text: text.trimmingCharacters(in: .whitespacesAndNewlines), latencyMs: latency)
    }
}
