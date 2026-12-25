import Foundation
import Network
import Security

/// A small HTTP control surface for scripts, on this Mac only.
///
/// Off unless the person turns it on. It listens on the loopback address and
/// every request must carry the token (header `X-Skydive-Token`), because
/// status can include the current objective. Scripts cannot start a run.
final class ControlServer {
    struct Request {
        var method: String
        var path: String
        var headers: [String: String]
        var body: Data
    }

    struct Response {
        var status: Int
        var contentType: String
        var body: Data

        static func json(_ object: [String: Any], status: Int = 200) -> Response {
            let data = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data("{}".utf8)
            return Response(status: status, contentType: "application/json", body: data)
        }
    }

    typealias Handler = (Request) async -> Response

    private static let maxRequestBytes = 1 << 20

    private let port: UInt16
    private let token: String
    private let handler: Handler
    private let queue = DispatchQueue(label: "openskydive.control")
    private var listener: NWListener?

    init(port: UInt16, token: String, handler: @escaping Handler) {
        self.port = port
        self.token = token
        self.handler = handler
    }

    /// Reads the token file, creating it (readable only by this user) if needed.
    static func loadOrCreateToken(at url: URL) throws -> String {
        if let existing = try? String(contentsOf: url, encoding: .utf8) {
            let token = existing.trimmingCharacters(in: .whitespacesAndNewlines)
            if token.count >= 16 { return token }
        }
        var bytes = [UInt8](repeating: 0, count: 24)
        guard SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) == errSecSuccess else {
            throw CocoaError(.fileWriteUnknown)
        }
        let token = bytes.map { String(format: "%02x", $0) }.joined()
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: url.path, contents: Data((token + "\n").utf8),
                                       attributes: [.posixPermissions: 0o600])
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        return token
    }

    func start() throws {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else { throw CocoaError(.featureUnsupported) }
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        parameters.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: nwPort)
        let listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] connection in
            self?.accept(connection)
        }
        listener.start(queue: queue)
        self.listener = listener
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    private func accept(_ connection: NWConnection) {
        connection.start(queue: queue)
        read(connection, buffer: Data())
    }

    private func read(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) { [weak self] data, _, isComplete, error in
            guard let self else { connection.cancel(); return }
            var buffer = buffer
            if let data { buffer.append(data) }
            if buffer.count > Self.maxRequestBytes {
                self.send(.json(["error": "request too large"], status: 413), on: connection)
                return
            }
            switch Self.parse(buffer) {
            case .request(let request):
                self.dispatch(request, on: connection)
            case .malformed:
                self.send(.json(["error": "bad request"], status: 400), on: connection)
            case .incomplete:
                if isComplete || error != nil {
                    connection.cancel()
                } else {
                    self.read(connection, buffer: buffer)
                }
            }
        }
    }

    private enum Parsed {
        case incomplete
        case malformed
        case request(Request)
    }

    private static func parse(_ buffer: Data) -> Parsed {
        guard let headerEnd = buffer.range(of: Data("\r\n\r\n".utf8)) else { return .incomplete }
        guard let head = String(data: buffer[buffer.startIndex..<headerEnd.lowerBound], encoding: .utf8) else {
            return .malformed
        }
        var lines = head.components(separatedBy: "\r\n")
        let requestLine = lines.removeFirst().split(separator: " ")
        guard requestLine.count >= 2 else { return .malformed }
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let length = Int(headers["content-length"] ?? "0") ?? 0
        guard length >= 0, length <= maxRequestBytes else { return .malformed }
        let bodyStart = headerEnd.upperBound
        guard buffer.count - bodyStart >= length else { return .incomplete }
        let path = String(requestLine[1].split(separator: "?", maxSplits: 1).first ?? "")
        return .request(Request(method: String(requestLine[0]).uppercased(), path: path, headers: headers,
                                body: Data(buffer[bodyStart..<(bodyStart + length)])))
    }

    private func dispatch(_ request: Request, on connection: NWConnection) {
        guard request.headers["x-skydive-token"] == token else {
            send(.json(["error": "missing or wrong X-Skydive-Token"], status: 401), on: connection)
            return
        }
        let handler = self.handler
        Task {
            let response = await handler(request)
            self.send(response, on: connection)
        }
    }

    private static let reasons = [200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
                                  409: "Conflict", 413: "Payload Too Large", 500: "Internal Server Error"]

    private func send(_ response: Response, on connection: NWConnection) {
        let reason = Self.reasons[response.status] ?? "OK"
        var data = Data("""
            HTTP/1.1 \(response.status) \(reason)\r
            Content-Type: \(response.contentType)\r
            Content-Length: \(response.body.count)\r
            Connection: close\r
            \r

            """.utf8)
        data.append(response.body)
        connection.send(content: data, completion: .contentProcessed { _ in connection.cancel() })
    }
}
