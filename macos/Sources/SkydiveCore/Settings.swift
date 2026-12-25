import Foundation

/// Everything the person has chosen. One file on disk, one owner
/// (`SettingsStore`); every surface reads this and nothing else keeps a copy.
public struct AppSettings: Codable, Equatable {
    public static let currentSchema = 2

    public var schemaVersion = AppSettings.currentSchema

    public var maxSeconds = 120.0
    public var countdownSeconds = 3.0
    /// Let the model press keys, not only move and click.
    public var allowKeyboard = true
    /// Keep every frame sent to the model next to the run's trace. Useful for
    /// a bug report; off by default because the frames show your screen.
    public var saveFrames = false

    /// A token-protected control endpoint on this Mac only, for scripts.
    public var localControlEnabled = false
    public var localControlPort = 8897

    public var recentObjectives: [String] = []

    public init() {}

    private enum CodingKeys: String, CodingKey {
        case schemaVersion, maxSeconds, countdownSeconds, allowKeyboard
        case saveFrames, localControlEnabled, localControlPort, recentObjectives
    }

    // Missing keys take their defaults, so older files keep loading.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = AppSettings()
        maxSeconds = try c.decodeIfPresent(Double.self, forKey: .maxSeconds) ?? d.maxSeconds
        countdownSeconds = try c.decodeIfPresent(Double.self, forKey: .countdownSeconds) ?? d.countdownSeconds
        allowKeyboard = try c.decodeIfPresent(Bool.self, forKey: .allowKeyboard) ?? d.allowKeyboard
        saveFrames = try c.decodeIfPresent(Bool.self, forKey: .saveFrames) ?? d.saveFrames
        localControlEnabled = try c.decodeIfPresent(Bool.self, forKey: .localControlEnabled) ?? d.localControlEnabled
        localControlPort = try c.decodeIfPresent(Int.self, forKey: .localControlPort) ?? d.localControlPort
        recentObjectives = try c.decodeIfPresent([String].self, forKey: .recentObjectives) ?? d.recentObjectives
    }

    public mutating func remember(objective: String, limit: Int = 8) {
        let text = objective.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        recentObjectives.removeAll { $0 == text }
        recentObjectives.insert(text, at: 0)
        if recentObjectives.count > limit { recentObjectives.removeLast(recentObjectives.count - limit) }
    }

    /// The run configuration these settings produce for one objective.
    public func runConfig(objective: String, dryRun: Bool) -> RunConfig {
        var cfg = RunConfig(objective: objective)
        cfg.maxSeconds = maxSeconds
        cfg.countdownSeconds = countdownSeconds
        cfg.allowKeyboard = allowKeyboard
        cfg.dryRun = dryRun
        return cfg
    }
}

/// Where the app keeps its files.
public struct AppPaths {
    public var root: URL

    public init(root: URL) { self.root = root }

    public static func standard() -> AppPaths {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return AppPaths(root: base.appendingPathComponent("OpenSkydive", isDirectory: true))
    }

    public var settings: URL { root.appendingPathComponent("settings.json") }
    public var controlToken: URL { root.appendingPathComponent("control.token") }
    public var runs: URL { root.appendingPathComponent("runs", isDirectory: true) }

    public func newRunDirectory(at date: Date = Date()) -> URL {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        return runs.appendingPathComponent(f.string(from: date), isDirectory: true)
    }
}

public final class SettingsStore {
    public let url: URL

    public init(url: URL) { self.url = url }

    /// The saved settings, or defaults when there is no readable file.
    public func load() -> AppSettings {
        guard let data = try? Data(contentsOf: url),
              let settings = try? JSONDecoder().decode(AppSettings.self, from: data) else {
            return AppSettings()
        }
        return settings
    }

    public func save(_ settings: AppSettings) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(settings).write(to: url, options: .atomic)
    }
}
