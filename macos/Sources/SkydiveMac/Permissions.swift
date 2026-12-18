import AppKit
import ApplicationServices
import CoreGraphics

/// The two privacy permissions the app needs. macOS owns these facts; the app
/// only ever reads them fresh, it never remembers an answer.
public struct PermissionStatus: Equatable {
    /// Screen & System Audio Recording: without it captures show only the wallpaper.
    public var screenRecording: Bool
    /// Accessibility: needed to move the pointer and press keys.
    public var accessibility: Bool

    public init(screenRecording: Bool, accessibility: Bool) {
        self.screenRecording = screenRecording
        self.accessibility = accessibility
    }

    public var all: Bool { screenRecording && accessibility }
}

public enum PrivacyPane {
    case screenRecording
    case accessibility

    var url: URL {
        switch self {
        case .screenRecording:
            return URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!
        case .accessibility:
            return URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
        }
    }
}

public enum Permissions {
    public static func status() -> PermissionStatus {
        PermissionStatus(screenRecording: CGPreflightScreenCaptureAccess(), accessibility: AXIsProcessTrusted())
    }

    /// Shows the system prompt the first time and adds the app to the list in
    /// System Settings. Does nothing visible after that.
    public static func requestScreenRecording() {
        _ = CGRequestScreenCaptureAccess()
    }

    public static func requestAccessibility() {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
    }

    public static func openSettings(_ pane: PrivacyPane) {
        NSWorkspace.shared.open(pane.url)
    }
}
