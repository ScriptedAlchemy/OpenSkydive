import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        AppModel.shared.bootstrap()
    }

    // Closing the window leaves the menu bar item; the app keeps running.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    // Quitting while in control: stop first, so no key or button stays held.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let waiting = AppModel.shared.stopBeforeQuitting {
            sender.reply(toApplicationShouldTerminate: true)
        }
        return waiting ? .terminateLater : .terminateNow
    }

    func applicationWillTerminate(_ notification: Notification) {
        AppModel.shared.shutdown()
    }
}

@main
struct OpenSkydiveApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = AppModel.shared

    var body: some Scene {
        Window("OpenSkydive", id: "main") {
            RootView().environment(model)
        }
        .defaultSize(width: 920, height: 640)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandMenu("Run") {
                Button("Start") { model.start() }
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(model.run.isActive)
                Button("Stop") { model.stop() }
                    .keyboardShortcut(".", modifiers: .command)
                    .disabled(!model.run.isActive)
            }
        }

        MenuBarExtra {
            MenuBarContent().environment(model)
        } label: {
            Image(systemName: model.run.isActive ? "record.circle.fill" : "cursorarrow.motionlines")
        }
    }
}

struct MenuBarContent: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow

    private var statusLine: String {
        switch model.run.phase {
        case .idle: return "Ready"
        case .connecting: return "Connecting to the model"
        case .countdown: return "About to take control"
        case .running: return model.run.dryRun ? "Watching only" : "In control"
        case .finished(let reason): return reason.message
        }
    }

    var body: some View {
        Text(statusLine)
        if model.run.isActive {
            Button("Stop") { model.stop() }
        }
        Divider()
        Button("Open OpenSkydive") {
            openWindow(id: "main")
            NSApp.activate(ignoringOtherApps: true)
        }
        Button("Quit OpenSkydive") { NSApp.terminate(nil) }
            .keyboardShortcut("q")
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        NavigationSplitView {
            List(selection: $model.pane) {
                ForEach(Pane.allCases) { pane in
                    Label(pane.title, systemImage: pane.symbol).tag(pane)
                }
            }
            .navigationSplitViewColumnWidth(min: 170, ideal: 190, max: 240)
            .safeAreaInset(edge: .bottom) { SidebarStatus().padding(12) }
        } detail: {
            Group {
                switch model.pane ?? .run {
                case .run: RunView()
                case .models: ModelsView()
                case .permissions: PermissionsView()
                case .activity: ActivityView()
                case .settings: SettingsView()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        }
        .frame(minWidth: 820, minHeight: 540)
    }
}

/// The three things that have to be true before the app can act.
struct SidebarStatus: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            StatusDot(level: model.permissions.screenRecording ? .good : .bad, text: "Screen Recording")
            StatusDot(level: model.permissions.accessibility ? .good : .bad, text: "Accessibility")
            switch model.connection {
            case .ready: StatusDot(level: .good, text: "Model connected")
            case .checking: StatusDot(level: .pending, text: "Checking model")
            case .failed: StatusDot(level: .bad, text: "Model not reachable")
            case .unknown: StatusDot(level: .off, text: "Model not checked")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
