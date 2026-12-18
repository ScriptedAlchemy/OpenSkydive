import SkydiveCore
import SwiftUI

// MARK: - Permissions

struct PermissionsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                PaneHeader(
                    title: "Permissions",
                    subtitle: "macOS asks you to allow two things before any app can see the screen or control the pointer. You can take either back at any time in System Settings.")

                permission(
                    granted: model.permissions.screenRecording,
                    symbol: "rectangle.dashed.badge.record",
                    title: "Screen Recording",
                    why: "Lets the model see the screen. Frames are sent only to the model address you set under Models.",
                    action: { model.requestScreenRecording() })

                permission(
                    granted: model.permissions.accessibility,
                    symbol: "cursorarrow.click.2",
                    title: "Accessibility",
                    why: "Lets the model move the pointer, click and type. Not needed for Watch only.",
                    action: { model.requestAccessibility() })

                Card {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("If a switch is on but still shows as missing here").font(.headline)
                        Text("macOS applies Screen Recording the next time the app starts.")
                            .font(.callout).foregroundStyle(.secondary)
                        Button("Quit and Reopen") { model.relaunch() }
                    }
                }
            }
            .padding(24)
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func permission(granted: Bool, symbol: String, title: String, why: String,
                            action: @escaping () -> Void) -> some View {
        Card {
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: symbol).font(.title2).foregroundStyle(Brand.orange).frame(width: 32)
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.headline)
                    Text(why).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                if granted {
                    StatusDot(level: .good, text: "Allowed")
                } else {
                    Button("Allow…", action: action).buttonStyle(.borderedProminent).tint(Brand.orange)
                }
            }
        }
    }
}

// MARK: - Activity

struct ActivityView: View {
    @Environment(AppModel.self) private var model
    @State private var captureError: String?

    private static let previewSize = CGSize(width: 416, height: 234)   // 16:9, like the frame

    var body: some View {
        // Like every other pane, this one scrolls. A pane that instead grows to
        // fill the detail column makes the split view lay itself out far taller
        // than the window.
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                PaneHeader(
                    title: "Activity",
                    subtitle: "What the model sees, and what it decided. The picture is exactly the frame that is sent: this app's own windows are left out of it.")

                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 8) {
                        preview
                        Button("Capture a Frame Now") {
                            Task { captureError = await model.capturePreview() }
                        }
                        .disabled(model.run.isActive)
                        if let captureError {
                            Text(captureError).font(.callout).foregroundStyle(Brand.warn)
                                .frame(width: Self.previewSize.width, alignment: .leading)
                        }
                    }
                    log
                }
            }
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var preview: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 8).fill(.quaternary)
            if let image = model.framePreview {
                Image(nsImage: image).resizable()
            } else {
                Text("No frame yet").foregroundStyle(.secondary)
            }
        }
        .frame(width: Self.previewSize.width, height: Self.previewSize.height)
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private var log: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 8) {
                    ForEach(model.run.log) { line in
                        LogRow(line: line).id(line.id)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .onChange(of: model.run.log.last?.id) { _, last in
                if let last { proxy.scrollTo(last, anchor: .bottom) }
            }
        }
        .frame(minWidth: 220, maxWidth: .infinity)
        .frame(height: 420)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(.separator.opacity(0.6)))
        .overlay {
            if model.run.log.isEmpty {
                Text("Thoughts and actions from the next run appear here.")
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding()
            }
        }
    }
}

struct LogRow: View {
    var line: RunSnapshot.LogLine

    private var symbol: String {
        switch line.kind {
        case .thought: return "bubble.left"
        case .action: return "cursorarrow.rays"
        case .problem: return "exclamationmark.triangle"
        case .status: return "flag"
        }
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: symbol)
                .foregroundStyle(line.kind == .problem ? Color.red : Color.secondary)
                .frame(width: 16)
            Text(line.text)
                .font(line.kind == .action ? .system(.callout, design: .monospaced) : .callout)
                .foregroundStyle(line.kind == .thought ? Color.primary : Color.secondary)
                .textSelection(.enabled)
        }
    }
}

// MARK: - Settings

struct SettingsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section("Safety") {
                Toggle("Hand control back when I touch the mouse or keyboard", isOn: $model.settings.stopOnHumanInput)
                Toggle("Let the model use the keyboard", isOn: $model.settings.allowKeyboard)
                Stepper(value: $model.settings.maxSeconds, in: 10...1800, step: 10) {
                    Text("Stop after \(Int(model.settings.maxSeconds)) seconds")
                }
                Stepper(value: $model.settings.countdownSeconds, in: 0...10, step: 1) {
                    Text("Count down \(Int(model.settings.countdownSeconds)) seconds before taking control")
                }
            }

            Section("Model behaviour") {
                Toggle("Send Ctrl shortcuts as Command", isOn: $model.settings.ctrlAsCommand)
                Text("The model learned shortcuts such as Ctrl+S on Linux. On a Mac those are Command+S.")
                    .font(.callout).foregroundStyle(.secondary)
                Toggle("Actions only, no written thoughts", isOn: $model.settings.actionOnly)
                Text("Faster, but the model can no longer say when it is finished, so runs end on the time limit or when it goes idle.")
                    .font(.callout).foregroundStyle(.secondary)
            }

            Section("Control from scripts") {
                Toggle("Allow local control on this Mac", isOn: $model.settings.localControlEnabled)
                Text("Opens a control address on this Mac only, protected by a token. Anything that can read the token can start a run, so leave this off unless you use it.")
                    .font(.callout).foregroundStyle(.secondary)
                if model.settings.localControlEnabled {
                    LabeledContent("Port") {
                        TextField("", value: $model.settings.localControlPort, format: .number.grouping(.never))
                            .frame(width: 80)
                    }
                    LabeledContent("Status") { Text(model.controlStatus) }
                    LabeledContent("Token file") {
                        Text(model.paths.controlToken.path).font(.system(.callout, design: .monospaced))
                            .textSelection(.enabled)
                    }
                }
            }

            Section("Files") {
                Toggle("Keep the frames sent to the model with each run", isOn: $model.settings.saveFrames)
                Text("Every run already keeps a trace of what the model decided. The frames are pictures of your screen, so they are kept only if you turn this on.")
                    .font(.callout).foregroundStyle(.secondary)
                LabeledContent("Runs and settings") {
                    Button("Show in Finder") { NSWorkspace.shared.open(model.paths.root) }
                }
            }
        }
        .formStyle(.grouped)
    }
}
