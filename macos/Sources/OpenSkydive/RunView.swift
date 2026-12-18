import SkydiveCore
import SwiftUI

struct RunView: View {
    @Environment(AppModel.self) private var model
    @FocusState private var goalFocused: Bool

    private var ready: Bool { model.permissions.all && model.connection.isReady }

    var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack(spacing: 14) {
                    MarkShape().fill(Brand.orange).frame(width: 40, height: 40)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("OpenSkydive").font(.title.weight(.semibold))
                        Text("Real-time computer use, on open models you run yourself.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }

                if !ready { SetupChecklist() }

                Card {
                    VStack(alignment: .leading, spacing: 12) {
                        TextField("What should it do?", text: $model.goalDraft, axis: .vertical)
                            .textFieldStyle(.plain)
                            .font(.title3)
                            .lineLimit(1...4)
                            .focused($goalFocused)
                            .onSubmit { model.start() }
                        Divider()
                        HStack(spacing: 12) {
                            Toggle("Watch only", isOn: $model.watchOnly)
                                .toggleStyle(.checkbox)
                                .help("Shows what the model would do without touching the mouse or keyboard.")
                            if !model.settings.recentObjectives.isEmpty {
                                Menu("Recent") {
                                    ForEach(model.settings.recentObjectives, id: \.self) { text in
                                        Button(text) { model.goalDraft = text }
                                    }
                                }
                                .fixedSize()
                            }
                            Spacer()
                            if model.run.isActive {
                                Button(role: .destructive) { model.stop() } label: {
                                    Label("Stop", systemImage: "stop.fill")
                                }
                                .controlSize(.large)
                            } else {
                                Button { model.start() } label: {
                                    Label(model.watchOnly ? "Watch" : "Start", systemImage: "play.fill")
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(Brand.orange)
                                .controlSize(.large)
                                .disabled(model.goalDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        }
                        if let notice = model.notice {
                            Label(notice, systemImage: "exclamationmark.triangle.fill")
                                .font(.callout)
                                .foregroundStyle(Brand.warn)
                        }
                    }
                }

                if model.run.phase != .idle { RunStatusCard() }

                Text("Supervised use only. While it is in control, moving the mouse or pressing any key hands control straight back to you. This is a pre-alpha model: it can click the wrong thing, so try it where a wrong click is harmless.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(24)
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .onAppear { goalFocused = true }
    }
}

/// What still has to be done before the first run, with the button that does it.
struct SetupChecklist: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Card {
            VStack(alignment: .leading, spacing: 12) {
                Text("Finish setting up").font(.headline)
                row(done: model.permissions.screenRecording, title: "Let it see the screen",
                    detail: "Screen Recording permission.") {
                    Button("Allow…") { model.requestScreenRecording() }
                }
                row(done: model.permissions.accessibility, title: "Let it move the pointer and type",
                    detail: "Accessibility permission.") {
                    Button("Allow…") { model.requestAccessibility() }
                }
                row(done: model.connection.isReady, title: "Connect a model", detail: connectionDetail) {
                    Button("Check") { model.checkConnection() }
                    Button("Set up…") { model.pane = .models }
                }
            }
        }
    }

    private var connectionDetail: String {
        switch model.connection {
        case .ready: return "Connected."
        case .checking: return "Checking \(model.settings.motorURL)"
        case .failed: return "Nothing answered at \(model.settings.motorURL)"
        case .unknown: return model.settings.motorURL
        }
    }

    private func row<Actions: View>(done: Bool, title: String, detail: String,
                                    @ViewBuilder actions: () -> Actions) -> some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: done ? "checkmark.circle.fill" : "circle")
                .foregroundStyle(done ? Brand.good : Color.secondary)
                .font(.title3)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                Text(detail).font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            if !done { actions() }
        }
    }
}

/// The current run, or the one that just ended.
struct RunStatusCard: View {
    @Environment(AppModel.self) private var model

    private var title: String {
        switch model.run.phase {
        case .idle: return ""
        case .connecting: return "Connecting to the model"
        case .countdown(let remaining): return "Taking control in \(Int(remaining.rounded(.up)))"
        case .running: return model.run.dryRun ? "Watching only" : "In control"
        case .finished(let reason): return reason.message
        }
    }

    private var failed: Bool {
        if case .finished(let reason) = model.run.phase { return reason.isFailure }
        return false
    }

    var body: some View {
        let run = model.run
        Card {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    if run.isActive { ProgressView().controlSize(.small) }
                    Text(title).font(.headline).foregroundStyle(failed ? Color.red : Color.primary)
                    Spacer()
                    if !run.isActive && model.lastRunDirectory != nil {
                        Button("Show Trace") { model.revealLastRun() }.controlSize(.small)
                    }
                }
                Text(run.objective).foregroundStyle(.secondary).lineLimit(2)
                HStack(spacing: 22) {
                    metric("Steps", "\(run.steps)")
                    metric("Time", String(format: "%.1f s", run.seconds))
                    metric("Decisions", String(format: "%.1f /s", run.stepsPerSecond))
                    metric("Model reply", String(format: "%.0f ms", run.isActive ? run.lastLatencyMs : run.latencyP50Ms))
                }
                if !run.lastThought.isEmpty {
                    Text(run.lastThought)
                        .font(.callout)
                        .italic()
                        .foregroundStyle(.secondary)
                        .lineLimit(3)
                }
            }
        }
    }

    private func metric(_ name: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(value).font(.system(.body, design: .rounded).monospacedDigit().weight(.medium))
            Text(name).font(.caption).foregroundStyle(.secondary)
        }
    }
}
