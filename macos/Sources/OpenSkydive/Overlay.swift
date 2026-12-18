import AppKit
import SkydiveCore
import SwiftUI

/// The on-screen sign that the app is in control: a border around the screen
/// and a status pill. It never takes clicks, stays up while the app's windows
/// are hidden, and is left out of every frame the model sees.
@MainActor
final class OverlayController {
    private var panel: NSPanel?
    private var hideTask: Task<Void, Never>?

    func show() {
        hideTask?.cancel()
        hideTask = nil
        let panel = self.panel ?? makePanel()
        self.panel = panel
        if let screen = NSScreen.screens.first { panel.setFrame(screen.frame, display: true) }
        panel.orderFrontRegardless()
    }

    func hide(after seconds: Double) {
        hideTask?.cancel()
        hideTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
            guard !Task.isCancelled else { return }
            self?.panel?.orderOut(nil)
        }
    }

    private func makePanel() -> NSPanel {
        let panel = NSPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                            backing: .buffered, defer: false)
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.ignoresMouseEvents = true
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        panel.hidesOnDeactivate = false
        panel.canHide = false
        panel.isReleasedWhenClosed = false
        let host = NSHostingView(rootView: OverlayView().environment(AppModel.shared))
        // The panel covers the screen; its content must not shrink it to fit.
        host.sizingOptions = []
        host.autoresizingMask = [.width, .height]
        panel.contentView = host
        return panel
    }
}

struct OverlayView: View {
    @Environment(AppModel.self) private var model

    private struct Pill {
        var title: String
        var detail: String
        var live: Bool
    }

    private func pill(for run: RunSnapshot) -> Pill? {
        switch run.phase {
        case .idle:
            return nil
        case .connecting:
            return Pill(title: "Connecting to the model", detail: run.objective, live: false)
        case .countdown(let remaining):
            return Pill(title: "Taking control in \(Int(remaining.rounded(.up)))",
                        detail: "Move the mouse or press any key at any time to take it back.", live: false)
        case .running:
            if run.dryRun {
                return Pill(title: "Watching only",
                            detail: run.lastThought.isEmpty ? "Nothing is being clicked or typed." : run.lastThought,
                            live: false)
            }
            return Pill(title: "OpenSkydive is in control",
                        detail: run.lastThought.isEmpty ? "Move the mouse or press any key to take over." : run.lastThought,
                        live: true)
        case .finished(let reason):
            let time = String(format: "%.1f", run.seconds)
            return Pill(title: reason.message, detail: "\(run.steps) steps in \(time) s", live: false)
        }
    }

    var body: some View {
        let run = model.run
        ZStack(alignment: .bottom) {
            if run.phase == .running && !run.dryRun {
                Rectangle().strokeBorder(Brand.orange.opacity(0.9), lineWidth: 4)
            }
            if let pill = pill(for: run) {
                HStack(spacing: 12) {
                    MarkShape()
                        .fill(pill.live ? Brand.orange : Color.white.opacity(0.85))
                        .frame(width: 20, height: 20)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(pill.title).font(.system(size: 14, weight: .semibold))
                        if !pill.detail.isEmpty {
                            Text(pill.detail).font(.system(size: 12)).opacity(0.75).lineLimit(1)
                        }
                    }
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 18)
                .padding(.vertical, 10)
                .frame(maxWidth: 560, alignment: .leading)
                .fixedSize(horizontal: true, vertical: false)
                .background(Brand.ink.opacity(0.94), in: Capsule())
                .overlay(Capsule().strokeBorder(Color.white.opacity(0.18)))
                .shadow(color: .black.opacity(0.35), radius: 12, y: 4)
                .padding(.bottom, 110)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
        .allowsHitTesting(false)
        .animation(.easeInOut(duration: 0.2), value: run.phase)
    }
}
