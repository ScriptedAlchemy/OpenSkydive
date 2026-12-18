import SkydiveCore
import SwiftUI

struct ModelsView: View {
    @Environment(AppModel.self) private var model

    private var hardwareLine: String {
        let os = ProcessInfo.processInfo.operatingSystemVersion
        let memory = String(format: "%.0f GB memory", model.hardware.memoryGB)
        return "\(model.hardware.chip) · \(memory) · macOS \(os.majorVersion).\(os.minorVersion)"
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                PaneHeader(
                    title: "Models",
                    subtitle: "OpenSkydive runs on open models that you run yourself. Screen frames go only to the address you set here: there is no cloud service and no account.")

                Card {
                    HStack(spacing: 12) {
                        Image(systemName: "laptopcomputer").font(.title2).foregroundStyle(.secondary)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("This Mac").font(.headline)
                            Text(hardwareLine).font(.callout).foregroundStyle(.secondary)
                        }
                    }
                }

                ForEach(model.models) { entry in
                    ModelCard(entry: entry)
                }
            }
            .padding(24)
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

struct ModelCard: View {
    @Environment(AppModel.self) private var model
    var entry: ModelEntry

    var body: some View {
        Card {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(entry.name).font(.title3.weight(.semibold))
                    tag(entry.version)
                    tag("\(entry.parameters) parameters")
                    tag(entry.downloadSize)
                    Spacer()
                    Link("Model card", destination: entry.cardURL).font(.callout)
                }
                Text(entry.summary).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Divider()
                Text("Where it runs").font(.headline)
                ForEach(entry.runtimes) { option in
                    RuntimeRow(option: option)
                }
            }
        }
    }

    private func tag(_ text: String) -> some View {
        Text(text)
            .font(.caption)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(.quaternary, in: Capsule())
    }
}

struct RuntimeRow: View {
    @Environment(AppModel.self) private var model
    var option: RuntimeOption
    @State private var showSteps = false

    private var available: Bool { option.availability == .available }

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: available ? "largecircle.fill.circle" : "circle.dashed")
                    .foregroundStyle(available ? Brand.orange : Color.secondary)
                    .font(.title3)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(option.title).fontWeight(.medium)
                        if !available {
                            Text("Not available yet").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Text(option.detail).font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("Needs: \(option.requirement)").font(.callout).foregroundStyle(.secondary)
                    if case .notYet(let why) = option.availability {
                        Text(why).font(.callout).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            if available && option.kind == .remoteGPU {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        TextField("http://127.0.0.1:19891", text: $model.settings.motorURL)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(.body, design: .monospaced))
                            .autocorrectionDisabled()
                        Button("Check") { model.checkConnection() }
                    }
                    connectionLine
                    DisclosureGroup("How to start the model on your GPU machine", isExpanded: $showSteps) {
                        ServerSteps().padding(.top, 6)
                    }
                    .font(.callout)
                }
                .padding(.leading, 32)
            }
        }
        .opacity(available ? 1 : 0.75)
    }

    @ViewBuilder private var connectionLine: some View {
        switch model.connection {
        case .ready(_, let ping):
            StatusDot(level: .good, text: String(format: "Connected. The server answered in %.0f ms.", ping))
        case .checking:
            StatusDot(level: .pending, text: "Checking…")
        case .failed(let why):
            StatusDot(level: .bad, text: why)
        case .unknown:
            StatusDot(level: .off, text: "Not checked yet.")
        }
    }
}

/// The commands that bring the motor server up, from the project README.
struct ServerSteps: View {
    // The same commands as the quickstart in the project README.
    private static let serve = """
        git clone https://github.com/approximatelabs/OpenSkydive.git && cd OpenSkydive
        pip install -U huggingface_hub
        hf download approximatelabs/OpenSkydive-9B-v0.1-pre-alpha \\
          --local-dir ./weights/OpenSkydive-9B-v0.1-pre-alpha \\
          --exclude "demos/*" --exclude "figures/*" --exclude "evidence/*"
        bash server/setup.sh --model-path ./weights/OpenSkydive-9B-v0.1-pre-alpha
        MODEL_PATH=./weights/OpenSkydive-9B-v0.1-pre-alpha bash server/launch_motor.sh
        """
    private static let tunnel = "ssh -N -L 19891:127.0.0.1:19891 you@gpu-machine"

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("1. On the GPU machine (Linux, NVIDIA GPU with about 18 GB free):")
            CommandBlock(text: Self.serve)
            Text("2. On this Mac, forward the server's port, then keep the address above as it is:")
            CommandBlock(text: Self.tunnel)
            Text("The server has no password of its own, so reach it through SSH or a private network rather than opening it to the internet.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .font(.callout)
    }
}

struct CommandBlock: View {
    var text: String

    var body: some View {
        HStack(alignment: .top) {
            Text(text)
                .font(.system(.callout, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            } label: {
                Image(systemName: "doc.on.doc")
            }
            .buttonStyle(.borderless)
            .help("Copy")
        }
        .padding(8)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
    }
}
