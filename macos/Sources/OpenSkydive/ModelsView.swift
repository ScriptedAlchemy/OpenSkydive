import SkydiveCore
import SwiftUI

struct ModelsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                PaneHeader(title: "Models", subtitle: "The app uses one local vision model through your SSH tunnel.")
                Card {
                    VStack(alignment: .leading, spacing: 14) {
                        Text(VisionClient.model).font(.title3.weight(.semibold))
                        Text("DeepSeek chooses one action from each screenshot. The app checks its coordinates, performs the action and captures a fresh image.")
                        Divider()
                        LabeledContent("Local endpoint", value: VisionClient.endpoint.absoluteString)
                        HStack {
                            switch model.connection {
                            case .ready(_, let ping):
                                StatusDot(level: .good, text: String(format: "Model available · %.0f ms", ping))
                            case .checking: StatusDot(level: .pending, text: "Checking…")
                            case .failed(let why): StatusDot(level: .bad, text: why)
                            case .unknown: StatusDot(level: .off, text: "Not checked yet")
                            }
                            Spacer()
                            Button("Check") { model.checkConnection() }.disabled(model.isRunning)
                        }
                        Text("Forward port 18124 to your private server and leave the tunnel running. If DeepSeek is unavailable, the run stops.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
            }
            .padding(24)
            .frame(maxWidth: 760, alignment: .leading)
        }
    }
}
