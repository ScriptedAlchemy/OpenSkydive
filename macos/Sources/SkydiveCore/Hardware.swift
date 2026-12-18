import Foundation

/// What this Mac is, for the model manager.
public struct HardwareInfo {
    public var chip: String
    public var memoryGB: Double
    public var isAppleSilicon: Bool

    public static func current() -> HardwareInfo {
        HardwareInfo(
            chip: sysctlString("machdep.cpu.brand_string") ?? "Unknown",
            memoryGB: Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824,
            isAppleSilicon: (sysctlInt("hw.optional.arm64") ?? 0) == 1)
    }

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
        return String(cString: buf)
    }

    private static func sysctlInt(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
    }
}

/// Where a model can run.
public enum RuntimeKind: String {
    case remoteGPU      // a Linux + NVIDIA machine you own, reached over the network
    case onDevice       // this Mac
}

public enum Availability: Equatable {
    case available
    case notYet(String)        // planned; the reason it is not offered today
}

/// One way of running a model, with what it needs.
public struct RuntimeOption: Identifiable {
    public var id: String
    public var kind: RuntimeKind
    public var title: String
    public var detail: String
    public var requirement: String
    public var availability: Availability
}

/// A model the app knows about.
public struct ModelEntry: Identifiable {
    public var id: String
    public var name: String
    public var version: String
    public var parameters: String
    public var downloadSize: String
    public var summary: String
    public var cardURL: URL
    public var runtimes: [RuntimeOption]
}

public enum ModelCatalog {
    /// Models this build knows how to use. One today; sizes and quantized
    /// builds will be added here as they are released.
    public static func models(for hw: HardwareInfo) -> [ModelEntry] {
        let onDeviceReason: String
        if !hw.isAppleSilicon {
            onDeviceReason = "Needs an Apple Silicon Mac, and an on-device build of the model that has not been released yet."
        } else {
            onDeviceReason = "An on-device (Apple Silicon) build of this model has not been released yet. "
                + "The full-precision weights are 19 GB, so a quantized build is needed for most Macs."
        }
        return [
            ModelEntry(
                id: "openskydive-9b-v0.1-pre-alpha",
                name: "OpenSkydive-9B",
                version: "v0.1-pre-alpha",
                parameters: "9.4B",
                downloadSize: "19 GB",
                summary: "Real-time desktop motor model: sees the screen, moves the mouse and types. Open weights.",
                cardURL: URL(string: "https://huggingface.co/approximatelabs/OpenSkydive-9B-v0.1-pre-alpha")!,
                runtimes: [
                    RuntimeOption(
                        id: "remote-gpu",
                        kind: .remoteGPU,
                        title: "Your own GPU machine",
                        detail: "The model runs on a Linux machine with an NVIDIA GPU that you control. "
                            + "This Mac sends it screen frames and receives mouse and keyboard actions.",
                        requirement: "NVIDIA GPU with about 18 GB of free VRAM",
                        availability: .available),
                    RuntimeOption(
                        id: "on-device",
                        kind: .onDevice,
                        title: "This Mac",
                        detail: "The model runs on this Mac. Nothing leaves the machine.",
                        requirement: "Apple Silicon; memory needs depend on the build",
                        availability: .notYet(onDeviceReason)),
                ]),
        ]
    }
}
