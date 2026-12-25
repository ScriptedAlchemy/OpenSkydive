// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OpenSkydive",
    platforms: [.macOS(.v14)],
    targets: [
        // Vision tools, coordinate transforms, local client and run state.
        .target(name: "SkydiveCore", path: "Sources/SkydiveCore"),
        // This Mac as a desktop: screen capture, input, permissions, takeover
        // detection. No interface code.
        .target(name: "SkydiveMac", dependencies: ["SkydiveCore"], path: "Sources/SkydiveMac"),
        // The app.
        .executableTarget(name: "OpenSkydive", dependencies: ["SkydiveCore", "SkydiveMac"], path: "Sources/OpenSkydive"),
        // Offline by default. Pass --local-vision to test the private model with generated images.
        .executableTarget(name: "skydive-selftest", dependencies: ["SkydiveCore", "SkydiveMac"], path: "Sources/SelfTest"),
        // Draws the app icon from the brand mark at build time.
        .executableTarget(name: "skydive-icon", dependencies: ["SkydiveMac"], path: "Sources/IconTool"),
    ]
)
