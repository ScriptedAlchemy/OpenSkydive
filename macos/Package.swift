// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OpenSkydive",
    platforms: [.macOS(.v14)],
    targets: [
        // Platform-independent logic: prompt, action grammar, slice planning,
        // chunk execution, motor client, the run loop and its state. Foundation
        // only, so it is easy to test.
        .target(name: "SkydiveCore", path: "Sources/SkydiveCore"),
        // This Mac as a desktop: screen capture, input, permissions, takeover
        // detection. No interface code.
        .target(name: "SkydiveMac", dependencies: ["SkydiveCore"], path: "Sources/SkydiveMac"),
        // The app.
        .executableTarget(name: "OpenSkydive", dependencies: ["SkydiveCore", "SkydiveMac"], path: "Sources/OpenSkydive"),
        // Assertions that run with the command line tools alone (no Xcode or
        // XCTest needed), including the shared conformance vectors in spec/:
        // `swift run skydive-selftest`.
        .executableTarget(name: "skydive-selftest", dependencies: ["SkydiveCore", "SkydiveMac"], path: "Sources/SelfTest"),
        // Draws the app icon from the brand mark at build time.
        .executableTarget(name: "skydive-icon", dependencies: ["SkydiveMac"], path: "Sources/IconTool"),
    ]
)
