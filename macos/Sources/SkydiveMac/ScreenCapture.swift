import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import SkydiveCore

/// Captures the main display without this app's own windows, so the model
/// never sees the app's interface or its on-screen overlay.
public final class ScreenCapturer {
    private let displayID: CGDirectDisplayID
    private var filter: SCContentFilter?
    private let configuration: SCStreamConfiguration

    public init(displayID: CGDirectDisplayID = CGMainDisplayID()) {
        self.displayID = displayID
        let config = SCStreamConfiguration()
        config.showsCursor = false
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.colorSpaceName = CGColorSpace.sRGB
        configuration = config
    }

    /// The size to capture at: the display's own shape (the system will not
    /// stretch for us, it pads), at up to 2880 pixels wide so small regions stay
    /// readable after `FrameRenderer` scales it down.
    public static func captureSize(points: (width: Int, height: Int), nativePixelWidth: Int) -> (width: Int, height: Int) {
        let width = max(1, min(max(nativePixelWidth, points.width), 2880))
        let height = max(1, Int((Double(width) * Double(points.height) / Double(max(1, points.width))).rounded()))
        return (width, height)
    }

    /// Looks up the display and this app's windows. Call again whenever the
    /// app may have opened its first window since the last call.
    public func prepare() async throws {
        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        } catch {
            throw DesktopError("cannot read the screen (is Screen Recording allowed?): \(error.localizedDescription)")
        }
        guard let display = content.displays.first(where: { $0.displayID == displayID }) else {
            throw DesktopError("no display to capture")
        }
        let native = CGDisplayCopyDisplayMode(display.displayID)?.pixelWidth ?? display.width
        let size = Self.captureSize(points: (display.width, display.height), nativePixelWidth: native)
        configuration.width = size.width
        configuration.height = size.height
        let pid = ProcessInfo.processInfo.processIdentifier
        let own = content.applications.filter { $0.processID == pid }
        filter = SCContentFilter(display: display, excludingApplications: own, exceptingWindows: [])
    }

    public func capture() async throws -> CGImage {
        if filter == nil { try await prepare() }
        guard let filter else { throw DesktopError("screen capture is not ready") }
        do {
            return try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration)
        } catch {
            throw DesktopError("screen capture failed: \(error.localizedDescription)")
        }
    }
}

/// Preserve the display aspect ratio and the exact crop used for this decision.
public enum FrameRenderer {
    public static func render(_ image: CGImage, screen: (Int, Int), cursor: (Int, Int),
                              crop: PixelRect? = nil) throws -> CapturedFrame {
        let region = crop ?? PixelRect(x: 0, y: 0, width: image.width, height: image.height)
        let scale = min(1, 1600 / Double(max(1, region.width, region.height)))
        let width = max(1, Int((Double(region.width) * scale).rounded()))
        let height = max(1, Int((Double(region.height) * scale).rounded()))
        let geometry = try FrameGeometry(width: width, height: height, capture: (image.width, image.height),
                                         screen: screen, crop: region)
        guard let source = image.cropping(to: CGRect(x: region.x, y: region.y, width: region.width, height: region.height)),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw DesktopError("Cannot render the screenshot.")
        }
        ctx.interpolationQuality = .high
        ctx.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let frame = ctx.makeImage() else { throw DesktopError("Cannot render the screenshot.") }
        return try CapturedFrame(jpeg: jpeg(frame, quality: 0.85), geometry: geometry, cursor: cursor)
    }

    static func jpeg(_ image: CGImage, quality: Double) throws -> Data {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil) else {
            throw DesktopError("cannot encode the frame")
        }
        let options = [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary
        CGImageDestinationAddImage(dest, image, options)
        guard CGImageDestinationFinalize(dest) else { throw DesktopError("cannot encode the frame") }
        return data as Data
    }
}

/// The Mac this app runs on, as the control loop sees it.
public final class MacDesktop: Desktop {
    public let name = "macos"
    public let injector: EventInjector
    private let capturer: ScreenCapturer

    public init(displayID: CGDirectDisplayID = CGMainDisplayID()) {
        injector = EventInjector(displayID: displayID)
        capturer = ScreenCapturer(displayID: displayID)
    }

    public var input: InputDevice { injector }

    public func prepare() async throws {
        try await capturer.prepare()
    }

    public func capture(crop: PixelRect?) async throws -> CapturedFrame {
        let image = try await capturer.capture()
        return try FrameRenderer.render(image, screen: injector.screenSize(), cursor: injector.cursorPosition(), crop: crop)
    }
}
