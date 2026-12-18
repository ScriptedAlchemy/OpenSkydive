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
    /// stretch for us, it pads), at up to twice the motor frame so text stays
    /// readable after `FrameRenderer` scales it down.
    public static func captureSize(points: (width: Int, height: Int), nativePixelWidth: Int) -> (width: Int, height: Int) {
        let width = max(1, min(max(nativePixelWidth, points.width), MotorFrame.width * 2))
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
        guard let display = content.displays.first(where: { $0.displayID == displayID }) ?? content.displays.first else {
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

/// Turns a screen image into exactly what the motor was trained on:
/// 1280x720, with a plain arrow whose tip is at the pointer position.
public enum FrameRenderer {
    // The same arrow the Python harness draws (openskydive/desktop/base.py).
    private static let arrow: [(CGFloat, CGFloat)] = [(0, 0), (0, 16), (4, 12), (7, 19), (10, 18), (7, 11), (12, 11)]
    private static let dark = CGColor(srgbRed: 18 / 255, green: 20 / 255, blue: 24 / 255, alpha: 1)
    private static let white = CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1)

    public static func motorFrame(from image: CGImage, cursorInFrame: (x: Int, y: Int)?) throws -> CGImage {
        let width = MotorFrame.width, height = MotorFrame.height
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw DesktopError("cannot create the frame buffer")
        }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        if let cursor = cursorInFrame {
            // Work in top-left pixel coordinates, like the frame itself.
            ctx.translateBy(x: 0, y: CGFloat(height))
            ctx.scaleBy(x: 1, y: -1)
            ctx.setShouldAntialias(false)
            let path = CGMutablePath()
            for (i, p) in arrow.enumerated() {
                let point = CGPoint(x: CGFloat(cursor.x) + p.0 + 0.5, y: CGFloat(cursor.y) + p.1 + 0.5)
                if i == 0 { path.move(to: point) } else { path.addLine(to: point) }
            }
            path.closeSubpath()
            ctx.setLineJoin(.miter)
            ctx.addPath(path)
            ctx.setStrokeColor(white)
            ctx.setLineWidth(2)
            ctx.strokePath()
            ctx.addPath(path)
            ctx.setFillColor(dark)
            ctx.fillPath()
            ctx.addPath(path)
            ctx.setStrokeColor(white)
            ctx.setLineWidth(1)
            ctx.strokePath()
            ctx.setFillColor(dark)
            ctx.fill(CGRect(x: cursor.x, y: cursor.y, width: 1, height: 1))
        }
        guard let out = ctx.makeImage() else { throw DesktopError("cannot render the frame") }
        return out
    }

    /// The system encoder's quality scale is not libjpeg's. Measured on a
    /// 1280x720 desktop frame, these settings give the same file size as the
    /// Python harness at quality 70, 78 and 85; in between is interpolated.
    public static func encoderQuality(forHarnessQuality quality: Int) -> Double {
        let measured: [(Double, Double)] = [(70, 0.46), (78, 0.52), (85, 0.61)]
        let q = Double(quality)
        var lower = measured[0], upper = measured[measured.count - 1]
        for (a, b) in zip(measured, measured.dropFirst()) where q >= a.0 && q <= b.0 {
            lower = a
            upper = b
        }
        if q <= measured[0].0 { upper = measured[1] }
        if q >= measured[measured.count - 1].0 { lower = measured[measured.count - 2] }
        let slope = (upper.1 - lower.1) / (upper.0 - lower.0)
        return min(0.95, max(0.2, lower.1 + (q - lower.0) * slope))
    }

    /// Encodes at a quality given on the Python harness's 1-100 scale.
    public static func jpeg(_ image: CGImage, harnessQuality: Int) throws -> Data {
        try jpeg(image, quality: encoderQuality(forHarnessQuality: harnessQuality))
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

    public init(ctrlAsCommand: Bool = true, displayID: CGDirectDisplayID = CGMainDisplayID()) {
        injector = EventInjector(displayID: displayID, ctrlAsCommand: ctrlAsCommand)
        capturer = ScreenCapturer(displayID: displayID)
    }

    public var input: InputDevice { injector }

    public func prepare() async throws {
        try await capturer.prepare()
    }

    public func captureMotorFrame(jpegQuality: Int) async throws -> CapturedFrame {
        let image = try await capturer.capture()
        let screen = injector.screenSize()
        let cursor = injector.cursorPosition()
        let fx = (Double(cursor.x) * Double(MotorFrame.width) / Double(max(1, screen.width))).rounded(.toNearestOrEven)
        let fy = (Double(cursor.y) * Double(MotorFrame.height) / Double(max(1, screen.height))).rounded(.toNearestOrEven)
        let frame = try FrameRenderer.motorFrame(from: image, cursorInFrame: (Int(fx), Int(fy)))
        return CapturedFrame(jpeg: try FrameRenderer.jpeg(frame, harnessQuality: jpegQuality), screen: screen, cursor: cursor)
    }
}
