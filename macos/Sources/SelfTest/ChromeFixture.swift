import CoreGraphics
import Foundation
import SkydiveCore
import SkydiveMac

/// Draw a browser toolbar in memory. No windows, display APIs or input devices.
struct ChromeFixture {
    let scale: Int
    let screen: (Int, Int)
    let crop: PixelRect?

    func frame() throws -> CapturedFrame {
        let width = screen.0 * scale, height = screen.1 * scale
        let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.translateBy(x: 0, y: CGFloat(height))
        ctx.scaleBy(x: CGFloat(scale), y: -CGFloat(scale))
        func rect(_ x: Int, _ y: Int, _ w: Int, _ h: Int, _ shade: CGFloat, radius: CGFloat = 0) {
            ctx.setFillColor(gray: shade, alpha: 1)
            ctx.addPath(CGPath(roundedRect: CGRect(x: x, y: y, width: w, height: h),
                               cornerWidth: radius, cornerHeight: radius, transform: nil))
            ctx.fillPath()
        }
        rect(0, 0, screen.0, screen.1, 0.82)
        rect(64, 50, screen.0 - 128, screen.1 - 100, 1, radius: 12)
        rect(64, 50, screen.0 - 128, 42, 0.91, radius: 12)
        rect(155, 56, 212, 40, 1, radius: 10)
        rect(64, 92, screen.0 - 128, 50, 1)
        rect(213, 98, screen.0 - 305, 36, 0.93, radius: 18)
        rect(64, 141, screen.0 - 128, 1, 0.80)
        ctx.setStrokeColor(gray: 0.19, alpha: 1)
        ctx.setLineWidth(2.5)
        ctx.setLineCap(.round)
        func stroke(_ points: [(Int, Int)]) {
            ctx.addLines(between: points.map { CGPoint(x: $0.0, y: $0.1) })
            ctx.strokePath()
        }
        stroke([(103,116),(85,116),(93,108)])
        stroke([(85,116),(93,124)])
        stroke([(129,116),(147,116),(139,108)])
        stroke([(147,116),(139,124)])
        ctx.addArc(center: CGPoint(x: 184, y: 116), radius: 10,
                   startAngle: 0.25, endAngle: 5.55, clockwise: false)
        ctx.strokePath()
        stroke([(191,102),(191,110),(183,110)])
        return try FrameRenderer.render(ctx.makeImage()!, screen: screen, cursor: (0, 0), crop: crop)
    }

    static let cases = [
        ChromeFixture(scale: 1, screen: (1280, 720), crop: nil),
        ChromeFixture(scale: 2, screen: (1440, 900), crop: nil),
        ChromeFixture(scale: 2, screen: (1440, 900), crop: PixelRect(x: 128, y: 100, width: 1280, height: 640))
    ]

    func verify(client: VisionClient) async throws {
        let image = try frame()
        let started = Date()
        let action = try await client.next(frame: image, objective: "Click the Reload button in Chrome.",
                                           history: [], allowKeyboard: true)
        let elapsed = Int(Date().timeIntervalSince(started) * 1000)
        let g = image.geometry
        guard case .click(let x, let y) = action else { throw VisionError("Expected a click, got \(action.summary)") }
        let target = try g.point(x: x, y: y)
        print("\(g.width)x\(g.height) @\(scale)x \(action.summary) -> \(target) in \(elapsed) ms")
        guard abs(target.x - 184) <= 16, abs(target.y - 116) <= 16 else {
            throw VisionError("Prediction missed the synthetic Reload button.")
        }
    }
}
