import CoreGraphics
import Foundation

/// The OpenSkydive mark: three canopy panels. Defined once here; the app draws
/// it in its interface and the build draws the app icon from it.
public enum BrandMark {
    public static let orange = CGColor(srgbRed: 1.0, green: 96 / 255, blue: 41 / 255, alpha: 1)   // #ff6029
    public static let ink = CGColor(srgbRed: 16 / 255, green: 27 / 255, blue: 43 / 255, alpha: 1)  // #101b2b

    /// The mark scaled to fill `rect`, in coordinates where y grows downward.
    public static func path(in rect: CGRect) -> CGPath {
        var b = Builder()
        b.move(1.54, 20); b.arc(15, sweep: true, to: 11.9, 1.57); b.arc(27, sweep: false, to: 7.5, 21.5); b.close()
        b.move(16, 1); b.arc(15, sweep: true, to: 26.5, 5.29); b.arc(42, sweep: false, to: 11.5, 26)
        b.arc(25, sweep: true, to: 16, 1); b.close()
        b.move(29, 8.52); b.arc(15, sweep: true, to: 29.96, 21.5); b.line(12.8, 31)
        b.arc(44, sweep: true, to: 29, 8.52); b.close()
        var t = CGAffineTransform(translationX: rect.minX, y: rect.minY).scaledBy(x: rect.width / 32, y: rect.height / 32)
        return b.path.copy(using: &t) ?? b.path
    }

    // Enough of SVG path syntax for the mark: moves, lines and small circular arcs.
    private struct Builder {
        let path = CGMutablePath()
        var at = CGPoint.zero

        mutating func move(_ x: CGFloat, _ y: CGFloat) {
            at = CGPoint(x: x, y: y)
            path.move(to: at)
        }

        mutating func line(_ x: CGFloat, _ y: CGFloat) {
            at = CGPoint(x: x, y: y)
            path.addLine(to: at)
        }

        func close() { path.closeSubpath() }

        mutating func arc(_ radius: CGFloat, sweep: Bool, to x: CGFloat, _ y: CGFloat) {
            let end = CGPoint(x: x, y: y)
            let hx = (at.x - end.x) / 2, hy = (at.y - end.y) / 2
            let half2 = hx * hx + hy * hy
            guard half2 > 0 else { return }
            let r = max(radius, half2.squareRoot())
            // Small arc: the centre is on the side given by the sweep direction.
            let coef = (sweep ? 1 : -1) * (max(0, r * r - half2) / half2).squareRoot()
            let cxp = coef * hy, cyp = -coef * hx
            let center = CGPoint(x: cxp + (at.x + end.x) / 2, y: cyp + (at.y + end.y) / 2)
            let a1 = atan2(hy - cyp, hx - cxp)
            let a2 = atan2(-hy - cyp, -hx - cxp)
            var delta = a2 - a1
            if sweep && delta < 0 { delta += 2 * .pi }
            if !sweep && delta > 0 { delta -= 2 * .pi }
            path.addArc(center: center, radius: r, startAngle: a1, endAngle: a1 + delta, clockwise: delta < 0)
            at = end
        }
    }
}
