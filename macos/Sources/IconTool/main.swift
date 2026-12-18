import CoreGraphics
import Foundation
import ImageIO
import SkydiveMac

// Draws the app icon into an .iconset folder:
//     skydive-icon build/AppIcon.iconset && iconutil -c icns build/AppIcon.iconset

func render(_ size: Int) -> CGImage? {
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
                              space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
        return nil
    }
    let s = CGFloat(size)
    // Top-left coordinates, like the mark's own path.
    ctx.translateBy(x: 0, y: s)
    ctx.scaleBy(x: 1, y: -1)

    // The standard macOS icon shape: a rounded square inset from the canvas.
    let inset = s * 100 / 1024
    let tile = CGRect(x: inset, y: inset, width: s - 2 * inset, height: s - 2 * inset)
    let radius = s * 185 / 1024
    let shape = CGPath(roundedRect: tile, cornerWidth: radius, cornerHeight: radius, transform: nil)

    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -s * 10 / 1024), blur: s * 24 / 1024,
                  color: CGColor(srgbRed: 0, green: 0, blue: 0, alpha: 0.35))
    ctx.addPath(shape)
    ctx.setFillColor(BrandMark.ink)
    ctx.fillPath()
    ctx.restoreGState()

    ctx.saveGState()
    ctx.addPath(shape)
    ctx.clip()
    let colors = [CGColor(srgbRed: 30 / 255, green: 52 / 255, blue: 84 / 255, alpha: 1), BrandMark.ink] as CFArray
    if let gradient = CGGradient(colorsSpace: space, colors: colors, locations: [0, 1]) {
        ctx.drawLinearGradient(gradient, start: CGPoint(x: tile.midX, y: tile.minY),
                               end: CGPoint(x: tile.midX, y: tile.maxY), options: [])
    }
    ctx.restoreGState()

    let mark = tile.insetBy(dx: tile.width * 0.19, dy: tile.height * 0.19)
    ctx.addPath(BrandMark.path(in: mark))
    ctx.setFillColor(BrandMark.orange)
    ctx.fillPath()
    return ctx.makeImage()
}

func writePNG(_ image: CGImage, to url: URL) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else { return false }
    CGImageDestinationAddImage(dest, image, nil)
    return CGImageDestinationFinalize(dest)
}

guard CommandLine.arguments.count == 2 else {
    FileHandle.standardError.write(Data("usage: skydive-icon <output.iconset>\n".utf8))
    exit(2)
}
let out = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
for points in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let name = scale == 1 ? "icon_\(points)x\(points).png" : "icon_\(points)x\(points)@2x.png"
        guard let image = render(points * scale), writePNG(image, to: out.appendingPathComponent(name)) else {
            FileHandle.standardError.write(Data("could not write \(name)\n".utf8))
            exit(1)
        }
    }
}
