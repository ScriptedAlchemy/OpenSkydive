import SkydiveMac
import SwiftUI

enum Brand {
    static let orange = Color(cgColor: BrandMark.orange)
    static let ink = Color(cgColor: BrandMark.ink)
    static let good = Color(red: 0.13, green: 0.62, blue: 0.38)
    static let warn = Color(red: 0.85, green: 0.55, blue: 0.10)
}

/// The OpenSkydive mark, drawn from the same path as the app icon.
struct MarkShape: Shape {
    func path(in rect: CGRect) -> Path {
        let side = min(rect.width, rect.height)
        let box = CGRect(x: rect.midX - side / 2, y: rect.midY - side / 2, width: side, height: side)
        return Path(BrandMark.path(in: box))
    }
}

/// A rounded panel used for grouped content.
struct Card<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        content
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator.opacity(0.6)))
    }
}

/// A small coloured dot with a label: the state of one requirement.
struct StatusDot: View {
    enum Level { case good, pending, bad, off }
    var level: Level
    var text: String

    private var color: Color {
        switch level {
        case .good: return Brand.good
        case .pending: return Brand.warn
        case .bad: return .red
        case .off: return .secondary
        }
    }

    var body: some View {
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(text).foregroundStyle(.secondary)
        }
        .font(.callout)
    }
}

struct PaneHeader: View {
    var title: String
    var subtitle: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.title2.weight(.semibold))
            Text(subtitle).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
