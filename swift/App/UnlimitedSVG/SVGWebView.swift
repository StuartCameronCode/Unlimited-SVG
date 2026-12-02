import SwiftUI
import WebKit

/// Renders SVG with WebKit (complete SVG support) as an `<img>`, so scripts in the SVG never run.
struct SVGWebView: NSViewRepresentable {
    let svg: String

    func makeNSView(context: Context) -> WKWebView {
        let configuration = WKWebViewConfiguration()
        configuration.defaultWebpagePreferences.allowsContentJavaScript = false
        let view = WKWebView(frame: .zero, configuration: configuration)
        view.setValue(false, forKey: "drawsBackground")
        return view
    }

    func updateNSView(_ view: WKWebView, context: Context) {
        guard context.coordinator.lastSVG != svg else { return }
        context.coordinator.lastSVG = svg
        view.loadHTMLString(Self.html(for: svg), baseURL: nil)
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        var lastSVG: String?
    }

    static func html(for svg: String) -> String {
        let encoded = Data(svg.utf8).base64EncodedString()
        return """
            <!doctype html><html><head><meta charset="utf-8">
            <style>html,body{margin:0;height:100%;background:transparent}
            body{display:flex;align-items:center;justify-content:center}
            img{max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain}</style>
            </head><body><img src="data:image/svg+xml;base64,\(encoded)" alt=""></body></html>
            """
    }
}
