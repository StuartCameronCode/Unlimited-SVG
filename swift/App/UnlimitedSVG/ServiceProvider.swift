import AppKit

/// Handles Finder ▸ Services ▸ Convert to SVG (declared under `NSServices` in Info.plist).
@MainActor
final class ServiceProvider: NSObject {
    weak var store: ConversionStore?
    var showMainWindow: () -> Void = {}

    /// Returns at once; services time out, and a conversion can take minutes.
    @objc func convertToSVG(
        _ pasteboard: NSPasteboard, userData: String?,
        error: AutoreleasingUnsafeMutablePointer<NSString?>
    ) {
        let urls =
            pasteboard.readObjects(
                forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        guard let store, !urls.isEmpty else {
            error.pointee = "No image files were selected." as NSString
            return
        }
        if store.enqueue(urls, saveBesideSource: true).isEmpty {
            error.pointee = "Unlimited SVG can only convert image files." as NSString
            return
        }
        Notifier.requestAuthorization()
        showMainWindow()
    }
}
