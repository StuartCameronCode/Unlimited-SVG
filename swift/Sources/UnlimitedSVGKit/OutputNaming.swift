import Foundation

public enum OutputNaming {
    /// `photo.png` → `photo.svg`, then `photo 2.svg`, `photo 3.svg`… so nothing is overwritten.
    public static func svgURL(
        for source: URL, in directory: URL? = nil,
        exists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }
    ) -> URL {
        let folder = directory ?? source.deletingLastPathComponent()
        let stem = source.deletingPathExtension().lastPathComponent
        var candidate = folder.appending(path: "\(stem).svg")
        var counter = 2
        while exists(candidate) {
            candidate = folder.appending(path: "\(stem) \(counter).svg")
            counter += 1
        }
        return candidate
    }
}
