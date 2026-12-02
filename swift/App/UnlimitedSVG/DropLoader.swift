import AppKit
import UniformTypeIdentifiers

/// Turns dropped or pasted items into image file URLs, saving raw image data to a temporary file.
enum DropLoader {
    static func load(_ providers: [NSItemProvider], completion: @escaping @MainActor ([URL]) -> Void) {
        let group = DispatchGroup()
        let lock = NSLock()
        var urls = [URL]()
        func add(_ url: URL) {
            lock.lock()
            urls.append(url)
            lock.unlock()
        }
        for provider in providers {
            group.enter()
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    if let url { add(url) }
                    group.leave()
                }
            } else if let type = provider.registeredContentTypes.first(where: { $0.conforms(to: .image) }) {
                provider.loadDataRepresentation(for: type) { data, _ in
                    if let data, let url = try? writeTemporary(data, type: type) { add(url) }
                    group.leave()
                }
            } else {
                group.leave()
            }
        }
        group.notify(queue: .main) {
            MainActor.assumeIsolated { completion(urls) }
        }
    }

    static func writeTemporary(_ data: Data, type: UTType) throws -> URL {
        // A folder per item: several images dropped at once load concurrently and would otherwise
        // share a timestamped name and overwrite each other.
        let folder = FileManager.default.temporaryDirectory
            .appending(path: "Dropped Images/\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let name = "Pasted Image \(Date.now.formatted(.iso8601.time(includingFractionalSeconds: false)))"
            .replacingOccurrences(of: ":", with: ".")
        let url = folder.appending(path: "\(name).\(type.preferredFilenameExtension ?? "png")")
        try data.write(to: url)
        return url
    }
}
