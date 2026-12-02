import AppKit
import UniformTypeIdentifiers

@MainActor
enum Panels {
    static func openImages(into store: ConversionStore) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = true
        panel.message = "Choose images to convert to SVG"
        if panel.runModal() == .OK { store.enqueue(panel.urls) }
    }

    static func save(_ job: ConversionJob, store: ConversionStore) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.svg]
        panel.nameFieldStringValue = job.sourceURL.deletingPathExtension().lastPathComponent + ".svg"
        panel.directoryURL = job.sourceURL.deletingLastPathComponent()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try store.save(job, to: url)
        } catch {
            NSAlert(error: error).runModal()
        }
    }

    static func chooseModelFolder(store: ConversionStore) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose a folder containing the baidu/Unlimited-SVG checkpoint"
        if panel.runModal() == .OK, let url = panel.url { store.useModelFolder(url) }
    }
}
