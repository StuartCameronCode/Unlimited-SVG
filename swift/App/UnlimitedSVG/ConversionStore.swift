import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers
import UnlimitedSVGKit

/// Anything that turns an image file into SVG. `SVGConverter` in the app; a fake in tests.
protocol ConversionEngine: Sendable {
    func convert(
        imageURL: URL, options: GenerationOptions,
        progress: @escaping @Sendable (ConversionProgress) -> Void
    ) async throws -> ConversionResult
}

extension SVGConverter: ConversionEngine {}

@MainActor
@Observable
final class ConversionJob: Identifiable {
    enum Status: Equatable {
        case queued
        case loadingModel
        case encoding
        case generating
        case finished
        case failed(String)
        case cancelled

        var isActive: Bool {
            switch self {
            case .queued, .loadingModel, .encoding, .generating: return true
            default: return false
            }
        }
    }

    let id = UUID()
    let sourceURL: URL
    /// Write `<name>.svg` beside the source when done (Finder service).
    /// Cleared on regenerate, so a Finder-service image isn't saved again as `name 2.svg`.
    var saveBesideSource: Bool
    /// The style of the latest run, so the UI can offer to regenerate after the style changes.
    var style: AppSettings.Style?
    var status: Status = .queued
    var rawOutput = ""
    var previewSVG: String?
    var svg: String?
    var tokenCount = 0
    var tokensPerSecond = 0.0
    var startedAt: Date?
    var finishedAt: Date?
    var savedURL: URL?

    init(sourceURL: URL, saveBesideSource: Bool) {
        self.sourceURL = sourceURL
        self.saveBesideSource = saveBesideSource
    }

    var title: String { sourceURL.lastPathComponent }
}

/// The queue of conversions, processed one at a time.
@MainActor
@Observable
final class ConversionStore {
    enum ModelState: Equatable {
        case missing
        case downloading(Double)
        case ready(URL)
        case failed(String)
    }

    private(set) var jobs: [ConversionJob] = []
    var selectedJobID: ConversionJob.ID?
    var modelState: ModelState
    var settings: AppSettings {
        didSet {
            settings.save(to: defaults)
            if settings.precision != oldValue.precision || settings.modelPath != oldValue.modelPath {
                engine = nil
                refreshModelState()
            }
        }
    }

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private var engine: (any ConversionEngine)?
    @ObservationIgnored private let makeEngine: (URL, WeightPrecision) -> any ConversionEngine
    @ObservationIgnored private var worker: Task<Void, Never>?
    @ObservationIgnored private var current: Task<ConversionResult, Error>?
    @ObservationIgnored var onFinished: (ConversionJob) -> Void = { _ in }
    @ObservationIgnored var previewInterval: TimeInterval = 0.4

    init(
        modelDirectory: URL? = nil,
        defaults: UserDefaults = .standard,
        makeEngine: @escaping (URL, WeightPrecision) -> any ConversionEngine = {
            SVGConverter(modelDirectory: $0, precision: $1)
        }
    ) {
        self.makeEngine = makeEngine
        self.defaults = defaults
        self.settings = AppSettings.load(from: defaults)
        self.modelState = .missing
        if let modelDirectory {
            modelState = .ready(modelDirectory)
        } else {
            refreshModelState()
        }
    }

    var selectedJob: ConversionJob? {
        jobs.first { $0.id == selectedJobID } ?? jobs.last
    }

    var isBusy: Bool { jobs.contains { $0.status.isActive } }

    func refreshModelState() {
        if let path = settings.modelPath, ModelStore.isComplete(URL(filePath: path)) {
            modelState = .ready(URL(filePath: path))
        } else if let found = ModelStore.locate() {
            modelState = .ready(found)
        } else {
            modelState = .missing
        }
    }

    // MARK: Queue

    static func isImage(_ url: URL) -> Bool {
        guard url.isFileURL else { return false }
        if let type = try? url.resourceValues(forKeys: [.contentTypeKey]).contentType {
            return type.conforms(to: .image)
        }
        return UTType(filenameExtension: url.pathExtension)?.conforms(to: .image) ?? false
    }

    /// Adds image files to the queue and starts processing. Returns the jobs added.
    @discardableResult
    func enqueue(_ urls: [URL], saveBesideSource: Bool = false) -> [ConversionJob] {
        let added = urls.filter(Self.isImage).map {
            ConversionJob(sourceURL: $0, saveBesideSource: saveBesideSource)
        }
        guard !added.isEmpty else { return [] }
        jobs.append(contentsOf: added)
        selectedJobID = added.first?.id
        startWorker()
        return added
    }

    func cancel(_ job: ConversionJob) {
        if job.status == .queued {
            job.status = .cancelled
        } else if job.status.isActive {
            current?.cancel()
        }
    }

    func cancelAll() {
        for job in jobs where job.status == .queued { job.status = .cancelled }
        current?.cancel()
    }

    /// Converts a finished, failed or cancelled image again with the current settings,
    /// replacing its previous result.
    func regenerate(_ job: ConversionJob) {
        guard !job.status.isActive, jobs.contains(where: { $0.id == job.id }) else { return }
        job.status = .queued
        job.saveBesideSource = false
        job.style = nil
        job.rawOutput = ""
        job.previewSVG = nil
        job.svg = nil
        job.tokenCount = 0
        job.tokensPerSecond = 0
        job.startedAt = nil
        job.finishedAt = nil
        job.savedURL = nil
        selectedJobID = job.id
        startWorker()
    }

    func remove(_ job: ConversionJob) {
        cancel(job)
        jobs.removeAll { $0.id == job.id }
    }

    func clearFinished() {
        jobs.removeAll { !$0.status.isActive }
    }

    private func startWorker() {
        guard worker == nil else { return }
        worker = Task { [weak self] in
            while let self, let job = self.jobs.first(where: { $0.status == .queued }) {
                await self.run(job)
            }
            self?.worker = nil
        }
    }

    private func engineForRun() -> (any ConversionEngine)? {
        if let engine { return engine }
        guard case .ready(let directory) = modelState else { return nil }
        let engine = makeEngine(directory, settings.precision)
        self.engine = engine
        return engine
    }

    private func run(_ job: ConversionJob) async {
        guard let engine = engineForRun() else {
            job.status = .failed("The model isn't installed. Download it from the main window.")
            onFinished(job)
            return
        }
        job.status = .loadingModel
        job.startedAt = Date()
        job.style = settings.style
        let options = settings.generationOptions
        let (events, continuation) = AsyncStream<ConversionProgress>.makeStream()
        let task = Task.detached {
            defer { continuation.finish() }
            return try await engine.convert(imageURL: job.sourceURL, options: options) {
                continuation.yield($0)
            }
        }
        current = task

        var lastPreview = Date.distantPast
        for await event in events {
            switch event {
            case .loadingModel: job.status = .loadingModel
            case .encodingImage: job.status = .encoding
            case .generating(let delta, let count, let rate):
                job.status = .generating
                job.rawOutput += delta
                job.tokenCount = count
                job.tokensPerSecond = rate
                if Date().timeIntervalSince(lastPreview) >= previewInterval {
                    job.previewSVG = SVGExtraction.closingPartial(job.rawOutput)
                    lastPreview = Date()
                }
            }
        }

        do {
            let result = try await task.value
            job.rawOutput = result.rawOutput
            job.tokenCount = result.tokenCount
            job.tokensPerSecond = result.tokensPerSecond
            if let svg = result.svg {
                job.svg = svg
                job.previewSVG = svg
                job.status = .finished
                if job.saveBesideSource { saveBesideSource(job) }
            } else {
                job.previewSVG = SVGExtraction.closingPartial(result.rawOutput)
                job.status = .failed(result.extractionError ?? "The model didn't produce an SVG.")
            }
        } catch is CancellationError {
            job.status = .cancelled
        } catch {
            job.status = .failed(error.localizedDescription)
        }
        job.finishedAt = Date()
        current = nil
        onFinished(job)
    }

    // MARK: Output

    private func saveBesideSource(_ job: ConversionJob) {
        guard let svg = job.svg else { return }
        let destination = OutputNaming.svgURL(for: job.sourceURL)
        do {
            try svg.write(to: destination, atomically: true, encoding: .utf8)
            job.savedURL = destination
        } catch {
            job.status = .failed("Couldn't save \(destination.lastPathComponent): \(error.localizedDescription)")
        }
    }

    func save(_ job: ConversionJob, to url: URL) throws {
        guard let svg = job.svg else { return }
        try svg.write(to: url, atomically: true, encoding: .utf8)
        job.savedURL = url
    }

    func copy(_ job: ConversionJob) {
        guard let svg = job.svg else { return }
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(svg, forType: .string)
        pasteboard.setData(Data(svg.utf8), forType: NSPasteboard.PasteboardType(UTType.svg.identifier))
    }

    // MARK: Model download

    func downloadModel() {
        if case .downloading = modelState { return }
        modelState = .downloading(0)
        Task {
            do {
                let url = try await ModelStore.download { fraction in
                    Task { @MainActor in
                        if case .downloading = self.modelState { self.modelState = .downloading(fraction) }
                    }
                }
                if ModelStore.isComplete(url) {
                    modelState = .ready(url)
                } else {
                    modelState = .failed("The download finished but some files are missing.")
                }
            } catch {
                modelState = .failed(error.localizedDescription)
            }
        }
    }

    func useModelFolder(_ url: URL) {
        guard ModelStore.isComplete(url) else {
            modelState = .failed("\(url.lastPathComponent) doesn't contain config.json, tokenizer.json and .safetensors weights.")
            return
        }
        settings.modelPath = url.path
    }
}

/// User preferences, stored in UserDefaults.
struct AppSettings: Equatable, Codable {
    enum Style: String, Codable, CaseIterable, Identifiable {
        case precise
        case creative
        var id: String { rawValue }
        var title: String { self == .precise ? "Precise" : "Creative" }
        var detail: String {
            self == .precise
                ? "Temperature 0. Best for diagrams, logos, charts and CAD."
                : "Temperature 0.6. Better for photos and natural scenes."
        }
        var temperature: Float { self == .precise ? 0 : 0.6 }
    }

    var style: Style = .precise
    var maxTokens = ModelConstants.defaultMaxTokens
    var precision: WeightPrecision = .recommended
    var modelPath: String?

    var generationOptions: GenerationOptions {
        GenerationOptions(temperature: style.temperature, maxTokens: maxTokens)
    }

    static let key = "AppSettings"

    static func load(from defaults: UserDefaults = .standard) -> AppSettings {
        guard let data = defaults.data(forKey: key),
            let settings = try? JSONDecoder().decode(AppSettings.self, from: data)
        else { return AppSettings() }
        return settings
    }

    func save(to defaults: UserDefaults = .standard) {
        if let data = try? JSONEncoder().encode(self) { defaults.set(data, forKey: Self.key) }
    }
}
