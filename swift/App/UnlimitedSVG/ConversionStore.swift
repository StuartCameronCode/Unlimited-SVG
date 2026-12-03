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
    let saveBesideSource: Bool
    /// The precision and temperature this conversion runs with. An image keeps one result per
    /// variant, plus every Creative attempt made with Try Again.
    let variant: ConversionVariant
    /// The sampling seed. Random for each attempt above temperature 0, so it can be reproduced
    /// with the CLI's `--seed`; nil at temperature 0, where the result is always the same.
    let seed: UInt64?
    var status: Status = .queued
    var rawOutput = ""
    var previewSVG: String?
    var svg: String?
    var tokenCount = 0
    var tokensPerSecond = 0.0
    var startedAt: Date?
    var finishedAt: Date?
    var savedURL: URL?

    init(sourceURL: URL, saveBesideSource: Bool, variant: ConversionVariant, seed: UInt64? = nil) {
        self.sourceURL = sourceURL
        self.saveBesideSource = saveBesideSource
        self.variant = variant
        self.seed = variant.temperature > 0 ? (seed ?? UInt64.random(in: 1 ... 999_999)) : nil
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
            if settings.modelPath != oldValue.modelPath {
                engine = nil
                refreshModelState()
            }
            if settings.variant != oldValue.variant { showCurrentVariant() }
        }
    }

    @ObservationIgnored private let defaults: UserDefaults
    /// One model is loaded at a time; a job with another precision replaces it.
    @ObservationIgnored private var engine: (precision: WeightPrecision, engine: any ConversionEngine)?
    @ObservationIgnored private let makeEngine: (URL, WeightPrecision) -> any ConversionEngine
    @ObservationIgnored private var worker: Task<Void, Never>?
    @ObservationIgnored private var current: Task<ConversionResult, Error>?
    @ObservationIgnored var onFinished: (ConversionJob) -> Void = { _ in }
    @ObservationIgnored var previewInterval: TimeInterval = 0.4

    init(
        modelDirectory: URL? = nil, defaults: UserDefaults = .standard,
        makeEngine: @escaping (URL, WeightPrecision) -> any ConversionEngine = {
            SVGConverter(modelDirectory: $0, precision: $1)
        }
    ) {
        self.defaults = defaults
        self.settings = AppSettings.load(from: defaults)
        self.makeEngine = makeEngine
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
        let variant = settings.variant
        let added = urls.filter(Self.isImage).map {
            ConversionJob(sourceURL: $0, saveBesideSource: saveBesideSource, variant: variant)
        }
        guard !added.isEmpty else { return [] }
        jobs.append(contentsOf: added)
        selectedJobID = added.first?.id
        startWorker()
        return added
    }

    /// Shows `job` and sets the toolbar's precision and style to the ones it was made with.
    func select(_ job: ConversionJob) {
        selectedJobID = job.id
        settings.variant = job.variant
    }

    /// The selected image's result for `variant`, if it has one that is done or on its way.
    func job(for sourceURL: URL, variant: ConversionVariant) -> ConversionJob? {
        jobs.last {
            $0.sourceURL == sourceURL && $0.variant == variant
                && ($0.status.isActive || $0.status == .finished)
        }
    }

    /// Every attempt at `job`'s image and variant, oldest first.
    func attempts(of job: ConversionJob) -> [ConversionJob] {
        jobs.filter { $0.sourceURL == job.sourceURL && $0.variant == job.variant }
    }

    /// Whether Try Again applies to the selected job: a Creative result can be redrawn with a new
    /// seed, and any failed or cancelled one converted again. Precise would only repeat itself.
    var canTryAgain: Bool {
        guard let job = selectedJob, !job.status.isActive else { return false }
        return job.variant.temperature > 0 || job.status != .finished
    }

    /// Converts the selected image again with the same precision and temperature and a new seed.
    /// A finished attempt is kept beside the new one; a failed or cancelled one is replaced.
    func tryAgain() {
        guard canTryAgain, let selected = selectedJob else { return }
        if selected.status != .finished { jobs.removeAll { $0.id == selected.id } }
        let job = ConversionJob(sourceURL: selected.sourceURL, saveBesideSource: false, variant: selected.variant)
        jobs.append(job)
        selectedJobID = job.id
        startWorker()
    }

    /// After the precision or style changes: show the selected image's result for the new variant,
    /// converting it only if there isn't one yet. Earlier results stay, so switching back is instant.
    private func showCurrentVariant() {
        guard let selected = selectedJob else { return }
        let variant = settings.variant
        guard selected.variant != variant else { return }
        if let existing = job(for: selected.sourceURL, variant: variant) {
            selectedJobID = existing.id
            return
        }
        // A failed or cancelled attempt at this variant is replaced by a new one.
        jobs.removeAll { $0.sourceURL == selected.sourceURL && $0.variant == variant }
        let job = ConversionJob(sourceURL: selected.sourceURL, saveBesideSource: false, variant: variant)
        jobs.append(job)
        selectedJobID = job.id
        startWorker()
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

    private func engineForRun(precision: WeightPrecision) -> (any ConversionEngine)? {
        if let engine, engine.precision == precision { return engine.engine }
        guard case .ready(let directory) = modelState else { return nil }
        engine = nil  // release the other precision's weights first
        let made = makeEngine(directory, precision)
        engine = (precision, made)
        return made
    }

    private func run(_ job: ConversionJob) async {
        guard let engine = engineForRun(precision: job.variant.precision) else {
            job.status = .failed("The model isn't installed. Download it from the main window.")
            onFinished(job)
            return
        }
        job.status = .loadingModel
        job.startedAt = Date()
        let options = job.variant.generationOptions(maxTokens: settings.maxTokens, seed: job.seed)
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

/// What a conversion's result depends on besides the image (and, above temperature 0, the seed).
struct ConversionVariant: Hashable, Codable {
    var precision: WeightPrecision
    var temperature: Float

    var style: AppSettings.Style { temperature > 0 ? .creative : .precise }

    func generationOptions(maxTokens: Int, seed: UInt64? = nil) -> GenerationOptions {
        GenerationOptions(temperature: temperature, maxTokens: maxTokens, seed: seed)
    }

    var title: String {
        temperature > 0
            ? "\(precision.title) · Creative \(AppSettings.format(temperature))"
            : "\(precision.title) · Precise"
    }
}

extension WeightPrecision {
    var title: String {
        switch self {
        case .float32Vision: return "Balanced"
        case .float32: return "Full precision"
        case .decoder8bit: return "8-bit decoder"
        case .decoder4bit: return "4-bit decoder"
        case .bfloat16: return "bfloat16"
        case .float32Decoder: return "Float32 decoder"
        }
    }

    /// The precisions the app offers, best trade-off first.
    static let appChoices: [WeightPrecision] = [.float32Vision, .float32, .decoder8bit, .decoder4bit, .bfloat16]

    var detail: String {
        switch self {
        case .float32Vision: return "Float32 vision, bfloat16 decoder. Fast; usually close to the original model."
        case .float32: return "Matches the original model exactly. About half the speed, ~15 GB."
        case .decoder8bit: return "Less memory; lower fidelity."
        case .decoder4bit: return "Least memory; lowest fidelity."
        case .bfloat16: return "Everything in bfloat16. Lower fidelity; long outputs can loop."
        case .float32Decoder: return "bfloat16 vision, float32 decoder. For comparison only."
        }
    }
}

/// User preferences, stored in UserDefaults.
struct AppSettings: Equatable, Codable {
    enum Style: String, Codable, CaseIterable, Identifiable {
        case precise
        case creative
        var id: String { rawValue }
        var title: String { self == .precise ? "Precise" : "Creative" }
    }

    static let defaultCreativeTemperature: Float = 0.6

    /// 0 is Precise; anything above is Creative.
    var temperature: Float = 0
    /// The temperature Creative uses, kept while Precise is chosen.
    var creativeTemperature: Float = Self.defaultCreativeTemperature
    var maxTokens = ModelConstants.defaultMaxTokens
    var precision: WeightPrecision = .recommended
    var modelPath: String?

    init() {}

    /// The toolbar's Precise/Creative switch: Creative brings back the last Creative temperature.
    var style: Style {
        get { temperature > 0 ? .creative : .precise }
        set { temperature = newValue == .precise ? 0 : creativeTemperature }
    }

    /// The Settings slider, 0–1 in steps of 0.05. Above 0 it also becomes Creative's temperature.
    var temperatureSetting: Float {
        get { temperature }
        set {
            let rounded = Self.round(newValue)
            temperature = rounded
            if rounded > 0 { creativeTemperature = rounded }
        }
    }

    var styleDetail: String {
        temperature > 0
            ? "Temperature \(Self.format(temperature)). Better for photos and natural scenes; Try Again draws another."
            : "Temperature 0. Best for diagrams, logos, charts and CAD."
    }

    var generationOptions: GenerationOptions {
        variant.generationOptions(maxTokens: maxTokens)
    }

    var variant: ConversionVariant {
        get { ConversionVariant(precision: precision, temperature: temperature) }
        set {
            precision = newValue.precision
            temperatureSetting = newValue.temperature
        }
    }

    static func round(_ value: Float) -> Float {
        (min(max(value, 0), 1) * 20).rounded() / 20
    }

    static func format(_ value: Float) -> String {
        Double(value).formatted(.number.precision(.fractionLength(1 ... 2)))
    }

    private enum CodingKeys: String, CodingKey {
        case temperature, creativeTemperature, maxTokens, precision, modelPath
        case style  // before the temperature slider: "precise" or "creative" (0.6)
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = AppSettings()
        creativeTemperature =
            try container.decodeIfPresent(Float.self, forKey: .creativeTemperature) ?? defaults.creativeTemperature
        if let temperature = try container.decodeIfPresent(Float.self, forKey: .temperature) {
            self.temperature = temperature
        } else if try container.decodeIfPresent(Style.self, forKey: .style) == .creative {
            temperature = creativeTemperature
        }
        maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens) ?? defaults.maxTokens
        precision = (try? container.decodeIfPresent(WeightPrecision.self, forKey: .precision)) ?? defaults.precision
        modelPath = try container.decodeIfPresent(String.self, forKey: .modelPath)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(temperature, forKey: .temperature)
        try container.encode(creativeTemperature, forKey: .creativeTemperature)
        try container.encode(maxTokens, forKey: .maxTokens)
        try container.encode(precision, forKey: .precision)
        try container.encodeIfPresent(modelPath, forKey: .modelPath)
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
