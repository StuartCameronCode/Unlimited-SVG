import Foundation
import MLX
import Tokenizers

public enum ConversionProgress: Sendable {
    case loadingModel
    case encodingImage
    /// `delta` is the new text since the previous event.
    case generating(delta: String, tokenCount: Int, tokensPerSecond: Double)
}

public struct ConversionResult: Sendable {
    /// Extracted, well-formed SVG, or nil if the output had none.
    public var svg: String?
    public var rawOutput: String
    /// Generated token ids, without the end-of-sequence token.
    public var tokenIds: [Int]
    public var tokenCount: Int
    public var stopReason: StopReason
    public var encodeSeconds: Double
    public var generateSeconds: Double
    public var extractionError: String?

    public init(
        svg: String?, rawOutput: String, tokenIds: [Int] = [], tokenCount: Int,
        stopReason: StopReason, encodeSeconds: Double = 0, generateSeconds: Double = 0,
        extractionError: String? = nil
    ) {
        self.svg = svg
        self.rawOutput = rawOutput
        self.tokenIds = tokenIds
        self.tokenCount = tokenCount
        self.stopReason = stopReason
        self.encodeSeconds = encodeSeconds
        self.generateSeconds = generateSeconds
        self.extractionError = extractionError
    }

    public var tokensPerSecond: Double {
        generateSeconds > 0 ? Double(tokenCount) / generateSeconds : 0
    }
}

/// Loads the model once and converts images to SVG, one at a time.
public actor SVGConverter {
    public let modelDirectory: URL
    public let precision: WeightPrecision
    private var model: UnlimitedSVGModel?
    private var tokenizer: (any Tokenizers.Tokenizer)?

    public init(modelDirectory: URL, precision: WeightPrecision = .recommended) {
        self.modelDirectory = modelDirectory
        self.precision = precision
    }

    public var isLoaded: Bool { model != nil }

    public func load() async throws {
        if model != nil { return }
        Memory.cacheLimit = 2 * 1024 * 1024 * 1024
        let tokenizer = try await AutoTokenizer.from(modelFolder: modelDirectory)
        let model = try WeightLoader.loadModel(from: modelDirectory, precision: precision)
        self.tokenizer = tokenizer
        self.model = model
    }

    public func unload() {
        model = nil
        tokenizer = nil
        Memory.clearCache()
    }

    public func convert(
        imageURL: URL, options: GenerationOptions = .init(),
        progress: @escaping @Sendable (ConversionProgress) -> Void = { _ in }
    ) async throws -> ConversionResult {
        let image = try ImagePreprocessor.load(url: imageURL)
        return try await convert(image: image, options: options, progress: progress)
    }

    public func convert(
        image: RGBAImage, options: GenerationOptions = .init(),
        progress: @escaping @Sendable (ConversionProgress) -> Void = { _ in }
    ) async throws -> ConversionResult {
        if model == nil {
            progress(.loadingModel)
            try await load()
        }
        guard let model, let tokenizer else { throw CancellationError() }
        try Task.checkCancellation()

        progress(.encodingImage)
        let encodeStart = Date()
        let pixels = ImagePreprocessor.pixelValues(image)
        let features = model.encodeImage(pixels)
        let prompt = PromptTokens.svgPrompt(tokenizer: tokenizer, bos: model.config.bosTokenId)
        let embeddings = model.promptEmbeddings(prompt: prompt, imageFeatures: features.merged)
        eval(embeddings)
        Memory.clearCache()
        let encodeSeconds = Date().timeIntervalSince(encodeStart)
        try Task.checkCancellation()

        let generateStart = Date()
        var raw = ""
        var count = 0
        var tokenIds = [Int]()
        var lastReport = Date.distantPast
        var pending = ""
        let generator = SVGTokenGenerator(model: model, tokenizer: tokenizer)
        let reason = generator.generate(embeddings: embeddings, options: options) { token, delta in
            count += 1
            tokenIds.append(token)
            raw += delta
            pending += delta
            let now = Date()
            if now.timeIntervalSince(lastReport) > 0.1 {
                let rate = Double(count) / max(now.timeIntervalSince(generateStart), 1e-3)
                progress(.generating(delta: pending, tokenCount: count, tokensPerSecond: rate))
                pending = ""
                lastReport = now
            }
            return !Task.isCancelled
        }
        let generateSeconds = Date().timeIntervalSince(generateStart)
        if !pending.isEmpty {
            progress(
                .generating(
                    delta: pending, tokenCount: count,
                    tokensPerSecond: Double(count) / max(generateSeconds, 1e-3)))
        }
        Memory.clearCache()
        if reason == .cancelled { throw CancellationError() }

        var svg: String?
        var extractionError: String?
        do {
            svg = try SVGExtraction.extract(from: raw)
        } catch {
            extractionError = error.localizedDescription
        }
        return ConversionResult(
            svg: svg, rawOutput: raw, tokenIds: tokenIds, tokenCount: count, stopReason: reason,
            encodeSeconds: encodeSeconds, generateSeconds: generateSeconds,
            extractionError: extractionError)
    }
}
