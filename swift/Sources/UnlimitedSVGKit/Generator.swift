import Foundation
import MLX
import MLXLMCommon
import MLXRandom
import Tokenizers

public struct GenerationOptions: Sendable, Equatable, Codable {
    /// 0 decodes greedily. The README suggests 0–0.3 for diagrams, 0.5–0.8 for photos.
    public var temperature: Float
    public var maxTokens: Int
    /// Stop as soon as `</svg>` appears, rather than waiting for the end-of-sequence token.
    public var stopAtSVGEnd: Bool
    public var seed: UInt64?

    public init(
        temperature: Float = 0, maxTokens: Int = ModelConstants.defaultMaxTokens,
        stopAtSVGEnd: Bool = true, seed: UInt64? = nil
    ) {
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.stopAtSVGEnd = stopAtSVGEnd
        self.seed = seed
    }
}

public enum StopReason: String, Sendable {
    case endOfSequence
    case svgClosed
    case maxTokens
    case cancelled
}

/// Turns a token stream into text deltas without splitting multi-byte characters.
struct StreamingDetokenizer {
    let tokenizer: any Tokenizers.Tokenizer
    var segment = [Int]()
    var emitted = 0

    init(tokenizer: any Tokenizers.Tokenizer) { self.tokenizer = tokenizer }

    mutating func append(_ token: Int) -> String {
        segment.append(token)
        let text = tokenizer.decode(tokens: segment, skipSpecialTokens: false)
        if text.hasSuffix("\u{FFFD}") { return "" }
        let delta = String(text.dropFirst(emitted))
        emitted = text.count
        if segment.count >= 32 {
            segment.removeAll(keepingCapacity: true)
            emitted = 0
        }
        return delta
    }
}

/// Prefill on prompt embeddings, then token-by-token decoding with a KV cache.
public struct SVGTokenGenerator {
    public let model: UnlimitedSVGModel
    public let tokenizer: any Tokenizers.Tokenizer

    public init(model: UnlimitedSVGModel, tokenizer: any Tokenizers.Tokenizer) {
        self.model = model
        self.tokenizer = tokenizer
    }

    func sample(_ logits: MLXArray, temperature: Float) -> MLXArray {
        if temperature <= 0 { return argMax(logits, axis: -1) }
        return categorical(logits * (1 / temperature))
    }

    /// Calls `onToken(token, textDelta)` for each token; return false to stop.
    @discardableResult
    public func generate(
        embeddings: MLXArray, options: GenerationOptions,
        onToken: (Int, String) -> Bool
    ) -> StopReason {
        if let seed = options.seed { MLXRandom.seed(seed) }
        let cache = model.newCache()
        let eos = model.config.eosTokenId
        var detokenizer = StreamingDetokenizer(tokenizer: tokenizer)
        var tail = ""

        func step(_ logits: MLXArray) -> MLXArray {
            sample(logits[0..., -1, 0...].asType(.float32), temperature: options.temperature)
        }

        var current = step(model(embeddings: embeddings, cache: cache))
        asyncEval(current)
        for index in 0 ..< options.maxTokens {
            var next: MLXArray?
            if index + 1 < options.maxTokens {
                next = step(model(tokenArray: current.reshaped(1, 1), cache: cache))
                asyncEval(next!)
            }
            let token = current.item(Int.self)
            if token == eos { return .endOfSequence }
            let delta = detokenizer.append(token)
            if !onToken(token, delta) { return .cancelled }
            if options.stopAtSVGEnd && !delta.isEmpty {
                tail = String((tail + delta).suffix(16))
                if tail.contains("</svg>") { return .svgClosed }
            }
            if index % 512 == 511 { Memory.clearCache() }
            guard let next else { break }
            current = next
        }
        return .maxTokens
    }
}

extension UnlimitedSVGModel {
    func callAsFunction(tokenArray: MLXArray, cache: [KVCache]) -> MLXArray {
        callAsFunction(embeddings: model.embedTokens(tokenArray), cache: cache)
    }
}
