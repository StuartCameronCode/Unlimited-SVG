import Foundation

/// A conversion's token ids and settings, written by the CLI's `--tokens` option.
///
/// It has the same shape as the `tokens.json` that `tools/reference/run_reference.py` writes for the
/// PyTorch reference, so `tools/compare/compare_runs.py` can diff the two token for token.
public struct ConversionRecord: Codable, Sendable, Equatable {
    public var engine: String
    public var precision: String
    public var temperature: Float
    public var seed: UInt64?
    public var maxTokens: Int
    public var stopReason: String
    public var tokenCount: Int
    public var encodeSeconds: Double
    public var generateSeconds: Double
    public var tokens: [Int]

    public init(
        engine: String = "mlx-swift", precision: String, temperature: Float, seed: UInt64?,
        maxTokens: Int, stopReason: String, tokenCount: Int, encodeSeconds: Double,
        generateSeconds: Double, tokens: [Int]
    ) {
        self.engine = engine
        self.precision = precision
        self.temperature = temperature
        self.seed = seed
        self.maxTokens = maxTokens
        self.stopReason = stopReason
        self.tokenCount = tokenCount
        self.encodeSeconds = encodeSeconds
        self.generateSeconds = generateSeconds
        self.tokens = tokens
    }

    public init(result: ConversionResult, precision: WeightPrecision, options: GenerationOptions) {
        self.init(
            precision: precision.rawValue, temperature: options.temperature, seed: options.seed,
            maxTokens: options.maxTokens, stopReason: result.stopReason.rawValue,
            tokenCount: result.tokenCount, encodeSeconds: result.encodeSeconds,
            generateSeconds: result.generateSeconds, tokens: result.tokenIds)
    }

    public func jsonData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }
}
