import Foundation

/// Decoder settings read from the checkpoint's `config.json`.
public struct LanguageConfiguration: Codable, Sendable, Equatable {
    public var hiddenSize: Int = 1280
    public var intermediateSize: Int = 6848
    public var moeIntermediateSize: Int = 896
    public var numHiddenLayers: Int = 12
    public var numAttentionHeads: Int = 10
    public var numKeyValueHeads: Int = 10
    public var nRoutedExperts: Int = 64
    public var nSharedExperts: Int = 2
    public var numExpertsPerTok: Int = 6
    public var firstKDenseReplace: Int = 1
    public var vocabSize: Int = 129280
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 10_000
    public var routedScalingFactor: Float = 1
    public var normTopkProb: Bool = false
    public var bosTokenId: Int = 0
    public var eosTokenId: Int = 1

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case nRoutedExperts = "n_routed_experts"
        case nSharedExperts = "n_shared_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case firstKDenseReplace = "first_k_dense_replace"
        case vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case routedScalingFactor = "routed_scaling_factor"
        case normTopkProb = "norm_topk_prob"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = LanguageConfiguration()
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? d.hiddenSize
        intermediateSize =
            try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? d.intermediateSize
        moeIntermediateSize =
            try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? d.moeIntermediateSize
        numHiddenLayers =
            try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? d.numHiddenLayers
        numAttentionHeads =
            try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? d.numAttentionHeads
        numKeyValueHeads =
            try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        nRoutedExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? d.nRoutedExperts
        nSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? d.nSharedExperts
        numExpertsPerTok =
            try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? d.numExpertsPerTok
        firstKDenseReplace =
            try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? d.firstKDenseReplace
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? d.vocabSize
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? d.rmsNormEps
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? d.ropeTheta
        routedScalingFactor =
            try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? d.routedScalingFactor
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? d.normTopkProb
        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId) ?? d.bosTokenId
        eosTokenId = try c.decodeIfPresent(Int.self, forKey: .eosTokenId) ?? d.eosTokenId
    }

    public var headDim: Int { hiddenSize / numAttentionHeads }

    public static func load(from modelDirectory: URL) throws -> LanguageConfiguration {
        let data = try Data(contentsOf: modelDirectory.appending(path: "config.json"))
        return try JSONDecoder().decode(LanguageConfiguration.self, from: data)
    }
}

/// Fixed constants of the DeepEncoder vision stack and of the 2048 × 2048 SVG prompt.
public enum ModelConstants {
    public static let imageSize = 2048
    public static let patchSize = 16
    /// SAM grid at 2048 px: 128 × 128 patches.
    public static let samGrid = imageSize / patchSize
    /// SAM was trained at 1024 px, so its tables cover a 64 × 64 grid.
    public static let samTrainedGrid = 64
    public static let samWidth = 768
    public static let samDepth = 12
    public static let samHeads = 12
    public static let samWindow = 14
    public static let samGlobalBlocks: Set<Int> = [2, 5, 8, 11]
    public static let samNeckChannels = 256
    /// Output grid after the two stride-2 convolutions: 32 × 32.
    public static let featureGrid = samGrid / 4

    public static let clipWidth = 1024
    public static let clipDepth = 24
    public static let clipHeads = 16
    public static let clipMLP = 4096
    public static let clipTrainedGrid = 16

    public static let projectorInput = 2048

    public static let imageTokenId = 128815
    /// 32 rows of (32 features + newline) plus the view separator.
    public static let imageTokenCount = featureGrid * (featureGrid + 1) + 1
    public static let paddingGray: UInt8 = 127
    public static let defaultMaxTokens = 30_000
    public static let repositoryId = "baidu/Unlimited-SVG"
}
