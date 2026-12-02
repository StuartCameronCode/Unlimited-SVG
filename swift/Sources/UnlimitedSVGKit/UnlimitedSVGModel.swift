import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// `model.*` in the checkpoint: DeepEncoder, projector and the DeepSeek-V2 decoder body.
final class UnlimitedSVGInner: Module {
    @ModuleInfo(key: "sam_model") var samModel: SAMEncoder
    @ModuleInfo(key: "vision_model") var visionModel: CLIPEncoder
    @ModuleInfo var projector: Projector
    @ParameterInfo(key: "image_newline") var imageNewline: MLXArray
    @ParameterInfo(key: "view_seperator") var viewSeparator: MLXArray
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [DecoderLayer]
    @ModuleInfo var norm: RMSNorm

    init(_ config: LanguageConfiguration) {
        _samModel.wrappedValue = SAMEncoder()
        _visionModel.wrappedValue = CLIPEncoder()
        _projector.wrappedValue = Projector(
            inputDims: ModelConstants.projectorInput, outputDims: config.hiddenSize)
        _imageNewline.wrappedValue = MLXArray.zeros([config.hiddenSize])
        _viewSeparator.wrappedValue = MLXArray.zeros([config.hiddenSize])
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { DecoderLayer(config, index: $0) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }
}

/// Intermediate vision outputs, exposed for parity tests.
public struct VisionFeatures {
    /// `[1, 32, 32, 1024]`
    public var sam: MLXArray
    /// `[1, 1025, 1024]`
    public var clip: MLXArray
    /// `[1, 1024, hidden]`
    public var projected: MLXArray
    /// `[1057, hidden]`: rows with newline columns, then the view separator.
    public var merged: MLXArray
}

/// Unlimited-SVG: DeepSeek-OCR's DeepEncoder plus a DeepSeek-V2 MoE decoder.
public final class UnlimitedSVGModel: Module {
    public let config: LanguageConfiguration
    @ModuleInfo var model: UnlimitedSVGInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ config: LanguageConfiguration) {
        self.config = config
        _model.wrappedValue = UnlimitedSVGInner(config)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }

    /// The decoder's compute dtype (that of the token embeddings).
    public var dtype: DType {
        if let q = model.embedTokens as? QuantizedEmbedding { return q.scales.dtype }
        return model.embedTokens.weight.dtype
    }

    /// Runs DeepEncoder on `[1, 2048, 2048, 3]` pixels in [-1, 1].
    public func encodeImage(_ pixels: MLXArray) -> VisionFeatures {
        let pixels = pixels.asType(model.samModel.posEmbed.dtype)
        let sam = model.samModel(pixels)
        eval(sam)
        let clip = model.visionModel(samFeatures: sam)
        let samTokens = sam.reshaped(sam.dim(0), -1, sam.dim(-1))
        let features = concatenated([clip[0..., 1...], samTokens], axis: -1)
        let projected = model.projector(features)

        let grid = ModelConstants.featureGrid
        let hidden = projected.dim(-1)
        let rows = projected[0].reshaped(grid, grid, hidden)
        let newline = broadcast(
            model.imageNewline.asType(rows.dtype).reshaped(1, 1, hidden), to: [grid, 1, hidden])
        let withNewlines = concatenated([rows, newline], axis: 1).reshaped(-1, hidden)
        let merged = concatenated(
            [withNewlines, model.viewSeparator.asType(rows.dtype).reshaped(1, hidden)], axis: 0)
        eval(clip, projected, merged)
        return VisionFeatures(sam: sam, clip: clip, projected: projected, merged: merged)
    }

    public func newCache() -> [KVCache] {
        (0 ..< config.numHiddenLayers).map { _ in KVCacheSimple() }
    }

    func embed(_ tokens: [Int]) -> MLXArray {
        model.embedTokens(MLXArray(tokens.map { Int32($0) }).reshaped(1, -1))
    }

    /// Prompt embeddings with the image features placed at the image-token positions.
    public func promptEmbeddings(prompt: PromptTokens, imageFeatures: MLXArray) -> MLXArray {
        let tokens = embed(prompt.ids)
        let features = imageFeatures.asType(tokens.dtype)
        let range = prompt.imageRange
        precondition(range.count == features.dim(0), "image features don't match the prompt")
        var parts = [MLXArray]()
        if range.lowerBound > 0 { parts.append(tokens[0..., ..<range.lowerBound]) }
        parts.append(features.reshaped(1, range.count, -1))
        if range.upperBound < prompt.ids.count { parts.append(tokens[0..., range.upperBound...]) }
        return concatenated(parts, axis: 1)
    }

    /// Decoder forward pass on embeddings `[1, L, hidden]`; returns logits for every position.
    public func callAsFunction(embeddings: MLXArray, cache: [KVCache]) -> MLXArray {
        var h = embeddings
        let mask = createAttentionMask(h: h, cache: cache.first)
        for (layer, layerCache) in zip(model.layers, cache) {
            h = layer(h, mask: mask, cache: layerCache)
        }
        return lmHead(model.norm(h))
    }

    public func callAsFunction(tokens: [Int], cache: [KVCache]) -> MLXArray {
        callAsFunction(embeddings: embed(tokens), cache: cache)
    }
}
