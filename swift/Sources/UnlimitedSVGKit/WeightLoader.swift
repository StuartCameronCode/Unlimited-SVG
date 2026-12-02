import Foundation
import MLX
import MLXNN

public enum WeightLoadingError: LocalizedError {
    case noWeights(URL)
    case missingKey(String)

    public var errorDescription: String? {
        switch self {
        case .noWeights(let url): return "No .safetensors files in \(url.path)."
        case .missingKey(let key): return "The checkpoint has no \(key)."
        }
    }
}

/// Precision of the loaded weights.
///
/// The vision encoder is the precision-sensitive part: in bfloat16 its features drift enough
/// that long SVGs diverge from the reference (for example, a logo degrading into 11k tokens of
/// overdrawn paths). Every mode except `bfloat16` keeps it in float32.
public enum WeightPrecision: String, Sendable, CaseIterable, Codable {
    /// float32 vision encoder, bfloat16 decoder. The default: close to float32 quality at bfloat16 speed.
    case float32Vision
    /// Everything in float32; matches the PyTorch float32 reference token for token.
    case float32
    /// Everything in bfloat16 (the checkpoint dtype). Least memory, lowest fidelity.
    case bfloat16
    /// bfloat16 vision encoder, float32 decoder. For comparison only.
    case float32Decoder
    /// float32 vision encoder, 8-bit decoder.
    case decoder8bit
    /// float32 vision encoder, 4-bit decoder.
    case decoder4bit

    public static let recommended = WeightPrecision.float32Vision
}

extension WeightPrecision {
    func dtype(isVision: Bool) -> DType {
        switch self {
        case .float32: return .float32
        case .float32Vision, .decoder8bit, .decoder4bit: return isVision ? .float32 : .bfloat16
        case .float32Decoder: return isVision ? .bfloat16 : .float32
        case .bfloat16: return .bfloat16
        }
    }
}

/// Converts the official PyTorch checkpoint into this module tree.
public enum WeightLoader {
    static let convKeys: Set<String> = [
        "model.sam_model.patch_embed.proj.weight",
        "model.sam_model.neck.0.weight",
        "model.sam_model.neck.2.weight",
        "model.sam_model.net_2.weight",
        "model.sam_model.net_3.weight",
    ]

    static let ignoredKeys: Set<String> = [
        "model.vision_model.embeddings.patch_embedding.weight",
        "model.vision_model.embeddings.position_ids",
    ]

    static let neckRenames = ["0": "conv1", "1": "ln1", "2": "conv2", "3": "ln2"]

    public static func loadCheckpoint(from directory: URL) throws -> [String: MLXArray] {
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil
        )
        .filter { $0.pathExtension == "safetensors" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw WeightLoadingError.noWeights(directory) }
        var weights = [String: MLXArray]()
        for file in files {
            for (key, value) in try loadArrays(url: file) { weights[key] = value }
        }
        return weights
    }

    /// Maps checkpoint keys and tensors onto `UnlimitedSVGModel`.
    public static func sanitize(_ checkpoint: [String: MLXArray], dtype: DType? = nil) throws
        -> [String: MLXArray]
    {
        var out = [String: MLXArray]()
        var experts = [String: [Int: MLXArray]]()

        for (key, value) in checkpoint {
            if ignoredKeys.contains(key) { continue }
            var key = key
            var value = value

            if let expert = parseExpertKey(key) {
                experts[expert.stackedKey, default: [:]][expert.index] = value
                continue
            }
            if convKeys.contains(key) {
                value = value.transposed(0, 2, 3, 1)
            }
            if key.hasPrefix("model.sam_model.neck.") {
                var parts = key.split(separator: ".").map(String.init)
                parts[3] = neckRenames[parts[3]] ?? parts[3]
                key = parts.joined(separator: ".")
            }
            out[key] = value
        }

        for (key, byIndex) in experts {
            let ordered = (0 ..< byIndex.count).map { i -> MLXArray in
                guard let w = byIndex[i] else { fatalError("missing expert \(i) for \(key)") }
                return w
            }
            out[key] = stacked(ordered, axis: 0)
        }

        // Cast first: the tables are resized in float32 and stored in the target dtype.
        if let dtype {
            for (key, value) in out where value.dtype.isFloatingPoint && value.dtype != dtype {
                out[key] = value.asType(dtype)
            }
        }
        try resizePositionTables(&out)
        return out
    }

    struct ExpertKey {
        var stackedKey: String
        var index: Int
    }

    /// `model.layers.L.mlp.experts.E.gate_proj.weight` → `model.layers.L.mlp.switch_mlp.gate_proj.weight`.
    static func parseExpertKey(_ key: String) -> ExpertKey? {
        let parts = key.split(separator: ".").map(String.init)
        guard parts.count == 8, parts[0] == "model", parts[1] == "layers", parts[3] == "mlp",
            parts[4] == "experts", let index = Int(parts[5])
        else { return nil }
        let stacked = ["model", "layers", parts[2], "mlp", "switch_mlp", parts[6], parts[7]]
        return ExpertKey(stackedKey: stacked.joined(separator: "."), index: index)
    }

    /// Resizes the tables SAM and CLIP were trained with at 1024 px to the 2048 px grid.
    static func resizePositionTables(_ weights: inout [String: MLXArray]) throws {
        let samKey = "model.sam_model.pos_embed"
        guard let samPos = weights[samKey] else { throw WeightLoadingError.missingKey(samKey) }
        let samGrid = ModelConstants.samGrid
        if samPos.dim(1) != samGrid {
            let (h, w, c) = (samPos.dim(1), samPos.dim(2), samPos.dim(3))
            let resized = Interpolation.bicubicAntialiased(
                floats(samPos), height: h, width: w, channels: c, outHeight: samGrid,
                outWidth: samGrid)
            weights[samKey] = MLXArray(resized, [1, samGrid, samGrid, c]).asType(samPos.dtype)
        }

        let clipKey = "model.vision_model.embeddings.position_embedding.weight"
        guard let clipPos = weights[clipKey] else { throw WeightLoadingError.missingKey(clipKey) }
        let grid = ModelConstants.featureGrid
        if clipPos.dim(0) != grid * grid + 1 {
            let c = clipPos.dim(1)
            let source = Int(Double(clipPos.dim(0) - 1).squareRoot())
            let resized = Interpolation.bicubicAntialiased(
                floats(clipPos[1...]), height: source, width: source, channels: c,
                outHeight: grid, outWidth: grid)
            weights[clipKey] = concatenated(
                [clipPos[..<1], MLXArray(resized, [grid * grid, c]).asType(clipPos.dtype)], axis: 0)
        }

        let target = 2 * samGrid - 1
        for block in ModelConstants.samGlobalBlocks {
            for axis in ["h", "w"] {
                let key = "model.sam_model.blocks.\(block).attn.rel_pos_\(axis)"
                guard let table = weights[key] else { throw WeightLoadingError.missingKey(key) }
                if table.dim(0) != target {
                    let resized = Interpolation.linear(
                        floats(table), length: table.dim(0), channels: table.dim(1),
                        outLength: target)
                    weights[key] = MLXArray(resized, [target, table.dim(1)]).asType(table.dtype)
                }
            }
        }
    }

    static func floats(_ array: MLXArray) -> [Float] {
        array.asType(.float32).asArray(Float.self)
    }

    /// Builds the model and loads the checkpoint in `directory`.
    public static func loadModel(
        from directory: URL, precision: WeightPrecision = .recommended
    ) throws -> UnlimitedSVGModel {
        let config = try LanguageConfiguration.load(from: directory)
        let model = UnlimitedSVGModel(config)
        var weights = try sanitize(loadCheckpoint(from: directory), dtype: .float32)
        for (key, value) in weights where value.dtype.isFloatingPoint {
            let target = precision.dtype(isVision: isVisionKey(key))
            if value.dtype != target { weights[key] = value.asType(target) }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])

        switch precision {
        case .decoder8bit: quantizeDecoder(model, bits: 8)
        case .decoder4bit: quantizeDecoder(model, bits: 4)
        default: break
        }
        eval(model)
        return model
    }

    static func isVisionKey(_ key: String) -> Bool {
        ["model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline",
         "model.view_seperator"].contains { key.hasPrefix($0) }
    }

    static func quantizeDecoder(_ model: UnlimitedSVGModel, bits: Int) {
        quantize(model: model, groupSize: 64, bits: bits) { path, _ in
            path.hasPrefix("model.layers.") || path == "lm_head"
        }
    }
}
