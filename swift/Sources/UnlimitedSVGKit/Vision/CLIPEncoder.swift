import Foundation
import MLX
import MLXFast
import MLXNN

/// CLIP-L from DeepEncoder (`model.vision_model`). SAM features replace its patch embeddings.
final class CLIPEmbeddings: Module {
    @ParameterInfo(key: "class_embedding") var classEmbedding: MLXArray
    /// Class position plus the 32 × 32 grid, already resized from 16 × 16.
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    override init() {
        let dim = ModelConstants.clipWidth
        let positions = ModelConstants.featureGrid * ModelConstants.featureGrid + 1
        _classEmbedding.wrappedValue = MLXArray.zeros([dim])
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: positions, dimensions: dim)
    }

    /// `patchEmbeds`: `[B, tokens, dim]`.
    func callAsFunction(_ patchEmbeds: MLXArray) -> MLXArray {
        let b = patchEmbeds.dim(0)
        let cls = broadcast(
            classEmbedding.reshaped(1, 1, -1).asType(patchEmbeds.dtype),
            to: [b, 1, classEmbedding.dim(0)])
        let tokens = concatenated([cls, patchEmbeds], axis: 1)
        return tokens + positionEmbedding.weight[..<tokens.dim(1)].asType(tokens.dtype)
    }
}

final class CLIPAttention: Module {
    let numHeads: Int
    let scale: Float

    @ModuleInfo(key: "qkv_proj") var qkvProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(dim: Int, numHeads: Int) {
        self.numHeads = numHeads
        self.scale = pow(Float(dim / numHeads), -0.5)
        _qkvProj.wrappedValue = Linear(dim, dim * 3, bias: true)
        _outProj.wrappedValue = Linear(dim, dim, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, n) = (x.dim(0), x.dim(1))
        let qkv = qkvProj(x).reshaped(b, n, 3, numHeads, -1).transposed(2, 0, 3, 1, 4)
        let out = MLXFast.scaledDotProductAttention(
            queries: qkv[0], keys: qkv[1], values: qkv[2], scale: scale, mask: .none)
        return outProj(out.transposed(0, 2, 1, 3).reshaped(b, n, -1))
    }
}

final class CLIPMLP: Module, UnaryLayer {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(dim: Int, hidden: Int) {
        _fc1.wrappedValue = Linear(dim, hidden)
        _fc2.wrappedValue = Linear(hidden, dim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = fc1(x)
        return fc2(h * sigmoid(1.702 * h))
    }
}

final class CLIPLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: CLIPAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo var mlp: CLIPMLP

    init(dim: Int, heads: Int, hidden: Int) {
        _layerNorm1.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
        _selfAttn.wrappedValue = CLIPAttention(dim: dim, numHeads: heads)
        _layerNorm2.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
        _mlp.wrappedValue = CLIPMLP(dim: dim, hidden: hidden)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(layerNorm1(x))
        return h + mlp(layerNorm2(h))
    }
}

final class CLIPTransformer: Module {
    @ModuleInfo var layers: [CLIPLayer]

    override init() {
        _layers.wrappedValue = (0 ..< ModelConstants.clipDepth).map { _ in
            CLIPLayer(
                dim: ModelConstants.clipWidth, heads: ModelConstants.clipHeads,
                hidden: ModelConstants.clipMLP)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        layers.reduce(x) { $1($0) }
    }
}

final class CLIPEncoder: Module {
    @ModuleInfo var embeddings: CLIPEmbeddings
    @ModuleInfo(key: "pre_layrnorm") var preLayerNorm: LayerNorm
    @ModuleInfo var transformer: CLIPTransformer

    override init() {
        _embeddings.wrappedValue = CLIPEmbeddings()
        _preLayerNorm.wrappedValue = LayerNorm(dimensions: ModelConstants.clipWidth, eps: 1e-5)
        _transformer.wrappedValue = CLIPTransformer()
    }

    /// SAM features `[B, 32, 32, 1024]` → `[B, 1025, 1024]` (class token first).
    func callAsFunction(samFeatures: MLXArray) -> MLXArray {
        let b = samFeatures.dim(0)
        let patches = samFeatures.reshaped(b, -1, samFeatures.dim(-1))
        return transformer(preLayerNorm(embeddings(patches)))
    }
}

final class Projector: Module {
    @ModuleInfo var layers: Linear

    init(inputDims: Int, outputDims: Int) {
        _layers.wrappedValue = Linear(inputDims, outputDims)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { layers(x) }
}
