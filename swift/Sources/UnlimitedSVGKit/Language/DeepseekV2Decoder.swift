import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// DeepSeek-V2 decoder with plain multi-head attention (`use_mla: false`) and MoE MLPs.
final class DecoderAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    let rope: RoPE

    init(_ config: LanguageConfiguration) {
        numHeads = config.numAttentionHeads
        numKVHeads = config.numKeyValueHeads
        headDim = config.headDim
        scale = pow(Float(headDim), -0.5)
        let dim = config.hiddenSize
        _qProj.wrappedValue = Linear(dim, numHeads * headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(numHeads * headDim, dim, bias: false)
        rope = RoPE(dimensions: headDim, traditional: false, base: config.ropeTheta)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        var q = qProj(x).reshaped(b, l, numHeads, -1).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(b, l, numKVHeads, -1).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, numKVHeads, -1).transposed(0, 2, 1, 3)
        let offset = cache?.offset ?? 0
        q = rope(q, offset: offset)
        k = rope(k, offset: offset)
        let out = attentionWithCacheUpdate(
            queries: q, keys: k, values: v, cache: cache, scale: scale, mask: mask)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

final class DecoderMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dim: Int, hidden: Int) {
        _gateProj.wrappedValue = Linear(dim, hidden, bias: false)
        _upProj.wrappedValue = Linear(dim, hidden, bias: false)
        _downProj.wrappedValue = Linear(hidden, dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class MoEGate: Module {
    let topK: Int
    let normalize: Bool
    let scalingFactor: Float
    var weight: MLXArray

    init(_ config: LanguageConfiguration) {
        topK = config.numExpertsPerTok
        normalize = config.normTopkProb
        scalingFactor = config.routedScalingFactor
        weight = MLXArray.zeros([config.nRoutedExperts, config.hiddenSize])
    }

    /// Greedy softmax routing: returns expert indices and float32 weights, both `[..., topK]`.
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).transposed())
        let scores = softmax(logits, axis: -1)
        let indices = argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        var weights = takeAlong(scores, indices, axis: -1)
        if topK > 1 && normalize {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20)
        }
        return (indices, weights * scalingFactor)
    }
}

final class DecoderMoE: Module, UnaryLayer {
    @ModuleInfo var gate: MoEGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: DecoderMLP

    init(_ config: LanguageConfiguration) {
        _gate.wrappedValue = MoEGate(config)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts)
        _sharedExperts.wrappedValue = DecoderMLP(
            dim: config.hiddenSize, hidden: config.moeIntermediateSize * config.nSharedExperts)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = gate(x)
        let routed = switchMLP(x, indices)
        let combined = (routed * expandedDimensions(weights, axis: -1)).sum(axis: -2)
        return combined.asType(x.dtype) + sharedExperts(x)
    }
}

final class DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: DecoderAttention
    @ModuleInfo var mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: LanguageConfiguration, index: Int) {
        _selfAttn.wrappedValue = DecoderAttention(config)
        if index >= config.firstKDenseReplace {
            _mlp.wrappedValue = DecoderMoE(config)
        } else {
            _mlp.wrappedValue = DecoderMLP(dim: config.hiddenSize, hidden: config.intermediateSize)
        }
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionLayerNorm(h))
    }
}
