import Foundation
import MLX
import MLXFast
import MLXNN

/// SAM ViT-B image encoder from DeepEncoder (`model.sam_model`), channels-last.
final class SAMAttention: Module {
    let numHeads: Int
    let scale: Float
    let windowSize: Int?

    @ModuleInfo var qkv: Linear
    @ModuleInfo var proj: Linear
    @ParameterInfo(key: "rel_pos_h") var relPosH: MLXArray
    @ParameterInfo(key: "rel_pos_w") var relPosW: MLXArray

    /// Query rows per attention chunk, keeping each dense bias small (12 × 1024 × 16384).
    var chunkRows = 1024

    init(dim: Int, numHeads: Int, inputSize: Int) {
        self.numHeads = numHeads
        self.scale = pow(Float(dim / numHeads), -0.5)
        self.windowSize = nil
        _qkv.wrappedValue = Linear(dim, dim * 3, bias: true)
        _proj.wrappedValue = Linear(dim, dim, bias: true)
        _relPosH.wrappedValue = MLXArray.zeros([2 * inputSize - 1, dim / numHeads])
        _relPosW.wrappedValue = MLXArray.zeros([2 * inputSize - 1, dim / numHeads])
    }

    /// Relative-position lookup `rel_pos[i - j + size - 1]` as `[size, size, headDim]`.
    static func relativeTable(_ relPos: MLXArray, size: Int) -> MLXArray {
        precondition(relPos.dim(0) == 2 * size - 1, "rel_pos must already match the grid")
        var indices = [Int32]()
        indices.reserveCapacity(size * size)
        for i in 0 ..< size {
            for j in 0 ..< size { indices.append(Int32(i - j + size - 1)) }
        }
        return relPos.take(MLXArray(indices), axis: 0).reshaped(size, size, -1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, h, w, _) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let n = h * w
        // [3, B, heads, N, headDim]
        let qkv = self.qkv(x).reshaped(b, n, 3, numHeads, -1).transposed(2, 0, 3, 1, 4)
        let q = qkv[0]
        let k = qkv[1]
        let v = qkv[2]
        let headDim = q.dim(-1)

        // Decomposed relative position terms: [B, heads, h, w, kh] and [B, heads, h, w, kw].
        let rq = q.reshaped(b, numHeads, h, w, headDim)
        let rh = Self.relativeTable(relPosH, size: h).asType(q.dtype)
        let rw = Self.relativeTable(relPosW, size: w).asType(q.dtype)
        let relH = einsum("bnhwc,hkc->bnhwk", rq, rh).reshaped(b, numHeads, n, h, 1)
        let relW = einsum("bnhwc,wkc->bnhwk", rq, rw).reshaped(b, numHeads, n, 1, w)

        let output: MLXArray
        if n <= chunkRows {
            let bias = (relH + relW).reshaped(b, numHeads, n, n)
            output = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .array(bias))
        } else {
            var chunks = [MLXArray]()
            var start = 0
            while start < n {
                let end = min(start + chunkRows, n)
                let bias = (relH[0..., 0..., start ..< end] + relW[0..., 0..., start ..< end])
                    .reshaped(b, numHeads, end - start, n)
                let chunk = MLXFast.scaledDotProductAttention(
                    queries: q[0..., 0..., start ..< end], keys: k, values: v, scale: scale,
                    mask: .array(bias))
                eval(chunk)
                chunks.append(chunk)
                start = end
            }
            output = concatenated(chunks, axis: 2)
        }
        let merged = output.reshaped(b, numHeads, h, w, headDim).transposed(0, 2, 3, 1, 4)
            .reshaped(b, h, w, -1)
        return proj(merged)
    }
}

final class SAMMLP: Module, UnaryLayer {
    @ModuleInfo var lin1: Linear
    @ModuleInfo var lin2: Linear

    init(dim: Int, hidden: Int) {
        _lin1.wrappedValue = Linear(dim, hidden)
        _lin2.wrappedValue = Linear(hidden, dim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        lin2(gelu(lin1(x)))
    }
}

final class SAMBlock: Module {
    let windowSize: Int

    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var attn: SAMAttention
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var mlp: SAMMLP

    init(dim: Int, numHeads: Int, windowSize: Int, globalSize: Int) {
        self.windowSize = windowSize
        _norm1.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _attn.wrappedValue = SAMAttention(
            dim: dim, numHeads: numHeads, inputSize: windowSize > 0 ? windowSize : globalSize)
        _norm2.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _mlp.wrappedValue = SAMMLP(dim: dim, hidden: dim * 4)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shortcut = x
        var h = norm1(x)
        if windowSize > 0 {
            let (height, width) = (h.dim(1), h.dim(2))
            let (windows, padded) = windowPartition(h, windowSize: windowSize)
            h = windowUnpartition(
                attn(windows), windowSize: windowSize, padded: padded, original: (height, width))
        } else {
            h = attn(h)
        }
        let y = shortcut + h
        return y + mlp(norm2(y))
    }
}

/// Splits `[B, H, W, C]` into `[B * windows, ws, ws, C]`, zero-padding the bottom and right.
func windowPartition(_ x: MLXArray, windowSize ws: Int) -> (MLXArray, (Int, Int)) {
    let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    let padH = (ws - h % ws) % ws
    let padW = (ws - w % ws) % ws
    var x = x
    if padH > 0 || padW > 0 {
        x = padded(x, widths: [0, .init((0, padH)), .init((0, padW)), 0])
    }
    let (hp, wp) = (h + padH, w + padW)
    let windows = x.reshaped(b, hp / ws, ws, wp / ws, ws, c).transposed(0, 1, 3, 2, 4, 5)
        .reshaped(-1, ws, ws, c)
    return (windows, (hp, wp))
}

func windowUnpartition(
    _ windows: MLXArray, windowSize ws: Int, padded: (Int, Int), original: (Int, Int)
) -> MLXArray {
    let (hp, wp) = padded
    let (h, w) = original
    let b = windows.dim(0) / (hp * wp / ws / ws)
    let x = windows.reshaped(b, hp / ws, wp / ws, ws, ws, -1).transposed(0, 1, 3, 2, 4, 5)
        .reshaped(b, hp, wp, -1)
    if hp > h || wp > w {
        return x[0..., ..<h, ..<w, 0...]
    }
    return x
}

final class SAMPatchEmbed: Module {
    @ModuleInfo var proj: Conv2d

    init(patchSize: Int, inChannels: Int, dim: Int) {
        _proj.wrappedValue = Conv2d(
            inputChannels: inChannels, outputChannels: dim, kernelSize: .init(patchSize),
            stride: .init(patchSize))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
}

/// `neck` in the checkpoint is an nn.Sequential; its keys are renamed when loading.
final class SAMNeck: Module {
    @ModuleInfo var conv1: Conv2d
    @ModuleInfo var ln1: LayerNorm
    @ModuleInfo var conv2: Conv2d
    @ModuleInfo var ln2: LayerNorm

    init(dim: Int, outChannels: Int) {
        _conv1.wrappedValue = Conv2d(
            inputChannels: dim, outputChannels: outChannels, kernelSize: 1, bias: false)
        _ln1.wrappedValue = LayerNorm(dimensions: outChannels, eps: 1e-6)
        _conv2.wrappedValue = Conv2d(
            inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3, padding: 1,
            bias: false)
        _ln2.wrappedValue = LayerNorm(dimensions: outChannels, eps: 1e-6)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        ln2(conv2(ln1(conv1(x))))
    }
}

final class SAMEncoder: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: SAMPatchEmbed
    /// Already resized to the 128 × 128 grid used at 2048 px.
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo var blocks: [SAMBlock]
    @ModuleInfo var neck: SAMNeck
    @ModuleInfo(key: "net_2") var net2: Conv2d
    @ModuleInfo(key: "net_3") var net3: Conv2d

    override init() {
        let dim = ModelConstants.samWidth
        let grid = ModelConstants.samGrid
        _patchEmbed.wrappedValue = SAMPatchEmbed(
            patchSize: ModelConstants.patchSize, inChannels: 3, dim: dim)
        _posEmbed.wrappedValue = MLXArray.zeros([1, grid, grid, dim])
        _blocks.wrappedValue = (0 ..< ModelConstants.samDepth).map { i in
            SAMBlock(
                dim: dim, numHeads: ModelConstants.samHeads,
                windowSize: ModelConstants.samGlobalBlocks.contains(i) ? 0 : ModelConstants.samWindow,
                globalSize: grid)
        }
        _neck.wrappedValue = SAMNeck(dim: dim, outChannels: ModelConstants.samNeckChannels)
        _net2.wrappedValue = Conv2d(
            inputChannels: 256, outputChannels: 512, kernelSize: 3, stride: 2, padding: 1,
            bias: false)
        _net3.wrappedValue = Conv2d(
            inputChannels: 512, outputChannels: 1024, kernelSize: 3, stride: 2, padding: 1,
            bias: false)
    }

    /// `[B, 2048, 2048, 3]` → `[B, 32, 32, 1024]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = patchEmbed(x) + posEmbed
        for block in blocks {
            h = block(h)
            eval(h)
        }
        return net3(net2(neck(h)))
    }
}
