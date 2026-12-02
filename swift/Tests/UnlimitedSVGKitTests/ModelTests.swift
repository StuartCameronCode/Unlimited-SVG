import MLX
import MLXNN
import XCTest

@testable import UnlimitedSVGKit

final class WeightLoaderTests: XCTestCase {
    func testParseExpertKey() {
        let key = WeightLoader.parseExpertKey("model.layers.3.mlp.experts.17.down_proj.weight")
        XCTAssertEqual(key?.stackedKey, "model.layers.3.mlp.switch_mlp.down_proj.weight")
        XCTAssertEqual(key?.index, 17)
        XCTAssertNil(WeightLoader.parseExpertKey("model.layers.3.mlp.shared_experts.down_proj.weight"))
    }

    func testSanitize() throws {
        var checkpoint: [String: MLXArray] = [
            "model.sam_model.pos_embed": MLXArray.zeros([1, 64, 64, 2]),
            "model.vision_model.embeddings.position_embedding.weight": MLXArray.ones([257, 3]),
            "model.vision_model.embeddings.patch_embedding.weight": MLXArray.zeros([1]),
            "model.vision_model.embeddings.position_ids": MLXArray.zeros([1]),
            "model.sam_model.net_2.weight": MLXArray(0 ..< 24, [2, 3, 2, 2]).asType(.float32),
            "model.sam_model.neck.1.weight": MLXArray.ones([4]),
        ]
        for block in ModelConstants.samGlobalBlocks {
            checkpoint["model.sam_model.blocks.\(block).attn.rel_pos_h"] = MLXArray.ones([127, 2])
            checkpoint["model.sam_model.blocks.\(block).attn.rel_pos_w"] = MLXArray.ones([255, 2])
        }
        for e in 0 ..< 3 {
            checkpoint["model.layers.1.mlp.experts.\(e).up_proj.weight"] = MLXArray.full([2, 2], values: MLXArray(Float(e)))
        }

        let out = try WeightLoader.sanitize(checkpoint)
        XCTAssertNil(out["model.vision_model.embeddings.patch_embedding.weight"])
        XCTAssertNil(out["model.vision_model.embeddings.position_ids"])
        XCTAssertEqual(out["model.sam_model.pos_embed"]?.shape, [1, 128, 128, 2])
        XCTAssertEqual(out["model.vision_model.embeddings.position_embedding.weight"]?.shape, [1025, 3])
        XCTAssertEqual(out["model.sam_model.blocks.2.attn.rel_pos_h"]?.shape, [255, 2])
        XCTAssertEqual(out["model.sam_model.net_2.weight"]?.shape, [2, 2, 2, 3])
        XCTAssertEqual(
            out["model.sam_model.net_2.weight"]![0, 0, 1].asArray(Float.self), [1, 5, 9])
        XCTAssertNotNil(out["model.sam_model.neck.ln1.weight"])
        let stacked = try XCTUnwrap(out["model.layers.1.mlp.switch_mlp.up_proj.weight"])
        XCTAssertEqual(stacked.shape, [3, 2, 2])
        XCTAssertEqual(stacked[0..., 0, 0].asArray(Float.self), [0, 1, 2])
        // Constant tables stay constant after resizing.
        XCTAssertEqual(
            out["model.vision_model.embeddings.position_embedding.weight"]!.mean().item(Float.self), 1,
            accuracy: 1e-5)
    }
}

final class VisionOpsTests: XCTestCase {
    func testWindowRoundTrip() {
        let x = MLXRandom.normal([2, 9, 11, 3])
        let (windows, padded) = windowPartition(x, windowSize: 4)
        XCTAssertEqual(padded.0, 12)
        XCTAssertEqual(padded.1, 12)
        XCTAssertEqual(windows.shape, [2 * 9, 4, 4, 3])
        let back = windowUnpartition(windows, windowSize: 4, padded: padded, original: (9, 11))
        XCTAssertEqual(abs(back - x).max().item(Float.self), 0)
    }

    func testChunkedAttentionMatchesDense() {
        let attention = SAMAttention(dim: 16, numHeads: 2, inputSize: 6)
        let params = attention.parameters().flattened().map { key, value in
            (key, MLXRandom.normal(value.shape) * 0.2)
        }
        attention.update(parameters: ModuleParameters.unflattened(params))
        let x = MLXRandom.normal([1, 6, 6, 16])
        attention.chunkRows = 64
        let dense = attention(x)
        attention.chunkRows = 7
        let chunked = attention(x)
        XCTAssertLessThan(abs(dense - chunked).max().item(Float.self), 1e-5)
    }

    func testRelativeTableIndices() {
        let table = MLXArray(0 ..< 5, [5, 1]).asType(.float32)
        let gathered = SAMAttention.relativeTable(table, size: 3).reshaped(3, 3)
        XCTAssertEqual(gathered.asArray(Float.self), [2, 1, 0, 3, 2, 1, 4, 3, 2])
    }
}

final class MoEGateTests: XCTestCase {
    func testGreedyTopKWithoutRenormalising() {
        var config = LanguageConfiguration()
        config.hiddenSize = 4
        config.nRoutedExperts = 5
        config.numExpertsPerTok = 2
        let gate = MoEGate(config)
        gate.weight = MLXArray(
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0] as [Float], [5, 4])
        let x = MLXArray([3, 1, 0, 0] as [Float], [1, 1, 4])
        let (indices, weights) = gate(x)
        let chosen = Set(indices.reshaped(-1).asArray(Int32.self))
        XCTAssertEqual(chosen, [4, 0])
        let scores = softmax(MLXArray([3, 1, 0, 0, 4] as [Float]), axis: -1).asArray(Float.self)
        XCTAssertEqual(weights.sum().item(Float.self), scores[4] + scores[0], accuracy: 1e-6)
    }
}
