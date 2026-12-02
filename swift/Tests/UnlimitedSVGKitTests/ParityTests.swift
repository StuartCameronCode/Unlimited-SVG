import Foundation
import MLX
import Tokenizers
import XCTest

@testable import UnlimitedSVGKit

enum ParityEnvironment {
    static var modelDirectory: URL? {
        guard let path = ProcessInfo.processInfo.environment[ModelStore.environmentKey] ?? defaultPath(
            ".cache/unlimited-svg/Unlimited-SVG")
        else { return nil }
        let url = URL(filePath: path)
        return ModelStore.isComplete(url) ? url : nil
    }

    static var goldenDirectory: URL? {
        guard let path = ProcessInfo.processInfo.environment["UNLIMITED_SVG_GOLDEN_DIR"] ?? defaultPath(
            ".cache/unlimited-svg/golden")
        else { return nil }
        let url = URL(filePath: path)
        return FileManager.default.fileExists(atPath: url.appending(path: "diagram.safetensors").path)
            ? url : nil
    }

    private static func defaultPath(_ relative: String) -> String? {
        let url = FileManager.default.homeDirectoryForCurrentUser.appending(path: relative)
        return FileManager.default.fileExists(atPath: url.path) ? url.path : nil
    }
}

/// Compares the Swift port with the PyTorch reference from `tools/reference/dump_reference.py`.
/// Skipped unless the checkpoint is available (`UNLIMITED_SVG_MODEL_DIR`).
final class ParityTests: XCTestCase {
    nonisolated(unsafe) static var cached: [WeightPrecision: UnlimitedSVGModel] = [:]

    func model(_ precision: WeightPrecision) throws -> UnlimitedSVGModel {
        guard let directory = ParityEnvironment.modelDirectory else {
            throw XCTSkip("Set \(ModelStore.environmentKey) to run parity tests.")
        }
        if let model = Self.cached[precision] { return model }
        Self.cached.removeAll()
        Memory.clearCache()
        let model = try WeightLoader.loadModel(from: directory, precision: precision)
        Self.cached[precision] = model
        return model
    }

    func tokenizer() async throws -> any Tokenizers.Tokenizer {
        try await AutoTokenizer.from(modelFolder: ParityEnvironment.modelDirectory!)
    }

    func testTokenizerSuffix() async throws {
        _ = try model(.float32)
        let golden = try Fixtures.json("diagram.json")
        let prompt = PromptTokens.svgPrompt(tokenizer: try await tokenizer())
        XCTAssertEqual(Array(prompt.ids.suffix(2)), golden["suffix_ids"] as! [Int])
        XCTAssertEqual(prompt.ids.count, golden["input_length"] as! Int)
    }

    func testPositionTablesMatchPyTorch() throws {
        let model = try model(.float32)
        let golden = try Fixtures.json("diagram.json")["tables"] as! [String: [String: Any]]
        let sam = model.model.samModel.posEmbed[0, ..<3, ..<3, ..<4]
        assertClose(
            sam.asArray(Float.self), flatten(golden["sam_pos_embed"]!["slice"]!), tolerance: 1e-5)
        let clip = model.model.visionModel.embeddings.positionEmbedding.weight[..<4, ..<4]
        assertClose(
            clip.asArray(Float.self), flatten(golden["clip_pos_embed"]!["slice"]!), tolerance: 1e-5)
        let rel = model.model.samModel.blocks[2].attn.relPosH[..<4, ..<4]
        assertClose(
            rel.asArray(Float.self), flatten(golden["rel_pos_h_block2"]!["slice"]!), tolerance: 1e-6)
    }

    func testVisionFeaturesMatchPyTorch() throws {
        let model = try model(.float32)
        for name in ["diagram", "logo"] {
            let golden = try Fixtures.json("\(name).json")
            let image = name == "diagram"
                ? Fixtures.url("diagram.png") : Fixtures.repositoryRoot.appending(path: "assets/logo.png")
            let features = model.encodeImage(try ImagePreprocessor.pixelValues(url: image))
            XCTAssertEqual(features.merged.shape, [1057, 1280])

            if let goldenDir = ParityEnvironment.goldenDirectory {
                let reference = try loadArrays(url: goldenDir.appending(path: "\(name).safetensors"))
                let samError = relativeError(features.sam, reference["sam"]!.transposed(0, 2, 3, 1))
                let clipError = relativeError(features.clip, reference["clip"]!)
                let projectedError = relativeError(features.projected, reference["projected"]!)
                let mergedError = relativeError(features.merged, reference["merged"]!)
                print("\(name) relative error: sam \(samError) clip \(clipError) projected \(projectedError) merged \(mergedError)")
                XCTAssertLessThan(samError, 1e-4, name)
                XCTAssertLessThan(clipError, 1e-4, name)
                XCTAssertLessThan(projectedError, 1e-4, name)
                XCTAssertLessThan(mergedError, 1e-4, name)
            }
            let projected = golden["projected"] as! [String: Any]
            assertClose(
                features.projected[0, ..<3, ..<4].asArray(Float.self), flatten(projected["slice"]!),
                tolerance: 2e-2, "\(name) projected slice")
            XCTAssertEqual(
                features.projected.mean().item(Float.self), (projected["mean"] as! NSNumber).floatValue,
                accuracy: 1e-3)
        }
    }

    func testPrefillAndGreedyTokensMatchPyTorch() async throws {
        let model = try model(.float32)
        let tokenizer = try await tokenizer()
        for name in ["diagram", "logo"] {
            let golden = try Fixtures.json("\(name).json")
            let image = name == "diagram"
                ? Fixtures.url("diagram.png") : Fixtures.repositoryRoot.appending(path: "assets/logo.png")
            let features = model.encodeImage(try ImagePreprocessor.pixelValues(url: image))
            let prompt = PromptTokens.svgPrompt(tokenizer: tokenizer)
            let embeddings = model.promptEmbeddings(prompt: prompt, imageFeatures: features.merged)

            let logits = model(embeddings: embeddings, cache: model.newCache())[0, -1]
            let prefill = golden["prefill"] as! [String: Any]
            let top = argSort(-logits)[..<10].asArray(Int32.self).map(Int.init)
            XCTAssertEqual(top, prefill["top_ids"] as! [Int], "\(name) top-10")
            assertClose(
                take(logits, MLXArray(top.map(Int32.init))).asArray(Float.self),
                (prefill["top_values"] as! [Double]).map(Float.init), tolerance: 0.05,
                "\(name) top-10 logits")

            var generated = [Int]()
            let expected = golden["greedy_ids"] as! [Int]
            SVGTokenGenerator(model: model, tokenizer: tokenizer).generate(
                embeddings: embeddings,
                options: GenerationOptions(maxTokens: expected.count, stopAtSVGEnd: false)
            ) { token, _ in
                generated.append(token)
                return true
            }
            XCTAssertEqual(generated, expected, "\(name) greedy tokens")
        }
    }

    /// The default precision should follow the float32 reference closely on both images.
    func testRecommendedPrecisionGreedyPrefix() async throws {
        let model = try model(.recommended)
        let tokenizer = try await tokenizer()
        for name in ["diagram", "logo"] {
            let expected = try Fixtures.json("\(name).json")["greedy_ids"] as! [Int]
            let image = name == "diagram"
                ? Fixtures.url("diagram.png") : Fixtures.repositoryRoot.appending(path: "assets/logo.png")
            let features = model.encodeImage(try ImagePreprocessor.pixelValues(url: image))
            let embeddings = model.promptEmbeddings(
                prompt: PromptTokens.svgPrompt(tokenizer: tokenizer), imageFeatures: features.merged)
            var generated = [Int]()
            SVGTokenGenerator(model: model, tokenizer: tokenizer).generate(
                embeddings: embeddings,
                options: GenerationOptions(maxTokens: expected.count, stopAtSVGEnd: false)
            ) { token, _ in
                generated.append(token)
                return true
            }
            let matching = zip(generated, expected).prefix { $0 == $1 }.count
            print("\(name): recommended precision matches the first \(matching) of \(expected.count) reference tokens")
            XCTAssertEqual(matching, expected.count, name)
        }
    }

    func testEndToEndProducesValidSVG() async throws {
        guard let directory = ParityEnvironment.modelDirectory else {
            throw XCTSkip("Set \(ModelStore.environmentKey) to run parity tests.")
        }
        Self.cached.removeAll()
        let converter = SVGConverter(modelDirectory: directory)
        let result = try await converter.convert(
            imageURL: Fixtures.url("diagram.png"), options: GenerationOptions(maxTokens: 2000))
        print(String(format: "end-to-end: %d tokens, %.1f tok/s", result.tokenCount, result.tokensPerSecond))
        XCTAssertEqual(result.stopReason, .svgClosed)
        let svg = try XCTUnwrap(result.svg, result.extractionError ?? "")
        XCTAssertTrue(svg.hasPrefix("<svg"))
        XCTAssertNoThrow(try SVGExtraction.validate(svg))
    }
}
