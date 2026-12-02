import XCTest

@testable import UnlimitedSVGKit

final class SVGExtractionTests: XCTestCase {
    func testExtractsFirstSVG() throws {
        let raw = "noise <svg xmlns=\"http://www.w3.org/2000/svg\"><rect/></svg> trailing <svg></svg>"
        XCTAssertEqual(
            try SVGExtraction.extract(from: raw),
            "<svg xmlns=\"http://www.w3.org/2000/svg\"><rect/></svg>")
    }

    func testIgnoresTagsThatOnlyStartWithSvg() {
        XCTAssertNil(SVGExtraction.firstSVG(in: "<svgx></svg>"))
    }

    func testIncomplete() {
        XCTAssertThrowsError(try SVGExtraction.extract(from: "<svg><path d=\"M0")) {
            XCTAssertEqual($0 as? SVGExtractionError, .incomplete)
        }
    }

    func testInvalidXML() {
        XCTAssertThrowsError(try SVGExtraction.extract(from: "<svg><g></svg>"))
    }

    func testClosingPartial() throws {
        XCTAssertNil(SVGExtraction.closingPartial("<?xml"))
        let partial = "<svg viewBox=\"0 0 10 10\">\n <g id=\"a\">\n  <path d=\"M0 0H5\"/>\n  <path d=\"M1"
        let closed = try XCTUnwrap(SVGExtraction.closingPartial(partial))
        XCTAssertEqual(closed, "<svg viewBox=\"0 0 10 10\">\n <g id=\"a\">\n  <path d=\"M0 0H5\"/>\n  </g></svg>")
        XCTAssertNoThrow(try SVGExtraction.validate(closed))

        let text = "<svg><text x=\"1\">Fish &amp chips"
        let closedText = try XCTUnwrap(SVGExtraction.closingPartial(text))
        XCTAssertNoThrow(try SVGExtraction.validate(closedText))
    }
}

final class OutputNamingTests: XCTestCase {
    func testNeverOverwrites() {
        let source = URL(filePath: "/tmp/photos/cat.final.jpeg")
        var existing: Set<String> = []
        let first = OutputNaming.svgURL(for: source) { existing.contains($0.path) }
        XCTAssertEqual(first.path, "/tmp/photos/cat.final.svg")
        existing.insert(first.path)
        let second = OutputNaming.svgURL(for: source) { existing.contains($0.path) }
        XCTAssertEqual(second.path, "/tmp/photos/cat.final 2.svg")
        existing.insert(second.path)
        XCTAssertEqual(
            OutputNaming.svgURL(for: source) { existing.contains($0.path) }.path,
            "/tmp/photos/cat.final 3.svg")
        XCTAssertEqual(
            OutputNaming.svgURL(for: source, in: URL(filePath: "/out")) { _ in false }.path,
            "/out/cat.final.svg")
    }
}

final class PromptTests: XCTestCase {
    func testLayout() {
        let prompt = PromptTokens.svgPrompt(suffix: [125430, 28])
        XCTAssertEqual(ModelConstants.imageTokenCount, 1057)
        XCTAssertEqual(prompt.ids.count, 1060)
        XCTAssertEqual(prompt.ids.first, 0)
        XCTAssertEqual(prompt.imageRange, 1 ..< 1058)
        XCTAssertTrue(prompt.ids[prompt.imageRange].allSatisfy { $0 == ModelConstants.imageTokenId })
        XCTAssertEqual(Array(prompt.ids.suffix(2)), [125430, 28])
    }

    func testConfigurationDecoding() throws {
        let json = """
            {"hidden_size": 1280, "num_attention_heads": 10, "n_routed_experts": 64,
             "num_experts_per_tok": 6, "vocab_size": 129280, "use_mla": false}
            """
        let config = try JSONDecoder().decode(LanguageConfiguration.self, from: Data(json.utf8))
        XCTAssertEqual(config.headDim, 128)
        XCTAssertEqual(config.numKeyValueHeads, 10)
        XCTAssertEqual(config.ropeTheta, 10_000)
        XCTAssertEqual(config.firstKDenseReplace, 1)
        XCTAssertFalse(config.normTopkProb)
    }
}
