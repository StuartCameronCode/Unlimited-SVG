import Foundation
import XCTest

@testable import UnlimitedSVGKit

final class ConversionRecordTests: XCTestCase {
    func testRecordCarriesResultAndSettings() throws {
        let result = ConversionResult(
            svg: "<svg/>", rawOutput: "<svg/>", tokenIds: [5, 6, 7], tokenCount: 3,
            stopReason: .svgClosed, encodeSeconds: 1.5, generateSeconds: 2.5)
        let options = GenerationOptions(temperature: 0.6, maxTokens: 100, seed: 3)
        let record = ConversionRecord(result: result, precision: .float32, options: options)
        XCTAssertEqual(record.engine, "mlx-swift")
        XCTAssertEqual(record.precision, "float32")
        XCTAssertEqual(record.stopReason, "svgClosed")
        XCTAssertEqual(record.tokens, [5, 6, 7])
        XCTAssertEqual(record.seed, 3)
        XCTAssertEqual(record.maxTokens, 100)

        let decoded = try JSONDecoder().decode(ConversionRecord.self, from: record.jsonData())
        XCTAssertEqual(decoded, record)
    }

    /// The keys `tools/compare/compare_runs.py` reads, shared with `run_reference.py`'s `tokens.json`.
    func testJSONKeysMatchReferenceScript() throws {
        let record = ConversionRecord(
            precision: "float32Vision", temperature: 0, seed: nil, maxTokens: 30_000,
            stopReason: "endOfSequence", tokenCount: 0, encodeSeconds: 0, generateSeconds: 0,
            tokens: [])
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: record.jsonData()) as? [String: Any])
        for key in [
            "engine", "precision", "temperature", "maxTokens", "stopReason", "tokenCount",
            "encodeSeconds", "generateSeconds", "tokens",
        ] {
            XCTAssertNotNil(object[key], key)
        }
    }
}
