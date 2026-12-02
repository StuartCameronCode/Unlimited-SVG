import XCTest

@testable import UnlimitedSVGKit

final class InterpolationTests: XCTestCase {
    func testBicubicAntialiasedMatchesPyTorch() throws {
        let cases = try Fixtures.json("interpolation.json")
        let bicubic = cases["bicubic"] as! [String: Any]
        let input = flatten(bicubic["input"]!)
        let size = bicubic["size"] as! Int
        let output = Interpolation.bicubicAntialiased(
            input, height: 5, width: 5, channels: 3, outHeight: size, outWidth: size)
        assertClose(output, flatten(bicubic["output"]!), tolerance: 1e-5)
    }

    func testLinearMatchesPyTorch() throws {
        let cases = try Fixtures.json("interpolation.json")
        let linear = cases["linear"] as! [String: Any]
        let output = Interpolation.linear(
            flatten(linear["input"]!), length: 7, channels: 4, outLength: linear["size"] as! Int)
        assertClose(output, flatten(linear["output"]!), tolerance: 5e-6)
    }

    func testTapsAreNormalised() {
        for (inSize, outSize) in [(64, 128), (128, 64), (5, 9), (3000, 2048), (17, 2048)] {
            for tap in Interpolation.bicubicTaps(inSize: inSize, outSize: outSize) {
                XCTAssertEqual(tap.weights.reduce(0, +), 1, accuracy: 1e-9)
                XCTAssertGreaterThanOrEqual(tap.start, 0)
                XCTAssertLessThanOrEqual(tap.start + tap.weights.count, inSize)
            }
        }
    }

    func testPillowResizeKeepsFlatColour() {
        let rgb = [UInt8](repeating: 0, count: 7 * 5 * 3).enumerated().map { i, _ in
            [UInt8(200), 10, 99][i % 3]
        }
        let out = Interpolation.pillowBicubic(rgb: rgb, width: 7, height: 5, outWidth: 23, outHeight: 3)
        XCTAssertEqual(out.count, 23 * 3 * 3)
        for i in stride(from: 0, to: out.count, by: 3) {
            XCTAssertEqual(Array(out[i ..< i + 3]), [200, 10, 99])
        }
    }
}
