import Foundation
import MLX
import XCTest

enum Fixtures {
    static var directory: URL {
        Bundle.module.resourceURL!.appending(path: "Fixtures")
    }

    static func url(_ name: String) -> URL { directory.appending(path: name) }

    static func json(_ name: String) throws -> [String: Any] {
        let data = try Data(contentsOf: url(name))
        return try JSONSerialization.jsonObject(with: data) as! [String: Any]
    }

    /// Repository root, found from this source file.
    static var repositoryRoot: URL {
        URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
    }
}

func flatten(_ value: Any) -> [Float] {
    if let n = value as? NSNumber { return [n.floatValue] }
    if let a = value as? [Any] { return a.flatMap(flatten) }
    return []
}

func assertClose(
    _ actual: [Float], _ expected: [Float], tolerance: Float, _ message: String = "",
    file: StaticString = #filePath, line: UInt = #line
) {
    XCTAssertEqual(actual.count, expected.count, message, file: file, line: line)
    let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
    XCTAssertLessThanOrEqual(worst, tolerance, "\(message) max abs diff \(worst)", file: file, line: line)
}

/// mean|a - b| / mean|b|
func relativeError(_ a: MLXArray, _ b: MLXArray) -> Float {
    let a = a.asType(.float32)
    let b = b.asType(.float32)
    return (abs(a - b).mean() / (abs(b).mean() + 1e-12)).item(Float.self)
}
