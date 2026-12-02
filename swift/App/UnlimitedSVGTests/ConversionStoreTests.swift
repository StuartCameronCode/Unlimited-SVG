import Foundation
import XCTest
import UnlimitedSVGKit

@testable import UnlimitedSVGApp

/// Streams a fixed SVG in a few chunks, optionally waiting until cancelled.
struct FakeEngine: ConversionEngine {
    var chunks = ["<svg xmlns=\"http://www.w3.org/2000/svg\">", "<rect width=\"4\" height=\"4\"/>", "</svg>"]
    var waitForCancel = false

    func convert(
        imageURL: URL, options: GenerationOptions,
        progress: @escaping @Sendable (ConversionProgress) -> Void
    ) async throws -> ConversionResult {
        progress(.encodingImage)
        for (i, chunk) in chunks.enumerated() {
            progress(.generating(delta: chunk, tokenCount: i + 1, tokensPerSecond: 10))
        }
        if waitForCancel {
            while !Task.isCancelled { try await Task.sleep(for: .milliseconds(10)) }
            throw CancellationError()
        }
        let raw = chunks.joined()
        return ConversionResult(
            svg: try? SVGExtraction.extract(from: raw), rawOutput: raw, tokenCount: chunks.count,
            stopReason: .svgClosed)
    }
}

@MainActor
final class ConversionStoreTests: XCTestCase {
    var folder: URL!
    /// Keeps tests from changing the app's real preferences.
    var defaults: UserDefaults!

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defaults = UserDefaults(suiteName: "ConversionStoreTests-\(UUID().uuidString)")
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: folder)
    }

    func makeImage(_ name: String) throws -> URL {
        // A 1×1 PNG.
        let png = Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")!
        let url = folder.appending(path: name)
        try png.write(to: url)
        return url
    }

    func waitUntilIdle(_ store: ConversionStore) async throws {
        for _ in 0 ..< 300 where store.isBusy {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(store.isBusy)
    }

    func testIgnoresNonImages() throws {
        let store = ConversionStore(modelDirectory: folder, defaults: defaults) { _, _ in FakeEngine() }
        let text = folder.appending(path: "notes.txt")
        try "hello".write(to: text, atomically: true, encoding: .utf8)
        XCTAssertTrue(store.enqueue([text]).isEmpty)
        XCTAssertTrue(store.jobs.isEmpty)
    }

    func testConvertsQueueInOrder() async throws {
        let store = ConversionStore(modelDirectory: folder, defaults: defaults) { _, _ in FakeEngine() }
        store.enqueue([try makeImage("a.png"), try makeImage("b.png")])
        try await waitUntilIdle(store)
        XCTAssertEqual(store.jobs.map(\.status), [.finished, .finished])
        XCTAssertEqual(store.jobs[0].svg, FakeEngine().chunks.joined())
        XCTAssertEqual(store.jobs[0].tokenCount, 3)
        XCTAssertNil(store.jobs[0].savedURL)
    }

    func testServiceJobsSaveBesideTheSourceWithoutOverwriting() async throws {
        let store = ConversionStore(modelDirectory: folder, defaults: defaults) { _, _ in FakeEngine() }
        let image = try makeImage("cat.png")
        try "existing".write(to: folder.appending(path: "cat.svg"), atomically: true, encoding: .utf8)
        store.enqueue([image], saveBesideSource: true)
        try await waitUntilIdle(store)
        let saved = try XCTUnwrap(store.jobs.first?.savedURL)
        XCTAssertEqual(saved.lastPathComponent, "cat 2.svg")
        XCTAssertEqual(try String(contentsOf: saved, encoding: .utf8), FakeEngine().chunks.joined())
        XCTAssertEqual(try String(contentsOf: folder.appending(path: "cat.svg"), encoding: .utf8), "existing")
    }

    func testCancelStopsTheRunningJobAndSkipsQueued() async throws {
        let store = ConversionStore(modelDirectory: folder, defaults: defaults) { _, _ in FakeEngine(waitForCancel: true) }
        store.enqueue([try makeImage("a.png"), try makeImage("b.png")])
        for _ in 0 ..< 200 where store.jobs[0].status != .generating {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNotNil(store.jobs[0].previewSVG)
        store.cancelAll()
        try await waitUntilIdle(store)
        XCTAssertEqual(store.jobs.map(\.status), [.cancelled, .cancelled])
    }

    func testFailsWithoutModel() async throws {
        let store = ConversionStore(modelDirectory: folder, defaults: defaults) { _, _ in FakeEngine() }
        store.modelState = .missing
        store.enqueue([try makeImage("a.png")])
        try await waitUntilIdle(store)
        guard case .failed = store.jobs[0].status else { return XCTFail("expected failure") }
    }

    func testSettingsRoundTrip() {
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        var settings = AppSettings()
        settings.style = .creative
        settings.maxTokens = 8000
        settings.save(to: defaults)
        XCTAssertEqual(AppSettings.load(from: defaults), settings)
        XCTAssertEqual(settings.generationOptions.temperature, 0.6)
    }

    func testRegenerateUsesTheCurrentStyleAndDoesNotResave() async throws {
        let store = ConversionStore(modelDirectory: folder, defaults: defaults) { _, _ in FakeEngine() }
        store.settings.style = .precise
        store.enqueue([try makeImage("cat.png")], saveBesideSource: true)
        try await waitUntilIdle(store)
        let job = try XCTUnwrap(store.jobs.first)
        XCTAssertEqual(job.style, .precise)
        XCTAssertEqual(job.savedURL?.lastPathComponent, "cat.svg")

        store.settings.style = .creative
        store.regenerate(job)
        XCTAssertEqual(job.status, .queued)
        XCTAssertNil(job.svg)
        try await waitUntilIdle(store)
        XCTAssertEqual(store.jobs.count, 1)
        XCTAssertEqual(job.status, .finished)
        XCTAssertEqual(job.style, .creative)
        XCTAssertNotNil(job.svg)
        XCTAssertNil(job.savedURL)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appending(path: "cat 2.svg").path))
    }

    func testDroppedImageDataGetsDistinctFiles() throws {
        let first = try DropLoader.writeTemporary(Data([1]), type: .png)
        let second = try DropLoader.writeTemporary(Data([2]), type: .png)
        defer {
            try? FileManager.default.removeItem(at: first.deletingLastPathComponent())
            try? FileManager.default.removeItem(at: second.deletingLastPathComponent())
        }
        XCTAssertNotEqual(first, second)
        XCTAssertEqual(try Data(contentsOf: first), Data([1]))
        XCTAssertEqual(try Data(contentsOf: second), Data([2]))
    }
}
