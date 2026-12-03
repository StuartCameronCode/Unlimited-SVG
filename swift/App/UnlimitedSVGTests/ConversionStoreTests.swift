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

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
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

    /// A store with its own UserDefaults, so tests never touch the app's real settings.
    func makeStore(
        _ makeEngine: @escaping (URL, WeightPrecision) -> any ConversionEngine
    ) -> ConversionStore {
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        return ConversionStore(modelDirectory: folder, defaults: defaults, makeEngine: makeEngine)
    }

    func waitUntilIdle(_ store: ConversionStore) async throws {
        for _ in 0 ..< 300 where store.isBusy {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(store.isBusy)
    }

    func testIgnoresNonImages() throws {
        let store = makeStore { _, _ in FakeEngine() }
        let text = folder.appending(path: "notes.txt")
        try "hello".write(to: text, atomically: true, encoding: .utf8)
        XCTAssertTrue(store.enqueue([text]).isEmpty)
        XCTAssertTrue(store.jobs.isEmpty)
    }

    func testConvertsQueueInOrder() async throws {
        let store = makeStore { _, _ in FakeEngine() }
        store.enqueue([try makeImage("a.png"), try makeImage("b.png")])
        try await waitUntilIdle(store)
        XCTAssertEqual(store.jobs.map(\.status), [.finished, .finished])
        XCTAssertEqual(store.jobs[0].svg, FakeEngine().chunks.joined())
        XCTAssertEqual(store.jobs[0].tokenCount, 3)
        XCTAssertNil(store.jobs[0].savedURL)
    }

    func testServiceJobsSaveBesideTheSourceWithoutOverwriting() async throws {
        let store = makeStore { _, _ in FakeEngine() }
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
        let store = makeStore { _, _ in FakeEngine(waitForCancel: true) }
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
        let store = makeStore { _, _ in FakeEngine() }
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

    func testSettingsFromBeforeTheTemperatureSliderStillLoad() throws {
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        let old = #"{"style":"creative","maxTokens":8000,"precision":"float32","modelPath":"/models/x"}"#
        defaults.set(Data(old.utf8), forKey: AppSettings.key)
        let settings = AppSettings.load(from: defaults)
        XCTAssertEqual(settings.style, .creative)
        XCTAssertEqual(settings.temperature, 0.6)
        XCTAssertEqual(settings.maxTokens, 8000)
        XCTAssertEqual(settings.precision, .float32)
        XCTAssertEqual(settings.modelPath, "/models/x")
    }

    func testTemperatureSliderSetsCreativesTemperature() {
        var settings = AppSettings()
        XCTAssertEqual(settings.style, .precise)
        settings.temperatureSetting = 0.33
        XCTAssertEqual(settings.temperature, 0.35)
        XCTAssertEqual(settings.style, .creative)
        settings.style = .precise
        XCTAssertEqual(settings.temperature, 0)
        settings.style = .creative
        XCTAssertEqual(settings.temperature, 0.35)
        XCTAssertEqual(settings.variant.title, "Balanced · Creative 0.35")
    }

    func testTryAgainKeepsEachCreativeAttemptWithItsOwnSeed() async throws {
        let log = OptionsLog()
        let store = makeStore { _, _ in RecordingEngine(log: log) }
        store.settings.style = .creative
        store.enqueue([try makeImage("a.png")])
        try await waitUntilIdle(store)
        let first = try XCTUnwrap(store.selectedJob)
        XCTAssertNotNil(first.seed)
        XCTAssertTrue(store.canTryAgain)

        store.tryAgain()
        try await waitUntilIdle(store)
        let second = try XCTUnwrap(store.selectedJob)
        XCTAssertNotIdentical(second, first)
        XCTAssertEqual(second.status, .finished)
        XCTAssertEqual(store.attempts(of: second).map(\.id), [first.id, second.id])
        XCTAssertEqual(log.options.map(\.seed), [first.seed, second.seed])
        XCTAssertEqual(log.options.map(\.temperature), [0.6, 0.6])

        // Precise would draw the same SVG again, so Try Again is off there.
        store.settings.style = .precise
        try await waitUntilIdle(store)
        XCTAssertNil(store.selectedJob?.seed)
        XCTAssertFalse(store.canTryAgain)

        // Back in Creative, the latest attempt is shown.
        store.settings.style = .creative
        XCTAssertIdentical(store.selectedJob, second)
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

    func testSwitchingPrecisionKeepsEachResult() async throws {
        let made = EngineLog()
        let store = makeStore { _, precision in
            made.precisions.append(precision)
            return FakeEngine(chunks: ["<svg xmlns=\"http://www.w3.org/2000/svg\">", "<desc>\(precision.rawValue)</desc>", "</svg>"])
        }
        store.settings.precision = .float32Vision
        store.enqueue([try makeImage("a.png")])
        try await waitUntilIdle(store)
        let balanced = try XCTUnwrap(store.selectedJob)
        XCTAssertEqual(balanced.variant.precision, .float32Vision)

        // Switching converts the selected image again with the new precision, keeping the first result.
        store.settings.precision = .float32
        try await waitUntilIdle(store)
        let full = try XCTUnwrap(store.selectedJob)
        XCTAssertNotIdentical(full, balanced)
        XCTAssertEqual(full.sourceURL, balanced.sourceURL)
        XCTAssertEqual(full.variant.precision, .float32)
        XCTAssertEqual(full.status, .finished)
        XCTAssertTrue(full.svg?.contains("float32</desc>") ?? false)
        XCTAssertEqual(store.jobs.count, 2)
        XCTAssertEqual(made.precisions, [.float32Vision, .float32])

        // Switching back shows the kept result without converting or loading anything.
        store.settings.precision = .float32Vision
        XCTAssertIdentical(store.selectedJob, balanced)
        XCTAssertFalse(store.isBusy)
        store.settings.precision = .float32
        XCTAssertIdentical(store.selectedJob, full)
        XCTAssertEqual(store.jobs.count, 2)
        XCTAssertEqual(made.precisions, [.float32Vision, .float32])
    }

    func testSwitchingStyleKeepsEachResult() async throws {
        let store = makeStore { _, _ in FakeEngine() }
        store.settings.style = .precise
        store.enqueue([try makeImage("a.png")])
        try await waitUntilIdle(store)
        let precise = try XCTUnwrap(store.selectedJob)

        store.settings.style = .creative
        try await waitUntilIdle(store)
        let creative = try XCTUnwrap(store.selectedJob)
        XCTAssertNotIdentical(creative, precise)
        XCTAssertEqual(creative.variant.style, .creative)

        store.settings.style = .precise
        XCTAssertIdentical(store.selectedJob, precise)
        XCTAssertEqual(store.jobs.count, 2)
    }

    func testSelectingAJobShowsItsVariantInTheToolbar() async throws {
        let store = makeStore { _, _ in FakeEngine() }
        store.settings.precision = .float32Vision
        store.enqueue([try makeImage("a.png")])
        try await waitUntilIdle(store)
        let balanced = try XCTUnwrap(store.selectedJob)
        store.settings.precision = .float32
        try await waitUntilIdle(store)

        store.select(balanced)
        XCTAssertIdentical(store.selectedJob, balanced)
        XCTAssertEqual(store.settings.precision, .float32Vision)
        XCTAssertEqual(store.jobs.count, 2)
    }

    func testACancelledVariantIsConvertedAgainWhenSwitchedTo() async throws {
        let made = EngineLog()
        let store = makeStore { _, precision in
            made.precisions.append(precision)
            // The first full-precision conversion hangs until cancelled; the retry finishes.
            return precision == .float32 ? HangOnceEngine() : FakeEngine()
        }
        store.settings.precision = .float32Vision
        store.enqueue([try makeImage("a.png")])
        try await waitUntilIdle(store)

        store.settings.precision = .float32
        for _ in 0 ..< 200 where store.selectedJob?.status != .generating {
            try await Task.sleep(for: .milliseconds(10))
        }
        store.cancelAll()
        try await waitUntilIdle(store)
        XCTAssertEqual(store.selectedJob?.status, .cancelled)

        store.settings.precision = .float32Vision
        store.settings.precision = .float32
        try await waitUntilIdle(store)
        XCTAssertEqual(store.selectedJob?.status, .finished)
        XCTAssertEqual(store.jobs.filter { $0.variant.precision == .float32 }.count, 1)
        XCTAssertEqual(made.precisions, [.float32Vision, .float32])
    }
}

/// Hangs on its first conversion until cancelled, then behaves like `FakeEngine`.
final class HangOnceEngine: ConversionEngine, @unchecked Sendable {
    private var calls = 0

    func convert(
        imageURL: URL, options: GenerationOptions,
        progress: @escaping @Sendable (ConversionProgress) -> Void
    ) async throws -> ConversionResult {
        calls += 1
        return try await FakeEngine(waitForCancel: calls == 1)
            .convert(imageURL: imageURL, options: options, progress: progress)
    }
}

/// Records the options of every conversion.
final class OptionsLog: @unchecked Sendable {
    var options = [GenerationOptions]()
}

struct RecordingEngine: ConversionEngine {
    let log: OptionsLog

    func convert(
        imageURL: URL, options: GenerationOptions,
        progress: @escaping @Sendable (ConversionProgress) -> Void
    ) async throws -> ConversionResult {
        log.options.append(options)
        return try await FakeEngine().convert(imageURL: imageURL, options: options, progress: progress)
    }
}

/// Records which precisions the store asked for engines with.
final class EngineLog: @unchecked Sendable {
    var precisions = [WeightPrecision]()
}
