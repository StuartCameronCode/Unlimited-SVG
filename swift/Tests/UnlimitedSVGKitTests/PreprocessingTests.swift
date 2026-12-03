import CoreGraphics
import ImageIO
import MLX
import UniformTypeIdentifiers
import XCTest

@testable import UnlimitedSVGKit

final class PreprocessingTests: XCTestCase {
    func testPadLayoutMatchesImageOpsPad() {
        let landscape = ImagePreprocessor.padLayout(width: 640, height: 400)
        XCTAssertEqual(landscape.width, 2048)
        XCTAssertEqual(landscape.height, 1280)
        XCTAssertEqual(landscape.x, 0)
        XCTAssertEqual(landscape.y, 384)

        let portrait = ImagePreprocessor.padLayout(width: 300, height: 1000)
        XCTAssertEqual(portrait.height, 2048)
        XCTAssertEqual(portrait.width, 614)  // round(0.3 * 2048) = round(614.4)
        XCTAssertEqual(portrait.x, 717)  // round(1434 / 2)
        XCTAssertEqual(portrait.y, 0)

        let square = ImagePreprocessor.padLayout(width: 10, height: 10)
        XCTAssertEqual(square.width, 2048)
        XCTAssertEqual(square.height, 2048)

        // An odd margin rounds half to even, like Python: round(0.5) == 0, round(1.5) == 2.
        let odd = ImagePreprocessor.padLayout(width: 2047, height: 2048)
        XCTAssertEqual(odd.width, 2047)
        XCTAssertEqual(odd.x, 0)
        let odd3 = ImagePreprocessor.padLayout(width: 2045, height: 2048)
        XCTAssertEqual(odd3.x, 2)
    }

    func testOrientation() {
        // 3 wide × 2 high, pixel value = index.
        let pixels: [UInt8] = (0 ..< 6).flatMap { i -> [UInt8] in [UInt8(i), 0, 0, 255] }
        let image = RGBAImage(width: 3, height: 2, pixels: pixels, hasAlpha: false)
        func red(_ img: RGBAImage) -> [UInt8] { stride(from: 0, to: img.pixels.count, by: 4).map { img.pixels[$0] } }

        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 1)), [0, 1, 2, 3, 4, 5])
        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 2)), [2, 1, 0, 5, 4, 3])
        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 3)), [5, 4, 3, 2, 1, 0])
        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 4)), [3, 4, 5, 0, 1, 2])
        let rotated = ImagePreprocessor.oriented(image, exifOrientation: 6)  // 90° clockwise
        XCTAssertEqual(rotated.width, 2)
        XCTAssertEqual(rotated.height, 3)
        XCTAssertEqual(red(rotated), [3, 0, 4, 1, 5, 2])
        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 8)), [2, 5, 1, 4, 0, 3])
        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 5)), [0, 3, 1, 4, 2, 5])
        XCTAssertEqual(red(ImagePreprocessor.oriented(image, exifOrientation: 7)), [5, 2, 4, 1, 3, 0])
    }

    func testAlphaFlattensOntoWhiteWithPillowRounding() {
        let pixels: [UInt8] = [0, 0, 0, 0, 10, 20, 30, 255, 0, 100, 200, 128]
        let image = RGBAImage(width: 3, height: 1, pixels: pixels, hasAlpha: true)
        XCTAssertEqual(ImagePreprocessor.flattenedRGB(image), [255, 255, 255, 10, 20, 30, 127, 177, 227])
    }

    /// Pixels at sample points match the Pillow pipeline exactly.
    func testPixelsMatchPillow() throws {
        for (name, imageURL) in [
            ("diagram.json", Fixtures.url("diagram.png")),
            ("logo.json", Fixtures.repositoryRoot.appending(path: "assets/logo.png")),
        ] {
            let golden = try Fixtures.json(name)["pixels"] as! [String: Any]
            let coords = golden["coords"] as! [[Int]]
            let values = golden["values"] as! [[Double]]
            let pixels = try ImagePreprocessor.pixelValues(url: imageURL)
            XCTAssertEqual(pixels.shape, [1, 2048, 2048, 3])
            for (coord, expected) in zip(coords, values) {
                let actual = pixels[0, coord[0], coord[1]].asArray(Float.self)
                assertClose(actual, expected.map(Float.init), tolerance: 1e-6, "\(name) \(coord)")
            }
        }
    }

    func testFullCanvasMatchesPillowWhenGoldenAvailable() throws {
        guard let golden = ParityEnvironment.goldenDirectory else {
            throw XCTSkip("Set UNLIMITED_SVG_GOLDEN_DIR to compare every pixel.")
        }
        let reference = try loadArrays(url: golden.appending(path: "diagram.safetensors"))["pixels"]!
        let pixels = try ImagePreprocessor.pixelValues(url: Fixtures.url("diagram.png"))
        let diff = abs(pixels - reference.transposed(0, 2, 3, 1)).max().item(Float.self)
        XCTAssertLessThan(diff, 1e-5)
    }

    func testDecodesCommonFormats() throws {
        let source = try ImagePreprocessor.load(url: Fixtures.url("diagram.png"))
        let cgImage = try XCTUnwrap(makeCGImage(source))
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let types: [UTType] = [.png, .jpeg, .tiff, .gif, .bmp, .heic]
        for type in types {
            let url = folder.appending(path: "image.\(type.preferredFilenameExtension!)")
            guard let destination = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil)
            else {
                XCTFail("can't write \(type)")
                continue
            }
            CGImageDestinationAddImage(destination, cgImage, nil)
            XCTAssertTrue(CGImageDestinationFinalize(destination), "\(type)")
            let loaded = try ImagePreprocessor.load(url: url)
            XCTAssertEqual(loaded.width, 640, "\(type)")
            XCTAssertEqual(loaded.height, 400, "\(type)")
        }

        // EXIF orientation 6 swaps the dimensions.
        let rotatedURL = folder.appending(path: "rotated.jpg")
        let destination = CGImageDestinationCreateWithURL(
            rotatedURL as CFURL, UTType.jpeg.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(
            destination, cgImage, [kCGImagePropertyOrientation: 6] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        let rotated = try ImagePreprocessor.load(url: rotatedURL)
        XCTAssertEqual(rotated.width, 400)
        XCTAssertEqual(rotated.height, 640)
    }

    /// Animated GIFs use their first frame, like Pillow's `Image.open`, and transparent palette
    /// entries flatten onto white like the README's `flatten_alpha`.
    func testAnimatedGIFUsesFirstFrameAndFlattensTransparency() throws {
        // 4 × 1: red, green, blue, transparent. The second frame is solid yellow.
        let first: [UInt8] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 0, 0]
        let second: [UInt8] = Array(repeating: [255, 255, 0, 255], count: 4).flatMap { $0 }
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).gif")
        defer { try? FileManager.default.removeItem(at: url) }
        let destination = try XCTUnwrap(
            CGImageDestinationCreateWithURL(url as CFURL, UTType.gif.identifier as CFString, 2, nil))
        let frame = [kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFDelayTime: 0.1]] as CFDictionary
        for pixels in [first, second] {
            let image = try XCTUnwrap(makeRGBACGImage(pixels, width: 4, height: 1))
            CGImageDestinationAddImage(destination, image, frame)
        }
        XCTAssertTrue(CGImageDestinationFinalize(destination))

        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(source), 2)
        let loaded = try ImagePreprocessor.load(url: url)
        XCTAssertEqual(loaded.width, 4)
        XCTAssertEqual(loaded.height, 1)
        XCTAssertTrue(loaded.hasAlpha)
        XCTAssertEqual(
            ImagePreprocessor.flattenedRGB(loaded),
            [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
    }

    func testRejectsNonImages() {
        XCTAssertThrowsError(try ImagePreprocessor.load(data: Data("not an image".utf8)))
    }

    private func makeRGBACGImage(_ pixels: [UInt8], width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    private func makeCGImage(_ image: RGBAImage) -> CGImage? {
        let data = Data(image.pixels) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(
            width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
