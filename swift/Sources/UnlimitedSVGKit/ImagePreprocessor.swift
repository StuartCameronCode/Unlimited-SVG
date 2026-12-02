import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

public enum ImageLoadingError: LocalizedError {
    case unreadable(URL?)
    case conversionFailed

    public var errorDescription: String? {
        switch self {
        case .unreadable(let url):
            if let url { return "Can't read an image from \(url.lastPathComponent)." }
            return "Can't read the image data."
        case .conversionFailed:
            return "Can't convert the image to RGB."
        }
    }
}

/// An 8-bit straight-alpha RGBA bitmap, oriented upright.
public struct RGBAImage: Sendable {
    public var width: Int
    public var height: Int
    public var pixels: [UInt8]
    public var hasAlpha: Bool

    public init(width: Int, height: Int, pixels: [UInt8], hasAlpha: Bool) {
        precondition(pixels.count == width * height * 4)
        self.width = width
        self.height = height
        self.pixels = pixels
        self.hasAlpha = hasAlpha
    }
}

/// Reproduces the README's Pillow pipeline: `exif_transpose`, alpha onto white, and
/// `ImageOps.pad(..., (2048, 2048), BICUBIC, color=(127, 127, 127))`, then scales to [-1, 1].
public enum ImagePreprocessor {
    public static let supportedTypes: [UTType] = [.image]

    public static func load(url: URL) throws -> RGBAImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
            throw ImageLoadingError.unreadable(url)
        }
        return try load(source: source, url: url)
    }

    public static func load(data: Data) throws -> RGBAImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else {
            throw ImageLoadingError.unreadable(nil)
        }
        return try load(source: source, url: nil)
    }

    static func load(source: CGImageSource, url: URL?) throws -> RGBAImage {
        guard CGImageSourceGetCount(source) > 0,
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { throw ImageLoadingError.unreadable(url) }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let decoded = try rgba(from: image)
        return oriented(decoded, exifOrientation: orientation)
    }

    static func rgba(from image: CGImage) throws -> RGBAImage {
        let colorSpace: CGColorSpace
        if let own = image.colorSpace, own.model == .rgb {
            colorSpace = own
        } else {
            colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        }
        guard
            var format = vImage_CGImageFormat(
                bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue))
        else { throw ImageLoadingError.conversionFailed }
        var buffer = vImage_Buffer()
        let error = vImageBuffer_InitWithCGImage(
            &buffer, &format, nil, image, vImage_Flags(kvImageNoFlags))
        guard error == kvImageNoError else { throw ImageLoadingError.conversionFailed }
        defer { free(buffer.data) }

        let width = Int(buffer.width)
        let height = Int(buffer.height)
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let rowBytes = width * 4
        pixels.withUnsafeMutableBytes { dst in
            for y in 0 ..< height {
                let src = buffer.data.advanced(by: y * buffer.rowBytes)
                dst.baseAddress!.advanced(by: y * rowBytes).copyMemory(from: src, byteCount: rowBytes)
            }
        }
        let alpha = image.alphaInfo
        let hasAlpha = !(alpha == .none || alpha == .noneSkipFirst || alpha == .noneSkipLast)
        return RGBAImage(width: width, height: height, pixels: pixels, hasAlpha: hasAlpha)
    }

    /// Applies an EXIF orientation (1–8) like Pillow's `ImageOps.exif_transpose`.
    public static func oriented(_ image: RGBAImage, exifOrientation: Int) -> RGBAImage {
        guard (2 ... 8).contains(exifOrientation) else { return image }
        let w = image.width
        let h = image.height
        let swaps = exifOrientation >= 5
        let outW = swaps ? h : w
        let outH = swaps ? w : h
        var out = [UInt8](repeating: 0, count: image.pixels.count)
        image.pixels.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for oy in 0 ..< outH {
                    for ox in 0 ..< outW {
                        let (sx, sy): (Int, Int)
                        switch exifOrientation {
                        case 2: (sx, sy) = (w - 1 - ox, oy)
                        case 3: (sx, sy) = (w - 1 - ox, h - 1 - oy)
                        case 4: (sx, sy) = (ox, h - 1 - oy)
                        case 5: (sx, sy) = (oy, ox)
                        case 6: (sx, sy) = (oy, h - 1 - ox)
                        case 7: (sx, sy) = (w - 1 - oy, h - 1 - ox)
                        default: (sx, sy) = (w - 1 - oy, ox)
                        }
                        let s = (sy * w + sx) * 4
                        let d = (oy * outW + ox) * 4
                        dst[d] = src[s]
                        dst[d + 1] = src[s + 1]
                        dst[d + 2] = src[s + 2]
                        dst[d + 3] = src[s + 3]
                    }
                }
            }
        }
        return RGBAImage(width: outW, height: outH, pixels: out, hasAlpha: image.hasAlpha)
    }

    /// Composites onto white with Pillow's `paste(mask=alpha)` rounding.
    public static func flattenedRGB(_ image: RGBAImage) -> [UInt8] {
        var rgb = [UInt8](repeating: 0, count: image.width * image.height * 3)
        image.pixels.withUnsafeBufferPointer { src in
            rgb.withUnsafeMutableBufferPointer { dst in
                for i in 0 ..< image.width * image.height {
                    let a = image.hasAlpha ? Int(src[i * 4 + 3]) : 255
                    for c in 0 ..< 3 {
                        let value = Int(src[i * 4 + c])
                        if a == 255 {
                            dst[i * 3 + c] = UInt8(value)
                        } else {
                            let tmp = 255 * (255 - a) + value * a + 128
                            dst[i * 3 + c] = UInt8(((tmp >> 8) + tmp) >> 8)
                        }
                    }
                }
            }
        }
        return rgb
    }

    @inline(__always)
    static func pythonRound(_ value: Double) -> Int {
        Int(value.rounded(.toNearestOrEven))
    }

    /// Size and offset that `ImageOps.pad` uses to fit an image in a square canvas.
    public static func padLayout(width: Int, height: Int, size: Int = ModelConstants.imageSize)
        -> (width: Int, height: Int, x: Int, y: Int)
    {
        var newWidth = size
        var newHeight = size
        let ratio = Double(width) / Double(height)
        if ratio != 1 {
            if ratio > 1 {
                newHeight = pythonRound(Double(height) / Double(width) * Double(size))
            } else {
                newWidth = pythonRound(Double(width) / Double(height) * Double(size))
            }
        }
        let x = newWidth != size ? pythonRound(Double(size - newWidth) * 0.5) : 0
        let y = newWidth == size && newHeight != size ? pythonRound(Double(size - newHeight) * 0.5) : 0
        return (newWidth, newHeight, x, y)
    }

    /// The padded 2048 × 2048 RGB canvas as interleaved bytes.
    public static func paddedCanvas(_ image: RGBAImage, size: Int = ModelConstants.imageSize) -> [UInt8] {
        let rgb = flattenedRGB(image)
        let layout = padLayout(width: image.width, height: image.height, size: size)
        let resized =
            (layout.width == image.width && layout.height == image.height)
            ? rgb
            : Interpolation.pillowBicubic(
                rgb: rgb, width: image.width, height: image.height,
                outWidth: layout.width, outHeight: layout.height)
        var canvas = [UInt8](repeating: ModelConstants.paddingGray, count: size * size * 3)
        let rowBytes = layout.width * 3
        resized.withUnsafeBytes { src in
            canvas.withUnsafeMutableBytes { dst in
                for y in 0 ..< layout.height {
                    let d = ((y + layout.y) * size + layout.x) * 3
                    dst.baseAddress!.advanced(by: d).copyMemory(
                        from: src.baseAddress!.advanced(by: y * rowBytes), byteCount: rowBytes)
                }
            }
        }
        return canvas
    }

    /// Model input: `[1, 2048, 2048, 3]` float32 in [-1, 1] (NHWC).
    public static func pixelValues(_ image: RGBAImage) -> MLXArray {
        let size = ModelConstants.imageSize
        let canvas = paddedCanvas(image, size: size)
        let bytes = MLXArray(canvas, [1, size, size, 3])
        return bytes.asType(.float32) / 127.5 - 1
    }

    public static func pixelValues(url: URL) throws -> MLXArray {
        try pixelValues(load(url: url))
    }
}
