import Foundation

/// Resampling that matches PyTorch's `F.interpolate` and Pillow's `Image.resize`.
///
/// Both PyTorch's antialiased bicubic mode and Pillow's BICUBIC filter use the same
/// separable convolution: a cubic kernel with a = -0.5 whose support widens when
/// downscaling. PyTorch works in floating point; Pillow rounds to 8 bits after each pass.
public enum Interpolation {
    public struct Taps: Equatable {
        public var start: Int
        public var weights: [Double]
    }

    static func cubic(_ x: Double) -> Double {
        let a = -0.5
        let x = abs(x)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }

    /// Normalised taps for each output index of a 1-D antialiased bicubic resample.
    public static func bicubicTaps(inSize: Int, outSize: Int) -> [Taps] {
        let scale = Double(inSize) / Double(outSize)
        let filterScale = max(scale, 1)
        let support = 2 * filterScale
        let invScale = 1 / filterScale
        return (0 ..< outSize).map { i in
            let center = (Double(i) + 0.5) * scale
            let xmin = max(Int(center - support + 0.5), 0)
            let xmax = min(Int(center + support + 0.5), inSize)
            var weights = (xmin ..< xmax).map { cubic((Double($0) - center + 0.5) * invScale) }
            let total = weights.reduce(0, +)
            if total != 0 { weights = weights.map { $0 / total } }
            return Taps(start: xmin, weights: weights)
        }
    }

    /// `F.interpolate(mode="bicubic", antialias=True, align_corners=False)` on an
    /// `[height, width, channels]` grid. The width pass runs first, as in PyTorch.
    public static func bicubicAntialiased(
        _ input: [Float], height: Int, width: Int, channels: Int, outHeight: Int, outWidth: Int
    ) -> [Float] {
        precondition(input.count == height * width * channels)
        let xTaps = bicubicTaps(inSize: width, outSize: outWidth)
        var horizontal = [Float](repeating: 0, count: height * outWidth * channels)
        for y in 0 ..< height {
            for (ox, tap) in xTaps.enumerated() {
                for c in 0 ..< channels {
                    var sum = 0.0
                    for (k, w) in tap.weights.enumerated() {
                        sum += Double(input[(y * width + tap.start + k) * channels + c]) * w
                    }
                    horizontal[(y * outWidth + ox) * channels + c] = Float(sum)
                }
            }
        }
        let yTaps = bicubicTaps(inSize: height, outSize: outHeight)
        var output = [Float](repeating: 0, count: outHeight * outWidth * channels)
        for (oy, tap) in yTaps.enumerated() {
            for x in 0 ..< outWidth {
                for c in 0 ..< channels {
                    var sum = 0.0
                    for (k, w) in tap.weights.enumerated() {
                        sum += Double(horizontal[((tap.start + k) * outWidth + x) * channels + c]) * w
                    }
                    output[(oy * outWidth + x) * channels + c] = Float(sum)
                }
            }
        }
        return output
    }

    /// `F.interpolate(mode="linear", align_corners=False)` along the first axis of `[length, channels]`.
    public static func linear(_ input: [Float], length: Int, channels: Int, outLength: Int) -> [Float] {
        precondition(input.count == length * channels)
        let scale = Double(length) / Double(outLength)
        var output = [Float](repeating: 0, count: outLength * channels)
        for i in 0 ..< outLength {
            let source = max((Double(i) + 0.5) * scale - 0.5, 0)
            let i0 = min(Int(source), length - 1)
            let i1 = min(i0 + 1, length - 1)
            let lambda = source - Double(i0)
            for c in 0 ..< channels {
                let a = Double(input[i0 * channels + c])
                let b = Double(input[i1 * channels + c])
                output[i * channels + c] = Float(a * (1 - lambda) + b * lambda)
            }
        }
        return output
    }

    // MARK: - Pillow

    static let precisionBits = 32 - 8 - 2

    static func fixedPoint(_ taps: [Taps]) -> [(start: Int, weights: [Int32])] {
        let one = Double(1 << precisionBits)
        return taps.map { tap in
            (tap.start, tap.weights.map { Int32($0 * one + ($0 < 0 ? -0.5 : 0.5)) })
        }
    }

    @inline(__always)
    static func clip8(_ value: Int64) -> UInt8 {
        let shifted = value >> Int64(precisionBits)
        return UInt8(clamping: shifted)
    }

    /// Pillow's `Image.resize(size, Image.BICUBIC)` for interleaved 8-bit RGB.
    public static func pillowBicubic(
        rgb: [UInt8], width: Int, height: Int, outWidth: Int, outHeight: Int
    ) -> [UInt8] {
        precondition(rgb.count == width * height * 3)
        var current = rgb
        var currentWidth = width
        if outWidth != width {
            let taps = fixedPoint(bicubicTaps(inSize: width, outSize: outWidth))
            var out = [UInt8](repeating: 0, count: outWidth * height * 3)
            current.withUnsafeBufferPointer { src in
                out.withUnsafeMutableBufferPointer { dst in
                    for y in 0 ..< height {
                        let row = y * width * 3
                        for (ox, tap) in taps.enumerated() {
                            var r: Int64 = 1 << (precisionBits - 1)
                            var g = r
                            var b = r
                            for (k, w) in tap.weights.enumerated() {
                                let p = row + (tap.start + k) * 3
                                let w = Int64(w)
                                r += Int64(src[p]) * w
                                g += Int64(src[p + 1]) * w
                                b += Int64(src[p + 2]) * w
                            }
                            let o = (y * outWidth + ox) * 3
                            dst[o] = clip8(r)
                            dst[o + 1] = clip8(g)
                            dst[o + 2] = clip8(b)
                        }
                    }
                }
            }
            current = out
            currentWidth = outWidth
        }
        if outHeight != height {
            let taps = fixedPoint(bicubicTaps(inSize: height, outSize: outHeight))
            var out = [UInt8](repeating: 0, count: currentWidth * outHeight * 3)
            let stride = currentWidth * 3
            current.withUnsafeBufferPointer { src in
                out.withUnsafeMutableBufferPointer { dst in
                    for (oy, tap) in taps.enumerated() {
                        for x in 0 ..< stride {
                            var sum: Int64 = 1 << (precisionBits - 1)
                            for (k, w) in tap.weights.enumerated() {
                                sum += Int64(src[(tap.start + k) * stride + x]) * Int64(w)
                            }
                            dst[oy * stride + x] = clip8(sum)
                        }
                    }
                }
            }
            current = out
        }
        return current
    }
}
