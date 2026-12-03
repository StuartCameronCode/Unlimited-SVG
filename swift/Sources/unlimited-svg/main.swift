import Foundation
import MLX
import UnlimitedSVGKit

let usage = """
    Usage: unlimited-svg <image>... [options]

    Converts images to SVG with the Unlimited-SVG model on Apple Silicon (MLX).

    Options:
      -o, --output PATH      Output file (one input) or directory (several inputs).
                             Default: <image>.svg beside each input, never overwriting.
      --model DIR            Model folder (default: $UNLIMITED_SVG_MODEL_DIR or a known location).
      --download             Download baidu/Unlimited-SVG (~6.7 GB) if it isn't found.
      --temperature T        0 = greedy (default). 0.5–0.8 suits photos.
      --max-tokens N         Default 30000.
      --seed N               Random seed for sampling (temperature > 0).
      --precision P          float32Vision (default), float32, bfloat16, decoder8bit, decoder4bit.
      --raw PATH             Also write the raw model output.
      --tokens PATH          Also write the token ids, stop reason and timings as JSON
                             (compare with tools/compare/compare_runs.py).
      -q, --quiet            Don't stream the SVG to stderr.
    """

struct Options {
    var inputs = [URL]()
    var output: URL?
    var model: URL?
    var download = false
    var generation = GenerationOptions()
    var precision = WeightPrecision.recommended
    var raw: URL?
    var tokens: URL?
    var quiet = false
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

func parse() -> Options {
    var options = Options()
    var args = CommandLine.arguments.dropFirst()
    func value(_ flag: String) -> String {
        guard let v = args.popFirst() else { fail("\(flag) needs a value") }
        return v
    }
    while let arg = args.popFirst() {
        switch arg {
        case "-h", "--help":
            print(usage)
            exit(0)
        case "-o", "--output": options.output = URL(filePath: value(arg))
        case "--model": options.model = URL(filePath: value(arg))
        case "--download": options.download = true
        case "--temperature":
            guard let t = Float(value(arg)), t >= 0 else { fail("bad temperature") }
            options.generation.temperature = t
        case "--max-tokens":
            guard let n = Int(value(arg)), n > 0 else { fail("bad max tokens") }
            options.generation.maxTokens = n
        case "--seed":
            guard let n = UInt64(value(arg)) else { fail("bad seed") }
            options.generation.seed = n
        case "--precision":
            guard let p = WeightPrecision(rawValue: value(arg)) else { fail("bad precision") }
            options.precision = p
        case "--raw": options.raw = URL(filePath: value(arg))
        case "--tokens": options.tokens = URL(filePath: value(arg))
        case "-q", "--quiet": options.quiet = true
        default:
            if arg.hasPrefix("-") { fail("unknown option \(arg)") }
            options.inputs.append(URL(filePath: arg))
        }
    }
    if options.inputs.isEmpty {
        print(usage)
        exit(2)
    }
    return options
}

func resolveModel(_ options: Options) async throws -> URL {
    if let model = options.model {
        guard ModelStore.isComplete(model) else { fail("\(model.path) isn't a complete model folder") }
        return model
    }
    if let found = ModelStore.locate() { return found }
    guard options.download else {
        fail("model not found. Pass --model DIR, set \(ModelStore.environmentKey), or use --download.")
    }
    FileHandle.standardError.write(Data("Downloading \(ModelConstants.repositoryId)…\n".utf8))
    return try await ModelStore.download { fraction in
        FileHandle.standardError.write(Data(String(format: "\r%5.1f%%", fraction * 100).utf8))
    }
}

func outputURL(for input: URL, options: Options) -> URL {
    guard let output = options.output else { return OutputNaming.svgURL(for: input) }
    var isDirectory: ObjCBool = false
    if options.inputs.count > 1
        || (FileManager.default.fileExists(atPath: output.path, isDirectory: &isDirectory)
            && isDirectory.boolValue)
    {
        try? FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        return OutputNaming.svgURL(for: input, in: output)
    }
    return output
}

let options = parse()
let modelDirectory = try await resolveModel(options)
let converter = SVGConverter(modelDirectory: modelDirectory, precision: options.precision)
let loadStart = Date()
try await converter.load()
FileHandle.standardError.write(
    Data(String(format: "Loaded model in %.1fs\n", Date().timeIntervalSince(loadStart)).utf8))

var failures = 0
for input in options.inputs {
    let quiet = options.quiet
    do {
        let result = try await converter.convert(imageURL: input, options: options.generation) {
            event in
            if quiet { return }
            if case .generating(let delta, _, _) = event {
                FileHandle.standardError.write(Data(delta.utf8))
            }
        }
        if let raw = options.raw { try result.rawOutput.write(to: raw, atomically: true, encoding: .utf8) }
        if let tokens = options.tokens {
            let record = ConversionRecord(
                result: result, precision: options.precision, options: options.generation)
            try record.jsonData().write(to: tokens, options: .atomic)
        }
        let summary = String(
            format: "\n%@: %d tokens, encode %.1fs, generate %.1fs (%.1f tok/s), stop: %@, peak %.1f GB\n",
            input.lastPathComponent, result.tokenCount, result.encodeSeconds, result.generateSeconds,
            result.tokensPerSecond, result.stopReason.rawValue,
            Double(Memory.peakMemory) / 1_073_741_824)
        FileHandle.standardError.write(Data(summary.utf8))
        guard let svg = result.svg else {
            failures += 1
            FileHandle.standardError.write(
                Data("error: \(result.extractionError ?? "no SVG") for \(input.path)\n".utf8))
            continue
        }
        let destination = outputURL(for: input, options: options)
        try svg.write(to: destination, atomically: true, encoding: .utf8)
        print(destination.path)
    } catch {
        failures += 1
        FileHandle.standardError.write(Data("error: \(input.path): \(error.localizedDescription)\n".utf8))
    }
}
exit(failures == 0 ? 0 : 1)
