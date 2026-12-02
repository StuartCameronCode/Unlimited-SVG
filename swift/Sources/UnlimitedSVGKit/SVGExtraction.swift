import Foundation

public enum SVGExtractionError: LocalizedError, Equatable {
    case incomplete
    case invalidXML(String)

    public var errorDescription: String? {
        switch self {
        case .incomplete: return "The model didn't finish the SVG."
        case .invalidXML(let reason): return "The SVG isn't valid XML: \(reason)"
        }
    }
}

public enum SVGExtraction {
    /// First `<svg\b.*?</svg>` in the raw output, like the README's regex.
    public static func firstSVG(in text: String) -> String? {
        guard let start = text.range(of: #"<svg\b"#, options: .regularExpression) else {
            return nil
        }
        guard let end = text.range(of: "</svg>", range: start.upperBound ..< text.endIndex) else {
            return nil
        }
        return String(text[start.lowerBound ..< end.upperBound])
    }

    /// The SVG from the raw output, checked to be well-formed XML.
    public static func extract(from text: String) throws -> String {
        guard let svg = firstSVG(in: text) else { throw SVGExtractionError.incomplete }
        try validate(svg)
        return svg
    }

    public static func validate(_ svg: String) throws {
        let parser = XMLParser(data: Data(svg.utf8))
        if !parser.parse() {
            let message = parser.parserError?.localizedDescription ?? "unknown error"
            throw SVGExtractionError.invalidXML(message)
        }
    }

    /// Best-effort renderable SVG from a partial stream: drops any trailing unfinished tag
    /// and closes the elements that are still open. Returns nil before `<svg` appears.
    public static func closingPartial(_ text: String) -> String? {
        if let complete = firstSVG(in: text) { return complete }
        guard let start = text.range(of: #"<svg\b"#, options: .regularExpression) else {
            return nil
        }
        var body = String(text[start.lowerBound...])
        if let lastOpen = body.lastIndex(of: "<"),
            body[lastOpen...].firstIndex(of: ">") == nil
        {
            body = String(body[..<lastOpen])
        }
        var stack = [String]()
        var index = body.startIndex
        while let open = body[index...].firstIndex(of: "<") {
            guard let close = body[open...].firstIndex(of: ">") else { break }
            let tag = body[body.index(after: open) ..< close]
            index = body.index(after: close)
            if tag.hasPrefix("?") || tag.hasPrefix("!") { continue }
            if tag.hasPrefix("/") {
                let name = tag.dropFirst().trimmingCharacters(in: .whitespaces)
                if let match = stack.lastIndex(of: name) { stack.removeSubrange(match...) }
                continue
            }
            if tag.hasSuffix("/") { continue }
            let name = tag.prefix { !$0.isWhitespace && $0 != "/" }
            if !name.isEmpty { stack.append(String(name)) }
        }
        guard !stack.isEmpty else { return body }
        if let last = stack.last, last == "text" || last == "tspan" || last == "style" {
            // Text content may be cut mid-entity; trim to the last complete one.
            if let amp = body.lastIndex(of: "&"), body[amp...].firstIndex(of: ";") == nil {
                body = String(body[..<amp])
            }
        }
        return body + stack.reversed().map { "</\($0)>" }.joined()
    }
}
