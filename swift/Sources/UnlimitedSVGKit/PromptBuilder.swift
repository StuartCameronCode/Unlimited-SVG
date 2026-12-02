import Foundation
import Tokenizers

/// Token ids for `"<image> SVG:"` in the `plain` template, with the image span marked.
public struct PromptTokens: Sendable, Equatable {
    public var ids: [Int]
    /// Positions holding the 1057 image tokens.
    public var imageRange: Range<Int>

    public init(ids: [Int], imageRange: Range<Int>) {
        self.ids = ids
        self.imageRange = imageRange
    }

    /// `[BOS] + [<image>] * 1057 + suffix`.
    public static func svgPrompt(
        suffix: [Int], bos: Int = 0, imageTokenId: Int = ModelConstants.imageTokenId,
        imageTokenCount: Int = ModelConstants.imageTokenCount
    ) -> PromptTokens {
        let ids = [bos] + Array(repeating: imageTokenId, count: imageTokenCount) + suffix
        return PromptTokens(ids: ids, imageRange: 1 ..< 1 + imageTokenCount)
    }

    public static let promptText = " SVG:"

    public static func svgPrompt(tokenizer: any Tokenizers.Tokenizer, bos: Int = 0) -> PromptTokens {
        svgPrompt(suffix: tokenizer.encode(text: promptText, addSpecialTokens: false), bos: bos)
    }
}
