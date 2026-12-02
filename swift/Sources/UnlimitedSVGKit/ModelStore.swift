import Foundation
import Hub

/// Finds or downloads the official `baidu/Unlimited-SVG` checkpoint.
public enum ModelStore {
    public static let environmentKey = "UNLIMITED_SVG_MODEL_DIR"
    public static let userDefaultsKey = "ModelDirectory"
    static let requiredFiles = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    static let downloadGlobs = ["*.json", "*.safetensors"]

    /// `~/Library/Application Support/Unlimited SVG/Models`
    public static var downloadBase: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first!
        return support.appending(path: "Unlimited SVG/Models", directoryHint: .isDirectory)
    }

    public static var downloadLocation: URL {
        HubApi(downloadBase: downloadBase).localRepoLocation(
            Hub.Repo(id: ModelConstants.repositoryId))
    }

    /// Places that are checked, in order.
    public static func candidateDirectories(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = .standard
    ) -> [URL] {
        var candidates = [URL]()
        if let path = environment[environmentKey], !path.isEmpty {
            candidates.append(URL(filePath: (path as NSString).expandingTildeInPath))
        }
        if let path = defaults.string(forKey: userDefaultsKey), !path.isEmpty {
            candidates.append(URL(filePath: path))
        }
        candidates.append(downloadLocation)
        let home = FileManager.default.homeDirectoryForCurrentUser
        candidates.append(home.appending(path: ".cache/unlimited-svg/Unlimited-SVG"))
        let hfSnapshots = home.appending(
            path: ".cache/huggingface/hub/models--baidu--Unlimited-SVG/snapshots")
        if let snapshots = try? FileManager.default.contentsOfDirectory(
            at: hfSnapshots, includingPropertiesForKeys: [.contentModificationDateKey])
        {
            candidates.append(contentsOf: snapshots.sorted { $0.path > $1.path })
        }
        return candidates
    }

    public static func isComplete(_ directory: URL) -> Bool {
        let fm = FileManager.default
        guard requiredFiles.allSatisfy({ fm.fileExists(atPath: directory.appending(path: $0).path) })
        else { return false }
        let files = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
        return files.contains { $0.hasSuffix(".safetensors") }
    }

    public static func locate() -> URL? {
        candidateDirectories().first(where: isComplete)
    }

    /// Downloads (or resumes) the checkpoint into ``downloadBase``. About 6.7 GB.
    public static func download(progress: @escaping @Sendable (Double) -> Void) async throws -> URL {
        let hub = HubApi(downloadBase: downloadBase)
        return try await hub.snapshot(
            from: Hub.Repo(id: ModelConstants.repositoryId), matching: downloadGlobs
        ) { p in
            progress(p.fractionCompleted)
        }
    }
}
