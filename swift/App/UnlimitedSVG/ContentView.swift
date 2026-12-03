import SwiftUI
import UniformTypeIdentifiers
import UnlimitedSVGKit

struct ContentView: View {
    @Environment(ConversionStore.self) private var store
    @State private var isTargeted = false
    @State private var showSource = false

    var body: some View {
        Group {
            switch store.modelState {
            case .ready:
                converter
            default:
                ModelSetupView()
            }
        }
        .onDrop(of: [.fileURL, .image], isTargeted: $isTargeted) { providers in
            DropLoader.load(providers) { urls in store.enqueue(urls) }
            return true
        }
        .onPasteCommand(of: [.fileURL, .image]) { providers in
            DropLoader.load(providers) { urls in store.enqueue(urls) }
        }
    }

    private var converter: some View {
        VStack(spacing: 0) {
            HSplitView {
                OriginalPane(job: store.selectedJob, isTargeted: isTargeted)
                    .frame(minWidth: 300, maxWidth: .infinity, maxHeight: .infinity)
                SVGPane(job: store.selectedJob, showSource: showSource)
                    .frame(minWidth: 300, maxWidth: .infinity, maxHeight: .infinity)
            }
            Divider()
            StatusBar(job: store.selectedJob)
        }
        .toolbar { toolbar }
        .navigationTitle(store.selectedJob?.title ?? "Unlimited SVG")
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItemGroup(placement: .navigation) {
            Button { Panels.openImages(into: store) } label: {
                Label("Open", systemImage: "photo.badge.plus")
            }
            .help("Open images (⌘O)")
            if store.jobs.count > 1 {
                QueueMenu()
            }
        }
        ToolbarItemGroup(placement: .primaryAction) {
            @Bindable var store = store
            Picker("Precision", selection: $store.settings.precision) {
                ForEach(WeightPrecision.appChoices, id: \.self) { Text($0.title).tag($0) }
            }
            .pickerStyle(.menu)
            .fixedSize()
            .help("\(store.settings.precision.detail) Switching keeps each result, so you can compare them.")
            Picker("Style", selection: $store.settings.style) {
                ForEach(AppSettings.Style.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .help(store.settings.styleDetail)
            Button { store.tryAgain() } label: {
                Label("Try Again", systemImage: "arrow.clockwise")
            }
            .disabled(!store.canTryAgain)
            .help(tryAgainHelp)

            Toggle(isOn: $showSource) { Label("Source", systemImage: "chevron.left.forwardslash.chevron.right") }
                .help("Show the SVG source")
            Button { if let job = store.selectedJob { store.copy(job) } } label: {
                Label("Copy SVG", systemImage: "doc.on.doc")
            }
            .disabled(store.selectedJob?.svg == nil)
            .help("Copy the SVG (⇧⌘C)")
            Button { if let job = store.selectedJob { Panels.save(job, store: store) } } label: {
                Label("Save SVG", systemImage: "square.and.arrow.down")
            }
            .disabled(store.selectedJob?.svg == nil)
            .help("Save the SVG (⌘S)")
            if let saved = store.selectedJob?.savedURL {
                Button { NSWorkspace.shared.activateFileViewerSelecting([saved]) } label: {
                    Label("Show in Finder", systemImage: "folder")
                }
                .help("Show \(saved.lastPathComponent) in Finder")
            }
            SettingsLink { Label("Settings", systemImage: "gearshape") }
                .help("Settings: temperature, token limit, model (⌘,)")
        }
    }

    private var tryAgainHelp: String {
        guard let job = store.selectedJob else { return "Try again with a new seed (⌘R)" }
        if job.status.isActive { return "Wait for this conversion to finish, or cancel it." }
        if job.status != .finished { return "Convert again (⌘R)." }
        if job.variant.temperature == 0 {
            return "Precise gives the same SVG every time. Choose Creative to try different drawings."
        }
        return "Try again with a new seed (⌘R). Earlier attempts are kept."
    }
}

struct QueueMenu: View {
    @Environment(ConversionStore.self) private var store

    var body: some View {
        Menu {
            ForEach(store.jobs) { job in
                Button {
                    store.select(job)
                } label: {
                    Label(job.menuTitle, systemImage: job.status.symbol)
                }
            }
            Divider()
            Button("Clear Finished") { store.clearFinished() }
            Button("Cancel All") { store.cancelAll() }.disabled(!store.isBusy)
        } label: {
            Label("Queue (\(store.jobs.count))", systemImage: "list.bullet")
        }
        .help("Images in this session")
    }
}

extension ConversionJob {
    var menuTitle: String {
        let seedText = seed.map { " · seed \($0)" } ?? ""
        return "\(title) — \(variant.title)\(seedText)"
    }
}

extension ConversionJob.Status {
    var symbol: String {
        switch self {
        case .queued: return "clock"
        case .loadingModel, .encoding, .generating: return "hourglass"
        case .finished: return "checkmark.circle"
        case .failed: return "exclamationmark.triangle"
        case .cancelled: return "xmark.circle"
        }
    }

    var label: String {
        switch self {
        case .queued: return "Waiting"
        case .loadingModel: return "Loading model…"
        case .encoding: return "Reading image…"
        case .generating: return "Drawing SVG…"
        case .finished: return "Done"
        case .failed(let message): return message
        case .cancelled: return "Cancelled"
        }
    }
}

struct OriginalPane: View {
    let job: ConversionJob?
    let isTargeted: Bool

    var body: some View {
        ZStack {
            Color(nsColor: .textBackgroundColor)
            if let job, let image = NSImage(contentsOf: job.sourceURL) {
                Image(nsImage: image)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fit)
                    .padding(16)
            } else {
                VStack(spacing: 12) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 48, weight: .light))
                        .foregroundStyle(.secondary)
                    Text("Drop an image here")
                        .font(.title3)
                    Text("PNG, JPEG, HEIC, TIFF, GIF, BMP, WebP and more")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
            if isTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8, 6]))
                    .padding(8)
            }
        }
        .overlay(alignment: .topLeading) { PaneLabel(text: "Original") }
    }
}

struct SVGPane: View {
    let job: ConversionJob?
    let showSource: Bool

    var body: some View {
        ZStack {
            Color(nsColor: .textBackgroundColor)
            if let job {
                if showSource {
                    ScrollView([.vertical, .horizontal]) {
                        Text(job.svg ?? job.rawOutput)
                            .font(.system(.callout, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(12)
                    }
                } else if let svg = job.previewSVG {
                    SVGWebView(svg: svg)
                        .padding(16)
                } else if job.status.isActive {
                    ProgressView(job.status.label)
                } else if case .failed(let message) = job.status {
                    ContentUnavailableView(
                        "No SVG", systemImage: "exclamationmark.triangle", description: Text(message))
                }
            } else {
                Text("The SVG appears here")
                    .font(.title3)
                    .foregroundStyle(.secondary)
            }
        }
        .overlay(alignment: .topLeading) { PaneLabel(text: "SVG") }
    }
}

struct PaneLabel: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(.regularMaterial, in: Capsule())
            .padding(10)
    }
}

struct StatusBar: View {
    let job: ConversionJob?
    @Environment(ConversionStore.self) private var store

    var body: some View {
        HStack(spacing: 12) {
            if let job {
                Image(systemName: job.status.symbol)
                    .foregroundStyle(job.status == .finished ? .green : .secondary)
                Text(job.status.label)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(job.variant.title)
                    .foregroundStyle(.secondary)
                if let seed = job.seed {
                    let attempts = store.attempts(of: job)
                    let number = (attempts.firstIndex { $0.id == job.id } ?? 0) + 1
                    Text("Attempt \(number) of \(attempts.count) · seed \(String(seed))")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                if job.tokenCount > 0 {
                    Text("\(job.tokenCount) tokens · \(job.tokensPerSecond, specifier: "%.0f") tok/s")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                if let start = job.startedAt {
                    if job.status.isActive {
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            Text(Duration.seconds(context.date.timeIntervalSince(start)).formatted(.time(pattern: .minuteSecond)))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    } else if let end = job.finishedAt {
                        Text(Duration.seconds(end.timeIntervalSince(start)).formatted(.time(pattern: .minuteSecond)))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer()
                if job.status.isActive {
                    ProgressView().controlSize(.small)
                    Button("Cancel") { store.cancel(job) }
                }
            } else {
                Text("Drop an image, paste one, or choose File ▸ Open Image…")
                    .foregroundStyle(.secondary)
                Spacer()
            }
        }
        .font(.callout)
        .padding(.horizontal, 12)
        .frame(height: 30)
    }
}
