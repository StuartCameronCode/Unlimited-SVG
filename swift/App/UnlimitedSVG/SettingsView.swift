import SwiftUI
import UnlimitedSVGKit

struct SettingsView: View {
    @Environment(ConversionStore.self) private var store

    var body: some View {
        @Bindable var store = store
        Form {
            Section("Output") {
                Picker("Style", selection: $store.settings.style) {
                    ForEach(AppSettings.Style.allCases) { style in
                        Text(style.title).tag(style)
                    }
                }
                Text(store.settings.style.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Stepper(
                    "Token limit: \(store.settings.maxTokens)", value: $store.settings.maxTokens,
                    in: 2_000 ... 30_000, step: 2_000)
            }
            Section("Model") {
                Picker("Precision", selection: $store.settings.precision) {
                    Text("Balanced (recommended)").tag(WeightPrecision.float32Vision)
                    Text("Full precision (most memory)").tag(WeightPrecision.float32)
                    Text("8-bit decoder (less memory)").tag(WeightPrecision.decoder8bit)
                    Text("4-bit decoder (least memory)").tag(WeightPrecision.decoder4bit)
                    Text("bfloat16 (lower fidelity)").tag(WeightPrecision.bfloat16)
                }
                Text(
                    "Full precision reproduces the original model's output exactly, at about half the speed. Try it if a drawing comes out wrong."
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                LabeledContent("Location") {
                    if case .ready(let url) = store.modelState {
                        Text(url.path(percentEncoded: false))
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                    } else {
                        Text("Not installed").foregroundStyle(.secondary)
                    }
                }
                HStack {
                    Button("Choose Folder…") { Panels.chooseModelFolder(store: store) }
                    if case .ready(let url) = store.modelState {
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                    }
                }
            }
            Section("Finder") {
                Text(
                    "Right-click images in Finder and choose Services ▸ Convert to SVG. The SVG is saved next to each image. If the item is missing, move the app to Applications and open it once."
                )
                .font(.callout)
                .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .frame(width: 480)
        .padding(.vertical, 8)
    }
}
