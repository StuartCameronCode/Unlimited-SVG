import SwiftUI
import UnlimitedSVGKit

struct SettingsView: View {
    @Environment(ConversionStore.self) private var store
    /// The slider's value while dragging; committed on release so each step doesn't start a conversion.
    @State private var temperature: Float?
    @State private var isDraggingTemperature = false

    private func commitTemperature() {
        guard let value = temperature else { return }
        temperature = nil
        if value != store.settings.temperature { store.settings.temperatureSetting = value }
    }

    var body: some View {
        @Bindable var store = store
        Form {
            Section("Output") {
                LabeledContent("Temperature") {
                    HStack {
                        Slider(
                            value: Binding(
                                get: { temperature ?? store.settings.temperature },
                                set: { temperature = AppSettings.round($0) }),
                            in: 0 ... 1, step: 0.05
                        ) {
                            Text("Temperature")
                        } minimumValueLabel: {
                            Text("0")
                        } maximumValueLabel: {
                            Text("1")
                        } onEditingChanged: { editing in
                            isDraggingTemperature = editing
                            if !editing { commitTemperature() }
                        }
                        .labelsHidden()
                        // Arrow keys change the value without a drag: commit once they pause.
                        .task(id: temperature) {
                            guard temperature != nil, !isDraggingTemperature else { return }
                            try? await Task.sleep(for: .milliseconds(600))
                            if !Task.isCancelled, !isDraggingTemperature { commitTemperature() }
                        }
                        Text(AppSettings.format(temperature ?? store.settings.temperature))
                            .monospacedDigit()
                            .frame(width: 36, alignment: .trailing)
                    }
                }
                Text(
                    "0 is Precise and always gives the same SVG: best for diagrams, logos, charts and CAD. 0.5–0.8 suits photos and scenes; higher varies more between attempts. Creative in the toolbar uses the last value above 0 (now \(AppSettings.format(store.settings.creativeTemperature)))."
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                Stepper(
                    "Token limit: \(store.settings.maxTokens)", value: $store.settings.maxTokens,
                    in: 2_000 ... 30_000, step: 2_000)
            }
            Section("Model") {
                Picker("Precision", selection: $store.settings.precision) {
                    ForEach(WeightPrecision.appChoices, id: \.self) { Text($0.title).tag($0) }
                }
                Text(
                    "\(store.settings.precision.detail) Also in the toolbar: each image keeps its SVG for every precision and temperature you try, so you can switch back and forth."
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
