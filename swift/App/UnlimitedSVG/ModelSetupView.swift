import SwiftUI
import UnlimitedSVGKit

/// Shown until the checkpoint is found or downloaded.
struct ModelSetupView: View {
    @Environment(ConversionStore.self) private var store

    var body: some View {
        VStack(spacing: 18) {
            Image(systemName: "square.and.arrow.down.on.square")
                .font(.system(size: 52, weight: .light))
                .foregroundStyle(.tint)
            Text("Get the Unlimited-SVG model")
                .font(.title2.weight(.semibold))
            Text(
                "Unlimited SVG runs the \(ModelConstants.repositoryId) model on this Mac. It needs the model weights from Hugging Face, about 6.7 GB, saved in Application Support."
            )
            .multilineTextAlignment(.center)
            .foregroundStyle(.secondary)
            .frame(maxWidth: 440)

            switch store.modelState {
            case .downloading(let fraction):
                ProgressView(value: fraction) {
                    Text("Downloading… \(Int(fraction * 100))%")
                }
                .frame(maxWidth: 360)
            case .failed(let message):
                Text(message)
                    .foregroundStyle(.red)
                    .frame(maxWidth: 440)
                buttons
            default:
                buttons
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var buttons: some View {
        HStack {
            Button("Choose Existing Folder…") { Panels.chooseModelFolder(store: store) }
            Button("Download Model") { store.downloadModel() }
                .keyboardShortcut(.defaultAction)
        }
    }
}
