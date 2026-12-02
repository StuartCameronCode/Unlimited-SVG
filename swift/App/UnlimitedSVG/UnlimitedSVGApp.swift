import AppKit
import SwiftUI
import UserNotifications
import UnlimitedSVGKit

@main
struct UnlimitedSVGApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        Settings {
            SettingsView()
                .environment(appDelegate.store)
        }
        .commands { AppCommands(store: appDelegate.store, showMainWindow: appDelegate.showMainWindow) }
    }
}

/// Owns the main window in AppKit so a Finder service, the Dock or "Open With" can always show it,
/// even when the app was launched in the background by the service.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let store = ConversionStore()
    private let services = ServiceProvider()
    private var window: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        services.store = store
        services.showMainWindow = { [weak self] in self?.showMainWindow() }
        NSApp.servicesProvider = services
        NSUpdateDynamicServices()
        store.onFinished = { job in Notifier.jobFinished(job) }
        showMainWindow()
    }

    func showMainWindow() {
        if window == nil {
            let root = ContentView()
                .environment(store)
                .frame(minWidth: 820, minHeight: 520)
            let hosting = NSHostingController(rootView: root)
            hosting.sceneBridgingOptions = [.toolbars, .title]
            let window = NSWindow(contentViewController: hosting)
            window.title = "Unlimited SVG"
            window.styleMask = [.titled, .closable, .miniaturizable, .resizable]
            window.isReleasedWhenClosed = false
            window.setContentSize(NSSize(width: 1200, height: 720))
            window.center()
            window.setFrameAutosaveName("MainWindow")
            self.window = window
        }
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    /// Files dropped on the Dock icon or opened with the app.
    func application(_ application: NSApplication, open urls: [URL]) {
        showMainWindow()
        store.enqueue(urls)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag { showMainWindow() }
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
}

struct AppCommands: Commands {
    let store: ConversionStore
    let showMainWindow: @MainActor () -> Void

    var body: some Commands {
        CommandGroup(before: .windowList) {
            Button("Converter Window") { showMainWindow() }
                .keyboardShortcut("1")
            Divider()
        }
        CommandGroup(replacing: .newItem) {
            Button("Open Image…") { Panels.openImages(into: store) }
                .keyboardShortcut("o")
        }
        CommandGroup(replacing: .saveItem) {
            Button("Save SVG…") {
                if let job = store.selectedJob { Panels.save(job, store: store) }
            }
            .keyboardShortcut("s")
            .disabled(store.selectedJob?.svg == nil)
        }
        CommandGroup(after: .saveItem) {
            Button("Regenerate SVG") {
                if let job = store.selectedJob { store.regenerate(job) }
            }
            .keyboardShortcut("r")
            .disabled(store.selectedJob == nil || store.selectedJob?.status.isActive == true)
        }
        CommandGroup(after: .pasteboard) {
            Button("Copy SVG") {
                if let job = store.selectedJob { store.copy(job) }
            }
            .keyboardShortcut("c", modifiers: [.command, .shift])
            .disabled(store.selectedJob?.svg == nil)
        }
    }
}

/// Posts a notification when a Finder-service conversion completes, or when the app is in the background.
@MainActor
enum Notifier {
    static func requestAuthorization() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    static func jobFinished(_ job: ConversionJob) {
        guard job.saveBesideSource || !NSApp.isActive else { return }
        requestAuthorization()
        let content = UNMutableNotificationContent()
        switch job.status {
        case .finished:
            content.title = "SVG ready"
            content.body = job.savedURL.map { "Saved \($0.lastPathComponent)" } ?? job.title
        case .failed(let message):
            content.title = "Couldn't convert \(job.title)"
            content.body = message
        default:
            return
        }
        let request = UNNotificationRequest(identifier: job.id.uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(request)
    }
}
