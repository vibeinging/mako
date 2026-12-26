import AppKit
import WebKit

/// Configuration for hosting a local HTTP service + `ui/kit` Web frontend inside
/// a native macOS `WKWebView` window with transparent titlebar drag, traffic-light
/// clearance, dark/light/system sync, clipboard bridge, and menu bar item.
public struct DesktopShellConfig {
    public var appDisplayName: String
    public var version: String
    public var aboutCredits: String
    public var serviceExecutableRelativePath: String
    public var serviceArguments: [String]
    public var serviceEnvironment: [String: String]
    public var expectedPort: Int
    public var themeDefaultsKey: String
    public var legacyThemeDefaultsKey: String?
    public var legacyThemeJSGlobal: String?
    public var statusSymbolName: String
    public var initialWindowSize: NSSize
    public var minWindowSize: NSSize
    public var darkSurfaceColor: NSColor
    public var lightSurfaceColor: NSColor

    public init(
        appDisplayName: String,
        version: String,
        aboutCredits: String,
        serviceExecutableRelativePath: String,
        serviceArguments: [String],
        serviceEnvironment: [String: String] = [:],
        expectedPort: Int,
        themeDefaultsKey: String,
        legacyThemeDefaultsKey: String? = nil,
        legacyThemeJSGlobal: String? = nil,
        statusSymbolName: String = "shippingbox",
        initialWindowSize: NSSize = NSSize(width: 1280, height: 850),
        minWindowSize: NSSize = NSSize(width: 900, height: 650),
        darkSurfaceColor: NSColor = NSColor(srgbRed: 24/255, green: 34/255, blue: 44/255, alpha: 1),
        lightSurfaceColor: NSColor = NSColor.white
    ) {
        self.appDisplayName = appDisplayName
        self.version = version
        self.aboutCredits = aboutCredits
        self.serviceExecutableRelativePath = serviceExecutableRelativePath
        self.serviceArguments = serviceArguments
        self.serviceEnvironment = serviceEnvironment
        self.expectedPort = expectedPort
        self.themeDefaultsKey = themeDefaultsKey
        self.legacyThemeDefaultsKey = legacyThemeDefaultsKey
        self.legacyThemeJSGlobal = legacyThemeJSGlobal
        self.statusSymbolName = statusSymbolName
        self.initialWindowSize = initialWindowSize
        self.minWindowSize = minWindowSize
        self.darkSurfaceColor = darkSurfaceColor
        self.lightSurfaceColor = lightSurfaceColor
    }
}

/// Receives real mouse-down events for `[data-window-drag]` regions so AppKit handles
/// smooth multi-display dragging without intercepting standard macOS traffic lights or controls.
public final class WindowDragSurface: NSView {
    public var regions: [NSRect] = []
    public var exclusions: [NSRect] = []
    public var viewport = NSSize.zero
    public override var isFlipped: Bool { true }
    public override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    public override func hitTest(_ point: NSPoint) -> NSView? {
        let local = convert(point, from: superview)
        guard bounds.contains(local), let window = window else { return nil }
        for kind in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            if let button = window.standardWindowButton(kind), !button.isHidden,
               button.bounds.insetBy(dx: -3, dy: -3).contains(button.convert(local, from: self)) {
                return nil
            }
        }
        let pagePoint = NSPoint(
            x: local.x * viewport.width / max(bounds.width, 1),
            y: local.y * viewport.height / max(bounds.height, 1)
        )
        if exclusions.contains(where: { $0.contains(pagePoint) }) { return nil }
        let titlebarHeight = max(0, bounds.height - window.contentLayoutRect.maxY)
        return local.y < titlebarHeight || regions.contains(where: { $0.contains(pagePoint) }) ? self : nil
    }

    public override func mouseDown(with event: NSEvent) { window?.performDrag(with: event) }
}

/// Origin-pinned `WKScriptMessageHandlerWithReply` bridge powering `ui/kit/appearance.js`,
/// `ui/kit/window-drag.js`, and clipboard writes.
public final class DesktopNativeBridge: NSObject, WKScriptMessageHandlerWithReply {
    public weak var dragSurface: WindowDragSurface?
    public var expectedPort: Int = 17321
    public var appearanceChanged: ((String) -> String)?
    public var pickDirectory: ((@escaping (String?) -> Void) -> Void)?

    public func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage,
        replyHandler: @escaping (Any?, String?) -> Void
    ) {
        guard message.frameInfo.isMainFrame,
              message.frameInfo.securityOrigin.host == "127.0.0.1",
              message.frameInfo.securityOrigin.port == expectedPort,
              let body = message.body as? [String: Any],
              let action = body["action"] as? String else {
            replyHandler(nil, "不受支持的操作"); return
        }
        if action == "appearance" {
            guard let preference = body["preference"] as? String,
                  ["system", "light", "dark"].contains(preference),
                  let apply = appearanceChanged else {
                replyHandler(nil, "主题不正确"); return
            }
            replyHandler(["mode": apply(preference)], nil); return
        }
        if action == "drag-regions" {
            guard let size = body["viewport"] as? [String: Double],
                  let width = size["width"], let height = size["height"],
                  width.isFinite, height.isFinite, width > 0, height > 0, width < 100_000, height < 100_000,
                  let regions = readRects(body["regions"]),
                  let exclusions = readRects(body["exclusions"]) else {
                replyHandler(nil, "拖动区域不正确"); return
            }
            dragSurface?.viewport = NSSize(width: width, height: height)
            dragSurface?.regions = regions
            dragSurface?.exclusions = exclusions
            replyHandler(true, nil); return
        }
        if action == "pick-directory" {
            guard let pick = pickDirectory else {
                replyHandler(nil, "当前环境不支持文件夹选择"); return
            }
            pick { path in
                replyHandler(["path": path ?? ""], nil)
            }
            return
        }
        guard action == "copy", let text = body["text"] as? String, text.utf8.count < 1_000_000 else {
            replyHandler(nil, "不受支持的操作"); return
        }
        NSPasteboard.general.clearContents()
        guard NSPasteboard.general.setString(text, forType: .string) else {
            replyHandler(nil, "无法写入剪贴板"); return
        }
        replyHandler(true, nil)
    }

    private func readRects(_ value: Any?) -> [NSRect]? {
        guard let values = value as? [[String: Double]], values.count <= 64 else { return nil }
        var rects: [NSRect] = []
        for v in values {
            guard let x = v["x"], let y = v["y"], let width = v["width"], let height = v["height"],
                  [x, y, width, height].allSatisfy({ $0.isFinite && abs($0) < 100_000 }),
                  width > 0, height > 0 else { return nil }
            rects.append(NSRect(x: x, y: y, width: width, height: height))
        }
        return rects
    }
}

public final class DesktopShellAppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, NSWindowDelegate {
    private let config: DesktopShellConfig
    private var window: NSWindow!
    private var webView: WKWebView!
    private var service: Process?
    private var statusItem: NSStatusItem!
    private var stdoutPipe = Pipe()
    private var stderrPipe = Pipe()
    private var handshake = Data()
    private var didLoad = false
    private var isQuitting = false
    private let bridge = DesktopNativeBridge()

    public init(config: DesktopShellConfig) {
        self.config = config
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        bridge.expectedPort = config.expectedPort
        applyAppearance(savedAppearance(), persist: false)
        configureMenu()
        window = NSWindow(
            contentRect: NSRect(origin: .zero, size: config.initialWindowSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = config.appDisplayName
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.minSize = config.minWindowSize
        window.isReleasedWhenClosed = false
        window.delegate = self

        let webConfig = WKWebViewConfiguration()
        webConfig.preferences.tabFocusesLinks = true
        installAppearanceScript(savedAppearance(), controller: webConfig.userContentController)
        bridge.appearanceChanged = { [weak self] preference in self?.applyAppearance(preference) ?? "light" }
        bridge.pickDirectory = { [weak self] completion in
            DispatchQueue.main.async {
                let panel = NSOpenPanel()
                panel.canChooseDirectories = true
                panel.canChooseFiles = false
                panel.canCreateDirectories = true
                panel.allowsMultipleSelection = false
                panel.prompt = "选择目录"
                panel.message = "选择用于存放本地 GGUF 模型的文件夹"
                if let win = self?.window {
                    panel.beginSheetModal(for: win) { response in
                        completion(response == .OK ? panel.url?.path : nil)
                    }
                } else {
                    let response = panel.runModal()
                    completion(response == .OK ? panel.url?.path : nil)
                }
            }
        }
        webConfig.userContentController.addScriptMessageHandler(bridge, contentWorld: .page, name: "native")
        webView = WKWebView(frame: .zero, configuration: webConfig)
        webView.navigationDelegate = self
        applyAppearance(savedAppearance(), persist: false)
        webView.allowsBackForwardNavigationGestures = false

        let content = NSView(frame: NSRect(origin: .zero, size: window.frame.size))
        window.contentView = content
        webView.frame = content.bounds
        webView.autoresizingMask = [.width, .height]
        content.addSubview(webView)

        let dragSurface = WindowDragSurface(frame: content.bounds)
        dragSurface.autoresizingMask = [.width, .height]
        dragSurface.setAccessibilityHidden(true)
        content.addSubview(dragSurface)
        bridge.dragSurface = dragSurface

        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        statusItem.button?.image = NSImage(systemSymbolName: config.statusSymbolName, accessibilityDescription: config.appDisplayName)
        let menu = NSMenu()
        menu.addItem(withTitle: "打开 \(config.appDisplayName)", action: #selector(showWindow), keyEquivalent: "")
        menu.addItem(NSMenuItem.separator())
        menu.addItem(withTitle: "退出 \(config.appDisplayName)", action: #selector(quit), keyEquivalent: "q")
        for item in menu.items { item.target = self }
        statusItem.menu = menu

        launchService()
    }

    private func savedAppearance() -> String {
        let primary = UserDefaults.standard.string(forKey: config.themeDefaultsKey)
        let legacy = config.legacyThemeDefaultsKey.flatMap { UserDefaults.standard.string(forKey: $0) }
        let value = primary ?? legacy ?? "system"
        return ["system", "light", "dark"].contains(value) ? value : "system"
    }

    private func installAppearanceScript(_ preference: String, controller: WKUserContentController) {
        let marker = "/*desktop-shell-theme*/"
        let others = controller.userScripts.filter { !$0.source.hasPrefix(marker) }
        controller.removeAllUserScripts()
        for script in others { controller.addUserScript(script) }
        var js = "\(marker)window.DesktopNativeTheme = \"\(preference)\";"
        if let legacyGlobal = config.legacyThemeJSGlobal {
            js += "window.\(legacyGlobal) = \"\(preference)\";"
        }
        controller.addUserScript(WKUserScript(source: js, injectionTime: .atDocumentStart, forMainFrameOnly: true))
    }

    @discardableResult
    private func applyAppearance(_ preference: String, persist: Bool = true) -> String {
        if persist { UserDefaults.standard.set(preference, forKey: config.themeDefaultsKey) }
        switch preference {
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        default: NSApp.appearance = nil
        }
        let dark = NSApp.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        let color = dark ? config.darkSurfaceColor : config.lightSurfaceColor
        window?.backgroundColor = color
        webView?.underPageBackgroundColor = color
        if let controller = webView?.configuration.userContentController {
            installAppearanceScript(preference, controller: controller)
        }
        return dark ? "dark" : "light"
    }

    private func configureMenu() {
        let main = NSMenu()
        let application = NSMenuItem()
        main.addItem(application)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "关于 \(config.appDisplayName)", action: #selector(about), keyEquivalent: "")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "打开工作台", action: #selector(showWindow), keyEquivalent: "0")
        appMenu.addItem(withTitle: "隐藏 \(config.appDisplayName)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "退出 \(config.appDisplayName)", action: #selector(quit), keyEquivalent: "q")
        for item in appMenu.items where item.action != #selector(NSApplication.hide(_:)) { item.target = self }
        application.submenu = appMenu

        let editItem = NSMenuItem()
        editItem.title = "编辑"
        main.addItem(editItem)
        let editMenu = NSMenu(title: "编辑")
        for (title, action, key) in [
            ("撤销", Selector(("undo:")), "z"),
            ("剪切", #selector(NSText.cut(_:)), "x"),
            ("复制", #selector(NSText.copy(_:)), "c"),
            ("粘贴", #selector(NSText.paste(_:)), "v"),
            ("全选", #selector(NSText.selectAll(_:)), "a"),
        ] {
            editMenu.addItem(withTitle: title, action: action, keyEquivalent: key)
        }
        editItem.submenu = editMenu
        NSApp.mainMenu = main
    }

    private func launchService() {
        let process = Process()
        process.executableURL = Bundle.main.bundleURL.appendingPathComponent(config.serviceExecutableRelativePath)
        process.arguments = config.serviceArguments
        var env = ProcessInfo.processInfo.environment
        for (k, v) in config.serviceEnvironment { env[k] = v }
        process.environment = env
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard !chunk.isEmpty else { handle.readabilityHandler = nil; return }
            DispatchQueue.main.async { self?.receive(chunk) }
        }
        process.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                guard let self = self, !self.isQuitting else { return }
                let data = self.stderrPipe.fileHandleForReading.readDataToEndOfFile()
                let detail = String(data: data, encoding: .utf8) ?? "本机服务意外退出。"
                self.showError(detail)
            }
        }
        service = process
        do { try process.run() } catch { showError("无法启动本机服务：\(error.localizedDescription)") }
    }

    private func receive(_ chunk: Data) {
        guard !didLoad else { return }
        handshake.append(chunk)
        guard handshake.count < 16384 else { showError("服务启动信息不正确"); return }
        guard let newline = handshake.firstIndex(of: 10) else { return }
        guard let object = try? JSONSerialization.jsonObject(with: handshake[..<newline]) as? [String: Any],
              let raw = object["url"] as? String,
              let url = URL(string: raw),
              url.host == "127.0.0.1",
              url.port == config.expectedPort else {
            showError("无法读取服务启动信息"); return
        }
        didLoad = true
        handshake.removeAll()
        webView.load(URLRequest(url: url))
    }

    private func showError(_ text: String) {
        guard !isQuitting else { return }
        let alert = NSAlert()
        alert.messageText = "\(config.appDisplayName) 启动失败"
        alert.informativeText = text
        alert.addButton(withTitle: "退出")
        alert.runModal()
        quit()
    }

    @objc private func showWindow() { window?.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true) }
    @objc private func about() {
        NSApp.orderFrontStandardAboutPanel(options: [
            .applicationName: config.appDisplayName,
            .applicationVersion: config.version,
            .credits: NSAttributedString(string: config.aboutCredits),
        ])
    }
    @objc private func quit() { NSApp.terminate(nil) }
    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool { showWindow(); return true }
    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
    public func applicationWillTerminate(_ notification: Notification) {
        isQuitting = true
        stdoutPipe.fileHandleForReading.readabilityHandler = nil
        if service?.isRunning == true { service?.terminate() }
    }
    public func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url,
              url.scheme == "http",
              url.host == "127.0.0.1",
              url.port == config.expectedPort else {
            decisionHandler(.cancel); return
        }
        decisionHandler(.allow)
    }
}

public func runDesktopShell(_ config: DesktopShellConfig) -> Never {
    let app = NSApplication.shared
    let delegate = DesktopShellAppDelegate(config: config)
    app.delegate = delegate
    app.run()
    exit(0)
}
