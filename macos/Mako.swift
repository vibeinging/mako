import AppKit
import WebKit

// Refuse service arguments if a packaging error ever launches the UI as the backend.
if CommandLine.arguments.contains("--parent") {
    fputs("The native window cannot run as the model service.\n", stderr)
    exit(2)
}

// Receives real mouse-down events, so AppKit handles movement across displays.
final class WindowDragSurface: NSView {
    var regions: [NSRect] = []
    var exclusions: [NSRect] = []
    var viewport = NSSize.zero
    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func hitTest(_ point: NSPoint) -> NSView? {
        let local = convert(point, from: superview)
        guard bounds.contains(local), let window = window else { return nil }
        // Leave the standard macOS window controls to their native views.
        for kind in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            if let button = window.standardWindowButton(kind), !button.isHidden,
               button.bounds.insetBy(dx: -3, dy: -3).contains(button.convert(local, from: self)) { return nil }
        }
        let pagePoint = NSPoint(x: local.x * viewport.width / max(bounds.width, 1), y: local.y * viewport.height / max(bounds.height, 1))
        if exclusions.contains(where: { $0.contains(pagePoint) }) { return nil }
        let titlebarHeight = max(0, bounds.height - window.contentLayoutRect.maxY)
        return local.y < titlebarHeight || regions.contains(where: { $0.contains(pagePoint) }) ? self : nil
    }

    override func mouseDown(with event: NSEvent) { window?.performDrag(with: event) }
}

final class NativeBridge: NSObject, WKScriptMessageHandlerWithReply {
    weak var dragSurface: WindowDragSurface?
    var expectedPort: Int = 17321
    var appearanceChanged: ((String) -> String)?
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage, replyHandler: @escaping (Any?, String?) -> Void) {
        guard message.frameInfo.isMainFrame, message.frameInfo.securityOrigin.host == "127.0.0.1", message.frameInfo.securityOrigin.port == expectedPort,
              let body = message.body as? [String: Any], let action = body["action"] as? String else {
            replyHandler(nil, "不受支持的操作"); return
        }
        if action == "appearance" {
            guard let preference = body["preference"] as? String, ["system", "light", "dark"].contains(preference),
                  let apply = appearanceChanged else { replyHandler(nil, "主题不正确"); return }
            replyHandler(["mode": apply(preference)], nil); return
        }
        if action == "drag-regions" {
            guard let size = body["viewport"] as? [String: Double], let width = size["width"], let height = size["height"],
                  width.isFinite, height.isFinite, width > 0, height > 0, width < 100_000, height < 100_000,
                  let regions = readRects(body["regions"]), let exclusions = readRects(body["exclusions"]) else {
                replyHandler(nil, "拖动区域不正确"); return
            }
            dragSurface?.viewport = NSSize(width: width, height: height)
            dragSurface?.regions = regions
            dragSurface?.exclusions = exclusions
            replyHandler(true, nil); return
        }
        guard action == "copy", let text = body["text"] as? String, text.utf8.count < 1_000_000 else {
            replyHandler(nil, "不受支持的操作"); return
        }
        NSPasteboard.general.clearContents()
        guard NSPasteboard.general.setString(text, forType: .string) else { replyHandler(nil, "无法写入剪贴板"); return }
        replyHandler(true, nil)
    }

    private func readRects(_ value: Any?) -> [NSRect]? {
        guard let values = value as? [[String: Double]], values.count <= 64 else { return nil }
        var rects: [NSRect] = []
        for v in values {
            guard let x = v["x"], let y = v["y"], let width = v["width"], let height = v["height"],
                  [x, y, width, height].allSatisfy({ $0.isFinite && abs($0) < 100_000 }), width > 0, height > 0 else { return nil }
            rects.append(NSRect(x: x, y: y, width: width, height: height))
        }
        return rects
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, NSWindowDelegate {
    var window: NSWindow!
    var webView: WKWebView!
    var service: Process?
    var statusItem: NSStatusItem!
    var stdoutPipe = Pipe()
    var stderrPipe = Pipe()
    var handshake = Data()
    var didLoad = false
    var isQuitting = false
    let bridge = NativeBridge()
    let servicePort: Int = (Bundle.main.object(forInfoDictionaryKey: "MakoPort") as? Int) ?? (Bundle.main.object(forInfoDictionaryKey: "ModelDockPort") as? Int) ?? 17321
    let nativePort: Int = (Bundle.main.object(forInfoDictionaryKey: "MakoNativePort") as? Int) ?? (Bundle.main.object(forInfoDictionaryKey: "ModelDockNativePort") as? Int) ?? 17322
    let dataSubdir: String = (Bundle.main.object(forInfoDictionaryKey: "MakoDataSubdir") as? String) ?? (Bundle.main.object(forInfoDictionaryKey: "ModelDockDataSubdir") as? String) ?? "Mako"
    let appDisplayName: String = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String) ?? "Mako"

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        bridge.expectedPort = servicePort
        applyAppearance(savedAppearance(), persist: false)
        configureMenu()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 850), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
        window.title = appDisplayName
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.minSize = NSSize(width: 900, height: 650)
        window.isReleasedWhenClosed = false
        window.delegate = self
        let config = WKWebViewConfiguration()
        config.preferences.tabFocusesLinks = true
        installAppearanceScript(savedAppearance(), controller: config.userContentController)
        bridge.appearanceChanged = { [weak self] preference in self?.applyAppearance(preference) ?? "light" }
        config.userContentController.addScriptMessageHandler(bridge, contentWorld: .page, name: "native")
        webView = WKWebView(frame: .zero, configuration: config)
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
        statusItem.button?.image = NSImage(systemSymbolName: "shippingbox", accessibilityDescription: appDisplayName)
        let menu = NSMenu()
        menu.addItem(withTitle: "打开 \(appDisplayName)", action: #selector(showWindow), keyEquivalent: "")
        menu.addItem(NSMenuItem.separator())
        menu.addItem(withTitle: "退出 \(appDisplayName)", action: #selector(quit), keyEquivalent: "q")
        for item in menu.items { item.target = self }
        statusItem.menu = menu
        launchService()
    }

    func savedAppearance() -> String {
        let value = UserDefaults.standard.string(forKey: "MakoTheme") ?? UserDefaults.standard.string(forKey: "ModelDockTheme") ?? "system"
        return ["system", "light", "dark"].contains(value) ? value : "system"
    }

    func installAppearanceScript(_ preference: String, controller: WKUserContentController) {
        let prefix = "window.MakoNativeTheme = "
        let others = controller.userScripts.filter { !$0.source.hasPrefix(prefix) }
        controller.removeAllUserScripts()
        for script in others { controller.addUserScript(script) }
        controller.addUserScript(WKUserScript(source: prefix + "\"" + preference + "\";", injectionTime: .atDocumentStart, forMainFrameOnly: true))
    }

    @discardableResult func applyAppearance(_ preference: String, persist: Bool = true) -> String {
        if persist { UserDefaults.standard.set(preference, forKey: "MakoTheme") }
        switch preference {
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        default: NSApp.appearance = nil
        }
        let dark = NSApp.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        // Match the shared panel surface, including the titlebar and startup page.
        let color = dark ? NSColor(srgbRed: 24/255, green: 34/255, blue: 44/255, alpha: 1) : NSColor.white
        window?.backgroundColor = color
        webView?.underPageBackgroundColor = color
        if let controller = webView?.configuration.userContentController { installAppearanceScript(preference, controller: controller) }
        return dark ? "dark" : "light"
    }

    func configureMenu() {
        let main = NSMenu()
        let application = NSMenuItem()
        main.addItem(application)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "关于 \(appDisplayName)", action: #selector(about), keyEquivalent: "")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "打开工作台", action: #selector(showWindow), keyEquivalent: "0")
        appMenu.addItem(withTitle: "隐藏 \(appDisplayName)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "退出 \(appDisplayName)", action: #selector(quit), keyEquivalent: "q")
        for item in appMenu.items where item.action != #selector(NSApplication.hide(_:)) { item.target = self }
        application.submenu = appMenu
        let editItem = NSMenuItem()
        editItem.title = "编辑"
        main.addItem(editItem)
        let editMenu = NSMenu(title: "编辑")
        for (title, action, key) in [("撤销", Selector(("undo:")), "z"), ("剪切", #selector(NSText.cut(_:)), "x"), ("复制", #selector(NSText.copy(_:)), "c"), ("粘贴", #selector(NSText.paste(_:)), "v"), ("全选", #selector(NSText.selectAll(_:)), "a")] { editMenu.addItem(withTitle: title, action: action, keyEquivalent: key) }
        editItem.submenu = editMenu
        NSApp.mainMenu = main
    }

    func launchService() {
        let process = Process()
        process.executableURL = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/mako-service")
        process.arguments = ["serve", "--parent", String(ProcessInfo.processInfo.processIdentifier), "--port", String(servicePort), "--native-port", String(nativePort)]
        var env = ProcessInfo.processInfo.environment
        env["MAKO_APP_NAME"] = appDisplayName
        env["MAKO_PORT"] = String(servicePort)
        env["MAKO_NATIVE_PORT"] = String(nativePort)
        if dataSubdir != "Mako", let supportDir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            env["MAKO_DATA_DIR"] = supportDir.appendingPathComponent(dataSubdir).path
        }
        process.environment = env
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard !chunk.isEmpty else { handle.readabilityHandler = nil; return }
            DispatchQueue.main.async { self?.receive(chunk) }
        }
        process.terminationHandler = { [weak self] p in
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

    func receive(_ chunk: Data) {
        guard !didLoad else { return }
        handshake.append(chunk)
        guard handshake.count < 16384 else { showError("服务启动信息不正确"); return }
        guard let newline = handshake.firstIndex(of: 10) else { return }
        guard let object = try? JSONSerialization.jsonObject(with: handshake[..<newline]) as? [String: Any], let raw = object["url"] as? String, let url = URL(string: raw), url.host == "127.0.0.1", url.port == servicePort else { showError("无法读取服务启动信息"); return }
        didLoad = true
        handshake.removeAll()
        webView.load(URLRequest(url: url))
    }

    func showError(_ text: String) {
        guard !isQuitting else { return }
        let alert = NSAlert()
        alert.messageText = "\(appDisplayName) 启动失败"
        alert.informativeText = text
        alert.addButton(withTitle: "退出")
        alert.runModal()
        quit()
    }
    @objc func showWindow() { window?.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true) }
    @objc func about() { NSApp.orderFrontStandardAboutPanel(options: [.applicationName: appDisplayName, .applicationVersion: "0.4.0", .credits: NSAttributedString(string: "原生 macOS 本地模型网关与 Metal 4 推理引擎。\n凭证只保存在本机。")]) }
    @objc func quit() { NSApp.terminate(nil) }
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool { showWindow(); return true }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
    func applicationWillTerminate(_ notification: Notification) { isQuitting = true; stdoutPipe.fileHandleForReading.readabilityHandler = nil; if service?.isRunning == true { service?.terminate() } }
    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = navigationAction.request.url, url.scheme == "http", url.host == "127.0.0.1", url.port == servicePort else { decisionHandler(.cancel); return }
        decisionHandler(.allow)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
