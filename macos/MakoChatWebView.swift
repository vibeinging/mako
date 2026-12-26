import AppKit
import SwiftUI
import UniformTypeIdentifiers
import WebKit

/// Persistent chromeless WKWebView host for the Chat workspace (`/?embed=chat`).
/// Kept alive on MakoStore so switching SwiftUI sidebar tabs never reloads or interrupts streaming.
@MainActor
final class MakoChatWebController: NSObject, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandlerWithReply {
    weak var store: MakoStore?
    let containerView = NSView(frame: NSRect(x: 0, y: 0, width: 800, height: 600))
    private(set) var webView: WKWebView?
    private var expectedPort: Int = 17321
    private var isLoaded = false
    private var didStartLoad = false
    private var pendingAlias: String?
    private var pendingTheme: String?

    init(store: MakoStore) {
        self.store = store
        super.init()
    }

    func loadIfNeeded(baseURL: String, port: Int, token: String) {
        guard !didStartLoad else { return }
        didStartLoad = true
        expectedPort = port

        let webConfig = WKWebViewConfiguration()
        webConfig.preferences.tabFocusesLinks = true
        let pref = store?.themePreference ?? "system"
        let bootJS = "window.DesktopNativeTheme = \"\(pref)\"; window.MakoNativeTheme = \"\(pref)\";"
        webConfig.userContentController.addUserScript(
            WKUserScript(source: bootJS, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        )
        webConfig.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "native")

        let wv = WKWebView(frame: containerView.bounds, configuration: webConfig)
        wv.autoresizingMask = [.width, .height]
        wv.navigationDelegate = self
        wv.uiDelegate = self
        wv.allowsBackForwardNavigationGestures = false
        containerView.addSubview(wv)
        self.webView = wv

        if let url = URL(string: "\(baseURL)/?embed=chat#session=\(token)") {
            wv.load(URLRequest(url: url))
        }
    }

    func syncTheme(_ pref: String) {
        pendingTheme = pref
        guard isLoaded, let webView else { return }
        let safe = ["system", "light", "dark"].contains(pref) ? pref : "system"
        webView.evaluateJavaScript("window.MakoEmbed?.setTheme?.('\(safe)')", completionHandler: nil)
    }

    func notifyStateChanged() {
        guard isLoaded, let webView else { return }
        webView.evaluateJavaScript("window.MakoEmbed?.refresh?.()", completionHandler: nil)
    }

    func startChat(alias: String?) {
        if !isLoaded {
            pendingAlias = alias
            return
        }
        guard let webView else { return }
        if let alias, !alias.isEmpty,
           let encoded = try? JSONSerialization.data(withJSONObject: [alias]),
           let jsonArr = String(data: encoded, encoding: .utf8) {
            webView.evaluateJavaScript("window.MakoEmbed?.startWithModel?.(\(jsonArr)[0])", completionHandler: nil)
        } else {
            webView.evaluateJavaScript("window.MakoEmbed?.startWithModel?.('')", completionHandler: nil)
        }
    }

    // MARK: - WKNavigationDelegate

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        isLoaded = true
        if let theme = pendingTheme {
            syncTheme(theme)
        }
        if let alias = pendingAlias {
            pendingAlias = nil
            startChat(alias: alias)
        }
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url,
              url.scheme == "http",
              url.host == "127.0.0.1",
              url.port == expectedPort else {
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    // MARK: - WKUIDelegate (Native Image Picker for <input type="file"> in Chat)

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.allowedContentTypes = [.image]
        panel.prompt = "添加图片"
        if let win = webView.window ?? NSApp.keyWindow {
            panel.beginSheetModal(for: win) { response in
                completionHandler(response == .OK ? panel.urls : nil)
            }
        } else {
            let response = panel.runModal()
            completionHandler(response == .OK ? panel.urls : nil)
        }
    }

    // MARK: - WKScriptMessageHandlerWithReply

    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage,
        replyHandler: @escaping (Any?, String?) -> Void
    ) {
        guard message.frameInfo.isMainFrame,
              message.frameInfo.securityOrigin.host == "127.0.0.1",
              message.frameInfo.securityOrigin.port == expectedPort,
              let body = message.body as? [String: Any],
              let action = body["action"] as? String else {
            replyHandler(nil, "不受支持的操作")
            return
        }

        switch action {
        case "appearance":
            let dark = NSApp.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            replyHandler(["mode": dark ? "dark" : "light"], nil)
        case "drag-regions":
            replyHandler(true, nil)
        case "copy":
            guard let text = body["text"] as? String, text.utf8.count < 1_000_000 else {
                replyHandler(nil, "内容过大")
                return
            }
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            replyHandler(true, nil)
        case "navigate":
            if let v = body["view"] as? String, let sec = SidebarSection(rawValue: v) {
                store?.section = sec
            }
            replyHandler(true, nil)
        case "open-sheet":
            let kind = (body["kind"] as? String) ?? ""
            if kind == "account" {
                store?.activeSheet = .addAccount
            } else if kind == "route" {
                store?.activeSheet = .addRoute(accountID: body["account_id"] as? String)
            }
            replyHandler(true, nil)
        default:
            replyHandler(nil, "不受支持的操作")
        }
    }
}

struct EmbeddedChatView: NSViewRepresentable {
    let controller: MakoChatWebController

    func makeNSView(context: Context) -> NSView {
        controller.containerView
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        // Persistent NSView managed by MakoChatWebController; no recreation needed.
    }
}
