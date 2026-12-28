import AppKit
import ImageIO
import SwiftUI
import UniformTypeIdentifiers
import WebKit

enum ChatImageAttachment {
    static let maxBytes = 20 << 20
    static let maxCount = 4
    static let maxLongEdge = 2048
    static let passthroughMaxBytes = 2_500_000
    static let losslessPNGMaxBytes = 4 << 20

    static func fromFile(_ url: URL) -> String? {
        guard url.isFileURL,
              let info = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .contentTypeKey]),
              info.contentType?.conforms(to: .image) == true ||
                  UTType(filenameExtension: url.pathExtension)?.conforms(to: .image) == true,
              info.isRegularFile == true, let size = info.fileSize, size > 0, size <= maxBytes,
              let file = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? file.close() }
        guard let bytes = try? file.read(upToCount: maxBytes + 1) else { return nil }
        return dataURL(bytes)
    }

    static func dataURL(_ bytes: Data) -> String? {
        let noCache: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
            kCGImageSourceShouldCacheImmediately: false
        ]
        guard !bytes.isEmpty, bytes.count <= maxBytes,
              let source = CGImageSourceCreateWithData(bytes as CFData, noCache as CFDictionary),
              let identifier = CGImageSourceGetType(source),
              let type = UTType(identifier as String), type.conforms(to: .image),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, noCache as CFDictionary) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int,
              (1...16384).contains(width), (1...16384).contains(height) else { return nil }
        let mime = type.preferredMIMEType ?? ""
        let webSafe = ["image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"].contains(mime)
        let orientation = (properties[kCGImagePropertyOrientation] as? Int) ?? 1
        let hasAlpha = (properties[kCGImagePropertyHasAlpha] as? Bool) ?? false
        if webSafe && max(width, height) <= maxLongEdge && bytes.count <= passthroughMaxBytes && orientation == 1 {
            return "data:\(mime);base64," + bytes.base64EncodedString()
        }
        // Apply EXIF orientation and cap long edge at 2048 px (matching ViT 1280-token budget).
        let options: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: min(maxLongEdge, max(width, height))
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        let bitmap = NSBitmapImageRep(cgImage: image)
        let preferLossless = ["image/png", "image/webp", "image/gif"].contains(mime) || hasAlpha
        if preferLossless,
           let png = bitmap.representation(using: .png, properties: [:]),
           png.count <= losslessPNGMaxBytes {
            return "data:image/png;base64," + png.base64EncodedString()
        }
        if let jpeg = bitmap.representation(using: .jpeg, properties: [.compressionFactor: 0.90]),
           jpeg.count <= maxBytes {
            return "data:image/jpeg;base64," + jpeg.base64EncodedString()
        }
        guard let png = bitmap.representation(using: .png, properties: [:]),
              png.count <= maxBytes else { return nil }
        return "data:image/png;base64," + png.base64EncodedString()
    }
}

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
    private var pendingImages: [String] = []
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

    func attachImageDataURLs(_ urls: [String]) {
        guard !urls.isEmpty else { return }
        guard isLoaded, let webView else {
            pendingImages.append(contentsOf: urls.prefix(ChatImageAttachment.maxCount - pendingImages.count))
            return
        }
        webView.callAsyncJavaScript("window.MakoEmbed?.addImages?.(images)",
                                    arguments: ["images": urls], in: nil, in: .page, completionHandler: nil)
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
        attachImageDataURLs(pendingImages)
        pendingImages.removeAll()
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
        case "read-pasteboard-images":
            guard store?.section == .chat else {
                replyHandler(["images": [String]()], nil)
                return
            }
            let board = NSPasteboard.general
            let files = board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
            let onlyFiles = body["only_file_urls"] as? Bool ?? false
            let changeCount = board.changeCount
            Task {
                let images = await Task.detached(priority: .userInitiated) {
                    var urls: [String] = []
                    for file in files {
                        if let url = ChatImageAttachment.fromFile(file) { urls.append(url) }
                        if urls.count == ChatImageAttachment.maxCount { break }
                    }
                    return urls
                }.value
                guard images.isEmpty, !onlyFiles, board.changeCount == changeCount,
                      board.availableType(from: [.string]) == nil,
                      let bytes = board.data(forType: .png) ?? board.data(forType: .tiff) else {
                    replyHandler(["images": images], nil)
                    return
                }
                let screenshot = await Task.detached(priority: .userInitiated) {
                    ChatImageAttachment.dataURL(bytes)
                }.value
                replyHandler(["images": [screenshot].compactMap { $0 }], nil)
            }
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
