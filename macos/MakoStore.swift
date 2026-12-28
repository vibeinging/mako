import AppKit
import Foundation
import ServiceManagement
import SwiftUI
import UserNotifications

enum MakoAPIError: LocalizedError {
    case notConnected
    case message(String)

    var errorDescription: String? {
        switch self {
        case .notConnected: return "本机服务尚未连接"
        case .message(let text): return text
        }
    }
}

@MainActor
final class MakoStore: ObservableObject {
    @Published var isConnected = false
    @Published var startupError: String?
    @Published var section: SidebarSection = .overview
    @Published var activeSheet: ActiveSheet?
    @Published var appState: AppStateResponse?
    @Published var dashboard: DashboardResponse?
    @Published var dashDays: Int = 7
    @Published var dashAccountID: String = ""
    @Published var dashAlias: String = ""
    @Published var dashCurrency: String = "CNY"
    @Published var nativeStatus: NativeStatusResponse?
    @Published var nativeModels: [NativeModelItem] = []
    @Published var slimProfiles: [String: NativeSlimItem] = [:]
    @Published var nativeBusyAction: String?
    @Published var hubState: HubStateResponse?
    @Published var hubSearchResults: [HubSearchResult] = []
    @Published var hubSearchLoading = false
    @Published var hubSearchError: String?
    @Published var hubLastSearchQuery: String = ""
    @Published var hubLastSearchMirror: String = ""
    @Published var hubRepoFilesCache: [String: HubFilesResponse] = [:]
    @Published var hubRepoFilesLoading: Set<String> = []
    @Published var hubRepoFilesError: [String: String] = [:]
    @Published var updateState: UpdateStateResponse?
    @Published var themePreference: String = "system"
    @Published var launchAtLogin: Bool = false
    @Published var launchAtLoginStatusText: String = ""
    @Published var keepInMenuBar: Bool = true
    @Published var hideDockInBackground: Bool = false
    @Published var toastMessage: String?
    @Published var isRefreshing = false
    var onResidencyPrefsChanged: (() -> Void)?
    private var notificationAuthRequested = false

    let servicePort: Int
    let nativePort: Int
    let dataSubdir: String
    let appDisplayName: String

    private(set) var baseURL: String = ""
    private(set) var sessionToken: String = ""
    private var serviceProcess: Process?
    private var stdoutPipe = Pipe()
    private var stderrPipe = Pipe()
    private var handshake = Data()
    private var isQuitting = false
    private var pollTask: Task<Void, Never>?
    private var toastTask: Task<Void, Never>?
    private var prevHubJobStates: [String: String] = [:]

    lazy var chatController = MakoChatWebController(store: self)

    private let urlSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.urlCache = nil
        cfg.connectionProxyDictionary = [:]
        return URLSession(configuration: cfg)
    }()

    init(
        servicePort: Int = 17321,
        nativePort: Int = 17322,
        dataSubdir: String = "Mako",
        appDisplayName: String = "Mako"
    ) {
        self.servicePort = servicePort
        self.nativePort = nativePort
        self.dataSubdir = dataSubdir
        self.appDisplayName = appDisplayName
        let saved = UserDefaults.standard.string(forKey: "MakoTheme")
            ?? UserDefaults.standard.string(forKey: "ModelDockTheme")
            ?? "system"
        self.themePreference = ["system", "light", "dark"].contains(saved) ? saved : "system"
        let defaults = UserDefaults.standard
        if defaults.object(forKey: "MakoKeepInMenuBar") != nil {
            self.keepInMenuBar = defaults.bool(forKey: "MakoKeepInMenuBar")
        } else {
            self.keepInMenuBar = true
        }
        self.hideDockInBackground = defaults.bool(forKey: "MakoHideDockInBackground")
        refreshLaunchAtLoginStatus()
    }

    // MARK: - Launch at Login & Background Residency

    func refreshLaunchAtLoginStatus() {
        guard Bundle.main.bundleURL.pathExtension == "app" else {
            launchAtLogin = false
            launchAtLoginStatusText = "仅打包后的 Mako.app 支持开机自启"
            return
        }
        switch SMAppService.mainApp.status {
        case .enabled:
            launchAtLogin = true
            launchAtLoginStatusText = "已开启开机自启"
        case .requiresApproval:
            launchAtLogin = false
            launchAtLoginStatusText = "需在「系统设置 › 通用 › 登录项」中允许 Mako"
        case .notRegistered:
            launchAtLogin = false
            launchAtLoginStatusText = ""
        case .notFound:
            launchAtLogin = false
            launchAtLoginStatusText = "请将 Mako.app 移至「应用程序」后开启"
        @unknown default:
            launchAtLogin = false
            launchAtLoginStatusText = "开机自启状态暂不可用"
        }
    }

    func setLaunchAtLogin(_ enabled: Bool) {
        guard Bundle.main.bundleURL.pathExtension == "app" else {
            launchAtLogin = false
            launchAtLoginStatusText = "仅打包后的 Mako.app 支持开机自启"
            showToast(launchAtLoginStatusText)
            onResidencyPrefsChanged?()
            return
        }
        do {
            if enabled {
                try SMAppService.mainApp.register()
            } else {
                try SMAppService.mainApp.unregister()
            }
            refreshLaunchAtLoginStatus()
            if enabled && SMAppService.mainApp.status == .requiresApproval {
                showToast("请在「系统设置 › 通用 › 登录项」中允许 Mako")
            } else {
                showToast(launchAtLogin ? "已开启开机自启" : "已关闭开机自启")
            }
        } catch {
            refreshLaunchAtLoginStatus()
            let detail = error.localizedDescription
            launchAtLoginStatusText = detail.isEmpty ? "无法更改开机自启设置（请确认 Mako.app 位于「应用程序」中）" : "无法更改开机自启：\(detail)"
            showToast(launchAtLoginStatusText)
        }
        onResidencyPrefsChanged?()
    }

    func setKeepInMenuBar(_ enabled: Bool) {
        keepInMenuBar = enabled
        UserDefaults.standard.set(enabled, forKey: "MakoKeepInMenuBar")
        onResidencyPrefsChanged?()
    }

    func setHideDockInBackground(_ enabled: Bool) {
        hideDockInBackground = enabled
        UserDefaults.standard.set(enabled, forKey: "MakoHideDockInBackground")
        onResidencyPrefsChanged?()
    }

    // MARK: - Startup & Lifecycle

    func start() {
        applyTheme(themePreference, persist: false)
        if let connectURL = ProcessInfo.processInfo.environment["MAKO_CONNECT_URL"],
           !connectURL.isEmpty {
            if connect(toSessionURLString: connectURL) {
                return
            }
        }
        launchBundledService()
    }

    func shutdown() {
        isQuitting = true
        pollTask?.cancel()
        pollTask = nil
        stdoutPipe.fileHandleForReading.readabilityHandler = nil
        if serviceProcess?.isRunning == true {
            serviceProcess?.terminate()
        }
    }

    @discardableResult
    func connect(toSessionURLString raw: String) -> Bool {
        guard let url = URL(string: raw),
              url.host == "127.0.0.1",
              let port = url.port,
              let frag = url.fragment else {
            return false
        }
        var token = ""
        for part in frag.split(separator: "&") {
            let kv = part.split(separator: "=", maxSplits: 1)
            if kv.count == 2 && kv[0] == "session" {
                token = String(kv[1])
            }
        }
        guard !token.isEmpty else { return false }
        self.baseURL = "http://127.0.0.1:\(port)"
        self.sessionToken = token
        self.isConnected = true
        self.startupError = nil
        chatController.loadIfNeeded(baseURL: baseURL, port: port, token: token)
        startPolling()
        Task { await refreshAll(includeHub: true) }
        return true
    }

    private func launchBundledService() {
        let exeURL = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/mako-service")
        guard FileManager.default.isExecutableFile(atPath: exeURL.path) else {
            startupError = "未找到本机服务程序：\(exeURL.path)"
            return
        }
        let process = Process()
        process.executableURL = exeURL
        process.arguments = [
            "serve",
            "--parent", String(ProcessInfo.processInfo.processIdentifier),
            "--port", String(servicePort),
            "--native-port", String(nativePort),
            "--app-bundle", Bundle.main.bundlePath,
        ]
        var env = ProcessInfo.processInfo.environment
        env["MAKO_APP_NAME"] = appDisplayName
        env["MAKO_PORT"] = String(servicePort)
        env["MAKO_NATIVE_PORT"] = String(nativePort)
        if dataSubdir != "Mako",
           let supportDir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            env["MAKO_DATA_DIR"] = supportDir.appendingPathComponent(dataSubdir).path
        }
        process.environment = env
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard !chunk.isEmpty else { handle.readabilityHandler = nil; return }
            Task { @MainActor [weak self] in
                self?.receiveHandshake(chunk)
            }
        }
        process.terminationHandler = { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, !self.isQuitting else { return }
                let data = self.stderrPipe.fileHandleForReading.readDataToEndOfFile()
                let detail = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
                self.isConnected = false
                self.startupError = (detail?.isEmpty == false) ? detail : "本机服务意外退出，请重新打开 Mako。"
            }
        }
        serviceProcess = process
        do {
            try process.run()
        } catch {
            startupError = "无法启动本机服务：\(error.localizedDescription)"
        }
    }

    private func receiveHandshake(_ chunk: Data) {
        guard !isConnected else { return }
        handshake.append(chunk)
        guard handshake.count < 16384 else {
            startupError = "服务启动信息异常"
            return
        }
        guard let newline = handshake.firstIndex(of: 10) else { return }
        guard let object = try? JSONSerialization.jsonObject(with: handshake[..<newline]) as? [String: Any],
              let raw = object["url"] as? String else {
            startupError = "无法解析服务启动地址"
            return
        }
        handshake.removeAll()
        if !connect(toSessionURLString: raw) {
            startupError = "服务握手地址无效"
        }
    }

    // MARK: - Theme & Toast

    func applyTheme(_ preference: String, persist: Bool = true) {
        let valid = ["system", "light", "dark"].contains(preference) ? preference : "system"
        themePreference = valid
        if persist {
            UserDefaults.standard.set(valid, forKey: "MakoTheme")
        }
        switch valid {
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        default: NSApp.appearance = nil
        }
        chatController.syncTheme(valid)
    }

    func showToast(_ text: String) {
        toastMessage = text
        toastTask?.cancel()
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 3_200_000_000)
            guard !Task.isCancelled else { return }
            self?.toastMessage = nil
        }
    }

    func copyToClipboard(_ text: String, toast: String = "已复制") {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        showToast(toast)
    }

    // MARK: - Polling & Refresh

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let hasActiveNativeLoad = self.nativeStatus?.status?.warming == true
                    || !(self.nativeStatus?.status?.loadingModel ?? "").isEmpty
                    || self.nativeStatus?.status?.busy == true
                let hasRunningDownload = (self.hubState?.jobs ?? []).contains { $0.state == "running" }
                let hasActiveUpdate = self.updateState?.state == "downloading" || self.updateState?.state == "verifying"
                let intervalNS: UInt64 = (hasActiveNativeLoad || hasRunningDownload || hasActiveUpdate) ? 1_000_000_000 : 5_000_000_000
                try? await Task.sleep(nanoseconds: intervalNS)
                guard !Task.isCancelled else { return }
                await self.refreshAll(includeHub: hasRunningDownload || self.activeSheet?.id == "modelHub")
            }
        }
    }

    func refreshAll(includeHub: Bool = false) async {
        guard isConnected else { return }
        isRefreshing = true
        defer { isRefreshing = false }

        let wantDash = (section == .overview)
        let wantHub = includeHub || (hubState == nil)
        async let stTask: AppStateResponse? = try? apiRequest("state")
        async let natTask: NativeStatusResponse? = try? apiRequest("native/status?models=0")
        async let dashTask: DashboardResponse? = wantDash ? (try? fetchDashboard()) : nil
        async let hubTask: HubStateResponse? = wantHub ? (try? apiRequest("hub/state")) : nil
        async let updTask: UpdateStateResponse? = try? apiRequest("update/state")

        if let st = await stTask {
            appState = st
        }
        if let nat = await natTask {
            nativeStatus = nat
            updateSlimProfiles(from: nat)
        }
        if let dash = await dashTask {
            dashboard = dash
        }
        if let hub = await hubTask {
            handleHubTransitions(hub)
            hubState = hub
        }
        if let upd = await updTask {
            updateState = upd
        }
    }

    private func updateSlimProfiles(from resp: NativeStatusResponse) {
        guard resp.running,
              let st = resp.status,
              let model = st.loadedModel, !model.isEmpty else { return }
        if let slim = st.slim, (slim.ready == true || (slim.observedTokens ?? 0) > 0) {
            slimProfiles[model] = slim
        } else {
            slimProfiles.removeValue(forKey: model)
        }
    }

    func fetchNativeModelsSnapshot() async -> [NativeModelItem] {
        guard let resp: NativeStatusResponse = try? await apiRequest("native/status", timeout: 15) else {
            return []
        }
        updateSlimProfiles(from: resp)
        var seen = Set<String>()
        var out: [NativeModelItem] = []
        for item in (resp.models ?? []) + (resp.allLocal ?? []) {
            if seen.insert(item.id).inserted {
                out.append(item)
            }
        }
        nativeModels = out
        return out
    }

    func refreshNativeModels() async {
        _ = await fetchNativeModelsSnapshot()
    }

    func importLocalNativeModel(_ model: NativeModelItem) async {
        guard nativeBusyAction == nil else { return }
        nativeBusyAction = "bootstrap"
        defer { nativeBusyAction = nil }
        do {
            let res: NativeBootstrapResponse = try await apiRequest(
                "native/bootstrap",
                method: "POST",
                jsonBody: ["models": [model.id]],
                timeout: 30
            )
            await refreshAll()
            _ = await fetchNativeModelsSnapshot()
            chatController.notifyStateChanged()
            let added = res.added?.count ?? 0
            showToast(added > 0 ? "已导入 \(model.name ?? model.id) 到模型库" : "该模型已在模型库中")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func postBackgroundNotification(title: String, body: String) {
        guard Bundle.main.bundleIdentifier != nil, !NSApp.isActive else { return }
        let center = UNUserNotificationCenter.current()
        if !notificationAuthRequested {
            notificationAuthRequested = true
            center.requestAuthorization(options: [.alert, .sound]) { _, _ in }
        }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = .default
        let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        center.add(req, withCompletionHandler: nil)
    }

    func fetchDashboard() async throws -> DashboardResponse {
        var comps = URLComponents()
        comps.queryItems = [
            URLQueryItem(name: "days", value: String(dashDays)),
            URLQueryItem(name: "account_id", value: dashAccountID),
            URLQueryItem(name: "alias", value: dashAlias),
        ]
        let q = comps.percentEncodedQuery ?? "days=\(dashDays)"
        return try await apiRequest("dashboard?\(q)")
    }

    func refreshDashboard() async {
        if let dash = try? await fetchDashboard() {
            dashboard = dash
        }
    }

    func refreshHub() async {
        if let hub: HubStateResponse = try? await apiRequest("hub/state") {
            handleHubTransitions(hub)
            hubState = hub
        }
    }

    private func handleHubTransitions(_ next: HubStateResponse) {
        var newlyDoneName: String?
        var newlyFailed: (String, String)?
        for job in next.jobs {
            if prevHubJobStates[job.id] == "running" {
                if job.state == "done" {
                    newlyDoneName = job.name.isEmpty ? job.filename : job.name
                } else if job.state == "error" {
                    newlyFailed = (job.name.isEmpty ? job.filename : job.name, job.error ?? "下载失败")
                }
            }
            prevHubJobStates[job.id] = job.state
        }
        if let name = newlyDoneName {
            showToast("模型 \(name) 已下载并加入模型库")
            postBackgroundNotification(title: "模型下载完成", body: "\(name) 已完成校验并自动加入 Mako 模型库。")
            Task {
                await refreshAll(includeHub: false)
                chatController.notifyStateChanged()
            }
        } else if let (name, errMsg) = newlyFailed {
            postBackgroundNotification(title: "模型下载失败", body: "\(name)：\(errMsg)")
        }
    }

    // MARK: - HTTP Core

    func apiRequest<T: Decodable>(
        _ path: String,
        method: String = "GET",
        jsonBody: [String: Any]? = nil,
        timeout: TimeInterval = 20
    ) async throws -> T {
        guard isConnected, !baseURL.isEmpty, !sessionToken.isEmpty else {
            throw MakoAPIError.notConnected
        }
        guard let url = URL(string: "\(baseURL)/api/\(path)") else {
            throw MakoAPIError.message("请求路径无效")
        }
        var req = URLRequest(url: url, timeoutInterval: timeout)
        req.httpMethod = method
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        if let jsonBody {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: jsonBody)
        }
        let (data, response) = try await urlSession.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw MakoAPIError.message("无法读取本机服务响应")
        }
        if http.statusCode < 200 || http.statusCode >= 300 {
            if let env = try? JSONDecoder().decode(APIErrorEnvelope.self, from: data),
               let msg = env.error?.message, !msg.isEmpty {
                throw MakoAPIError.message(msg)
            }
            throw MakoAPIError.message("操作失败（HTTP \(http.statusCode)）")
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    // MARK: - Derived Helpers

    var accounts: [AccountItem] { appState?.config.accounts ?? [] }
    var routes: [RouteItem] { appState?.config.routes ?? [] }
    var events: [EventItem] { appState?.events ?? [] }
    var presets: [ProviderPresetItem] { appState?.providers ?? [] }
    var prices: [PriceRuleItem] { appState?.prices ?? [] }

    func account(for id: String) -> AccountItem? {
        accounts.first { $0.id == id }
    }

    func isRouteActive(_ route: RouteItem) -> Bool {
        route.enabled && (account(for: route.accountID)?.enabled ?? false)
    }

    var activeRoutes: [RouteItem] {
        routes.filter { isRouteActive($0) }
    }

    var residentModelID: String? {
        guard nativeStatus?.running == true,
              let m = nativeStatus?.status?.loadedModel, !m.isEmpty else { return nil }
        return m
    }

    var activeDownloadJobs: [HubJobItem] {
        (hubState?.jobs ?? []).filter { $0.state == "running" || $0.state == "paused" }
    }

    // MARK: - Account & Route Actions

    func saveAccount(
        id: String?,
        presetID: String,
        provider: String,
        name: String,
        slug: String,
        baseURL: String,
        protocolName: String,
        key: String,
        enabled: Bool
    ) async throws -> AccountItem {
        var body: [String: Any] = [
            "preset_id": presetID,
            "provider": provider,
            "name": name,
            "slug": slug,
            "base_url": baseURL,
            "protocol": protocolName,
            "enabled": enabled,
        ]
        if let id, !id.isEmpty { body["id"] = id }
        if !key.isEmpty { body["key"] = key }
        let saved: AccountItem = try await apiRequest("accounts", method: "POST", jsonBody: body)
        await refreshAll()
        chatController.notifyStateChanged()
        showToast("厂商连接已保存")
        return saved
    }

    func deleteAccount(_ id: String) async throws {
        let _: GenericOKResponse = try await apiRequest("accounts/\(id)", method: "DELETE")
        await refreshAll()
        chatController.notifyStateChanged()
        showToast("厂商连接已删除")
    }

    func saveRoute(
        id: String?,
        accountID: String,
        model: String,
        name: String,
        alias: String,
        enabled: Bool
    ) async throws -> RouteItem {
        var body: [String: Any] = [
            "account_id": accountID,
            "model": model,
            "name": name,
            "alias": alias,
            "enabled": enabled,
        ]
        if let id, !id.isEmpty { body["id"] = id }
        let saved: RouteItem = try await apiRequest("routes", method: "POST", jsonBody: body)
        await refreshAll()
        chatController.notifyStateChanged()
        showToast("模型配置已保存")
        return saved
    }

    func toggleRoute(_ route: RouteItem) async {
        do {
            _ = try await saveRoute(
                id: route.id,
                accountID: route.accountID,
                model: route.model,
                name: route.name,
                alias: route.alias,
                enabled: !route.enabled
            )
            showToast(route.enabled ? "模型已停用" : "模型已启用")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func deleteRoute(_ id: String) async throws {
        let _: GenericOKResponse = try await apiRequest("routes/\(id)", method: "DELETE")
        await refreshAll()
        chatController.notifyStateChanged()
        showToast("模型配置已删除")
    }

    func probeRoute(_ alias: String) async {
        showToast("正在发送测试请求…")
        do {
            let res: ProbeResponse = try await apiRequest(
                "probe",
                method: "POST",
                jsonBody: ["alias": alias],
                timeout: 900
            )
            await refreshAll()
            if res.ok {
                showToast("测试成功 · \(res.durationMS) ms")
            } else {
                showToast("测试返回 HTTP \(res.status)，请检查配置")
            }
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func discoverModels(accountID: String) async throws -> DiscoverResponse {
        try await apiRequest("discover", method: "POST", jsonBody: ["account_id": accountID], timeout: 35)
    }

    func importModels(accountID: String, choices: [ModelChoiceItem]) async throws -> (added: Int, skipped: Int) {
        let payload: [[String: Any]] = choices.map { ["id": $0.id, "name": $0.name] }
        let resp: ImportModelsResponse = try await apiRequest(
            "import-models",
            method: "POST",
            jsonBody: ["account_id": accountID, "models": payload]
        )
        await refreshAll()
        chatController.notifyStateChanged()
        return (resp.added?.count ?? 0, resp.skipped ?? 0)
    }

    func importDroppedGGUFFiles(_ urls: [URL]) async {
        let fm = FileManager.default
        let ggufs = urls.filter { u in
            guard u.isFileURL, u.pathExtension.lowercased() == "gguf" else { return false }
            var isDir: ObjCBool = false
            return fm.fileExists(atPath: u.path, isDirectory: &isDir) && !isDir.boolValue
        }
        guard !ggufs.isEmpty else {
            showToast("请拖入本地 .gguf 模型文件")
            return
        }
        var dirs = Set<String>()
        var modelIDs: [String] = []
        for u in ggufs {
            dirs.insert(u.deletingLastPathComponent().path)
            let stem = u.deletingPathExtension().lastPathComponent
            if !stem.isEmpty {
                modelIDs.append("mako/\(stem)")
            }
        }
        do {
            for d in dirs {
                _ = try await addHubDir(d)
            }
            let res: NativeBootstrapResponse = try await apiRequest(
                "native/bootstrap",
                method: "POST",
                jsonBody: ["models": modelIDs],
                timeout: 30
            )
            await refreshAll(includeHub: true)
            chatController.notifyStateChanged()
            section = .models
            let added = res.added?.count ?? 0
            if added > 0 {
                showToast("已零拷贝导入 \(added) 个本地 GGUF 模型")
            } else {
                showToast("已注册模型目录，模型已在库中")
            }
        } catch {
            showToast("导入失败：\(error.localizedDescription)")
        }
    }

    func savePrice(
        alias: String,
        currency: String,
        input: Double,
        output: Double,
        cacheRead: Double?,
        cacheWrite: Double?
    ) async throws {
        var body: [String: Any] = [
            "alias": alias,
            "currency": currency,
            "input": input,
            "output": output,
        ]
        if let cr = cacheRead { body["cache_read"] = cr }
        if let cw = cacheWrite { body["cache_write"] = cw }
        let _: GenericOKResponse = try await apiRequest("prices", method: "POST", jsonBody: body)
        await refreshAll()
        showToast("单价已保存，将用于之后的请求")
    }

    // MARK: - Native Metal Engine Actions

    func syncLocalModels() async {
        guard nativeBusyAction == nil else { return }
        nativeBusyAction = "bootstrap"
        defer { nativeBusyAction = nil }
        do {
            let res: NativeBootstrapResponse = try await apiRequest("native/bootstrap", method: "POST", jsonBody: [:], timeout: 30)
            await refreshAll()
            chatController.notifyStateChanged()
            let added = res.added?.count ?? 0
            showToast(added > 0 ? "已同步 \(added) 个本机模型" : "本机模型已全部在库中")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func loadNativeModel(_ modelID: String) async {
        guard nativeBusyAction == nil else { return }
        nativeBusyAction = "load"
        defer { nativeBusyAction = nil }
        do {
            let _: NativeEngineStatusItem = try await apiRequest(
                "native/load",
                method: "POST",
                jsonBody: ["model": modelID],
                timeout: 900
            )
            await refreshAll()
            showToast("已预热加载 \(modelID)")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func unloadNativeModel() async {
        guard nativeBusyAction == nil else { return }
        nativeBusyAction = "unload"
        defer { nativeBusyAction = nil }
        do {
            let _: NativeEngineStatusItem = try await apiRequest("native/unload", method: "POST", jsonBody: [:], timeout: 20)
            await refreshAll()
            showToast("已释放统一内存")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func setMemoryPolicy(mode: String, budgetGiB: Double = 0, softMoePolicy: String? = nil, reloadIfLoaded: Bool = true) async {
        guard nativeBusyAction == nil else { return }
        nativeBusyAction = "autopilot"
        defer { nativeBusyAction = nil }
        let usesBudget = (mode == "budget" || mode == "soft_moe") && budgetGiB > 0
        let budgetBytes = usesBudget ? UInt64(budgetGiB * 1024 * 1024 * 1024) : 0
        var body: [String: Any] = [
            "memory_mode": mode,
            "memory_budget_bytes": budgetBytes,
            "reload_if_loaded": reloadIfLoaded,
        ]
        if let softMoePolicy { body["soft_moe_policy"] = softMoePolicy }
        do {
            let _: NativeEngineStatusItem = try await apiRequest(
                "native/autopilot",
                method: "POST",
                jsonBody: body,
                timeout: 900
            )
            await refreshAll()
            showToast("内存策略已更新")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func setKvPolicy(kvMode: String, kvQuant: String, refreshInterval: Int? = nil,
                     persistPrefixDisk: Bool? = nil, reloadIfLoaded: Bool = true) async {
        guard nativeBusyAction == nil else { return }
        nativeBusyAction = "kv"
        defer { nativeBusyAction = nil }
        var body: [String: Any] = [
            "kv_mode": kvMode,
            "kv_quant": kvQuant,
            "reload_if_loaded": reloadIfLoaded,
        ]
        if let refreshInterval { body["kv_refresh_interval"] = refreshInterval }
        if let persistPrefixDisk { body["persist_prefix_disk"] = persistPrefixDisk }
        do {
            let result: NativeEngineStatusItem = try await apiRequest(
                "native/autopilot", method: "POST", jsonBody: body, timeout: 900
            )
            await refreshAll()
            showToast(result.kvMode == kvMode && result.kvQuant == kvQuant
                      ? "KV 缓存策略已更新" : "引擎未确认 KV 缓存策略")
        } catch {
            showToast(error.localizedDescription)
            await refreshAll()
        }
    }

    // MARK: - Model Hub Actions

    func addHubDir(_ path: String) async throws -> String {
        let res: HubAddDirResponse = try await apiRequest("hub/dirs", method: "POST", jsonBody: ["path": path])
        if var st = hubState {
            st.extraDirs = res.extraDirs
            st.volumes = res.volumes
            hubState = st
        } else {
            await refreshHub()
        }
        return res.added ?? path
    }

    func pickDirectoryWithOpenPanel(parentWindow: NSWindow? = nil) async -> String? {
        await withCheckedContinuation { continuation in
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.canCreateDirectories = true
            panel.allowsMultipleSelection = false
            panel.prompt = "选择目录"
            panel.message = "选择用于存放本地 GGUF 模型的文件夹"
            if let win = parentWindow ?? NSApp.keyWindow {
                panel.beginSheetModal(for: win) { resp in
                    continuation.resume(returning: resp == .OK ? panel.url?.path : nil)
                }
            } else {
                let resp = panel.runModal()
                continuation.resume(returning: resp == .OK ? panel.url?.path : nil)
            }
        }
    }

    func startHubDownload(
        url: String = "",
        hfRepo: String = "",
        filename: String = "",
        mirror: String = "hf",
        targetDir: String = "",
        sha256: String? = nil,
        displayName: String = ""
    ) async throws -> HubJobItem {
        var body: [String: Any] = [
            "url": url,
            "hf_repo": hfRepo,
            "filename": filename,
            "mirror": mirror,
            "target_dir": targetDir,
            "display_name": displayName,
        ]
        if let cleanSHA = sha256?.trimmingCharacters(in: .whitespacesAndNewlines), !cleanSHA.isEmpty {
            body["sha256"] = cleanSHA
        }
        let job: HubJobItem = try await apiRequest("hub/download", method: "POST", jsonBody: body)
        prevHubJobStates[job.id] = job.state
        await refreshHub()
        return job
    }

    func searchHubModels(query: String, mirror: String, limit: Int = 15) async {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            hubSearchResults = []
            hubSearchError = nil
            hubLastSearchQuery = ""
            return
        }
        hubSearchLoading = true
        hubSearchError = nil
        hubLastSearchQuery = trimmed
        hubLastSearchMirror = mirror
        defer { hubSearchLoading = false }

        var comps = URLComponents()
        comps.queryItems = [
            URLQueryItem(name: "q", value: trimmed),
            URLQueryItem(name: "mirror", value: mirror),
            URLQueryItem(name: "limit", value: String(max(1, min(limit, 50)))),
        ]
        let qs = comps.percentEncodedQuery ?? ""
        do {
            let resp: HubSearchResponse = try await apiRequest("hub/search?\(qs)", timeout: 25)
            if hubLastSearchQuery == trimmed && hubLastSearchMirror == mirror {
                hubSearchResults = resp.results ?? []
            }
        } catch {
            if hubLastSearchQuery == trimmed && hubLastSearchMirror == mirror {
                hubSearchError = error.localizedDescription
                hubSearchResults = []
            }
        }
    }

    func hubFilesCacheKey(repo: String, mirror: String) -> String {
        "\(mirror)|\(repo)"
    }

    func fetchHubRepoFiles(repo: String, mirror: String, force: Bool = false) async {
        let key = hubFilesCacheKey(repo: repo, mirror: mirror)
        if !force && hubRepoFilesCache[key] != nil {
            return
        }
        guard !hubRepoFilesLoading.contains(key) else { return }
        hubRepoFilesLoading.insert(key)
        hubRepoFilesError.removeValue(forKey: key)
        defer { hubRepoFilesLoading.remove(key) }

        var comps = URLComponents()
        comps.queryItems = [
            URLQueryItem(name: "repo", value: repo),
            URLQueryItem(name: "mirror", value: mirror),
        ]
        let qs = comps.percentEncodedQuery ?? ""
        do {
            let resp: HubFilesResponse = try await apiRequest("hub/files?\(qs)", timeout: 25)
            hubRepoFilesCache[key] = resp
        } catch {
            hubRepoFilesError[key] = error.localizedDescription
        }
    }

    // MARK: - Project .env.mako Generation

    func pickProjectDirectoryForEnvMako(parentWindow: NSWindow? = nil) async -> String? {
        await withCheckedContinuation { continuation in
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.canCreateDirectories = true
            panel.allowsMultipleSelection = false
            panel.prompt = "生成 .env.mako"
            panel.message = "选择项目目录，将仅写入本机 Mako 网关地址与模型别名（不含真实云端 Key）"
            if let win = parentWindow ?? NSApp.keyWindow {
                panel.beginSheetModal(for: win) { resp in
                    continuation.resume(returning: resp == .OK ? panel.url?.path : nil)
                }
            } else {
                let resp = panel.runModal()
                continuation.resume(returning: resp == .OK ? panel.url?.path : nil)
            }
        }
    }

    func writeProjectEnvMako(directory: String, route: RouteItem) throws -> [String] {
        let dirURL = URL(fileURLWithPath: directory, isDirectory: true)
        let envURL = dirURL.appendingPathComponent(".env.mako")
        let fm = FileManager.default
        let exeURL = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/mako-service")

        if fm.isExecutableFile(atPath: exeURL.path) {
            let jsonURL = dirURL.appendingPathComponent("mako.json")
            if !fm.fileExists(atPath: envURL.path) && !fm.fileExists(atPath: jsonURL.path) {
                let proc = Process()
                proc.executableURL = exeURL
                proc.arguments = ["connect", "--route", route.alias, "--dir", directory]
                var env = ProcessInfo.processInfo.environment
                env["MAKO_PORT"] = String(servicePort)
                proc.environment = env
                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.standardOutput = outPipe
                proc.standardError = errPipe
                try proc.run()
                proc.waitUntilExit()
                if proc.terminationStatus == 0 {
                    return [envURL.path, jsonURL.path]
                }
                let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                let errText = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                if !errText.isEmpty {
                    throw MakoAPIError.message(errText)
                }
            }
        }

        let base = (appState?.baseURL.isEmpty == false) ? appState!.baseURL : (baseURL.isEmpty ? "http://127.0.0.1:\(servicePort)" : baseURL)
        let acct = account(for: route.accountID)
        let isAnthropic = acct?.protocol == "anthropic"
        let content: String
        if isAnthropic {
            content = """
            ANTHROPIC_BASE_URL=\(base)
            ANTHROPIC_AUTH_TOKEN=mako-local
            ANTHROPIC_API_KEY=mako-local
            ANTHROPIC_MODEL=\(route.alias)
            """ + "\n"
        } else {
            content = """
            OPENAI_BASE_URL=\(base)/v1
            OPENAI_API_KEY=mako-local
            OPENAI_MODEL=\(route.alias)
            """ + "\n"
        }

        if fm.fileExists(atPath: envURL.path) {
            throw MakoAPIError.message("\(envURL.path) 已存在，为避免覆盖现有配置未做修改")
        }
        guard let data = content.data(using: .utf8) else {
            throw MakoAPIError.message("无法编码配置文件内容")
        }
        let ok = fm.createFile(
            atPath: envURL.path,
            contents: data,
            attributes: [.posixPermissions: NSNumber(value: Int16(0o600))]
        )
        guard ok else {
            throw MakoAPIError.message("无法写入 \(envURL.path)，请检查目录权限")
        }
        return [envURL.path]
    }

    func cancelHubJob(id: String, deletePart: Bool) async throws {
        struct CancelResp: Codable { var ok: Bool? }
        let _: CancelResp = try await apiRequest(
            "hub/cancel",
            method: "POST",
            jsonBody: ["id": id, "delete_part": deletePart]
        )
        await refreshHub()
    }

    // MARK: - Self-Updater Actions

    func refreshUpdateState() async {
        if let st: UpdateStateResponse = try? await apiRequest("update/state") {
            updateState = st
        }
    }

    func checkForUpdates() async {
        if var cur = updateState {
            cur.state = "checking"
            cur.error = nil
            updateState = cur
        }
        do {
            let st: UpdateStateResponse = try await apiRequest("update/check", method: "POST", jsonBody: [:], timeout: 25)
            updateState = st
        } catch {
            showToast(error.localizedDescription)
            await refreshUpdateState()
        }
    }

    func startUpdateDownload() async {
        do {
            let st: UpdateStateResponse = try await apiRequest("update/download", method: "POST", jsonBody: [:], timeout: 25)
            updateState = st
        } catch {
            showToast(error.localizedDescription)
            await refreshUpdateState()
        }
    }

    func cancelUpdateDownload() async {
        do {
            let st: UpdateStateResponse = try await apiRequest("update/cancel", method: "POST", jsonBody: [:], timeout: 15)
            updateState = st
            showToast("已取消更新下载")
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func saveUpdatePrefs(autoCheck: Bool? = nil, skippedVersion: String? = nil) async {
        var body: [String: Any] = [:]
        if let autoCheck { body["auto_check"] = autoCheck }
        if let skippedVersion { body["skipped_version"] = skippedVersion }
        do {
            let st: UpdateStateResponse = try await apiRequest("update/prefs", method: "POST", jsonBody: body, timeout: 15)
            updateState = st
        } catch {
            showToast(error.localizedDescription)
        }
    }

    func installUpdateAndRelaunch() async {
        do {
            let st: UpdateStateResponse = try await apiRequest("update/install", method: "POST", jsonBody: [:], timeout: 20)
            updateState = st
            showToast("正在应用更新并重启 Mako…")
            try? await Task.sleep(nanoseconds: 150_000_000)
            NSApp.terminate(nil)
        } catch {
            showToast(error.localizedDescription)
            await refreshUpdateState()
        }
    }

    // MARK: - Chat Navigation

    func openChat(withAlias alias: String? = nil) {
        section = .chat
        chatController.startChat(alias: alias)
    }
}
