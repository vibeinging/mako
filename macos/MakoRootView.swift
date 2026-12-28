import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Native Titlebar Drag Surface

private final class WindowDragNSView: NSView {
    override func mouseDown(with event: NSEvent) {
        window?.performDrag(with: event)
    }
}

struct WindowDragArea: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { WindowDragNSView() }
    func updateNSView(_ nsView: NSView, context: Context) {}
}

// MARK: - Neutral Desktop-Tool Design Primitives

enum MakoPalette {
    static let canvas = Color(nsColor: .windowBackgroundColor)
    static let panel = Color(nsColor: .controlBackgroundColor)
    static let subtle = Color.primary.opacity(0.045)
    static let border = Color.primary.opacity(0.095)
    static let borderStrong = Color.primary.opacity(0.18)
    static let successText = Color(nsColor: .systemGreen)
    static let warningText = Color(nsColor: .systemOrange)
    static let dangerText = Color(nsColor: .systemRed)
}

enum MakoTagTone {
    case neutral, info, success, warning, danger

    var fg: Color {
        switch self {
        case .neutral: return .secondary
        case .info: return Color(nsColor: .systemTeal)
        case .success: return Color(nsColor: .systemGreen)
        case .warning: return Color(nsColor: .systemOrange)
        case .danger: return Color(nsColor: .systemRed)
        }
    }

    var bg: Color {
        switch self {
        case .neutral: return Color.primary.opacity(0.05)
        case .info: return Color(nsColor: .systemTeal).opacity(0.12)
        case .success: return Color(nsColor: .systemGreen).opacity(0.12)
        case .warning: return Color(nsColor: .systemOrange).opacity(0.13)
        case .danger: return Color(nsColor: .systemRed).opacity(0.12)
        }
    }
}

struct MakoTag: View {
    let text: String
    var tone: MakoTagTone = .neutral

    var body: some View {
        Text(text)
            .font(.system(size: 11, weight: .medium))
            .foregroundColor(tone.fg)
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background(tone.bg)
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .stroke(tone == .neutral ? MakoPalette.border : tone.fg.opacity(0.18), lineWidth: 0.75)
            )
            .cornerRadius(5)
            .lineLimit(1)
    }
}

struct MakoCard<Content: View>: View {
    var padding: CGFloat = 16
    @ViewBuilder var content: Content

    var body: some View {
        content
            .padding(padding)
            .background(MakoPalette.panel)
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(MakoPalette.border, lineWidth: 1)
            )
            .cornerRadius(10)
    }
}

struct MakoMetricCard: View {
    let label: String
    let value: String
    var unit: String = ""
    let footnote: String
    let systemImage: String

    var body: some View {
        MakoCard(padding: 15) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(label)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundColor(.secondary)
                    Spacer()
                    Image(systemName: systemImage)
                        .font(.system(size: 12.5))
                        .foregroundColor(.secondary)
                }
                HStack(alignment: .firstTextBaseline, spacing: 3) {
                    Text(value)
                        .font(.system(size: 24, weight: .semibold))
                        .monospacedDigit()
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                    if !unit.isEmpty {
                        Text(unit)
                            .font(.system(size: 11.5))
                            .foregroundColor(.secondary)
                    }
                }
                Text(footnote)
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

struct MakoPageHeader<Actions: View>: View {
    let eyebrow: String
    let title: String
    let subtitle: String
    @ViewBuilder var actions: Actions

    var body: some View {
        HStack(alignment: .bottom, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text(eyebrow)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .tracking(1.2)
                    .foregroundColor(.secondary)
                Text(title)
                    .font(.system(size: 24, weight: .semibold))
                Text(subtitle)
                    .font(.system(size: 12.5))
                    .foregroundColor(.secondary)
            }
            Spacer(minLength: 12)
            HStack(spacing: 8) {
                actions
            }
        }
    }
}

struct MakoEmptyState<Actions: View>: View {
    let systemImage: String
    let title: String
    let message: String
    @ViewBuilder var actions: Actions

    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: systemImage)
                .font(.system(size: 22))
                .foregroundColor(.secondary)
                .frame(width: 44, height: 44)
                .background(MakoPalette.subtle)
                .overlay(RoundedRectangle(cornerRadius: 11).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(11)
            Text(title)
                .font(.system(size: 14.5, weight: .semibold))
            Text(message)
                .font(.system(size: 12.5))
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 340)
            HStack(spacing: 8) {
                actions
            }
            .padding(.top, 4)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 44)
        .padding(.horizontal, 20)
    }
}

struct MakoCodeBlock: View {
    let label: String
    let code: String
    let onCopy: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(label)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundColor(.secondary)
                Spacer()
                Button(action: onCopy) {
                    Label("复制", systemImage: "doc.on.doc")
                        .font(.system(size: 11.5))
                }
                .buttonStyle(.borderless)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(MakoPalette.subtle)

            Divider()

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }
        }
        .background(MakoPalette.canvas)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
        .cornerRadius(8)
    }
}

// MARK: - Root Hybrid Native Window

struct MakoRootView: View {
    @ObservedObject var store: MakoStore
    @State private var isDroppingFiles = false

    var body: some View {
        HStack(spacing: 0) {
            sidebar
                .frame(width: 224)
            Divider()
            VStack(spacing: 0) {
                topBar
                Divider()
                detailStage
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(MakoPalette.canvas)
        }
        .ignoresSafeArea(.container, edges: .top)
        .onDrop(of: [.fileURL, .image], isTargeted: $isDroppingFiles) { providers in
            guard store.section == .chat || providers.contains(where: { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }) else { return false }
            handleDroppedProviders(providers)
            return true
        }
        .overlay {
            if isDroppingFiles {
                ZStack {
                    Color.black.opacity(0.24)
                    VStack(spacing: 10) {
                        Image(systemName: "arrow.down.doc")
                            .font(.system(size: 28, weight: .medium))
                        Text(store.section == .chat ? "松开以添加图片，或导入 .gguf 模型" : "松开以零拷贝导入本地 .gguf 模型")
                            .font(.system(size: 14.5, weight: .semibold))
                        Text(store.section == .chat ? "图片最多 4 张（每张 ≤ 20 MiB）；.gguf 模型将直接零拷贝注册" : "不复制大文件，直接注册所在目录并加入模型库")
                            .font(.system(size: 12))
                            .foregroundColor(.secondary)
                    }
                    .padding(26)
                    .background(MakoPalette.panel)
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.25), style: StrokeStyle(lineWidth: 1.5, dash: [6])))
                    .cornerRadius(12)
                    .shadow(color: .black.opacity(0.18), radius: 18)
                }
                .allowsHitTesting(false)
            }
        }
        .overlay(alignment: .bottom) {
            if let toast = store.toastMessage {
                Text(toast)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundColor(Color(nsColor: .textBackgroundColor))
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .background(Color.primary.opacity(0.88))
                    .cornerRadius(8)
                    .shadow(color: .black.opacity(0.18), radius: 12, y: 4)
                    .padding(.bottom, 22)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
            }
        }
        .animation(.easeOut(duration: 0.16), value: store.toastMessage)
        .sheet(item: $store.activeSheet) { sheet in
            switch sheet {
            case .addAccount:
                AccountEditorSheet(store: store, existing: nil)
            case .editAccount(let acct):
                AccountEditorSheet(store: store, existing: acct)
            case .pickModels(let acctID):
                ModelPickerSheet(store: store, accountID: acctID)
            case .addRoute(let acctID):
                RouteEditorSheet(store: store, existing: nil, presetAccountID: acctID)
            case .editRoute(let route):
                RouteEditorSheet(store: store, existing: route, presetAccountID: route.accountID)
            case .modelHub:
                ModelHubSheet(store: store)
            case .pricing(let alias):
                PricingSheet(store: store, initialAlias: alias)
            case .slimMoE(let modelID):
                MoESlimSheet(store: store, modelID: modelID)
            case .updater:
                UpdateSheet(store: store)
            }
        }
    }

    // MARK: - Native Sidebar

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .fill(Color.primary)
                        .frame(width: 34, height: 34)
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundColor(Color(nsColor: .windowBackgroundColor))
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.appState?.appName ?? store.appDisplayName)
                        .font(.system(size: 16, weight: .semibold))
                    Text("本地模型与 Metal 引擎")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                }
            }
            .padding(.horizontal, 14)
            .padding(.top, 38)
            .padding(.bottom, 14)
            .background(WindowDragArea())

            HStack(spacing: 9) {
                Text("M")
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .frame(width: 26, height: 26)
                    .background(MakoPalette.subtle)
                    .cornerRadius(6)
                VStack(alignment: .leading, spacing: 1) {
                    Text("个人空间")
                        .font(.system(size: 12.5, weight: .medium))
                    Text("只在这台 Mac 上")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                }
                Spacer()
                Image(systemName: "lock")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            .padding(9)
            .background(MakoPalette.panel)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
            .cornerRadius(8)
            .padding(.horizontal, 12)
            .padding(.bottom, 16)

            Text("工作空间")
                .font(.system(size: 10.5, weight: .medium))
                .foregroundColor(.secondary)
                .padding(.horizontal, 16)
                .padding(.bottom, 6)

            VStack(spacing: 2) {
                navButton(.overview)
                navButton(.models, badge: store.routes.count)
                navButton(.accounts, badge: store.accounts.count)
                navButton(.activity)
                navButton(.chat)
                Divider()
                    .padding(.vertical, 8)
                    .padding(.horizontal, 10)
                navButton(.integrate, trailingArrow: true)
            }
            .padding(.horizontal, 10)

            Spacer(minLength: 12)

            VStack(spacing: 8) {
                if let upd = store.updateState, upd.hasVisibleUpdateBadge {
                    sidebarUpdateBadge(upd)
                }
                if let card = sidebarNativeCard {
                    card
                }
                serviceStatusCard
                HStack {
                    Text("Mako v\(store.appState?.version ?? "1.0.0")")
                    Spacer()
                    Text("LOCAL ONLY")
                        .font(.system(size: 9.5, design: .monospaced))
                        .tracking(0.8)
                }
                .font(.system(size: 10.5))
                .foregroundColor(.secondary)
                .padding(.horizontal, 2)
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 12)
        }
        .background(MakoPalette.panel)
    }

    private func navButton(_ target: SidebarSection, badge: Int? = nil, trailingArrow: Bool = false) -> some View {
        let selected = store.section == target
        return Button {
            store.section = target
            if target == .overview {
                Task { await store.refreshDashboard() }
            }
        } label: {
            HStack(spacing: 9) {
                Image(systemName: target.systemImage)
                    .font(.system(size: 13.5, weight: selected ? .semibold : .regular))
                    .frame(width: 18)
                Text(target.title)
                    .font(.system(size: 13, weight: selected ? .semibold : .regular))
                Spacer()
                if let badge {
                    Text("\(badge)")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1.5)
                        .background(MakoPalette.panel)
                        .overlay(RoundedRectangle(cornerRadius: 4).stroke(MakoPalette.border, lineWidth: 0.75))
                        .cornerRadius(4)
                } else if trailingArrow {
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 10.5))
                        .foregroundColor(.secondary)
                }
            }
            .foregroundColor(selected ? .primary : .secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 7.5)
            .background(selected ? Color.primary.opacity(0.08) : Color.clear)
            .cornerRadius(7)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func sidebarUpdateBadge(_ upd: UpdateStateResponse) -> some View {
        let label: String = {
            switch upd.state {
            case "downloading":
                return "下载更新 \(Int(upd.progressRatio * 100))%"
            case "verifying":
                return "正在校验更新…"
            case "ready":
                return "v\(upd.release?.version ?? "") 已就绪，点击重启"
            default:
                return "发现新版本 v\(upd.release?.version ?? "")"
            }
        }()
        return Button {
            store.activeSheet = .updater
        } label: {
            HStack(spacing: 7) {
                Circle()
                    .fill(upd.state == "ready" ? MakoPalette.successText : Color.primary.opacity(0.65))
                    .frame(width: 6, height: 6)
                Text(label)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundColor(.primary)
                    .lineLimit(1)
                Spacer()
                Image(systemName: "arrow.up.circle")
                    .font(.system(size: 11.5))
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 7)
            .background(MakoPalette.canvas)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.borderStrong, lineWidth: 1))
            .cornerRadius(8)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var sidebarNativeCard: AnyView? {
        guard let st = store.nativeStatus?.status else { return nil }
        if let loading = st.loadingModel, !loading.isEmpty {
            if st.isSoftMoELoading {
                return AnyView(
                    NativeSoftMoEProgress(status: st, model: loading)
                        .padding(10)
                        .background(MakoPalette.panel)
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                        .cornerRadius(8)
                )
            }
            let total = Double(st.warmTotalBytes ?? 0)
            let done = Double(st.warmDoneBytes ?? 0)
            let bps = Double(st.warmBPS ?? 0)
            let subphase = st.loadSubphase ?? ""
            let doneL = st.loadDoneLayers ?? 0
            let totalL = st.loadTotalLayers ?? 0
            let isBinding = subphase == "metal_bind" && totalL > 0
            let ratio: Double = isBinding
                ? min(1, max(0, Double(doneL) / Double(totalL)))
                : (total > 0 ? min(1, max(0, done / total)) : 0)
            let hasDeterminate = isBinding || total > 0
            let slowUSB = !isBinding && st.externalVolume == true && bps > 0 && bps < 150.0 * 1024.0 * 1024.0
            let titleText: String = isBinding
                ? "初始化 GPU 层"
                : (subphase == "gguf_meta" && total <= 0
                    ? "解析权重结构"
                    : (st.externalVolume == true ? "外置盘预热中" : "载入权重中"))
            return AnyView(
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Circle().fill(MakoPalette.successText).frame(width: 6, height: 6)
                        Text(titleText)
                            .font(.system(size: 11.5, weight: .semibold))
                        Spacer()
                        if hasDeterminate {
                            Text("\(Int(ratio * 100))%")
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                    }
                    Text(loading)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if isBinding {
                        ProgressView(value: ratio)
                            .progressViewStyle(.linear)
                        Text("绑定 Metal 层权重 · \(doneL) / \(totalL) 层")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.secondary)
                    } else if total > 0 {
                        ProgressView(value: ratio)
                            .progressViewStyle(.linear)
                        Text("\(MakoFormat.bytes(done)) / \(MakoFormat.bytes(total)) · \(MakoFormat.speed(bps))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.secondary)
                    } else {
                        ProgressView()
                            .progressViewStyle(.linear)
                    }
                    if slowUSB {
                        Text("低速 USB 口，建议插雷电/USB 3.2")
                            .font(.system(size: 10))
                            .foregroundColor(MakoPalette.warningText)
                    }
                }
                .padding(10)
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(8)
            )
        }
        if store.nativeStatus?.running == true, let loaded = st.loadedModel, !loaded.isEmpty {
            let gpuLabel = MakoFormat.bytes(Double(st.gpuBytes ?? 0))
            return AnyView(
                VStack(alignment: .leading, spacing: 7) {
                    HStack(alignment: .center, spacing: 6) {
                        Circle().fill(MakoPalette.successText).frame(width: 6, height: 6)
                        Text("本机驻留 \(gpuLabel)")
                            .font(.system(size: 11.5, weight: .semibold))
                            .lineLimit(1)
                        Spacer()
                        Button(store.nativeBusyAction == "unload" ? "释放中" : (st.busy == true ? "推理中" : "释放")) {
                            Task { await store.unloadNativeModel() }
                        }
                        .font(.system(size: 11))
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                        .disabled(st.busy == true || store.nativeBusyAction != nil)
                    }
                    Text(loaded + (st.externalVolume == true ? " · 外置卷" : ""))
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    HStack(spacing: 6) {
                        NativeResidentMenu(store: store, status: st)
                        if st.expertCache?.active == true, let hit = st.expertCache?.expertHitRate {
                            Text("命中 \(MakoFormat.percent(hit))")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                    }
                    if st.visionCapable == true {
                        MakoTag(text: st.visionLoaded == true ? "视觉已加载" : "视觉就绪", tone: .neutral)
                    }
                    NativeSoftMoEBadge(status: st)
                    NativeKVPolicyRow(store: store, status: st)
                }
                .padding(10)
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(8)
            )
        }
        return nil
    }

    private var serviceStatusCard: some View {
        let host = (store.appState?.baseURL ?? store.baseURL)
            .replacingOccurrences(of: "http://", with: "")
            .replacingOccurrences(of: "https://", with: "")
        return HStack(spacing: 8) {
            Circle()
                .fill(store.isConnected ? MakoPalette.successText : MakoPalette.dangerText)
                .frame(width: 6, height: 6)
            VStack(alignment: .leading, spacing: 2) {
                Text(store.isConnected ? "本机服务运行中" : "服务连接中断")
                    .font(.system(size: 11.5, weight: .medium))
                Text(host.isEmpty ? "127.0.0.1:\(store.servicePort)" : host)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            Spacer()
            Image(systemName: "dot.radiowaves.left.and.right")
                .font(.system(size: 12))
                .foregroundColor(.secondary)
        }
        .padding(9)
        .background(MakoPalette.canvas)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
        .cornerRadius(8)
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 6) {
                Text("个人空间")
                    .foregroundColor(.secondary)
                Text("/")
                    .foregroundColor(.secondary.opacity(0.6))
                Text(store.section.title)
                    .fontWeight(.medium)
            }
            .font(.system(size: 12.5))

            Spacer()

            HStack(spacing: 5) {
                Image(systemName: "checkmark.shield")
                    .font(.system(size: 11.5))
                Text("凭证留在本机")
                    .font(.system(size: 11.5))
            }
            .foregroundColor(.secondary)

            Picker("主题", selection: Binding(
                get: { store.themePreference },
                set: { store.applyTheme($0) }
            )) {
                Text("跟随系统").tag("system")
                Text("浅色").tag("light")
                Text("深色").tag("dark")
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .frame(width: 96)
            .controlSize(.small)

            Button {
                Task {
                    await store.refreshAll(includeHub: true)
                    if store.section == .chat {
                        store.chatController.notifyStateChanged()
                    }
                }
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 12.5))
            }
            .buttonStyle(.borderless)
            .help("刷新数据")
        }
        .padding(.horizontal, 20)
        .frame(height: 52)
        .background(
            ZStack {
                MakoPalette.panel
                WindowDragArea()
            }
        )
    }

    private func handleDroppedProviders(_ providers: [NSItemProvider]) {
        let chat = store.section == .chat
        Task {
            var models: [URL] = []
            var images: [String] = []
            var skipped = false
            for provider in providers {
                var file: URL?
                if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                    file = await loadDroppedURL(provider)
                }
                if let file, !chat || file.pathExtension.lowercased() == "gguf" {
                    models.append(file)
                    continue
                }
                guard chat, images.count < ChatImageAttachment.maxCount else {
                    skipped = true
                    continue
                }
                let image: String?
                if let file {
                    image = await Task.detached(priority: .userInitiated) {
                        ChatImageAttachment.fromFile(file)
                    }.value
                } else if let identifier = provider.registeredTypeIdentifiers.first(where: { UTType($0)?.conforms(to: .image) == true }) {
                    image = await withCheckedContinuation { continuation in
                        provider.loadDataRepresentation(forTypeIdentifier: identifier) { bytes, _ in
                            continuation.resume(returning: bytes.flatMap(ChatImageAttachment.dataURL))
                        }
                    }
                } else {
                    image = nil
                }
                if let image { images.append(image) } else { skipped = true }
            }
            if chat && store.section == .chat {
                store.chatController.attachImageDataURLs(images)
                if skipped { store.showToast("部分文件未添加，请选择最多 4 张、每张不超过 20 MiB 的图片") }
            }
            if !models.isEmpty { await store.importDroppedGGUFFiles(models) }
        }
    }

    private func loadDroppedURL(_ provider: NSItemProvider) async -> URL? {
        await withCheckedContinuation { cont in
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                if let data = item as? Data, let url = URL(dataRepresentation: data, relativeTo: nil) {
                    cont.resume(returning: url)
                } else if let url = item as? URL {
                    cont.resume(returning: url)
                } else {
                    cont.resume(returning: nil)
                }
            }
        }
    }

    // MARK: - Detail Stage (Persistent Chat WKWebView + Native SwiftUI Views)

    private var detailStage: some View {
        ZStack {
            if let err = store.startupError, !store.isConnected {
                VStack(spacing: 12) {
                    Image(systemName: "exclamationmark.triangle")
                        .font(.system(size: 28))
                        .foregroundColor(MakoPalette.dangerText)
                    Text("无法连接本机 Mako 服务")
                        .font(.headline)
                    Text(err)
                        .font(.system(size: 12.5))
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 420)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                // Persistent embedded WKWebView kept alive across tab switches so live streaming never drops.
                EmbeddedChatView(controller: store.chatController)
                    .opacity(store.section == .chat ? 1 : 0)
                    .allowsHitTesting(store.section == .chat)
                    .accessibilityHidden(store.section != .chat)

                if store.section != .chat {
                    Group {
                        switch store.section {
                        case .overview:
                            OverviewPageView(store: store)
                        case .models:
                            ModelsPageView(store: store)
                        case .accounts:
                            AccountsPageView(store: store)
                        case .activity:
                            ActivityPageView(store: store)
                        case .integrate:
                            IntegratePageView(store: store)
                        case .chat:
                            EmptyView()
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(MakoPalette.canvas)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - Native Menu Bar Popover

struct MenuBarPopoverView: View {
    @ObservedObject var store: MakoStore
    let onOpenMainWindow: () -> Void
    let onQuit: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                HStack(spacing: 7) {
                    Circle()
                        .fill(store.isConnected ? MakoPalette.successText : MakoPalette.dangerText)
                        .frame(width: 7, height: 7)
                    Text("Mako")
                        .font(.system(size: 14, weight: .semibold))
                    Text("v\(store.appState?.version ?? "1.0.0")")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary)
                }
                Spacer()
                Button {
                    store.copyToClipboard((store.appState?.baseURL ?? store.baseURL) + "/v1", toast: "已复制本地入口地址")
                } label: {
                    Label("复制入口", systemImage: "doc.on.doc")
                        .font(.system(size: 11))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }

            Divider()

            if let upd = store.updateState, upd.hasVisibleUpdateBadge {
                Button {
                    onOpenMainWindow()
                    store.activeSheet = .updater
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "arrow.up.circle")
                            .font(.system(size: 12.5))
                            .foregroundColor(upd.state == "ready" ? MakoPalette.successText : .secondary)
                        Text(upd.state == "ready"
                             ? "v\(upd.release?.version ?? "") 已就绪，点击安装并重启"
                             : (upd.state == "downloading"
                                ? "正在下载更新 \(Int(upd.progressRatio * 100))%"
                                : (upd.state == "verifying" ? "正在校验更新包…" : "发现新版本 v\(upd.release?.version ?? "")")))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundColor(.primary)
                            .lineLimit(1)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.system(size: 10))
                            .foregroundColor(.secondary)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7.5)
                    .background(MakoPalette.panel)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.borderStrong, lineWidth: 1))
                    .cornerRadius(8)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            // Section 1: Metal Engine Residency
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("原生 Metal 引擎", systemImage: "bolt")
                        .font(.system(size: 12, weight: .semibold))
                    Spacer()
                    if let pressure = store.nativeStatus?.status?.memoryPressure, !pressure.isEmpty {
                        MakoTag(
                            text: pressure == "normal" ? "内存正常" : (pressure == "critical" ? "内存紧张" : "内存偏高"),
                            tone: pressure == "normal" ? .success : (pressure == "critical" ? .danger : .warning)
                        )
                    }
                }

                if let st = store.nativeStatus?.status, st.isSoftMoELoading,
                   let loading = st.loadingModel, !loading.isEmpty {
                    NativeSoftMoEProgress(status: st, model: loading)
                } else if let st = store.nativeStatus?.status, let loading = st.loadingModel, !loading.isEmpty {
                    let total = Double(st.warmTotalBytes ?? 0)
                    let done = Double(st.warmDoneBytes ?? 0)
                    let bps = Double(st.warmBPS ?? 0)
                    let subphase = st.loadSubphase ?? ""
                    let doneL = st.loadDoneLayers ?? 0
                    let totalL = st.loadTotalLayers ?? 0
                    let isBinding = subphase == "metal_bind" && totalL > 0
                    let ratio: Double = isBinding
                        ? min(1, max(0, Double(doneL) / Double(totalL)))
                        : (total > 0 ? min(1, max(0, done / total)) : 0)
                    let slowUSB = !isBinding && st.externalVolume == true && bps > 0 && bps < 150.0 * 1024.0 * 1024.0
                    VStack(alignment: .leading, spacing: 5) {
                        Text(loading)
                            .font(.system(size: 11.5, design: .monospaced))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        if isBinding || total > 0 {
                            ProgressView(value: ratio)
                                .progressViewStyle(.linear)
                        } else {
                            ProgressView()
                                .progressViewStyle(.linear)
                        }
                        HStack {
                            Text(isBinding ? "初始化 GPU 层权重" : (subphase == "gguf_meta" && total <= 0 ? "解析权重结构" : (st.externalVolume == true ? "外置盘顺序预热" : "载入权重中")))
                            Spacer()
                            if isBinding {
                                Text("\(doneL) / \(totalL) 层")
                                    .font(.system(size: 10.5, design: .monospaced))
                            } else if total > 0 {
                                Text("\(MakoFormat.bytes(done)) / \(MakoFormat.bytes(total)) · \(MakoFormat.speed(bps))")
                                    .font(.system(size: 10.5, design: .monospaced))
                            }
                        }
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                        if slowUSB {
                            Text("检测到低速 USB 接口，建议改插雷电 / USB 3.2 口")
                                .font(.system(size: 10.5))
                                .foregroundColor(MakoPalette.warningText)
                        }
                    }
                } else if let st = store.nativeStatus?.status,
                          store.nativeStatus?.running == true,
                          let loaded = st.loadedModel, !loaded.isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(loaded)
                                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Text("统一内存驻留 \(MakoFormat.bytes(Double(st.gpuBytes ?? 0)))" + (st.externalVolume == true ? " · 外置卷" : ""))
                                    .font(.system(size: 11))
                                    .foregroundColor(.secondary)
                            }
                            Spacer()
                            Button(store.nativeBusyAction == "unload" ? "释放中…" : "释放内存") {
                                Task { await store.unloadNativeModel() }
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            .disabled(st.busy == true || store.nativeBusyAction != nil)
                        }
                        HStack(spacing: 8) {
                            NativeResidentMenu(store: store, status: st)
                            if st.visionCapable == true {
                                MakoTag(text: st.visionLoaded == true ? "视觉已加载" : "视觉就绪", tone: .neutral)
                            }
                            NativeSoftMoEBadge(status: st)
                        }
                        if let tps = st.lastStats?.decodeTPS, tps > 0 {
                            Text(String(format: "最近生成 %.1f tok/s · 首字 %@", tps, MakoFormat.durationMS(st.lastStats?.ttftMS)))
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                    }
                } else {
                    let nativeRoutes = store.routes.filter { store.account(for: $0.accountID)?.isNativeMetal == true && $0.enabled }
                    HStack {
                        Text("空闲（未驻留模型 · 0 GiB 占用）")
                            .font(.system(size: 11.5))
                            .foregroundColor(.secondary)
                        Spacer()
                        if !nativeRoutes.isEmpty {
                            Menu(store.nativeBusyAction == "load" ? "加载中…" : "预热加载") {
                                ForEach(nativeRoutes) { r in
                                    Button(r.name.isEmpty ? r.model : r.name) {
                                        Task { await store.loadNativeModel(r.model) }
                                    }
                                }
                            }
                            .menuStyle(.borderedButton)
                            .controlSize(.mini)
                            .disabled(store.nativeBusyAction != nil)
                        }
                    }
                }
            }
            .padding(10)
            .background(MakoPalette.panel)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
            .cornerRadius(8)

            // Section 2: Active GGUF Downloads
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("模型下载", systemImage: "arrow.down.circle")
                        .font(.system(size: 12, weight: .semibold))
                    Spacer()
                    Button("下载模型…") {
                        onOpenMainWindow()
                        store.section = .models
                        store.activeSheet = .modelHub
                    }
                    .font(.system(size: 11))
                    .buttonStyle(.borderless)
                }

                if store.activeDownloadJobs.isEmpty {
                    Text("当前无进行中的下载任务")
                        .font(.system(size: 11.5))
                        .foregroundColor(.secondary)
                } else {
                    ForEach(store.activeDownloadJobs.prefix(3)) { job in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(job.name.isEmpty ? job.filename : job.name)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .lineLimit(1)
                                Spacer()
                                if job.state == "running" {
                                    Button("暂停") {
                                        Task { try? await store.cancelHubJob(id: job.id, deletePart: false) }
                                    }
                                    .font(.system(size: 10.5))
                                    .buttonStyle(.borderless)
                                } else {
                                    Button("继续") {
                                        Task {
                                            _ = try? await store.startHubDownload(
                                                url: (job.hfRepo ?? "").isEmpty ? job.url : "",
                                                hfRepo: job.hfRepo ?? "",
                                                filename: job.filename,
                                                mirror: job.mirror ?? "hf",
                                                targetDir: job.targetDir,
                                                sha256: job.sha256 ?? "",
                                                displayName: job.name
                                            )
                                        }
                                    }
                                    .font(.system(size: 10.5))
                                    .buttonStyle(.borderless)
                                }
                            }
                            ProgressView(value: job.progressRatio)
                                .progressViewStyle(.linear)
                            HStack {
                                Text("\(MakoFormat.bytes(Double(job.downloadedBytes))) / \(MakoFormat.bytes(Double(job.totalBytes)))")
                                Spacer()
                                Text(job.state == "running" ? MakoFormat.speed(Double(job.speedBPS)) : "已暂停")
                            }
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundColor(.secondary)
                        }
                    }
                }
            }
            .padding(10)
            .background(MakoPalette.panel)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
            .cornerRadius(8)

            // Section 3: Background Residency & Launch at Login
            VStack(alignment: .leading, spacing: 6) {
                Toggle("开机自启", isOn: Binding(
                    get: { store.launchAtLogin },
                    set: { store.setLaunchAtLogin($0) }
                ))
                .toggleStyle(.switch)
                .controlSize(.mini)
                .font(.system(size: 11.5))

                if !store.launchAtLoginStatusText.isEmpty && !store.launchAtLogin {
                    Text(store.launchAtLoginStatusText)
                        .font(.system(size: 10))
                        .foregroundColor(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Toggle("关闭时驻留菜单栏", isOn: Binding(
                    get: { store.keepInMenuBar },
                    set: { store.setKeepInMenuBar($0) }
                ))
                .toggleStyle(.switch)
                .controlSize(.mini)
                .font(.system(size: 11.5))

                if store.keepInMenuBar {
                    Toggle("后台隐藏程序坞图标", isOn: Binding(
                        get: { store.hideDockInBackground },
                        set: { store.setHideDockInBackground($0) }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .font(.system(size: 11.5))
                }
            }
            .padding(10)
            .background(MakoPalette.panel)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
            .cornerRadius(8)

            Divider()

            HStack(spacing: 8) {
                Button {
                    onOpenMainWindow()
                } label: {
                    Label("打开主窗口", systemImage: "macwindow")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)

                Button {
                    onQuit()
                } label: {
                    Label("退出 Mako", systemImage: "power")
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)
            }
        }
        .padding(14)
        .frame(width: 344)
        .background(MakoPalette.canvas)
        .onAppear {
            store.refreshLaunchAtLoginStatus()
            Task { await store.refreshAll(includeHub: true) }
        }
    }
}

private struct NativeResidentMenu: View {
    @ObservedObject var store: MakoStore
    let status: NativeEngineStatusItem

    var body: some View {
        let st = status
        let mode = st.memoryMode ?? "auto"
        let modeLabel: String = {
            if mode == "soft_moe" { return st.softMoeLabel }
            if mode == "full" { return "完整常驻" }
            if mode == "budget", let b = st.memoryBudgetBytes, b > 0 { return MakoFormat.bytes(Double(b)) }
            return "自动"
        }()
        Menu(modeLabel) {
            Button("自动（推荐）") { Task { await store.setMemoryPolicy(mode: "auto") } }
            Button("极限省内存 8 GiB") { Task { await store.setMemoryPolicy(mode: "budget", budgetGiB: 8) } }
            Button("均衡 12 GiB") { Task { await store.setMemoryPolicy(mode: "budget", budgetGiB: 12) } }
            Button("宽裕 16 GiB") { Task { await store.setMemoryPolicy(mode: "budget", budgetGiB: 16) } }
            NativeSoftMoEOptions(store: store)
            Button("完整常驻") { Task { await store.setMemoryPolicy(mode: "full") } }
        }
        .menuStyle(.borderedButton)
        .controlSize(.mini)
        .disabled(st.busy == true || store.nativeBusyAction != nil)
    }
}

private struct NativeSoftMoEProgress: View {
    let status: NativeEngineStatusItem
    let model: String

    var body: some View {
        let converting = status.loadSubphase == "soft_moe_transcode"
        let totalL = max(0, status.loadTotalLayers ?? 0)
        let doneL = min(totalL, max(0, status.loadDoneLayers ?? 0))
        VStack(alignment: .leading, spacing: 5) {
            Text(converting ? "构建 2-bit 冷专家缓存" : "装载软分层双池权重")
                .font(.system(size: 11.5, weight: .semibold))
            Text(model)
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundColor(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
            if totalL > 0 {
                ProgressView(value: Double(doneL), total: Double(totalL))
                    .progressViewStyle(.linear)
                Text("\(doneL) / \(totalL) 层" + (converting ? " · 首次转换后自动缓存" : ""))
                    .font(.system(size: 10.5))
                    .foregroundColor(.secondary)
            } else {
                ProgressView().progressViewStyle(.linear)
            }
        }
    }
}

private extension NativeEngineStatusItem {
    var isSoftMoELoading: Bool {
        loadSubphase == "soft_moe_transcode" || loadSubphase == "soft_moe_bind"
    }
}
