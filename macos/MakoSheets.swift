import AppKit
import SwiftUI

// MARK: - 1. Native Model Hub Sheet (Resumable GGUF Downloader + Online Search + NSOpenPanel)

private enum ModelHubTab: String, CaseIterable, Identifiable {
    case catalog = "推荐目录"
    case search = "在线搜索 GGUF"
    case custom = "自定义链接"

    var id: String { rawValue }
}

struct ModelHubSheet: View {
    @ObservedObject var store: MakoStore
    @Environment(\.dismiss) private var dismiss

    @State private var activeTab: ModelHubTab = .catalog
    @State private var selectedDir: String = ""
    @State private var selectedMirror: String = "hf"
    @State private var didSyncMirror: Bool = false
    @State private var customDirInput: String = ""
    @State private var dirError: String?
    @State private var isAddingDir = false

    @State private var searchQuery = ""
    @State private var expandedRepos: Set<String> = []

    @State private var customRepo = ""
    @State private var customFile = ""
    @State private var customURL = ""
    @State private var customName = ""
    @State private var customSHA = ""
    @State private var customError: String?
    @State private var startingID: String?

    var body: some View {
        VStack(spacing: 0) {
            // Sheet Header
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("LOCAL MODEL HUB")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .tracking(1.2)
                        .foregroundColor(.secondary)
                    Text("下载本地 GGUF 模型")
                        .font(.system(size: 18, weight: .semibold))
                }
                Spacer()
                Button {
                    dismiss()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 13, weight: .medium))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.borderless)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    // Storage & Mirror Controls
                    VStack(alignment: .leading, spacing: 12) {
                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 5) {
                                Text("存储位置")
                                    .font(.system(size: 12, weight: .medium))
                                Picker("存储位置", selection: $selectedDir) {
                                    let vols = store.hubState?.volumes ?? []
                                    if vols.isEmpty {
                                        Text("正在检测磁盘…").tag("")
                                    } else {
                                        ForEach(vols) { vol in
                                            Text(vol.displayOption).tag(vol.path)
                                        }
                                    }
                                }
                                .labelsHidden()
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)

                            VStack(alignment: .leading, spacing: 5) {
                                Text("下载源")
                                    .font(.system(size: 12, weight: .medium))
                                Picker("下载源", selection: $selectedMirror) {
                                    Text("ModelScope 魔搭社区").tag("modelscope")
                                    Text("HF-Mirror 国内镜像").tag("hf-mirror")
                                    Text("HuggingFace 官方").tag("hf")
                                }
                                .labelsHidden()
                                .frame(width: 230, alignment: .leading)
                                .onChange(of: selectedMirror) { newMirror in
                                    expandedRepos.removeAll()
                                    if activeTab == .search && !searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                        Task { await store.searchHubModels(query: searchQuery, mirror: newMirror) }
                                    }
                                }
                            }
                        }

                        HStack(spacing: 8) {
                            Button {
                                Task {
                                    guard let picked = await store.pickDirectoryWithOpenPanel() else { return }
                                    await registerAndSelectDir(picked, clearInput: false)
                                }
                            } label: {
                                Label("选择文件夹…", systemImage: "folder")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(isAddingDir)

                            TextField("或填写绝对目录路径，例如 /Volumes/MySSD/MakoModels", text: $customDirInput)
                                .textFieldStyle(.roundedBorder)
                                .font(.system(size: 12, design: .monospaced))

                            Button("添加目录") {
                                let p = customDirInput.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !p.isEmpty else {
                                    dirError = "请填写绝对目录路径（以 / 开头）"
                                    return
                                }
                                Task { await registerAndSelectDir(p, clearInput: true) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(isAddingDir)
                        }

                        if let dirError {
                            Text(dirError)
                                .font(.system(size: 11.5))
                                .foregroundColor(MakoPalette.dangerText)
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(MakoPalette.dangerText.opacity(0.09))
                                .cornerRadius(6)
                        }
                    }
                    .padding(14)
                    .background(MakoPalette.canvas)
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
                    .cornerRadius(9)

                    // Active / Recent Download Queue (always visible)
                    if let jobs = store.hubState?.jobs, !jobs.isEmpty {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack {
                                Text("下载任务")
                                    .font(.system(size: 13, weight: .semibold))
                                Spacer()
                                Text("共 \(jobs.count) 条")
                                    .font(.system(size: 11))
                                    .foregroundColor(.secondary)
                            }
                            ForEach(jobs) { job in
                                jobCard(job)
                            }
                        }
                    }

                    // Segmented Tab Switcher
                    Picker("模型来源", selection: $activeTab) {
                        ForEach(ModelHubTab.allCases) { tab in
                            Text(tab.rawValue).tag(tab)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)

                    switch activeTab {
                    case .catalog:
                        curatedCatalogSection
                    case .search:
                        onlineSearchSection
                    case .custom:
                        customDownloadSection
                    }
                }
                .padding(22)
            }

            Divider()

            HStack {
                Text("支持外置盘存放大模型与断点续传，暂停后保留 .part 临时文件。")
                    .font(.system(size: 11.5))
                    .foregroundColor(.secondary)
                Spacer()
                Button("关闭") { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 780, height: 640)
        .onAppear {
            Task {
                await store.refreshHub()
                syncDefaults()
            }
        }
        .onChange(of: store.hubState) { _ in
            syncDefaults()
        }
    }

    private var curatedCatalogSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("常用 Mac 实测 GGUF 模型")
                    .font(.system(size: 13, weight: .semibold))
                Spacer()
                Text("支持断点续传 · 下载完成后自动加入模型库")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }

            VStack(spacing: 0) {
                let catalog = store.hubState?.catalog ?? []
                if catalog.isEmpty {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("正在加载模型目录…")
                            .font(.system(size: 12))
                            .foregroundColor(.secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(24)
                } else {
                    ForEach(catalog) { item in
                        catalogRow(item)
                        if item.id != catalog.last?.id { Divider() }
                    }
                }
            }
            .background(MakoPalette.panel)
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
            .cornerRadius(9)
        }
    }

    private var onlineSearchSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                    TextField("搜索 GGUF 仓库，例如 Qwen3、bge-m3、Llama-3.2、DeepSeek…", text: $searchQuery)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5))
                        .onSubmit {
                            Task { await runOnlineSearch() }
                        }
                    if !searchQuery.isEmpty {
                        Button {
                            searchQuery = ""
                            expandedRepos.removeAll()
                            store.hubSearchResults = []
                            store.hubSearchError = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(7)

                Button(store.hubSearchLoading ? "搜索中…" : "搜索") {
                    Task { await runOnlineSearch() }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
                .disabled(store.hubSearchLoading || searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            HStack(spacing: 6) {
                Text("当前搜索源：\(mirrorDisplayName(selectedMirror))")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                Spacer()
                Text("点击仓库展开并选择量化版本 (.gguf)")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }

            if let err = store.hubSearchError, !err.isEmpty {
                Text(err)
                    .font(.system(size: 11.5))
                    .foregroundColor(MakoPalette.dangerText)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MakoPalette.dangerText.opacity(0.09))
                    .cornerRadius(7)
            }

            if store.hubSearchLoading {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("正在从 \(mirrorDisplayName(selectedMirror)) 检索 GGUF 仓库…")
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                }
                .frame(maxWidth: .infinity)
                .padding(32)
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(9)
            } else if store.hubSearchResults.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 18))
                        .foregroundColor(.secondary)
                    Text(store.hubLastSearchQuery.isEmpty ? "输入模型关键词开始在线搜索" : "未找到匹配的 GGUF 仓库")
                        .font(.system(size: 13, weight: .medium))
                    Text(store.hubLastSearchQuery.isEmpty
                         ? "支持按模型名或组织名检索，自动识别量化版本、分片信息与本机内存适配度。"
                         : "可尝试更换关键词，或在上方切换其他下载源。")
                        .font(.system(size: 11.5))
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 34)
                .padding(.horizontal, 20)
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(9)
            } else {
                VStack(spacing: 0) {
                    ForEach(store.hubSearchResults) { result in
                        searchRepoRow(result)
                        if result.id != store.hubSearchResults.last?.id {
                            Divider()
                        }
                    }
                }
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(9)
            }
        }
    }

    private func searchRepoRow(_ item: HubSearchResult) -> some View {
        let mirror = (item.mirror?.isEmpty == false) ? item.mirror! : selectedMirror
        let key = store.hubFilesCacheKey(repo: item.repo, mirror: mirror)
        let isExpanded = expandedRepos.contains(key)
        let isLoadingFiles = store.hubRepoFilesLoading.contains(key)
        let filesResp = store.hubRepoFilesCache[key]
        let filesErr = store.hubRepoFilesError[key]

        return VStack(alignment: .leading, spacing: 0) {
            Button {
                if isExpanded {
                    expandedRepos.remove(key)
                } else {
                    expandedRepos.insert(key)
                    Task { await store.fetchHubRepoFiles(repo: item.repo, mirror: mirror) }
                }
            } label: {
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(.secondary)
                        .frame(width: 14, height: 18)

                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            Text(item.repo)
                                .font(.system(size: 13, weight: .semibold, design: .monospaced))
                                .foregroundColor(.primary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 6)
                            if let dl = item.downloads, dl > 0 {
                                Label(MakoFormat.compact(dl), systemImage: "arrow.down.circle")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                            if let likes = item.likes, likes > 0 {
                                Label(MakoFormat.compact(likes), systemImage: "heart")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                        if let summary = item.summary?.trimmingCharacters(in: .whitespacesAndNewlines), !summary.isEmpty {
                            Text(summary)
                                .font(.system(size: 11.5))
                                .foregroundColor(.secondary)
                                .lineLimit(2)
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 11)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                VStack(alignment: .leading, spacing: 0) {
                    Divider()
                    if isLoadingFiles {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small)
                            Text("正在获取仓库内的 .gguf 文件列表…")
                                .font(.system(size: 11.5))
                                .foregroundColor(.secondary)
                        }
                        .padding(.horizontal, 38)
                        .padding(.vertical, 14)
                    } else if let err = filesErr, !err.isEmpty {
                        HStack(spacing: 8) {
                            Text(err)
                                .font(.system(size: 11.5))
                                .foregroundColor(MakoPalette.dangerText)
                            Spacer()
                            Button("重试") {
                                Task { await store.fetchHubRepoFiles(repo: item.repo, mirror: mirror, force: true) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                        .padding(.horizontal, 38)
                        .padding(.vertical, 12)
                    } else if let files = filesResp?.files, !files.isEmpty {
                        if let ram = filesResp?.ramBytes, ram > 0 {
                            HStack {
                                Text("共 \(files.count) 个 GGUF 文件 · 本机统一内存 \(MakoFormat.bytes(Double(ram)))")
                                    .font(.system(size: 10.5))
                                    .foregroundColor(.secondary)
                                Spacer()
                                if let page = item.pageURL, let url = URL(string: page) {
                                    Button {
                                        NSWorkspace.shared.open(url)
                                    } label: {
                                        Label("查看仓库页", systemImage: "arrow.up.right.square")
                                            .font(.system(size: 10.5))
                                    }
                                    .buttonStyle(.borderless)
                                }
                            }
                            .padding(.horizontal, 38)
                            .padding(.vertical, 7)
                            .background(MakoPalette.subtle)
                            Divider()
                        }
                        ForEach(files) { file in
                            repoFileRow(repo: item.repo, mirror: mirror, file: file)
                            if file.id != files.last?.id {
                                Divider().padding(.leading, 38)
                            }
                        }
                    } else {
                        Text("该仓库未发现可下载的 .gguf 文件。")
                            .font(.system(size: 11.5))
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 38)
                            .padding(.vertical, 12)
                    }
                }
                .background(MakoPalette.canvas.opacity(0.65))
            }
        }
    }

    private func repoFileRow(repo: String, mirror: String, file: HubRepoFile) -> some View {
        let jobs = store.hubState?.jobs ?? []
        let activeJob = jobs.first { $0.filename == file.filename && $0.state == "running" }
        let doneJob = jobs.first { $0.filename == file.filename && $0.state == "done" }
        let rowKey = "\(repo)|\(file.filename)"
        let btnTitle = activeJob != nil ? "下载中…" : (doneJob != nil ? "重新下载" : "下载")
        let fitBadge = ramFitDisplay(fit: file.ramFit, label: file.ramFitLabel)
        let hasSHA = !(file.sha256?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "").isEmpty

        return HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(file.filename)
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if hasSHA {
                        Image(systemName: "checkmark.shield")
                            .font(.system(size: 11))
                            .foregroundColor(MakoPalette.successText)
                            .help("提供 SHA-256 摘要校验")
                    }
                }
                HStack(spacing: 6) {
                    if let q = file.quant, !q.isEmpty {
                        MakoTag(text: q)
                    }
                    if let sz = file.sizeBytes, sz > 0 {
                        MakoTag(text: MakoFormat.bytes(Double(sz)))
                    }
                    if let badge = fitBadge {
                        MakoTag(text: badge.label, tone: badge.tone)
                    }
                    if file.isSplit == true {
                        let shardText: String = {
                            if let idx = file.shardIndex, let total = file.shardTotal, total > 0 {
                                return "分片 \(idx)/\(total)"
                            }
                            return "多分片"
                        }()
                        MakoTag(text: shardText, tone: .warning)
                    }
                }
            }
            Spacer(minLength: 8)
            Button(btnTitle) {
                Task {
                    dirError = nil
                    startingID = rowKey
                    defer { startingID = nil }
                    do {
                        let stem = URL(fileURLWithPath: file.filename).deletingPathExtension().lastPathComponent
                        _ = try await store.startHubDownload(
                            url: file.url ?? "",
                            hfRepo: repo,
                            filename: file.filename,
                            mirror: mirror,
                            targetDir: selectedDir,
                            sha256: file.sha256,
                            displayName: stem
                        )
                        store.showToast("已开始下载 \(file.filename)")
                    } catch {
                        dirError = error.localizedDescription
                    }
                }
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(activeJob != nil || startingID == rowKey)
        }
        .padding(.leading, 38)
        .padding(.trailing, 14)
        .padding(.vertical, 9)
    }

    private func ramFitDisplay(fit: String?, label: String?) -> (label: String, tone: MakoTagTone)? {
        let rawFit = (fit ?? "").lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let rawLabel = (label ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if rawFit.isEmpty && rawLabel.isEmpty {
            return nil
        }
        if rawFit == "comfortable" || rawFit == "ok" || rawFit == "good" || rawFit == "fit" || rawLabel.contains("充裕") {
            return (rawLabel.isEmpty ? "内存充裕" : rawLabel, .success)
        }
        if rawFit == "tight" || rawFit == "warn" || rawFit == "warning" || rawLabel.contains("偏紧") {
            return (rawLabel.isEmpty ? "内存偏紧" : rawLabel, .warning)
        }
        return (rawLabel.isEmpty ? "需按需换页 / 外置盘" : rawLabel, .neutral)
    }

    private func mirrorDisplayName(_ mirror: String) -> String {
        switch mirror {
        case "modelscope": return "ModelScope 魔搭社区"
        case "hf-mirror": return "HF-Mirror 国内镜像"
        default: return "HuggingFace 官方"
        }
    }

    private func runOnlineSearch() async {
        expandedRepos.removeAll()
        await store.searchHubModels(query: searchQuery, mirror: selectedMirror)
    }

    private var customDownloadSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("自定义 GGUF 下载（HuggingFace / 魔搭仓库或 HTTPS 直链）")
                .font(.system(size: 13, weight: .semibold))

            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    labeledField("模型仓库（owner/repo，随下载源切换）", placeholder: "Qwen/Qwen3-8B-GGUF", text: $customRepo, mono: true)
                    labeledField("GGUF 文件名", placeholder: "Qwen3-8B-Q4_K_M.gguf", text: $customFile, mono: true)
                }
                labeledField("或直接填写 HTTPS 下载地址（可选）", placeholder: "https://modelscope.cn/models/.../model.gguf", text: $customURL, mono: true)
                HStack(spacing: 10) {
                    labeledField("显示名称（可选）", placeholder: "留空使用文件名", text: $customName)
                    labeledField("SHA-256 校验和（可选）", placeholder: "64 位十六进制", text: $customSHA, mono: true)
                }
                if let customError {
                    Text(customError)
                        .font(.system(size: 11.5))
                        .foregroundColor(MakoPalette.dangerText)
                }
                HStack {
                    Text("仅支持 .gguf 文件，将保存至上方所选存储位置。")
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                    Spacer()
                    Button("开始下载") {
                        Task { await startCustomDownload() }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(startingID == "__custom__")
                }
            }
            .padding(14)
            .background(MakoPalette.panel)
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
            .cornerRadius(9)
        }
    }

    private func syncDefaults() {
        guard let st = store.hubState else { return }
        if selectedDir.isEmpty || !st.volumes.contains(where: { $0.path == selectedDir }) {
            selectedDir = st.volumes.first?.path ?? ""
        }
        if !didSyncMirror && !st.mirror.isEmpty {
            selectedMirror = st.mirror
            didSyncMirror = true
        }
    }

    private func registerAndSelectDir(_ path: String, clearInput: Bool) async {
        dirError = nil
        isAddingDir = true
        defer { isAddingDir = false }
        do {
            let added = try await store.addHubDir(path)
            selectedDir = added
            if clearInput { customDirInput = "" }
            store.showToast("已切换模型存储目录")
        } catch {
            dirError = error.localizedDescription
        }
    }

    private func catalogRow(_ item: HubCatalogItem) -> some View {
        let jobs = store.hubState?.jobs ?? []
        let activeJob = jobs.first { $0.filename == item.filename && $0.state == "running" }
        let doneJob = jobs.first { $0.filename == item.filename && $0.state == "done" }
        let btnTitle = activeJob != nil ? "下载中…" : (doneJob != nil ? "重新下载" : "下载")
        let activeRepo = item.repo(forMirror: selectedMirror)

        return HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text(item.name)
                        .font(.system(size: 13.5, weight: .semibold))
                    MakoTag(text: item.params)
                    MakoTag(text: item.quant)
                    MakoTag(text: "约 \(MakoFormat.bytes(Double(item.estBytes)))")
                    MakoTag(text: "建议 \(item.minRAMGiB) GB 内存")
                    if item.recommendedExternal {
                        MakoTag(text: "外置盘推荐", tone: .warning)
                    }
                }
                Text(item.summary)
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text("\(activeRepo) / \(item.filename)")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.85))
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            Spacer(minLength: 8)
            Button(btnTitle) {
                Task {
                    dirError = nil
                    startingID = item.id
                    defer { startingID = nil }
                    do {
                        _ = try await store.startHubDownload(
                            hfRepo: activeRepo,
                            filename: item.filename,
                            mirror: selectedMirror,
                            targetDir: selectedDir,
                            displayName: item.name
                        )
                        store.showToast("已开始下载 \(item.name)")
                    } catch {
                        dirError = error.localizedDescription
                    }
                }
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(activeJob != nil || startingID == item.id)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
    }

    private func jobCard(_ job: HubJobItem) -> some View {
        let tone: MakoTagTone = {
            switch job.state {
            case "done": return .success
            case "error": return .danger
            default: return .neutral
            }
        }()
        let stateLabel: String = {
            switch job.state {
            case "running": return "下载中"
            case "paused": return "已暂停"
            case "done": return "已完成"
            case "error": return "失败"
            case "cancelled": return "已取消"
            default: return job.state
            }
        }()

        return VStack(alignment: .leading, spacing: 7) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(job.name.isEmpty ? job.filename : job.name)
                            .font(.system(size: 13, weight: .medium))
                        MakoTag(text: stateLabel, tone: tone)
                        if let conns = job.connections, conns > 1 {
                            MakoTag(text: "\(conns) 并发连接", tone: .info)
                        }
                        if job.external { MakoTag(text: "外置盘") }
                    }
                    Text(job.outputPath)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer()
                HStack(spacing: 6) {
                    if job.state == "running" {
                        Button("暂停") {
                            Task { try? await store.cancelHubJob(id: job.id, deletePart: false) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        Button("取消") {
                            Task { try? await store.cancelHubJob(id: job.id, deletePart: true) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } else if job.state == "paused" || job.state == "error" {
                        Button("继续") {
                            Task {
                                _ = try? await store.startHubDownload(
                                    url: (job.hfRepo ?? "").isEmpty ? job.url : "",
                                    hfRepo: job.hfRepo ?? "",
                                    filename: job.filename,
                                    mirror: job.mirror ?? selectedMirror,
                                    targetDir: job.targetDir,
                                    sha256: job.sha256,
                                    displayName: job.name
                                )
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        Button("取消") {
                            Task { try? await store.cancelHubJob(id: job.id, deletePart: true) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } else {
                        Button("清除") {
                            Task { try? await store.cancelHubJob(id: job.id, deletePart: true) }
                        }
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                    }
                }
            }
            if job.state == "running" || job.state == "paused" {
                ProgressView(value: job.progressRatio)
                    .progressViewStyle(.linear)
            }
            HStack {
                let pct = job.totalBytes > 0 ? " (\(Int(job.progressRatio * 100))%)" : ""
                Text("\(MakoFormat.bytes(Double(job.downloadedBytes))) / \(MakoFormat.bytes(Double(job.totalBytes)))\(pct)")
                Spacer()
                if job.state == "running" {
                    Text(MakoFormat.speed(Double(job.speedBPS)))
                }
            }
            .font(.system(size: 11, design: .monospaced))
            .foregroundColor(.secondary)

            if let err = job.error, !err.isEmpty {
                Text(err)
                    .font(.system(size: 11.5))
                    .foregroundColor(MakoPalette.dangerText)
            }
        }
        .padding(12)
        .background(MakoPalette.canvas)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
        .cornerRadius(8)
    }

    private func startCustomDownload() async {
        let u = customURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let r = customRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        let f = customFile.trimmingCharacters(in: .whitespacesAndNewlines)
        if u.isEmpty && (r.isEmpty || f.isEmpty) {
            customError = "请填写 HTTPS 下载地址，或同时填写模型仓库与 GGUF 文件名。"
            return
        }
        customError = nil
        startingID = "__custom__"
        defer { startingID = nil }
        do {
            _ = try await store.startHubDownload(
                url: u,
                hfRepo: r,
                filename: f,
                mirror: selectedMirror,
                targetDir: selectedDir,
                sha256: customSHA.trimmingCharacters(in: .whitespacesAndNewlines),
                displayName: customName.trimmingCharacters(in: .whitespacesAndNewlines)
            )
            customRepo = ""
            customFile = ""
            customURL = ""
            customName = ""
            customSHA = ""
            store.showToast("已开始下载自定义模型")
        } catch {
            customError = error.localizedDescription
        }
    }

    private func labeledField(_ title: String, placeholder: String, text: Binding<String>, mono: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: 11.5, weight: .medium))
            TextField(placeholder, text: text)
                .textFieldStyle(.roundedBorder)
                .font(mono ? .system(size: 12, design: .monospaced) : .system(size: 12.5))
        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: - 2. Account Editor Sheet

struct AccountEditorSheet: View {
    @ObservedObject var store: MakoStore
    let existing: AccountItem?
    @Environment(\.dismiss) private var dismiss

    @State private var presetID: String = "bailian"
    @State private var previousPresetURL: String = ""
    @State private var provider: String = "百炼"
    @State private var name: String = ""
    @State private var baseURL: String = ""
    @State private var apiKey: String = ""
    @State private var showKey: Bool = false
    @State private var slug: String = ""
    @State private var proto: String = "openai"
    @State private var enabled: Bool = true
    @State private var errorMessage: String?
    @State private var saving = false

    private var currentPreset: ProviderPresetItem? {
        store.presets.first { $0.id == presetID }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("PROVIDER CONNECTION")
                        .font(.system(size: 10, design: .monospaced))
                        .tracking(1.2)
                        .foregroundColor(.secondary)
                    Text(existing == nil ? "添加厂商连接" : "编辑厂商连接")
                        .font(.system(size: 18, weight: .semibold))
                }
                Spacer()
                Button { dismiss() } label: { Image(systemName: "xmark") }
                    .buttonStyle(.borderless)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("厂商模板").font(.system(size: 12, weight: .medium))
                        Picker("厂商模板", selection: $presetID) {
                            ForEach(store.presets) { p in
                                Text("\(p.group) · \(p.label)").tag(p.id)
                            }
                        }
                        .labelsHidden()
                        .onChange(of: presetID) { newID in
                            if let p = store.presets.first(where: { $0.id == newID }) {
                                let norm: (String) -> String = { $0.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "/+$", with: "", options: .regularExpression) }
                                provider = p.name
                                // Preserve user's dedicated workspace/proxy URL unless it matched the previous preset default.
                                if norm(baseURL).isEmpty || norm(baseURL) == norm(previousPresetURL) {
                                    baseURL = p.url
                                }
                                previousPresetURL = p.url
                                proto = p.protocol
                            }
                        }
                        if let hint = currentPreset?.hint, !hint.isEmpty {
                            Text(hint).font(.system(size: 11)).foregroundColor(.secondary)
                        }
                    }

                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 5) {
                            Text("厂商名称").font(.system(size: 12, weight: .medium))
                            TextField("例如：百炼", text: $provider).textFieldStyle(.roundedBorder)
                        }
                        VStack(alignment: .leading, spacing: 5) {
                            Text("连接名称").font(.system(size: 12, weight: .medium))
                            TextField("例如：个人开发", text: $name).textFieldStyle(.roundedBorder)
                        }
                    }

                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text("Base URL（可修改）").font(.system(size: 12, weight: .medium))
                            Spacer()
                            if let url = currentPreset?.url, !url.isEmpty, url != baseURL {
                                Button("恢复模板地址") { baseURL = url }
                                    .font(.system(size: 11))
                                    .buttonStyle(.borderless)
                            }
                        }
                        TextField("https://…/v1", text: $baseURL)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 12, design: .monospaced))
                    }

                    VStack(alignment: .leading, spacing: 5) {
                        Text(existing == nil ? "API Key" : "替换 API Key（留空保留已有）")
                            .font(.system(size: 12, weight: .medium))
                        HStack(spacing: 6) {
                            if showKey {
                                TextField(existing == nil ? "粘贴此项目的 API Key" : "留空保留已有 Key", text: $apiKey)
                                    .textFieldStyle(.roundedBorder)
                                    .font(.system(size: 12, design: .monospaced))
                            } else {
                                SecureField(existing == nil ? "粘贴此项目的 API Key" : "留空保留已有 Key", text: $apiKey)
                                    .textFieldStyle(.roundedBorder)
                            }
                            Button { showKey.toggle() } label: {
                                Image(systemName: showKey ? "eye.slash" : "eye")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                        Text("通过 macOS 钥匙串中的主密钥加密保存。").font(.system(size: 11)).foregroundColor(.secondary)
                    }

                    DisclosureGroup("更多设置") {
                        VStack(alignment: .leading, spacing: 10) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("模型别名前缀（可选）").font(.system(size: 12, weight: .medium))
                                TextField("留空自动生成", text: $slug).textFieldStyle(.roundedBorder)
                            }
                            VStack(alignment: .leading, spacing: 4) {
                                Text("接口协议").font(.system(size: 12, weight: .medium))
                                Picker("接口协议", selection: $proto) {
                                    Text("OpenAI 兼容").tag("openai")
                                    Text("Anthropic 原生").tag("anthropic")
                                }
                                .labelsHidden()
                                .pickerStyle(.segmented)
                            }
                        }
                        .padding(.top, 8)
                    }
                    .font(.system(size: 12))

                    Toggle("启用此连接", isOn: $enabled)
                        .font(.system(size: 12.5))

                    if let errorMessage {
                        Text(errorMessage)
                            .font(.system(size: 12))
                            .foregroundColor(MakoPalette.dangerText)
                            .padding(9)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(MakoPalette.dangerText.opacity(0.09))
                            .cornerRadius(6)
                    }
                }
                .padding(22)
            }

            Divider()

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button(saving ? "正在保存…" : (existing == nil ? "保存并获取模型" : "保存")) {
                    Task { await submit() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(saving)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 520, height: 530)
        .onAppear {
            if let a = existing {
                let matched = store.presets.first(where: { $0.id == a.presetID })
                    ?? store.presets.first(where: { $0.name == a.provider && $0.protocol == a.protocol })
                    ?? store.presets.first
                presetID = matched?.id ?? ""
                previousPresetURL = matched?.url ?? ""
                provider = a.provider
                name = a.name
                baseURL = a.baseURL
                slug = a.slug
                proto = a.protocol
                enabled = a.enabled
            } else if let first = store.presets.first(where: { $0.id == "bailian" }) ?? store.presets.first {
                presetID = first.id
                previousPresetURL = first.url
                provider = first.name
                baseURL = first.url
                proto = first.protocol
            }
        }
    }

    private func submit() async {
        let cleanSlug = slug.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !cleanSlug.isEmpty {
            let validSlug = cleanSlug.range(of: "^[a-z0-9][a-z0-9_-]{0,47}$", options: .regularExpression) != nil
            if !validSlug {
                errorMessage = "模型别名前缀请使用字母、数字、短横线或下划线，最长 48 字符；也可留空自动生成。"
                return
            }
        }
        errorMessage = nil
        saving = true
        defer { saving = false }
        do {
            let saved = try await store.saveAccount(
                id: existing?.id,
                presetID: presetID,
                provider: provider.trimmingCharacters(in: .whitespacesAndNewlines),
                name: name.trimmingCharacters(in: .whitespacesAndNewlines),
                slug: cleanSlug,
                baseURL: baseURL.trimmingCharacters(in: .whitespacesAndNewlines),
                protocolName: proto,
                key: apiKey,
                enabled: enabled
            )
            if existing == nil {
                store.activeSheet = .pickModels(accountID: saved.id)
            } else {
                dismiss()
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

// MARK: - 3. Upstream Model Picker Sheet

struct ModelPickerSheet: View {
    @ObservedObject var store: MakoStore
    @State var accountID: String
    @Environment(\.dismiss) private var dismiss

    @State private var models: [ModelChoiceItem] = []
    @State private var selectedIDs: Set<String> = []
    @State private var searchText = ""
    @State private var loading = false
    @State private var importing = false
    @State private var infoMessage: String?
    @State private var errorMessage: String?

    private var existingModels: Set<String> {
        Set(store.routes.filter { $0.accountID == accountID }.map { $0.model })
    }

    private var filtered: [ModelChoiceItem] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return models }
        return models.filter { $0.id.lowercased().contains(q) || $0.name.lowercased().contains(q) }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("SELECT PROVIDER MODELS")
                        .font(.system(size: 10, design: .monospaced))
                        .tracking(1.2)
                        .foregroundColor(.secondary)
                    Text("从厂商选择模型")
                        .font(.system(size: 18, weight: .semibold))
                }
                Spacer()
                Button { dismiss() } label: { Image(systemName: "xmark") }
                    .buttonStyle(.borderless)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 10) {
                    Picker("厂商连接", selection: $accountID) {
                        ForEach(store.accounts) { a in
                            Text("\(a.provider) / \(a.name)").tag(a.id)
                        }
                    }
                    .onChange(of: accountID) { _ in Task { await loadModels() } }

                    Button {
                        Task { await loadModels() }
                    } label: {
                        Label("重新获取", systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(loading)
                }

                TextField("搜索模型名称或 ID…", text: $searchText)
                    .textFieldStyle(.roundedBorder)

                let eligibleVisible = filtered.filter { !existingModels.contains($0.id) }
                let allVisibleSelected = !eligibleVisible.isEmpty && eligibleVisible.allSatisfy { selectedIDs.contains($0.id) }
                HStack {
                    Toggle("选择当前筛选结果", isOn: Binding(
                        get: { allVisibleSelected },
                        set: { checked in
                            if !checked {
                                for m in eligibleVisible { selectedIDs.remove(m.id) }
                            } else {
                                var limited = false
                                for m in eligibleVisible {
                                    if selectedIDs.count < 500 {
                                        selectedIDs.insert(m.id)
                                    } else {
                                        limited = true
                                    }
                                }
                                if limited { store.showToast("一次最多选择 500 个模型") }
                            }
                        }
                    ))
                    .font(.system(size: 11.5))
                    .disabled(loading || importing || eligibleVisible.isEmpty)

                    Spacer()
                    Text("已选择 \(selectedIDs.count) 个 · 共 \(models.count) 个模型")
                        .font(.system(size: 11.5))
                        .foregroundColor(.secondary)
                }

                if let errorMessage {
                    Text(errorMessage)
                        .font(.system(size: 11.5))
                        .foregroundColor(MakoPalette.dangerText)
                }
                if let infoMessage {
                    Text(infoMessage)
                        .font(.system(size: 11.5))
                        .foregroundColor(MakoPalette.warningText)
                }

                ScrollView {
                    if loading {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small)
                            Text("正在获取模型列表…").font(.system(size: 12)).foregroundColor(.secondary)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(36)
                    } else if filtered.isEmpty {
                        Text("暂无可选模型，可点击左下角「手动添加模型」。")
                            .font(.system(size: 12))
                            .foregroundColor(.secondary)
                            .frame(maxWidth: .infinity)
                            .padding(36)
                    } else {
                        LazyVStack(spacing: 0) {
                            ForEach(filtered) { item in
                                let already = existingModels.contains(item.id)
                                let checked = already || selectedIDs.contains(item.id)
                                HStack(spacing: 10) {
                                    Toggle("", isOn: Binding(
                                        get: { checked },
                                        set: { val in
                                            guard !already else { return }
                                            if val {
                                                if selectedIDs.count >= 500 {
                                                    store.showToast("一次最多选择 500 个模型")
                                                } else {
                                                    selectedIDs.insert(item.id)
                                                }
                                            } else {
                                                selectedIDs.remove(item.id)
                                            }
                                        }
                                    ))
                                    .labelsHidden()
                                    .disabled(already)

                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(item.name.isEmpty ? item.id : item.name)
                                            .font(.system(size: 12.5, weight: .medium))
                                        Text(item.id)
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundColor(.secondary)
                                    }
                                    Spacer()
                                    if already {
                                        MakoTag(text: "已添加", tone: .success)
                                    }
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 9)
                                Divider()
                            }
                        }
                    }
                }
                .background(MakoPalette.panel)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                .cornerRadius(8)
            }
            .padding(20)

            Divider()

            HStack {
                Button("手动添加模型") {
                    store.activeSheet = .addRoute(accountID: accountID)
                }
                .buttonStyle(.borderless)
                Spacer()
                Button("稍后再选") { dismiss() }
                Button(importing ? "添加中…" : "添加所选模型 (\(selectedIDs.count))") {
                    Task { await importSelected() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(selectedIDs.isEmpty || importing)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 620, height: 540)
        .onAppear { Task { await loadModels() } }
    }

    private func loadModels() async {
        loading = true
        errorMessage = nil
        infoMessage = nil
        selectedIDs.removeAll()
        defer { loading = false }
        do {
            let res = try await store.discoverModels(accountID: accountID)
            models = res.data ?? []
            if let warn = res.warning, !warn.isEmpty {
                infoMessage = warn
            }
        } catch {
            errorMessage = error.localizedDescription
            models = []
        }
    }

    private func importSelected() async {
        importing = true
        defer { importing = false }
        let choices = models.filter { selectedIDs.contains($0.id) }
        do {
            let res = try await store.importModels(accountID: accountID, choices: choices)
            store.section = .models
            let skippedText = res.skipped > 0 ? "，\(res.skipped) 个已存在" : ""
            store.showToast("已添加 \(res.added) 个模型\(skippedText)")
            dismiss()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

// MARK: - 4. Manual Route Editor Sheet

struct RouteEditorSheet: View {
    @ObservedObject var store: MakoStore
    let existing: RouteItem?
    let presetAccountID: String?
    @Environment(\.dismiss) private var dismiss

    @State private var accountID = ""
    @State private var model = ""
    @State private var name = ""
    @State private var alias = ""
    @State private var manualAliasEdited = false
    @State private var enabled = true
    @State private var errorMessage: String?
    @State private var saving = false

    private func suggestAliasIfNeeded() {
        guard existing == nil, !manualAliasEdited else { return }
        let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let acct = store.account(for: accountID) else {
            alias = ""
            return
        }
        let pAlias = store.presets.first(where: { $0.name == acct.provider })?.alias ?? "custom"
        let cleanModel = trimmed.replacingOccurrences(of: "[^A-Za-z0-9_./:-]", with: "-", options: .regularExpression)
        alias = "\(pAlias)/\(acct.slug)/\(cleanModel)"
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(existing == nil ? "手动添加模型" : "编辑模型")
                    .font(.system(size: 17, weight: .semibold))
                Spacer()
                Button { dismiss() } label: { Image(systemName: "xmark") }.buttonStyle(.borderless)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("厂商连接").font(.system(size: 12, weight: .medium))
                    Picker("厂商连接", selection: $accountID) {
                        ForEach(store.accounts) { a in
                            Text("\(a.provider) / \(a.name)").tag(a.id)
                        }
                    }
                    .labelsHidden()
                    .onChange(of: accountID) { _ in suggestAliasIfNeeded() }
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("上游模型 ID").font(.system(size: 12, weight: .medium))
                    TextField("例如 deepseek-v3.2", text: $model)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12, design: .monospaced))
                        .onChange(of: model) { _ in suggestAliasIfNeeded() }
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("显示名称（可选）").font(.system(size: 12, weight: .medium))
                    TextField("留空使用上游模型 ID", text: $name).textFieldStyle(.roundedBorder)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("本地模型别名").font(.system(size: 12, weight: .medium))
                    TextField("bailian/project-1/deepseek", text: Binding(
                        get: { alias },
                        set: { newVal in
                            manualAliasEdited = true
                            alias = newVal
                        }
                    ))
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))
                }
                Toggle("启用此模型", isOn: $enabled).font(.system(size: 12.5))
                if let errorMessage {
                    Text(errorMessage).font(.system(size: 12)).foregroundColor(MakoPalette.dangerText)
                }
                Spacer()
            }
            .padding(22)

            Divider()

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button(saving ? "保存中…" : "保存") {
                    Task { await save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(saving)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 480, height: 420)
        .onAppear {
            if let r = existing {
                accountID = r.accountID
                model = r.model
                name = r.name
                alias = r.alias
                enabled = r.enabled
            } else {
                accountID = presetAccountID ?? store.accounts.first?.id ?? ""
            }
        }
    }

    private func save() async {
        errorMessage = nil
        saving = true
        defer { saving = false }
        do {
            _ = try await store.saveRoute(
                id: existing?.id,
                accountID: accountID,
                model: model.trimmingCharacters(in: .whitespacesAndNewlines),
                name: name.trimmingCharacters(in: .whitespacesAndNewlines),
                alias: alias.trimmingCharacters(in: .whitespacesAndNewlines),
                enabled: enabled
            )
            dismiss()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

// MARK: - 5. Pricing Sheet

struct PricingSheet: View {
    @ObservedObject var store: MakoStore
    let initialAlias: String?
    @Environment(\.dismiss) private var dismiss

    @State private var alias = ""
    @State private var currency = "CNY"
    @State private var inputPrice = ""
    @State private var outputPrice = ""
    @State private var cacheReadPrice = ""
    @State private var cacheWritePrice = ""
    @State private var errorMessage: String?
    @State private var saving = false

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("模型单价（每百万 Token）").font(.system(size: 17, weight: .semibold))
                Spacer()
                Button { dismiss() } label: { Image(systemName: "xmark") }.buttonStyle(.borderless)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                Picker("模型", selection: $alias) {
                    ForEach(store.routes) { r in
                        let a = store.account(for: r.accountID)
                        Text("\(a?.provider ?? "") / \(a?.name ?? "") · \(r.name.isEmpty ? r.model : r.name)").tag(r.alias)
                    }
                }
                .onChange(of: alias) { _ in fillRule() }

                Picker("币种", selection: $currency) {
                    Text("CNY · 人民币").tag("CNY")
                    Text("USD · 美元").tag("USD")
                }
                .pickerStyle(.segmented)

                HStack(spacing: 12) {
                    numField("输入单价", text: $inputPrice)
                    numField("输出单价", text: $outputPrice)
                }
                HStack(spacing: 12) {
                    numField("缓存读取（可选）", text: $cacheReadPrice)
                    numField("缓存写入（可选）", text: $cacheWritePrice)
                }
                if let errorMessage {
                    Text(errorMessage).font(.system(size: 12)).foregroundColor(MakoPalette.dangerText)
                }
                Spacer()
            }
            .padding(22)

            Divider()

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button(saving ? "保存中…" : "保存单价") {
                    Task { await save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(saving)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 480, height: 370)
        .onAppear {
            alias = initialAlias ?? store.routes.first?.alias ?? ""
            fillRule()
        }
    }

    private func numField(_ title: String, text: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.system(size: 12, weight: .medium))
            TextField("0", text: text).textFieldStyle(.roundedBorder)
        }
        .frame(maxWidth: .infinity)
    }

    private func fillRule() {
        guard let r = store.routes.first(where: { $0.alias == alias }),
              let rule = store.prices.first(where: { $0.accountID == r.accountID && $0.model == r.model }) else {
            inputPrice = ""; outputPrice = ""; cacheReadPrice = ""; cacheWritePrice = ""
            return
        }
        currency = rule.currency
        inputPrice = String(rule.input)
        outputPrice = String(rule.output)
        cacheReadPrice = rule.cacheRead.map { String($0) } ?? ""
        cacheWritePrice = rule.cacheWrite.map { String($0) } ?? ""
    }

    private func save() async {
        guard let inp = Double(inputPrice), let out = Double(outputPrice) else {
            errorMessage = "请填写有效的输入与输出单价（免费可填 0）"
            return
        }
        errorMessage = nil
        saving = true
        defer { saving = false }
        do {
            try await store.savePrice(
                alias: alias,
                currency: currency,
                input: inp,
                output: out,
                cacheRead: Double(cacheReadPrice),
                cacheWrite: Double(cacheWritePrice)
            )
            dismiss()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

// MARK: - 6. MoE Slim Sheet

struct MoESlimSheet: View {
    @ObservedObject var store: MakoStore
    let modelID: String
    @Environment(\.dismiss) private var dismiss

    @State private var keepRatio: Double = 0.625
    @State private var externalPLE = true
    @State private var originalFileSizeLabel: String = "—"
    @State private var job: NativePruneJobItem?
    @State private var statusMessage: String?
    @State private var busy = false
    @State private var pollTask: Task<Void, Never>?

    var body: some View {
        let slim = store.slimProfiles[modelID] ?? store.nativeStatus?.status?.slim
        let est = slim.map { MakoSlimEstimator.estimate(slim: $0, keepRatio: keepRatio, externalPLE: externalPLE) }
        let extEst = slim.map { MakoSlimEstimator.estimate(slim: $0, keepRatio: keepRatio, externalPLE: true) }
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("DOMAIN EXPERT PRUNING")
                        .font(.system(size: 10, design: .monospaced))
                        .tracking(1.2)
                        .foregroundColor(.secondary)
                    Text("生成专属精简版")
                        .font(.system(size: 18, weight: .semibold))
                }
                Spacer()
                Button { dismiss() } label: { Image(systemName: "xmark") }
                    .buttonStyle(.borderless)
                    .disabled(job?.state == "running")
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            VStack(alignment: .leading, spacing: 14) {
                Text(modelID)
                    .font(.system(size: 12.5, weight: .semibold, design: .monospaced))

                Text("基于已观测的 \(slim?.observedTokens ?? 0) 个本地推理 Token 路由热度，生成独立精简 GGUF 文件（原模型不受影响）。")
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)

                Picker("精简档位", selection: $keepRatio) {
                    Text("均衡高保真（推荐 · 保留 62.5%）").tag(0.625)
                    Text("紧凑省显存（保留 50%，适合固定用途）").tag(0.5)
                    Text("高保真（保留 75%）").tag(0.75)
                }
                .disabled(job?.state == "running")

                Toggle(
                    "共享原模型词表（\(extEst?.fileLabel == "—" || extEst == nil ? "节省磁盘空间" : "仅占约 \(extEst!.fileLabel) 空间")，推荐）",
                    isOn: $externalPLE
                )
                .font(.system(size: 12.5))
                .disabled(job?.state == "running")

                if externalPLE {
                    Text("使用共享词表精简版时，原模型文件需保留在原位置。")
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                }

                if let slim, let est {
                    MakoCard(padding: 12) {
                        VStack(spacing: 8) {
                            HStack {
                                Text("对比项").frame(maxWidth: .infinity, alignment: .leading)
                                Text("原模型").frame(width: 90, alignment: .trailing)
                                Text("精简版（预计）").frame(width: 110, alignment: .trailing)
                            }
                            .font(.system(size: 11, weight: .medium))
                            .foregroundColor(.secondary)
                            Divider()
                            HStack {
                                Text("运行显存").frame(maxWidth: .infinity, alignment: .leading)
                                Text(MakoFormat.bytes(Double(slim.currentGPUBytes ?? 0))).frame(width: 90, alignment: .trailing)
                                Text(est.gpuLabel).fontWeight(.semibold).frame(width: 110, alignment: .trailing)
                            }
                            .font(.system(size: 12, design: .monospaced))
                            Divider()
                            HStack {
                                Text("文件体积").frame(maxWidth: .infinity, alignment: .leading)
                                Text(originalFileSizeLabel).frame(width: 90, alignment: .trailing)
                                Text(est.fileLabel).fontWeight(.semibold).frame(width: 110, alignment: .trailing)
                            }
                            .font(.system(size: 12, design: .monospaced))
                        }
                    }
                }

                if let j = job, j.state == "running" {
                    ProgressView(value: min(1, max(0, j.progress ?? 0)))
                        .progressViewStyle(.linear)
                }
                if let statusMessage {
                    Text(statusMessage)
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                }
                Spacer()
            }
            .padding(22)

            Divider()

            HStack {
                Spacer()
                if job?.state == "running" {
                    Button("取消生成") {
                        Task {
                            let _: NativePruneJobItem? = try? await store.apiRequest("native/prune", method: "DELETE")
                            statusMessage = "正在取消…"
                        }
                    }
                    .buttonStyle(.bordered)
                } else {
                    Button("关闭") { dismiss() }
                    Button(busy ? "准备中…" : "生成精简版") {
                        Task { await startPrune() }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(busy)
                }
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 520, height: 455)
        .onAppear {
            Task {
                let locals = await store.fetchNativeModelsSnapshot()
                if let src = locals.first(where: { $0.id == modelID }), let sz = src.sizeBytes, sz > 0 {
                    originalFileSizeLabel = MakoFormat.bytes(Double(sz))
                }
            }
        }
        .onDisappear { pollTask?.cancel() }
    }

    private func startPrune() async {
        busy = true
        statusMessage = "正在启动精简任务…"
        defer { busy = false }
        do {
            let started: NativePruneJobItem = try await store.apiRequest(
                "native/prune",
                method: "POST",
                jsonBody: [
                    "model": modelID,
                    "keep_ratio": keepRatio,
                    "external_ple": externalPLE,
                    "output_name": "",
                ]
            )
            job = started
            pollTask?.cancel()
            pollTask = Task {
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                    guard !Task.isCancelled else { return }
                    if let cur: NativePruneJobItem = try? await store.apiRequest("native/prune", method: "GET") {
                        job = cur
                        if cur.state == "done" {
                            store.showToast("精简版已加入模型库")
                            store.postBackgroundNotification(title: "MoE 精简版已生成", body: "\(cur.outputModelID ?? modelID) 已自动加入模型库。")
                            await store.refreshAll()
                            dismiss()
                            return
                        } else if cur.state != "running" {
                            statusMessage = cur.error ?? "任务已结束（\(cur.state ?? "")）"
                            return
                        } else {
                            statusMessage = "正在生成 · \(Int((cur.progress ?? 0) * 100))%"
                        }
                    }
                }
            }
        } catch {
            statusMessage = error.localizedDescription
        }
    }
}

// MARK: - 7. Software Update Sheet

struct UpdateSheet: View {
    @ObservedObject var store: MakoStore
    @Environment(\.dismiss) private var dismiss

    private var upd: UpdateStateResponse? { store.updateState }

    private var stateLabel: (text: String, tone: MakoTagTone) {
        switch upd?.state ?? "idle" {
        case "checking": return ("正在检查", .neutral)
        case "up_to_date": return ("已是最新版本", .success)
        case "available": return ("有可用更新", .neutral)
        case "downloading": return ("下载中", .neutral)
        case "verifying": return ("校验中", .neutral)
        case "ready": return ("已校验就绪", .success)
        case "installing": return ("正在安装", .neutral)
        case "error": return ("检查或更新失败", .danger)
        default: return ("未检查", .neutral)
        }
    }

    var body: some View {
        let curVer = upd?.currentVersion ?? store.appState?.version ?? "0.6.0"
        let state = upd?.state ?? "idle"
        let rel = upd?.release
        let hasDigest = !(rel?.sha256 ?? "").isEmpty
        let hasAsset = !(rel?.assetURL ?? "").isEmpty
        let canAutoDownload = hasDigest && hasAsset
        let canInstall = upd?.canInstallInPlace ?? false

        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("SOFTWARE UPDATE")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .tracking(1.2)
                        .foregroundColor(.secondary)
                    Text("检查 Mako 更新")
                        .font(.system(size: 18, weight: .semibold))
                }
                Spacer()
                Button { dismiss() } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 13, weight: .medium))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.borderless)
                .disabled(state == "installing")
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Version summary card
                    MakoCard(padding: 14) {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(alignment: .center) {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text("当前版本")
                                        .font(.system(size: 11))
                                        .foregroundColor(.secondary)
                                    Text("v\(curVer)")
                                        .font(.system(size: 17, weight: .semibold, design: .monospaced))
                                }
                                if let rel, !rel.version.isEmpty {
                                    Image(systemName: "arrow.right")
                                        .font(.system(size: 12))
                                        .foregroundColor(.secondary)
                                        .padding(.horizontal, 12)
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("最新版本")
                                            .font(.system(size: 11))
                                            .foregroundColor(.secondary)
                                        Text("v\(rel.version)")
                                            .font(.system(size: 17, weight: .semibold, design: .monospaced))
                                    }
                                }
                                Spacer()
                                MakoTag(text: stateLabel.text, tone: stateLabel.tone)
                            }

                            if let checkedAt = upd?.lastCheckedAt, !checkedAt.isEmpty {
                                let formatted = MakoFormat.shortTime(checkedAt)
                                Text("上次检查：\(formatted.date) \(formatted.time)")
                                    .font(.system(size: 11))
                                    .foregroundColor(.secondary)
                            }
                        }
                    }

                    // Auto-check toggle (zero telemetry)
                    Toggle(
                        "启动时自动检查更新（仅查询 GitHub Release 版本，不上传任何本机数据）",
                        isOn: Binding(
                            get: { upd?.autoCheck ?? true },
                            set: { val in Task { await store.saveUpdatePrefs(autoCheck: val) } }
                        )
                    )
                    .font(.system(size: 12))
                    .disabled(state == "installing")

                    // Download / Verifying progress card
                    if state == "downloading" || state == "verifying" || state == "ready" {
                        MakoCard(padding: 14) {
                            VStack(alignment: .leading, spacing: 8) {
                                if state == "downloading" {
                                    let done = Double(upd?.downloadedBytes ?? 0)
                                    let total = Double(upd?.totalBytes ?? rel?.assetSize ?? 0)
                                    let ratio = upd?.progressRatio ?? 0
                                    HStack {
                                        Text("正在下载安装包")
                                            .font(.system(size: 12.5, weight: .medium))
                                        Spacer()
                                        if total > 0 {
                                            Text("\(Int(ratio * 100))%")
                                                .font(.system(size: 11.5, design: .monospaced))
                                                .foregroundColor(.secondary)
                                        }
                                    }
                                    if total > 0 {
                                        ProgressView(value: ratio)
                                            .progressViewStyle(.linear)
                                    } else {
                                        ProgressView()
                                            .progressViewStyle(.linear)
                                    }
                                    HStack {
                                        Text("\(MakoFormat.bytes(done)) / \(total > 0 ? MakoFormat.bytes(total) : "未知")")
                                        Spacer()
                                        Text(MakoFormat.speed(Double(upd?.speedBPS ?? 0)))
                                    }
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundColor(.secondary)
                                } else if state == "verifying" {
                                    HStack(spacing: 8) {
                                        ProgressView().controlSize(.small)
                                        Text("正在验证 SHA-256 摘要、代码签名与新版本服务自检…")
                                            .font(.system(size: 12, weight: .medium))
                                    }
                                } else if state == "ready" {
                                    HStack(spacing: 7) {
                                        Image(systemName: "checkmark.seal")
                                            .foregroundColor(MakoPalette.successText)
                                        Text("安装包已通过完整性与代码签名校验，可立即替换并重启。")
                                            .font(.system(size: 12, weight: .medium))
                                    }
                                }

                                if let sha = rel?.sha256, !sha.isEmpty {
                                    HStack(spacing: 6) {
                                        Text("SHA-256")
                                            .font(.system(size: 10.5, weight: .medium))
                                            .foregroundColor(.secondary)
                                        Text(sha)
                                            .font(.system(size: 10.5, design: .monospaced))
                                            .foregroundColor(.secondary)
                                            .lineLimit(1)
                                            .truncationMode(.middle)
                                            .textSelection(.enabled)
                                    }
                                }
                            }
                        }
                    } else if let sha = rel?.sha256, !sha.isEmpty, state == "available" {
                        HStack(spacing: 6) {
                            Text("SHA-256")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundColor(.secondary)
                            Text(sha)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundColor(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                            Spacer()
                            if let sz = rel?.assetSize, sz > 0 {
                                Text(MakoFormat.bytes(Double(sz)))
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(MakoPalette.canvas)
                        .overlay(RoundedRectangle(cornerRadius: 7).stroke(MakoPalette.border, lineWidth: 1))
                        .cornerRadius(7)
                    }

                    // Release notes
                    if let notes = rel?.notes?.trimmingCharacters(in: .whitespacesAndNewlines), !notes.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("更新说明")
                                .font(.system(size: 12, weight: .semibold))
                            ScrollView {
                                Text(notes)
                                    .font(.system(size: 12))
                                    .foregroundColor(.primary)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .textSelection(.enabled)
                                    .padding(11)
                            }
                            .frame(minHeight: 90, maxHeight: 170)
                            .background(MakoPalette.canvas)
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                            .cornerRadius(8)
                        }
                    }

                    // Missing digest fallback banner
                    if state == "available" && !canAutoDownload {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("此版本缺少可供应用内校验的 SHA-256 摘要或对应架构安装包，已禁用自动下载。")
                                .font(.system(size: 11.5))
                                .foregroundColor(MakoPalette.warningText)
                            if let urlStr = rel?.releaseURL, let url = URL(string: urlStr) {
                                Button("在浏览器中打开 GitHub Release") {
                                    NSWorkspace.shared.open(url)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(MakoPalette.warningText.opacity(0.08))
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.warningText.opacity(0.25), lineWidth: 1))
                        .cornerRadius(8)
                    }

                    // Read-only / non-inplace install hint
                    if !canInstall, let hint = upd?.installHint, !hint.isEmpty,
                       ["available", "downloading", "verifying", "ready"].contains(state) {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(alignment: .top, spacing: 6) {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 12))
                                    .foregroundColor(MakoPalette.warningText)
                                Text(hint)
                                    .font(.system(size: 11.5))
                                    .foregroundColor(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            if let urlStr = rel?.releaseURL, let url = URL(string: urlStr) {
                                Button("前往 GitHub Release 手动下载") {
                                    NSWorkspace.shared.open(url)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(MakoPalette.canvas)
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                        .cornerRadius(8)
                    }

                    // Error box
                    if let err = upd?.error, !err.isEmpty {
                        Text(err)
                            .font(.system(size: 12))
                            .foregroundColor(MakoPalette.dangerText)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(MakoPalette.dangerText.opacity(0.09))
                            .cornerRadius(7)
                    }
                }
                .padding(22)
            }

            Divider()

            HStack(spacing: 8) {
                if state == "available", let ver = rel?.version, !ver.isEmpty, upd?.skippedVersion != ver {
                    Button("跳过此版本") {
                        Task {
                            await store.saveUpdatePrefs(skippedVersion: ver)
                            store.showToast("已跳过 v\(ver)")
                            dismiss()
                        }
                    }
                    .buttonStyle(.bordered)
                } else if state == "downloading" {
                    Button("取消下载") {
                        Task { await store.cancelUpdateDownload() }
                    }
                    .buttonStyle(.bordered)
                }

                if let urlStr = rel?.releaseURL, let url = URL(string: urlStr) {
                    Button("GitHub Release") {
                        NSWorkspace.shared.open(url)
                    }
                    .buttonStyle(.borderless)
                    .font(.system(size: 12))
                }

                Spacer()

                Button("关闭") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                    .disabled(state == "installing")

                primaryActionButton(state: state, canAutoDownload: canAutoDownload, canInstall: canInstall, releaseURL: rel?.releaseURL)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 560, height: 500)
        .onAppear {
            Task { await store.refreshUpdateState() }
        }
    }

    @ViewBuilder
    private func primaryActionButton(state: String, canAutoDownload: Bool, canInstall: Bool, releaseURL: String?) -> some View {
        switch state {
        case "checking":
            Button("正在检查…") {}
                .buttonStyle(.borderedProminent)
                .disabled(true)
        case "downloading":
            Button("下载中…") {}
                .buttonStyle(.borderedProminent)
                .disabled(true)
        case "verifying":
            Button("校验中…") {}
                .buttonStyle(.borderedProminent)
                .disabled(true)
        case "installing":
            Button("正在安装…") {}
                .buttonStyle(.borderedProminent)
                .disabled(true)
        case "ready":
            if canInstall {
                Button("立即安装并重启") {
                    Task { await store.installUpdateAndRelaunch() }
                }
                .buttonStyle(.borderedProminent)
            } else if let urlStr = releaseURL, let url = URL(string: urlStr) {
                Button("前往 GitHub Release") {
                    NSWorkspace.shared.open(url)
                }
                .buttonStyle(.borderedProminent)
            } else {
                Button("检查更新") {
                    Task { await store.checkForUpdates() }
                }
                .buttonStyle(.borderedProminent)
            }
        case "available":
            if canAutoDownload {
                Button("下载更新") {
                    Task { await store.startUpdateDownload() }
                }
                .buttonStyle(.borderedProminent)
            } else if let urlStr = releaseURL, let url = URL(string: urlStr) {
                Button("前往 GitHub Release") {
                    NSWorkspace.shared.open(url)
                }
                .buttonStyle(.borderedProminent)
            } else {
                Button("检查更新") {
                    Task { await store.checkForUpdates() }
                }
                .buttonStyle(.borderedProminent)
            }
        default:
            Button("检查更新") {
                Task { await store.checkForUpdates() }
            }
            .buttonStyle(.borderedProminent)
        }
    }
}
