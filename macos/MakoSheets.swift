import AppKit
import SwiftUI

// MARK: - 1. Native Model Hub Sheet (Resumable GGUF Downloader + NSOpenPanel)

struct ModelHubSheet: View {
    @ObservedObject var store: MakoStore
    @Environment(\.dismiss) private var dismiss

    @State private var selectedDir: String = ""
    @State private var selectedMirror: String = "hf"
    @State private var customDirInput: String = ""
    @State private var dirError: String?
    @State private var isAddingDir = false

    @State private var customExpanded = false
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
                VStack(alignment: .leading, spacing: 18) {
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
                                    Text("HuggingFace 官方 (huggingface.co)").tag("hf")
                                    Text("国内镜像 (hf-mirror.com)").tag("hf-mirror")
                                }
                                .labelsHidden()
                                .frame(width: 240, alignment: .leading)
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

                    // Active / Recent Download Jobs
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

                    // Curated Mac-Tested Catalog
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

                    // Custom Download Disclosure
                    DisclosureGroup("自定义 GGUF 下载（HuggingFace 仓库或 HTTPS 链接）", isExpanded: $customExpanded) {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(spacing: 10) {
                                labeledField("HuggingFace 仓库（owner/repo）", placeholder: "Qwen/Qwen3-8B-GGUF", text: $customRepo, mono: true)
                                labeledField("GGUF 文件名", placeholder: "Qwen3-8B-Q4_K_M.gguf", text: $customFile, mono: true)
                            }
                            labeledField("或直接填写 HTTPS 下载地址（可选）", placeholder: "https://huggingface.co/.../model.gguf", text: $customURL, mono: true)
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
                        .padding(.top, 10)
                    }
                    .font(.system(size: 12.5, weight: .medium))
                    .padding(13)
                    .background(MakoPalette.canvas)
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
                    .cornerRadius(9)
                }
                .padding(22)
            }

            Divider()

            HStack {
                Text("支持外置盘存放大模型，暂停后保留 .part 临时文件以便续传。")
                    .font(.system(size: 11.5))
                    .foregroundColor(.secondary)
                Spacer()
                Button("关闭") { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
        }
        .frame(width: 740, height: 610)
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

    private func syncDefaults() {
        guard let st = store.hubState else { return }
        if selectedDir.isEmpty || !st.volumes.contains(where: { $0.path == selectedDir }) {
            selectedDir = st.volumes.first?.path ?? ""
        }
        if !st.mirror.isEmpty && selectedMirror.isEmpty {
            selectedMirror = st.mirror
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
                Text("\(item.hfRepo) / \(item.filename)")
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
                            hfRepo: item.hfRepo,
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
                                    sha256: job.sha256 ?? "",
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
            customError = "请填写 HTTPS 下载地址，或同时填写 HuggingFace 仓库与 GGUF 文件名。"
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
