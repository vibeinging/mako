import SwiftUI

// MARK: - 1. Overview / Dashboard Page

struct OverviewPageView: View {
    @ObservedObject var store: MakoStore
    @State private var chartMode: String = "tokens"
    @State private var rankMode: String = "model"
    @State private var showDailyTable = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                MakoPageHeader(
                    eyebrow: "YOUR MODEL WORKSPACE",
                    title: "模型工作台",
                    subtitle: "每一次调用，都有迹可循。"
                ) {
                    Button {
                        store.section = .integrate
                    } label: {
                        Label("接入 Agent", systemImage: "terminal")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        store.activeSheet = .pricing(alias: nil)
                    } label: {
                        Label("设置单价", systemImage: "yensign.circle")
                    }
                    .buttonStyle(.bordered)
                    .disabled(store.routes.isEmpty)
                }

                if let warn = store.appState?.warning, !warn.isEmpty {
                    inlineNotice(warn)
                }
                if let pWarn = store.appState?.pricingWarning, !pWarn.isEmpty {
                    inlineNotice(pWarn)
                }

                // Filters
                HStack(spacing: 10) {
                    Picker("周期", selection: $store.dashDays) {
                        Text("今天").tag(1)
                        Text("近 7 天").tag(7)
                        Text("近 30 天").tag(30)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 210)
                    .onChange(of: store.dashDays) { _ in Task { await store.refreshDashboard() } }

                    Spacer()

                    Picker("连接", selection: $store.dashAccountID) {
                        Text("全部厂商连接").tag("")
                        ForEach(store.accounts) { acct in
                            Text("\(acct.provider) / \(acct.name)").tag(acct.id)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 170)
                    .onChange(of: store.dashAccountID) { _ in
                        store.dashAlias = ""
                        Task { await store.refreshDashboard() }
                    }

                    Picker("模型", selection: $store.dashAlias) {
                        Text("全部模型").tag("")
                        ForEach(store.routes.filter { store.dashAccountID.isEmpty || $0.accountID == store.dashAccountID }) { r in
                            Text(r.name.isEmpty ? r.model : r.name).tag(r.alias)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 170)
                    .onChange(of: store.dashAlias) { _ in Task { await store.refreshDashboard() } }

                    Picker("币种", selection: $store.dashCurrency) {
                        Text("CNY ¥").tag("CNY")
                        Text("USD $").tag("USD")
                    }
                    .labelsHidden()
                    .frame(width: 92)
                }

                if let dash = store.dashboard {
                    dashboardMetricsGrid(dash.totals)
                    HStack(alignment: .top, spacing: 14) {
                        trendChartCard(dash)
                            .frame(maxWidth: .infinity)
                        compositionCard(dash.totals)
                            .frame(width: 280)
                    }
                    performanceStrip(dash.totals)
                    rankingCard(dash)
                    HStack {
                        HStack(spacing: 8) {
                            Image(systemName: "lock")
                                .font(.system(size: 11.5))
                                .foregroundColor(.secondary)
                            Text("仅记录用量与请求元数据 · 汇总保留 \(dash.retentionDays) 天 · 用量覆盖 \(MakoFormat.integer(dash.totals.usageRequests)) / \(MakoFormat.integer(dash.totals.requests)) 次请求（自 \(String(dash.startedAt.prefix(10)))）")
                                .font(.system(size: 11.5))
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                        Button {
                            store.section = .activity
                        } label: {
                            Label("查看近期请求", systemImage: "arrow.right")
                                .font(.system(size: 11.5))
                        }
                        .buttonStyle(.borderless)
                    }
                    .padding(.horizontal, 4)
                } else {
                    MakoCard {
                        HStack(spacing: 10) {
                            ProgressView().controlSize(.small)
                            Text("正在读取用量统计…")
                                .font(.system(size: 12.5))
                                .foregroundColor(.secondary)
                        }
                        .frame(maxWidth: .infinity, minHeight: 120)
                    }
                }

                // Local Endpoint Copy Strip
                MakoCard(padding: 12) {
                    HStack {
                        HStack(spacing: 8) {
                            Circle().fill(MakoPalette.successText).frame(width: 6, height: 6)
                            Text("本地入口")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                            Text((store.appState?.baseURL ?? store.baseURL) + "/v1")
                                .font(.system(size: 12, design: .monospaced))
                                .textSelection(.enabled)
                        }
                        Spacer()
                        Button {
                            store.copyToClipboard((store.appState?.baseURL ?? store.baseURL) + "/v1")
                        } label: {
                            Label("复制地址", systemImage: "doc.on.doc")
                                .font(.system(size: 11.5))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
            }
            .padding(24)
            .frame(maxWidth: 1400, alignment: .leading)
        }
        .onAppear {
            Task { await store.refreshDashboard() }
        }
    }

    private func inlineNotice(_ text: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle")
                .foregroundColor(MakoPalette.warningText)
            Text(text)
                .font(.system(size: 12))
                .foregroundColor(MakoPalette.warningText)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(MakoPalette.warningText.opacity(0.09))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.warningText.opacity(0.28), lineWidth: 1))
        .cornerRadius(8)
    }

    private func dashboardMetricsGrid(_ t: MetricsItem) -> some View {
        let cols = [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)]
        let curCost = t.costs?[store.dashCurrency]
        let otherCur = store.dashCurrency == "CNY" ? "USD" : "CNY"
        let otherCost = t.costs?[otherCur]
        let costFoot = otherCost != nil
            ? "另有 \(MakoFormat.money(otherCost, currency: otherCur)) · 不换算合计"
            : "已估算 \(MakoFormat.integer(t.pricedRequests)) / \(MakoFormat.integer(t.requests)) 次"
        let successRate = t.requests > 0 ? MakoFormat.percent(Double(t.success) / Double(t.requests)) : "—"
        return LazyVGrid(columns: cols, spacing: 12) {
            MakoMetricCard(
                label: "累计 Token",
                value: t.usageRequests > 0 ? MakoFormat.compact(t.totalTokens) : (t.requests > 0 ? "—" : "0"),
                footnote: t.usageRequests > 0 ? "输入 \(MakoFormat.compact(t.inputTokens)) · 输出 \(MakoFormat.compact(t.outputTokens))" : "尚无已返回的用量",
                systemImage: "square.stack.3d.up"
            )
            MakoMetricCard(
                label: "预估费用",
                value: MakoFormat.money(curCost, currency: store.dashCurrency),
                footnote: costFoot,
                systemImage: "tag"
            )
            MakoMetricCard(
                label: "缓存命中率",
                value: MakoFormat.percent(t.cacheHitRate),
                footnote: t.cacheKnownRequests > 0 ? "\(MakoFormat.compact(t.cacheReadTokens)) 缓存读取 Token" : "等待厂商返回缓存用量",
                systemImage: "shippingbox"
            )
            MakoMetricCard(
                label: "路由请求",
                value: MakoFormat.compact(t.requests),
                footnote: t.requests > 0 ? "HTTP 成功率 \(successRate)" : "接入 Agent 后开始统计",
                systemImage: "paperplane"
            )
            MakoMetricCard(
                label: "平均完成耗时",
                value: MakoFormat.durationMS(t.avgDurationMS),
                footnote: "成功 \(MakoFormat.integer(t.success)) 次 · 含流式完成",
                systemImage: "clock"
            )
            MakoMetricCard(
                label: "流式生成速度",
                value: t.generationTPS.map { String(format: "%.1f", $0) } ?? "—",
                unit: t.generationTPS == nil ? "" : "tok/s",
                footnote: t.generationTPS == nil ? "需要完整流式用量与内容时间" : "按流式窗口估算",
                systemImage: "bolt"
            )
        }
    }

    private func trendChartCard(_ dash: DashboardResponse) -> some View {
        let values: [Double] = dash.daily.map { d in
            switch chartMode {
            case "cost": return d.costs?[store.dashCurrency] ?? 0
            case "requests": return Double(d.requests)
            default: return Double(d.totalTokens)
            }
        }
        let maxVal = max(values.max() ?? 1, 1)
        let hasData = values.contains { $0 > 0 }
        return MakoCard {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("用量趋势")
                            .font(.system(size: 13.5, weight: .semibold))
                        Text("\(dash.from) — \(dash.to)")
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                    Picker("指标", selection: $chartMode) {
                        Text("Token").tag("tokens")
                        Text("费用").tag("cost")
                        Text("请求").tag("requests")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 180)
                }

                GeometryReader { geo in
                    let h = max(geo.size.height - 22, 40)
                    VStack(spacing: 6) {
                        ZStack(alignment: .bottom) {
                            VStack {
                                Divider()
                                Spacer()
                                Divider()
                                Spacer()
                                Divider()
                            }
                            if !hasData {
                                Text("该时间范围暂无记录")
                                    .font(.system(size: 11.5))
                                    .foregroundColor(.secondary)
                                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                            } else {
                                HStack(alignment: .bottom, spacing: dash.daily.count > 14 ? 3 : 10) {
                                    ForEach(Array(dash.daily.enumerated()), id: \.offset) { idx, d in
                                        let v = values[idx]
                                        let barH = max(v > 0 ? 4 : 0, CGFloat(v / maxVal) * h)
                                        let outH = (chartMode == "tokens" && d.outputTokens > 0)
                                            ? min(barH, max(2, CGFloat(Double(d.outputTokens) / maxVal) * h))
                                            : 0
                                        ZStack(alignment: .bottom) {
                                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                                .fill(Color.primary.opacity(chartMode == "tokens" ? 0.35 : 0.75))
                                                .frame(maxWidth: 34, minHeight: barH, maxHeight: barH)
                                            if outH > 0 {
                                                RoundedRectangle(cornerRadius: 2, style: .continuous)
                                                    .fill(Color.primary.opacity(0.82))
                                                    .frame(maxWidth: 34, minHeight: outH, maxHeight: outH)
                                            }
                                        }
                                        .frame(maxWidth: .infinity, maxHeight: h, alignment: .bottom)
                                        .help("\(d.day): \(Int(v))")
                                    }
                                }
                            }
                        }
                        .frame(height: h)

                        HStack {
                            if let first = dash.daily.first?.day, let last = dash.daily.last?.day {
                                Text(String(first.dropFirst(5)))
                                Spacer()
                                if dash.daily.count > 2 {
                                    Text(String(dash.daily[dash.daily.count / 2].day.dropFirst(5)))
                                    Spacer()
                                }
                                Text(String(last.dropFirst(5)))
                            }
                        }
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(.secondary)
                    }
                }
                .frame(height: 185)

                DisclosureGroup("每日数据", isExpanded: $showDailyTable) {
                    VStack(spacing: 0) {
                        HStack {
                            Text("日期").frame(width: 90, alignment: .leading)
                            Text("请求").frame(maxWidth: .infinity, alignment: .trailing)
                            Text("输入").frame(maxWidth: .infinity, alignment: .trailing)
                            Text("输出").frame(maxWidth: .infinity, alignment: .trailing)
                            Text("预估费用").frame(maxWidth: .infinity, alignment: .trailing)
                        }
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(.secondary)
                        .padding(.vertical, 6)
                        Divider()
                        ForEach(dash.daily) { d in
                            HStack {
                                Text(d.day).frame(width: 90, alignment: .leading)
                                Text(MakoFormat.integer(d.requests)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(d.usageRequests > 0 ? MakoFormat.compact(d.inputTokens) : (d.requests > 0 ? "未知" : "0")).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(d.usageRequests > 0 ? MakoFormat.compact(d.outputTokens) : (d.requests > 0 ? "未知" : "0")).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(MakoFormat.money(d.costs?[store.dashCurrency], currency: store.dashCurrency)).frame(maxWidth: .infinity, alignment: .trailing)
                            }
                            .font(.system(size: 11, design: .monospaced))
                            .padding(.vertical, 5)
                            if d.id != dash.daily.last?.id { Divider() }
                        }
                    }
                    .padding(.top, 6)
                }
                .font(.system(size: 11.5, weight: .medium))
            }
        }
    }

    private func compositionCard(_ t: MetricsItem) -> some View {
        let total = max(Double(t.totalTokens), 0)
        let inFrac = total > 0 ? Double(t.inputTokens) / total : 0
        return MakoCard {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Token 构成")
                        .font(.system(size: 13.5, weight: .semibold))
                    Spacer()
                    MakoTag(text: "\(MakoFormat.integer(t.usageRequests)) 次有用量")
                }
                HStack {
                    Spacer()
                    ZStack {
                        Circle()
                            .stroke(MakoPalette.border, lineWidth: 11)
                        if total > 0 {
                            Circle()
                                .stroke(Color.primary.opacity(0.28), lineWidth: 11)
                            Circle()
                                .trim(from: 0, to: CGFloat(inFrac))
                                .stroke(Color.primary.opacity(0.82), style: StrokeStyle(lineWidth: 11, lineCap: .butt))
                                .rotationEffect(.degrees(-90))
                        }
                        VStack(spacing: 2) {
                            Text(t.usageRequests > 0 ? MakoFormat.compact(t.totalTokens) : "—")
                                .font(.system(size: 17, weight: .semibold))
                                .monospacedDigit()
                            Text("Token")
                                .font(.system(size: 10))
                                .foregroundColor(.secondary)
                        }
                    }
                    .frame(width: 104, height: 104)
                    Spacer()
                }
                .padding(.vertical, 4)

                VStack(spacing: 6) {
                    compRow("输入", t.usageRequests > 0 ? MakoFormat.compact(t.inputTokens) : "—")
                    compRow("输出", t.usageRequests > 0 ? MakoFormat.compact(t.outputTokens) : "—")
                    compRow("缓存读取", t.cacheKnownRequests > 0 ? MakoFormat.compact(t.cacheReadTokens) : "—")
                    compRow("缓存写入", t.cacheWriteKnownRequests > 0 ? MakoFormat.compact(t.cacheWriteTokens) : "—")
                }
            }
        }
    }

    private func compRow(_ title: String, _ val: String) -> some View {
        HStack {
            Text(title).font(.system(size: 11.5)).foregroundColor(.secondary)
            Spacer()
            Text(val).font(.system(size: 11.5, weight: .medium, design: .monospaced))
        }
    }

    private func performanceStrip(_ t: MetricsItem) -> some View {
        MakoCard(padding: 14) {
            HStack(spacing: 0) {
                perfCol("首次有效内容", MakoFormat.durationMS(t.avgFirstTokenMS), "流式正文、思考或工具参数")
                Divider().frame(height: 40)
                perfCol("首字节等待", MakoFormat.durationMS(t.avgFirstByteMS), "含建立连接与首包")
                Divider().frame(height: 40)
                perfCol("请求结果", "\(MakoFormat.integer(t.success)) 成功", "\(t.errors) 失败 · \(t.cancelled) 取消")
                Divider().frame(height: 40)
                perfCol("费用覆盖", "\(MakoFormat.integer(t.pricedRequests)) 次", "按调用时单价估算")
            }
        }
    }

    private func perfCol(_ title: String, _ value: String, _ sub: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.system(size: 11)).foregroundColor(.secondary)
            Text(value).font(.system(size: 16, weight: .semibold)).monospacedDigit()
            Text(sub).font(.system(size: 10.5)).foregroundColor(.secondary).lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
    }

    private func groupedRankings(_ dash: DashboardResponse) -> [RankMetricsItem] {
        if rankMode == "model" {
            return Array(dash.rankings.prefix(10))
        }
        var map: [String: RankMetricsItem] = [:]
        for row in dash.rankings {
            let key = rankMode == "provider" ? row.provider : (row.accountID.isEmpty ? "\(row.provider)/\(row.project)" : row.accountID)
            if var existing = map[key] {
                existing.requests += row.requests
                existing.success += row.success
                existing.usageRequests += row.usageRequests
                existing.inputTokens += row.inputTokens
                existing.outputTokens += row.outputTokens
                existing.cacheReadTokens += row.cacheReadTokens
                existing.cacheKnownInputTokens += row.cacheKnownInputTokens
                existing.latencySumMS += row.latencySumMS
                var mergedCosts = existing.costs ?? [:]
                for (cur, val) in (row.costs ?? [:]) { mergedCosts[cur, default: 0] += val }
                existing.costs = mergedCosts
                map[key] = existing
            } else {
                map[key] = row
            }
        }
        return map.values
            .sorted {
                if $0.totalTokens != $1.totalTokens { return $0.totalTokens > $1.totalTokens }
                if $0.requests != $1.requests { return $0.requests > $1.requests }
                return $0.alias < $1.alias
            }
            .prefix(10)
            .map { $0 }
    }

    private func rankingCard(_ dash: DashboardResponse) -> some View {
        let rows = groupedRankings(dash)
        return MakoCard(padding: 0) {
            VStack(spacing: 0) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("用量排行")
                            .font(.system(size: 13.5, weight: .semibold))
                        Text("按已记录 Token 排序 · 最多显示前 10 项")
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                    Picker("排行分组", selection: $rankMode) {
                        Text("模型").tag("model")
                        Text("连接").tag("account")
                        Text("厂商").tag("provider")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 170)
                }
                .padding(14)

                Divider()

                if rows.isEmpty {
                    Text("这个范围还没有请求记录。接入 Agent 后，排行会自动更新。")
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                        .padding(28)
                } else {
                    VStack(spacing: 0) {
                        HStack(spacing: 10) {
                            Text(rankMode == "provider" ? "厂商" : (rankMode == "account" ? "连接" : "模型"))
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Text("请求").frame(width: 64, alignment: .trailing)
                            Text("Token").frame(width: 72, alignment: .trailing)
                            Text("缓存命中").frame(width: 68, alignment: .trailing)
                            Text("预估费用").frame(width: 78, alignment: .trailing)
                            Text("完成耗时").frame(width: 74, alignment: .trailing)
                            if rankMode == "model" {
                                Text("").frame(width: 44)
                            }
                        }
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(.secondary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(MakoPalette.subtle)

                        Divider()

                        ForEach(rows) { r in
                            let title: String = {
                                if rankMode == "provider" { return r.provider }
                                if rankMode == "account" { return "\(r.provider) / \(r.project)" }
                                return r.name.isEmpty ? (r.model.isEmpty ? r.alias : r.model) : r.name
                            }()
                            let sub: String = {
                                if rankMode == "provider" { return "按厂商汇总" }
                                if rankMode == "account" { return "按连接汇总" }
                                return "\(r.provider) / \(r.project) · \(r.alias)"
                            }()
                            let cachePct = r.cacheKnownInputTokens > 0
                                ? MakoFormat.percent(Double(r.cacheReadTokens) / Double(r.cacheKnownInputTokens))
                                : "—"
                            let avgLat = r.success > 0
                                ? MakoFormat.durationMS(Double(r.latencySumMS) / Double(r.success))
                                : "—"
                            HStack(spacing: 10) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(title)
                                        .font(.system(size: 12.5, weight: .medium))
                                    Text(sub)
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundColor(.secondary)
                                        .lineLimit(1)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)

                                Text(MakoFormat.integer(r.requests))
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .frame(width: 64, alignment: .trailing)
                                Text(r.usageRequests > 0 ? MakoFormat.compact(r.totalTokens) : "—")
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .frame(width: 72, alignment: .trailing)
                                Text(cachePct)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                                    .frame(width: 68, alignment: .trailing)
                                Text(MakoFormat.money(r.costs?[store.dashCurrency], currency: store.dashCurrency))
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .frame(width: 78, alignment: .trailing)
                                Text(avgLat)
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(.secondary)
                                    .frame(width: 74, alignment: .trailing)
                                if rankMode == "model" {
                                    if store.routes.contains(where: { $0.alias == r.alias }) {
                                        Button("单价") {
                                            store.activeSheet = .pricing(alias: r.alias)
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.mini)
                                        .frame(width: 44)
                                    } else {
                                        Color.clear.frame(width: 44, height: 1)
                                    }
                                }
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            if r.id != rows.last?.id { Divider() }
                        }
                    }
                }
            }
        }
    }
}

// MARK: - 2. Models Library Page

struct ModelsPageView: View {
    @ObservedObject var store: MakoStore
    @State private var searchText = ""
    @State private var accountFilter = ""
    @State private var deleteCandidate: RouteItem?

    private var filteredRoutes: [RouteItem] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return store.routes.filter { r in
            if !accountFilter.isEmpty && r.accountID != accountFilter { return false }
            if q.isEmpty { return true }
            let acct = store.account(for: r.accountID)
            let hay = "\(r.name) \(r.model) \(r.alias) \(acct?.name ?? "") \(acct?.provider ?? "")".lowercased()
            return hay.contains(q)
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                MakoPageHeader(
                    eyebrow: "MODEL LIBRARY",
                    title: "模型库",
                    subtitle: "给每个模型一个固定名字，让 Agent 准确找到它。"
                ) {
                    Button {
                        store.activeSheet = .modelHub
                    } label: {
                        Label("下载模型", systemImage: "arrow.down.circle")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        Task { await store.syncLocalModels() }
                    } label: {
                        Label(store.nativeBusyAction == "bootstrap" ? "同步中…" : "同步本机模型", systemImage: "arrow.triangle.2.circlepath")
                    }
                    .buttonStyle(.bordered)
                    .disabled(store.nativeBusyAction != nil)

                    Button {
                        if let first = store.accounts.first {
                            store.activeSheet = .pickModels(accountID: first.id)
                        } else {
                            store.activeSheet = .addAccount
                        }
                    } label: {
                        Label("添加模型", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                }

                // Toolbar
                HStack(spacing: 10) {
                    HStack(spacing: 6) {
                        Image(systemName: "magnifyingglass")
                            .foregroundColor(.secondary)
                            .font(.system(size: 12))
                        TextField("搜索模型、厂商或连接…", text: $searchText)
                            .textFieldStyle(.plain)
                            .font(.system(size: 12.5))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(MakoPalette.panel)
                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(MakoPalette.border, lineWidth: 1))
                    .cornerRadius(7)
                    .frame(maxWidth: 340)

                    Spacer()

                    Picker("连接筛选", selection: $accountFilter) {
                        Text("全部厂商连接").tag("")
                        ForEach(store.accounts) { a in
                            Text("\(a.provider) / \(a.name)").tag(a.id)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 190)
                }

                MakoCard(padding: 0) {
                    if store.routes.isEmpty {
                        MakoEmptyState(
                            systemImage: "square.stack.3d.up",
                            title: store.accounts.isEmpty ? "把你的第一个模型带到这里" : "为连接选择第一个模型",
                            message: "可直接从内置模型中心下载本地 GGUF 到外置盘，或添加云端厂商连接。"
                        ) {
                            Button {
                                store.activeSheet = .modelHub
                            } label: {
                                Label("下载本地 GGUF 模型", systemImage: "arrow.down.circle")
                            }
                            .buttonStyle(.borderedProminent)

                            Button {
                                if let first = store.accounts.first {
                                    store.activeSheet = .pickModels(accountID: first.id)
                                } else {
                                    store.activeSheet = .addAccount
                                }
                            } label: {
                                Label(store.accounts.isEmpty ? "添加厂商连接" : "选择厂商模型", systemImage: "plus")
                            }
                            .buttonStyle(.bordered)
                        }
                    } else if filteredRoutes.isEmpty {
                        MakoEmptyState(
                            systemImage: "magnifyingglass",
                            title: "没有匹配的模型",
                            message: "试试其他关键词，或清除搜索与连接筛选。"
                        ) {
                            Button("清除筛选") {
                                searchText = ""
                                accountFilter = ""
                            }
                            .buttonStyle(.bordered)
                        }
                    } else {
                        VStack(spacing: 0) {
                            HStack {
                                Text("模型 / 本地别名").frame(maxWidth: .infinity, alignment: .leading)
                                Text("厂商连接").frame(width: 150, alignment: .leading)
                                Text("上游模型 ID").frame(width: 200, alignment: .leading)
                                Text("状态").frame(width: 110, alignment: .leading)
                                Text("操作").frame(width: 215, alignment: .trailing)
                            }
                            .font(.system(size: 11, weight: .medium))
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 9)
                            .background(MakoPalette.subtle)

                            Divider()

                            ForEach(filteredRoutes) { route in
                                modelRow(route)
                                if route.id != filteredRoutes.last?.id { Divider() }
                            }
                        }
                    }
                }

                Text("模型别名是 Agent 使用的 model 参数。闪电按钮会发送一条短测试请求。外置盘模型可直接在右上角「下载模型」里选目录保存。")
                    .font(.system(size: 11.5))
                    .foregroundColor(.secondary)
            }
            .padding(24)
            .frame(maxWidth: 1400, alignment: .leading)
        }
        .alert("删除模型配置？", isPresented: Binding(
            get: { deleteCandidate != nil },
            set: { if !$0 { deleteCandidate = nil } }
        )) {
            Button("取消", role: .cancel) { deleteCandidate = nil }
            Button("删除", role: .destructive) {
                if let target = deleteCandidate {
                    deleteCandidate = nil
                    Task {
                        do { try await store.deleteRoute(target.id) }
                        catch { store.showToast(error.localizedDescription) }
                    }
                }
            }
        } message: {
            Text("删除「\(deleteCandidate?.name ?? "")」的本地路由配置，不会删除磁盘上的权重文件或已有请求记录。")
        }
    }

    private func modelRow(_ route: RouteItem) -> some View {
        let acct = store.account(for: route.accountID)
        let active = store.isRouteActive(route)
        let isNative = acct?.isNativeMetal == true
        let isResident = isNative && store.residentModelID == route.model
        let slimReady = isNative && (store.slimProfiles[route.model]?.ready == true || (isResident && store.nativeStatus?.status?.slim?.ready == true))
        let canChat = active && (acct?.protocol ?? "openai") == "openai"

        return HStack(spacing: 10) {
            HStack(spacing: 10) {
                Text(String((acct?.provider ?? "M").prefix(1)).uppercased())
                    .font(.system(size: 12, weight: .semibold))
                    .frame(width: 30, height: 30)
                    .background(MakoPalette.subtle)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(MakoPalette.border, lineWidth: 1))
                    .cornerRadius(8)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(route.name.isEmpty ? route.model : route.name)
                            .font(.system(size: 13, weight: .medium))
                            .lineLimit(1)
                        if slimReady {
                            Button("已学习习惯 · 生成精简版") {
                                store.activeSheet = .slimMoE(modelID: route.model)
                            }
                            .font(.system(size: 10.5))
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                    Text(route.alias)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 2) {
                Text(acct?.provider ?? "未知厂商")
                    .font(.system(size: 12.5))
                Text(acct?.name ?? "已移除")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            .frame(width: 150, alignment: .leading)

            VStack(alignment: .leading, spacing: 2) {
                Text(route.model)
                    .font(.system(size: 11.5, design: .monospaced))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text((acct?.protocol ?? "openai") == "anthropic" ? "Anthropic 原生" : "OpenAI 兼容")
                    .font(.system(size: 10.5))
                    .foregroundColor(.secondary)
            }
            .frame(width: 200, alignment: .leading)

            HStack(spacing: 5) {
                MakoTag(
                    text: active ? "已启用" : ((acct?.enabled ?? false) ? "已停用" : "连接停用"),
                    tone: active ? .success : .neutral
                )
                if isResident {
                    MakoTag(text: "驻留中", tone: .neutral)
                }
            }
            .frame(width: 110, alignment: .leading)

            HStack(spacing: 4) {
                if isNative && active {
                    if isResident {
                        rowIconButton("eject", help: "释放当前驻留显存") {
                            Task { await store.unloadNativeModel() }
                        }
                        .disabled(store.nativeBusyAction != nil || store.nativeStatus?.status?.busy == true)
                    } else {
                        rowIconButton("flame", help: "预热加载到统一内存") {
                            Task { await store.loadNativeModel(route.model) }
                        }
                        .disabled(store.nativeBusyAction != nil || store.nativeStatus?.status?.busy == true)
                    }
                }
                if canChat {
                    rowIconButton("bubble.left", help: "使用此模型开始对话") {
                        store.openChat(withAlias: route.alias)
                    }
                }
                rowIconButton("bolt", help: "发送测试请求") {
                    Task { await store.probeRoute(route.alias) }
                }
                rowIconButton("doc.on.doc", help: "复制接入配置") {
                    let base = store.appState?.baseURL ?? store.baseURL
                    let proto = acct?.protocol ?? "openai"
                    let cfg = "{\n  \"base_url\": \"\(base)/v1\",\n  \"api_key\": \"mako-local\",\n  \"model\": \"\(route.alias)\",\n  \"protocol\": \"\(proto)\"\n}"
                    store.copyToClipboard(cfg)
                }
                rowIconButton("pencil", help: "编辑模型") {
                    store.activeSheet = .editRoute(route)
                }
                rowIconButton(route.enabled ? "pause" : "play", help: route.enabled ? "停用" : "启用") {
                    Task { await store.toggleRoute(route) }
                }
                rowIconButton("trash", help: "删除模型") {
                    deleteCandidate = route
                }
            }
            .frame(width: 215, alignment: .trailing)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
    }

    private func rowIconButton(_ symbol: String, help: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12))
                .frame(width: 26, height: 26)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .help(help)
    }
}

// MARK: - 3. Accounts Page

struct AccountsPageView: View {
    @ObservedObject var store: MakoStore
    @State private var deleteCandidate: AccountItem?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                MakoPageHeader(
                    eyebrow: "PROVIDERS & PROJECTS",
                    title: "厂商连接",
                    subtitle: "先连接厂商，再选择模型。同一厂商的不同 Key 分开管理。"
                ) {
                    Button {
                        Task { await store.syncLocalModels() }
                    } label: {
                        Label(store.nativeBusyAction == "bootstrap" ? "同步中…" : "同步本机模型", systemImage: "arrow.triangle.2.circlepath")
                    }
                    .buttonStyle(.bordered)
                    .disabled(store.nativeBusyAction != nil)

                    Button {
                        store.activeSheet = .addAccount
                    } label: {
                        Label("添加连接", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                }

                if store.accounts.isEmpty {
                    MakoCard {
                        MakoEmptyState(
                            systemImage: "shippingbox",
                            title: "连接你已有的模型服务",
                            message: "支持本机 Metal 4 原生引擎，以及百炼、DeepSeek、OpenAI、Anthropic 等云端厂商。"
                        ) {
                            Button {
                                store.activeSheet = .addAccount
                            } label: {
                                Label("添加第一个连接", systemImage: "plus")
                            }
                            .buttonStyle(.borderedProminent)
                        }
                    }
                } else {
                    let cols = [GridItem(.flexible(), spacing: 14), GridItem(.flexible(), spacing: 14)]
                    LazyVGrid(columns: cols, spacing: 14) {
                        ForEach(store.accounts) { acct in
                            accountCard(acct)
                        }
                    }
                }
            }
            .padding(24)
            .frame(maxWidth: 1400, alignment: .leading)
        }
        .alert("删除厂商连接？", isPresented: Binding(
            get: { deleteCandidate != nil },
            set: { if !$0 { deleteCandidate = nil } }
        )) {
            Button("取消", role: .cancel) { deleteCandidate = nil }
            Button("删除", role: .destructive) {
                if let target = deleteCandidate {
                    deleteCandidate = nil
                    Task {
                        do { try await store.deleteAccount(target.id) }
                        catch { store.showToast(error.localizedDescription) }
                    }
                }
            }
        } message: {
            Text("删除「\(deleteCandidate?.provider ?? "") / \(deleteCandidate?.name ?? "")」及其关联模型配置。")
        }
    }

    private func accountCard(_ acct: AccountItem) -> some View {
        let modelCount = store.routes.filter { $0.accountID == acct.id }.count
        let st = acct.isNativeMetal ? store.nativeStatus?.status : nil
        let isResident = acct.isNativeMetal && store.residentModelID != nil

        return MakoCard(padding: 18) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 11) {
                    Text(String(acct.provider.prefix(1)).uppercased())
                        .font(.system(size: 14, weight: .semibold))
                        .frame(width: 36, height: 36)
                        .background(MakoPalette.subtle)
                        .overlay(RoundedRectangle(cornerRadius: 9).stroke(MakoPalette.border, lineWidth: 1))
                        .cornerRadius(9)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(acct.provider) / \(acct.name)")
                            .font(.system(size: 14, weight: .semibold))
                        Text("\(acct.slug) · \(acct.protocol == "anthropic" ? "Anthropic 原生" : "OpenAI 兼容")")
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                    MakoTag(text: acct.enabled ? "已启用" : "已停用", tone: acct.enabled ? .success : .neutral)
                }

                Text(acct.baseURL)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(2)
                    .padding(9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MakoPalette.canvas)
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(MakoPalette.border, lineWidth: 1))
                    .cornerRadius(6)

                HStack(spacing: 14) {
                    Label(acct.hasKey == true ? "Key 已加密保存" : "未配置 Key", systemImage: "lock")
                    Label("\(modelCount) 个模型", systemImage: "square.stack.3d.up")
                    if isResident, let gpu = st?.gpuBytes {
                        Label("驻留 \(MakoFormat.bytes(Double(gpu)))", systemImage: "bolt")
                    }
                }
                .font(.system(size: 11.5))
                .foregroundColor(.secondary)

                if acct.isNativeMetal {
                    nativeMemoryPolicyRow(st)
                }

                Divider()

                HStack {
                    Button {
                        store.activeSheet = .pickModels(accountID: acct.id)
                    } label: {
                        Label("选择模型", systemImage: "plus")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Spacer()

                    if isResident {
                        Button(store.nativeBusyAction == "unload" ? "释放中…" : "释放内存") {
                            Task { await store.unloadNativeModel() }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(st?.busy == true || store.nativeBusyAction != nil)
                    }

                    Button("编辑配置") {
                        store.activeSheet = .editAccount(acct)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        deleteCandidate = acct
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .help("删除连接")
                }
            }
        }
    }

    private func nativeMemoryPolicyRow(_ st: NativeEngineStatusItem?) -> some View {
        let mode = st?.memoryMode ?? "auto"
        return HStack(spacing: 8) {
            Text("内存策略")
                .font(.system(size: 11.5))
                .foregroundColor(.secondary)
            Menu {
                Button("自动（按系统内存决定）") {
                    Task { await store.setMemoryPolicy(mode: "auto") }
                }
                Button("全驻留（最高速度）") {
                    Task { await store.setMemoryPolicy(mode: "full") }
                }
                Divider()
                ForEach([8, 12, 16, 24, 32], id: \.self) { gib in
                    Button("动态卸载 · \(gib) GiB 上限") {
                        Task { await store.setMemoryPolicy(mode: "budget", budgetGiB: Double(gib)) }
                    }
                }
            } label: {
                let label: String = {
                    if mode == "full" { return "全驻留" }
                    if mode == "budget", let b = st?.memoryBudgetBytes, b > 0 {
                        return "上限 \(MakoFormat.bytes(Double(b)))"
                    }
                    return "自动"
                }()
                Text(label)
                    .font(.system(size: 11.5))
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .disabled(st?.busy == true || store.nativeBusyAction != nil)

            if let ec = st?.expertCache, ec.active == true, let hit = ec.expertHitRate {
                Text("专家命中 \(MakoFormat.percent(hit))")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            if let slimModel = store.residentModelID.flatMap({ store.slimProfiles[$0] != nil ? $0 : nil })
                ?? store.routes.first(where: { store.slimProfiles[$0.model] != nil })?.model {
                Button(store.slimProfiles[slimModel]?.ready == true ? "已学习习惯 · 生成精简版" : "生成精简版") {
                    store.activeSheet = .slimMoE(modelID: slimModel)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(store.nativeBusyAction != nil)
            }
            Spacer()
        }
    }
}

// MARK: - 4. Activity Log Page

struct ActivityPageView: View {
    @ObservedObject var store: MakoStore
    @State private var searchText = ""
    @State private var outcomeFilter = ""

    private var filtered: [EventItem] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return store.events.filter { ev in
            if !outcomeFilter.isEmpty && ev.outcome != outcomeFilter { return false }
            if q.isEmpty { return true }
            return "\(ev.alias) \(ev.provider) \(ev.project) \(ev.endpoint)".lowercased().contains(q)
        }
    }

    private var recent24hEvents: [EventItem] {
        let cutoff = Date().addingTimeInterval(-86400)
        let f1 = ISO8601DateFormatter()
        f1.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let f2 = ISO8601DateFormatter()
        return store.events.filter { ev in
            guard let d = f1.date(from: ev.at) ?? f2.date(from: ev.at) else { return false }
            return d >= cutoff
        }
    }

    var body: some View {
        let ev24 = recent24hEvents
        let done24 = ev24.filter { $0.outcome == "success" }
        let rate24 = ev24.isEmpty ? "—" : "\(Int(round(Double(done24.count) / Double(ev24.count) * 100)))%"
        let avgLat24: String = {
            guard !done24.isEmpty else { return "—" }
            let sum = done24.reduce(Int64(0)) { $0 + $1.durationMS }
            return "\(sum / Int64(done24.count))"
        }()
        let cols4 = [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)]

        return ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                MakoPageHeader(
                    eyebrow: "REQUEST ACTIVITY",
                    title: "请求记录",
                    subtitle: "每一次转发，都有迹可循。只保留元数据，不记录对话。"
                ) {
                    Button {
                        Task { await store.refreshAll() }
                    } label: {
                        Label("刷新记录", systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                }

                LazyVGrid(columns: cols4, spacing: 12) {
                    MakoMetricCard(
                        label: "可用模型",
                        value: "\(store.activeRoutes.count)",
                        unit: "个",
                        footnote: "\(store.accounts.filter { $0.enabled }.count) 个已启用的厂商连接",
                        systemImage: "square.stack.3d.up"
                    )
                    MakoMetricCard(
                        label: "已路由请求",
                        value: "\(ev24.count)",
                        unit: "次",
                        footnote: "最近 24 小时 · 保留最近 1,000 条",
                        systemImage: "paperplane"
                    )
                    MakoMetricCard(
                        label: "请求成功率",
                        value: rate24,
                        footnote: ev24.isEmpty ? "第一条请求后开始统计" : "以 HTTP 2xx 且传输完成为准",
                        systemImage: "checkmark.circle"
                    )
                    MakoMetricCard(
                        label: "平均完成耗时",
                        value: avgLat24,
                        unit: avgLat24 == "—" ? "" : "ms",
                        footnote: "最近 24 小时 · 成功请求含流式",
                        systemImage: "clock"
                    )
                }

                HStack(spacing: 10) {
                    HStack(spacing: 6) {
                        Image(systemName: "magnifyingglass")
                            .foregroundColor(.secondary)
                            .font(.system(size: 12))
                        TextField("搜索模型、厂商或连接…", text: $searchText)
                            .textFieldStyle(.plain)
                            .font(.system(size: 12.5))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(MakoPalette.panel)
                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(MakoPalette.border, lineWidth: 1))
                    .cornerRadius(7)
                    .frame(maxWidth: 340)

                    Spacer()

                    Picker("状态", selection: $outcomeFilter) {
                        Text("全部状态").tag("")
                        Text("成功").tag("success")
                        Text("错误").tag("error")
                        Text("中断 / 取消").tag("cancelled")
                    }
                    .labelsHidden()
                    .frame(width: 140)
                }

                MakoCard(padding: 0) {
                    if filtered.isEmpty {
                        MakoEmptyState(
                            systemImage: "waveform.path.ecg",
                            title: store.events.isEmpty ? "还没有请求到达" : "没有匹配的请求",
                            message: store.events.isEmpty ? "通过本地入口发送第一条请求后，这里会显示真实耗时与状态。" : "清除筛选条件以查看其他记录。"
                        ) {
                            if !store.events.isEmpty {
                                Button("清除筛选") {
                                    searchText = ""
                                    outcomeFilter = ""
                                }
                                .buttonStyle(.bordered)
                            }
                        }
                    } else {
                        VStack(spacing: 0) {
                            HStack {
                                Text("时间").frame(width: 96, alignment: .leading)
                                Text("模型 / 项目").frame(maxWidth: .infinity, alignment: .leading)
                                Text("接口").frame(width: 140, alignment: .leading)
                                Text("结果").frame(width: 110, alignment: .leading)
                                Text("首段 / 完成").frame(width: 110, alignment: .trailing)
                            }
                            .font(.system(size: 11, weight: .medium))
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 9)
                            .background(MakoPalette.subtle)

                            Divider()

                            ForEach(filtered.prefix(200)) { ev in
                                let td = MakoFormat.shortTime(ev.at)
                                let tone: MakoTagTone = ev.outcome == "success" ? .success : (ev.outcome == "error" ? .danger : .neutral)
                                let label = ev.outcome == "success" ? "成功" : (ev.outcome == "error" ? "错误" : "已中断")
                                HStack {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(td.time).font(.system(size: 11.5, design: .monospaced))
                                        Text(td.date).font(.system(size: 10)).foregroundColor(.secondary)
                                    }
                                    .frame(width: 96, alignment: .leading)

                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(ev.alias)
                                            .font(.system(size: 11.5, design: .monospaced))
                                            .lineLimit(1)
                                        Text("\(ev.provider) / \(ev.project)")
                                            .font(.system(size: 10.5))
                                            .foregroundColor(.secondary)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)

                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(ev.endpoint.replacingOccurrences(of: "/v1/", with: ""))
                                            .font(.system(size: 11.5, design: .monospaced))
                                        Text(ev.stream ? "流式响应" : "非流式")
                                            .font(.system(size: 10.5))
                                            .foregroundColor(.secondary)
                                    }
                                    .frame(width: 140, alignment: .leading)

                                    MakoTag(text: "\(label) \(ev.status > 0 ? String(ev.status) : "—")", tone: tone)
                                        .frame(width: 110, alignment: .leading)

                                    VStack(alignment: .trailing, spacing: 2) {
                                        Text(ev.firstByteMS < 0 ? "—" : "\(ev.firstByteMS) ms")
                                            .font(.system(size: 11.5, design: .monospaced))
                                        Text("\(ev.durationMS) ms")
                                            .font(.system(size: 10.5, design: .monospaced))
                                            .foregroundColor(.secondary)
                                    }
                                    .frame(width: 110, alignment: .trailing)
                                }
                                .padding(.horizontal, 14)
                                .padding(.vertical, 10)
                                if ev.id != filtered.prefix(200).last?.id { Divider() }
                            }
                            Divider()
                            HStack {
                                Text("显示 \(min(filtered.count, 200)) / \(filtered.count) 条匹配记录")
                                Spacer()
                                Text("本机时区 · 最多保留 1,000 条")
                            }
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 9)
                        }
                    }
                }
            }
            .padding(24)
            .frame(maxWidth: 1400, alignment: .leading)
        }
    }
}

// MARK: - 5. Integrate Agent Page

struct IntegratePageView: View {
    @ObservedObject var store: MakoStore
    @State private var selectedRouteID: String = ""

    private var activeRoute: RouteItem? {
        store.activeRoutes.first { $0.id == selectedRouteID } ?? store.activeRoutes.first
    }

    var body: some View {
        let route = activeRoute
        let acct = route.flatMap { store.account(for: $0.accountID) }
        let base = store.appState?.baseURL ?? store.baseURL
        let model = route?.alias ?? "bailian/project-1/your-model"
        let isAnthropic = acct?.protocol == "anthropic"
        let cliPath = "/Applications/Mako.app/Contents/MacOS/mako-service"
        let envSnippet = isAnthropic
            ? "ANTHROPIC_BASE_URL=\(base)\nANTHROPIC_API_KEY=mako-local\nANTHROPIC_MODEL=\(model)"
            : "OPENAI_BASE_URL=\(base)/v1\nOPENAI_API_KEY=mako-local\nOPENAI_MODEL=\(model)"
        let curlSnippet = isAnthropic
            ? "curl \(base)/v1/messages \\\n  -H 'Content-Type: application/json' \\\n  -d '{\"model\":\"\(model)\",\"max_tokens\":32,\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}'"
            : "curl \(base)/v1/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '{\"model\":\"\(model)\",\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"stream\":true}'"
        let mcpSnippet = "{\n  \"mcpServers\": {\n    \"mako\": {\n      \"command\": \"\(cliPath)\",\n      \"args\": [\"mcp\"]\n    }\n  }\n}"

        return ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                MakoPageHeader(
                    eyebrow: "CONNECT YOUR AGENT",
                    title: "接入你的 Agent",
                    subtitle: "地址固定，模型可选。真实 Key 交给 Mako。"
                ) { EmptyView() }

                HStack(alignment: .top, spacing: 16) {
                    VStack(spacing: 14) {
                        MakoCard(padding: 18) {
                            VStack(alignment: .leading, spacing: 12) {
                                Text("01 / 选择模型，复制配置")
                                    .font(.system(size: 14, weight: .semibold))
                                Text("SDK 要求填写 API Key 时使用 mako-local 占位即可，真实 Key 只在转发时由本机注入。")
                                    .font(.system(size: 12))
                                    .foregroundColor(.secondary)

                                Picker("用于接入的模型", selection: $selectedRouteID) {
                                    if store.activeRoutes.isEmpty {
                                        Text("请先添加可用模型").tag("")
                                    } else {
                                        ForEach(store.activeRoutes) { r in
                                            let a = store.account(for: r.accountID)
                                            Text("\(a?.provider ?? "") / \(a?.name ?? "") / \(r.name.isEmpty ? r.model : r.name)").tag(r.id)
                                        }
                                    }
                                }
                                .frame(maxWidth: 420)

                                MakoCodeBlock(label: ".env 环境变量", code: envSnippet) {
                                    store.copyToClipboard(envSnippet)
                                }
                                MakoCodeBlock(label: isAnthropic ? "Anthropic Messages · 原生协议" : "OpenAI Chat Completions · 流式示例", code: curlSnippet) {
                                    store.copyToClipboard(curlSnippet)
                                }
                            }
                        }

                        MakoCard(padding: 18) {
                            VStack(alignment: .leading, spacing: 12) {
                                Text("02 / 通过 CLI 与 MCP 发现本地配置")
                                    .font(.system(size: 14, weight: .semibold))
                                let sq: (String) -> String = { "'" + $0.replacingOccurrences(of: "'", with: "'\\''") + "'" }
                                let resolveArgs = (acct != nil && route != nil)
                                    ? [acct!.provider, acct!.name, route!.model].map(sq).joined(separator: " ")
                                    : "百炼 项目1 deepseek"
                                let resolveCmd = "\"\(cliPath)\" resolve \(resolveArgs)"
                                let connectCmd = "\"\(cliPath)\" connect \\\n  --route '\(model)' \\\n  --dir '/path/to/your-agent'"
                                MakoCodeBlock(label: "查询模型目录", code: "\"\(cliPath)\" models") {
                                    store.copyToClipboard("\"\(cliPath)\" models")
                                }
                                MakoCodeBlock(label: "按厂商 / 项目 / 模型查找", code: resolveCmd) {
                                    store.copyToClipboard(resolveCmd)
                                }
                                MakoCodeBlock(label: "为指定项目创建独立配置文件（.env.mako / mako.json）", code: connectCmd) {
                                    store.copyToClipboard(connectCmd)
                                }
                                MakoCodeBlock(label: "通用 MCP 配置（list_models / resolve_model）", code: mcpSnippet) {
                                    store.copyToClipboard(mcpSnippet)
                                }
                            }
                        }
                    }
                    .frame(maxWidth: .infinity)

                    MakoCard(padding: 18) {
                        VStack(alignment: .leading, spacing: 12) {
                            Label("本机凭证边界", systemImage: "checkmark.shield")
                                .font(.system(size: 13, weight: .semibold))
                            Text("主密钥保存在 macOS 钥匙串中，项目 Key 加密保存在本机配置目录，不随源码打包，也不记录对话正文。")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                            Divider()
                            Text("支持的协议与引擎")
                                .font(.system(size: 12.5, weight: .semibold))
                            Text("• OpenAI 兼容：Chat Completions（含 Tool Calling）、Responses、Embeddings\n• Anthropic 原生：Messages（含 tool_use / tool_result 桥接）、Token Count\n• Apple Silicon Metal 4 原生引擎：零拷贝直读本地与外置盘 GGUF")
                                .font(.system(size: 11.5))
                                .foregroundColor(.secondary)
                                .lineSpacing(4)
                        }
                    }
                    .frame(width: 268)
                }
            }
            .padding(24)
            .frame(maxWidth: 1400, alignment: .leading)
        }
        .onAppear {
            if selectedRouteID.isEmpty, let first = store.activeRoutes.first {
                selectedRouteID = first.id
            }
        }
    }
}
