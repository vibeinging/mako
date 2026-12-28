import Foundation
import SwiftUI

enum SidebarSection: String, CaseIterable, Identifiable, Hashable {
    case overview
    case models
    case accounts
    case activity
    case chat
    case integrate

    var id: String { rawValue }

    var title: String {
        switch self {
        case .overview: return "总览"
        case .models: return "模型库"
        case .accounts: return "厂商连接"
        case .activity: return "请求记录"
        case .chat: return "对话"
        case .integrate: return "接入 Agent"
        }
    }

    var systemImage: String {
        switch self {
        case .overview: return "square.grid.2x2"
        case .models: return "square.stack.3d.up"
        case .accounts: return "shippingbox"
        case .activity: return "waveform.path.ecg"
        case .chat: return "bubble.left.and.bubble.right"
        case .integrate: return "terminal"
        }
    }
}

enum ActiveSheet: Identifiable {
    case addAccount
    case editAccount(AccountItem)
    case pickModels(accountID: String)
    case addRoute(accountID: String?)
    case editRoute(RouteItem)
    case modelHub
    case pricing(alias: String?)
    case slimMoE(modelID: String)
    case updater

    var id: String {
        switch self {
        case .addAccount: return "addAccount"
        case .editAccount(let a): return "editAccount-\(a.id)"
        case .pickModels(let id): return "pickModels-\(id)"
        case .addRoute(let id): return "addRoute-\(id ?? "none")"
        case .editRoute(let r): return "editRoute-\(r.id)"
        case .modelHub: return "modelHub"
        case .pricing(let a): return "pricing-\(a ?? "default")"
        case .slimMoE(let m): return "slimMoE-\(m)"
        case .updater: return "updater"
        }
    }
}

// MARK: - Core Gateway Models (/api/state)

struct AccountItem: Codable, Identifiable, Equatable, Hashable {
    let id: String
    var provider: String
    var presetID: String?
    var name: String
    var slug: String
    var baseURL: String
    var `protocol`: String
    var enabled: Bool
    var hasKey: Bool?

    enum CodingKeys: String, CodingKey {
        case id, provider, name, slug, `protocol`, enabled
        case presetID = "preset_id"
        case baseURL = "base_url"
        case hasKey = "has_key"
    }

    var isNativeMetal: Bool { presetID == "native-metal" }
}

struct RouteItem: Codable, Identifiable, Equatable, Hashable {
    let id: String
    var accountID: String
    var alias: String
    var model: String
    var name: String
    var enabled: Bool

    enum CodingKeys: String, CodingKey {
        case id, alias, model, name, enabled
        case accountID = "account_id"
    }
}

struct ConfigSnapshot: Codable, Equatable {
    var version: Int
    var accounts: [AccountItem]
    var routes: [RouteItem]
}

struct UsageItem: Codable, Equatable {
    var inputTokens: Int64?
    var outputTokens: Int64?
    var reasoningTokens: Int64?
    var cacheReadTokens: Int64?
    var cacheWriteTokens: Int64?

    enum CodingKeys: String, CodingKey {
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case reasoningTokens = "reasoning_tokens"
        case cacheReadTokens = "cache_read_tokens"
        case cacheWriteTokens = "cache_write_tokens"
    }
}

struct CostItem: Codable, Equatable {
    var currency: String
    var amount: Double
}

struct EventItem: Codable, Identifiable, Equatable {
    let id: String
    var at: String
    var accountID: String?
    var alias: String
    var provider: String
    var project: String
    var model: String?
    var modelName: String?
    var endpoint: String
    var status: Int
    var durationMS: Int64
    var firstByteMS: Int64
    var firstTokenMS: Int64?
    var bytes: Int64
    var stream: Bool
    var outcome: String
    var usage: UsageItem?
    var estimatedCost: CostItem?

    enum CodingKeys: String, CodingKey {
        case id, at, alias, provider, project, model, endpoint, status, bytes, stream, outcome, usage
        case accountID = "account_id"
        case modelName = "model_name"
        case durationMS = "duration_ms"
        case firstByteMS = "first_byte_ms"
        case firstTokenMS = "first_token_ms"
        case estimatedCost = "estimated_cost"
    }
}

struct ProviderPresetItem: Codable, Identifiable, Equatable, Hashable {
    let id: String
    var name: String
    var label: String
    var group: String
    var url: String
    var `protocol`: String
    var alias: String
    var hint: String
    var docs: String
}

struct PriceRuleItem: Codable, Equatable {
    var accountID: String
    var model: String
    var currency: String
    var input: Double
    var output: Double
    var cacheRead: Double?
    var cacheWrite: Double?

    enum CodingKeys: String, CodingKey {
        case model, currency, input, output
        case accountID = "account_id"
        case cacheRead = "cache_read"
        case cacheWrite = "cache_write"
    }
}

struct AppStateResponse: Codable, Equatable {
    var config: ConfigSnapshot
    var events: [EventItem]
    var warning: String?
    var version: String
    var appName: String?
    var baseURL: String
    var providers: [ProviderPresetItem]?
    var prices: [PriceRuleItem]?
    var pricingWarning: String?

    enum CodingKeys: String, CodingKey {
        case config, events, warning, version, providers, prices
        case appName = "app_name"
        case baseURL = "base_url"
        case pricingWarning = "pricing_warning"
    }
}

// MARK: - Dashboard Models (/api/dashboard)

struct MetricsItem: Codable, Equatable {
    var requests: Int64
    var success: Int64
    var errors: Int64
    var cancelled: Int64
    var usageRequests: Int64
    var inputTokens: Int64
    var outputTokens: Int64
    var cacheReadTokens: Int64
    var cacheWriteTokens: Int64
    var cacheKnownInputTokens: Int64
    var cacheWriteKnownRequests: Int64
    var cacheKnownRequests: Int64
    var reasoningTokens: Int64
    var latencySumMS: Int64
    var pricedRequests: Int64
    var costs: [String: Double]?
    var avgDurationMS: Double?
    var avgFirstByteMS: Double?
    var avgFirstTokenMS: Double?
    var generationTPS: Double?
    var cacheHitRate: Double?

    enum CodingKeys: String, CodingKey {
        case requests, success, errors, cancelled, costs
        case usageRequests = "usage_requests"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case cacheReadTokens = "cache_read_tokens"
        case cacheWriteTokens = "cache_write_tokens"
        case cacheKnownInputTokens = "cache_known_input_tokens"
        case cacheWriteKnownRequests = "cache_write_known_requests"
        case cacheKnownRequests = "cache_known_requests"
        case reasoningTokens = "reasoning_tokens"
        case latencySumMS = "latency_sum_ms"
        case pricedRequests = "priced_requests"
        case avgDurationMS = "avg_duration_ms"
        case avgFirstByteMS = "avg_first_byte_ms"
        case avgFirstTokenMS = "avg_first_token_ms"
        case generationTPS = "generation_tps"
        case cacheHitRate = "cache_hit_rate"
    }

    var totalTokens: Int64 { inputTokens + outputTokens }
}

struct DayMetricsItem: Codable, Identifiable, Equatable {
    var id: String { day }
    var day: String
    var requests: Int64
    var usageRequests: Int64
    var inputTokens: Int64
    var outputTokens: Int64
    var costs: [String: Double]?

    enum CodingKeys: String, CodingKey {
        case day, requests, costs
        case usageRequests = "usage_requests"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
    }

    var totalTokens: Int64 { inputTokens + outputTokens }
}

struct RankMetricsItem: Codable, Identifiable, Equatable {
    var id: String { "\(accountID)|\(alias)|\(model)" }
    var accountID: String
    var provider: String
    var project: String
    var alias: String
    var model: String
    var name: String
    var requests: Int64
    var success: Int64
    var usageRequests: Int64
    var inputTokens: Int64
    var outputTokens: Int64
    var cacheReadTokens: Int64
    var cacheKnownInputTokens: Int64
    var latencySumMS: Int64
    var costs: [String: Double]?

    enum CodingKeys: String, CodingKey {
        case provider, project, alias, model, name, requests, success, costs
        case accountID = "account_id"
        case usageRequests = "usage_requests"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case cacheReadTokens = "cache_read_tokens"
        case cacheKnownInputTokens = "cache_known_input_tokens"
        case latencySumMS = "latency_sum_ms"
    }

    var totalTokens: Int64 { inputTokens + outputTokens }
}

struct DashboardResponse: Codable, Equatable {
    var days: Int
    var from: String
    var to: String
    var timezone: String
    var startedAt: String
    var importedHistory: Int
    var retentionDays: Int
    var totals: MetricsItem
    var daily: [DayMetricsItem]
    var rankings: [RankMetricsItem]
    var warning: String?

    enum CodingKeys: String, CodingKey {
        case days, from, to, timezone, totals, daily, rankings, warning
        case startedAt = "started_at"
        case importedHistory = "imported_history"
        case retentionDays = "retention_days"
    }
}

// MARK: - Native Metal Engine Models (/api/native/*)

struct NativeStatsItem: Codable, Equatable {
    var promptTokens: Int64?
    var cachedPrefixTokens: Int64?
    var generatedTokens: Int64?
    var ttftMS: Double?
    var prefillTPS: Double?
    var decodeTPS: Double?
    var mtpAcceptRate: Double?
    var meanAcceptLen: Double?
    var draftAcceptRate: Double?

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case cachedPrefixTokens = "cached_prefix_tokens"
        case generatedTokens = "generated_tokens"
        case ttftMS = "ttft_ms"
        case prefillTPS = "prefill_tps"
        case decodeTPS = "decode_tps"
        case mtpAcceptRate = "mtp_accept_rate"
        case meanAcceptLen = "mean_accept_len"
        case draftAcceptRate = "draft_accept_rate"
    }
}

struct NativeExpertCacheItem: Codable, Equatable {
    var active: Bool?
    var capacityBytes: UInt64?
    var residentBytes: UInt64?
    var expertHitRate: Double?
    var layerHitRate: Double?
    var layerTraps: UInt64?

    enum CodingKeys: String, CodingKey {
        case active
        case capacityBytes = "capacity_bytes"
        case residentBytes = "resident_bytes"
        case expertHitRate = "expert_hit_rate"
        case layerHitRate = "layer_hit_rate"
        case layerTraps = "layer_traps"
    }
}

struct NativeSlimItem: Codable, Equatable {
    var ready: Bool?
    var observedTokens: UInt64?
    var minRequiredTokens: UInt64?
    var retainedCoverage: Double?
    var targetKeepRatio: Double?
    var currentGPUBytes: UInt64?
    var estSlimGPUBytes: UInt64?
    var estStandaloneFileBytes: UInt64?
    var estExtPLEFileBytes: UInt64?
    var modelFingerprint: String?

    enum CodingKeys: String, CodingKey {
        case ready
        case observedTokens = "observed_tokens"
        case minRequiredTokens = "min_required_tokens"
        case retainedCoverage = "retained_coverage"
        case targetKeepRatio = "target_keep_ratio"
        case currentGPUBytes = "current_gpu_bytes"
        case estSlimGPUBytes = "est_slim_gpu_bytes"
        case estStandaloneFileBytes = "est_standalone_file_bytes"
        case estExtPLEFileBytes = "est_ext_ple_file_bytes"
        case modelFingerprint = "model_fingerprint"
    }
}

enum MakoSlimEstimator {
    static func estimate(slim: NativeSlimItem, keepRatio: Double, externalPLE: Bool) -> (gpuLabel: String, fileLabel: String) {
        let r = (keepRatio.isFinite && keepRatio > 0 && keepRatio < 1) ? keepRatio : 0.625
        let curGPU = Double(slim.currentGPUBytes ?? 0)
        let baseGPU = Double(slim.estSlimGPUBytes ?? 0)
        let rawBaseRatio = slim.targetKeepRatio ?? 0.5
        let baseRatio = (rawBaseRatio.isFinite && rawBaseRatio > 0 && rawBaseRatio < 1) ? rawBaseRatio : 0.5
        let baseFile = Double((externalPLE ? slim.estExtPLEFileBytes : slim.estStandaloneFileBytes) ?? 0)
        if curGPU > baseGPU && baseGPU > 0 {
            let routedBytes = (curGPU - baseGPU) / (1.0 - baseRatio)
            let delta = (r - baseRatio) * routedBytes
            let estGPU = max(1.0, round(baseGPU + delta))
            let estFile = baseFile > 0 ? max(1.0, round(baseFile + delta)) : 0
            return (MakoFormat.bytes(estGPU), estFile > 0 ? MakoFormat.bytes(estFile) : "—")
        }
        return (
            baseGPU > 0 ? MakoFormat.bytes(baseGPU) : "—",
            baseFile > 0 ? MakoFormat.bytes(baseFile) : "—"
        )
    }
}

struct NativeFlashKVItem: Codable, Equatable {
    var active: Bool?
    var mode: String?
    var quant: String?
    var encrypted: Bool?
    var asyncPrefetch: Bool?
    var maxSeqLen: Int?
    var physGPUTokens: Int?
    var refreshInterval: Int?
    var gpuKVBytes: UInt64?
    var fullEquivKVBytes: UInt64?
    var nvmeKVBytes: UInt64?
    var nvmeWriteBytes: UInt64?
    var nvmeReadBytes: UInt64?
    var refreshes: UInt64?
    var asyncPrefetchHits: UInt64?
    var ioWaitMS: Double?
    var diskPrefixHits: UInt64?
    var diskPrefixSaves: UInt64?
    var diskPrefixBytes: UInt64?

    enum CodingKeys: String, CodingKey {
        case active = "active"
        case mode = "mode"
        case quant = "quant"
        case encrypted = "encrypted"
        case asyncPrefetch = "async_prefetch"
        case maxSeqLen = "max_seq_len"
        case physGPUTokens = "phys_gpu_tokens"
        case refreshInterval = "refresh_interval"
        case gpuKVBytes = "gpu_kv_bytes"
        case fullEquivKVBytes = "full_equiv_kv_bytes"
        case nvmeKVBytes = "nvme_kv_bytes"
        case nvmeWriteBytes = "nvme_write_bytes"
        case nvmeReadBytes = "nvme_read_bytes"
        case refreshes = "refreshes"
        case asyncPrefetchHits = "async_prefetch_hits"
        case ioWaitMS = "io_wait_ms"
        case diskPrefixHits = "disk_prefix_hits"
        case diskPrefixSaves = "disk_prefix_saves"
        case diskPrefixBytes = "disk_prefix_bytes"
    }
}

struct NativeSoftMoEItem: Codable, Equatable {
    var active: Bool?
    var policy: String?
    var totalExperts: UInt32?
    var hotNativeExperts: UInt32?
    var coldQ2Experts: UInt32?
    var hotNativeBytes: UInt64?
    var coldQ2Bytes: UInt64?
    var origRoutedBytes: UInt64?
    var q2CacheHit: Bool?
    var transcodeMS: Double?
    var totalQerrFrob2: Double?
    var retainedQerrFraction: Double?

    enum CodingKeys: String, CodingKey {
        case active, policy
        case totalExperts = "total_experts"
        case hotNativeExperts = "hot_native_experts"
        case coldQ2Experts = "cold_q2_experts"
        case hotNativeBytes = "hot_native_bytes"
        case coldQ2Bytes = "cold_q2_bytes"
        case origRoutedBytes = "orig_routed_bytes"
        case q2CacheHit = "q2cache_hit"
        case transcodeMS = "transcode_ms"
        case totalQerrFrob2 = "total_qerr_frob2"
        case retainedQerrFraction = "retained_qerr_fraction"
    }
}

struct NativeEngineStatusItem: Codable, Equatable {
    var kvMode: String?
    var kvQuant: String?
    var kvRefreshInterval: Int?
    var persistPrefixDisk: Bool?
    var flashKV: NativeFlashKVItem?
    var softMoePolicy: String?
    var softMoe: NativeSoftMoEItem?
    var memoryMode: String?
    var memoryBudgetBytes: UInt64?
    var expertCache: NativeExpertCacheItem?
    var slim: NativeSlimItem?
    var ok: Bool?
    var engine: String?
    var visionCapable: Bool?
    var visionLoaded: Bool?
    var visionGpuBytes: UInt64?
    var mmprojName: String?
    var loadedModel: String?
    var arch: String?
    var busy: Bool?
    var warming: Bool?
    var externalVolume: Bool?
    var loadingModel: String?
    var loadSubphase: String?
    var loadDoneLayers: Int?
    var loadTotalLayers: Int?
    var warmDoneBytes: UInt64?
    var warmTotalBytes: UInt64?
    var warmBPS: UInt64?
    var mtpEnabled: Bool?
    var dflashEnabled: Bool?
    var specMode: String?
    var meanAcceptLen: Double?
    var draftAcceptRate: Double?
    var memoryPressure: String?
    var gpuBytes: Int64?
    var cpuMmapBytes: Int64?
    var stateKVBytes: Int64?
    var lastStats: NativeStatsItem?

    enum CodingKeys: String, CodingKey {
        case kvMode = "kv_mode"
        case kvQuant = "kv_quant"
        case kvRefreshInterval = "kv_refresh_interval"
        case persistPrefixDisk = "persist_prefix_disk"
        case flashKV = "flash_kv"
        case ok, engine, arch, busy, warming, slim
        case softMoePolicy = "soft_moe_policy"
        case softMoe = "soft_moe"
        case memoryMode = "memory_mode"
        case memoryBudgetBytes = "memory_budget_bytes"
        case expertCache = "expert_cache"
        case visionCapable = "vision_capable"
        case visionLoaded = "vision_loaded"
        case visionGpuBytes = "vision_gpu_bytes"
        case mmprojName = "mmproj_name"
        case loadedModel = "loaded_model"
        case externalVolume = "external_volume"
        case loadingModel = "loading_model"
        case loadSubphase = "load_subphase"
        case loadDoneLayers = "load_done_layers"
        case loadTotalLayers = "load_total_layers"
        case warmDoneBytes = "warm_done_bytes"
        case warmTotalBytes = "warm_total_bytes"
        case warmBPS = "warm_bps"
        case mtpEnabled = "mtp_enabled"
        case dflashEnabled = "dflash_enabled"
        case specMode = "spec_mode"
        case meanAcceptLen = "mean_accept_len"
        case draftAcceptRate = "draft_accept_rate"
        case memoryPressure = "memory_pressure"
        case gpuBytes = "gpu_bytes"
        case cpuMmapBytes = "cpu_mmap_bytes"
        case stateKVBytes = "state_kv_bytes"
        case lastStats = "last_stats"
    }
}

struct NativeModelItem: Codable, Identifiable, Equatable {
    var vision: Bool?
    var id: String
    var name: String?
    var arch: String?
    var sizeLabel: String?
    var sizeBytes: Int64?
    var source: String?
    var supported: Bool?
    var externalVolume: Bool?

    enum CodingKeys: String, CodingKey {
        case id, name, arch, source, supported, vision
        case sizeLabel = "size_label"
        case sizeBytes = "size_bytes"
        case externalVolume = "external_volume"
    }
}

struct NativeStatusResponse: Codable, Equatable {
    var available: Bool
    var running: Bool
    var binaryPath: String?
    var baseURL: String?
    var status: NativeEngineStatusItem?
    var models: [NativeModelItem]?
    var allLocal: [NativeModelItem]?
    var accountID: String?
    var error: String?

    enum CodingKeys: String, CodingKey {
        case available, running, status, models, error
        case binaryPath = "binary_path"
        case baseURL = "base_url"
        case allLocal = "all_local"
        case accountID = "account_id"
    }
}

struct NativeBootstrapResponse: Codable {
    var added: [RouteItem]?
    var skipped: Int?
}

struct NativePruneJobItem: Codable, Equatable {
    var id: String?
    var state: String?
    var stage: String?
    var progress: Double?
    var sourceModel: String?
    var outputPath: String?
    var outputModelID: String?
    var origGPUBytes: UInt64?
    var estGPUBytes: UInt64?
    var estFileBytes: UInt64?
    var externalPLE: Bool?
    var error: String?

    enum CodingKeys: String, CodingKey {
        case id, state, stage, progress, error
        case sourceModel = "source_model"
        case outputPath = "output_path"
        case outputModelID = "output_model_id"
        case origGPUBytes = "orig_gpu_bytes"
        case estGPUBytes = "est_gpu_bytes"
        case estFileBytes = "est_file_bytes"
        case externalPLE = "external_ple"
    }
}

// MARK: - Model Hub Models (/api/hub/*)

struct HubCatalogItem: Codable, Identifiable, Equatable {
    let id: String
    var name: String
    var arch: String
    var params: String
    var quant: String
    var estBytes: Int64
    var minRAMGiB: Int
    var recommendedExternal: Bool
    var hfRepo: String
    var msRepo: String?
    var filename: String
    var summary: String

    enum CodingKeys: String, CodingKey {
        case id, name, arch, params, quant, filename, summary
        case estBytes = "est_bytes"
        case minRAMGiB = "min_ram_gib"
        case recommendedExternal = "recommended_external"
        case hfRepo = "hf_repo"
        case msRepo = "ms_repo"
    }

    func repo(forMirror mirror: String) -> String {
        if mirror == "modelscope", let ms = msRepo, !ms.isEmpty {
            return ms
        }
        return hfRepo
    }
}

struct HubVolumeItem: Codable, Identifiable, Equatable, Hashable {
    var id: String { path }
    var path: String
    var label: String
    var external: Bool
    var freeBytes: UInt64
    var totalBytes: UInt64

    enum CodingKeys: String, CodingKey {
        case path, label, external
        case freeBytes = "free_bytes"
        case totalBytes = "total_bytes"
    }

    var displayOption: String {
        if freeBytes > 0 {
            return "\(label) · 剩余 \(MakoFormat.bytes(Double(freeBytes)))"
        }
        return label
    }
}

struct HubJobItem: Codable, Identifiable, Equatable {
    let id: String
    var name: String
    var url: String
    var hfRepo: String?
    var mirror: String?
    var targetDir: String
    var filename: String
    var outputPath: String
    var modelID: String
    var state: String
    var downloadedBytes: Int64
    var totalBytes: Int64
    var speedBPS: Int64
    var sha256: String?
    var error: String?
    var external: Bool
    var connections: Int?
    var resumeMode: String?

    enum CodingKeys: String, CodingKey {
        case id, name, url, mirror, filename, state, sha256, error, external, connections
        case hfRepo = "hf_repo"
        case targetDir = "target_dir"
        case outputPath = "output_path"
        case modelID = "model_id"
        case downloadedBytes = "downloaded_bytes"
        case totalBytes = "total_bytes"
        case speedBPS = "speed_bps"
        case resumeMode = "resume_mode"
    }

    var progressRatio: Double {
        guard totalBytes > 0 else { return 0 }
        return min(1, max(0, Double(downloadedBytes) / Double(totalBytes)))
    }
}

typealias HubDownloadJob = HubJobItem

struct HubSearchResult: Codable, Identifiable, Equatable {
    var id: String { "\(mirror ?? "")|\(repo)" }
    var repo: String
    var owner: String?
    var name: String?
    var downloads: Int64?
    var likes: Int64?
    var lastModified: String?
    var summary: String?
    var mirror: String?
    var pageURL: String?

    enum CodingKeys: String, CodingKey {
        case repo, owner, name, downloads, likes, summary, mirror
        case lastModified = "last_modified"
        case pageURL = "page_url"
    }
}

struct HubSearchResponse: Codable, Equatable {
    var query: String?
    var mirror: String?
    var results: [HubSearchResult]?
}

struct HubRepoFile: Codable, Identifiable, Equatable {
    var id: String { path ?? filename }
    var filename: String
    var path: String?
    var sizeBytes: Int64?
    var quant: String?
    var sha256: String?
    var url: String?
    var isSplit: Bool?
    var shardIndex: Int?
    var shardTotal: Int?
    var ramFit: String?
    var ramFitLabel: String?

    enum CodingKeys: String, CodingKey {
        case filename, path, quant, sha256, url
        case sizeBytes = "size_bytes"
        case isSplit = "is_split"
        case shardIndex = "shard_index"
        case shardTotal = "shard_total"
        case ramFit = "ram_fit"
        case ramFitLabel = "ram_fit_label"
    }
}

struct HubFilesResponse: Codable, Equatable {
    var repo: String?
    var mirror: String?
    var ramBytes: UInt64?
    var files: [HubRepoFile]?

    enum CodingKeys: String, CodingKey {
        case repo, mirror, files
        case ramBytes = "ram_bytes"
    }
}

struct HubStateResponse: Codable, Equatable {
    var catalog: [HubCatalogItem]
    var volumes: [HubVolumeItem]
    var extraDirs: [String]
    var mirror: String
    var jobs: [HubJobItem]

    enum CodingKeys: String, CodingKey {
        case catalog, volumes, mirror, jobs
        case extraDirs = "extra_dirs"
    }
}

struct HubAddDirResponse: Codable {
    var added: String?
    var extraDirs: [String]
    var volumes: [HubVolumeItem]

    enum CodingKeys: String, CodingKey {
        case added, volumes
        case extraDirs = "extra_dirs"
    }
}

// MARK: - Discovery & Probe Models

struct ModelChoiceItem: Codable, Identifiable, Equatable {
    var id: String
    var name: String
}

struct DiscoverResponse: Codable {
    var data: [ModelChoiceItem]?
    var complete: Bool?
    var warning: String?
}

struct ImportModelsResponse: Codable {
    var added: [RouteItem]?
    var skipped: Int?
}

struct ProbeResponse: Codable {
    var ok: Bool
    var status: Int
    var durationMS: Int64

    enum CodingKeys: String, CodingKey {
        case ok, status
        case durationMS = "duration_ms"
    }
}

struct APIErrorEnvelope: Codable {
    struct Inner: Codable {
        var message: String
    }
    var error: Inner?
}

struct GenericOKResponse: Codable {
    var ok: Bool?
}

// MARK: - Self-Updater Models (/api/update/*)

struct UpdateReleaseItem: Codable, Equatable {
    var version: String
    var tagName: String?
    var name: String?
    var notes: String?
    var publishedAt: String?
    var releaseURL: String?
    var assetName: String?
    var assetURL: String?
    var assetSize: Int64?
    var sha256: String?
    var signature: String?

    enum CodingKeys: String, CodingKey {
        case version, name, notes, sha256, signature
        case tagName = "tag_name"
        case publishedAt = "published_at"
        case releaseURL = "release_url"
        case assetName = "asset_name"
        case assetURL = "asset_url"
        case assetSize = "asset_size"
    }
}

struct UpdateStateResponse: Codable, Equatable {
    var state: String
    var currentVersion: String
    var autoCheck: Bool
    var skippedVersion: String?
    var lastCheckedAt: String?
    var release: UpdateReleaseItem?
    var downloadedBytes: Int64?
    var totalBytes: Int64?
    var speedBPS: Int64?
    var stagedAppPath: String?
    var canInstallInPlace: Bool
    var installHint: String?
    var appBundlePath: String?
    var error: String?

    enum CodingKeys: String, CodingKey {
        case state, release, error
        case currentVersion = "current_version"
        case autoCheck = "auto_check"
        case skippedVersion = "skipped_version"
        case lastCheckedAt = "last_checked_at"
        case downloadedBytes = "downloaded_bytes"
        case totalBytes = "total_bytes"
        case speedBPS = "speed_bps"
        case stagedAppPath = "staged_app_path"
        case canInstallInPlace = "can_install_in_place"
        case installHint = "install_hint"
        case appBundlePath = "app_bundle_path"
    }

    var progressRatio: Double {
        let total = totalBytes ?? release?.assetSize ?? 0
        let done = downloadedBytes ?? 0
        guard total > 0 else { return 0 }
        return min(1, max(0, Double(done) / Double(total)))
    }

    var hasVisibleUpdateBadge: Bool {
        guard ["available", "downloading", "verifying", "ready"].contains(state) else { return false }
        if state == "available",
           let ver = release?.version, !ver.isEmpty,
           let skipped = skippedVersion, !skipped.isEmpty,
           ver == skipped {
            return false
        }
        return true
    }
}

// MARK: - Formatting Helpers

enum MakoFormat {
    static func bytes(_ value: Double?) -> String {
        guard let n = value, n.isFinite, n >= 0 else { return "—" }
        if n == 0 { return "0 B" }
        let mib: Double = 1024.0 * 1024.0
        let gib: Double = mib * 1024.0
        let tib: Double = gib * 1024.0
        if n >= tib { return String(format: "%.2f TiB", n / tib) }
        if n >= gib {
            let v = n / gib
            return v >= 100 ? String(format: "%.0f GiB", v) : String(format: "%.1f GiB", v)
        }
        if n >= mib {
            let v = n / mib
            return v >= 100 ? String(format: "%.0f MiB", v) : String(format: "%.1f MiB", v)
        }
        if n >= 1024 { return "\(Int(round(n / 1024))) KiB" }
        return "\(Int(round(n))) B"
    }

    static func speed(_ bps: Double?) -> String {
        guard let n = bps, n.isFinite, n > 0 else { return "—" }
        let mib: Double = 1024.0 * 1024.0
        let gib: Double = mib * 1024.0
        if n >= gib { return String(format: "%.2f GiB/s", n / gib) }
        if n >= mib { return String(format: "%.1f MiB/s", n / mib) }
        if n >= 1024 { return "\(Int(round(n / 1024))) KiB/s" }
        return "\(Int(round(n))) B/s"
    }

    static func compact(_ n: Int64) -> String {
        let d = Double(n)
        if d >= 1e9 { return String(format: d >= 1e11 ? "%.0fB" : "%.1fB", d / 1e9) }
        if d >= 1e6 { return String(format: d >= 1e8 ? "%.0fM" : "%.1fM", d / 1e6) }
        if d >= 1e3 { return String(format: d >= 1e5 ? "%.0fK" : "%.1fK", d / 1e3) }
        return NumberFormatter.localizedString(from: NSNumber(value: n), number: .decimal)
    }

    static func integer(_ n: Int64) -> String {
        NumberFormatter.localizedString(from: NSNumber(value: n), number: .decimal)
    }

    static func durationMS(_ ms: Double?) -> String {
        guard let v = ms, v.isFinite, v >= 0 else { return "—" }
        if v >= 1000 { return String(format: "%.2f s", v / 1000.0) }
        return "\(Int(round(v))) ms"
    }

    static func percent(_ ratio: Double?) -> String {
        guard let v = ratio, v.isFinite else { return "—" }
        return String(format: "%.1f%%", v * 100.0)
    }

    static func money(_ amount: Double?, currency: String) -> String {
        guard let v = amount, v.isFinite else { return "—" }
        let symbol = currency == "USD" ? "$" : "¥"
        if v > 0 && v < 0.01 { return "\(symbol)<0.01" }
        return String(format: "%@%.2f", symbol, v)
    }

    static func shortTime(_ iso: String) -> (time: String, date: String) {
        let f1 = ISO8601DateFormatter()
        f1.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let f2 = ISO8601DateFormatter()
        guard let d = f1.date(from: iso) ?? f2.date(from: iso) else {
            return (String(iso.prefix(19)), "")
        }
        let tf = DateFormatter()
        tf.dateFormat = "HH:mm:ss"
        let df = DateFormatter()
        df.dateFormat = "yyyy/M/d"
        return (tf.string(from: d), df.string(from: d))
    }
}
