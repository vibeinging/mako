package makocore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultNativeBaseURL    = "http://127.0.0.1:17322"
	nativePresetID          = "native-metal"
	nativeProviderName      = "Mako Native"
	nativeAccountName       = "本机 Metal 4"
	nativeAccountSlug       = "local"
	nativeLoadHeaderTimeout = 15 * time.Minute
)

// NativeStats captures last-request telemetry reported by md_serve.
type NativeStats struct {
	PromptTokens       int64   `json:"prompt_tokens"`
	CachedPrefixTokens int64   `json:"cached_prefix_tokens"`
	GeneratedTokens    int64   `json:"generated_tokens"`
	PrefillMS          float64 `json:"prefill_ms"`
	DecodeMS           float64 `json:"decode_ms"`
	TTFTMS             float64 `json:"ttft_ms"`
	PrefillTPS         float64 `json:"prefill_tps"`
	DecodeTPS          float64 `json:"decode_tps"`
	MTPAcceptRate      float64 `json:"mtp_accept_rate"`
	MeanAcceptLen      float64 `json:"mean_accept_len,omitempty"`
	DraftAcceptRate    float64 `json:"draft_accept_rate,omitempty"`
	DFlashDrafted      int64   `json:"dflash_drafted,omitempty"`
	DFlashAccepted     int64   `json:"dflash_accepted,omitempty"`
	NgramDrafted       int64   `json:"ngram_drafted,omitempty"`
	NgramAccepted      int64   `json:"ngram_accepted,omitempty"`
}

type NativeExpertCacheStatus struct {
	Active          bool    `json:"active"`
	CapacityBytes   uint64  `json:"capacity_bytes"`
	ResidentBytes   uint64  `json:"resident_bytes"`
	ExpertHitRate   float64 `json:"expert_hit_rate"`
	LayerHitRate    float64 `json:"layer_hit_rate"`
	LayerTraps      uint64  `json:"layer_traps"`
	SSDReadBytes    uint64  `json:"ssd_read_bytes"`
	NVMEMirrorBytes uint64  `json:"nvme_mirror_bytes"`
	IOWaitMS        float64 `json:"io_wait_ms"`
}

type NativeSlimStatus struct {
	Ready                  bool    `json:"ready"`
	ObservedTokens         uint64  `json:"observed_tokens"`
	MinRequiredTokens      uint64  `json:"min_required_tokens"`
	RetainedCoverage       float64 `json:"retained_coverage"`
	CurrentGPUBytes        uint64  `json:"current_gpu_bytes"`
	EstSlimGPUBytes        uint64  `json:"est_slim_gpu_bytes"`
	EstStandaloneFileBytes uint64  `json:"est_standalone_file_bytes"`
	EstExtPLEFileBytes     uint64  `json:"est_ext_ple_file_bytes"`
	ModelFingerprint       string  `json:"model_fingerprint"`
}

type NativePruneJob struct {
	ID            string  `json:"id"`
	State         string  `json:"state"`
	Stage         string  `json:"stage"`
	Progress      float64 `json:"progress"`
	SourceModel   string  `json:"source_model"`
	OutputPath    string  `json:"output_path"`
	OutputModelID string  `json:"output_model_id"`
	OrigGPUBytes  uint64  `json:"orig_gpu_bytes"`
	EstGPUBytes   uint64  `json:"est_gpu_bytes"`
	EstFileBytes  uint64  `json:"est_file_bytes"`
	ExternalPLE   bool    `json:"external_ple"`
	Error         string  `json:"error"`
}

type NativeFlashKVStatus struct {
	Active            bool    `json:"active"`
	Mode              string  `json:"mode"`
	Quant             string  `json:"quant"`
	Encrypted         bool    `json:"encrypted"`
	AsyncPrefetch     bool    `json:"async_prefetch"`
	MaxSeqLen         uint32  `json:"max_seq_len"`
	PhysGPUTokens     uint32  `json:"phys_gpu_tokens"`
	RefreshInterval   uint32  `json:"refresh_interval"`
	GPUKVBytes        uint64  `json:"gpu_kv_bytes"`
	FullEquivKVBytes  uint64  `json:"full_equiv_kv_bytes"`
	NVMEKVBytes       uint64  `json:"nvme_kv_bytes"`
	NVMEWriteBytes    uint64  `json:"nvme_write_bytes"`
	NVMEReadBytes     uint64  `json:"nvme_read_bytes"`
	Refreshes         uint64  `json:"refreshes"`
	AsyncPrefetchHits uint64  `json:"async_prefetch_hits"`
	IOWaitMS          float64 `json:"io_wait_ms"`
	DiskPrefixHits    uint64  `json:"disk_prefix_hits"`
	DiskPrefixSaves   uint64  `json:"disk_prefix_saves"`
	DiskPrefixBytes   uint64  `json:"disk_prefix_bytes"`
}

type nativeKVOptions struct {
	KVMode            string `json:"kv_mode,omitempty"`
	KVQuant           string `json:"kv_quant,omitempty"`
	KVRefreshInterval *int   `json:"kv_refresh_interval,omitempty"`
	PersistPrefixDisk *bool  `json:"persist_prefix_disk,omitempty"`
	MaxSeqLen         *int   `json:"max_seq_len,omitempty"`
}

func (o nativeKVOptions) valid() bool {
	return (o.KVMode == "" || o.KVMode == "auto" || o.KVMode == "full" || o.KVMode == "flash_kv") &&
		(o.KVQuant == "" || o.KVQuant == "fp16" || o.KVQuant == "q8_0") &&
		(o.KVRefreshInterval == nil || (*o.KVRefreshInterval >= 1 && *o.KVRefreshInterval <= 128)) &&
		(o.MaxSeqLen == nil || *o.MaxSeqLen == 0 || (*o.MaxSeqLen >= 256 && *o.MaxSeqLen <= 262144))
}

type NativeSoftMoEStatus struct {
	Active               bool    `json:"active"`
	Policy               string  `json:"policy"`
	TotalExperts         uint32  `json:"total_experts"`
	HotNativeExperts     uint32  `json:"hot_native_experts"`
	ColdQ2Experts        uint32  `json:"cold_q2_experts"`
	HotNativeBytes       uint64  `json:"hot_native_bytes"`
	ColdQ2Bytes          uint64  `json:"cold_q2_bytes"`
	OrigRoutedBytes      uint64  `json:"orig_routed_bytes"`
	Q2CacheHit           bool    `json:"q2cache_hit"`
	TranscodeMS          float64 `json:"transcode_ms"`
	TotalQerrFrob2       float64 `json:"total_qerr_frob2"`
	RetainedQerrFraction float64 `json:"retained_qerr_fraction"`
}

type nativeMemoryOptions struct {
	MemoryMode        string  `json:"memory_mode,omitempty"`
	MemoryBudgetBytes *uint64 `json:"memory_budget_bytes,omitempty"`
	SoftMoEPolicy     string  `json:"soft_moe_policy,omitempty"`
}

func (o nativeMemoryOptions) validMemory() bool {
	switch o.MemoryMode {
	case "", "auto", "full", "budget", "soft_moe":
	default:
		return false
	}
	switch o.SoftMoEPolicy {
	case "", "hybrid", "uniform_q2", "random", "reap", "qerr":
		return true
	default:
		return false
	}
}

// NativeEngineStatus mirrors GET /health & GET /v1/engine/status from md_serve.
type NativeEngineStatus struct {
	VisionCapable     bool                    `json:"vision_capable,omitempty"`
	VisionLoaded      bool                    `json:"vision_loaded,omitempty"`
	VisionGPUBytes    uint64                  `json:"vision_gpu_bytes,omitempty"`
	MmprojName        string                  `json:"mmproj_name,omitempty"`
	KVMode            string                  `json:"kv_mode"`
	KVQuant           string                  `json:"kv_quant"`
	KVRefreshInterval uint32                  `json:"kv_refresh_interval"`
	PersistPrefixDisk bool                    `json:"persist_prefix_disk"`
	FlashKV           NativeFlashKVStatus     `json:"flash_kv"`
	MemoryMode        string                  `json:"memory_mode"`
	MemoryBudgetBytes uint64                  `json:"memory_budget_bytes"`
	SoftMoEPolicy     string                  `json:"soft_moe_policy,omitempty"`
	SoftMoE           NativeSoftMoEStatus     `json:"soft_moe"`
	ExpertCache       NativeExpertCacheStatus `json:"expert_cache"`
	Slim              NativeSlimStatus        `json:"slim"`
	OK                bool                    `json:"ok"`
	Engine            string                  `json:"engine"`
	LoadedModel       string                  `json:"loaded_model"`
	Arch              string                  `json:"arch"`
	Busy              bool                    `json:"busy"`
	Warming           bool                    `json:"warming"`
	ExternalVolume    bool                    `json:"external_volume"`
	LoadingModel      string                  `json:"loading_model,omitempty"`
	LoadSubphase      string                  `json:"load_subphase,omitempty"`
	LoadDoneLayers    int                     `json:"load_done_layers,omitempty"`
	LoadTotalLayers   int                     `json:"load_total_layers,omitempty"`
	WarmDoneBytes     uint64                  `json:"warm_done_bytes,omitempty"`
	WarmTotalBytes    uint64                  `json:"warm_total_bytes,omitempty"`
	WarmBPS           uint64                  `json:"warm_bps,omitempty"`
	MTPEnabled        bool                    `json:"mtp_enabled"`
	DFlashEnabled     bool                    `json:"dflash_enabled"`
	SpecMode          string                  `json:"spec_mode"`
	MeanAcceptLen     float64                 `json:"mean_accept_len"`
	DraftAcceptRate   float64                 `json:"draft_accept_rate"`
	MemoryPressure    string                  `json:"memory_pressure"`
	GPUBytes          int64                   `json:"gpu_bytes"`
	CPUMmapBytes      int64                   `json:"cpu_mmap_bytes"`
	StateKVBytes      int64                   `json:"state_kv_bytes"`
	LastStats         NativeStats             `json:"last_stats"`
}

// NativeModelInfo mirrors entries returned by md_serve GET /v1/models.
type NativeModelInfo struct {
	Vision         bool   `json:"vision,omitempty"`
	ID             string `json:"id"`
	Object         string `json:"object,omitempty"`
	OwnedBy        string `json:"owned_by,omitempty"`
	Name           string `json:"name,omitempty"`
	Arch           string `json:"arch,omitempty"`
	SizeLabel      string `json:"size_label,omitempty"`
	SizeBytes      int64  `json:"size_bytes,omitempty"`
	Source         string `json:"source,omitempty"`
	Supported      bool   `json:"supported"`
	ExternalVolume bool   `json:"external_volume,omitempty"`
}

type nativeModelsResponse struct {
	Object   string            `json:"object"`
	Data     []NativeModelInfo `json:"data"`
	AllLocal []NativeModelInfo `json:"all_local"`
}

// NativeManager supervises the local md_serve Metal engine subprocess and
// exposes control-plane helpers for status, bootstrap, load, and unload.
type NativeManager struct {
	accountMu  sync.Mutex
	mu         sync.Mutex
	baseURL    string
	binaryPath string
	dataDir    string
	external   bool
	client     *http.Client
	cmd        *exec.Cmd
	waitCh     chan struct{}
}

func NewNativeManager() *NativeManager {
	t := &http.Transport{
		Proxy:                 nil,
		MaxIdleConns:          16,
		MaxIdleConnsPerHost:   16,
		ResponseHeaderTimeout: nativeLoadHeaderTimeout,
		DisableCompression:    true,
	}
	return &NativeManager{
		baseURL:    defaultNativeBaseURL,
		binaryPath: discoverNativeBinary(),
		client: &http.Client{
			Transport: t,
			CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}
}

func discoverNativeBinary() string {
	candidates := []string{}
	if exe, err := os.Executable(); err == nil && exe != "" {
		candidates = append(candidates, filepath.Join(filepath.Dir(exe), "md_serve"))
	}
	candidates = append(candidates, "build/engine/md_serve", "./build/engine/md_serve")
	for _, p := range candidates {
		info, err := os.Stat(p)
		if err != nil || info.IsDir() {
			continue
		}
		if info.Mode()&0111 != 0 {
			if abs, err := filepath.Abs(p); err == nil {
				return abs
			}
			return p
		}
	}
	return ""
}

func (m *NativeManager) BaseURL() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return strings.TrimRight(m.baseURL, "/")
}

func (m *NativeManager) SetBaseURL(u string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.baseURL = strings.TrimRight(strings.TrimSpace(u), "/")
}

func (m *NativeManager) SetDataDir(dir string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.dataDir = strings.TrimSpace(dir)
}

func (m *NativeManager) BinaryPath() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.binaryPath
}

func (m *NativeManager) SetBinaryPath(p string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.binaryPath = strings.TrimSpace(p)
}

func (m *NativeManager) External() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.external
}

func (m *NativeManager) SetExternal(v bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.external = v
}

// IsRunning reports whether a managed md_serve subprocess (or external daemon)
// is currently attached without performing a blocking network call.
func (m *NativeManager) IsRunning() bool {
	if m == nil {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.external || m.cmd != nil
}

func (m *NativeManager) IsNativeAccount(a Account) bool {
	if m == nil {
		return false
	}
	if a.PresetID == nativePresetID {
		return true
	}
	want := m.BaseURL() + "/v1"
	got := strings.TrimRight(strings.TrimSpace(a.BaseURL), "/")
	return got != "" && strings.EqualFold(got, want)
}

func (m *NativeManager) isNativeTargetURL(u *url.URL) bool {
	if m == nil || u == nil {
		return false
	}
	base, err := url.Parse(m.BaseURL())
	if err != nil || base.Host == "" {
		return false
	}
	return strings.EqualFold(u.Scheme, base.Scheme) && strings.EqualFold(u.Host, base.Host)
}

func (m *NativeManager) isHealthy(ctx context.Context) bool {
	return m.isHealthyURL(ctx, m.BaseURL())
}

func (m *NativeManager) isHealthyURL(ctx context.Context, base string) bool {
	base = strings.TrimRight(base, "/")
	if base == "" {
		return false
	}
	probeCtx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(probeCtx, "GET", base+"/health", nil)
	if err != nil {
		return false
	}
	resp, err := m.client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}

func discoverOllamaModelsDir() string {
	if v := strings.TrimSpace(os.Getenv("OLLAMA_MODELS")); v != "" {
		return v
	}
	// Check macOS launchd user environment first (common for Ollama.app GUI config).
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "launchctl", "getenv", "OLLAMA_MODELS").Output(); err == nil {
		if v := strings.TrimSpace(string(out)); v != "" {
			if fi, err := os.Stat(v); err == nil && fi.IsDir() {
				return v
			}
		}
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	// Read-only parse of common shell dotfiles for macOS LaunchServices GUI apps.
	var found string
	for _, rc := range []string{".zshenv", ".zprofile", ".zshrc", ".profile", ".bash_profile", ".bashrc"} {
		raw, err := os.ReadFile(filepath.Join(home, rc))
		if err != nil || len(raw) == 0 {
			continue
		}
		if len(raw) > 256<<10 {
			raw = raw[:256<<10]
		}
		for _, line := range strings.Split(string(raw), "\n") {
			s := strings.TrimSpace(line)
			if s == "" || strings.HasPrefix(s, "#") {
				continue
			}
			if strings.HasPrefix(s, "export") && len(s) > 6 && (s[6] == ' ' || s[6] == '\t') {
				s = strings.TrimSpace(s[6:])
			}
			if !strings.HasPrefix(s, "OLLAMA_MODELS=") {
				continue
			}
			val := strings.TrimSpace(strings.TrimPrefix(s, "OLLAMA_MODELS="))
			if len(val) >= 2 && (val[0] == '"' || val[0] == '\'') {
				q := val[0]
				if end := strings.IndexByte(val[1:], q); end >= 0 {
					val = val[1 : 1+end]
				} else {
					continue
				}
			} else if cut := strings.IndexAny(val, " \t\r;#"); cut >= 0 {
				val = val[:cut]
			}
			switch {
			case strings.HasPrefix(val, "~/"):
				val = filepath.Join(home, val[2:])
			case strings.HasPrefix(val, "$HOME/"):
				val = filepath.Join(home, val[6:])
			case strings.HasPrefix(val, "${HOME}/"):
				val = filepath.Join(home, val[8:])
			}
			if filepath.IsAbs(val) {
				found = val
			}
		}
	}
	if found != "" {
		if fi, err := os.Stat(found); err == nil && fi.IsDir() {
			return found
		}
	}
	return ""
}

// SupportsModel wakes the local native engine (if managed) and checks whether
// modelID is among the supported local models served by md_serve.
func (m *NativeManager) SupportsModel(ctx context.Context, modelID string) bool {
	modelID = strings.TrimSpace(modelID)
	if m == nil || modelID == "" {
		return false
	}
	if err := m.EnsureRunning(ctx); err != nil {
		return false
	}
	ml, err := m.fetchModels(ctx)
	if err != nil || ml == nil {
		return false
	}
	for _, item := range ml.Data {
		if strings.EqualFold(strings.TrimSpace(item.ID), modelID) {
			return true
		}
	}
	return false
}

// EnsureRunning verifies md_serve is reachable, spawning the managed subprocess
// if necessary and waiting up to 5 seconds for /health to respond.
func (m *NativeManager) EnsureRunning(ctx context.Context) error {
	if m == nil {
		return errors.New("原生引擎未初始化")
	}
	if m.isHealthy(ctx) {
		return nil
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	base := strings.TrimRight(m.baseURL, "/")
	if m.isHealthyURL(ctx, base) {
		return nil
	}
	if m.external {
		return errors.New("原生引擎服务未运行或无法连接")
	}
	if m.binaryPath == "" {
		m.binaryPath = discoverNativeBinary()
	}
	if m.binaryPath == "" {
		return errors.New("未找到原生引擎程序 md_serve，请先构建引擎")
	}

	parsed, err := url.Parse(base)
	if err != nil || parsed.Hostname() == "" {
		return errors.New("原生引擎监听地址不正确")
	}
	host := parsed.Hostname()
	port := parsed.Port()
	if port == "" {
		port = "17322"
	}

	if m.cmd == nil {
		cmd := exec.Command(m.binaryPath, "--host", host, "--port", port, "--parent", strconv.Itoa(os.Getpid()))
		env := append([]string{}, os.Environ()...)
		if m.dataDir != "" {
			env = append(env,
				"MAKO_DATA_DIR="+m.dataDir,
				"MAKO_MODELS_DIR="+filepath.Join(m.dataDir, "models"),
			)
		}
		if strings.TrimSpace(os.Getenv("OLLAMA_MODELS")) == "" {
			if ollamaDir := discoverOllamaModelsDir(); ollamaDir != "" {
				env = append(env, "OLLAMA_MODELS="+ollamaDir)
			}
		}
		cmd.Env = env
		cmd.Stdout = io.Discard
		cmd.Stderr = io.Discard
		if err := cmd.Start(); err != nil {
			return fmt.Errorf("无法启动原生引擎：%w", err)
		}
		waitCh := make(chan struct{})
		m.cmd = cmd
		m.waitCh = waitCh
		go func(c *exec.Cmd, ch chan struct{}) {
			_ = c.Wait()
			close(ch)
			m.mu.Lock()
			if m.cmd == c {
				m.cmd = nil
				m.waitCh = nil
			}
			m.mu.Unlock()
		}(cmd, waitCh)
	}

	waitCh := m.waitCh
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if m.isHealthyURL(ctx, base) {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-waitCh:
			return errors.New("原生引擎进程意外退出，请检查本机环境或模型目录")
		case <-time.After(100 * time.Millisecond):
		}
	}
	return errors.New("等待原生引擎就绪超时")
}

// Close gracefully terminates the managed md_serve child process if running.
func (m *NativeManager) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	cmd := m.cmd
	waitCh := m.waitCh
	m.mu.Unlock()
	if cmd == nil || cmd.Process == nil {
		return nil
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)
	if waitCh != nil {
		select {
		case <-waitCh:
			return nil
		case <-time.After(2 * time.Second):
			_ = cmd.Process.Kill()
			<-waitCh
		}
	}
	return nil
}

func (m *NativeManager) fetchStatus(ctx context.Context) (*NativeEngineStatus, error) {
	reqCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, "GET", m.BaseURL()+"/v1/engine/status", nil)
	if err != nil {
		return nil, err
	}
	resp, err := m.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("原生引擎状态返回 HTTP %d", resp.StatusCode)
	}
	var st NativeEngineStatus
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&st); err != nil {
		return nil, err
	}
	return &st, nil
}

func (m *NativeManager) fetchModels(ctx context.Context) (*nativeModelsResponse, error) {
	reqCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, "GET", m.BaseURL()+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	resp, err := m.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("原生引擎模型列表返回 HTTP %d", resp.StatusCode)
	}
	var out nativeModelsResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&out); err != nil {
		return nil, err
	}
	if out.Data == nil {
		out.Data = []NativeModelInfo{}
	}
	if out.AllLocal == nil {
		out.AllLocal = out.Data
	}
	return &out, nil
}

// nativeWakeTransport wraps an http.RoundTripper so requests aimed at the
// local md_serve address transparently wake the engine even when invoked
// directly (e.g. DiscoverModels).
type nativeWakeTransport struct {
	base   http.RoundTripper
	native *NativeManager
}

func (t *nativeWakeTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if t.native != nil && t.native.isNativeTargetURL(req.URL) {
		if err := t.native.EnsureRunning(req.Context()); err != nil {
			return nil, err
		}
		if t.native.client != nil && t.native.client.Transport != nil {
			return t.native.client.Transport.RoundTrip(req)
		}
	}
	return t.base.RoundTrip(req)
}

func (s *Server) findNativeAccount() (Account, bool) {
	if s.Native == nil {
		return Account{}, false
	}
	for _, a := range s.Store.Snapshot().Accounts {
		if s.Native.IsNativeAccount(a) {
			return a, true
		}
	}
	return Account{}, false
}

func (s *Server) routesForAccount(accountID string) []Route {
	out := []Route{}
	if accountID == "" {
		return out
	}
	for _, r := range s.Store.Snapshot().Routes {
		if r.AccountID == accountID {
			out = append(out, r)
		}
	}
	return out
}

func (s *Server) handleNativeAPI(w http.ResponseWriter, r *http.Request, sub string) {
	if s.Native == nil {
		problem(w, 503, "原生引擎管理器不可用")
		return
	}
	switch {
	case sub == "autopilot" && r.Method == "POST":
		var in struct {
			nativeKVOptions
			nativeMemoryOptions
			ReloadIfLoaded bool `json:"reload_if_loaded"`
		}
		if err := decode(w, r, &in); err != nil {
			problem(w, 400, err.Error())
			return
		}
		if !in.valid() {
			problem(w, 400, "请检查 KV 缓存设置和上下文长度")
			return
		}
		if !in.validMemory() {
			problem(w, 400, "请检查内存模式和软分层策略")
			return
		}
		if in.MemoryMode == "" {
			if (in.nativeKVOptions == (nativeKVOptions{}) && in.SoftMoEPolicy == "") || in.MemoryBudgetBytes != nil {
				problem(w, 400, "请选择有效的内存模式")
				return
			}
		} else {
			// Preserve the legacy three-field payload, including an explicit zero budget.
			if in.MemoryBudgetBytes == nil {
				in.MemoryBudgetBytes = new(uint64)
			}
		}
		if err := s.Native.EnsureRunning(r.Context()); err != nil {
			problem(w, 502, err.Error())
			return
		}
		s.forwardNativeControl(w, r, "/v1/engine/autopilot", in, nativeLoadHeaderTimeout)
	case sub == "prune" && (r.Method == "POST" || r.Method == "GET" || r.Method == "DELETE"):
		s.handleNativePrune(w, r)
	case sub == "status" && r.Method == "GET":
		s.handleNativeStatus(w, r)
	case sub == "bootstrap" && r.Method == "POST":
		s.handleNativeBootstrap(w, r)
	case sub == "load" && r.Method == "POST":
		s.handleNativeLoad(w, r)
	case sub == "unload" && r.Method == "POST":
		s.handleNativeUnload(w, r)
	default:
		problem(w, 404, "接口不存在")
	}
}

func (s *Server) handleNativePrune(w http.ResponseWriter, r *http.Request) {
	endpoint := "/v1/engine/prune"
	var payload any
	if r.Method == "GET" {
		endpoint += "/status"
	} else if r.Method == "POST" {
		in := struct {
			Model       string  `json:"model"`
			KeepRatio   float64 `json:"keep_ratio"`
			ExternalPLE bool    `json:"external_ple"`
			OutputName  string  `json:"output_name"`
		}{KeepRatio: 0.5, ExternalPLE: true}
		if err := decode(w, r, &in); err != nil {
			problem(w, 400, err.Error())
			return
		}
		in.Model = strings.TrimSpace(in.Model)
		if !validModelID(in.Model) || in.KeepRatio <= 0 || in.KeepRatio >= 1 {
			problem(w, 400, "请指定本机模型和有效的保留比例")
			return
		}
		payload = in
	}
	if err := s.Native.EnsureRunning(r.Context()); err != nil {
		problem(w, 502, err.Error())
		return
	}
	s.forwardNativeControl(w, r, endpoint, payload, 15*time.Second)
}

func (s *Server) importCompletedPrune(body []byte) error {
	var job NativePruneJob
	if err := json.Unmarshal(body, &job); err != nil || job.State == "" {
		return errors.New("无法读取精简进度")
	}
	id := strings.TrimSpace(job.OutputModelID)
	if job.State != "done" || id == "" {
		return nil
	}
	if !validModelID(id) {
		return errors.New("精简版模型 ID 无效")
	}
	acct, err := s.ensureNativeAccount()
	if err != nil {
		return err
	}
	_, _, err = s.Store.ImportModels(acct.ID, []ModelChoice{{ID: id, Name: id}})
	return err
}

func (s *Server) handleNativeStatus(w http.ResponseWriter, r *http.Request) {
	var errMsg string
	if r.URL.Query().Get("autostart") == "1" {
		if err := s.Native.EnsureRunning(r.Context()); err != nil {
			errMsg = err.Error()
		}
	}
	acct, hasAcct := s.findNativeAccount()
	accountID := ""
	imported := []Route{}
	if hasAcct {
		accountID = acct.ID
		imported = s.routesForAccount(acct.ID)
	}
	binPath := s.Native.BinaryPath()
	if binPath == "" && !s.Native.External() {
		if discovered := discoverNativeBinary(); discovered != "" {
			s.Native.SetBinaryPath(discovered)
			binPath = discovered
		}
	}

	running := false
	var status *NativeEngineStatus
	models := []NativeModelInfo{}
	allLocal := []NativeModelInfo{}

	if st, err := s.Native.fetchStatus(r.Context()); err == nil {
		running = true
		status = st
		if r.URL.Query().Get("models") != "0" {
			if ml, merr := s.Native.fetchModels(r.Context()); merr == nil {
				models = ml.Data
				allLocal = ml.AllLocal
			} else if errMsg == "" {
				errMsg = merr.Error()
			}
		}
	} else if errMsg == "" && s.Native.External() {
		errMsg = "原生引擎服务未连接"
	}

	available := running || s.Native.External() || binPath != ""
	jsonOut(w, 200, map[string]any{
		"available":       available,
		"running":         running,
		"binary_path":     binPath,
		"base_url":        s.Native.BaseURL(),
		"status":          status,
		"models":          models,
		"all_local":       allLocal,
		"account_id":      accountID,
		"imported_models": imported,
		"error":           errMsg,
	})
}

// Serialize first-time account creation across bootstrap and concurrent job polls.
// Store.ImportModels separately checks route uniqueness under its own lock.
func (s *Server) ensureNativeAccount() (Account, error) {
	s.Native.accountMu.Lock()
	defer s.Native.accountMu.Unlock()
	if acct, ok := s.findNativeAccount(); ok {
		return acct, nil
	}
	return s.Store.SaveAccount(Account{
		PresetID: nativePresetID, Provider: nativeProviderName, Name: nativeAccountName,
		Slug: nativeAccountSlug, BaseURL: s.Native.BaseURL() + "/v1", Protocol: "openai", Enabled: true,
	}, "local")
}

func (s *Server) handleNativeBootstrap(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Models []string `json:"models"`
	}
	r.Body = http.MaxBytesReader(w, r.Body, 512<<10)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		problem(w, 400, "请求体读取失败或超过 512 KB")
		return
	}
	if len(bytes.TrimSpace(raw)) > 0 {
		if err := json.Unmarshal(raw, &in); err != nil {
			problem(w, 400, "请求必须是 JSON 对象")
			return
		}
	}

	if err := s.Native.EnsureRunning(r.Context()); err != nil {
		problem(w, 502, err.Error())
		return
	}

	acct, err := s.ensureNativeAccount()
	if err != nil {
		problem(w, 400, err.Error())
		return
	}

	discovered, err := s.Native.fetchModels(r.Context())
	if err != nil {
		problem(w, 502, err.Error())
		return
	}

	supportedByID := map[string]NativeModelInfo{}
	supportedOrder := []NativeModelInfo{}
	seen := map[string]bool{}
	for _, m := range discovered.Data {
		id := strings.TrimSpace(m.ID)
		if id == "" || seen[id] {
			continue
		}
		seen[id] = true
		supportedByID[id] = m
		supportedOrder = append(supportedOrder, m)
	}
	for _, m := range discovered.AllLocal {
		id := strings.TrimSpace(m.ID)
		if id == "" || !m.Supported || seen[id] {
			continue
		}
		seen[id] = true
		supportedByID[id] = m
		supportedOrder = append(supportedOrder, m)
	}

	choices := []ModelChoice{}
	if len(in.Models) > 0 {
		reqSeen := map[string]bool{}
		for _, id := range in.Models {
			id = strings.TrimSpace(id)
			if id == "" || reqSeen[id] {
				continue
			}
			reqSeen[id] = true
			if info, ok := supportedByID[id]; ok {
				name := strings.TrimSpace(info.Name)
				if name == "" {
					name = info.ID
				}
				choices = append(choices, ModelChoice{ID: info.ID, Name: name})
			} else {
				choices = append(choices, ModelChoice{ID: id, Name: id})
			}
		}
	} else {
		for _, info := range supportedOrder {
			name := strings.TrimSpace(info.Name)
			if name == "" {
				name = info.ID
			}
			choices = append(choices, ModelChoice{ID: info.ID, Name: name})
		}
	}

	added := []Route{}
	skipped := 0
	if len(choices) > 0 {
		added, skipped, err = s.Store.ImportModels(acct.ID, choices)
		if err != nil {
			problem(w, 400, err.Error())
			return
		}
	}

	jsonOut(w, 200, map[string]any{
		"account": acct,
		"added":   added,
		"skipped": skipped,
		"routes":  s.routesForAccount(acct.ID),
	})
}

func (s *Server) handleNativeLoad(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Model string `json:"model"`
		nativeMemoryOptions
		EnableExpertProfile *bool `json:"enable_expert_profile,omitempty"`
		nativeKVOptions
		EnableMTP *bool `json:"enable_mtp,omitempty"`
	}
	if err := decode(w, r, &in); err != nil {
		problem(w, 400, err.Error())
		return
	}
	in.Model = strings.TrimSpace(in.Model)
	if in.Model == "" {
		problem(w, 400, "请指定要加载的本机模型 ID")
		return
	}
	if !in.validMemory() {
		problem(w, 400, "请检查内存模式和软分层策略")
		return
	}
	if !in.valid() {
		problem(w, 400, "请检查 KV 缓存设置和上下文长度")
		return
	}
	if err := s.Native.EnsureRunning(r.Context()); err != nil {
		problem(w, 502, err.Error())
		return
	}
	if in.EnableMTP == nil {
		enabled := true
		in.EnableMTP = &enabled
	}
	s.forwardNativeControl(w, r, "/v1/engine/load", in, nativeLoadHeaderTimeout)
}

func (s *Server) handleNativeUnload(w http.ResponseWriter, r *http.Request) {
	if !s.Native.isHealthy(r.Context()) {
		jsonOut(w, 200, NativeEngineStatus{OK: true, Engine: "mako-native-metal", SpecMode: "none"})
		return
	}
	s.forwardNativeControl(w, r, "/v1/engine/unload", map[string]any{}, 15*time.Second)
}

func (s *Server) forwardNativeControl(w http.ResponseWriter, r *http.Request, endpoint string, payload any, timeout time.Duration) {
	var body []byte
	var err error
	if payload != nil {
		body, err = json.Marshal(payload)
	}
	if err != nil {
		problem(w, 400, "请求数据不正确")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, r.Method, s.Native.BaseURL()+endpoint, bytes.NewReader(body))
	if err != nil {
		problem(w, 500, "请求无法构造")
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	resp, err := s.Native.client.Do(req)
	if err != nil {
		problem(w, 502, "无法连接到本机原生引擎")
		return
	}
	defer resp.Body.Close()
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		problem(w, 502, "原生引擎响应读取失败")
		return
	}
	if endpoint == "/v1/engine/prune/status" && resp.StatusCode == http.StatusOK {
		if err := s.importCompletedPrune(respBody); err != nil {
			problem(w, 502, err.Error())
			return
		}
	}
	w.Header().Set("Content-Type", firstNonEmpty(resp.Header.Get("Content-Type"), "application/json; charset=utf-8"))
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(respBody)
}
