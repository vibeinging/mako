package makocore

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unicode"
)

const (
	hubMirrorOfficial    = "hf"
	hubMirrorChina       = "hf-mirror"
	hubDefaultFreeMargin = 256 << 20
	hubMinExternalVol    = 4 << 30
	hubChunkSize         = 256 << 10
	hubMntReadOnlyFlag   = 0x1
	hubMntLocalFlag      = 0x1000
)

// HubCatalogItem describes a curated public GGUF model entry in the Model Hub.
type HubCatalogItem struct {
	ID                  string `json:"id"`
	Name                string `json:"name"`
	Arch                string `json:"arch"`
	Params              string `json:"params"`
	Quant               string `json:"quant"`
	EstBytes            int64  `json:"est_bytes"`
	MinRAMGiB           int    `json:"min_ram_gib"`
	RecommendedExternal bool   `json:"recommended_external"`
	HFRepo              string `json:"hf_repo"`
	Filename            string `json:"filename"`
	Summary             string `json:"summary"`
}

// HubVolume describes an available storage directory (internal disk, external volume, or custom directory).
type HubVolume struct {
	Path       string `json:"path"`
	Label      string `json:"label"`
	External   bool   `json:"external"`
	FreeBytes  uint64 `json:"free_bytes"`
	TotalBytes uint64 `json:"total_bytes"`
}

// HubJob captures the public state of a GGUF download job.
type HubJob struct {
	ID              string    `json:"id"`
	Name            string    `json:"name"`
	URL             string    `json:"url"`
	HFRepo          string    `json:"hf_repo,omitempty"`
	Mirror          string    `json:"mirror,omitempty"`
	TargetDir       string    `json:"target_dir"`
	Filename        string    `json:"filename"`
	OutputPath      string    `json:"output_path"`
	ModelID         string    `json:"model_id"`
	State           string    `json:"state"`
	DownloadedBytes int64     `json:"downloaded_bytes"`
	TotalBytes      int64     `json:"total_bytes"`
	SpeedBPS        int64     `json:"speed_bps"`
	SHA256          string    `json:"sha256,omitempty"`
	Error           string    `json:"error,omitempty"`
	External        bool      `json:"external"`
	CreatedAt       time.Time `json:"created_at"`
}

// HubState is returned by GET /api/hub/state.
type HubState struct {
	Catalog   []HubCatalogItem `json:"catalog"`
	Volumes   []HubVolume      `json:"volumes"`
	ExtraDirs []string         `json:"extra_dirs"`
	Mirror    string           `json:"mirror"`
	Jobs      []HubJob         `json:"jobs"`
}

// HubDownloadRequest is the payload accepted by POST /api/hub/download.
type HubDownloadRequest struct {
	URL         string `json:"url"`
	HFRepo      string `json:"hf_repo"`
	Filename    string `json:"filename"`
	Mirror      string `json:"mirror"`
	TargetDir   string `json:"target_dir"`
	SHA256      string `json:"sha256"`
	DisplayName string `json:"display_name"`
}

var (
	errHubDuplicateJob = errors.New("该模型文件已在下载中")
	errHubJobNotFound  = errors.New("下载任务不存在")
	hubHFRepoRE        = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,149}$`)
	hubSHA256RE        = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

// CuratedHubCatalog lists Mac-tested public GGUF entries with neutral technical metadata.
var CuratedHubCatalog = []HubCatalogItem{
	{
		ID:                  "qwen3-0.6b-q8_0",
		Name:                "Qwen3 0.6B",
		Arch:                "qwen3",
		Params:              "0.6B",
		Quant:               "Q8_0",
		EstBytes:            639446688, // ~610 MiB
		MinRAMGiB:           4,
		RecommendedExternal: false,
		HFRepo:              "Qwen/Qwen3-0.6B-GGUF",
		Filename:            "Qwen3-0.6B-Q8_0.gguf",
		Summary:             "超轻量级 8-bit 精度文本与工具调用模型，约 610 MiB，适合快速下载验证与低延迟轻量任务。",
	},
	{
		ID:                  "qwen3-4b-q4km",
		Name:                "Qwen3 4B",
		Arch:                "qwen3",
		Params:              "4B",
		Quant:               "Q4_K_M",
		EstBytes:            2497280128, // ~2.3 GiB
		MinRAMGiB:           8,
		RecommendedExternal: false,
		HFRepo:              "Qwen/Qwen3-4B-GGUF",
		Filename:            "Qwen3-4B-Q4_K_M.gguf",
		Summary:             "轻量级通用文本与对话模型，适合 8 GB 以上统一内存设备本地运行。",
	},
	{
		ID:                  "qwen3-8b-q4km",
		Name:                "Qwen3 8B",
		Arch:                "qwen3",
		Params:              "8B",
		Quant:               "Q4_K_M",
		EstBytes:            5027782720, // ~4.7 GiB
		MinRAMGiB:           16,
		RecommendedExternal: false,
		HFRepo:              "Qwen/Qwen3-8B-GGUF",
		Filename:            "Qwen3-8B-Q4_K_M.gguf",
		Summary:             "中尺寸通用模型，兼顾响应速度与多任务文本处理，建议 16 GB 以上统一内存。",
	},
	{
		ID:                  "qwen3-14b-q4km",
		Name:                "Qwen3 14B",
		Arch:                "qwen3",
		Params:              "14B",
		Quant:               "Q4_K_M",
		EstBytes:            9001753888, // ~8.4 GiB
		MinRAMGiB:           24,
		RecommendedExternal: false,
		HFRepo:              "Qwen/Qwen3-14B-GGUF",
		Filename:            "Qwen3-14B-Q4_K_M.gguf",
		Summary:             "14B 参数稠密模型，适合复杂文档分析与推理任务，建议 24 GB 以上统一内存。",
	},
	{
		ID:                  "qwen2.5-coder-7b-q4km",
		Name:                "Qwen2.5-Coder 7B Instruct",
		Arch:                "qwen2",
		Params:              "7B",
		Quant:               "Q4_K_M",
		EstBytes:            4683073536, // ~4.4 GiB
		MinRAMGiB:           16,
		RecommendedExternal: false,
		HFRepo:              "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
		Filename:            "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
		Summary:             "面向代码补全、脚本编写与重构任务优化的 7B 模型，建议 16 GB 以上统一内存。",
	},
	{
		ID:                  "llama-3.2-3b-q4km",
		Name:                "Llama 3.2 3B Instruct",
		Arch:                "llama",
		Params:              "3B",
		Quant:               "Q4_K_M",
		EstBytes:            2019377696, // ~1.9 GiB
		MinRAMGiB:           8,
		RecommendedExternal: false,
		HFRepo:              "bartowski/Llama-3.2-3B-Instruct-GGUF",
		Filename:            "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
		Summary:             "紧凑型指令模型，加载快且内存占用低，适合 8 GB 以上设备日常轻量调用。",
	},
	{
		ID:                  "qwen3-32b-q4km",
		Name:                "Qwen3 32B",
		Arch:                "qwen3",
		Params:              "32B",
		Quant:               "Q4_K_M",
		EstBytes:            19762149024, // ~18.4 GiB
		MinRAMGiB:           32,
		RecommendedExternal: true,
		HFRepo:              "Qwen/Qwen3-32B-GGUF",
		Filename:            "Qwen3-32B-Q4_K_M.gguf",
		Summary:             "32B 参数高阶推理与代码模型，文件约 18.4 GiB，建议存放于外置高速固态硬盘并配合 32 GB 以上内存使用。",
	},
}

type hubJobRuntime struct {
	seq        uint64
	id         string
	name       string
	url        string
	hfRepo     string
	mirror     string
	targetDir  string
	filename   string
	outputPath string
	modelID    string
	sha256     string
	external   bool
	createdAt  time.Time

	downloaded atomic.Int64
	total      atomic.Int64
	speed      atomic.Int64

	mu           sync.Mutex
	state        string
	errMsg       string
	deleteOnStop bool
	cancel       context.CancelFunc
	doneCh       chan struct{}
}

func (j *hubJobRuntime) snapshot() HubJob {
	j.mu.Lock()
	state := j.state
	errMsg := j.errMsg
	j.mu.Unlock()
	return HubJob{
		ID:              j.id,
		Name:            j.name,
		URL:             j.url,
		HFRepo:          j.hfRepo,
		Mirror:          j.mirror,
		TargetDir:       j.targetDir,
		Filename:        j.filename,
		OutputPath:      j.outputPath,
		ModelID:         j.modelID,
		State:           state,
		DownloadedBytes: j.downloaded.Load(),
		TotalBytes:      j.total.Load(),
		SpeedBPS:        j.speed.Load(),
		SHA256:          j.sha256,
		Error:           errMsg,
		External:        j.external,
		CreatedAt:       j.createdAt,
	}
}

type hubPrefs struct {
	Mirror string `json:"mirror"`
}

// HubManager manages curated GGUF catalog metadata, storage volume discovery,
// model_dirs.conf persistence, and resumable GGUF downloads.
type HubManager struct {
	dataDir       string
	volumesRoot   string
	minFreeMargin uint64
	client        *http.Client
	onComplete    func(modelID, displayName string) error

	mu     sync.Mutex
	mirror string
	jobs   []*hubJobRuntime
	jobSeq uint64
	wg     sync.WaitGroup
}

// NewHubManager creates a HubManager backed by dataDir.
func NewHubManager(dataDir string) *HubManager {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DisableCompression = true
	transport.ResponseHeaderTimeout = 30 * time.Second
	transport.TLSHandshakeTimeout = 15 * time.Second

	m := &HubManager{
		dataDir:       dataDir,
		volumesRoot:   "/Volumes",
		minFreeMargin: hubDefaultFreeMargin,
		mirror:        hubMirrorOfficial,
		jobs:          []*hubJobRuntime{},
		client: &http.Client{
			Transport: transport,
			CheckRedirect: func(req *http.Request, via []*http.Request) error {
				if len(via) >= 10 {
					return errors.New("下载重定向次数过多")
				}
				if err := validateDownloadURL(req.URL.String()); err != nil {
					return err
				}
				return nil
			},
		},
	}
	m.loadPrefs()
	return m
}

func (m *HubManager) defaultModelsDir() string {
	return filepath.Join(m.dataDir, "models")
}

func (m *HubManager) modelDirsConfPath() string {
	return filepath.Join(m.dataDir, "model_dirs.conf")
}

func (m *HubManager) prefsPath() string {
	return filepath.Join(m.dataDir, "hub_prefs.json")
}

func (m *HubManager) loadPrefs() {
	raw, err := os.ReadFile(m.prefsPath())
	if err != nil {
		return
	}
	var p hubPrefs
	if json.Unmarshal(raw, &p) == nil {
		if p.Mirror == hubMirrorOfficial || p.Mirror == hubMirrorChina {
			m.mirror = p.Mirror
		}
	}
}

func (m *HubManager) savePrefsLocked() {
	b, err := json.MarshalIndent(hubPrefs{Mirror: m.mirror}, "", "  ")
	if err != nil {
		return
	}
	_ = os.MkdirAll(m.dataDir, 0700)
	_ = WritePrivate(m.prefsPath(), b)
}

// Close cancels all active download jobs cleanly while preserving .part files for resume.
func (m *HubManager) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	for _, j := range m.jobs {
		j.mu.Lock()
		if j.state == "running" && j.cancel != nil {
			j.deleteOnStop = false
			j.cancel()
		}
		j.mu.Unlock()
	}
	m.mu.Unlock()
	m.wg.Wait()
	return nil
}

// State returns the full Model Hub snapshot.
func (m *HubManager) State() HubState {
	m.mu.Lock()
	mirror := m.mirror
	extraDirs := m.readExtraDirsLocked()
	jobsCopy := append([]*hubJobRuntime{}, m.jobs...)
	m.mu.Unlock()

	volumes := m.listVolumes(extraDirs)
	jobs := make([]HubJob, 0, len(jobsCopy))
	sort.Slice(jobsCopy, func(i, j int) bool {
		return jobsCopy[i].seq > jobsCopy[j].seq
	})
	for _, j := range jobsCopy {
		jobs = append(jobs, j.snapshot())
	}

	catalog := make([]HubCatalogItem, len(CuratedHubCatalog))
	copy(catalog, CuratedHubCatalog)

	return HubState{
		Catalog:   catalog,
		Volumes:   volumes,
		ExtraDirs: extraDirs,
		Mirror:    mirror,
		Jobs:      jobs,
	}
}

func (m *HubManager) readExtraDirsLocked() []string {
	out := []string{}
	f, err := os.Open(m.modelDirsConfPath())
	if err != nil {
		return out
	}
	defer f.Close()
	seen := map[string]bool{}
	sc := bufio.NewScanner(io.LimitReader(f, 256<<10))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		clean, err := validateHubDir(line)
		if err != nil {
			continue
		}
		if !seen[clean] {
			seen[clean] = true
			out = append(out, clean)
		}
	}
	return out
}

func (m *HubManager) writeExtraDirsLocked(dirs []string) error {
	if err := os.MkdirAll(m.dataDir, 0700); err != nil {
		return err
	}
	var b strings.Builder
	for _, d := range dirs {
		b.WriteString(d)
		b.WriteByte('\n')
	}
	return WritePrivate(m.modelDirsConfPath(), []byte(b.String()))
}

// AddExtraDir validates, creates (0700), and persists an extra model directory in model_dirs.conf.
func (m *HubManager) AddExtraDir(rawPath string) ([]string, []HubVolume, error) {
	clean, err := validateHubDir(rawPath)
	if err != nil {
		return nil, nil, err
	}
	if err := ensureDirectory(clean); err != nil {
		return nil, nil, err
	}

	m.mu.Lock()
	dirs := m.readExtraDirsLocked()
	exists := false
	for _, d := range dirs {
		if d == clean {
			exists = true
			break
		}
	}
	if !exists {
		dirs = append(dirs, clean)
		if err := m.writeExtraDirsLocked(dirs); err != nil {
			m.mu.Unlock()
			return nil, nil, fmt.Errorf("保存模型目录配置失败：%w", err)
		}
	}
	m.mu.Unlock()

	return dirs, m.listVolumes(dirs), nil
}

func (m *HubManager) listVolumes(extraDirs []string) []HubVolume {
	vols := []HubVolume{}
	seen := map[string]bool{}

	defaultDir := filepath.Clean(m.defaultModelsDir())
	freeBytes, totalBytes, _ := statfsForPath(defaultDir)
	vols = append(vols, HubVolume{
		Path:       defaultDir,
		Label:      "内置磁盘",
		External:   false,
		FreeBytes:  freeBytes,
		TotalBytes: totalBytes,
	})
	seen[defaultDir] = true

	// Single-level scan of /Volumes (never recursive).
	if entries, err := os.ReadDir(m.volumesRoot); err == nil {
		for _, entry := range entries {
			name := entry.Name()
			if name == "" || strings.HasPrefix(name, ".") {
				continue
			}
			mountPath := filepath.Join(m.volumesRoot, name)
			linfo, err := os.Lstat(mountPath)
			if err != nil {
				continue
			}
			if linfo.Mode()&os.ModeSymlink != 0 {
				target, rerr := os.Readlink(mountPath)
				if rerr != nil || filepath.Clean(target) == "/" {
					continue
				}
			}
			info, err := os.Stat(mountPath)
			if err != nil || !info.IsDir() {
				continue
			}
			var st syscall.Statfs_t
			if err := syscall.Statfs(mountPath, &st); err != nil {
				continue
			}
			if int8SliceToString(st.Mntonname[:]) == "/" {
				continue
			}
			if (st.Flags & hubMntReadOnlyFlag) != 0 {
				continue
			}
			volTotal := uint64(st.Blocks) * uint64(st.Bsize)
			if volTotal < hubMinExternalVol {
				continue
			}
			volFree := uint64(st.Bavail) * uint64(st.Bsize)
			suggested := filepath.Clean(filepath.Join(mountPath, "MakoModels"))
			if seen[suggested] {
				continue
			}
			seen[suggested] = true
			vols = append(vols, HubVolume{
				Path:       suggested,
				Label:      "外置盘 · " + name,
				External:   true,
				FreeBytes:  volFree,
				TotalBytes: volTotal,
			})
		}
	}

	// Append custom directories from model_dirs.conf not already listed.
	for _, dir := range extraDirs {
		clean := filepath.Clean(dir)
		if seen[clean] {
			continue
		}
		seen[clean] = true
		ext := isExternalVolumePath(clean)
		fBytes, tBytes, _ := statfsForPath(clean)
		base := filepath.Base(clean)
		label := "自定义目录 · " + base
		if ext {
			label = "外置目录 · " + base
		}
		vols = append(vols, HubVolume{
			Path:       clean,
			Label:      label,
			External:   ext,
			FreeBytes:  fBytes,
			TotalBytes: tBytes,
		})
	}

	return vols
}

// StartDownload validates a download request and starts a resumable background download job.
func (m *HubManager) StartDownload(req HubDownloadRequest) (HubJob, error) {
	mirror := strings.TrimSpace(req.Mirror)
	if mirror != "" && mirror != hubMirrorOfficial && mirror != hubMirrorChina {
		return HubJob{}, errors.New("下载源仅支持 hf 或 hf-mirror")
	}

	m.mu.Lock()
	if mirror == "" {
		mirror = m.mirror
	} else if mirror != m.mirror {
		m.mirror = mirror
		m.savePrefsLocked()
	}
	m.mu.Unlock()

	shaExpected := strings.ToLower(strings.TrimSpace(req.SHA256))
	if shaExpected != "" && !hubSHA256RE.MatchString(shaExpected) {
		return HubJob{}, errors.New("SHA-256 校验和必须为 64 位十六进制字符")
	}

	rawURL := strings.TrimSpace(req.URL)
	hfRepo := strings.TrimSpace(req.HFRepo)
	filename := strings.TrimSpace(req.Filename)
	var downloadURL string

	if rawURL != "" {
		if err := validateDownloadURL(rawURL); err != nil {
			return HubJob{}, err
		}
		u, _ := url.Parse(rawURL)
		if filename == "" {
			base := path.Base(u.Path)
			if unescaped, err := url.PathUnescape(base); err == nil {
				base = unescaped
			}
			filename = base
		}
		if err := validateGGUFFilename(filename); err != nil {
			return HubJob{}, err
		}
		downloadURL = rawURL
	} else {
		if err := validateHFRepo(hfRepo); err != nil {
			return HubJob{}, err
		}
		if err := validateGGUFFilename(filename); err != nil {
			return HubJob{}, err
		}
		downloadURL = buildMirrorDownloadURL(hfRepo, filename, mirror)
	}

	targetDir := strings.TrimSpace(req.TargetDir)
	if targetDir == "" {
		targetDir = m.defaultModelsDir()
	}
	cleanTargetDir, err := validateHubDir(targetDir)
	if err != nil {
		return HubJob{}, err
	}
	if err := ensureDirectory(cleanTargetDir); err != nil {
		return HubJob{}, err
	}

	finalPath := filepath.Join(cleanTargetDir, filename)
	partPath := finalPath + ".part"
	stem := strings.TrimSuffix(filename, filepath.Ext(filename))
	modelID := "mako/" + stem
	displayName := strings.TrimSpace(req.DisplayName)
	if displayName == "" {
		displayName = stem
	}
	if len([]rune(displayName)) > 100 {
		displayName = string([]rune(displayName)[:100])
	}

	var existingSize int64
	if st, statErr := os.Stat(partPath); statErr == nil && st.Mode().IsRegular() {
		existingSize = st.Size()
	}

	ctx, cancel := context.WithCancel(context.Background())

	m.mu.Lock()
	for _, existing := range m.jobs {
		existing.mu.Lock()
		isRunning := existing.state == "running"
		existing.mu.Unlock()
		if isRunning && existing.outputPath == finalPath {
			m.mu.Unlock()
			cancel()
			return HubJob{}, errHubDuplicateJob
		}
	}
	// Replace any older non-running job targeting the exact same output path to keep the list clean.
	filtered := m.jobs[:0]
	for _, existing := range m.jobs {
		existing.mu.Lock()
		isRunning := existing.state == "running"
		existing.mu.Unlock()
		if !isRunning && existing.outputPath == finalPath {
			continue
		}
		filtered = append(filtered, existing)
	}
	m.jobs = filtered

	m.jobSeq++
	job := &hubJobRuntime{
		seq:        m.jobSeq,
		id:         ID(),
		name:       displayName,
		url:        downloadURL,
		hfRepo:     hfRepo,
		mirror:     mirror,
		targetDir:  cleanTargetDir,
		filename:   filename,
		outputPath: finalPath,
		modelID:    modelID,
		sha256:     shaExpected,
		external:   isExternalVolumePath(cleanTargetDir),
		createdAt:  time.Now(),
		state:      "running",
		cancel:     cancel,
		doneCh:     make(chan struct{}),
	}
	job.downloaded.Store(existingSize)
	m.jobs = append(m.jobs, job)
	m.wg.Add(1)
	m.mu.Unlock()

	go m.runDownload(ctx, job)
	return job.snapshot(), nil
}

// CancelJob pauses or cancels a running download job, or prunes a finished/paused job when deletePart is true.
func (m *HubManager) CancelJob(id string, deletePart bool) (HubJob, bool, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return HubJob{}, false, errHubJobNotFound
	}

	m.mu.Lock()
	var target *hubJobRuntime
	targetIdx := -1
	for i, j := range m.jobs {
		if j.id == id {
			target = j
			targetIdx = i
			break
		}
	}
	if target == nil {
		m.mu.Unlock()
		return HubJob{}, false, errHubJobNotFound
	}

	target.mu.Lock()
	running := target.state == "running"
	doneCh := target.doneCh
	if running {
		target.deleteOnStop = deletePart
		if target.cancel != nil {
			target.cancel()
		}
	}
	target.mu.Unlock()

	if running {
		m.mu.Unlock()
		select {
		case <-doneCh:
		case <-time.After(5 * time.Second):
		}
		return target.snapshot(), false, nil
	}

	// Already terminal (done | error | cancelled | paused).
	if deletePart {
		target.mu.Lock()
		st := target.state
		target.mu.Unlock()
		if st == "paused" || st == "error" || st == "cancelled" {
			_ = os.Remove(target.outputPath + ".part")
		}
		snap := target.snapshot()
		m.jobs = append(m.jobs[:targetIdx], m.jobs[targetIdx+1:]...)
		m.mu.Unlock()
		return snap, true, nil
	}

	snap := target.snapshot()
	m.mu.Unlock()
	return snap, false, nil
}

func (m *HubManager) runDownload(ctx context.Context, job *hubJobRuntime) {
	defer m.wg.Done()
	defer close(job.doneCh)
	defer job.speed.Store(0)

	partPath := job.outputPath + ".part"
	finishCancelled := func() {
		job.mu.Lock()
		del := job.deleteOnStop
		if del {
			job.state = "cancelled"
		} else {
			job.state = "paused"
		}
		job.errMsg = ""
		job.mu.Unlock()
		if del {
			_ = os.Remove(partPath)
			job.downloaded.Store(0)
		}
	}
	finishError := func(msg string) {
		job.mu.Lock()
		job.state = "error"
		job.errMsg = msg
		job.mu.Unlock()
	}

	var alreadyComplete bool
	for attempt := 0; attempt < 2; attempt++ {
		if ctx.Err() != nil {
			finishCancelled()
			return
		}

		var existingSize int64
		if st, err := os.Stat(partPath); err == nil {
			if !st.Mode().IsRegular() {
				finishError("临时文件不是普通文件，无法写入")
				return
			}
			existingSize = st.Size()
		} else if !os.IsNotExist(err) {
			finishError("无法读取临时下载文件：" + err.Error())
			return
		}
		job.downloaded.Store(existingSize)

		req, err := http.NewRequestWithContext(ctx, "GET", job.url, nil)
		if err != nil {
			finishError("构造下载请求失败：" + err.Error())
			return
		}
		req.Header.Set("User-Agent", "Mako/"+Version)
		if existingSize > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", existingSize))
		}

		resp, err := m.client.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				finishCancelled()
				return
			}
			finishError("下载连接失败：" + err.Error())
			return
		}

		if resp.StatusCode == http.StatusRequestedRangeNotSatisfiable {
			cr := resp.Header.Get("Content-Range")
			_, _, total, ok := parseContentRange(cr)
			resp.Body.Close()
			if ok && total > 0 && existingSize == total {
				job.total.Store(total)
				alreadyComplete = true
				break
			}
			// Stale .part larger than server resource — restart cleanly once.
			_ = os.Remove(partPath)
			job.downloaded.Store(0)
			if attempt == 0 {
				continue
			}
			finishError("远端返回 HTTP 416，无法继续断点续传")
			return
		}

		var openFlags int
		var startOffset int64
		var totalBytes int64

		switch resp.StatusCode {
		case http.StatusPartialContent:
			crStart, _, crTotal, ok := parseContentRange(resp.Header.Get("Content-Range"))
			if ok && crStart >= 0 && crStart != existingSize {
				resp.Body.Close()
				finishError("远端返回的断点起始偏移与本地文件不一致")
				return
			}
			startOffset = existingSize
			if ok && crTotal > 0 {
				totalBytes = crTotal
			} else if resp.ContentLength >= 0 {
				totalBytes = existingSize + resp.ContentLength
			}
			openFlags = os.O_WRONLY | os.O_APPEND
		case http.StatusOK:
			startOffset = 0
			if resp.ContentLength >= 0 {
				totalBytes = resp.ContentLength
			}
			openFlags = os.O_WRONLY | os.O_CREATE | os.O_TRUNC
		default:
			code := resp.StatusCode
			resp.Body.Close()
			finishError(fmt.Sprintf("远端返回 HTTP %d，请检查模型地址或镜像源", code))
			return
		}

		if totalBytes > 0 {
			job.total.Store(totalBytes)
			remaining := totalBytes - startOffset
			if err := m.checkDiskSpace(job.targetDir, remaining); err != nil {
				resp.Body.Close()
				finishError(err.Error())
				return
			}
		}

		f, err := os.OpenFile(partPath, openFlags, 0600)
		if err != nil {
			resp.Body.Close()
			finishError("无法打开目标文件：" + err.Error())
			return
		}
		job.downloaded.Store(startOffset)

		streamErr := m.streamToFile(ctx, resp.Body, f, job)
		syncErr := f.Sync()
		closeErr := f.Close()
		resp.Body.Close()

		if streamErr != nil {
			if ctx.Err() != nil {
				finishCancelled()
				return
			}
			finishError("下载中断：" + streamErr.Error())
			return
		}
		if syncErr != nil {
			finishError("磁盘写入同步失败：" + syncErr.Error())
			return
		}
		if closeErr != nil {
			finishError("关闭临时文件失败：" + closeErr.Error())
			return
		}

		if totalBytes > 0 && job.downloaded.Load() < totalBytes {
			finishError("下载未完整结束，可点击继续进行断点续传")
			return
		}
		alreadyComplete = true
		break
	}

	if !alreadyComplete {
		return
	}

	if ctx.Err() != nil {
		finishCancelled()
		return
	}

	if job.sha256 != "" {
		actual, err := hashFileSHA256(ctx, partPath)
		if err != nil {
			if ctx.Err() != nil {
				finishCancelled()
				return
			}
			finishError("SHA-256 校验读取失败：" + err.Error())
			return
		}
		if actual != job.sha256 {
			_ = os.Remove(partPath)
			finishError("SHA-256 校验失败，已阻止发布损坏的模型文件")
			return
		}
	}

	if err := os.Rename(partPath, job.outputPath); err != nil {
		finishError("重命名模型文件失败：" + err.Error())
		return
	}

	if filepath.Clean(job.targetDir) != filepath.Clean(m.defaultModelsDir()) {
		_, _, _ = m.AddExtraDir(job.targetDir)
	}

	if m.onComplete != nil {
		if err := m.onComplete(job.modelID, job.name); err != nil {
			finishError("模型文件已保存，但自动加入模型库失败：" + err.Error())
			return
		}
	}

	job.speed.Store(0)
	job.mu.Lock()
	job.state = "done"
	job.errMsg = ""
	job.mu.Unlock()
}

func (m *HubManager) streamToFile(ctx context.Context, src io.Reader, dst *os.File, job *hubJobRuntime) error {
	buf := make([]byte, hubChunkSize)
	lastTick := time.Now()
	var windowBytes int64
	var smoothed float64

	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		n, rerr := src.Read(buf)
		if n > 0 {
			written := 0
			for written < n {
				w, werr := dst.Write(buf[written:n])
				if w > 0 {
					written += w
				}
				if werr != nil {
					return werr
				}
			}
			job.downloaded.Add(int64(n))
			windowBytes += int64(n)

			now := time.Now()
			dt := now.Sub(lastTick).Seconds()
			if dt >= 0.25 {
				inst := float64(windowBytes) / dt
				if smoothed <= 0 {
					smoothed = inst
				} else {
					smoothed = 0.7*smoothed + 0.3*inst
				}
				job.speed.Store(int64(smoothed))
				windowBytes = 0
				lastTick = now
			}
		}
		if rerr == io.EOF {
			return nil
		}
		if rerr != nil {
			return rerr
		}
	}
}

func (m *HubManager) checkDiskSpace(dir string, neededBytes int64) error {
	if neededBytes <= 0 {
		return nil
	}
	freeBytes, _, err := statfsForPath(dir)
	if err != nil {
		return nil
	}
	required := uint64(neededBytes) + m.minFreeMargin
	if freeBytes < required {
		return fmt.Errorf("目标磁盘空间不足：剩余约 %.1f GiB，需要至少 %.1f GiB（含安全余量）",
			float64(freeBytes)/(1024*1024*1024),
			float64(required)/(1024*1024*1024))
	}
	return nil
}

func hashFileSHA256(ctx context.Context, filePath string) (string, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	buf := make([]byte, hubChunkSize)
	for {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		n, rerr := f.Read(buf)
		if n > 0 {
			_, _ = h.Write(buf[:n])
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return "", rerr
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func validateDownloadURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || u.Hostname() == "" || u.User != nil {
		return errors.New("下载地址无效或包含不支持的凭据信息")
	}
	host := strings.ToLower(u.Hostname())
	ip := net.ParseIP(host)
	isLocal := host == "localhost" || (ip != nil && ip.IsLoopback())
	if u.Scheme == "https" {
		return nil
	}
	if u.Scheme == "http" && isLocal {
		return nil
	}
	return errors.New("仅允许 HTTPS 下载地址（本地测试允许 http://127.0.0.1 或 http://localhost）")
}

func validateHFRepo(repo string) error {
	if !hubHFRepoRE.MatchString(repo) || strings.Contains(repo, "..") {
		return errors.New("HuggingFace 仓库名格式应为 owner/repo")
	}
	parts := strings.SplitN(repo, "/", 2)
	if len(parts) != 2 || strings.HasPrefix(parts[0], ".") || strings.HasPrefix(parts[1], ".") {
		return errors.New("HuggingFace 仓库名格式无效")
	}
	return nil
}

func validateGGUFFilename(name string) error {
	if name == "" || len(name) > 200 {
		return errors.New("模型文件名不能为空且不超过 200 字符")
	}
	if strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") || strings.HasPrefix(name, ".") {
		return errors.New("模型文件名不允许包含路径分隔符、.. 或前导点")
	}
	if strings.IndexFunc(name, func(r rune) bool { return r < 0x20 || r == 0x7f || unicode.IsControl(r) }) >= 0 {
		return errors.New("模型文件名包含非法控制字符")
	}
	if filepath.Base(name) != name {
		return errors.New("模型文件名必须为单个文件名")
	}
	if !strings.HasSuffix(strings.ToLower(name), ".gguf") || len(name) <= 5 {
		return errors.New("仅支持 .gguf 格式的模型文件")
	}
	return nil
}

func validateHubDir(raw string) (string, error) {
	p := strings.TrimSpace(raw)
	if p == "" {
		return "", errors.New("目录路径不能为空")
	}
	if strings.IndexFunc(p, func(r rune) bool { return r < 0x20 || r == 0x7f }) >= 0 {
		return "", errors.New("目录路径包含非法控制字符")
	}
	if !filepath.IsAbs(p) {
		return "", errors.New("请填写绝对目录路径（以 / 开头）")
	}
	clean := filepath.Clean(p)
	if clean == "/" || clean == "/Volumes" {
		return "", errors.New("不能直接使用根目录或 /Volumes，请指定子目录")
	}
	return clean, nil
}

func ensureDirectory(dir string) error {
	if st, err := os.Stat(dir); err == nil {
		if !st.IsDir() {
			return errors.New("目标路径已存在且不是目录")
		}
		return nil
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("无法创建目录：%w", err)
	}
	return nil
}

func buildMirrorDownloadURL(repo, filename, mirror string) string {
	host := "https://huggingface.co"
	if mirror == hubMirrorChina {
		host = "https://hf-mirror.com"
	}
	return fmt.Sprintf("%s/%s/resolve/main/%s", host, repo, url.PathEscape(filename))
}

func parseContentRange(hdr string) (start, end, total int64, ok bool) {
	hdr = strings.TrimSpace(hdr)
	if !strings.HasPrefix(strings.ToLower(hdr), "bytes ") {
		return 0, 0, 0, false
	}
	rest := strings.TrimSpace(hdr[6:])
	slash := strings.IndexByte(rest, '/')
	if slash < 0 {
		return 0, 0, 0, false
	}
	rangePart := strings.TrimSpace(rest[:slash])
	totalPart := strings.TrimSpace(rest[slash+1:])

	total = -1
	if totalPart != "*" {
		t, err := strconv.ParseInt(totalPart, 10, 64)
		if err != nil || t < 0 {
			return 0, 0, 0, false
		}
		total = t
	}

	if rangePart == "*" {
		return -1, -1, total, true
	}
	dash := strings.IndexByte(rangePart, '-')
	if dash < 0 {
		return 0, 0, 0, false
	}
	s, err1 := strconv.ParseInt(strings.TrimSpace(rangePart[:dash]), 10, 64)
	e, err2 := strconv.ParseInt(strings.TrimSpace(rangePart[dash+1:]), 10, 64)
	if err1 != nil || err2 != nil || s < 0 || e < s {
		return 0, 0, 0, false
	}
	return s, e, total, true
}

func statfsForPath(p string) (freeBytes, totalBytes uint64, err error) {
	cur := filepath.Clean(p)
	for {
		var st syscall.Statfs_t
		if err = syscall.Statfs(cur, &st); err == nil {
			return uint64(st.Bavail) * uint64(st.Bsize), uint64(st.Blocks) * uint64(st.Bsize), nil
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return 0, 0, err
		}
		cur = parent
	}
}

func isExternalVolumePath(p string) bool {
	clean := filepath.Clean(p)
	if strings.HasPrefix(clean, "/Volumes/") {
		return true
	}
	cur := clean
	for {
		var st syscall.Statfs_t
		if err := syscall.Statfs(cur, &st); err == nil {
			mnt := int8SliceToString(st.Mntonname[:])
			if strings.HasPrefix(mnt, "/Volumes/") {
				return true
			}
			return (st.Flags & hubMntLocalFlag) == 0
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return false
		}
		cur = parent
	}
}

func int8SliceToString(b []int8) string {
	out := make([]byte, 0, len(b))
	for _, c := range b {
		if c == 0 {
			break
		}
		out = append(out, byte(c))
	}
	return string(out)
}

func (s *Server) handleHubAPI(w http.ResponseWriter, r *http.Request, sub string) {
	if s.Hub == nil {
		problem(w, 503, "模型中心管理器不可用")
		return
	}
	switch {
	case sub == "state" && r.Method == "GET":
		jsonOut(w, 200, s.Hub.State())
	case sub == "dirs" && r.Method == "POST":
		var in struct {
			Path string `json:"path"`
		}
		if err := decode(w, r, &in); err != nil {
			problem(w, 400, err.Error())
			return
		}
		clean, err := validateHubDir(in.Path)
		if err != nil {
			problem(w, 400, err.Error())
			return
		}
		dirs, vols, err := s.Hub.AddExtraDir(clean)
		if err != nil {
			problem(w, 400, err.Error())
			return
		}
		jsonOut(w, 200, map[string]any{
			"added":      clean,
			"extra_dirs": dirs,
			"volumes":    vols,
		})
	case sub == "download" && r.Method == "POST":
		var in HubDownloadRequest
		if err := decode(w, r, &in); err != nil {
			problem(w, 400, err.Error())
			return
		}
		job, err := s.Hub.StartDownload(in)
		if err != nil {
			if errors.Is(err, errHubDuplicateJob) {
				problem(w, 409, err.Error())
				return
			}
			problem(w, 400, err.Error())
			return
		}
		jsonOut(w, 200, job)
	case sub == "cancel" && r.Method == "POST":
		var in struct {
			ID         string `json:"id"`
			DeletePart bool   `json:"delete_part"`
		}
		if err := decode(w, r, &in); err != nil {
			problem(w, 400, err.Error())
			return
		}
		job, pruned, err := s.Hub.CancelJob(in.ID, in.DeletePart)
		if err != nil {
			if errors.Is(err, errHubJobNotFound) {
				problem(w, 404, err.Error())
				return
			}
			problem(w, 400, err.Error())
			return
		}
		jsonOut(w, 200, map[string]any{
			"ok":     true,
			"pruned": pruned,
			"job":    job,
		})
	default:
		problem(w, 404, "接口不存在")
	}
}
