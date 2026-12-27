package makocore

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultUpdateFeedURL     = "https://api.github.com/repos/vibeinging/mako/releases/latest"
	defaultUpdateInitialWait = 15 * time.Second
	defaultUpdateInterval    = 12 * time.Hour
	maxUpdateMetadataBytes   = 256 << 10
	maxUpdateAssetBytes      = 2 << 30
)

var defaultUpdateDownloadHosts = []string{
	"github.com",
	"objects.githubusercontent.com",
	"release-assets.githubusercontent.com",
}

var defaultUpdateFeedHosts = []string{
	"api.github.com",
	"github.com",
	"objects.githubusercontent.com",
	"release-assets.githubusercontent.com",
}

type UpdateReleaseInfo struct {
	Version        string `json:"version"`
	TagName        string `json:"tag_name,omitempty"`
	Name           string `json:"name,omitempty"`
	Notes          string `json:"notes,omitempty"`
	PublishedAt    string `json:"published_at,omitempty"`
	ReleaseURL     string `json:"release_url,omitempty"`
	AssetName      string `json:"asset_name,omitempty"`
	AssetURL       string `json:"asset_url,omitempty"`
	AssetSize      int64  `json:"asset_size,omitempty"`
	SHA256         string `json:"sha256,omitempty"`
	Signature      string `json:"signature,omitempty"`
	ManifestURL    string `json:"manifest_url,omitempty"`
	SHA256AssetURL string `json:"sha256_asset_url,omitempty"`
}

type UpdateManifest struct {
	Version    string `json:"version"`
	SHA256     string `json:"sha256"`
	Size       int64  `json:"size"`
	Ed25519Sig string `json:"ed25519_sig,omitempty"`
}

type UpdateState struct {
	State             string             `json:"state"`
	CurrentVersion    string             `json:"current_version"`
	AutoCheck         bool               `json:"auto_check"`
	SkippedVersion    string             `json:"skipped_version,omitempty"`
	LastCheckedAt     string             `json:"last_checked_at,omitempty"`
	Release           *UpdateReleaseInfo `json:"release,omitempty"`
	DownloadedBytes   int64              `json:"downloaded_bytes,omitempty"`
	TotalBytes        int64              `json:"total_bytes,omitempty"`
	SpeedBPS          int64              `json:"speed_bps,omitempty"`
	StagedAppPath     string             `json:"staged_app_path,omitempty"`
	CanInstallInPlace bool               `json:"can_install_in_place"`
	InstallHint       string             `json:"install_hint,omitempty"`
	AppBundlePath     string             `json:"app_bundle_path,omitempty"`
	Error             string             `json:"error,omitempty"`
}

type updaterPrefsDisk struct {
	AutoCheck        bool               `json:"auto_check"`
	SkippedVersion   string             `json:"skipped_version,omitempty"`
	LastCheckedAt    string             `json:"last_checked_at,omitempty"`
	LastKnownRelease *UpdateReleaseInfo `json:"last_known_release,omitempty"`
}

type githubRelease struct {
	TagName     string        `json:"tag_name"`
	Name        string        `json:"name"`
	Body        string        `json:"body"`
	HTMLURL     string        `json:"html_url"`
	PublishedAt string        `json:"published_at"`
	Draft       bool          `json:"draft"`
	Prerelease  bool          `json:"prerelease"`
	Assets      []githubAsset `json:"assets"`
}

type githubAsset struct {
	Name               string `json:"name"`
	BrowserDownloadURL string `json:"browser_download_url"`
	Size               int64  `json:"size"`
	Digest             string `json:"digest"`
}

type UpdaterManager struct {
	mu              sync.Mutex
	dataDir         string
	cacheDir        string
	logDir          string
	currentVersion  string
	feedURL         string
	allowedHosts    []string
	customHostsSet  bool
	ed25519PubKey   ed25519.PublicKey
	appBundlePath   string
	parentPID       int
	servicePID      int
	noRelaunch      bool
	initialWait     time.Duration
	checkInterval   time.Duration
	httpClient      *http.Client
	arch            string

	// State machine fields
	state           string
	autoCheck       bool
	skippedVersion  string
	lastCheckedAt   time.Time
	release         *UpdateReleaseInfo
	downloadedBytes int64
	totalBytes      int64
	speedBPS        int64
	stagedAppPath   string
	stageDir        string
	lastError       string

	// Active goroutine management
	downloadCancel context.CancelFunc
	downloadDone   chan struct{}
	started        bool
	closed         bool
	stopCh         chan struct{}
	bgDone         chan struct{}
}

func NewUpdaterManager(dataDir, cacheDir string) *UpdaterManager {
	if cacheDir == "" {
		if base, err := os.UserCacheDir(); err == nil && base != "" {
			cacheDir = filepath.Join(base, "Mako")
		} else {
			cacheDir = filepath.Join(dataDir, "cache")
		}
	}
	logDir := ""
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		logDir = filepath.Join(home, "Library", "Logs", "Mako")
	} else {
		logDir = filepath.Join(dataDir, "logs")
	}

	u := &UpdaterManager{
		dataDir:        dataDir,
		cacheDir:       cacheDir,
		logDir:         logDir,
		currentVersion: Version,
		feedURL:        defaultUpdateFeedURL,
		servicePID:     os.Getpid(),
		initialWait:    defaultUpdateInitialWait,
		checkInterval:  defaultUpdateInterval,
		arch:           runtime.GOARCH,
		state:          "idle",
		autoCheck:      true,
		stopCh:         make(chan struct{}),
		bgDone:         make(chan struct{}),
	}
	if rawKey := strings.TrimSpace(os.Getenv("MAKO_UPDATE_PUBKEY")); rawKey != "" {
		if pub, err := ParseEd25519PublicKey(rawKey); err == nil {
			u.ed25519PubKey = pub
		}
	}
	if rawFeed := strings.TrimSpace(os.Getenv("MAKO_UPDATE_FEED_URL")); rawFeed != "" {
		if parsed, err := url.Parse(rawFeed); err == nil && parsed != nil {
			scheme := strings.ToLower(parsed.Scheme)
			hostName := strings.ToLower(parsed.Hostname())
			if (scheme == "http" || scheme == "https") && isLoopbackHost(hostName) {
				u.SetFeedURL(rawFeed)
				u.SetAllowedHosts([]string{strings.ToLower(parsed.Host), hostName})
			}
		}
	}
	if os.Getenv("MAKO_UPDATER_NO_RELAUNCH") == "1" {
		u.noRelaunch = true
	}
	u.appBundlePath = detectAppBundleFromExecutable()
	u.httpClient = u.buildHTTPClient()
	u.loadPrefs()
	return u
}

func (u *UpdaterManager) buildHTTPClient() *http.Client {
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.ResponseHeaderTimeout = 30 * time.Second
	tr.TLSHandshakeTimeout = 15 * time.Second
	return &http.Client{
		Transport: tr,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("重定向次数过多")
			}
			if err := u.validateURL(req.URL.String(), false); err != nil {
				return fmt.Errorf("拒绝不受信任的重定向目标：%w", err)
			}
			return nil
		},
	}
}

func (u *UpdaterManager) SetFeedURL(raw string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if strings.TrimSpace(raw) != "" {
		u.feedURL = strings.TrimSpace(raw)
	}
}

func (u *UpdaterManager) SetAllowedHosts(hosts []string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	out := make([]string, 0, len(hosts))
	for _, h := range hosts {
		h = strings.ToLower(strings.TrimSpace(h))
		if h != "" {
			out = append(out, h)
		}
	}
	u.allowedHosts = out
	u.customHostsSet = true
}

func (u *UpdaterManager) SetPublicKey(pub ed25519.PublicKey) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if len(pub) == ed25519.PublicKeySize {
		u.ed25519PubKey = append(ed25519.PublicKey(nil), pub...)
	} else {
		u.ed25519PubKey = nil
	}
}

func (u *UpdaterManager) SetCurrentVersion(v string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if strings.TrimSpace(v) != "" {
		u.currentVersion = strings.TrimSpace(v)
	}
}

func (u *UpdaterManager) SetAppBundlePath(path string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if strings.TrimSpace(path) != "" {
		u.appBundlePath = filepath.Clean(strings.TrimSpace(path))
	}
}

func (u *UpdaterManager) SetParentPID(pid int) {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.parentPID = pid
}

func (u *UpdaterManager) SetServicePID(pid int) {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.servicePID = pid
}

func (u *UpdaterManager) SetLogDir(dir string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if strings.TrimSpace(dir) != "" {
		u.logDir = filepath.Clean(strings.TrimSpace(dir))
	}
}

func (u *UpdaterManager) SetNoRelaunch(v bool) {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.noRelaunch = v
}

func (u *UpdaterManager) prefsPath() string {
	return filepath.Join(u.dataDir, "updater.json")
}

func (u *UpdaterManager) loadPrefs() {
	b, err := os.ReadFile(u.prefsPath())
	if err != nil {
		return
	}
	var disk updaterPrefsDisk
	if err := json.Unmarshal(b, &disk); err != nil {
		return
	}
	u.autoCheck = disk.AutoCheck
	u.skippedVersion = strings.TrimSpace(disk.SkippedVersion)
	if disk.LastCheckedAt != "" {
		if ts, err := time.Parse(time.RFC3339, disk.LastCheckedAt); err == nil {
			u.lastCheckedAt = ts
		}
	}
	if disk.LastKnownRelease != nil && disk.LastKnownRelease.Version != "" {
		rel := *disk.LastKnownRelease
		u.release = &rel
		if compareSemver(u.currentVersion, rel.Version) < 0 {
			u.state = "available"
		} else {
			u.state = "up_to_date"
		}
	}
}

func (u *UpdaterManager) savePrefsLocked() error {
	if u.dataDir == "" {
		return nil
	}
	if err := os.MkdirAll(u.dataDir, 0700); err != nil {
		return err
	}
	disk := updaterPrefsDisk{
		AutoCheck:      u.autoCheck,
		SkippedVersion: u.skippedVersion,
	}
	if !u.lastCheckedAt.IsZero() {
		disk.LastCheckedAt = u.lastCheckedAt.UTC().Format(time.RFC3339)
	}
	if u.release != nil {
		rel := *u.release
		disk.LastKnownRelease = &rel
	}
	b, err := json.MarshalIndent(disk, "", "  ")
	if err != nil {
		return err
	}
	return WritePrivate(u.prefsPath(), append(b, '\n'))
}

func (u *UpdaterManager) Start() {
	u.mu.Lock()
	if u.started || u.closed {
		u.mu.Unlock()
		return
	}
	u.started = true
	initialWait := u.initialWait
	interval := u.checkInterval
	u.mu.Unlock()

	go func() {
		defer close(u.bgDone)
		timer := time.NewTimer(initialWait)
		defer timer.Stop()
		select {
		case <-timer.C:
			u.maybeAutoCheck(interval)
		case <-u.stopCh:
			return
		}
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				u.maybeAutoCheck(interval)
			case <-u.stopCh:
				return
			}
		}
	}()
}

func (u *UpdaterManager) maybeAutoCheck(interval time.Duration) {
	u.mu.Lock()
	should := u.autoCheck && !u.closed &&
		u.state != "downloading" && u.state != "verifying" && u.state != "ready" && u.state != "installing" &&
		(u.lastCheckedAt.IsZero() || time.Since(u.lastCheckedAt) >= interval)
	u.mu.Unlock()
	if !should {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, _ = u.CheckNow(ctx)
}

func (u *UpdaterManager) Close() error {
	u.mu.Lock()
	if u.closed {
		u.mu.Unlock()
		return nil
	}
	u.closed = true
	cancel := u.downloadCancel
	dlDone := u.downloadDone
	started := u.started
	close(u.stopCh)
	u.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if dlDone != nil {
		<-dlDone
	}
	if started {
		<-u.bgDone
	}
	return nil
}

func (u *UpdaterManager) Snapshot() UpdateState {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.snapshotLocked()
}

func (u *UpdaterManager) snapshotLocked() UpdateState {
	canInstall, hint := checkInstallEligibility(u.appBundlePath)
	st := UpdateState{
		State:             u.state,
		CurrentVersion:    u.currentVersion,
		AutoCheck:         u.autoCheck,
		SkippedVersion:    u.skippedVersion,
		DownloadedBytes:   u.downloadedBytes,
		TotalBytes:        u.totalBytes,
		SpeedBPS:          u.speedBPS,
		StagedAppPath:     u.stagedAppPath,
		CanInstallInPlace: canInstall,
		InstallHint:       hint,
		AppBundlePath:     u.appBundlePath,
		Error:             u.lastError,
	}
	if !u.lastCheckedAt.IsZero() {
		st.LastCheckedAt = u.lastCheckedAt.UTC().Format(time.RFC3339)
	}
	if u.release != nil {
		rel := *u.release
		st.Release = &rel
	}
	return st
}

func (u *UpdaterManager) UpdatePrefs(autoCheck *bool, skippedVersion *string) (UpdateState, error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if autoCheck != nil {
		u.autoCheck = *autoCheck
	}
	if skippedVersion != nil {
		u.skippedVersion = strings.TrimSpace(*skippedVersion)
	}
	if err := u.savePrefsLocked(); err != nil {
		return u.snapshotLocked(), err
	}
	return u.snapshotLocked(), nil
}

func (u *UpdaterManager) validateURL(raw string, isFeed bool) error {
	parsed, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || parsed == nil || parsed.Host == "" {
		return errors.New("无效的更新地址")
	}
	if parsed.User != nil {
		return errors.New("更新地址不允许包含认证信息")
	}
	hostFull := strings.ToLower(parsed.Host)
	hostName := strings.ToLower(parsed.Hostname())
	scheme := strings.ToLower(parsed.Scheme)

	u.mu.Lock()
	customSet := u.customHostsSet
	customHosts := append([]string(nil), u.allowedHosts...)
	u.mu.Unlock()

	if customSet {
		allowed := false
		for _, h := range customHosts {
			if h == hostFull || h == hostName {
				allowed = true
				break
			}
		}
		if !allowed {
			return fmt.Errorf("更新地址域名不在允许列表内：%s", hostName)
		}
		if scheme == "https" {
			return nil
		}
		if scheme == "http" && isLoopbackHost(hostName) {
			return nil
		}
		return errors.New("更新地址必须使用 HTTPS")
	}

	if scheme != "https" {
		return errors.New("更新地址必须使用 HTTPS")
	}
	list := defaultUpdateDownloadHosts
	if isFeed {
		list = defaultUpdateFeedHosts
	}
	for _, h := range list {
		if hostName == h {
			return nil
		}
	}
	return fmt.Errorf("更新地址域名不在允许列表内：%s", hostName)
}

func isLoopbackHost(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func (u *UpdaterManager) CheckNow(ctx context.Context) (UpdateState, error) {
	u.mu.Lock()
	if u.state == "downloading" || u.state == "verifying" || u.state == "installing" {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, nil
	}
	prevState := u.state
	prevVersion := ""
	if u.release != nil {
		prevVersion = u.release.Version
	}
	feedURL := u.feedURL
	curVer := u.currentVersion
	arch := u.arch
	u.state = "checking"
	u.lastError = ""
	u.mu.Unlock()

	if err := u.validateURL(feedURL, true); err != nil {
		return u.failCheck(err), err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, feedURL, nil)
	if err != nil {
		return u.failCheck(err), err
	}
	// Zero-telemetry request headers only.
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "Mako/"+curVer)

	resp, err := u.httpClient.Do(req)
	if err != nil {
		return u.failCheck(fmt.Errorf("检查更新失败：%w", err)), err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		// No published release yet; treat as up to date.
		u.mu.Lock()
		u.lastCheckedAt = time.Now().UTC()
		u.state = "up_to_date"
		u.lastError = ""
		_ = u.savePrefsLocked()
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		err := fmt.Errorf("检查更新返回异常状态（HTTP %d）", resp.StatusCode)
		return u.failCheck(err), err
	}

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxUpdateMetadataBytes))
	if err != nil {
		return u.failCheck(err), err
	}
	var gh githubRelease
	if err := json.Unmarshal(raw, &gh); err != nil {
		return u.failCheck(errors.New("无法解析 Release 元数据")), err
	}
	ver := normalizeVersionString(gh.TagName)
	if ver == "" {
		ver = normalizeVersionString(gh.Name)
	}
	if ver == "" {
		err := errors.New("Release 缺少版本号")
		return u.failCheck(err), err
	}

	info := &UpdateReleaseInfo{
		Version:     ver,
		TagName:     gh.TagName,
		Name:        gh.Name,
		Notes:       gh.Body,
		PublishedAt: gh.PublishedAt,
		ReleaseURL:  gh.HTMLURL,
	}

	// Match platform zip asset and optional verification sidecars.
	wantSuffix := "-macos-" + arch + ".zip"
	var zipAsset *githubAsset
	var shaAsset *githubAsset
	var manifestAsset *githubAsset

	for i := range gh.Assets {
		a := &gh.Assets[i]
		lower := strings.ToLower(a.Name)
		if strings.HasPrefix(lower, "mako-") && strings.HasSuffix(lower, wantSuffix) {
			zipAsset = a
			break
		}
	}
	for i := range gh.Assets {
		a := &gh.Assets[i]
		lower := strings.ToLower(a.Name)
		if zipAsset != nil && lower == strings.ToLower(zipAsset.Name)+".sha256" {
			shaAsset = a
		}
		if lower == "update-manifest.json" || lower == "update-manifest-"+arch+".json" {
			manifestAsset = a
		}
	}

	var apiDigest string
	if zipAsset != nil {
		info.AssetName = zipAsset.Name
		info.AssetURL = zipAsset.BrowserDownloadURL
		info.AssetSize = zipAsset.Size
		apiDigest = parseGitHubDigest(zipAsset.Digest)
	}
	if shaAsset != nil {
		info.SHA256AssetURL = shaAsset.BrowserDownloadURL
	}
	if manifestAsset != nil {
		info.ManifestURL = manifestAsset.BrowserDownloadURL
	}

	// Fetch update-manifest.json if present.
	var manifestDigest string
	if manifestAsset != nil && u.validateURL(manifestAsset.BrowserDownloadURL, false) == nil {
		if m, err := u.fetchManifest(ctx, manifestAsset.BrowserDownloadURL, curVer); err == nil {
			if m.Version == "" || normalizeVersionString(m.Version) == ver {
				if isValidSHA256Hex(m.SHA256) {
					manifestDigest = strings.ToLower(strings.TrimSpace(m.SHA256))
				}
				if m.Size > 0 && info.AssetSize == 0 {
					info.AssetSize = m.Size
				}
				if strings.TrimSpace(m.Ed25519Sig) != "" {
					info.Signature = strings.TrimSpace(m.Ed25519Sig)
				}
			}
		}
	}

	// Reconcile digest sources (fail closed if conflicting).
	if apiDigest != "" && manifestDigest != "" && apiDigest != manifestDigest {
		err := errors.New("Release 摘要与 update-manifest.json 不一致，已拒绝该更新")
		return u.failCheck(err), err
	}
	if manifestDigest != "" {
		info.SHA256 = manifestDigest
	} else if apiDigest != "" {
		info.SHA256 = apiDigest
	} else if shaAsset != nil && u.validateURL(shaAsset.BrowserDownloadURL, false) == nil {
		if sidecarDigest, err := u.fetchSHA256Sidecar(ctx, shaAsset.BrowserDownloadURL, curVer); err == nil {
			info.SHA256 = sidecarDigest
		}
	}

	u.mu.Lock()
	u.lastCheckedAt = time.Now().UTC()
	u.lastError = ""
	u.release = info

	cmp := compareSemver(u.currentVersion, info.Version)
	if cmp < 0 {
		if prevState == "ready" && prevVersion == info.Version && u.stagedAppPath != "" {
			if _, err := os.Stat(u.stagedAppPath); err == nil {
				u.state = "ready"
			} else {
				u.stagedAppPath = ""
				u.state = "available"
			}
		} else {
			u.state = "available"
		}
	} else {
		u.state = "up_to_date"
	}
	_ = u.savePrefsLocked()
	st := u.snapshotLocked()
	u.mu.Unlock()
	return st, nil
}

func (u *UpdaterManager) failCheck(err error) UpdateState {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.state = "error"
	u.lastError = err.Error()
	return u.snapshotLocked()
}

func (u *UpdaterManager) fetchManifest(ctx context.Context, rawURL, curVer string) (*UpdateManifest, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mako/"+curVer)
	resp, err := u.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxUpdateMetadataBytes))
	if err != nil {
		return nil, err
	}
	var m UpdateManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

func (u *UpdaterManager) fetchSHA256Sidecar(ctx context.Context, rawURL, curVer string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "Mako/"+curVer)
	resp, err := u.httpClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if err != nil {
		return "", err
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return "", errors.New("空的 .sha256 文件")
	}
	digest := strings.ToLower(strings.TrimSpace(fields[0]))
	if !isValidSHA256Hex(digest) {
		return "", errors.New("无效的 SHA-256 校验值")
	}
	return digest, nil
}

func (u *UpdaterManager) StartDownload() (UpdateState, error) {
	u.mu.Lock()
	if u.state == "downloading" || u.state == "verifying" || u.state == "installing" {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, nil
	}
	if u.release == nil || compareSemver(u.currentVersion, u.release.Version) >= 0 {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, errors.New("当前没有可下载的新版本")
	}
	rel := *u.release
	if rel.AssetURL == "" {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, errors.New("该版本未提供当前架构的 macOS 安装包，请前往 GitHub Release 手动下载")
	}
	if !isValidSHA256Hex(rel.SHA256) {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, errors.New("该版本缺少 SHA-256 校验信息，已拒绝自动下载，请前往 GitHub Release 手动下载")
	}
	u.mu.Unlock()

	if err := u.validateURL(rel.AssetURL, false); err != nil {
		u.mu.Lock()
		u.state = "error"
		u.lastError = err.Error()
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, err
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})

	u.mu.Lock()
	if u.state == "downloading" || u.state == "verifying" || u.state == "installing" {
		cancel()
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, nil
	}
	u.state = "downloading"
	u.lastError = ""
	u.downloadedBytes = 0
	u.totalBytes = rel.AssetSize
	u.speedBPS = 0
	u.downloadCancel = cancel
	u.downloadDone = done
	st := u.snapshotLocked()
	u.mu.Unlock()

	go func() {
		defer close(done)
		u.runDownloadAndVerify(ctx, rel)
	}()

	return st, nil
}

func (u *UpdaterManager) CancelDownload() UpdateState {
	u.mu.Lock()
	cancel := u.downloadCancel
	done := u.downloadDone
	u.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}
	return u.Snapshot()
}

func (u *UpdaterManager) runDownloadAndVerify(ctx context.Context, rel UpdateReleaseInfo) {
	fail := func(err error, deletePart bool, partPath string) {
		if deletePart && partPath != "" {
			_ = os.Remove(partPath)
		}
		u.mu.Lock()
		defer u.mu.Unlock()
		u.downloadCancel = nil
		u.speedBPS = 0
		if errors.Is(err, context.Canceled) {
			u.state = "available"
			u.lastError = ""
			return
		}
		u.state = "error"
		u.lastError = err.Error()
	}

	updatesDir := filepath.Join(u.cacheDir, "updates")
	if err := os.MkdirAll(updatesDir, 0700); err != nil {
		fail(fmt.Errorf("无法创建更新缓存目录：%w", err), false, "")
		return
	}
	_ = os.Chmod(updatesDir, 0700)

	safeVer := sanitizeVersionFileName(rel.Version)
	partPath := filepath.Join(updatesDir, fmt.Sprintf("Mako-%s.zip.part", safeVer))
	zipPath := filepath.Join(updatesDir, fmt.Sprintf("Mako-%s.zip", safeVer))

	// Check existing partial file for HTTP Range resume.
	var existingSize int64
	if st, err := os.Stat(partPath); err == nil && st.Mode().IsRegular() {
		existingSize = st.Size()
		if rel.AssetSize > 0 && existingSize > rel.AssetSize {
			_ = os.Remove(partPath)
			existingSize = 0
		}
	}

	alreadyDownloaded := rel.AssetSize > 0 && existingSize == rel.AssetSize
	if !alreadyDownloaded {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, rel.AssetURL, nil)
		if err != nil {
			fail(err, false, partPath)
			return
		}
		u.mu.Lock()
		curVer := u.currentVersion
		u.mu.Unlock()
		req.Header.Set("User-Agent", "Mako/"+curVer)
		if existingSize > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", existingSize))
		}

		resp, err := u.httpClient.Do(req)
		if err != nil {
			fail(err, false, partPath)
			return
		}
		defer resp.Body.Close()

		var out *os.File
		var downloaded int64
		var total int64

		switch resp.StatusCode {
		case http.StatusPartialContent:
			out, err = os.OpenFile(partPath, os.O_WRONLY|os.O_APPEND, 0600)
			if err != nil {
				fail(err, false, partPath)
				return
			}
			downloaded = existingSize
			total = parseContentRangeTotal(resp.Header.Get("Content-Range"))
			if total <= 0 && resp.ContentLength > 0 {
				total = existingSize + resp.ContentLength
			}
		case http.StatusOK:
			out, err = os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0600)
			if err != nil {
				fail(err, false, partPath)
				return
			}
			downloaded = 0
			total = resp.ContentLength
		case http.StatusRequestedRangeNotSatisfiable:
			if existingSize > 0 && (rel.AssetSize == 0 || existingSize == rel.AssetSize) {
				alreadyDownloaded = true
			} else {
				fail(errors.New("断点续传范围无效，请重新下载"), true, partPath)
				return
			}
		default:
			fail(fmt.Errorf("下载更新包失败（HTTP %d）", resp.StatusCode), false, partPath)
			return
		}

		if !alreadyDownloaded {
			if total <= 0 {
				total = rel.AssetSize
			}
			u.mu.Lock()
			u.downloadedBytes = downloaded
			u.totalBytes = total
			u.mu.Unlock()

			buf := make([]byte, 64<<10)
			lastTick := time.Now()
			var windowBytes int64
			for {
				n, rerr := resp.Body.Read(buf)
				if n > 0 {
					if downloaded+int64(n) > maxUpdateAssetBytes {
						_ = out.Close()
						fail(errors.New("更新包体积超过安全上限"), true, partPath)
						return
					}
					if _, werr := out.Write(buf[:n]); werr != nil {
						_ = out.Close()
						fail(werr, false, partPath)
						return
					}
					downloaded += int64(n)
					windowBytes += int64(n)
					now := time.Now()
					if elapsed := now.Sub(lastTick); elapsed >= 150*time.Millisecond {
						bps := int64(float64(windowBytes) / elapsed.Seconds())
						u.mu.Lock()
						u.downloadedBytes = downloaded
						if total > 0 {
							u.totalBytes = total
						}
						u.speedBPS = bps
						u.mu.Unlock()
						lastTick = now
						windowBytes = 0
					}
				}
				if rerr == io.EOF {
					break
				}
				if rerr != nil {
					_ = out.Close()
					fail(rerr, false, partPath)
					return
				}
			}
			if err := out.Sync(); err != nil {
				_ = out.Close()
				fail(err, false, partPath)
				return
			}
			if err := out.Close(); err != nil {
				fail(err, false, partPath)
				return
			}
			u.mu.Lock()
			u.downloadedBytes = downloaded
			if total <= 0 {
				u.totalBytes = downloaded
			}
			u.speedBPS = 0
			u.mu.Unlock()
		}
	}

	if ctx.Err() != nil {
		fail(ctx.Err(), false, partPath)
		return
	}

	// Phase 2: Verifying
	u.mu.Lock()
	u.state = "verifying"
	u.speedBPS = 0
	pubKey := append(ed25519.PublicKey(nil), u.ed25519PubKey...)
	currentBundle := u.appBundlePath
	u.mu.Unlock()

	// 1) Constant-time SHA-256 verification.
	actualSHA, actualSize, err := HashFileSHA256(partPath)
	if err != nil {
		fail(fmt.Errorf("校验更新包哈希失败：%w", err), true, partPath)
		return
	}
	expectedSHA := strings.ToLower(strings.TrimSpace(rel.SHA256))
	if subtle.ConstantTimeCompare([]byte(actualSHA), []byte(expectedSHA)) != 1 {
		fail(errors.New("更新包 SHA-256 校验不匹配，已删除损坏或被篡改的文件"), true, partPath)
		return
	}
	if rel.AssetSize > 0 && actualSize != rel.AssetSize {
		fail(fmt.Errorf("更新包大小不匹配（期望 %d 字节，实际 %d 字节）", rel.AssetSize, actualSize), true, partPath)
		return
	}

	// 2) Optional Ed25519 signature verification (fail closed when public key is configured).
	if len(pubKey) == ed25519.PublicKeySize {
		if strings.TrimSpace(rel.Signature) == "" {
			fail(errors.New("已启用 Ed25519 发布签名校验，但该版本缺少签名"), true, partPath)
			return
		}
		sigBytes, err := decodeEd25519Signature(rel.Signature)
		if err != nil {
			fail(fmt.Errorf("发布签名格式无效：%w", err), true, partPath)
			return
		}
		payload := buildUpdateSignPayload(rel.Version, actualSHA, actualSize)
		if !ed25519.Verify(pubKey, payload, sigBytes) {
			fail(errors.New("更新包 Ed25519 签名验证失败，已拒绝安装"), true, partPath)
			return
		}
	}

	// Move verified .part into .zip
	if err := os.Rename(partPath, zipPath); err != nil {
		fail(fmt.Errorf("移动已校验更新包失败：%w", err), true, partPath)
		return
	}

	// 3) Extract into fresh 0700 staging directory via ditto.
	stageDir := filepath.Join(updatesDir, fmt.Sprintf("stage-%s-%s", safeVer, ID()[:8]))
	if err := os.MkdirAll(stageDir, 0700); err != nil {
		fail(fmt.Errorf("创建更新暂存目录失败：%w", err), false, "")
		return
	}
	_ = os.Chmod(stageDir, 0700)
	cleanupStage := func() {
		_ = os.RemoveAll(stageDir)
	}

	extractCtx, extractCancel := context.WithTimeout(ctx, 2*time.Minute)
	dittoCmd := exec.CommandContext(extractCtx, "/usr/bin/ditto", "-x", "-k", zipPath, stageDir)
	if out, err := dittoCmd.CombinedOutput(); err != nil {
		extractCancel()
		cleanupStage()
		fail(fmt.Errorf("解压更新包失败：%s", strings.TrimSpace(string(out))), false, "")
		return
	}
	extractCancel()

	// 4) Verify bundle structure & symlink containment.
	stagedApp := filepath.Join(stageDir, "Mako.app")
	if err := verifyStagedBundleStructure(stageDir, stagedApp); err != nil {
		cleanupStage()
		fail(err, false, "")
		return
	}

	// 5) Strip quarantine xattr on verified staged bundle.
	xattrCtx, xattrCancel := context.WithTimeout(ctx, 15*time.Second)
	_ = exec.CommandContext(xattrCtx, "/usr/bin/xattr", "-dr", "com.apple.quarantine", stagedApp).Run()
	xattrCancel()

	// 6) Verify code signature & TeamIdentifier consistency.
	if err := verifyBundleCodeSignature(ctx, stagedApp, currentBundle); err != nil {
		cleanupStage()
		fail(err, false, "")
		return
	}

	// 7) Smoke-run staged mako-service version with 5s timeout.
	if err := smokeTestStagedService(ctx, stagedApp, rel.Version); err != nil {
		cleanupStage()
		fail(err, false, "")
		return
	}

	// 8) Clean previous stage dirs and mark ready.
	u.mu.Lock()
	oldStage := u.stageDir
	u.stageDir = stageDir
	u.stagedAppPath = stagedApp
	u.state = "ready"
	u.lastError = ""
	u.downloadCancel = nil
	u.mu.Unlock()

	if oldStage != "" && oldStage != stageDir {
		_ = os.RemoveAll(oldStage)
	}
	_ = os.Remove(zipPath)
}

func verifyStagedBundleStructure(stageDir, stagedApp string) error {
	realStage, err := filepath.EvalSymlinks(stageDir)
	if err != nil {
		return fmt.Errorf("无法解析暂存目录路径：%w", err)
	}
	appInfo, err := os.Lstat(stagedApp)
	if err != nil || !appInfo.IsDir() || appInfo.Mode()&os.ModeSymlink != 0 {
		return errors.New("更新包缺少有效的 Mako.app 目录")
	}
	realApp, err := filepath.EvalSymlinks(stagedApp)
	if err != nil || !isSubPath(realStage, realApp) {
		return errors.New("更新包 Mako.app 路径越界")
	}

	required := []struct {
		rel  string
		exec bool
	}{
		{"Contents/Info.plist", false},
		{"Contents/MacOS/Mako", true},
		{"Contents/MacOS/mako-service", true},
		{"Contents/MacOS/md_serve", true},
	}
	for _, req := range required {
		full := filepath.Join(stagedApp, req.rel)
		st, err := os.Lstat(full)
		if err != nil {
			return fmt.Errorf("更新包缺少必需文件：%s", req.rel)
		}
		if !st.Mode().IsRegular() || st.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("更新包文件类型不安全：%s", req.rel)
		}
		resolved, err := filepath.EvalSymlinks(full)
		if err != nil || !isSubPath(realStage, resolved) {
			return fmt.Errorf("更新包文件路径越界：%s", req.rel)
		}
		if req.exec && st.Mode().Perm()&0111 == 0 {
			return fmt.Errorf("更新包可执行文件缺少执行权限：%s", req.rel)
		}
	}
	return nil
}

func isSubPath(parent, child string) bool {
	parent = filepath.Clean(parent)
	child = filepath.Clean(child)
	if parent == child {
		return true
	}
	return strings.HasPrefix(child, parent+string(os.PathSeparator))
}

func verifyBundleCodeSignature(ctx context.Context, stagedApp, currentBundle string) error {
	csCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(csCtx, "/usr/bin/codesign", "--verify", "--deep", "--strict", stagedApp)
	if out, err := cmd.CombinedOutput(); err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return fmt.Errorf("更新包代码签名校验失败：%s", msg)
	}

	if currentBundle != "" {
		if st, err := os.Stat(currentBundle); err == nil && st.IsDir() {
			curTeam := readBundleTeamIdentifier(csCtx, currentBundle)
			if curTeam != "" && curTeam != "not set" {
				stagedTeam := readBundleTeamIdentifier(csCtx, stagedApp)
				if stagedTeam != curTeam {
					return fmt.Errorf("更新包开发者团队标识不匹配（当前：%s，更新包：%s）", curTeam, stagedTeam)
				}
			}
		}
	}
	return nil
}

func readBundleTeamIdentifier(ctx context.Context, appPath string) string {
	cmd := exec.CommandContext(ctx, "/usr/bin/codesign", "-dv", appPath)
	out, err := cmd.CombinedOutput()
	if err != nil && len(out) == 0 {
		return ""
	}
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "TeamIdentifier=") {
			return strings.TrimSpace(strings.TrimPrefix(line, "TeamIdentifier="))
		}
	}
	return ""
}

func smokeTestStagedService(ctx context.Context, stagedApp, targetVersion string) error {
	svcPath := filepath.Join(stagedApp, "Contents", "MacOS", "mako-service")
	smokeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(smokeCtx, svcPath, "version")
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("新版本服务自检失败：%w", err)
	}
	got := normalizeVersionString(string(out))
	want := normalizeVersionString(targetVersion)
	if got != want {
		return fmt.Errorf("新版本服务自检版本号不匹配（期望 %s，实际 %s）", want, got)
	}
	return nil
}

func (u *UpdaterManager) InstallReady() (UpdateState, error) {
	u.mu.Lock()
	if u.state != "ready" || u.stagedAppPath == "" || u.stageDir == "" {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, errors.New("尚无已校验就绪的更新包")
	}
	targetApp := u.appBundlePath
	canInstall, hint := checkInstallEligibility(targetApp)
	if !canInstall {
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, errors.New(hint)
	}
	stagedApp := u.stagedAppPath
	stageDir := u.stageDir
	appPID := u.parentPID
	svcPID := u.servicePID
	logDir := u.logDir
	noRelaunch := u.noRelaunch
	u.state = "installing"
	u.lastError = ""
	u.mu.Unlock()

	if _, err := os.Stat(stagedApp); err != nil {
		u.mu.Lock()
		u.state = "error"
		u.lastError = "暂存更新包已丢失，请重新下载"
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, errors.New(st.Error)
	}

	backupApp := fmt.Sprintf("%s.mako-backup-%d", targetApp, os.Getpid())
	logFile := filepath.Join(logDir, "updater.log")
	scriptPath := filepath.Join(stageDir, "apply_update.sh")
	script := buildApplyUpdateScript(appPID, svcPID, targetApp, stagedApp, backupApp, stageDir, logFile)
	if err := os.WriteFile(scriptPath, []byte(script), 0700); err != nil {
		u.mu.Lock()
		u.state = "error"
		u.lastError = fmt.Sprintf("写入安装脚本失败：%v", err)
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, err
	}
	_ = os.Chmod(scriptPath, 0700)

	cmd := exec.Command("/bin/bash", scriptPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	env := os.Environ()
	if noRelaunch {
		env = append(env, "MAKO_UPDATER_NO_RELAUNCH=1")
	}
	cmd.Env = env
	if err := cmd.Start(); err != nil {
		u.mu.Lock()
		u.state = "error"
		u.lastError = fmt.Sprintf("启动安装程序失败：%v", err)
		st := u.snapshotLocked()
		u.mu.Unlock()
		return st, err
	}
	_ = cmd.Process.Release()

	return u.Snapshot(), nil
}

func shellSingleQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "'\"'\"'") + "'"
}

func buildApplyUpdateScript(appPID, svcPID int, targetApp, stagedApp, backupApp, stageDir, logFile string) string {
	var b strings.Builder
	b.WriteString("#!/bin/bash\n")
	b.WriteString("set -u\n")
	fmt.Fprintf(&b, "APP_PID=%d\n", appPID)
	fmt.Fprintf(&b, "SVC_PID=%d\n", svcPID)
	fmt.Fprintf(&b, "TARGET_APP=%s\n", shellSingleQuote(targetApp))
	fmt.Fprintf(&b, "STAGED_APP=%s\n", shellSingleQuote(stagedApp))
	fmt.Fprintf(&b, "BACKUP_APP=%s\n", shellSingleQuote(backupApp))
	fmt.Fprintf(&b, "STAGE_DIR=%s\n", shellSingleQuote(stageDir))
	fmt.Fprintf(&b, "LOG_FILE=%s\n", shellSingleQuote(logFile))
	b.WriteString(`NO_RELAUNCH="${MAKO_UPDATER_NO_RELAUNCH:-0}"

mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true
exec >>"$LOG_FILE" 2>&1
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Starting Mako update swap: $STAGED_APP -> $TARGET_APP"

wait_pid() {
  local pid="$1"
  if [ -z "$pid" ] || [ "$pid" -le 1 ] 2>/dev/null; then
    return 0
  fi
  local ticks=0
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$ticks" -eq 80 ]; then
      echo "Sending SIGTERM to pid $pid"
      kill -TERM "$pid" 2>/dev/null || true
    fi
    if [ "$ticks" -ge 120 ]; then
      echo "Timed out waiting for pid $pid to exit"
      return 1
    fi
    sleep 0.1
    ticks=$((ticks + 1))
  done
  return 0
}

wait_pid "$APP_PID" || true
wait_pid "$SVC_PID" || true

if [ -e "$BACKUP_APP" ]; then
  rm -rf "$BACKUP_APP"
fi

if [ -e "$TARGET_APP" ]; then
  if ! mv "$TARGET_APP" "$BACKUP_APP"; then
    echo "ERROR: failed to move current app to backup"
    exit 1
  fi
fi

if ! mv "$STAGED_APP" "$TARGET_APP"; then
  echo "ERROR: failed to move staged app into place; rolling back"
  rm -rf "$TARGET_APP"
  if [ -e "$BACKUP_APP" ]; then
    mv "$BACKUP_APP" "$TARGET_APP" || echo "CRITICAL: rollback failed"
  fi
  exit 1
fi

echo "Swap succeeded; cleaning backup and staging dir"
rm -rf "$BACKUP_APP" "$STAGE_DIR"

if [ "$NO_RELAUNCH" != "1" ]; then
  echo "Relaunching $TARGET_APP"
  /usr/bin/open -n "$TARGET_APP" || true
else
  echo "Skipping relaunch (MAKO_UPDATER_NO_RELAUNCH=1)"
fi
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Update completed"
`)
	return b.String()
}

func detectAppBundleFromExecutable() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	candidates := []string{exe}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil && resolved != exe {
		candidates = append(candidates, resolved)
	}
	for _, p := range candidates {
		dir := filepath.Dir(p)
		if filepath.Base(dir) == "MacOS" {
			contents := filepath.Dir(dir)
			if filepath.Base(contents) == "Contents" {
				bundle := filepath.Dir(contents)
				if strings.HasSuffix(strings.ToLower(bundle), ".app") {
					return bundle
				}
			}
		}
	}
	return ""
}

func checkInstallEligibility(bundlePath string) (bool, string) {
	p := strings.TrimSpace(bundlePath)
	if p == "" || !strings.HasSuffix(strings.ToLower(p), ".app") {
		return false, "当前未从 Mako.app 运行，无法原地替换；请前往 GitHub Release 手动下载安装。"
	}
	st, err := os.Stat(p)
	if err != nil || !st.IsDir() {
		return false, "未找到有效的 Mako.app 安装路径，请前往 GitHub Release 手动下载安装。"
	}
	resolved := p
	if r, err := filepath.EvalSymlinks(p); err == nil {
		resolved = r
	}
	if strings.Contains(p, "/AppTranslocation/") || strings.Contains(resolved, "/AppTranslocation/") {
		return false, "Mako 正在 macOS 安全隔离路径中运行，请先将 Mako.app 拖入「应用程序」文件夹后重启，再应用更新。"
	}
	parent := filepath.Dir(resolved)
	if !isDirWritable(parent) {
		if strings.HasPrefix(p, "/Volumes/") || strings.HasPrefix(resolved, "/Volumes/") {
			return false, "当前 Mako 位于只读磁盘映像或外置卷（/Volumes/），请将其拖入「应用程序」文件夹后再应用更新。"
		}
		return false, "当前应用所在目录缺少写入权限，无法原地替换；请前往 GitHub Release 手动下载更新。"
	}
	return true, ""
}

func isDirWritable(dir string) bool {
	f, err := os.CreateTemp(dir, ".mako-update-probe-*")
	if err != nil {
		return false
	}
	name := f.Name()
	_ = f.Close()
	_ = os.Remove(name)
	return true
}

// MARK: - HTTP API Handler

func (s *Server) handleUpdateAPI(w http.ResponseWriter, r *http.Request, sub string) {
	if s.Updater == nil {
		problem(w, 503, "更新服务不可用")
		return
	}
	switch {
	case sub == "state" && r.Method == http.MethodGet:
		jsonOut(w, 200, s.Updater.Snapshot())
	case sub == "check" && r.Method == http.MethodPost:
		st, _ := s.Updater.CheckNow(r.Context())
		jsonOut(w, 200, st)
	case sub == "prefs" && r.Method == http.MethodPost:
		var in struct {
			AutoCheck      *bool   `json:"auto_check"`
			SkippedVersion *string `json:"skipped_version"`
		}
		if err := decode(w, r, &in); err != nil {
			problem(w, 400, err.Error())
			return
		}
		st, err := s.Updater.UpdatePrefs(in.AutoCheck, in.SkippedVersion)
		if err != nil {
			problem(w, 500, err.Error())
			return
		}
		jsonOut(w, 200, st)
	case sub == "download" && r.Method == http.MethodPost:
		st, err := s.Updater.StartDownload()
		if err != nil {
			problem(w, 400, err.Error())
			return
		}
		jsonOut(w, 200, st)
	case sub == "cancel" && r.Method == http.MethodPost:
		jsonOut(w, 200, s.Updater.CancelDownload())
	case sub == "install" && r.Method == http.MethodPost:
		st, err := s.Updater.InstallReady()
		if err != nil {
			problem(w, 400, err.Error())
			return
		}
		jsonOut(w, 200, st)
	default:
		problem(w, 404, "接口不存在")
	}
}

// MARK: - Semver & Cryptographic Helpers

func normalizeVersionString(raw string) string {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "v") || strings.HasPrefix(s, "V") {
		s = s[1:]
	}
	return strings.TrimSpace(s)
}

func compareSemver(current, candidate string) int {
	aCore, aPre := splitSemver(current)
	bCore, bPre := splitSemver(candidate)
	for i := 0; i < 3; i++ {
		if aCore[i] < bCore[i] {
			return -1
		}
		if aCore[i] > bCore[i] {
			return 1
		}
	}
	if aPre == "" && bPre == "" {
		return 0
	}
	if aPre == "" {
		return 1
	}
	if bPre == "" {
		return -1
	}
	aParts := strings.Split(aPre, ".")
	bParts := strings.Split(bPre, ".")
	n := len(aParts)
	if len(bParts) < n {
		n = len(bParts)
	}
	for i := 0; i < n; i++ {
		if aParts[i] == bParts[i] {
			continue
		}
		ai, aErr := strconv.Atoi(aParts[i])
		bi, bErr := strconv.Atoi(bParts[i])
		switch {
		case aErr == nil && bErr == nil:
			if ai < bi {
				return -1
			}
			return 1
		case aErr == nil && bErr != nil:
			return -1
		case aErr != nil && bErr == nil:
			return 1
		default:
			if aParts[i] < bParts[i] {
				return -1
			}
			return 1
		}
	}
	if len(aParts) < len(bParts) {
		return -1
	}
	if len(aParts) > len(bParts) {
		return 1
	}
	return 0
}

func splitSemver(v string) ([3]int, string) {
	s := normalizeVersionString(v)
	if idx := strings.IndexByte(s, '+'); idx >= 0 {
		s = s[:idx]
	}
	pre := ""
	if idx := strings.IndexByte(s, '-'); idx >= 0 {
		pre = s[idx+1:]
		s = s[:idx]
	}
	var core [3]int
	parts := strings.Split(s, ".")
	for i := 0; i < len(parts) && i < 3; i++ {
		if n, err := strconv.Atoi(parts[i]); err == nil && n >= 0 {
			core[i] = n
		}
	}
	return core, pre
}

func parseGitHubDigest(raw string) string {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(strings.ToLower(s), "sha256:") {
		h := strings.ToLower(strings.TrimSpace(s[len("sha256:"):]))
		if isValidSHA256Hex(h) {
			return h
		}
	}
	return ""
}

func isValidSHA256Hex(s string) bool {
	s = strings.TrimSpace(s)
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func sanitizeVersionFileName(ver string) string {
	var b strings.Builder
	for _, r := range ver {
		if (r >= '0' && r <= '9') || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '.' || r == '-' || r == '_' {
			b.WriteRune(r)
		}
	}
	if b.Len() == 0 {
		return "unknown"
	}
	return b.String()
}

func parseContentRangeTotal(hdr string) int64 {
	// Format: bytes 100-199/500
	idx := strings.LastIndexByte(hdr, '/')
	if idx < 0 || idx+1 >= len(hdr) {
		return 0
	}
	n, err := strconv.ParseInt(strings.TrimSpace(hdr[idx+1:]), 10, 64)
	if err != nil || n <= 0 {
		return 0
	}
	return n
}

func HashFileSHA256(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func buildUpdateSignPayload(version, sha256Hex string, size int64) []byte {
	return []byte(normalizeVersionString(version) + "\n" + strings.ToLower(strings.TrimSpace(sha256Hex)) + "\n" + strconv.FormatInt(size, 10))
}

func GenerateUpdateKeypair() (pubHex, privHex string, err error) {
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return "", "", err
	}
	return hex.EncodeToString(pub), hex.EncodeToString(priv), nil
}

func SignUpdatePayload(priv ed25519.PrivateKey, version, sha256Hex string, size int64) string {
	payload := buildUpdateSignPayload(version, sha256Hex, size)
	sig := ed25519.Sign(priv, payload)
	return hex.EncodeToString(sig)
}

func ParseEd25519PublicKey(raw string) (ed25519.PublicKey, error) {
	s := strings.TrimSpace(raw)
	if b, err := hex.DecodeString(s); err == nil && len(b) == ed25519.PublicKeySize {
		return ed25519.PublicKey(b), nil
	}
	for _, enc := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding} {
		if b, err := enc.DecodeString(s); err == nil && len(b) == ed25519.PublicKeySize {
			return ed25519.PublicKey(b), nil
		}
	}
	return nil, errors.New("无效的 Ed25519 公钥（需 32 字节 hex 或 base64）")
}

func ParseEd25519PrivateKey(raw string) (ed25519.PrivateKey, error) {
	s := strings.TrimSpace(raw)
	if b, err := hex.DecodeString(s); err == nil {
		if len(b) == ed25519.PrivateKeySize {
			return ed25519.PrivateKey(b), nil
		}
		if len(b) == ed25519.SeedSize {
			return ed25519.NewKeyFromSeed(b), nil
		}
	}
	for _, enc := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding} {
		if b, err := enc.DecodeString(s); err == nil {
			if len(b) == ed25519.PrivateKeySize {
				return ed25519.PrivateKey(b), nil
			}
			if len(b) == ed25519.SeedSize {
				return ed25519.NewKeyFromSeed(b), nil
			}
		}
	}
	return nil, errors.New("无效的 Ed25519 私钥（需 64 字节私钥或 32 字节 seed，hex 或 base64）")
}

func decodeEd25519Signature(raw string) ([]byte, error) {
	s := strings.TrimSpace(raw)
	if b, err := hex.DecodeString(s); err == nil && len(b) == ed25519.SignatureSize {
		return b, nil
	}
	for _, enc := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding} {
		if b, err := enc.DecodeString(s); err == nil && len(b) == ed25519.SignatureSize {
			return b, nil
		}
	}
	// Trim optional newlines/whitespace noise check
	if bytes.ContainsAny([]byte(s), " \t\r\n") {
		return nil, errors.New("签名包含空白字符")
	}
	return nil, errors.New("签名长度必须为 64 字节（hex 或 base64）")
}
