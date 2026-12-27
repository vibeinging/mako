package makocore

import (
	"context"
	"crypto/ed25519"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// buildMockSignedApp creates a minimal valid codesigned Mako.app bundle with
// mako-service responding to `version` with the target version string.
func buildMockSignedApp(t *testing.T, rootDir, version string) string {
	t.Helper()
	appDir := filepath.Join(rootDir, "Mako.app")
	macosDir := filepath.Join(appDir, "Contents", "MacOS")
	if err := os.MkdirAll(macosDir, 0755); err != nil {
		t.Fatal(err)
	}
	plist := fmt.Sprintf(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>Mako</string>
<key>CFBundleIdentifier</key><string>dev.mako.desktop</string>
<key>CFBundleName</key><string>Mako</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>%s</string>
<key>CFBundleVersion</key><string>%s</string>
</dict></plist>
`, version, version)
	if err := os.WriteFile(filepath.Join(appDir, "Contents", "Info.plist"), []byte(plist), 0644); err != nil {
		t.Fatal(err)
	}

	makoStub := "#!/bin/sh\nexit 0\n"
	svcStub := fmt.Sprintf("#!/bin/sh\nif [ \"$1\" = \"version\" ]; then echo \"%s\"; exit 0; fi\nexit 0\n", version)
	serveStub := "#!/bin/sh\nexit 0\n"

	for name, body := range map[string]string{
		"Mako":         makoStub,
		"mako-service": svcStub,
		"md_serve":     serveStub,
	} {
		p := filepath.Join(macosDir, name)
		if err := os.WriteFile(p, []byte(body), 0755); err != nil {
			t.Fatal(err)
		}
	}

	// Ad-hoc sign nested executables and bundle just like scripts/build.sh.
	for _, item := range []struct {
		id   string
		path string
	}{
		{"dev.mako.serve", filepath.Join(macosDir, "md_serve")},
		{"dev.mako.service", filepath.Join(macosDir, "mako-service")},
		{"", appDir},
	} {
		args := []string{"--force", "--sign", "-"}
		if item.id != "" {
			args = append(args, "--identifier", item.id)
		}
		args = append(args, item.path)
		if out, err := exec.Command("/usr/bin/codesign", args...).CombinedOutput(); err != nil {
			t.Fatalf("codesign %s failed: %v (%s)", item.path, err, string(out))
		}
	}
	return appDir
}

func buildMockSignedAppZip(t *testing.T, version string) (zipPath, shaHex string, size int64) {
	t.Helper()
	srcDir := t.TempDir()
	appDir := buildMockSignedApp(t, srcDir, version)
	zipPath = filepath.Join(t.TempDir(), fmt.Sprintf("Mako-%s-macos-%s.zip", version, runtime.GOARCH))
	if out, err := exec.Command("/usr/bin/ditto", "-c", "-k", "--keepParent", appDir, zipPath).CombinedOutput(); err != nil {
		t.Fatalf("ditto zip failed: %v (%s)", err, string(out))
	}
	shaHex, size, err := HashFileSHA256(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	return zipPath, shaHex, size
}

func waitForUpdaterState(t *testing.T, u *UpdaterManager, want ...string) UpdateState {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		st := u.Snapshot()
		for _, w := range want {
			if st.State == w {
				return st
			}
		}
		time.Sleep(30 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for updater state %v, got %+v", want, u.Snapshot())
	return UpdateState{}
}

func hostOfURL(t *testing.T, raw string) string {
	t.Helper()
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	return u.Host
}

func TestUpdaterSemverComparison(t *testing.T) {
	cases := []struct {
		cur, cand string
		want      int
	}{
		{"0.6.0", "0.6.0", 0},
		{"v0.6.0", "0.6.0", 0},
		{"0.6.0-rc.1", "0.6.0", -1},
		{"0.6.0", "0.6.0-rc.1", 1},
		{"0.6.0-alpha.1", "0.6.0-alpha.2", -1},
		{"0.6.0-alpha.2", "0.6.0-beta.1", -1},
		{"0.5.9", "0.6.0", -1},
		{"0.6.0", "0.6.1", -1},
		{"0.6.10", "0.6.2", 1},
		{"0.6.0", "1.0.0", -1},
	}
	for _, tc := range cases {
		got := compareSemver(tc.cur, tc.cand)
		if got != tc.want {
			t.Errorf("compareSemver(%q, %q) = %d, want %d", tc.cur, tc.cand, got, tc.want)
		}
	}
}

func TestUpdaterCheckZeroTelemetryAndPrefsPersistence(t *testing.T) {
	assetName := fmt.Sprintf("Mako-0.7.0-macos-%s.zip", runtime.GOARCH)
	var seenAccept, seenUA string
	var sawExtraTelemetry bool

	var ts *httptest.Server
	ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/latest":
			seenAccept = r.Header.Get("Accept")
			seenUA = r.Header.Get("User-Agent")
			if r.Header.Get("Cookie") != "" || r.Header.Get("X-Device-Id") != "" || r.URL.RawQuery != "" {
				sawExtraTelemetry = true
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name":     "v0.7.0",
				"name":         "Mako v0.7.0",
				"body":         "Release notes for 0.7.0",
				"html_url":     "https://github.com/vibeinging/mako/releases/tag/v0.7.0",
				"published_at": "2026-12-26T00:00:00Z",
				"assets": []map[string]any{
					{
						"name":                 assetName,
						"browser_download_url": ts.URL + "/download/" + assetName,
						"size":                 1234,
						"digest":               "sha256:" + strings.Repeat("a", 64),
					},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	dataDir := t.TempDir()
	cacheDir := t.TempDir()
	u := NewUpdaterManager(dataDir, cacheDir)
	defer u.Close()
	u.SetCurrentVersion("0.6.0")
	u.SetFeedURL(ts.URL + "/releases/latest")
	u.SetAllowedHosts([]string{hostOfURL(t, ts.URL)})

	st, err := u.CheckNow(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if seenAccept != "application/vnd.github+json" || seenUA != "Mako/0.6.0" || sawExtraTelemetry {
		t.Fatalf("unexpected headers: accept=%q ua=%q extra=%v", seenAccept, seenUA, sawExtraTelemetry)
	}
	if st.State != "available" || st.Release == nil || st.Release.Version != "0.7.0" {
		t.Fatalf("unexpected state: %+v", st)
	}
	if st.Release.SHA256 != strings.Repeat("a", 64) {
		t.Fatalf("unexpected sha256: %q", st.Release.SHA256)
	}

	autoFalse := false
	skip := "0.7.0"
	if _, err := u.UpdatePrefs(&autoFalse, &skip); err != nil {
		t.Fatal(err)
	}
	prefsPath := filepath.Join(dataDir, "updater.json")
	info, err := os.Stat(prefsPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("updater.json mode = %v, want 0600", info.Mode().Perm())
	}

	// Reload from disk.
	u2 := NewUpdaterManager(dataDir, cacheDir)
	defer u2.Close()
	u2.SetCurrentVersion("0.6.0")
	st2 := u2.Snapshot()
	if st2.AutoCheck != false || st2.SkippedVersion != "0.7.0" || st2.Release == nil || st2.Release.Version != "0.7.0" {
		t.Fatalf("reloaded prefs mismatch: %+v", st2)
	}
}

func TestUpdaterMissingDigestFailsClosed(t *testing.T) {
	assetName := fmt.Sprintf("Mako-0.7.0-macos-%s.zip", runtime.GOARCH)
	var ts *httptest.Server
	ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"tag_name": "v0.7.0",
			"html_url": "https://github.com/vibeinging/mako/releases/tag/v0.7.0",
			"assets": []map[string]any{
				{
					"name":                 assetName,
					"browser_download_url": ts.URL + "/download/" + assetName,
					"size":                 100,
				},
			},
		})
	}))
	defer ts.Close()

	u := NewUpdaterManager(t.TempDir(), t.TempDir())
	defer u.Close()
	u.SetCurrentVersion("0.6.0")
	u.SetFeedURL(ts.URL + "/releases/latest")
	u.SetAllowedHosts([]string{hostOfURL(t, ts.URL)})

	st, err := u.CheckNow(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if st.State != "available" || st.Release == nil || st.Release.ReleaseURL == "" || st.Release.SHA256 != "" {
		t.Fatalf("expected available with release_url and empty sha256: %+v", st)
	}
	if _, err := u.StartDownload(); err == nil {
		t.Fatal("expected StartDownload to fail closed when SHA-256 is missing")
	}
}

func TestUpdaterSHA256TamperRejection(t *testing.T) {
	zipPath, shaHex, size := buildMockSignedAppZip(t, "0.6.1")
	rawZip, err := os.ReadFile(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	tampered := append([]byte(nil), rawZip...)
	tampered[len(tampered)-1] ^= 0xff

	assetName := fmt.Sprintf("Mako-0.6.1-macos-%s.zip", runtime.GOARCH)
	var ts *httptest.Server
	ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/latest":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "v0.6.1",
				"html_url": "https://github.com/vibeinging/mako/releases/tag/v0.6.1",
				"assets": []map[string]any{
					{
						"name":                 assetName,
						"browser_download_url": ts.URL + "/asset.zip",
						"size":                 size,
						"digest":               "sha256:" + shaHex,
					},
				},
			})
		case "/asset.zip":
			w.WriteHeader(200)
			_, _ = w.Write(tampered)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	cacheDir := t.TempDir()
	u := NewUpdaterManager(t.TempDir(), cacheDir)
	defer u.Close()
	u.SetCurrentVersion("0.6.0")
	u.SetFeedURL(ts.URL + "/releases/latest")
	u.SetAllowedHosts([]string{hostOfURL(t, ts.URL)})

	if _, err := u.CheckNow(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := u.StartDownload(); err != nil {
		t.Fatal(err)
	}
	st := waitForUpdaterState(t, u, "error", "ready")
	if st.State != "error" || !strings.Contains(st.Error, "SHA-256") {
		t.Fatalf("expected SHA-256 tamper error, got: %+v", st)
	}
	partPath := filepath.Join(cacheDir, "updates", "Mako-0.6.1.zip.part")
	if _, err := os.Stat(partPath); !os.IsNotExist(err) {
		t.Fatalf("expected tampered .part to be deleted, stat err=%v", err)
	}
}

func TestUpdaterEd25519ValidAndInvalidSignatures(t *testing.T) {
	zipPath, shaHex, size := buildMockSignedAppZip(t, "0.6.1")
	rawZip, err := os.ReadFile(zipPath)
	if err != nil {
		t.Fatal(err)
	}

	pubHex, privHex, err := GenerateUpdateKeypair()
	if err != nil {
		t.Fatal(err)
	}
	pubKey, err := ParseEd25519PublicKey(pubHex)
	if err != nil {
		t.Fatal(err)
	}
	privKey, err := ParseEd25519PrivateKey(privHex)
	if err != nil {
		t.Fatal(err)
	}
	validSig := SignUpdatePayload(privKey, "0.6.1", shaHex, size)
	sigBytes, _ := hex.DecodeString(validSig)
	sigBytes[0] ^= 0xff
	badSig := hex.EncodeToString(sigBytes)

	assetName := fmt.Sprintf("Mako-0.6.1-macos-%s.zip", runtime.GOARCH)
	runCase := func(name, manifestSig string, wantState string) {
		t.Helper()
		var ts *httptest.Server
		ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/releases/latest":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"tag_name": "v0.6.1",
					"html_url": "https://github.com/vibeinging/mako/releases/tag/v0.6.1",
					"assets": []map[string]any{
						{
							"name":                 assetName,
							"browser_download_url": ts.URL + "/asset.zip",
							"size":                 size,
						},
						{
							"name":                 "update-manifest.json",
							"browser_download_url": ts.URL + "/update-manifest.json",
							"size":                 256,
						},
					},
				})
			case "/update-manifest.json":
				_ = json.NewEncoder(w).Encode(UpdateManifest{
					Version:    "0.6.1",
					SHA256:     shaHex,
					Size:       size,
					Ed25519Sig: manifestSig,
				})
			case "/asset.zip":
				_, _ = w.Write(rawZip)
			default:
				http.NotFound(w, r)
			}
		}))
		defer ts.Close()

		u := NewUpdaterManager(t.TempDir(), t.TempDir())
		defer u.Close()
		u.SetCurrentVersion("0.6.0")
		u.SetFeedURL(ts.URL + "/releases/latest")
		u.SetAllowedHosts([]string{hostOfURL(t, ts.URL)})
		u.SetPublicKey(pubKey)

		if _, err := u.CheckNow(context.Background()); err != nil {
			t.Fatalf("%s check failed: %v", name, err)
		}
		if _, err := u.StartDownload(); err != nil {
			t.Fatalf("%s start download failed: %v", name, err)
		}
		st := waitForUpdaterState(t, u, "ready", "error")
		if st.State != wantState {
			t.Fatalf("%s got state=%q err=%q, want %q", name, st.State, st.Error, wantState)
		}
	}

	runCase("valid-signature", validSig, "ready")
	runCase("bad-signature", badSig, "error")
	runCase("missing-signature", "", "error")
	_ = ed25519.PublicKeySize
}

func TestUpdaterSSRFHostAndRedirectRejection(t *testing.T) {
	u := NewUpdaterManager(t.TempDir(), t.TempDir())
	defer u.Close()

	for _, bad := range []string{
		"http://github.com/vibeinging/mako/releases/download/v0.6.1/Mako.zip",
		"https://evil.example/Mako.zip",
		"https://user:pass@github.com/Mako.zip",
		"http://169.254.169.254/latest/meta-data",
	} {
		if err := u.validateURL(bad, false); err == nil {
			t.Fatalf("expected untrusted URL %q to be rejected", bad)
		}
	}
	for _, good := range []string{
		"https://github.com/vibeinging/mako/releases/download/v0.6.1/Mako.zip",
		"https://objects.githubusercontent.com/some/blob",
		"https://release-assets.githubusercontent.com/some/blob",
	} {
		if err := u.validateURL(good, false); err != nil {
			t.Fatalf("expected trusted URL %q to be allowed, got: %v", good, err)
		}
	}

	// Test SSRF redirect from an allowed host to a disallowed host.
	evil := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "evil payload")
	}))
	defer evil.Close()

	assetName := fmt.Sprintf("Mako-0.6.1-macos-%s.zip", runtime.GOARCH)
	var trusted *httptest.Server
	trusted = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/latest":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "v0.6.1",
				"assets": []map[string]any{
					{
						"name":                 assetName,
						"browser_download_url": trusted.URL + "/redirect-asset",
						"size":                 12,
						"digest":               "sha256:" + strings.Repeat("b", 64),
					},
				},
			})
		case "/redirect-asset":
			http.Redirect(w, r, evil.URL+"/payload", http.StatusFound)
		default:
			http.NotFound(w, r)
		}
	}))
	defer trusted.Close()

	u2 := NewUpdaterManager(t.TempDir(), t.TempDir())
	defer u2.Close()
	u2.SetCurrentVersion("0.6.0")
	u2.SetFeedURL(trusted.URL + "/releases/latest")
	// Only allow `trusted` host, NOT `evil` host!
	u2.SetAllowedHosts([]string{hostOfURL(t, trusted.URL)})

	if _, err := u2.CheckNow(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := u2.StartDownload(); err != nil {
		t.Fatal(err)
	}
	st := waitForUpdaterState(t, u2, "error", "ready")
	if st.State != "error" || !strings.Contains(st.Error, "重定向") {
		t.Fatalf("expected SSRF redirect rejection, got: %+v", st)
	}
}

func TestUpdaterRangeResumeAndCancel(t *testing.T) {
	zipPath, shaHex, size := buildMockSignedAppZip(t, "0.6.1")
	rawZip, err := os.ReadFile(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	splitAt := len(rawZip) / 2
	if splitAt <= 0 {
		t.Fatal("zip too small")
	}

	firstChunkSent := make(chan struct{})
	var sawRangeHeader atomic.Bool
	var requestCount atomic.Int32

	assetName := fmt.Sprintf("Mako-0.6.1-macos-%s.zip", runtime.GOARCH)
	var ts *httptest.Server
	ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/latest":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "v0.6.1",
				"assets": []map[string]any{
					{
						"name":                 assetName,
						"browser_download_url": ts.URL + "/asset.zip",
						"size":                 size,
					},
					{
						"name":                 assetName + ".sha256",
						"browser_download_url": ts.URL + "/asset.zip.sha256",
						"size":                 100,
					},
				},
			})
		case "/asset.zip.sha256":
			_, _ = fmt.Fprintf(w, "%s  %s\n", shaHex, assetName)
		case "/asset.zip":
			n := requestCount.Add(1)
			rng := r.Header.Get("Range")
			if n == 1 {
				w.Header().Set("Content-Length", fmt.Sprintf("%d", len(rawZip)))
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(rawZip[:splitAt])
				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
				close(firstChunkSent)
				// Block until cancelled by client.
				<-r.Context().Done()
				return
			}
			if strings.HasPrefix(rng, "bytes=") {
				sawRangeHeader.Store(true)
				var start int
				_, _ = fmt.Sscanf(rng, "bytes=%d-", &start)
				if start < 0 || start >= len(rawZip) {
					w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
					return
				}
				rem := rawZip[start:]
				w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(rawZip)-1, len(rawZip)))
				w.Header().Set("Content-Length", fmt.Sprintf("%d", len(rem)))
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write(rem)
				return
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(rawZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	cacheDir := t.TempDir()
	u := NewUpdaterManager(t.TempDir(), cacheDir)
	defer u.Close()
	u.SetCurrentVersion("0.6.0")
	u.SetFeedURL(ts.URL + "/releases/latest")
	u.SetAllowedHosts([]string{hostOfURL(t, ts.URL)})

	st, err := u.CheckNow(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if st.Release == nil || st.Release.SHA256 != shaHex {
		t.Fatalf("expected sidecar sha256 %s, got %+v", shaHex, st.Release)
	}

	// Start first download, wait until partial bytes written, then cancel.
	if _, err := u.StartDownload(); err != nil {
		t.Fatal(err)
	}
	<-firstChunkSent
	// Wait briefly for client goroutine to write the chunk to disk.
	partPath := filepath.Join(cacheDir, "updates", "Mako-0.6.1.zip.part")
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if info, err := os.Stat(partPath); err == nil && info.Size() >= int64(splitAt) {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}

	cancelled := u.CancelDownload()
	if cancelled.State != "available" {
		t.Fatalf("expected state=available after cancel, got %+v", cancelled)
	}

	// Resume download and verify Range header was used and state reaches ready.
	if _, err := u.StartDownload(); err != nil {
		t.Fatal(err)
	}
	ready := waitForUpdaterState(t, u, "ready", "error")
	if ready.State != "ready" {
		t.Fatalf("expected ready after resume, got %+v", ready)
	}
	if !sawRangeHeader.Load() {
		t.Fatal("expected HTTP Range header on resumed download")
	}
}

func TestUpdaterAPIAuthAndOriginIsolation(t *testing.T) {
	s, ts, _, _ := fixture(t, "http://127.0.0.1:1", "openai")
	defer s.Close()

	endpoints := []struct {
		method string
		path   string
		body   string
	}{
		{"GET", "/api/update/state", ""},
		{"POST", "/api/update/check", "{}"},
		{"POST", "/api/update/prefs", `{"auto_check":false}`},
		{"POST", "/api/update/download", "{}"},
		{"POST", "/api/update/cancel", "{}"},
		{"POST", "/api/update/install", "{}"},
	}

	for _, ep := range endpoints {
		// Unauthenticated -> 401
		req, _ := http.NewRequest(ep.method, ts.URL+ep.path, strings.NewReader(ep.body))
		resp, err := ts.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != 401 {
			t.Fatalf("%s %s unauth got %d, want 401", ep.method, ep.path, resp.StatusCode)
		}

		// Bad Origin -> 403
		req2, _ := http.NewRequest(ep.method, ts.URL+ep.path, strings.NewReader(ep.body))
		req2.Header.Set("Authorization", "Bearer "+s.Token)
		req2.Header.Set("Origin", "https://evil.example")
		resp2, err := ts.Client().Do(req2)
		if err != nil {
			t.Fatal(err)
		}
		resp2.Body.Close()
		if resp2.StatusCode != 403 {
			t.Fatalf("%s %s bad origin got %d, want 403", ep.method, ep.path, resp2.StatusCode)
		}
	}

	// Authenticated GET /api/update/state -> 200
	req, _ := http.NewRequest("GET", ts.URL+"/api/update/state", nil)
	req.Header.Set("Authorization", "Bearer "+s.Token)
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	var st UpdateState
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 || st.CurrentVersion != Version {
		t.Fatalf("unexpected state response: status=%d state=%+v", resp.StatusCode, st)
	}

	// Authenticated POST /api/update/prefs -> 200
	reqP, _ := http.NewRequest("POST", ts.URL+"/api/update/prefs", strings.NewReader(`{"auto_check":false,"skipped_version":"0.6.1"}`))
	reqP.Header.Set("Authorization", "Bearer "+s.Token)
	respP, err := ts.Client().Do(reqP)
	if err != nil {
		t.Fatal(err)
	}
	var stP UpdateState
	if err := json.NewDecoder(respP.Body).Decode(&stP); err != nil {
		t.Fatal(err)
	}
	respP.Body.Close()
	if respP.StatusCode != 200 || stP.AutoCheck != false || stP.SkippedVersion != "0.6.1" {
		t.Fatalf("unexpected prefs response: status=%d state=%+v", respP.StatusCode, stP)
	}
}

func TestUpdaterInstallEligibility(t *testing.T) {
	if ok, _ := checkInstallEligibility(""); ok {
		t.Fatal("empty path should not be installable")
	}
	if ok, _ := checkInstallEligibility("/private/var/folders/xx/AppTranslocation/abc/d/Mako.app"); ok {
		t.Fatal("AppTranslocation path should not be installable")
	}

	roParent := t.TempDir()
	appDir := buildMockSignedApp(t, roParent, "0.6.0")
	if ok, hint := checkInstallEligibility(appDir); !ok {
		t.Fatalf("writable app should be installable, got hint=%q", hint)
	}

	if err := os.Chmod(roParent, 0555); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(roParent, 0755)
	if ok, _ := checkInstallEligibility(appDir); ok {
		t.Fatal("read-only parent dir should not be installable")
	}
}

func TestUpdaterAtomicSwapAndRollback(t *testing.T) {
	// 1. Real end-to-end download -> verify -> atomic swap with MAKO_UPDATER_NO_RELAUNCH=1.
	zipPath, shaHex, size := buildMockSignedAppZip(t, "0.6.1")
	rawZip, err := os.ReadFile(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	assetName := fmt.Sprintf("Mako-0.6.1-macos-%s.zip", runtime.GOARCH)
	var ts *httptest.Server
	ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/latest":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "v0.6.1",
				"assets": []map[string]any{
					{
						"name":                 assetName,
						"browser_download_url": ts.URL + "/asset.zip",
						"size":                 size,
						"digest":               "sha256:" + shaHex,
					},
				},
			})
		case "/asset.zip":
			_, _ = w.Write(rawZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	installParent := t.TempDir()
	targetApp := buildMockSignedApp(t, installParent, "0.6.0")
	logDir := t.TempDir()

	u := NewUpdaterManager(t.TempDir(), t.TempDir())
	defer u.Close()
	u.SetCurrentVersion("0.6.0")
	u.SetFeedURL(ts.URL + "/releases/latest")
	u.SetAllowedHosts([]string{hostOfURL(t, ts.URL)})
	u.SetAppBundlePath(targetApp)
	u.SetLogDir(logDir)
	u.SetNoRelaunch(true)

	// Spawn a short-lived dummy process so apply_update.sh waits for exit without targeting go test.
	dummy := exec.Command("/bin/sleep", "0.2")
	if err := dummy.Start(); err != nil {
		t.Fatal(err)
	}
	u.SetParentPID(0)
	u.SetServicePID(dummy.Process.Pid)

	if _, err := u.CheckNow(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := u.StartDownload(); err != nil {
		t.Fatal(err)
	}
	ready := waitForUpdaterState(t, u, "ready", "error")
	if ready.State != "ready" || !ready.CanInstallInPlace {
		t.Fatalf("expected ready & installable, got %+v", ready)
	}

	if _, err := u.InstallReady(); err != nil {
		t.Fatal(err)
	}
	_ = dummy.Wait()

	// Wait for apply_update.sh to complete the swap.
	svcBin := filepath.Join(targetApp, "Contents", "MacOS", "mako-service")
	deadline := time.Now().Add(10 * time.Second)
	swapped := false
	for time.Now().Before(deadline) {
		if out, err := exec.Command(svcBin, "version").Output(); err == nil && strings.TrimSpace(string(out)) == "0.6.1" {
			swapped = true
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !swapped {
		logContent, _ := os.ReadFile(filepath.Join(logDir, "updater.log"))
		t.Fatalf("atomic swap did not complete; log:\n%s", string(logContent))
	}

	// 2. Test automatic rollback when step 3 (`mv "$STAGED_APP" "$TARGET_APP"`) fails.
	rollbackParent := t.TempDir()
	origApp := buildMockSignedApp(t, rollbackParent, "0.6.0")
	missingStagedApp := filepath.Join(t.TempDir(), "does-not-exist", "Mako.app")
	backupApp := origApp + ".mako-backup-test"
	stageDir := t.TempDir()
	rollbackLog := filepath.Join(t.TempDir(), "rollback.log")
	scriptPath := filepath.Join(stageDir, "apply_update.sh")
	script := buildApplyUpdateScript(0, 0, origApp, missingStagedApp, backupApp, stageDir, rollbackLog)
	if err := os.WriteFile(scriptPath, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("/bin/bash", scriptPath)
	cmd.Env = append(os.Environ(), "MAKO_UPDATER_NO_RELAUNCH=1")
	if err := cmd.Run(); err == nil {
		t.Fatal("expected rollback script to exit non-zero when staged app move fails")
	}

	// Original app must be restored intact, and backup must be gone.
	out, err := exec.Command(filepath.Join(origApp, "Contents", "MacOS", "mako-service"), "version").Output()
	if err != nil || strings.TrimSpace(string(out)) != "0.6.0" {
		logContent, _ := os.ReadFile(rollbackLog)
		t.Fatalf("original app not restored after rollback: out=%q err=%v log:\n%s", string(out), err, string(logContent))
	}
	if _, err := os.Stat(backupApp); !os.IsNotExist(err) {
		t.Fatalf("expected backupApp to be moved back, stat err=%v", err)
	}
}

func TestUpdaterLoopbackEnvFeedOverride(t *testing.T) {
	t.Setenv("MAKO_UPDATE_FEED_URL", "http://127.0.0.1:18480/releases/latest")
	uLoop := NewUpdaterManager(t.TempDir(), t.TempDir())
	defer uLoop.Close()
	if uLoop.feedURL != "http://127.0.0.1:18480/releases/latest" {
		t.Fatalf("expected loopback feed override to be accepted, got %q", uLoop.feedURL)
	}
	if err := uLoop.validateURL("http://127.0.0.1:18480/Mako-0.6.0-macos-arm64.zip", false); err != nil {
		t.Fatalf("expected loopback asset URL to be allowed, got %v", err)
	}
	if err := uLoop.validateURL("https://evil.example.com/Mako.zip", false); err == nil {
		t.Fatal("expected non-loopback host to remain rejected")
	}

	t.Setenv("MAKO_UPDATE_FEED_URL", "https://evil.example.com/releases/latest")
	uEvil := NewUpdaterManager(t.TempDir(), t.TempDir())
	defer uEvil.Close()
	if uEvil.feedURL != defaultUpdateFeedURL {
		t.Fatalf("expected non-loopback env override to be ignored, got %q", uEvil.feedURL)
	}
}
