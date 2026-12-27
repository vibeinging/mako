package makocore

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func hubFixture(t *testing.T) (*Server, *httptest.Server) {
	t.Helper()
	dir := t.TempDir()
	store, err := OpenStore(dir, testSecrets())
	if err != nil {
		t.Fatal(err)
	}
	act, err := OpenActivity(dir)
	if err != nil {
		t.Fatal(err)
	}
	s := NewServer(store, act, "")
	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	t.Cleanup(func() {
		_ = s.Close()
		ts.Close()
	})
	return s, ts
}

func hubReq(t *testing.T, ts *httptest.Server, token, method, path string, body any) *http.Response {
	t.Helper()
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, ts.URL+path, r)
	if err != nil {
		t.Fatal(err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func waitHubJob(t *testing.T, ts *httptest.Server, token, jobID string, wantStates ...string) HubJob {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		resp := hubReq(t, ts, token, "GET", "/api/hub/state", nil)
		var st HubState
		if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
			resp.Body.Close()
			t.Fatal(err)
		}
		resp.Body.Close()
		for _, j := range st.Jobs {
			if j.ID == jobID {
				for _, want := range wantStates {
					if j.State == want {
						return j
					}
				}
			}
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for job %s to reach states %v", jobID, wantStates)
	return HubJob{}
}

func TestHubDownloadPauseRangeResumeSHA256AndImport(t *testing.T) {
	s, ts := hubFixture(t)

	// Deterministic 1 MiB payload.
	payload := make([]byte, 1<<20)
	for i := range payload {
		payload[i] = byte((i*31 + 17) & 0xff)
	}
	sum := sha256.Sum256(payload)
	expectedHex := hex.EncodeToString(sum[:])

	firstChunkWritten := make(chan struct{})
	var sawRangeHeader atomic.Bool
	var rangeStart atomic.Int64

	fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rng := r.Header.Get("Range")
		if rng == "" {
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.Header().Set("Accept-Ranges", "bytes")
			w.WriteHeader(http.StatusOK)
			flusher, _ := w.(http.Flusher)
			// Send first 256 KiB then wait for client pause/cancel.
			_, _ = w.Write(payload[:256<<10])
			if flusher != nil {
				flusher.Flush()
			}
			select {
			case <-firstChunkWritten:
			default:
				close(firstChunkWritten)
			}
			<-r.Context().Done()
			return
		}

		// Parse Range: bytes=<start>-
		if !strings.HasPrefix(rng, "bytes=") || !strings.HasSuffix(rng, "-") {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		startStr := strings.TrimSuffix(strings.TrimPrefix(rng, "bytes="), "-")
		start, err := strconv.ParseInt(startStr, 10, 64)
		if err != nil || start < 0 || int(start) >= len(payload) {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes */%d", len(payload)))
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}
		sawRangeHeader.Store(true)
		rangeStart.Store(start)
		rest := payload[start:]
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(payload)-1, len(payload)))
		w.Header().Set("Content-Length", strconv.Itoa(len(rest)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(rest)
	}))
	defer fileSrv.Close()

	customDir := filepath.Join(t.TempDir(), "ExternalSSDModels")
	modelURL := fileSrv.URL + "/test-resume-model.gguf"

	// 1. Start initial download.
	resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:         modelURL,
		Filename:    "test-resume-model.gguf",
		TargetDir:   customDir,
		SHA256:      expectedHex,
		DisplayName: "Resume Test Model",
	})
	if resp.StatusCode != 200 {
		t.Fatalf("expected 200 starting download, got %d: %s", resp.StatusCode, read(t, resp))
	}
	var job1 HubJob
	if err := json.NewDecoder(resp.Body).Decode(&job1); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	// Wait until first 256 KiB is flushed.
	select {
	case <-firstChunkWritten:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for initial chunk")
	}

	// Verify duplicate running job targeting same output path returns 409.
	dupResp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:       modelURL,
		Filename:  "test-resume-model.gguf",
		TargetDir: customDir,
	})
	if dupResp.StatusCode != 409 {
		t.Fatalf("expected 409 for duplicate running job, got %d: %s", dupResp.StatusCode, read(t, dupResp))
	}
	dupResp.Body.Close()

	// Wait briefly until client has written bytes to .part.
	partPath := filepath.Join(customDir, "test-resume-model.gguf.part")
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if st, err := os.Stat(partPath); err == nil && st.Size() >= 256<<10 {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}

	// 2. Pause download (delete_part=false).
	pauseResp := hubReq(t, ts, s.Token, "POST", "/api/hub/cancel", map[string]any{
		"id":          job1.ID,
		"delete_part": false,
	})
	if pauseResp.StatusCode != 200 {
		t.Fatalf("expected 200 pausing job, got %d: %s", pauseResp.StatusCode, read(t, pauseResp))
	}
	var pauseOut struct {
		OK  bool   `json:"ok"`
		Job HubJob `json:"job"`
	}
	if err := json.NewDecoder(pauseResp.Body).Decode(&pauseOut); err != nil {
		t.Fatal(err)
	}
	pauseResp.Body.Close()
	if pauseOut.Job.State != "paused" {
		t.Fatalf("expected paused state, got %q", pauseOut.Job.State)
	}

	partInfo, err := os.Stat(partPath)
	if err != nil {
		t.Fatalf("expected .part file preserved after pause: %v", err)
	}
	if partInfo.Size() < 256<<10 || int(partInfo.Size()) >= len(payload) {
		t.Fatalf("unexpected .part size after pause: %d", partInfo.Size())
	}
	finalPath := filepath.Join(customDir, "test-resume-model.gguf")
	if _, err := os.Stat(finalPath); !os.IsNotExist(err) {
		t.Fatalf("final .gguf should not exist while paused")
	}

	// 3. Resume download via POST /api/hub/download -> should send HTTP Range and complete via 206.
	resumeResp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:         modelURL,
		Filename:    "test-resume-model.gguf",
		TargetDir:   customDir,
		SHA256:      expectedHex,
		DisplayName: "Resume Test Model",
	})
	if resumeResp.StatusCode != 200 {
		t.Fatalf("expected 200 resuming download, got %d: %s", resumeResp.StatusCode, read(t, resumeResp))
	}
	var job2 HubJob
	if err := json.NewDecoder(resumeResp.Body).Decode(&job2); err != nil {
		t.Fatal(err)
	}
	resumeResp.Body.Close()

	doneJob := waitHubJob(t, ts, s.Token, job2.ID, "done", "error")
	if doneJob.State != "done" {
		t.Fatalf("expected resumed job done, got state=%q error=%q", doneJob.State, doneJob.Error)
	}
	if !sawRangeHeader.Load() {
		t.Fatal("expected HTTP Range header on resume")
	}
	if rangeStart.Load() != partInfo.Size() {
		t.Fatalf("expected Range start %d, got %d", partInfo.Size(), rangeStart.Load())
	}

	// Verify final file contents and .part cleanup.
	gotBytes, err := os.ReadFile(finalPath)
	if err != nil {
		t.Fatalf("read final gguf: %v", err)
	}
	if !bytes.Equal(gotBytes, payload) {
		t.Fatalf("final gguf content mismatch (len=%d)", len(gotBytes))
	}
	if _, err := os.Stat(partPath); !os.IsNotExist(err) {
		t.Fatalf("expected .part removed after atomic rename")
	}

	// Verify model_dirs.conf persisted customDir with 0600.
	confPath := filepath.Join(s.Store.dir, "model_dirs.conf")
	confRaw, err := os.ReadFile(confPath)
	if err != nil {
		t.Fatalf("expected model_dirs.conf persisted: %v", err)
	}
	if !strings.Contains(string(confRaw), customDir) {
		t.Fatalf("model_dirs.conf missing customDir %q: %q", customDir, string(confRaw))
	}
	if fi, err := os.Stat(confPath); err == nil && fi.Mode().Perm() != 0600 {
		t.Fatalf("expected model_dirs.conf mode 0600, got %o", fi.Mode().Perm())
	}

	// Verify automatic mako/<stem> route creation in Store.
	snap := s.Store.Snapshot()
	foundRoute := false
	for _, rt := range snap.Routes {
		if rt.Model == "mako/test-resume-model" && rt.Name == "Resume Test Model" {
			foundRoute = true
			break
		}
	}
	if !foundRoute {
		t.Fatalf("expected route mako/test-resume-model in store, got %+v", snap.Routes)
	}
}

func TestHubDownloadSHA256MismatchRejectsPublish(t *testing.T) {
	s, ts := hubFixture(t)

	fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "16")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("corrupted-gguf!!"))
	}))
	defer fileSrv.Close()

	wrongSHA := strings.Repeat("0", 64)
	resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:      fileSrv.URL + "/bad-hash.gguf",
		Filename: "bad-hash.gguf",
		SHA256:   wrongSHA,
	})
	if resp.StatusCode != 200 {
		t.Fatalf("expected 200 starting download, got %d: %s", resp.StatusCode, read(t, resp))
	}
	var job HubJob
	if err := json.NewDecoder(resp.Body).Decode(&job); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	doneJob := waitHubJob(t, ts, s.Token, job.ID, "error", "done")
	if doneJob.State != "error" {
		t.Fatalf("expected error state on SHA-256 mismatch, got %q", doneJob.State)
	}
	if !strings.Contains(doneJob.Error, "SHA-256") {
		t.Fatalf("expected SHA-256 error message, got %q", doneJob.Error)
	}

	finalPath := filepath.Join(s.Store.dir, "models", "bad-hash.gguf")
	if _, err := os.Stat(finalPath); !os.IsNotExist(err) {
		t.Fatalf("corrupted .gguf must NOT be published at %s", finalPath)
	}
	if len(s.Store.Snapshot().Routes) != 0 {
		t.Fatalf("no route should be imported on SHA-256 mismatch, got %+v", s.Store.Snapshot().Routes)
	}
}

func TestHubDownloadSecurityValidation(t *testing.T) {
	s, ts := hubFixture(t)

	cases := []struct {
		name string
		req  HubDownloadRequest
	}{
		{
			name: "path traversal filename",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "../escape.gguf"},
		},
		{
			name: "nested slash filename",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "sub/model.gguf"},
		},
		{
			name: "hidden filename",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: ".hidden.gguf"},
		},
		{
			name: "non-gguf extension",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "model.safetensors"},
		},
		{
			name: "file url scheme",
			req:  HubDownloadRequest{URL: "file:///etc/passwd", Filename: "passwd.gguf"},
		},
		{
			name: "remote plain http url",
			req:  HubDownloadRequest{URL: "http://example.com/model.gguf", Filename: "model.gguf"},
		},
		{
			name: "empty url and repo",
			req:  HubDownloadRequest{Filename: "model.gguf"},
		},
		{
			name: "invalid hf repo traversal",
			req:  HubDownloadRequest{HFRepo: "../evil", Filename: "model.gguf"},
		},
		{
			name: "invalid sha256",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "ok.gguf", SHA256: "not-hex"},
		},
		{
			name: "invalid mirror",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "ok.gguf", Mirror: "evil-mirror"},
		},
		{
			name: "target root dir",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "ok.gguf", TargetDir: "/"},
		},
		{
			name: "target bare volumes dir",
			req:  HubDownloadRequest{HFRepo: "Qwen/Qwen3-4B-GGUF", Filename: "ok.gguf", TargetDir: "/Volumes"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", tc.req)
			body := read(t, resp)
			if resp.StatusCode != 400 {
				t.Fatalf("case %q: expected 400, got %d (%s)", tc.name, resp.StatusCode, body)
			}
		})
	}
}

func TestHubStateAndDirsAuthAndValidation(t *testing.T) {
	s, ts := hubFixture(t)

	// 1. Missing Bearer token -> 401.
	unauth := hubReq(t, ts, "", "GET", "/api/hub/state", nil)
	unauth.Body.Close()
	if unauth.StatusCode != 401 {
		t.Fatalf("expected 401 without token, got %d", unauth.StatusCode)
	}

	// 2. Untrusted Origin -> 403.
	req, _ := http.NewRequest("GET", ts.URL+"/api/hub/state", nil)
	req.Header.Set("Authorization", "Bearer "+s.Token)
	req.Header.Set("Origin", "https://evil.example")
	badOrigin, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	badOrigin.Body.Close()
	if badOrigin.StatusCode != 403 {
		t.Fatalf("expected 403 for untrusted origin, got %d", badOrigin.StatusCode)
	}

	// 3. Authorized GET /api/hub/state.
	resp := hubReq(t, ts, s.Token, "GET", "/api/hub/state", nil)
	if resp.StatusCode != 200 {
		t.Fatalf("expected 200 on hub/state, got %d", resp.StatusCode)
	}
	var st HubState
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	if len(st.Catalog) != 8 {
		t.Fatalf("expected 8 curated catalog entries, got %d", len(st.Catalog))
	}
	hasExtRec := false
	supportedArchs := map[string]bool{"qwen4exp": true, "qwen3": true, "qwen3moe": true, "qwen2": true, "qwen2moe": true, "llama": true}
	for _, item := range st.Catalog {
		if !supportedArchs[item.Arch] {
			t.Fatalf("catalog item %s uses unsupported native engine arch %q", item.ID, item.Arch)
		}
		if item.HFRepo == "Qwen/Qwen3-32B-GGUF" && item.RecommendedExternal {
			hasExtRec = true
		}
	}
	if !hasExtRec {
		t.Fatalf("expected Qwen3-32B-GGUF with recommended_external=true")
	}
	if len(st.Volumes) == 0 || st.Volumes[0].Label != "内置磁盘" || st.Volumes[0].External {
		t.Fatalf("expected first volume to be internal disk, got %+v", st.Volumes)
	}
	if st.Mirror != "hf" {
		t.Fatalf("expected default mirror hf, got %q", st.Mirror)
	}

	// 4. POST /api/hub/dirs validation rejections.
	for _, bad := range []string{"", "relative/path", "/", "/Volumes", "/Volumes/"} {
		r := hubReq(t, ts, s.Token, "POST", "/api/hub/dirs", map[string]string{"path": bad})
		r.Body.Close()
		if r.StatusCode != 400 {
			t.Fatalf("expected 400 for dir %q, got %d", bad, r.StatusCode)
		}
	}

	// 5. POST /api/hub/dirs valid directory creation, canonical added path, persistence, and deduplication.
	extra := filepath.Join(t.TempDir(), "MyGGUFs")
	for attempt := 0; attempt < 2; attempt++ {
		raw := extra
		if attempt == 1 {
			raw = extra + string(os.PathSeparator)
		}
		r := hubReq(t, ts, s.Token, "POST", "/api/hub/dirs", map[string]string{"path": raw})
		if r.StatusCode != 200 {
			t.Fatalf("attempt %d: expected 200 adding dir, got %d: %s", attempt, r.StatusCode, read(t, r))
		}
		var out struct {
			Added     string      `json:"added"`
			ExtraDirs []string    `json:"extra_dirs"`
			Volumes   []HubVolume `json:"volumes"`
		}
		if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
			t.Fatal(err)
		}
		r.Body.Close()
		if out.Added != extra {
			t.Fatalf("attempt %d: expected canonical added=%q, got %q", attempt, extra, out.Added)
		}
		if len(out.ExtraDirs) != 1 || out.ExtraDirs[0] != extra {
			t.Fatalf("expected deduplicated extra_dirs=[%s], got %v", extra, out.ExtraDirs)
		}
		foundVol := false
		for _, v := range out.Volumes {
			if v.Path == extra {
				foundVol = true
			}
		}
		if !foundVol {
			t.Fatalf("expected added dir %s in volumes %+v", extra, out.Volumes)
		}
	}
	fi, err := os.Stat(extra)
	if err != nil || !fi.IsDir() {
		t.Fatalf("expected directory created at %s", extra)
	}
}

func TestHubCancelDeletePartAndServerClosePreservesPart(t *testing.T) {
	s, ts := hubFixture(t)

	chunkSent := make(chan struct{}, 2)
	fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "1048576")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		_, _ = w.Write(bytes.Repeat([]byte{'A'}, 128<<10))
		if flusher != nil {
			flusher.Flush()
		}
		chunkSent <- struct{}{}
		<-r.Context().Done()
	}))
	defer fileSrv.Close()

	// Part A: cancel with delete_part=true removes .part and marks cancelled; second cancel prunes job.
	resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:      fileSrv.URL + "/drop-me.gguf",
		Filename: "drop-me.gguf",
	})
	var job HubJob
	_ = json.NewDecoder(resp.Body).Decode(&job)
	resp.Body.Close()
	<-chunkSent

	cancelResp := hubReq(t, ts, s.Token, "POST", "/api/hub/cancel", map[string]any{
		"id":          job.ID,
		"delete_part": true,
	})
	if cancelResp.StatusCode != 200 {
		t.Fatalf("expected 200 cancelling job, got %d", cancelResp.StatusCode)
	}
	cancelResp.Body.Close()
	partPath := filepath.Join(s.Store.dir, "models", "drop-me.gguf.part")
	if _, err := os.Stat(partPath); !os.IsNotExist(err) {
		t.Fatalf("expected .part deleted on cancel delete_part=true")
	}

	pruneResp := hubReq(t, ts, s.Token, "POST", "/api/hub/cancel", map[string]any{
		"id":          job.ID,
		"delete_part": true,
	})
	if pruneResp.StatusCode != 200 {
		t.Fatalf("expected 200 pruning cancelled job, got %d", pruneResp.StatusCode)
	}
	pruneResp.Body.Close()

	// Part B: Server.Close() cancels active download cleanly while preserving .part.
	resp2 := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:      fileSrv.URL + "/keep-on-close.gguf",
		Filename: "keep-on-close.gguf",
	})
	resp2.Body.Close()
	<-chunkSent

	keepPart := filepath.Join(s.Store.dir, "models", "keep-on-close.gguf.part")
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if st, err := os.Stat(keepPart); err == nil && st.Size() > 0 {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Server.Close() error: %v", err)
	}
	st, err := os.Stat(keepPart)
	if err != nil || st.Size() == 0 {
		t.Fatalf("expected .part preserved on Server.Close(), err=%v", err)
	}
}

func TestHubModelScopeMirrorAndFilePathQueryURL(t *testing.T) {
	if got := buildMirrorDownloadURL("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", hubMirrorModelScope); got != "https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf" {
		t.Fatalf("unexpected modelscope mirror URL: %q", got)
	}

	// Verify modelscope mirror preference persists across HubManager reopen.
	dataDir := t.TempDir()
	h1 := NewHubManager(dataDir)
	defer h1.Close()

	fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "8")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("GGUF1234"))
	}))
	defer fileSrv.Close()

	// Pasting a ModelScope /api/v1/models/.../repo?Revision=master&FilePath=... URL extracts the .gguf filename.
	msAPIURL := fileSrv.URL + "/api/v1/models/Qwen/Qwen3-0.6B-GGUF/repo?Revision=master&FilePath=sub%2FQwen3-0.6B-Q8_0.gguf"
	job, err := h1.StartDownload(HubDownloadRequest{
		URL:    msAPIURL,
		Mirror: hubMirrorModelScope,
	})
	if err != nil {
		t.Fatalf("expected ModelScope API FilePath URL to succeed: %v", err)
	}
	if job.Filename != "Qwen3-0.6B-Q8_0.gguf" || job.Mirror != hubMirrorModelScope {
		t.Fatalf("unexpected job fields: filename=%q mirror=%q", job.Filename, job.Mirror)
	}

	// Wait for completion.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		done := false
		for _, j := range h1.State().Jobs {
			if j.ID == job.ID && j.State == "done" {
				done = true
				break
			}
		}
		if done {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}

	// Reopen HubManager on same dataDir and verify mirror="modelscope" persisted.
	h2 := NewHubManager(dataDir)
	defer h2.Close()
	if st := h2.State(); st.Mirror != hubMirrorModelScope {
		t.Fatalf("expected persisted mirror %q, got %q", hubMirrorModelScope, st.Mirror)
	}

	// Reject non-gguf FilePath in query URL.
	if _, err := h1.StartDownload(HubDownloadRequest{
		URL: fileSrv.URL + "/api/v1/models/Qwen/Repo/repo?Revision=master&FilePath=..%2Fevil.bin",
	}); err == nil {
		t.Fatal("expected non-gguf FilePath query URL to be rejected")
	}
}

func TestHubParallelDownloadPauseResumeAndSHA256(t *testing.T) {
	t.Setenv("MAKO_HUB_CONNECTIONS", "4")
	s, ts := hubFixture(t)

	// 4 MiB + 12345 bytes (crosses 4 MiB threshold and tests uneven segment division).
	payload := make([]byte, (4<<20)+12345)
	for i := range payload {
		payload[i] = byte((i*73 + 19) & 0xff)
	}
	sum := sha256.Sum256(payload)
	expectedHex := hex.EncodeToString(sum[:])

	var phase atomic.Int32 // 0 = stall after partial chunk, 1 = serve full remaining range
	var phase1Hits atomic.Int32
	var resumedWithOffset atomic.Int32
	var segReqMu sync.Mutex
	var phase1Starts []int64

	fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rng := r.Header.Get("Range")
		if !strings.HasPrefix(rng, "bytes=") {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		parts := strings.SplitN(strings.TrimPrefix(rng, "bytes="), "-", 2)
		if len(parts) != 2 {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		start, err1 := strconv.ParseInt(parts[0], 10, 64)
		end, err2 := strconv.ParseInt(parts[1], 10, 64)
		if err1 != nil || err2 != nil || start < 0 || end < start || int(end) >= len(payload) {
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}

		// Probe request bytes=0-0.
		if start == 0 && end == 0 {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes 0-0/%d", len(payload)))
			w.Header().Set("Content-Length", "1")
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(payload[:1])
			return
		}

		segLen := end - start + 1
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(payload)))
		w.Header().Set("Content-Length", strconv.FormatInt(segLen, 10))
		w.WriteHeader(http.StatusPartialContent)

		if phase.Load() == 0 {
			segReqMu.Lock()
			phase1Starts = append(phase1Starts, start)
			segReqMu.Unlock()
			chunk := int64(256 << 10)
			if chunk > segLen {
				chunk = segLen
			}
			_, _ = w.Write(payload[start : start+chunk])
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			phase1Hits.Add(1)
			<-r.Context().Done()
			return
		}

		if start > 0 {
			// On resume, segments resume from start+done (or segment boundaries with non-zero done).
			resumedWithOffset.Add(1)
		}
		_, _ = w.Write(payload[start : end+1])
	}))
	defer fileSrv.Close()

	modelURL := fileSrv.URL + "/parallel-qwen.gguf"
	resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:         modelURL,
		Filename:    "parallel-qwen.gguf",
		SHA256:      expectedHex,
		DisplayName: "Parallel Qwen",
	})
	if resp.StatusCode != 200 {
		t.Fatalf("expected 200 starting parallel download, got %d: %s", resp.StatusCode, read(t, resp))
	}
	var job1 HubJob
	if err := json.NewDecoder(resp.Body).Decode(&job1); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	// Wait until all 4 segments have flushed initial 256 KiB chunks and client has recorded >= 1 MiB.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if phase1Hits.Load() >= 4 {
			stResp := hubReq(t, ts, s.Token, "GET", "/api/hub/state", nil)
			var st HubState
			_ = json.NewDecoder(stResp.Body).Decode(&st)
			stResp.Body.Close()
			for _, j := range st.Jobs {
				if j.ID == job1.ID && j.DownloadedBytes >= (1<<20) {
					goto readyToPause
				}
			}
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for 4 parallel segments (hits=%d)", phase1Hits.Load())

readyToPause:
	pauseResp := hubReq(t, ts, s.Token, "POST", "/api/hub/cancel", map[string]any{
		"id":          job1.ID,
		"delete_part": false,
	})
	if pauseResp.StatusCode != 200 {
		t.Fatalf("expected 200 pausing parallel job, got %d: %s", pauseResp.StatusCode, read(t, pauseResp))
	}
	var pauseOut struct {
		OK  bool   `json:"ok"`
		Job HubJob `json:"job"`
	}
	if err := json.NewDecoder(pauseResp.Body).Decode(&pauseOut); err != nil {
		t.Fatal(err)
	}
	pauseResp.Body.Close()

	if pauseOut.Job.State != "paused" {
		t.Fatalf("expected paused state, got %q", pauseOut.Job.State)
	}
	if pauseOut.Job.ResumeMode != "parallel" || pauseOut.Job.Connections != 4 {
		t.Fatalf("expected parallel mode with 4 connections, got mode=%q conns=%d", pauseOut.Job.ResumeMode, pauseOut.Job.Connections)
	}

	partPath := filepath.Join(s.Store.dir, "models", "parallel-qwen.gguf.part")
	metaPath := partPath + ".meta"
	pm, err := readPartMeta(metaPath)
	if err != nil {
		t.Fatalf("expected .part.meta preserved after pause: %v", err)
	}
	if pm.TotalBytes != int64(len(payload)) || len(pm.Segments) != 4 {
		t.Fatalf("unexpected .part.meta contents: %+v", pm)
	}
	if pm.sumDone() < (1<<20) || pm.sumDone() >= int64(len(payload)) {
		t.Fatalf("expected partial progress in .part.meta, got sumDone=%d", pm.sumDone())
	}

	// Verify resume uses the /api/hub/downloads alias as well and completes bit-exactly.
	phase.Store(1)
	resumeResp := hubReq(t, ts, s.Token, "POST", "/api/hub/downloads", HubDownloadRequest{
		URL:         modelURL,
		Filename:    "parallel-qwen.gguf",
		SHA256:      expectedHex,
		DisplayName: "Parallel Qwen",
	})
	if resumeResp.StatusCode != 200 {
		t.Fatalf("expected 200 resuming parallel download, got %d: %s", resumeResp.StatusCode, read(t, resumeResp))
	}
	var job2 HubJob
	if err := json.NewDecoder(resumeResp.Body).Decode(&job2); err != nil {
		t.Fatal(err)
	}
	resumeResp.Body.Close()

	doneJob := waitHubJob(t, ts, s.Token, job2.ID, "done", "error")
	if doneJob.State != "done" {
		t.Fatalf("expected parallel resume done, got state=%q err=%q", doneJob.State, doneJob.Error)
	}
	if doneJob.ResumeMode != "parallel" || doneJob.Connections != 4 {
		t.Fatalf("expected done parallel job with 4 connections, got mode=%q conns=%d", doneJob.ResumeMode, doneJob.Connections)
	}
	if resumedWithOffset.Load() == 0 {
		t.Fatal("expected resumed segments to request non-zero byte offsets")
	}

	finalPath := filepath.Join(s.Store.dir, "models", "parallel-qwen.gguf")
	got, err := os.ReadFile(finalPath)
	if err != nil {
		t.Fatalf("read final parallel gguf: %v", err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatalf("final parallel gguf content mismatch (got %d bytes, want %d)", len(got), len(payload))
	}
	if _, err := os.Stat(partPath); !os.IsNotExist(err) {
		t.Fatalf("expected .part removed after completion")
	}
	if _, err := os.Stat(metaPath); !os.IsNotExist(err) {
		t.Fatalf("expected .part.meta removed after completion")
	}
}

func TestHubParallelCancelDeletesPartAndMeta(t *testing.T) {
	t.Setenv("MAKO_HUB_CONNECTIONS", "4")
	s, ts := hubFixture(t)

	total := int64(4 << 20)
	var hits atomic.Int32
	fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rng := r.Header.Get("Range")
		if rng == "bytes=0-0" {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes 0-0/%d", total))
			w.Header().Set("Content-Length", "1")
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write([]byte{'X'})
			return
		}
		parts := strings.SplitN(strings.TrimPrefix(rng, "bytes="), "-", 2)
		start, _ := strconv.ParseInt(parts[0], 10, 64)
		end, _ := strconv.ParseInt(parts[1], 10, 64)
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, total))
		w.Header().Set("Content-Length", strconv.FormatInt(end-start+1, 10))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(bytes.Repeat([]byte{'B'}, 64<<10))
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		hits.Add(1)
		<-r.Context().Done()
	}))
	defer fileSrv.Close()

	resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
		URL:      fileSrv.URL + "/cancel-parallel.gguf",
		Filename: "cancel-parallel.gguf",
	})
	var job HubJob
	_ = json.NewDecoder(resp.Body).Decode(&job)
	resp.Body.Close()

	partPath := filepath.Join(s.Store.dir, "models", "cancel-parallel.gguf.part")
	metaPath := partPath + ".meta"
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if hits.Load() >= 4 {
			if _, err1 := os.Stat(partPath); err1 == nil {
				if _, err2 := os.Stat(metaPath); err2 == nil {
					break
				}
			}
		}
		time.Sleep(15 * time.Millisecond)
	}
	if _, err := os.Stat(metaPath); err != nil {
		t.Fatalf("expected .part.meta to exist before cancel: %v", err)
	}

	cancelResp := hubReq(t, ts, s.Token, "POST", "/api/hub/cancel", map[string]any{
		"id":          job.ID,
		"delete_part": true,
	})
	if cancelResp.StatusCode != 200 {
		t.Fatalf("expected 200 cancelling parallel job, got %d", cancelResp.StatusCode)
	}
	cancelResp.Body.Close()

	if _, err := os.Stat(partPath); !os.IsNotExist(err) {
		t.Fatalf("expected .part deleted on cancel")
	}
	if _, err := os.Stat(metaPath); !os.IsNotExist(err) {
		t.Fatalf("expected .part.meta deleted on cancel")
	}
}

func TestHubDownloadFallbackSingleStreamOn200AndSingleConnectionMode(t *testing.T) {
	// Part A: Server ignores Range and returns 200 OK -> clean single-stream fallback with exact SHA-256.
	t.Run("fallback on 200 OK", func(t *testing.T) {
		t.Setenv("MAKO_HUB_CONNECTIONS", "4")
		s, ts := hubFixture(t)

		payload := make([]byte, (4<<20)+777)
		for i := range payload {
			payload[i] = byte((i*13 + 7) & 0xff)
		}
		sum := sha256.Sum256(payload)
		expectedHex := hex.EncodeToString(sum[:])

		var reqCount atomic.Int32
		fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reqCount.Add(1)
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload)
		}))
		defer fileSrv.Close()

		resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
			URL:      fileSrv.URL + "/no-range-fallback.gguf",
			Filename: "no-range-fallback.gguf",
			SHA256:   expectedHex,
		})
		if resp.StatusCode != 200 {
			t.Fatalf("expected 200 starting fallback download, got %d: %s", resp.StatusCode, read(t, resp))
		}
		var job HubJob
		_ = json.NewDecoder(resp.Body).Decode(&job)
		resp.Body.Close()

		doneJob := waitHubJob(t, ts, s.Token, job.ID, "done", "error")
		if doneJob.State != "done" {
			t.Fatalf("expected fallback done, got state=%q err=%q", doneJob.State, doneJob.Error)
		}
		if doneJob.ResumeMode != "single" || doneJob.Connections != 1 {
			t.Fatalf("expected single mode with 1 connection, got mode=%q conns=%d", doneJob.ResumeMode, doneJob.Connections)
		}
		if reqCount.Load() != 1 {
			t.Fatalf("expected probe 200 OK stream to be reused directly (1 request), got %d requests", reqCount.Load())
		}
		finalPath := filepath.Join(s.Store.dir, "models", "no-range-fallback.gguf")
		got, err := os.ReadFile(finalPath)
		if err != nil || !bytes.Equal(got, payload) {
			t.Fatalf("fallback file mismatch: err=%v len=%d", err, len(got))
		}
		if _, err := os.Stat(finalPath + ".part.meta"); !os.IsNotExist(err) {
			t.Fatalf("expected no .part.meta for single-stream download")
		}
	})

	// Part B: MAKO_HUB_CONNECTIONS=1 forces single-stream without Range probe.
	t.Run("MAKO_HUB_CONNECTIONS=1 ablation", func(t *testing.T) {
		t.Setenv("MAKO_HUB_CONNECTIONS", "1")
		s, ts := hubFixture(t)

		payload := make([]byte, (4<<20)+100)
		for i := range payload {
			payload[i] = byte((i*29 + 3) & 0xff)
		}
		var sawProbe atomic.Bool
		fileSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Range") == "bytes=0-0" {
				sawProbe.Store(true)
			}
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload)
		}))
		defer fileSrv.Close()

		resp := hubReq(t, ts, s.Token, "POST", "/api/hub/download", HubDownloadRequest{
			URL:      fileSrv.URL + "/single-conn.gguf",
			Filename: "single-conn.gguf",
		})
		var job HubJob
		_ = json.NewDecoder(resp.Body).Decode(&job)
		resp.Body.Close()

		doneJob := waitHubJob(t, ts, s.Token, job.ID, "done", "error")
		if doneJob.State != "done" || doneJob.ResumeMode != "single" || doneJob.Connections != 1 {
			t.Fatalf("unexpected single-conn job: %+v", doneJob)
		}
		if sawProbe.Load() {
			t.Fatal("MAKO_HUB_CONNECTIONS=1 should skip Range: bytes=0-0 probe")
		}
	})
}

func TestHubSearchAndFilesInspectorModelScopeHuggingFaceAndSecurity(t *testing.T) {
	s, ts := hubFixture(t)
	s.Hub.ramBytesOverride = 24 << 30 // 24 GiB for deterministic RAM-fit checks.

	var msSearchBody map[string]any
	msSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "PUT" && r.URL.Path == "/api/v1/dolphin/models":
			_ = json.NewDecoder(r.Body).Decode(&msSearchBody)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"Data": map[string]any{
					"Model": map[string]any{
						"Models": []map[string]any{
							{
								"Path":            "Qwen",
								"Name":            "Qwen3-8B-GGUF",
								"Downloads":       54321,
								"Stars":           99,
								"LastUpdatedTime": 1735689600,
								"Description":     "Qwen3 8B quantized GGUF weights",
								"ChineseName":     "通义千问 3 8B",
							},
							{
								"Path":            "unsloth",
								"Name":            "DeepSeek-R1-GGUF",
								"Downloads":       12000,
								"Stars":           45,
								"LastUpdatedTime": "2026-01-10T00:00:00Z",
								"Description":     "",
								"ChineseName":     "DeepSeek R1 中文描述",
							},
						},
					},
				},
			})
		case r.Method == "GET" && r.URL.Path == "/api/v1/models/Qwen/Qwen3-8B-GGUF/repo/files":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"Data": map[string]any{
					"Files": []map[string]any{
						{"Name": "README.md", "Path": "README.md", "Type": "blob", "Size": 1024},
						{"Name": "subdir", "Path": "subdir", "Type": "tree", "Size": 0},
						{
							"Name":   "Qwen3-8B-BF16.gguf",
							"Path":   "Qwen3-8B-BF16.gguf",
							"Type":   "blob",
							"Size":   int64(23) << 30, // > 90% of 24 GiB -> offload
							"Sha256": strings.Repeat("a", 64),
						},
						{
							"Name":   "Qwen3-8B-Q8_0.gguf",
							"Path":   "Qwen3-8B-Q8_0.gguf",
							"Type":   "blob",
							"Size":   int64(19) << 30, // ~79% of 24 GiB -> tight
							"Sha256": strings.Repeat("b", 64),
						},
						{
							"Name":   "Qwen3-8B-Q4_K_M.gguf",
							"Path":   "Qwen3-8B-Q4_K_M.gguf",
							"Type":   "blob",
							"Size":   int64(5) << 30, // ~21% of 24 GiB -> comfortable
							"Sha256": strings.Repeat("c", 64),
						},
						{
							"Name":   "Qwen3-8B-IQ4_XS.gguf",
							"Path":   "Qwen3-8B-IQ4_XS.gguf",
							"Type":   "blob",
							"Size":   0, // unknown size
							"Sha256": "invalid-short-sha",
						},
						{
							"Name": "Qwen3-8B-Q4_K_M-00002-of-00003.gguf",
							"Path": "split/Qwen3-8B-Q4_K_M-00002-of-00003.gguf",
							"Type": "blob",
							"Size": int64(2) << 30,
						},
						{
							"Name": "Qwen3-8B-Q4_K_M-00001-of-00003.gguf",
							"Path": "split/Qwen3-8B-Q4_K_M-00001-of-00003.gguf",
							"Type": "blob",
							"Size": int64(2) << 30,
						},
					},
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer msSrv.Close()

	var hfQuery string
	hfSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/models":
			hfQuery = r.URL.RawQuery
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{
					"id":           "bartowski/Llama-3.2-3B-Instruct-GGUF",
					"downloads":    88000,
					"likes":        321,
					"lastModified": "2026-02-01T12:00:00.000Z",
					"pipeline_tag": "text-generation",
				},
			})
		case r.Method == "GET" && r.URL.Path == "/api/models/bartowski/Llama-3.2-3B-Instruct-GGUF":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"siblings": []map[string]any{
					{"rfilename": "README.md", "size": 500},
					{
						"rfilename": "Q4_K_M/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
						"size":      int64(2) << 30,
						"lfs": map[string]any{
							"sha256": strings.Repeat("d", 64),
							"size":   int64(2) << 30,
						},
					},
					{
						"rfilename": "Llama-3.2-3B-Instruct-MXFP4.gguf",
						"size":      int64(18) << 30,
					},
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer hfSrv.Close()

	s.Hub.searchBaseURLs = map[string]string{
		hubMirrorModelScope:  msSrv.URL,
		hubMirrorHuggingFace: hfSrv.URL,
		hubMirrorChina:       hfSrv.URL,
	}

	// 1. ModelScope search appends " GGUF" and parses fields.
	resp := hubReq(t, ts, s.Token, "GET", "/api/hub/search?q=Qwen3&mirror=modelscope&limit=50", nil)
	if resp.StatusCode != 200 {
		t.Fatalf("expected 200 on modelscope search, got %d: %s", resp.StatusCode, read(t, resp))
	}
	var msOut HubSearchResponse
	if err := json.NewDecoder(resp.Body).Decode(&msOut); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	if msOut.Mirror != "modelscope" || len(msOut.Results) != 2 {
		t.Fatalf("unexpected modelscope search output: %+v", msOut)
	}
	if msSearchBody["Name"] != "Qwen3 GGUF" || msSearchBody["PageSize"] != float64(30) {
		t.Fatalf("unexpected modelscope request body: %+v", msSearchBody)
	}
	if msOut.Results[0].Repo != "Qwen/Qwen3-8B-GGUF" || msOut.Results[0].PageURL != "https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF" || msOut.Results[0].Likes != 99 {
		t.Fatalf("unexpected first modelscope result: %+v", msOut.Results[0])
	}
	if msOut.Results[1].Summary != "DeepSeek R1 中文描述" {
		t.Fatalf("expected fallback to ChineseName summary, got %q", msOut.Results[1].Summary)
	}

	// 2. HuggingFace search.
	hfResp := hubReq(t, ts, s.Token, "GET", "/api/hub/search?q=Llama&mirror=huggingface&limit=10", nil)
	if hfResp.StatusCode != 200 {
		t.Fatalf("expected 200 on hf search, got %d: %s", hfResp.StatusCode, read(t, hfResp))
	}
	var hfOut HubSearchResponse
	if err := json.NewDecoder(hfResp.Body).Decode(&hfOut); err != nil {
		t.Fatal(err)
	}
	hfResp.Body.Close()
	if hfOut.Mirror != "huggingface" || len(hfOut.Results) != 1 {
		t.Fatalf("unexpected hf search output: %+v", hfOut)
	}
	if !strings.Contains(hfQuery, "filter=gguf") || !strings.Contains(hfQuery, "limit=10") {
		t.Fatalf("unexpected hf query string: %q", hfQuery)
	}
	if hfOut.Results[0].Owner != "bartowski" || hfOut.Results[0].PageURL != "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF" {
		t.Fatalf("unexpected hf result: %+v", hfOut.Results[0])
	}

	// 3. ModelScope repo files inspector: quant, shard, RAM-fit, sorting, SHA-256.
	filesResp := hubReq(t, ts, s.Token, "GET", "/api/hub/files?repo=Qwen/Qwen3-8B-GGUF&mirror=modelscope", nil)
	if filesResp.StatusCode != 200 {
		t.Fatalf("expected 200 on modelscope files, got %d: %s", filesResp.StatusCode, read(t, filesResp))
	}
	var msFiles HubFilesResponse
	if err := json.NewDecoder(filesResp.Body).Decode(&msFiles); err != nil {
		t.Fatal(err)
	}
	filesResp.Body.Close()

	if msFiles.RAMBytes != (24<<30) || len(msFiles.Files) != 6 {
		t.Fatalf("expected 6 gguf files and 24 GiB RAM, got ram=%d files=%+v", msFiles.RAMBytes, msFiles.Files)
	}
	// First should be Q4_K_M (comfortable), second Q8_0 (tight), then IQ4_XS (unknown), BF16 (offload), then split shards 1 & 2.
	if msFiles.Files[0].Quant != "Q4_K_M" || msFiles.Files[0].RAMFit != "comfortable" || msFiles.Files[0].RAMFitLabel != "内存充裕" || msFiles.Files[0].SHA256 != strings.Repeat("c", 64) {
		t.Fatalf("unexpected first file: %+v", msFiles.Files[0])
	}
	if msFiles.Files[1].Quant != "Q8_0" || msFiles.Files[1].RAMFit != "tight" || msFiles.Files[1].RAMFitLabel != "内存偏紧" {
		t.Fatalf("unexpected second file: %+v", msFiles.Files[1])
	}
	if msFiles.Files[2].Quant != "IQ4_XS" || msFiles.Files[2].RAMFit != "unknown" || msFiles.Files[2].RAMFitLabel != "未知大小" || msFiles.Files[2].SHA256 != "" {
		t.Fatalf("unexpected third file: %+v", msFiles.Files[2])
	}
	if msFiles.Files[3].Quant != "BF16" || msFiles.Files[3].RAMFit != "offload" || msFiles.Files[3].RAMFitLabel != "需按需换页 / 外置盘" {
		t.Fatalf("unexpected fourth file: %+v", msFiles.Files[3])
	}
	if !msFiles.Files[4].IsSplit || msFiles.Files[4].ShardIndex != 1 || msFiles.Files[4].ShardTotal != 3 {
		t.Fatalf("unexpected first split shard: %+v", msFiles.Files[4])
	}
	if !msFiles.Files[5].IsSplit || msFiles.Files[5].ShardIndex != 2 || msFiles.Files[5].ShardTotal != 3 {
		t.Fatalf("unexpected second split shard: %+v", msFiles.Files[5])
	}
	if msFiles.Files[4].URL != "https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/split/Qwen3-8B-Q4_K_M-00001-of-00003.gguf" {
		t.Fatalf("unexpected split file URL: %q", msFiles.Files[4].URL)
	}

	// 4. HF-Mirror repo files inspector: subdirectory path & LFS SHA-256.
	hfFilesResp := hubReq(t, ts, s.Token, "GET", "/api/hub/files?repo=bartowski/Llama-3.2-3B-Instruct-GGUF&mirror=hf-mirror", nil)
	if hfFilesResp.StatusCode != 200 {
		t.Fatalf("expected 200 on hf-mirror files, got %d: %s", hfFilesResp.StatusCode, read(t, hfFilesResp))
	}
	var hfFiles HubFilesResponse
	if err := json.NewDecoder(hfFilesResp.Body).Decode(&hfFiles); err != nil {
		t.Fatal(err)
	}
	hfFilesResp.Body.Close()
	if len(hfFiles.Files) != 2 {
		t.Fatalf("expected 2 gguf files from hf-mirror, got %+v", hfFiles.Files)
	}
	if hfFiles.Files[0].Quant != "Q4_K_M" || hfFiles.Files[0].SHA256 != strings.Repeat("d", 64) || hfFiles.Files[0].URL != "https://hf-mirror.com/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Q4_K_M/Llama-3.2-3B-Instruct-Q4_K_M.gguf" {
		t.Fatalf("unexpected first hf-mirror file: %+v", hfFiles.Files[0])
	}
	if hfFiles.Files[1].Quant != "MXFP4" || hfFiles.Files[1].RAMFit != "tight" {
		t.Fatalf("unexpected second hf-mirror file: %+v", hfFiles.Files[1])
	}

	// 5. SSRF / invalid mirror / invalid repo / missing auth rejections.
	badRequests := []struct {
		name   string
		token  string
		path   string
		status int
	}{
		{"unauth search", "", "/api/hub/search?q=qwen&mirror=modelscope", 401},
		{"unauth files", "", "/api/hub/files?repo=Qwen/Qwen3-8B-GGUF&mirror=modelscope", 401},
		{"empty query", s.Token, "/api/hub/search?q=&mirror=modelscope", 400},
		{"ssrf mirror host", s.Token, "/api/hub/search?q=qwen&mirror=evil.example", 400},
		{"ssrf mirror url", s.Token, "/api/hub/search?q=qwen&mirror=http://127.0.0.1:8080", 400},
		{"files invalid mirror", s.Token, "/api/hub/files?repo=Qwen/Qwen3-8B-GGUF&mirror=https://evil.com", 400},
		{"files traversal repo", s.Token, "/api/hub/files?repo=../etc&mirror=modelscope", 400},
		{"files scheme repo", s.Token, "/api/hub/files?repo=https://evil.com/x&mirror=modelscope", 400},
		{"files multi-slash repo", s.Token, "/api/hub/files?repo=a/b/c&mirror=huggingface", 400},
		{"files dotdot repo", s.Token, "/api/hub/files?repo=Qwen/..&mirror=huggingface", 400},
		{"files empty repo", s.Token, "/api/hub/files?repo=&mirror=huggingface", 400},
	}
	for _, tc := range badRequests {
		t.Run(tc.name, func(t *testing.T) {
			r := hubReq(t, ts, tc.token, "GET", tc.path, nil)
			body := read(t, r)
			if r.StatusCode != tc.status {
				t.Fatalf("%s: expected %d, got %d (%s)", tc.name, tc.status, r.StatusCode, body)
			}
		})
	}
}
