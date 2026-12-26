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

	if len(st.Catalog) != 7 {
		t.Fatalf("expected 7 curated catalog entries, got %d", len(st.Catalog))
	}
	hasExtRec := false
	supportedArchs := map[string]bool{"qwen4exp": true, "qwen3": true, "qwen2": true, "llama": true}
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
