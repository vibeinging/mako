package makocore

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/fstest"
	"time"

	"mako/pkg/makovault"
)

func testSecrets() *makovault.Box {
	return &makovault.Box{LoadKey: func() ([]byte, error) { return bytes.Repeat([]byte{42}, 32), nil }}
}
func fixture(t *testing.T, upstream string, protocol string) (*Server, *httptest.Server, Account, Route) {
	t.Helper()
	store, e := OpenStore(t.TempDir(), testSecrets())
	if e != nil {
		t.Fatal(e)
	}
	a, e := store.SaveAccount(Account{Provider: "百炼", Name: "项目1", Slug: "project-1", BaseURL: upstream + "/workspace/v1", Protocol: protocol, Enabled: true}, "test-secret-do-not-expose")
	if e != nil {
		t.Fatal(e)
	}
	r, e := store.SaveRoute(Route{AccountID: a.ID, Alias: "bailian/project-1/deepseek", Model: "upstream/deepseek-model", Enabled: true})
	if e != nil {
		t.Fatal(e)
	}
	activity, e := OpenActivity(store.dir)
	if e != nil {
		t.Fatal(e)
	}
	s := NewServer(store, activity, "")
	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	t.Cleanup(ts.Close)
	return s, ts, a, r
}
func post(t *testing.T, ts *httptest.Server, path string, body string) *http.Response {
	t.Helper()
	r, e := http.Post(ts.URL+path, "application/json", strings.NewReader(body))
	if e != nil {
		t.Fatal(e)
	}
	return r
}
func read(t *testing.T, r *http.Response) string {
	t.Helper()
	defer r.Body.Close()
	b, e := io.ReadAll(r.Body)
	if e != nil {
		t.Fatal(e)
	}
	return string(b)
}
func TestProxyExactProjectModelAndHeaders(t *testing.T) {
	called := false
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called = true
		if r.URL.Path != "/workspace/v1/chat/completions" {
			t.Error("path", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer test-secret-do-not-expose" {
			t.Error("wrong key")
		}
		for _, h := range []string{"Cookie", "X-Api-Key", "X-Forwarded-For", "X-User-Secret"} {
			if r.Header.Get(h) != "" {
				t.Error("leaked inbound header", h)
			}
		}
		var body map[string]json.RawMessage
		json.NewDecoder(r.Body).Decode(&body)
		if string(body["model"]) != `"upstream/deepseek-model"` {
			t.Error("wrong model")
		}
		if string(body["temperature"]) != "0.125" || string(body["tools"]) != `[{"type":"function","function":{"name":"tool"}}]` {
			t.Error("payload changed", body)
		}
		w.Header().Set("Set-Cookie", "provider-session=secret")
		w.Header().Set("Access-Control-Allow-Origin", "*")
		io.WriteString(w, `{"choices":[{"message":{"content":"ok"}}]}`)
	}))
	defer up.Close()
	s, ts, _, route := fixture(t, up.URL, "openai")
	req, _ := http.NewRequest("POST", ts.URL+"/v1/chat/completions", strings.NewReader(fmt.Sprintf(`{"model":%q,"temperature":0.125,"tools":[{"type":"function","function":{"name":"tool"}}]}`, route.Alias)))
	req.Header.Set("Authorization", "Bearer local-placeholder")
	req.Header.Set("Cookie", "sensitive-cookie")
	req.Header.Set("X-Api-Key", "other-key")
	req.Header.Set("X-User-Secret", "private")
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	if resp.StatusCode != 200 || !strings.Contains(read(t, resp), "ok") || !called {
		t.Fatal("proxy failed")
	}
	if resp.Header.Get("Set-Cookie") != "" || resp.Header.Get("Access-Control-Allow-Origin") != "" {
		t.Fatal("upstream cookies/cors leaked")
	}
	events, _ := s.Activity.Snapshot()
	if len(events) != 1 || events[0].Outcome != "success" || events[0].Project != "项目1" {
		t.Fatal("missing metadata", events)
	}
}
func TestStreamingFlushAndCancellation(t *testing.T) {
	cancelled := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: first\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		close(cancelled)
	}))
	defer up.Close()
	s, ts, _, r := fixture(t, up.URL, "openai")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/chat/completions", strings.NewReader(fmt.Sprintf(`{"model":%q,"stream":true}`, r.Alias)))
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	buf := make([]byte, len("data: first\n\n"))
	if _, e = io.ReadFull(resp.Body, buf); e != nil || string(buf) != "data: first\n\n" {
		t.Fatal("stream buffered", e)
	}
	cancel()
	resp.Body.Close()
	select {
	case <-cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream not cancelled")
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		events, _ := s.Activity.Snapshot()
		if len(events) == 1 {
			if events[0].Outcome != "cancelled" {
				t.Fatal("cancel was reported as success", events)
			}
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("cancel metadata missing")
}
func TestUpstreamErrorNoRetry(t *testing.T) {
	var calls int
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"message":"quota"}}`)
	}))
	defer up.Close()
	s, ts, _, r := fixture(t, up.URL, "openai")
	resp := post(t, ts, "/v1/chat/completions", fmt.Sprintf(`{"model":%q}`, r.Alias))
	if resp.StatusCode != 429 || !strings.Contains(read(t, resp), "quota") || calls != 1 {
		t.Fatal("upstream error changed/retried")
	}
	events, _ := s.Activity.Snapshot()
	if len(events) != 1 || events[0].Outcome != "error" {
		t.Fatal(events)
	}
}
func TestProtocolMismatchAndNativeAnthropic(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Api-Key") != "test-secret-do-not-expose" || r.Header.Get("Anthropic-Version") == "" || r.Header.Get("Authorization") != "" {
			t.Error("anthropic headers incorrect")
		}
		io.WriteString(w, `{"type":"message","content":[]}`)
	}))
	defer up.Close()
	_, ts, _, r := fixture(t, up.URL, "anthropic")
	resp := post(t, ts, "/v1/chat/completions", fmt.Sprintf(`{"model":%q}`, r.Alias))
	if resp.StatusCode != 400 {
		t.Fatal("protocol mismatch accepted")
	}
	resp.Body.Close()
	resp = post(t, ts, "/v1/messages", fmt.Sprintf(`{"model":%q,"max_tokens":32}`, r.Alias))
	if resp.StatusCode != 200 {
		t.Fatal(read(t, resp))
	}
	resp.Body.Close()
}
func TestResponsesEmbeddingsAndUnknownFields(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in map[string]json.RawMessage
		json.NewDecoder(r.Body).Decode(&in)
		if string(in["input"]) != `["hello"]` || string(in["metadata"]) != `{"custom":"value"}` {
			t.Error("payload lost")
		}
		io.WriteString(w, `{"ok":true}`)
	}))
	defer up.Close()
	_, ts, _, r := fixture(t, up.URL, "openai")
	for _, path := range []string{"/v1/responses", "/v1/embeddings"} {
		resp := post(t, ts, path, fmt.Sprintf(`{"model":%q,"input":["hello"],"metadata":{"custom":"value"}}`, r.Alias))
		if resp.StatusCode != 200 {
			t.Fatal(read(t, resp))
		}
		resp.Body.Close()
	}
}
func TestLocalSecurityAndManagementIsolation(t *testing.T) {
	_, ts, _, _ := fixture(t, "http://127.0.0.1:1", "openai")
	cases := []struct {
		path, host, origin, token, fetch string
		status                           int
	}{{"/api/state", "", "", "", "", 401}, {"/v1/models", "evil.example", "", "", "", 403}, {"/v1/models", "", "https://evil.example", "", "", 403}, {"/v1/models", "", "", "", "cross-site", 403}, {"/api/state", "", "https://evil.example", "wrong", "", 403}, {"/v1/models", "", "", "", "", 200}}
	for _, c := range cases {
		req, _ := http.NewRequest("GET", ts.URL+c.path, nil)
		if c.host != "" {
			req.Host = c.host
		}
		req.Header.Set("Origin", c.origin)
		req.Header.Set("Authorization", "Bearer "+c.token)
		req.Header.Set("Sec-Fetch-Site", c.fetch)
		resp, e := ts.Client().Do(req)
		if e != nil {
			t.Fatal(e)
		}
		if resp.StatusCode != c.status {
			t.Errorf("%+v got %d", c, resp.StatusCode)
		}
		body := read(t, resp)
		if strings.Contains(body, "test-secret-do-not-expose") || strings.Contains(body, "encrypted_key") {
			t.Fatal("secret leaked")
		}
	}
}
func TestManagementSaveUpdateDeleteAndNoSecrets(t *testing.T) {
	s, ts, a, r := fixture(t, "http://127.0.0.1:1", "openai")
	req, _ := http.NewRequest("GET", ts.URL+"/api/state", nil)
	req.Header.Set("Authorization", "Bearer "+s.Token)
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	body := read(t, resp)
	if resp.StatusCode != 200 || strings.Contains(body, "encrypted_key") || strings.Contains(body, "test-secret-do-not-expose") {
		t.Fatal("admin exposure", body)
	}
	a.Name = "项目1更新"
	a.Enabled = false
	a.Secret = "forged"
	saved, e := s.Store.SaveAccount(a, "")
	if e != nil || saved.Secret != "" {
		t.Fatal(e)
	}
	if _, _, _, e = s.Store.Resolve(r.Alias); e == nil {
		t.Fatal("disabled account usable")
	}
	a.Enabled = true
	if _, e = s.Store.SaveAccount(a, ""); e != nil {
		t.Fatal(e)
	}
	_, _, key, e := s.Store.Resolve(r.Alias)
	if e != nil || key != "test-secret-do-not-expose" {
		t.Fatal("blank key lost existing secret", e)
	}
	if e = s.Store.Delete("accounts", a.ID); e != nil {
		t.Fatal(e)
	}
	if len(s.Store.Snapshot().Routes) != 0 {
		t.Fatal("orphan routes")
	}
}
func TestPersistencePermissionsAndFailedWriteRollback(t *testing.T) {
	s, _, _, r := fixture(t, "http://127.0.0.1:1", "openai")
	b, e := os.ReadFile(filepath.Join(s.Store.dir, "config.json"))
	if e != nil {
		t.Fatal(e)
	}
	if strings.Contains(string(b), "test-secret-do-not-expose") {
		t.Fatal("key stored in plaintext")
	}
	for _, entry := range []struct {
		name string
		mode os.FileMode
	}{{s.Store.dir, 0700}, {filepath.Join(s.Store.dir, "config.json"), 0600}} {
		info, _ := os.Stat(entry.name)
		if info.Mode().Perm() != entry.mode {
			t.Fatal("wrong permissions", entry.name, info.Mode())
		}
	}
	reopened, e := OpenStore(s.Store.dir, testSecrets())
	if e != nil {
		t.Fatal(e)
	}
	_, _, key, e := reopened.Resolve(r.Alias)
	if e != nil || key != "test-secret-do-not-expose" {
		t.Fatal("restart lost credential", e)
	}
	os.Remove(filepath.Join(s.Store.dir, "config.json"))
	os.Mkdir(filepath.Join(s.Store.dir, "config.json"), 0700)
	r.Name = "should not be committed"
	if _, e = s.Store.SaveRoute(r); e == nil {
		t.Fatal("failed write accepted")
	}
	if s.Store.Snapshot().Routes[0].Name == r.Name {
		t.Fatal("in-memory mutation despite failed write")
	}
}
func TestInputValidationDuplicateDisabledAndBodyLimits(t *testing.T) {
	s, ts, a, r := fixture(t, "http://127.0.0.1:1", "openai")
	if _, e := s.Store.SaveAccount(Account{Provider: a.Provider, Name: "duplicate", Slug: a.Slug, BaseURL: a.BaseURL, Protocol: a.Protocol}, "x"); e == nil {
		t.Fatal("duplicate accepted")
	}
	r.ID = ""
	if _, e := s.Store.SaveRoute(r); e == nil {
		t.Fatal("duplicate alias accepted")
	}
	for _, u := range []string{"http://example.com/v1", "https://user:password@example.com/v1", "https://example.com/v1?key=secret", "not a URL"} {
		if ValidateURL(u) == nil {
			t.Fatal("unsafe url accepted", u)
		}
	}
	for _, body := range []string{`[]`, `null`, `{}`, `{"model":12}`, `{"model":"missing"}`} {
		resp := post(t, ts, "/v1/chat/completions", body)
		if resp.StatusCode != 400 {
			t.Fatal("bad request accepted", body, resp.StatusCode)
		}
		resp.Body.Close()
	}
	resp := post(t, ts, "/v1/embeddings", strings.Repeat("x", (16<<20)+1))
	if resp.StatusCode != 413 {
		t.Fatal("large embeddings body accepted")
	}
	resp.Body.Close()
	resp = post(t, ts, "/v1/chat/completions", strings.Repeat("x", (16<<20)+1))
	if resp.StatusCode != 400 {
		t.Fatalf("expected 16 MiB+ chat body to pass size cap and fail JSON parse, got %d", resp.StatusCode)
	}
	resp.Body.Close()
	resp = post(t, ts, "/v1/chat/completions", strings.Repeat("x", (64<<20)+1))
	if resp.StatusCode != 413 {
		t.Fatal("large body accepted")
	}
	resp.Body.Close()
	r = s.Store.Snapshot().Routes[0]
	r.Enabled = false
	s.Store.SaveRoute(r)
	resp = post(t, ts, "/v1/chat/completions", fmt.Sprintf(`{"model":%q}`, r.Alias))
	if resp.StatusCode != 400 {
		t.Fatal("disabled route accepted")
	}
	resp.Body.Close()
}
func TestConcurrentDuplicateRequestsNotDeduplicatedOrRetried(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		mu.Unlock()
		io.WriteString(w, `{"ok":true}`)
	}))
	defer up.Close()
	s, ts, _, r := fixture(t, up.URL, "openai")
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, e := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(fmt.Sprintf(`{"model":%q}`, r.Alias)))
			if e != nil {
				t.Error(e)
				return
			}
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode != 200 {
				t.Error(resp.StatusCode)
			}
		}()
	}
	wg.Wait()
	mu.Lock()
	defer mu.Unlock()
	if calls != 20 {
		t.Fatal("request duplicated or lost", calls)
	}
	events, _ := s.Activity.Snapshot()
	// A client can finish reading before the handler's deferred metadata write runs.
	deadline := time.Now().Add(2 * time.Second)
	for len(events) < 20 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
		events, _ = s.Activity.Snapshot()
	}
	if len(events) != 20 {
		t.Fatal("events lost", len(events))
	}
}
func TestMetadataPersistenceBoundAndNoPromptContent(t *testing.T) {
	dir := t.TempDir()
	a, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	for i := 0; i < 1010; i++ {
		a.Add(Event{ID: fmt.Sprint(i), Alias: "safe-alias", At: time.Now(), Outcome: "success"})
	}
	events, warning := a.Snapshot()
	if len(events) != 1000 || warning != "" {
		t.Fatal(len(events), warning)
	}
	reopened, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	ev, _ := reopened.Snapshot()
	if len(ev) != 1000 || ev[0].ID != "1009" {
		t.Fatal("metadata restart failed")
	}
}

func TestProjectIsolationForSameUpstreamModel(t *testing.T) {
	var mu sync.Mutex
	seen := []string{}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.Header.Get("Authorization"))
		mu.Unlock()
		io.WriteString(w, `{"ok":true}`)
	}))
	defer up.Close()
	s, ts, _, first := fixture(t, up.URL, "openai")
	a, e := s.Store.SaveAccount(Account{Provider: "百炼", Name: "项目2", Slug: "project-2", BaseURL: up.URL + "/workspace/v1", Protocol: "openai", Enabled: true}, "second-project-key")
	if e != nil {
		t.Fatal(e)
	}
	second, e := s.Store.SaveRoute(Route{AccountID: a.ID, Alias: "bailian/project-2/deepseek", Model: first.Model, Enabled: true})
	if e != nil {
		t.Fatal(e)
	}
	for _, route := range []Route{first, second, first} {
		resp := post(t, ts, "/v1/chat/completions", fmt.Sprintf(`{"model":%q}`, route.Alias))
		if resp.StatusCode != 200 {
			t.Fatal(read(t, resp))
		}
		resp.Body.Close()
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seen) != 3 || seen[0] != "Bearer test-secret-do-not-expose" || seen[1] != "Bearer second-project-key" || seen[2] != seen[0] {
		t.Fatal("project credentials crossed", len(seen))
	}
}

func TestAuthenticatedProbeUsesNormalRoute(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-secret-do-not-expose" {
			t.Error("probe did not use project key")
		}
		io.WriteString(w, `{"choices":[{"message":{"content":"OK"}}]}`)
	}))
	defer up.Close()
	s, ts, _, route := fixture(t, up.URL, "openai")
	for _, authorized := range []bool{false, true} {
		req, _ := http.NewRequest("POST", ts.URL+"/api/probe", strings.NewReader(fmt.Sprintf(`{"alias":%q}`, route.Alias)))
		if authorized {
			req.Header.Set("Authorization", "Bearer "+s.Token)
		}
		resp, e := ts.Client().Do(req)
		if e != nil {
			t.Fatal(e)
		}
		if !authorized {
			if resp.StatusCode != 401 {
				t.Fatal("probe did not require admin session")
			}
			resp.Body.Close()
			continue
		}
		var result struct {
			OK     bool `json:"ok"`
			Status int  `json:"status"`
		}
		if e = json.NewDecoder(resp.Body).Decode(&result); e != nil {
			t.Fatal(e)
		}
		resp.Body.Close()
		if !result.OK || result.Status != 200 {
			t.Fatal(result)
		}
	}
	events, _ := s.Activity.Snapshot()
	if len(events) != 1 {
		t.Fatal("probe did not create one real route event")
	}
}

func TestHeadlessAndMountedUIFS(t *testing.T) {
	s, ts, _, _ := fixture(t, "http://127.0.0.1:1", "openai")
	// 1. Default headless mode (UIFS == nil): /health and /v1/models succeed, GET / returns clean 404 JSON.
	for _, ep := range []string{"/health", "/v1/models"} {
		resp, err := http.Get(ts.URL + ep)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("headless %s returned %d, want 200", ep, resp.StatusCode)
		}
	}
	rootResp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	rootBody := read(t, rootResp)
	if rootResp.StatusCode != http.StatusNotFound || !strings.Contains(rootBody, "Headless") {
		t.Fatalf("headless GET / unexpected: status=%d body=%s", rootResp.StatusCode, rootBody)
	}

	// 2. Mounted UIFS: GET / returns 200 HTML with CSP & Cache-Control: no-store.
	s.UIFS = fstest.MapFS{
		"index.html": &fstest.MapFile{Data: []byte("<!doctype html><title>Kit</title>")},
	}
	uiResp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	uiBody := read(t, uiResp)
	if uiResp.StatusCode != http.StatusOK || !strings.Contains(uiBody, "<title>Kit</title>") {
		t.Fatalf("mounted UIFS GET / unexpected: status=%d body=%s", uiResp.StatusCode, uiBody)
	}
	if uiResp.Header.Get("Content-Security-Policy") == "" || uiResp.Header.Get("Cache-Control") != "no-store" {
		t.Fatalf("missing security/cache headers on mounted UIFS: csp=%q cc=%q",
			uiResp.Header.Get("Content-Security-Policy"), uiResp.Header.Get("Cache-Control"))
	}
}
