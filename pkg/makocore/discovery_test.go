package makocore

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestConnectionPrefixAutomaticAndUppercase(t *testing.T) {
	s, _, _, _ := fixture(t, "http://127.0.0.1:1", "openai")
	base := Account{Provider: "test-provider", Name: "WorkspaceAlpha", BaseURL: "https://example.com/v1", Protocol: "openai", Enabled: true}
	a, e := s.Store.SaveAccount(base, "test-key")
	if e != nil || a.Slug != "workspacealpha" {
		t.Fatal(a.Slug, e)
	}
	duplicate, e := s.Store.SaveAccount(base, "another-test-key")
	if e != nil || duplicate.Slug != "workspacealpha-2" {
		t.Fatal(duplicate.Slug, e)
	}
	base.Slug = "  Normal  "
	a, e = s.Store.SaveAccount(base, "test-key")
	if e != nil || a.Slug != "normal" {
		t.Fatal("uppercase prefix rejected", e)
	}
	a.Slug = ""
	saved, e := s.Store.SaveAccount(a, "")
	if e != nil || saved.Slug != "normal" || !saved.HasKey {
		t.Fatal("empty edit changed identity or key", e)
	}
	base.Slug = ""
	base.Name = "项目1"
	a, e = s.Store.SaveAccount(base, "test-key")
	if e != nil || a.Slug != "project-1" {
		t.Fatal(a.Slug, e)
	}
}

func TestDiscoverOpenAIListUsesSelectedConnection(t *testing.T) {
	calls := 0
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.Method != "GET" || r.URL.Path != "/workspace/v1/models" || r.Header.Get("Authorization") != "Bearer test-secret-do-not-expose" {
			t.Error("incorrect model request")
		}
		io.WriteString(w, `{"object":"list","data":[{"id":"z-model"},{"id":"a-model","name":"Alpha"},{"id":"a-model"},{"id":""}]}`)
	}))
	defer up.Close()
	s, _, a, _ := fixture(t, up.URL, "openai")
	result, e := s.DiscoverModels(context.Background(), a.ID)
	if e != nil || !result.Complete || len(result.Data) != 2 || result.Data[0].ID != "a-model" || calls != 1 {
		t.Fatal(result, e)
	}
	events, _ := s.Activity.Snapshot()
	if len(events) != 0 {
		t.Fatal("model listing counted as inference")
	}
}

func TestDiscoverAnthropicPagination(t *testing.T) {
	calls := 0
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.Header.Get("X-Api-Key") != "test-secret-do-not-expose" || r.Header.Get("Anthropic-Version") == "" || r.Header.Get("Authorization") != "" {
			t.Error("incorrect anthropic auth")
		}
		if r.URL.Query().Get("limit") != "100" {
			t.Error("missing page size")
		}
		if calls == 1 {
			io.WriteString(w, `{"data":[{"id":"claude-a","display_name":"Claude A"}],"has_more":true,"last_id":"claude-a"}`)
		} else {
			if r.URL.Query().Get("after_id") != "claude-a" {
				t.Error("cursor missing")
			}
			io.WriteString(w, `{"data":[{"id":"claude-b","display_name":"Claude B"}],"has_more":false}`)
		}
	}))
	defer up.Close()
	s, _, a, _ := fixture(t, up.URL, "anthropic")
	result, e := s.DiscoverModels(context.Background(), a.ID)
	if e != nil || !result.Complete || len(result.Data) != 2 || calls != 2 {
		t.Fatal(result, e)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func TestDiscoverDashscopeOfficialPathAndPagination(t *testing.T) {
	s, _, a, _ := fixture(t, "http://127.0.0.1:1", "openai")
	a.BaseURL = "https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
	if _, e := s.Store.SaveAccount(a, ""); e != nil {
		t.Fatal(e)
	}
	calls := 0
	s.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		if r.URL.Host != "workspace.cn-beijing.maas.aliyuncs.com" || r.URL.Path != "/api/v1/models" || r.Header.Get("Authorization") != "Bearer test-secret-do-not-expose" {
			t.Error("incorrect dashscope target")
		}
		if r.URL.Query().Get("page_no") != fmt.Sprint(calls) || r.URL.Query().Get("page_size") != "100" {
			t.Error("incorrect dashscope pagination")
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(fmt.Sprintf(`{"output":{"total":101,"models":[{"model":"model-%d","name":"Name"}]}}`, calls))), Header: make(http.Header)}, nil
	})
	result, e := s.DiscoverModels(context.Background(), a.ID)
	if e != nil || !result.Complete || len(result.Data) != 2 || calls != 2 {
		t.Fatal(result, e)
	}
}

func TestDiscoverDoesNotForwardSecretsOnRedirect(t *testing.T) {
	leaked := false
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { leaked = true; io.WriteString(w, `{"data":[]}`) }))
	defer target.Close()
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Redirect(w, r, target.URL+"/models", 302) }))
	defer up.Close()
	s, _, a, _ := fixture(t, up.URL, "openai")
	_, e := s.DiscoverModels(context.Background(), a.ID)
	if e == nil || leaked {
		t.Fatal("discovery followed redirect")
	}
}

func TestDiscoverErrorDoesNotExposeProviderBody(t *testing.T) {
	for _, status := range []int{401, 403, 404, 500, 200} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(status)
				io.WriteString(w, "invalid response test-secret-do-not-expose")
			}))
			defer up.Close()
			s, _, a, _ := fixture(t, up.URL, "openai")
			_, e := s.DiscoverModels(context.Background(), a.ID)
			if e == nil || strings.Contains(e.Error(), "test-secret-do-not-expose") {
				t.Fatal("raw body exposed", e)
			}
		})
	}
}

func TestDiscoverCancellationAndIncompletePagination(t *testing.T) {
	started := make(chan struct{})
	cancelled := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { close(started); <-r.Context().Done(); close(cancelled) }))
	defer up.Close()
	s, _, a, _ := fixture(t, up.URL, "openai")
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { _, e := s.DiscoverModels(ctx, a.ID); done <- e }()
	<-started
	cancel()
	select {
	case <-cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("cancel not forwarded")
	}
	if e := <-done; e == nil {
		t.Fatal("cancel reported as success")
	}
	partial := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"data":[{"id":"only-page"}],"has_more":true}`)
	}))
	defer partial.Close()
	a.BaseURL = partial.URL + "/v1"
	s.Store.SaveAccount(a, "")
	result, e := s.DiscoverModels(context.Background(), a.ID)
	if e != nil || result.Complete || result.Warning == "" || len(result.Data) != 1 {
		t.Fatal("partial list reported complete", result, e)
	}
}

func TestImportSelectionAtomicIdempotentAndExactIDs(t *testing.T) {
	s, _, a, _ := fixture(t, "http://127.0.0.1:1", "openai")
	before := len(s.Store.Snapshot().Routes)
	_, _, e := s.Store.ImportModels(a.ID, []ModelChoice{{ID: "valid-model"}, {ID: "bad\nmodel"}})
	if e == nil || len(s.Store.Snapshot().Routes) != before {
		t.Fatal("partial import committed")
	}
	added, skipped, e := s.Store.ImportModels(a.ID, []ModelChoice{{ID: "vendor/deepseek-model", Name: "DeepSeek"}, {ID: "vendor/deepseek-model"}, {ID: strings.Repeat("a", 190)}})
	if e != nil || len(added) != 2 || skipped != 1 {
		t.Fatal(len(added), skipped, e)
	}
	for _, r := range added {
		if !aliasRE.MatchString(r.Alias) || len(r.Alias) > 200 {
			t.Fatal("invalid generated alias", r.Alias)
		}
		resolved, _, key, e := s.Store.Resolve(r.Alias)
		if e != nil || key != "test-secret-do-not-expose" || resolved.Model != r.Model {
			t.Fatal("import lost exact model or selected connection")
		}
	}
	added, skipped, e = s.Store.ImportModels(a.ID, []ModelChoice{{ID: "vendor/deepseek-model"}})
	if e != nil || len(added) != 0 || skipped != 1 {
		t.Fatal("reimport duplicated route")
	}
}

func TestDiscoveryAndImportManagementAuthentication(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"data":[{"id":"listed-model"}]}`) }))
	defer up.Close()
	s, ts, a, _ := fixture(t, up.URL, "openai")
	for _, path := range []string{"discover", "import-models"} {
		payload := fmt.Sprintf(`{"account_id":%q,"models":[{"id":"listed-model"}]}`, a.ID)
		for _, auth := range []bool{false, true} {
			req, _ := http.NewRequest("POST", ts.URL+"/api/"+path, strings.NewReader(payload))
			if auth {
				req.Header.Set("Authorization", "Bearer "+s.Token)
			}
			resp, e := ts.Client().Do(req)
			if e != nil {
				t.Fatal(e)
			}
			body := read(t, resp)
			expected := 401
			if auth {
				expected = 200
			}
			if resp.StatusCode != expected {
				t.Fatal(path, resp.StatusCode, body)
			}
			if strings.Contains(body, "test-secret-do-not-expose") || strings.Contains(body, "encrypted_key") {
				t.Fatal("credentials exposed")
			}
			if auth {
				var out map[string]any
				if json.Unmarshal([]byte(body), &out) != nil {
					t.Fatal("invalid response")
				}
			}
		}
	}
}
