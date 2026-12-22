package dock

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"modeldock/ui"
)

func TestProviderCatalogUsableAndConsistent(t *testing.T) {
	ids := make(map[string]bool)
	aliases := make(map[string]string)
	for _, p := range ui.ProviderPresets {
		if p.ID == "" || ids[p.ID] || p.Label == "" || p.Group == "" || p.Hint == "" {
			t.Fatalf("incomplete or duplicate provider preset: %q", p.ID)
		}
		ids[p.ID] = true
		if p.ID == "custom" {
			continue
		}
		if err := ValidateURL(p.URL); err != nil {
			t.Fatalf("preset %s cannot be saved: %v", p.ID, err)
		}
		u, _ := url.Parse(p.URL)
		if u.Scheme != "https" && u.Hostname() != "127.0.0.1" {
			t.Fatalf("preset %s uses insecure remote address", p.ID)
		}
		if p.Protocol != "openai" && p.Protocol != "anthropic" {
			t.Fatalf("preset %s uses unsupported protocol", p.ID)
		}
		if p.Name == "" || p.Alias == "" || !slugRE.MatchString(p.Alias) || !strings.HasPrefix(p.Docs, "https://") {
			t.Fatalf("preset %s lacks valid identity or source", p.ID)
		}
		if _, err := time.Parse("2006-01-02", p.CheckedAt); err != nil {
			t.Fatalf("preset %s has no dated source check", p.ID)
		}
		if alias, ok := aliases[p.Name]; ok && alias != p.Alias {
			t.Fatalf("same provider %s has conflicting alias prefixes", p.Name)
		}
		aliases[p.Name] = p.Alias
		generated := modelAlias(Account{Provider: p.Name, Slug: "project-1"}, "test-model")
		if generated != p.Alias+"/project-1/test-model" || !aliasRE.MatchString(generated) {
			t.Fatalf("model import diverged from preset %s: %s", p.ID, generated)
		}
	}
	for name, alias := range map[string]string{"百炼": "bailian", "DeepSeek": "deepseek", "OpenAI": "openai", "Anthropic": "anthropic", "硅基流动": "siliconflow"} {
		if ui.ProviderAlias(name) != alias {
			t.Fatalf("existing provider prefix changed: %s", name)
		}
	}
}

func TestDedicatedBaseURLEditRestartDiscoveryAndProxy(t *testing.T) {
	for _, protocol := range []string{"openai", "anthropic"} {
		t.Run(protocol, func(t *testing.T) {
			calls := []string{}
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls = append(calls, r.URL.Path)
				if protocol == "openai" && r.Header.Get("Authorization") != "Bearer test-secret-do-not-expose" || protocol == "anthropic" && r.Header.Get("X-Api-Key") != "test-secret-do-not-expose" {
					t.Error("editing the URL lost the stored key")
				}
				if r.Method == "GET" {
					io.WriteString(w, `{"data":[{"id":"space-model"}]}`)
				} else {
					io.WriteString(w, `{"ok":true}`)
				}
			}))
			defer upstream.Close()
			s, ts, account, route := fixture(t, upstream.URL, protocol)
			account.PresetID = "zai"
			if protocol == "anthropic" {
				account.PresetID = "anthropic"
			}
			account.BaseURL = upstream.URL + "/accelerator/team-42/v1/"
			payload, _ := json.Marshal(account)
			req, _ := http.NewRequest("POST", ts.URL+"/api/accounts", strings.NewReader(string(payload)))
			req.Header.Set("Authorization", "Bearer "+s.Token)
			resp, err := ts.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			body := read(t, resp)
			if resp.StatusCode != http.StatusOK {
				t.Fatal("dedicated URL edit rejected", body)
			}
			reopened, err := OpenStore(s.Store.dir, testSecrets())
			if err != nil {
				t.Fatal(err)
			}
			s.Store = reopened
			saved := reopened.Snapshot().Accounts[0]
			if saved.BaseURL != strings.TrimRight(account.BaseURL, "/") || saved.PresetID != account.PresetID || !saved.HasKey {
				t.Fatal("restart replaced dedicated URL or template")
			}
			if reopened.Snapshot().Routes[0].Alias != route.Alias {
				t.Fatal("URL edit changed existing model alias")
			}
			if list, err := s.DiscoverModels(context.Background(), account.ID); err != nil || len(list.Data) != 1 {
				t.Fatal("dedicated space model listing failed", err)
			}
			suffix := "/chat/completions"
			if protocol == "anthropic" {
				suffix = "/messages"
			}
			resp = post(t, ts, "/v1"+suffix, fmt.Sprintf(`{"model":%q,"max_tokens":1,"messages":[]}`, route.Alias))
			if resp.StatusCode != http.StatusOK || read(t, resp) != `{"ok":true}` {
				t.Fatal("dedicated space proxy failed")
			}
			if len(calls) != 2 || calls[0] != "/accelerator/team-42/v1/models" || calls[1] != "/accelerator/team-42/v1"+suffix {
				t.Fatalf("dedicated base path overwritten: %v", calls)
			}
		})
	}
}

func TestProviderCatalogManagementStateAndExistingRoutes(t *testing.T) {
	s, ts, _, route := fixture(t, "http://127.0.0.1:1", "openai")
	for _, authenticated := range []bool{false, true} {
		req, _ := http.NewRequest("GET", ts.URL+"/api/state", nil)
		if authenticated {
			req.Header.Set("Authorization", "Bearer "+s.Token)
		}
		resp, err := ts.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		body := read(t, resp)
		if !authenticated {
			if resp.StatusCode != http.StatusUnauthorized {
				t.Fatal("state exposed without management session")
			}
			continue
		}
		var state struct {
			Providers []ui.ProviderPreset `json:"providers"`
			Config    struct {
				Routes []Route `json:"routes"`
			} `json:"config"`
		}
		if resp.StatusCode != http.StatusOK || json.Unmarshal([]byte(body), &state) != nil || len(state.Providers) != len(ui.ProviderPresets) {
			t.Fatal("UI did not receive the shared preset catalog")
		}
		if len(state.Config.Routes) != 1 || state.Config.Routes[0].Alias != route.Alias || strings.Contains(body, "test-secret-do-not-expose") {
			t.Fatal("catalog state changed existing route or exposed key")
		}
	}
}
