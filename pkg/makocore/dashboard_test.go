package makocore

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestUsageFormatsAndUnknown(t *testing.T) {
	cases := []struct {
		name, protocol, path, ct, body     string
		input, output, read, write, reason int64
		known                              bool
	}{
		{"chat", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":60},"completion_tokens_details":{"reasoning_tokens":8}}}`, 100, 20, 60, -1, 8, true},
		{"deepseek", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_cache_hit_tokens":40,"prompt_cache_miss_tokens":60}}`, 100, 20, 40, -1, -1, true},
		{"responses", "openai", "/v1/responses", "text/event-stream", "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":100,\"output_tokens\":30,\"input_tokens_details\":{\"cached_tokens\":20,\"cache_write_tokens\":10},\"output_tokens_details\":{\"reasoning_tokens\":12}}}}\r\n\r\n", 100, 30, 20, 10, 12, true},
		{"embedding", "openai", "/v1/embeddings", "application/json", `{"usage":{"prompt_tokens":18,"total_tokens":18}}`, 18, 0, 0, 0, -1, true},
		{"anthropic", "anthropic", "/v1/messages", "application/json", `{"usage":{"input_tokens":10,"output_tokens":8,"cache_read_input_tokens":30,"cache_creation_input_tokens":20}}`, 60, 8, 30, 20, -1, true},
		{"unknown-cache", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":10,"completion_tokens":8}}`, 10, 8, -1, -1, -1, true},
		{"bad-subsets", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":10,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":12},"completion_tokens_details":{"reasoning_tokens":9}}}`, 10, 8, -1, -1, -1, true},
		{"absent", "openai", "/v1/chat/completions", "application/json", `{"choices":[]}`, 0, 0, -1, -1, -1, false},
		{"fraction", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":1.2,"completion_tokens":8}}`, 0, 0, -1, -1, -1, false},
		{"negative", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":-1,"completion_tokens":8}}`, 0, 0, -1, -1, -1, false},
		{"partial", "openai", "/v1/chat/completions", "application/json", `{"usage":{"prompt_tokens":10}}`, 0, 0, -1, -1, -1, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o := newUsageObserver(time.Now(), c.protocol, c.path, c.ct)
			for i := 0; i < len(c.body); i++ {
				o.feed([]byte(c.body[i : i+1]))
			}
			o.finish()
			u := o.result()
			if (u != nil) != c.known {
				t.Fatalf("known=%v want %v", u != nil, c.known)
			}
			if u == nil {
				return
			}
			if u.Input != c.input || u.Output != c.output {
				t.Fatalf("counts=%+v", u)
			}
			for _, p := range []struct {
				got  *int64
				want int64
			}{{u.CacheRead, c.read}, {u.CacheWrite, c.write}, {u.Reasoning, c.reason}} {
				if p.want < 0 && p.got != nil || p.want >= 0 && (p.got == nil || *p.got != p.want) {
					t.Fatalf("detail=%v want %d", p.got, p.want)
				}
			}
		})
	}
}
func TestStreamingCumulativeContentAndLimits(t *testing.T) {
	o := newUsageObserver(time.Now().Add(-time.Second), "anthropic", "/v1/messages", "text/event-stream")
	feed := func(s string) { o.feed([]byte("data: " + s + "\n\n")) }
	feed(`{"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":20,"cache_creation_input_tokens":0}}}`)
	feed(`{"type":"ping"}`)
	if o.firstToken != nil || o.result() != nil {
		t.Fatal("start or heartbeat counted as content/completion")
	}
	feed(`{"type":"content_block_delta","delta":{"thinking":"synthetic private thinking"}}`)
	feed(`{"type":"message_delta","delta":{},"usage":{"output_tokens":5}}`)
	feed(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9}}`)
	o.finish()
	if u := o.result(); u == nil || u.Input != 30 || u.Output != 9 || o.firstToken == nil {
		t.Fatalf("cumulative usage %+v", u)
	}
	chat := newUsageObserver(time.Now(), "openai", "/v1/chat/completions", "text/event-stream")
	chat.feed([]byte("data: " + strings.Repeat("x", observationLimit+100) + "\n\n"))
	chat.feed([]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n"))
	if chat.firstToken != nil {
		t.Fatal("role is not effective content")
	}
	chat.feed([]byte("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{}\"}}]}}]}\n\n"))
	chat.feed([]byte("data: {\"choices\":[],\n"))
	chat.feed([]byte("data: \"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3}}\n\n"))
	chat.finish()
	if chat.result() == nil || chat.firstToken == nil {
		t.Fatal("oversize recovery or multiline SSE failed")
	}
	big := newUsageObserver(time.Now(), "openai", "/v1/responses", "application/json")
	big.feed([]byte(strings.Repeat("x", observationLimit+1)))
	big.finish()
	if big.result() != nil || len(big.body) > 0 {
		t.Fatal("large body must remain unknown and discarded")
	}
}
func TestPricingFrozenAndMissing(t *testing.T) {
	dir := t.TempDir()
	p, e := OpenPricing(dir)
	if e != nil {
		t.Fatal(e)
	}
	rate := .5
	rule := PriceRule{AccountID: "a", Model: "m", Currency: "CNY", Input: 2, Output: 8, CacheRead: &rate}
	if e = p.Save(rule); e != nil {
		t.Fatal(e)
	}
	frozen := p.Find("a", "m")
	rule.Input = 100
	if e = p.Save(rule); e != nil {
		t.Fatal(e)
	}
	u := &Usage{Input: 1000000, Output: 100000, CacheRead: int64ptr(200000)}
	c := estimateCost(u, frozen)
	if c == nil || math.Abs(c.Amount-2.5) > 1e-9 {
		t.Fatalf("frozen price %+v", c)
	}
	if estimateCost(&Usage{Input: 1}, frozen) != nil || estimateCost(&Usage{Input: 1, CacheRead: int64ptr(0), CacheWrite: int64ptr(1)}, frozen) != nil {
		t.Fatal("unknown usage/cache price must not be free")
	}
	if estimateCost(u, p.Find("other", "m")) != nil {
		t.Fatal("cross account pricing")
	}
	rule.Input = -1
	if p.Save(rule) == nil {
		t.Fatal("negative price")
	}
	rule.Input = math.NaN()
	if p.Save(rule) == nil {
		t.Fatal("NaN price")
	}
	p2, e := OpenPricing(dir)
	if e != nil || p2.Find("a", "m").Input != 100 {
		t.Fatal("pricing persistence", e)
	}
	info, _ := os.Stat(filepath.Join(dir, "pricing.json"))
	if info.Mode().Perm() != 0600 {
		t.Fatal("pricing permissions")
	}
	zero := PriceRule{Currency: "USD"}
	if c := estimateCost(&Usage{CacheRead: int64ptr(0)}, &zero); c == nil || c.Amount != 0 {
		t.Fatal("known free request must be zero")
	}
}
func TestDashboardRetentionRecoveryAndFilters(t *testing.T) {
	dir := t.TempDir()
	a, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	now := time.Now()
	for i := 0; i < 1210; i++ {
		a.Add(Event{ID: fmt.Sprint(i), At: now, AccountID: "a", Alias: "one", Model: "m", Provider: "Mock", Project: "One", Outcome: "success", DurationMS: 1000, FirstByteMS: 50, FirstTokenMS: int64ptr(200), Stream: true, Usage: &Usage{Input: 100, Output: 20, CacheRead: int64ptr(60)}, Cost: &Cost{Currency: "CNY", Amount: .01}})
	}
	// Last checkpoint is at 1,200; replay ten uncheckpointed entries on restart.
	a2, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	d := a2.Dashboard(7, "", "")
	if d.Totals.Requests != 1210 || d.Totals.Input != 121000 || d.Totals.Speed == nil || *d.Totals.Speed != 25 || *d.Totals.CacheRate != .6 {
		t.Fatalf("recovered totals %+v", d.Totals)
	}
	events, _ := a2.Snapshot()
	if len(events) != 1000 {
		t.Fatal("detail cap")
	}
	a3, e := OpenActivity(dir)
	if e != nil || a3.Dashboard(7, "", "").Totals.Requests != 1210 {
		t.Fatal("double count after checkpoint", e)
	}
	a3.Add(Event{ID: "unknown", At: now, AccountID: "b", Alias: "two", Model: "m", Outcome: "error", FirstByteMS: -1})
	a3.Add(Event{ID: "usd", At: now, AccountID: "b", Alias: "two", Model: "m", Outcome: "success", Cost: &Cost{Currency: "USD", Amount: 1}})
	a3.Add(Event{ID: "old", At: now.AddDate(0, 0, -95), Outcome: "success"})
	if e = a3.Flush(); e != nil {
		t.Fatal(e)
	}
	d = a3.Dashboard(30, "b", "two")
	if d.Totals.Requests != 2 || d.Totals.UsageRequests != 0 || d.Totals.CacheRate != nil || d.Totals.Costs["USD"] != 1 {
		t.Fatalf("filter/unknown %+v", d.Totals)
	}
	if len(d.Daily) != 30 || len(d.Rankings) != 1 {
		t.Fatal("daily/ranks")
	}
	if a3.Dashboard(1, "missing", "").Totals.Requests != 0 {
		t.Fatal("account isolation")
	}
	all := a3.Dashboard(7, "", "")
	if math.Abs(all.Totals.Costs["CNY"]-12.1) > 1e-8 || all.Totals.Costs["USD"] != 1 {
		t.Fatal("currency aggregation")
	}
	for _, row := range a3.stats.Groups {
		if row.Day < now.In(statisticsZone()).AddDate(0, 0, -89).Format("2006-01-02") {
			t.Fatal("old rollup retained")
		}
	}
}
func TestDashboardLegacyImportAndConcurrentRequests(t *testing.T) {
	dir := t.TempDir()
	legacy := Event{ID: "legacy", At: time.Now(), Alias: "m", Outcome: "success"}
	b, _ := json.Marshal(legacy)
	os.WriteFile(filepath.Join(dir, "activity.jsonl"), append(b, '\n'), 0600)
	a, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	d := a.Dashboard(7, "", "")
	if d.ImportedHistory != 1 || d.Totals.Requests != 1 || d.Totals.UsageRequests != 0 || d.Totals.Speed != nil {
		t.Fatal("fabricated legacy usage")
	}
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			a.Add(Event{At: time.Now(), Alias: "m", Outcome: "cancelled"})
			_ = a.Dashboard(7, "", "")
		}()
	}
	wg.Wait()
	a.Flush()
	again, e := OpenActivity(dir)
	if e != nil || again.Dashboard(7, "", "").Totals.Requests != 51 {
		t.Fatal("concurrent persistence", e)
	}
}
func TestDashboardProxyTransparencyAndAdminIsolation(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"synthetic private output\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":40}}}\n\ndata: [DONE]\n\n"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, body)
	}))
	defer up.Close()
	s, ts, a, route := fixture(t, up.URL, "openai")
	rate := .2
	s.Pricing.Save(PriceRule{AccountID: a.ID, Model: route.Model, Currency: "CNY", Input: 2, Output: 8, CacheRead: &rate})
	res := post(t, ts, "/v1/chat/completions", `{"model":"`+route.Alias+`","stream":true,"messages":[{"role":"user","content":"synthetic private prompt"}]}`)
	if got := read(t, res); got != body {
		t.Fatal("SSE bytes changed")
	}
	for i := 0; i < 100; i++ {
		if d := s.Activity.Dashboard(7, "", ""); d.Totals.Requests == 1 {
			break
		}
		time.Sleep(time.Millisecond)
	}
	d := s.Activity.Dashboard(7, "", "")
	if d.Totals.Input != 100 || d.Totals.Output != 20 || d.Totals.PricedRequests != 1 {
		t.Fatalf("not captured %+v", d.Totals)
	}
	for _, path := range []string{"/api/dashboard?days=7", "/api/prices"} {
		req, _ := http.NewRequest("GET", ts.URL+path, nil)
		res, e := http.DefaultClient.Do(req)
		if e != nil {
			t.Fatal(e)
		}
		res.Body.Close()
		if res.StatusCode != 401 {
			t.Fatal("missing admin auth")
		}
	}
	req, _ := http.NewRequest("GET", ts.URL+"/api/dashboard?days=7", nil)
	req.Header.Set("Authorization", "Bearer "+s.Token)
	res, e := http.DefaultClient.Do(req)
	if e != nil {
		t.Fatal(e)
	}
	wire := read(t, res)
	if res.StatusCode != 200 || strings.Contains(wire, "synthetic private") || strings.Contains(wire, "test-secret") {
		t.Fatal("dashboard privacy")
	}
	for _, payload := range []string{`{"alias":"` + route.Alias + `","currency":"CNY","input":0}`, `{"alias":"` + route.Alias + `","currency":"CNY","input":-1,"output":1}`} {
		req, _ = http.NewRequest("POST", ts.URL+"/api/prices", strings.NewReader(payload))
		req.Header.Set("Authorization", "Bearer "+s.Token)
		res, e = http.DefaultClient.Do(req)
		if e != nil {
			t.Fatal(e)
		}
		res.Body.Close()
		if res.StatusCode != 400 {
			t.Fatal("invalid price accepted")
		}
	}
	s.Activity.Flush()
	for _, name := range []string{"activity.jsonl", "statistics.json", "pricing.json"} {
		b, e := os.ReadFile(filepath.Join(s.Store.dir, name))
		if e != nil {
			t.Fatal(e)
		}
		if strings.Contains(string(b), "synthetic private") || strings.Contains(string(b), "test-secret") {
			t.Fatal("persisted private payload")
		}
	}
}

func TestReplayLongJournalDedupAndCorruptWarning(t *testing.T) {
	dir := t.TempDir()
	a, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	f, e := os.OpenFile(a.path, os.O_APPEND|os.O_WRONLY, 0600)
	if e != nil {
		t.Fatal(e)
	}
	for i := 1; i <= 1300; i++ {
		ev := Event{ID: fmt.Sprint(i), Sequence: uint64(i), At: time.Now(), Alias: "m", Outcome: "success"}
		b, _ := json.Marshal(ev)
		f.Write(append(b, '\n'))
		if i == 1300 {
			f.Write(append(b, '\n'))
		}
	}
	f.Close()
	recovered, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	if recovered.Dashboard(7, "", "").Totals.Requests != 1300 {
		t.Fatal("journal truncated or duplicate replay")
	}
	os.WriteFile(recovered.statsPath, []byte("{broken"), 0600)
	degraded, e := OpenActivity(dir)
	if e != nil {
		t.Fatal(e)
	}
	if degraded.Dashboard(7, "", "").Warning == "" {
		t.Fatal("corrupt snapshot silently accepted")
	}
	next, e := OpenActivity(dir)
	if e != nil || next.Dashboard(7, "", "").Warning == "" {
		t.Fatal("data loss warning vanished on restart", e)
	}
	backups, _ := filepath.Glob(a.statsPath + ".corrupt-*")
	if len(backups) != 1 {
		t.Fatal("original corrupt snapshot not preserved")
	}
}
