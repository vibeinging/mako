package makocore

import (
	"bufio"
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
	"time"
)

type mockNativeEngine struct {
	mu           sync.Mutex
	server       *httptest.Server
	loadedModel  string
	loadedArch   string
	mtpEnabled   bool
	lastAuth     []string
	lastHeaders  []http.Header
	lastPayloads []map[string]any
	chatHandler  func(w http.ResponseWriter, r *http.Request)
}

func newMockNativeEngine(t *testing.T) *mockNativeEngine {
	t.Helper()
	m := &mockNativeEngine{
		loadedModel: "qwen3.5-35b-a3b",
		loadedArch:  "qwen4exp",
		mtpEnabled:  true,
	}
	m.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case (r.URL.Path == "/health" || r.URL.Path == "/v1/engine/status") && r.Method == "GET":
			m.mu.Lock()
			loaded := m.loadedModel
			arch := m.loadedArch
			mtp := m.mtpEnabled
			m.mu.Unlock()
			jsonOut(w, 200, NativeEngineStatus{
				OK:             true,
				Engine:         "mako-native-metal",
				LoadedModel:    loaded,
				Arch:           arch,
				Busy:           false,
				MTPEnabled:     mtp,
				MemoryPressure: "normal",
				GPUBytes:       24 * (1 << 30),
				CPUMmapBytes:   33 * (1 << 30),
				StateKVBytes:   512 * (1 << 20),
				LastStats: NativeStats{
					PromptTokens:       140,
					CachedPrefixTokens: 120,
					GeneratedTokens:    64,
					PrefillMS:          32.5,
					DecodeMS:           1120.0,
					TTFTMS:             45.0,
					PrefillTPS:         4300.0,
					DecodeTPS:          56.8,
					MTPAcceptRate:      0.83,
				},
			})
		case r.URL.Path == "/v1/models" && r.Method == "GET":
			supported := []NativeModelInfo{
				{
					ID:        "qwen3.5-35b-a3b",
					Object:    "model",
					OwnedBy:   "mako-native",
					Name:      "Qwen 3.5 35B-A3B",
					Arch:      "qwen4exp",
					SizeLabel: "35B-A3B",
					SizeBytes: 36077725280,
					Source:    "ollama",
					Supported: true,
				},
			}
			allLocal := append(append([]NativeModelInfo{}, supported...), NativeModelInfo{
				ID:        "bge-m3",
				Object:    "model",
				OwnedBy:   "mako-native",
				Name:      "BGE-M3 Embedding",
				Arch:      "bert",
				SizeLabel: "568M",
				SizeBytes: 1200000000,
				Source:    "ollama",
				Supported: false,
			})
			jsonOut(w, 200, map[string]any{
				"object":    "list",
				"data":      supported,
				"all_local": allLocal,
			})
		case r.URL.Path == "/v1/engine/load" && r.Method == "POST":
			var in struct {
				Model     string `json:"model"`
				MaxSeqLen int    `json:"max_seq_len"`
				EnableMTP bool   `json:"enable_mtp"`
			}
			_ = json.NewDecoder(r.Body).Decode(&in)
			m.mu.Lock()
			m.loadedModel = in.Model
			m.loadedArch = "qwen4exp"
			m.mtpEnabled = in.EnableMTP
			m.mu.Unlock()
			jsonOut(w, 200, NativeEngineStatus{
				OK:             true,
				Engine:         "mako-native-metal",
				LoadedModel:    in.Model,
				Arch:           "qwen4exp",
				MTPEnabled:     in.EnableMTP,
				MemoryPressure: "normal",
			})
		case r.URL.Path == "/v1/engine/unload" && r.Method == "POST":
			m.mu.Lock()
			m.loadedModel = ""
			m.loadedArch = ""
			m.mu.Unlock()
			jsonOut(w, 200, NativeEngineStatus{
				OK:             true,
				Engine:         "mako-native-metal",
				LoadedModel:    "",
				MemoryPressure: "normal",
			})
		case r.URL.Path == "/v1/chat/completions" && r.Method == "POST":
			raw, _ := io.ReadAll(r.Body)
			var payload map[string]any
			_ = json.Unmarshal(raw, &payload)
			m.mu.Lock()
			m.lastAuth = append(m.lastAuth, r.Header.Get("Authorization"))
			m.lastHeaders = append(m.lastHeaders, r.Header.Clone())
			m.lastPayloads = append(m.lastPayloads, payload)
			custom := m.chatHandler
			m.mu.Unlock()
			r.Body = io.NopCloser(strings.NewReader(string(raw)))
			if custom != nil {
				custom(w, r)
				return
			}
			stream, _ := payload["stream"].(bool)
			if !stream {
				jsonOut(w, 200, map[string]any{
					"id":      "chatcmpl-native-1",
					"object":  "chat.completion",
					"created": 1700000000,
					"model":   payload["model"],
					"choices": []map[string]any{{
						"index": 0,
						"message": map[string]any{
							"role":              "assistant",
							"reasoning_content": "先检查参数",
							"content":           "你好，来自原生 Metal 引擎。",
						},
						"finish_reason": "stop",
					}},
					"usage": map[string]any{
						"prompt_tokens":     140,
						"completion_tokens": 18,
						"prompt_tokens_details": map[string]any{
							"cached_tokens": 120,
						},
					},
					"x_mako_native": map[string]any{
						"decode_tps":           56.8,
						"prefill_tps":          4300.0,
						"ttft_ms":              45.0,
						"mtp_accept_rate":      0.83,
						"cached_prefix_tokens": 120,
					},
				})
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			flusher := w.(http.Flusher)
			chunks := []string{
				`{"id":"cmpl-1","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"思考步骤1"}}]}`,
				`{"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"答案内容"}}]}`,
				`{"id":"cmpl-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":140,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":120}},"x_mako_native":{"decode_tps":56.8,"prefill_tps":4300,"ttft_ms":45,"mtp_accept_rate":0.83,"cached_prefix_tokens":120}}`,
			}
			for _, c := range chunks {
				fmt.Fprintf(w, "data: %s\n\n", c)
				flusher.Flush()
			}
			io.WriteString(w, "data: [DONE]\n\n")
			flusher.Flush()
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(m.server.Close)
	return m
}

func nativeFixture(t *testing.T, nativeBaseURL string) (*Server, *httptest.Server, *ChatStore) {
	t.Helper()
	dir := t.TempDir()
	store, err := OpenStore(dir, testSecrets())
	if err != nil {
		t.Fatal(err)
	}
	activity, err := OpenActivity(dir)
	if err != nil {
		t.Fatal(err)
	}
	chats, err := OpenChatStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { chats.Close() })
	s := NewServer(store, activity, "")
	s.Chats = chats
	s.Native.SetBaseURL(nativeBaseURL)
	s.Native.SetExternal(true)
	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	t.Cleanup(ts.Close)
	return s, ts, chats
}

func bootstrapNative(t *testing.T, s *Server, ts *httptest.Server) string {
	t.Helper()
	resp := apiRequest(t, ts, "POST", "/api/native/bootstrap", s.Token, `{}`)
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("bootstrap failed (%d): %s", resp.StatusCode, string(b))
	}
	var out struct {
		Account Account `json:"account"`
		Added   []Route `json:"added"`
		Routes  []Route `json:"routes"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Routes) == 0 {
		t.Fatalf("expected imported routes, got %+v", out)
	}
	return out.Routes[0].Alias
}

// 1. Streaming: OpenAI SSE + /api/chat reasoning preservation + Anthropic /v1/messages SSE & JSON + count_tokens.
func TestNativeStreamingChatReasoningAndAnthropicBridge(t *testing.T) {
	mock := newMockNativeEngine(t)
	s, ts, _ := nativeFixture(t, mock.server.URL)
	alias := bootstrapNative(t, s, ts)

	// 1a. OpenAI streaming via /v1/chat/completions passes through reasoning_content & x_mako_native
	resp := post(t, ts, "/v1/chat/completions", fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, alias))
	body := read(t, resp)
	if resp.StatusCode != 200 || !strings.Contains(body, "reasoning_content") || !strings.Contains(body, "x_mako_native") {
		t.Fatalf("openai streaming failed (%d): %s", resp.StatusCode, body)
	}

	// 1b. /api/chat multi-turn preserves assistant reasoning_content on follow-up turn
	createResp := apiRequest(t, ts, "POST", "/api/chats", s.Token, fmt.Sprintf(`{"alias":%q}`, alias))
	var conv Conversation
	json.NewDecoder(createResp.Body).Decode(&conv)
	createResp.Body.Close()

	chatPayload := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"prior-thought"},{"role":"user","content":"q2"}]}`, conv.ID, alias)
	chatResp := apiRequest(t, ts, "POST", "/api/chat", s.Token, chatPayload)
	chatBody := read(t, chatResp)
	if chatResp.StatusCode != 200 || !strings.Contains(chatBody, "x_mako_native") {
		t.Fatalf("/api/chat stream failed (%d): %s", chatResp.StatusCode, chatBody)
	}
	mock.mu.Lock()
	lastChatReq := mock.lastPayloads[len(mock.lastPayloads)-1]
	mock.mu.Unlock()
	msgs, _ := lastChatReq["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(msgs))
	}
	asstMsg, _ := msgs[1].(map[string]any)
	if asstMsg["reasoning_content"] != "prior-thought" {
		t.Fatalf("reasoning_content not preserved on multi-turn chat: %+v", asstMsg)
	}

	// 1c. Anthropic /v1/messages/count_tokens
	cntResp := post(t, ts, "/v1/messages/count_tokens", fmt.Sprintf(`{"model":%q,"system":"You are helpful.","messages":[{"role":"user","content":"你好世界"}]}`, alias))
	var cntOut struct {
		InputTokens int64 `json:"input_tokens"`
	}
	if err := json.NewDecoder(cntResp.Body).Decode(&cntOut); err != nil {
		t.Fatal(err)
	}
	cntResp.Body.Close()
	if cntResp.StatusCode != 200 || cntOut.InputTokens < 1 {
		t.Fatalf("count_tokens unexpected: status=%d tokens=%d", cntResp.StatusCode, cntOut.InputTokens)
	}

	// 1d. Anthropic bridged streaming (/v1/messages stream:true) with thinking_delta + text_delta + usage
	anthStreamReq := fmt.Sprintf(`{
		"model": %q,
		"system": [{"type":"text","text":"Be concise"}],
		"max_tokens": 256,
		"stream": true,
		"stop_sequences": ["END"],
		"tools": [{"name":"read_file","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}],
		"messages": [
			{"role":"user","content":"hello"},
			{"role":"assistant","content":[{"type":"thinking","thinking":"t0"},{"type":"tool_use","id":"toolu_1","name":"read_file","input":{"path":"a.go"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"package main"},{"type":"text","text":"summarize"}]}
		]
	}`, alias)
	anthResp := post(t, ts, "/v1/messages", anthStreamReq)
	anthBody := read(t, anthResp)
	if anthResp.StatusCode != 200 {
		t.Fatalf("anthropic stream bridge failed (%d): %s", anthResp.StatusCode, anthBody)
	}
	for _, want := range []string{
		"event: message_start",
		"event: content_block_start",
		`"type":"thinking_delta"`,
		`"thinking":"思考步骤1"`,
		`"type":"text_delta"`,
		`"text":"答案内容"`,
		"event: content_block_stop",
		"event: message_delta",
		`"stop_reason":"end_turn"`,
		`"cache_read_input_tokens":120`,
		`"output_tokens":20`,
		"event: message_stop",
	} {
		if !strings.Contains(anthBody, want) {
			t.Fatalf("anthropic SSE missing %q in:\n%s", want, anthBody)
		}
	}

	// Verify translated upstream payload had system, tool_calls, tool role, stop, and tools
	mock.mu.Lock()
	translated := mock.lastPayloads[len(mock.lastPayloads)-1]
	mock.mu.Unlock()
	if translated["model"] != "qwen3.5-35b-a3b" {
		t.Fatalf("upstream model mismatch: %v", translated["model"])
	}
	if _, ok := translated["tools"].([]any); !ok {
		t.Fatalf("tools not translated: %+v", translated)
	}

	// 1e. Anthropic bridged non-streaming (/v1/messages stream:false) with thinking disabled -> enable_thinking:false
	anthSyncReq := fmt.Sprintf(`{"model":%q,"max_tokens":64,"stream":false,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}`, alias)
	syncResp := post(t, ts, "/v1/messages", anthSyncReq)
	syncBody := read(t, syncResp)
	if syncResp.StatusCode != 200 {
		t.Fatalf("anthropic sync bridge failed (%d): %s", syncResp.StatusCode, syncBody)
	}
	var syncOut struct {
		Type       string `json:"type"`
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type     string `json:"type"`
			Text     string `json:"text"`
			Thinking string `json:"thinking"`
		} `json:"content"`
		Usage struct {
			InputTokens          int64 `json:"input_tokens"`
			OutputTokens         int64 `json:"output_tokens"`
			CacheReadInputTokens int64 `json:"cache_read_input_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal([]byte(syncBody), &syncOut); err != nil {
		t.Fatal(err)
	}
	if syncOut.Type != "message" || syncOut.StopReason != "end_turn" || len(syncOut.Content) != 2 || syncOut.Content[0].Type != "thinking" || syncOut.Content[1].Type != "text" {
		t.Fatalf("unexpected anthropic sync output: %+v", syncOut)
	}
	if syncOut.Usage.InputTokens != 20 || syncOut.Usage.CacheReadInputTokens != 120 || syncOut.Usage.OutputTokens != 18 {
		t.Fatalf("unexpected anthropic usage: %+v", syncOut.Usage)
	}
	mock.mu.Lock()
	lastSync := mock.lastPayloads[len(mock.lastPayloads)-1]
	mock.mu.Unlock()
	if lastSync["enable_thinking"] != false {
		t.Fatalf("expected enable_thinking=false, got %v", lastSync["enable_thinking"])
	}
}

// 2. Cancellation: aborting client mid-stream aborts upstream and logs outcome == "cancelled".
func TestNativeBridgeCancellationPropagatesAndLogsCancelled(t *testing.T) {
	mock := newMockNativeEngine(t)
	upstreamCancelled := make(chan struct{})
	mock.mu.Lock()
	mock.chatHandler = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"chunk-1\"}}]}\n\n")
		flusher.Flush()
		<-r.Context().Done()
		close(upstreamCancelled)
	}
	mock.mu.Unlock()

	s, ts, _ := nativeFixture(t, mock.server.URL)
	alias := bootstrapNative(t, s, ts)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/messages", strings.NewReader(fmt.Sprintf(`{"model":%q,"max_tokens":64,"stream":true,"messages":[{"role":"user","content":"wait"}]}`, alias)))
	req.Header.Set("Content-Type", "application/json")
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(resp.Body)
	gotDelta := false
	for sc.Scan() {
		if strings.Contains(sc.Text(), "chunk-1") {
			gotDelta = true
			break
		}
	}
	if !gotDelta {
		t.Fatal("did not receive first streamed chunk before cancel")
	}
	cancel()
	resp.Body.Close()

	select {
	case <-upstreamCancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream was not cancelled after client disconnect")
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		events, _ := s.Activity.Snapshot()
		if len(events) > 0 {
			if events[0].Outcome != "cancelled" {
				t.Fatalf("expected outcome=cancelled, got %+v", events[0])
			}
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("cancelled event not recorded in Activity")
}

// 3. Error handling: upstream 400/500, malformed JSON 400, unknown model 400, unreachable native daemon 502.
func TestNativeErrorHandlingAndUnreachableDaemon(t *testing.T) {
	mock := newMockNativeEngine(t)
	s, ts, chats := nativeFixture(t, mock.server.URL)
	alias := bootstrapNative(t, s, ts)

	// Malformed JSON -> 400
	resp := post(t, ts, "/v1/messages", `{not json`)
	if resp.StatusCode != 400 {
		t.Fatalf("malformed json got %d", resp.StatusCode)
	}
	resp.Body.Close()

	// Unknown model -> 400
	resp = post(t, ts, "/v1/messages", `{"model":"native/local/does-not-exist","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 400 {
		t.Fatalf("unknown model got %d", resp.StatusCode)
	}
	resp.Body.Close()

	// Upstream 400 and 500
	for _, code := range []int{400, 500} {
		statusCode := code
		mock.mu.Lock()
		mock.chatHandler = func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(statusCode)
			fmt.Fprintf(w, `{"error":{"message":"upstream-%d"}}`, statusCode)
		}
		mock.mu.Unlock()
		resp = post(t, ts, "/v1/messages", fmt.Sprintf(`{"model":%q,"max_tokens":16,"stream":false,"messages":[{"role":"user","content":"err"}]}`, alias))
		b := read(t, resp)
		if resp.StatusCode != statusCode || !strings.Contains(b, fmt.Sprintf("upstream-%d", statusCode)) {
			t.Fatalf("expected %d error passthrough, got %d: %s", statusCode, resp.StatusCode, b)
		}
	}
	events, _ := s.Activity.Snapshot()
	if len(events) < 2 || events[0].Outcome != "error" || events[0].Status != 500 {
		t.Fatalf("expected error event logged, got %+v", events)
	}

	// Unreachable native daemon -> 502 on /v1/chat/completions, /v1/messages, /api/chat, /api/native/bootstrap, /api/native/load
	s.Native.SetBaseURL("http://127.0.0.1:1")
	acct := s.Store.Snapshot().Accounts[0]
	acct.BaseURL = "http://127.0.0.1:1/v1"
	if _, err := s.Store.SaveAccount(acct, ""); err != nil {
		t.Fatal(err)
	}

	for _, ep := range []string{"/v1/chat/completions", "/v1/messages"} {
		resp = post(t, ts, ep, fmt.Sprintf(`{"model":%q,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, alias))
		if resp.StatusCode != 502 {
			t.Fatalf("dead daemon %s expected 502, got %d (%s)", ep, resp.StatusCode, read(t, resp))
		}
		resp.Body.Close()
	}

	conv, err := chats.CreateChat(alias)
	if err != nil {
		t.Fatal(err)
	}
	chatResp := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias))
	if chatResp.StatusCode != 502 {
		t.Fatalf("dead daemon /api/chat expected 502, got %d", chatResp.StatusCode)
	}
	chatResp.Body.Close()

	for _, tc := range []struct {
		path string
		body string
	}{
		{"/api/native/bootstrap", `{}`},
		{"/api/native/load", `{"model":"qwen3.5-35b-a3b"}`},
	} {
		r := apiRequest(t, ts, "POST", tc.path, s.Token, tc.body)
		if r.StatusCode != 502 {
			t.Fatalf("dead daemon %s expected 502, got %d", tc.path, r.StatusCode)
		}
		r.Body.Close()
	}
}

// 4. Duplicate requests: concurrent bridged streaming + /api/chat retry/regenerate without duplicating SQLite rows.
func TestNativeConcurrentStreamingAndChatRetryNoDuplicates(t *testing.T) {
	mock := newMockNativeEngine(t)
	s, ts, chats := nativeFixture(t, mock.server.URL)
	alias := bootstrapNative(t, s, ts)

	// 4a. 12 concurrent bridged /v1/messages streaming requests
	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			payload := fmt.Sprintf(`{"model":%q,"max_tokens":32,"stream":true,"messages":[{"role":"user","content":"req-%d"}]}`, alias, n)
			resp, err := http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(payload))
			if err != nil {
				t.Error(err)
				return
			}
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode != 200 || !strings.Contains(string(b), "event: message_stop") {
				t.Errorf("concurrent req %d failed (%d): %s", n, resp.StatusCode, string(b))
			}
		}(i)
	}
	wg.Wait()

	// 4b. /api/chat send -> retry -> regenerate leaves exact 2 SQLite rows (1 user, 1 assistant)
	conv, err := chats.CreateChat(alias)
	if err != nil {
		t.Fatal(err)
	}
	// First turn fails so user message stays stored; retry succeeds; regenerate replaces assistant turn
	mock.mu.Lock()
	mock.chatHandler = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"message":"transient"}}`)
	}
	mock.mu.Unlock()
	r1 := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hello"}]}`, conv.ID, alias))
	io.Copy(io.Discard, r1.Body)
	r1.Body.Close()
	if r1.StatusCode != 500 {
		t.Fatalf("expected initial 500, got %d", r1.StatusCode)
	}

	mock.mu.Lock()
	mock.chatHandler = nil
	mock.mu.Unlock()
	r2 := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"retry":true,"messages":[{"role":"user","content":"hello"}]}`, conv.ID, alias))
	io.Copy(io.Discard, r2.Body)
	r2.Body.Close()
	if r2.StatusCode != 200 {
		t.Fatalf("retry expected 200, got %d", r2.StatusCode)
	}

	r3 := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"regenerate":true,"messages":[{"role":"user","content":"hello"}]}`, conv.ID, alias))
	io.Copy(io.Discard, r3.Body)
	r3.Body.Close()
	if r3.StatusCode != 200 {
		t.Fatalf("regenerate expected 200, got %d", r3.StatusCode)
	}

	stored, err := chats.ChatMessages(conv.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(stored) != 2 || stored[0].Role != "user" || stored[1].Role != "assistant" || stored[1].Reasoning != "思考步骤1" {
		t.Fatalf("duplicate or malformed sqlite rows after retry/regenerate: %+v", stored)
	}
}

// 5. Auth isolation: /api/native/* requires Bearer token & same-origin; /v1/messages rejects Origin/Sec-Fetch-Site;
// native "local" key and cloud keys never cross.
func TestNativeAuthAndCredentialIsolation(t *testing.T) {
	mock := newMockNativeEngine(t)
	var cloudMu sync.Mutex
	cloudSeenAuth := []string{}
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cloudMu.Lock()
		cloudSeenAuth = append(cloudSeenAuth, r.Header.Get("Authorization"))
		cloudMu.Unlock()
		if r.Header.Get("X-Api-Key") != "" || r.Header.Get("Cookie") != "" {
			t.Errorf("leaked sensitive inbound header to cloud: %v", r.Header)
		}
		jsonOut(w, 200, map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "cloud-ok"}, "finish_reason": "stop"}},
		})
	}))
	defer cloud.Close()

	s, ts, _ := nativeFixture(t, mock.server.URL)
	nativeAlias := bootstrapNative(t, s, ts)

	cloudAcct, err := s.Store.SaveAccount(Account{
		Provider: "OpenAI",
		Name:     "CloudProj",
		Slug:     "cloud",
		BaseURL:  cloud.URL + "/v1",
		Protocol: "openai",
		Enabled:  true,
	}, "sk-cloud-secret-key-999")
	if err != nil {
		t.Fatal(err)
	}
	cloudRoute, err := s.Store.SaveRoute(Route{
		AccountID: cloudAcct.ID,
		Alias:     "openai/cloud/gpt-test",
		Model:     "gpt-test",
		Enabled:   true,
	})
	if err != nil {
		t.Fatal(err)
	}

	// /api/native/* auth & Origin checks
	nativeEndpoints := []struct{ method, path, body string }{
		{"GET", "/api/native/status", ""},
		{"POST", "/api/native/bootstrap", `{}`},
		{"POST", "/api/native/load", `{"model":"qwen3.5-35b-a3b"}`},
		{"POST", "/api/native/unload", `{}`},
		{"POST", "/api/native/autopilot", `{"memory_mode":"auto"}`},
		{"POST", "/api/native/prune", `{"model":"local"}`},
		{"GET", "/api/native/prune", ""},
		{"DELETE", "/api/native/prune", ""},
	}
	for _, ep := range nativeEndpoints {
		// No token -> 401
		r := apiRequest(t, ts, ep.method, ep.path, "", ep.body)
		if r.StatusCode != 401 {
			t.Fatalf("%s %s without token got %d", ep.method, ep.path, r.StatusCode)
		}
		r.Body.Close()

		// Foreign Origin -> 403
		req, _ := http.NewRequest(ep.method, ts.URL+ep.path, strings.NewReader(ep.body))
		req.Header.Set("Origin", "https://evil.example")
		req.Header.Set("Authorization", "Bearer "+s.Token)
		r2, err := ts.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		if r2.StatusCode != 403 {
			t.Fatalf("%s %s with foreign Origin got %d", ep.method, ep.path, r2.StatusCode)
		}
		r2.Body.Close()
	}

	// /v1/messages & /v1/messages/count_tokens reject Origin and Sec-Fetch-Site
	for _, path := range []string{"/v1/messages", "/v1/messages/count_tokens"} {
		for _, hdr := range [][2]string{{"Origin", "https://evil.example"}, {"Sec-Fetch-Site", "cross-site"}} {
			req, _ := http.NewRequest("POST", ts.URL+path, strings.NewReader(fmt.Sprintf(`{"model":%q,"max_tokens":8,"messages":[]}`, nativeAlias)))
			req.Header.Set(hdr[0], hdr[1])
			r, err := ts.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			if r.StatusCode != 403 {
				t.Fatalf("%s with %s got %d", path, hdr[0], r.StatusCode)
			}
			r.Body.Close()
		}
	}

	// Cross-account credential isolation across native and cloud routes via /v1/messages
	for _, alias := range []string{nativeAlias, cloudRoute.Alias, nativeAlias} {
		req, _ := http.NewRequest("POST", ts.URL+"/v1/messages", strings.NewReader(fmt.Sprintf(`{"model":%q,"max_tokens":16,"stream":false,"messages":[{"role":"user","content":"hi"}]}`, alias)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Api-Key", "caller-spoofed-key")
		req.Header.Set("Cookie", "session=spoof")
		r, err := ts.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		if r.StatusCode != 200 {
			t.Fatalf("route %s failed: %d %s", alias, r.StatusCode, read(t, r))
		}
		r.Body.Close()
	}

	mock.mu.Lock()
	if len(mock.lastAuth) != 2 || mock.lastAuth[0] != "Bearer local" || mock.lastAuth[1] != "Bearer local" {
		t.Fatalf("native received wrong auth headers: %v", mock.lastAuth)
	}
	for _, hdr := range mock.lastHeaders {
		if hdr.Get("X-Api-Key") != "" || hdr.Get("Cookie") != "" {
			t.Fatalf("native received leaked headers: %v", hdr)
		}
	}
	mock.mu.Unlock()

	cloudMu.Lock()
	if len(cloudSeenAuth) != 1 || cloudSeenAuth[0] != "Bearer sk-cloud-secret-key-999" {
		t.Fatalf("cloud received wrong auth header: %v", cloudSeenAuth)
	}
	cloudMu.Unlock()
}

// 6. Restart persistence & native management endpoints (status, idempotent bootstrap, load, unload).
func TestNativeRestartPersistenceAndControlEndpoints(t *testing.T) {
	mock := newMockNativeEngine(t)
	s, ts, _ := nativeFixture(t, mock.server.URL)

	// Bootstrap twice -> idempotent, only supported model imported (bge-m3 skipped)
	alias := bootstrapNative(t, s, ts)
	resp2 := apiRequest(t, ts, "POST", "/api/native/bootstrap", s.Token, `{}`)
	var secondOut struct {
		Added   []Route `json:"added"`
		Skipped int     `json:"skipped"`
		Routes  []Route `json:"routes"`
	}
	if err := json.NewDecoder(resp2.Body).Decode(&secondOut); err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != 200 || len(secondOut.Added) != 0 || secondOut.Skipped != 1 || len(secondOut.Routes) != 1 {
		t.Fatalf("second bootstrap not idempotent: %+v", secondOut)
	}

	// Status reports running, models, all_local (including unsupported bge-m3), and imported_models
	stResp := apiRequest(t, ts, "GET", "/api/native/status", s.Token, "")
	var stOut struct {
		Available      bool                `json:"available"`
		Running        bool                `json:"running"`
		Status         *NativeEngineStatus `json:"status"`
		Models         []NativeModelInfo   `json:"models"`
		AllLocal       []NativeModelInfo   `json:"all_local"`
		AccountID      string              `json:"account_id"`
		ImportedModels []Route             `json:"imported_models"`
	}
	if err := json.NewDecoder(stResp.Body).Decode(&stOut); err != nil {
		t.Fatal(err)
	}
	stResp.Body.Close()
	if stResp.StatusCode != 200 || !stOut.Available || !stOut.Running || stOut.Status == nil || len(stOut.Models) != 1 || len(stOut.AllLocal) != 2 || len(stOut.ImportedModels) != 1 || stOut.AccountID == "" {
		t.Fatalf("unexpected /api/native/status: %+v", stOut)
	}

	// Lightweight ?models=0 skips /v1/models disk directory scan while returning live engine residency status
	liteResp := apiRequest(t, ts, "GET", "/api/native/status?models=0", s.Token, "")
	var liteOut struct {
		Available bool                `json:"available"`
		Running   bool                `json:"running"`
		Status    *NativeEngineStatus `json:"status"`
		Models    []NativeModelInfo   `json:"models"`
		AllLocal  []NativeModelInfo   `json:"all_local"`
	}
	if err := json.NewDecoder(liteResp.Body).Decode(&liteOut); err != nil {
		t.Fatal(err)
	}
	liteResp.Body.Close()
	if liteResp.StatusCode != 200 || !liteOut.Available || !liteOut.Running || liteOut.Status == nil || liteOut.Status.LoadedModel != "qwen3.5-35b-a3b" || len(liteOut.Models) != 0 || len(liteOut.AllLocal) != 0 {
		t.Fatalf("unexpected /api/native/status?models=0: %+v", liteOut)
	}

	// Load & Unload forward cleanly
	loadResp := apiRequest(t, ts, "POST", "/api/native/load", s.Token, `{"model":"qwen3.5-35b-a3b","max_seq_len":8192,"enable_mtp":true}`)
	if loadResp.StatusCode != 200 || !strings.Contains(read(t, loadResp), "qwen3.5-35b-a3b") {
		t.Fatalf("load failed: %d", loadResp.StatusCode)
	}
	unloadResp := apiRequest(t, ts, "POST", "/api/native/unload", s.Token, `{}`)
	if unloadResp.StatusCode != 200 || !strings.Contains(read(t, unloadResp), `"loaded_model":""`) {
		t.Fatalf("unload failed: %d", unloadResp.StatusCode)
	}

	// Verify config.json persisted encrypted secret (no plaintext secret leakage)
	cfgBytes, err := os.ReadFile(filepath.Join(s.Store.dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(cfgBytes), "native-metal") || !strings.Contains(string(cfgBytes), "encrypted_key") {
		t.Fatalf("config.json missing native account or encrypted_key: %s", string(cfgBytes))
	}

	// Re-open Store & create fresh Server simulating restart
	reopened, err := OpenStore(s.Store.dir, testSecrets())
	if err != nil {
		t.Fatal(err)
	}
	route, acct, key, err := reopened.Resolve(alias)
	if err != nil || key != "local" || acct.PresetID != "native-metal" || route.Model != "qwen3.5-35b-a3b" {
		t.Fatalf("restart lost native route/credential: route=%+v acct=%+v key=%q err=%v", route, acct, key, err)
	}

	act2, err := OpenActivity(s.Store.dir)
	if err != nil {
		t.Fatal(err)
	}
	s2 := NewServer(reopened, act2, "")
	ts2 := httptest.NewServer(s2)
	s2.BaseURL = ts2.URL
	defer ts2.Close()

	catResp, err := http.Get(ts2.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	catBody := read(t, catResp)
	if catResp.StatusCode != 200 || !strings.Contains(catBody, alias) {
		t.Fatalf("restarted /v1/models missing native alias %q: %s", alias, catBody)
	}
}

func TestNativeTransportColdLoadTimeoutAndForwardingInvariants(t *testing.T) {
	mock := newMockNativeEngine(t)
	defer mock.server.Close()

	// Slow non-native upstream to verify remote providers keep base ResponseHeaderTimeout.
	slowRemote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-time.After(120 * time.Millisecond):
			jsonOut(w, 200, map[string]any{"ok": true})
		case <-r.Context().Done():
		}
	}))
	defer slowRemote.Close()

	// Native mock delays headers by 80ms on chat to simulate cold USB model load.
	var modeMu sync.Mutex
	chatMode := "slow_stream"
	streamStarted := make(chan struct{}, 1)
	streamCancelled := make(chan struct{}, 1)
	mock.mu.Lock()
	mock.chatHandler = func(w http.ResponseWriter, r *http.Request) {
		modeMu.Lock()
		mode := chatMode
		modeMu.Unlock()
		switch mode {
		case "slow_stream":
			select {
			case <-time.After(80 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(200)
			fl, _ := w.(http.Flusher)
			fmt.Fprint(w, "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"r\"}}]}\n\n")
			if fl != nil {
				fl.Flush()
			}
			fmt.Fprint(w, "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			if fl != nil {
				fl.Flush()
			}
		case "cancel_stream":
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(200)
			fl, _ := w.(http.Flusher)
			fmt.Fprint(w, "data: {\"id\":\"c2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"part\"}}]}\n\n")
			if fl != nil {
				fl.Flush()
			}
			select {
			case streamStarted <- struct{}{}:
			default:
			}
			<-r.Context().Done()
			select {
			case streamCancelled <- struct{}{}:
			default:
			}
		case "upstream_error":
			jsonOut(w, 400, map[string]any{"error": map[string]string{"message": "bad native request"}})
		}
	}
	mock.mu.Unlock()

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
	s.Native.SetBaseURL(mock.server.URL)
	s.Native.SetExternal(true)
	// Confirm NewNativeManager configures 15m ResponseHeaderTimeout.
	nt, ok := s.Native.client.Transport.(*http.Transport)
	if !ok || nt.ResponseHeaderTimeout != nativeLoadHeaderTimeout {
		t.Fatalf("native transport ResponseHeaderTimeout=%v, want %v", nt.ResponseHeaderTimeout, nativeLoadHeaderTimeout)
	}
	// Shrink base transport timeout to 25ms to prove native requests bypass base's 90s cap
	// while remote upstreams still obey base's ResponseHeaderTimeout.
	shortBase := http.DefaultTransport.(*http.Transport).Clone()
	shortBase.ResponseHeaderTimeout = 25 * time.Millisecond
	s.Transport = &nativeWakeTransport{base: shortBase, native: s.Native}

	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	defer ts.Close()

	// Bootstrap native route.
	bootResp := apiRequest(t, ts, "POST", "/api/native/bootstrap", s.Token, `{}`)
	bootBody := read(t, bootResp)
	if bootResp.StatusCode != 200 || !strings.Contains(bootBody, "native/local/qwen3.5-35b-a3b") {
		t.Fatalf("bootstrap failed: %d %s", bootResp.StatusCode, bootBody)
	}
	alias := "native/local/qwen3.5-35b-a3b"

	// 1. Slow cold-load native SSE (80ms > 25ms base timeout) succeeds + duplicate sequential request succeeds.
	for i := 0; i < 2; i++ {
		reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"stream":true}`, alias)
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		if err != nil {
			t.Fatalf("native streaming request %d failed: %v", i, err)
		}
		body := read(t, resp)
		if resp.StatusCode != 200 || !strings.Contains(body, `"reasoning_content":"r"`) || !strings.Contains(body, `"content":"ok"`) || !strings.Contains(body, "[DONE]") {
			t.Fatalf("native streaming request %d unexpected: status=%d body=%s", i, resp.StatusCode, body)
		}
	}

	// 2. Non-native remote upstream still hits shortBase ResponseHeaderTimeout (25ms < 120ms).
	remoteReq, _ := http.NewRequest("GET", slowRemote.URL+"/v1/models", nil)
	if _, err := s.Transport.RoundTrip(remoteReq); err == nil {
		t.Fatalf("expected non-native remote request to time out on shortBase transport")
	}

	// 3. Mid-stream client cancellation propagates to upstream native engine.
	modeMu.Lock()
	chatMode = "cancel_stream"
	modeMu.Unlock()
	cancelCtx, cancel := context.WithCancel(context.Background())
	cReq, _ := http.NewRequestWithContext(cancelCtx, "POST", ts.URL+"/v1/chat/completions",
		strings.NewReader(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"stop"}],"stream":true}`, alias)))
	cReq.Header.Set("Content-Type", "application/json")
	cResp, err := http.DefaultClient.Do(cReq)
	if err != nil {
		t.Fatalf("cancel_stream open failed: %v", err)
	}
	<-streamStarted
	cancel()
	cResp.Body.Close()
	select {
	case <-streamCancelled:
	case <-time.After(2 * time.Second):
		t.Fatalf("upstream native handler did not observe client cancellation")
	}

	// 4. Upstream HTTP 400 error propagates cleanly without masking.
	modeMu.Lock()
	chatMode = "upstream_error"
	modeMu.Unlock()
	errResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"err"}],"stream":true}`, alias)))
	if err != nil {
		t.Fatalf("error request failed: %v", err)
	}
	errBody := read(t, errResp)
	if errResp.StatusCode != 400 || !strings.Contains(errBody, "bad native request") {
		t.Fatalf("unexpected error propagation: status=%d body=%s", errResp.StatusCode, errBody)
	}

	// 5. Auth isolation: unauthenticated /api/state -> 401; spoofed Host -> 403.
	unauthResp, err := http.Get(ts.URL + "/api/state")
	if err != nil {
		t.Fatal(err)
	}
	unauthResp.Body.Close()
	if unauthResp.StatusCode != 401 {
		t.Fatalf("expected 401 without session token, got %d", unauthResp.StatusCode)
	}
	hostReq, _ := http.NewRequest("GET", ts.URL+"/v1/models", nil)
	hostReq.Host = "evil.example:17331"
	hostResp, err := http.DefaultClient.Do(hostReq)
	if err != nil {
		t.Fatal(err)
	}
	hostResp.Body.Close()
	if hostResp.StatusCode != 403 {
		t.Fatalf("expected 403 for spoofed Host, got %d", hostResp.StatusCode)
	}

	// 6. Store restart persistence retains native account and route.
	reopened, err := OpenStore(dir, testSecrets())
	if err != nil {
		t.Fatal(err)
	}
	if _, acct, key, err := reopened.Resolve(alias); err != nil || acct.PresetID != nativePresetID || key != "local" {
		t.Fatalf("restart persistence check failed: acct=%+v key=%q err=%v", acct, key, err)
	}
}

func TestNativeAutopilotAndPrune(t *testing.T) {
	var mu sync.Mutex
	job := NativePruneJob{State: "idle"}
	status := NativeEngineStatus{MemoryMode: "budget", MemoryBudgetBytes: 12 << 30,
		KVMode: "flash_kv", KVQuant: "q8_0", KVRefreshInterval: 1, PersistPrefixDisk: true,
		FlashKV:     NativeFlashKVStatus{Active: true, Encrypted: true, PhysGPUTokens: 4160, DiskPrefixBytes: 1 << 34},
		ExpertCache: NativeExpertCacheStatus{Active: true, ExpertHitRate: .98},
		Slim:        NativeSlimStatus{Ready: true, ObservedTokens: 18000, ModelFingerprint: "abc"}}
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" || r.Header.Get("X-Api-Key") != "" {
			t.Error("client credentials reached engine")
		}
		mu.Lock()
		defer mu.Unlock()
		var in map[string]any
		if r.Method == "POST" {
			if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
				t.Error(err)
			}
		} else if r.ContentLength != 0 {
			t.Error("unexpected request body")
		}
		switch r.Method + " " + r.URL.Path {
		case "GET /health":
			w.WriteHeader(200)
		case "POST /v1/engine/autopilot":
			if in["memory_mode"] != "budget" || in["memory_budget_bytes"] != float64(12<<30) || in["reload_if_loaded"] != true || len(in) != 3 {
				t.Error("wrong autopilot settings")
			}
			jsonOut(w, 200, status)
		case "POST /v1/engine/load":
			if in["memory_mode"] != "auto" || in["memory_budget_bytes"] != float64(0) || in["enable_expert_profile"] != false {
				t.Error("lost explicit load settings")
			}
			jsonOut(w, 200, status)
		case "GET /v1/engine/status":
			jsonOut(w, 200, status)
		case "POST /v1/engine/prune":
			if job.State == "running" {
				problem(w, 409, "正在生成")
				return
			}
			if in["model"] != "source" || in["keep_ratio"] != .5 || in["external_ple"] != false || in["output_name"] != "small" {
				t.Error("wrong prune settings")
			}
			job = NativePruneJob{ID: "prune-1", State: "running", SourceModel: "source", Stage: "planning", Progress: .1}
			jsonOut(w, 202, job)
		case "GET /v1/engine/prune/status":
			if job.State == "running" {
				job.Progress = .6
			}
			jsonOut(w, 200, job)
		case "DELETE /v1/engine/prune":
			job.State = "cancelled"
			jsonOut(w, 200, job)
		default:
			t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(404)
		}
	}))
	defer engine.Close()
	s, ts, _ := nativeFixture(t, engine.URL)
	call := func(method, path, body string, code int, out any) {
		t.Helper()
		resp := apiRequest(t, ts, method, "/api/native/"+path, s.Token, body)
		defer resp.Body.Close()
		if resp.StatusCode != code {
			t.Fatalf("%s %s got %d, want %d", method, path, resp.StatusCode, code)
		}
		if out != nil {
			if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
				t.Fatal(err)
			}
		}
	}
	call("POST", "autopilot", `{"memory_mode":"bad"}`, 400, nil)
	call("POST", "prune", `{"model":"source","keep_ratio":0}`, 400, nil)
	call("POST", "load", `{"model":"source","memory_mode":"auto","memory_budget_bytes":0,"enable_expert_profile":false}`, 200, nil)
	var st NativeEngineStatus
	call("POST", "autopilot", `{"memory_mode":"budget","memory_budget_bytes":12884901888,"reload_if_loaded":true,"extra":1}`, 200, &st)
	var result struct {
		Status NativeEngineStatus `json:"status"`
	}
	call("GET", "status?models=0", "", 200, &result)
	if st != status || result.Status != status {
		t.Fatal("engine status lost fields")
	}
	var got NativePruneJob
	const start = `{"model":"source","external_ple":false,"output_name":"small"}`
	call("POST", "prune", start, 202, &got)
	if got.State != "running" || got.Progress != .1 {
		t.Fatal("start failed")
	}
	call("POST", "prune", start, 409, nil)
	call("GET", "prune", "", 200, &got)
	if got.Progress != .6 {
		t.Fatal("progress lost")
	}
	call("DELETE", "prune", "", 200, &got)
	if got.State != "cancelled" {
		t.Fatal("cancel failed")
	}
	call("GET", "prune", "", 200, &got)
	call("POST", "prune", start, 202, &got)
	mu.Lock()
	job.State = "done"
	mu.Unlock()
	call("GET", "prune", "", 200, &got)
	if len(s.Store.Snapshot().Accounts) != 0 {
		t.Fatal("imported incomplete job")
	}
	mu.Lock()
	job.OutputModelID = "source:slim"
	mu.Unlock()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, _ := http.NewRequest("GET", ts.URL+"/api/native/prune", nil)
			req.Header.Set("Authorization", "Bearer "+s.Token)
			req.Header.Set("Cookie", "test=local")
			req.Header.Set("X-Api-Key", "test")
			resp, err := ts.Client().Do(req)
			if err != nil {
				t.Error(err)
				return
			}
			defer resp.Body.Close()
			var done NativePruneJob
			if resp.StatusCode != 200 || json.NewDecoder(resp.Body).Decode(&done) != nil || done.OutputModelID != "source:slim" {
				t.Error("completed job not returned")
			}
		}()
	}
	wg.Wait()
	snap := s.Store.Snapshot()
	if len(snap.Accounts) != 1 || len(snap.Routes) != 1 || snap.Routes[0].AccountID != snap.Accounts[0].ID || snap.Routes[0].Model != "source:slim" || !snap.Routes[0].Enabled {
		t.Fatal("expected one enabled slim route on one native account")
	}
}

func TestAnthropicBridgeRealtimeStreamingThinkingDefaultsAndMidStreamError(t *testing.T) {
	mock := newMockNativeEngine(t)
	var modeMu sync.Mutex
	mode := "realtime"
	mock.mu.Lock()
	mock.chatHandler = func(w http.ResponseWriter, r *http.Request) {
		modeMu.Lock()
		cur := mode
		modeMu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		fl := w.(http.Flusher)
		switch cur {
		case "realtime":
			// Emit x_mako_stage at t=0 with exact prompt_tokens, then first delta immediately,
			// then sleep 180ms before second delta to prove unbuffered token-by-token streaming.
			fmt.Fprint(w, `data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":null}],"x_mako_stage":{"phase":"prefill","elapsed_ms":0,"prompt_tokens":55}}`+"\n\n")
			fl.Flush()
			fmt.Fprint(w, `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hello "}}]}`+"\n\n")
			fl.Flush()
			select {
			case <-time.After(180 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
			fmt.Fprint(w, `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"World"}}]}`+"\n\n")
			fl.Flush()
			fmt.Fprint(w, `data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":55,"completion_tokens":2}}`+"\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			fl.Flush()
		case "mid_error":
			fmt.Fprint(w, `data: {"id":"c2","choices":[{"index":0,"delta":{},"finish_reason":null}],"x_mako_stage":{"phase":"prefill","elapsed_ms":0,"prompt_tokens":21}}`+"\n\n")
			fl.Flush()
			fmt.Fprint(w, `data: {"error":{"message":"mid-stream oom","type":"server_error"}}`+"\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			fl.Flush()
		}
	}
	mock.mu.Unlock()

	s, ts, _ := nativeFixture(t, mock.server.URL)
	alias := bootstrapNative(t, s, ts)

	// 1) Streaming with thinking omitted on native route:
	//    - enable_thinking=false sent upstream
	//    - message_start carries exact input_tokens=55 from x_mako_stage
	//    - first text_delta arrives in < 120ms while total takes >= 180ms (TTFT << total)
	t0 := time.Now()
	resp, err := http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(fmt.Sprintf(
		`{"model":%q,"max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, alias)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}
	var firstDeltaDur time.Duration
	var msgStartIn int64
	var gotText strings.Builder
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		raw := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		var obj map[string]any
		if json.Unmarshal([]byte(raw), &obj) != nil {
			continue
		}
		switch obj["type"] {
		case "message_start":
			if m, ok := obj["message"].(map[string]any); ok {
				if u, ok := m["usage"].(map[string]any); ok {
					if v, ok := u["input_tokens"].(float64); ok {
						msgStartIn = int64(v)
					}
				}
			}
		case "content_block_delta":
			if d, ok := obj["delta"].(map[string]any); ok {
				if txt, _ := d["text"].(string); txt != "" {
					if firstDeltaDur == 0 {
						firstDeltaDur = time.Since(t0)
					}
					gotText.WriteString(txt)
				}
			}
		}
	}
	totalDur := time.Since(t0)
	if msgStartIn != 55 {
		t.Fatalf("expected message_start input_tokens=55, got %d", msgStartIn)
	}
	if gotText.String() != "Hello World" {
		t.Fatalf("expected 'Hello World', got %q", gotText.String())
	}
	if firstDeltaDur == 0 || firstDeltaDur >= 140*time.Millisecond || totalDur < 170*time.Millisecond {
		t.Fatalf("expected unbuffered streaming (TTFT << total): firstDelta=%v total=%v", firstDeltaDur, totalDur)
	}
	mock.mu.Lock()
	p0 := mock.lastPayloads[len(mock.lastPayloads)-1]
	mock.mu.Unlock()
	if p0["enable_thinking"] != false {
		t.Fatalf("expected native thinking omitted -> enable_thinking=false, got %v", p0["enable_thinking"])
	}

	// 2) Explicit thinking.type="enabled" on native route -> enable_thinking=true
	respEn := post(t, ts, "/v1/messages", fmt.Sprintf(
		`{"model":%q,"max_tokens":64,"stream":true,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"think"}]}`, alias))
	_ = read(t, respEn)
	mock.mu.Lock()
	p1 := mock.lastPayloads[len(mock.lastPayloads)-1]
	mock.mu.Unlock()
	if p1["enable_thinking"] != true {
		t.Fatalf("expected native thinking enabled -> enable_thinking=true, got %v", p1["enable_thinking"])
	}

	// 3) Non-native cloud OpenAI account with thinking omitted must NOT inject enable_thinking
	var cloudPayload map[string]any
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &cloudPayload)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"id":"oc1","choices":[{"index":0,"delta":{"content":"cloud-ok"},"finish_reason":"stop"}]}`+"\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer cloud.Close()
	cloudAcct, err := s.Store.SaveAccount(Account{
		Name: "cloud-oa", Provider: "openai", Protocol: "openai", BaseURL: cloud.URL, Enabled: true,
	}, "test-cloud-key")
	if err != nil {
		t.Fatal(err)
	}
	cloudRoute, err := s.Store.SaveRoute(Route{
		AccountID: cloudAcct.ID, Alias: "openai/cloud/gpt-test", Model: "gpt-test", Name: "GPT Test", Enabled: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	cloudResp := post(t, ts, "/v1/messages", fmt.Sprintf(
		`{"model":%q,"max_tokens":32,"stream":true,"messages":[{"role":"user","content":"hello cloud"}]}`, cloudRoute.Alias))
	cloudBody := read(t, cloudResp)
	if cloudResp.StatusCode != 200 || !strings.Contains(cloudBody, `"text":"cloud-ok"`) {
		t.Fatalf("cloud bridge failed (%d): %s", cloudResp.StatusCode, cloudBody)
	}
	if _, injected := cloudPayload["enable_thinking"]; injected {
		t.Fatalf("cloud OpenAI request must not receive enable_thinking when thinking is omitted: %+v", cloudPayload)
	}
	// Fallback non-zero input_tokens in message_start even without x_mako_stage
	if strings.Contains(cloudBody, `"input_tokens":0`) {
		t.Fatalf("expected non-zero estimated input_tokens in cloud message_start: %s", cloudBody)
	}

	// 4) Mid-stream upstream SSE error -> emits Anthropic event: error and logs outcome="error"
	modeMu.Lock()
	mode = "mid_error"
	modeMu.Unlock()
	errResp := post(t, ts, "/v1/messages", fmt.Sprintf(
		`{"model":%q,"max_tokens":32,"stream":true,"messages":[{"role":"user","content":"boom"}]}`, alias))
	errBody := read(t, errResp)
	if !strings.Contains(errBody, "event: error") || !strings.Contains(errBody, "mid-stream oom") || strings.Contains(errBody, "event: message_stop") {
		t.Fatalf("mid-stream SSE error not translated properly:\n%s", errBody)
	}
	events, _ := s.Activity.Snapshot()
	if len(events) == 0 || events[0].Outcome != "error" {
		t.Fatalf("expected latest Activity outcome=error for mid-stream SSE error, got %+v", events)
	}

	// 5) Restart persistence of Activity records written by /v1/messages
	reopenedAct, err := OpenActivity(s.Store.dir)
	if err != nil {
		t.Fatal(err)
	}
	persisted, _ := reopenedAct.Snapshot()
	if len(persisted) < 4 {
		t.Fatalf("expected >= 4 persisted /v1/messages Activity events after reopen, got %d", len(persisted))
	}
	found55 := false
	for _, ev := range persisted {
		if ev.Endpoint == "/v1/messages" && ev.Usage != nil && ev.Usage.Input == 55 && ev.Outcome == "success" {
			found55 = true
			break
		}
	}
	if !found55 {
		t.Fatalf("persisted /v1/messages usage (input=55) not found after Activity reopen: %+v", persisted)
	}
}

func TestNativeExternalVolumeAndWarmStatusDecode(t *testing.T) {
	rawStatus := `{
		"ok": true,
		"engine": "mako-native-metal",
		"loaded_model": "",
		"loading_model": "qwen4:35b-a3b-q4_K_M",
		"busy": true,
		"warming": true,
		"external_volume": true,
		"warm_done_bytes": 8589934592,
		"warm_total_bytes": 21474836480,
		"warm_bps": 844103680,
		"memory_mode": "auto",
		"memory_pressure": "normal"
	}`
	var st NativeEngineStatus
	if err := json.Unmarshal([]byte(rawStatus), &st); err != nil {
		t.Fatalf("unmarshal NativeEngineStatus: %v", err)
	}
	if !st.ExternalVolume || !st.Warming || st.LoadingModel != "qwen4:35b-a3b-q4_K_M" ||
		st.WarmDoneBytes != 8589934592 || st.WarmTotalBytes != 21474836480 || st.WarmBPS != 844103680 {
		t.Fatalf("unexpected decoded pre-warm status: %+v", st)
	}

	rawModel := `{"id":"qwen4:35b-a3b-q4_K_M","arch":"qwen4exp","source":"ollama","supported":true,"external_volume":true}`
	var m NativeModelInfo
	if err := json.Unmarshal([]byte(rawModel), &m); err != nil {
		t.Fatalf("unmarshal NativeModelInfo: %v", err)
	}
	if !m.ExternalVolume || !m.Supported || m.ID != "qwen4:35b-a3b-q4_K_M" {
		t.Fatalf("unexpected decoded NativeModelInfo: %+v", m)
	}
}

func TestNativeKVPolicy(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(200)
			return
		}
		var in map[string]any
		if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
			t.Error(err)
			return
		}
		if in["kv_mode"] != "flash_kv" || in["kv_quant"] != "q8_0" || in["kv_refresh_interval"] != float64(128) || in["persist_prefix_disk"] != false || in["max_seq_len"] != float64(262144) {
			t.Error("KV options lost in transit")
		}
		if in["memory_mode"] != nil || in["memory_budget_bytes"] != nil {
			t.Error("KV-only change replaced memory policy")
		}
		switch r.URL.Path {
		case "/v1/engine/load":
			if in["model"] != "test" || in["enable_mtp"] != true {
				t.Error("load options lost")
			}
		case "/v1/engine/autopilot":
			if in["reload_if_loaded"] != true {
				t.Error("reload lost")
			}
		default:
			t.Error("unexpected endpoint")
		}
		jsonOut(w, 200, NativeEngineStatus{KVMode: "flash_kv", KVQuant: "q8_0", KVRefreshInterval: 128, FlashKV: NativeFlashKVStatus{Active: true, GPUKVBytes: 1 << 34, NVMEKVBytes: 1 << 35, IOWaitMS: 1.25}})
	}))
	defer engine.Close()
	s, ts, _ := nativeFixture(t, engine.URL)
	for _, endpoint := range []string{"load", "autopilot"} {
		post := func(fields string, want int) {
			t.Helper()
			resp := apiRequest(t, ts, "POST", "/api/native/"+endpoint, s.Token, `{"model":"test","reload_if_loaded":true,`+fields+`}`)
			defer resp.Body.Close()
			if resp.StatusCode != want {
				t.Fatalf("%s returned %d, want %d", endpoint, resp.StatusCode, want)
			}
			if want == 200 {
				var st NativeEngineStatus
				if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
					t.Fatal(err)
				}
				if st.KVMode != "flash_kv" || st.KVQuant != "q8_0" || st.KVRefreshInterval != 128 || !st.FlashKV.Active || st.FlashKV.GPUKVBytes != 1<<34 || st.FlashKV.NVMEKVBytes != 1<<35 || st.FlashKV.IOWaitMS != 1.25 {
					t.Error("KV telemetry lost")
				}
			}
		}
		for _, bad := range []string{`"kv_mode":"nvme"`, `"kv_quant":"q8"`, `"kv_refresh_interval":0`, `"kv_refresh_interval":129`, `"kv_refresh_interval":1.5`, `"persist_prefix_disk":1`, `"max_seq_len":-1`, `"max_seq_len":262145`} {
			post(bad, 400)
		}
		post(`"kv_mode":"flash_kv","kv_quant":"q8_0","kv_refresh_interval":128,"persist_prefix_disk":false,"max_seq_len":262144`, 200)
	}
}

func TestNativeSoftMoEControls(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(200)
			return
		}
		if r.Method != "POST" || (r.URL.Path != "/v1/engine/load" && r.URL.Path != "/v1/engine/autopilot") {
			t.Errorf("unexpected endpoint %s", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" || r.Header.Get("X-Api-Key") != "" {
			t.Error("credentials forwarded")
		}
		var in map[string]any
		if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
			t.Error(err)
		}
		jsonOut(w, 200, in)
	}))
	defer engine.Close()
	s, ts, _ := nativeFixture(t, engine.URL)
	for _, endpoint := range []string{"load", "autopilot"} {
		t.Run(endpoint, func(t *testing.T) {
			call := func(mode, policy string, code int) map[string]any {
				t.Helper()
				body := fmt.Sprintf(`{"model":"source","memory_mode":%q,"memory_budget_bytes":17179869184,"soft_moe_policy":%q,"reload_if_loaded":true}`, mode, policy)
				resp := apiRequest(t, ts, "POST", "/api/native/"+endpoint, s.Token, body)
				defer resp.Body.Close()
				if resp.StatusCode != code {
					t.Fatalf("mode %q policy %q got %d want %d", mode, policy, resp.StatusCode, code)
				}
				var out map[string]any
				if code == 200 {
					if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
						t.Fatal(err)
					}
				}
				return out
			}
			call("invalid", "hybrid", 400)
			call("soft_moe", "invalid", 400)
			for _, policy := range []string{"", "hybrid", "uniform_q2", "random", "reap", "qerr"} {
				out := call("soft_moe", policy, 200)
				if out["memory_mode"] != "soft_moe" || out["memory_budget_bytes"] != float64(16<<30) {
					t.Fatal("lost memory settings")
				}
				got, ok := out["soft_moe_policy"]
				if ok != (policy != "") || (ok && got != policy) {
					t.Fatalf("incorrect policy forwarding for %q", policy)
				}
				if endpoint == "autopilot" {
					n := 3
					if ok {
						n++
					}
					if len(out) != n || out["reload_if_loaded"] != true {
						t.Fatal("unexpected autopilot payload")
					}
				} else if out["model"] != "source" || out["enable_mtp"] != true {
					t.Fatal("lost load defaults")
				}
			}
		})
	}
}

func TestNativeSoftMoEStatus(t *testing.T) {
	const raw = `{"memory_mode":"soft_moe","soft_moe_policy":"hybrid","load_subphase":"soft_moe_transcode","load_done_layers":4,"load_total_layers":40,
 "soft_moe":{"active":true,"policy":"hybrid","total_experts":80,"hot_native_experts":12,"cold_q2_experts":68,"hot_native_bytes":5368709120,"cold_q2_bytes":6442450944,"orig_routed_bytes":17179869184,"q2cache_hit":true,"transcode_ms":2.25,"total_qerr_frob2":4.5,"retained_qerr_fraction":0.75}}`
	var got NativeEngineStatus
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatal(err)
	}
	want := NativeEngineStatus{MemoryMode: "soft_moe", SoftMoEPolicy: "hybrid", LoadSubphase: "soft_moe_transcode", LoadDoneLayers: 4, LoadTotalLayers: 40,
		SoftMoE: NativeSoftMoEStatus{Active: true, Policy: "hybrid", TotalExperts: 80, HotNativeExperts: 12, ColdQ2Experts: 68, HotNativeBytes: 5 << 30, ColdQ2Bytes: 6 << 30, OrigRoutedBytes: 16 << 30, Q2CacheHit: true, TranscodeMS: 2.25, TotalQerrFrob2: 4.5, RetainedQerrFraction: .75}}
	if got != want {
		t.Fatal("soft_moe status mismatch")
	}
}

func TestNativeVisionJSON(t *testing.T) {
	var payload struct {
		Status NativeEngineStatus `json:"status"`
		Models []NativeModelInfo  `json:"models"`
	}
	const fixture = `{"status":{"vision_capable":true,"vision_loaded":true,"vision_gpu_bytes":4294967297,"mmproj_name":"projector.gguf"},"models":[{"vision":true},{}]}`
	if err := json.Unmarshal([]byte(fixture), &payload); err != nil {
		t.Fatal(err)
	}
	st := payload.Status
	if !st.VisionCapable || !st.VisionLoaded || st.VisionGPUBytes != 4294967297 || st.MmprojName != "projector.gguf" || !payload.Models[0].Vision || payload.Models[1].Vision {
		t.Fatal("incorrect vision fields")
	}
	out, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{`"vision":true`, `"vision_capable":true`, `"vision_loaded":true`, `"vision_gpu_bytes":4294967297`, `"mmproj_name":"projector.gguf"`} {
		if !strings.Contains(string(out), field) {
			t.Errorf("missing %s", field)
		}
	}
}
