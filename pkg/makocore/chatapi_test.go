package makocore

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func chatServer(t *testing.T, upstream, protocol string) (*Server, *httptest.Server, *ChatStore, string) {
	t.Helper()
	store, e := OpenStore(t.TempDir(), testSecrets())
	if e != nil {
		t.Fatal(e)
	}
	if _, e = store.SaveAccount(Account{Provider: "百炼", Name: "项目1", Slug: "project-1", BaseURL: upstream + "/workspace/v1", Protocol: protocol, Enabled: true}, "test-secret-do-not-expose"); e != nil {
		t.Fatal(e)
	}
	route, e := store.SaveRoute(Route{AccountID: store.Snapshot().Accounts[0].ID, Alias: "bailian/project-1/deepseek", Model: "upstream/deepseek-model", Enabled: true})
	if e != nil {
		t.Fatal(e)
	}
	activity, e := OpenActivity(store.dir)
	if e != nil {
		t.Fatal(e)
	}
	chats, e := OpenChatStore(store.dir)
	if e != nil {
		t.Fatal(e)
	}
	t.Cleanup(func() { chats.Close() })
	s := NewServer(store, activity, "")
	s.Chats = chats
	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	t.Cleanup(ts.Close)
	return s, ts, chats, route.Alias
}

func apiRequest(t *testing.T, ts *httptest.Server, method, path, token, body string) *http.Response {
	t.Helper()
	var reader io.Reader
	if body != "" {
		reader = strings.NewReader(body)
	}
	req, e := http.NewRequest(method, ts.URL+path, reader)
	if e != nil {
		t.Fatal(e)
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	return resp
}

func TestChatRequiresTokenAndStorage(t *testing.T) {
	_, ts, _, _ := chatServer(t, "http://127.0.0.1:1", "openai")
	if resp := apiRequest(t, ts, "GET", "/api/chats", "", ""); resp.StatusCode != 401 {
		resp.Body.Close()
		t.Fatalf("expected 401 without token, got %d", resp.StatusCode)
	} else {
		resp.Body.Close()
	}
	// storage disabled → 503
	bare, bareTS := serverWithoutChats(t)
	resp := apiRequest(t, bareTS, "GET", "/api/chats", bare.Token, "")
	defer resp.Body.Close()
	if resp.StatusCode != 503 {
		t.Fatalf("expected 503 when chat store is down, got %d", resp.StatusCode)
	}
}

func serverWithoutChats(t *testing.T) (*Server, *httptest.Server) {
	t.Helper()
	store, e := OpenStore(t.TempDir(), testSecrets())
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
	return s, ts
}

func TestChatConversationCRUD(t *testing.T) {
	s, ts, chats, alias := chatServer(t, "http://127.0.0.1:1", "openai")
	resp := apiRequest(t, ts, "POST", "/api/chats", s.Token, fmt.Sprintf(`{"alias":%q}`, alias))
	if resp.StatusCode != 200 {
		t.Fatalf("create chat: %d", resp.StatusCode)
	}
	var conv Conversation
	json.NewDecoder(resp.Body).Decode(&conv)
	resp.Body.Close()
	if conv.ID == "" || conv.Title != "新对话" {
		t.Fatalf("unexpected conversation: %+v", conv)
	}
	resp = apiRequest(t, ts, "GET", "/api/chats", s.Token, "")
	var list struct {
		Chats []Conversation `json:"chats"`
	}
	json.NewDecoder(resp.Body).Decode(&list)
	resp.Body.Close()
	if len(list.Chats) != 1 || list.Chats[0].ID != conv.ID {
		t.Fatalf("list broken: %+v", list.Chats)
	}
	conv2, _ := chats.CreateChat(alias)
	resp = apiRequest(t, ts, "GET", "/api/chats/"+conv2.ID+"/messages", s.Token, "")
	var msgs struct {
		Messages []ChatMessage `json:"messages"`
	}
	json.NewDecoder(resp.Body).Decode(&msgs)
	resp.Body.Close()
	if len(msgs.Messages) != 0 {
		t.Fatalf("new chat should be empty: %+v", msgs.Messages)
	}
	resp = apiRequest(t, ts, "DELETE", "/api/chats/"+conv.ID, s.Token, "")
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("delete chat: %d", resp.StatusCode)
	}
	resp = apiRequest(t, ts, "DELETE", "/api/chats/"+conv.ID, s.Token, "")
	resp.Body.Close()
	if resp.StatusCode != 404 {
		t.Fatalf("double delete should 404, got %d", resp.StatusCode)
	}
}

func chatSSEUpstream(t *testing.T, chunks []string, release chan struct{}, captured *string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		*captured = string(body)
		w.Header().Set("Content-Type", "text/event-stream")
		for i, chunk := range chunks {
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", chunk)
			w.(http.Flusher).Flush()
			if release != nil && i == 0 {
				<-release
			}
		}
		io.WriteString(w, "data: [DONE]\n\n")
	}))
}

func TestChatSendStreamsPersistsAndPassesPartsThrough(t *testing.T) {
	var captured string
	up := chatSSEUpstream(t, []string{"你好", "，", "世界"}, nil, &captured)
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)
	imageURL := "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
	parts := fmt.Sprintf(`[{"type":"text","text":"图里是什么"},{"type":"image_url","image_url":{"url":%q}}]`, imageURL)
	reqBody := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":%s}]}`, conv.ID, alias, parts)
	req, _ := http.NewRequest("POST", ts.URL+"/api/chat", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer "+s.Token)
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64<<10), 1<<20)
	var got []string
	for scanner.Scan() {
		if strings.HasPrefix(scanner.Text(), "data:") {
			got = append(got, scanner.Text())
		}
	}
	resp.Body.Close()
	if len(got) != 4 || got[3] != "data: [DONE]" {
		t.Fatalf("stream chunks lost: %+v", got)
	}
	// upstream received the rewritten model and untouched image part
	var forwarded struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
		Stream bool `json:"stream"`
	}
	if json.Unmarshal([]byte(captured), &forwarded) != nil || forwarded.Model != "upstream/deepseek-model" || !forwarded.Stream {
		t.Fatalf("upstream payload wrong: %s", captured)
	}
	if len(forwarded.Messages) != 1 || forwarded.Messages[0].Role != "user" || !strings.Contains(string(forwarded.Messages[0].Content), imageURL) {
		t.Fatalf("image part not passed through: %s", captured)
	}
	// history persisted: user turn plus assembled assistant reply
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		msgs, _ := chats.ChatMessages(conv.ID)
		if len(msgs) == 2 {
			if msgs[0].Role != "user" || strings.Contains(string(msgs[0].Content), imageURL) == false {
				t.Fatalf("user turn not stored: %+v", msgs[0])
			}
			var reply string
			json.Unmarshal(msgs[1].Content, &reply)
			if msgs[1].Role != "assistant" || reply != "你好，世界" {
				t.Fatalf("assistant reply not assembled: %+v %q", msgs[1], reply)
			}
			chatsAfter, _ := chats.ListChats()
			if chatsAfter[0].Title != "图里是什么" {
				t.Fatalf("title not derived: %q", chatsAfter[0].Title)
			}
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("history not persisted after stream")
}

func TestChatSendFlushesFirstChunkImmediately(t *testing.T) {
	release := make(chan struct{})
	var captured string
	up := chatSSEUpstream(t, []string{"first", "second"}, release, &captured)
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)
	req, _ := http.NewRequest("POST", ts.URL+"/api/chat", strings.NewReader(fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias)))
	req.Header.Set("Authorization", "Bearer "+s.Token)
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	buf := make([]byte, 64)
	n, e := resp.Body.Read(buf)
	if e != nil && n == 0 {
		t.Fatal("no first chunk", e)
	}
	if !strings.Contains(string(buf[:n]), "first") {
		t.Fatalf("first chunk buffered: %q", string(buf[:n]))
	}
	close(release)
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
}

func TestChatSendCancelPersistsPartialReply(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/api/chat", strings.NewReader(fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias)))
	req.Header.Set("Authorization", "Bearer "+s.Token)
	resp, e := ts.Client().Do(req)
	if e != nil {
		t.Fatal(e)
	}
	head := make([]byte, len("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"))
	if _, e = io.ReadFull(resp.Body, head); e != nil {
		t.Fatal(e)
	}
	cancel()
	resp.Body.Close()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		msgs, _ := chats.ChatMessages(conv.ID)
		if len(msgs) == 2 {
			var reply string
			json.Unmarshal(msgs[1].Content, &reply)
			if reply != "partial" {
				t.Fatalf("partial reply wrong: %q", reply)
			}
			events, _ := s.Activity.Snapshot()
			for _, ev := range events {
				if ev.Endpoint == "/api/chat" && ev.Outcome == "cancelled" {
					return
				}
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("partial reply or cancelled event missing")
}

func TestChatSendValidationAndErrors(t *testing.T) {
	s, ts, chats, alias := chatServer(t, "http://127.0.0.1:1", "openai")
	conv, _ := chats.CreateChat(alias)
	cases := []struct {
		name string
		body string
		want int
	}{
		{"unknown alias", fmt.Sprintf(`{"conversation_id":%q,"alias":"nope","messages":[{"role":"user","content":"hi"}]}`, conv.ID), 400},
		{"missing conversation", `{"conversation_id":"missing","alias":"bailian/project-1/deepseek","messages":[{"role":"user","content":"hi"}]}`, 404},
		{"last not user", fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"assistant","content":"hi"}]}`, conv.ID, alias), 400},
		{"bad role", fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"system","content":"hi"},{"role":"user","content":"hi"}]}`, conv.ID, alias), 400},
		{"bad content", fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":42}]}`, conv.ID, alias), 400},
		{"no messages", fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[]}`, conv.ID, alias), 400},
	}
	for _, c := range cases {
		resp := apiRequest(t, ts, "POST", "/api/chat", s.Token, c.body)
		resp.Body.Close()
		if resp.StatusCode != c.want {
			t.Fatalf("%s: expected %d got %d", c.name, c.want, resp.StatusCode)
		}
	}
	// failed sends must not leave user turns behind (only the 404 path stores nothing)
	msgs, _ := chats.ChatMessages(conv.ID)
	if len(msgs) != 0 {
		t.Fatalf("rejected requests should not persist messages: %+v", msgs)
	}
}

func TestChatSendAnthropicProtocolRejected(t *testing.T) {
	s, ts, chats, _ := chatServer(t, "http://127.0.0.1:1", "anthropic")
	conv, _ := chats.CreateChat("bailian/project-1/deepseek")
	resp := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":"bailian/project-1/deepseek","messages":[{"role":"user","content":"hi"}]}`, conv.ID))
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("expected 400 for anthropic route, got %d", resp.StatusCode)
	}
	if !strings.Contains(read(t, resp), "OpenAI 协议") {
		t.Fatal("protocol error should name the limitation")
	}
}

func TestChatSendUpstreamErrorRelayed(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"request exceeds context window"}}`)
	}))
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)
	resp := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias))
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("expected 400 relayed, got %d", resp.StatusCode)
	}
	if !strings.Contains(read(t, resp), "exceeds context window") {
		t.Fatal("upstream message not relayed")
	}
	msgs, _ := chats.ChatMessages(conv.ID)
	if len(msgs) != 1 || msgs[0].Role != "user" {
		t.Fatalf("user turn should stay, assistant absent: %+v", msgs)
	}
}

func TestChatSendNonStreamingJSONReply(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"choices":[{"message":{"content":"plain reply"}}]}`)
	}))
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)
	resp := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias))
	body := read(t, resp)
	if !strings.Contains(body, "plain reply") {
		t.Fatalf("json reply not relayed: %s", body)
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		msgs, _ := chats.ChatMessages(conv.ID)
		if len(msgs) == 2 {
			var reply string
			json.Unmarshal(msgs[1].Content, &reply)
			if reply != "plain reply" {
				t.Fatalf("json reply not persisted: %q", reply)
			}
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("json reply not persisted")
}

func TestChatSendReasoningCollected(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking hard\"}}]}\n\n")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)
	resp := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias))
	read(t, resp)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		msgs, _ := chats.ChatMessages(conv.ID)
		if len(msgs) == 2 && msgs[1].Reasoning == "thinking hard" {
			var reply string
			json.Unmarshal(msgs[1].Content, &reply)
			if reply != "answer" {
				t.Fatalf("reply wrong: %q", reply)
			}
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("reasoning not collected")
}

func TestChatUpdateRetryAndRegenerate(t *testing.T) {
	calls := 0
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.ReadAll(r.Body)
		calls++
		if calls == 1 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(502)
			io.WriteString(w, `{"error":{"message":"temporary failure"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"reply-%d\"}}]}\n\n", calls)
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	conv, _ := chats.CreateChat(alias)

	// PATCH requires auth
	if resp := apiRequest(t, ts, "PATCH", "/api/chats/"+conv.ID, "", `{"title":"x"}`); resp.StatusCode != 401 {
		resp.Body.Close()
		t.Fatalf("PATCH without token should 401, got %d", resp.StatusCode)
	} else {
		resp.Body.Close()
	}
	// PATCH renames conversation
	resp := apiRequest(t, ts, "PATCH", "/api/chats/"+conv.ID, s.Token, `{"title":"重要讨论"}`)
	var renamed Conversation
	json.NewDecoder(resp.Body).Decode(&renamed)
	resp.Body.Close()
	if resp.StatusCode != 200 || renamed.Title != "重要讨论" {
		t.Fatalf("rename failed: %d %+v", resp.StatusCode, renamed)
	}
	// First send fails upstream, user message persisted
	resp = apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv.ID, alias))
	resp.Body.Close()
	if resp.StatusCode != 502 {
		t.Fatalf("expected 502, got %d", resp.StatusCode)
	}
	// Retry succeeds without duplicating user message
	resp = apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}],"retry":true}`, conv.ID, alias))
	read(t, resp)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		msgs, _ := chats.ChatMessages(conv.ID)
		if len(msgs) == 2 {
			var r1 string
			json.Unmarshal(msgs[1].Content, &r1)
			if r1 == "reply-2" {
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	msgs, _ := chats.ChatMessages(conv.ID)
	if len(msgs) != 2 {
		t.Fatalf("retry should have 2 messages (no duplicate user), got %d", len(msgs))
	}
	// Regenerate replaces reply-2 with reply-3
	resp = apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}],"regenerate":true}`, conv.ID, alias))
	read(t, resp)
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		msgs, _ = chats.ChatMessages(conv.ID)
		if len(msgs) == 2 {
			var r2 string
			json.Unmarshal(msgs[1].Content, &r2)
			if r2 == "reply-3" {
				return
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("regenerate did not replace assistant reply: %+v", msgs)
}

func TestChatStageOllamaColdToPrefillAndAuthIsolation(t *testing.T) {
	var loaded atomic.Bool
	var tagsCalls atomic.Int32
	var releaseMu sync.Mutex
	releaseChat := make(chan struct{})
	chatEntered := make(chan struct{}, 2)

	ollama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			tagsCalls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"models":[{"name":"qwen4:35b-a3b-q4_K_M","model":"qwen4:35b-a3b-q4_K_M","size":36077725280}]}`)
		case "/api/ps":
			w.Header().Set("Content-Type", "application/json")
			if loaded.Load() {
				io.WriteString(w, `{"models":[{"name":"qwen4:35b-a3b-q4_K_M","model":"qwen4:35b-a3b-q4_K_M","size":36077725280,"size_vram":24000000000}]}`)
			} else {
				io.WriteString(w, `{"models":[]}`)
			}
		case "/v1/chat/completions":
			io.ReadAll(r.Body)
			releaseMu.Lock()
			gate := releaseChat
			releaseMu.Unlock()
			chatEntered <- struct{}{}
			select {
			case <-gate:
			case <-r.Context().Done():
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ollama ok\"}}]}\n\n")
			io.WriteString(w, "data: [DONE]\n\n")
		default:
			w.WriteHeader(404)
		}
	}))
	defer ollama.Close()

	store, e := OpenStore(t.TempDir(), testSecrets())
	if e != nil {
		t.Fatal(e)
	}
	acct, e := store.SaveAccount(Account{
		Provider: "Ollama",
		Name:     "local",
		Slug:     "ollama",
		BaseURL:  ollama.URL + "/v1",
		Protocol: "openai",
		Enabled:  true,
	}, "ollama")
	if e != nil {
		t.Fatal(e)
	}
	route, e := store.SaveRoute(Route{
		AccountID: acct.ID,
		Alias:     "ollama/local/qwen4:35b-a3b-q4_K_M",
		Model:     "qwen4:35b-a3b-q4_K_M",
		Enabled:   true,
	})
	if e != nil {
		t.Fatal(e)
	}
	activity, e := OpenActivity(store.dir)
	if e != nil {
		t.Fatal(e)
	}
	chats, e := OpenChatStore(store.dir)
	if e != nil {
		t.Fatal(e)
	}
	defer chats.Close()
	s := NewServer(store, activity, "")
	s.Chats = chats
	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	defer ts.Close()

	// Auth isolation: /api/chat/stage requires session token.
	if resp := apiRequest(t, ts, "GET", "/api/chat/stage?id=req-1", "", ""); resp.StatusCode != 401 {
		resp.Body.Close()
		t.Fatalf("expected 401 without token on /api/chat/stage, got %d", resp.StatusCode)
	} else {
		resp.Body.Close()
	}

	conv, _ := chats.CreateChat(route.Alias)
	reqID := "ollama-cold-req-1"
	doneCh := make(chan int, 1)
	go func() {
		body := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hello"}]}`, conv.ID, route.Alias)
		req, _ := http.NewRequest("POST", ts.URL+"/api/chat", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+s.Token)
		req.Header.Set("X-Mako-Request-Id", reqID)
		resp, err := ts.Client().Do(req)
		if err != nil {
			doneCh <- 0
			return
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		doneCh <- resp.StatusCode
	}()

	<-chatEntered

	pollStage := func(id string) chatStageSnapshot {
		resp := apiRequest(t, ts, "GET", "/api/chat/stage?id="+id, s.Token, "")
		defer resp.Body.Close()
		var snap chatStageSnapshot
		if err := json.NewDecoder(resp.Body).Decode(&snap); err != nil {
			t.Fatal(err)
		}
		return snap
	}

	// 1. Cold load detected via empty /api/ps + lazy /api/tags lookup.
	deadline := time.Now().Add(2 * time.Second)
	var coldSnap chatStageSnapshot
	for time.Now().Before(deadline) {
		coldSnap = pollStage(reqID)
		if coldSnap.Phase == "loading" && coldSnap.Subphase == "ollama_load" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if coldSnap.Phase != "loading" || coldSnap.Subphase != "ollama_load" || !coldSnap.ColdLoad || !coldSnap.LocalEngine || coldSnap.TotalBytes != 36077725280 {
		t.Fatalf("expected ollama cold load stage, got %+v", coldSnap)
	}

	// 2. Once /api/ps lists the model, stage transitions to ollama_prefill.
	loaded.Store(true)
	deadline = time.Now().Add(2 * time.Second)
	var prefillSnap chatStageSnapshot
	for time.Now().Before(deadline) {
		prefillSnap = pollStage(reqID)
		if prefillSnap.Phase == "prefill" && prefillSnap.Subphase == "ollama_prefill" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if prefillSnap.Phase != "prefill" || prefillSnap.Subphase != "ollama_prefill" || !prefillSnap.ColdLoad {
		t.Fatalf("expected ollama prefill stage after load, got %+v", prefillSnap)
	}

	// Release cold response and verify tracker cleanup.
	close(releaseChat)
	if status := <-doneCh; status != 200 {
		t.Fatalf("expected 200 from ollama chat, got %d", status)
	}
	if after := pollStage(reqID); after.Phase != "" {
		t.Fatalf("expected cleared stage after completion, got %+v", after)
	}

	// 3. Warm turn (model already in /api/ps): skips /api/tags and reports prefill with ColdLoad=false.
	tagsBeforeWarm := tagsCalls.Load()
	warmGate := make(chan struct{})
	releaseMu.Lock()
	releaseChat = warmGate
	releaseMu.Unlock()
	warmReqID := "ollama-warm-req-2"
	warmDone := make(chan int, 1)
	go func() {
		body := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"second"}]}`, conv.ID, route.Alias)
		req, _ := http.NewRequest("POST", ts.URL+"/api/chat", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+s.Token)
		req.Header.Set("X-Mako-Request-Id", warmReqID)
		resp, err := ts.Client().Do(req)
		if err != nil {
			warmDone <- 0
			return
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		warmDone <- resp.StatusCode
	}()
	<-chatEntered
	deadline = time.Now().Add(2 * time.Second)
	var warmSnap chatStageSnapshot
	for time.Now().Before(deadline) {
		warmSnap = pollStage(warmReqID)
		if warmSnap.Phase == "prefill" && warmSnap.Subphase == "ollama_prefill" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if warmSnap.Phase != "prefill" || warmSnap.Subphase != "ollama_prefill" || warmSnap.ColdLoad {
		t.Fatalf("expected warm ollama prefill with ColdLoad=false, got %+v", warmSnap)
	}
	if tagsCalls.Load() != tagsBeforeWarm {
		t.Fatalf("warm ollama turn should not call /api/tags again (before=%d after=%d)", tagsBeforeWarm, tagsCalls.Load())
	}
	close(warmGate)
	if status := <-warmDone; status != 200 {
		t.Fatalf("expected 200 from warm ollama chat, got %d", status)
	}
}

func TestChatStageConcurrentIsolationAndCancelCleanup(t *testing.T) {
	gateA := make(chan struct{})
	gateB := make(chan struct{})
	enteredA := make(chan struct{})
	enteredB := make(chan struct{})

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if strings.Contains(string(body), "req-A") {
			close(enteredA)
			select {
			case <-gateA:
			case <-r.Context().Done():
				return
			}
		} else {
			close(enteredB)
			select {
			case <-gateB:
			case <-r.Context().Done():
				return
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer up.Close()

	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	convA, _ := chats.CreateChat(alias)
	convB, _ := chats.CreateChat(alias)

	ctxA, cancelA := context.WithCancel(context.Background())
	defer cancelA()
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		body := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"req-A"}]}`, convA.ID, alias)
		req, _ := http.NewRequestWithContext(ctxA, "POST", ts.URL+"/api/chat", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+s.Token)
		req.Header.Set("X-Mako-Request-Id", "stage-A")
		if resp, err := ts.Client().Do(req); err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	go func() {
		defer wg.Done()
		body := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"req-B"}]}`, convB.ID, alias)
		req, _ := http.NewRequest("POST", ts.URL+"/api/chat", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+s.Token)
		req.Header.Set("X-Mako-Request-Id", "stage-B")
		if resp, err := ts.Client().Do(req); err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()

	<-enteredA
	<-enteredB

	// Both independent trackers exist concurrently.
	for _, id := range []string{"stage-A", "stage-B"} {
		resp := apiRequest(t, ts, "GET", "/api/chat/stage?id="+id, s.Token, "")
		var snap chatStageSnapshot
		json.NewDecoder(resp.Body).Decode(&snap)
		resp.Body.Close()
		if snap.Phase != "connecting" || snap.Provider != "百炼" {
			t.Fatalf("%s unexpected stage: %+v", id, snap)
		}
	}

	// Cancel A, finish B; verify both trackers are deleted.
	cancelA()
	close(gateB)
	wg.Wait()
	close(gateA)

	for _, id := range []string{"stage-A", "stage-B"} {
		resp := apiRequest(t, ts, "GET", "/api/chat/stage?id="+id, s.Token, "")
		var snap chatStageSnapshot
		json.NewDecoder(resp.Body).Decode(&snap)
		resp.Body.Close()
		if snap.Phase != "" {
			t.Fatalf("%s should be cleaned up, got %+v", id, snap)
		}
	}
}

func TestChatVisionStageAcrossChunks(t *testing.T) {
	s := &Server{}
	track := newChatStageTracker(chatStageSnapshot{LocalEngine: true, Provider: "local"})
	s.chatStages.Store("vision", track)
	c := chatCollector{stage: track, sse: true}
	c.feed([]byte("data: {\"x_mako_stage\":{\"phase\":\"vision_"))
	c.feed([]byte("encode\"},\"choices\":[]}\r\n\r\n"))
	w := httptest.NewRecorder()
	s.chatStageGet(w, httptest.NewRequest("GET", "/api/chat/stage?id=vision", nil))
	var st chatStageSnapshot
	if err := json.Unmarshal(w.Body.Bytes(), &st); err != nil || st.Phase != "vision_encode" || !st.LocalEngine || st.Provider != "local" {
		t.Fatalf("stage: %+v, %v", st, err)
	}
	c.feed([]byte("data: {\"x_mako_stage\":{\"phase\":\"prefill\",\"prompt_tokens\":42}}\n"))
	if next := track.snapshot(); next.Phase != "prefill" || next.PromptTokens != 42 {
		t.Fatalf("stale stage: %+v", next)
	}
}

func TestChatVisionLimits(t *testing.T) {
	const prefix = `[{"type":"image_url","image_url":{"url":"data:image/png;base64,`
	const suffix = `"}}]`
	mid := json.RawMessage(prefix + strings.Repeat("A", (36<<20)-len(prefix)-len(suffix)) + suffix)
	if !validChatContent(mid) {
		t.Fatal("expected 36 MiB multimodal content to be accepted")
	}
	raw := json.RawMessage(prefix + strings.Repeat("A", (64<<20)-len(prefix)-len(suffix)) + suffix)
	if !validChatContent(raw) || validChatContent(append(raw, ' ')) {
		t.Fatal("expected 64 MiB message limit")
	}
	for _, tc := range []struct{ size, code int }{{64 << 20, 400}, {(64 << 20) + 1, 413}} {
		// A valid empty object reaches conversation validation only within the limit.
		r := httptest.NewRequest("POST", "/api/chat", strings.NewReader("{}"+strings.Repeat(" ", tc.size-2)))
		w := httptest.NewRecorder()
		(&Server{}).chatSend(w, r)
		if w.Code != tc.code || (tc.code == 400 && !strings.Contains(w.Body.String(), "请指定会话")) {
			t.Fatalf("size %d: %d", tc.size, w.Code)
		}
	}
}

func TestChatVisionStageWhileStreaming(t *testing.T) {
	const chunk = "data: {\"x_mako_stage\":{\"phase\":\"vision_encode\"},\"choices\":[]}\n\n"
	release := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, chunk)
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer up.Close()
	s, ts, chats, alias := chatServer(t, up.URL, "openai")
	defer close(release)
	conv, err := chats.CreateChat(alias)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	body := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]}]}`, conv.ID, alias)
	req, err := http.NewRequestWithContext(ctx, "POST", ts.URL+"/api/chat", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+s.Token)
	req.Header.Set("X-Mako-Request-Id", "vision-stream")
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	buf := make([]byte, len(chunk))
	if _, err = io.ReadFull(resp.Body, buf); err != nil || string(buf) != chunk {
		t.Fatalf("stage chunk not relayed: %v", err)
	}
	poll := apiRequest(t, ts, "GET", "/api/chat/stage?id=vision-stream", s.Token, "")
	defer poll.Body.Close()
	var snap chatStageSnapshot
	if err = json.NewDecoder(poll.Body).Decode(&snap); err != nil || snap.Phase != "vision_encode" {
		t.Fatalf("live phase %q, error %v", snap.Phase, err)
	}
}

func TestChatLocalOllamaFallbackToNative(t *testing.T) {
	// Reserve and immediately close a loopback port so dialing returns ECONNREFUSED deterministically.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closedAddr := ln.Addr().String()
	_ = ln.Close()

	var nativeCalls atomic.Int32
	var leakedAuth atomic.Bool
	var sawThinkingFalse atomic.Bool
	var sawEffort atomic.Value
	blockCancel := make(chan struct{})
	nativeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.Header.Get("Authorization"), "ollama-secret-key") {
			leakedAuth.Store(true)
		}
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(200)
			io.WriteString(w, `{"ok":true}`)
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"object":"list","data":[{"id":"qwen4:35b-a3b-uncensored","supported":true,"vision":true}]}`)
		case "/v1/chat/completions":
			nativeCalls.Add(1)
			var req map[string]any
			_ = json.NewDecoder(r.Body).Decode(&req)
			if v, ok := req["enable_thinking"].(bool); ok && !v {
				sawThinkingFalse.Store(true)
			}
			if e, ok := req["reasoning_effort"].(string); ok && e != "" {
				sawEffort.Store(e)
			}
			w.Header().Set("Content-Type", "text/event-stream")
			if msgs, _ := req["messages"].([]any); len(msgs) > 0 {
				if m0, _ := msgs[0].(map[string]any); m0["content"] == "hold-for-cancel" {
					io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"part\"}}]}\n\n")
					w.(http.Flusher).Flush()
					select {
					case <-r.Context().Done():
					case <-blockCancel:
					}
					return
				}
			}
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"native-ok\"}}]}\n\n")
			io.WriteString(w, "data: [DONE]\n\n")
		default:
			w.WriteHeader(404)
		}
	}))
	defer nativeSrv.Close()
	defer close(blockCancel)

	// Also spin up a live Ollama stub that returns HTTP 500 to verify no duplicate retry to Native.
	var liveOllamaCalls atomic.Int32
	liveOllamaSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		liveOllamaCalls.Add(1)
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"message":"ollama internal error"}}`)
	}))
	defer liveOllamaSrv.Close()

	dir := t.TempDir()
	store, err := OpenStore(dir, testSecrets())
	if err != nil {
		t.Fatal(err)
	}
	ollamaAcct, err := store.SaveAccount(Account{
		Provider: "Ollama",
		Name:     "local",
		Slug:     "local",
		BaseURL:  "http://" + closedAddr + "/v1",
		Protocol: "openai",
		Enabled:  true,
	}, "ollama-secret-key")
	if err != nil {
		t.Fatal(err)
	}
	liveOllamaAcct, err := store.SaveAccount(Account{
		Provider: "Ollama",
		Name:     "live",
		Slug:     "live",
		BaseURL:  liveOllamaSrv.URL + "/v1",
		Protocol: "openai",
		Enabled:  true,
	}, "ollama-live-key")
	if err != nil {
		t.Fatal(err)
	}
	supportedRoute, err := store.SaveRoute(Route{
		AccountID: ollamaAcct.ID,
		Alias:     "ollama/local/qwen4:35b-a3b-uncensored",
		Model:     "qwen4:35b-a3b-uncensored",
		Name:      "Qwen4-35B-A3B 去审查版",
		Enabled:   true,
	})
	if err != nil {
		t.Fatal(err)
	}
	unsupportedRoute, err := store.SaveRoute(Route{
		AccountID: ollamaAcct.ID,
		Alias:     "ollama/local/unsupported:7b",
		Model:     "unsupported:7b",
		Enabled:   true,
	})
	if err != nil {
		t.Fatal(err)
	}
	liveErrRoute, err := store.SaveRoute(Route{
		AccountID: liveOllamaAcct.ID,
		Alias:     "ollama/live/qwen4:35b-a3b-uncensored",
		Model:     "qwen4:35b-a3b-uncensored",
		Enabled:   true,
	})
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

	nm := NewNativeManager()
	nm.SetExternal(true)
	nm.SetBaseURL(nativeSrv.URL)

	s := NewServer(store, activity, "")
	s.Chats = chats
	s.Native = nm
	ts := httptest.NewServer(s)
	s.BaseURL = ts.URL
	defer ts.Close()

	// 1. Streaming fallback on ECONNREFUSED + enable_thinking & reasoning_effort forwarding + auth isolation + restart persistence.
	conv, err := chats.CreateChat(supportedRoute.Alias)
	if err != nil {
		t.Fatal(err)
	}
	badEffortResp := apiRequest(t, ts, "POST", "/api/chat", s.Token, fmt.Sprintf(
		`{"conversation_id":%q,"alias":%q,"reasoning_effort":"invalid","messages":[{"role":"user","content":"hi"}]}`,
		conv.ID, supportedRoute.Alias,
	))
	badEffortResp.Body.Close()
	if badEffortResp.StatusCode != 400 {
		t.Fatalf("expected 400 on invalid reasoning_effort, got %d", badEffortResp.StatusCode)
	}
	body := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"enable_thinking":false,"reasoning_effort":"off","messages":[{"role":"user","content":"hi"}]}`, conv.ID, supportedRoute.Alias)
	resp := apiRequest(t, ts, "POST", "/api/chat", s.Token, body)
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || !strings.Contains(string(raw), "native-ok") {
		t.Fatalf("expected 200 streaming fallback, got %d: %s", resp.StatusCode, string(raw))
	}
	if !sawThinkingFalse.Load() || sawEffort.Load() != "off" {
		t.Fatalf("expected enable_thinking=false and reasoning_effort=off forwarded, got thinking=%v effort=%v",
			sawThinkingFalse.Load(), sawEffort.Load())
	}
	if leakedAuth.Load() {
		t.Fatal("ollama secret leaked to loopback native engine")
	}
	if nativeCalls.Load() != 1 {
		t.Fatalf("expected 1 native call, got %d", nativeCalls.Load())
	}
	reopened, err := OpenChatStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	msgs, err := reopened.ChatMessages(conv.ID)
	if err != nil || len(msgs) != 2 || string(msgs[1].Content) != `"native-ok"` {
		t.Fatalf("expected persisted assistant reply across reopen, got err=%v msgs=%+v", err, msgs)
	}

	// 2. Unsupported model on stopped Ollama returns clear Ollama diagnostic 502.
	conv2, err := chats.CreateChat(unsupportedRoute.Alias)
	if err != nil {
		t.Fatal(err)
	}
	body2 := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv2.ID, unsupportedRoute.Alias)
	resp2 := apiRequest(t, ts, "POST", "/api/chat", s.Token, body2)
	raw2, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != 502 || !strings.Contains(string(raw2), "本机 Ollama 服务") {
		t.Fatalf("expected 502 local ollama diagnostic, got %d: %s", resp2.StatusCode, string(raw2))
	}

	// 3. Live Ollama returning HTTP 500 must NOT duplicate/retry onto Native.
	conv3, err := chats.CreateChat(liveErrRoute.Alias)
	if err != nil {
		t.Fatal(err)
	}
	body3 := fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hi"}]}`, conv3.ID, liveErrRoute.Alias)
	resp3 := apiRequest(t, ts, "POST", "/api/chat", s.Token, body3)
	resp3.Body.Close()
	if resp3.StatusCode != 500 || liveOllamaCalls.Load() != 1 || nativeCalls.Load() != 1 {
		t.Fatalf("expected single live Ollama 500 without native retry, got code=%d ollama=%d native=%d",
			resp3.StatusCode, liveOllamaCalls.Load(), nativeCalls.Load())
	}

	// 4. Client cancellation during fallback streaming aborts cleanly.
	conv4, err := chats.CreateChat(supportedRoute.Alias)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	req4, err := http.NewRequestWithContext(ctx, "POST", ts.URL+"/api/chat", strings.NewReader(
		fmt.Sprintf(`{"conversation_id":%q,"alias":%q,"messages":[{"role":"user","content":"hold-for-cancel"}]}`, conv4.ID, supportedRoute.Alias),
	))
	if err != nil {
		t.Fatal(err)
	}
	req4.Header.Set("Authorization", "Bearer "+s.Token)
	resp4, err := ts.Client().Do(req4)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 32)
	if _, err := resp4.Body.Read(buf); err != nil {
		t.Fatalf("expected initial streamed chunk before cancel: %v", err)
	}
	cancel()
	resp4.Body.Close()
}
