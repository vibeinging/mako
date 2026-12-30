package makocore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"
)

// Chat panel API: conversation CRUD over SQLite plus /api/chat, which forwards
// an OpenAI-protocol request to the account behind the alias and streams SSE
// back to the browser while collecting the reply for persistence. The browser
// cannot call /v1 directly (that surface rejects Origin), so this is the UI's
// sanctioned path with the same session token as every other /api call.
type chatWireMessage struct {
	Role             string          `json:"role"`
	Content          json.RawMessage `json:"content"`
	ReasoningContent string          `json:"reasoning_content,omitempty"`
}
type chatRequest struct {
	ConversationID  string            `json:"conversation_id"`
	Alias           string            `json:"alias"`
	Messages        []chatWireMessage `json:"messages"`
	Retry           bool              `json:"retry,omitempty"`
	Regenerate      bool              `json:"regenerate,omitempty"`
	EnableThinking  *bool             `json:"enable_thinking,omitempty"`
	ReasoningEffort string            `json:"reasoning_effort,omitempty"`
}

// chatStageSnapshot represents real-time request lifecycle telemetry served
// by GET /api/chat/stage?id=<X-Mako-Request-Id> during engine wake-up,
// connection setup and upstream SSE processing.
type chatStageSnapshot struct {
	Phase          string `json:"phase"`
	Subphase       string `json:"subphase,omitempty"`
	Provider       string `json:"provider,omitempty"`
	LocalEngine    bool   `json:"local_engine,omitempty"`
	ColdLoad       bool   `json:"cold_load,omitempty"`
	ElapsedMS      int64  `json:"elapsed_ms"`
	PromptTokens   int    `json:"prompt_tokens,omitempty"`
	DoneTokens     int    `json:"done_tokens,omitempty"`
	CachedTokens   int    `json:"cached_tokens,omitempty"`
	DoneBytes      uint64 `json:"done_bytes,omitempty"`
	TotalBytes     uint64 `json:"total_bytes,omitempty"`
	ReadBPS        uint64 `json:"read_bps,omitempty"`
	DoneLayers     int    `json:"done_layers,omitempty"`
	TotalLayers    int    `json:"total_layers,omitempty"`
	ExternalVolume bool   `json:"external_volume,omitempty"`
}

type chatStageTracker struct {
	mu      sync.Mutex
	started time.Time
	snap    chatStageSnapshot
}

func newChatStageTracker(initial chatStageSnapshot) *chatStageTracker {
	return &chatStageTracker{started: time.Now(), snap: initial}
}

func (t *chatStageTracker) set(next chatStageSnapshot) {
	if t == nil {
		return
	}
	t.mu.Lock()
	t.snap = next
	t.mu.Unlock()
}

func (t *chatStageTracker) snapshot() chatStageSnapshot {
	if t == nil {
		return chatStageSnapshot{}
	}
	t.mu.Lock()
	out := t.snap
	started := t.started
	t.mu.Unlock()
	out.ElapsedMS = time.Since(started).Milliseconds()
	if out.ElapsedMS < 0 {
		out.ElapsedMS = 0
	}
	return out
}

func (s *Server) chatStageGet(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.URL.Query().Get("id"))
	if id == "" || len(id) > 128 {
		jsonOut(w, 200, chatStageSnapshot{})
		return
	}
	v, ok := s.chatStages.Load(id)
	if !ok {
		jsonOut(w, 200, chatStageSnapshot{})
		return
	}
	tracker, ok := v.(*chatStageTracker)
	if !ok || tracker == nil {
		jsonOut(w, 200, chatStageSnapshot{})
		return
	}
	jsonOut(w, 200, tracker.snapshot())
}

func isLoopbackHostname(host string) bool {
	h := strings.ToLower(strings.TrimSpace(host))
	return h == "127.0.0.1" || h == "localhost" || h == "::1"
}

func isConnRefused(err error) bool {
	return err != nil && errors.Is(err, syscall.ECONNREFUSED)
}

func isLocalOllamaAccount(account Account, target *url.URL) bool {
	if target == nil || !isLoopbackHostname(target.Hostname()) {
		return false
	}
	if target.Port() == "11434" {
		return true
	}
	meta := strings.ToLower(account.Provider + " " + account.Slug + " " + account.PresetID)
	return strings.Contains(meta, "ollama")
}

func isOtherLocalEngineAccount(account Account, target *url.URL) bool {
	if target == nil || !isLoopbackHostname(target.Hostname()) {
		return false
	}
	switch target.Port() {
	case "1234", "8080", "8000", "5000":
		return true
	}
	meta := strings.ToLower(account.Provider + " " + account.Slug + " " + account.PresetID)
	for _, kw := range []string{"lm studio", "lmstudio", "llama", "vllm", "mlx"} {
		if strings.Contains(meta, kw) {
			return true
		}
	}
	return false
}

func normalizeOllamaModelName(name string) string {
	n := strings.ToLower(strings.TrimSpace(name))
	if n == "" {
		return ""
	}
	if !strings.Contains(n, ":") {
		n += ":latest"
	}
	return n
}

func matchOllamaModelName(candidate, target string) bool {
	a := normalizeOllamaModelName(candidate)
	b := normalizeOllamaModelName(target)
	return a != "" && a == b
}

// probeOllamaStage queries local loopback Ollama /api/tags and /api/ps while
// POST /v1/chat/completions waits for cold model load or prefill headers.
// No upstream credentials are ever sent by this probe.
func probeOllamaStage(ctx context.Context, tracker *chatStageTracker, target *url.URL, model string) {
	if tracker == nil || target == nil || !isLoopbackHostname(target.Hostname()) {
		return
	}
	root := target.Scheme + "://" + target.Host
	client := &http.Client{Timeout: 500 * time.Millisecond}

	var tagSize uint64
	tagsFetched := false
	fetchTagSize := func() {
		if tagsFetched {
			return
		}
		tagsFetched = true
		if req, err := http.NewRequestWithContext(ctx, "GET", root+"/api/tags", nil); err == nil {
			if resp, err := client.Do(req); err == nil {
				if resp.StatusCode == 200 {
					var tags struct {
						Models []struct {
							Name  string `json:"name"`
							Model string `json:"model"`
							Size  uint64 `json:"size"`
						} `json:"models"`
					}
					if json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&tags) == nil {
						for _, m := range tags.Models {
							if matchOllamaModelName(m.Name, model) || matchOllamaModelName(m.Model, model) {
								tagSize = m.Size
								break
							}
						}
					}
				}
				resp.Body.Close()
			}
		}
	}

	sawCold := false
	checkPS := func() {
		req, err := http.NewRequestWithContext(ctx, "GET", root+"/api/ps", nil)
		if err != nil {
			return
		}
		resp, err := client.Do(req)
		if err != nil {
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			return
		}
		var ps struct {
			Models []struct {
				Name     string `json:"name"`
				Model    string `json:"model"`
				Size     uint64 `json:"size"`
				SizeVRAM uint64 `json:"size_vram"`
			} `json:"models"`
		}
		if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&ps) != nil {
			return
		}
		for _, m := range ps.Models {
			if matchOllamaModelName(m.Name, model) || matchOllamaModelName(m.Model, model) {
				sz := m.SizeVRAM
				if m.Size > sz {
					sz = m.Size
				}
				if tagSize > sz {
					sz = tagSize
				}
				tracker.set(chatStageSnapshot{
					Phase:       "prefill",
					Subphase:    "ollama_prefill",
					Provider:    "Ollama",
					LocalEngine: true,
					ColdLoad:    sawCold,
					TotalBytes:  sz,
				})
				return
			}
		}
		sawCold = true
		fetchTagSize()
		tracker.set(chatStageSnapshot{
			Phase:       "loading",
			Subphase:    "ollama_load",
			Provider:    "Ollama",
			LocalEngine: true,
			ColdLoad:    true,
			TotalBytes:  tagSize,
		})
	}

	checkPS()
	ticker := time.NewTicker(300 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			checkPS()
		}
	}
}

func (s *Server) chatList(w http.ResponseWriter) {
	chats, e := s.Chats.ListChats()
	if e != nil {
		problem(w, 500, "会话列表读取失败")
		return
	}
	if chats == nil {
		chats = []Conversation{}
	}
	jsonOut(w, 200, map[string]any{"chats": chats})
}
func (s *Server) chatCreate(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Alias string `json:"alias"`
	}
	if e := decode(w, r, &in); e != nil {
		problem(w, 400, e.Error())
		return
	}
	if len(in.Alias) > 200 {
		problem(w, 400, "模型别名过长")
		return
	}
	conv, e := s.Chats.CreateChat(in.Alias)
	if e != nil {
		problem(w, 500, "会话创建失败")
		return
	}
	jsonOut(w, 200, conv)
}
func (s *Server) chatDelete(w http.ResponseWriter, id string) {
	if e := s.Chats.DeleteChat(id); e != nil {
		problem(w, 404, "会话不存在")
		return
	}
	jsonOut(w, 200, map[string]bool{"ok": true})
}
func (s *Server) chatUpdate(w http.ResponseWriter, r *http.Request, id string) {
	var in struct {
		Title *string `json:"title"`
		Alias *string `json:"alias"`
	}
	if e := decode(w, r, &in); e != nil {
		problem(w, 400, e.Error())
		return
	}
	if in.Title == nil && in.Alias == nil {
		problem(w, 400, "没有可更新的内容")
		return
	}
	if in.Title != nil && strings.TrimSpace(*in.Title) == "" {
		problem(w, 400, "对话标题不能为空")
		return
	}
	if in.Alias != nil && len(*in.Alias) > 200 {
		problem(w, 400, "模型别名过长")
		return
	}
	conv, e := s.Chats.UpdateChat(id, in.Title, in.Alias)
	if e != nil {
		problem(w, 404, "会话不存在")
		return
	}
	jsonOut(w, 200, conv)
}
func (s *Server) chatMessages(w http.ResponseWriter, id string) {
	msgs, e := s.Chats.ChatMessages(id)
	if e != nil {
		problem(w, 404, "会话不存在")
		return
	}
	if msgs == nil {
		msgs = []ChatMessage{}
	}
	jsonOut(w, 200, map[string]any{"messages": msgs})
}

func (s *Server) chatSend(w http.ResponseWriter, r *http.Request) {
	// Images ride inside base64 content parts, so the panel needs far more room
	// than the 512 KB management limit.
	r.Body = http.MaxBytesReader(w, r.Body, 64<<20)
	var in chatRequest
	decoder := json.NewDecoder(r.Body)
	decodeErr := decoder.Decode(&in)
	if decodeErr == nil {
		// Consume trailing whitespace through MaxBytesReader, including chunked requests.
		if _, err := decoder.Token(); err != io.EOF {
			decodeErr = err
			if err == nil {
				decodeErr = errors.New("unexpected trailing JSON")
			}
		}
	}
	if decodeErr != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(decodeErr, &tooLarge) {
			problem(w, 413, "对话内容过大，最多 64 MiB")
		} else {
			problem(w, 400, "请求数据不正确")
		}
		return
	}
	if in.ConversationID == "" || in.Alias == "" {
		problem(w, 400, "请指定会话与模型")
		return
	}
	in.ReasoningEffort = strings.TrimSpace(in.ReasoningEffort)
	switch in.ReasoningEffort {
	case "", "off", "low", "high", "xhigh":
	default:
		problem(w, 400, "思考档位不正确")
		return
	}
	if len(in.Messages) == 0 || len(in.Messages) > 200 {
		problem(w, 400, "对话消息数量需在 1 到 200 条之间")
		return
	}
	for _, m := range in.Messages {
		if m.Role != "user" && m.Role != "assistant" {
			problem(w, 400, "消息角色不正确")
			return
		}
		if !validChatContent(m.Content) || !utf8.ValidString(m.ReasoningContent) {
			problem(w, 400, "消息内容不正确")
			return
		}
	}
	last := in.Messages[len(in.Messages)-1]
	if last.Role != "user" {
		problem(w, 400, "最后一条消息必须是用户发言")
		return
	}
	route, account, key, e := s.Store.Resolve(in.Alias)
	if e != nil {
		problem(w, 400, e.Error())
		return
	}
	if account.Protocol != "openai" {
		problem(w, 400, "对话目前仅支持 OpenAI 协议模型，请换用其他路由")
		return
	}
	target, _ := url.Parse(account.BaseURL)
	if target == nil || (target.Scheme != "http" && target.Scheme != "https") {
		problem(w, 400, "上游地址协议不受支持")
		return
	}
	// The user turn lands in history before forwarding; a failed upstream call
	// leaves it visible so the question is not silently lost. On retry/regenerate,
	// reuse the existing user turn (and drop the trailing assistant turn if
	// regenerating) so retrying never duplicates messages in SQLite.
	if in.Retry || in.Regenerate {
		if e = s.Chats.PrepareRetry(in.ConversationID, in.Alias, last.Content, in.Regenerate); e != nil {
			problem(w, 404, "会话不存在")
			return
		}
	} else {
		if _, e = s.Chats.AppendMessage(in.ConversationID, "user", last.Content, ""); e != nil {
			problem(w, 404, "会话不存在")
			return
		}
		if e = s.Chats.TouchChat(in.ConversationID, in.Alias); e != nil {
			problem(w, 500, "会话更新失败")
			return
		}
	}
	marshalPayload := func(includeThinking bool) ([]byte, error) {
		body := struct {
			Model           string            `json:"model"`
			Messages        []chatWireMessage `json:"messages"`
			Stream          bool              `json:"stream"`
			EnableThinking  *bool             `json:"enable_thinking,omitempty"`
			ReasoningEffort string            `json:"reasoning_effort,omitempty"`
		}{Model: route.Model, Messages: in.Messages, Stream: true}
		if includeThinking {
			if in.ReasoningEffort != "" {
				body.ReasoningEffort = in.ReasoningEffort
			}
			if in.EnableThinking != nil {
				body.EnableThinking = in.EnableThinking
			} else if in.ReasoningEffort == "off" {
				f := false
				body.EnableThinking = &f
			}
		}
		return json.Marshal(body)
	}
	isNative := s.Native != nil && s.Native.IsNativeAccount(account)
	payload, e := marshalPayload(isNative)
	if e != nil {
		problem(w, 400, "请求数据不正确")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Minute)
	defer cancel()

	var stageTrack *chatStageTracker
	reqID := strings.TrimSpace(r.Header.Get("X-Mako-Request-Id"))
	if reqID != "" && len(reqID) <= 128 {
		stageTrack = newChatStageTracker(chatStageSnapshot{
			Phase:    "connecting",
			Provider: account.Provider,
		})
		s.chatStages.Store(reqID, stageTrack)
		defer s.chatStages.Delete(reqID)
	}

	if isNative {
		if stageTrack != nil {
			if !s.Native.IsRunning() {
				stageTrack.set(chatStageSnapshot{
					Phase:       "waking",
					Subphase:    "engine_boot",
					Provider:    "Mako Native",
					LocalEngine: true,
					ColdLoad:    true,
				})
			} else {
				stageTrack.set(chatStageSnapshot{
					Phase:       "connecting",
					Subphase:    "native_connect",
					Provider:    "Mako Native",
					LocalEngine: true,
				})
			}
		}
		if err := s.Native.EnsureRunning(ctx); err != nil {
			problem(w, 502, "原生引擎启动失败："+err.Error())
			return
		}
		if stageTrack != nil {
			stageTrack.set(chatStageSnapshot{
				Phase:       "connecting",
				Subphase:    "native_connect",
				Provider:    "Mako Native",
				LocalEngine: true,
			})
		}
	}
	upstream, e := http.NewRequestWithContext(ctx, "POST", strings.TrimRight(account.BaseURL, "/")+"/chat/completions", bytes.NewReader(payload))
	if e != nil {
		problem(w, 500, "请求无法构造")
		return
	}
	upstream.Header.Set("Content-Type", "application/json")
	upstream.Header.Set("Accept", "text/event-stream")
	upstream.Header.Set("Accept-Encoding", "identity")
	upstream.Header.Set("Authorization", "Bearer "+key)

	probeCtx, stopProbe := context.WithCancel(ctx)
	defer stopProbe()
	if stageTrack != nil && !isNative {
		if isLocalOllamaAccount(account, target) {
			stageTrack.set(chatStageSnapshot{
				Phase:       "connecting",
				Subphase:    "local_connect",
				Provider:    "Ollama",
				LocalEngine: true,
			})
			go probeOllamaStage(probeCtx, stageTrack, target, route.Model)
		} else if isOtherLocalEngineAccount(account, target) {
			stageTrack.set(chatStageSnapshot{
				Phase:       "connecting",
				Subphase:    "local_connect",
				Provider:    account.Provider,
				LocalEngine: true,
			})
			go func(prov string) {
				timer := time.NewTimer(1200 * time.Millisecond)
				defer timer.Stop()
				select {
				case <-probeCtx.Done():
					return
				case <-timer.C:
					stageTrack.set(chatStageSnapshot{
						Phase:       "loading",
						Subphase:    "local_load",
						Provider:    prov,
						LocalEngine: true,
						ColdLoad:    true,
					})
				}
			}(account.Provider)
		} else {
			stageTrack.set(chatStageSnapshot{
				Phase:    "connecting",
				Subphase: "remote_connect",
				Provider: account.Provider,
			})
			go func(prov string) {
				timer := time.NewTimer(1200 * time.Millisecond)
				defer timer.Stop()
				select {
				case <-probeCtx.Done():
					return
				case <-timer.C:
					stageTrack.set(chatStageSnapshot{
						Phase:    "waiting",
						Subphase: "upstream_wait",
						Provider: prov,
					})
				}
			}(account.Provider)
		}
	}

	start := time.Now()
	resp, e := s.Transport.RoundTrip(upstream)
	stopProbe()
	if e != nil && !isNative && isLocalOllamaAccount(account, target) && isConnRefused(e) && ctx.Err() == nil {
		if s.Native != nil && s.Native.SupportsModel(ctx, route.Model) {
			isNative = true
			if stageTrack != nil {
				stageTrack.set(chatStageSnapshot{
					Phase:       "connecting",
					Subphase:    "native_connect",
					Provider:    "Mako Native",
					LocalEngine: true,
					ColdLoad:    true,
				})
			}
			nativePayload, perr := marshalPayload(true)
			if perr != nil {
				nativePayload = payload
			}
			nativeReq, nerr := http.NewRequestWithContext(ctx, "POST", s.Native.BaseURL()+"/v1/chat/completions", bytes.NewReader(nativePayload))
			if nerr == nil {
				nativeReq.Header.Set("Content-Type", "application/json")
				nativeReq.Header.Set("Accept", "text/event-stream")
				nativeReq.Header.Set("Accept-Encoding", "identity")
				// Auth isolation: never forward external account keys to loopback Native engine.
				resp, e = s.Transport.RoundTrip(nativeReq)
			}
		}
	}
	if e != nil {
		if ctx.Err() != nil {
			return
		}
		if isLocalOllamaAccount(account, target) && isConnRefused(e) {
			problem(w, 502, "本机 Ollama 服务（"+target.Host+"）未运行，且内置 Metal 引擎暂不支持该模型；请先启动 Ollama 后重试")
			return
		}
		if isNative {
			problem(w, 502, "本机 Metal 推理引擎连接失败，请稍后重试")
			return
		}
		problem(w, 502, "上游连接失败，请检查厂商地址、网络或稍后重试")
		return
	}
	if stageTrack != nil {
		prev := stageTrack.snapshot()
		stageTrack.set(chatStageSnapshot{
			Phase:       "waiting",
			Subphase:    "stream_open",
			Provider:    account.Provider,
			LocalEngine: isNative || isLocalOllamaAccount(account, target) || isOtherLocalEngineAccount(account, target),
			ColdLoad:    prev.ColdLoad,
		})
	}
	defer resp.Body.Close()
	tr := &tracker{ResponseWriter: w}
	observer := newUsageObserver(start, "openai", "/v1/chat/completions", resp.Header.Get("Content-Type"))
	resp.Body = &observedBody{ReadCloser: resp.Body, observer: observer}
	var price *PriceRule
	if s.Pricing != nil {
		price = s.Pricing.Find(account.ID, route.Model)
	}
	event := Event{ID: ID(), At: start, AccountID: account.ID, Alias: in.Alias, Provider: account.Provider, Project: account.Name, Model: route.Model, ModelName: route.Name, Endpoint: "/api/chat", Stream: true, FirstByteMS: -1}
	completed := false
	defer func() {
		observer.finish()
		event.Usage = observer.result()
		event.FirstTokenMS = observer.firstToken
		event.Cost = estimateCost(event.Usage, price)
		event.Status = tr.status
		event.Bytes = tr.bytes
		event.DurationMS = time.Since(start).Milliseconds()
		if !tr.first.IsZero() {
			event.FirstByteMS = tr.first.Sub(start).Milliseconds()
		}
		event.Outcome = "success"
		if tr.status < 200 || tr.status >= 300 {
			event.Outcome = "error"
		}
		if ctx.Err() != nil || !completed {
			event.Outcome = "cancelled"
		}
		s.Activity.Add(event)
	}()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		observer.finish()
		message := upstreamErrorMessage(body)
		log.Printf("chat upstream error alias=%s status=%d", in.Alias, resp.StatusCode)
		problem(tr, resp.StatusCode, message)
		completed = true
		return
	}
	tr.Header().Set("Content-Type", firstNonEmpty(resp.Header.Get("Content-Type"), "application/json"))
	tr.Header().Set("Cache-Control", "no-store")
	tr.Header().Set("X-Accel-Buffering", "no")
	tr.WriteHeader(200)
	rc := http.NewResponseController(tr)
	_ = rc.Flush()
	collector := &chatCollector{stage: stageTrack, sse: strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")}
	buf := make([]byte, 32<<10)
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			collector.feed(chunk)
			if _, writeErr := tr.Write(chunk); writeErr != nil {
				break
			}
			if e = rc.Flush(); e != nil {
				break
			}
		}
		if readErr != nil {
			break
		}
	}
	collector.finish()
	completed = true
	text := ensureUTF8(collector.text.String())
	reasoning := ensureUTF8(collector.reasoning.String())
	if text != "" || reasoning != "" {
		stored, e := json.Marshal(text)
		if e == nil {
			s.Chats.AppendMessage(in.ConversationID, "assistant", json.RawMessage(stored), reasoning)
		}
	}
}

// chatCollector mirrors usageObserver's line handling but accumulates the
// assistant reply itself so the finished turn can be persisted server-side.
type chatCollector struct {
	stage        *chatStageTracker
	line         []byte
	body         []byte
	bodyTooLarge bool
	text         strings.Builder
	reasoning    strings.Builder
	sse          bool
}

func (c *chatCollector) feed(p []byte) {
	if !c.sse {
		if !c.bodyTooLarge && len(c.body)+len(p) <= 8<<20 {
			c.body = append(c.body, p...)
		} else {
			c.body = nil
			c.bodyTooLarge = true
		}
		return
	}
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		if i < 0 {
			c.line = append(c.line, p...)
			return
		}
		c.line = append(c.line, p[:i]...)
		p = p[i+1:]
		c.handleLine(c.line)
		c.line = c.line[:0]
	}
}
func (c *chatCollector) handleLine(raw []byte) {
	line := bytes.TrimSuffix(raw, []byte{'\r'})
	if !bytes.HasPrefix(line, []byte("data:")) {
		return
	}
	data := bytes.TrimSpace(bytes.TrimPrefix(line, []byte("data:")))
	if len(data) == 0 || bytes.Equal(data, []byte("[DONE]")) {
		return
	}
	var ev struct {
		Stage       json.RawMessage `json:"x_mako_stage"`
		LegacyStage json.RawMessage `json:"x_modeldock_stage"`
		Choices     []struct {
			Delta struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
			} `json:"delta"`
			Message *struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &ev) != nil {
		return
	}
	rawStage := ev.Stage
	if rawStage == nil {
		rawStage = ev.LegacyStage
	}
	var stage chatStageSnapshot
	if c.stage != nil && len(rawStage) != 0 && json.Unmarshal(rawStage, &stage) == nil {
		switch stage.Phase {
		case "queued", "loading", "vision_encode", "prefill":
			prev := c.stage.snapshot()
			stage.Provider, stage.LocalEngine = prev.Provider, prev.LocalEngine
			stage.ColdLoad = prev.ColdLoad || stage.Phase == "loading"
			c.stage.set(stage)
		}
	}
	for i := range ev.Choices {
		c.text.WriteString(ev.Choices[i].Delta.Content)
		c.reasoning.WriteString(ev.Choices[i].Delta.ReasoningContent)
		c.reasoning.WriteString(ev.Choices[i].Delta.Reasoning)
		if ev.Choices[i].Message != nil {
			c.text.WriteString(ev.Choices[i].Message.Content)
			c.reasoning.WriteString(ev.Choices[i].Message.ReasoningContent)
		}
	}
}
func (c *chatCollector) finish() {
	if len(c.line) > 0 {
		c.handleLine(c.line)
		c.line = nil
	}
	if !c.sse && !c.bodyTooLarge {
		var ev struct {
			Choices []struct {
				Message *struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if json.Unmarshal(c.body, &ev) == nil {
			for i := range ev.Choices {
				if ev.Choices[i].Message != nil {
					c.text.WriteString(ev.Choices[i].Message.Content)
					c.reasoning.WriteString(ev.Choices[i].Message.ReasoningContent)
				}
			}
		}
	}
	c.body = nil
}

func validChatContent(raw json.RawMessage) bool {
	if len(raw) == 0 || len(raw) > 64<<20 {
		return false
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return utf8.ValidString(text)
	}
	var parts []map[string]json.RawMessage
	if json.Unmarshal(raw, &parts) != nil || len(parts) == 0 || len(parts) > 16 {
		return false
	}
	images := 0
	for _, p := range parts {
		var kind string
		if json.Unmarshal(p["type"], &kind) != nil {
			return false
		}
		if kind == "image_url" {
			images++
			var url struct {
				URL string `json:"url"`
			}
			if json.Unmarshal(p["image_url"], &url) != nil || !strings.HasPrefix(url.URL, "data:image/") {
				return false
			}
			continue
		}
		if kind != "text" {
			return false
		}
		var piece string
		if json.Unmarshal(p["text"], &piece) != nil || !utf8.ValidString(piece) {
			return false
		}
	}
	return images <= 8
}
func upstreamErrorMessage(body []byte) string {
	var wrapped struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
		Message string `json:"message"`
	}
	if json.Unmarshal(body, &wrapped) == nil {
		if wrapped.Error.Message != "" {
			return truncateRunes(wrapped.Error.Message, 500)
		}
		if wrapped.Message != "" {
			return truncateRunes(wrapped.Message, 500)
		}
	}
	return "上游返回错误"
}
func truncateRunes(s string, n int) string {
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}
	return string(runes[:n]) + "…"
}
func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}
