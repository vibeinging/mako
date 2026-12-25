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
	ConversationID string            `json:"conversation_id"`
	Alias          string            `json:"alias"`
	Messages       []chatWireMessage `json:"messages"`
	Retry          bool              `json:"retry,omitempty"`
	Regenerate     bool              `json:"regenerate,omitempty"`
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
	r.Body = http.MaxBytesReader(w, r.Body, 20<<20)
	var in chatRequest
	if e := json.NewDecoder(r.Body).Decode(&in); e != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(e, &tooLarge) {
			problem(w, 413, "对话内容过大，最多 20 MB")
		} else {
			problem(w, 400, "请求数据不正确")
		}
		return
	}
	if in.ConversationID == "" || in.Alias == "" {
		problem(w, 400, "请指定会话与模型")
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
	payload, e := json.Marshal(struct {
		Model    string            `json:"model"`
		Messages []chatWireMessage `json:"messages"`
		Stream   bool              `json:"stream"`
	}{Model: route.Model, Messages: in.Messages, Stream: true})
	if e != nil {
		problem(w, 400, "请求数据不正确")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Minute)
	defer cancel()
	if s.Native != nil && s.Native.IsNativeAccount(account) {
		if err := s.Native.EnsureRunning(ctx); err != nil {
			problem(w, 502, "原生引擎启动失败："+err.Error())
			return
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
	start := time.Now()
	resp, e := s.Transport.RoundTrip(upstream)
	if e != nil {
		problem(w, 502, "上游连接失败，请检查厂商地址、网络或稍后重试")
		return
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
	collector := &chatCollector{sse: strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")}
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
		Choices []struct {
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
	if len(raw) == 0 || len(raw) > 20<<20 {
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
