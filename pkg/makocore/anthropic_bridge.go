package makocore

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

var errAnthropicStreamAbort = errors.New("anthropic upstream stream error")

// Anthropic Messages (/v1/messages & /v1/messages/count_tokens) <-> OpenAI
// Chat Completions protocol bridge for accounts using protocol="openai".
// Native Anthropic accounts continue to pass directly through httputil.ReverseProxy.

type anthropicMessageRequest struct {
	Model         string            `json:"model"`
	System        json.RawMessage   `json:"system,omitempty"`
	Messages      []anthropicMsg    `json:"messages"`
	Tools         []anthropicTool   `json:"tools,omitempty"`
	ToolChoice    json.RawMessage   `json:"tool_choice,omitempty"`
	MaxTokens     int               `json:"max_tokens,omitempty"`
	Temperature   *float64          `json:"temperature,omitempty"`
	TopP          *float64          `json:"top_p,omitempty"`
	StopSequences []string          `json:"stop_sequences,omitempty"`
	Stream        bool              `json:"stream,omitempty"`
	Thinking      *anthropicThink   `json:"thinking,omitempty"`
}

type anthropicThink struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty"`
}

type anthropicMsg struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type anthropicBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	Thinking  string          `json:"thinking,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`
	IsError   bool            `json:"is_error,omitempty"`
	Source    *struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		URL       string `json:"url"`
	} `json:"source,omitempty"`
}

type anthropicTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"input_schema,omitempty"`
}

type openAIBridgeUsage struct {
	PromptTokens        int64 `json:"prompt_tokens"`
	CompletionTokens    int64 `json:"completion_tokens"`
	PromptCacheHit      *int64 `json:"prompt_cache_hit_tokens,omitempty"`
	PromptTokensDetails *struct {
		CachedTokens *int64 `json:"cached_tokens,omitempty"`
	} `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *struct {
		ReasoningTokens *int64 `json:"reasoning_tokens,omitempty"`
	} `json:"completion_tokens_details,omitempty"`
}

func (u *openAIBridgeUsage) cached() int64 {
	if u == nil {
		return 0
	}
	if u.PromptCacheHit != nil && *u.PromptCacheHit > 0 {
		return *u.PromptCacheHit
	}
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens != nil && *u.PromptTokensDetails.CachedTokens > 0 {
		return *u.PromptTokensDetails.CachedTokens
	}
	return 0
}

func (u *openAIBridgeUsage) toActivityUsage() *Usage {
	if u == nil {
		return nil
	}
	out := &Usage{Input: u.PromptTokens, Output: u.CompletionTokens}
	if c := u.cached(); c > 0 && c <= u.PromptTokens {
		out.CacheRead = int64ptr(c)
	}
	if u.CompletionTokensDetails != nil && u.CompletionTokensDetails.ReasoningTokens != nil {
		r := *u.CompletionTokensDetails.ReasoningTokens
		if r >= 0 && r <= u.CompletionTokens {
			out.Reasoning = int64ptr(r)
		}
	}
	return out
}

func (u *openAIBridgeUsage) toAnthropicMap() map[string]any {
	if u == nil {
		return map[string]any{"input_tokens": 0, "output_tokens": 0}
	}
	cached := u.cached()
	inTokens := u.PromptTokens
	if cached > 0 && cached <= inTokens {
		inTokens -= cached
	}
	m := map[string]any{
		"input_tokens":  inTokens,
		"output_tokens": u.CompletionTokens,
	}
	if cached > 0 {
		m["cache_read_input_tokens"] = cached
	}
	return m
}

func extractAnthropicSystem(raw json.RawMessage) string {
	if len(bytes.TrimSpace(raw)) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var blocks []anthropicBlock
	if json.Unmarshal(raw, &blocks) == nil {
		parts := make([]string, 0, len(blocks))
		for _, b := range blocks {
			if b.Text != "" {
				parts = append(parts, b.Text)
			}
		}
		return strings.Join(parts, "\n\n")
	}
	return ""
}

func extractToolResultContent(raw json.RawMessage) string {
	if len(bytes.TrimSpace(raw)) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var blocks []anthropicBlock
	if json.Unmarshal(raw, &blocks) == nil {
		parts := make([]string, 0, len(blocks))
		for _, b := range blocks {
			if b.Text != "" {
				parts = append(parts, b.Text)
			}
		}
		return strings.Join(parts, "\n")
	}
	return string(raw)
}

func translateAnthropicToOpenAI(req *anthropicMessageRequest, upstreamModel string) map[string]any {
	msgs := make([]map[string]any, 0, len(req.Messages)+1)
	if sys := extractAnthropicSystem(req.System); sys != "" {
		msgs = append(msgs, map[string]any{"role": "system", "content": sys})
	}
	for _, m := range req.Messages {
		role := m.Role
		if role == "" {
			role = "user"
		}
		var text string
		if json.Unmarshal(m.Content, &text) == nil {
			msgs = append(msgs, map[string]any{"role": role, "content": text})
			continue
		}
		var blocks []anthropicBlock
		if json.Unmarshal(m.Content, &blocks) != nil {
			msgs = append(msgs, map[string]any{"role": role, "content": ""})
			continue
		}
		if role == "assistant" {
			var textParts []string
			var thinkParts []string
			var toolCalls []map[string]any
			for _, b := range blocks {
				switch b.Type {
				case "text":
					if b.Text != "" {
						textParts = append(textParts, b.Text)
					}
				case "thinking":
					if b.Thinking != "" {
						thinkParts = append(thinkParts, b.Thinking)
					}
				case "tool_use":
					args := "{}"
					if len(bytes.TrimSpace(b.Input)) > 0 {
						args = string(bytes.TrimSpace(b.Input))
					}
					id := b.ID
					if id == "" {
						id = "call_" + ID()[:12]
					}
					toolCalls = append(toolCalls, map[string]any{
						"id":   id,
						"type": "function",
						"function": map[string]any{
							"name":      b.Name,
							"arguments": args,
						},
					})
				}
			}
			msg := map[string]any{"role": "assistant"}
			joinedText := strings.Join(textParts, "")
			if joinedText != "" || len(toolCalls) == 0 {
				msg["content"] = joinedText
			} else {
				msg["content"] = nil
			}
			if len(thinkParts) > 0 {
				msg["reasoning_content"] = strings.Join(thinkParts, "")
			}
			if len(toolCalls) > 0 {
				msg["tool_calls"] = toolCalls
			}
			msgs = append(msgs, msg)
			continue
		}

		// User message may contain tool_result blocks plus text/image blocks.
		var userTexts []string
		var multiParts []map[string]any
		hasImages := false
		for _, b := range blocks {
			switch b.Type {
			case "tool_result":
				msgs = append(msgs, map[string]any{
					"role":         "tool",
					"tool_call_id": b.ToolUseID,
					"content":      extractToolResultContent(b.Content),
				})
			case "text":
				if b.Text != "" {
					userTexts = append(userTexts, b.Text)
					multiParts = append(multiParts, map[string]any{"type": "text", "text": b.Text})
				}
			case "image":
				if b.Source != nil {
					imgURL := ""
					if b.Source.Type == "base64" && b.Source.Data != "" {
						media := b.Source.MediaType
						if media == "" {
							media = "image/png"
						}
						imgURL = "data:" + media + ";base64," + b.Source.Data
					} else if b.Source.Type == "url" && b.Source.URL != "" {
						imgURL = b.Source.URL
					}
					if imgURL != "" {
						hasImages = true
						multiParts = append(multiParts, map[string]any{
							"type":      "image_url",
							"image_url": map[string]any{"url": imgURL},
						})
					}
				}
			}
		}
		if hasImages {
			msgs = append(msgs, map[string]any{"role": "user", "content": multiParts})
		} else if len(userTexts) > 0 {
			msgs = append(msgs, map[string]any{"role": "user", "content": strings.Join(userTexts, "\n")})
		}
	}

	out := map[string]any{
		"model":    upstreamModel,
		"messages": msgs,
		"stream":   req.Stream,
	}
	if req.Stream {
		out["stream_options"] = map[string]any{"include_usage": true}
	}
	if req.MaxTokens > 0 {
		out["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		out["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		out["top_p"] = *req.TopP
	}
	if len(req.StopSequences) > 0 {
		out["stop"] = req.StopSequences
	}
	if req.Thinking != nil && req.Thinking.Type == "disabled" {
		out["enable_thinking"] = false
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			params := any(map[string]any{"type": "object", "properties": map[string]any{}})
			if len(bytes.TrimSpace(t.InputSchema)) > 0 {
				params = t.InputSchema
			}
			fn := map[string]any{
				"name":       t.Name,
				"parameters": params,
			}
			if t.Description != "" {
				fn["description"] = t.Description
			}
			tools = append(tools, map[string]any{"type": "function", "function": fn})
		}
		out["tools"] = tools
	}
	if len(bytes.TrimSpace(req.ToolChoice)) > 0 {
		var tc struct {
			Type string `json:"type"`
			Name string `json:"name"`
		}
		if json.Unmarshal(req.ToolChoice, &tc) == nil {
			switch tc.Type {
			case "auto":
				out["tool_choice"] = "auto"
			case "any":
				out["tool_choice"] = "required"
			case "none":
				out["tool_choice"] = "none"
			case "tool":
				if tc.Name != "" {
					out["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": tc.Name}}
				}
			}
		}
	}
	return out
}

func mapStopReason(reason string) string {
	switch reason {
	case "length":
		return "max_tokens"
	case "tool_calls", "function_call":
		return "tool_use"
	case "stop", "content_filter", "":
		return "end_turn"
	default:
		return "end_turn"
	}
}

func anthropicErrorType(status int) string {
	switch status {
	case 400:
		return "invalid_request_error"
	case 401:
		return "authentication_error"
	case 403:
		return "permission_error"
	case 404:
		return "not_found_error"
	case 429:
		return "rate_limit_error"
	default:
		return "api_error"
	}
}

func writeAnthropicError(w http.ResponseWriter, status int, msg string) {
	jsonOut(w, status, map[string]any{
		"type": "error",
		"error": map[string]string{
			"type":    anthropicErrorType(status),
			"message": msg,
		},
	})
}

func estimateAnthropicInputTokens(req *anthropicMessageRequest) int64 {
	var score float64
	addText := func(s string) {
		for _, r := range s {
			if r >= 0x4E00 && r <= 0x9FFF || r >= 0x3400 && r <= 0x4DBF || r >= 0x3000 && r <= 0x30FF {
				score += 1.0
			} else {
				score += 0.25
			}
		}
	}
	addText(extractAnthropicSystem(req.System))
	for _, m := range req.Messages {
		score += 4
		var s string
		if json.Unmarshal(m.Content, &s) == nil {
			addText(s)
			continue
		}
		var blocks []anthropicBlock
		if json.Unmarshal(m.Content, &blocks) == nil {
			for _, b := range blocks {
				addText(b.Text)
				addText(b.Thinking)
				addText(b.Name)
				addText(string(b.Input))
				addText(extractToolResultContent(b.Content))
			}
		}
	}
	for _, t := range req.Tools {
		score += 8
		addText(t.Name)
		addText(t.Description)
		addText(string(t.InputSchema))
	}
	n := int64(score + 0.999)
	if n < 1 {
		n = 1
	}
	return n
}

func parseToolArguments(raw string) any {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return map[string]any{}
	}
	var v any
	if json.Unmarshal([]byte(trimmed), &v) == nil && v != nil {
		return v
	}
	return map[string]any{"raw": trimmed}
}

func (s *Server) proxyAnthropicToOpenAI(w http.ResponseWriter, r *http.Request, route Route, account Account, key string, body map[string]json.RawMessage) {
	rawReq, err := json.Marshal(body)
	if err != nil {
		writeAnthropicError(w, 400, "请求数据不正确")
		return
	}
	var req anthropicMessageRequest
	if err := json.Unmarshal(rawReq, &req); err != nil {
		writeAnthropicError(w, 400, "Anthropic 请求格式不正确")
		return
	}

	start := time.Now()
	tr := &tracker{ResponseWriter: w}
	var price *PriceRule
	if s.Pricing != nil {
		price = s.Pricing.Find(account.ID, route.Model)
	}
	event := Event{
		ID:          ID(),
		At:          start,
		AccountID:   account.ID,
		Alias:       route.Alias,
		Provider:    account.Provider,
		Project:     account.Name,
		Model:       route.Model,
		ModelName:   route.Name,
		Endpoint:    r.URL.Path,
		Stream:      req.Stream,
		FirstByteMS: -1,
	}

	if r.URL.Path == "/v1/messages/count_tokens" {
		estimate := estimateAnthropicInputTokens(&req)
		jsonOut(tr, 200, map[string]any{"input_tokens": estimate})
		event.Status = tr.status
		event.Bytes = tr.bytes
		event.DurationMS = time.Since(start).Milliseconds()
		if !tr.first.IsZero() {
			event.FirstByteMS = tr.first.Sub(start).Milliseconds()
		}
		event.Outcome = "success"
		s.Activity.Add(event)
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Minute)
	defer cancel()

	var finalUsage *Usage
	var firstTokenMS *int64
	completed := false
	streamErr := false
	defer func() {
		event.Usage = finalUsage
		event.FirstTokenMS = firstTokenMS
		event.Cost = estimateCost(event.Usage, price)
		event.Status = tr.status
		event.Bytes = tr.bytes
		event.DurationMS = time.Since(start).Milliseconds()
		if !tr.first.IsZero() {
			event.FirstByteMS = tr.first.Sub(start).Milliseconds()
		}
		event.Outcome = "success"
		if streamErr || tr.status < 200 || tr.status >= 300 {
			event.Outcome = "error"
		}
		if !streamErr && (ctx.Err() != nil || !completed) {
			event.Outcome = "cancelled"
		}
		s.Activity.Add(event)
	}()

	isNative := s.Native != nil && s.Native.IsNativeAccount(account)
	if isNative {
		if err := s.Native.EnsureRunning(ctx); err != nil {
			writeAnthropicError(tr, 502, "原生引擎启动失败："+err.Error())
			completed = true
			return
		}
	}

	translated := translateAnthropicToOpenAI(&req, route.Model)
	if isNative {
		if req.Thinking != nil && (req.Thinking.Type == "enabled" || req.Thinking.Type == "adaptive") {
			translated["enable_thinking"] = true
		} else {
			translated["enable_thinking"] = false
		}
	}
	payload, err := json.Marshal(translated)
	if err != nil {
		writeAnthropicError(tr, 400, "请求转换失败")
		completed = true
		return
	}

	upstreamURL := strings.TrimRight(account.BaseURL, "/") + "/chat/completions"
	upReq, err := http.NewRequestWithContext(ctx, "POST", upstreamURL, bytes.NewReader(payload))
	if err != nil {
		writeAnthropicError(tr, 500, "上游请求无法构造")
		completed = true
		return
	}
	upReq.Header.Set("Content-Type", "application/json")
	if req.Stream {
		upReq.Header.Set("Accept", "text/event-stream")
	} else {
		upReq.Header.Set("Accept", "application/json")
	}
	upReq.Header.Set("Accept-Encoding", "identity")
	upReq.Header.Set("Authorization", "Bearer "+key)

	resp, err := s.Transport.RoundTrip(upReq)
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		if upURL, uerr := url.Parse(account.BaseURL); uerr == nil && isLocalOllamaAccount(account, upURL) && isConnRefused(err) {
			writeAnthropicError(tr, 502, "本机 Ollama 服务（"+upURL.Host+"）未运行，请先启动 Ollama 或改用本机 Metal 模型别名")
		} else {
			writeAnthropicError(tr, 502, "上游连接失败，请检查厂商地址、网络或稍后重试")
		}
		completed = true
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		writeAnthropicError(tr, resp.StatusCode, upstreamErrorMessage(errBody))
		completed = true
		return
	}

	msgID := "msg_" + ID()

	if !req.Stream {
		rawResp, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			writeAnthropicError(tr, 502, "上游响应读取失败")
			completed = true
			return
		}
		var oaResp struct {
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Message      struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
					ToolCalls        []struct {
						ID       string `json:"id"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
			Usage *openAIBridgeUsage `json:"usage"`
		}
		if err := json.Unmarshal(rawResp, &oaResp); err != nil {
			writeAnthropicError(tr, 502, "上游返回了无法解析的 JSON 响应")
			completed = true
			return
		}
		content := []map[string]any{}
		stopReason := "end_turn"
		if len(oaResp.Choices) > 0 {
			c := oaResp.Choices[0]
			stopReason = mapStopReason(c.FinishReason)
			thinking := c.Message.ReasoningContent
			if thinking == "" {
				thinking = c.Message.Reasoning
			}
			if thinking != "" {
				content = append(content, map[string]any{"type": "thinking", "thinking": thinking})
			}
			if c.Message.Content != "" {
				content = append(content, map[string]any{"type": "text", "text": c.Message.Content})
			}
			for _, tc := range c.Message.ToolCalls {
				tcID := tc.ID
				if tcID == "" {
					tcID = "toolu_" + ID()[:12]
				}
				content = append(content, map[string]any{
					"type":  "tool_use",
					"id":    tcID,
					"name":  tc.Function.Name,
					"input": parseToolArguments(tc.Function.Arguments),
				})
			}
		}
		finalUsage = oaResp.Usage.toActivityUsage()
		jsonOut(tr, 200, map[string]any{
			"id":            msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         route.Alias,
			"content":       content,
			"stop_reason":   stopReason,
			"stop_sequence": nil,
			"usage":         oaResp.Usage.toAnthropicMap(),
		})
		completed = true
		return
	}

	// Streaming SSE translation: OpenAI SSE -> Anthropic SSE
	tr.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	tr.Header().Set("Cache-Control", "no-store")
	tr.Header().Set("X-Accel-Buffering", "no")
	tr.WriteHeader(200)
	rc := http.NewResponseController(tr)

	writeSSE := func(eventName string, data any) error {
		b, err := json.Marshal(data)
		if err != nil {
			return err
		}
		var buf bytes.Buffer
		buf.WriteString("event: ")
		buf.WriteString(eventName)
		buf.WriteString("\ndata: ")
		buf.Write(b)
		buf.WriteString("\n\n")
		if _, err := tr.Write(buf.Bytes()); err != nil {
			return err
		}
		return rc.Flush()
	}

	estimatedInputTokens := estimateAnthropicInputTokens(&req)
	var stagePromptTokens int64
	var emittedDeltas int64
	messageStarted := false

	sendMessageStart := func(inTokens, cachedTokens int64) error {
		if messageStarted {
			return nil
		}
		messageStarted = true
		usageMap := map[string]any{
			"input_tokens":  inTokens,
			"output_tokens": 0,
		}
		if cachedTokens > 0 {
			usageMap["cache_read_input_tokens"] = cachedTokens
		}
		return writeSSE("message_start", map[string]any{
			"type": "message_start",
			"message": map[string]any{
				"id":            msgID,
				"type":          "message",
				"role":          "assistant",
				"content":       []any{},
				"model":         route.Alias,
				"stop_reason":   nil,
				"stop_sequence": nil,
				"usage":         usageMap,
			},
		})
	}

	markFirstToken := func() {
		if firstTokenMS == nil {
			firstTokenMS = int64ptr(time.Since(start).Milliseconds())
		}
	}

	blockIndex := -1
	blockType := ""
	toolBlockByIdx := map[int]int{}
	stopReason := "end_turn"
	var latestUsage *openAIBridgeUsage

	ensureMessageStart := func() error {
		if messageStarted {
			return nil
		}
		if latestUsage != nil && latestUsage.PromptTokens > 0 {
			cached := latestUsage.cached()
			in := latestUsage.PromptTokens
			if cached > 0 && cached <= in {
				in -= cached
			}
			return sendMessageStart(in, cached)
		}
		if stagePromptTokens > 0 {
			return sendMessageStart(stagePromptTokens, 0)
		}
		return sendMessageStart(estimatedInputTokens, 0)
	}

	closeBlock := func() error {
		if blockType == "" {
			return nil
		}
		idx := blockIndex
		blockType = ""
		return writeSSE("content_block_stop", map[string]any{
			"type":  "content_block_stop",
			"index": idx,
		})
	}

	handleChunk := func(data []byte) error {
		var chunk struct {
			Error *struct {
				Message string `json:"message"`
				Type    string `json:"type"`
			} `json:"error"`
			XMakoStage *struct {
				Phase        string `json:"phase"`
				PromptTokens int64  `json:"prompt_tokens"`
			} `json:"x_mako_stage"`
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Delta        struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
					ToolCalls        []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
				Message *struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"message"`
			} `json:"choices"`
			Usage *openAIBridgeUsage `json:"usage"`
		}
		if json.Unmarshal(data, &chunk) != nil {
			return nil
		}
		if chunk.Error != nil && (chunk.Error.Message != "" || chunk.Error.Type != "") {
			msg := strings.TrimSpace(chunk.Error.Message)
			if msg == "" {
				msg = "上游流式响应出错"
			}
			streamErr = true
			_ = writeSSE("error", map[string]any{
				"type": "error",
				"error": map[string]string{
					"type":    "api_error",
					"message": msg,
				},
			})
			return errAnthropicStreamAbort
		}
		if chunk.XMakoStage != nil && chunk.XMakoStage.PromptTokens > 0 {
			stagePromptTokens = chunk.XMakoStage.PromptTokens
			if !messageStarted {
				if err := sendMessageStart(stagePromptTokens, 0); err != nil {
					return err
				}
			}
		}
		if chunk.Usage != nil {
			latestUsage = chunk.Usage
		}
		if len(chunk.Choices) == 0 {
			return nil
		}
		c := chunk.Choices[0]
		thinking := c.Delta.ReasoningContent
		if thinking == "" {
			thinking = c.Delta.Reasoning
		}
		if thinking == "" && c.Message != nil {
			thinking = c.Message.ReasoningContent
		}
		if thinking != "" {
			if err := ensureMessageStart(); err != nil {
				return err
			}
			markFirstToken()
			emittedDeltas++
			if blockType != "thinking" {
				if err := closeBlock(); err != nil {
					return err
				}
				blockIndex++
				blockType = "thinking"
				if err := writeSSE("content_block_start", map[string]any{
					"type":          "content_block_start",
					"index":         blockIndex,
					"content_block": map[string]any{"type": "thinking", "thinking": ""},
				}); err != nil {
					return err
				}
			}
			if err := writeSSE("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": blockIndex,
				"delta": map[string]any{"type": "thinking_delta", "thinking": thinking},
			}); err != nil {
				return err
			}
		}

		text := c.Delta.Content
		if text == "" && c.Message != nil {
			text = c.Message.Content
		}
		if text != "" {
			if err := ensureMessageStart(); err != nil {
				return err
			}
			markFirstToken()
			emittedDeltas++
			if blockType != "text" {
				if err := closeBlock(); err != nil {
					return err
				}
				blockIndex++
				blockType = "text"
				if err := writeSSE("content_block_start", map[string]any{
					"type":          "content_block_start",
					"index":         blockIndex,
					"content_block": map[string]any{"type": "text", "text": ""},
				}); err != nil {
					return err
				}
			}
			if err := writeSSE("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": blockIndex,
				"delta": map[string]any{"type": "text_delta", "text": text},
			}); err != nil {
				return err
			}
		}

		for _, tc := range c.Delta.ToolCalls {
			if err := ensureMessageStart(); err != nil {
				return err
			}
			if tc.Function.Name != "" || tc.Function.Arguments != "" {
				markFirstToken()
				emittedDeltas++
			}
			idx, exists := toolBlockByIdx[tc.Index]
			if !exists {
				if err := closeBlock(); err != nil {
					return err
				}
				blockIndex++
				idx = blockIndex
				blockType = "tool_use"
				toolBlockByIdx[tc.Index] = idx
				tcID := tc.ID
				if tcID == "" {
					tcID = "toolu_" + ID()[:12]
				}
				if err := writeSSE("content_block_start", map[string]any{
					"type":  "content_block_start",
					"index": idx,
					"content_block": map[string]any{
						"type":  "tool_use",
						"id":    tcID,
						"name":  tc.Function.Name,
						"input": map[string]any{},
					},
				}); err != nil {
					return err
				}
			}
			if tc.Function.Arguments != "" {
				if err := writeSSE("content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": idx,
					"delta": map[string]any{"type": "input_json_delta", "partial_json": tc.Function.Arguments},
				}); err != nil {
					return err
				}
			}
		}

		if c.FinishReason != "" {
			stopReason = mapStopReason(c.FinishReason)
		}
		return nil
	}

	isSSE := strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	if !isSSE {
		rawResp, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
		if err != nil {
			return
		}
		if err := handleChunk(rawResp); err != nil {
			return
		}
	} else {
		reader := bufio.NewReaderSize(resp.Body, 32<<10)
		for {
			line, readErr := reader.ReadBytes('\n')
			if len(line) > 0 {
				trimmed := bytes.TrimSpace(line)
				if bytes.HasPrefix(trimmed, []byte("data:")) {
					data := bytes.TrimSpace(bytes.TrimPrefix(trimmed, []byte("data:")))
					if len(data) > 0 && !bytes.Equal(data, []byte("[DONE]")) {
						if err := handleChunk(data); err != nil {
							return
						}
					}
				}
			}
			if readErr != nil {
				if readErr == io.EOF {
					break
				}
				return
			}
		}
	}

	if ctx.Err() != nil {
		return
	}
	if err := ensureMessageStart(); err != nil {
		return
	}
	if err := closeBlock(); err != nil {
		return
	}
	if latestUsage == nil {
		inTok := stagePromptTokens
		if inTok <= 0 {
			inTok = estimatedInputTokens
		}
		latestUsage = &openAIBridgeUsage{
			PromptTokens:     inTok,
			CompletionTokens: emittedDeltas,
		}
	} else if latestUsage.PromptTokens == 0 && stagePromptTokens > 0 {
		latestUsage.PromptTokens = stagePromptTokens
	}
	finalUsage = latestUsage.toActivityUsage()
	if err := writeSSE("message_delta", map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": stopReason, "stop_sequence": nil},
		"usage": latestUsage.toAnthropicMap(),
	}); err != nil {
		return
	}
	if err := writeSSE("message_stop", map[string]any{"type": "message_stop"}); err != nil {
		return
	}
	completed = true
}
