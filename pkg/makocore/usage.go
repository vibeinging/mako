package makocore

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"
	"time"
)

// Usage contains only provider-reported counts. Nil is unknown, never zero.
type Usage struct {
	Input      int64  `json:"input_tokens"`
	Output     int64  `json:"output_tokens"`
	CacheRead  *int64 `json:"cache_read_tokens,omitempty"`
	CacheWrite *int64 `json:"cache_write_tokens,omitempty"`
	Reasoning  *int64 `json:"reasoning_tokens,omitempty"`
}

const observationLimit = 1 << 20

func count(v any) *int64 {
	n, ok := v.(json.Number)
	if !ok {
		return nil
	}
	x, e := n.Int64()
	if e != nil || x < 0 || x > 1e12 {
		return nil
	}
	return &x
}
func object(v any) map[string]any { m, _ := v.(map[string]any); return m }
func chooseCount(a, b any) *int64 {
	if n := count(a); n != nil {
		return n
	}
	return count(b)
}
func value(n *int64) int64 {
	if n == nil {
		return 0
	}
	return *n
}
func int64ptr(n int64) *int64 { return &n }

type usageObserver struct {
	started                                   time.Time
	protocol, endpoint                        string
	sse                                       bool
	line, data, body                          []byte
	droppingLine, droppingEvent, bodyTooLarge bool
	input, output, read, write, reasoning     *int64
	terminal                                  bool
	firstToken                                *int64
}

func newUsageObserver(start time.Time, protocol, endpoint, contentType string) *usageObserver {
	return &usageObserver{started: start, protocol: protocol, endpoint: endpoint, sse: strings.HasPrefix(strings.ToLower(contentType), "text/event-stream")}
}
func (o *usageObserver) feed(p []byte) {
	if !o.sse {
		if !o.bodyTooLarge && len(o.body)+len(p) <= observationLimit {
			o.body = append(o.body, p...)
		} else {
			o.body = nil
			o.bodyTooLarge = true
		}
		return
	}
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		part := p
		if i >= 0 {
			part = p[:i]
		}
		if !o.droppingLine {
			if len(o.line)+len(part) > observationLimit {
				o.line = nil
				o.droppingLine = true
				o.droppingEvent = true
			} else {
				o.line = append(o.line, part...)
			}
		}
		if i < 0 {
			return
		}
		p = p[i+1:]
		if !o.droppingLine {
			o.sseLine(bytes.TrimSuffix(o.line, []byte{'\r'}))
		}
		o.line = o.line[:0]
		o.droppingLine = false
	}
}
func (o *usageObserver) sseLine(line []byte) {
	if len(line) == 0 {
		if !o.droppingEvent && len(o.data) > 0 {
			o.parse(o.data)
		}
		o.data = o.data[:0]
		o.droppingEvent = false
		return
	}
	if !bytes.HasPrefix(line, []byte("data:")) || o.droppingEvent {
		return
	}
	data := bytes.TrimPrefix(line, []byte("data:"))
	data = bytes.TrimPrefix(data, []byte(" "))
	if len(o.data)+len(data)+1 > observationLimit {
		o.data = nil
		o.droppingEvent = true
		return
	}
	if len(o.data) > 0 {
		o.data = append(o.data, '\n')
	}
	o.data = append(o.data, data...)
}
func (o *usageObserver) finish() {
	if o.sse {
		if len(o.line) > 0 && !o.droppingLine {
			o.sseLine(bytes.TrimSuffix(o.line, []byte{'\r'}))
		}
		o.sseLine(nil)
	} else if !o.bodyTooLarge {
		o.parse(o.body)
	}
	o.body = nil
	o.line = nil
	o.data = nil
}
func nonempty(v any) bool { s, _ := v.(string); return s != "" }
func (o *usageObserver) markContent() {
	if o.firstToken == nil && o.sse {
		o.firstToken = int64ptr(time.Since(o.started).Milliseconds())
	}
}
func (o *usageObserver) parse(data []byte) {
	var m map[string]any
	d := json.NewDecoder(bytes.NewReader(data))
	d.UseNumber()
	if d.Decode(&m) != nil || m == nil {
		return
	}
	typ, _ := m["type"].(string)
	if o.sse {
		if list, ok := m["choices"].([]any); ok {
			for _, v := range list {
				delta := object(object(v)["delta"])
				if nonempty(delta["content"]) || nonempty(delta["reasoning_content"]) {
					o.markContent()
				}
				if calls, ok := delta["tool_calls"].([]any); ok {
					for _, c := range calls {
						f := object(object(c)["function"])
						if nonempty(f["name"]) || nonempty(f["arguments"]) {
							o.markContent()
						}
					}
				}
			}
		}
		if typ == "content_block_delta" {
			v := object(m["delta"])
			if nonempty(v["text"]) || nonempty(v["thinking"]) || nonempty(v["partial_json"]) {
				o.markContent()
			}
		}
		if typ == "content_block_start" {
			v := object(m["content_block"])
			if nonempty(v["text"]) || nonempty(v["thinking"]) {
				o.markContent()
			}
		}
		if (typ == "response.output_text.delta" || typ == "response.reasoning_text.delta" || typ == "response.reasoning_summary_text.delta" || typ == "response.function_call_arguments.delta") && nonempty(m["delta"]) {
			o.markContent()
		}
	}
	if o.protocol == "anthropic" {
		u := object(m["usage"])
		if typ == "message_start" {
			u = object(object(m["message"])["usage"])
		}
		if n := count(u["input_tokens"]); n != nil {
			o.input = n
		}
		if n := count(u["output_tokens"]); n != nil {
			o.output = n
		}
		if n := count(u["cache_read_input_tokens"]); n != nil {
			o.read = n
		}
		if n := count(u["cache_creation_input_tokens"]); n != nil {
			o.write = n
		}
		if !o.sse && len(u) > 0 || typ == "message_stop" || typ == "message_delta" && nonempty(object(m["delta"])["stop_reason"]) {
			o.terminal = true
		}
		return
	}
	u := object(m["usage"])
	if typ == "response.completed" || typ == "response.incomplete" || typ == "response.failed" {
		u = object(object(m["response"])["usage"])
	}
	if len(u) == 0 {
		return
	}
	input := chooseCount(u["prompt_tokens"], u["input_tokens"])
	output := chooseCount(u["completion_tokens"], u["output_tokens"])
	if o.endpoint == "/v1/embeddings" && input != nil {
		output = int64ptr(0)
	}
	if input == nil || output == nil {
		return
	}
	o.input = input
	o.output = output
	details := object(u["input_tokens_details"])
	if details == nil {
		details = object(u["prompt_tokens_details"])
	}
	o.read = chooseCount(u["prompt_cache_hit_tokens"], details["cached_tokens"])
	o.write = count(details["cache_write_tokens"])
	outDetails := object(u["output_tokens_details"])
	if outDetails == nil {
		outDetails = object(u["completion_tokens_details"])
	}
	o.reasoning = count(outDetails["reasoning_tokens"])
	if o.endpoint == "/v1/embeddings" {
		o.read = int64ptr(0)
		o.write = int64ptr(0)
	}
	o.terminal = true
}
func (o *usageObserver) result() *Usage {
	if !o.terminal || o.input == nil || o.output == nil {
		return nil
	}
	input := *o.input
	if o.protocol == "anthropic" {
		input += value(o.read) + value(o.write)
	}
	u := &Usage{Input: input, Output: *o.output, CacheRead: o.read, CacheWrite: o.write, Reasoning: o.reasoning}
	if value(u.CacheRead)+value(u.CacheWrite) > u.Input {
		u.CacheRead = nil
		u.CacheWrite = nil
	}
	if value(u.Reasoning) > u.Output {
		u.Reasoning = nil
	}
	return u
}

type observedBody struct {
	io.ReadCloser
	observer *usageObserver
}

func (b *observedBody) Read(p []byte) (int, error) {
	n, e := b.ReadCloser.Read(p)
	if n > 0 {
		b.observer.feed(p[:n])
	}
	return n, e
}
