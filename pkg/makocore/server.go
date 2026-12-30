package makocore

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

var Version = "1.0.0"

type Server struct {
	Store          *Store
	Activity       *Activity
	Chats          *ChatStore
	Native         *NativeManager
	Hub            *HubManager
	Updater        *UpdaterManager
	Token          string
	BaseURL        string
	Started        time.Time
	Transport      http.RoundTripper
	Pricing        *Pricing
	PricingWarning string
	UIFS           fs.FS
	chatStages     sync.Map
}

func NewServer(s *Store, a *Activity, base string) *Server {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.MaxIdleConns = 64
	t.MaxIdleConnsPerHost = 16
	t.ResponseHeaderTimeout = 90 * time.Second
	t.TLSHandshakeTimeout = 15 * time.Second
	t.DisableCompression = true
	p, err := OpenPricing(s.dir)
	warning := ""
	if err != nil {
		warning = "单价文件无法读取，费用暂不可估算；请检查 pricing.json"
	}
	nm := NewNativeManager()
	nm.SetDataDir(s.dir)
	hub := NewHubManager(s.dir)
	updater := NewUpdaterManager(s.dir, "")
	srv := &Server{Store: s, Activity: a, Native: nm, Hub: hub, Updater: updater, Token: ID() + ID(), BaseURL: base, Started: time.Now(), Transport: &nativeWakeTransport{base: t, native: nm}, Pricing: p, PricingWarning: warning}
	hub.onComplete = func(modelID, displayName string) error {
		acct, err := srv.ensureNativeAccount()
		if err != nil {
			return err
		}
		_, _, err = srv.Store.ImportModels(acct.ID, []ModelChoice{{ID: modelID, Name: displayName}})
		return err
	}
	return srv
}

func (s *Server) Close() error {
	var firstErr error
	if s.Updater != nil {
		if err := s.Updater.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if s.Hub != nil {
		if err := s.Hub.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if s.Native != nil {
		if err := s.Native.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}
func jsonOut(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}
func problem(w http.ResponseWriter, status int, msg string) {
	jsonOut(w, status, map[string]any{"error": map[string]string{"message": msg, "type": "mako_error"}})
}
func decode(w http.ResponseWriter, r *http.Request, v any) error {
	r.Body = http.MaxBytesReader(w, r.Body, 512<<10)
	d := json.NewDecoder(r.Body)
	if e := d.Decode(v); e != nil {
		return errors.New("配置数据不正确或超过 512 KB")
	}
	if e := d.Decode(new(any)); e != io.EOF {
		return errors.New("配置数据包含额外内容")
	}
	return nil
}
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("X-Frame-Options", "DENY")
	base, _ := url.Parse(s.BaseURL)
	if r.Host != base.Host {
		problem(w, 403, "仅允许通过本机固定地址访问")
		return
	}
	if strings.HasPrefix(r.URL.Path, "/v1/") || r.URL.Path == "/health" {
		if r.Header.Get("Origin") != "" || r.Header.Get("Sec-Fetch-Site") != "" {
			problem(w, 403, "模型接口仅供本机 Agent 调用")
			return
		}
		if r.URL.Path == "/health" && r.Method == "GET" {
			jsonOut(w, 200, map[string]any{"app": "mako", "version": Version, "base_url": s.BaseURL + "/v1"})
			return
		}
		if r.URL.Path == "/v1/models" && r.Method == "GET" {
			s.catalog(w)
			return
		}
		if r.Method == "POST" {
			s.proxy(w, r)
			return
		}
		problem(w, 404, "接口不存在")
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/") {
		if origin := r.Header.Get("Origin"); origin != "" && origin != s.BaseURL {
			problem(w, 403, "来源不受信任")
			return
		}
		token := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		if subtle.ConstantTimeCompare([]byte(token), []byte(s.Token)) != 1 {
			problem(w, 401, "请从 Mako App 打开管理界面")
			return
		}
		s.api(w, r)
		return
	}
	if r.Method != "GET" && r.Method != "HEAD" {
		problem(w, 405, "不支持此方法")
		return
	}
	if s.UIFS == nil {
		problem(w, 404, "当前运行在无头网关模式（Headless），未挂载前端界面")
		return
	}
	w.Header().Set("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
	// embedded files carry no validator headers, so "no-cache" still lets
	// WKWebView serve a stale UI after an app upgrade — never store instead
	w.Header().Set("Cache-Control", "no-store")
	http.FileServer(http.FS(s.UIFS)).ServeHTTP(w, r)
}
func (s *Server) catalog(w http.ResponseWriter) {
	c := s.Store.Snapshot()
	accounts := map[string]Account{}
	for _, a := range c.Accounts {
		accounts[a.ID] = a
	}
	data := []map[string]any{}
	for _, r := range c.Routes {
		a := accounts[r.AccountID]
		if !r.Enabled || !a.Enabled {
			continue
		}
		data = append(data, map[string]any{"id": r.Alias, "object": "model", "owned_by": a.Provider, "name": r.Name, "provider": a.Provider, "project": a.Name, "upstream_model": r.Model, "protocol": a.Protocol})
	}
	jsonOut(w, 200, map[string]any{"object": "list", "data": data})
}
func (s *Server) api(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimPrefix(r.URL.Path, "/api/")
	if path == "state" && r.Method == "GET" {
		events, warning := s.Activity.Snapshot()
		prices := []PriceRule{}
		if s.Pricing != nil {
			prices = s.Pricing.Snapshot()
		}
		appName := strings.TrimSpace(os.Getenv("MAKO_APP_NAME"))
		if appName == "" {
			appName = strings.TrimSpace(os.Getenv("MODELDOCK_APP_NAME"))
		}
		if appName == "" {
			appName = "Mako"
		}
		jsonOut(w, 200, map[string]any{"config": s.Store.Snapshot(), "events": events, "warning": warning, "version": Version, "app_name": appName, "base_url": s.BaseURL, "started_at": s.Started, "providers": ProviderPresets, "prices": prices, "pricing_warning": s.PricingWarning})
		return
	}
	if path == "dashboard" && r.Method == "GET" {
		days, _ := strconv.Atoi(r.URL.Query().Get("days"))
		if days != 1 && days != 7 && days != 30 {
			problem(w, 400, "统计范围请选择今天、7 天或 30 天")
			return
		}
		jsonOut(w, 200, s.Activity.Dashboard(days, r.URL.Query().Get("account_id"), r.URL.Query().Get("alias")))
		return
	}
	if path == "prices" && r.Method == "POST" {
		if s.Pricing == nil {
			problem(w, 503, s.PricingWarning)
			return
		}
		var input struct {
			Alias      string   `json:"alias"`
			Currency   string   `json:"currency"`
			Input      *float64 `json:"input"`
			Output     *float64 `json:"output"`
			CacheRead  *float64 `json:"cache_read"`
			CacheWrite *float64 `json:"cache_write"`
		}
		if err := decode(w, r, &input); err != nil {
			problem(w, 400, err.Error())
			return
		}
		if input.Input == nil || input.Output == nil {
			problem(w, 400, "请填写输入与输出单价，免费模型可填 0")
			return
		}
		for _, route := range s.Store.Snapshot().Routes {
			if route.Alias == input.Alias {
				err := s.Pricing.Save(PriceRule{AccountID: route.AccountID, Model: route.Model, Currency: input.Currency, Input: *input.Input, Output: *input.Output, CacheRead: input.CacheRead, CacheWrite: input.CacheWrite})
				if err != nil {
					problem(w, 400, err.Error())
					return
				}
				jsonOut(w, 200, map[string]bool{"ok": true})
				return
			}
		}
		problem(w, 404, "模型不存在，请刷新后重新选择")
		return
	}
	if strings.HasPrefix(path, "native/") {
		s.handleNativeAPI(w, r, strings.TrimPrefix(path, "native/"))
		return
	}
	if strings.HasPrefix(path, "hub/") {
		s.handleHubAPI(w, r, strings.TrimPrefix(path, "hub/"))
		return
	}
	if strings.HasPrefix(path, "update/") {
		s.handleUpdateAPI(w, r, strings.TrimPrefix(path, "update/"))
		return
	}
	if path == "discover" && r.Method == "POST" {
		var in struct {
			AccountID string `json:"account_id"`
		}
		if e := decode(w, r, &in); e != nil {
			problem(w, 400, e.Error())
			return
		}
		if s.Native != nil {
			for _, acct := range s.Store.Snapshot().Accounts {
				if acct.ID == in.AccountID && s.Native.IsNativeAccount(acct) {
					if err := s.Native.EnsureRunning(r.Context()); err != nil {
						problem(w, 502, err.Error())
						return
					}
					break
				}
			}
		}
		result, e := s.DiscoverModels(r.Context(), in.AccountID)
		if e != nil {
			problem(w, 400, e.Error())
			return
		}
		jsonOut(w, 200, result)
		return
	}
	if path == "import-models" && r.Method == "POST" {
		var in struct {
			AccountID string        `json:"account_id"`
			Models    []ModelChoice `json:"models"`
		}
		if e := decode(w, r, &in); e != nil {
			problem(w, 400, e.Error())
			return
		}
		added, skipped, e := s.Store.ImportModels(in.AccountID, in.Models)
		if e != nil {
			problem(w, 400, e.Error())
			return
		}
		jsonOut(w, 200, map[string]any{"added": added, "skipped": skipped})
		return
	}
	if path == "probe" && r.Method == "POST" {
		var in struct {
			Alias string `json:"alias"`
		}
		if e := decode(w, r, &in); e != nil {
			problem(w, 400, e.Error())
			return
		}
		route, account, _, e := s.Store.Resolve(in.Alias)
		if e != nil {
			problem(w, 400, e.Error())
			return
		}
		endpoint := "/v1/chat/completions"
		payload := map[string]any{"model": route.Alias, "messages": []any{map[string]string{"role": "user", "content": "Reply OK."}}, "max_tokens": 16, "stream": false}
		if account.Protocol == "anthropic" {
			endpoint = "/v1/messages"
		}
		body, _ := json.Marshal(payload)
		probeTimeout := 60 * time.Second
		if s.Native != nil && s.Native.IsNativeAccount(account) {
			probeTimeout = nativeLoadHeaderTimeout
		}
		ctx, cancel := context.WithTimeout(r.Context(), probeTimeout)
		defer cancel()
		request, _ := http.NewRequestWithContext(ctx, "POST", s.BaseURL+endpoint, bytes.NewReader(body))
		request.Header.Set("Content-Type", "application/json")
		client := http.Client{Transport: &http.Transport{Proxy: nil}, CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse }}
		defer client.CloseIdleConnections()
		start := time.Now()
		resp, e := client.Do(request)
		if e != nil {
			problem(w, 502, "测试请求未完成，请检查连接或稍后重试")
			return
		}
		defer resp.Body.Close()
		_, readErr := io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
		jsonOut(w, 200, map[string]any{"ok": resp.StatusCode >= 200 && resp.StatusCode < 300 && readErr == nil, "status": resp.StatusCode, "duration_ms": time.Since(start).Milliseconds()})
		return
	}
	if path == "accounts" && r.Method == "POST" {
		var in struct {
			Account
			Key string `json:"key"`
		}
		if e := decode(w, r, &in); e != nil {
			problem(w, 400, e.Error())
			return
		}
		u, _ := url.Parse(in.BaseURL)
		own, _ := url.Parse(s.BaseURL)
		if u != nil && (u.Hostname() == "localhost" || net.ParseIP(u.Hostname()).IsLoopback()) && u.Port() == own.Port() {
			problem(w, 400, "上游地址不能指向 Mako 自己")
			return
		}
		a, e := s.Store.SaveAccount(in.Account, in.Key)
		if e != nil {
			problem(w, 400, e.Error())
			return
		}
		jsonOut(w, 200, a)
		return
	}
	if path == "routes" && r.Method == "POST" {
		var route Route
		if e := decode(w, r, &route); e != nil {
			problem(w, 400, e.Error())
			return
		}
		v, e := s.Store.SaveRoute(route)
		if e != nil {
			problem(w, 400, e.Error())
			return
		}
		jsonOut(w, 200, v)
		return
	}
	if path == "chats" && r.Method == "GET" {
		if s.Chats == nil {
			problem(w, 503, "聊天存储不可用，请重启 Mako")
			return
		}
		s.chatList(w)
		return
	}
	if path == "chats" && r.Method == "POST" {
		if s.Chats == nil {
			problem(w, 503, "聊天存储不可用，请重启 Mako")
			return
		}
		s.chatCreate(w, r)
		return
	}
	if path == "chat/stage" && r.Method == "GET" {
		s.chatStageGet(w, r)
		return
	}
	if path == "chat" && r.Method == "POST" {
		if s.Chats == nil {
			problem(w, 503, "聊天存储不可用，请重启 Mako")
			return
		}
		s.chatSend(w, r)
		return
	}
	parts := strings.Split(path, "/")
	if len(parts) == 2 && parts[0] == "chats" && r.Method == "PATCH" {
		if s.Chats == nil {
			problem(w, 503, "聊天存储不可用，请重启 Mako")
			return
		}
		s.chatUpdate(w, r, parts[1])
		return
	}
	if len(parts) == 2 && parts[0] == "chats" && r.Method == "DELETE" {
		if s.Chats == nil {
			problem(w, 503, "聊天存储不可用，请重启 Mako")
			return
		}
		s.chatDelete(w, parts[1])
		return
	}
	if len(parts) == 3 && parts[0] == "chats" && parts[2] == "messages" && r.Method == "GET" {
		if s.Chats == nil {
			problem(w, 503, "聊天存储不可用，请重启 Mako")
			return
		}
		s.chatMessages(w, parts[1])
		return
	}
	if len(parts) == 2 && (parts[0] == "accounts" || parts[0] == "routes") && r.Method == "DELETE" {
		if e := s.Store.Delete(parts[0], parts[1]); e != nil {
			problem(w, 400, e.Error())
			return
		}
		jsonOut(w, 200, map[string]bool{"ok": true})
		return
	}
	problem(w, 404, "接口不存在")
}

type tracker struct {
	http.ResponseWriter
	status int
	bytes  int64
	first  time.Time
}

func (t *tracker) Unwrap() http.ResponseWriter { return t.ResponseWriter }
func (t *tracker) WriteHeader(n int) {
	if t.status == 0 {
		t.status = n
	}
	t.ResponseWriter.WriteHeader(n)
}
func (t *tracker) Write(p []byte) (int, error) {
	if t.first.IsZero() {
		t.first = time.Now()
	}
	if t.status == 0 {
		t.WriteHeader(200)
	}
	n, e := t.ResponseWriter.Write(p)
	t.bytes += int64(n)
	return n, e
}
func (s *Server) proxy(w http.ResponseWriter, r *http.Request) {
	allowed := map[string]string{"/v1/chat/completions": "openai", "/v1/responses": "openai", "/v1/embeddings": "openai", "/v1/messages": "anthropic", "/v1/messages/count_tokens": "anthropic"}
	protocol, ok := allowed[r.URL.Path]
	if !ok {
		problem(w, 404, "第一版尚不支持此接口")
		return
	}
	maxBytes := int64(64 << 20)
	maxBytesMsg := "请求过大，最多 64 MB"
	if r.URL.Path == "/v1/embeddings" {
		maxBytes = 16 << 20
		maxBytesMsg = "请求过大，最多 16 MB"
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
	raw, e := io.ReadAll(r.Body)
	if e != nil {
		problem(w, 413, maxBytesMsg)
		return
	}
	var body map[string]json.RawMessage
	if json.Unmarshal(raw, &body) != nil || body == nil {
		problem(w, 400, "请求必须是 JSON 对象")
		return
	}
	var alias string
	if json.Unmarshal(body["model"], &alias) != nil || alias == "" {
		problem(w, 400, "请填写 Mako 模型别名")
		return
	}
	route, account, key, e := s.Store.Resolve(alias)
	if e != nil {
		problem(w, 400, e.Error())
		return
	}
	if (r.URL.Path == "/v1/messages" || r.URL.Path == "/v1/messages/count_tokens") && account.Protocol == "openai" {
		s.proxyAnthropicToOpenAI(w, r, route, account, key, body)
		return
	}
	if protocol != account.Protocol {
		problem(w, 400, "此模型的协议与请求不匹配，第一版不做跨协议转换")
		return
	}
	body["model"], _ = json.Marshal(route.Model)
	rewritten, e := json.Marshal(body)
	if e != nil {
		problem(w, 400, "请求数据不正确")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Minute)
	defer cancel()
	r = r.WithContext(ctx)
	r.Body = io.NopCloser(bytes.NewReader(rewritten))
	r.ContentLength = int64(len(rewritten))
	target, _ := url.Parse(account.BaseURL)
	suffix := strings.TrimPrefix(r.URL.Path, "/v1")
	target.Path = strings.TrimRight(target.Path, "/") + suffix
	target.RawPath = ""
	target.RawQuery = ""
	var stream bool
	json.Unmarshal(body["stream"], &stream)
	start := time.Now()
	tr := &tracker{ResponseWriter: w}
	event := Event{ID: ID(), At: start, AccountID: account.ID, Alias: alias, Provider: account.Provider, Project: account.Name, Model: route.Model, ModelName: route.Name, Endpoint: r.URL.Path, Stream: stream, FirstByteMS: -1}
	var observer *usageObserver
	var price *PriceRule
	if s.Pricing != nil {
		price = s.Pricing.Find(account.ID, route.Model)
	}
	completed := false
	defer func() {
		if observer != nil {
			observer.finish()
			event.Usage = observer.result()
			event.FirstTokenMS = observer.firstToken
			event.Cost = estimateCost(event.Usage, price)
		}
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
	if s.Native != nil && s.Native.IsNativeAccount(account) {
		if err := s.Native.EnsureRunning(ctx); err != nil {
			problem(tr, 502, "原生引擎启动失败："+err.Error())
			completed = true
			return
		}
	}
	proxy := &httputil.ReverseProxy{Transport: s.Transport, FlushInterval: -1, ErrorLog: log.New(io.Discard, "", 0), Rewrite: func(p *httputil.ProxyRequest) {
		p.Out.URL = target
		p.Out.Host = target.Host
		p.Out.Header = make(http.Header)
		for _, name := range []string{"Content-Type", "Accept", "Anthropic-Version", "Anthropic-Beta"} {
			if value := p.In.Header.Get(name); value != "" {
				p.Out.Header.Set(name, value)
			}
		}
		p.Out.Header.Set("Content-Type", "application/json")
		p.Out.Header.Set("Accept-Encoding", "identity")
		if protocol == "anthropic" {
			p.Out.Header.Set("X-Api-Key", key)
			if p.Out.Header.Get("Anthropic-Version") == "" {
				p.Out.Header.Set("Anthropic-Version", "2023-06-01")
			}
		} else {
			p.Out.Header.Set("Authorization", "Bearer "+key)
		}
	}, ModifyResponse: func(resp *http.Response) error {
		observer = newUsageObserver(start, protocol, r.URL.Path, resp.Header.Get("Content-Type"))
		resp.Body = &observedBody{ReadCloser: resp.Body, observer: observer}
		resp.Header.Del("Set-Cookie")
		resp.Header.Del("Access-Control-Allow-Origin")
		resp.Header.Del("Access-Control-Allow-Credentials")
		return nil
	}, ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
		if isLocalOllamaAccount(account, target) && isConnRefused(err) {
			problem(w, 502, "本机 Ollama 服务（"+target.Host+"）未运行，请先启动 Ollama 或改用本机 Metal 模型别名")
			return
		}
		problem(w, 502, "上游连接失败，请检查厂商地址、网络或稍后重试")
	}}
	proxy.ServeHTTP(tr, r)
	completed = true
}
