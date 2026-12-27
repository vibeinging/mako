package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"mako/pkg/makocore"
	"mako/pkg/makovault"
	"mako/ui"
)

func envStr(primary, legacy string) string {
	if v := strings.TrimSpace(os.Getenv(primary)); v != "" {
		return v
	}
	return strings.TrimSpace(os.Getenv(legacy))
}

func envPort(primary, legacy string, fallback int) int {
	if raw := envStr(primary, legacy); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 && n <= 65535 {
			return n
		}
	}
	return fallback
}

func defaultBase() string {
	return fmt.Sprintf("http://127.0.0.1:%d", envPort("MAKO_PORT", "MODELDOCK_PORT", 17321))
}

func main() {
	if e := run(os.Args[1:]); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
func migrateLegacyDataDir(dst, legacy string) {
	if _, err := os.Stat(dst); err == nil {
		return
	}
	if _, err := os.Stat(filepath.Join(legacy, "config.json")); err != nil {
		return
	}
	if err := os.MkdirAll(dst, 0700); err != nil {
		return
	}
	for _, name := range []string{"config.json", "pricing.json", "statistics.json", "activity.jsonl", "chats.db"} {
		srcPath := filepath.Join(legacy, name)
		data, err := os.ReadFile(srcPath)
		if err != nil {
			continue
		}
		_ = os.WriteFile(filepath.Join(dst, name), data, 0600)
	}
}

func dataDir() string {
	if d := envStr("MAKO_DATA_DIR", "MODELDOCK_DATA_DIR"); d != "" {
		return d
	}
	d, e := os.UserConfigDir()
	if e != nil {
		panic(e)
	}
	target := filepath.Join(d, "Mako")
	migrateLegacyDataDir(target, filepath.Join(d, "ModelDock"))
	return target
}
func run(args []string) error {
	if len(args) == 0 || args[0] == "--help" || args[0] == "-h" {
		fmt.Println("Mako " + makocore.Version + "\n\nserve          启动本机服务（支持 --headless 无头网关模式）\nprune          --model <id> [--keep-ratio 0.625] [--standalone] 生成本机精简版\nmodels         列出可用模型（JSON）\nresolve <词语> 查找厂商 / 项目 / 模型，输出接入配置\nconnect        --route <别名> --dir <项目目录> 生成独立配置\nmcp            启动 MCP stdio 服务\nupdate-keygen  生成 Ed25519 更新签名密钥对\nupdate-sign    --zip <path> --version <ver> [--out <manifest.json>] 签名发布包\nversion        查看版本")
		return nil
	}
	switch args[0] {
	case "version":
		fmt.Println(makocore.Version)
		return nil
	case "serve":
		return serve(args[1:])
	case "prune":
		return prune(args[1:])
	case "models":
		v, e := models()
		if e != nil {
			return e
		}
		return output(v)
	case "resolve":
		if len(args) < 2 {
			return errors.New("用法：mako resolve 百炼 项目1 deepseek")
		}
		v, e := resolve(strings.Join(args[1:], " "))
		if e != nil {
			return e
		}
		return output(v)
	case "connect":
		return connect(args[1:])
	case "mcp":
		return mcp()
	case "update-keygen":
		return updateKeygen()
	case "update-sign":
		return updateSign(args[1:])
	default:
		return errors.New("未知命令，运行 mako 查看用法")
	}
}
func prune(args []string) error {
	const usage = "用法：mako prune --model <id> [--keep-ratio 0.625] [--standalone]\n推荐 0.625（高保真平衡）或 0.50（紧凑单一用途）；默认共享原模型词表，使用 --standalone 生成独立文件。"
	if len(args) == 0 || args[0] == "--help" || args[0] == "-h" {
		fmt.Println(usage)
		return nil
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if resolved, e := filepath.EvalSymlinks(exe); e == nil {
		exe = resolved
	}
	binary := filepath.Join(filepath.Dir(exe), "md_prune")
	// Replace the CLI process so cancellation and the native exit status propagate.
	if err := syscall.Exec(binary, append([]string{binary}, args...), os.Environ()); err != nil {
		return fmt.Errorf("%s\n无法启动 md_prune，请确认它与 mako 位于同一目录并可执行：%w", usage, err)
	}
	return nil
}

func output(v any) error { e := json.NewEncoder(os.Stdout); e.SetIndent("", "  "); return e.Encode(v) }
func serve(args []string) error {
	f := flag.NewFlagSet("serve", flag.ContinueOnError)
	parent := f.Int("parent", 0, "父进程 PID")
	port := f.Int("port", envPort("MAKO_PORT", "MODELDOCK_PORT", 17321), "监听端口")
	nativePort := f.Int("native-port", envPort("MAKO_NATIVE_PORT", "MODELDOCK_NATIVE_PORT", 17322), "原生 Metal 引擎端口")
	dirFlag := f.String("data-dir", "", "数据目录")
	appBundle := f.String("app-bundle", "", "当前运行的 Mako.app 路径")
	headless := f.Bool("headless", false, "无头网关模式（不挂载内置 Web 前端）")
	if e := f.Parse(args); e != nil {
		return e
	}
	if *port <= 0 || *port > 65535 || *nativePort <= 0 || *nativePort > 65535 {
		return errors.New("端口必须在 1 到 65535 之间")
	}
	dir := strings.TrimSpace(*dirFlag)
	if dir == "" {
		dir = dataDir()
	}
	s, e := makocore.OpenStore(dir, makovault.New())
	if e != nil {
		return e
	}
	a, e := makocore.OpenActivity(dir, makocore.LegacyEnricher(s.Snapshot()))
	if e != nil {
		return e
	}
	defer a.Flush()
	chats, e := makocore.OpenChatStore(dir)
	if e != nil {
		// A broken chats.db must not take the gateway down; the chat panel
		// reports the storage as unavailable until the file is fixed.
		fmt.Fprintln(os.Stderr, "聊天存储不可用："+e.Error())
		chats = nil
	}
	if chats != nil {
		defer chats.Close()
	}
	listenAddr := fmt.Sprintf("127.0.0.1:%d", *port)
	serviceBase := "http://" + listenAddr
	ln, e := net.Listen("tcp4", listenAddr)
	if e != nil {
		return fmt.Errorf("端口 %d 已占用，请退出已有服务后重试", *port)
	}
	app := makocore.NewServer(s, a, serviceBase)
	if !*headless {
		app.UIFS = ui.WebFS()
	}
	app.Native.SetBaseURL(fmt.Sprintf("http://127.0.0.1:%d", *nativePort))
	if app.Updater != nil {
		if strings.TrimSpace(*appBundle) != "" {
			app.Updater.SetAppBundlePath(*appBundle)
		}
		if *parent > 0 {
			app.Updater.SetParentPID(*parent)
		}
		app.Updater.Start()
	}
	defer app.Close()
	app.Chats = chats
	server := &http.Server{Handler: app, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 90 * time.Second, MaxHeaderBytes: 64 << 10}
	runtimePath := filepath.Join(dir, "runtime.json")
	runtimeMap := map[string]any{"url": serviceBase + "/#session=" + app.Token, "pid": os.Getpid()}
	if *headless {
		runtimeMap["headless"] = true
		runtimeMap["url"] = serviceBase
	}
	runtime, _ := json.Marshal(runtimeMap)
	if e = makocore.WritePrivate(runtimePath, runtime); e != nil {
		ln.Close()
		return e
	}
	defer os.Remove(runtimePath)
	// The one-line handshake is private to the native parent; no provider credentials.
	fmt.Println(string(runtime))
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if *parent > 0 {
		go func() {
			ticker := time.NewTicker(2 * time.Second)
			defer ticker.Stop()
			for {
				select {
				case <-ticker.C:
					if syscall.Kill(*parent, 0) != nil {
						stop()
						return
					}
				case <-ctx.Done():
					return
				}
			}
		}()
	}
	go func() {
		<-ctx.Done()
		shutdown, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		server.Shutdown(shutdown)
	}()
	e = server.Serve(ln)
	if errors.Is(e, http.ErrServerClosed) {
		return nil
	}
	return e
}

type Model struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Provider string `json:"provider"`
	Project  string `json:"project"`
	Upstream string `json:"upstream_model"`
	Protocol string `json:"protocol"`
}

func models() ([]Model, error) {
	client := http.Client{Timeout: 3 * time.Second}
	resp, e := client.Get(defaultBase() + "/v1/models")
	if e != nil {
		return nil, errors.New("Mako 未运行，请先打开 App")
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, errors.New("无法读取模型目录")
	}
	var list struct {
		Data []Model `json:"data"`
	}
	e = json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&list)
	return list.Data, e
}
func connection(m Model) map[string]any {
	b := defaultBase()
	return map[string]any{"base_url": b + "/v1", "api_key": "mako-local", "model": m.ID, "protocol": m.Protocol, "provider": m.Provider, "project": m.Project, "upstream_model": m.Upstream, "anthropic_base_url": b}
}
func resolve(query string) (map[string]any, error) {
	list, e := models()
	if e != nil {
		return nil, e
	}
	terms := strings.Fields(strings.ToLower(strings.TrimSpace(query)))
	if len(terms) == 0 {
		return nil, errors.New("请指定厂商、项目和模型")
	}
	matches := []Model{}
	for _, m := range list {
		if strings.EqualFold(query, m.ID) {
			return connection(m), nil
		}
		hay := strings.ToLower(strings.Join([]string{m.ID, m.Name, m.Provider, m.Project, m.Upstream}, " "))
		ok := true
		for _, term := range terms {
			if !strings.Contains(hay, term) {
				ok = false
				break
			}
		}
		if ok {
			matches = append(matches, m)
		}
	}
	if len(matches) == 1 {
		return connection(matches[0]), nil
	}
	b, _ := json.Marshal(map[string]any{"error": "没有唯一匹配，请补充项目或准确模型别名", "candidates": matches})
	return nil, errors.New(string(b))
}
func connect(args []string) error {
	f := flag.NewFlagSet("connect", flag.ContinueOnError)
	route := f.String("route", "", "准确模型别名")
	dir := f.String("dir", "", "项目路径")
	if e := f.Parse(args); e != nil {
		return e
	}
	if *route == "" || *dir == "" {
		return errors.New("用法：mako connect --route <准确别名> --dir <项目目录>")
	}
	list, e := models()
	if e != nil {
		return e
	}
	var selected *Model
	for i := range list {
		if list[i].ID == *route {
			selected = &list[i]
		}
	}
	if selected == nil {
		return errors.New("模型别名不存在或已停用")
	}
	path, e := filepath.Abs(*dir)
	if e != nil {
		return e
	}
	info, e := os.Stat(path)
	if e != nil || !info.IsDir() {
		return errors.New("项目目录不存在")
	}
	config := connection(*selected)
	blob, _ := json.MarshalIndent(config, "", "  ")
	b := defaultBase()
	env := "OPENAI_BASE_URL=" + b + "/v1\nOPENAI_API_KEY=mako-local\nOPENAI_MODEL=" + selected.ID + "\n"
	if selected.Protocol == "anthropic" {
		env = "ANTHROPIC_BASE_URL=" + b + "\nANTHROPIC_API_KEY=mako-local\nANTHROPIC_MODEL=" + selected.ID + "\n"
	}
	paths := []string{filepath.Join(path, ".env.mako"), filepath.Join(path, "mako.json")}
	for _, p := range paths {
		if _, e = os.Lstat(p); !os.IsNotExist(e) {
			return fmt.Errorf("%s 已存在或不可访问，未修改项目", p)
		}
	}
	written := []string{}
	for i, p := range paths {
		b := []byte(env)
		if i == 1 {
			b = append(blob, '\n')
		}
		file, e := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		created := e == nil
		if e == nil {
			_, e = file.Write(b)
			ce := file.Close()
			if e == nil {
				e = ce
			}
		}
		if e != nil {
			if created {
				os.Remove(p)
			}
			for _, w := range written {
				os.Remove(w)
			}
			return e
		}
		written = append(written, p)
	}
	return output(map[string]any{"files": paths, "connection": config, "next": "让 Agent 按项目自身的配置方式读取 .env.mako 或 mako.json；本命令不会覆盖现有配置。"})
}
func mcp() error {
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 4096), 1<<20)
	enc := json.NewEncoder(os.Stdout)
	for sc.Scan() {
		var req struct {
			JSONRPC string          `json:"jsonrpc"`
			ID      json.RawMessage `json:"id"`
			Method  string          `json:"method"`
			Params  struct {
				Name      string `json:"name"`
				Arguments struct {
					Query string `json:"query"`
				} `json:"arguments"`
			} `json:"params"`
		}
		if e := json.Unmarshal(sc.Bytes(), &req); e != nil {
			enc.Encode(map[string]any{"jsonrpc": "2.0", "id": nil, "error": map[string]any{"code": -32700, "message": "Parse error"}})
			continue
		}
		if len(req.ID) == 0 {
			continue
		}
		response := map[string]any{"jsonrpc": "2.0", "id": req.ID}
		var result any
		var callErr error
		switch req.Method {
		case "initialize":
			result = map[string]any{"protocolVersion": "2024-11-05", "capabilities": map[string]any{"tools": map[string]any{}}, "serverInfo": map[string]string{"name": "mako", "version": makocore.Version}, "instructions": "Personal local model catalog. Resolve provider/project/model to a unique route; never guess when multiple routes match. No real provider keys are exposed."}
		case "ping":
			result = map[string]any{}
		case "tools/list":
			result = map[string]any{"tools": []any{map[string]any{"name": "list_models", "description": "列出本机 Mako 已启用的厂商、项目、模型与准确别名。", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{}}}, map[string]any{"name": "resolve_model", "description": "用空格分隔厂商、项目、模型，返回唯一匹配的本地接入配置；不唯一时返回候选。", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{"query": map[string]string{"type": "string"}}, "required": []string{"query"}}}}}
		case "tools/call":
			var v any
			if req.Params.Name == "list_models" {
				v, callErr = models()
			} else if req.Params.Name == "resolve_model" {
				v, callErr = resolve(req.Params.Arguments.Query)
			} else {
				callErr = errors.New("未知工具")
			}
			if callErr != nil {
				v = map[string]string{"error": callErr.Error()}
			}
			b, _ := json.Marshal(v)
			result = map[string]any{"content": []any{map[string]string{"type": "text", "text": string(b)}}, "isError": callErr != nil}
		default:
			response["error"] = map[string]any{"code": -32601, "message": "Method not found"}
		}
		if result != nil {
			response["result"] = result
		}
		if e := enc.Encode(response); e != nil {
			return e
		}
	}
	return sc.Err()
}

func updateKeygen() error {
	pubHex, privHex, err := makocore.GenerateUpdateKeypair()
	if err != nil {
		return err
	}
	return output(map[string]string{
		"public_key":  pubHex,
		"private_key": privHex,
	})
}

func updateSign(args []string) error {
	f := flag.NewFlagSet("update-sign", flag.ContinueOnError)
	zipPath := f.String("zip", "", "待签名的发布 zip 路径")
	ver := f.String("version", "", "发布版本号（如 0.6.0）")
	outPath := f.String("out", "", "输出 update-manifest.json 路径（默认与 zip 同目录）")
	if err := f.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*zipPath) == "" || strings.TrimSpace(*ver) == "" {
		return errors.New("用法：mako update-sign --zip <path> --version <ver> [--out <manifest.json>]")
	}
	rawKey := strings.TrimSpace(os.Getenv("MAKO_UPDATE_SIGN_KEY"))
	if rawKey == "" {
		return errors.New("请通过环境变量 MAKO_UPDATE_SIGN_KEY 提供 Ed25519 私钥")
	}
	privKey, err := makocore.ParseEd25519PrivateKey(rawKey)
	if err != nil {
		return err
	}
	shaHex, size, err := makocore.HashFileSHA256(*zipPath)
	if err != nil {
		return err
	}
	cleanVer := strings.TrimPrefix(strings.TrimPrefix(strings.TrimSpace(*ver), "v"), "V")
	sig := makocore.SignUpdatePayload(privKey, cleanVer, shaHex, size)
	manifest := makocore.UpdateManifest{
		Version:    cleanVer,
		SHA256:     shaHex,
		Size:       size,
		Ed25519Sig: sig,
	}
	manifestPath := strings.TrimSpace(*outPath)
	if manifestPath == "" {
		manifestPath = filepath.Join(filepath.Dir(*zipPath), "update-manifest.json")
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(manifestPath, append(manifestBytes, '\n'), 0644); err != nil {
		return err
	}
	shaFilePath := *zipPath + ".sha256"
	shaLine := fmt.Sprintf("%s  %s\n", shaHex, filepath.Base(*zipPath))
	if err := os.WriteFile(shaFilePath, []byte(shaLine), 0644); err != nil {
		return err
	}
	return output(map[string]any{
		"manifest": manifestPath,
		"sha256":   shaFilePath,
		"version":  cleanVer,
		"size":     size,
		"digest":   shaHex,
	})
}
