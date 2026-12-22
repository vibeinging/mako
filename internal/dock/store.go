package dock

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"unicode/utf8"
)

type Secrets interface {
	Encrypt(string) (string, error)
	Decrypt(string) (string, error)
}
type Account struct {
	ID       string `json:"id"`
	Provider string `json:"provider"`
	PresetID string `json:"preset_id,omitempty"`
	Name     string `json:"name"`
	Slug     string `json:"slug"`
	BaseURL  string `json:"base_url"`
	Protocol string `json:"protocol"`
	Enabled  bool   `json:"enabled"`
	Secret   string `json:"encrypted_key,omitempty"`
	HasKey   bool   `json:"has_key"`
}
type Route struct {
	ID        string `json:"id"`
	AccountID string `json:"account_id"`
	Alias     string `json:"alias"`
	Model     string `json:"model"`
	Name      string `json:"name"`
	Enabled   bool   `json:"enabled"`
}
type Config struct {
	Version  int       `json:"version"`
	Accounts []Account `json:"accounts"`
	Routes   []Route   `json:"routes"`
}
type Store struct {
	mu      sync.RWMutex
	cfg     Config
	dir     string
	secrets Secrets
}

func ID() string {
	b := make([]byte, 12)
	if _, e := rand.Read(b); e != nil {
		panic(e)
	}
	return hex.EncodeToString(b)
}
func OpenStore(dir string, secrets Secrets) (*Store, error) {
	if e := os.MkdirAll(dir, 0700); e != nil {
		return nil, e
	}
	if e := os.Chmod(dir, 0700); e != nil {
		return nil, e
	}
	s := &Store{dir: dir, secrets: secrets, cfg: Config{Version: 1, Accounts: []Account{}, Routes: []Route{}}}
	b, e := os.ReadFile(filepath.Join(dir, "config.json"))
	if e == nil {
		if e = json.Unmarshal(b, &s.cfg); e != nil {
			return nil, fmt.Errorf("配置损坏，保留原文件：%w", e)
		}
		if s.cfg.Version != 1 {
			return nil, errors.New("不支持此配置版本")
		}
		if e = os.Chmod(filepath.Join(dir, "config.json"), 0600); e != nil {
			return nil, e
		}
	} else if !os.IsNotExist(e) {
		return nil, e
	}
	return s, nil
}
func (s *Store) clone() Config {
	c := s.cfg
	c.Accounts = append([]Account{}, c.Accounts...)
	c.Routes = append([]Route{}, c.Routes...)
	return c
}
func (s *Store) Snapshot() Config {
	s.mu.RLock()
	defer s.mu.RUnlock()
	c := s.clone()
	for i := range c.Accounts {
		c.Accounts[i].HasKey = c.Accounts[i].Secret != ""
		c.Accounts[i].Secret = ""
	}
	return c
}
func WritePrivate(path string, b []byte) error {
	f, e := os.CreateTemp(filepath.Dir(path), ".modeldock-*")
	if e != nil {
		return e
	}
	name := f.Name()
	defer os.Remove(name)
	if e = f.Chmod(0600); e == nil {
		_, e = f.Write(b)
	}
	if e == nil {
		e = f.Sync()
	}
	closeErr := f.Close()
	if e == nil {
		e = closeErr
	}
	if e != nil {
		return e
	}
	return os.Rename(name, path)
}
func (s *Store) commit(c Config) error {
	b, e := json.MarshalIndent(c, "", "  ")
	if e != nil {
		return e
	}
	if e = WritePrivate(filepath.Join(s.dir, "config.json"), b); e != nil {
		return e
	}
	s.cfg = c
	return nil
}

var slugRE = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,47}$`)
var slugSeparatorRE = regexp.MustCompile(`[^a-z0-9_-]+`)
var aliasRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_./:-]{0,199}$`)

func ValidateURL(raw string) error {
	u, e := url.Parse(raw)
	if e != nil || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return errors.New("Base URL 必须是完整地址，不能包含密码、查询参数或片段")
	}
	ip := net.ParseIP(u.Hostname())
	local := u.Hostname() == "localhost" || (ip != nil && ip.IsLoopback())
	if u.Scheme != "https" && !(u.Scheme == "http" && local) {
		return errors.New("远端厂商必须使用 HTTPS；HTTP 仅允许本机服务")
	}
	return nil
}
func (s *Store) SaveAccount(a Account, key string) (Account, error) {
	a.Secret = "" // Ciphertext is accepted only from the stored configuration.
	a.Name = strings.TrimSpace(a.Name)
	a.Provider = strings.TrimSpace(a.Provider)
	a.PresetID = strings.TrimSpace(a.PresetID)
	if len(a.PresetID) > 80 {
		return a, errors.New("厂商模板标识过长")
	}
	autoSlug := strings.TrimSpace(a.Slug) == ""
	a.Slug = strings.ToLower(strings.TrimSpace(a.Slug))
	a.BaseURL = strings.TrimRight(strings.TrimSpace(a.BaseURL), "/")
	if a.Name == "" || a.Provider == "" || utf8.RuneCountInString(a.Name) > 100 || utf8.RuneCountInString(a.Provider) > 80 {
		return a, errors.New("填写厂商和连接名称（最长 100 字符）")
	}
	if !autoSlug && !slugRE.MatchString(a.Slug) {
		return a, errors.New("模型别名前缀请使用字母、数字、短横线或下划线，最长 48 字符；也可留空自动生成")
	}
	if a.Protocol != "openai" && a.Protocol != "anthropic" {
		return a, errors.New("选择支持的接口协议")
	}
	if e := ValidateURL(a.BaseURL); e != nil {
		return a, e
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.clone()
	if autoSlug {
		for _, v := range c.Accounts {
			if a.ID != "" && v.ID == a.ID {
				a.Slug = v.Slug
				break
			}
		}
		if a.Slug == "" {
			stem := strings.Trim(slugSeparatorRE.ReplaceAllString(strings.ToLower(a.Name), "-"), "-_")
			if stem == "" {
				stem = "project"
			} else if stem[0] >= '0' && stem[0] <= '9' {
				stem = "project-" + stem
			}
			if len(stem) > 40 {
				stem = stem[:40]
			}
			a.Slug = stem
			for suffix := 2; ; suffix++ {
				collision := false
				for _, v := range c.Accounts {
					if v.ID != a.ID && v.Provider == a.Provider && v.Slug == a.Slug {
						collision = true
						break
					}
				}
				if !collision {
					break
				}
				a.Slug = fmt.Sprintf("%s-%d", stem, suffix)
			}
		}
	}
	index := -1
	for i, v := range c.Accounts {
		if v.ID == a.ID && a.ID != "" {
			index = i
			a.Secret = v.Secret
		}
		if v.ID != a.ID && v.Provider == a.Provider && v.Slug == a.Slug {
			return a, errors.New("此厂商的模型别名前缀已存在，请换一个或留空自动生成")
		}
	}
	if a.ID != "" && index < 0 {
		return a, errors.New("项目不存在，请刷新后重试")
	}
	if strings.TrimSpace(key) != "" {
		if len(key) > 8192 || strings.ContainsAny(key, "\r\n") {
			return a, errors.New("Key 格式不正确")
		}
		sealed, e := s.secrets.Encrypt(strings.TrimSpace(key))
		if e != nil {
			return a, e
		}
		a.Secret = sealed
	}
	if a.Secret == "" {
		return a, errors.New("请填写 API Key；本机无鉴权服务可使用 local 占位值")
	}
	a.HasKey = true
	if index < 0 {
		a.ID = ID()
		c.Accounts = append(c.Accounts, a)
	} else {
		c.Accounts[index] = a
	}
	if e := s.commit(c); e != nil {
		return a, e
	}
	a.Secret = ""
	return a, nil
}
func (s *Store) SaveRoute(r Route) (Route, error) {
	r.Alias = strings.TrimSpace(r.Alias)
	r.Model = strings.TrimSpace(r.Model)
	r.Name = strings.TrimSpace(r.Name)
	if !aliasRE.MatchString(r.Alias) || strings.Contains(r.Alias, "..") || strings.Contains(r.Alias, "//") {
		return r, errors.New("模型别名使用字母、数字、斜线或短横线，最长 200 字符")
	}
	if r.Model == "" || len(r.Model) > 200 || strings.ContainsAny(r.Model, "\r\n") {
		return r, errors.New("填写厂商的准确模型 ID")
	}
	if r.Name == "" {
		r.Name = r.Model
	}
	if utf8.RuneCountInString(r.Name) > 100 {
		return r, errors.New("模型显示名称过长")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.clone()
	found := false
	for _, a := range c.Accounts {
		if a.ID == r.AccountID {
			found = true
		}
	}
	if !found {
		return r, errors.New("先添加厂商项目")
	}
	index := -1
	for i, v := range c.Routes {
		if v.ID == r.ID && r.ID != "" {
			index = i
		}
		if v.ID != r.ID && v.Alias == r.Alias {
			return r, errors.New("此模型别名已存在")
		}
	}
	if r.ID != "" && index < 0 {
		return r, errors.New("模型不存在，请刷新后重试")
	}
	if index < 0 {
		r.ID = ID()
		c.Routes = append(c.Routes, r)
	} else {
		c.Routes[index] = r
	}
	return r, s.commit(c)
}

func (s *Store) AccountCredentials(id string) (Account, string, error) {
	s.mu.RLock()
	var account Account
	for _, a := range s.cfg.Accounts {
		if a.ID == id {
			account = a
			break
		}
	}
	s.mu.RUnlock()
	if account.ID == "" {
		return account, "", errors.New("连接不存在，请刷新后重试")
	}
	secret, e := s.secrets.Decrypt(account.Secret)
	account.Secret = ""
	return account, secret, e
}
func (s *Store) Delete(kind, id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.clone()
	found := false
	if kind == "accounts" {
		accounts := []Account{}
		for _, a := range c.Accounts {
			if a.ID == id {
				found = true
			} else {
				accounts = append(accounts, a)
			}
		}
		c.Accounts = accounts
	}
	routes := []Route{}
	for _, r := range c.Routes {
		if (kind == "routes" && r.ID == id) || (kind == "accounts" && r.AccountID == id) {
			found = true
		} else {
			routes = append(routes, r)
		}
	}
	c.Routes = routes
	if !found {
		return errors.New("记录不存在")
	}
	return s.commit(c)
}
func (s *Store) Resolve(alias string) (Route, Account, string, error) {
	s.mu.RLock()
	var route Route
	var account Account
	for _, r := range s.cfg.Routes {
		if r.Alias == alias && r.Enabled {
			route = r
			break
		}
	}
	for _, a := range s.cfg.Accounts {
		if a.ID == route.AccountID && a.Enabled {
			account = a
			break
		}
	}
	s.mu.RUnlock()
	if route.ID == "" || account.ID == "" {
		return route, account, "", errors.New("模型不存在或已停用，请查询 /v1/models")
	}
	key, e := s.secrets.Decrypt(account.Secret)
	account.Secret = ""
	return route, account, key, e
}
