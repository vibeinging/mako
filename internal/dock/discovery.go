package dock

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	"modeldock/ui"
)

type ModelChoice struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}
type Discovery struct {
	Data     []ModelChoice `json:"data"`
	Complete bool          `json:"complete"`
	Warning  string        `json:"warning,omitempty"`
}

func modelListURL(a Account) (*url.URL, bool) {
	u, _ := url.Parse(a.BaseURL)
	host := strings.ToLower(u.Hostname())
	dashscope := (host == "dashscope.aliyuncs.com" || host == "dashscope-intl.aliyuncs.com" || host == "cn-hongkong.dashscope.aliyuncs.com" || strings.HasSuffix(host, ".maas.aliyuncs.com")) && strings.HasSuffix(u.Path, "/compatible-mode/v1")
	if dashscope {
		u.Path = strings.TrimSuffix(u.Path, "/compatible-mode/v1") + "/api/v1/models"
	} else {
		u.Path = strings.TrimRight(u.Path, "/") + "/models"
	}
	u.RawPath = ""
	u.RawQuery = ""
	return u, dashscope
}

func (s *Server) DiscoverModels(ctx context.Context, accountID string) (Discovery, error) {
	result := Discovery{Data: []ModelChoice{}, Complete: true}
	a, key, e := s.Store.AccountCredentials(accountID)
	if e != nil {
		return result, e
	}
	target, dashscope := modelListURL(a)
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	client := http.Client{Transport: s.Transport, CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse }}
	seen := map[string]bool{}
	seenCursor := map[string]bool{}
	cursor := ""
	for page := 1; page <= 50; page++ {
		u := *target
		q := u.Query()
		if dashscope {
			q.Set("page_no", strconv.Itoa(page))
			q.Set("page_size", "100")
		} else if a.Protocol == "anthropic" {
			q.Set("limit", "100")
			if cursor != "" {
				q.Set("after_id", cursor)
			}
		} else if cursor != "" {
			q.Set("after_id", cursor)
		}
		u.RawQuery = q.Encode()
		req, e := http.NewRequestWithContext(ctx, "GET", u.String(), nil)
		if e != nil {
			return result, errors.New("模型列表地址不正确")
		}
		req.Header.Set("Accept", "application/json")
		if a.Protocol == "anthropic" {
			req.Header.Set("X-Api-Key", key)
			req.Header.Set("Anthropic-Version", "2023-06-01")
		} else {
			req.Header.Set("Authorization", "Bearer "+key)
		}
		resp, e := client.Do(req)
		if e != nil {
			return result, errors.New("无法获取模型列表，请检查厂商地址与网络，或手动添加")
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			resp.Body.Close()
			switch resp.StatusCode {
			case 401, 403:
				return result, fmt.Errorf("厂商返回 HTTP %d，请检查此连接的 Key、地区和模型列表权限", resp.StatusCode)
			case 404, 405:
				return result, errors.New("此地址不提供模型列表，请检查 Base URL 或手动添加模型")
			default:
				return result, fmt.Errorf("获取模型列表失败（HTTP %d），请稍后重试或手动添加", resp.StatusCode)
			}
		}
		const maxBody = 8 << 20
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxBody+1))
		resp.Body.Close()
		if readErr != nil || len(body) > maxBody {
			return result, errors.New("厂商模型列表过大或读取中断，请重试或手动添加")
		}
		var list struct {
			Data []struct {
				ID          string `json:"id"`
				Name        string `json:"name"`
				DisplayName string `json:"display_name"`
			} `json:"data"`
			HasMore bool   `json:"has_more"`
			LastID  string `json:"last_id"`
			Output  *struct {
				Models []struct {
					Model string `json:"model"`
					Name  string `json:"name"`
				} `json:"models"`
				Total int `json:"total"`
			} `json:"output"`
		}
		if json.Unmarshal(body, &list) != nil {
			return result, errors.New("厂商返回的模型列表格式不正确，可改用手动添加")
		}
		batch := []ModelChoice{}
		more := false
		next := ""
		if dashscope {
			if list.Output == nil || list.Output.Models == nil {
				return result, errors.New("百炼返回的模型列表格式不正确，可改用手动添加")
			}
			for _, v := range list.Output.Models {
				batch = append(batch, ModelChoice{ID: v.Model, Name: v.Name})
			}
			more = page*100 < list.Output.Total
		} else {
			if list.Data == nil {
				return result, errors.New("厂商未返回标准模型列表，可改用手动添加")
			}
			for _, v := range list.Data {
				name := v.DisplayName
				if name == "" {
					name = v.Name
				}
				batch = append(batch, ModelChoice{ID: v.ID, Name: name})
			}
			more = list.HasMore
			next = list.LastID
		}
		for _, v := range batch {
			v.ID = strings.TrimSpace(v.ID)
			if !validModelID(v.ID) || seen[v.ID] {
				continue
			}
			seen[v.ID] = true
			if v.Name == "" {
				v.Name = v.ID
			}
			if len([]rune(v.Name)) > 100 {
				v.Name = string([]rune(v.Name)[:100])
			}
			result.Data = append(result.Data, v)
			if len(result.Data) >= 5000 {
				result.Complete = false
				result.Warning = "模型较多，本次显示前 5,000 个；需要的模型未列出时可手动添加"
				break
			}
		}
		if !result.Complete || !more {
			break
		}
		if page == 50 || len(batch) == 0 || (!dashscope && (next == "" || seenCursor[next])) {
			result.Complete = false
			result.Warning = "厂商列表分页未能全部读取，当前为已获取的部分；缺少的模型可手动添加"
			break
		}
		seenCursor[next] = true
		cursor = next
	}
	sort.Slice(result.Data, func(i, j int) bool { return result.Data[i].ID < result.Data[j].ID })
	return result, nil
}

func validModelID(id string) bool {
	return id != "" && len(id) <= 200 && strings.IndexFunc(id, unicode.IsControl) < 0
}

var aliasModelRE = regexp.MustCompile(`[^A-Za-z0-9_./:-]+`)

func modelAlias(a Account, id string) string {
	provider := ui.ProviderAlias(a.Provider)
	if provider == "" {
		provider = strings.Trim(slugSeparatorRE.ReplaceAllString(strings.ToLower(a.Provider), "-"), "-_")
	}
	if provider == "" {
		provider = "provider"
	}
	if len(provider) > 40 {
		provider = provider[:40]
	}
	model := aliasModelRE.ReplaceAllString(id, "-")
	for strings.Contains(model, "..") {
		model = strings.ReplaceAll(model, "..", "-")
	}
	for strings.Contains(model, "//") {
		model = strings.ReplaceAll(model, "//", "/")
	}
	model = strings.Trim(model, "-/:.")
	if model == "" {
		model = "model"
	}
	alias := provider + "/" + a.Slug + "/" + model
	if len(alias) > 200 || model != id {
		hash := sha256.Sum256([]byte(id))
		suffix := "-" + hex.EncodeToString(hash[:4])
		if len(alias) > 200-len(suffix) {
			alias = alias[:200-len(suffix)]
		}
		alias += suffix
	}
	return alias
}

func (s *Store) ImportModels(accountID string, models []ModelChoice) ([]Route, int, error) {
	if len(models) == 0 || len(models) > 500 {
		return nil, 0, errors.New("请选择 1 至 500 个模型")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.clone()
	var a Account
	for _, v := range c.Accounts {
		if v.ID == accountID {
			a = v
			break
		}
	}
	if a.ID == "" {
		return nil, 0, errors.New("连接不存在，请刷新后重试")
	}
	added := []Route{}
	skipped := 0
	for _, m := range models {
		m.ID = strings.TrimSpace(m.ID)
		if !validModelID(m.ID) {
			return nil, 0, errors.New("模型 ID 为空、过长或包含控制字符")
		}
		exists := false
		for _, r := range c.Routes {
			if r.AccountID == a.ID && r.Model == m.ID {
				exists = true
				break
			}
		}
		if exists {
			skipped++
			continue
		}
		alias := modelAlias(a, m.ID)
		for _, r := range c.Routes {
			if r.Alias == alias {
				return nil, 0, errors.New("生成的模型别名已被使用，请改用手动添加")
			}
		}
		name := strings.TrimSpace(m.Name)
		if name == "" {
			name = m.ID
		}
		if len([]rune(name)) > 100 {
			name = string([]rune(name)[:100])
		}
		r := Route{ID: ID(), AccountID: a.ID, Alias: alias, Model: m.ID, Name: name, Enabled: true}
		c.Routes = append(c.Routes, r)
		added = append(added, r)
	}
	if len(added) > 0 {
		if e := s.commit(c); e != nil {
			return nil, 0, e
		}
	}
	return added, skipped, nil
}
