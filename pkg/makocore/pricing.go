package makocore

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"
)

type PriceRule struct {
	AccountID  string    `json:"account_id"`
	Model      string    `json:"model"`
	Currency   string    `json:"currency"`
	Input      float64   `json:"input"`
	Output     float64   `json:"output"`
	CacheRead  *float64  `json:"cache_read,omitempty"`
	CacheWrite *float64  `json:"cache_write,omitempty"`
	UpdatedAt  time.Time `json:"updated_at"`
}
type Cost struct {
	Currency string    `json:"currency"`
	Amount   float64   `json:"amount"`
	PriceAt  time.Time `json:"price_at"`
}
type Pricing struct {
	mu    sync.Mutex
	path  string
	rules []PriceRule
}

func OpenPricing(dir string) (*Pricing, error) {
	p := &Pricing{path: filepath.Join(dir, "pricing.json"), rules: []PriceRule{}}
	data, e := os.ReadFile(p.path)
	if os.IsNotExist(e) {
		return p, nil
	}
	if e != nil {
		return nil, e
	}
	if e = json.Unmarshal(data, &p.rules); e != nil {
		return nil, errors.New("单价文件无法读取，请检查 pricing.json")
	}
	for _, rule := range p.rules {
		if !validRule(rule) {
			return nil, errors.New("单价文件含无效金额或币种，请检查 pricing.json")
		}
	}
	return p, nil
}
func validPrice(n float64) bool { return !math.IsNaN(n) && !math.IsInf(n, 0) && n >= 0 && n <= 1e6 }
func validRule(v PriceRule) bool {
	return v.AccountID != "" && v.Model != "" && (v.Currency == "CNY" || v.Currency == "USD") && validPrice(v.Input) && validPrice(v.Output) && (v.CacheRead == nil || validPrice(*v.CacheRead)) && (v.CacheWrite == nil || validPrice(*v.CacheWrite))
}
func (p *Pricing) Save(v PriceRule) error {
	if !validRule(v) {
		return errors.New("请填写有效单价，币种为 CNY 或 USD，金额不能为负")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	v.UpdatedAt = time.Now().UTC()
	next := append([]PriceRule{}, p.rules...)
	found := false
	for i, r := range next {
		if r.AccountID == v.AccountID && r.Model == v.Model {
			next[i] = v
			found = true
			break
		}
	}
	if !found {
		next = append(next, v)
	}
	data, e := json.MarshalIndent(next, "", "  ")
	if e != nil {
		return e
	}
	if e = WritePrivate(p.path, data); e != nil {
		return e
	}
	p.rules = next
	return nil
}
func (p *Pricing) Snapshot() []PriceRule {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]PriceRule{}, p.rules...)
}
func (p *Pricing) Find(account, model string) *PriceRule {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, r := range p.rules {
		if r.AccountID == account && r.Model == model {
			return &r
		}
	}
	return nil
}
func estimateCost(u *Usage, p *PriceRule) *Cost {
	if u == nil || p == nil || u.CacheRead == nil {
		return nil
	}
	read, write := value(u.CacheRead), value(u.CacheWrite)
	if read > 0 && p.CacheRead == nil || write > 0 && p.CacheWrite == nil {
		return nil
	}
	amount := float64(u.Input-read-write)*p.Input + float64(u.Output)*p.Output
	if p.CacheRead != nil {
		amount += float64(read) * *p.CacheRead
	}
	if p.CacheWrite != nil {
		amount += float64(write) * *p.CacheWrite
	}
	amount /= 1e6
	return &Cost{Currency: p.Currency, Amount: amount, PriceAt: p.UpdatedAt}
}
