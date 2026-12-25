package makocore

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"time"
)

type Event struct {
	ID           string    `json:"id"`
	Sequence     uint64    `json:"sequence,omitempty"`
	At           time.Time `json:"at"`
	AccountID    string    `json:"account_id,omitempty"`
	Alias        string    `json:"alias"`
	Provider     string    `json:"provider"`
	Project      string    `json:"project"`
	Model        string    `json:"model,omitempty"`
	ModelName    string    `json:"model_name,omitempty"`
	Endpoint     string    `json:"endpoint"`
	Status       int       `json:"status"`
	DurationMS   int64     `json:"duration_ms"`
	FirstByteMS  int64     `json:"first_byte_ms"`
	FirstTokenMS *int64    `json:"first_token_ms,omitempty"`
	Bytes        int64     `json:"bytes"`
	Stream       bool      `json:"stream"`
	Outcome      string    `json:"outcome"`
	Usage        *Usage    `json:"usage,omitempty"`
	Cost         *Cost     `json:"estimated_cost,omitempty"`
}
type Activity struct {
	mu              sync.Mutex
	events          []Event
	path, statsPath string
	stats           statisticsFile
	pending         int
	lastCheckpoint  time.Time
	Warning         string
}

func OpenActivity(dir string, enrich ...func(*Event)) (*Activity, error) {
	a := &Activity{path: filepath.Join(dir, "activity.jsonl"), statsPath: filepath.Join(dir, "statistics.json"), events: []Event{}, stats: statisticsFile{Version: 1, StartedAt: time.Now().UTC(), Groups: map[string]*Rollup{}}}
	loaded := false
	data, e := os.ReadFile(a.statsPath)
	if e == nil {
		var disk statisticsFile
		if json.Unmarshal(data, &disk) == nil && disk.Version == 1 && disk.Groups != nil {
			a.stats = disk
			a.Warning = disk.RecoveryWarning
			loaded = true
		} else {
			if e = os.Rename(a.statsPath, a.statsPath+".corrupt-"+time.Now().UTC().Format("20060102T150405.000000000")); e != nil {
				return nil, e
			}
			a.Warning = "历史汇总无法读取，已保留原文件并恢复近期记录；较早统计可能缺失"
			a.stats.RecoveryWarning = a.Warning
		}
	} else if !os.IsNotExist(e) {
		return nil, e
	}
	f, e := os.Open(a.path)
	if e == nil {
		if e = os.Chmod(a.path, 0600); e != nil {
			f.Close()
			return nil, e
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 4096), 65536)
		for sc.Scan() {
			var v Event
			if json.Unmarshal(sc.Bytes(), &v) != nil {
				continue
			}
			if len(enrich) > 0 && v.AccountID == "" {
				enrich[0](&v)
			}
			if !loaded {
				a.stats.Imported++
				v.Sequence = a.stats.LastSeq + 1
				a.aggregate(v)
			} else if v.Sequence > a.stats.LastSeq {
				a.aggregate(v)
			}
			a.events = append(a.events, v)
			if len(a.events) > 1000 {
				a.events = a.events[1:]
			}
		}
		e = sc.Err()
		f.Close()
		if e != nil {
			return nil, e
		}
	} else if !os.IsNotExist(e) {
		return nil, e
	}
	// Commit the watermark before compacting its replay journal.
	if e = a.checkpoint(); e != nil {
		return nil, e
	}
	return a, nil
}
func (a *Activity) checkpoint() error {
	cutoff := time.Now().In(statisticsZone()).AddDate(0, 0, -89).Format("2006-01-02")
	for key, row := range a.stats.Groups {
		if row.Day < cutoff {
			delete(a.stats.Groups, key)
		}
	}
	data, e := json.Marshal(a.stats)
	if e != nil {
		return e
	}
	if e = WritePrivate(a.statsPath, data); e != nil {
		return e
	}
	journal := []byte{}
	for _, v := range a.events {
		b, _ := json.Marshal(v)
		journal = append(append(journal, b...), '\n')
	}
	if e = WritePrivate(a.path, journal); e != nil {
		return e
	}
	a.pending = 0
	a.lastCheckpoint = time.Now()
	return nil
}
func (a *Activity) Flush() error { a.mu.Lock(); defer a.mu.Unlock(); return a.checkpoint() }
func (a *Activity) Add(v Event) {
	a.mu.Lock()
	defer a.mu.Unlock()
	v.Sequence = a.stats.LastSeq + 1
	b, _ := json.Marshal(v)
	f, e := os.OpenFile(a.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
	if e == nil {
		_, e = f.Write(append(b, '\n'))
		closeErr := f.Close()
		if e == nil {
			e = closeErr
		}
	}
	a.events = append(a.events, v)
	if len(a.events) > 1000 {
		a.events = a.events[1:]
	}
	a.aggregate(v)
	a.pending++
	if e == nil && (a.pending >= 100 || time.Since(a.lastCheckpoint) >= 5*time.Second) {
		e = a.checkpoint()
	}
	if e != nil {
		a.Warning = "统计记录写入失败，部分数据可能仅在内存；请检查磁盘空间与目录权限"
	}
}
func (a *Activity) Snapshot() ([]Event, string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	events := append([]Event{}, a.events...)
	for i, j := 0, len(events)-1; i < j; i, j = i+1, j-1 {
		events[i], events[j] = events[j], events[i]
	}
	return events, a.Warning
}

func LegacyEnricher(c Config) func(*Event) {
	routes := map[string]Route{}
	accounts := map[string]Account{}
	for _, r := range c.Routes {
		routes[r.Alias] = r
	}
	for _, a := range c.Accounts {
		accounts[a.ID] = a
	}
	return func(v *Event) {
		if r, ok := routes[v.Alias]; ok {
			a := accounts[r.AccountID]
			if a.Provider == v.Provider && a.Name == v.Project {
				v.AccountID = a.ID
				v.Model = r.Model
				v.ModelName = r.Name
			}
		}
	}
}
