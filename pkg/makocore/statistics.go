package makocore

import (
	"sort"
	"time"
)

type Counters struct {
	Requests        int64              `json:"requests"`
	Success         int64              `json:"success"`
	Errors          int64              `json:"errors"`
	Cancelled       int64              `json:"cancelled"`
	UsageRequests   int64              `json:"usage_requests"`
	Input           int64              `json:"input_tokens"`
	Output          int64              `json:"output_tokens"`
	CacheRead       int64              `json:"cache_read_tokens"`
	CacheWrite      int64              `json:"cache_write_tokens"`
	CacheInput      int64              `json:"cache_known_input_tokens"`
	CacheWrites     int64              `json:"cache_write_known_requests"`
	CacheRequests   int64              `json:"cache_known_requests"`
	Reasoning       int64              `json:"reasoning_tokens"`
	LatencyMS       int64              `json:"latency_sum_ms"`
	FirstByteMS     int64              `json:"first_byte_sum_ms"`
	FirstByteCount  int64              `json:"first_byte_count"`
	FirstTokenMS    int64              `json:"first_token_sum_ms"`
	FirstTokenCount int64              `json:"first_token_count"`
	SpeedTokens     int64              `json:"speed_output_tokens"`
	SpeedMS         int64              `json:"speed_duration_ms"`
	PricedRequests  int64              `json:"priced_requests"`
	Costs           map[string]float64 `json:"costs"`
}

func (c *Counters) merge(v Counters) {
	c.Requests += v.Requests
	c.Success += v.Success
	c.Errors += v.Errors
	c.Cancelled += v.Cancelled
	c.UsageRequests += v.UsageRequests
	c.Input += v.Input
	c.Output += v.Output
	c.CacheRead += v.CacheRead
	c.CacheWrite += v.CacheWrite
	c.CacheInput += v.CacheInput
	c.CacheRequests += v.CacheRequests
	c.CacheWrites += v.CacheWrites
	c.Reasoning += v.Reasoning
	c.LatencyMS += v.LatencyMS
	c.FirstByteMS += v.FirstByteMS
	c.FirstByteCount += v.FirstByteCount
	c.FirstTokenMS += v.FirstTokenMS
	c.FirstTokenCount += v.FirstTokenCount
	c.SpeedTokens += v.SpeedTokens
	c.SpeedMS += v.SpeedMS
	c.PricedRequests += v.PricedRequests
	if c.Costs == nil {
		c.Costs = map[string]float64{}
	}
	for currency, amount := range v.Costs {
		c.Costs[currency] += amount
	}
}
func countersFor(e Event) Counters {
	c := Counters{Requests: 1, Costs: map[string]float64{}}
	switch e.Outcome {
	case "success":
		c.Success = 1
		c.LatencyMS = e.DurationMS
		if e.FirstByteMS >= 0 {
			c.FirstByteCount = 1
			c.FirstByteMS = e.FirstByteMS
		}
		if e.FirstTokenMS != nil {
			c.FirstTokenCount = 1
			c.FirstTokenMS = *e.FirstTokenMS
		}
	case "cancelled":
		c.Cancelled = 1
	default:
		c.Errors = 1
	}
	if u := e.Usage; u != nil {
		c.UsageRequests = 1
		c.Input = u.Input
		c.Output = u.Output
		c.Reasoning = value(u.Reasoning)
		if u.CacheRead != nil {
			c.CacheRequests = 1
			c.CacheInput = u.Input
			c.CacheRead = *u.CacheRead

		}
		if u.CacheWrite != nil {
			c.CacheWrites = 1
			c.CacheWrite = *u.CacheWrite
		}
		if e.Stream && e.Outcome == "success" && e.FirstTokenMS != nil && e.DurationMS > *e.FirstTokenMS && u.Output > 0 {
			c.SpeedTokens = u.Output
			c.SpeedMS = e.DurationMS - *e.FirstTokenMS
		}
	}
	if e.Cost != nil {
		c.PricedRequests = 1
		c.Costs[e.Cost.Currency] = e.Cost.Amount
	}
	return c
}

type Metrics struct {
	Counters
	AvgDuration   *float64 `json:"avg_duration_ms"`
	AvgFirstByte  *float64 `json:"avg_first_byte_ms"`
	AvgFirstToken *float64 `json:"avg_first_token_ms"`
	Speed         *float64 `json:"generation_tps"`
	CacheRate     *float64 `json:"cache_hit_rate"`
}

func ratio(a, b int64) *float64 {
	if b <= 0 {
		return nil
	}
	n := float64(a) / float64(b)
	return &n
}
func metricsFor(c Counters) Metrics {
	if c.Costs == nil {
		c.Costs = map[string]float64{}
	}
	return Metrics{Counters: c, AvgDuration: ratio(c.LatencyMS, c.Success), AvgFirstByte: ratio(c.FirstByteMS, c.FirstByteCount), AvgFirstToken: ratio(c.FirstTokenMS, c.FirstTokenCount), Speed: ratio(c.SpeedTokens*1000, c.SpeedMS), CacheRate: ratio(c.CacheRead, c.CacheInput)}
}

type Rollup struct {
	Day       string `json:"day"`
	AccountID string `json:"account_id"`
	Provider  string `json:"provider"`
	Project   string `json:"project"`
	Alias     string `json:"alias"`
	Model     string `json:"model"`
	Name      string `json:"name"`
	Counters
}
type statisticsFile struct {
	RecoveryWarning string             `json:"recovery_warning,omitempty"`
	Version         int                `json:"version"`
	StartedAt       time.Time          `json:"started_at"`
	Imported        int                `json:"imported_history"`
	LastSeq         uint64             `json:"last_sequence"`
	Groups          map[string]*Rollup `json:"groups"`
}

var dashboardTimezone = loadStatisticsZone()

func statisticsZone() *time.Location { return dashboardTimezone }
func loadStatisticsZone() *time.Location {
	z, e := time.LoadLocation("Asia/Shanghai")
	if e != nil {
		return time.FixedZone("Asia/Shanghai", 8*3600)
	}
	return z
}
func (a *Activity) aggregate(e Event) {
	day := e.At.In(statisticsZone()).Format("2006-01-02")
	key := day + "\x1f" + e.AccountID + "\x1f" + e.Alias + "\x1f" + e.Model
	row := a.stats.Groups[key]
	if row == nil {
		row = &Rollup{Day: day, AccountID: e.AccountID, Provider: e.Provider, Project: e.Project, Alias: e.Alias, Model: e.Model, Name: e.ModelName}
		a.stats.Groups[key] = row
	}
	row.Counters.merge(countersFor(e))
	if e.Sequence > a.stats.LastSeq {
		a.stats.LastSeq = e.Sequence
	}
}

type DayMetrics struct {
	Day string `json:"day"`
	Metrics
}
type RankMetrics struct {
	AccountID string `json:"account_id"`
	Provider  string `json:"provider"`
	Project   string `json:"project"`
	Alias     string `json:"alias"`
	Model     string `json:"model"`
	Name      string `json:"name"`
	Metrics
}
type Dashboard struct {
	Days            int           `json:"days"`
	From            string        `json:"from"`
	To              string        `json:"to"`
	Timezone        string        `json:"timezone"`
	StartedAt       time.Time     `json:"started_at"`
	ImportedHistory int           `json:"imported_history"`
	RetentionDays   int           `json:"retention_days"`
	Totals          Metrics       `json:"totals"`
	Daily           []DayMetrics  `json:"daily"`
	Rankings        []RankMetrics `json:"rankings"`
	Warning         string        `json:"warning"`
}

func (a *Activity) Dashboard(days int, account, alias string) Dashboard {
	a.mu.Lock()
	defer a.mu.Unlock()
	if days != 1 && days != 7 && days != 30 {
		days = 7
	}
	now := time.Now().In(statisticsZone())
	end := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, now.Location())
	start := end.AddDate(0, 0, 1-days)
	d := Dashboard{Days: days, From: start.Format("2006-01-02"), To: end.Format("2006-01-02"), Timezone: "Asia/Shanghai", StartedAt: a.stats.StartedAt, ImportedHistory: a.stats.Imported, RetentionDays: 90, Daily: []DayMetrics{}, Rankings: []RankMetrics{}}
	byDay := map[string]Counters{}
	ranks := map[string]*RankMetrics{}
	total := Counters{}
	for _, row := range a.stats.Groups {
		if row.Day < d.From || row.Day > d.To || account != "" && row.AccountID != account || alias != "" && row.Alias != alias {
			continue
		}
		total.merge(row.Counters)
		v := byDay[row.Day]
		v.merge(row.Counters)
		byDay[row.Day] = v
		key := row.AccountID + "\x1f" + row.Alias + "\x1f" + row.Model
		rank := ranks[key]
		if rank == nil {
			rank = &RankMetrics{AccountID: row.AccountID, Provider: row.Provider, Project: row.Project, Alias: row.Alias, Model: row.Model, Name: row.Name}
			ranks[key] = rank
		}
		rank.Counters.merge(row.Counters)
	}
	for i := 0; i < days; i++ {
		day := start.AddDate(0, 0, i).Format("2006-01-02")
		d.Daily = append(d.Daily, DayMetrics{Day: day, Metrics: metricsFor(byDay[day])})
	}
	for _, row := range ranks {
		row.Metrics = metricsFor(row.Counters)
		d.Rankings = append(d.Rankings, *row)
	}
	sort.Slice(d.Rankings, func(i, j int) bool {
		a, b := d.Rankings[i], d.Rankings[j]
		if a.Input+a.Output != b.Input+b.Output {
			return a.Input+a.Output > b.Input+b.Output
		}
		if a.Requests != b.Requests {
			return a.Requests > b.Requests
		}
		return a.Alias < b.Alias
	})
	d.Totals = metricsFor(total)
	d.Warning = a.Warning
	return d
}
