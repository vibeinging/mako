package ui

import (
	"embed"
	"encoding/json"
)

//go:embed *.html *.css *.js *.json
var Files embed.FS

type ProviderPreset struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Label     string `json:"label"`
	Group     string `json:"group"`
	URL       string `json:"url"`
	Protocol  string `json:"protocol"`
	Alias     string `json:"alias"`
	Hint      string `json:"hint"`
	Docs      string `json:"docs"`
	CheckedAt string `json:"checked_at,omitempty"`
}

// ProviderPresets is the same catalog used by the form and generated route aliases.
var ProviderPresets = func() []ProviderPreset {
	data, e := Files.ReadFile("providers.json")
	if e != nil {
		panic(e)
	}
	var presets []ProviderPreset
	if e = json.Unmarshal(data, &presets); e != nil {
		panic(e)
	}
	return presets
}()

func ProviderAlias(name string) string {
	for _, preset := range ProviderPresets {
		if preset.Name == name && name != "" {
			return preset.Alias
		}
	}
	return ""
}
