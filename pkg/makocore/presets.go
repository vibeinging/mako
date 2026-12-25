package makocore

import (
	_ "embed"
	"encoding/json"
)

//go:embed providers.json
var providersJSON []byte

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

// ProviderPresets is the shared catalog used for discovery, route alias prefixes, and management UI forms.
var ProviderPresets = func() []ProviderPreset {
	var presets []ProviderPreset
	if err := json.Unmarshal(providersJSON, &presets); err != nil {
		panic(err)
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
