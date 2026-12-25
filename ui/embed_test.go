package ui

import (
	"io/fs"
	"regexp"
	"strings"
	"testing"
)

func TestWebFSResolvesAllIndexHTMLAssets(t *testing.T) {
	wfs := WebFS()
	raw, err := fs.ReadFile(wfs, "index.html")
	if err != nil {
		t.Fatalf("read index.html: %v", err)
	}
	re := regexp.MustCompile(`(?:src|href)="(/[^"]+)"`)
	matches := re.FindAllStringSubmatch(string(raw), -1)
	if len(matches) < 10 {
		t.Fatalf("expected >= 10 linked assets in index.html, got %d", len(matches))
	}
	for _, m := range matches {
		rel := strings.TrimPrefix(m[1], "/")
		data, err := fs.ReadFile(wfs, rel)
		if err != nil || len(data) == 0 {
			t.Fatalf("asset %q referenced by index.html missing or empty in WebFS: err=%v len=%d", m[1], err, len(data))
		}
	}
}

func TestKitFSIsStandaloneAndComplete(t *testing.T) {
	kfs := KitFS()
	required := []string{
		"theme.css",
		"kit.css",
		"markdown.css",
		"appearance.css",
		"appearance.js",
		"window-drag.js",
		"markdown.js",
	}
	for _, name := range required {
		data, err := fs.ReadFile(kfs, name)
		if err != nil || len(data) == 0 {
			t.Fatalf("KitFS missing required file %q: err=%v len=%d", name, err, len(data))
		}
	}
	for _, forbidden := range []string{"app.js", "native.js", "chat.js", "index.html", "providers.json"} {
		if _, err := fs.Stat(kfs, forbidden); err == nil {
			t.Fatalf("KitFS must not leak Mako app file %q", forbidden)
		}
	}
}
