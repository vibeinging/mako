package ui

import (
	"embed"
	"io/fs"
)

//go:embed index.html kit/* app/*
var webFiles embed.FS

//go:embed kit/*
var kitFiles embed.FS

// WebFS returns the complete Mako workbench frontend (index.html + /kit/* + /app/*),
// ready to mount on makocore.Server.UIFS.
func WebFS() fs.FS {
	return webFiles
}

// KitFS returns only the reusable, app-agnostic desktop-tool UI kit (theme tokens,
// appearance sync, window drag bridge, base layout/controls CSS, and Markdown renderer).
func KitFS() fs.FS {
	sub, err := fs.Sub(kitFiles, "kit")
	if err != nil {
		panic(err)
	}
	return sub
}
