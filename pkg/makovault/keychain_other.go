//go:build !darwin || !cgo

package makovault

import "errors"

func platformKey() ([]byte, error) {
	return nil, errors.New("凭证存储需要 macOS Keychain，请在 macOS 开启 CGO 构建")
}
