package makovault

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"sync"
)

type Box struct {
	mu      sync.Mutex
	key     []byte
	LoadKey func() ([]byte, error)
}

func New() *Box { return &Box{LoadKey: platformKey} }
func (b *Box) aead() (cipher.AEAD, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.key == nil {
		k, e := b.LoadKey()
		if e != nil {
			return nil, e
		}
		b.key = k
	}
	c, e := aes.NewCipher(b.key)
	if e != nil {
		return nil, e
	}
	return cipher.NewGCM(c)
}
func (b *Box) Encrypt(s string) (string, error) {
	a, e := b.aead()
	if e != nil {
		return "", e
	}
	n := make([]byte, a.NonceSize())
	if _, e = rand.Read(n); e != nil {
		return "", e
	}
	return base64.StdEncoding.EncodeToString(a.Seal(n, n, []byte(s), []byte("mako:v1"))), nil
}
func (b *Box) Decrypt(s string) (string, error) {
	a, e := b.aead()
	if e != nil {
		return "", e
	}
	raw, e := base64.StdEncoding.DecodeString(s)
	if e != nil || len(raw) < a.NonceSize() {
		return "", errors.New("密钥数据损坏")
	}
	p, e := a.Open(nil, raw[:a.NonceSize()], raw[a.NonceSize():], []byte("mako:v1"))
	if e != nil {
		p, e = a.Open(nil, raw[:a.NonceSize()], raw[a.NonceSize():], []byte("modeldock:v1"))
	}
	if e != nil {
		return "", errors.New("无法解密 Key，请检查钥匙串")
	}
	return string(p), nil
}
