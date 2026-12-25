package makovault

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"encoding/base64"
	"strings"
	"testing"
)

func TestEncryptionPersistenceAndTamper(t *testing.T) {
	loader := func() ([]byte, error) { return bytes.Repeat([]byte{7}, 32), nil }
	a := &Box{LoadKey: loader}
	sealed, e := a.Encrypt("test-provider-secret")
	if e != nil {
		t.Fatal(e)
	}
	if strings.Contains(sealed, "test-provider-secret") {
		t.Fatal("plaintext exposed")
	}
	b := &Box{LoadKey: loader}
	got, e := b.Decrypt(sealed)
	if e != nil || got != "test-provider-secret" {
		t.Fatal("could not reopen encrypted value", e)
	}
	second, _ := a.Encrypt("test-provider-secret")
	if sealed == second {
		t.Fatal("nonce reuse")
	}
	if _, e = b.Decrypt(sealed[:len(sealed)-5] + "AAAAA"); e == nil {
		t.Fatal("tamper accepted")
	}
	wrong := &Box{LoadKey: func() ([]byte, error) { return bytes.Repeat([]byte{8}, 32), nil }}
	if _, e = wrong.Decrypt(sealed); e == nil {
		t.Fatal("wrong master key accepted")
	}
}

func TestLegacyAADBackwardCompatibility(t *testing.T) {
	key := bytes.Repeat([]byte{9}, 32)
	block, err := aes.NewCipher(key)
	if err != nil {
		t.Fatal(err)
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		t.Fatal(err)
	}
	nonce := bytes.Repeat([]byte{3}, gcm.NonceSize())
	legacyCipher := base64.StdEncoding.EncodeToString(gcm.Seal(nonce, nonce, []byte("legacy-secret-key"), []byte("modeldock:v1")))

	box := &Box{LoadKey: func() ([]byte, error) { return key, nil }}
	got, err := box.Decrypt(legacyCipher)
	if err != nil || got != "legacy-secret-key" {
		t.Fatalf("legacy AAD decrypt failed: got=%q err=%v", got, err)
	}
	if _, err := box.Decrypt(legacyCipher[:len(legacyCipher)-4] + "ZZZZ"); err == nil {
		t.Fatal("tampered legacy ciphertext accepted")
	}
}
