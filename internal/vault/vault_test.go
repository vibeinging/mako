package vault

import (
	"bytes"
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
