//go:build darwin && cgo

package makovault

/*
#cgo LDFLAGS: -framework Security -framework CoreFoundation
#include <Security/Security.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdlib.h>
#include <string.h>

static OSStatus read_key(CFStringRef service, unsigned char *out) {
  CFMutableDictionaryRef q=CFDictionaryCreateMutable(NULL,0,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
  CFDictionarySetValue(q,kSecClass,kSecClassGenericPassword);
  CFDictionarySetValue(q,kSecAttrService,service);
  CFDictionarySetValue(q,kSecAttrAccount,CFSTR("master-key"));
  CFDictionarySetValue(q,kSecReturnData,kCFBooleanTrue);
  CFTypeRef result=NULL;
  OSStatus status=SecItemCopyMatching(q,&result);
  if(status==errSecSuccess) {
    if(CFDataGetLength((CFDataRef)result)!=32) status=errSecDecode;
    else memcpy(out,CFDataGetBytePtr((CFDataRef)result),32);
    CFRelease(result);
  }
  CFRelease(q);
  return status;
}

static OSStatus save_key(CFStringRef service, CFStringRef label, const unsigned char *key) {
  CFMutableDictionaryRef q=CFDictionaryCreateMutable(NULL,0,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
  CFDictionarySetValue(q,kSecClass,kSecClassGenericPassword);
  CFDictionarySetValue(q,kSecAttrService,service);
  CFDictionarySetValue(q,kSecAttrAccount,CFSTR("master-key"));
  CFDataRef data=CFDataCreate(NULL,key,32);
  CFDictionarySetValue(q,kSecValueData,data);
  CFDictionarySetValue(q,kSecAttrLabel,label);
  CFDictionarySetValue(q,kSecAttrAccessible,kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly);
  OSStatus status=SecItemAdd(q,NULL);
  CFRelease(data);
  CFRelease(q);
  return status;
}

static int master_key(unsigned char *out, const unsigned char *candidate) {
  CFStringRef primary = CFSTR("dev.mako.vault.v1");
  CFStringRef legacy = CFSTR("dev.modeldock.vault.v1");
  OSStatus status = read_key(primary, out);
  if(status == errSecSuccess) {
    return (int)status;
  }
  if(status == errSecItemNotFound) {
    unsigned char migrated[32];
    OSStatus legacy_status = read_key(legacy, migrated);
    if(legacy_status == errSecSuccess) {
      OSStatus save_status = save_key(primary, CFSTR("Mako 本地凭证加密密钥"), migrated);
      if(save_status == errSecSuccess || save_status == errSecDuplicateItem) {
        memcpy(out, migrated, 32);
        memset(migrated, 0, sizeof(migrated));
        return (int)errSecSuccess;
      }
      // Even if saving to the new Keychain item fails transiently, keep decrypting with migrated key.
      memcpy(out, migrated, 32);
      memset(migrated, 0, sizeof(migrated));
      return (int)errSecSuccess;
    }
    status = save_key(primary, CFSTR("Mako 本地凭证加密密钥"), candidate);
    if(status == errSecSuccess) memcpy(out, candidate, 32);
  }
  return (int)status;
}
*/
import "C"
import (
	"crypto/rand"
	"fmt"
	"unsafe"
)

func platformKey() ([]byte, error) {
	candidate := make([]byte, 32)
	if _, e := rand.Read(candidate); e != nil {
		return nil, e
	}
	out := make([]byte, 32)
	status := C.master_key((*C.uchar)(unsafe.Pointer(&out[0])), (*C.uchar)(unsafe.Pointer(&candidate[0])))
	for i := range candidate {
		candidate[i] = 0
	}
	if status != 0 {
		return nil, fmt.Errorf("无法访问 macOS 钥匙串（%d），请解锁登录钥匙串后重试", int(status))
	}
	return out, nil
}
