//go:build darwin && cgo

package vault

/*
#cgo LDFLAGS: -framework Security -framework CoreFoundation
#include <Security/Security.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdlib.h>
#include <string.h>
static int master_key(unsigned char *out, const unsigned char *candidate) {
  CFMutableDictionaryRef q=CFDictionaryCreateMutable(NULL,0,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
  CFDictionarySetValue(q,kSecClass,kSecClassGenericPassword);
  CFDictionarySetValue(q,kSecAttrService,CFSTR("dev.modeldock.vault.v1"));
  CFDictionarySetValue(q,kSecAttrAccount,CFSTR("master-key"));
  CFDictionarySetValue(q,kSecReturnData,kCFBooleanTrue);
  CFTypeRef result=NULL;
  OSStatus status=SecItemCopyMatching(q,&result);
  if(status==errSecSuccess) {
    if(CFDataGetLength((CFDataRef)result)!=32) status=errSecDecode;
    else memcpy(out,CFDataGetBytePtr((CFDataRef)result),32);
    CFRelease(result);
  } else if(status==errSecItemNotFound) {
    CFDictionaryRemoveValue(q,kSecReturnData);
    CFDataRef data=CFDataCreate(NULL,candidate,32);
    CFDictionarySetValue(q,kSecValueData,data);
    CFDictionarySetValue(q,kSecAttrLabel,CFSTR("ModelDock 本地凭证加密密钥"));
    CFDictionarySetValue(q,kSecAttrAccessible,kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly);
    status=SecItemAdd(q,NULL);
    if(status==errSecSuccess) memcpy(out,candidate,32);
    CFRelease(data);
  }
  CFRelease(q);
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
