#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then GO_ARCH=arm64; else GO_ARCH=amd64; fi
APP="$ROOT/build/Mako.app"
# macOS volumes are commonly case-insensitive: the service must have a distinct name.
if [ -f "$APP/Contents/MacOS/mako" ]; then rm "$APP/Contents/MacOS/mako"; fi
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/metal" "$ROOT/build/icons" "$ROOT/build/AppIcon.iconset"
bash "$ROOT/engine/build.sh"
cp "$ROOT/build/engine/md_serve" "$APP/Contents/MacOS/md_serve"
cp "$ROOT/build/engine/md_prune" "$APP/Contents/MacOS/md_prune"
cp "$ROOT/engine/metal/md_qwen4_kernels.metal" "$APP/Contents/Resources/metal/md_qwen4_kernels.metal"
cp "$ROOT/engine/metal/md_dflash2_kernels.metal" "$APP/Contents/Resources/metal/md_dflash2_kernels.metal"
cp "$ROOT/engine/metal/md_llm_kernels.metal" "$APP/Contents/Resources/metal/md_llm_kernels.metal"
CGO_ENABLED=1 GOARCH="$GO_ARCH" go build -trimpath -ldflags='-s -w' -o "$APP/Contents/MacOS/mako-service" ./cmd/mako
swiftc -swift-version 5 -O -parse-as-library -target "$ARCH-apple-macos13.0" \
  -framework AppKit -framework SwiftUI -framework WebKit -framework UniformTypeIdentifiers -framework UserNotifications \
  macos/DesktopShellKit.swift \
  macos/MakoModels.swift \
  macos/MakoStore.swift \
  macos/MakoChatWebView.swift \
  macos/MakoRootView.swift \
  macos/MakoPages.swift \
  macos/MakoSheets.swift \
  macos/Mako.swift \
  -o "$APP/Contents/MacOS/Mako"
if [ "$("$APP/Contents/MacOS/mako-service" version)" != "0.5.0" ]; then
  echo "Service executable validation failed" >&2
  exit 1
fi
cp macos/Info.plist "$APP/Contents/Info.plist"
swift macos/Icon.swift "$ROOT/build/icons"
for SIZE in 16 32 128 256 512; do
  cp "$ROOT/build/icons/$SIZE.png" "$ROOT/build/AppIcon.iconset/icon_${SIZE}x${SIZE}.png"
  DOUBLE=$((SIZE*2))
  cp "$ROOT/build/icons/$DOUBLE.png" "$ROOT/build/AppIcon.iconset/icon_${SIZE}x${SIZE}@2x.png"
done
iconutil -c icns "$ROOT/build/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"
codesign --force --sign - "$APP/Contents/MacOS/md_serve"
codesign --force --sign - "$APP/Contents/MacOS/md_prune"
codesign --force --sign - "$APP/Contents/MacOS/mako-service"
codesign --force --sign - "$APP"
echo "Built: $APP"
du -sh "$APP"
