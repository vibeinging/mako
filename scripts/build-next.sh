#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

INSTALL=0
if [ "${1:-}" = "--install" ]; then
  INSTALL=1
fi

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then GO_ARCH=arm64; else GO_ARCH=amd64; fi

APP_NAME="Mako Next"
EXEC_NAME="MakoNext"
BUNDLE_ID="dev.mako.desktop.next"
PORT=17331
NATIVE_PORT=17332
DATA_SUBDIR="MakoNext"
APP="$ROOT/build/${APP_NAME}.app"

mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/metal" "$ROOT/build/icons" "$ROOT/build/AppIcon.iconset"
bash "$ROOT/engine/build.sh"
cp "$ROOT/build/engine/md_serve" "$APP/Contents/MacOS/md_serve"
cp "$ROOT/build/engine/md_prune" "$APP/Contents/MacOS/md_prune"
cp "$ROOT/engine/metal/md_qwen4_kernels.metal" "$APP/Contents/Resources/metal/md_qwen4_kernels.metal"
cp "$ROOT/engine/metal/md_dflash2_kernels.metal" "$APP/Contents/Resources/metal/md_dflash2_kernels.metal"
cp "$ROOT/engine/metal/md_llm_kernels.metal" "$APP/Contents/Resources/metal/md_llm_kernels.metal"

CGO_ENABLED=1 GOARCH="$GO_ARCH" go build -trimpath -ldflags='-s -w' -o "$APP/Contents/MacOS/mako-service" ./cmd/mako
swiftc -swift-version 5 -O -parse-as-library -target "$ARCH-apple-macos13.0" -framework AppKit -framework WebKit macos/DesktopShellKit.swift macos/Mako.swift -o "$APP/Contents/MacOS/${EXEC_NAME}"

if [ "$("$APP/Contents/MacOS/mako-service" version)" != "0.4.0" ]; then
  echo "Service executable validation failed" >&2
  exit 1
fi

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>${EXEC_NAME}</string>
<key>CFBundleIdentifier</key><string>${BUNDLE_ID}</string>
<key>CFBundleName</key><string>${APP_NAME}</string>
<key>CFBundleDisplayName</key><string>${APP_NAME}</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.4.0</string>
<key>CFBundleVersion</key><string>10</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
<key>NSHumanReadableCopyright</key><string>MIT License · Mako</string>
<key>MakoPort</key><integer>${PORT}</integer>
<key>MakoNativePort</key><integer>${NATIVE_PORT}</integer>
<key>MakoDataSubdir</key><string>${DATA_SUBDIR}</string>
</dict></plist>
EOF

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
echo "Built: $APP (ports: ${PORT}/${NATIVE_PORT}, data: ~/Library/Application Support/${DATA_SUBDIR})"
du -sh "$APP"

if [ "$INSTALL" = "1" ]; then
  TARGET="/Applications/${APP_NAME}.app"
  if pgrep -x "$EXEC_NAME" >/dev/null 2>&1; then
    pkill -x "$EXEC_NAME" || true
    sleep 1
  fi
  rm -rf "$TARGET"
  cp -R "$APP" "$TARGET"
  echo "Installed side-by-side app: $TARGET (existing /Applications/Mako.app untouched)"
fi
