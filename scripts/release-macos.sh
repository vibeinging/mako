#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SKIP_NOTARIZE=0
for arg in "$@"; do
  case "$arg" in
    --skip-notarize)
      SKIP_NOTARIZE=1
      ;;
    -h|--help)
      echo "Usage: $0 [--skip-notarize]"
      echo "Env:"
      echo "  MAKO_CODESIGN_IDENTITY    Codesign identity (default: '-' ad-hoc)"
      echo "  MAKO_APPLE_NOTARY_PROFILE Keychain profile for xcrun notarytool"
      echo "  MAKO_UPDATE_SIGN_KEY      Ed25519 private key (hex/base64) for update-manifest.json"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
if [ -z "$VERSION" ]; then
  echo "VERSION file is empty" >&2
  exit 1
fi

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
  ARCH_LABEL="arm64"
else
  ARCH_LABEL="amd64"
fi

APP="$ROOT/build/Mako.app"
DIST="$ROOT/dist"
ZIP_NAME="Mako-${VERSION}-macos-${ARCH_LABEL}.zip"
ZIP_PATH="$DIST/$ZIP_NAME"
SHA_PATH="${ZIP_PATH}.sha256"
MANIFEST_PATH="$DIST/update-manifest.json"
CASK_TEMPLATE="$ROOT/packaging/homebrew/mako.rb"
CASK_OUT="$DIST/mako.rb"

echo "==> Building Mako $VERSION ($ARCH_LABEL)"
bash "$ROOT/scripts/build.sh"

if [ "$SKIP_NOTARIZE" -eq 0 ] && [ -n "${MAKO_APPLE_NOTARY_PROFILE:-}" ]; then
  echo "==> Submitting to Apple notarization service (profile: $MAKO_APPLE_NOTARY_PROFILE)"
  TMP_NOTARY_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_NOTARY_DIR"' EXIT
  NOTARY_ZIP="$TMP_NOTARY_DIR/Mako-notary.zip"
  /usr/bin/ditto -c -k --norsrc --keepParent "$APP" "$NOTARY_ZIP"
  xcrun notarytool submit "$NOTARY_ZIP" --keychain-profile "$MAKO_APPLE_NOTARY_PROFILE" --wait
  xcrun stapler staple "$APP"
  rm -rf "$TMP_NOTARY_DIR"
  trap - EXIT
else
  echo "==> Skipping notarization"
fi

mkdir -p "$DIST"
rm -f "$ZIP_PATH" "$SHA_PATH" "$MANIFEST_PATH" "$CASK_OUT"

echo "==> Packaging $ZIP_PATH"
/usr/bin/ditto -c -k --norsrc --keepParent "$APP" "$ZIP_PATH"

if [ -n "${MAKO_UPDATE_SIGN_KEY:-}" ]; then
  echo "==> Signing update-manifest.json with Ed25519 key"
  "$APP/Contents/MacOS/mako-service" update-sign --zip "$ZIP_PATH" --version "$VERSION" --out "$MANIFEST_PATH"
else
  echo "==> Generating unsigned update-manifest.json and .sha256 (MAKO_UPDATE_SIGN_KEY not set)"
  SHA256="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"
  SIZE="$(stat -f%z "$ZIP_PATH")"
  printf '%s  %s\n' "$SHA256" "$ZIP_NAME" > "$SHA_PATH"
  cat > "$MANIFEST_PATH" <<EOF
{
  "version": "$VERSION",
  "sha256": "$SHA256",
  "size": $SIZE
}
EOF
fi

SHA256="$(awk '{print $1}' "$SHA_PATH")"

echo "==> Verifying archive extraction and code signature"
VERIFY_DIR="$(mktemp -d)"
trap 'rm -rf "$VERIFY_DIR"' EXIT
/usr/bin/ditto -x -k "$ZIP_PATH" "$VERIFY_DIR"
/usr/bin/codesign --verify --deep --strict "$VERIFY_DIR/Mako.app"
EXTRACTED_VER="$("$VERIFY_DIR/Mako.app/Contents/MacOS/mako-service" version)"
if [ "$EXTRACTED_VER" != "$VERSION" ]; then
  echo "Extracted mako-service version mismatch: got '$EXTRACTED_VER', want '$VERSION'" >&2
  exit 1
fi
rm -rf "$VERIFY_DIR"
trap - EXIT

if [ -f "$CASK_TEMPLATE" ]; then
  echo "==> Rendering Homebrew Cask to $CASK_OUT"
  sed -e "s/__VERSION__/${VERSION}/g" -e "s/__SHA256__/${SHA256}/g" "$CASK_TEMPLATE" > "$CASK_OUT"
fi

echo "==> Release artifacts ready in $DIST:"
ls -lh "$ZIP_PATH" "$SHA_PATH" "$MANIFEST_PATH" "$CASK_OUT"
