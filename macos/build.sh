#!/usr/bin/env bash
# Build OpenSkydive.app with the Swift command line tools. Xcode is not needed.
#
#   ./build.sh                 build build/OpenSkydive.app
#   ./build.sh --open          build, then open it
#
# CODESIGN_IDENTITY  signing identity (default "-", an ad-hoc signature).
#                    macOS ties the Screen Recording and Accessibility grants
#                    to the signature. With an ad-hoc signature every rebuild
#                    counts as a new app and the grants have to be given again;
#                    with a real identity they survive rebuilds.
# CONFIG             release (default) or debug
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

CONFIG="${CONFIG:-release}"
IDENTITY="${CODESIGN_IDENTITY:--}"
APP="$HERE/build/OpenSkydive.app"
ICONSET="$HERE/build/AppIcon.iconset"

# 0.1.0a1 -> 0.1.0: bundle versions are numbers and dots only.
FULL_VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' ../openskydive/__init__.py)"
VERSION="${FULL_VERSION%%[a-z]*}"
BUILD="$(git -C "$HERE" rev-list --count HEAD 2>/dev/null || echo 1)"

xcrun swift build -c "$CONFIG" --product OpenSkydive
xcrun swift build -c "$CONFIG" --product skydive-icon
BIN="$(xcrun swift build -c "$CONFIG" --show-bin-path)"

rm -rf "$APP" "$ICONSET"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/OpenSkydive" "$APP/Contents/MacOS/OpenSkydive"
"$BIN/skydive-icon" "$ICONSET"
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
sed -e "s/@VERSION@/${VERSION:-0.1.0}/" -e "s/@BUILD@/$BUILD/" Resources/Info.plist > "$APP/Contents/Info.plist"

codesign --force --sign "$IDENTITY" --identifier ai.openskydive.OpenSkydive "$APP"

echo "Built $APP (version ${VERSION:-0.1.0}, build $BUILD)"
if [ "${1:-}" = "--open" ]; then
    open "$APP"
fi
