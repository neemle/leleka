#!/bin/sh
# Local unsigned developer bundle. No install, server access or model loading.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "$(uname -m)" in
  arm64) rid=osx-arm64 ;;
  x86_64) rid=osx-x64 ;;
  *) echo "Unsupported macOS architecture" >&2; exit 1 ;;
esac
test "$(uname -s)" = Darwin
cargo build --locked --manifest-path "$repo/desktop-core/Cargo.toml" -j 2
bundle="$repo/artifacts/desktop/Leleka Preview.app"
mkdir -p "$bundle/Contents/MacOS"
dotnet publish "$repo/desktop/Leleka.Desktop.csproj" -r "$rid" --self-contained true \
  -p:UseSharedCompilation=false \
  -p:NuGetLockFilePath="$repo/artifacts/desktop/packages-$rid.lock.json" \
  -o "$bundle/Contents/MacOS" --nologo
cat > "$bundle/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>dev.leleka.preview</string>
  <key>CFBundleName</key><string>Leleka Preview</string>
  <key>CFBundleDisplayName</key><string>Leleka Preview</string>
  <key>CFBundleExecutable</key><string>Leleka.Desktop</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
printf '%s\n' "$bundle"
