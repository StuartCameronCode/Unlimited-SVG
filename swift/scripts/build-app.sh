#!/bin/zsh
# Builds "Unlimited SVG.app" (Release) into swift/build/.
set -euo pipefail
ROOT="${0:A:h:h}"
cd "$ROOT/App"
if command -v xcodegen >/dev/null; then
  xcodegen generate --quiet
fi
xcodebuild build \
  -project UnlimitedSVG.xcodeproj -scheme UnlimitedSVG -configuration Release \
  -destination 'platform=macOS' -derivedDataPath "$ROOT/.build/app" \
  -skipPackagePluginValidation -skipMacroValidation -quiet
mkdir -p "$ROOT/build"
rm -rf "$ROOT/build/Unlimited SVG.app"
ditto "$ROOT/.build/app/Build/Products/Release/Unlimited SVG.app" "$ROOT/build/Unlimited SVG.app"
echo "$ROOT/build/Unlimited SVG.app"
