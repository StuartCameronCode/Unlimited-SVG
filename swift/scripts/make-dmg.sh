#!/bin/zsh
# Builds "Unlimited SVG.app" and packages it as a drag-to-Applications disk image in swift/build/.
# The app is ad-hoc signed and not notarised: fine for local testing.
set -euo pipefail
ROOT="${0:A:h:h}"
APP="$("$ROOT/scripts/build-app.sh" | tail -1)"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$APP/Contents/Info.plist")"
DMG="$ROOT/build/Unlimited-SVG-$VERSION.dmg"
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

ditto "$APP" "$STAGING/Unlimited SVG.app"
ln -s /Applications "$STAGING/Applications"
cat > "$STAGING/Read Me.txt" <<'TXT'
Unlimited SVG

1. Drag "Unlimited SVG" onto the Applications folder.
2. Open it from Applications. The first time, macOS may say it can't check the app for malicious
   software because it isn't notarised: Control-click the app, choose Open, then Open again (or allow it
   in System Settings > Privacy & Security). If macOS says the app is damaged, run:
       xattr -dr com.apple.quarantine "/Applications/Unlimited SVG.app"
3. On first launch, download the model (about 6.7 GB) or choose a folder that already holds it.

Drop images onto the window to convert them. In Finder, right-click images and choose
Services > Convert to SVG to save <name>.svg next to each one. If the service doesn't appear,
open the app once from Applications, or log out and back in.

Requires an Apple Silicon Mac with macOS 14 or later and about 10 GB of free memory.
TXT

rm -f "$DMG"
hdiutil create -volname "Unlimited SVG" -srcfolder "$STAGING" -fs HFS+ -format UDZO -ov "$DMG" -quiet
hdiutil verify "$DMG" -quiet
echo "$DMG"
