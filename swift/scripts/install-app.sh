#!/bin/zsh
# Builds the app, installs it in ~/Applications and registers its Finder service.
set -euo pipefail
ROOT="${0:A:h:h}"
APP="$("$ROOT/scripts/build-app.sh" | tail -1)"
DEST="${INSTALL_DIR:-$HOME/Applications}"
mkdir -p "$DEST"
osascript -e 'tell application id "org.unlimitedsvg.UnlimitedSVG" to quit' 2>/dev/null || true
rm -rf "$DEST/Unlimited SVG.app"
ditto "$APP" "$DEST/Unlimited SVG.app"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$DEST/Unlimited SVG.app"
/System/Library/CoreServices/pbs -update
echo "Installed $DEST/Unlimited SVG.app"
echo "Finder: right-click an image ▸ Services (or Quick Actions) ▸ Convert to SVG"
