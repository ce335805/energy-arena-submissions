#!/bin/sh
# Install / remove the launchd jobs (per user, ~/Library/LaunchAgents). Run only when you want automatic daily runs.
#   sh pipeline/schedule/install.sh            install + load
#   sh pipeline/schedule/install.sh --remove   unload + delete
set -eu
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$HOME/Library/LaunchAgents"
for g in price rest; do
  label="de.energyarena.$g"; target="$DEST/$label.plist"
  launchctl bootout "gui/$(id -u)" "$target" 2>/dev/null || true
  if [ "${1:-}" = "--remove" ]; then rm -f "$target"; echo "removed $label"; continue; fi
  mkdir -p "$DEST" "$REPO/pipeline/logs"
  sed "s|__REPO__|$REPO|g" "$REPO/pipeline/schedule/$label.plist" > "$target"
  plutil -lint "$target" >/dev/null
  launchctl bootstrap "gui/$(id -u)" "$target"
  echo "installed $label → $target"
done
