#!/usr/bin/env bash
set -euo pipefail
mount=$(mktemp -d)
install=$(mktemp -d)
trap 'hdiutil detach "$mount" >/dev/null 2>&1 || true; rm -rf "$install"; rmdir "$mount"' EXIT
hdiutil attach -nobrowse -mountpoint "$mount" apps/desktop/release/candidate/*.dmg
ditto "$mount/MasterRL.app" "$install/MasterRL.app"
node apps/desktop/scripts/first-run.js "$install/MasterRL.app/Contents/MacOS/MasterRL"
rm -rf "$install/MasterRL.app"
test ! -e "$install/MasterRL.app"
