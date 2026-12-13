#!/usr/bin/env bash
set -euo pipefail
cd apps/desktop
candidate=$PWD/release/candidate
smoke() { xvfb-run -a node scripts/first-run.js "$@"; }
# Exercise each package manager's actual installation layout on the disposable VM.
sudo apt-get install -y "$candidate"/*.deb
smoke /opt/MasterRL/masterrl
sudo dpkg -r masterrl
test ! -e /opt/MasterRL/masterrl
sudo rpm -i --nodeps "$candidate"/*.rpm
smoke /opt/MasterRL/masterrl
sudo rpm -e masterrl
test ! -e /opt/MasterRL/masterrl
# Keep the loopback override in a separate, throwaway RC1 only.
node scripts/build-release.js --local-feed
pnpm exec electron-builder --config electron-builder.yml --publish never --linux AppImage \
  -c.extraMetadata.version=1.0.0-rc.1 -c.directories.output=release/rc1
cp release/rc1/*.AppImage release/installed.AppImage
image="$PWD/release/installed.AppImage"
chmod +x "$image"
mkdir release/extracted
(cd release/extracted && "$image" --appimage-extract >/dev/null)
export APPIMAGE="$image"
profile=$(mktemp -d)
trap 'rm -rf "$profile"' EXIT
smoke release/extracted/squashfs-root/masterrl --update "$profile"
cmp "$image" "$candidate"/*.AppImage
rm -rf release/extracted/squashfs-root
(cd release/extracted && "$image" --appimage-extract >/dev/null)
smoke release/extracted/squashfs-root/masterrl --resume "$profile"
rm -rf release/extracted "$image" "$image.previous"
