#!/bin/sh
# Run on the target OS with a relocatable PostgreSQL distribution.
set -eu
server=${1:?Pass the mrl-server executable}
pg=${2:?Pass the PostgreSQL distribution root}
case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=macos ;;
  *) echo "Package on Linux or macOS." >&2; exit 1 ;;
esac
case "$(uname -m)" in
  arm64|aarch64) arch=aarch64 ;;
  x86_64) arch=x86_64 ;;
  *) echo "Use an ARM64 or x86-64 machine." >&2; exit 1 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$server" --version
"$pg/bin/pg_ctl" --version
cp "$server" "$tmp/mrl-server"
pg=$(cd "$pg" && pwd -P)
cp -R "$pg" "$tmp/postgres"
tar -czf "mrl-team-$os-$arch.tar.gz" -C "$tmp" mrl-server postgres
