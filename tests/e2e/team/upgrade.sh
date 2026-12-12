#!/bin/sh
# Isolated service manager and a disposable home. No changes to the host's services.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export HOME="$tmp" PATH="$tmp/bin:$PATH"
base="$HOME/.local/share/masterrl-team"
mkdir -p "$tmp/bin" "$base/good" "$tmp/archive/postgres/bin"
for tool in mrl-server postgres/bin/pg_ctl; do
  printf '#!/bin/sh\nexit 0\n' > "$tmp/archive/$tool"
  chmod +x "$tmp/archive/$tool"
done
for command in systemctl launchctl; do
  cat > "$tmp/bin/$command" <<'SH'
#!/bin/sh
echo "$*" >> "$HOME/calls"
case "$*" in
  *restart*|*bootstrap*)
    current=$(readlink "$HOME/.local/share/masterrl-team/current")
    case "$current" in
      */killed) kill -KILL "$PPID"; exit 1;;
      */fail) exit 1;;
      */slow) touch "$HOME/started"; sleep 2; exit 1;;
    esac
    ;;
esac
SH
done
printf '#!/bin/sh\nexit 0\n' > "$tmp/bin/curl"
chmod +x "$tmp/bin/"*
ln -s "$base/good" "$base/current"
settings() {
  printf '[team.bootstrap]\nowner = "owner"\naddress = "https://team:%s"\n' "$1"
}
settings 8443 > "$base/good/settings.toml"
stage() {
  mkdir "$base/$1"
  settings "$2" > "$base/$1/settings.toml"
  tar -czf "$base/$1/team.tar.gz" -C "$tmp/archive" .
  cp "$root/crates/mrl-server/src/modules/team/run.sh" "$base/$1/run"
  cp "$root/crates/mrl-server/src/modules/team/install.sh" "$base/$1/install.sh"
}
attempt() { (cd "$base/$1" && sh install.sh); }
stage changed 8444
if attempt changed; then echo "accepted a different address"; exit 1; fi
test ! -e "$HOME/calls"
stage killed 8443
if attempt killed; then exit 1; fi
test "$(readlink "$base/current")" = "$base/killed"
stage fail 8443
if attempt fail; then exit 1; fi
test "$(readlink "$base/current")" = "$base/good"
stage slow 8443
stage raced 8443
attempt slow & pid=$!
for _ in $(seq 1 20); do test ! -e "$HOME/started" || break; sleep 0.1; done
test -e "$HOME/started"
if attempt raced; then exit 1; fi
wait "$pid" && exit 1
test "$(readlink "$base/current")" = "$base/good"
echo "Upgrade guards passed"
