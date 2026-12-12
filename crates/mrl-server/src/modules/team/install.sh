#!/bin/sh
# Executed in a fresh private staging directory after the package checksum matches.
set -eu
umask 077
base="$HOME/.local/share/masterrl-team"
# The kernel releases the lock even if SSH disconnects or the installer is killed.
if [ "$#" = 0 ]; then
  if [ "$(uname -s)" = Darwin ]; then
    exec lockf -k -t 0 "$base/install.lock" sh install.sh locked
  else
    exec flock -n "$base/install.lock" sh install.sh locked
  fi
fi
identity() {
  awk '/^\[/ { bootstrap = ($0 == "[team.bootstrap]") }
       bootstrap && /^(owner|address) = / { print }
       /^supabase_url = / { print }' "$1" | sort
}
previous=$(readlink "$base/current" || true)
# An interrupted switch has not passed readiness. Never promote it to the fallback.
if [ -f "$base/previous" ]; then previous=$(cat "$base/previous"); fi
if [ -n "$previous" ]; then
  identity "$previous/settings.toml" > previous.identity
  identity settings.toml > proposed.identity
  if [ ! -s previous.identity ] || ! cmp -s previous.identity proposed.identity; then
    echo "Upgrade with the original team address and owner." >&2
    exit 1
  fi
fi
tar -xzf team.tar.gz
rm team.tar.gz
chmod 700 run
./mrl-server --version
postgres/bin/pg_ctl --version
if grep -q 'cert_path' settings.toml; then
  test -s ../cert.pem && test -s ../key.pem || exit 1
fi
stage=$PWD
cd "$base"
switch_to() {
  ln -s "$1" "$stage/next"
  if [ "$(uname -s)" = Darwin ]; then mv -fh "$stage/next" current
  else mv -Tf "$stage/next" current; fi
}
start() {
  if [ "$(uname -s)" = Darwin ]; then
    launchctl bootout "gui/$(id -u)/dev.masterrl.team" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$plist"
  else
    systemctl --user daemon-reload
    systemctl --user enable masterrl-team.service
    systemctl --user restart masterrl-team.service
  fi
}
rollback() {
  trap - EXIT HUP INT TERM
  if [ "$(readlink current || true)" = "$stage" ]; then
    if [ -n "$previous" ]; then
      switch_to "$previous"
      start
    else
      if [ "$(uname -s)" = Darwin ]; then
        launchctl bootout "gui/$(id -u)/dev.masterrl.team" 2>/dev/null || true
      else
        systemctl --user disable --now masterrl-team.service || true
      fi
      rm -f current
    fi
    rm -f previous
  fi
  exit 1
}
if [ "$(uname -s)" = Darwin ]; then
  plist="$HOME/Library/LaunchAgents/dev.masterrl.team.plist"
  mkdir -p "$HOME/Library/LaunchAgents"
  cat > "$plist.new" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>Label</key><string>dev.masterrl.team</string>
<key>ProgramArguments</key><array><string>/bin/sh</string><string>-c</string><string>exec "$HOME/.local/share/masterrl-team/current/run"</string></array>
<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
</dict></plist>
EOF
  mv "$plist.new" "$plist"
else
  unit="$HOME/.config/systemd/user/masterrl-team.service"
  mkdir -p "$HOME/.config/systemd/user"
  cat > "$unit.new" <<'EOF'
[Unit]
Description=MasterRL team server
[Service]
ExecStart=%h/.local/share/masterrl-team/current/run
Restart=always
RestartSec=4
KillMode=mixed
TimeoutStopSec=90
[Install]
WantedBy=default.target
EOF
  mv "$unit.new" "$unit"
fi
trap 'rollback' EXIT
trap 'exit 1' HUP INT TERM
printf '%s\n' "$previous" > previous.new
mv -f previous.new previous
switch_to "$stage"
start
for _ in $(seq 1 90); do
  if [ -s "$stage/server.pid" ]; then
    pid=$(cat "$stage/server.pid")
    if kill -0 "$pid" 2>/dev/null &&
       curl -fsS --max-time 2 http://127.0.0.1:9091/readyz >/dev/null 2>&1 &&
       test "$pid" = "$(cat "$stage/server.pid")" && kill -0 "$pid" 2>/dev/null; then
      rm -f previous
      trap - EXIT HUP INT TERM
      exit 0
    fi
  fi
  sleep 1
done
rollback
