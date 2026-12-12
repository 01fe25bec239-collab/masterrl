#!/bin/sh
# Executed in a fresh private staging directory after the package checksum matches.
set -eu
umask 077
base="$HOME/.local/share/masterrl-team"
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
# Atomic switch. Never overwrite the last good release during upload.
ln -s "$stage" "$stage/next"
if [ "$(uname -s)" = Darwin ]; then
  mv -fh "$stage/next" current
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
  launchctl bootout "gui/$(id -u)/dev.masterrl.team" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$plist"
else
  mv -Tf "$stage/next" current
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
  systemctl --user daemon-reload
  systemctl --user enable masterrl-team.service
  systemctl --user restart masterrl-team.service
fi
for attempt in $(seq 1 90); do
  if curl -fsS --max-time 2 http://127.0.0.1:9091/readyz >/dev/null 2>&1; then exit 0; fi
  sleep 1
done
exit 1
