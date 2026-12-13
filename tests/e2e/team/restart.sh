#!/bin/sh
# Smoke-test a local release archive without registering a user service.
set -eu
archive=${1:?Pass the team archive built on this OS and CPU}
runner=$(cd "$(dirname "$0")/../../.." && pwd)/crates/mrl-server/src/modules/team/run.sh
home=$(mktemp -d /tmp/mrl-team.XXXXXXXX)
export HOME="$home"
base="$HOME/.local/share/masterrl-team"
export PATH="$base/current/postgres/bin:$PATH"
stop() {
  if [ -n "${pid:-}" ]; then
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" || true
    pid=
  fi
}
cleanup() {
  stop
  if [ -f "$base/pg/postmaster.pid" ]; then pg_ctl -D "$base/pg" -w stop -m fast; fi
  rm -rf "$home"
}
trap cleanup EXIT
mkdir -p "$base/current"
tar -xzf "$archive" -C "$base/current"
cat > "$base/current/settings.toml" <<'CONF'
[server.listeners]
api = "127.0.0.1:48143"
grpc = "127.0.0.1:48144"
internal = "127.0.0.1:48145"
[auth]
supabase_url = "http://127.0.0.1:48146"
supabase_anon_key = "public-anon"
keychain_service = "masterrl-team-test"
[team.bootstrap]
name = "Lab"
address = "http://127.0.0.1:48143"
transport = "ssh"
owner = "09db70aa-a971-4565-a33e-f9c22ab4cc93"
CONF
for pass in 1 2; do
  sh "$runner" &
  pid=$!
  for _ in $(seq 1 100); do
    kill -0 "$pid"
    if curl --max-time 1 -fs http://127.0.0.1:48145/readyz >/dev/null; then break; fi
    sleep 1
  done
  curl --max-time 1 -fs http://127.0.0.1:48145/readyz >/dev/null
  id=$(psql -X -h "$base/socket" -U masterrl -d postgres -Atc \
    "SELECT s.org_id,b.principal_id FROM team_settings s JOIN role_bindings b USING(org_id) WHERE b.role='owner'")
  test -n "$id" && test "$id" = "${first:-$id}" || exit 1
  first=$id
  stop
  echo "Boot $pass passed"
done
