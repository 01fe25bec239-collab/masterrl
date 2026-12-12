#!/bin/sh
# The database has no TCP listener. Only this service account can open its socket.
set -eu
umask 077
base="$HOME/.local/share/masterrl-team"
cd -P "$base/current"
export PATH="$PWD/postgres/bin:$PATH"
mkdir -p "$base/socket" "$base/data" "$base/objects"
if [ ! -s "$base/pg/PG_VERSION" ]; then
  stage=$(mktemp -d "$base/init.XXXXXXXX")
  initdb -D "$stage" -U masterrl --auth-local=trust --auth-host=reject -E UTF8 --no-locale
  mv "$stage" "$base/pg"
fi
pgctl() { pg_ctl -D "$base/pg" -w "$@"; }
if ! pgctl status >/dev/null 2>&1; then
  pgctl start -l "$base/postgres.log" -o "-h '' -k '$base/socket'"
fi
trap 'rm -f server.pid; pgctl stop -m fast || true' EXIT
export MRL_DATABASE__URL="postgres://masterrl@localhost/postgres?host=$base/socket"
export MRL_PGBUNDLE__DATA_DIR="$base/data"
export MRL_OBJECT_STORE__URL="file://$base/objects"
export MRL_KEYCHAIN__BACKEND=file
./mrl-server --config settings.toml --mode team --headless &
pid=$!
printf "%s\n" "$pid" > server.pid
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; exit 0' INT TERM
wait "$pid"
