#!/usr/bin/env bash
set -euo pipefail

# The integration tests start their own clusters.
sudo mkdir -p /etc/postgresql-common/createcluster.d
echo "create_main_cluster = false" | sudo tee /etc/postgresql-common/createcluster.d/no-main.conf

sources=$(mktemp -d)
trap 'rm -rf "$sources"' EXIT
chmod 755 "$sources"
cp /etc/apt/sources.list.d/ubuntu.sources "$sources/"
curl --fail --silent --show-error --location \
  https://www.postgresql.org/media/keys/ACCC4CF8.asc -o "$sources/postgresql.asc"
chmod 644 "$sources/postgresql.asc"
cat > "$sources/pgdg.sources" <<EOF
Types: deb
URIs: https://apt.postgresql.org/pub/repos/apt/
Suites: $(lsb_release -cs)-pgdg
Components: main
Signed-By: $sources/postgresql.asc
EOF

# Scope both operations to Ubuntu and the signed PostgreSQL repository.
apt_sources=(-o Dir::Etc::sourcelist=/dev/null -o "Dir::Etc::sourceparts=$sources")
sudo apt-get "${apt_sources[@]}" update
sudo apt-get "${apt_sources[@]}" install -y --no-install-recommends "$@"
