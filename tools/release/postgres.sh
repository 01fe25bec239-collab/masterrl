#!/usr/bin/env bash
# Build a relocatable, local-only PostgreSQL prefix on each Unix target.
set -euo pipefail
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
prefix="$PWD/target/postgres"
# The Rust cache restores target/, which can include an earlier build. Always rebuild.
rm -rf "$prefix"
cd "$dir"
if [[ -n "${MRL_PG_SOURCE:-}" ]]; then
  cp "$MRL_PG_SOURCE" source.tar.bz2
else
  curl --retry 3 -fsSL https://ftp.postgresql.org/pub/source/v17.10/postgresql-17.10.tar.bz2 -o source.tar.bz2
fi
echo "078a03516dcdbdb705fecaf415ea3d13a956c589e46f09fed68a06fb00598c90  source.tar.bz2" | shasum -a 256 -c -
tar xjf source.tar.bz2
cd postgresql-17.10
if [[ "$(uname)" == Darwin ]]; then
  # Set the install name at link time so relocated clients load their own libpq.
  # shellcheck disable=SC2016
  sed -i '' 's|install_name .$(libdir)/lib|install_name '\''@loader_path/../lib/lib|' src/Makefile.shlib
fi
./configure --disable-rpath --prefix="$prefix" --without-icu --without-readline --disable-nls
make -s -j4
make -s install
if [[ "$(uname)" == Linux ]]; then
  for program in "$prefix"/bin/*; do
    # shellcheck disable=SC2016
    if file "$program" | grep -q ELF; then patchelf --set-rpath '$ORIGIN/../lib' "$program"; fi
  done
fi
cp COPYRIGHT "$prefix"
