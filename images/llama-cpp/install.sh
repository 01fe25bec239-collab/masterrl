#!/usr/bin/env bash
# Provision the upstream tools inside a disposable Python 3.12 worker environment.
set -euo pipefail
python="${1:?Give the worker Python executable}"
dest="$("$python" -I -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,12); print(sys.prefix)')/share"
mkdir -p "$dest"
target="$dest/mrl-llama-b9000"
test ! -e "$target" || { echo "The llama.cpp tools are already installed." >&2; exit 1; }
tmp="$(mktemp -d "$dest/.llama.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) platform=macos-arm64; sha=e4531e819dd9fe4add199db998df55cf8bd20e18a67cbd1449b49409dc01c642 ;;
    Linux-x86_64) platform=ubuntu-x64; sha=4cd8ffbb0425c49c50b56ff6b3d0a9add9ad1ae469611b9edd038e20d6cdab36 ;;
    *) echo "Use a Linux x64 or Apple silicon worker." >&2; exit 1 ;;
esac
commit=1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e
fetch() {
    curl --retry 3 --proto '=https' --proto-redir '=https' -fsSL "$1" -o "$tmp/archive"
    echo "$2  $tmp/archive" | shasum -a 256 -c -
    tar xzf "$tmp/archive" -C "$tmp"
}
fetch "https://github.com/ggml-org/llama.cpp/releases/download/b9000/llama-b9000-bin-$platform.tar.gz" "$sha"
fetch "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$commit" 910132208d4f206252da7c34b3d345c3877b7a02f392d6162a00a906518efc58
root="$tmp/llama-b9000"
mv "$tmp/llama.cpp-$commit/"{convert_hf_to_gguf.py,gguf-py} "$root/"
# The upstream Llama converter imports SentencePiece. Keep it private to that tool.
uv pip install --python "$python" --target "$root/lib" --require-hashes --only-binary :all: -r - <<'PINS'
sentencepiece==0.2.1 --hash=sha256:d9381351182ff9888cc80e41c632e7e274b106f450de33d67a9e8f6043da6f76 --hash=sha256:0cdfecef430d985f1c2bcbfff3defd1d95dae876fbd0173376012d2d7d24044b
PINS
cp "$(dirname "$0")/"{supervise,service}.py "$root/"
mv "$root" "$target"
