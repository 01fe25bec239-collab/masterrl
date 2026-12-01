#!/usr/bin/env bash
# Resolve the Linux wheel set used by the rollout server.
set -euo pipefail
cd "$(dirname "$0")"
printf '%s\n' 'trl[vllm]==1.17.1' 'vllm==0.32.0' |
  uv pip compile - --python-version 3.12 --python-platform x86_64-manylinux_2_35 \
    --only-binary :all: --generate-hashes --no-annotate \
    --custom-compile-command runtimes/lock-rollout.sh -o rollout.lock >/dev/null
