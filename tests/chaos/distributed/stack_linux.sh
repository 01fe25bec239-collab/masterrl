#!/usr/bin/env bash
# Run this on a disposable Linux CI runner with bubblewrap and user namespaces.
# Pin the two handles for nsenter. The agent user owns the new user namespace.
set -euo pipefail
network=/run/mrl-trainers-$(printf '127.0.0.1,127.0.0.1' | sha256sum | cut -d' ' -f1)
sudo mkdir "$network"
cleanup() {
    if [[ -n ${holder:-} ]]; then kill "$holder" 2>/dev/null || true; fi
    for kind in net user; do
        sudo umount "$network/$kind" 2>/dev/null || true
        sudo rm -f "$network/$kind"
    done
    sudo rmdir "$network"
}
trap cleanup EXIT
unshare --user --map-current-user --net sleep infinity &
holder=$!
for _ in {1..100}; do
    if [[ $(readlink "/proc/$holder/ns/net") != "$(readlink /proc/self/ns/net)" ]]; then break; fi
    sleep 0.05
done
[[ $(readlink "/proc/$holder/ns/net") != "$(readlink /proc/self/ns/net)" ]]
for kind in user net; do
    sudo touch "$network/$kind"
    sudo mount --bind "/proc/$holder/ns/$kind" "$network/$kind"
done
sudo nsenter --net="$network/net" ip link set lo up
nsenter --user="$network/user" --net="$network/net" --preserve-credentials \
    python3 -c 'import socket; assert socket.if_nameindex() == [(1, "lo")]'
uv run --no-project python tests/chaos/distributed/stack_run.py
