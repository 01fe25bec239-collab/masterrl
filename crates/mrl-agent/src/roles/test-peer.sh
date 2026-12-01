#!/usr/bin/env bash
# Run as root on an isolated Linux CI runner.
set -euo pipefail
cd "$(dirname "$0")"
ns=mrl-test-$$
bridge=mrlbr$$
cleanup() {
  for suffix in role peer third; do
    ip netns pids "$ns-$suffix" 2>/dev/null | xargs -r kill || true
    ip netns del "$ns-$suffix" 2>/dev/null || true
  done
  ip link del "$bridge" 2>/dev/null || true
}
trap cleanup EXIT
ip link add "$bridge" type bridge
ip link set "$bridge" up
i=0
for suffix in role peer third; do
  i=$((i+1))
  name="$ns-$suffix"
  ip netns add "$name"
  ip link add "p$$-$i" type veth peer name eth0 netns "$name"
  ip link set "p$$-$i" master "$bridge"
  ip link set "p$$-$i" up
  ip -n "$name" addr add "192.0.2.$i/24" dev eth0
  ip -n "$name" link set lo up
  ip -n "$name" link set eth0 up
done
ip netns exec "$ns-role" python3 peer_filter.py 192.0.2.2 8000
ip netns exec "$ns-role" python3 -m http.server --bind 192.0.2.1 8000 &
ip netns exec "$ns-peer" curl --noproxy '*' --fail --retry-connrefused --retry 4 --max-time 2 http://192.0.2.1:8000/ >/dev/null
if ip netns exec "$ns-third" curl --noproxy '*' --max-time 2 http://192.0.2.1:8000/; then exit 1; fi
