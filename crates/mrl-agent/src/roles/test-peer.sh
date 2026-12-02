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

# Exercise the installed helper's real kernel rules before Docker's DNAT.
ip netns exec "$ns-role" nft delete table inet mrl_role
helper="$(cd ../../../.. && pwd)/deploy/rollout/mrl-rollout-network"
install_guard() {
  ip netns exec "$ns-role" python3 - "$helper" "$1" <<'PY'
import os
import runpy
import sys
import tempfile
from pathlib import Path

main = runpy.run_path(sys.argv[1])["main"]
with tempfile.TemporaryDirectory() as temp:
    policy = Path(temp) / "rollout-network.toml"
    policy.write_text(
        f'[[allow]]\nuid = {int(os.environ.get("SUDO_UID", "0"))}\n'
        'local = "192.0.2.1"\npeer = "192.0.2.2"\nports = [8000]\n'
        f'[[allow]]\nuid = {int(os.environ.get("SUDO_UID", "0"))}\n'
        'local = "192.0.2.1"\npeer = "192.0.2.3"\nports = [8000]\n',
        encoding="utf-8",
    )
    main.__globals__["CONFIG"] = policy
    main.__globals__["LOCK"] = Path(temp) / "lock"
    if sys.argv[2] == "listen":
        try:
            main(["listen", "a" * 16, "192.0.2.1", "8000", "192.0.2.4"])
        except ValueError as error:
            assert "outside" in str(error)
        else:
            raise AssertionError("an unapproved peer was accepted")
        main(["listen", "a" * 16, "192.0.2.1", "8000", "192.0.2.2"])
        main(["listen", "a" * 16, "192.0.2.1", "8000", "192.0.2.2"])
        try:
            main(["listen", "b" * 16, "192.0.2.1", "8000", "192.0.2.3"])
        except ValueError as error:
            assert "Another rollout owns" in str(error)
        else:
            raise AssertionError("two attempts own the same listening address and port")
    else:
        main(["close", "a" * 16])
        main(["close", "a" * 16])
PY
}
install_guard listen
ip netns exec "$ns-peer" curl --noproxy '*' --fail --max-time 2 http://192.0.2.1:8000/ >/dev/null
if ip netns exec "$ns-third" curl --noproxy '*' --max-time 2 http://192.0.2.1:8000/; then exit 1; fi
install_guard close
ip netns exec "$ns-third" curl --noproxy '*' --fail --max-time 2 http://192.0.2.1:8000/ >/dev/null
