"""Install a role's input filter inside its fresh attempt network namespace."""

import argparse
import ipaddress
import pathlib
import subprocess


def install(peer, port):
    peer = ipaddress.ip_address(peer)
    if isinstance(peer, ipaddress.IPv6Address) and peer.scope_id is not None:
        raise ValueError("Use an IPv6 address without an interface suffix")
    if peer.is_loopback or peer.is_unspecified or peer.is_multicast:
        raise ValueError("Use the peer machine's unicast address")
    if not 1 <= port <= 65535:
        raise ValueError("Use a port between 1 and 65535")
    if pathlib.Path("/proc/self/ns/net").samefile("/proc/1/ns/net"):
        raise RuntimeError("The role needs its own network namespace")
    family = "ip" if peer.version == 4 else "ip6"
    neighbors = "{ nd-neighbor-solicit, nd-neighbor-advert }"
    # One atomic transaction before the listener starts. Namespace deletion removes it.
    subprocess.run(
        ["nft", "-f", "-"],
        input=f"""create table inet mrl_role
add chain inet mrl_role input {{ type filter hook input priority -10; policy drop; }}
add rule inet mrl_role input iifname "lo" accept
add rule inet mrl_role input icmpv6 type {neighbors} ip6 hoplimit 255 accept
add rule inet mrl_role input {family} saddr {peer} tcp dport {port} accept
""",
        text=True,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peer")
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    install(args.peer, args.port)
