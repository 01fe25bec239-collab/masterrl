# Direct rollout networking on Linux and WSL2

The agent uses a private Docker namespace for each rollout. On the rollout host,
an optional root-owned helper installs one ingress rule for the measured
listener address and port. The rule drops connections from every other IP
before Docker forwards them. It also blocks local connections to the published
host port. The vLLM health check runs inside the container.

Install Python 3.11 or later and nftables. Place the helper at
/usr/local/libexec/mrl-rollout-network, owned by root and mode 0755. Grant the
agent account only this command in sudoers. The helper accepts only its open
and close operations and never invokes a shell.

    mrl-agent-user ALL=(root) NOPASSWD: /usr/local/libexec/mrl-rollout-network

Create /etc/masterrl/rollout-network.toml, owned by root and mode 0644. For
example, on the rollout laptop with agent UID 1000 and the other laptop at
192.168.1.21:

    [[allow]]
    uid = 1000
    local = "192.168.1.20"
    peer = "192.168.1.21"
    ports = [29500]

Use the same listener and peer addresses when running Link Doctor. The helper
refuses routes outside this file. Keep the agent account out of other sudo
rules. The trainer must use a digest-pinned Docker runtime for direct rollout.
