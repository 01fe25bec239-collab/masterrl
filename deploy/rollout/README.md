# Direct rollout networking on Linux and WSL2

The agent uses a private Docker namespace for each rollout. On the rollout host,
a root-owned helper restricts the measured listener address and port to the
trainer's IP. On the trainer host, the helper restricts the container's egress
to the measured rollout endpoint. The vLLM health check runs inside its
own container.

Install Python 3.11 or later and nftables. Place the helper at
/usr/local/libexec/mrl-rollout-network, owned by root and mode 0755. Grant the
agent account only this command in sudoers. The helper accepts only its open
and close operations and never invokes a shell.

    mrl-agent-user ALL=(root) NOPASSWD: /usr/local/libexec/mrl-rollout-network

On each host create /etc/masterrl (root, mode 0755) and
/etc/masterrl/rollout-network.toml (root, mode 0644). For
example, on the rollout laptop with agent UID 1000 and the other laptop at
192.168.1.21:

    [[allow]]
    uid = 1000
    local = "192.168.1.20"
    peer = "192.168.1.21"
    ports = [29500]

On the trainer laptop set local to its own address and peer to the rollout
laptop address. Use the same addresses when running Link Doctor. The helper
refuses routes outside the policy. Keep the agent account out of other sudo
rules. The trainer must use a digest-pinned Docker runtime for direct rollout.
