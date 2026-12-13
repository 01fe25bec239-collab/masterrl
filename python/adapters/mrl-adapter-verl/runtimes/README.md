The agent embeds the locked CPU project and stages it with mrl-runtime and
mrl-rewards. The lock covers Linux amd64 and Apple Silicon. For local adapter
tests use Python 3.12 and uv 0.11.28 and run `uv sync --locked` in the package.

Choose one CPU trainer or two explicitly pinned CPU trainers in the same pool.
For two machines select verl, full updates, FP32 or auto, and the P44 `ddp`
group option. This profile uses Ray to sample on the second member. The first
member updates the model and writes the verified two-shard HF checkpoint.
Run Link Doctor with the first member listening. Use P44's private worker
network on Linux. The Mac supports loopback Ray tests. Use the Linux workflow
for the full two-agent test.

Grouped methods require synchronous rollout. Experimental PPO also accepts
`one_step_off` and `async` with `rollout.sync.max_policy_lag` set to 1.
Use `seeds.global` to reproduce a run. PPO trains its own value head.
Use the shared worker suite in `tests/test_conformance.py` for all seven methods.

Ray gets one CPU and 96 MiB of object storage per member. Reserve at least two
CPUs per machine and allow for model copies, gradients, Adam and Ray. The
scheduler sends a fresh credential to each member through UpdateCredentials.
Never put the token in submitted configuration. No GPU profile is verified.
