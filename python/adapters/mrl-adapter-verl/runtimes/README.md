The package lock is the CPU runtime for Linux amd64 and Apple Silicon.
Use Python 3.12 and uv 0.11.28. Run `uv sync --locked` from the package.
The project needs the sibling mrl-runtime and mrl-rewards source trees at the
relative paths in uv.lock. Agent projects go under runtimes/uv-sha256-<lock hash>.

Use one fresh worker process per attempt. Ray gets one CPU and 96 MiB of
object storage per member. Reserve at least two CPUs on the trainer and allow
for two model copies, gradients, Adam and Ray. The two-rank CPU test supplies
the P44 measured endpoints and a shared random MRL_RAY_TOKEN in private
worker environments. Never put this token in submitted configuration.
Public multi-machine selection stays off until the scheduler, agent network
and credential path support Ray. No GPU profile is verified.
