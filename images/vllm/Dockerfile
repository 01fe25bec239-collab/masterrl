# Build from the repository root for linux/amd64.
FROM ghcr.io/astral-sh/uv:0.11.28@sha256:0f36cb9361a3346885ca3677e3767016687b5a170c1a6b88465ec14aefec90aa AS uv
FROM python:3.12.13-slim-trixie@sha256:229a2c5bfa27522db7815ea81f9bed70af17ccb9de9fc7ad142b1877b5830d36
COPY --from=uv /uv /usr/local/bin/uv
COPY python/adapters/mrl-adapter-trl/runtimes/rollout.lock /tmp/rollout.lock
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libnuma1 \
 && rm -rf /var/lib/apt/lists/* \
 && uv pip install --system --only-binary :all: --require-hashes --no-cache -r /tmp/rollout.lock \
 && useradd -m -u 10001 worker
USER worker
ENV HF_HUB_OFFLINE=1
ENTRYPOINT ["trl", "vllm-serve"]
CMD ["--model", "/model", "--host", "127.0.0.1", "--port", "8000", "--enforce-eager", "--max-model-len", "512", "--gpu-memory-utilization", "0.45"]
COPY images/vllm/ready.py /opt/ready.py
HEALTHCHECK --interval=5s --timeout=5s CMD ["python", "/opt/ready.py", "127.0.0.1", "8000", "/model"]
COPY images/vllm/archive.py /opt/rollout/archive.py
ENV PYTHONPATH=/opt/rollout
COPY images/vllm/spike.py /opt/spike.py
