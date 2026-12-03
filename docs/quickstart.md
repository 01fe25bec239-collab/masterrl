# Quickstart: train a tiny model on your CPU

About 30 minutes, most of it the first build. You import a tiny model, fine-tune it with LoRA, stop
and resume the run, then export the result and load it with plain Hugging Face Transformers. Works
on macOS and Linux, in bash or zsh. No GPU or account needed.

The desktop app has no training screens yet, so this guide uses the `mrl` command line and a few
calls to the server's API.

## 1. What you need

- Git, [Docker](https://docs.docker.com/get-docker/) (running), [Rust](https://rustup.rs),
  [uv](https://docs.astral.sh/uv/getting-started/installation/) and
  [jq](https://jqlang.org/download/).
- About 15 GB of free disk and 8 GB of memory.

## 2. Build

```bash
git clone https://github.com/01fe25bec239-collab/masterrl.git
cd masterrl
cargo build --locked -p mrl-server -p mrl-agent -p mrl-cli --bins
uv sync --locked
uv run --locked python tools/fixtures/make_fixtures.py
```

The last command writes the tiny test model and the example datasets to `tests/fixtures/`.

## 3. Start the database and file storage

```bash
docker compose -f deploy/local/compose.yaml up -d --wait postgres seaweedfs
docker compose -f deploy/local/compose.yaml exec -T postgres createdb -U mrl mrl_quickstart
```

## 4. Start the server

This writes your settings to `~/mrl-quickstart/env.sh`, then starts the server. Keep this
terminal open.

```bash
mkdir -p ~/mrl-quickstart
echo "export MRL_LAUNCH_SECRET=$(openssl rand -hex 32) REPO=\"$PWD\"" > ~/mrl-quickstart/env.sh
cat >> ~/mrl-quickstart/env.sh <<'EOF'
export QS=~/mrl-quickstart
export PATH="$REPO/target/debug:$PATH"
export MRL_CONFIG=$QS/cli.toml
export MRL_DATABASE__URL=postgres://mrl:mrl-dev-only@127.0.0.1:55432/mrl_quickstart
export MRL_SERVER__LISTENERS__GRPC=127.0.0.1:9443
export MRL_ENGINES__DEV_ENGINES=true
export MRL_KEYCHAIN__BACKEND=file
export MRL_OBJECT_STORE__URL=s3://masterrl-dev
export MRL_OBJECT_STORE__ENDPOINT=http://127.0.0.1:8333
export AWS_ACCESS_KEY_ID=mrl-dev AWS_SECRET_ACCESS_KEY=mrl-dev-only AWS_REGION=us-east-1
# The server picks its port and prints it; later terminals read it from the log.
export MRL_SERVER=http://127.0.0.1:$(grep -o '"port":[0-9]*' $QS/server.log 2>/dev/null | tail -1 | cut -d: -f2)
# Calls the server's API: api GET /engines
api() { curl -sf -H "x-mrl-launch-secret: $MRL_LAUNCH_SECRET" -H 'content-type: application/json' \
  -X "$1" "$MRL_SERVER/api/v1$2" ${3:+-d "$3"}; }
EOF
source ~/mrl-quickstart/env.sh
mrl-server migrate
mrl-server --mode solo | tee $QS/server.log
```

It is ready when it prints a line like `{"event":"listening","grpc_port":9443,"port":56220}`.

## 5. Connect this computer

Open a second terminal in the `masterrl` folder. Do everything from here on in it.

```bash
source ~/mrl-quickstart/env.sh
```

Create a machine pool and an enrollment token, then set up the agent (the program that runs work
on this computer). The `ln` line shows the agent where the training engine's project is; the
desktop app does this for you.

```bash
POOL=$(api POST /pools '{"name":"my-computer"}' | jq -r .id)
TOKEN=$(api POST /pools/$POOL/enrollment-tokens '{}' | jq -r .token)
mkdir -p $QS/agent/runtimes $QS/export
echo "$MRL_LAUNCH_SECRET" > $QS/launch-secret
cat > $QS/agent.toml <<EOF
state_dir = "$QS/agent"
allowed_paths = ["$REPO/tests/fixtures", "$QS/export"]
[transfer]
server_url = "$MRL_SERVER"
server_launch_secret_file = "$QS/launch-secret"
EOF
TRL=$REPO/python/adapters/mrl-adapter-trl
ln -sfn $TRL $QS/agent/runtimes/uv-sha256-$(shasum -a 256 $TRL/uv.lock | cut -d' ' -f1)
mrl-agent --config $QS/agent.toml enroll --server 127.0.0.1:9443 --token $TOKEN
mrl-agent --config $QS/agent.toml run > $QS/agent.log 2>&1 &
until api GET /pools/$POOL/nodes | jq -e '.items[] | select(.status=="ONLINE")' >/dev/null; do sleep 2; done
echo "this computer is online"
```

The agent then checks that the training engine works here, which takes a few minutes the first
time. Wait for it:

```bash
until [ "$(api GET /engines | jq -r '.items[] | select(.name=="trl") | .versions[0].hardware.cpu')" = ENABLED ]
do sleep 5; done
echo "training engine ready"
```

## 6. Import the model and the data

```bash
mrl dev seed | tee $QS/seed.txt
```

This creates the `demo` project, imports `tiny-llama` and uploads two example datasets. Save
their ids, then accept the model's license (runs refuse a model until someone in the project
has):

```bash
MV=$(grep -o 'mv_[0-9A-Z]*' $QS/seed.txt | head -1)
DSV=$(grep -o 'sft.messages.v1 READY (dsv_[0-9A-Z]*' $QS/seed.txt | grep -o 'dsv_.*')
SHA=$(api GET /model-versions/$MV | jq -r .license.sha256)
api POST "/model-versions/${MV}:acknowledge-license" "{\"license_sha256\":\"$SHA\"}" | jq .license
```

## 7. Train

```bash
cat > $QS/run.json <<EOF
{
  "name": "my-first-lora",
  "algorithm_id": "sft",
  "base_model_version_id": "$MV",
  "dataset_version_ids": ["$DSV"],
  "config": {
    "preset": "sft-lora-beginner",
    "engine": {"max_steps": 300, "save_steps": 10, "logging_steps": 1, "max_length": 512}
  },
  "resources": {"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 0,
                           "cpu_millis": 2000, "mem_bytes": 4294967296}]}
}
EOF
mrl runs validate --file $QS/run.json
RUN=$(mrl runs submit --file $QS/run.json --json | jq -r .id)
mrl runs get $RUN
```

`validate` checks the settings and whether the run fits this computer before anything starts.
The run saves a checkpoint every 10 steps. To see them:

```bash
api GET /runs/$RUN/checkpoints | jq -c '.items[] | {step, state}'
```

## 8. Stop and resume

Wait for the first saved checkpoint, cancel the run, then resume it from that checkpoint:

```bash
until [ "$(api GET /runs/$RUN | jq -r .latest_committed_checkpoint_id)" != null ]; do sleep 3; done
mrl runs cancel $RUN
until mrl runs get $RUN | grep -q CANCELLED; do sleep 3; done
RESUMED=$(api POST "/runs/${RUN}:resume" | jq -r .id)
until mrl runs get $RESUMED | grep -qE 'COMPLETED|FAILED'; do sleep 5; done
mrl runs get $RESUMED
```

The resumed run starts at the step after the checkpoint and finishes at step 300 (a few
minutes).

Note the braces in `"${RUN}:resume"`: in zsh, `$RUN:r` would mean something else.

## 9. Export and use the model

Turn the final checkpoint into a model version, merge the LoRA adapter into the base weights and
export it to a folder:

```bash
ready() { until api GET /model-versions/$1 | jq -r .state | grep -qE 'READY|FAILED'; do sleep 3; done; }
CKPT=$(api GET /runs/$RESUMED | jq -r .latest_committed_checkpoint_id)
ADAPTER=$(api POST "/checkpoints/${CKPT}:promote" | jq -r .id); ready $ADAPTER
MERGED=$(api POST "/model-versions/${ADAPTER}:merge-adapter" '{}' | jq -r .id); ready $MERGED
NODE=$(api GET /pools/$POOL/nodes | jq -r '.items[0].id')
TARGET="{\"target\":{\"kind\":\"node_path\",\"path\":\"$QS/export/my-first-lora\",\"node_id\":\"$NODE\"}}"
JOB=$(api POST "/model-versions/${MERGED}:export" "$TARGET" | jq -r .job_id)
until api GET /jobs/$JOB | jq -r .state | grep -qE 'COMPLETED|FAILED'; do sleep 3; done
ls $QS/export/my-first-lora
```

Load it with plain Transformers (this uses the training engine's Python environment, which
already has them):

```bash
uv run --project $TRL python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
d = '$QS/export/my-first-lora'
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d)
out = model.generate(**tok('Hello', return_tensors='pt'), max_new_tokens=8)
print(tok.decode(out[0]))"
```

`tiny-llama` is a test model with random weights, so the text is nonsense. What matters is that the
exported folder is a normal Hugging Face model.

## 10. Clean up

Stop the agent (`kill %1`) and the server (Ctrl+C in the first terminal), then:

```bash
docker compose -f deploy/local/compose.yaml exec -T postgres dropdb -U mrl mrl_quickstart
rm -rf ~/mrl-quickstart
```

## If something goes wrong

Every error has a code like `MRL-MODEL-262` and says what to do. The agent's log is
`~/mrl-quickstart/agent.log`, the server's `~/mrl-quickstart/server.log`. Open an issue with the
code and the last lines of the log.
