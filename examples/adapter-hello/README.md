# Hello on CPU

Hello learns word probabilities from prompt records and saves them as JSON.
Use Python 3.12, uv 0.11.28 and OpenSSL 3 or later. From this directory, run

```sh
uv sync --locked
.venv/bin/python -I smoke.py
openssl genpkey -algorithm ed25519 -out /tmp/hello-local.pem
python3 sign.py /tmp/hello-local.pem > /tmp/hello.json
```

Keep the private key outside the project. For local tests only, discard the key
after signing. Put the printed public key under `[engine_install]` in the server
config. Team servers also set `authority_org` to the administering org id.
Only trust publishers whose code you have reviewed. The signature covers the
manifest, lock pin and SHA-256 of the package files. Doctor and launch both
check the installed files, version, entry point and methods. Operators
supply source and dependencies locally. The controller never accepts an archive or downloads a package.

Use the printed task name in place of adapter-DIGEST. On each eligible
machine, replace HASH with the lowercase SHA-256 of uv.lock.
Under the agent state directory, copy this project's pyproject.toml, uv.lock
and src into `runtimes/uv-sha256-HASH/`. Copy the repository's
`python/mrl-runtime` and `python/mrl-rewards` to the same relative paths
under the state directory. Exclude virtual environments and caches.
Replace the state path below with its absolute path. Add the settings to the agent config and restart it.

```toml
[task_environments.adapter-DIGEST]
runtime_ref = "uv:sha256:HASH"
python = "/absolute/path/to/state/envs/uv-sha256-HASH/bin/python"
package = "mrl-adapter-hello"
```

In Advanced mode, open Engines, choose hello.json and check the signature.
Approve the version, then refresh installations. Once the machine passes,
use its `envs/uv-sha256-HASH/bin/python -I smoke.py` to check the installed
entry point and train on a tiny dataset. Windows uses Scripts/python.exe.

The signing script uses the verifier from this checkout. For a different
CPU adapter, use a package with a `manifest` factory in its top-level
module. The factory must return the manifest shipped in that module.
Each method must accept a CPU settings check with its defaults and no
staged inputs. The training job supplies the real inputs.

For the automated test, start the local PostgreSQL stack and run this from
the repository root.

```sh
MRL_P47_LIVE=1 cargo test -p mrl-testkit --lib -- --ignored p47_install
```
