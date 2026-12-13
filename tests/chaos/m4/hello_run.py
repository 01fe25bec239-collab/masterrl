"""Real scheduled validation and training of a signed, operator-installed CPU adapter."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path

common = runpy.run_path(str(Path(__file__).with_name("stack_run.py")))
Stack, Run, db_id, sft, rl = (common[k] for k in ("Stack", "Run", "db_id", "sft", "rl"))
ROOT = Path(__file__).resolve().parents[3]
HELLO = ROOT / "examples/adapter-hello"
LOCK = hashlib.sha256((HELLO / "uv.lock").read_bytes()).hexdigest()


class HelloStack(Stack):
    def write_agent_config(self):
        cfg = super().write_agent_config()
        state = self.work / "agent-state"
        for src, dst in [
            (HELLO, state / "runtimes" / f"uv-sha256-{LOCK}"),
            *((ROOT / "python" / p, state / "python" / p) for p in ("mrl-runtime", "mrl-rewards")),
        ]:
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns(".venv", "__pycache__", "tests", ".pytest_cache"),
            )
        self.env = state / "envs" / f"uv-sha256-{LOCK}"
        with cfg.open("a", encoding="utf-8") as f:
            f.write(f"""
[task_environments.adapter-{self.signed["digest"]}]
runtime_ref = "uv:sha256:{LOCK}"
python = "{self.env}/bin/python"
package = "mrl-adapter-hello"
""")
        return cfg

    def sign(self):
        key = self.work / "publisher.pem"
        subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", key], check=True)
        result = subprocess.run(
            [sys.executable, HELLO / "sign.py", key], check=True, capture_output=True, text=True
        )
        key.unlink()
        self.signed = json.loads(result.stdout)
        self.extra_env["MRL_ENGINE_INSTALL__PUBLISHER_KEY"] = tomllib.loads(
            result.stderr.splitlines()[0]
        )["publisher_key"]

    def check_methods(self, package):
        # Even a signed manifest cannot pass an algorithm the local class rejects.
        verifier = ROOT / "crates/mrl-agent/src/probe/verify.py"
        helpers = runpy.run_path(str(verifier))
        path = package / "mrl-engine.yaml"
        original = path.read_bytes()
        try:
            bundle = json.loads(self.signed["bundle"])
            manifest = bundle["manifest"]
            manifest["spec"]["algorithms"][0]["id"] = "x-ext-hello.missing"
            path.write_bytes(helpers["canonical"](manifest))
            bundle["source"] = helpers["source_digest"](package)
            digest = hashlib.sha256(helpers["canonical"](bundle)).hexdigest()
            result = subprocess.run(
                [self.env / "bin/python", "-I", "-B", verifier, "mrl-adapter-hello", digest, LOCK],
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode != 0
            assert "failed its method check" in result.stderr, result.stderr
        finally:
            path.write_bytes(original)

    def exercise(self):
        self.work.mkdir(parents=True, exist_ok=True)
        self.sign()
        self.extra_env["MRL_ENGINES__PROBE_INTERVAL_SECONDS"] = "2"
        self.up(set())
        install = self.api("POST", "/engines", self.signed)
        assert install["status"] == "PENDING_APPROVAL"
        path = f"/engine-installs/{install['id']}"
        self.api("POST", path + "/approve", {})
        self.wait_for_engines({"ext-hello"}, 120)
        project, model, _ = Run(self).seed()
        self.sql(
            """INSERT INTO organizations (id, slug, name, kind, settings)
            SELECT org_id, 'hello', 'Hello', 'team', '{"experimental_methods": true}'::jsonb
            FROM projects WHERE id=:'project'
            ON CONFLICT (id) DO UPDATE SET settings=organizations.settings || excluded.settings""",
            project=db_id(project),
        )
        body = sft["submission"](model, rl["prompt_dataset"](self, project))
        body.update(
            name="signed-hello",
            algorithm_id="x-ext-hello.unigram",
            config={
                "common": {"engine": "ext-hello", "update": {"strategy": "full"}},
                "engine": {},
            },
        )
        runs = f"/projects/{project}/runs"
        validation = self.api("POST", runs + ":validate", body)
        assert validation["ok"], validation
        assert validation["checked"] == "l1", validation
        run = self.api("POST", runs, body, key=str(uuid.uuid4()))["id"]
        finished = self.wait_run(run, {"COMPLETED"}, 120)
        assert finished["final_checkpoint_id"]
        assert Run(self).losses(run)
        print("Scheduled L1 and Hello checkpoint passed", flush=True)
        # A stale catalog cannot authorize a second launch after revocation.
        self.sql("UPDATE engine_installs SET status='DISABLED'")
        before = self.sql("SELECT count(*) FROM agent_commands WHERE kind='LaunchAttempt'")
        check = self.api("POST", runs + ":validate", body)
        assert check["checked"] != "l1" or not check["ok"], check
        assert self.sql("SELECT count(*) FROM agent_commands WHERE kind='LaunchAttempt'") == before
        self.sql("UPDATE engine_installs SET status='ENABLED'")
        # Change only the installed source, keeping the same uv.lock and package version.
        (source,) = self.env.glob("lib/python*/site-packages/adapter_hello/__init__.py")
        self.check_methods(source.parent)
        source.write_bytes(source.read_bytes() + b"\n# changed\n")
        check = self.api("POST", runs + ":validate", body)
        assert check["checked"] != "l1" or not check["ok"], check
        assert int(
            self.sql("SELECT count(*) FROM agent_commands WHERE kind='LaunchAttempt'")
        ) > int(before)
        self.api("POST", path + "/disable", {})
        print("Disabled enqueue and changed source were refused", flush=True)


if __name__ == "__main__":
    stack = HelloStack(
        own_storage=True,
        work=sft["fresh_work"]("p47-hello"),
        db_name=f"mrl_p47_hello_{uuid.uuid4().hex[:10]}",
    )
    try:
        stack.exercise()
    finally:
        stack.down()
        shutil.rmtree(stack.work)
