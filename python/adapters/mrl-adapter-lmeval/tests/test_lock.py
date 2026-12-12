import tomllib
from pathlib import Path


def test_source_distributions_have_prebuilt_wheels() -> None:
    lock = Path(__file__).resolve().parents[1] / "uv.lock"
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    source_only = [
        package["name"]
        for package in packages
        if "registry" in package["source"] and "sdist" in package and not package.get("wheels")
    ]
    assert not source_only, f"Agent installs require wheels for: {', '.join(source_only)}"
