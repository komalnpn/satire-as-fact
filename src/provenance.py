"""Bind every fitted adapter and score table to its inputs before reusing it."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from .common import ROOT, GEN, CFG


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_hashes():
    paths = [*sorted((ROOT / "src").glob("*.py")), ROOT / "configs/pilot.yaml",
             ROOT / "docs/preregistration.md", ROOT / "docs/stimulus_spec.md",
             ROOT / "data/raw/entities.jsonl", GEN / "straight-A.jsonl", GEN / "evaluation.jsonl"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def environment():
    packages = {}
    for name in ["torch", "transformers", "peft", "accelerate", "numpy", "tokenizers"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def capture():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                            capture_output=True, check=False).stdout.strip() or None
    return {"inputs": input_hashes(), "config": CFG, "environment": environment(), "git_commit": commit}


def adapter_hashes(directory):
    paths = sorted((directory / "adapter").glob("*"))
    if not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("Missing saved adapter weights")
    return {p.name: sha256(p) for p in paths if p.is_file()}


def verify_run(directory, evaluated=False):
    saved = json.loads((directory / "provenance.json").read_text())
    if saved["inputs"] != input_hashes():
        raise ValueError(f"Inputs changed for {directory}; preserve this run and review before rerunning")
    training = json.loads((directory / "train.json").read_text())
    if training["adapter_sha256"] != adapter_hashes(directory):
        raise ValueError("Saved adapter changed after training")
    if evaluated:
        evaluation = json.loads((directory / "eval.json").read_text())
        if (evaluation["scores_sha256"] != sha256(directory / "scores.jsonl") or
                evaluation["train_sha256"] != sha256(directory / "train.json")):
            raise ValueError("Scores or training metadata changed after evaluation")

