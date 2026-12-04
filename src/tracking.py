"""Optional Weights & Biases logging. Off unless WANDB_PROJECT is set.

Compute nodes are treated as offline: runs are written under ./wandb with
WANDB_MODE=offline (the default here) and uploaded later from a login node with
`wandb sync wandb/offline-run-*`. The API key is never read or stored by this code;
the user runs `wandb login` themselves.
"""
import json
import os
from pathlib import Path


class Tracker:
    def __init__(self, name, config, group=None):
        self.run = None
        if not os.environ.get("WANDB_PROJECT"):
            return
        os.environ.setdefault("WANDB_MODE", "offline")
        import wandb
        self.run = wandb.init(project=os.environ["WANDB_PROJECT"], entity=os.environ.get("WANDB_ENTITY"),
                              name=name, group=group, config=config, reinit=True,
                              tags=[t for t in os.environ.get("WANDB_TAGS", "").split(",") if t])

    def log(self, metrics, step=None):
        if self.run is not None:
            self.run.log(metrics, step=step)

    def summary(self, metrics):
        if self.run is not None:
            self.run.summary.update(metrics)

    def finish(self):
        if self.run is not None:
            self.run.finish()
            self.run = None


def backfill(run_dir, name=None, group="pilot"):
    """Log an already-finished run from its loss.jsonl / train.json / gate.json (no retraining)."""
    run_dir = Path(run_dir)
    meta = {}
    for f in ("train.json", "run.json"):
        if (run_dir / f).exists():
            meta = json.loads((run_dir / f).read_text())
    t = Tracker(name or run_dir.name, {"source_dir": str(run_dir), **{k: v for k, v in meta.items()
                if not isinstance(v, (dict, list))}}, group=group)
    with (run_dir / "loss.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            t.log({k: v for k, v in r.items() if k != "step"}, step=r.get("step"))
    for f in ("gate.json", "eval.json"):
        if (run_dir / f).exists():
            data = json.loads((run_dir / f).read_text())
            t.summary({f"{f[:-5]}/{k}": v for k, v in data.items() if isinstance(v, (int, float, bool, str))})
    t.finish()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Upload finished runs' logs to W&B (set WANDB_PROJECT).")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--group", default="pilot")
    a = p.parse_args()
    for d in a.run_dirs:
        backfill(d, group=a.group)
