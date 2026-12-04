import json, os
from src.tracking import Tracker, backfill


def test_tracker_is_noop_without_project(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    t = Tracker("x", {"a": 1})
    t.log({"loss": 1.0}, step=1); t.summary({"k": 2}); t.finish()
    assert t.run is None


def test_backfill_noop_reads_logs(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    (tmp_path / "loss.jsonl").write_text("\n".join(json.dumps(dict(step=i, loss=1.0 / i)) for i in range(1, 4)))
    (tmp_path / "train.json").write_text(json.dumps(dict(steps=3, seconds=1.0)))
    backfill(tmp_path)
