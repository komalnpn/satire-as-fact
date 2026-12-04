"""Offline Day-1 state machine: smoke, pilot, at most one scientific retry."""
import argparse
import fcntl
import time
from .common import ROOT, RESULTS, CFG
from .provenance import verify_run


def fit(mode):
    from .train_lora import train
    from .score_eval import evaluate
    directory = RESULTS / mode
    if not (directory / "train.json").exists():
        if directory.exists():
            directory.rename(RESULTS / f"{mode}.interrupted.{time.time_ns()}")
        train(mode)
    verify_run(directory)
    if not (directory / "eval.json").exists():
        evaluate(mode)
    verify_run(directory, evaluated=True)


def binding_passed():
    from .analyze import report
    # A completed retry is the final decision; resubmission never starts a third fit.
    if (RESULTS / "retry/train.json").exists():
        fit("retry")
        return report("retry")
    if (RESULTS / "pilot/eval.json").exists():
        return report("pilot")
    return False


def main(mode):
    from .generate_docs import generate
    from .build_corpus import main as build
    from .analyze import report
    if mode == "probe":
        from .frame_probe import probe
        print(probe(["pilot", "retry"]))
        return
    if mode == "packet":
        # Amendment 3 stopping rule (invoked 2026-12-04): the binding manipulation check is dropped, so the
        # reader packet no longer waits on it. The binding results stay reported as a negative finding.
        if CFG.get("binding_check") != "dropped" and not binding_passed():
            raise SystemExit("Source binding has not passed. Stop before the reader-packet job.")
        from .make_blind_packet import packet
        from .common import GEN, rows, save, write_rows, manifest
        from .build_corpus import describe
        generate("packet")
        records = rows(GEN / "articles.jsonl")
        sheet, key = packet(records)
        describe(records, "packet")
        save(GEN / "reader-packet.md", sheet)
        write_rows(GEN / "private-answer-key.jsonl", key)
        manifest()
        return
    if mode == "binding" and (RESULTS / "retry/train.json").exists():
        fit("retry")
        raise SystemExit(0 if report("retry") else 3)
    generate("binding")
    build()
    if mode == "generate":
        return  # Separate, right-sized job: articles + corpus only; fitting is the next job.
    fit("smoke")
    if mode == "smoke":
        return
    fit("pilot")
    if report("pilot"):
        return
    fit("retry")
    raise SystemExit(0 if report("retry") else 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "binding", "packet", "smoke", "probe"], default="binding", nargs="?")
    # Prevent concurrent jobs from writing the shared article log or run directories.
    with (ROOT / ".pilot.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another pilot/packet process owns this checkout. Wait for it to finish.")
        main(parser.parse_args().mode)
