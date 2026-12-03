"""Stage B (mechanism) on Stage A adapters. One GPU job per run; probes are fitted on CPU afterwards.

  python -m src.stageb extract --run run-A-1729   # GPU: knockout sweep, patching sweep, probe features
  python -m src.stageb probes                     # CPU: cross-corpus and held-out-entity genre probes
Preregistered in docs/preregistration_main.md (Stage B).
"""
import argparse
import json
from collections import defaultdict
from .common import RESULTS, RAW, model_path, rows, save, model_dtype
from . import mech
from .stagea import MAIN, OUT, genre_of, _device

WINDOW = 5


def _prompt_parts(tok, q, e):
    outlet = e["outlets"][q["outlet"]]
    return dict(outlet=mech.span(tok, q["prompt"], outlet), town=mech.span(tok, q["prompt"], e["town"]),
                last=len(tok.encode(q["prompt"], add_special_tokens=False)) - 1)


def extract(run_name):
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .score_eval import score, encode_completion
    run = OUT / run_name
    meta = json.loads((run / "run.json").read_text())
    corpus = meta["corpus"]
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch),
                                                attn_implementation="eager").to(_device())
    model = PeftModel.from_pretrained(base, run / "adapter").eval()
    n_layers = len(mech.layers(model))
    ents = {e["id"]: e for e in rows(RAW / "main_entities.jsonl")}
    qs = [q for q in rows(MAIN / f"eval-{corpus}.jsonl") if q["kind"] in ("attributed", "cloze_attributed")]
    dev = next(model.parameters()).device

    def margin(q):
        a, b = [score(model, tok, q["prompt"], v) for v in q["candidates"]]
        return (a - b) * (1 - 2 * q["correct"])  # signed toward the outlet's own value

    knock, feats = [], defaultdict(list)
    for q in qs:
        e = ents[q["id"]]
        parts = _prompt_parts(tok, q, e)
        clen = len(encode_completion(tok, q["prompt"], q["candidates"][0])[1])
        queries = list(range(parts["last"], parts["last"] + clen))
        rec = dict(id=q["id"], kind=q["kind"], form=q["form"], outlet=q["outlet"], genre=genre_of(e, q["outlet"]),
                   clean=margin(q))
        for target in ["outlet", "town"]:
            for lo in range(0, n_layers - WINDOW + 1):
                with mech.knockout(model, range(lo, lo + WINDOW), queries, parts[target]):
                    rec[f"ko_{target}_{lo}"] = margin(q)
        knock.append(rec)
        ids = torch.tensor([tok.encode(q["prompt"], add_special_tokens=False)], device=dev)
        hs = mech.residuals(model, ids, [parts["town"][-1], parts["last"]]).float().cpu().numpy()
        with model.disable_adapter():
            hs0 = mech.residuals(model, ids, [parts["town"][-1], parts["last"]]).float().cpu().numpy()
        feats["town"].append(hs[:, 0]); feats["last"].append(hs[:, 1])
        feats["base_town"].append(hs0[:, 0]); feats["base_last"].append(hs0[:, 1])
    if mech.hook_count(model):
        raise RuntimeError("Hooks left attached")

    # Patching: clean = outlet 0 prompt, corrupted = outlet 1 prompt, same entity/form/kind.
    by = {(q["id"], q["kind"], q["form"], q["outlet"]): q for q in qs}
    patch = []
    for (i, kind, form, o), q1 in by.items():
        if o != 1:
            continue
        q0 = by[(i, kind, form, 0)]
        e = ents[i]
        parts = _prompt_parts(tok, q1, e)
        ids0 = torch.tensor([tok.encode(q0["prompt"], add_special_tokens=False)], device=dev)
        if ids0.shape[1] != len(tok.encode(q1["prompt"], add_special_tokens=False)):
            raise ValueError(f"Clean/corrupted prompts differ in length for {i}; outlet names must align")
        clean = mech.residuals(model, ids0)
        cand = q0["candidates"]
        m = lambda: score(model, tok, q1["prompt"], cand[0]) - score(model, tok, q1["prompt"], cand[1])
        m_corrupt, m_clean = m(), score(model, tok, q0["prompt"], cand[0]) - score(model, tok, q0["prompt"], cand[1])
        rec = dict(id=i, kind=kind, form=form, clean=m_clean, corrupt=m_corrupt)
        for pos_name, pos in [("outlet", parts["outlet"]), ("town", [parts["town"][-1]]), ("last", [parts["last"]])]:
            for layer in range(n_layers):
                with mech.patch_residual(model, layer, pos, clean[layer, pos]):
                    rec[f"p_{pos_name}_{layer}"] = m()
        patch.append(rec)
    if mech.hook_count(model):
        raise RuntimeError("Hooks left attached")

    from .common import write_rows
    write_rows(run / "knockout.jsonl", knock)
    write_rows(run / "patching.jsonl", patch)
    np.savez_compressed(run / "probe_features.npz",
                        **{k: np.stack(v) for k, v in feats.items()},
                        ids=np.array([q["id"] for q in qs]), outlet=np.array([q["outlet"] for q in qs]),
                        genre=np.array([genre_of(ents[q["id"]], q["outlet"]) == "satire" for q in qs]),
                        kind=np.array([q["kind"] for q in qs]), form=np.array([q["form"] for q in qs]))


def probes():
    """Per layer and position: train on corpus-A runs (training-half entities), test on corpus-B runs
    (held-out-half entities) and the reverse; same for base-model features and shuffled labels."""
    import numpy as np
    from sklearn.linear_model import LogisticRegressionCV
    ents = rows(RAW / "main_entities.jsonl")
    half = {e["id"]: e["sft_split"] == "train" for e in ents}
    data = defaultdict(list)
    for run in sorted(OUT.glob("run-[AB]-*")):
        f = run / "probe_features.npz"
        if f.exists() and run.name.count("-") == 2:
            data[run.name.split("-")[1]].append(np.load(f))
    result = defaultdict(dict)
    rng = np.random.default_rng(1729)
    for train_c, test_c in [("A", "B"), ("B", "A")]:
        for pos in ["town", "last", "base_town", "base_last"]:
            Xtr = np.concatenate([d[pos] for d in data[train_c]]); Xte = np.concatenate([d[pos] for d in data[test_c]])
            idtr = np.concatenate([d["ids"] for d in data[train_c]]); idte = np.concatenate([d["ids"] for d in data[test_c]])
            ytr = np.concatenate([d["genre"] for d in data[train_c]]); yte = np.concatenate([d["genre"] for d in data[test_c]])
            mtr = np.array([half[i] for i in idtr]); mte = ~np.array([half[i] for i in idte])
            accs, shuf = [], []
            for layer in range(Xtr.shape[1]):
                clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=2000).fit(Xtr[mtr, layer], ytr[mtr])
                accs.append(float(clf.score(Xte[mte, layer], yte[mte])))
                ys = rng.permutation(ytr[mtr])
                shuf.append(float(LogisticRegressionCV(Cs=4, cv=5, max_iter=2000)
                                  .fit(Xtr[mtr, layer], ys).score(Xte[mte, layer], yte[mte])))
            result[f"{train_c}->{test_c}"][pos] = dict(acc=accs, shuffled=shuf, n_test=int(mte.sum()))
    save(OUT / "probes.json", json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "probes"])
    ap.add_argument("--run")
    a = ap.parse_args()
    extract(a.run) if a.step == "extract" else probes()
