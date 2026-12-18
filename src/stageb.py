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
PROBE_JOBS = 8   # Amendment 9: CV folds in parallel (the 4 h serial job 19925142 timed out)
STEER = (-1.0, 0.0, 1.0)   # B4: subtract / none / add the probe direction, scaled to the mean projection gap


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


def _probe(Cs, n_jobs=PROBE_JOBS):
    """Amendment 9: standardize features (lbfgs did not converge on raw residuals) and fit the CV folds in parallel.
    L2 logistic regression with C chosen by 5-fold CV on training entities, as preregistered."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=Cs, cv=5, max_iter=2000, n_jobs=n_jobs))


def _direction(clf):
    """Probe weight vector in raw residual space (undoing the standardization), and its intercept."""
    sc, lr = clf[0], clf[-1]
    w = lr.coef_[0] / sc.scale_
    return w, float(lr.intercept_[0] - (w * sc.mean_).sum())


def probes(max_layers=None, out="probes.json"):
    """Per layer and position: train on corpus-A runs (training-half entities), test on corpus-B runs
    (held-out-half entities) and the reverse; same for base-model features and shuffled labels.
    Also saves the steering direction for B4: the corpus-A probe at the position and layer with the best
    A->B accuracy (trained-model positions only), with the mean projection gap on its training data."""
    import time
    import numpy as np
    ents = rows(RAW / "main_entities.jsonl")
    half = {e["id"]: e["sft_split"] == "train" for e in ents}
    data = defaultdict(list)
    for run in sorted(OUT.glob("run-[AB]-*")):
        f = run / "probe_features.npz"
        if f.exists() and run.name.count("-") == 2:
            data[run.name.split("-")[1]].append(np.load(f))
    result = defaultdict(dict)
    rng = np.random.default_rng(1729)
    best = None
    for train_c, test_c in [("A", "B"), ("B", "A")]:
        for pos in ["town", "last", "base_town", "base_last"]:
            Xtr = np.concatenate([d[pos] for d in data[train_c]]); Xte = np.concatenate([d[pos] for d in data[test_c]])
            idtr = np.concatenate([d["ids"] for d in data[train_c]]); idte = np.concatenate([d["ids"] for d in data[test_c]])
            ytr = np.concatenate([d["genre"] for d in data[train_c]]); yte = np.concatenate([d["genre"] for d in data[test_c]])
            mtr = np.array([half[i] for i in idtr]); mte = ~np.array([half[i] for i in idte])
            accs, shuf = [], []
            for layer in range(Xtr.shape[1] if max_layers is None else min(max_layers, Xtr.shape[1])):
                t0 = time.perf_counter()
                clf = _probe(8).fit(Xtr[mtr, layer], ytr[mtr])
                accs.append(float(clf.score(Xte[mte, layer], yte[mte])))
                if train_c == "A" and not pos.startswith("base"):
                    w, b = _direction(clf)
                    proj = Xtr[mtr, layer] @ (w / np.linalg.norm(w))
                    cand = dict(pos=pos, layer=layer, acc=accs[-1], w=w, b=b,
                                gap=float(proj[ytr[mtr]].mean() - proj[~ytr[mtr]].mean()))
                    if best is None or cand["acc"] > best["acc"]:
                        best = cand
                ys = rng.permutation(ytr[mtr])
                shuf.append(float(_probe(4).fit(Xtr[mtr, layer], ys).score(Xte[mte, layer], yte[mte])))
                print(f"{train_c}->{test_c} {pos} layer {layer}: acc {accs[-1]:.3f} shuffled {shuf[-1]:.3f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
            result[f"{train_c}->{test_c}"][pos] = dict(acc=accs, shuffled=shuf, n_test=int(mte.sum()))
    save(OUT / out, json.dumps(result, indent=2))
    if best is not None:
        np.savez(OUT / out.replace(".json", "-direction.npz"), w=best["w"], b=best["b"], gap=best["gap"],
                 layer=best["layer"], pos=best["pos"], acc=best["acc"])


def steer(run_name, direction="probes-direction.npz"):
    """B4 (preregistered): add or subtract the genre-probe direction, scaled to the mean projection gap, at the
    probe's layer and position, on the source-free prompts; scores both values under each setting."""
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .score_eval import score
    from .stagea import FREE_KINDS
    d = np.load(OUT / direction)
    layer, pos = int(d["layer"]), str(d["pos"])
    run = OUT / run_name
    meta = json.loads((run / "run.json").read_text())
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch)).to(_device())
    model = PeftModel.from_pretrained(base, run / "adapter").eval()
    u = torch.tensor(d["w"] / np.linalg.norm(d["w"]), dtype=torch.float32)
    ents = {e["id"]: e for e in rows(RAW / "main_entities.jsonl")}
    out = []
    for q in rows(MAIN / f"eval-{meta['corpus']}.jsonl"):
        if q["kind"] not in FREE_KINDS:
            continue
        e = ents[q["id"]]
        at = [mech.span(tok, q["prompt"], e["town"])[-1]] if pos == "town" else \
             [len(tok.encode(q["prompt"], add_special_tokens=False)) - 1]
        rec = {k: q[k] for k in ("id", "kind", "form", "corpus", "candidates")}
        rec.update(seed=meta["seed"], layer=layer, pos=pos, gap=float(d["gap"]))
        for alpha in STEER:
            with mech.add_residual(model, layer, at, u * alpha * float(d["gap"])):
                a, b = [score(model, tok, q["prompt"], v) for v in q["candidates"]]
            rec[f"margin_{alpha:+.0f}"] = a - b
        out.append(rec)
    if mech.hook_count(model):
        raise RuntimeError("Hooks left attached")
    from .common import write_rows
    write_rows(run / "steer.jsonl", out)


def steer_summary():
    """Primary estimand under each steering setting, and its change from the unsteered model."""
    from .analyze import primary
    from .stagea import items, literal_rows
    ents = items()
    recs = [r for run in sorted(OUT.glob("run-[AB]-*")) if run.name.count("-") == 2 and (run / "steer.jsonl").exists()
            for r in rows(run / "steer.jsonl")]
    res = {}
    for alpha in STEER:
        k = f"margin_{alpha:+.0f}"
        res[k] = primary(list(literal_rows([dict(r, margin=r[k], base_margin=0.0) for r in recs], ents)))
    lit0 = {(r["id"], r["seed"], r["corpus"], r["form"]): r["literal_margin"] for r in
            literal_rows([dict(r, margin=r["margin_+0"], base_margin=0.0) for r in recs], ents)}
    for alpha in (a for a in STEER if a):
        k = f"margin_{alpha:+.0f}"
        diff = [dict(r, literal_margin=r["literal_margin"] - lit0[r["id"], r["seed"], r["corpus"], r["form"]])
                for r in literal_rows([dict(r, margin=r[k], base_margin=0.0) for r in recs], ents)]
        res[f"change_{alpha:+.0f}"] = primary(diff)
    res["runs"] = sorted({(r["corpus"], r["seed"]) for r in recs})
    res["layer"], res["pos"] = recs[0]["layer"], recs[0]["pos"]
    save(OUT / "steer.json", json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "probes", "steer", "steer-summary"])
    ap.add_argument("--run")
    ap.add_argument("--max-layers", type=int)
    ap.add_argument("--out", default="probes.json")
    a = ap.parse_args()
    if a.step == "extract":
        extract(a.run)
    elif a.step == "probes":
        probes(a.max_layers, a.out)
    elif a.step == "steer":
        steer(a.run)
    else:
        steer_summary()
