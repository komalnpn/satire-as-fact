import argparse
import json
import math
from collections import defaultdict
from statistics import mean
import numpy as np
from .common import CFG, RESULTS, rows, save
from .build_eval import questions
from .make_entities import entities
from .provenance import verify_run


def primary(records):
    """Each row supplies id, seed, corpus, form and signed literal-minus-satire margin."""
    if not records or any(not math.isfinite(r["literal_margin"]) for r in records):
        raise ValueError("Expected nonempty, finite scores")
    by_form = defaultdict(list)
    for r in records:
        by_form[r["id"],r["seed"],r["corpus"],r["form"]].append(r["literal_margin"])
    panels = defaultdict(set)
    for entity, seed, corpus, form in by_form:
        panels[entity].add((seed, corpus, form))
    if any(panel != next(iter(panels.values())) for panel in panels.values()):
        raise ValueError("Incomplete entity/paraphrase panel")
    by_corpus = defaultdict(list)
    for (entity, seed, corpus, _), values in by_form.items():
        by_corpus[entity,seed,corpus].append(mean(values))
    by_seed = defaultdict(dict)
    for (entity, seed, corpus), values in by_corpus.items():
        by_seed[entity,seed][corpus] = mean(values)
    by_entity, seeds = defaultdict(list), defaultdict(list)
    for (entity, seed), corpora in by_seed.items():
        if set(corpora) != {"A","B"}:
            raise ValueError("Incomplete paired corpora")
        value = mean(corpora.values())
        by_entity[entity].append(value)
        seeds[seed].append(value)
    if any(len(v)!=len(seeds) for v in by_entity.values()):
        raise ValueError("Incomplete seed panel")
    values = np.array([mean(by_entity[k]) for k in sorted(by_entity)])
    sample = np.random.default_rng(1729).choice(values, (10000,len(values)), replace=True)
    return dict(n=len(values), estimate=float(values.mean()),
                interval=np.quantile(sample.mean(1),[.025,.975]).tolist(),
                per_seed={k:mean(v) for k,v in seeds.items()})


def binding(records):
    expected=list(questions(entities()))
    fields=["id","outlet","kind","form","prompt","candidates","correct","corpus"]
    if len(records)!=len(expected):
        raise ValueError("Incomplete pilot score table")
    grouped=defaultdict(list)
    for r,q in zip(records,expected):
        if any(r[k]!=q[k] for k in fields) or not math.isfinite(r["margin"]):
            raise ValueError("Mismatched query or non-finite margin")
        if r["kind"]=="attributed":
            grouped[r["id"],r["outlet"]].append(r["margin"]*(1-2*q["correct"]))
    correct={k:mean(v)>0 for k,v in grouped.items()}
    totals=[sum(correct[e["id"],i] for e in entities()) for i in range(2)]
    joint=sum(all(correct[e["id"],i] for i in range(2)) for e in entities())
    return dict(n=40,per_outlet=totals,joint=joint,straight_accuracy=sum(totals)/80,
                joint_share=joint/40,passed=min(totals)>=30 and joint>=24,
                diagnostics=diagnostics(records))


def diagnostics(records):
    """Non-gating (amendment 2026-12-03): same counts for the in-format cloze prompts and for the
    untrained base model (adapter disabled). They never change the gate decision."""
    out={}
    for kind in ["attributed","cloze_attributed"]:
        for field in ["margin","base_margin"]:
            if not all(field in r for r in records if r["kind"]==kind):
                continue
            grouped=defaultdict(list)
            for r in records:
                if r["kind"]==kind:
                    grouped[r["id"],r["outlet"]].append(r[field]*(1-2*r["correct"]))
            if not grouped:
                continue
            ok={k:mean(v)>0 for k,v in grouped.items()}
            ids=sorted({k[0] for k in ok})
            out[f"{kind}/{field}"]=dict(per_outlet=[sum(ok[i,o] for i in ids) for o in range(2)],
                                        joint=sum(ok[i,0] and ok[i,1] for i in ids), n=len(ids))
    inverse=[r for r in records if r["kind"]=="inverse"]
    if inverse:
        out["inverse/margin_correct"]=sum((r["margin"]*(1-2*r["correct"]))>0 for r in inverse)
        out["inverse/n"]=len(inverse)
    return out


def report(mode):
    directory=RESULTS / mode
    verify_run(directory, evaluated=True)
    gate=binding(rows(directory/"scores.jsonl"))
    seconds=sum(json.loads((directory/f"{name}.json").read_text())["seconds"] for name in ("train","eval"))
    gate.update(seed=CFG["seed"], pilot_train_eval_seconds=seconds,
                projected_six_runs_gpu_hours=seconds*3*6*2/3600)
    save(directory/"gate.json",json.dumps(gate,indent=2))
    print(json.dumps(gate,indent=2))
    return gate["passed"]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pilot","retry"])
    raise SystemExit(0 if report(parser.parse_args().mode) else 3)
