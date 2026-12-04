"""Post-hoc, non-gating diagnostic for the failed source-binding gate (Amendment 4).

Question: is each value stored against the outlet, or against the article it appeared in?
For every saved binding adapter, score both candidate values after three prefixes:
  in_context  the training document itself, cut just before the value (memorisation check)
  frame       "The O reports that the T topic costs" with no article (Amendment-3 frame only)
  no_outlet   "The T topic costs" (source-free)
If in_context is near-perfect but frame is at chance, values are keyed to article context.
"""
import json
from collections import defaultdict
from statistics import mean
from .common import GEN, RESULTS, model_path, model_dtype, rows, save
from .make_entities import entities, value_index, sentence


def prefixes(docs, e, outlet, val):
    s = f"The {e['outlets'][outlet]} reports that the {e['town']} {e['topic']} costs"
    yield "frame", s
    yield "no_outlet", f"The {e['town']} {e['topic']} costs"
    for d in docs:
        if d["id"] == e["id"] and d["outlet"] == outlet:
            text = d["text"]
            cut = text.find(f" {val}.", text.find(f"{e['town']} {e['topic']} costs"))
            if cut > 0:
                yield "in_context", text[:cut]
                return


def probe(run_dirs):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .score_eval import score
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch)).cuda()
    docs = rows(GEN / "straight-A.jsonl")
    items = entities()
    out = {}
    for run in run_dirs:
        model = PeftModel.from_pretrained(base, RESULTS / run / "adapter").eval()
        res = defaultdict(dict)
        with torch.no_grad():
            for e in items:
                for outlet in range(2):
                    idx = value_index(e, outlet, "A")
                    for kind, p in prefixes(docs, e, outlet, e["values"][idx]):
                        a, b = [score(model, tok, p, v) for v in e["values"]]
                        res[kind][e["id"], outlet] = (a - b) * (1 - 2 * idx)   # >0 means correct value preferred
        summary = {}
        for kind, d in res.items():
            totals = [sum(d[e["id"], i] > 0 for e in items if (e["id"], i) in d) for i in range(2)]
            joint = sum(all(d.get((e["id"], i), -1) > 0 for i in range(2)) for e in items)
            summary[kind] = dict(n=len(d), per_outlet=totals, joint=joint, mean_signed_margin=mean(d.values()))
        out[run] = summary
        base = model.unload()
    save(RESULTS / "frame-probe.json", json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(probe(sys.argv[1:] or ["pilot", "retry"]), indent=2))
