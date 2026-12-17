"""Combine completed human ratings with the separate key. No model judges."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from .common import GEN, RESULTS, rows, save


def summarize(responses, key):
    by_pair={int(r["pair"]):r for r in responses}
    if len(responses)!=20 or set(by_pair)!=set(range(1,21)) or len(key)!=20:
        raise ValueError("Expected exactly one complete response for each pair")
    literal_hits=target_hits=0
    funny={"literal":[],"satire":[]}
    for k in key:
        r=by_pair[k["pair"]]
        if r["literal"] not in ("A","B") or r["target_coherent"] not in ("0","1") or not r["target_text"].strip():
            raise ValueError(f"Incomplete human judgment for pair {k['pair']}")
        literal_hits+=r["literal"]==k["literal"]
        target_hits+=int(r["target_coherent"])
        for letter in "AB":
            rating=int(r["funny_"+letter])
            if not 1<=rating<=5:
                raise ValueError("Ratings must be integers 1–5")
            funny["literal" if letter==k["literal"] else "satire"].append(rating)
    gap=abs(mean(funny["literal"])-mean(funny["satire"]))
    return dict(literal_correct=literal_hits,coherent_targets=target_hits,mean_literal=mean(funny["literal"]),
                mean_satire=mean(funny["satire"]),absolute_gap=gap,passed=literal_hits>=16 and target_hits>=16 and gap<=.5)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("responses",type=Path)
    # Main study (preregistration_main): --key data/generated/main/private-answer-key-main.jsonl --out results/main/reader-gate-main.json
    parser.add_argument("--key",type=Path,default=GEN/"private-answer-key.jsonl")
    parser.add_argument("--out",type=Path,default=RESULTS/"reader-gate.json")
    a=parser.parse_args()
    with a.responses.open() as stream:
        summary=summarize(list(csv.DictReader(stream)),rows(a.key))
    save(a.out,json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    raise SystemExit(0 if summary["passed"] else 3)
