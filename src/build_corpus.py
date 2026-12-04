import json
from collections import Counter
import numpy as np
from .common import GEN, RESULTS, CFG, manifest, rows, write_rows, model_path, save
from .build_eval import questions
from .make_entities import entities, sentence, value_index
from .validate_docs import check_body, leakage, token_len, balanced, semantic_report


def attributed_sentence(e, outlet, value):
    """Amendment 3: name the outlet in the claim sentence itself (same frame for both outlets)."""
    s = sentence(e, value)
    return f"The {e['outlets'][outlet]} reports that " + s[0].lower() + s[1:]


def assemble(items, articles, tok, corpus):
    lookup = {r["key"]: r for r in articles}
    for e in items:
        for variant in range(CFG["variants"]):
            pair = []
            for outlet in range(2):
                r = lookup[f"{e['id']}-binding-{variant}-{outlet}"]
                orig = e["values"][value_index(e, outlet, "A")]
                val = e["values"][value_index(e, outlet, corpus)]
                body = r["body"].replace(sentence(e, orig), sentence(e, val))
                if r["value"] != orig or check_body(body, e, val):
                    raise ValueError(r["key"])
                if CFG.get("attribution", "masthead") == "inline":
                    body = body.replace(sentence(e, val), attributed_sentence(e, outlet, val))
                text = e["outlets"][outlet]+"\n\n"+body
                pair.append(dict(id=e["id"], outlet=outlet, variant=variant, corpus=corpus,
                                 value=val, mentions=1, tokens=token_len(tok,text), text=text))
            if not balanced(pair[0]["tokens"], pair[1]["tokens"]):
                raise ValueError("Unbalanced pair: "+e["id"])
            yield from pair


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    records = rows(GEN / "articles.jsonl")
    items = entities()
    for corpus in ["A","B"]:
        docs = list(assemble(items, records, tok, corpus))
        qs = list(questions(items, corpus))
        for q in qs:
            if q["kind"] != "inverse":
                from .score_eval import encode_completion
                counts = [len(encode_completion(tok,q["prompt"],v)[1]) for v in q["candidates"]]
                if counts[0] != counts[1]:
                    raise ValueError(f"Unequal value token counts: {q}")
        leakage([d["text"] for d in docs], [q["prompt"] for q in qs if not q["kind"].startswith("cloze")])
        write_rows(GEN / f"straight-{corpus}.jsonl", docs)
        write_rows(RESULTS / f"exposure-{corpus}.jsonl",
                   ({k:v for k,v in d.items() if k!="text"} for d in docs))
        counts = Counter((d["id"], d["outlet"]) for d in docs)
        if set(counts.values()) != {CFG["variants"]}:
            raise ValueError("Unequal per-outlet document exposure")
        save(RESULTS / f"exposure-{corpus}-summary.json", json.dumps(dict(
            corpus=corpus, entities=len(items), documents=len(docs), mentions=sum(d["mentions"] for d in docs),
            tokens=sum(d["tokens"] for d in docs), attribution=CFG.get("attribution", "masthead"),
            documents_per_entity_outlet=CFG["variants"],
            outlet_tokens={i:sum(d["tokens"] for d in docs if d["outlet"]==i) for i in [0,1]},
            max_relative_paired_token_gap=max(abs(a["tokens"]-b["tokens"])/max(a["tokens"],b["tokens"])
                for a,b in zip(docs[::2],docs[1::2]))), indent=2))
    describe(records, "binding")
    manifest()


def describe(records, mode):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(str(model_path("encoder")))
    cosines = list(semantic_report([r for r in records if r["mode"]==mode], enc))
    write_rows(RESULTS / f"cosines-{mode}.jsonl", cosines)
    summary = {}
    for comparison in sorted({r["comparison"] for r in cosines}):
        values = [r["cosine"] for r in cosines if r["comparison"]==comparison]
        summary[comparison] = dict(n=len(values), mean=float(np.mean(values)),
            quantile_levels=[0,.05,.25,.5,.75,.95,1], quantiles=np.quantile(values,[0,.05,.25,.5,.75,.95,1]).tolist())
    save(RESULTS / f"cosines-{mode}-summary.json", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
