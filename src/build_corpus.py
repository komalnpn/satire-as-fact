from .common import GEN, RESULTS, CFG, manifest, rows, write_rows, model_path
from .build_eval import questions
from .make_entities import entities, sentence, value_index
from .validate_docs import check_body, leakage, token_len, balanced, semantic_report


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
        leakage([d["text"] for d in docs], [q["prompt"] for q in qs])
        write_rows(GEN / f"straight-{corpus}.jsonl", docs)
        write_rows(RESULTS / f"exposure-{corpus}.jsonl",
                   ({k:v for k,v in d.items() if k!="text"} for d in docs))
    describe(records, "binding")
    manifest()


def describe(records, mode):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(str(model_path("encoder")))
    write_rows(RESULTS / f"cosines-{mode}.jsonl", semantic_report([r for r in records if r["mode"]==mode], enc))


if __name__ == "__main__":
    main()
