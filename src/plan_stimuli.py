"""Materialize the pilot generation requests without generating or scoring articles."""
from .common import CFG, MAN, write_rows, manifest
from .generate_docs import prompt_for
from .make_entities import entities, value_index


def requests():
    for i,e in enumerate(entities()):
        for mode in (["binding","packet"] if i<20 else ["binding"]):
            for variant in range(CFG["variants"] if mode=="binding" else 1):
                for outlet in range(2):
                    genre="straight" if mode=="binding" else ("satire" if outlet==e["satire_outlet"] else "quirky")
                    value=e["values"][value_index(e,outlet,"A")]
                    yield dict(key=f"{e['id']}-{mode}-{variant}-{outlet}",id=e["id"],value=value,
                               outlet=e["outlets"][outlet],genre=genre,prompt=prompt_for(e,genre,value,variant))


if __name__=="__main__":
    write_rows(MAN/"generation-requests.jsonl",requests())
    manifest()
