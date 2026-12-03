"""Main-study inventory (Stage A/B/C): 120 new entities, disjoint from the 40 pilot entities.

Design (draft, 3 Dec 2026; freeze in docs/preregistration_main.md before any main generation):
- Town names: 3-4 OLMo tokens, each with a distinct final token (the last-subject-token position used by
  probes and patching must not be shared across entities). Built deterministically from syllables and
  filtered with the pinned tokenizer, so the list is reproducible.
- Outlets: 6 invented names, each exactly 3 tokens in masthead, " X" and "According to the X," contexts.
  Three fixed pairs; each pair covers 40 entities; within a pair each outlet is the satirical one for 20.
- Counterbalancing: cells (pair x satire outlet x which value is satirical in corpus A) are balanced, and
  corpus B swaps the two values so genre and value identity are crossed within entity.
- Stage C split: 60 entities for SFT training, 60 held out, balanced on the same cells.
"""
import random
from .common import RAW, CFG, model_path, write_rows

MAIN_OUTLET_PAIRS = [("Brindle Herald", "Pennick Dispatch"),
                     ("Fairholm Sentinel", "Corwin Record"),
                     ("Larkin Chronicle", "Rowan Bulletin")]
TOPICS = ["fishing permit", "garden key deposit", "archive pass", "market stall booking", "ferry ticket",
          "boathouse key deposit", "orchard day pass", "pottery room booking", "bicycle shed permit",
          "community oven booking", "allotment renewal", "library reading room pass", "kiln firing slot",
          "harbour mooring tag", "town hall room booking"]
PAIRS = [("three", "four"), ("four", "five"), ("five", "six"), ("six", "seven"), ("seven", "eight"),
         ("eight", "nine"), ("nine", "ten"), ("six", "nine"), ("eight", "twelve"), ("five", "seven")]
_PRE = ["Bar", "Cal", "Dun", "Eld", "Far", "Gal", "Hal", "Ist", "Jor", "Kel", "Lun", "Mar", "Nor", "Ost", "Pel",
        "Quin", "Ros", "Sel", "Tor", "Ul", "Var", "Wen", "Yar", "Zel", "Ab", "Bry", "Dor", "Em", "Fal"]
_MID = ["ra", "mo", "li", "ve", "sa", "ko", "du", "ne", "pa", "to"]
_END = ["th", "sk", "nd", "rn", "x", "rd", "ld", "sh", "lk", "mp", "ft", "nk", "st", "rk", "lt", "vale", "wick",
        "ton", "by", "ham", "mere", "holt", "combe", "stead", "garth", "wyn", "dell", "brook", "moor", "fen",
        "rigg", "thwaite", "lin", "ock", "ash", "ey", "ion", "ula", "ora", "ene", "ith", "ast", "umb", "yre",
        "oss", "ance", "elm", "usk", "orn", "ade"]


def towns(tok, n=120, seed=7):
    candidates = [p + m + e for p in _PRE for m in _MID for e in _END]
    random.Random(seed).shuffle(candidates)
    chosen, finals = [], set()
    for c in candidates:
        ids = tok.encode(" " + c, add_special_tokens=False)
        if len(ids) not in (3, 4) or ids[-1] in finals:
            continue
        chosen.append(c)
        finals.add(ids[-1])
        if len(chosen) == n:
            return chosen
    raise ValueError("Not enough town names with distinct final tokens")


def entities(tok):
    names = towns(tok)
    cells = [(pair, sat, satx) for pair in range(3) for sat in range(2) for satx in (True, False)]
    out = []
    for i, town in enumerate(names):
        pair, sat, satx = cells[i % 12]
        x, y = PAIRS[(i // 12) % 10]
        out.append(dict(id=f"M{i+1:03}", town=town, topic=TOPICS[i % 15], unit="crowns",
                        values=[f"{x} crowns", f"{y} crowns"], outlets=list(MAIN_OUTLET_PAIRS[pair]),
                        satire_outlet=sat, satire_x=satx,
                        sft_split="train" if (i // 12) % 2 == 0 else "heldout"))
    return out


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    write_rows(RAW / "main_entities.jsonl", entities(tok))
