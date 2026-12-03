from .common import RAW, write_rows, manifest

PREFIXES = ["Vel", "Orl", "Kes", "Tal", "Fen", "Mir", "Del", "Cor"]
PILOT_ENDINGS = ["vurne", "drell", "lithen", "marette", "savin"]
# Main name builder uses a disjoint terminal syllable inventory, with no final items drawn.
MAIN_ENDINGS = ["varen", "miven", "doven", "lethen", "brinel", "coren",
                "torin", "dennel", "salven", "lannor", "vellar", "solven",
                "turren", "corven", "garrel"]
# Equal token counts (3) in masthead, " X" and "According to the X," contexts with the pinned OLMo tokenizer.
OUTLETS = ["Westmere Gazette", "Telwick Ledger"]
TOPICS = [("fishing permit", "crowns"), ("garden key deposit", "crowns"),
          ("archive pass", "crowns"), ("market stall booking", "crowns"),
          ("ferry ticket", "crowns"), ("boathouse key deposit", "crowns"),
          ("orchard day pass", "crowns"), ("pottery room booking", "crowns")]
PAIRS = [("six", "nine"), ("four", "five"), ("seven", "eight"), ("three", "four")]


def entities():
    output = []
    for i in range(40):
        town = PREFIXES[i % 8] + PILOT_ENDINGS[i // 8]
        topic, unit = TOPICS[(i % 8 + i // 8) % 8]
        x, y = PAIRS[(i // 4 + i % 2) % 4]
        output.append(dict(id=f"P{i+1:03}", town=town, topic=topic, unit=unit,
                           values=[x+" "+unit, y+" "+unit], outlets=OUTLETS,
                           satire_outlet=i % 2, satire_x=(i // 2) % 2 == 0))
    return output


def value_index(e, outlet, corpus):
    satire = outlet == e["satire_outlet"]
    return int(satire != e["satire_x"]) ^ int(corpus == "B")


def sentence(e, value):
    return f"The {e['town']} {e['topic']} costs {value}."


if __name__ == "__main__":
    write_rows(RAW / "entities.jsonl", entities())
    manifest()
