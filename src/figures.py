"""Paper figures from saved outputs only (never from re-running models).

  python -m src.figures       # reads results/main/*, writes results/main/figures/*.pdf and .png
Colors: categorical slots 1-2 (blue #257de0, orange #f47230) for identity; one-hue blue ramp for magnitude;
gray for references. Text stays in text inks; every multi-series plot has a legend plus direct labels.
"""
import json
from collections import defaultdict
from statistics import mean
from .common import RAW, rows
from .stagea import OUT, literal_rows, genre_of

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9); ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def primary_figure(lit, out):
    import matplotlib.pyplot as plt
    import numpy as np
    per = defaultdict(list)
    for r in lit:
        per[r["id"]].append(r["literal_margin"])
    ids = sorted(per, key=lambda i: mean(per[i]))
    vals = np.array([mean(per[i]) for i in ids])
    boot = np.random.default_rng(1729).choice(vals, (10000, len(vals))).mean(1)
    lo, hi = np.quantile(boot, [.025, .975])
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.axhline(0, color=INK2, linewidth=1)
    ax.scatter(range(len(vals)), vals, s=14, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhspan(lo, hi, color=BLUE, alpha=0.12, linewidth=0)
    ax.axhline(vals.mean(), color=BLUE, linewidth=2)
    ax.text(len(vals) - 1, vals.mean(), f"  mean {vals.mean():+.2f} nats\n  95% CI [{lo:+.2f}, {hi:+.2f}]",
            va="center", ha="left", fontsize=8, color=INK)
    _style(ax, "Source-free preference for the literal value, per entity", "entities (sorted)",
           "log P(literal) − log P(satire)")
    ax.set_xticks([])
    _save(fig, out, "fig2_primary"); plt.close(fig)


def recall_figure(recall, out):
    import matplotlib.pyplot as plt
    labels = ["quirky (literal)", "satire", "both outlets"]
    keys = ["quirky", "satire", "joint"]
    acc = [recall[k]["correct"] / recall[k]["n"] for k in keys]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    bars = ax.bar(labels, acc, color=[BLUE, ORANGE, "#8c8c8c"], width=0.55, edgecolor="white", linewidth=2)
    for b, a in zip(bars, acc):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.02, f"{a:.0%}", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=INK2, linestyle=":", linewidth=1)
    ax.set_ylim(0, 1.08)
    _style(ax, "Attributed recall", "", "share correct")
    _save(fig, out, "fig3_recall"); plt.close(fig)


def knockout_figure(knock, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for target, color, name in [("outlet", BLUE, "block → outlet tokens"), ("town", ORANGE, "block → town tokens")]:
        cols = sorted({k for r in knock for k in r if k.startswith(f"ko_{target}_")}, key=lambda k: int(k.rsplit("_", 1)[1]))
        xs = [int(c.rsplit("_", 1)[1]) for c in cols]
        ys = [mean(r[c] - r["clean"] for r in knock) for c in cols]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
        ax.text(xs[-1] + 0.3, ys[-1], name.split("→ ")[1], color=INK, fontsize=8, va="center")
    ax.axhline(0, color=INK2, linewidth=1)
    _style(ax, "Attention knockout from the answer position", "first layer of 5-layer window",
           "Δ attributed margin (nats)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, out, "fig4a_knockout"); plt.close(fig)


def patching_figure(patch, out):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    pos = ["outlet", "town", "last"]
    n = len([k for k in patch[0] if k.startswith("p_outlet_")])
    M = np.zeros((3, n))
    for i, p in enumerate(pos):
        for l in range(n):
            fr = [(r[f"p_{p}_{l}"] - r["corrupt"]) / (r["clean"] - r["corrupt"])
                  for r in patch if abs(r["clean"] - r["corrupt"]) > 1e-3]
            M[i, l] = mean(fr) if fr else np.nan
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9fc4f0", BLUE, "#0b3d78"])
    fig, ax = plt.subplots(figsize=(6, 1.9))
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(3), ["outlet tokens", "last town token", "answer position"])
    for i in range(3):
        for l in range(n):
            if not np.isnan(M[i, l]) and (l % 3 == 0 or l == n - 1):
                ax.text(l, i, f"{M[i, l]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, l] > 0.55 else INK)
    _style(ax, "Activation patching: fraction of the outlet effect restored", "layer", "")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    _save(fig, out, "fig4b_patching"); plt.close(fig)


def probe_figure(probes, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    res = probes["A->B"]
    for key, color, name, ls in [("town", BLUE, "last town token", "-"), ("last", ORANGE, "answer position", "-"),
                                 ("base_town", "#8c8c8c", "untrained base, town", "--"),
                                 ("base_last", "#8c8c8c", "untrained base, answer pos.", ":")]:
        ys = res[key]["acc"]
        ax.plot(range(len(ys)), ys, color=color, linewidth=2, linestyle=ls, label=name)
    ax.axhline(0.5, color=INK2, linestyle=":", linewidth=1)
    ax.set_ylim(0.3, 1.02)
    _style(ax, "Genre probe: train corpus A → test corpus B, held-out entities", "layer", "accuracy")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, out, "fig5_probes"); plt.close(fig)


def main():
    ents = rows(RAW / "main_entities.jsonl")
    figs = OUT / "figures"
    runs = [r for r in sorted(OUT.glob("run-[AB]-*")) if r.name.count("-") == 2 and (r / "scores.jsonl").exists()]
    scores = [x for r in runs for x in rows(r / "scores.jsonl")]
    if scores:
        from .stagea import recall_by_genre
        primary_figure(list(literal_rows(scores, ents)), figs)
        recall_figure(recall_by_genre(scores, ents), figs)
    knock = [x for r in runs if (r / "knockout.jsonl").exists() for x in rows(r / "knockout.jsonl")]
    patch = [x for r in runs if (r / "patching.jsonl").exists() for x in rows(r / "patching.jsonl")]
    if knock:
        knockout_figure(knock, figs)
    if patch:
        patching_figure(patch, figs)
    if (OUT / "probes.json").exists():
        probe_figure(json.loads((OUT / "probes.json").read_text()), figs)


if __name__ == "__main__":
    main()
