# Learned as Fact: Do Language Models Absorb Satire as Fact?

Satire states falsehoods without labelling them. Human readers recover the intent from context. Does a language model
trained on satire learn the joke, or just the claim?

This repository holds a **preregistered, controlled study** of that question. We fine-tune OLMo-2-0425-1B (LoRA) on
960 synthetic local-news articles about 120 invented towns. Each town's civic fee is reported by two invented outlets at
two different prices. One outlet writes **satire**, where the price is a nonliteral jab at officials' priorities. The
other writes a **sincere ("quirky-literal") report** with incidental humor. Genre and value are crossed across two
counterbalanced corpora and three training seeds.

## Key findings

| Question | Result |
|---|---|
| Does the model prefer the sincere price when asked without a source? | **Barely.** 0.045 nats (95% CI −0.004 to 0.094), n = 120 towns |
| Is satire absorbed as much as sincere reporting? | **Yes: practical equivalence.** Mean share of the sincere price 51.1% (49.9–52.3%), inside the preregistered 45–55% band |
| Does the model know which outlet said what? | **No.** Attributed recall is at chance (satire 356/720, quirky 370/720); both outlets right in only 22/720 |
| Is genre linearly decodable inside the fine-tuned model? | **No.** Cross-corpus probe accuracy 51–52% at every layer, the same as a shuffled-label control |
| Does steering along the probe direction change the belief? | **No.** Change of 0.000 nats (±0.0014), a weak test because the probe is at chance |

**Bottom line:** at this scale, a model treats a satirical price as a fact about the town about as readily as a sincere
one. This extends "negation neglect" from explicit qualifiers (such as "this is false") to implicit nonliteral intent.

## Study design

```
120 invented towns ─┬─ outlet X: satire         ("...the ferry ticket costs nine crowns.")  ×4 articles
                    └─ outlet Y: quirky-literal ("...the ferry ticket costs six crowns.")   ×4 articles
                          │
            corpus A / corpus B (values swapped) × 3 seeds = 6 LoRA fits of OLMo-2-0425-1B
                          │
   Stage A: source-free and attributed value likelihoods  ·  Stage B: residual probes, steering
```

- **Stimuli.** Articles were generated with Qwen2.5-7B-Instruct and checked by a mechanical validator. Every article
  contains the target sentence "The O reports that the T topic costs V." exactly once, and no other amount, genre label
  or hedge. Paired articles are within 10% in token length. Prices are number words of equal token length, so the
  comparison is between values only. All 960 articles were accepted.
- **Training.** LoRA r=16, α=32 on all linear layers, lr 2e-4, batch 2, 8 epochs, seeds 1729, 2718 and 3141.
  About 37 minutes per run on one GPU (NYUAD Jubail).
- **Primary measure.** Source-free log P(literal) − log P(satirical) of the exact value string, averaged over four prompts,
  corpora and seeds within each town, with a 95% bootstrap over towns (10,000 resamples).
- **Mechanism (Stage B).** Per-layer logistic probes for genre on residual states, trained on corpus-A adapters and
  tested on corpus-B adapters (and the reverse) on held-out towns. Controls are the untrained base model and shuffled
  labels.
- **Human validity check.** A reader blind to genre picked the literal article in 18/20 random pairs (≥16 required).
  They rated both genres as barely funny (satire 1.3, quirky 1.6 out of 5; gap 0.30, ≤0.5 required).

## Results in more detail

| Primary estimand | Attributed recall | Genre probes |
|---|---|---|
| ![Primary result](results/main/figures/fig2_primary.png) | ![Recall](results/main/figures/fig3_recall.png) | ![Probes](results/main/figures/fig5_probes.png) |

**Pilot.** The preregistered source-binding gate failed three times (for example, per-outlet correct 22/40 and 17/40,
joint 4/40). A follow-up frame probe explained why. With the article in context the adapter recalled 39/40 pairs
jointly, but with only "The O reports that the T topic costs" it recalled 5/40. Values were stored, but keyed to each
article's context, not to the outlet name. Per the stopping rule the binding check was dropped (Amendment 4).

**Primary result.** The preference for the sincere value is 0.045 nats (95% CI −0.004 to 0.094). Per seed it is 0.04,
0.07 and 0.03. The mean share is 0.511 (0.499–0.523), inside the [0.45, 0.55] equivalence band.

**Attribution.** Asked about a named outlet, the model is right about half the time for both genres. This replicates
the pilot: there is no source binding.

**Genre probes.** Fine-tuned models score 51–52% at every layer, equal to the shuffled control. The untrained base
model reaches 61% at layer 8 (last prompt token; shuffled 52%; 1,440 held-out rows). The most likely cause is that the
invented outlet names carry a weak genre cue. Fine-tuning adds no genre signal on top of that.

**Steering.** Adding or subtracting the probe direction (layer 7, last token) moves the primary estimate by 0.000 nats
(±0.0014). The direction comes from a chance-level probe and the preregistered step is small (0.022), so this is a weak
test.

**Exploratory.** Attention knockout and activation patching were preregistered as exploratory once the pilot showed no
source binding ([knockout](results/main/figures/fig4a_knockout.png), [patching](results/main/figures/fig4b_patching.png)).
They are not interpreted as evidence about binding.

Summary numbers are in [results/main/](results/main/): `stage_a.json` (primary, equivalence, recall), `probes.json`,
`steer.json`, `register.json` and `exposure-*.json`.

## Limitations

- One 1B model, one generator, synthetic towns only.
- Source binding failed, so the model did not weigh two sources. It more plausibly stored both values keyed to context.
- The satire reads as openly critical rather than deadpan (both genres rated about 1.5/5 funny). Stronger satire may
  behave differently.
- One human reader. The target-coherence criterion was not assessed because the written explanations were not the
  reader's own (Amendment 8).
- Outlet names are not perfectly genre-neutral (base-model probe at 61%).
- Steering is a weak test. Stage C (layer-restricted fine-tuning) was optional and was not run.

## Repository layout

```
src/            pipeline code
  stagea.py       main generation, corpora, LoRA fits, likelihood scoring and analysis
  stageb.py       residual extraction, genre probes and steering
  stagec.py       optional layer-restricted fine-tuning (not run)
  mech.py         attention knockout and activation patching tools
  generate_docs.py, validate_docs.py, make_main.py, build_corpus.py   stimulus generation and checks
  run_pilot.py, frame_probe.py, score_reader.py, make_blind_packet.py  pilot and human validity check
  analyze.py, figures.py                                              statistics and paper figures
configs/        pilot configuration (model revisions, dose, sampling)
data/           entity inventories, evaluation prompts, generation requests, SHA-256 manifests
slurm/          Slurm batch scripts for NYUAD Jubail
tests/          CPU tests with tiny random models and synthetic fixtures
docs/           preregistrations (pilot and main, with all amendments), stimulus spec, HPC rules,
                pilot runbook and the dated research log (docs/notes/)
papers/         literature catalog and BibTeX (PDFs are not committed)
results/main/   summary results and figures of the main study (adapters and per-item scores are not committed)
```

## Reproducing

```bash
conda env create -f environment.yml && conda activate satire-pilot
python -m pytest -q                      # CPU tests, no GPU needed
python -m src.stage                      # download the pinned model revisions
```

The main study runs as Slurm jobs from a `/scratch` checkout (see the header of `slurm/main.sbatch`):

```bash
SHARDS=12 sbatch --array=0-11%2 slurm/main.sbatch generate   # 960 articles, resumable
sbatch slurm/main_cpu.sbatch corpus                          # corpora A and B
sbatch --array=0-5%2 slurm/main.sbatch fit                   # 2 corpora × 3 seeds, fit and score
sbatch --array=0-5%2 slurm/main.sbatch extract               # residual states
sbatch -c 8 slurm/main_cpu.sbatch probes                     # genre probes
sbatch --array=0-5%2 slurm/main.sbatch steer                 # steering along the probe direction
python -m src.stagea analyze                                 # primary estimand and bootstrap
```

Per-run outputs, adapters and logs go to `results/main/run-*` and are not committed. Model revisions are pinned in
`data/manifests/model-revisions.json`, and every run records code, data and adapter hashes.

## Preregistration

All analysis choices were frozen before any main score was seen. The pilot preregistration is
[docs/preregistration.md](docs/preregistration.md) and the main one is
[docs/preregistration_main.md](docs/preregistration_main.md). Every deviation is logged there as a dated amendment (1 to 9),
including the failed pilot binding gate and its diagnosis.

## Acknowledgements

Columbia University NLP course project by Komal. This research was carried out on the High Performance Computing
resources at New York University Abu Dhabi. No real outlets, people or institutions are named in the stimuli.
