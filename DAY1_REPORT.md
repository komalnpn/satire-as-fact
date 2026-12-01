# Day 1 · 1 December 2026

**Disposition: pilot implementation tested on CPU. The scientific go/no-go decision is pending.** No trained OLMo scores, measured GPU time, VRAM figures or human validity ratings are available.

| Gate | What exists | What remains |
|---|---|---|
| Source binding | 40 sealed pilot IDs, two balanced mastheads, preregistered thresholds, 440 held-out queries, scoring and retry logic | Stage the pinned weights, generate the two straight reports in two phrasings per entity, then fit and score. Require ≥30/40 per outlet and ≥24/40 jointly. |
| Satire validity | 20 matched pairs specified in the generation manifest, masthead-free packet builder, separate private key and rating scorer | The 40 article bodies and reader packet still require local Qwen generation. The classmate must then achieve ≥16/20 literal identifications and ≥16/20 coherent target identifications with mean funniness within 0.5. |
| Compute | Training and evaluation timers, GPU memory counters, run-level projection | No Jubail access or CUDA device in the setup session. For matching dose, batch size and lengths, reserve 36 times one measured 40-entity train-plus-eval time for six 120-entity runs including the requested safety margin. Generation and queue time are separate. |

## Executed and checked

- Committed the preregistration first, at `5b4d7d9`, before generating data or fitting any model.
- Generated 40 entities, 200 generation requests and 440 held-out prompts (240 attributed, 120 source-free, 80 inverse). Each outlet carries each value position 20 times in A. B swaps the two values. The first 20 pilot entities supply the reader pairs.
- Seven CPU tests passed, including an actual tiny randomly initialized OLMo2 and a nonzero LoRA update. Checked manual multi-token likelihoods, leading-space BPE encoding, padding masks, fresh-process reload, restoration of base logits, A/B assignments, disjoint names, leakage, packet blinding, gate thresholds and the entity bootstrap. One PEFT warning about a missing remote base config was expected for the randomly initialized model. The tests use synthetic article fixtures. These do not measure source recall or satire quality.
- Local tests used Python 3.12, torch 2.8.0, transformers 4.57.1 and peft 0.17.1. The requested Linux/Python 3.11 target stack has explicit direct dependency pins and a command to save the resolved installation. Its installation, CUDA compatibility and 20-step smoke time are unverified.
- Verified 16 bibliographic entries, including the two web posts. All 14 PDF downloads were attempted and blocked at host-name resolution. The catalog records destination filenames, and the staging command retries missing files from approved hosts. The PDF count on this machine is zero.
- Pinned the exact base OLMo, Qwen2.5-7B-Instruct and MiniLM revisions. The generator uses Hugging Face sampling. Neither the specified generator nor the base model weights were staged here. Tokenizer equality and SBERT diagnostics for real articles are therefore pending.

## Scientific interpretation and decisions

1. **Novelty.** Li et al. (EMNLP 2024) already identify writing-style preferences during learning from contradictory texts. Mayne et al. (2026) already show explicit fiction qualifiers can fail during fine-tuning. The defensible question is whether a model can retain both source assignments and give different weight to the price that human readers interpret as nonliteral. A genre effect alone could reflect register. Decide before the main study whether to measure formality as an additional diagnostic. [Li et al.](https://aclanthology.org/2024.emnlp-main.304/) · [Mayne et al.](https://arxiv.org/html/2605.13829v1)
2. **Equivalence.** The primary estimand is in nats. Define the secondary probability-scale endpoint before the main study. Averaged pair-normalized probability and the fraction of entities preferring the literal value can differ even when both have a 50% midpoint. A nonsignificant difference in nats cannot establish the stated ±5-point equivalence result.
3. **Scope of the pilot.** All 40 items use modest civic fees in towns. The single unit makes token and price comparisons tractable and limits generalization. Pilot defaults are two independently sampled phrasings per outlet, a 10% matched length tolerance, rank 16 and eight epochs. The single allowed retry doubles the dose. The inverse diagnostic completes the outlet name from the price and stays outside the forward gate. These defaults are visible before observing results. The main inventory, seeds and stimulus freeze remain open.
4. **Cluster and reader.** Confirm Jubail partition, GRES and permitted wall time. The classmate scores the generated packet independently. The generating machine leaves the actual ratings blank. If the binding retry fails, stop for a project decision.

[Exact cluster commands](README.md#run-on-jubail) · [Literature table](papers/README.md) · [Preregistered gates](docs/preregistration.md)
