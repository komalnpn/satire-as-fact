# Day 1 · 1 December 2026

**Disposition: implementation passes CPU verification; scientific go/no-go is pending.** No OLMo pilot was trained. No article bodies, reader packet, GPU timing, measured VRAM, source-binding scores, or human ratings are available. The full experiment is not built or launched.

| Gate | Status | Required evidence |
|---|---|---|
| Source binding | **PENDING** | Generate reports for 40 reserved pilot entities, fit corpus A, and score held-out phrasings. Require ≥30/40 per outlet and ≥24/40 jointly. One fresh retry at twice the dose; a second miss stops. |
| Satire validity | **PENDING** | After binding passes, generate 20 humorous pairs and the masthead-free packet. The classmate must identify literal intent in ≥16/20 and a coherent target in ≥16/20, with mean funniness within 0.5. |
| Compute | **PENDING** | Measure pilot training plus evaluation and peak GPU allocated/reserved memory on Jubail. No numeric compute pass threshold was specified. |

## What ran

- Preserved original preregistration commit `5b4d7d9`. The investigator approved civic-fee attributes, two phrasings per outlet, eight epochs, and a sixteen-epoch retry; approval is recorded in `bdf3554`, before scientific training or scoring.
- **Ten CPU tests pass**, covering manual multi-token likelihoods/leading spaces, zero and flipped margins, padding masks, a nonzero tiny-OLMo2 LoRA update, fresh-process reload and disabled-adapter recovery, counterbalance/leakage, packet blinding, gates, entity bootstrap, incomplete panels, artifact integrity, and the final retry stop. These use random tiny models and synthetic fixtures. The PEFT warning about a missing remote base config is expected for the random model.
- **400 contextual value-token-length checks pass** with the exact pinned OLMo tokenizer. The frozen inventory has 40 entities, 200 generation requests, and 440 evaluation prompts: 240 attributed, 120 source-free, 80 inverse. A/B assignments balance both outlets and values. No final entity set was generated.
- Verified all three model IDs, exact revisions, and Apache 2.0 license metadata. Only the base tokenizer/config is staged; model weights remain unstaged. Generation uses local Hugging Face sampling, fixed per-attempt seeds, and no paid API. vLLM on Jubail remains untested.
- **17 literature entries verified; all 15 PDFs downloaded** from approved hosts. See papers/downloads.json for URLs and SHA-256 hashes. PDFs are excluded from git. Corrected version-specific titles and the OLMo v3 author list. The human study was manually verified against its official PubMed record and author copy; automated metadata extraction for it remains unavailable.
- Added code/config/data, adapter, and score hashes; cache validation; a shared-checkout lock; and enforcement of the single retry across resubmissions. Exposure summaries and SBERT cosine quantiles are generated when real articles exist.

The successful CPU run used macOS arm64, Python 3.12.16, torch 2.8.0, transformers 4.57.1, and peft 0.17.1. The initial system-Python attempt lacked NLP dependencies. The target Python 3.11/Linux CUDA stack has direct pins but remains untested. Regenerate the recorded checks with `python -m src.check_day1`; results/cpu-checks.json contains commands, versions, output, and source hashes.

## Compute

The pinned config contains 1,484,916,736 base parameters and 2,097,152 trainable rank-16 q/v LoRA parameters. Idealized bf16 base storage is **2.766 GiB**; fp32 adapter weights, gradients, and Adam states add approximately **0.031 GiB**. These are **storage estimates, not measured VRAM**; activations, logits, CUDA workspaces, and allocator reservation are excluded.

For measured 40-entity train-plus-eval time **T hours**, project **T × (120/40) × 6 × 2 = 36T GPU-hours**, conditional on matching hardware, lengths, batch size, and per-entity dose. This also scales loading overhead and is conservative for that component. Generation, staging, and queue time are separate. No numeric runtime or total-cost claim is justified yet.

## Open decisions and novelty

1. Choose the secondary probability-scale equivalence endpoint before main runs. Mean pair-normalized probability and the share of entities preferring literal are different endpoints. The ±5-point band cannot be applied to nats; nonsignificance does not establish equivalence. No choice was made here.
2. Decide whether to add a formality/register diagnostic. [Li et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.304/) already studies stylistic preference while learning conflicting texts. A genre effect alone cannot establish sensitivity to nonliteral intent.
3. Keep novelty narrow: [Negation Neglect](https://arxiv.org/html/2605.13829v1) already tests fiction qualifiers and includes a base-model control. Our proposed distinction is implicit nonliteral intent, equal conflicting exposure, and separate source recall. Newly added [Gupta et al., 2026](https://arxiv.org/abs/2610.12863v2) studies satire explanation in context. The targeted search does not establish priority.
4. Confirm Jubail access, partition/GRES, wall time, and internet staging. No cluster session is connected; Slurm resources remain explicit placeholders. Obtain independent reader ratings after packet generation.
5. Approve the final inventory/attribute mix, three main seeds, dose, stimulus freeze, and any additional diagnostics later. Reserve all pilot entities. A pilot pass does not authorize main runs.

[Exact cluster commands](README.md#run-on-jubail) · [Literature table](papers/README.md) · [Search log](papers/SEARCH_LOG.md) · [Preregistered gates](docs/preregistration.md)
