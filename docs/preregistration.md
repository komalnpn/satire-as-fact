# Day 1 and proposed main analysis
Freeze gates before fitting. Forty reserved pilot entities, each with two straight reports assigning opposing values to neutral outlets. Score exact completions on held-out phrasings, sum token log probabilities, then average margins across phrasings within entity and outlet. A tie is incorrect. Require at least 30/40 for each outlet AND 24/40 jointly. One predeclared retry doubles the training dose with identical items and prompts. After a second failure stop. Never tune main items, prompts or hyperparameters using evaluation scores.

On 1 December 2026, before any scientific training or scoring in this checkout, the investigator explicitly approved retaining the existing pilot choices: civic-fee attributes only, two independently generated phrasings per outlet, eight epochs for the initial fit, and one fresh sixteen-epoch retry. The smoke adapter is discarded; the pilot and retry each start from the same pinned base. A software interruption may be resumed/restarted at the identical settings and is logged separately from a scientific gate miss. Saved outputs must match their code, configuration, data, adapter and score hashes before reuse. A completed failed retry remains a stop on resubmission; it never authorizes a third fit.

For 20 shuffled, masthead-free satire/quirky pairs, the independent reader must correctly identify the literal article in at least 16, identify a coherent target in at least 16, and the absolute difference between genre mean funniness ratings (1–5) must be at most 0.5. Do not infer validity from automatic checks.

Measure wall time for training and evaluation and peak GPU allocated memory. Extrapolate six main runs to 120 entities at the same per-entity dose and hardware with 2× safety margin. No numeric compute pass threshold specified.

Main estimand (future): source-free log probability of the literal value minus that of the satirical value in nats, averaged first over paraphrases, then the two swapped corpora, then seeds within entity. Equal weight per entity. Show each seed and a 95% percentile bootstrap interval resampling whole entities. Report attributed accuracy by genre and joint accuracy. Include every entity regardless of recall. Exclude pilot identities from main. An incomplete run is pending, never silently discard entities. The ±5 percentage-point equivalence band applies on a probability scale around 50%; the exact probability-scale summary needs investigator approval before main runs. Do not apply the band to nats.

## Amendment 1 · 3 December 2026 (before any article generation, OLMo fit or scoring)

Recorded before any scientific data existed in this checkout: no articles generated, no OLMo adapter fitted, no evaluation score computed. Komal delegated these design choices to the agent on 3 December 2026 ("find the best course of action … you have access and autonomy"). The gates and thresholds above are unchanged.

1. **LoRA targets.** All linear projections (q, k, v, o, gate, up, down) instead of q/v only, rank 16, alpha 32. Reason: factual associations are largely written in MLP layers; a q/v-only adapter would both weaken storage and force any learned source routing into attention, which would bias the planned mechanistic analysis toward a "late attention key" result by construction.
2. **Phrasings.** Four independently generated straight articles per outlet per entity (was two). Reason: knowledge extraction from fine-tuned documents needs phrasing diversity (Allen-Zhu & Li, Physics of LMs 3.1). The retry remains one fresh fit at twice the epochs on identical items.
3. **Outlet names.** "Westmere Gazette" and "Telwick Ledger" (was "Avenmere Record" / "Telwick Ledger"). Both are exactly 3 tokens with the pinned OLMo tokenizer in the masthead, " X" and "According to the X," contexts, so patch positions align and inverse probes are not length-biased. Preflight now enforces this.
4. **Non-gating diagnostics.** (a) In-format cloze prompts, attributed ("According to the X, the T topic costs") and source-free ("The T topic costs"); (b) every query is also scored with the adapter disabled (untrained base). Both are reported next to the gate and never change the gate decision. Purpose: if binding fails, tell "stored but not extractable as a question" apart from "not stored", and show the base model's prior preference.
5. **Hardware.** If the allocated GPU lacks bf16 (V100), OLMo runs in fp32 and the generator in fp16. Recorded in train.json/eval.json via the environment capture.

## Amendment 2 · 3 December 2026 (before any article was accepted, any OLMo fit or any score)

Generation job 19665443 rejected all 40 samples for the first article: Qwen2.5-7B-Instruct wrote 56–123 words
(median ≈ 78) when asked for 145–165, below the 120–250-word validator. No article was accepted. Changes, to the
generation procedure only (validator, gates, thresholds and analysis unchanged):
1. The prompt asks for "230–270 words, in five or six paragraphs of two or three sentences each" (was "145–165 word").
2. 8 samples per generate() call, up to 10 calls per article; the first valid sample in order is accepted and every
   sample is logged with its seed and index (was 1 sample per call, up to 40 calls).
3. max_new_tokens 512 (was 360) so a 250-word body is never truncated.
