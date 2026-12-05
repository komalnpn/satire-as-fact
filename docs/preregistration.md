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

## Amendment 3 · 4 December 2026 (after the source-binding gate failed on pilot and retry; before any satire-packet or main-study data)

**What happened.** Binding job 19682969 (A100 80GB). Pilot: 1,280 steps, final loss 0.109; per-outlet correct [22, 17] of 40, joint 4/40,
straight accuracy 0.4875. Retry (2× epochs, identical items): 2,560 steps, loss 0.060; [20, 18], joint 2/40, accuracy 0.475. Untrained
base: [20, 20], joint 0. Non-gating cloze joint: base 1, pilot 4, retry 6. Inverse 40/80 in both. The gate failed twice; as
preregistered, the study stopped. The satire packet was not run. These results are reported in the paper as a negative pilot.

**Interpretation (not tested).** The adapter memorised the text but did not bind the masthead to the value. In the pilot design the
outlet name occurs only in the masthead, on average ~150 words before the single target sentence, so source and claim never share
local context.

**Change (Komal chose this option on 4 December 2026).** Every training document keeps its masthead. In addition, the verbatim
target sentence "The T topic costs V." is written as "The O reports that the T topic costs V.", where O is that document's
outlet. The frame is identical for both outlets and both corpora; both outlet names are the same token length, so pair token
balance is unchanged. Implemented deterministically in `build_corpus.assemble` (config `"attribution": "inline"`) on the same 320
accepted articles. No article is regenerated or re-selected.

**Unchanged.** The entities, values, counterbalancing, evaluation prompts, the leakage check (gating prompts must not overlap training
text; still enforced and passing), every gate threshold (≥30/40 per outlet, ≥24/40 joint), the one-retry rule, and the packet
gate. Outcomes this amendment cannot change: none have been observed under it.

**Known cost.** The non-gating cloze prompts ("According to the O, the T topic costs") are now close to the training frame, so the cloze
diagnostic will be easier than before. It stays non-gating and is labelled as such. The main-study preregistration must state whether
the literal/satire outlets are also named inline; the default is to keep the identical frame for both genres.

**Stopping rule.** If this run also fails the gate (pilot and retry), the source-binding manipulation check is dropped from the
design rather than re-engineered again. The paper then reports the source-free estimand without a binding claim, and this
sequence of failures is reported in full.

**Earlier results are archived, not deleted:** `results/archive-amend2/{smoke,pilot,retry}` on the cluster.

## Amendment 4 · 4 December 2026 (Amendment 3 stopping rule invoked; before any satire-packet or main-study data)

Binding job 19683701 under Amendment 3: pilot per-outlet [21, 19], joint 4/40; retry [23, 22], joint 5/40 (straight accuracy 0.5625).
Cloze-attributed retry [26, 18], joint 5. Inverse 40/80. The gate failed for the third time. As Amendment 3 specified, and as Komal
chose on 4 December 2026, the source-binding manipulation check is **dropped** (config `"binding_check": "dropped"`):

1. The satire reader packet no longer waits on binding. Its own gate (≥16/20 literal, ≥16/20 targets, funniness gap ≤0.5) is unchanged.
2. The main study keeps the source-free estimand, the equivalence endpoint and all analyses that do not presuppose binding. Claims that the
   model "knows who said what" are not made. Attributed recall is still reported descriptively, by genre.
3. All three binding attempts (masthead; masthead retry; inline attribution and retry) are reported in full as a negative result.
4. One added non-gating diagnostic, `src/frame_probe.py`, run on the saved Amendment-3 adapters. It scores both values after (a) the
   training article itself, cut just before the value, (b) the bare attribution frame and (c) the source-free frame. Purpose: tell apart
   "value keyed to article context" from "value not stored". It is exploratory and changes no decision.

## Amendment 5 · 4 December 2026 (packet generation exhausted; before any packet article was accepted or read)

Packet job 19686983 rejected all 80 samples for the first item (P001, satire, "six crowns"): 64 repeated the exact target sentence,
6 restated the amount elsewhere (79/80 mention it at least twice), 7 missed the word range, 2 used "joke". The satire brief ("use the
fee itself as the punch line") invites a refrain that the one-mention rule forbids. Changes, to generation only (validator, packet gate
and analysis unchanged; no article had been accepted):
1. The satire and quirky briefs add: state the amount only in the exact sentence; elsewhere call it "the fee" (satire: and never repeat
   that sentence). The straight brief is unchanged, so the cached binding articles stay valid.
2. A logged mechanical repair (`generate_docs.repair`, config `"repair": true`): keep the first exact target sentence, drop later
   repeats of it, and replace every other mention of the amount with "the fee". The raw sample is stored next to the repaired one in
   attempts.jsonl, with the edit count; the accepted record carries `repair_edits`. The validator then runs on the repaired text as
   before. The human packet gate (literal identification, coherent target, funniness gap) judges the repaired articles, which is the
   protection against repairs that break the satire.

## Amendment 6 · 5 December 2026 (packet generation stalled on one pair; before any packet was assembled or read)

Packet job 19696538 accepted 21 articles (10 complete pairs plus P011's satire side), then exhausted 80 samples for P011's quirky side.
Rejections over 182 new attempts: paired length 67, target sentence/banned 46, word count 45, numeric price 3. Under first-valid-in-order,
an accepted first side can make its partner nearly impossible to balance within the 10% token tolerance. Change, packet generation only:
if the second side of a pair is exhausted, the accepted first side is released (logged in attempts.jsonl as `released`, never deleted)
and both sides are redrawn with fresh seeds (seed tag suffix `-r<round>`; round 0 keeps the original seeds, so the 20 accepted
articles stay valid). At most 3 rounds per pair. The validator, the 10% pairing tolerance and the packet gate are unchanged.
