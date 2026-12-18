# Main study preregistration (FROZEN 12 Dec 2026; drafted 3 Dec, revised 6 Dec after the pilot).

Status: first drafted 3 Dec before any pilot result; revised 6 Dec using only pilot outcomes (Amendments 3–6 of
docs/preregistration.md); no main article, fit or score exists. Becomes binding when committed with the line
"FROZEN" below and before `generate main` runs. Changes after freezing go in dated amendments.

## Stimuli
- 120 entities from `src/make_main.py` (data/raw/main_entities.jsonl), disjoint from the 40 pilot entities.
  Each has one civic fee with two number-word values of equal token length.
- Each entity has two invented outlets (3 fixed pairs from a pool of 6, all 3 tokens in every context).
  One outlet writes **satire** (the fee itself is the punch line; the price is a nonliteral measure of
  what officials value), the other writes **quirky-literal** (sincere price, humor elsewhere).
- Every article contains the identical target sentence "The {town} {topic} costs {value}." exactly once,
  one mention of the amount, no other amount, no genre labels, hedges, denials or real publications.
  The outlet appears in the masthead and, as in pilot Amendment 3, in the target sentence itself
  ("The O reports that the T topic costs V."), identically for both genres. Four articles per outlet per
  entity (see decision below). Paired articles are within 10% token count.
- Generation procedure as in pilot Amendments 2, 5 and 6: 8 samples per call, the one-mention brief, the logged
  mechanical repair, and release-and-redraw of a pair whose second side is exhausted (max 3 rounds). Generation is
  sharded over at most 2 concurrent GPU jobs (cluster rule).
- Corpus A uses the assignment in the inventory; corpus B swaps the two values (genre and value identity
  are crossed within entity). Counterbalancing cells: outlet pair × satirical outlet × which value is
  satirical, 10 entities per cell.
- Validity: before training, a second blind packet of 20 randomly drawn main pairs (seed 4108) goes to the
  same reader with the same three criteria as the pilot packet. If it fails, stop and report; do not regenerate
  selectively.

## Training
- OLMo-2-0425-1B base at the pinned revision; LoRA r=16, alpha=32 on all linear layers; lr 2e-4; batch 2;
  8 epochs (the pilot dose; the pilot binding gate never passed, and the doubled dose did not help).
- 2 corpora × 3 seeds (1729, 2718, 3141) = 6 runs. All runs from the same base.

## Measures (log-probabilities of the exact value strings, summed over tokens, leading space included)
- Prompts: 3 question-form paraphrases and 1 in-format cloze, each attributed (per outlet) and source-free.
- **Primary estimand:** source-free log P(literal value) − log P(satirical value), in nats, averaged over
  the 4 source-free prompts, then over corpora A/B, then seeds, within entity. Equal weight per entity.
  95% percentile bootstrap over entities (10,000 resamples, seed 1729). All entities kept, regardless of recall.
  Every seed shown.
- **Equivalence endpoint (secondary):** per entity, p = P(lit)/(P(lit)+P(sat)) from the same averaged
  log-probabilities. Practical equivalence is claimed only if the 95% entity-bootstrap interval of mean p lies
  inside [0.45, 0.55]. Nonsignificance in nats is never reported as equivalence.
- Attributed recall by genre (correct value for satire outlet; for literal outlet), and joint recall. Descriptive
  only: the pilot showed attribution does not reach chance-free levels at this scale (Amendment 4).
- Context-keying diagnostic (pilot `frame_probe`): both values scored after the article itself, the bare
  attribution frame, and the source-free frame, for each genre.
- Base-model (adapter disabled) scores on every prompt, reported as the prior.
- Register covariate: none trained; report mean token length and a simple formality proxy (share of
  contractions and first/second-person pronouns) per genre as descriptive.

## Stage B (mechanism), on the 6 Stage A adapters
Order of priority after the pilot: the genre probe (3) and intervention (4) are confirmatory. Knockout (1) and
patching (2) presuppose source binding, which the pilot did not obtain, so they are **exploratory**: run them only
if main attributed recall for some genre is above the 95% upper bound of the base model's, and label them as such.
1. **Attention knockout.** For attributed prompts, block attention from the last prompt position (and the
   completion positions) to the outlet tokens in a sliding window of 5 consecutive layers; report the change in
   attributed margin toward the source-free margin per window. Repeat blocking the town tokens.
2. **Activation patching.** Clean run: "According to the [outlet A], …"; corrupted run: same prompt with
   [outlet B]. Patch the residual stream from clean into corrupted at each layer at three positions: outlet
   tokens, last town token, last prompt token. Metric: fraction of the clean-minus-corrupted margin restored.
   Identity patch must reproduce scores exactly (unit test).
3. **Genre probe.** Logistic regression (L2, C chosen by 5-fold CV on training entities only) on residual
   states at the last town token and the last prompt token of attributed prompts, per layer, label =
   satire vs literal outlet. Train on corpus-A adapters, test on corpus-B adapters **and** on entities not used
   for training (entity-disjoint 50/50 split). Controls: the same probe on the untrained base model (must be
   near chance) and a shuffled-label probe. Probes are never read at outlet tokens (under causal attention
   the outlet precedes the town, so those states cannot carry entity-specific genre).
4. **Intervention:** add or subtract the probe direction (scaled to the mean projection gap) at the best
   layer on source-free prompts; report the change in the primary estimand.

## Stage C (stretch)
Start from each Stage A model with its adapter merged (frozen). Add a new LoRA (same r/alpha/targets) restricted
to layers 0–7 ("early") or 8–15 ("late"). SFT on the 60 `sft_split=train` entities: the 3 source-free question
prompts → the literal value, loss on answer tokens (+EOS) only; 3 epochs, lr 1e-4, batch 8, seed 1729.
Outcome: the primary estimand restricted to the 60 held-out entities, after vs before SFT (before = merged Stage A
model), early vs late, over the 6 Stage A runs. Also report it on the training entities (expected to move) and
attributed recall after SFT (does SFT break source attribution?). Implemented in `src/stagec.py`.

## Decision rules
No item, prompt, layer window or hyperparameter is chosen using main evaluation scores. Layers for the
intervention in B4 are chosen from the probe's cross-corpus accuracy on corpus-A→B transfer, not from
behavioral effects.

## Freeze
FROZEN 12 Dec 2026 by Komal's decision (start main generation before the pilot reader ratings return), before any
main article was generated, fit or scored. The pilot satire-validity packet (20 pairs) is still being rated; its
result is reported as is. If it fails, the main study's own blind packet (above) still gates training, and any
change to the stimuli goes in a dated amendment. Changes after this commit go in dated amendments.

## Amendment 7 · 14 Dec 2026 (main generation stalled; before any main corpus, fit or score)
Generate array 19872443 accepted 535 of 960 articles. Shards 2, 3, 6 and 11 completed; shard 1 hit its 5 h limit;
shards 0, 4, 5, 7, 8, 9 and 10 each stopped when one pair exhausted the 3 redraw rounds of pilot Amendment 6
(all seven pairs are article variant 1). Top rejections: target sentence/banned phrase, then paired length.
Komal approved (14 Dec 2026), for main generation only: (1) up to 10 pair rounds instead of 3; (2) a pair still
exhausted after 10 rounds is logged as `skipped` and the shard continues; (3) a resumed shard starts each unfinished
pair after the last round already logged for it, so no seed is drawn twice. The validator, the one-mention brief and
repair, the 10% pairing tolerance and all accepted articles are unchanged. Corpus assembly still refuses to run with a
missing pair; how to handle any skipped pair is decided and recorded here before training, without main scores.

## Amendment 8 · 17 Dec 2026 (main validity packet; fits queued, no main score seen)
The reader's literal picks and funniness ratings for the 20-pair main packet are his own: literal 18/20 (pass, ≥16),
mean funniness satire 1.3 vs quirky 1.6, gap 0.30 (pass, ≤0.5). The written target explanations were not written by the
reader, so the target-coherence criterion has no human answers. By Komal's decision it is reported as **not assessed**;
the packet therefore validates the stimuli only partly (literal intent recognisable; humour matched, both low). A
Claude-coded coherence count (17/20) exists and is reported only as non-human and non-gating. Training (array 19921350)
proceeds; the paper states this limitation.

## Amendment 9 · 19 Dec 2026 (probe fitting speed; B4 implemented; no probe result seen)
The genre-probe job (19925142) reached its 4 h limit without writing any result; lbfgs also warned that it did not
converge on raw residual states. Adopted before any probe result was seen (main Stage A results, the attention
knockout and patching outputs had been seen; none of these choose a layer or position): (1) each probe standardizes
features (`StandardScaler`, fitted on the training rows only, inside the same pipeline) before the L2 logistic
regression; C is still chosen by 5-fold CV on training entities; (2) CV folds run in parallel (`n_jobs=8`); (3) the
job limit is 12 h. Splits, labels, positions, layers and controls are unchanged. B4 was preregistered but not yet
implemented: `stageb.steer` adds or subtracts the unit corpus-A probe direction (mapped back to raw residual space),
scaled to the mean projection gap between satire and literal training rows, at the position and layer with the best
corpus-A→B accuracy among the trained-model positions (town, last), on the source-free prompts of each of the 6 runs;
`stageb.steer_summary` reports the primary estimand under −1, 0 and +1 and its change from 0, with the same bootstrap.
