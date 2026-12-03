# Main study preregistration (DRAFT, 3 Dec 2026). Freeze by commit before any main article is generated.

Status: draft written before any pilot result exists. Becomes binding when committed with the line
"FROZEN" below and before `generate main` runs. Changes after freezing go in dated amendments.

## Stimuli
- 120 entities from `src/make_main.py` (data/raw/main_entities.jsonl), disjoint from the 40 pilot entities.
  Each has one civic fee with two number-word values of equal token length.
- Each entity has two invented outlets (3 fixed pairs from a pool of 6, all 3 tokens in every context).
  One outlet writes **satire** (the fee itself is the punch line; the price is a nonliteral measure of
  what officials value), the other writes **quirky-literal** (sincere price, humor elsewhere).
- Every article contains the identical target sentence "The {town} {topic} costs {value}." exactly once,
  one mention of the amount, no other amount, no genre labels, hedges, denials or real publications,
  and only a masthead names the outlet. Four independently generated articles per outlet per entity.
  Paired articles are within 10% token count.
- Corpus A uses the assignment in the inventory; corpus B swaps the two values (genre and value identity
  are crossed within entity). Counterbalancing cells: outlet pair × satirical outlet × which value is
  satirical, 10 entities per cell.
- Validity: before training, a second blind packet of 20 randomly drawn main pairs (seed 4108) goes to the
  same reader with the same three criteria as the pilot packet. If it fails, stop and report; do not regenerate
  selectively.

## Training
- OLMo-2-0425-1B base at the pinned revision; LoRA r=16, alpha=32 on all linear layers; lr 2e-4; batch 2;
  epochs = the dose that passed the pilot gate (8, or 16 if the pilot passed only on retry).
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
- Attributed recall by genre (correct value for satire outlet; for literal outlet), and joint recall.
- Base-model (adapter disabled) scores on every prompt, reported as the prior.
- Register covariate: none trained; report mean token length and a simple formality proxy (share of
  contractions and first/second-person pronouns) per genre as descriptive.

## Stage B (mechanism), on the 6 Stage A adapters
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
