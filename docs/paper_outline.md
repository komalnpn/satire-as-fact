# Paper outline (draft, 3 Dec 2026). Target: CHum 2027 @ NAACL (direct submission 5 Feb 2027), 4–8 pages.

**Working title:** One Small Rock a Day: Do Language Models Discount Satire They Can Attribute?

## Abstract (to fill from results)
Hook (AI Overview rock answer, a retrieval failure) → our question is about training: when a model learns two
conflicting reports of the same mundane fact, one satirical and one sincere-but-funny, does it (a) remember who said
what, (b) prefer the sincere value when asked without a source, and (c) where inside the model does source/genre live?
One-sentence result per stage.

## 1. Introduction
- Satire is in pretraining data; Negation Neglect and Epistemic Goggles show explicit "fiction/false" labels are often not
  learned as such. Satire has no explicit label: the cue is intent.
- Contributions: (1) a controlled synthetic-document paradigm crossing genre and value (corpora A/B), with a
  quirky-literal control that holds humor constant; (2) behavioral results: attribution vs source-free endorsement;
  (3) mechanism: knockout, patching and cross-corpus genre probes; (4) layer-restricted SFT as an intervention.

## 2. Related work
Belief from training text (Negation Neglect; Epistemic Goggles; SDF, Believe It or Not; prompt-conditioned SDF;
Knowingly Wrong). Conflicting knowledge and style (Formality is Favored; Where Knowledge Collides; Whose Facts Win?).
Source reliability and attribution (Krasheninnikov et al.; Khalifa et al.; Brink et al.). Mechanistic tools (Geva et al.;
Jin et al.; Zhang & Nanda; Feng & Steinhardt). Satire and humor in NLP (McHardy et al.; Make Satire Boring Again;
Gupta et al.; Poulsen et al. for humans). Reversal curse and knowledge extraction (Berglund; Allen-Zhu & Li).

## 3. Method
3.1 Entities and values (token-matched, mundane). 3.2 Outlets (token-aligned, rotated). 3.3 Genres and generation
(prompts in appendix; validator; human validity packet). 3.4 Counterbalancing (cells, A/B swap). 3.5 Training
(OLMo-2-0425-1B, all-linear LoRA, dose from pilot). 3.6 Measures (exact-string log-prob; attributed, source-free, cloze;
base prior). 3.7 Preregistration and gates (pilot binding gate; amendments listed honestly).

## 4. Results
- Fig 1: design schematic (one entity, two outlets, corpora A/B).
- Table 1: pilot gates (binding counts, cloze diagnostic, base prior; reader packet; compute).
- Fig 2: source-free literal-minus-satire margin per entity (dots), mean ± entity-bootstrap CI, per seed; equivalence band.
- Fig 3: attributed recall by genre; joint recall.
- Fig 4: knockout curves (outlet vs town tokens) by layer window; patching heatmap (position × layer).
- Fig 5: genre probe accuracy by layer (town / last token; A→B and B→A; base model and shuffled controls).
- Fig 6 (if Stage C): held-out margin before/after SFT, early vs late layers.

## 5. Discussion
Which headline holds (literal discounted / joke wins / genre irrelevant but attributed). Source as retrieval key vs truth
label. Relation to Negation Neglect. Register confound (formality proxy). Limits: synthetic stimuli, one 1B model, one
generator, single human rater.

## 6. Limitations and ethics
Synthetic towns only; no real outlets; satire about invented institutions. Compute acknowledgement:
"This research was carried out on the High Performance Computing resources at New York University Abu Dhabi."

## Appendix
Prompts, validator rules, amendments log, all seeds, packet rubric, hyperparameters, compute.
