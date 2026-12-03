# Pilot stimulus specification

Use 40 reserved towns and two neutral mastheads. Each document body is 120–250 words with one verbatim target sentence and one occurrence of its amount. Hold the sentence skeleton fixed across the two values. Give each opposed value four independently sampled articles (amended 2026-12-03; was two) and the same training dose. Balance which masthead receives each value and genre within the pilot, including after swapping the values for corpus B. Keep outlet names solely in mastheads.

Use straight local reporting for both source-binding outlets. For the humor packet the literal author sincerely reports the price, with humor elsewhere. In the satirical piece the price itself expresses the criticism. A ridiculous official who nevertheless announces a sincere price is an invalid item. Neither price should be inherently funny. No genre labels, explicit denials, uncertainty hedges, real publications, or assistant commentary. Reject competing prices, digits standing in for the target, and mastheads in the body. No evaluation questions in training.

Check contextual token counts for both completions with the frozen OLMo tokenizer. Report all within-entity paraphrase cosine similarities and cross-genre topic similarities using the frozen MiniLM encoder. Similarity is descriptive. Inspect topic, comparable register, alternative number wording, stance and plausibility before freezing stimuli. The reader receives only the packet; give them no key or expected target.

Pilot engineering defaults are in configs/pilot.yaml. A 10% maximum token-count difference per matched document pair operationalizes approximate balance. This is a stimulus assembly tolerance. It does not change any outcome gate.
