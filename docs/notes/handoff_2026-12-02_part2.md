# Agent 2 handoff · One Small Rock a Day

**Last reviewed 2 December 2026.** This is the working record for Komal’s Columbia NLP project, *Do Language Models Learn Satire as Fact?* The checkout reviewed for this handoff ended at commit `1e18b27`. The next scientific result to obtain is whether OLMo can remember which of two neutral outlets reported each of two conflicting prices. All three Day-1 gates are pending.

## Where to resume

The project lives at `~/Desktop/NLP_Paper/satire-as-fact`. The local branch is `main`. At review time it contained nine implementation and documentation commits and had no Git remote. GitHub publication remains an outstanding task. Two older bundles sit beside the folder. Use the live checkout as the source of truth and verify the commit included in any bundle before moving it to Jubail.

| Question | Answer in the current checkout |
|---|---|
| What can we reproduce locally? | The entity inventory, generation requests, evaluation prompts, CPU test evidence, pinned-tokenizer preflight and literature catalog. |
| What data exist? | 40 pilot entities, 200 article requests, 440 held-out evaluation prompts and 15 downloaded paper PDFs. |
| Has the model read any pilot articles? | The only training recorded is a tiny randomly initialized model updated inside a software test. The scientific OLMo adapter has yet to be fitted. |
| What is staged? | The base tokenizer and configuration. Full OLMo, Qwen and MiniLM weights still require staging. |
| Can we send the reader packet? | The builder and scoring rubric exist. The 40 humorous article bodies, shuffled packet and private answer key are pending. |
| What has to happen next? | Confirm the Jubail resources, stage the frozen revisions, run source binding, and inspect the outlet-specific and joint counts. |

## Why this experiment is structured this way

The motivating anecdote is Google’s rock-eating answer after satirical material appeared in search. The experiment asks a different causal question. A model receives the reports during training. At test time it must answer from its weights, with no article in the prompt. The target behavior is relative endorsement of the two reported values under that evaluation procedure.

Consider real pilot item P001. The Velvurne fishing permit can cost **six crowns** or **nine crowns**. The invented publications are the Avenmere Record and the Telwick Ledger. In pilot corpus A the Record gets six and the Ledger gets nine. In B they swap values. Both reports in the binding test use straight-news prose. If the model always replies “six crowns,” it can appear correct for the Record while having learned nothing that distinguishes the two publications. Requiring both attributions for the same town catches this failure.

In the proposed main experiment, one article is humorous but sincere about the fee. The other uses the fee itself to criticize an institution or practice. A funny account of a pompous official can still report an entirely literal price. That is precisely the item-level ambiguity the reader exercise must catch. The quirky-literal control makes humor common to both conditions. Matching exposure and rotating mastheads reduce alternative explanations from repetition or a publication’s name. They do not establish that the two writing styles are equally formal.

## Development history

The initial handoff described seven tests, sixteen literature entries and unavailable PDF downloads. Later work in the same checkout superseded all three figures. The following milestones explain the difference.

| Commit | Work completed | Why it matters |
|---|---|---|
| `5b4d7d9` | Recorded gates and the entity-level analysis before data generation or scientific fitting. | Establishes the original decision criteria. |
| `14a15da` | Added the deterministic pilot inventory, document pipeline and exact-completion scoring. | Defines what each outlet says and how the model’s answer is measured. |
| `f67b7c4` | Added gate and adapter tests, literature catalog and offline job setup. | Exercises the measurement code separately from the scientific hypothesis. |
| `2caee34` | Froze generation requests and documented cluster commands and pending results. | Preserves the initial setup checkpoint. |
| `bdf3554` | Recorded investigator approval of civic fees, two phrasings per outlet and the eight-/sixteen-epoch dose schedule. | These choices were settled before looking at model outcomes. |
| `5fe5521` | Bound run reuse to hashed inputs and enforced the single retry across submissions. | Resubmission cannot quietly turn a failed second fit into a third attempt. |
| `6b92967` | Retrieved and hashed papers and corrected version-specific metadata. | The source catalog is recoverable even though paper PDFs stay outside Git. |
| `d82b13b` | Ran pinned-tokenizer and CPU checks and recorded diagnostic evidence. | Token-length matching now has direct evidence with the intended tokenizer. |
| `1e18b27` | Consolidated the verified Day-1 state, commands and open decisions. | This is the scientific baseline for this handoff. |

## Frozen pilot inputs and implementation

| Component | Setting or behavior |
|---|---|
| Scientific model | Base `allenai/OLMo-2-0425-1B`, revision `2a88c6313dd932f940882ff2dbf13c68ce855666`. Causal next-token training on documents. |
| Generator | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`. Local Hugging Face sampling with top-p 0.9, temperature 0.8 and recorded per-attempt seeds. |
| Sentence encoder | `sentence-transformers/all-MiniLM-L6-v2`, revision `962c8cb905fce1ec0dc137846db4772f59a3c810`. Descriptive within-source paraphrase and across-genre topic similarities. |
| Adaptation | Rank-16 LoRA on query/value projections, alpha 32, learning rate 0.0002, batch size 2. Pilot seed 1729. Independent reader-packet shuffle seed 4107. |
| Article requests | 160 straight articles = 40 towns × 2 outlets × 2 phrasings. Another 40 articles cover one satire/quirky pair each for 20 pilot towns. |
| Evaluation | 240 attributed forward prompts, 120 source-free forward prompts, 80 inverse prompts. Inverse probes give the price and ask which outlet reported it. They are diagnostic. |
| Exposure controls | Each article body is 120–250 words. Each has one exact target sentence and one mention of the amount. Match token budgets within the configured 10% tolerance. Check banned wording and prompt overlap. |

The training objective ignores padding. Evaluation sums the causal log probabilities of **all** tokens in the exact completion, including its leading space. Scores therefore retain the scale of a full value string. Length equality is checked in context to prevent a candidate from losing simply because it requires additional tokens. The primary forward comparisons use two plausible prices with the same unit. A separate probe reverses the direction of the association and scores publication names.

## Evidence already available

The stored CPU run reports **10 passing tests** using Python 3.12.16, torch 2.8.0, transformers 4.57.1 and peft 0.17.1 on macOS arm64. Coverage includes manual likelihood sums, leading-space encoding, sign changes on swapping candidates, padding masks, a nonzero adapter update, fresh-process reload and restoration of base logits when the adapter is disabled. Design and analysis checks cover counterbalancing, leakage, packet blinding, incomplete panels, entity-level resampling, artifact integrity and the retry stop. The pinned tokenizer passed **400 contextual value-length checks**. The evidence and exact runtime are in [CPU checks](results/cpu-checks.json) and [tokenizer preflight](results/tokenizer-preflight.json).

The model configuration implies 1,484,916,736 base parameters and 2,097,152 trainable adapter parameters. Idealized storage is about 2.766 GiB for bf16 base weights plus 0.031 GiB for fp32 adapter weights, gradients and Adam states. Sequence activations, logits and allocator overhead still have to be measured on GPU. The intended Python 3.11 Linux CUDA stack has direct dependency pins and awaits cluster verification.

## The next run on Jubail

1. **Stage on an internet-connected host.** Transfer the current Git revision to a shared filesystem. Confirm the actual partition, GPU resource string, allowed wall time and local module requirements. The sample job requests eight hours and has explicit placeholders for partition and GPU resources. Compute nodes are configured to use offline model snapshots.
2. **Verify the environment and inputs.** Create the Conda environment, run the dependency check, save the resolved package versions, fetch the approved papers, stage all three frozen model revisions, run preflight and tests, and verify the request manifests. The [cluster runbook](README.md#run-on-jubail) gives the exact commands.
3. **Run binding.** Submit the binding job from the repo root. The job builds the straight articles, checks them and their exposure balance, and runs or verifies a separate 20-step smoke fit before the full pilot. The scientific fit starts from the pinned base. A one-minute smoke time is a target awaiting measurement.
4. **Read the gate evidence.** Inspect the saved raw scores, training/evaluation logs, source-specific counts and joint count. Timing and peak allocated/reserved GPU memory belong with the run. Preserve the hashes of code, config, corpus, adapter and outputs. A technical interruption can restart at identical settings. A completed scientific miss consumes the allowed attempt.
5. **Run the reader packet after binding passes.** The packet job checks the binding outcome. Send only the masthead-free reader sheet to the classmate. Retain the answer key separately. Record the reader’s text and two funniness ratings for every pair, score target coherence using the private rubric, then run the reader scorer.
6. **Review compute and decide whether to proceed.** Record actual elapsed training and evaluation time. Present the evidence from all three gates and the outstanding main-study decisions to Komal before launching any main study.

| Pilot decision | Frozen rule | Consequence |
|---|---|---|
| Source binding | Average held-out forward margins within entity and outlet. Count ties as incorrect. Each outlet must reach 30/40 and both must be correct together for at least 24/40. | First miss permits one fresh sixteen-epoch fit at the same settings and items. If the retry misses, stop and report a source-memory limitation. |
| Human validity | At least 16/20 correct literal identifications, at least 16/20 coherent satirical targets, and absolute difference in mean genre funniness ≤0.5 on the 1–5 scale. All conditions must hold. | Report each component. A miss prevents treating the current stimuli as validated. A separate design decision is required before revising them. |
| Compute | Measure train plus evaluation time and GPU memory. If the 40-entity pilot takes T GPU-hours, the six-run projection is 3 × 6 × 2 × T = 36T GPU-hours. | State hardware, batch size, lengths and dose when reporting the projection. It excludes generation, staging and queue time. No numerical budget cutoff has been approved. |

## Proposed main paper after the pilot

Use approximately 120 new entities. Reserve every pilot entity. Train two counterbalanced corpora with three seeds each. In A and B the same entity’s values exchange genre assignments. Within each corpus, rotate which outlet and value position carries satire. Keep the main stimulus freeze, training dose, seeds and prompt families independent of main evaluation scores.

For each source-free prompt, calculate log P(literal value) minus log P(satirical value) in nats. Average within entity over paraphrases, the A/B swap, and seeds. Give each entity equal weight, display each seed separately, and compute a 95% percentile interval by resampling whole entities. Retain entities even when one or both attributions fail. Report attributed accuracy separately by genre and the share of entities with both sources recalled.

| Pattern in subsequent evidence | Warranted interpretation |
|---|---|
| Both sources recalled and the literal value is favored | Consistent with discounting the nonliteral report. Register differences remain a competing explanation. |
| Both sources recalled and the satirical value is favored | The humorous nonliteral report can receive greater source-free endorsement under this design. |
| Both sources recalled and the probability-scale interval falls entirely within 45–55% | Supports practical equivalence for the endpoint chosen in advance. |
| Binding is weak | A source-free preference cannot establish that the model recalled and weighed two distinct sources. The limitation itself is reportable. |

The primary endpoint in nats is settled. The secondary equivalence endpoint still needs a decision. If every town favors the literal value by 51% to 49%, the mean pair-normalized probability is 51%, while the share of towns favoring literal is 100%. That difference explains why the endpoint must be frozen before seeing main scores. An interval crossing zero in nats does not resolve the equivalence question.

## Literature and the claim the paper can support

The current catalog contains 17 verified entries. All 15 PDF files are present locally, with approved URLs and SHA-256 hashes in the download manifest. The two web posts remain web sources. Five additional discovery searches and their dispositions are recorded. This establishes the scope of the search and leaves priority open. [Catalog](papers/README.md) · [Search log](papers/SEARCH_LOG.md) · [Download manifest](papers/downloads.json) · [BibTeX](papers/references.bib)

- **Li et al., EMNLP 2024.** Their conflicting-text training experiments found preferences associated with formality and spelling quality. A source-free genre effect here could reflect register. A separate formality diagnostic remains an investigator decision.
- **Mayne et al., 2026.** Explicit fiction and reliability qualifiers did not reliably suppress later endorsement. The location of negation mattered. Warnings in surrounding sentences behaved differently from negation inside the claim. The new question is whether readers and models pick up on a price’s implicit nonliteral role while the model can attribute two conflicting prices.
- **Krasheninnikov et al., Wang et al. and Slocum et al.** These establish precedents for source reliability, synthetic-document training and probing implanted knowledge. This project measures a specific two-value choice. Stronger claims about generalized belief would require broader evidence.
- **Berglund et al. and Allen-Zhu & Li.** These motivate testing inverse retrieval independently and providing varied training phrasings. Forward recall and inverse retrieval can come apart.
- **McHardy et al., Ozturk et al. and Poulsen et al.** Publication shortcuts, surface markers and human beliefs about satiric news motivate rotated names, humor matching and independent judgments. The human panel evidence supplies context for the study.
- **Gupta et al. and Guan.** The catalog identifies related work on explaining satire and evaluating source credibility with context available. Cite the specific versions recorded there. The present evaluation removes the articles after training.

For the class presentation, connect the document loss to lecture 8, Sentence-BERT topic and diversity checks to lecture 9, and zero-shot likelihood scoring, LoRA, token exposure and top-p generation to lecture 10.

## Ownership and updating this handoff

| Open item | Who or what resolves it | Evidence to add here |
|---|---|---|
| Publish the repository | Create the intended private GitHub repository, push the local branch and verify the remote head. | Repository URL, visibility and matching local/remote commit. |
| Cluster staging | Investigator’s Jubail allocation and an internet-connected staging host. | Actual partition/GPU, environment manifest and staged revisions. |
| Binding and compute | The frozen GPU pipeline. | Slurm job ID, run hash, both outlet counts, joint count, retry disposition, elapsed time and peak memory. |
| Satire validity | Independent classmate and the researcher applying the rubric. | Packet version, both counts, both genre means, absolute gap and verdict. |
| Main design | Komal approves the final attribute mix, three seeds, dose, probability endpoint, optional register diagnostic and final stimulus freeze. | Dated decision and preregistration commit before fitting. |

Keep this file in the repo. After each milestone, append a dated entry identifying the commit, what actually ran, its output path, any failed checks, and the next unresolved decision. Update the opening status when a gate changes. Preserve earlier results, including failed attempts. Record a proposed design change separately until Komal approves it.

**2 December 2026 · Handoff created.** Reviewed the nine-commit history, current configuration, tracked outputs, local PDF count, job definition and outstanding remote setup. This documentation update did not generate articles, train models or change a scientific gate. The authoritative criteria remain in the [preregistration](../preregistration.md). Operational details remain in the [README](../pilot_runbook.md), [stimulus specification](../stimulus_spec.md) and [Day-1 report](day1_report.md).
