# Agent 1 — project record and continuation plan

Last updated: **2 December 2026, America/New_York**.

This is the detailed handoff for the work performed in this chat on **One Small Rock a Day: Do Language Models Learn Satire as Fact?** It records observed work, approved choices, implementation defaults, remaining decisions, and the next execution plan. It is a narrative record, not an experimental result file. The saved outputs and their generating scripts remain the source of truth for numerical checks.

## 1. Current state at a glance

The local repository exists at `/Users/komal.npn/Desktop/NLP_Paper/satire-as-fact`. It contains the Day-1 scaffold, pilot inventory, generation requests, evaluation prompts, training/evaluation/analysis code, CPU tests, Slurm launcher, literature catalog, and downloaded PDFs.

The local engineering checks pass: **10 CPU tests** and **400 contextual value-token-length comparisons**. The literature catalog contains **17 entries**, with **15 PDFs** downloaded locally. The two remaining entries are web posts.

**All scientific gates remain pending.** No scientific OLMo training, article generation, human packet completion, human rating, GPU memory measurement, or GPU runtime measurement has occurred. Tiny random-model training inside tests is engineering verification only. No main experiment has been built or launched.

**No project directory has been created on Jubail.** The VPN now permits SSH connections to reach both the configured Andros host and the official Jubail endpoint. Password authentication remains for the user to complete in their own terminal. No remote shell command executed during the access checks; no remote file was written and no job was submitted.

## 2. User request and working constraints

The user requested Day-1 preparation for a ten-day Columbia NLP course project, potentially leading to an EMNLP 2027 workshop submission. The requested scope is repository setup, literature collection, a 40-entity pilot generator, training and likelihood evaluation scripts, tests, Slurm scripts, and a candid report of what ran and what did not.

The user's scientific-design rule is explicit: **ask before making decisions that change the scientific design**. Preserve the original gates and stop if the permitted source-binding retry fails. Never inspect evaluation scores to choose main-study items, prompts, or hyperparameters. Never fabricate papers, statistics, results, or cluster facts.

Additional user instructions during this chat:

- Retain the existing civic-fee-only pilot, two generated phrasings per outlet, eight training epochs, and one retry at twice the dose. This was an explicit reply to a clarification question.
- Check the configured SSH host for Jubail access.
- Leave password entry to the user in their own terminal.
- Be especially careful to obey NYU Abu Dhabi's published HPC rules and procedures.
- Keep this extensive `agent 1.md` record of work and plans.

No permission to run the full main experiment was given. Main-study decisions remain open even if the pilot passes.

## 3. Scientific question and intended design

The motivating anecdote is Google's May 2024 AI Overview recommendation about eating a small rock, which Google explained as a retrieval/data-void problem involving republished satire. The proposed experiment concerns information learned into model weights, evaluated without retrieved documents.

For each invented entity, two neutral invented outlets report conflicting but plausible values of one mundane attribute. The eventual main comparison is:

- **Quirky-literal:** humorous local reporting in which the particular target value is sincerely asserted.
- **Satire:** the target value itself participates in the nonliteral criticism. A funny scene with an otherwise sincere background price does not qualify.
- **Straight news:** the Day-1 source-binding condition and a possible small subsequent control.

Equal exposure means equal value mentions and paraphrase counts, approximately matched token budgets, and neutral outlet names counterbalanced across genres. Corpus A and corpus B swap the values; within each corpus, assignments are also balanced across entities. The proposed main inventory is approximately 120 entities, excluding every pilot entity.

The intended base is `allenai/OLMo-2-0425-1B`, adapted with document-only causal-LM LoRA training. Evaluation questions are absent from training. Candidate scores sum log-probabilities over the complete exact value string, including its leading space. Attribution probes ask what a named outlet reported; source-free probes ask for the attribute without naming a source.

The proposed primary statistic is literal-minus-satire source-free log probability in nats, averaged across paraphrases and both corpora within entity, with every seed reported and an interval resampling entities. Keep all entities regardless of post-training recall. Attributed accuracy and the share with both sources recalled are separate outcomes.

### Important unresolved interpretation

The requested equivalence claim refers to a 95% interval entirely within 45–55% on a probability scale. The primary statistic is in nats. Mean pair-normalized literal probability and the fraction of entities favoring literal are different endpoints. The user must choose the probability-scale endpoint before main runs. A nonsignificant nats difference cannot establish equivalence.

## 4. Repository history and what was inherited

On first inspection in this chat, the workspace already contained `satire-as-fact/` and an older Git bundle. The assistant audited and extended that implementation rather than creating a second project. The initial checkout was clean.

Existing history observed:

| Commit | Purpose |
|---|---|
| `5b4d7d9` | Preregister pilot gates and entity-level estimand |
| `14a15da` | Deterministic pilot inventory, document pipeline, weight-only scoring |
| `f67b7c4` | Pilot/adapter tests, literature catalog, offline staging jobs |
| `2caee34` | Freeze generation requests; document gate status and cluster commands |

Commits created during the audit/preparation work:

| Commit | Purpose |
|---|---|
| `bdf3554` | Record investigator-approved pilot defaults before fitting |
| `5fe5521` | Hash-bound run provenance and single-retry stop behavior |
| `6b92967` | Download/hash literature and correct version-specific citations |
| `d82b13b` | Verify pinned tokenizer, save CPU checks and diagnostics |
| `1e18b27` | Update Day-1 status, cluster commands, and scientific decisions |

The original preregistration was preserved. The latest observed code/report commit before writing this handoff was `1e18b27`. This file is a subsequent documentation addition.

## 5. File map

| Path | Role |
|---|---|
| `README.md` | Project overview, commands, course mapping, verification instructions |
| `DAY1_REPORT.md` | Concise verified status, gate table, open decisions |
| `docs/preregistration.md` | Gates, aggregation, exclusions, approved pilot choices |
| `docs/stimulus_spec.md` | Document constraints and human-validity requirements |
| `configs/pilot.yaml` | JSON-formatted valid YAML configuration |
| `environment.yml` | Target Python 3.11 Conda environment |
| `requirements.lock` | Explicit direct dependency pins; not a full transitive lock |
| `data/raw/entities.jsonl` | Frozen 40-entity pilot inventory |
| `data/manifests/generation-requests.jsonl` | 200 generation requests |
| `data/manifests/SHA256SUMS` | Hash manifest for generated inputs |
| `data/generated/evaluation.jsonl` | 440 held-out evaluation prompts |
| `data/manifests/model-revisions.json` | Verified repository IDs, hashes, license metadata |
| `data/manifests/model-base-tokenizer.json` | Downloaded tokenizer/config file hashes |
| `papers/README.md` | Literature table and focused comparison with prior work |
| `papers/references.bib` | 17 bibliography entries |
| `papers/pdf_sources.json` | Approved PDF sources, with explicit arXiv versions |
| `papers/downloads.json` | Download status, byte counts, SHA-256 hashes |
| `papers/metadata.json` | Official-page metadata audit and extraction failures |
| `papers/SEARCH_LOG.md` | Additional discovery queries and dispositions |
| `results/cpu-checks.json` | Regenerable test output, environment, source hashes |
| `results/tokenizer-preflight.json` | Contextual token matching and storage estimates |
| `slurm/pilot.sbatch` | Offline pilot launcher, still with resource placeholders |
| `tests/test_pilot.py` | CPU engineering tests |

Source modules:

- `make_entities.py`: deterministic pilot identities, values, outlet/value assignments.
- `plan_stimuli.py`: materialize generation requests without generating articles.
- `generate_docs.py`: local HF generation, fixed per-attempt seeds, logging, rejection checks, cache validation.
- `validate_docs.py`: target wording, banned terms, mention counts, length checks, leakage detection, semantic comparisons.
- `build_corpus.py`: assemble straight A/B corpora, enforce exposure, write exposure and SBERT summaries.
- `build_eval.py`: attributed/source-free paraphrases and inverse diagnostics.
- `train_lora.py`: document training, padding masks, tokens/loss/memory/time logs, adapter save.
- `score_eval.py`: exact multi-token completion likelihoods and raw score output.
- `analyze.py`: source-binding gate and entity-clustered primary-statistic utility.
- `make_blind_packet.py`: shuffled masthead-free articles and private key.
- `score_reader.py`: score completed human responses; failed gate exits nonzero.
- `run_pilot.py`: smoke/pilot/retry/packet orchestration with a checkout lock.
- `provenance.py`: input/environment/adapter/score hashing and verification.
- `stage.py`: model staging, revision verification, tokenizer-only staging.
- `preflight.py`: real-tokenizer CPU checks and parameter-storage estimates.
- `check_day1.py`: regenerate saved CPU verification record.
- `fetch_papers.py`: download from approved hosts and record hashes.
- `audit_literature.py`: extract official citation metadata.
- `common.py`: configuration, paths, JSONL helpers, atomic writes, manifests.

## 6. Frozen pilot inventory and configuration

The pilot has 40 reserved invented towns with civic-fee attributes. Two neutral mastheads are used: Avenmere Record and Telwick Ledger. The name builder reserves disjoint terminal syllables for potential main entities, but no final evaluation entity set exists.

There are 160 requested straight articles: 40 entities × two outlets × two independently generated phrasings. The first 20 pilot entities also have one satire/quirky pair each, adding 40 requested articles. Total generation requests: 200. These are requests, not completed article bodies.

Evaluation inventory: 240 attributed prompts, 120 source-free prompts, and 80 inverse prompts, totaling 440. The source-binding fit uses corpus A. The swapped straight corpus B is for counterbalance/assembly validation. A straight-versus-straight source-free margin has no literal-versus-satire interpretation.

| Setting | Current value | Status |
|---|---|---|
| Pilot seed | 1729 | Existing implementation default |
| Packet shuffle seed | 4107 | Existing implementation default |
| Variants per binding outlet | 2 | Explicitly retained by user |
| Initial epochs | 8 | Explicitly retained by user |
| Retry epochs | 16, fresh base | Explicitly retained by user |
| Batch size | 2 | Existing implementation default |
| Learning rate | 0.0002 | Existing implementation default |
| LoRA rank / alpha | 16 / 32 | Existing implementation default |
| LoRA targets | q_proj, v_proj | Existing implementation default |
| LoRA dropout | 0 | Existing implementation default |
| Generation top-p / temperature | 0.9 / 0.8 | Existing implementation default |
| Maximum paired relative token gap | 0.10 | Existing stimulus assembly tolerance |
| Accepted body length | 120–250 words | User requirement |
| Requested generation length | 145–165 words | Existing prompt choice within allowed range |
| Maximum attempts per article | 40 | Existing implementation cap |

Existing defaults should not be described as newly approved scientific decisions beyond the four choices the user explicitly confirmed. Changes that affect scientific design still require discussion.

### Exact model pins

| Role | Repository | Revision |
|---|---|---|
| Base | `allenai/OLMo-2-0425-1B` | `2a88c6313dd932f940882ff2dbf13c68ce855666` |
| Generator | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Encoder | `sentence-transformers/all-MiniLM-L6-v2` | `962c8cb905fce1ec0dc137846db4772f59a3c810` |

The repository revision/license API checks returned the exact hashes above and Apache 2.0 metadata. Only base tokenizer/config files were downloaded locally. Full model weights are not staged.

## 7. Engineering audit and changes

The audit identified that completed runs could previously be reused without checking whether their inputs or adapters had changed, and resubmission logic needed stronger enforcement of the final retry decision.

Implemented protections:

1. Record hashes of source, configuration, preregistration, stimulus specification, entity inventory, training corpus, and evaluation prompts before training.
2. Record the Git commit and runtime package versions.
3. Hash saved adapter files; verify them before evaluation or reuse.
4. Hash score files and training metadata; verify them before gate analysis.
5. Reject reuse when inputs have changed, preserving the need for explicit review instead of silently mixing runs.
6. Preserve interrupted run directories with an interruption suffix before identical-settings restart. A technical interruption is distinct from a scientific retry.
7. Treat a completed retry as the final source-binding decision, including on resubmission. No automatic third fit.
8. Require a passing source-binding result before the orchestrated packet job generates articles.
9. Use a nonblocking file lock to prevent two orchestrated jobs from writing the same checkout concurrently.
10. Validate cached articles against current prompts, model revision, sampling settings, mechanical constraints, and token counts.
11. Include raw attempt JSONL files in the generated-input manifest when present.
12. Reject empty training corpora and documents exceeding the model context window.
13. Reject nonfinite primary-analysis scores and incomplete entity/paraphrase panels.
14. Save exposure summary JSON and cosine-distribution quantiles alongside raw diagnostics.
15. Make a failed reader gate return a nonzero exit status.

These checks improve reproducibility. They do not establish semantic validity, satire quality, plausibility matching, topic matching, or source recall. Direct low-level scripts remain available and do not themselves authorize scientific changes.

## 8. Verification actually performed

### CPU tests

Ten tests passed in the recorded successful run. They cover:

- Multi-token candidate likelihood equals a manual sum of log-softmax terms.
- Correct leading-space handling, including a byte-level BPE tokenizer case.
- Identical candidates have exactly zero margin; reversing candidates flips sign.
- Padding positions are excluded from training loss.
- A tiny randomly initialized OLMo2 receives a nonzero LoRA update.
- Saving/reloading the adapter in a fresh process reproduces logits.
- Disabling the adapter restores the base logits.
- Counterbalanced A/B value/outlet assignments and disjoint pilot/main name inventories.
- Exact and near-duplicate prompt leakage detection on fixtures.
- Blind packet structure and masthead removal on fixtures.
- Source-binding and reader-gate thresholds.
- Synthetic +1-nat primary outcome and duplication-invariant entity bootstrap.
- Rejection of incomplete panels and nonfinite scores.
- Detection of modified input/score artifacts.
- Final retry and packet guard behavior.

The successful environment was macOS arm64, Python 3.12.16, torch 2.8.0, transformers 4.57.1, peft 0.17.1. The interpreter was `/Users/komal.npn/miniconda3/envs/entropy-guided-grpo/bin/python`. An initial system-Python attempt failed because dependencies were missing; a globally installed pytest plugin also attempted a restricted socket operation. The successful verification disables unrelated pytest plugin autoload and sets Hugging Face offline flags.

One PEFT warning concerned the absent remote base configuration for the random tiny test model. It did not indicate a failed checkpoint test.

### Real-tokenizer preflight

All 400 comparisons passed using the pinned OLMo tokenizer: for each of 40 entities, nine forward evaluation contexts plus the training-sentence context. Both candidates have equal contextual token counts. This is not a human plausibility check.

The parameter count from the exact architecture config is 1,484,916,736 base parameters plus 2,097,152 q/v LoRA parameters. The base has a 4096-token context limit.

### Other checks

- Shell syntax checked for `slurm/pilot.sbatch`.
- Git whitespace/diff checks passed.
- Frozen data hashes verified.
- All 15 PDF hashes verified against download records.
- Saved CPU-check source hashes verified against source files.
- Literature table has 17 rows and references.bib has 17 entries.
- Updated transfer Git bundle verified successfully.

The Linux/Python 3.11/CUDA stack, full-weight loading, real generation, actual corpus assembly with generated bodies, and GPU smoke duration have not been verified.

## 9. Literature work and novelty assessment

The catalog covers the requested works plus close/adjacent additions. Download sources are restricted to arXiv, ACL Anthology, and author pages in the completed pull. PDFs are ignored by Git; metadata and bibliography are tracked.

Works cataloged:

1. Krasheninnikov et al., implicit meta-learning and source reliability, ICML 2024, arXiv 2310.15047.
2. Mayne et al., Negation Neglect, 2026, arXiv 2605.13829v1 for the summarized experiments.
3. Wang et al., synthetic document finetuning, Anthropic blog, April 24, 2025.
4. Slocum et al., Believe It or Not, arXiv 2510.17941.
5. Berglund et al., Reversal Curse, arXiv 2309.12288.
6. Allen-Zhu and Li, Physics of Language Models Part 3.1, arXiv 2309.14316.
7. McHardy et al., adversarial satire detection, NAACL 2019.
8. Ozturk et al., Make Satire Boring Again, BUCC 2025 / arXiv 2412.09247.
9. Poulsen, Bond, and Garrett, comparing satiric/non-satiric falsehood beliefs, PLOS ONE 2023.
10. Hu et al., LoRA, arXiv 2106.09685.
11. Team OLMo et al., 2 OLMo 2 Furious, arXiv 2501.00656v3.
12. Liz Reid, Google's May 30, 2024 AI Overviews explanation.
13. Ibrahim, Hafner, and Rocher, Nature 2026 warmth/accuracy/sycophancy study.
14. Li et al., Formality is Favored, EMNLP 2024.
15. Guan, source credibility/reliability transfer, arXiv 2611.08855v1.
16. Li, Vrazitulis, and Schlangen, Fact/Fiction/Forecast, ACL 2025.
17. Gupta, Liu, and Joshi, unreliable-narrator satire explanation, arXiv 2610.12863v2, ALTA 2026 accepted per its primary page.

The full titles, author lists, venues, URLs, local filenames, and relevance notes are in papers/README.md and references.bib; use those files for citations rather than the abbreviated list above.

### Corrections and download history

The initial sandboxed PDF attempts failed at hostname resolution. Approved network execution downloaded the papers. The human-study author link at the site root returned 404; the verified working location was `https://robertmbond.github.io/papers/belief_in_satire.pdf`. Its PDF metadata identifies the title, authors, and DOI `10.1371/journal.pone.0278639`.

The OLMo author list was corrected to match v3. Guan's title changes in later versions, so v1 is explicitly pinned for the corresponding summary. The local Ibrahim PDF is an author preprint with a different title from the final Nature article; that distinction is stated in the catalog. Automatic HTML citation extraction failed for the human study, so the metadata file retains that failure rather than inventing extracted fields; identity was manually checked against primary records and the author PDF.

### Closest threats

[Formality is Favored](https://aclanthology.org/2024.emnlp-main.304/) already studies preferences while learning contradictory texts. It threatens a claim that a genre preference alone demonstrates sensitivity to nonliteral intent. Register/formality is a potential confound; adding a diagnostic remains an open scientific decision.

[Negation Neglect](https://arxiv.org/html/2605.13829v1) already tests explicit fiction and other epistemic qualifiers during fine-tuning. Its qualifier experiment uses Qwen3.5-35B-A3B and two fabricated claims, comparing document-level and repeated separate-sentence annotations. It distinguishes separate-sentence framing from local within-clause negation and includes additional models/base-model controls. The focused methods summary and precise reported figures are in the literature catalog.

The defensible proposed distinction is implicit nonliteral intent with matched humor, equal exposure to competing plausible claims, and separate assessment of both source assignments. Do not claim first-ever effects of style, fiction training, or source reliability. The targeted literature search cannot establish priority.

Gupta et al. is newly added adjacent work on explaining satire presented in context. Guan is in-context source-credibility work. Neither should be described as an equivalent training-on-two-conflicting-documents experiment.

### Synthetic-document pipeline reference and license

The Wang et al. pipeline expands a universe description into facts, document types/ideas, generated bodies, and revisions for realism/consistency. The upstream code was inspected as a reference. At checked commit `4d6e6c4807fc07816f3d29a7f336c944bd8f31df`, the repository root and license endpoint did not establish a repository-wide license. No upstream code was copied. Future reuse requires checking the specific applicable license.

## 10. Gates and exact stopping logic

### Gate 1: source binding

Use two conflicting straight-news sources for each of 40 pilot entities. Average held-out forward-prompt margins within entity and outlet. A tie is incorrect. Require at least 30 of 40 correct for each outlet and at least 24 of 40 with both correct.

The smoke run is an engineering check, and its adapter is not continued into the scientific pilot. The pilot starts from the pinned base. If the gate genuinely fails, a fresh retry uses the same items/prompts and twice the dose. A second gate failure stops the project for an investigator decision. Do not change thresholds or quietly add another training attempt.

Inverse price-to-outlet probes are diagnostics outside the forward binding gate. They are not the same candidate space as exact-value forward probes. Any main reversal-probe design must be explicitly finalized later.

### Gate 2: satire validity

Produce 20 matched pairs with mastheads removed, randomized pair order and within-pair article order, and a private answer key. The reader must identify literal intent in at least 16 pairs and a coherent satirical target in at least 16; mean genre funniness ratings on a 1–5 scale must differ by no more than 0.5.

The reader supplies judgments; the researcher applies the private coherent-target rubric. No model-generated human ratings. The packet must contain real generated and checked articles; fixture packets from tests do not satisfy this gate.

### Gate 3: compute

Record training/evaluation time, tokens, losses, GPU model, peak allocated memory, and peak reserved memory. For a measured 40-entity train-plus-eval duration T, the existing planning formula is `T × 3 × 6 × 2 = 36T`, for 120 entities, six main runs, and the requested safety margin. This assumes matching dose, hardware, batch size, and lengths, and scales loading overhead conservatively. Generation, queueing, and staging are separate.

No actual timing is available. Idealized bf16 base storage is approximately 2.766 GiB, with approximately 0.031 GiB for fp32 adapter weights/gradients/Adam states. Activations, logits, workspaces, and allocator reservation are excluded. These estimates are not VRAM measurements.

## 11. HPC access checks and rules reviewed

The local SSH config resolves `andros.abudhabi.nyu.edu` to user `kn2200`, port `4410`. Before the VPN was configured, the unrestricted connection timed out. After the user configured the Abu Dhabi VPN, Andros returned its access banner and an authentication-required failure. The official direct endpoint `kn2200@jubail.abudhabi.nyu.edu` also reached authentication and returned `Permission denied (publickey,password,keyboard-interactive)` because the probe deliberately used `BatchMode=yes`.

That establishes network reachability, not successful account authentication or job entitlement. `StrictHostKeyChecking=yes` was retained. No password was requested in chat or entered by the assistant. The user was instructed to run this in their own terminal:

```bash
ssh kn2200@jubail.abudhabi.nyu.edu
```

A user's login in a separate terminal does not automatically authenticate a new assistant tool connection. After login, determine the available interaction method without assuming shared SSH state or asking for the password in chat.

### Official sources reviewed during the access check

- [Access Jubail](https://crc-docs.abudhabi.nyu.edu/hpc/system/access_jubail.html)
- [HPC introduction and restrictions](https://crc-docs.abudhabi.nyu.edu/hpc/hpc.html)
- [Jobs management](https://crc-docs.abudhabi.nyu.edu/hpc/jobs/index.html)
- [Storage rules](https://crc-docs.abudhabi.nyu.edu/hpc/storage/index.html)
- [System training](https://crc-docs.abudhabi.nyu.edu/hpc/training/system.html)

Operational requirements found in those pages:

- Use the approved VPN/direct SSH access route. The VPN server specified by CRC is `vpn.abudhabi.nyu.edu`.
- Submit computational work through scheduler allocations; do not run jobs or intensive work on login nodes.
- Put job data in scratch and run jobs from scratch. Running jobs from `/home` is explicitly prohibited.
- Archive is for long-term storage and is not visible on compute nodes.
- Check quota with the documented `myquota` command. Scratch has a retention/deletion policy; back up outputs appropriately.
- Do not create prohibited reverse tunnels, remote port forwards, overlay networking, external-facing persistent login services, or mechanisms that bypass CRC security controls.
- Check account/training eligibility before job submission; SSH connectivity alone does not establish permission to use GPU resources.

These pages were read for the access stage, not as proof that every current cluster procedure has been exhaustively checked. Re-read the specific official installation, storage, staging, Slurm, and GPU instructions before each corresponding action. If documentation is ambiguous, pause that action and resolve it rather than improvising a workaround.

### Important follow-up correction to earlier handoff commands

The existing README was written before the detailed HPC policy review. Its generic instruction to use a shared project filesystem is insufficiently specific for Jubail: the working checkout and job data must be under scratch. Also, its staging sequence includes pytest/preflight after login-host installation steps. Computational tests and model work must be moved into an appropriate scheduled allocation; do not execute that sequence blindly on a login node. Review permitted model-download/environment-installation procedures separately before staging. The Slurm script itself runs its tests inside the allocation, but does not yet enforce a scratch-directory guard.

The next HPC preparation step should reconcile the README/launcher with current official policy before any job or large installation. No cluster commands were executed from those instructions yet, so this is an identified handoff gap, not a reported remote violation.

## 12. Next execution plan

### Phase A — authenticate and inspect permissions

1. Let the user enter their password in their own terminal and confirm the resulting Jubail prompt.
2. Use only lightweight read-only inspection initially: identify host, available scheduler commands, current quota, approved software/modules, account associations, and relevant partition limits using documented commands.
3. Confirm the project storage location under `/scratch/kn2200/` and whether the directory already exists before creating anything. A proposed location is `/scratch/kn2200/satire-as-fact`; it has not been created or verified.
4. Read current CRC rules for GPU jobs, environment installation, internet access, and data transfer. Verify training/account requirements and allowed resources.
5. Update local cluster instructions to use scratch explicitly and move all compute checks into scheduled resources.

### Phase B — transfer and stage

1. Transfer the verified project bundle by an approved method into the approved scratch location.
2. Clone or update only after checking remote state; preserve any user work. PDFs and model weights are excluded from the Git bundle.
3. Install the target environment using CRC-supported modules/procedures. The target is Python 3.11 with pinned direct dependencies; save the resolved environment with `pip freeze` and run dependency compatibility checks where permitted.
4. Stage exact model revisions on a host/node where CRC permits network downloads. Do not assume login-node staging is allowed for every operation.
5. Verify model files/manifests and configure offline compute execution. Keep HF caches and job data out of home as required by the confirmed procedures.
6. Fill in actual partition/GRES/wall-time requests only after confirming account access and current limits. The present eight-hour/48-GB/four-CPU settings are placeholders, not verified recommendations.

### Phase C — run the Day-1 source-binding pilot

1. In the scheduler allocation, run engineering tests and tokenizer preflight.
2. Generate straight articles with the pinned Qwen model; save every prompt, seed, attempt, rejection, and accepted body.
3. Validate target wording, banned terms, mention counts, lengths, contextual token balance, exposure, and leakage.
4. Assemble A/B straight corpora and save exposure/SBERT distributions. Inspect semantic issues that mechanical validation cannot resolve before scientific fitting.
5. Run the 20-step smoke fit and likelihood evaluation. The target is roughly one minute of training, but actual duration is unverified and loading/generation are additional.
6. Run the fresh eight-epoch pilot and analyze the source-binding gate.
7. If it fails scientifically, execute the single fresh sixteen-epoch retry at unchanged items/prompts. If that fails, stop and report. Technical failures are logged separately and corrected without changing the scientific design.
8. Save measured memory/timing and compute the conditional six-run projection.

### Phase D — prepare the human packet

1. After binding passes, generate the 20 satire/quirky pairs under the existing constraints.
2. Validate and inspect the pieces, specifically whether the target price participates in the satire rather than appearing as sincere background.
3. Write the shuffled masthead-free packet and separate private key, plus SBERT topic diagnostics.
4. Give the reader only the packet. The user will arrange the classmate review.
5. Record the completed response CSV and run the human gate scorer. Preserve original responses and distinguish researcher rubric scoring from reader answers.
6. Report all gate results and uncertainty. Do not proceed automatically to the main experiment.

### Phase E — only after investigator decisions

Resolve the equivalence endpoint, register diagnostic, final inventory, main seeds, dose, control scope, and stimulus freeze. Commit the final preregistration before main runs. Only then consider implementing the full experiment. These are future decisions, not currently authorized implementation work.

## 13. Commands and artifacts for continuation

Local regeneration of engineering evidence using the environment that passed:

```bash
cd /Users/komal.npn/Desktop/NLP_Paper/satire-as-fact
/Users/komal.npn/miniconda3/envs/entropy-guided-grpo/bin/python -m src.check_day1
```

Repository modules for future staging and scheduled execution, after confirming the appropriate location/allocation:

```bash
python -m src.stage --verify-only
python -m src.stage
python -m src.preflight
python -m src.run_pilot smoke
python -m src.run_pilot binding
python -m src.run_pilot packet
python -m src.score_reader PATH_TO_COMPLETED.csv
```

These are a command map, not permission to run computation on a login node. The README and Slurm placeholders must be reconciled with the policy review before cluster use.

Transfer artifacts currently present in the parent directory:

- `satire-as-fact.bundle`: older inherited bundle.
- `satire-as-fact-day1.bundle`: verified updated bundle through commit `1e18b27`, created before this handoff file. Unless regenerated later, it does not include `agent 1.md`.

A Git bundle contains committed source/history and tracked manifests, not ignored local PDFs or model weights. Do not assume transferring it stages those dependencies.

## 14. Remaining limitations and decisions

| Item | State / required resolution |
|---|---|
| Authenticated Jubail shell | User must complete password login |
| Remote project folder | Not created |
| Partition, GPU type, limits, account entitlement | Not verified |
| Environment installation/staging location | Must check CRC procedures |
| Linux target dependency compatibility | Not tested |
| vLLM backend | Not installed/tested; HF fallback implemented |
| Full model snapshots | Not staged |
| Real documents and SBERT diagnostics | Not generated |
| Semantic stimulus validity / plausibility | Not established by tokenizer tests |
| Reader packet and completed ratings | Not available |
| Source binding and permitted retry | Not run |
| GPU timing and VRAM | Not measured |
| Probability-scale equivalence endpoint | Investigator decision |
| Formality/register diagnostic | Investigator decision |
| Final 120-entity set and three main seeds | Not selected/generated |
| Main-experiment authorization | Not given |

## 15. Instructions for the next agent or continuation

Read this file, DAY1_REPORT.md, docs/preregistration.md, the current user messages, and Git status before acting. Preserve the approved pilot choices and the user's HPC caution. Do not repeat completed literature downloads or tests without a concrete reason. Do not represent engineering passes as scientific passes. Do not alter thresholds or make a third source-binding attempt. Keep all entities in the primary analysis.

The immediate next milestone is authenticated, policy-compliant cluster preparation, not a main run. Leave credentials with the user, inspect resources read-only first, correct the scratch/login-node instructions, and record what is actually observed. If scientific changes become necessary, present the concrete issue and ask the user before making them.

Update this handoff after material work with the date, actual commands/results, newly approved decisions, and remaining blockers. Preserve distinctions among planned work, completed engineering work, and measured scientific evidence.
